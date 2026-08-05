"""Tests for Runnable request coalescing."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any
from uuid import UUID

import pytest

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import (
    CoalesceBackend,
    CoalesceStats,
    InMemoryCoalesceBackend,
    RunnableConfig,
    RunnableLambda,
)
from langchain_core.runnables.coalesce import RunnableCoalesce, _make_coalesce_key


class _CountingHandler(BaseCallbackHandler):
    """Record chain start/end callbacks."""

    def __init__(self) -> None:
        self.starts = 0
        self.ends = 0
        self.errors = 0
        self.lock = threading.Lock()

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self.lock:
            self.starts += 1

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self.lock:
            self.ends += 1

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self.lock:
            self.errors += 1


def test_exports() -> None:
    import langchain_core.runnables as runnables

    assert runnables.CoalesceBackend is CoalesceBackend
    assert runnables.CoalesceStats is CoalesceStats
    assert runnables.InMemoryCoalesceBackend is InMemoryCoalesceBackend
    assert "RunnableCoalesce" not in runnables.__all__
    assert not hasattr(runnables, "RunnableCoalesce")


def test_coalesce_key_ignores_dict_ordering_and_is_input_only() -> None:
    assert _make_coalesce_key({"a": 1, "b": 2}) == _make_coalesce_key({"b": 2, "a": 1})
    assert _make_coalesce_key({"a": {"x": 1, "y": 2}}) == _make_coalesce_key(
        {"a": {"y": 2, "x": 1}}
    )


def test_concurrent_invoke_coalesces() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            calls["n"] += 1
        started.set()
        assert release.wait(timeout=2)
        return x * 2

    runnable = RunnableLambda(work).with_coalesce()
    results: list[int | BaseException] = []
    result_lock = threading.Lock()

    def call() -> None:
        try:
            out: int | BaseException = runnable.invoke(3)
        except BaseException as e:
            out = e
        with result_lock:
            results.append(out)

    threads = [threading.Thread(target=call) for _ in range(5)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    # Give joiners a moment to register before releasing the leader.
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)

    assert results == [6, 6, 6, 6, 6]
    assert calls["n"] == 1
    info = runnable.coalesce_info()  # type: ignore[attr-defined]
    assert info.total == 5
    assert info.coalesced == 4
    assert info.active == 0


@pytest.mark.asyncio
async def test_concurrent_ainvoke_coalesces() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = {"n": 0}

    async def work(x: int) -> int:
        calls["n"] += 1
        started.set()
        await release.wait()
        return x * 2

    runnable = RunnableLambda(work).with_coalesce()

    async def delayed_release() -> None:
        await started.wait()
        await asyncio.sleep(0.05)
        release.set()

    release_task = asyncio.create_task(delayed_release())
    results = await asyncio.gather(*[runnable.ainvoke(4) for _ in range(4)])
    await release_task

    assert results == [8, 8, 8, 8]
    assert calls["n"] == 1
    info = runnable.coalesce_info()  # type: ignore[attr-defined]
    assert info.coalesced == 3
    assert info.total == 4


def test_sequential_invokes_run_fresh() -> None:
    calls = {"n": 0}

    def work(x: int) -> int:
        calls["n"] += 1
        return x + 1

    runnable = RunnableLambda(work).with_coalesce()
    assert runnable.invoke(1) == 2
    assert runnable.invoke(1) == 2
    assert calls["n"] == 2


def test_config_and_kwargs_do_not_affect_key() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    lock = threading.Lock()

    def work(x: dict[str, int], *, tag: str = "") -> dict[str, Any]:
        del tag
        with lock:
            calls["n"] += 1
        started.set()
        assert release.wait(timeout=2)
        return {"v": x["a"] + x["b"]}

    runnable = RunnableLambda(work).with_coalesce()

    results: list[Any] = [None, None]

    def call_a() -> None:
        results[0] = runnable.invoke(
            {"a": 1, "b": 2},
            config={"tags": ["a"]},
            tag="one",
        )

    def call_b() -> None:
        results[1] = runnable.invoke(
            {"b": 2, "a": 1},
            config={"tags": ["b"]},
            tag="two",
        )

    threads = [threading.Thread(target=call_a), threading.Thread(target=call_b)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)

    assert results == [{"v": 3}, {"v": 3}]
    assert calls["n"] == 1


def test_errors_propagate_to_joiners() -> None:
    started = threading.Event()
    release = threading.Event()

    def work(_: int) -> int:
        started.set()
        assert release.wait(timeout=2)
        msg = "boom"
        raise ValueError(msg)

    runnable = RunnableLambda(work).with_coalesce()
    errors: list[BaseException] = []
    lock = threading.Lock()

    def call() -> None:
        try:
            runnable.invoke(1)
        except BaseException as e:
            with lock:
                errors.append(e)

    threads = [threading.Thread(target=call) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)

    assert len(errors) == 3
    assert all(isinstance(e, ValueError) for e in errors)


def test_joined_callers_fire_callbacks() -> None:
    started = threading.Event()
    release = threading.Event()

    def work(x: int) -> int:
        started.set()
        assert release.wait(timeout=2)
        return x

    runnable = RunnableLambda(work).with_coalesce()
    handlers = [_CountingHandler() for _ in range(3)]

    def call(handler: _CountingHandler) -> None:
        runnable.invoke(7, config=RunnableConfig(callbacks=[handler]))

    threads = [
        threading.Thread(target=call, args=(handler,)) for handler in handlers
    ]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)

    assert all(h.starts == 1 and h.ends == 1 and h.errors == 0 for h in handlers)


def test_batch_coalesces_per_item_preserves_order() -> None:
    gate = threading.Barrier(2)
    calls: list[int] = []
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            calls.append(x)
        gate.wait(timeout=2)
        return x * 10

    runnable = RunnableLambda(work).with_coalesce()
    # Three concurrent batch items: two share input 1, one is unique.
    # Default batch uses a thread pool, so duplicates coalesce.
    outputs = runnable.batch([1, 2, 1])
    assert outputs == [10, 20, 10]
    assert sorted(calls) == [1, 2]


def test_batch_as_completed_yields_duplicates_consecutively() -> None:
    release = {"1": threading.Event(), "2": threading.Event()}
    started = {"1": threading.Event(), "2": threading.Event()}

    def work(x: int) -> int:
        key = str(x)
        started[key].set()
        assert release[key].wait(timeout=2)
        time.sleep(0.01)
        return x

    runnable = RunnableLambda(work).with_coalesce()
    release["1"].set()

    results_box: list[list[tuple[int, int]]] = []

    def collect() -> None:
        results_box.append(list(runnable.batch_as_completed([1, 2, 1])))

    t = threading.Thread(target=collect)
    t.start()
    assert started["1"].wait(timeout=2)
    assert started["2"].wait(timeout=2)
    # Let the coalesced 1s finish first, then release 2.
    time.sleep(0.05)
    release["2"].set()
    t.join(timeout=2)

    results = results_box[0]
    assert len(results) == 3
    values_by_pos = {idx: val for idx, val in results}
    assert values_by_pos[0] == 1
    assert values_by_pos[2] == 1
    assert values_by_pos[1] == 2

    # Find the two 1-results in yield order and assert they are adjacent.
    ones_positions = [i for i, (idx, _) in enumerate(results) if idx in {0, 2}]
    assert abs(ones_positions[0] - ones_positions[1]) == 1


@pytest.mark.asyncio
async def test_astream_coalesces_and_replays_chunks() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = {"n": 0}

    async def gen(x: str) -> AsyncIterator[str]:
        calls["n"] += 1
        started.set()
        await release.wait()
        for ch in x:
            yield ch

    runnable = RunnableLambda(gen).with_coalesce()

    async def collect() -> list[str]:
        return [chunk async for chunk in runnable.astream("ab")]

    async def delayed_release() -> None:
        await started.wait()
        await asyncio.sleep(0.05)
        release.set()

    release_task = asyncio.create_task(delayed_release())
    results = await asyncio.gather(collect(), collect(), collect())
    await release_task

    assert results == [["a", "b"], ["a", "b"], ["a", "b"]]
    assert calls["n"] == 1


def test_stream_coalesces_and_replays_chunks() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    lock = threading.Lock()

    def gen(x: str) -> Iterator[str]:
        with lock:
            calls["n"] += 1
        started.set()
        assert release.wait(timeout=2)
        yield from x

    runnable = RunnableLambda(gen).with_coalesce()
    results: list[list[str]] = []
    result_lock = threading.Lock()

    def collect() -> None:
        out = list(runnable.stream("xy"))
        with result_lock:
            results.append(out)

    threads = [threading.Thread(target=collect) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)

    assert results == [["x", "y"], ["x", "y"], ["x", "y"]]
    assert calls["n"] == 1


def test_transform_and_events_pass_through() -> None:
    calls = {"n": 0}

    def work(x: int) -> int:
        calls["n"] += 1
        return x + 1

    runnable = RunnableLambda(work).with_coalesce()

    def inputs() -> Iterator[int]:
        yield 1

    # transform should not coalesce / should invoke underlying once per call
    assert list(runnable.transform(inputs())) == [2]
    assert list(runnable.transform(inputs())) == [2]
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_astream_events_pass_through() -> None:
    calls = {"n": 0}

    def work(x: int) -> int:
        calls["n"] += 1
        return x

    runnable = RunnableLambda(work).with_coalesce()
    events1 = [e async for e in runnable.astream_events(1, version="v2")]
    events2 = [e async for e in runnable.astream_events(1, version="v2")]
    assert calls["n"] == 2
    assert any(e["event"] == "on_chain_start" for e in events1)
    assert any(e["event"] == "on_chain_start" for e in events2)


def test_graph_delegation_is_transparent() -> None:
    underlying = RunnableLambda(lambda x: x)
    wrapped = RunnableCoalesce(bound=underlying)
    # Delegation must return the bound runnable's graph (no extra coalesce node).
    assert wrapped.get_graph().to_json() == underlying.get_graph().to_json()
    via_method = underlying.with_coalesce()
    assert via_method.get_graph().to_json() == underlying.get_graph().to_json()


def test_separate_wrappers_are_independent_unless_backend_shared() -> None:
    barrier = threading.Barrier(2)
    calls = {"n": 0}
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            calls["n"] += 1
        barrier.wait(timeout=2)
        return x

    base = RunnableLambda(work)
    a = base.with_coalesce()
    b = base.with_coalesce()

    results: list[int] = []
    lock_r = threading.Lock()

    def call_a() -> None:
        out = a.invoke(1)
        with lock_r:
            results.append(out)

    def call_b() -> None:
        out = b.invoke(1)
        with lock_r:
            results.append(out)

    threads = [threading.Thread(target=call_a), threading.Thread(target=call_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2)

    assert sorted(results) == [1, 1]
    assert calls["n"] == 2

    # Shared backend coalesces across wrappers.
    started = threading.Event()
    release = threading.Event()
    calls["n"] = 0

    def work_shared(x: int) -> int:
        with lock:
            calls["n"] += 1
        started.set()
        assert release.wait(timeout=2)
        return x

    base_shared = RunnableLambda(work_shared)
    backend = InMemoryCoalesceBackend()
    left = base_shared.with_coalesce(backend=backend)
    right = base_shared.with_coalesce(backend=backend)

    out: list[int] = []

    def call_left() -> None:
        out.append(left.invoke(9))

    def call_right() -> None:
        out.append(right.invoke(9))

    threads = [threading.Thread(target=call_left), threading.Thread(target=call_right)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)

    assert sorted(out) == [9, 9]
    assert calls["n"] == 1
    assert backend.stats.coalesced == 1


def test_coalesce_clear_cancels_waiters_and_resets_stats() -> None:
    started = threading.Event()
    # Leader never completes unless cleared cancels waiters; we clear while active.
    release = threading.Event()

    def work(x: int) -> int:
        started.set()
        release.wait(timeout=5)
        return x

    backend = InMemoryCoalesceBackend()
    runnable = RunnableLambda(work).with_coalesce(backend=backend)
    errors: list[BaseException] = []
    lock = threading.Lock()
    joiner_registered = threading.Event()

    def leader() -> None:
        try:
            runnable.invoke(1)
        except BaseException as e:
            with lock:
                errors.append(e)

    def joiner() -> None:
        # Wait until leader is active, then join.
        assert started.wait(timeout=2)
        joiner_registered.set()
        try:
            runnable.invoke(1)
        except BaseException as e:
            with lock:
                errors.append(e)

    t1 = threading.Thread(target=leader)
    t2 = threading.Thread(target=joiner)
    t1.start()
    assert started.wait(timeout=2)
    t2.start()
    assert joiner_registered.wait(timeout=2)
    time.sleep(0.05)
    assert backend.is_active(_make_coalesce_key(1))
    runnable.coalesce_clear()  # type: ignore[attr-defined]
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)

    assert any(isinstance(e, asyncio.CancelledError) for e in errors)
    stats = runnable.coalesce_info()  # type: ignore[attr-defined]
    assert stats == CoalesceStats(active=0, coalesced=0, total=0)


def test_inmemory_backend_thread_safe_stats() -> None:
    backend = InMemoryCoalesceBackend()
    key = "k"

    def worker() -> None:
        if backend.register(key):
            time.sleep(0.01)
            backend.complete(key, result=1)
        else:
            try:
                backend.join(key)
            except Exception:
                pass

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2)

    stats = backend.stats
    assert stats.active == 0
    assert stats.total == 20
    assert stats.coalesced >= 0
    assert stats.coalesced == stats.total - 1 or stats.coalesced < stats.total


def test_invoke_and_stream_share_backend_inflight_state() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            calls["n"] += 1
        started.set()
        assert release.wait(timeout=2)
        return x * 3

    runnable = RunnableLambda(work).with_coalesce()
    results: list[Any] = []
    result_lock = threading.Lock()

    def do_invoke() -> None:
        out = runnable.invoke(5)
        with result_lock:
            results.append(("invoke", out))

    def do_stream() -> None:
        assert started.wait(timeout=2)
        out = list(runnable.stream(5))
        with result_lock:
            results.append(("stream", out))

    t1 = threading.Thread(target=do_invoke)
    t2 = threading.Thread(target=do_stream)
    t1.start()
    assert started.wait(timeout=2)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)

    assert calls["n"] == 1
    by_kind = dict(results)
    assert by_kind["invoke"] == 15
    assert by_kind["stream"] == [15]


def test_runnable_coalesce_type() -> None:
    runnable = RunnableLambda(lambda x: x).with_coalesce()
    assert isinstance(runnable, RunnableCoalesce)
