"""Unit tests for Runnable request coalescing."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from langchain_core.runnables import (
    CoalesceBackend,
    CoalesceStats,
    InMemoryCoalesceBackend,
    Runnable,
    RunnableGenerator,
    RunnableLambda,
)
from langchain_core.runnables import __all__ as runnables_all
from langchain_core.runnables.coalesce import RunnableCoalesce, _coalesce_key
from tests.unit_tests.fake.callbacks import FakeCallbackHandler

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


def test_exports() -> None:
    assert issubclass(InMemoryCoalesceBackend, CoalesceBackend)
    assert CoalesceStats(active=0, coalesced=0, total=0).total == 0
    # Only the backend types are re-exported; the wrapper class is not.
    assert "CoalesceBackend" in runnables_all
    assert "CoalesceStats" in runnables_all
    assert "InMemoryCoalesceBackend" in runnables_all
    assert "RunnableCoalesce" not in runnables_all


def test_coalesce_key_ignores_dict_order() -> None:
    assert _coalesce_key({"a": 1, "b": 2}) == _coalesce_key({"b": 2, "a": 1})


def test_invoke_coalesces_concurrent_identical_inputs() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            calls["n"] += 1
        started.set()
        assert release.wait(timeout=5)
        return x * 2

    coalesced = RunnableLambda(work).with_coalesce()
    results: list[int] = []
    errors: list[BaseException] = []

    def call() -> None:
        try:
            results.append(coalesced.invoke(3))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=call) for _ in range(5)]
    for t in threads:
        t.start()
    assert started.wait(timeout=5)
    # Give joiners time to register
    time.sleep(0.05)
    info = coalesced.coalesce_info()
    assert info.active == 1
    assert info.coalesced >= 1
    release.set()
    for t in threads:
        t.join(timeout=5)
    assert not errors
    assert results == [6] * 5
    assert calls["n"] == 1
    assert coalesced.coalesce_info().active == 0


def test_invoke_runs_fresh_after_completion() -> None:
    calls = {"n": 0}

    def work(x: int) -> int:
        calls["n"] += 1
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    assert coalesced.invoke(1) == 1
    assert coalesced.invoke(1) == 1
    assert calls["n"] == 2


def test_config_and_kwargs_do_not_affect_key() -> None:
    release = threading.Event()
    started = threading.Event()
    calls = {"n": 0}

    def inner(x: dict) -> dict:
        calls["n"] += 1
        started.set()
        assert release.wait(timeout=5)
        return x

    coalesced = RunnableLambda(inner).with_coalesce()
    results: list[dict] = []
    errors: list[BaseException] = []

    def call(config: dict | None = None) -> None:
        try:
            results.append(coalesced.invoke({"b": 1, "a": 2}, config=config))
        except BaseException as e:
            errors.append(e)

    t1 = threading.Thread(target=call, kwargs={"config": {"tags": ["a"]}})
    t2 = threading.Thread(target=call, kwargs={"config": {"tags": ["b"]}})
    t3 = threading.Thread(target=call, kwargs={"config": None})
    t1.start()
    assert started.wait(timeout=5)
    t2.start()
    t3.start()
    time.sleep(0.05)
    release.set()
    for t in (t1, t2, t3):
        t.join(timeout=5)
    assert not errors
    assert calls["n"] == 1
    assert len(results) == 3
    assert all(r == {"b": 1, "a": 2} for r in results)


@pytest.mark.asyncio
async def test_ainvoke_coalesces() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = {"n": 0}

    async def work(x: int) -> int:
        calls["n"] += 1
        started.set()
        await release.wait()
        return x + 1

    coalesced = RunnableLambda(work).with_coalesce()
    task1 = asyncio.create_task(coalesced.ainvoke(10))
    await started.wait()
    task2 = asyncio.create_task(coalesced.ainvoke(10))
    # Allow joiner to register
    await asyncio.sleep(0.05)
    assert coalesced.coalesce_info().coalesced >= 1
    release.set()
    assert await asyncio.gather(task1, task2) == [11, 11]
    assert calls["n"] == 1


def test_stream_joiners_replay_chunks() -> None:
    release = threading.Event()
    calls = {"n": 0}

    def gen(_input: Iterator[int]) -> Iterator[str]:
        calls["n"] += 1
        release.wait(timeout=5)
        yield "a"
        yield "b"
        yield "c"

    coalesced = RunnableGenerator(gen).with_coalesce()
    got: list[list[str]] = [[], []]

    def consume(idx: int) -> None:
        got[idx].extend(list(coalesced.stream(1)))

    t1 = threading.Thread(target=consume, args=(0,))
    t2 = threading.Thread(target=consume, args=(1,))
    t1.start()
    time.sleep(0.05)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert calls["n"] == 1
    assert got[0] == ["a", "b", "c"]
    assert got[1] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_astream_joiners_replay_chunks() -> None:
    release = asyncio.Event()
    calls = {"n": 0}

    async def agen(_input: AsyncIterator[int]) -> AsyncIterator[str]:
        calls["n"] += 1
        await release.wait()
        yield "x"
        yield "y"

    coalesced = RunnableGenerator(agen).with_coalesce()

    async def consume() -> list[str]:
        return [c async for c in coalesced.astream(1)]

    t1 = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    t2 = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    release.set()
    assert await asyncio.gather(t1, t2) == [["x", "y"], ["x", "y"]]
    assert calls["n"] == 1


def test_batch_coalesces_per_item_preserves_order() -> None:
    calls = {"n": 0}
    lock = threading.Lock()
    release = threading.Event()
    started_one = threading.Event()

    def work(x: int) -> int:
        with lock:
            calls["n"] += 1
        if x == 1:
            started_one.set()
            assert release.wait(timeout=5)
        return x * 10

    coalesced = RunnableLambda(work).with_coalesce()

    result_box: list[list[int]] = []
    error_box: list[BaseException] = []

    def run_batch() -> None:
        try:
            result_box.append(coalesced.batch([1, 2, 1]))
        except BaseException as e:
            error_box.append(e)

    t = threading.Thread(target=run_batch)
    t.start()
    assert started_one.wait(timeout=5)
    time.sleep(0.05)
    release.set()
    t.join(timeout=5)
    assert not error_box
    assert result_box[0] == [10, 20, 10]
    # input 1 coalesced to one execution; input 2 ran once
    assert calls["n"] == 2


def test_batch_as_completed_yields_duplicates_consecutively() -> None:
    gate = {"1": threading.Event(), "2": threading.Event()}
    started = {"1": threading.Event(), "2": threading.Event()}

    def work(x: int) -> int:
        started[str(x)].set()
        assert gate[str(x)].wait(timeout=5)
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    results: list[tuple[int, int]] = []

    def run() -> None:
        results.extend(list(coalesced.batch_as_completed([1, 2, 1])))

    t = threading.Thread(target=run)
    t.start()
    assert started["1"].wait(timeout=5)
    assert started["2"].wait(timeout=5)
    # Complete key 1 first — both index 0 and 2 should appear consecutively
    gate["1"].set()
    time.sleep(0.1)
    gate["2"].set()
    t.join(timeout=5)
    assert len(results) == 3
    # Find the pair of 1-results — they must be consecutive
    ones = [(i, pos) for pos, (i, v) in enumerate(results) if v == 1]
    assert len(ones) == 2
    assert abs(ones[0][1] - ones[1][1]) == 1
    assert {ones[0][0], ones[1][0]} == {0, 2}


def test_joined_callers_fire_callbacks() -> None:
    release = threading.Event()
    started = threading.Event()

    def work(x: int) -> int:
        started.set()
        assert release.wait(timeout=5)
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    h1 = FakeCallbackHandler()
    h2 = FakeCallbackHandler()

    def call(handler: FakeCallbackHandler) -> None:
        coalesced.invoke(1, config={"callbacks": [handler]})

    t1 = threading.Thread(target=call, args=(h1,))
    t2 = threading.Thread(target=call, args=(h2,))
    t1.start()
    assert started.wait(timeout=5)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    # Leader sees wrapper + bound runnable chain callbacks.
    assert h1.chain_starts >= 1
    assert h1.chain_ends >= 1
    # Joiner did not execute the bound runnable but still gets wrapper callbacks.
    assert h2.chain_starts == 1
    assert h2.chain_ends == 1


def test_transform_and_astream_events_passthrough() -> None:
    def work(x: int) -> int:
        return x + 1

    coalesced = RunnableLambda(work).with_coalesce()
    assert list(coalesced.transform(iter([1]))) == [2]


@pytest.mark.asyncio
async def test_atransform_passthrough() -> None:
    def work(x: int) -> int:
        return x + 1

    coalesced = RunnableLambda(work).with_coalesce()

    async def gen() -> AsyncIterator[int]:
        yield 5

    assert [c async for c in coalesced.atransform(gen())] == [6]


@pytest.mark.asyncio
async def test_astream_events_passthrough() -> None:
    coalesced = RunnableLambda(lambda x: x + 1).with_coalesce()
    events = [e async for e in coalesced.astream_events(1, version="v2")]
    assert any(e["event"] == "on_chain_end" for e in events)


def test_graph_delegation_transparent() -> None:
    inner = RunnableLambda(lambda x: x + 1).with_config(run_name="inner")
    coalesced = inner.with_coalesce()
    assert coalesced.get_graph().to_json() == inner.get_graph().to_json()


def test_separate_wrappers_independent_unless_shared_backend() -> None:
    calls = {"n": 0}
    release = threading.Event()
    started = threading.Barrier(2)

    def work(x: int) -> int:
        calls["n"] += 1
        started.wait(timeout=5)
        assert release.wait(timeout=5)
        return x

    a = RunnableLambda(work).with_coalesce()
    b = RunnableLambda(work).with_coalesce()

    def call(r: Runnable) -> None:
        r.invoke(1)

    t1 = threading.Thread(target=call, args=(a,))
    t2 = threading.Thread(target=call, args=(b,))
    t1.start()
    t2.start()
    time.sleep(0.1)
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert calls["n"] == 2

    # Shared backend coalesces across wrappers
    calls["n"] = 0
    release.clear()
    backend = InMemoryCoalesceBackend()
    c = RunnableLambda(work).with_coalesce(backend=backend)
    d = RunnableLambda(work).with_coalesce(backend=backend)
    started2 = threading.Event()

    def work2(x: int) -> int:
        calls["n"] += 1
        started2.set()
        assert release.wait(timeout=5)
        return x

    base = RunnableLambda(work2)
    c = base.with_coalesce(backend=backend)
    d = base.with_coalesce(backend=backend)

    t1 = threading.Thread(target=lambda: c.invoke(7))
    t2 = threading.Thread(target=lambda: d.invoke(7))
    t1.start()
    assert started2.wait(timeout=5)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert calls["n"] == 1


def test_coalesce_clear_cancels_waiters() -> None:
    release = threading.Event()
    started = threading.Event()
    joiner_registered = threading.Event()

    def work(x: int) -> int:
        started.set()
        # Block until clear or release — clear should cancel joiner
        assert release.wait(timeout=5)
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    errors: list[BaseException] = []

    def leader() -> None:
        try:
            coalesced.invoke(1)
        except BaseException as e:
            errors.append(e)

    def joiner() -> None:
        joiner_registered.set()
        try:
            coalesced.invoke(1)
        except BaseException as e:
            errors.append(e)

    t1 = threading.Thread(target=leader)
    t1.start()
    assert started.wait(timeout=5)
    t2 = threading.Thread(target=joiner)
    t2.start()
    assert joiner_registered.wait(timeout=5)
    time.sleep(0.05)
    assert coalesced.coalesce_info().coalesced >= 1
    coalesced.coalesce_clear()
    release.set()  # unblock leader if still waiting
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert any(isinstance(e, asyncio.CancelledError) for e in errors)
    info = coalesced.coalesce_info()
    assert info.active == 0
    assert info.coalesced == 0
    assert info.total == 0


def test_error_propagates_to_joiners() -> None:
    release = threading.Event()
    started = threading.Event()

    def work(_x: int) -> int:
        started.set()
        assert release.wait(timeout=5)
        msg = "boom"
        raise ValueError(msg)

    coalesced = RunnableLambda(work).with_coalesce()
    errors: list[BaseException] = []

    def call() -> None:
        try:
            coalesced.invoke(1)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=call) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=5)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=5)
    assert len(errors) == 3
    assert all(isinstance(e, ValueError) for e in errors)


def test_backend_is_active_and_stats() -> None:
    backend = InMemoryCoalesceBackend()
    assert backend.stats == CoalesceStats(active=0, coalesced=0, total=0)
    assert backend.register("k") is True
    assert backend.is_active("k") is True
    assert backend.register("k") is False
    assert backend.stats.coalesced == 1
    assert backend.stats.total == 2
    assert backend.stats.active == 1

    def joiner() -> None:
        assert backend.join("k") == "ok"

    t = threading.Thread(target=joiner)
    t.start()
    time.sleep(0.02)
    backend.complete("k", result="ok")
    t.join(timeout=5)
    assert backend.is_active("k") is False
    assert backend.stats.active == 0


@pytest.mark.asyncio
async def test_async_backend_methods() -> None:
    backend = InMemoryCoalesceBackend()
    assert await backend.aregister("a") is True
    assert await backend.ais_active("a") is True

    async def joiner() -> Any:
        assert await backend.aregister("a") is False
        return await backend.ajoin("a")

    task = asyncio.create_task(joiner())
    await asyncio.sleep(0.05)
    await backend.acomplete("a", result=42)
    assert await task == 42


def test_invoke_and_stream_share_backend_inflight() -> None:
    release = threading.Event()
    started = threading.Event()
    calls = {"n": 0}

    def work(x: int) -> int:
        calls["n"] += 1
        started.set()
        assert release.wait(timeout=5)
        return x * 3

    coalesced = RunnableLambda(work).with_coalesce()
    results: list[Any] = []

    def do_invoke() -> None:
        results.append(("invoke", coalesced.invoke(4)))

    def do_stream() -> None:
        results.append(("stream", list(coalesced.stream(4))))

    t1 = threading.Thread(target=do_invoke)
    t1.start()
    assert started.wait(timeout=5)
    t2 = threading.Thread(target=do_stream)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert calls["n"] == 1
    by_kind = dict(results)
    assert by_kind["invoke"] == 12
    assert by_kind["stream"] == [12]


def test_wrapper_is_runnable_coalesce() -> None:
    r = RunnableLambda(lambda x: x).with_coalesce()
    assert isinstance(r, RunnableCoalesce)
