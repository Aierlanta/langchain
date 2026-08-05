"""Tests for `Runnable.with_coalesce` request coalescing."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import (
    CoalesceBackend,
    CoalesceStats,
    InMemoryCoalesceBackend,
    RunnableLambda,
)
from langchain_core.runnables.coalesce import RunnableCoalesce, coalesce_key


class _CountingHandler(BaseCallbackHandler):
    def __init__(self) -> None:
        self.starts = 0
        self.ends = 0
        self.errors = 0
        self._lock = threading.Lock()

    def on_chain_start(self, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            self.starts += 1

    def on_chain_end(self, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            self.ends += 1

    def on_chain_error(self, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            self.errors += 1


def test_coalesce_key_ignores_dict_order() -> None:
    assert coalesce_key({"a": 1, "b": 2}) == coalesce_key({"b": 2, "a": 1})


def test_exports_only_backend_types() -> None:
    from langchain_core import runnables

    assert hasattr(runnables, "CoalesceBackend")
    assert hasattr(runnables, "CoalesceStats")
    assert hasattr(runnables, "InMemoryCoalesceBackend")
    assert not hasattr(runnables, "RunnableCoalesce")


def test_concurrent_invoke_coalesces() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = 0
    lock = threading.Lock()

    def slow(x: int) -> int:
        nonlocal calls
        with lock:
            calls += 1
        started.set()
        assert release.wait(timeout=2)
        return x + 1

    coalesced = RunnableLambda(slow).with_coalesce()
    results: list[int] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(coalesced.invoke(1))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    # Give joiners time to register.
    time.sleep(0.05)
    info = coalesced.coalesce_info()  # type: ignore[attr-defined]
    assert info.active == 1
    assert info.coalesced == 4
    assert info.total == 5
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert not errors
    assert results == [2, 2, 2, 2, 2]
    assert calls == 1


def test_sequential_invokes_run_fresh() -> None:
    calls = 0

    def fn(x: int) -> int:
        nonlocal calls
        calls += 1
        return x

    coalesced = RunnableLambda(fn).with_coalesce()
    assert coalesced.invoke(1) == 1
    assert coalesced.invoke(1) == 1
    assert calls == 2


def test_config_does_not_affect_key() -> None:
    calls = 0
    started = threading.Event()
    release = threading.Event()

    def slow(x: dict) -> dict:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        return x

    coalesced = RunnableLambda(slow).with_coalesce()
    results: list[dict] = []

    def worker(tags: list[str]) -> None:
        results.append(coalesced.invoke({"a": 1, "b": 2}, config={"tags": tags}))

    threads = [
        threading.Thread(target=worker, args=(["t1"],)),
        threading.Thread(target=worker, args=(["t2"],)),
        threading.Thread(target=worker, args=(["t3"],)),
    ]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 1
    assert results == [{"a": 1, "b": 2}] * 3


@pytest.mark.asyncio
async def test_async_invoke_coalesces() -> None:
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(x: int) -> int:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return x * 2

    coalesced = RunnableLambda(slow).with_coalesce()
    task1 = asyncio.create_task(coalesced.ainvoke(3))
    await started.wait()
    task2 = asyncio.create_task(coalesced.ainvoke(3))
    task3 = asyncio.create_task(coalesced.ainvoke(3))
    await asyncio.sleep(0.05)
    info = coalesced.coalesce_info()  # type: ignore[attr-defined]
    assert info.active == 1
    assert info.coalesced >= 2
    release.set()
    results = await asyncio.gather(task1, task2, task3)
    assert results == [6, 6, 6]
    assert calls == 1


def test_stream_joiners_replay_chunks() -> None:
    calls = 0
    started = threading.Event()
    release = threading.Event()

    def gen(x: str) -> Iterator[str]:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        yield "a"
        yield "b"
        yield x

    coalesced = RunnableLambda(gen).with_coalesce()
    outputs: list[list[str]] = []

    def worker() -> None:
        outputs.append(list(coalesced.stream("z")))

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 1
    assert outputs == [["a", "b", "z"]] * 3


@pytest.mark.asyncio
async def test_astream_joiners_replay_chunks() -> None:
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def gen(x: str) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        yield "x"
        yield "y"

    coalesced = RunnableLambda(gen).with_coalesce()

    async def collect() -> list[str]:
        return [c async for c in coalesced.astream("q")]

    t1 = asyncio.create_task(collect())
    await started.wait()
    t2 = asyncio.create_task(collect())
    await asyncio.sleep(0.05)
    release.set()
    results = await asyncio.gather(t1, t2)
    assert calls == 1
    assert results == [["x", "y"], ["x", "y"]]


def test_batch_coalesces_per_item_preserves_order() -> None:
    calls: dict[int, int] = {}
    lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()

    def fn(x: int) -> int:
        with lock:
            calls[x] = calls.get(x, 0) + 1
        if x == 1:
            started.set()
            assert release.wait(timeout=2)
        return x * 10

    coalesced = RunnableLambda(fn).with_coalesce()

    def run_batch() -> list[int]:
        return coalesced.batch([1, 2, 1])

    t = threading.Thread(target=lambda: None)
    # Run batch in a thread so we can release after duplicates have joined.
    result_box: list[list[int]] = []

    def runner() -> None:
        result_box.append(run_batch())

    t = threading.Thread(target=runner)
    t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    t.join(timeout=2)
    assert result_box[0] == [10, 20, 10]
    assert calls[1] == 1
    assert calls[2] == 1


def test_batch_coalesces_with_max_concurrency_one() -> None:
    calls: dict[int, int] = {}
    lock = threading.Lock()

    def fn(x: int) -> int:
        with lock:
            calls[x] = calls.get(x, 0) + 1
        time.sleep(0.02)
        return x

    coalesced = RunnableLambda(fn).with_coalesce()
    result = coalesced.batch([1, 1, 1], config={"max_concurrency": 1})
    assert result == [1, 1, 1]
    assert calls[1] == 1


@pytest.mark.asyncio
async def test_abatch_coalesces_per_item() -> None:
    calls: dict[str, int] = {}
    lock = asyncio.Lock()
    started = asyncio.Event()
    release = asyncio.Event()

    async def fn(x: str) -> str:
        async with lock:
            calls[x] = calls.get(x, 0) + 1
        if x == "a":
            started.set()
            await release.wait()
        return x.upper()

    coalesced = RunnableLambda(fn).with_coalesce()
    task = asyncio.create_task(coalesced.abatch(["a", "b", "a"]))
    await started.wait()
    await asyncio.sleep(0.05)
    release.set()
    result = await task
    assert result == ["A", "B", "A"]
    assert calls["a"] == 1
    assert calls["b"] == 1


def test_batch_as_completed_yields_duplicates_consecutively() -> None:
    def fn(x: int) -> int:
        time.sleep(0.05 if x == 1 else 0.15)
        return x

    coalesced = RunnableLambda(fn).with_coalesce()
    items = list(coalesced.batch_as_completed([1, 2, 1]))
    # Find the two results for input 1 (indices 0 and 2); they must be consecutive.
    positions = [i for i, (idx, _) in enumerate(items) if idx in {0, 2}]
    assert len(positions) == 2
    assert positions[1] == positions[0] + 1
    by_index = dict(items)
    assert by_index[0] == 1
    assert by_index[2] == 1
    assert by_index[1] == 2


@pytest.mark.asyncio
async def test_abatch_as_completed_yields_duplicates_consecutively() -> None:
    async def fn(x: int) -> int:
        await asyncio.sleep(0.05 if x == 1 else 0.15)
        return x

    coalesced = RunnableLambda(fn).with_coalesce()
    items: list[tuple[int, int]] = []
    async for item in coalesced.abatch_as_completed([1, 2, 1]):
        items.append(item)
    positions = [i for i, (idx, _) in enumerate(items) if idx in {0, 2}]
    assert len(positions) == 2
    assert positions[1] == positions[0] + 1


def test_joined_callers_fire_callbacks() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def slow(x: int) -> int:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        return x

    coalesced = RunnableLambda(slow).with_coalesce()
    handlers = [_CountingHandler() for _ in range(3)]

    def worker(handler: _CountingHandler) -> None:
        coalesced.invoke(1, config={"callbacks": [handler]})

    threads = [threading.Thread(target=worker, args=(h,)) for h in handlers]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 1
    for handler in handlers:
        assert handler.starts == 1
        assert handler.ends == 1
        assert handler.errors == 0


def test_error_propagates_to_joiners() -> None:
    started = threading.Event()
    release = threading.Event()

    def boom(x: int) -> int:
        started.set()
        assert release.wait(timeout=2)
        msg = "nope"
        raise ValueError(msg)

    coalesced = RunnableLambda(boom).with_coalesce()
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            coalesced.invoke(1)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert len(errors) == 3
    assert all(isinstance(e, ValueError) for e in errors)


def test_coalesce_clear_cancels_waiters_and_resets_stats() -> None:
    started = threading.Event()
    # Leader never completes until we clear.
    block = threading.Event()

    def slow(x: int) -> int:
        started.set()
        block.wait(timeout=5)
        return x

    backend = InMemoryCoalesceBackend()
    coalesced = RunnableLambda(slow).with_coalesce(backend=backend)
    joiner_errors: list[BaseException] = []

    def leader() -> None:
        try:
            coalesced.invoke(1)
        except BaseException:
            pass

    def joiner() -> None:
        try:
            coalesced.invoke(1)
        except BaseException as e:
            joiner_errors.append(e)

    t_leader = threading.Thread(target=leader)
    t_joiner = threading.Thread(target=joiner)
    t_leader.start()
    assert started.wait(timeout=2)
    t_joiner.start()
    time.sleep(0.05)
    coalesced.coalesce_clear()  # type: ignore[attr-defined]
    block.set()
    t_leader.join(timeout=2)
    t_joiner.join(timeout=2)
    assert any(isinstance(e, asyncio.CancelledError) for e in joiner_errors)
    info = coalesced.coalesce_info()  # type: ignore[attr-defined]
    assert info == CoalesceStats(active=0, coalesced=0, total=0)


def test_separate_wrappers_independent_unless_shared_backend() -> None:
    calls = 0
    lock = threading.Lock()
    started_a = threading.Event()
    started_b = threading.Event()
    release = threading.Event()

    def fn(x: int) -> int:
        nonlocal calls
        with lock:
            calls += 1
            if calls == 1:
                started_a.set()
            elif calls == 2:
                started_b.set()
        assert release.wait(timeout=2)
        return x

    base = RunnableLambda(fn)
    a = base.with_coalesce()
    b = base.with_coalesce()
    threads = [
        threading.Thread(target=lambda: a.invoke(1)),
        threading.Thread(target=lambda: a.invoke(1)),
        threading.Thread(target=lambda: b.invoke(1)),
        threading.Thread(target=lambda: b.invoke(1)),
    ]
    for t in threads:
        t.start()
    assert started_a.wait(timeout=2)
    assert started_b.wait(timeout=2)
    release.set()
    for t in threads:
        t.join(timeout=2)
    # Each wrapper has its own backend -> one execution each.
    assert calls == 2

    calls = 0
    started = threading.Event()
    release2 = threading.Event()

    def fn_shared(x: int) -> int:
        nonlocal calls
        with lock:
            calls += 1
        started.set()
        assert release2.wait(timeout=2)
        return x

    shared = InMemoryCoalesceBackend()
    base2 = RunnableLambda(fn_shared)
    c = base2.with_coalesce(backend=shared)
    d = base2.with_coalesce(backend=shared)
    threads = [
        threading.Thread(target=lambda: c.invoke(1)),
        threading.Thread(target=lambda: c.invoke(1)),
        threading.Thread(target=lambda: d.invoke(1)),
        threading.Thread(target=lambda: d.invoke(1)),
    ]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release2.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 1


def test_graph_delegation_transparent() -> None:
    runnable = RunnableLambda(lambda x: x + 1)
    coalesced = runnable.with_coalesce()
    # Graph of wrapper should match bound runnable graph structure.
    g1 = runnable.get_graph()
    g2 = coalesced.get_graph()
    assert len(g1.nodes) == len(g2.nodes)
    assert len(g1.edges) == len(g2.edges)


def test_transform_passes_through() -> None:
    calls = 0

    def fn(x: int) -> int:
        nonlocal calls
        calls += 1
        return x

    coalesced = RunnableLambda(fn).with_coalesce()
    # transform should not coalesce; each buffered transform invokes stream/invoke
    # on the bound runnable directly.
    out = list(coalesced.transform(iter([1])))
    assert out == [1]


def test_inmemory_backend_thread_safe_stats() -> None:
    backend = InMemoryCoalesceBackend()
    assert isinstance(backend, CoalesceBackend)
    assert backend.stats == CoalesceStats(0, 0, 0)
    assert backend.register("k") is True
    assert backend.is_active("k")
    assert backend.register("k") is False
    assert backend.stats == CoalesceStats(active=1, coalesced=1, total=2)

    def joiner() -> None:
        assert backend.join("k") == "ok"

    t = threading.Thread(target=joiner)
    t.start()
    time.sleep(0.02)
    backend.complete("k", result="ok")
    t.join(timeout=2)
    assert not backend.is_active("k")
    # Next register starts fresh.
    assert backend.register("k") is True
    backend.complete("k", result="again")


@pytest.mark.asyncio
async def test_backend_async_methods() -> None:
    backend = InMemoryCoalesceBackend()
    assert await backend.aregister("a") is True
    assert await backend.ais_active("a")

    async def waiter() -> Any:
        return await backend.ajoin("a")

    task = asyncio.create_task(waiter())
    await asyncio.sleep(0.02)
    await backend.acomplete("a", result=42)
    assert await task == 42


def test_runnable_coalesce_type() -> None:
    r = RunnableLambda(lambda x: x).with_coalesce()
    assert isinstance(r, RunnableCoalesce)


def test_shared_backend_visible_across_methods() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def slow(x: int) -> int:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        return x

    backend = InMemoryCoalesceBackend()
    coalesced = RunnableLambda(slow).with_coalesce(backend=backend)

    def invoke_worker() -> None:
        coalesced.invoke(7)

    t = threading.Thread(target=invoke_worker)
    t.start()
    assert started.wait(timeout=2)
    key = coalesce_key(7)
    assert backend.is_active(key)
    # stream with same input should join the in-flight invoke.
    stream_result: list[Any] = []

    def stream_worker() -> None:
        stream_result.extend(list(coalesced.stream(7)))

    t2 = threading.Thread(target=stream_worker)
    t2.start()
    time.sleep(0.05)
    assert backend.stats.coalesced >= 1
    release.set()
    t.join(timeout=2)
    t2.join(timeout=2)
    assert calls == 1
    assert stream_result == [7]
