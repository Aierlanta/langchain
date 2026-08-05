"""Tests for Runnable request coalescing."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import UUID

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

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.starts += 1

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self.ends += 1

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self.errors += 1


def test_exports() -> None:
    from langchain_core import runnables

    assert runnables.CoalesceBackend is CoalesceBackend
    assert runnables.CoalesceStats is CoalesceStats
    assert runnables.InMemoryCoalesceBackend is InMemoryCoalesceBackend
    assert not hasattr(runnables, "RunnableCoalesce")


def test_coalesce_key_ignores_dict_order() -> None:
    assert coalesce_key({"a": 1, "b": 2}) == coalesce_key({"b": 2, "a": 1})


def test_concurrent_invoke_coalesces() -> None:
    import threading

    gate = threading.Event()
    entered = threading.Event()
    calls = {"n": 0}
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            calls["n"] += 1
        entered.set()
        assert gate.wait(timeout=2)
        return x * 2

    runnable = RunnableLambda(work).with_coalesce()
    assert isinstance(runnable, RunnableCoalesce)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(runnable.invoke, 3) for _ in range(4)]
        assert entered.wait(timeout=2)
        # Give joiners time to register
        time.sleep(0.05)
        info = runnable.coalesce_info()
        assert info.active == 1
        assert info.total == 4
        assert info.coalesced == 3
        gate.set()
        results = [f.result(timeout=2) for f in futs]

    assert results == [6, 6, 6, 6]
    assert calls["n"] == 1
    # After completion, next call runs fresh
    assert runnable.invoke(3) == 6
    assert calls["n"] == 2


def test_config_and_kwargs_do_not_affect_key() -> None:
    import threading

    calls = {"n": 0}
    gate = threading.Event()
    entered = threading.Event()

    def work(x: dict[str, int], *, tag: str = "a") -> int:
        calls["n"] += 1
        entered.set()
        gate.wait(timeout=2)
        return x["v"]

    runnable = RunnableLambda(work).with_coalesce()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(runnable.invoke, {"v": 1}, {"tags": ["a"]})
        assert entered.wait(timeout=2)
        f2 = pool.submit(runnable.invoke, {"v": 1}, {"tags": ["b"]}, tag="b")
        time.sleep(0.05)
        assert runnable.coalesce_info().coalesced == 1
        gate.set()
        assert f1.result(timeout=2) == 1
        assert f2.result(timeout=2) == 1
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_concurrent_ainvoke_coalesces() -> None:
    calls = {"n": 0}
    started = asyncio.Event()
    release = asyncio.Event()

    async def work(x: int) -> int:
        calls["n"] += 1
        started.set()
        await release.wait()
        return x + 1

    runnable = RunnableLambda(work).with_coalesce()
    tasks = [asyncio.create_task(runnable.ainvoke(10)) for _ in range(5)]
    await started.wait()
    await asyncio.sleep(0.05)
    info = runnable.coalesce_info()
    assert info.active == 1
    assert info.coalesced == 4
    release.set()
    results = await asyncio.gather(*tasks)
    assert results == [11] * 5
    assert calls["n"] == 1


def test_stream_joiners_replay_chunks() -> None:
    gate = threading.Event()
    entered = threading.Event()
    calls = {"n": 0}

    def gen(x: str) -> Iterator[str]:
        calls["n"] += 1
        entered.set()
        gate.wait(timeout=2)
        yield "a"
        yield "b"
        yield x

    runnable = RunnableLambda(gen).with_coalesce()

    def collect() -> list[str]:
        return list(runnable.stream("z"))

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(collect) for _ in range(3)]
        assert entered.wait(timeout=2)
        time.sleep(0.05)
        gate.set()
        results = [f.result(timeout=2) for f in futs]

    assert results == [["a", "b", "z"]] * 3
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_astream_joiners_replay_chunks() -> None:
    calls = {"n": 0}
    started = asyncio.Event()
    release = asyncio.Event()

    async def gen(x: str) -> AsyncIterator[str]:
        calls["n"] += 1
        started.set()
        await release.wait()
        yield "x"
        yield "y"
        yield x

    runnable = RunnableLambda(gen).with_coalesce()

    async def collect() -> list[str]:
        return [c async for c in runnable.astream("z")]

    tasks = [asyncio.create_task(collect()) for _ in range(3)]
    await started.wait()
    await asyncio.sleep(0.05)
    release.set()
    results = await asyncio.gather(*tasks)
    assert results == [["x", "y", "z"]] * 3
    assert calls["n"] == 1


def test_batch_coalesces_per_item_preserves_order() -> None:
    counts = {"n": 0}
    gate = threading.Event()
    entered = threading.Event()
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            counts["n"] += 1
        if x == 1:
            entered.set()
            gate.wait(timeout=2)
        return x

    runnable = RunnableLambda(work).with_coalesce()

    def run_batch() -> list[int]:
        return runnable.batch([1, 2, 1])

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(run_batch)
        assert entered.wait(timeout=2)
        time.sleep(0.05)
        gate.set()
        assert fut.result(timeout=2) == [1, 2, 1]
    assert counts["n"] == 2  # unique inputs only


def test_batch_as_completed_yields_duplicates_consecutively() -> None:
    release = threading.Event()
    started_a = threading.Event()
    started_b = threading.Event()
    calls = {"a": 0, "b": 0}

    def work(x: str) -> str:
        if x == "a":
            calls["a"] += 1
            started_a.set()
            release.wait(timeout=2)
        else:
            calls["b"] += 1
            started_b.set()
            time.sleep(0.2)
        return x.upper()

    runnable = RunnableLambda(work).with_coalesce()
    inputs = ["a", "b", "a"]
    results: list[tuple[int, str]] = []

    def run() -> None:
        for item in runnable.batch_as_completed(inputs):
            results.append(item)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(run)
        assert started_a.wait(timeout=2)
        assert started_b.wait(timeout=2)
        release.set()
        fut.result(timeout=3)

    assert calls["a"] == 1
    assert calls["b"] == 1
    a_positions = [i for i, (_idx, val) in enumerate(results) if val == "A"]
    assert len(a_positions) == 2
    assert a_positions[1] == a_positions[0] + 1
    assert {idx for idx, val in results if val == "A"} == {0, 2}


@pytest.mark.asyncio
async def test_abatch_as_completed_yields_duplicates_consecutively() -> None:
    release = asyncio.Event()
    started_a = asyncio.Event()
    calls = {"a": 0, "b": 0}

    async def work(x: str) -> str:
        if x == "a":
            calls["a"] += 1
            started_a.set()
            await release.wait()
        else:
            calls["b"] += 1
            await asyncio.sleep(0.15)
        return x.upper()

    runnable = RunnableLambda(work).with_coalesce()
    results: list[tuple[int, str]] = []

    async def run() -> None:
        async for item in runnable.abatch_as_completed(["a", "b", "a"]):
            results.append(item)

    task = asyncio.create_task(run())
    await started_a.wait()
    await asyncio.sleep(0.05)
    release.set()
    await task

    assert calls["a"] == 1
    a_positions = [i for i, (_idx, val) in enumerate(results) if val == "A"]
    assert len(a_positions) == 2
    assert a_positions[1] == a_positions[0] + 1


def test_transform_and_astream_events_pass_through() -> None:
    calls = {"n": 0}

    def work(x: int) -> int:
        calls["n"] += 1
        return x + 1

    runnable = RunnableLambda(work).with_coalesce()
    # transform should not go through coalesce invoke path in a special way —
    # BindingBase passes through to bound.transform which for Lambda uses stream
    # of gathered input. Just ensure it works and does not error.
    out = list(runnable.transform(iter([1])))
    assert out == [2]


@pytest.mark.asyncio
async def test_astream_events_pass_through() -> None:
    async def work(x: int) -> int:
        return x + 1

    runnable = RunnableLambda(work).with_coalesce()
    events = [e async for e in runnable.astream_events(1, version="v2")]
    assert any(e["event"] == "on_chain_end" for e in events)


def test_joined_callers_fire_callbacks() -> None:
    gate = threading.Event()
    entered = threading.Event()

    def work(x: int) -> int:
        entered.set()
        gate.wait(timeout=2)
        return x

    runnable = RunnableLambda(work).with_coalesce()
    h1 = _CountingHandler()
    h2 = _CountingHandler()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(runnable.invoke, 1, {"callbacks": [h1]})
        assert entered.wait(timeout=2)
        f2 = pool.submit(runnable.invoke, 1, {"callbacks": [h2]})
        time.sleep(0.05)
        gate.set()
        assert f1.result(timeout=2) == 1
        assert f2.result(timeout=2) == 1

    assert h1.starts == 1
    assert h1.ends == 1
    assert h2.starts == 1
    assert h2.ends == 1


def test_coalesce_clear_cancels_waiters() -> None:
    gate = threading.Event()
    entered = threading.Event()

    def work(x: int) -> int:
        entered.set()
        gate.wait(timeout=5)
        return x

    runnable = RunnableLambda(work).with_coalesce()

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(runnable.invoke, 7)
        assert entered.wait(timeout=2)
        joiner = pool.submit(runnable.invoke, 7)
        time.sleep(0.05)
        assert runnable.coalesce_info().coalesced == 1
        runnable.coalesce_clear()
        with pytest.raises(asyncio.CancelledError):
            joiner.result(timeout=2)
        gate.set()
        try:
            leader.result(timeout=2)
        except Exception:
            pass

    info = runnable.coalesce_info()
    assert info.active == 0
    assert info.total == 0
    assert info.coalesced == 0


def test_shared_backend_across_wrappers() -> None:
    backend = InMemoryCoalesceBackend()
    gate = threading.Event()
    entered = threading.Event()
    calls = {"n": 0}

    def work(x: int) -> int:
        calls["n"] += 1
        entered.set()
        gate.wait(timeout=2)
        return x

    r1 = RunnableLambda(work).with_coalesce(backend=backend)
    r2 = RunnableLambda(work).with_coalesce(backend=backend)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(r1.invoke, 5)
        assert entered.wait(timeout=2)
        f2 = pool.submit(r2.invoke, 5)
        time.sleep(0.05)
        assert backend.stats.coalesced == 1
        gate.set()
        assert f1.result(timeout=2) == 5
        assert f2.result(timeout=2) == 5
    assert calls["n"] == 1


def test_separate_backends_do_not_coalesce() -> None:
    barrier = threading.Barrier(2, timeout=2)
    calls = {"n": 0}
    lock = threading.Lock()

    def work(x: int) -> int:
        with lock:
            calls["n"] += 1
        barrier.wait()
        return x

    r1 = RunnableLambda(work).with_coalesce()
    r2 = RunnableLambda(work).with_coalesce()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(r1.invoke, 5)
        f2 = pool.submit(r2.invoke, 5)
        assert f1.result(timeout=2) == 5
        assert f2.result(timeout=2) == 5
    assert calls["n"] == 2


def test_get_graph_delegates() -> None:
    def work(x: int) -> int:
        return x

    base = RunnableLambda(work)
    coalesced = base.with_coalesce()
    g1 = base.get_graph()
    g2 = coalesced.get_graph()
    assert len(g1.nodes) == len(g2.nodes)


def test_error_propagates_to_joiners() -> None:
    gate = threading.Event()
    entered = threading.Event()

    def work(x: int) -> int:
        entered.set()
        gate.wait(timeout=2)
        msg = "boom"
        raise ValueError(msg)

    runnable = RunnableLambda(work).with_coalesce()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(runnable.invoke, 1)
        assert entered.wait(timeout=2)
        f2 = pool.submit(runnable.invoke, 1)
        time.sleep(0.05)
        gate.set()
        with pytest.raises(ValueError, match="boom"):
            f1.result(timeout=2)
        with pytest.raises(ValueError, match="boom"):
            f2.result(timeout=2)


@pytest.mark.asyncio
async def test_sync_async_share_backend() -> None:
    """In-flight state is visible across sync and async methods."""
    backend = InMemoryCoalesceBackend()
    calls = {"n": 0}
    release = threading.Event()
    entered = threading.Event()

    def work(x: int) -> int:
        calls["n"] += 1
        entered.set()
        release.wait(timeout=2)
        return x * 3

    runnable = RunnableLambda(work).with_coalesce(backend=backend)

    loop = asyncio.get_running_loop()
    sync_fut = loop.run_in_executor(None, runnable.invoke, 4)
    assert await asyncio.to_thread(entered.wait, 2)
    await asyncio.sleep(0.05)
    assert backend.is_active(coalesce_key(4))
    async_task = asyncio.create_task(runnable.ainvoke(4))
    await asyncio.sleep(0.05)
    release.set()
    sync_result, async_result = await asyncio.gather(sync_fut, async_task)
    assert sync_result == 12
    assert async_result == 12
    assert calls["n"] == 1


def test_backend_stats_and_is_active() -> None:
    backend = InMemoryCoalesceBackend()
    assert backend.stats == CoalesceStats(active=0, coalesced=0, total=0)
    assert backend.register("k") is True
    assert backend.is_active("k")
    assert backend.register("k") is False
    assert backend.stats == CoalesceStats(active=1, coalesced=1, total=2)
    backend.complete("k", result=42)
    assert not backend.is_active("k")
    assert backend.join("k") == 42
    assert backend.stats.active == 0
