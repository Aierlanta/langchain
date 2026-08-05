"""Unit tests for Runnable request coalescing."""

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
from langchain_core.runnables.coalesce import make_coalesce_key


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


def test_make_coalesce_key_ignores_dict_order() -> None:
    assert make_coalesce_key({"a": 1, "b": 2}) == make_coalesce_key({"b": 2, "a": 1})


def test_exports() -> None:
    from langchain_core.runnables import __all__

    assert "CoalesceBackend" in __all__
    assert "CoalesceStats" in __all__
    assert "InMemoryCoalesceBackend" in __all__
    assert "RunnableCoalesce" not in __all__


def test_concurrent_invoke_coalesces() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    lock = threading.Lock()

    def slow(x: int) -> int:
        with lock:
            calls["n"] += 1
        started.set()
        assert release.wait(timeout=2)
        return x * 2

    coalesced = RunnableLambda(slow).with_coalesce()
    results: list[int] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(coalesced.invoke(3))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    # Give joiners a moment to register.
    time.sleep(0.05)
    info = coalesced.coalesce_info()
    assert info.active == 1
    assert info.total >= 2
    assert info.coalesced >= 1
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert not errors
    assert results == [6] * 5
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_concurrent_ainvoke_coalesces() -> None:
    release = asyncio.Event()
    calls = {"n": 0}

    async def slow(x: int) -> int:
        calls["n"] += 1
        await release.wait()
        return x + 1

    coalesced = RunnableLambda(slow).with_coalesce()
    tasks = [asyncio.create_task(coalesced.ainvoke(10)) for _ in range(4)]
    await asyncio.sleep(0.05)
    assert coalesced.coalesce_info().coalesced >= 1
    release.set()
    results = await asyncio.gather(*tasks)
    assert results == [11] * 4
    assert calls["n"] == 1


def test_completed_execution_runs_fresh() -> None:
    calls = {"n": 0}

    def fn(x: int) -> int:
        calls["n"] += 1
        return x

    coalesced = RunnableLambda(fn).with_coalesce()
    assert coalesced.invoke(1) == 1
    assert coalesced.invoke(1) == 1
    assert calls["n"] == 2


def test_key_ignores_config_and_kwargs() -> None:
    calls = {"n": 0}
    started = threading.Event()
    release = threading.Event()

    def slow(x: dict) -> dict:
        calls["n"] += 1
        started.set()
        release.wait(timeout=2)
        return x

    coalesced = RunnableLambda(slow).with_coalesce()

    def a() -> None:
        coalesced.invoke({"k": 1}, config={"tags": ["a"]})

    def b() -> None:
        assert started.wait(timeout=2)
        coalesced.invoke({"k": 1}, config={"tags": ["b"]})

    t1 = threading.Thread(target=a)
    t2 = threading.Thread(target=b)
    t1.start()
    t2.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls["n"] == 1


def test_separate_wrappers_independent_unless_shared_backend() -> None:
    calls = {"n": 0}
    gate = threading.Event()
    started = threading.Event()

    def slow(x: int) -> int:
        calls["n"] += 1
        started.set()
        gate.wait(timeout=2)
        return x

    r1 = RunnableLambda(slow).with_coalesce()
    r2 = RunnableLambda(slow).with_coalesce()

    t1 = threading.Thread(target=lambda: r1.invoke(1))
    t2 = threading.Thread(target=lambda: r2.invoke(1))
    t1.start()
    t2.start()
    time.sleep(0.1)
    gate.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls["n"] == 2

    calls["n"] = 0
    gate.clear()
    started.clear()
    backend = InMemoryCoalesceBackend()
    s1 = RunnableLambda(slow).with_coalesce(backend=backend)
    s2 = RunnableLambda(slow).with_coalesce(backend=backend)

    def run_s2() -> None:
        assert started.wait(timeout=2)
        s2.invoke(1)

    t1 = threading.Thread(target=lambda: s1.invoke(1))
    t2 = threading.Thread(target=run_s2)
    t1.start()
    t2.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    gate.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls["n"] == 1


def test_batch_preserves_order_and_coalesces() -> None:
    calls = {"n": 0}
    lock = threading.Lock()

    def fn(x: int) -> int:
        with lock:
            calls["n"] += 1
        # Hold long enough that duplicate batch items register as joiners.
        time.sleep(0.15)
        return x * 10

    coalesced = RunnableLambda(fn).with_coalesce()
    out = coalesced.batch([1, 2, 1])
    assert out == [10, 20, 10]
    assert calls["n"] == 2


def test_batch_as_completed_yields_duplicates_consecutively() -> None:
    def fn(x: int) -> int:
        time.sleep(0.05 if x == 2 else 0.01)
        return x

    coalesced = RunnableLambda(fn).with_coalesce()
    results = list(coalesced.batch_as_completed([1, 2, 1]))
    # Indices for input 1 must appear consecutively.
    positions = [i for i, (idx, _) in enumerate(results) if idx in {0, 2}]
    assert len(positions) == 2
    assert positions == [positions[0], positions[0] + 1]
    by_idx = dict(results)
    assert by_idx[0] == 1
    assert by_idx[2] == 1
    assert by_idx[1] == 2


@pytest.mark.asyncio
async def test_stream_joiners_replay_from_beginning() -> None:
    release_chunk = asyncio.Event()
    started = asyncio.Event()
    calls = {"n": 0}

    async def agen(x: str) -> AsyncIterator[str]:
        calls["n"] += 1
        started.set()
        yield x + "a"
        await release_chunk.wait()
        yield x + "b"

    coalesced = RunnableLambda(agen).with_coalesce()

    async def collect() -> list[str]:
        return [c async for c in coalesced.astream("z")]

    t1 = asyncio.create_task(collect())
    await started.wait()
    await asyncio.sleep(0.05)
    t2 = asyncio.create_task(collect())
    await asyncio.sleep(0.05)
    release_chunk.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert r1 == ["za", "zb"]
    assert r2 == ["za", "zb"]
    assert calls["n"] == 1


def test_sync_stream_coalesce() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def gen(x: str) -> Iterator[str]:
        calls["n"] += 1
        started.set()
        yield x + "1"
        release.wait(timeout=2)
        yield x + "2"

    coalesced = RunnableLambda(gen).with_coalesce()
    results: list[list[str]] = []

    def worker() -> None:
        results.append(list(coalesced.stream("q")))

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert results == [["q1", "q2"]] * 3
    assert calls["n"] == 1


def test_joined_callers_fire_callbacks() -> None:
    started = threading.Event()
    release = threading.Event()

    def slow(x: int) -> int:
        started.set()
        release.wait(timeout=2)
        return x

    coalesced = RunnableLambda(slow).with_coalesce()
    handlers = [_CountingHandler(), _CountingHandler()]

    def worker(h: _CountingHandler) -> None:
        coalesced.invoke(1, config={"callbacks": [h]})

    threads = [
        threading.Thread(target=worker, args=(handlers[0],)),
        threading.Thread(target=worker, args=(handlers[1],)),
    ]
    threads[0].start()
    assert started.wait(timeout=2)
    threads[1].start()
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert handlers[0].starts == 1
    assert handlers[0].ends == 1
    assert handlers[1].starts == 1
    assert handlers[1].ends == 1


def test_coalesce_clear_cancels_waiters() -> None:
    started = threading.Event()
    release = threading.Event()

    def slow(x: int) -> int:
        started.set()
        release.wait(timeout=5)
        return x

    coalesced = RunnableLambda(slow).with_coalesce()
    errors: list[BaseException] = []

    def leader() -> None:
        try:
            coalesced.invoke(1)
        except BaseException as e:
            errors.append(e)

    def joiner() -> None:
        assert started.wait(timeout=2)
        try:
            coalesced.invoke(1)
        except BaseException as e:
            errors.append(e)

    t1 = threading.Thread(target=leader)
    t2 = threading.Thread(target=joiner)
    t1.start()
    assert started.wait(timeout=2)
    t2.start()
    time.sleep(0.05)
    coalesced.coalesce_clear()
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert any(isinstance(e, asyncio.CancelledError) for e in errors)
    info = coalesced.coalesce_info()
    assert info == CoalesceStats(active=0, coalesced=0, total=0)


def test_error_propagates_to_joiners() -> None:
    started = threading.Event()
    release = threading.Event()

    def boom(x: int) -> int:
        started.set()
        release.wait(timeout=2)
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


def test_graph_delegation_transparent() -> None:
    inner = RunnableLambda(lambda x: x + 1).with_config(run_name="inner")
    coalesced = inner.with_coalesce()
    assert coalesced.get_graph().to_json() == inner.get_graph().to_json()


def test_transform_passes_through() -> None:
    calls = {"n": 0}

    def fn(x: int) -> int:
        calls["n"] += 1
        return x

    coalesced = RunnableLambda(fn).with_coalesce()
    # transform is passthrough; each transform invocation hits the bound runnable.
    assert list(coalesced.transform(iter([1]))) == [1]
    assert list(coalesced.transform(iter([1]))) == [1]
    assert calls["n"] == 2


def test_invoke_and_ainvoke_share_backend_state() -> None:
    """Sync and async methods share in-flight state on one backend."""
    release = threading.Event()
    started = threading.Event()
    calls = {"n": 0}

    def slow(x: int) -> int:
        calls["n"] += 1
        started.set()
        release.wait(timeout=2)
        return x * 3

    coalesced = RunnableLambda(slow).with_coalesce()

    def run_sync() -> None:
        coalesced.invoke(2)

    t = threading.Thread(target=run_sync)
    t.start()
    assert started.wait(timeout=2)

    async def run_async() -> int:
        task = asyncio.create_task(coalesced.ainvoke(2))
        await asyncio.sleep(0.05)
        assert coalesced.coalesce_info().coalesced >= 1
        release.set()
        return await task

    result = asyncio.run(run_async())
    t.join(timeout=2)
    assert result == 6
    assert calls["n"] == 1


def test_backend_protocol_methods() -> None:
    backend: CoalesceBackend = InMemoryCoalesceBackend()
    assert backend.register("k") is True
    assert backend.is_active("k") is True
    assert backend.register("k") is False

    def complete_later() -> None:
        time.sleep(0.05)
        backend.complete("k", result=42)

    threading.Thread(target=complete_later).start()
    assert backend.join("k") == 42
    stats = backend.stats
    assert stats.total == 2
    assert stats.coalesced == 1
    assert stats.active == 0


@pytest.mark.asyncio
async def test_backend_async_join() -> None:
    backend = InMemoryCoalesceBackend()
    assert await backend.aregister("a")
    assert not await backend.aregister("a")

    async def complete_later() -> None:
        await asyncio.sleep(0.05)
        await backend.acomplete("a", result="ok")

    asyncio.create_task(complete_later())
    assert await backend.ajoin("a") == "ok"


def test_is_active_across_methods() -> None:
    started = threading.Event()
    release = threading.Event()
    backend = InMemoryCoalesceBackend()

    def slow(x: int) -> int:
        started.set()
        release.wait(timeout=2)
        return x

    coalesced = RunnableLambda(slow).with_coalesce(backend=backend)
    key = make_coalesce_key(7)
    t = threading.Thread(target=lambda: coalesced.invoke(7))
    t.start()
    assert started.wait(timeout=2)
    assert backend.is_active(key)
    release.set()
    t.join(timeout=2)
    assert not backend.is_active(key)
