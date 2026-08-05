"""Unit tests for `Runnable.with_coalesce` request coalescing."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING

import pytest

from langchain_core import runnables as runnables_mod
from langchain_core.runnables import (
    CoalesceBackend,
    CoalesceStats,
    InMemoryCoalesceBackend,
    RunnableLambda,
)
from langchain_core.runnables.coalesce import _coalesce_key
from tests.unit_tests.fake.callbacks import FakeCallbackHandler

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


def test_exports() -> None:
    assert set(runnables_mod.__all__) >= {
        "CoalesceBackend",
        "CoalesceStats",
        "InMemoryCoalesceBackend",
    }
    assert "RunnableCoalesce" not in runnables_mod.__all__
    assert runnables_mod.CoalesceBackend is CoalesceBackend
    assert runnables_mod.CoalesceStats is CoalesceStats
    assert runnables_mod.InMemoryCoalesceBackend is InMemoryCoalesceBackend


def test_coalesce_key_ignores_dict_ordering() -> None:
    assert _coalesce_key({"b": 1, "a": 2}) == _coalesce_key({"a": 2, "b": 1})


def test_concurrent_invoke_coalesces() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = 0
    lock = threading.Lock()

    def slow(x: str) -> str:
        nonlocal calls
        with lock:
            calls += 1
        started.set()
        assert release.wait(timeout=2)
        return f"out:{x}"

    runnable = RunnableLambda(slow).with_coalesce()
    results: list[str] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(runnable.invoke("same"))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    # Give joiners time to register.
    time.sleep(0.05)
    info = runnable.coalesce_info()
    assert info.active == 1
    assert info.total == 5
    assert info.coalesced == 4
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert not errors
    assert results == ["out:same"] * 5
    assert calls == 1
    assert runnable.coalesce_info().active == 0


def test_config_and_kwargs_do_not_affect_key() -> None:
    calls = 0
    entered = threading.Event()
    release = threading.Event()

    def slow(x: str) -> str:
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=2)
        return x

    runnable = RunnableLambda(slow).with_coalesce()
    results: list[str] = []

    def a() -> None:
        results.append(runnable.invoke("x", config={"tags": ["a"]}))

    def b() -> None:
        assert entered.wait(timeout=2)
        results.append(runnable.invoke("x", config={"tags": ["b"]}))

    t1 = threading.Thread(target=a)
    t2 = threading.Thread(target=b)
    t1.start()
    t2.start()
    assert entered.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls == 1
    assert results == ["x", "x"]


def test_next_call_after_complete_runs_fresh() -> None:
    calls = 0

    def fn(x: int) -> int:
        nonlocal calls
        calls += 1
        return x + 1

    runnable = RunnableLambda(fn).with_coalesce()
    assert runnable.invoke(1) == 2
    assert runnable.invoke(1) == 2
    assert calls == 2


@pytest.mark.asyncio
async def test_async_ainvoke_coalesces() -> None:
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(x: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return f"a:{x}"

    runnable = RunnableLambda(slow).with_coalesce()
    task1 = asyncio.create_task(runnable.ainvoke("k"))
    await started.wait()
    task2 = asyncio.create_task(runnable.ainvoke("k"))
    await asyncio.sleep(0.05)
    assert runnable.coalesce_info().coalesced >= 1
    release.set()
    results = await asyncio.gather(task1, task2)
    assert results == ["a:k", "a:k"]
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

    runnable = RunnableLambda(gen).with_coalesce()
    leader_chunks: list[str] = []
    joiner_chunks: list[str] = []

    def lead() -> None:
        leader_chunks.extend(runnable.stream("z"))

    def join() -> None:
        assert started.wait(timeout=2)
        joiner_chunks.extend(runnable.stream("z"))

    t1 = threading.Thread(target=lead)
    t2 = threading.Thread(target=join)
    t1.start()
    assert started.wait(timeout=2)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls == 1
    assert leader_chunks == ["a", "b", "z"]
    assert joiner_chunks == ["a", "b", "z"]


@pytest.mark.asyncio
async def test_astream_joiners_replay_chunks() -> None:
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def gen(_x: str) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        yield "1"
        yield "2"

    runnable = RunnableLambda(gen).with_coalesce()

    async def collect() -> list[str]:
        return [c async for c in runnable.astream("x")]

    t1 = asyncio.create_task(collect())
    await started.wait()
    t2 = asyncio.create_task(collect())
    await asyncio.sleep(0.05)
    release.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert calls == 1
    assert r1 == ["1", "2"]
    assert r2 == ["1", "2"]


def test_batch_coalesces_per_item_preserves_order() -> None:
    calls: dict[str, int] = {}
    lock = threading.Lock()
    gate = threading.Event()
    entered = threading.Event()

    def fn(x: str) -> str:
        with lock:
            calls[x] = calls.get(x, 0) + 1
        if x == "a":
            entered.set()
            assert gate.wait(timeout=2)
        return x.upper()

    runnable = RunnableLambda(fn).with_coalesce()

    result_holder: list[list[str]] = []

    def run_batch() -> None:
        result_holder.append(runnable.batch(["a", "b", "a"]))

    t = threading.Thread(target=run_batch)
    t.start()
    assert entered.wait(timeout=2)
    time.sleep(0.05)
    # While "a" is in flight, only one execution should have started for "a".
    assert calls.get("a") == 1
    gate.set()
    t.join(timeout=2)
    assert result_holder[0] == ["A", "B", "A"]
    assert calls["a"] == 1
    assert calls["b"] == 1


def test_batch_as_completed_yields_duplicates_consecutively() -> None:
    release: dict[str, threading.Event] = {
        "slow": threading.Event(),
        "fast": threading.Event(),
    }
    started_slow = threading.Event()

    def fn(x: str) -> str:
        if x == "slow":
            started_slow.set()
            assert release["slow"].wait(timeout=2)
        else:
            assert release["fast"].wait(timeout=2)
        return x

    runnable = RunnableLambda(fn).with_coalesce()
    results: list[tuple[int, str]] = []

    def run() -> None:
        results.extend(
            list(runnable.batch_as_completed(["slow", "fast", "slow", "slow"]))
        )

    t = threading.Thread(target=run)
    t.start()
    assert started_slow.wait(timeout=2)
    time.sleep(0.05)
    release["fast"].set()
    time.sleep(0.05)
    release["slow"].set()
    t.join(timeout=2)

    # Find the block of slow results — they must be consecutive.
    slow_indices = [i for i, (_idx, val) in enumerate(results) if val == "slow"]
    assert len(slow_indices) == 3
    assert slow_indices[-1] - slow_indices[0] == 2
    assert {idx for idx, val in results if val == "slow"} == {0, 2, 3}


def test_joined_callers_fire_chain_callbacks() -> None:
    started = threading.Event()
    release = threading.Event()

    def slow(x: str) -> str:
        started.set()
        assert release.wait(timeout=2)
        return x

    handler = FakeCallbackHandler()
    runnable = RunnableLambda(slow).with_coalesce()

    def worker() -> None:
        runnable.invoke("v", config={"callbacks": [handler]})

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    # Each caller (leader + joiners) gets chain start/end on the coalesce wrapper
    # and the bound lambda also emits start/end for the leader only.
    assert handler.chain_starts >= 3
    assert handler.chain_ends >= 3


def test_transform_passes_through() -> None:
    calls = 0

    def fn(x: str) -> str:
        nonlocal calls
        calls += 1
        return x

    runnable = RunnableLambda(fn).with_coalesce()
    out = list(runnable.transform(iter(["a"])))
    assert out == ["a"]
    assert calls == 1


@pytest.mark.asyncio
async def test_astream_events_pass_through() -> None:
    runnable = RunnableLambda(lambda x: x).with_coalesce()
    events = [e async for e in runnable.astream_events("hi", version="v2")]
    assert any(e["event"] == "on_chain_start" for e in events)
    assert any(e["event"] == "on_chain_end" for e in events)


def test_graph_delegation_transparent() -> None:
    inner = RunnableLambda(lambda x: x + 1)
    coalesced = inner.with_coalesce()
    assert coalesced.get_graph().to_json() == inner.get_graph().to_json()


def test_separate_wrappers_independent_unless_shared_backend() -> None:
    calls = 0
    started = threading.Barrier(2)
    release = threading.Event()

    def slow(x: str) -> str:
        nonlocal calls
        calls += 1
        started.wait(timeout=2)
        assert release.wait(timeout=2)
        return x

    base = RunnableLambda(slow)
    a = base.with_coalesce()
    b = base.with_coalesce()

    t1 = threading.Thread(target=lambda: a.invoke("x"))
    t2 = threading.Thread(target=lambda: b.invoke("x"))
    t1.start()
    t2.start()
    time.sleep(0.1)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls == 2

    # Shared backend coalesces across wrappers.
    calls = 0
    release.clear()
    entered = threading.Event()
    shared = InMemoryCoalesceBackend()

    def slow2(x: str) -> str:
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=2)
        return x

    base2 = RunnableLambda(slow2)
    c = base2.with_coalesce(backend=shared)
    d = base2.with_coalesce(backend=shared)
    t3 = threading.Thread(target=lambda: c.invoke("y"))
    t4 = threading.Thread(target=lambda: d.invoke("y"))
    t3.start()
    t4.start()
    assert entered.wait(timeout=2)
    time.sleep(0.05)
    assert calls == 1
    release.set()
    t3.join(timeout=2)
    t4.join(timeout=2)
    assert calls == 1


def test_coalesce_clear_cancels_waiters() -> None:
    started = threading.Event()
    # Leader never completes until we clear.
    block = threading.Event()

    def slow(x: str) -> str:
        started.set()
        block.wait(timeout=5)
        return x

    runnable = RunnableLambda(slow).with_coalesce()
    errors: list[BaseException] = []

    def joiner() -> None:
        assert started.wait(timeout=2)
        try:
            runnable.invoke("x")
        except BaseException as e:
            errors.append(e)

    leader = threading.Thread(target=lambda: runnable.invoke("x"))
    join_t = threading.Thread(target=joiner)
    leader.start()
    assert started.wait(timeout=2)
    join_t.start()
    time.sleep(0.05)
    runnable.coalesce_clear()
    join_t.join(timeout=2)
    block.set()
    leader.join(timeout=2)
    assert any(isinstance(e, asyncio.CancelledError) for e in errors)
    info = runnable.coalesce_info()
    assert info.total == 0
    assert info.coalesced == 0
    assert info.active == 0


def test_error_propagates_to_joiners() -> None:
    started = threading.Event()
    release = threading.Event()

    def boom(_x: str) -> str:
        started.set()
        assert release.wait(timeout=2)
        msg = "nope"
        raise ValueError(msg)

    runnable = RunnableLambda(boom).with_coalesce()
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            runnable.invoke("x")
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


def test_shared_backend_across_invoke_and_stream() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def slow(x: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        return f"v:{x}"

    runnable = RunnableLambda(slow).with_coalesce()

    invoke_result: list[str] = []
    stream_result: list[str] = []

    def do_invoke() -> None:
        invoke_result.append(runnable.invoke("same"))

    def do_stream() -> None:
        assert started.wait(timeout=2)
        stream_result.extend(runnable.stream("same"))

    t1 = threading.Thread(target=do_invoke)
    t2 = threading.Thread(target=do_stream)
    t1.start()
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls == 1
    assert invoke_result == ["v:same"]
    assert stream_result == ["v:same"]


def test_inmemory_backend_is_thread_safe_stats() -> None:
    backend = InMemoryCoalesceBackend()
    assert backend.stats == CoalesceStats(active=0, coalesced=0, total=0)
    assert backend.register("k") is True
    assert backend.is_active("k")
    assert backend.register("k") is False
    assert backend.stats == CoalesceStats(active=1, coalesced=1, total=2)
    backend.complete("k", result=42)
    assert backend.join("k") == 42
    assert not backend.is_active("k")
    assert backend.stats.active == 0


@pytest.mark.asyncio
async def test_abatch_as_completed_consecutive_duplicates() -> None:
    release = asyncio.Event()
    started = asyncio.Event()
    calls = 0

    async def slow(x: str) -> str:
        nonlocal calls
        if x == "a":
            calls += 1
            started.set()
            await release.wait()
        return x

    runnable = RunnableLambda(slow).with_coalesce()

    async def run() -> list[tuple[int, str]]:
        return [item async for item in runnable.abatch_as_completed(["a", "b", "a"])]

    task = asyncio.create_task(run())
    await started.wait()
    await asyncio.sleep(0.05)
    release.set()
    results = await task
    a_pos = [i for i, (_idx, val) in enumerate(results) if val == "a"]
    assert len(a_pos) == 2
    assert a_pos[1] == a_pos[0] + 1
    assert calls == 1
