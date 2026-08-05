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
    RunnableLambda,
)
from langchain_core.runnables.coalesce import RunnableCoalesce, coalesce_key


class _CounterHandler(BaseCallbackHandler):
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
        **kwargs: Any,
    ) -> None:
        self.starts += 1

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self.ends += 1

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self.errors += 1


def test_coalesce_key_ignores_dict_key_order() -> None:
    assert coalesce_key({"a": 1, "b": 2}) == coalesce_key({"b": 2, "a": 1})


def test_exports() -> None:
    assert issubclass(InMemoryCoalesceBackend, CoalesceBackend)
    assert CoalesceStats(active=0, coalesced=0, total=0).total == 0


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

    runnable = RunnableLambda(slow).with_coalesce()
    results: list[int] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(runnable.invoke(1))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    # Give joiners time to register before releasing the leader.
    time.sleep(0.05)
    info = runnable.coalesce_info()
    assert info.active == 1
    assert info.total >= 2
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert not errors
    assert results == [2] * 5
    assert calls == 1
    assert runnable.coalesce_info().active == 0


def test_completed_execution_runs_fresh() -> None:
    calls = 0

    def fn(x: int) -> int:
        nonlocal calls
        calls += 1
        return x

    runnable = RunnableLambda(fn).with_coalesce()
    assert runnable.invoke(1) == 1
    assert runnable.invoke(1) == 1
    assert calls == 2


def test_config_and_kwargs_do_not_affect_key() -> None:
    release = threading.Event()
    entered = threading.Event()
    calls = 0
    lock = threading.Lock()

    def slow(x: dict[str, int]) -> int:
        nonlocal calls
        with lock:
            calls += 1
        entered.set()
        assert release.wait(timeout=2)
        return x["v"]

    runnable = RunnableLambda(slow).with_coalesce()
    results: list[int] = []

    def worker(tags: list[str]) -> None:
        results.append(runnable.invoke({"v": 1}, config={"tags": tags}))

    threads = [
        threading.Thread(target=worker, args=(["a"],)),
        threading.Thread(target=worker, args=(["b"],)),
        threading.Thread(target=worker, args=(["c"],)),
    ]
    for t in threads:
        t.start()
    assert entered.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 1
    assert results == [1, 1, 1]


def test_separate_wrappers_independent_unless_shared_backend() -> None:
    calls = 0
    lock = threading.Lock()
    release = threading.Event()
    entered = threading.Event()

    def slow(x: int) -> int:
        nonlocal calls
        with lock:
            calls += 1
        entered.set()
        assert release.wait(timeout=2)
        return x

    fn = RunnableLambda(slow)
    a = fn.with_coalesce()
    b = fn.with_coalesce()
    results: list[int] = []

    def wa() -> None:
        results.append(a.invoke(1))

    def wb() -> None:
        results.append(b.invoke(1))

    threads = [threading.Thread(target=wa), threading.Thread(target=wb)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 2

    calls = 0
    release = threading.Event()
    entered = threading.Event()
    backend = InMemoryCoalesceBackend()

    def slow2(x: int) -> int:
        nonlocal calls
        with lock:
            calls += 1
        entered.set()
        assert release.wait(timeout=2)
        return x

    fn2 = RunnableLambda(slow2)
    c = fn2.with_coalesce(backend=backend)
    d = fn2.with_coalesce(backend=backend)
    results.clear()

    def wc() -> None:
        results.append(c.invoke(7))

    def wd() -> None:
        results.append(d.invoke(7))

    threads = [threading.Thread(target=wc), threading.Thread(target=wd)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 1
    assert sorted(results) == [7, 7]


@pytest.mark.asyncio
async def test_async_invoke_coalesces() -> None:
    calls = 0
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def slow(x: int) -> int:
        nonlocal calls
        calls += 1
        entered.set()
        await gate.wait()
        return x * 2

    runnable = RunnableLambda(slow).with_coalesce()
    task1 = asyncio.create_task(runnable.ainvoke(3))
    await entered.wait()
    task2 = asyncio.create_task(runnable.ainvoke(3))
    await asyncio.sleep(0.05)
    assert runnable.coalesce_info().coalesced >= 1
    gate.set()
    assert await asyncio.gather(task1, task2) == [6, 6]
    assert calls == 1


@pytest.mark.asyncio
async def test_sync_and_async_share_backend() -> None:
    calls = 0
    release = threading.Event()
    entered = threading.Event()

    def slow(x: int) -> int:
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=2)
        return x + 10

    runnable = RunnableLambda(slow).with_coalesce()

    async def joiner() -> int:
        await asyncio.to_thread(entered.wait, 2)
        return await runnable.ainvoke(1)

    leader = asyncio.create_task(asyncio.to_thread(runnable.invoke, 1))
    join_task = asyncio.create_task(joiner())
    await asyncio.to_thread(entered.wait, 2)
    await asyncio.sleep(0.05)
    release.set()
    assert await asyncio.gather(leader, join_task) == [11, 11]
    assert calls == 1


def test_stream_joiners_replay_chunks() -> None:
    calls = 0
    release = threading.Event()
    started = threading.Event()

    def gen(x: str) -> Iterator[str]:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        yield "a"
        yield "b"
        yield x

    runnable = RunnableLambda(gen).with_coalesce()
    out1: list[str] = []
    out2: list[str] = []

    def leader() -> None:
        out1.extend(runnable.stream("z"))

    def joiner() -> None:
        assert started.wait(timeout=2)
        out2.extend(runnable.stream("z"))

    t1 = threading.Thread(target=leader)
    t2 = threading.Thread(target=joiner)
    t1.start()
    assert started.wait(timeout=2)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls == 1
    assert out1 == ["a", "b", "z"]
    assert out2 == ["a", "b", "z"]


@pytest.mark.asyncio
async def test_astream_joiners_replay_chunks() -> None:
    calls = 0
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def gen(x: str) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        entered.set()
        await gate.wait()
        yield "x"
        yield x

    runnable = RunnableLambda(gen).with_coalesce()

    async def collect() -> list[str]:
        return [c async for c in runnable.astream("y")]

    t1 = asyncio.create_task(collect())
    await entered.wait()
    t2 = asyncio.create_task(collect())
    await asyncio.sleep(0.05)
    gate.set()
    assert await asyncio.gather(t1, t2) == [["x", "y"], ["x", "y"]]
    assert calls == 1


def test_batch_coalesces_per_item_preserves_order() -> None:
    calls: dict[int, int] = {}
    lock = threading.Lock()

    def fn(x: int) -> int:
        with lock:
            calls[x] = calls.get(x, 0) + 1
            time.sleep(0.02)
        return x * 10

    runnable = RunnableLambda(fn).with_coalesce()
    assert runnable.batch([1, 2, 1, 3, 2]) == [10, 20, 10, 30, 20]
    assert calls == {1: 1, 2: 1, 3: 1}


def test_batch_as_completed_yields_duplicates_consecutively() -> None:
    barrier = threading.Barrier(2)
    finish_a = threading.Event()
    finish_b = threading.Event()

    def fn(x: str) -> str:
        if x == "a":
            barrier.wait(timeout=2)
            assert finish_a.wait(timeout=2)
        else:
            barrier.wait(timeout=2)
            assert finish_b.wait(timeout=2)
        return x.upper()

    runnable = RunnableLambda(fn).with_coalesce()
    results: list[tuple[int, str]] = []

    def run() -> None:
        results.extend(list(runnable.batch_as_completed(["a", "b", "a"])))

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.05)
    # Complete `a` first so both `a` indices should be yielded together.
    finish_a.set()
    time.sleep(0.05)
    finish_b.set()
    t.join(timeout=2)
    assert len(results) == 3
    # Find the two "A" yields; they must be consecutive.
    a_positions = [i for i, (_idx, value) in enumerate(results) if value == "A"]
    assert len(a_positions) == 2
    assert a_positions[1] == a_positions[0] + 1
    assert {idx for idx, value in results if value == "A"} == {0, 2}


@pytest.mark.asyncio
async def test_abatch_as_completed_yields_duplicates_consecutively() -> None:
    a_gate = asyncio.Event()
    b_gate = asyncio.Event()
    entered = {"a": 0, "b": 0}

    async def fn(x: str) -> str:
        entered[x] += 1
        if x == "a":
            await a_gate.wait()
        else:
            await b_gate.wait()
        return x.upper()

    runnable = RunnableLambda(fn).with_coalesce()
    task = asyncio.create_task(
        _collect_abatch_as_completed(runnable, ["a", "b", "a"])
    )
    await asyncio.sleep(0.05)
    a_gate.set()
    await asyncio.sleep(0.05)
    b_gate.set()
    results = await task
    a_positions = [i for i, (_idx, value) in enumerate(results) if value == "A"]
    assert a_positions[1] == a_positions[0] + 1
    assert entered == {"a": 1, "b": 1}


async def _collect_abatch_as_completed(
    runnable: Any, inputs: list[str]
) -> list[tuple[int, str]]:
    return [item async for item in runnable.abatch_as_completed(inputs)]


def test_joined_callers_fire_callbacks() -> None:
    release = threading.Event()
    started = threading.Event()

    def slow(x: int) -> int:
        started.set()
        assert release.wait(timeout=2)
        return x

    runnable = RunnableLambda(slow).with_coalesce()
    h1 = _CounterHandler()
    h2 = _CounterHandler()

    def w1() -> None:
        runnable.invoke(1, config={"callbacks": [h1]})

    def w2() -> None:
        assert started.wait(timeout=2)
        runnable.invoke(1, config={"callbacks": [h2]})

    t1 = threading.Thread(target=w1)
    t2 = threading.Thread(target=w2)
    t1.start()
    assert started.wait(timeout=2)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert h1.starts == 1 and h1.ends == 1
    assert h2.starts == 1 and h2.ends == 1


def test_transform_and_events_pass_through() -> None:
    calls = 0

    def fn(x: int) -> int:
        nonlocal calls
        calls += 1
        return x + 1

    runnable = RunnableLambda(fn).with_coalesce()
    assert list(runnable.transform(iter([1, 2]))) == [2, 3]
    # transform is pass-through without coalescing across items via invoke path
    assert calls == 2


@pytest.mark.asyncio
async def test_astream_events_pass_through() -> None:
    runnable = RunnableLambda(lambda x: x + 1).with_coalesce()
    events = [
        event
        async for event in runnable.astream_events(1, version="v2")
    ]
    assert any(e["event"] == "on_chain_end" for e in events)


def test_graph_delegation_transparent() -> None:
    inner = RunnableLambda(lambda x: x + 1).with_config(run_name="inner")
    wrapped = inner.with_coalesce()
    assert wrapped.get_graph().to_json() == inner.get_graph().to_json()


def test_coalesce_clear_cancels_waiters_and_resets_stats() -> None:
    backend = InMemoryCoalesceBackend()
    runnable = RunnableLambda(lambda x: x).with_coalesce(backend=backend)
    errors: list[BaseException] = []

    assert backend.register("k") is True
    assert backend.stats.active == 1

    def wait_join() -> None:
        # register+join must share the same context.
        assert backend.register("k") is False
        try:
            backend.join("k")
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=wait_join)
    t.start()
    time.sleep(0.05)
    assert backend.stats.coalesced == 1
    assert backend.stats.total == 2
    runnable.coalesce_clear()
    t.join(timeout=2)
    assert len(errors) == 1
    assert isinstance(errors[0], asyncio.CancelledError)
    assert runnable.coalesce_info() == CoalesceStats(active=0, coalesced=0, total=0)


@pytest.mark.asyncio
async def test_coalesce_clear_cancels_async_waiters() -> None:
    backend = InMemoryCoalesceBackend()
    assert await backend.aregister("k")

    async def waiter() -> None:
        assert await backend.aregister("k") is False
        await backend.ajoin("k")

    task = asyncio.create_task(waiter())
    await asyncio.sleep(0.05)
    backend.clear()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert backend.stats == CoalesceStats(active=0, coalesced=0, total=0)


def test_error_propagates_to_joiners() -> None:
    release = threading.Event()
    started = threading.Event()

    def boom(x: int) -> int:
        started.set()
        assert release.wait(timeout=2)
        msg = "nope"
        raise ValueError(msg)

    runnable = RunnableLambda(boom).with_coalesce()
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            runnable.invoke(1)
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


def test_runnable_coalesce_type() -> None:
    runnable = RunnableLambda(lambda x: x).with_coalesce()
    assert isinstance(runnable, RunnableCoalesce)
