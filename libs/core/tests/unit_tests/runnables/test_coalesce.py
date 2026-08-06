"""Unit tests for Runnable request coalescing."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest

from langchain_core import runnables
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import (
    CoalesceBackend,
    CoalesceStats,
    InMemoryCoalesceBackend,
    RunnableLambda,
)
from langchain_core.runnables.coalesce import _coalesce_key

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


class _ChainTracker(BaseCallbackHandler):
    """Track chain start/end callbacks."""

    def __init__(self) -> None:
        self.starts = 0
        self.ends = 0
        self.errors = 0
        self.lock = threading.Lock()

    def on_chain_start(self, *_args: Any, **_kwargs: Any) -> None:
        with self.lock:
            self.starts += 1

    def on_chain_end(self, *_args: Any, **_kwargs: Any) -> None:
        with self.lock:
            self.ends += 1

    def on_chain_error(self, *_args: Any, **_kwargs: Any) -> None:
        with self.lock:
            self.errors += 1


def test_exports() -> None:
    """Only coalesce public types are exported from runnables."""
    assert runnables.CoalesceBackend is CoalesceBackend
    assert runnables.CoalesceStats is CoalesceStats
    assert runnables.InMemoryCoalesceBackend is InMemoryCoalesceBackend
    assert not hasattr(runnables, "RunnableCoalesce")


def test_coalesce_key_ignores_dict_order() -> None:
    """Dictionary key ordering must not affect the coalesce key."""
    assert _coalesce_key({"a": 1, "b": 2}) == _coalesce_key({"b": 2, "a": 1})


def test_coalesce_key_ignores_config_and_kwargs() -> None:
    """Key is input-only; config/kwargs are not part of key construction."""
    assert _coalesce_key("hello") == _coalesce_key("hello")
    assert _coalesce_key("hello") != _coalesce_key("world")


def test_concurrent_identical_invoke_coalesces() -> None:
    """Concurrent identical sync invokes share one execution."""
    started = threading.Event()
    release = threading.Event()
    calls = 0
    lock = threading.Lock()

    def work(x: str) -> str:
        nonlocal calls
        with lock:
            calls += 1
        started.set()
        assert release.wait(timeout=2)
        return x.upper()

    coalesced = RunnableLambda(work).with_coalesce()
    results: list[str] = []
    errors: list[BaseException] = []

    def runner() -> None:
        try:
            results.append(coalesced.invoke("hi"))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=runner) for _ in range(5)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    # Give joiners time to register
    time.sleep(0.05)
    info = coalesced.coalesce_info()  # type: ignore[attr-defined]
    assert info.active == 1
    assert info.total == 5
    assert info.coalesced == 4
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert not errors
    assert results == ["HI"] * 5
    assert calls == 1
    assert coalesced.coalesce_info().active == 0  # type: ignore[attr-defined]


def test_subsequent_call_runs_fresh() -> None:
    """After completion, the next call with the same input runs again."""
    calls = 0

    def work(x: str) -> str:
        nonlocal calls
        calls += 1
        return f"{x}-{calls}"

    coalesced = RunnableLambda(work).with_coalesce()
    assert coalesced.invoke("a") == "a-1"
    assert coalesced.invoke("a") == "a-2"
    assert calls == 2


def test_separate_wrappers_independent_unless_shared_backend() -> None:
    """Separate wrappers coalesce independently unless they share a backend."""
    calls = 0
    lock = threading.Lock()
    barrier = threading.Barrier(2)
    release = threading.Event()

    def work(x: str) -> str:
        nonlocal calls
        with lock:
            calls += 1
        barrier.wait(timeout=2)
        assert release.wait(timeout=2)
        return x

    runnable = RunnableLambda(work)
    a = runnable.with_coalesce()
    b = runnable.with_coalesce()

    t1 = threading.Thread(target=lambda: a.invoke("x"))
    t2 = threading.Thread(target=lambda: b.invoke("x"))
    t1.start()
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls == 2

    calls = 0
    release.clear()
    backend = InMemoryCoalesceBackend()
    started2 = threading.Event()
    gate = threading.Event()

    def work2(x: str) -> str:
        nonlocal calls
        with lock:
            calls += 1
        started2.set()
        assert gate.wait(timeout=2)
        return x

    runnable2 = RunnableLambda(work2)
    c = runnable2.with_coalesce(backend=backend)
    d = runnable2.with_coalesce(backend=backend)
    results: list[str] = []

    t3 = threading.Thread(target=lambda: results.append(c.invoke("y")))
    t4 = threading.Thread(target=lambda: results.append(d.invoke("y")))
    t3.start()
    t4.start()
    assert started2.wait(timeout=2)
    time.sleep(0.05)
    assert backend.stats.coalesced == 1
    gate.set()
    t3.join(timeout=2)
    t4.join(timeout=2)
    assert calls == 1
    assert results == ["y", "y"]


@pytest.mark.asyncio
async def test_async_invoke_coalesces() -> None:
    """Concurrent identical async invokes share one execution."""
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def work(x: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return x.upper()

    coalesced = RunnableLambda(work).with_coalesce()
    task1 = asyncio.create_task(coalesced.ainvoke("hi"))
    await started.wait()
    task2 = asyncio.create_task(coalesced.ainvoke("hi"))
    await asyncio.sleep(0.05)
    assert coalesced.coalesce_info().coalesced == 1  # type: ignore[attr-defined]
    release.set()
    assert await task1 == "HI"
    assert await task2 == "HI"
    assert calls == 1


@pytest.mark.asyncio
async def test_sync_and_async_share_backend_state() -> None:
    """Sync and async methods share in-flight state via one backend."""
    calls = 0
    started = threading.Event()
    release = threading.Event()

    def work(x: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        return x.upper()

    coalesced = RunnableLambda(work).with_coalesce()

    def sync_call() -> str:
        return coalesced.invoke("z")

    loop = asyncio.get_running_loop()
    sync_fut = loop.run_in_executor(None, sync_call)
    assert await asyncio.to_thread(started.wait, 2)
    async_task = asyncio.create_task(coalesced.ainvoke("z"))
    await asyncio.sleep(0.05)
    assert coalesced.coalesce_info().total >= 2  # type: ignore[attr-defined]
    assert coalesced.coalesce_info().coalesced >= 1  # type: ignore[attr-defined]
    release.set()
    assert await sync_fut == "Z"
    assert await async_task == "Z"
    assert calls == 1


def test_stream_joiners_replay_chunks() -> None:
    """Stream joiners replay all chunks from the beginning."""
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def gen(x: str) -> Iterator[str]:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        yield from (x, x.upper(), x + "!")

    coalesced = RunnableLambda(gen).with_coalesce()
    collected: list[list[str]] = []

    def runner() -> None:
        collected.append(list(coalesced.stream("ab")))

    threads = [threading.Thread(target=runner) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 1
    assert collected == [["ab", "AB", "ab!"]] * 3


@pytest.mark.asyncio
async def test_astream_joiners_replay_chunks() -> None:
    """Async stream joiners replay all chunks from the beginning."""
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def gen(x: str) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        for chunk in (x, x.upper()):
            yield chunk

    coalesced = RunnableLambda(gen).with_coalesce()
    t1 = asyncio.create_task(_collect_astream(coalesced, "xy"))
    await started.wait()
    t2 = asyncio.create_task(_collect_astream(coalesced, "xy"))
    await asyncio.sleep(0.05)
    release.set()
    assert await t1 == ["xy", "XY"]
    assert await t2 == ["xy", "XY"]
    assert calls == 1


async def _collect_astream(runnable: Any, value: str) -> list[str]:
    return [chunk async for chunk in runnable.astream(value)]


def test_batch_coalesces_per_item_preserves_order() -> None:
    """Batch coalesces duplicate items and preserves positional order."""
    calls: dict[str, int] = {}
    lock = threading.Lock()

    def work(x: str) -> str:
        with lock:
            calls[x] = calls.get(x, 0) + 1
        time.sleep(0.05)
        return x.upper()

    coalesced = RunnableLambda(work).with_coalesce()
    assert coalesced.batch(["a", "b", "a"]) == ["A", "B", "A"]
    assert calls["a"] == 1
    assert calls["b"] == 1


def test_batch_as_completed_yields_duplicates_consecutively() -> None:
    """Batch-as-completed yields coalesced duplicates consecutively."""
    release_b = threading.Event()
    started_a = threading.Event()

    def work(x: str) -> str:
        if x == "a":
            started_a.set()
            time.sleep(0.05)
            return "A"
        assert release_b.wait(timeout=2)
        return "B"

    coalesced = RunnableLambda(work).with_coalesce()
    results: list[tuple[int, str]] = []

    def consume() -> None:
        for item in coalesced.batch_as_completed(["a", "b", "a"]):
            results.append(item)
            if {entry[0] for entry in results} >= {0, 2}:
                release_b.set()

    t = threading.Thread(target=consume)
    t.start()
    assert started_a.wait(timeout=2)
    t.join(timeout=3)
    # The two "a" results must appear consecutively.
    a_positions = [i for i, (idx, _) in enumerate(results) if idx in (0, 2)]
    assert len(a_positions) == 2
    assert a_positions[1] == a_positions[0] + 1
    by_idx = dict(results)
    assert by_idx[0] == "A"
    assert by_idx[2] == "A"
    assert by_idx[1] == "B"


@pytest.mark.asyncio
async def test_abatch_as_completed_yields_duplicates_consecutively() -> None:
    """Async batch-as-completed yields coalesced duplicates consecutively."""
    release_b = asyncio.Event()
    started_a = asyncio.Event()

    async def work(x: str) -> str:
        if x == "a":
            started_a.set()
            await asyncio.sleep(0.05)
            return "A"
        await release_b.wait()
        return "B"

    coalesced = RunnableLambda(work).with_coalesce()
    results: list[tuple[int, str]] = []
    async for item in coalesced.abatch_as_completed(["a", "b", "a"]):
        results.append(item)
        if {idx for idx, _ in results} >= {0, 2}:
            release_b.set()

    a_positions = [i for i, (idx, _) in enumerate(results) if idx in (0, 2)]
    assert len(a_positions) == 2
    assert a_positions[1] == a_positions[0] + 1


def test_joined_callers_fire_callbacks() -> None:
    """Joined callers fire chain-start and chain-end callbacks."""
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def work(x: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    trackers = [_ChainTracker(), _ChainTracker()]

    def runner(tracker: _ChainTracker) -> None:
        coalesced.invoke("cb", config={"callbacks": [tracker]})

    threads = [
        threading.Thread(target=runner, args=(trackers[0],)),
        threading.Thread(target=runner, args=(trackers[1],)),
    ]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert calls == 1
    for tracker in trackers:
        assert tracker.starts >= 1
        assert tracker.ends >= 1
        assert tracker.errors == 0
    # Joined caller fires only the wrapper lifecycle (one start/end), while the
    # leader also sees the bound runnable's child callbacks.
    assert sorted(t.starts for t in trackers) == [1, 2]
    assert sorted(t.ends for t in trackers) == [1, 2]


def test_transform_and_events_pass_through() -> None:
    """Transform and event streaming bypass coalescing."""
    calls = 0

    def work(x: str) -> str:
        nonlocal calls
        calls += 1
        return x

    bound = RunnableLambda(work)
    coalesced = bound.with_coalesce()
    bound.transform = MagicMock(return_value=iter(["t"]))  # type: ignore[method-assign]
    assert list(coalesced.transform(iter(["x"]))) == ["t"]
    bound.transform.assert_called_once()
    assert calls == 0


@pytest.mark.asyncio
async def test_atransform_and_astream_events_pass_through() -> None:
    """Async transform and astream_events bypass coalescing."""

    async def work(x: str) -> str:
        return x

    bound = RunnableLambda(work)
    coalesced = bound.with_coalesce()

    async def fake_atransform(
        _input: AsyncIterator[str], _config: Any = None, **_kwargs: Any
    ) -> AsyncIterator[str]:
        yield "out"

    bound.atransform = fake_atransform  # type: ignore[method-assign]

    async def gen() -> AsyncIterator[str]:
        yield "in"

    assert [c async for c in coalesced.atransform(gen())] == ["out"]

    async def fake_events(
        _input: Any, _config: Any = None, **_kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        yield {"event": "on_chain_start"}

    bound.astream_events = fake_events  # type: ignore[method-assign]
    assert [e async for e in coalesced.astream_events("x")] == [
        {"event": "on_chain_start"}
    ]


def test_graph_delegation_transparent() -> None:
    """Graph delegation is transparent to the bound runnable."""
    runnable = RunnableLambda(lambda x: x + 1)
    coalesced = runnable.with_coalesce()
    assert coalesced.get_graph().to_json() == runnable.get_graph().to_json()


def test_coalesce_clear_cancels_waiters_and_resets_stats() -> None:
    """coalesce_clear cancels waiters and resets statistics."""
    started = threading.Event()
    release = threading.Event()

    def work(x: str) -> str:
        started.set()
        assert release.wait(timeout=2)
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    errors: list[BaseException] = []

    def leader() -> None:
        try:
            coalesced.invoke("clear-me")
        except BaseException as e:
            errors.append(e)

    def waiter() -> None:
        try:
            coalesced.invoke("clear-me")
        except BaseException as e:
            errors.append(e)

    t1 = threading.Thread(target=leader)
    t1.start()
    assert started.wait(timeout=2)
    t2 = threading.Thread(target=waiter)
    t2.start()
    time.sleep(0.05)
    assert coalesced.coalesce_info().active == 1  # type: ignore[attr-defined]
    assert coalesced.coalesce_info().coalesced == 1  # type: ignore[attr-defined]
    coalesced.coalesce_clear()  # type: ignore[attr-defined]
    release.set()
    t2.join(timeout=2)
    t1.join(timeout=2)
    assert any(isinstance(e, asyncio.CancelledError) for e in errors)
    info = coalesced.coalesce_info()  # type: ignore[attr-defined]
    assert info == CoalesceStats(active=0, coalesced=0, total=0)


@pytest.mark.asyncio
async def test_coalesce_clear_cancels_async_waiters() -> None:
    """Async waiters are cancelled with asyncio.CancelledError on clear."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def work(x: str) -> str:
        started.set()
        await release.wait()
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    leader = asyncio.create_task(coalesced.ainvoke("q"))
    await started.wait()
    waiter = asyncio.create_task(coalesced.ainvoke("q"))
    await asyncio.sleep(0.05)
    coalesced.coalesce_clear()  # type: ignore[attr-defined]
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    # Leader may still finish after release once clear removed the entry.
    with contextlib.suppress(asyncio.CancelledError):
        await leader


def test_error_propagates_to_joiners() -> None:
    """Errors from the leader propagate to joiners."""
    started = threading.Event()
    release = threading.Event()

    def work(_x: str) -> str:
        started.set()
        assert release.wait(timeout=2)
        msg = "boom"
        raise ValueError(msg)

    coalesced = RunnableLambda(work).with_coalesce()
    errors: list[BaseException] = []

    def runner() -> None:
        try:
            coalesced.invoke("err")
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=runner) for _ in range(3)]
    for t in threads:
        t.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=2)
    assert len(errors) == 3
    assert all(isinstance(e, ValueError) for e in errors)


def test_in_memory_backend_protocol_methods() -> None:
    """InMemoryCoalesceBackend implements the documented backend API."""
    backend: CoalesceBackend = InMemoryCoalesceBackend()
    assert backend.register("k") is True
    assert backend.is_active("k") is True
    assert backend.register("k") is False
    assert backend.stats == CoalesceStats(active=1, coalesced=1, total=2)

    def completer() -> None:
        time.sleep(0.05)
        backend.complete("k", result="ok")

    threading.Thread(target=completer).start()
    assert backend.join("k") == "ok"
    assert backend.is_active("k") is False
    assert backend.stats.active == 0


@pytest.mark.asyncio
async def test_in_memory_backend_async_methods() -> None:
    """Async backend methods coordinate an in-flight execution."""
    backend = InMemoryCoalesceBackend()
    assert await backend.aregister("k") is True
    assert await backend.ais_active("k") is True
    assert await backend.aregister("k") is False

    async def completer() -> None:
        await asyncio.sleep(0.05)
        await backend.acomplete("k", result=42)

    task = asyncio.create_task(completer())
    assert await backend.ajoin("k") == 42
    assert await backend.ais_active("k") is False
    await task


def test_different_inputs_do_not_coalesce() -> None:
    """Different inputs execute independently."""
    calls = 0
    lock = threading.Lock()

    def work(x: str) -> str:
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.05)
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    assert coalesced.batch(["a", "b"]) == ["a", "b"]
    assert calls == 2


def test_config_does_not_affect_coalesce_key() -> None:
    """Different configs still coalesce when inputs match."""
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def work(x: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=2)
        return x

    coalesced = RunnableLambda(work).with_coalesce()
    results: list[str] = []

    def r1() -> None:
        results.append(coalesced.invoke("same", config={"tags": ["a"]}))

    def r2() -> None:
        results.append(coalesced.invoke("same", config={"tags": ["b"]}))

    t1 = threading.Thread(target=r1)
    t2 = threading.Thread(target=r2)
    t1.start()
    t2.start()
    assert started.wait(timeout=2)
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert calls == 1
    assert results == ["same", "same"]
