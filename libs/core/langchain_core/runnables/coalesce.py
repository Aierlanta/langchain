"""Request coalescing for concurrent identical `Runnable` invocations.

When multiple callers invoke a `Runnable` with the same input concurrently,
coalescing ensures only one underlying execution runs and all callers receive
the result.
"""

from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
    overload,
)

from pydantic import Field
from typing_extensions import override

from langchain_core.load.dump import dumps
from langchain_core.runnables.base import Runnable, RunnableBindingBase
from langchain_core.runnables.config import (
    RunnableConfig,
    ensure_config,
    get_config_list,
    get_executor_for_config,
    patch_config,
)
from langchain_core.runnables.utils import Input, Output

if TYPE_CHECKING:
    from langchain_core.callbacks.manager import (
        AsyncCallbackManagerForChainRun,
        CallbackManagerForChainRun,
    )
    from langchain_core.runnables.schema import StreamEvent
    from langchain_core.tracers.log_stream import RunLog, RunLogPatch

_UNSET = object()


@dataclass(frozen=True)
class CoalesceStats:
    """Statistics for a coalesce backend.

    Attributes:
        active: Number of currently in-flight unique keys.
        coalesced: Number of callers that joined an in-flight execution.
        total: Total number of `register` / `aregister` calls.
    """

    active: int
    coalesced: int
    total: int


def make_coalesce_key(input_value: Any) -> str:
    """Build a coalescing key from an input value.

    Only the input value participates in the key. Configuration and kwargs are
    ignored. Dictionary key ordering does not affect the result.

    Args:
        input_value: The `Runnable` input to hash.

    Returns:
        A stable string key for coalescing.
    """
    try:
        return dumps(input_value, sort_keys=True)
    except Exception:
        return repr(input_value)


class CoalesceBackend(ABC):
    """Abstract backend coordinating in-flight request coalescing.

    Implementations must be safe for concurrent sync and async callers.
    """

    @abstractmethod
    def register(self, key: str) -> bool:
        """Register a caller for `key`.

        Args:
            key: Coalescing key.

        Returns:
            `True` if this caller is the leader and should execute.
            `False` if this caller should `join` an in-flight execution.
        """

    @abstractmethod
    def join(self, key: str) -> Any:
        """Wait for the in-flight execution for `key` and return its result.

        Args:
            key: Coalescing key previously passed to `register`.

        Returns:
            The leader's result.

        Raises:
            BaseException: The error raised by the leader, if any.
            asyncio.CancelledError: If coalescing was cleared while waiting.
        """

    @abstractmethod
    def complete(
        self,
        key: str,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Mark the in-flight execution for `key` as finished.

        After completion, the next `register` for `key` starts a fresh execution.

        Args:
            key: Coalescing key.
            result: Successful result to deliver to joiners.
            error: Error to raise in joiners.
        """

    @abstractmethod
    def is_active(self, key: str) -> bool:
        """Return whether `key` currently has an in-flight execution.

        Args:
            key: Coalescing key.

        Returns:
            `True` if an execution for `key` is in flight.
        """

    @property
    @abstractmethod
    def stats(self) -> CoalesceStats:
        """Return current coalescing statistics."""

    async def aregister(self, key: str) -> bool:
        """Async variant of `register`.

        Args:
            key: Coalescing key.

        Returns:
            `True` if this caller is the leader and should execute.
        """
        return self.register(key)

    async def ajoin(self, key: str) -> Any:
        """Async variant of `join`.

        Args:
            key: Coalescing key.

        Returns:
            The leader's result.
        """
        return await asyncio.to_thread(self.join, key)

    async def acomplete(
        self,
        key: str,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Async variant of `complete`.

        Args:
            key: Coalescing key.
            result: Successful result to deliver to joiners.
            error: Error to raise in joiners.
        """
        self.complete(key, result=result, error=error)

    async def ais_active(self, key: str) -> bool:
        """Async variant of `is_active`.

        Args:
            key: Coalescing key.

        Returns:
            `True` if an execution for `key` is in flight.
        """
        return self.is_active(key)


def _waiter_id() -> tuple[str, int]:
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    if task is not None:
        return ("task", id(task))
    return ("thread", threading.get_ident())


def _settle_future(
    fut: asyncio.Future[Any],
    *,
    result: Any = _UNSET,
    error: BaseException | None = None,
) -> None:
    if fut.done():
        return
    loop = fut.get_loop()

    def _set() -> None:
        if fut.done():
            return
        if error is not None:
            fut.set_exception(error)
        else:
            fut.set_result(None if result is _UNSET else result)

    loop.call_soon_threadsafe(_set)


@dataclass
class _InFlight:
    """Internal state for one in-flight coalesced execution."""

    event: threading.Event = field(default_factory=threading.Event)
    chunk_cond: threading.Condition = field(default_factory=threading.Condition)
    result: Any = _UNSET
    error: BaseException | None = None
    done: bool = False
    cancelled: bool = False
    joiners: int = 0
    chunks: list[Any] = field(default_factory=list)
    stream_done: bool = False
    async_waiters: list[asyncio.Future[Any]] = field(default_factory=list)
    async_chunk_waiters: list[asyncio.Future[None]] = field(default_factory=list)


class InMemoryCoalesceBackend(CoalesceBackend):
    """Thread-safe in-memory coalesce backend.

    Supports progressive stream joining: late joiners replay buffered chunks from
    the beginning and then follow live chunks until the leader finishes.
    """

    def __init__(self) -> None:
        """Create an empty in-memory backend."""
        self._lock = threading.RLock()
        self._entries: dict[str, _InFlight] = {}
        self._joiner_refs: dict[tuple[tuple[str, int], str], _InFlight] = {}
        self._total = 0
        self._coalesced = 0

    def _remember_joiner(self, key: str, entry: _InFlight) -> None:
        self._joiner_refs[(_waiter_id(), key)] = entry

    def _take_joiner(self, key: str) -> _InFlight | None:
        return self._joiner_refs.pop((_waiter_id(), key), None)

    def _get_entry_for_joiner(self, key: str) -> _InFlight:
        entry = self._take_joiner(key)
        if entry is not None:
            return entry
        with self._lock:
            if key not in self._entries:
                msg = f"No in-flight coalesce entry for key: {key!r}"
                raise KeyError(msg)
            return self._entries[key]

    def _release_joiner(self, key: str, entry: _InFlight) -> None:
        with self._lock:
            entry.joiners = max(0, entry.joiners - 1)
            if (
                entry.done
                and entry.joiners == 0
                and self._entries.get(key) is entry
            ):
                del self._entries[key]

    def _notify_async(self, entry: _InFlight) -> None:
        waiters = list(entry.async_waiters)
        entry.async_waiters.clear()
        chunk_waiters = list(entry.async_chunk_waiters)
        entry.async_chunk_waiters.clear()
        for fut in waiters:
            if entry.cancelled:
                _settle_future(fut, error=asyncio.CancelledError())
            elif entry.error is not None:
                _settle_future(fut, error=entry.error)
            else:
                _settle_future(
                    fut,
                    result=None if entry.result is _UNSET else entry.result,
                )
        for fut in chunk_waiters:
            _settle_future(fut, result=None)

    @override
    def register(self, key: str) -> bool:
        with self._lock:
            self._total += 1
            entry = self._entries.get(key)
            if entry is not None and not entry.done:
                self._coalesced += 1
                entry.joiners += 1
                self._remember_joiner(key, entry)
                return False
            self._entries[key] = _InFlight()
            return True

    @override
    def join(self, key: str) -> Any:
        entry = self._get_entry_for_joiner(key)
        entry.event.wait()
        try:
            if entry.cancelled:
                raise asyncio.CancelledError
            if entry.error is not None:
                raise entry.error
            if entry.result is _UNSET:
                msg = f"Coalesce entry for key {key!r} completed without a result"
                raise RuntimeError(msg)
            return entry.result
        finally:
            self._release_joiner(key, entry)

    @override
    def complete(
        self,
        key: str,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.done:
                return
            entry.result = result
            entry.error = error
            entry.done = True
            entry.stream_done = True
            entry.event.set()
            with entry.chunk_cond:
                entry.chunk_cond.notify_all()
            self._notify_async(entry)
            if entry.joiners == 0:
                del self._entries[key]

    @override
    def is_active(self, key: str) -> bool:
        with self._lock:
            entry = self._entries.get(key)
            return entry is not None and not entry.done

    @property
    @override
    def stats(self) -> CoalesceStats:
        with self._lock:
            active = sum(1 for e in self._entries.values() if not e.done)
            return CoalesceStats(
                active=active,
                coalesced=self._coalesced,
                total=self._total,
            )

    @override
    def clear(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
            self._joiner_refs.clear()
            self._total = 0
            self._coalesced = 0
            for entry in entries:
                entry.cancelled = True
                entry.done = True
                entry.stream_done = True
                entry.error = asyncio.CancelledError()
                entry.event.set()
                with entry.chunk_cond:
                    entry.chunk_cond.notify_all()
                self._notify_async(entry)

    @override
    async def aregister(self, key: str) -> bool:
        return self.register(key)

    @override
    async def ajoin(self, key: str) -> Any:
        entry = self._get_entry_for_joiner(key)
        if entry.done:
            try:
                if entry.cancelled:
                    raise asyncio.CancelledError
                if entry.error is not None:
                    raise entry.error
                if entry.result is _UNSET:
                    msg = f"Coalesce entry for key {key!r} completed without a result"
                    raise RuntimeError(msg)
                return entry.result
            finally:
                self._release_joiner(key, entry)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        with self._lock:
            if entry.done:
                # Completed while we prepared the future.
                pass
            else:
                entry.async_waiters.append(fut)

        if entry.done:
            try:
                if entry.cancelled:
                    raise asyncio.CancelledError
                if entry.error is not None:
                    raise entry.error
                if entry.result is _UNSET:
                    msg = f"Coalesce entry for key {key!r} completed without a result"
                    raise RuntimeError(msg)
                return entry.result
            finally:
                self._release_joiner(key, entry)

        try:
            return await fut
        finally:
            self._release_joiner(key, entry)

    @override
    async def acomplete(
        self,
        key: str,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        self.complete(key, result=result, error=error)

    @override
    async def ais_active(self, key: str) -> bool:
        return self.is_active(key)

    def publish_chunk(self, key: str, chunk: Any) -> None:
        """Publish a stream chunk for progressive replay by joiners.

        Args:
            key: Coalescing key.
            chunk: Chunk produced by the leader.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.done:
                return
            with entry.chunk_cond:
                entry.chunks.append(chunk)
                entry.chunk_cond.notify_all()
            chunk_waiters = list(entry.async_chunk_waiters)
            entry.async_chunk_waiters.clear()
        for fut in chunk_waiters:
            _settle_future(fut, result=None)

    def iter_chunks(self, key: str) -> Iterator[Any]:
        """Yield coalesced stream chunks from the beginning.

        Args:
            key: Coalescing key.

        Yields:
            Chunks replayed from the leader's stream.
        """
        entry = self._get_entry_for_joiner(key)
        idx = 0
        try:
            while True:
                with entry.chunk_cond:
                    while (
                        idx >= len(entry.chunks)
                        and not entry.stream_done
                        and not entry.cancelled
                    ):
                        entry.chunk_cond.wait()
                    if entry.cancelled:
                        raise asyncio.CancelledError
                    if idx < len(entry.chunks):
                        chunk = entry.chunks[idx]
                        idx += 1
                    elif entry.stream_done:
                        if entry.error is not None:
                            raise entry.error
                        # Invoke-only flight: expose final result as one chunk.
                        if (
                            idx == 0
                            and not entry.chunks
                            and entry.result is not _UNSET
                            and entry.error is None
                        ):
                            yield entry.result
                        return
                    else:
                        continue
                yield chunk
        finally:
            self._release_joiner(key, entry)

    async def aiter_chunks(self, key: str) -> AsyncIterator[Any]:
        """Async variant of `iter_chunks`.

        Args:
            key: Coalescing key.

        Yields:
            Chunks replayed from the leader's stream.
        """
        entry = self._get_entry_for_joiner(key)
        idx = 0
        try:
            while True:
                while True:
                    with self._lock:
                        cancelled = entry.cancelled
                        stream_done = entry.stream_done
                        error = entry.error
                        chunks_len = len(entry.chunks)
                        result = entry.result
                    if cancelled:
                        raise asyncio.CancelledError
                    if idx < chunks_len:
                        chunk = entry.chunks[idx]
                        idx += 1
                        yield chunk
                        break
                    if stream_done:
                        if error is not None:
                            raise error
                        if (
                            idx == 0
                            and chunks_len == 0
                            and result is not _UNSET
                            and error is None
                        ):
                            yield result
                        return
                    loop = asyncio.get_running_loop()
                    fut: asyncio.Future[None] = loop.create_future()
                    with self._lock:
                        if (
                            entry.cancelled
                            or entry.stream_done
                            or idx < len(entry.chunks)
                        ):
                            continue
                        entry.async_chunk_waiters.append(fut)
                    await fut
        finally:
            self._release_joiner(key, entry)


def _aggregate_chunk(final: Output | None, chunk: Output) -> Output:
    if final is None:
        return chunk
    try:
        return final + chunk  # type: ignore[operator]
    except TypeError:
        return chunk


class RunnableCoalesce(RunnableBindingBase[Input, Output]):
    """`Runnable` that coalesces concurrent identical requests.

    Prefer creating instances via `Runnable.with_coalesce()`.
    """

    backend: CoalesceBackend = Field(repr=False, exclude=True)

    def __init__(
        self,
        *,
        bound: Runnable[Input, Output],
        backend: CoalesceBackend | None = None,
        **kwargs: Any,
    ) -> None:
        """Wrap `bound` with request coalescing.

        Args:
            bound: Underlying `Runnable` to execute.
            backend: Coalesce backend. Defaults to `InMemoryCoalesceBackend`.
            **kwargs: Forwarded to `RunnableBindingBase`.
        """
        coalesce_backend = backend or InMemoryCoalesceBackend()
        super().__init__(
            bound=bound,
            kwargs={},
            config={},
            backend=coalesce_backend,
            **kwargs,
        )

    @property
    def _supports_chunks(self) -> bool:
        return isinstance(self.backend, InMemoryCoalesceBackend)

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """Return `False`; coalesce wrappers hold runtime state."""
        return False

    def coalesce_info(self) -> CoalesceStats:
        """Return coalescing statistics from the backend.

        Returns:
            Current `CoalesceStats`.
        """
        return self.backend.stats

    def coalesce_clear(self) -> None:
        """Cancel in-flight waiters and reset backend statistics."""
        clear = getattr(self.backend, "clear", None)
        if clear is None:
            msg = f"{type(self.backend).__name__} does not support clear()"
            raise NotImplementedError(msg)
        clear()

    def _invoke(
        self,
        input_: Input,
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        key = make_coalesce_key(input_)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if self.backend.register(key):
            try:
                result = self.bound.invoke(input_, child_config, **kwargs)
            except BaseException as e:
                self.backend.complete(key, error=e)
                raise
            else:
                self.backend.complete(key, result=result)
                return result
        return cast("Output", self.backend.join(key))

    @override
    def invoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Output:
        return self._call_with_config(self._invoke, input, config, **kwargs)

    async def _ainvoke(
        self,
        input_: Input,
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        key = make_coalesce_key(input_)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if await self.backend.aregister(key):
            try:
                result = await self.bound.ainvoke(input_, child_config, **kwargs)
            except BaseException as e:
                await self.backend.acomplete(key, error=e)
                raise
            else:
                await self.backend.acomplete(key, result=result)
                return result
        return cast("Output", await self.backend.ajoin(key))

    @override
    async def ainvoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Output:
        return await self._acall_with_config(self._ainvoke, input, config, **kwargs)

    @override
    def batch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        # Use per-item invoke so coalescing applies across sync/async/batch callers.
        return Runnable.batch(
            self, inputs, config, return_exceptions=return_exceptions, **kwargs
        )

    @override
    async def abatch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        return await Runnable.abatch(
            self, inputs, config, return_exceptions=return_exceptions, **kwargs
        )

    @overload
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[False] = False,
        **kwargs: Any | None,
    ) -> Iterator[tuple[int, Output]]: ...

    @overload
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[True],
        **kwargs: Any | None,
    ) -> Iterator[tuple[int, Output | Exception]]: ...

    @override
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> Iterator[tuple[int, Output | Exception]]:
        """Yield results as unique coalesce keys complete.

        Coalesced duplicates for the same input are yielded consecutively.
        Each input still goes through `invoke` so joiners fire callbacks.
        """
        if not inputs:
            return

        from concurrent.futures import FIRST_COMPLETED, wait

        configs = get_config_list(config, len(inputs))
        key_to_indices: dict[str, list[int]] = {}
        for i, inp in enumerate(inputs):
            key_to_indices.setdefault(make_coalesce_key(inp), []).append(i)

        def invoke_one(i: int) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    out: Output | Exception = self.invoke(
                        inputs[i], configs[i], **kwargs
                    )
                except Exception as e:
                    out = e
            else:
                out = self.invoke(inputs[i], configs[i], **kwargs)
            return i, out

        if len(inputs) == 1:
            yield invoke_one(0)
            return

        with get_executor_for_config(configs[0]) as executor:
            key_futures: dict[str, list[tuple[int, Any]]] = {
                key: [] for key in key_to_indices
            }
            fut_to_key: dict[Any, str] = {}
            for key, indices in key_to_indices.items():
                for i in indices:
                    fut = executor.submit(invoke_one, i)
                    key_futures[key].append((i, fut))
                    fut_to_key[fut] = key

            remaining_keys = set(key_to_indices)
            pending = set(fut_to_key)
            try:
                while remaining_keys:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        key = fut_to_key[fut]
                        if key not in remaining_keys:
                            continue
                        # Drain every duplicate for this key, then yield consecutively.
                        ordered: list[tuple[int, Output | Exception]] = []
                        for i, key_fut in sorted(
                            key_futures[key], key=lambda pair: pair[0]
                        ):
                            ordered.append(key_fut.result())
                            pending.discard(key_fut)
                        for item in ordered:
                            yield item
                        remaining_keys.discard(key)
            finally:
                for fut in pending:
                    fut.cancel()

    @overload
    def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[False] = False,
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output]]: ...

    @overload
    def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[True],
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output | Exception]]: ...

    @override
    async def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output | Exception]]:
        """Async variant of `batch_as_completed` with consecutive coalesced duplicates."""
        if not inputs:
            return

        configs = get_config_list(config, len(inputs))
        key_to_indices: dict[str, list[int]] = {}
        for i, inp in enumerate(inputs):
            key_to_indices.setdefault(make_coalesce_key(inp), []).append(i)

        async def ainvoke_one(i: int) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    out: Output | Exception = await self.ainvoke(
                        inputs[i], configs[i], **kwargs
                    )
                except Exception as e:
                    out = e
            else:
                out = await self.ainvoke(inputs[i], configs[i], **kwargs)
            return i, out

        key_tasks: dict[str, list[tuple[int, asyncio.Task[tuple[int, Output | Exception]]]]] = {
            key: [] for key in key_to_indices
        }
        task_to_key: dict[
            asyncio.Task[tuple[int, Output | Exception]], str
        ] = {}
        for key, indices in key_to_indices.items():
            for i in indices:
                task = asyncio.create_task(ainvoke_one(i))
                key_tasks[key].append((i, task))
                task_to_key[task] = key

        remaining_keys = set(key_to_indices)
        pending: set[asyncio.Task[tuple[int, Output | Exception]]] = set(
            task_to_key
        )
        try:
            while remaining_keys:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    key = task_to_key[task]
                    if key not in remaining_keys:
                        continue
                    ordered: list[tuple[int, Output | Exception]] = []
                    for i, key_task in sorted(
                        key_tasks[key], key=lambda pair: pair[0]
                    ):
                        ordered.append(await key_task)
                        pending.discard(key_task)
                    for item in ordered:
                        yield item
                    remaining_keys.discard(key)
        finally:
            for task in pending:
                task.cancel()

    def _stream_leader(
        self,
        input_: Input,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Iterator[Output]:
        key = make_coalesce_key(input_)
        final: Output | None = None
        try:
            for chunk in self.bound.stream(input_, config, **kwargs):
                if self._supports_chunks:
                    cast("InMemoryCoalesceBackend", self.backend).publish_chunk(
                        key, chunk
                    )
                yield chunk
                final = _aggregate_chunk(final, chunk)
        except BaseException as e:
            self.backend.complete(key, error=e)
            raise
        else:
            self.backend.complete(key, result=final)

    def _stream_joiner(self, key: str) -> Iterator[Output]:
        if self._supports_chunks:
            yield from cast("InMemoryCoalesceBackend", self.backend).iter_chunks(key)
            return
        result = self.backend.join(key)
        if isinstance(result, list):
            yield from cast("list[Output]", result)
        else:
            yield cast("Output", result)

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        config = ensure_config(config)

        def transform(
            input_iter: Iterator[Input],
            run_manager: CallbackManagerForChainRun,
            config: RunnableConfig,
            **kwargs: Any,
        ) -> Iterator[Output]:
            got = False
            value: Input | None = None
            for item in input_iter:
                value = item
                got = True
            if not got:
                return
            assert value is not None
            key = make_coalesce_key(value)
            child = patch_config(config, callbacks=run_manager.get_child())
            if self.backend.register(key):
                if self._supports_chunks:
                    yield from self._stream_leader(value, child, **kwargs)
                else:
                    chunks: list[Output] = []
                    try:
                        for chunk in self.bound.stream(value, child, **kwargs):
                            chunks.append(chunk)
                            yield chunk
                    except BaseException as e:
                        self.backend.complete(key, error=e)
                        raise
                    else:
                        self.backend.complete(key, result=chunks)
            else:
                yield from self._stream_joiner(key)

        yield from self._transform_stream_with_config(
            iter([input]),
            transform,
            config,
            **kwargs,
        )

    async def _astream_leader(
        self,
        input_: Input,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        key = make_coalesce_key(input_)
        final: Output | None = None
        try:
            async for chunk in self.bound.astream(input_, config, **kwargs):
                if self._supports_chunks:
                    cast("InMemoryCoalesceBackend", self.backend).publish_chunk(
                        key, chunk
                    )
                yield chunk
                final = _aggregate_chunk(final, chunk)
        except BaseException as e:
            await self.backend.acomplete(key, error=e)
            raise
        else:
            await self.backend.acomplete(key, result=final)

    async def _astream_joiner(self, key: str) -> AsyncIterator[Output]:
        if self._supports_chunks:
            async for chunk in cast(
                "InMemoryCoalesceBackend", self.backend
            ).aiter_chunks(key):
                yield chunk
            return
        result = await self.backend.ajoin(key)
        if isinstance(result, list):
            for chunk in cast("list[Output]", result):
                yield chunk
        else:
            yield cast("Output", result)

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        config = ensure_config(config)

        async def atransform(
            input_iter: AsyncIterator[Input],
            run_manager: AsyncCallbackManagerForChainRun,
            config: RunnableConfig,
            **kwargs: Any,
        ) -> AsyncIterator[Output]:
            got = False
            value: Input | None = None
            async for item in input_iter:
                value = item
                got = True
            if not got:
                return
            assert value is not None
            key = make_coalesce_key(value)
            child = patch_config(config, callbacks=run_manager.get_child())
            if await self.backend.aregister(key):
                if self._supports_chunks:
                    async for chunk in self._astream_leader(value, child, **kwargs):
                        yield chunk
                else:
                    chunks: list[Output] = []
                    try:
                        async for chunk in self.bound.astream(value, child, **kwargs):
                            chunks.append(chunk)
                            yield chunk
                    except BaseException as e:
                        await self.backend.acomplete(key, error=e)
                        raise
                    else:
                        await self.backend.acomplete(key, result=chunks)
            else:
                async for chunk in self._astream_joiner(key):
                    yield chunk

        async def _once() -> AsyncIterator[Input]:
            yield input

        async for item in self._atransform_stream_with_config(
            _once(),
            atransform,
            config,
            **kwargs,
        ):
            yield item

    @override
    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[Output]:
        # Pass through without coalescing.
        yield from self.bound.transform(
            input, self._merge_configs(config), **{**self.kwargs, **kwargs}
        )

    @override
    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        async for item in self.bound.atransform(
            input, self._merge_configs(config), **{**self.kwargs, **kwargs}
        ):
            yield item

    @override
    async def astream_events(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        async for item in self.bound.astream_events(
            input, self._merge_configs(config), **{**self.kwargs, **kwargs}
        ):
            yield item

    @override
    async def astream_log(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        diff: bool = True,
        with_streamed_output_list: bool = True,
        **kwargs: Any,
    ) -> AsyncIterator[RunLogPatch] | AsyncIterator[RunLog]:
        async for item in self.bound.astream_log(  # type: ignore[call-overload, misc]
            input,
            self._merge_configs(config),
            diff=diff,
            with_streamed_output_list=with_streamed_output_list,
            **{**self.kwargs, **kwargs},
        ):
            yield item
