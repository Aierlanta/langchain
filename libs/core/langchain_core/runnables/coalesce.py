"""Request coalescing for concurrent identical `Runnable` invocations.

When multiple callers invoke a `Runnable` with the same input concurrently,
coalescing ensures only one underlying execution runs and all callers receive
the same result.
"""

from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
    overload,
)

from pydantic import ConfigDict, Field
from typing_extensions import override

from langchain_core.load.dump import dumps
from langchain_core.runnables.base import Runnable, RunnableBindingBase
from langchain_core.runnables.config import (
    RunnableConfig,
    get_config_list,
    get_executor_for_config,
    patch_config,
)
from langchain_core.runnables.utils import Input, Output, gather_with_concurrency

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence

    from langchain_core.callbacks.manager import (
        AsyncCallbackManagerForChainRun,
        CallbackManagerForChainRun,
    )
    from langchain_core.runnables.graph import Graph


_UNSET: Any = object()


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


class CoalesceBackend(ABC):
    """Abstract backend that tracks in-flight coalesced executions.

    Implementations must be safe to share across sync and async callers so that
    in-flight state is visible across `invoke`, `ainvoke`, `stream`, `batch`,
    and related methods.
    """

    @abstractmethod
    def register(self, key: Any) -> bool:
        """Register a caller for `key`.

        Args:
            key: Coalescing key for the request.

        Returns:
            `True` if this caller should execute (leader), `False` if it should
                join an in-flight execution.
        """

    @abstractmethod
    def join(self, key: Any) -> Any:
        """Block until the in-flight execution for `key` completes.

        Args:
            key: Coalescing key to wait on.

        Returns:
            The result produced by the leader.

        Raises:
            BaseException: The error from the leader, or `asyncio.CancelledError`
                if the entry was cleared while waiting.
        """

    @abstractmethod
    def complete(
        self,
        key: Any,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Mark the in-flight execution for `key` as finished.

        Args:
            key: Coalescing key that completed.
            result: Successful result to deliver to joiners.
            error: Error to deliver to joiners.
        """

    @abstractmethod
    def is_active(self, key: Any) -> bool:
        """Return whether `key` currently has an in-flight execution.

        Args:
            key: Coalescing key to check.

        Returns:
            `True` if an execution for `key` is in flight.
        """

    @property
    @abstractmethod
    def stats(self) -> CoalesceStats:
        """Return current coalescing statistics."""

    async def aregister(self, key: Any) -> bool:
        """Async variant of `register`.

        Args:
            key: Coalescing key for the request.

        Returns:
            `True` if this caller should execute (leader), `False` if it should
                join an in-flight execution.
        """
        return self.register(key)

    async def ajoin(self, key: Any) -> Any:
        """Async variant of `join`.

        Args:
            key: Coalescing key to wait on.

        Returns:
            The result produced by the leader.
        """
        return await asyncio.to_thread(self.join, key)

    async def acomplete(
        self,
        key: Any,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Async variant of `complete`.

        Args:
            key: Coalescing key that completed.
            result: Successful result to deliver to joiners.
            error: Error to deliver to joiners.
        """
        self.complete(key, result=result, error=error)

    async def ais_active(self, key: Any) -> bool:
        """Async variant of `is_active`.

        Args:
            key: Coalescing key to check.

        Returns:
            `True` if an execution for `key` is in flight.
        """
        return self.is_active(key)


class _InFlightEntry:
    """Internal state for one in-flight coalesced key."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.result: Any = _UNSET
        self.error: BaseException | None = None
        self.waiter_count = 0
        self.async_futures: list[asyncio.Future[Any]] = []
        self.chunks: list[Any] = []
        self.stream_done = False


class InMemoryCoalesceBackend(CoalesceBackend):
    """Thread-safe in-memory coalesce backend.

    Tracks in-flight keys in process memory. Suitable for single-process use.
    Sync and async callers share the same in-flight state.
    """

    def __init__(self) -> None:
        """Create an empty in-memory coalesce backend."""
        self._lock = threading.Lock()
        self._entries: dict[Any, _InFlightEntry] = {}
        self._coalesced = 0
        self._total = 0

    def _active_count(self) -> int:
        return sum(1 for e in self._entries.values() if not e.done.is_set())

    @override
    def register(self, key: Any) -> bool:
        with self._lock:
            self._total += 1
            entry = self._entries.get(key)
            if entry is not None and not entry.done.is_set():
                self._coalesced += 1
                entry.waiter_count += 1
                return False
            self._entries[key] = _InFlightEntry()
            return True

    @override
    def join(self, key: Any) -> Any:
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            msg = f"No in-flight coalesce entry for key: {key!r}"
            raise KeyError(msg)
        entry.done.wait()
        try:
            if entry.error is not None:
                raise entry.error
            return entry.result
        finally:
            self._release(key, entry)

    def _release(self, key: Any, entry: _InFlightEntry) -> None:
        with self._lock:
            entry.waiter_count = max(0, entry.waiter_count - 1)
            if (
                entry.done.is_set()
                and entry.waiter_count == 0
                and self._entries.get(key) is entry
            ):
                self._entries.pop(key, None)

    @override
    def complete(
        self,
        key: Any,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.done.is_set():
                return
            with entry.lock:
                entry.result = result
                entry.error = error
                entry.stream_done = True
                futures = list(entry.async_futures)
                entry.cond.notify_all()
            # Remove immediately when nobody is waiting so the next register
            # starts a fresh execution. Joiners that already incremented
            # waiter_count keep the entry until they release.
            if entry.waiter_count == 0:
                self._entries.pop(key, None)
        for fut in futures:
            if fut.done():
                continue
            if error is not None:
                fut.get_loop().call_soon_threadsafe(fut.set_exception, error)
            else:
                fut.get_loop().call_soon_threadsafe(fut.set_result, result)
        entry.done.set()

    @override
    def is_active(self, key: Any) -> bool:
        with self._lock:
            entry = self._entries.get(key)
            return entry is not None and not entry.done.is_set()

    @property
    @override
    def stats(self) -> CoalesceStats:
        with self._lock:
            return CoalesceStats(
                active=self._active_count(),
                coalesced=self._coalesced,
                total=self._total,
            )

    def clear(self) -> None:
        """Cancel all waiters with `CancelledError` and reset statistics."""
        with self._lock:
            entries = list(self._entries.items())
            self._entries.clear()
            self._coalesced = 0
            self._total = 0
        for _key, entry in entries:
            cancel_exc: BaseException = asyncio.CancelledError()
            with entry.lock:
                entry.error = cancel_exc
                entry.result = _UNSET
                entry.stream_done = True
                futures = list(entry.async_futures)
                entry.cond.notify_all()
            for fut in futures:
                if not fut.done():
                    fut.get_loop().call_soon_threadsafe(
                        fut.set_exception, asyncio.CancelledError()
                    )
            entry.done.set()

    async def aclear(self) -> None:
        """Async variant of `clear`."""
        self.clear()

    @override
    async def aregister(self, key: Any) -> bool:
        return self.register(key)

    @override
    async def ajoin(self, key: Any) -> Any:
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            msg = f"No in-flight coalesce entry for key: {key!r}"
            raise KeyError(msg)

        with entry.lock:
            if entry.done.is_set():
                try:
                    if entry.error is not None:
                        raise entry.error
                    return entry.result
                finally:
                    self._release(key, entry)
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[Any] = loop.create_future()
            entry.async_futures.append(fut)

        try:
            return await fut
        finally:
            self._release(key, entry)

    @override
    async def acomplete(
        self,
        key: Any,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        self.complete(key, result=result, error=error)

    @override
    async def ais_active(self, key: Any) -> bool:
        return self.is_active(key)

    def _get_entry(self, key: Any) -> _InFlightEntry | None:
        with self._lock:
            return self._entries.get(key)

    def publish_chunk(self, key: Any, chunk: Any) -> None:
        """Publish a stream chunk for joiners to replay.

        Args:
            key: Coalescing key for the stream.
            chunk: Chunk produced by the leader.
        """
        entry = self._get_entry(key)
        if entry is None:
            return
        with entry.lock:
            entry.chunks.append(chunk)
            entry.cond.notify_all()

    def iter_chunks(self, key: Any) -> Iterator[Any]:
        """Iterate stream chunks for a joiner, replaying from the start.

        Args:
            key: Coalescing key for the stream.

        Yields:
            Chunks in the order produced by the leader.
        """
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return
        index = 0
        try:
            while True:
                with entry.lock:
                    while index >= len(entry.chunks) and not entry.stream_done:
                        entry.cond.wait()
                    if index < len(entry.chunks):
                        chunk = entry.chunks[index]
                        index += 1
                    elif entry.stream_done:
                        if entry.error is not None:
                            raise entry.error
                        return
                    else:
                        continue
                yield chunk
        finally:
            self._release(key, entry)

    async def aiter_chunks(self, key: Any) -> AsyncIterator[Any]:
        """Async iterate stream chunks for a joiner, replaying from the start.

        Args:
            key: Coalescing key for the stream.

        Yields:
            Chunks in the order produced by the leader.
        """
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return
        index = 0
        try:
            while True:

                def _next_chunk() -> Any:
                    nonlocal index
                    with entry.lock:
                        while index >= len(entry.chunks) and not entry.stream_done:
                            entry.cond.wait()
                        if index < len(entry.chunks):
                            chunk = entry.chunks[index]
                            index += 1
                            return chunk
                        if entry.error is not None:
                            raise entry.error
                        return _UNSET

                chunk = await asyncio.to_thread(_next_chunk)
                if chunk is _UNSET:
                    return
                yield chunk
        finally:
            self._release(key, entry)


def coalesce_key(input_: Any) -> str:
    """Build a coalescing key from an input value only.

    Configuration and call kwargs are intentionally excluded. Dictionary key
    ordering does not affect the result.

    Args:
        input_: The runnable input to key on.

    Returns:
        A stable string key for coalescing.
    """
    return dumps(input_, sort_keys=True)


def _accumulate(final: Any | None, chunk: Any) -> Any:
    """Accumulate stream chunks into a final output value."""
    if final is None:
        return chunk
    try:
        return final + chunk
    except TypeError:
        return chunk


async def _aiter_once(value: Input) -> AsyncIterator[Input]:
    yield value


class RunnableCoalesce(RunnableBindingBase[Input, Output]):  # type: ignore[no-redef]
    """`Runnable` that coalesces concurrent identical requests.

    When multiple callers invoke with the same input at the same time, only one
    underlying execution runs and every caller receives that result.

    Prefer `Runnable.with_coalesce()` over constructing this class directly.
    """

    backend: CoalesceBackend = Field(default_factory=InMemoryCoalesceBackend)
    """Backend that tracks in-flight coalesced executions."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    def __init__(
        self,
        *,
        bound: Runnable[Input, Output],
        backend: CoalesceBackend | None = None,
        **kwargs: Any,
    ) -> None:
        """Wrap a `Runnable` with request coalescing.

        Args:
            bound: Underlying runnable to execute.
            backend: Coalesce backend. Defaults to a new
                `InMemoryCoalesceBackend`.
            **kwargs: Forwarded to `RunnableBindingBase`.
        """
        super().__init__(
            bound=bound,
            backend=backend or InMemoryCoalesceBackend(),
            kwargs=kwargs.pop("kwargs", {}),
            config=kwargs.pop("config", {}),
            **kwargs,
        )

    def coalesce_info(self) -> CoalesceStats:
        """Return coalescing statistics from the backend.

        Returns:
            Current `CoalesceStats`.
        """
        return self.backend.stats

    def coalesce_clear(self) -> None:
        """Cancel in-flight waiters and reset backend statistics.

        Waiters are cancelled with `asyncio.CancelledError`.
        """
        clear = getattr(self.backend, "clear", None)
        if clear is None:
            msg = (
                f"Backend {type(self.backend).__name__} does not implement "
                "clear(); cannot cancel waiters."
            )
            raise TypeError(msg)
        clear()

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        return self.bound.get_graph(self._merge_configs(config))

    def _invoke(
        self,
        input_: Input,
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        key = coalesce_key(input_)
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
        key = coalesce_key(input_)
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

    def _stream_leader_or_join(
        self,
        input_: Input,
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Iterator[Output]:
        key = coalesce_key(input_)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if self.backend.register(key):
            final: Output | None = None
            try:
                for chunk in self.bound.stream(input_, child_config, **kwargs):
                    publish = getattr(self.backend, "publish_chunk", None)
                    if publish is not None:
                        publish(key, chunk)
                    final = _accumulate(final, chunk)
                    yield chunk
            except BaseException as e:
                self.backend.complete(key, error=e)
                raise
            else:
                self.backend.complete(key, result=final)
            return

        yield from self._stream_join(key)

    def _stream_join(self, key: str) -> Iterator[Output]:
        get_entry = getattr(self.backend, "_get_entry", None)
        iter_chunks = getattr(self.backend, "iter_chunks", None)
        entry = get_entry(key) if get_entry is not None else None
        if entry is not None and iter_chunks is not None:
            with entry.lock:
                while (
                    not entry.chunks
                    and not entry.stream_done
                    and not entry.done.is_set()
                ):
                    entry.cond.wait(timeout=0.01)
                has_chunks = bool(entry.chunks)
            if has_chunks:
                yield from cast("Iterator[Output]", iter_chunks(key))
                return
            # Invoke-led coalescing: no chunks, wait for final result.
            # iter_chunks was not used, so join() releases the waiter.
        yield cast("Output", self.backend.join(key))

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        yield from self._transform_stream_with_config(
            iter([input]),
            self._stream_transform,
            config,
            **kwargs,
        )

    def _stream_transform(
        self,
        input: Iterator[Input],
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Iterator[Output]:
        yield from self._stream_leader_or_join(
            next(input), run_manager, config, **kwargs
        )

    async def _astream_leader_or_join(
        self,
        input_: Input,
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        key = coalesce_key(input_)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if await self.backend.aregister(key):
            final: Output | None = None
            try:
                async for chunk in self.bound.astream(input_, child_config, **kwargs):
                    publish = getattr(self.backend, "publish_chunk", None)
                    if publish is not None:
                        publish(key, chunk)
                    final = _accumulate(final, chunk)
                    yield chunk
            except BaseException as e:
                await self.backend.acomplete(key, error=e)
                raise
            else:
                await self.backend.acomplete(key, result=final)
            return

        async for chunk in self._astream_join(key):
            yield chunk

    async def _astream_join(self, key: str) -> AsyncIterator[Output]:
        get_entry = getattr(self.backend, "_get_entry", None)
        aiter_chunks = getattr(self.backend, "aiter_chunks", None)
        entry = get_entry(key) if get_entry is not None else None
        if entry is not None and aiter_chunks is not None:

            def _wait_for_chunks_or_done() -> bool:
                with entry.lock:
                    while (
                        not entry.chunks
                        and not entry.stream_done
                        and not entry.done.is_set()
                    ):
                        entry.cond.wait(timeout=0.05)
                    return bool(entry.chunks)

            if await asyncio.to_thread(_wait_for_chunks_or_done):
                async for chunk in aiter_chunks(key):
                    yield cast("Output", chunk)
                return
        yield cast("Output", await self.backend.ajoin(key))

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async for item in self._atransform_stream_with_config(
            _aiter_once(input),
            self._astream_transform,
            config,
            **kwargs,
        ):
            yield item

    async def _astream_transform(
        self,
        input: AsyncIterator[Input],
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        async for chunk in self._astream_leader_or_join(
            await anext(input), run_manager, config, **kwargs
        ):
            yield chunk

    @override
    def batch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        if not inputs:
            return []
        configs = get_config_list(config, len(inputs))

        def invoke(input_: Input, cfg: RunnableConfig) -> Output | Exception:
            if return_exceptions:
                try:
                    return self.invoke(input_, cfg, **kwargs)
                except Exception as e:
                    return e
            return self.invoke(input_, cfg, **kwargs)

        if len(inputs) == 1:
            return cast("list[Output]", [invoke(inputs[0], configs[0])])

        with get_executor_for_config(configs[0]) as executor:
            return cast("list[Output]", list(executor.map(invoke, inputs, configs)))

    @override
    async def abatch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        if not inputs:
            return []
        configs = get_config_list(config, len(inputs))

        async def ainvoke(value: Input, cfg: RunnableConfig) -> Output | Exception:
            if return_exceptions:
                try:
                    return await self.ainvoke(value, cfg, **kwargs)
                except Exception as e:
                    return e
            return await self.ainvoke(value, cfg, **kwargs)

        coros = map(ainvoke, inputs, configs)
        return await gather_with_concurrency(configs[0].get("max_concurrency"), *coros)

    @overload
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[False] = False,
        **kwargs: Any,
    ) -> Iterator[tuple[int, Output]]: ...

    @overload
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[True],
        **kwargs: Any,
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
        if not inputs:
            return

        configs = get_config_list(config, len(inputs))
        key_to_indices: dict[str, list[int]] = {}
        for i, input_ in enumerate(inputs):
            key_to_indices.setdefault(coalesce_key(input_), []).append(i)

        def run_group(
            indices: list[int],
        ) -> list[tuple[int, Output | Exception]]:
            # Run all indices for this key concurrently so joiners attach to
            # the single in-flight leader, then return them together.
            from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

            with ThreadPoolExecutor(max_workers=max(1, len(indices))) as pool:
                futs = [
                    pool.submit(
                        self._safe_invoke,
                        inputs[i],
                        configs[i],
                        return_exceptions=return_exceptions,
                        kwargs=kwargs or {},
                    )
                    for i in indices
                ]
                return [(i, fut.result()) for i, fut in zip(indices, futs, strict=True)]

        with get_executor_for_config(configs[0]) as executor:
            future_map = {
                executor.submit(run_group, indices): key
                for key, indices in key_to_indices.items()
            }
            pending = set(future_map)
            try:
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        yield from fut.result()
            finally:
                for fut in pending:
                    fut.cancel()

    def _safe_invoke(
        self,
        input_: Input,
        config: RunnableConfig,
        *,
        return_exceptions: bool,
        kwargs: dict[str, Any],
    ) -> Output | Exception:
        if return_exceptions:
            try:
                return self.invoke(input_, config, **kwargs)
            except Exception as e:
                return e
        return self.invoke(input_, config, **kwargs)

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
        if not inputs:
            return

        configs = get_config_list(config, len(inputs))
        key_to_indices: dict[str, list[int]] = {}
        for i, input_ in enumerate(inputs):
            key_to_indices.setdefault(coalesce_key(input_), []).append(i)

        async def run_group(
            indices: list[int],
        ) -> list[tuple[int, Output | Exception]]:
            tasks = [
                asyncio.create_task(
                    self._asafe_invoke(
                        inputs[i],
                        configs[i],
                        return_exceptions=return_exceptions,
                        kwargs=kwargs or {},
                    )
                )
                for i in indices
            ]
            values = await asyncio.gather(*tasks)
            return list(zip(indices, values, strict=True))

        group_tasks = [
            asyncio.create_task(run_group(indices))
            for indices in key_to_indices.values()
        ]
        for coro in asyncio.as_completed(group_tasks):
            for item in await coro:
                yield item

    async def _asafe_invoke(
        self,
        input_: Input,
        config: RunnableConfig,
        *,
        return_exceptions: bool,
        kwargs: dict[str, Any],
    ) -> Output | Exception:
        if return_exceptions:
            try:
                return await self.ainvoke(input_, config, **kwargs)
            except Exception as e:
                return e
        return await self.ainvoke(input_, config, **kwargs)
