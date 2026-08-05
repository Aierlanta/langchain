"""Request coalescing for concurrent identical `Runnable` invocations.

When multiple callers invoke a `Runnable` with the same input concurrently,
coalescing ensures only one underlying execution runs and all callers receive
the same result.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from abc import ABC, abstractmethod
from collections.abc import (
    AsyncIterator,
    Hashable,
    Iterator,
    Sequence,
)
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

from pydantic import BaseModel, ConfigDict
from typing_extensions import override

from langchain_core.load.dump import dumps
from langchain_core.runnables.base import Runnable, RunnableSerializable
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
    from langchain_core.runnables.graph import Graph
    from langchain_core.runnables.schema import StreamEvent
    from langchain_core.runnables.utils import ConfigurableFieldSpec

_EMPTY = object()


@dataclass(frozen=True)
class CoalesceStats:
    """Statistics for a coalesce backend.

    Attributes:
        active: Number of currently in-flight coalesced executions.
        coalesced: Number of calls that joined an in-flight execution.
        total: Total number of calls observed by the backend.
    """

    active: int
    coalesced: int
    total: int


class CoalesceBackend(ABC):
    """Abstract backend that tracks in-flight coalesced executions."""

    @abstractmethod
    def register(self, key: Hashable) -> bool:
        """Register a call for `key`.

        Args:
            key: Coalesce key for the call.

        Returns:
            `True` if this caller should execute (leader), `False` if it should
                join an in-flight execution.
        """

    @abstractmethod
    def join(self, key: Hashable) -> Any:
        """Wait for the in-flight execution for `key` and return its result.

        Args:
            key: Coalesce key previously registered as a joiner.

        Returns:
            The result produced by the leader.

        Raises:
            BaseException: If the leader failed or the wait was cancelled.
        """

    @abstractmethod
    def complete(
        self,
        key: Hashable,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Mark the in-flight execution for `key` as finished.

        Args:
            key: Coalesce key for the leader execution.
            result: Successful result to share with joiners.
            error: Error to raise in joiners, if the leader failed.
        """

    @abstractmethod
    def is_active(self, key: Hashable) -> bool:
        """Return whether `key` currently has an in-flight execution.

        Args:
            key: Coalesce key to check.

        Returns:
            `True` if an execution for `key` is in flight.
        """

    @property
    @abstractmethod
    def stats(self) -> CoalesceStats:
        """Return current coalesce statistics."""

    @abstractmethod
    async def aregister(self, key: Hashable) -> bool:
        """Async variant of `register`.

        Args:
            key: Coalesce key for the call.

        Returns:
            `True` if this caller should execute (leader), `False` if it should
                join an in-flight execution.
        """

    @abstractmethod
    async def ajoin(self, key: Hashable) -> Any:
        """Async variant of `join`.

        Args:
            key: Coalesce key previously registered as a joiner.

        Returns:
            The result produced by the leader.

        Raises:
            BaseException: If the leader failed or the wait was cancelled.
        """

    @abstractmethod
    async def acomplete(
        self,
        key: Hashable,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Async variant of `complete`.

        Args:
            key: Coalesce key for the leader execution.
            result: Successful result to share with joiners.
            error: Error to raise in joiners, if the leader failed.
        """

    @abstractmethod
    async def ais_active(self, key: Hashable) -> bool:
        """Async variant of `is_active`.

        Args:
            key: Coalesce key to check.

        Returns:
            `True` if an execution for `key` is in flight.
        """


class _Flight:
    """Internal in-flight execution state."""

    __slots__ = ("async_futures", "done", "error", "event", "result")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.async_futures: list[asyncio.Future[Any]] = []
        self.result: Any = _EMPTY
        self.error: BaseException | None = None
        self.done = False


_pending_joins: contextvars.ContextVar[list[_Flight]] = contextvars.ContextVar(
    "langchain_coalesce_pending_joins"
)


def _get_pending_joins() -> list[_Flight]:
    try:
        return _pending_joins.get()
    except LookupError:
        pending: list[_Flight] = []
        _pending_joins.set(pending)
        return pending


class InMemoryCoalesceBackend(CoalesceBackend):
    """Thread-safe in-memory coalesce backend."""

    def __init__(self) -> None:
        """Create an empty in-memory backend."""
        self._lock = threading.RLock()
        self._active: dict[Hashable, _Flight] = {}
        self._active_count = 0
        self._coalesced = 0
        self._total = 0

    @override
    def register(self, key: Hashable) -> bool:
        with self._lock:
            self._total += 1
            flight = self._active.get(key)
            if flight is not None:
                self._coalesced += 1
                _get_pending_joins().append(flight)
                return False
            self._active[key] = _Flight()
            self._active_count += 1
            return True

    @staticmethod
    def _raise_or_return(flight: _Flight) -> Any:
        if flight.error is not None:
            # Raise a fresh CancelledError so each waiter gets a clean exception.
            if isinstance(flight.error, asyncio.CancelledError):
                raise asyncio.CancelledError()
            raise flight.error
        if flight.result is _EMPTY:
            msg = "Coalesce flight completed without a result or error"
            raise RuntimeError(msg)
        return flight.result

    @staticmethod
    def _pop_pending_flight() -> _Flight:
        pending = _get_pending_joins()
        if not pending:
            msg = "No pending coalesce join in this context"
            raise RuntimeError(msg)
        return pending.pop()

    @override
    def join(self, key: Hashable) -> Any:
        # `key` is part of the backend protocol; the pending flight is bound at
        # `register()` time via context-local state.
        del key
        flight = self._pop_pending_flight()
        flight.event.wait()
        return self._raise_or_return(flight)

    def _resolve_async_futures(
        self,
        flight: _Flight,
        *,
        result: Any,
        error: BaseException | None,
    ) -> None:
        for fut in flight.async_futures:
            if fut.done():
                continue
            try:
                loop = fut.get_loop()
            except RuntimeError:
                continue
            if error is not None:
                loop.call_soon_threadsafe(_set_future_exception, fut, error)
            else:
                loop.call_soon_threadsafe(_set_future_result, fut, result)
        flight.async_futures.clear()

    @override
    def complete(
        self,
        key: Hashable,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            flight = self._active.pop(key, None)
            if flight is None:
                return
            self._active_count = max(0, self._active_count - 1)
            flight.result = result
            flight.error = error
            flight.done = True
            self._resolve_async_futures(flight, result=result, error=error)
        flight.event.set()

    @override
    def is_active(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._active

    @property
    @override
    def stats(self) -> CoalesceStats:
        with self._lock:
            return CoalesceStats(
                active=self._active_count,
                coalesced=self._coalesced,
                total=self._total,
            )

    def clear(self) -> None:
        """Cancel all waiters and reset statistics."""
        with self._lock:
            for flight in self._active.values():
                if flight.done:
                    continue
                cancelled = asyncio.CancelledError()
                flight.error = cancelled
                flight.done = True
                # Give each async waiter a distinct CancelledError instance.
                for fut in flight.async_futures:
                    if fut.done():
                        continue
                    try:
                        loop = fut.get_loop()
                    except RuntimeError:
                        continue
                    loop.call_soon_threadsafe(
                        _set_future_exception, fut, asyncio.CancelledError()
                    )
                flight.async_futures.clear()
                flight.event.set()
            self._active.clear()
            self._active_count = 0
            self._coalesced = 0
            self._total = 0

    @override
    async def aregister(self, key: Hashable) -> bool:
        return self.register(key)

    @override
    async def ajoin(self, key: Hashable) -> Any:
        del key
        flight = self._pop_pending_flight()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        with self._lock:
            if flight.done:
                already_done = True
            else:
                already_done = False
                flight.async_futures.append(fut)
        if already_done:
            return self._raise_or_return(flight)
        return await fut

    @override
    async def acomplete(
        self,
        key: Hashable,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        self.complete(key, result=result, error=error)

    @override
    async def ais_active(self, key: Hashable) -> bool:
        return self.is_active(key)


def _set_future_result(fut: asyncio.Future[Any], result: Any) -> None:
    if not fut.done():
        fut.set_result(result)


def _set_future_exception(fut: asyncio.Future[Any], error: BaseException) -> None:
    if not fut.done():
        fut.set_exception(error)


def coalesce_key(input_: Any) -> str:
    """Build a coalesce key from an input value.

    Only the input value participates in the key. Configuration and call kwargs
    are ignored. Dictionary key ordering does not affect the key.

    Args:
        input_: Runnable input to key on.

    Returns:
        A stable string key for coalescing.
    """
    return dumps(input_, sort_keys=True)


def _reduce_chunks(chunks: Sequence[Any]) -> Any:
    if not chunks:
        return None
    output: Any = chunks[0]
    for chunk in chunks[1:]:
        try:
            output = output + chunk
        except TypeError:
            output = chunk
    return output


class RunnableCoalesce(RunnableSerializable[Input, Output]):
    """`Runnable` that coalesces concurrent identical invocations.

    Prefer constructing via `Runnable.with_coalesce()`.
    """

    bound: Runnable[Input, Output]
    """The underlying `Runnable` whose executions are coalesced."""

    backend: CoalesceBackend
    """Backend used to coordinate in-flight executions."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """Return `False`; coalesce wrappers are not serializable."""
        return False

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        """Get the namespace of the LangChain object.

        Returns:
            `["langchain_core", "runnables"]`
        """
        return ["langchain_core", "runnables"]

    @override
    def get_name(self, suffix: str | None = None, *, name: str | None = None) -> str:
        return self.bound.get_name(suffix, name=name)

    @property
    @override
    def InputType(self) -> type[Input]:
        return self.bound.InputType

    @property
    @override
    def OutputType(self) -> type[Output]:
        return self.bound.OutputType

    @override
    def get_input_schema(
        self, config: RunnableConfig | None = None
    ) -> type[BaseModel]:
        return self.bound.get_input_schema(config)

    @override
    def get_output_schema(
        self, config: RunnableConfig | None = None
    ) -> type[BaseModel]:
        return self.bound.get_output_schema(config)

    @property
    @override
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        return self.bound.config_specs

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        return self.bound.get_graph(config)

    def coalesce_info(self) -> CoalesceStats:
        """Return coalesce statistics from the shared backend.

        Returns:
            Current `CoalesceStats` for this wrapper's backend.
        """
        return self.backend.stats

    def coalesce_clear(self) -> None:
        """Cancel in-flight waiters and reset backend statistics.

        Waiters are cancelled with `asyncio.CancelledError`.
        """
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
        key = coalesce_key(input_)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if self.backend.register(key):
            try:
                result = self.bound.invoke(input_, child_config, **kwargs)
            except BaseException as e:
                self.backend.complete(key, error=e)
                raise
            else:
                self.backend.complete(key, result=[result])
                return result
        chunks = self.backend.join(key)
        return cast("Output", _reduce_chunks(chunks))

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
                await self.backend.acomplete(key, result=[result])
                return result
        chunks = await self.backend.ajoin(key)
        return cast("Output", _reduce_chunks(chunks))

    @override
    async def ainvoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Output:
        return await self._acall_with_config(self._ainvoke, input, config, **kwargs)

    def _stream(
        self,
        input_iter: Iterator[Input],
        run_manager: CallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Iterator[Output]:
        input_ = next(input_iter)
        key = coalesce_key(input_)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if self.backend.register(key):
            chunks: list[Output] = []
            try:
                for chunk in self.bound.stream(input_, child_config, **kwargs):
                    chunks.append(chunk)
                    yield chunk
            except BaseException as e:
                self.backend.complete(key, error=e)
                raise
            else:
                self.backend.complete(key, result=chunks)
        else:
            chunks = self.backend.join(key)
            yield from chunks

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        yield from self._transform_stream_with_config(
            iter([input]),
            self._stream,
            ensure_config(config),
            **kwargs,
        )

    async def _astream(
        self,
        input_iter: AsyncIterator[Input],
        run_manager: AsyncCallbackManagerForChainRun,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        input_ = await anext(input_iter)
        key = coalesce_key(input_)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if await self.backend.aregister(key):
            chunks: list[Output] = []
            try:
                async for chunk in self.bound.astream(input_, child_config, **kwargs):
                    chunks.append(chunk)
                    yield chunk
            except BaseException as e:
                await self.backend.acomplete(key, error=e)
                raise
            else:
                await self.backend.acomplete(key, result=chunks)
        else:
            chunks = await self.backend.ajoin(key)
            for chunk in chunks:
                yield chunk

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async for chunk in self._atransform_stream_with_config(
            _aiter_one(input),
            self._astream,
            ensure_config(config),
            **kwargs,
        ):
            yield chunk

    @override
    def batch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> Iterator[tuple[int, Output | Exception]]:
        """Run invoke in parallel, coalescing duplicates and yielding by key.

        When multiple inputs share a coalesce key, their results are yielded
        consecutively once that shared execution finishes.
        """
        if not inputs:
            return

        configs = get_config_list(config, len(inputs))
        key_to_indices: dict[str, list[int]] = {}
        for i, value in enumerate(inputs):
            key_to_indices.setdefault(coalesce_key(value), []).append(i)

        def invoke(
            i: int, input_: Input, conf: RunnableConfig
        ) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    out: Output | Exception = self.invoke(input_, conf, **kwargs)
                except Exception as e:
                    out = e
            else:
                out = self.invoke(input_, conf, **kwargs)
            return (i, out)

        if len(inputs) == 1:
            yield invoke(0, inputs[0], configs[0])
            return

        with get_executor_for_config(configs[0]) as executor:
            futures = {
                executor.submit(invoke, i, input_, conf): (coalesce_key(input_), i)
                for i, (input_, conf) in enumerate(zip(inputs, configs, strict=False))
            }
            remaining_keys = set(key_to_indices)
            try:
                while remaining_keys:
                    pending = [f for f in futures if not f.done()]
                    if not pending:
                        break
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        key, _idx = futures[fut]
                        if key not in remaining_keys:
                            continue
                        group_futures = [
                            f for f, (k, _) in futures.items() if k == key
                        ]
                        wait(group_futures)
                        by_index = {
                            futures[f][1]: f.result() for f in group_futures
                        }
                        for index in key_to_indices[key]:
                            yield by_index[index]
                        remaining_keys.discard(key)
            finally:
                for future in futures:
                    future.cancel()

    @override
    async def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> AsyncIterator[tuple[int, Output | Exception]]:
        """Async variant of `batch_as_completed` with coalesced duplicate yielding."""
        if not inputs:
            return

        configs = get_config_list(config, len(inputs))
        key_to_indices: dict[str, list[int]] = {}
        for i, value in enumerate(inputs):
            key_to_indices.setdefault(coalesce_key(value), []).append(i)

        async def ainvoke(
            i: int, input_: Input, conf: RunnableConfig
        ) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    out: Output | Exception = await self.ainvoke(
                        input_, conf, **kwargs
                    )
                except Exception as e:
                    out = e
            else:
                out = await self.ainvoke(input_, conf, **kwargs)
            return (i, out)

        tasks: dict[asyncio.Task[tuple[int, Output | Exception]], tuple[str, int]] = {}
        for i, (input_, conf) in enumerate(zip(inputs, configs, strict=False)):
            task = asyncio.create_task(ainvoke(i, input_, conf))
            tasks[task] = (coalesce_key(input_), i)

        remaining_keys = set(key_to_indices)
        try:
            while remaining_keys:
                pending = [t for t in tasks if not t.done()]
                if not pending:
                    break
                done, _ = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    key, _idx = tasks[task]
                    if key not in remaining_keys:
                        continue
                    group = [t for t, (k, _) in tasks.items() if k == key]
                    await asyncio.wait(group)
                    by_index = {tasks[t][1]: t.result() for t in group}
                    for index in key_to_indices[key]:
                        yield by_index[index]
                    remaining_keys.discard(key)
        finally:
            for task in tasks:
                task.cancel()

    @override
    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[Output]:
        yield from self.bound.transform(input, config, **kwargs)

    @override
    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        async for item in self.bound.atransform(input, config, **kwargs):
            yield item

    @override
    async def astream_events(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[StreamEvent]:
        async for event in self.bound.astream_events(input, config, **kwargs):
            yield event


async def _aiter_one(value: Input) -> AsyncIterator[Input]:
    yield value
