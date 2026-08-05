"""Request coalescing for concurrent identical `Runnable` invocations.

When multiple callers invoke a `Runnable` with the same input concurrently, only
one underlying execution runs and all callers receive the result.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from abc import ABC, abstractmethod
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Iterator,
    Sequence,
)
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
    overload,
)

from pydantic import ConfigDict
from typing_extensions import override

from langchain_core.runnables.base import Runnable, RunnableSerializable
from langchain_core.runnables.config import (
    RunnableConfig,
    ensure_config,
    get_async_callback_manager_for_config,
    get_callback_manager_for_config,
    get_config_list,
    get_executor_for_config,
    patch_config,
    set_config_context,
)
from langchain_core.runnables.utils import (
    ConfigurableFieldSpec,
    Input,
    Output,
    coro_with_context,
)

if TYPE_CHECKING:
    from langchain_core.runnables.graph import Graph
    from langchain_core.runnables.schema import StreamEvent
    from langchain_core.utils.pydantic import TypeBaseModel


@dataclass(frozen=True)
class CoalesceStats:
    """Statistics for a coalesce backend.

    Attributes:
        active: Number of keys with an in-flight execution.
        coalesced: Number of callers that joined an in-flight execution.
        total: Total number of `register` / `aregister` calls.
    """

    active: int
    coalesced: int
    total: int


@dataclass(frozen=True)
class _CoalescedStreamResult:
    """Internal marker storing stream chunks plus an invoke-compatible final value."""

    chunks: tuple[Any, ...]
    final: Any


def _make_coalesce_key(input_: Any) -> str:
    """Build a coalesce key from an input value.

    Only the input value participates. Dictionary key ordering is normalized via
    `sort_keys=True`.
    """
    try:
        return json.dumps(input_, sort_keys=True, default=repr, separators=(",", ":"))
    except (TypeError, ValueError):
        return repr(input_)


def _accumulate_chunks(chunks: list[Any]) -> Any:
    """Accumulate stream chunks into a final value when possible."""
    if not chunks:
        return None
    output: Any = chunks[0]
    for chunk in chunks[1:]:
        try:
            output = output + chunk
        except TypeError:
            return chunks[-1]
    return output


def _unwrap_invoke_result(result: Any) -> Any:
    if isinstance(result, _CoalescedStreamResult):
        return result.final
    return result


def _unwrap_stream_chunks(result: Any) -> tuple[Any, ...]:
    if isinstance(result, _CoalescedStreamResult):
        return result.chunks
    return (result,)


class CoalesceBackend(ABC):
    """Abstract backend coordinating in-flight coalesce state."""

    @abstractmethod
    def register(self, key: str) -> bool:
        """Register interest in `key`.

        Args:
            key: Coalesce key for the input.

        Returns:
            `True` if this caller should execute; `False` if it should join.
        """

    @abstractmethod
    def join(self, key: str) -> Any:
        """Wait for the in-flight execution for `key` and return its result.

        Args:
            key: Coalesce key for the input.

        Returns:
            The result produced by the leader.

        Raises:
            BaseException: The error raised by the leader, or
                `asyncio.CancelledError` if cleared while waiting.
        """

    @abstractmethod
    def complete(
        self,
        key: str,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Mark the execution for `key` as finished.

        Args:
            key: Coalesce key for the input.
            result: Successful result to deliver to joiners.
            error: Error to deliver to joiners.
        """

    @abstractmethod
    def is_active(self, key: str) -> bool:
        """Return whether `key` currently has an in-flight execution.

        Args:
            key: Coalesce key for the input.

        Returns:
            `True` if an execution for `key` is in flight.
        """

    @property
    @abstractmethod
    def stats(self) -> CoalesceStats:
        """Return current coalesce statistics."""

    @abstractmethod
    def clear(self) -> None:
        """Cancel waiters with `asyncio.CancelledError` and reset stats."""

    @abstractmethod
    async def aregister(self, key: str) -> bool:
        """Async variant of `register`.

        Args:
            key: Coalesce key for the input.

        Returns:
            `True` if this caller should execute; `False` if it should join.
        """

    @abstractmethod
    async def ajoin(self, key: str) -> Any:
        """Async variant of `join`.

        Args:
            key: Coalesce key for the input.

        Returns:
            The result produced by the leader.
        """

    @abstractmethod
    async def acomplete(
        self,
        key: str,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Async variant of `complete`.

        Args:
            key: Coalesce key for the input.
            result: Successful result to deliver to joiners.
            error: Error to deliver to joiners.
        """

    @abstractmethod
    async def ais_active(self, key: str) -> bool:
        """Async variant of `is_active`.

        Args:
            key: Coalesce key for the input.

        Returns:
            `True` if an execution for `key` is in flight.
        """


class _InFlightEntry:
    """State for a single in-flight coalesce key."""

    def __init__(self) -> None:
        self.sync_event = threading.Event()
        self._async_event: asyncio.Event | None = None
        self._async_loop: asyncio.AbstractEventLoop | None = None
        self.result: Any = None
        self.error: BaseException | None = None
        self._async_lock = threading.Lock()

    def ensure_async_event(self) -> asyncio.Event:
        """Create (or return) an asyncio event bound to the current loop."""
        with self._async_lock:
            loop = asyncio.get_running_loop()
            if self._async_event is None or self._async_loop is not loop:
                self._async_event = asyncio.Event()
                self._async_loop = loop
                if self.sync_event.is_set():
                    self._async_event.set()
            return self._async_event

    def settle(self, *, result: Any = None, error: BaseException | None = None) -> None:
        """Record the outcome and wake all waiters."""
        self.result = result
        self.error = error
        self.sync_event.set()
        with self._async_lock:
            if self._async_event is not None and self._async_loop is not None:
                try:
                    self._async_loop.call_soon_threadsafe(self._async_event.set)
                except RuntimeError:
                    # Loop may already be closed; sync waiters still wake.
                    self._async_event.set()


class InMemoryCoalesceBackend(CoalesceBackend):
    """Thread-safe in-memory coalesce backend."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, _InFlightEntry] = {}
        self._coalesced = 0
        self._total = 0
        # Capture the entry a joiner should wait on at `register` time so
        # `complete` can pop the key immediately without racing `join`.
        self._sync_join_entry = threading.local()
        self._async_join_entry: contextvars.ContextVar[_InFlightEntry | None] = (
            contextvars.ContextVar("inmemory_coalesce_join_entry", default=None)
        )

    def _set_sync_join_entry(self, entry: _InFlightEntry | None) -> None:
        self._sync_join_entry.entry = entry

    def _get_sync_join_entry(self) -> _InFlightEntry | None:
        return getattr(self._sync_join_entry, "entry", None)

    @override
    def register(self, key: str) -> bool:
        with self._lock:
            self._total += 1
            existing = self._entries.get(key)
            if existing is not None:
                self._coalesced += 1
                self._set_sync_join_entry(existing)
                return False
            self._entries[key] = _InFlightEntry()
            self._set_sync_join_entry(None)
            return True

    @override
    def join(self, key: str) -> Any:
        entry = self._get_sync_join_entry()
        if entry is None:
            with self._lock:
                entry = self._entries.get(key)
        self._set_sync_join_entry(None)
        if entry is None:
            # Entry was cleared between register and join.
            raise asyncio.CancelledError()
        entry.sync_event.wait()
        if entry.error is not None:
            raise entry.error
        return entry.result

    @override
    def complete(
        self,
        key: str,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            entry = self._entries.pop(key, None)
        if entry is None:
            return
        entry.settle(result=result, error=error)

    @override
    def is_active(self, key: str) -> bool:
        with self._lock:
            return key in self._entries

    @property
    @override
    def stats(self) -> CoalesceStats:
        with self._lock:
            return CoalesceStats(
                active=len(self._entries),
                coalesced=self._coalesced,
                total=self._total,
            )

    @override
    def clear(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
            self._coalesced = 0
            self._total = 0
        cancel = asyncio.CancelledError()
        for entry in entries:
            entry.settle(error=cancel)

    @override
    async def aregister(self, key: str) -> bool:
        with self._lock:
            self._total += 1
            existing = self._entries.get(key)
            if existing is not None:
                self._coalesced += 1
                self._async_join_entry.set(existing)
                return False
            self._entries[key] = _InFlightEntry()
            self._async_join_entry.set(None)
            return True

    @override
    async def ajoin(self, key: str) -> Any:
        entry = self._async_join_entry.get()
        if entry is None:
            with self._lock:
                entry = self._entries.get(key)
        self._async_join_entry.set(None)
        if entry is None:
            raise asyncio.CancelledError()
        event = entry.ensure_async_event()
        await event.wait()
        if entry.error is not None:
            raise entry.error
        return entry.result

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


class RunnableCoalesce(RunnableSerializable[Input, Output]):
    """`Runnable` wrapper that coalesces concurrent identical requests."""

    bound: Runnable[Input, Output]
    """The underlying `Runnable` whose executions are coalesced."""

    backend: CoalesceBackend
    """Backend that tracks in-flight keys and delivers results to joiners."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """Return `False`; coalesce backends are not serializable."""
        return False

    def __init__(
        self,
        *,
        bound: Runnable[Input, Output],
        backend: CoalesceBackend | None = None,
        **kwargs: Any,
    ) -> None:
        """Wrap `bound` with request coalescing.

        Args:
            bound: The `Runnable` to wrap.
            backend: Optional shared backend. When omitted, a new
                `InMemoryCoalesceBackend` is created.
            **kwargs: Forwarded to the pydantic base initializer.
        """
        resolved = backend if backend is not None else InMemoryCoalesceBackend()
        super().__init__(bound=bound, backend=resolved, **kwargs)

    @property
    @override
    def InputType(self) -> type[Input]:
        return self.bound.InputType

    @property
    @override
    def OutputType(self) -> type[Output]:
        return self.bound.OutputType

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> TypeBaseModel:
        return self.bound.get_input_schema(config)

    @override
    def get_output_schema(self, config: RunnableConfig | None = None) -> TypeBaseModel:
        return self.bound.get_output_schema(config)

    @property
    @override
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        return self.bound.config_specs

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        return self.bound.get_graph(config)

    @override
    def get_name(self, suffix: str | None = None, *, name: str | None = None) -> str:
        return self.bound.get_name(suffix, name=name)

    def coalesce_info(self) -> CoalesceStats:
        """Return coalesce statistics from the backend.

        Returns:
            Current `CoalesceStats` for this wrapper's backend.
        """
        return self.backend.stats

    def coalesce_clear(self) -> None:
        """Cancel in-flight waiters with `asyncio.CancelledError` and reset stats."""
        self.backend.clear()

    @override
    def invoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Output:
        config = ensure_config(config)
        key = _make_coalesce_key(input)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        try:
            if self.backend.register(key):
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        output = context.run(
                            self.bound.invoke, input, child_config, **kwargs
                        )
                except BaseException as e:
                    self.backend.complete(key, error=e)
                    raise
                else:
                    self.backend.complete(key, result=output)
            else:
                output = _unwrap_invoke_result(self.backend.join(key))
        except BaseException as e:
            run_manager.on_chain_error(e)
            raise
        else:
            run_manager.on_chain_end(output)
            return cast("Output", output)

    @override
    async def ainvoke(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Output:
        config = ensure_config(config)
        key = _make_coalesce_key(input)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        try:
            if await self.backend.aregister(key):
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        coro = context.run(
                            self.bound.ainvoke, input, child_config, **kwargs
                        )
                        output = await coro_with_context(coro, context)
                except BaseException as e:
                    await self.backend.acomplete(key, error=e)
                    raise
                else:
                    await self.backend.acomplete(key, result=output)
            else:
                output = _unwrap_invoke_result(await self.backend.ajoin(key))
        except BaseException as e:
            await run_manager.on_chain_error(e)
            raise
        else:
            await run_manager.on_chain_end(output)
            return cast("Output", output)

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        config = ensure_config(config)
        key = _make_coalesce_key(input)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        chunks: list[Output] = []
        final: Output | None = None
        try:
            if self.backend.register(key):
                settled = False
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        stream = context.run(
                            self.bound.stream, input, child_config, **kwargs
                        )
                        for chunk in stream:
                            chunks.append(chunk)
                            yield chunk
                    final = cast("Output", _accumulate_chunks(chunks))
                    self.backend.complete(
                        key,
                        result=_CoalescedStreamResult(
                            chunks=tuple(chunks), final=final
                        ),
                    )
                    settled = True
                except BaseException as e:
                    if not settled:
                        err: BaseException = (
                            asyncio.CancelledError()
                            if isinstance(e, GeneratorExit)
                            else e
                        )
                        self.backend.complete(key, error=err)
                    raise
            else:
                joined = self.backend.join(key)
                stream_chunks = cast(
                    "tuple[Output, ...]", _unwrap_stream_chunks(joined)
                )
                for chunk in stream_chunks:
                    chunks.append(chunk)
                    yield chunk
                final = cast("Output", _unwrap_invoke_result(joined))
        except BaseException as e:
            run_manager.on_chain_error(e)
            raise
        else:
            run_manager.on_chain_end(final)

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        config = ensure_config(config)
        key = _make_coalesce_key(input)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        chunks: list[Output] = []
        final: Output | None = None
        try:
            if await self.backend.aregister(key):
                settled = False
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        stream = context.run(
                            self.bound.astream, input, child_config, **kwargs
                        )
                        async for chunk in stream:
                            chunks.append(chunk)
                            yield chunk
                    final = cast("Output", _accumulate_chunks(chunks))
                    await self.backend.acomplete(
                        key,
                        result=_CoalescedStreamResult(
                            chunks=tuple(chunks), final=final
                        ),
                    )
                    settled = True
                except BaseException as e:
                    if not settled:
                        err: BaseException = (
                            asyncio.CancelledError()
                            if isinstance(e, (GeneratorExit, asyncio.CancelledError))
                            else e
                        )
                        await self.backend.acomplete(key, error=err)
                    raise
            else:
                joined = await self.backend.ajoin(key)
                stream_chunks = cast(
                    "tuple[Output, ...]", _unwrap_stream_chunks(joined)
                )
                for chunk in stream_chunks:
                    chunks.append(chunk)
                    yield chunk
                final = cast("Output", _unwrap_invoke_result(joined))
        except BaseException as e:
            await run_manager.on_chain_error(e)
            raise
        else:
            await run_manager.on_chain_end(final)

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
        keys = [_make_coalesce_key(inp) for inp in inputs]
        key_to_indices: dict[str, list[int]] = {}
        for i, key in enumerate(keys):
            key_to_indices.setdefault(key, []).append(i)

        def invoke(
            i: int, input_: Input, cfg: RunnableConfig
        ) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    out: Output | Exception = self.invoke(input_, cfg, **kwargs)
                except Exception as e:
                    out = e
            else:
                out = self.invoke(input_, cfg, **kwargs)
            return (i, out)

        if len(inputs) == 1:
            yield invoke(0, inputs[0], configs[0])
            return

        with get_executor_for_config(configs[0]) as executor:
            future_to_index = {
                executor.submit(invoke, i, input_, cfg): i
                for i, (input_, cfg) in enumerate(zip(inputs, configs, strict=True))
            }
            results: dict[int, Output | Exception] = {}
            remaining_by_key = {
                key: set(indices) for key, indices in key_to_indices.items()
            }
            pending = set(future_to_index)

            try:
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    completed_keys: list[str] = []
                    for fut in done:
                        index, value = fut.result()
                        results[index] = value
                        key = keys[index]
                        remaining_by_key[key].discard(index)
                        if not remaining_by_key[key]:
                            completed_keys.append(key)
                    for key in completed_keys:
                        for index in key_to_indices[key]:
                            yield (index, results[index])
            finally:
                for future in pending:
                    future.cancel()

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
        keys = [_make_coalesce_key(inp) for inp in inputs]
        key_to_indices: dict[str, list[int]] = {}
        for i, key in enumerate(keys):
            key_to_indices.setdefault(key, []).append(i)

        async def ainvoke(
            i: int, input_: Input, cfg: RunnableConfig
        ) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    out: Output | Exception = await self.ainvoke(input_, cfg, **kwargs)
                except Exception as e:
                    out = e
            else:
                out = await self.ainvoke(input_, cfg, **kwargs)
            return (i, out)

        if len(inputs) == 1:
            yield await ainvoke(0, inputs[0], configs[0])
            return

        tasks = {
            asyncio.create_task(ainvoke(i, input_, cfg)): i
            for i, (input_, cfg) in enumerate(zip(inputs, configs, strict=True))
        }
        results: dict[int, Output | Exception] = {}
        remaining_by_key = {key: set(indices) for key, indices in key_to_indices.items()}
        pending: set[asyncio.Task[tuple[int, Output | Exception]]] = set(tasks)

        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                completed_keys: list[str] = []
                for task in done:
                    index, value = task.result()
                    results[index] = value
                    key = keys[index]
                    remaining_by_key[key].discard(index)
                    if not remaining_by_key[key]:
                        completed_keys.append(key)
                for key in completed_keys:
                    for index in key_to_indices[key]:
                        yield (index, results[index])
        finally:
            for task in pending:
                task.cancel()

    @override
    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        yield from self.bound.transform(input, config, **kwargs)

    @override
    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async for item in self.bound.atransform(input, config, **kwargs):
            yield item

    @override
    def astream_events(  # type: ignore[override]
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[StreamEvent] | Awaitable[Any]:
        return self.bound.astream_events(input, config, **kwargs)

    @override
    def stream_events(  # type: ignore[override]
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[StreamEvent] | Iterator[Any]:
        return self.bound.stream_events(input, config, **kwargs)
