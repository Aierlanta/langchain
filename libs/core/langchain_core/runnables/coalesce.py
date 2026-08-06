"""Request coalescing for concurrent identical `Runnable` invocations.

When multiple callers invoke a `Runnable` with the same input concurrently, coalescing
ensures only one underlying execution runs and all callers receive the same result.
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
    overload,
)

from typing_extensions import override

from langchain_core.load.dump import dumps
from langchain_core.runnables.base import Runnable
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
from langchain_core.runnables.utils import Input, Output, coro_with_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence

    from pydantic import BaseModel

    from langchain_core.runnables.graph import Graph
    from langchain_core.runnables.schema import StreamEvent
    from langchain_core.runnables.utils import ConfigurableFieldSpec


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


class CoalesceBackend(ABC):
    """Backend coordinating in-flight executions for request coalescing.

    Implementations must be safe to share across sync and async callers so that
    in-flight state is visible across invoke, stream, and batch methods.
    """

    @abstractmethod
    def register(self, key: str) -> bool:
        """Register interest in executing under `key`.

        Args:
            key: Coalesce key derived from the input value.

        Returns:
            `True` if the caller is the leader and should execute.
            `False` if the caller should `join` an in-flight execution.
        """

    @abstractmethod
    def join(self, key: str) -> Any:
        """Wait for the in-flight execution under `key` to complete.

        Args:
            key: Coalesce key previously passed to `register`.

        Returns:
            The result stored by `complete`.

        Raises:
            BaseException: The error stored by `complete`, or
                `asyncio.CancelledError` if the entry was cleared.
        """

    @abstractmethod
    def complete(
        self,
        key: str,
        *,
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Finish the in-flight execution under `key`.

        Args:
            key: Coalesce key for the finished execution.
            result: Successful result to deliver to waiters.
            error: Exception to raise in waiters.
        """

    @abstractmethod
    def is_active(self, key: str) -> bool:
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
    def clear(self) -> None:
        """Cancel waiters and reset all in-flight state and statistics.

        Waiters blocked in `join` / `ajoin` are resumed with
        `asyncio.CancelledError`.
        """

    async def aregister(self, key: str) -> bool:
        """Async variant of `register`.

        Args:
            key: Coalesce key derived from the input value.

        Returns:
            `True` if the caller is the leader and should execute.
        """
        return self.register(key)

    async def ajoin(self, key: str) -> Any:
        """Async variant of `join`.

        Args:
            key: Coalesce key previously passed to `aregister`.

        Returns:
            The result stored by `acomplete` / `complete`.
        """
        return await asyncio.to_thread(self.join, key)

    async def acomplete(
        self,
        key: str,
        *,
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Async variant of `complete`.

        Args:
            key: Coalesce key for the finished execution.
            result: Successful result to deliver to waiters.
            error: Exception to raise in waiters.
        """
        self.complete(key, result=result, error=error)

    async def ais_active(self, key: str) -> bool:
        """Async variant of `is_active`.

        Args:
            key: Coalesce key to check.

        Returns:
            `True` if an execution for `key` is in flight.
        """
        return self.is_active(key)


@dataclass
class _Entry:
    """In-flight coalesce entry shared by sync and async waiters."""

    event: threading.Event
    result: Any | None = None
    error: BaseException | None = None
    done: bool = False
    async_futures: list[asyncio.Future[Any]] | None = None

    def __post_init__(self) -> None:
        if self.async_futures is None:
            self.async_futures = []


class InMemoryCoalesceBackend(CoalesceBackend):
    """Thread-safe in-memory coalesce backend."""

    def __init__(self) -> None:
        """Create an empty in-memory backend."""
        self._lock = threading.RLock()
        self._entries: dict[str, _Entry] = {}
        self._total = 0
        self._coalesced = 0

    @override
    def register(self, key: str) -> bool:
        with self._lock:
            self._total += 1
            if key in self._entries:
                self._coalesced += 1
                return False
            self._entries[key] = _Entry(event=threading.Event())
            return True

    @override
    def join(self, key: str) -> Any:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                msg = f"No in-flight coalesce entry for key: {key!r}"
                raise KeyError(msg)
            if entry.done:
                return self._result_or_raise(entry)
            event = entry.event
        event.wait()
        return self._result_or_raise(entry)

    @override
    def complete(
        self,
        key: str,
        *,
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return
            entry.result = result
            entry.error = error
            entry.done = True
            entry.event.set()
            futures = list(entry.async_futures or [])
        for fut in futures:
            if fut.done():
                continue
            if error is not None:
                fut.get_loop().call_soon_threadsafe(fut.set_exception, error)
            else:
                fut.get_loop().call_soon_threadsafe(fut.set_result, result)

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
            self._total = 0
            self._coalesced = 0
        cancel = asyncio.CancelledError()
        for entry in entries:
            entry.error = cancel
            entry.done = True
            entry.event.set()
            for fut in list(entry.async_futures or []):
                if fut.done():
                    continue
                fut.get_loop().call_soon_threadsafe(
                    fut.set_exception, asyncio.CancelledError()
                )

    @override
    async def aregister(self, key: str) -> bool:
        return self.register(key)

    @override
    async def ajoin(self, key: str) -> Any:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                msg = f"No in-flight coalesce entry for key: {key!r}"
                raise KeyError(msg)
            if entry.done:
                return self._result_or_raise(entry)
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[Any] = loop.create_future()
            if entry.async_futures is None:
                entry.async_futures = []
            entry.async_futures.append(fut)
        return await fut

    @override
    async def acomplete(
        self,
        key: str,
        *,
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.complete(key, result=result, error=error)

    @override
    async def ais_active(self, key: str) -> bool:
        return self.is_active(key)

    @staticmethod
    def _result_or_raise(entry: _Entry) -> Any:
        if entry.error is not None:
            raise entry.error
        return entry.result


@dataclass(frozen=True)
class _CoalescePayload:
    """Internal payload stored by leaders for invoke and stream joiners."""

    value: Any
    chunks: tuple[Any, ...] | None = None


def _coalesce_key(input_value: Any) -> str:
    """Build a coalesce key from an input value.

    Only the input value participates. Dictionary key ordering does not affect the
    key because serialization sorts keys.
    """
    return dumps(input_value, sort_keys=True)


def _accumulate(final: Any | None, chunk: Any, *, supported: bool) -> tuple[Any, bool]:
    """Accumulate stream chunks into a final value when possible."""
    if not supported:
        return chunk, False
    if final is None:
        return chunk, True
    try:
        return final + chunk, True
    except TypeError:
        return chunk, False


class RunnableCoalesce(Runnable[Input, Output]):
    """`Runnable` wrapper that coalesces concurrent identical requests."""

    def __init__(
        self,
        bound: Runnable[Input, Output],
        *,
        backend: CoalesceBackend | None = None,
    ) -> None:
        """Wrap `bound` with request coalescing.

        Args:
            bound: The underlying `Runnable` to execute.
            backend: Coalesce backend. Defaults to a new
                `InMemoryCoalesceBackend`.
        """
        self.bound = bound
        self.backend: CoalesceBackend = backend or InMemoryCoalesceBackend()
        self.name: str | None = None

    def coalesce_info(self) -> CoalesceStats:
        """Return coalesce statistics from the backend.

        Returns:
            Current `CoalesceStats` for this wrapper's backend.
        """
        return self.backend.stats

    def coalesce_clear(self) -> None:
        """Cancel waiters with `asyncio.CancelledError` and reset stats."""
        self.backend.clear()

    @override
    def get_name(self, suffix: str | None = None, *, name: str | None = None) -> str:
        name = name or self.name or f"RunnableCoalesce<{self.bound.get_name()}>"
        return super().get_name(suffix, name=name)

    @property
    @override
    def InputType(self) -> type[Input]:
        return self.bound.InputType

    @property
    @override
    def OutputType(self) -> type[Output]:
        return self.bound.OutputType

    @override
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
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

    @override
    def invoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Output:
        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        key = _coalesce_key(input)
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
                    self.backend.complete(
                        key, result=_CoalescePayload(value=output, chunks=None)
                    )
                except BaseException as e:
                    self.backend.complete(key, error=e)
                    raise
            else:
                payload = self.backend.join(key)
                output = self._payload_value(payload)
        except BaseException as e:
            run_manager.on_chain_error(e)
            raise
        else:
            run_manager.on_chain_end(output)
            return output

    @override
    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Output:
        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        key = _coalesce_key(input)
        try:
            if await self.backend.aregister(key):
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        output = await coro_with_context(
                            self.bound.ainvoke(input, child_config, **kwargs),
                            context,
                        )
                    await self.backend.acomplete(
                        key, result=_CoalescePayload(value=output, chunks=None)
                    )
                except BaseException as e:
                    await self.backend.acomplete(key, error=e)
                    raise
            else:
                payload = await self.backend.ajoin(key)
                output = self._payload_value(payload)
        except BaseException as e:
            await run_manager.on_chain_error(e)
            raise
        else:
            await run_manager.on_chain_end(output)
            return output

    @override
    def stream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[Output]:
        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        key = _coalesce_key(input)
        final: Output | None = None
        final_supported = True
        try:
            if self.backend.register(key):
                chunks: list[Output] = []
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        iterator = context.run(
                            self.bound.stream, input, child_config, **kwargs
                        )
                        while True:
                            try:
                                chunk = context.run(next, iterator)
                            except StopIteration:
                                break
                            chunks.append(chunk)
                            final, final_supported = _accumulate(
                                final, chunk, supported=final_supported
                            )
                            yield chunk
                    self.backend.complete(
                        key,
                        result=_CoalescePayload(value=final, chunks=tuple(chunks)),
                    )
                except BaseException as e:
                    self.backend.complete(key, error=e)
                    raise
            else:
                payload = self.backend.join(key)
                for chunk in self._payload_chunks(payload):
                    final, final_supported = _accumulate(
                        final, chunk, supported=final_supported
                    )
                    yield chunk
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
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        key = _coalesce_key(input)
        final: Output | None = None
        final_supported = True
        try:
            if await self.backend.aregister(key):
                chunks: list[Output] = []
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config):
                        aiterator = self.bound.astream(input, child_config, **kwargs)
                        async for chunk in aiterator:
                            chunks.append(chunk)
                            final, final_supported = _accumulate(
                                final, chunk, supported=final_supported
                            )
                            yield chunk
                    await self.backend.acomplete(
                        key,
                        result=_CoalescePayload(value=final, chunks=tuple(chunks)),
                    )
                except BaseException as e:
                    await self.backend.acomplete(key, error=e)
                    raise
            else:
                payload = await self.backend.ajoin(key)
                for chunk in self._payload_chunks(payload):
                    final, final_supported = _accumulate(
                        final, chunk, supported=final_supported
                    )
                    yield chunk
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
        if not inputs:
            return

        configs = get_config_list(config, len(inputs))
        keys = [_coalesce_key(inp) for inp in inputs]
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

        results: dict[int, Output | Exception] = {}
        pending: dict[str, set[int]] = {
            key: set(indices) for key, indices in key_to_indices.items()
        }

        with get_executor_for_config(configs[0]) as executor:
            futures = {
                executor.submit(invoke, i, input_, cfg): i
                for i, (input_, cfg) in enumerate(zip(inputs, configs, strict=True))
            }
            try:
                while futures:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    ready_keys: list[str] = []
                    for fut in done:
                        i = futures.pop(fut)
                        idx, out = fut.result()
                        results[idx] = out
                        key = keys[idx]
                        pending[key].discard(idx)
                        if not pending[key]:
                            ready_keys.append(key)
                    for key in ready_keys:
                        for idx in key_to_indices[key]:
                            yield (idx, results[idx])
            finally:
                for future in futures:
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
        keys = [_coalesce_key(inp) for inp in inputs]
        key_to_indices: dict[str, list[int]] = {}
        for i, key in enumerate(keys):
            key_to_indices.setdefault(key, []).append(i)

        results: dict[int, Output | Exception] = {}
        pending: dict[str, set[int]] = {
            key: set(indices) for key, indices in key_to_indices.items()
        }

        async def ainvoke_task(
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

        tasks = {
            asyncio.create_task(ainvoke_task(i, input_, cfg)): i
            for i, (input_, cfg) in enumerate(zip(inputs, configs, strict=True))
        }
        try:
            while tasks:
                done, _ = await asyncio.wait(
                    tasks.keys(), return_when=asyncio.FIRST_COMPLETED
                )
                ready_keys: list[str] = []
                for task in done:
                    tasks.pop(task)
                    idx, out = task.result()
                    results[idx] = out
                    key = keys[idx]
                    pending[key].discard(idx)
                    if not pending[key]:
                        ready_keys.append(key)
                for key in ready_keys:
                    for idx in key_to_indices[key]:
                        yield (idx, results[idx])
        finally:
            for task in tasks:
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
        async for chunk in self.bound.atransform(input, config, **kwargs):
            yield chunk

    @override
    async def astream_events(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        async for event in self.bound.astream_events(input, config, **kwargs):
            yield event

    @staticmethod
    def _payload_value(payload: Any) -> Any:
        if isinstance(payload, _CoalescePayload):
            return payload.value
        return payload

    @staticmethod
    def _payload_chunks(payload: Any) -> Sequence[Any]:
        if isinstance(payload, _CoalescePayload):
            if payload.chunks is not None:
                return payload.chunks
            return (payload.value,)
        return (payload,)


__all__ = [
    "CoalesceBackend",
    "CoalesceStats",
    "InMemoryCoalesceBackend",
]
