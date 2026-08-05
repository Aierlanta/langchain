"""Request coalescing for concurrent identical `Runnable` invocations.

When multiple callers invoke a `Runnable` with the same input concurrently, only
one underlying execution runs and all callers receive the result.
"""

from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    cast,
    overload,
)

from pydantic import ConfigDict
from typing_extensions import override

from langchain_core.load.dump import dumps
from langchain_core.runnables.base import Runnable, RunnableSerializable
from langchain_core.runnables.config import (
    RunnableConfig,
    ensure_config,
    get_async_callback_manager_for_config,
    get_callback_manager_for_config,
    get_config_list,
    get_executor_for_config,
    patch_config,
)
from langchain_core.runnables.utils import Input, Output

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence

    from langchain_core.runnables.graph import Graph


@dataclass(frozen=True)
class CoalesceStats:
    """Statistics for a coalesce backend.

    Attributes:
        active: Number of keys with an in-flight (not yet completed) execution.
        coalesced: Number of callers that joined an existing in-flight execution.
        total: Total number of `register` / `aregister` calls.
    """

    active: int
    coalesced: int
    total: int


class CoalesceBackend(ABC):
    """Backend coordinating in-flight request coalescing.

    Implementations must be safe for concurrent use from multiple threads and
    asyncio tasks.
    """

    @abstractmethod
    def register(self, key: str) -> bool:
        """Register interest in an in-flight execution for `key`.

        Args:
            key: Coalescing key (derived from the input value).

        Returns:
            `True` if the caller is the leader and should execute; `False` if the
                caller should `join` an existing in-flight execution.
        """

    @abstractmethod
    def join(self, key: str) -> Any:
        """Wait for the in-flight execution for `key` to complete.

        Args:
            key: Coalescing key previously passed to `register`.

        Returns:
            The result passed to `complete`.

        Raises:
            BaseException: The error passed to `complete`, if any.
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

        Args:
            key: Coalescing key previously registered by the leader.
            result: Successful result to deliver to joiners.
            error: Error to deliver to joiners (takes precedence over `result`).
        """

    @abstractmethod
    def is_active(self, key: str) -> bool:
        """Return whether `key` has an in-flight (not yet completed) execution.

        Args:
            key: Coalescing key to check.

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
            key: Coalescing key (derived from the input value).

        Returns:
            `True` if the caller is the leader and should execute; `False` if the
                caller should `ajoin` an existing in-flight execution.
        """
        return self.register(key)

    async def ajoin(self, key: str) -> Any:
        """Async variant of `join`.

        Args:
            key: Coalescing key previously passed to `aregister`.

        Returns:
            The result passed to `acomplete`.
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
            key: Coalescing key previously registered by the leader.
            result: Successful result to deliver to joiners.
            error: Error to deliver to joiners (takes precedence over `result`).
        """
        self.complete(key, result=result, error=error)

    async def ais_active(self, key: str) -> bool:
        """Async variant of `is_active`.

        Args:
            key: Coalescing key to check.

        Returns:
            `True` if an execution for `key` is in flight.
        """
        return self.is_active(key)


class _Entry:
    """Internal in-flight slot for `InMemoryCoalesceBackend`."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.done = False
        self.waiters = 0
        self.result: Any = None
        self.error: BaseException | None = None


class InMemoryCoalesceBackend(CoalesceBackend):
    """Thread-safe in-memory coalesce backend."""

    def __init__(self) -> None:
        """Create an empty in-memory backend."""
        self._lock = threading.RLock()
        self._entries: dict[str, _Entry] = {}
        self._cleanup_cond = threading.Condition(self._lock)
        self._coalesced = 0
        self._total = 0

    @override
    def register(self, key: str) -> bool:
        with self._lock:
            self._total += 1
            while True:
                entry = self._entries.get(key)
                if entry is None:
                    self._entries[key] = _Entry()
                    return True
                if not entry.done:
                    entry.waiters += 1
                    self._coalesced += 1
                    return False
                # Completed entry still draining joiners; wait for cleanup.
                self._cleanup_cond.wait()

    @override
    def join(self, key: str) -> Any:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                msg = f"No in-flight coalesce entry for key: {key!r}"
                raise KeyError(msg)
        entry.event.wait()
        try:
            if entry.error is not None:
                raise entry.error
            return entry.result
        finally:
            with self._lock:
                entry.waiters -= 1
                if (
                    entry.done
                    and entry.waiters <= 0
                    and self._entries.get(key) is entry
                ):
                    del self._entries[key]
                    self._cleanup_cond.notify_all()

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
            if entry is None:
                msg = f"No in-flight coalesce entry for key: {key!r}"
                raise KeyError(msg)
            entry.result = result
            entry.error = error
            entry.done = True
            if entry.waiters <= 0:
                del self._entries[key]
                self._cleanup_cond.notify_all()
        entry.event.set()

    @override
    def is_active(self, key: str) -> bool:
        with self._lock:
            entry = self._entries.get(key)
            return entry is not None and not entry.done

    @property
    @override
    def stats(self) -> CoalesceStats:
        with self._lock:
            active = sum(1 for entry in self._entries.values() if not entry.done)
            return CoalesceStats(
                active=active,
                coalesced=self._coalesced,
                total=self._total,
            )

    def clear(self) -> None:
        """Cancel all waiters and reset statistics.

        Joiners blocked in `join` / `ajoin` receive `asyncio.CancelledError`.
        """
        with self._lock:
            entries = list(self._entries.items())
            self._entries.clear()
            self._coalesced = 0
            self._total = 0
            self._cleanup_cond.notify_all()
        for _, entry in entries:
            entry.error = asyncio.CancelledError()
            entry.done = True
            entry.event.set()


def _coalesce_key(input_value: Any) -> str:
    """Build a coalescing key from an input value.

    Only the input value participates; configuration and kwargs are ignored.
    Dictionary key ordering does not affect the key.
    """
    return dumps(input_value, sort_keys=True)


class _CoalescePayload(NamedTuple):
    """Internal payload stored in the backend for invoke/stream results."""

    value: Any
    chunks: list[Any] | None = None


def _reduce_chunks(chunks: Sequence[Any]) -> Any:
    """Reduce streamed chunks the same way LCEL accumulates stream output."""
    if not chunks:
        return None
    output: Any = chunks[0]
    for chunk in chunks[1:]:
        try:
            output = output + chunk
        except TypeError:
            output = chunk
    return output


def _payload_value(payload: Any) -> Any:
    if isinstance(payload, _CoalescePayload):
        return payload.value
    return payload


def _payload_chunks(payload: Any) -> list[Any]:
    if isinstance(payload, _CoalescePayload):
        if payload.chunks is not None:
            return payload.chunks
        return [payload.value]
    return [payload]


class RunnableCoalesce(RunnableSerializable[Input, Output]):
    """`Runnable` that coalesces concurrent identical requests.

    Prefer creating instances via `Runnable.with_coalesce()`.
    """

    bound: Runnable[Input, Output]
    """The underlying `Runnable` that executes when this wrapper is the leader."""

    backend: CoalesceBackend
    """Backend coordinating in-flight coalescing state."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """Return `False`; coalesce wrappers are not serializable."""
        return False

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
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[Any]:
        return self.bound.get_input_schema(config)

    @override
    def get_output_schema(self, config: RunnableConfig | None = None) -> type[Any]:
        return self.bound.get_output_schema(config)

    @property
    @override
    def config_specs(self) -> list[Any]:
        return self.bound.config_specs

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        return self.bound.get_graph(config)

    def coalesce_info(self) -> CoalesceStats:
        """Return coalescing statistics from the backend.

        Returns:
            Current `CoalesceStats` for this wrapper's backend.
        """
        return self.backend.stats

    def coalesce_clear(self) -> None:
        """Cancel in-flight waiters and reset coalescing statistics.

        Waiters receive `asyncio.CancelledError`. If the backend is an
        `InMemoryCoalesceBackend`, statistics are reset to zero.
        """
        if isinstance(self.backend, InMemoryCoalesceBackend):
            self.backend.clear()
            return
        # Best-effort for custom backends: complete every active key we can see
        # is not exposed by the ABC, so only InMemory supports full clear.
        msg = (
            "coalesce_clear() requires InMemoryCoalesceBackend; "
            f"got {type(self.backend).__name__}"
        )
        raise TypeError(msg)

    def _invoke_bound(
        self,
        input_value: Input,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        return self.bound.invoke(input_value, config, **kwargs)

    async def _ainvoke_bound(
        self,
        input_value: Input,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        return await self.bound.ainvoke(input_value, config, **kwargs)

    @override
    def invoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Output:
        key = _coalesce_key(input)
        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        child_config = patch_config(config, callbacks=run_manager.get_child())
        try:
            if self.backend.register(key):
                try:
                    output = self._invoke_bound(input, child_config, **kwargs)
                except BaseException as e:
                    self.backend.complete(key, error=e)
                    raise
                else:
                    self.backend.complete(
                        key, result=_CoalescePayload(value=output, chunks=None)
                    )
            else:
                payload = self.backend.join(key)
                output = cast("Output", _payload_value(payload))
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
        key = _coalesce_key(input)
        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        child_config = patch_config(config, callbacks=run_manager.get_child())
        try:
            if await self.backend.aregister(key):
                try:
                    output = await self._ainvoke_bound(input, child_config, **kwargs)
                except BaseException as e:
                    await self.backend.acomplete(key, error=e)
                    raise
                else:
                    await self.backend.acomplete(
                        key, result=_CoalescePayload(value=output, chunks=None)
                    )
            else:
                payload = await self.backend.ajoin(key)
                output = cast("Output", _payload_value(payload))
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
        key = _coalesce_key(input)
        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        child_config = patch_config(config, callbacks=run_manager.get_child())
        chunks: list[Output] = []
        try:
            if self.backend.register(key):
                try:
                    for chunk in self.bound.stream(input, child_config, **kwargs):
                        chunks.append(chunk)
                        yield chunk
                except BaseException as e:
                    self.backend.complete(key, error=e)
                    raise
                else:
                    final = _reduce_chunks(chunks)
                    self.backend.complete(
                        key, result=_CoalescePayload(value=final, chunks=list(chunks))
                    )
            else:
                payload = self.backend.join(key)
                for chunk in _payload_chunks(payload):
                    chunks.append(chunk)
                    yield chunk
        except BaseException as e:
            run_manager.on_chain_error(e)
            raise
        else:
            run_manager.on_chain_end(_reduce_chunks(chunks))

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        key = _coalesce_key(input)
        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        child_config = patch_config(config, callbacks=run_manager.get_child())
        chunks: list[Output] = []
        try:
            if await self.backend.aregister(key):
                try:
                    async for chunk in self.bound.astream(
                        input, child_config, **kwargs
                    ):
                        chunks.append(chunk)
                        yield chunk
                except BaseException as e:
                    await self.backend.acomplete(key, error=e)
                    raise
                else:
                    final = _reduce_chunks(chunks)
                    await self.backend.acomplete(
                        key, result=_CoalescePayload(value=final, chunks=list(chunks))
                    )
            else:
                payload = await self.backend.ajoin(key)
                for chunk in _payload_chunks(payload):
                    chunks.append(chunk)
                    yield chunk
        except BaseException as e:
            await run_manager.on_chain_error(e)
            raise
        else:
            await run_manager.on_chain_end(_reduce_chunks(chunks))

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
        *,
        version: Literal["v1", "v2"] = "v2",
        **kwargs: Any | None,
    ) -> AsyncIterator[Any]:
        async for event in self.bound.astream_events(
            input, config, version=version, **kwargs
        ):
            yield event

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
        keys = [_coalesce_key(inp) for inp in inputs]
        key_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, key in enumerate(keys):
            key_to_indices[key].append(i)

        def run_one(i: int) -> tuple[int, str, Output | Exception]:
            try:
                out: Output | Exception = self.invoke(inputs[i], configs[i], **kwargs)
            except Exception as e:
                if return_exceptions:
                    out = e
                else:
                    raise
            return i, keys[i], out

        if len(inputs) == 1:
            _, key, out = run_one(0)
            for idx in key_to_indices[key]:
                yield idx, out
            return

        emitted: set[str] = set()
        key_outputs: dict[str, Output | Exception] = {}
        key_completed: dict[str, int] = defaultdict(int)
        with get_executor_for_config(configs[0]) as executor:
            futures: set[Future[tuple[int, str, Output | Exception]]] = {
                executor.submit(run_one, i) for i in range(len(inputs))
            }
            try:
                pending = set(futures)
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        _, key, out = fut.result()
                        key_outputs[key] = out
                        key_completed[key] += 1
                        if key not in emitted and key_completed[key] >= len(
                            key_to_indices[key]
                        ):
                            emitted.add(key)
                            for idx in key_to_indices[key]:
                                yield idx, key_outputs[key]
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
        **kwargs: Any,
    ) -> AsyncIterator[tuple[int, Output]]: ...

    @overload
    def abatch_as_completed(
        self,
        inputs: Sequence[Input],
        config: RunnableConfig | Sequence[RunnableConfig] | None = None,
        *,
        return_exceptions: Literal[True],
        **kwargs: Any,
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
        key_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, key in enumerate(keys):
            key_to_indices[key].append(i)

        async def run_one(i: int) -> tuple[int, str, Output | Exception]:
            try:
                out: Output | Exception = await self.ainvoke(
                    inputs[i], configs[i], **kwargs
                )
            except Exception as e:
                if return_exceptions:
                    out = e
                else:
                    raise
            return i, keys[i], out

        pending: set[asyncio.Task[tuple[int, str, Output | Exception]]] = {
            asyncio.create_task(run_one(i)) for i in range(len(inputs))
        }
        emitted: set[str] = set()
        key_outputs: dict[str, Output | Exception] = {}
        key_completed: dict[str, int] = defaultdict(int)
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    _, key, out = task.result()
                    key_outputs[key] = out
                    key_completed[key] += 1
                    if key not in emitted and key_completed[key] >= len(
                        key_to_indices[key]
                    ):
                        emitted.add(key)
                        for idx in key_to_indices[key]:
                            yield idx, key_outputs[key]
        finally:
            for task in pending:
                task.cancel()
