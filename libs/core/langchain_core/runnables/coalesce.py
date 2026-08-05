"""Request coalescing for concurrent identical `Runnable` invocations.

When multiple callers invoke a `Runnable` with the same input concurrently,
coalescing ensures only one underlying execution runs and all callers receive
the same result.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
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
    ensure_config,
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
        active: Number of keys with an in-flight execution.
        coalesced: Number of callers that joined an in-flight execution.
        total: Total number of `register` / `aregister` calls.
    """

    active: int
    coalesced: int
    total: int


class CoalesceBackend(ABC):
    """Abstract backend storing in-flight coalesced executions.

    Implementations must be safe to share across sync and async callers and
    across invoke/stream/batch methods of a single coalescing wrapper.
    """

    @abstractmethod
    def register(self, key: Any) -> bool:
        """Register interest in an in-flight execution for `key`.

        Args:
            key: Coalescing key for the input.

        Returns:
            `True` if the caller is the leader and should execute.
            `False` if the caller should `join` an in-flight execution.
        """

    @abstractmethod
    def join(self, key: Any) -> Any:
        """Block until the in-flight execution for `key` completes.

        Args:
            key: Coalescing key previously registered as a joiner.

        Returns:
            The result passed to `complete`.

        Raises:
            BaseException: The error passed to `complete`, or
                `asyncio.CancelledError` if cleared while waiting.
        """

    @abstractmethod
    def complete(
        self,
        key: Any,
        *,
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Mark the in-flight execution for `key` as finished.

        Args:
            key: Coalescing key for the leader execution.
            result: Successful result to deliver to joiners.
            error: Exception to deliver to joiners.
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
        """Return current coalesce statistics."""

    @abstractmethod
    def clear(self) -> None:
        """Cancel all waiters and reset in-flight state and statistics."""

    async def aregister(self, key: Any) -> bool:
        """Async variant of `register`.

        Args:
            key: Coalescing key for the input.

        Returns:
            `True` if the caller is the leader and should execute.
        """
        return self.register(key)

    async def ajoin(self, key: Any) -> Any:
        """Async variant of `join`.

        Args:
            key: Coalescing key previously registered as a joiner.

        Returns:
            The result passed to `acomplete` / `complete`.
        """
        return await asyncio.to_thread(self.join, key)

    async def acomplete(
        self,
        key: Any,
        *,
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Async variant of `complete`.

        Args:
            key: Coalescing key for the leader execution.
            result: Successful result to deliver to joiners.
            error: Exception to deliver to joiners.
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


@dataclass
class _Slot:
    """In-flight slot for a single coalesce key."""

    future: concurrent.futures.Future[Any]
    joiners: int = 0


class InMemoryCoalesceBackend(CoalesceBackend):
    """Thread-safe in-memory coalesce backend.

    Sync and async waiters share the same in-flight map so coalescing is visible
    across invoke/stream/batch methods and across threads/event loops.
    """

    def __init__(self) -> None:
        """Initialize an empty in-memory backend."""
        self._lock = threading.Lock()
        self._slots: dict[Any, _Slot] = {}
        self._total = 0
        self._coalesced = 0

    @override
    def register(self, key: Any) -> bool:
        with self._lock:
            self._total += 1
            slot = self._slots.get(key)
            if slot is not None and not slot.future.done():
                slot.joiners += 1
                self._coalesced += 1
                return False
            self._slots[key] = _Slot(future=concurrent.futures.Future())
            return True

    @override
    def join(self, key: Any) -> Any:
        with self._lock:
            slot = self._slots[key]
            fut = slot.future
        try:
            return fut.result()
        finally:
            self._release_joiner(key, slot)

    @override
    def complete(
        self,
        key: Any,
        *,
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            slot = self._slots.get(key)
            if slot is None or slot.future.done():
                return
            fut = slot.future
            joiners = slot.joiners
        if error is not None:
            fut.set_exception(error)
        else:
            fut.set_result(result)
        if joiners == 0:
            with self._lock:
                if self._slots.get(key) is slot and slot.future.done():
                    del self._slots[key]

    @override
    def is_active(self, key: Any) -> bool:
        with self._lock:
            slot = self._slots.get(key)
            return slot is not None and not slot.future.done()

    @property
    @override
    def stats(self) -> CoalesceStats:
        with self._lock:
            active = sum(1 for slot in self._slots.values() if not slot.future.done())
            return CoalesceStats(
                active=active,
                coalesced=self._coalesced,
                total=self._total,
            )

    @override
    def clear(self) -> None:
        with self._lock:
            slots = list(self._slots.values())
            self._slots.clear()
            self._total = 0
            self._coalesced = 0
        for slot in slots:
            if not slot.future.done():
                slot.future.set_exception(asyncio.CancelledError())

    @override
    async def ajoin(self, key: Any) -> Any:
        with self._lock:
            slot = self._slots[key]
            fut = slot.future
        try:
            return await asyncio.wrap_future(fut)
        finally:
            self._release_joiner(key, slot)

    def _release_joiner(self, key: Any, slot: _Slot) -> None:
        with self._lock:
            slot.joiners -= 1
            if (
                slot.future.done()
                and slot.joiners <= 0
                and self._slots.get(key) is slot
            ):
                del self._slots[key]


@dataclass(frozen=True)
class _CoalesceValue:
    """Internal result envelope shared between invoke and stream coalescing."""

    value: Any
    chunks: tuple[Any, ...] | None = None


def _coalesce_key(input_value: Any) -> str:
    """Build a coalesce key from an input value.

    Only the input value participates. Dictionary key ordering is normalized so
    that semantically equal mappings share a key. Configuration and kwargs are
    intentionally ignored by callers of this helper.
    """
    try:
        return dumps(input_value, sort_keys=True)
    except Exception:
        return repr(input_value)


def _accumulate_chunks(chunks: Sequence[Any]) -> Any:
    """Accumulate stream chunks into a final output value."""
    if not chunks:
        return None
    final: Any = chunks[0]
    for chunk in chunks[1:]:
        try:
            final = final + chunk
        except TypeError:
            final = chunk
    return final


class RunnableCoalesce(RunnableBindingBase[Input, Output]):  # type: ignore[no-redef]
    """`Runnable` that coalesces concurrent identical requests.

    Prefer constructing via `Runnable.with_coalesce()`.
    """

    backend: CoalesceBackend = Field(default_factory=InMemoryCoalesceBackend)
    """Backend that tracks in-flight executions and delivers results to joiners."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        """Return `False`; coalesce wrappers hold live in-flight state."""
        return False

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        """Delegate graph construction to the wrapped `Runnable` unchanged."""
        return self.bound.get_graph(config)

    def coalesce_info(self) -> CoalesceStats:
        """Return coalesce statistics from the backing store.

        Returns:
            Current `CoalesceStats` for this wrapper's backend.
        """
        return self.backend.stats

    def coalesce_clear(self) -> None:
        """Cancel in-flight waiters and reset coalesce statistics.

        Waiting joiners receive `asyncio.CancelledError`.
        """
        self.backend.clear()

    def _invoke(
        self,
        input: Input,
        run_manager: Any,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        key = _coalesce_key(input)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if self.backend.register(key):
            try:
                output = self.bound.invoke(input, child_config, **kwargs)
            except BaseException as e:
                self.backend.complete(key, error=e)
                raise
            else:
                self.backend.complete(key, result=_CoalesceValue(output))
                return output
        joined = self.backend.join(key)
        return cast("Output", _unwrap_value(joined))

    @override
    def invoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Output:
        return self._call_with_config(self._invoke, input, config, **kwargs)

    async def _ainvoke(
        self,
        input: Input,
        run_manager: Any,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Output:
        key = _coalesce_key(input)
        child_config = patch_config(config, callbacks=run_manager.get_child())
        if await self.backend.aregister(key):
            try:
                output = await self.bound.ainvoke(input, child_config, **kwargs)
            except BaseException as e:
                await self.backend.acomplete(key, error=e)
                raise
            else:
                await self.backend.acomplete(key, result=_CoalesceValue(output))
                return output
        joined = await self.backend.ajoin(key)
        return cast("Output", _unwrap_value(joined))

    @override
    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Output:
        return await self._acall_with_config(self._ainvoke, input, config, **kwargs)

    def _stream(
        self,
        input_iter: Iterator[Input],
        run_manager: Any,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> Iterator[Output]:
        input_ = next(input_iter)
        key = _coalesce_key(input_)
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
                final = _accumulate_chunks(chunks)
                self.backend.complete(key, result=_CoalesceValue(final, tuple(chunks)))
                return
        joined = self.backend.join(key)
        yield from _iter_joined_chunks(joined)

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
            config,
            **kwargs,
        )

    async def _astream(
        self,
        input_iter: AsyncIterator[Input],
        run_manager: Any,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        input_ = await input_iter.__anext__()
        key = _coalesce_key(input_)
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
                final = _accumulate_chunks(chunks)
                await self.backend.acomplete(
                    key, result=_CoalesceValue(final, tuple(chunks))
                )
                return
        joined = await self.backend.ajoin(key)
        for chunk in _iter_joined_chunks(joined):
            yield chunk

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        async for item in self._atransform_stream_with_config(
            _aiter_single(input),
            self._astream,
            config,
            **kwargs,
        ):
            yield item

    @override
    def batch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[Output]:
        # Use base `Runnable.batch` so each item goes through coalescing `invoke`.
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

        with get_executor_for_config(ensure_config(configs[0])) as executor:
            future_to_index = {
                executor.submit(invoke, i, input_, cfg): i
                for i, (input_, cfg) in enumerate(zip(inputs, configs, strict=False))
            }
            pending = set(future_to_index)
            yielded: set[int] = set()
            try:
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    # Collect keys that had at least one completion this round.
                    ready_keys: list[str] = []
                    seen_keys: set[str] = set()
                    for fut in done:
                        idx = future_to_index[fut]
                        key = keys[idx]
                        if key not in seen_keys:
                            seen_keys.add(key)
                            ready_keys.append(key)
                    for key in ready_keys:
                        group = key_to_indices[key]
                        group_futs = [
                            f
                            for f, idx in future_to_index.items()
                            if idx in group and idx not in yielded
                        ]
                        wait(group_futs)
                        pending -= set(group_futs)
                        for idx in group:
                            if idx in yielded:
                                continue
                            fut = next(
                                f for f, i in future_to_index.items() if i == idx
                            )
                            yield fut.result()
                            yielded.add(idx)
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
        keys = [_coalesce_key(inp) for inp in inputs]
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

        tasks = {
            asyncio.create_task(ainvoke(i, input_, cfg)): i
            for i, (input_, cfg) in enumerate(zip(inputs, configs, strict=False))
        }
        pending: set[asyncio.Task[tuple[int, Output | Exception]]] = set(tasks)
        yielded: set[int] = set()
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                ready_keys: list[str] = []
                seen_keys: set[str] = set()
                for task in done:
                    idx = tasks[task]
                    key = keys[idx]
                    if key not in seen_keys:
                        seen_keys.add(key)
                        ready_keys.append(key)
                for key in ready_keys:
                    group = key_to_indices[key]
                    group_tasks = [
                        t
                        for t, idx in tasks.items()
                        if idx in group and idx not in yielded
                    ]
                    if group_tasks:
                        await asyncio.wait(group_tasks)
                    pending -= set(group_tasks)
                    for idx in group:
                        if idx in yielded:
                            continue
                        task = next(t for t, i in tasks.items() if i == idx)
                        yield task.result()
                        yielded.add(idx)
        finally:
            for task in pending:
                task.cancel()


def _unwrap_value(joined: Any) -> Any:
    if isinstance(joined, _CoalesceValue):
        return joined.value
    return joined


def _iter_joined_chunks(joined: Any) -> Iterator[Any]:
    if isinstance(joined, _CoalesceValue):
        if joined.chunks is not None:
            yield from joined.chunks
        else:
            yield joined.value
    else:
        yield joined


async def _aiter_single(value: Input) -> AsyncIterator[Input]:
    yield value
