"""Request coalescing for concurrent identical `Runnable` invocations.

When multiple callers invoke a `Runnable` with the same input concurrently, only
one underlying execution runs and all callers receive the result.
"""

from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import (
    AsyncIterator,
    Iterator,
    Sequence,
)
from concurrent.futures import FIRST_COMPLETED, wait
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    cast,
    overload,
)

from pydantic import BaseModel, ConfigDict, PrivateAttr
from typing_extensions import Literal, override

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
    set_config_context,
)
from langchain_core.runnables.utils import (
    ConfigurableFieldSpec,
    Input,
    Output,
    add,
    coro_with_context,
    gated_coro,
    gather_with_concurrency,
)

if TYPE_CHECKING:
    from langchain_core.runnables.graph import Graph
    from langchain_core.runnables.schema import StreamEvent


class CoalesceStats(NamedTuple):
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
    """Backend that coordinates single-flight execution for coalesce keys."""

    @abstractmethod
    def register(self, key: str) -> bool:
        """Register interest in executing `key`.

        Args:
            key: Coalesce key derived from the input.

        Returns:
            `True` if this caller should execute (leader), `False` if it should
            `join` an in-flight execution.
        """

    @abstractmethod
    def join(self, key: str) -> Any:
        """Wait for the in-flight execution for `key` and return its result.

        Args:
            key: Coalesce key to join.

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
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Mark the execution for `key` as finished and wake joiners.

        Args:
            key: Coalesce key that finished.
            result: Successful result to deliver to joiners.
            error: Error to raise in joiners.
        """

    @abstractmethod
    def is_active(self, key: str) -> bool:
        """Return whether `key` currently has an in-flight execution.

        Args:
            key: Coalesce key to check.

        Returns:
            `True` if an execution is in flight for `key`.
        """

    @property
    @abstractmethod
    def stats(self) -> CoalesceStats:
        """Return current coalesce statistics."""

    async def aregister(self, key: str) -> bool:
        """Async variant of `register`.

        Args:
            key: Coalesce key derived from the input.

        Returns:
            `True` if this caller should execute (leader), `False` if it should
            `ajoin` an in-flight execution.
        """
        return self.register(key)

    async def ajoin(self, key: str) -> Any:
        """Async variant of `join`.

        Args:
            key: Coalesce key to join.

        Returns:
            The result passed to `complete` / `acomplete`.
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
            key: Coalesce key that finished.
            result: Successful result to deliver to joiners.
            error: Error to raise in joiners.
        """
        self.complete(key, result=result, error=error)

    async def ais_active(self, key: str) -> bool:
        """Async variant of `is_active`.

        Args:
            key: Coalesce key to check.

        Returns:
            `True` if an execution is in flight for `key`.
        """
        return self.is_active(key)


class _InFlight:
    """Internal state for one in-flight coalesce key."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        self.done = False
        self.async_waiters: list[asyncio.Future[Any]] = []
        self.lock = threading.Lock()


def _set_future_result(fut: asyncio.Future[Any], result: Any) -> None:
    if fut.done():
        return
    try:
        loop = fut.get_loop()
    except RuntimeError:
        return

    def _set() -> None:
        if not fut.done():
            fut.set_result(result)

    if loop.is_running():
        loop.call_soon_threadsafe(_set)
    else:
        _set()


def _set_future_exception(fut: asyncio.Future[Any], error: BaseException) -> None:
    if fut.done():
        return
    try:
        loop = fut.get_loop()
    except RuntimeError:
        return

    def _set() -> None:
        if not fut.done():
            fut.set_exception(error)

    if loop.is_running():
        loop.call_soon_threadsafe(_set)
    else:
        _set()


class InMemoryCoalesceBackend(CoalesceBackend):
    """Thread-safe in-memory coalesce backend."""

    def __init__(self) -> None:
        """Initialize an empty in-memory backend."""
        self._lock = threading.RLock()
        self._inflight: dict[str, _InFlight] = {}
        self._active = 0
        self._coalesced = 0
        self._total = 0

    @override
    def register(self, key: str) -> bool:
        with self._lock:
            self._total += 1
            existing = self._inflight.get(key)
            if existing is not None and not existing.done:
                self._coalesced += 1
                return False
            self._inflight[key] = _InFlight()
            self._active += 1
            return True

    @override
    def join(self, key: str) -> Any:
        with self._lock:
            entry = self._inflight.get(key)
            if entry is None:
                msg = f"No in-flight coalesce entry for key: {key!r}"
                raise KeyError(msg)
            if entry.done:
                if entry.error is not None:
                    raise entry.error
                return entry.result
        entry.event.wait()
        if entry.error is not None:
            raise entry.error
        return entry.result

    @override
    def complete(
        self,
        key: str,
        *,
        result: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            entry = self._inflight.pop(key, None)
            if entry is None:
                return
            self._active = max(0, self._active - 1)
            with entry.lock:
                entry.result = result
                entry.error = error
                entry.done = True
                waiters = list(entry.async_waiters)
                entry.async_waiters.clear()
            entry.event.set()
        for fut in waiters:
            if error is not None:
                _set_future_exception(fut, error)
            else:
                _set_future_result(fut, result)

    @override
    def is_active(self, key: str) -> bool:
        with self._lock:
            entry = self._inflight.get(key)
            return entry is not None and not entry.done

    @property
    @override
    def stats(self) -> CoalesceStats:
        with self._lock:
            return CoalesceStats(
                active=self._active,
                coalesced=self._coalesced,
                total=self._total,
            )

    @override
    async def aregister(self, key: str) -> bool:
        return self.register(key)

    @override
    async def ajoin(self, key: str) -> Any:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        with self._lock:
            entry = self._inflight.get(key)
            if entry is None:
                msg = f"No in-flight coalesce entry for key: {key!r}"
                raise KeyError(msg)
            with entry.lock:
                if entry.done:
                    if entry.error is not None:
                        raise entry.error
                    return entry.result
                entry.async_waiters.append(fut)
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

    def clear(self) -> None:
        """Cancel all waiters and reset statistics."""
        cancelled = asyncio.CancelledError()
        with self._lock:
            entries = list(self._inflight.values())
            self._inflight.clear()
            self._active = 0
            self._coalesced = 0
            self._total = 0
            waiters: list[asyncio.Future[Any]] = []
            for entry in entries:
                with entry.lock:
                    entry.error = cancelled
                    entry.done = True
                    waiters.extend(entry.async_waiters)
                    entry.async_waiters.clear()
                entry.event.set()
        for fut in waiters:
            _set_future_exception(fut, asyncio.CancelledError())


def coalesce_key(input_: Any) -> str:
    """Build a coalesce key from an input value.

    Only the input value participates in the key. Configuration and kwargs are
    ignored, and dictionary key ordering does not affect the result.

    Args:
        input_: The runnable input to key on.

    Returns:
        A stable string key for coalescing.
    """
    return dumps(input_, sort_keys=True)


def _reduce_chunks(chunks: Sequence[Any]) -> Any:
    """Reduce streamed chunks to a single value for invoke joiners / callbacks."""
    if not chunks:
        return None
    try:
        return add(chunks)
    except TypeError:
        return chunks[-1]


class _StreamResult:
    """Marker wrapping buffered stream chunks stored in the coalesce backend."""

    __slots__ = ("chunks",)

    def __init__(self, chunks: list[Any]) -> None:
        self.chunks = chunks


class RunnableCoalesce(RunnableSerializable[Input, Output]):
    """`Runnable` that coalesces concurrent identical requests.

    Prefer `runnable.with_coalesce()` over constructing this class directly.
    """

    bound: Runnable[Input, Output]
    """The underlying `Runnable` to execute."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    _backend: CoalesceBackend = PrivateAttr()

    def __init__(
        self,
        *,
        bound: Runnable[Input, Output],
        backend: CoalesceBackend | None = None,
        **kwargs: Any,
    ) -> None:
        """Create a coalescing wrapper.

        Args:
            bound: The underlying `Runnable` to execute.
            backend: Coalesce backend to use.

                If `None`, a new `InMemoryCoalesceBackend` is created.
            **kwargs: Forwarded to the pydantic model initializer.
        """
        super().__init__(bound=bound, **kwargs)
        object.__setattr__(
            self,
            "_backend",
            backend if backend is not None else InMemoryCoalesceBackend(),
        )

    @property
    def backend(self) -> CoalesceBackend:
        """The coalesce backend used by this wrapper."""
        return self._backend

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
    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        return self.bound.get_input_schema(config)

    @override
    def get_output_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        return self.bound.get_output_schema(config)

    @property
    @override
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        return self.bound.config_specs

    @override
    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        return self.bound.get_graph(config)

    def coalesce_info(self) -> CoalesceStats:
        """Return coalesce statistics from the backend.

        Returns:
            Current `CoalesceStats`.
        """
        return self._backend.stats

    def coalesce_clear(self) -> None:
        """Cancel in-flight waiters and reset coalesce statistics.

        Waiters are woken with `asyncio.CancelledError`.
        """
        clear = getattr(self._backend, "clear", None)
        if clear is None:
            msg = f"Backend {type(self._backend).__name__} does not support clear()"
            raise TypeError(msg)
        clear()

    def _join_value(self, value: Any) -> Output:
        if isinstance(value, _StreamResult):
            return cast("Output", _reduce_chunks(value.chunks))
        return cast("Output", value)

    def _join_chunks(self, value: Any) -> list[Any]:
        if isinstance(value, _StreamResult):
            return list(value.chunks)
        return [value]

    @override
    def invoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Output:
        key = coalesce_key(input)
        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        try:
            if self._backend.register(key):
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        output = context.run(
                            self.bound.invoke, input, child_config, **kwargs
                        )
                except BaseException as e:
                    self._backend.complete(key, error=e)
                    raise
                else:
                    self._backend.complete(key, result=output)
            else:
                output = self._join_value(self._backend.join(key))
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
        key = coalesce_key(input)
        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        try:
            if await self._backend.aregister(key):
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
                    await self._backend.acomplete(key, error=e)
                    raise
                else:
                    await self._backend.acomplete(key, result=output)
            else:
                output = self._join_value(await self._backend.ajoin(key))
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
        key = coalesce_key(input)
        config = ensure_config(config)
        callback_manager = get_callback_manager_for_config(config)
        run_manager = callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        final_output: Output | None = None
        final_output_supported = True
        try:
            if self._backend.register(key):
                chunks: list[Output] = []
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        stream = context.run(
                            self.bound.stream, input, child_config, **kwargs
                        )
                        while True:
                            try:
                                chunk = context.run(next, stream)
                            except StopIteration:
                                break
                            chunks.append(chunk)
                            yield chunk
                            if final_output_supported:
                                if final_output is None:
                                    final_output = chunk
                                else:
                                    try:
                                        final_output = final_output + chunk  # type: ignore[operator]
                                    except TypeError:
                                        final_output = chunk
                                        final_output_supported = False
                except BaseException as e:
                    self._backend.complete(key, error=e)
                    raise
                else:
                    self._backend.complete(key, result=_StreamResult(chunks))
            else:
                chunks = cast(
                    "list[Output]", self._join_chunks(self._backend.join(key))
                )
                for chunk in chunks:
                    yield chunk
                    if final_output_supported:
                        if final_output is None:
                            final_output = chunk
                        else:
                            try:
                                final_output = final_output + chunk  # type: ignore[operator]
                            except TypeError:
                                final_output = chunk
                                final_output_supported = False
        except BaseException as e:
            run_manager.on_chain_error(e)
            raise
        else:
            run_manager.on_chain_end(final_output)

    @override
    async def astream(
        self,
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[Output]:
        key = coalesce_key(input)
        config = ensure_config(config)
        callback_manager = get_async_callback_manager_for_config(config)
        run_manager = await callback_manager.on_chain_start(
            None,
            input,
            name=config.get("run_name") or self.get_name(),
            run_id=config.pop("run_id", None),
        )
        final_output: Output | None = None
        final_output_supported = True
        try:
            if await self._backend.aregister(key):
                chunks: list[Output] = []
                try:
                    child_config = patch_config(
                        config, callbacks=run_manager.get_child()
                    )
                    with set_config_context(child_config) as context:
                        stream = self.bound.astream(input, child_config, **kwargs)
                        while True:
                            try:
                                chunk = await coro_with_context(anext(stream), context)
                            except StopAsyncIteration:
                                break
                            chunks.append(chunk)
                            yield chunk
                            if final_output_supported:
                                if final_output is None:
                                    final_output = chunk
                                else:
                                    try:
                                        final_output = final_output + chunk  # type: ignore[operator]
                                    except TypeError:
                                        final_output = chunk
                                        final_output_supported = False
                except BaseException as e:
                    await self._backend.acomplete(key, error=e)
                    raise
                else:
                    await self._backend.acomplete(
                        key, result=_StreamResult(chunks)
                    )
            else:
                joined = await self._backend.ajoin(key)
                chunks = cast("list[Output]", self._join_chunks(joined))
                for chunk in chunks:
                    yield chunk
                    if final_output_supported:
                        if final_output is None:
                            final_output = chunk
                        else:
                            try:
                                final_output = final_output + chunk  # type: ignore[operator]
                            except TypeError:
                                final_output = chunk
                                final_output_supported = False
        except BaseException as e:
            await run_manager.on_chain_error(e)
            raise
        else:
            await run_manager.on_chain_end(final_output)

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
        key_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, input_ in enumerate(inputs):
            key_to_indices[coalesce_key(input_)].append(i)

        groups = list(key_to_indices.values())
        results: list[Output | Exception | None] = [None] * len(inputs)

        def process_group(indices: list[int]) -> None:
            for i, out in self._run_coalesced_group(
                indices,
                inputs,
                configs,
                return_exceptions=return_exceptions,
                **kwargs,
            ):
                results[i] = out

        if len(groups) == 1:
            process_group(groups[0])
        else:
            with get_executor_for_config(configs[0]) as executor:
                list(executor.map(process_group, groups))

        if not return_exceptions:
            for out in results:
                if isinstance(out, Exception):
                    raise out
        return cast("list[Output]", results)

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
        key_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, input_ in enumerate(inputs):
            key_to_indices[coalesce_key(input_)].append(i)

        groups = list(key_to_indices.values())
        results: list[Output | Exception | None] = [None] * len(inputs)

        async def process_group(indices: list[int]) -> None:
            for i, out in await self._arun_coalesced_group(
                indices,
                inputs,
                configs,
                return_exceptions=return_exceptions,
                **kwargs,
            ):
                results[i] = out

        await gather_with_concurrency(
            configs[0].get("max_concurrency"),
            *(process_group(group) for group in groups),
        )

        if not return_exceptions:
            for out in results:
                if isinstance(out, Exception):
                    raise out
        return cast("list[Output]", results)

    def _run_coalesced_group(
        self,
        indices: Sequence[int],
        inputs: Sequence[Input],
        configs: list[RunnableConfig],
        *,
        return_exceptions: bool,
        **kwargs: Any,
    ) -> list[tuple[int, Output | Exception]]:
        """Run all items for one coalesce key concurrently and return ordered results."""
        results: dict[int, Output | Exception] = {}
        errors: dict[int, BaseException] = {}

        def run(i: int) -> None:
            if return_exceptions:
                try:
                    results[i] = self.invoke(inputs[i], configs[i], **kwargs)
                except Exception as e:
                    results[i] = e
            else:
                try:
                    results[i] = self.invoke(inputs[i], configs[i], **kwargs)
                except BaseException as e:
                    errors[i] = e

        if len(indices) == 1:
            run(indices[0])
        else:
            threads = [threading.Thread(target=run, args=(i,)) for i in indices]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        if errors:
            raise next(iter(errors.values()))
        return [(i, results[i]) for i in indices]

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
        key_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, input_ in enumerate(inputs):
            key_to_indices[coalesce_key(input_)].append(i)

        groups = list(key_to_indices.values())

        if len(groups) == 1:
            yield from self._run_coalesced_group(
                groups[0],
                inputs,
                configs,
                return_exceptions=return_exceptions,
                **kwargs,
            )
            return

        with get_executor_for_config(configs[0]) as executor:
            futures = {
                executor.submit(
                    self._run_coalesced_group,
                    group,
                    inputs,
                    configs,
                    return_exceptions=return_exceptions,
                    **kwargs,
                ): group
                for group in groups
            }
            try:
                while futures:
                    done, not_done = wait(futures, return_when=FIRST_COMPLETED)
                    futures = {fut: futures[fut] for fut in not_done}
                    while done:
                        fut = done.pop()
                        # Yield coalesced duplicates consecutively.
                        yield from fut.result()
            finally:
                for future in futures:
                    future.cancel()

    async def _arun_coalesced_group(
        self,
        indices: Sequence[int],
        inputs: Sequence[Input],
        configs: list[RunnableConfig],
        *,
        return_exceptions: bool,
        **kwargs: Any,
    ) -> list[tuple[int, Output | Exception]]:
        """Async: run all items for one coalesce key and return ordered results."""

        async def run(i: int) -> tuple[int, Output | Exception]:
            if return_exceptions:
                try:
                    return i, await self.ainvoke(inputs[i], configs[i], **kwargs)
                except Exception as e:
                    return i, e
            return i, await self.ainvoke(inputs[i], configs[i], **kwargs)

        pairs = await asyncio.gather(*(run(i) for i in indices))
        by_index = dict(pairs)
        return [(i, by_index[i]) for i in indices]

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
        key_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, input_ in enumerate(inputs):
            key_to_indices[coalesce_key(input_)].append(i)

        groups = list(key_to_indices.values())
        max_concurrency = configs[0].get("max_concurrency") if configs else None
        semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency else None

        async def run_group(
            group: list[int],
        ) -> list[tuple[int, Output | Exception]]:
            coro = self._arun_coalesced_group(
                group,
                inputs,
                configs,
                return_exceptions=return_exceptions,
                **kwargs,
            )
            if semaphore is None:
                return await coro
            return await gated_coro(semaphore, coro)

        pending = {asyncio.create_task(run_group(group)): group for group in groups}
        try:
            while pending:
                done, _ = await asyncio.wait(
                    pending.keys(), return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    pending.pop(task)
                    # Yield coalesced duplicates consecutively.
                    for item in task.result():
                        yield item
        finally:
            for task in pending:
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
        input: Input,
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> AsyncIterator[StreamEvent]:
        async for item in self.bound.astream_events(input, config, **kwargs):
            yield item
