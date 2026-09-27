"""Owned input requests; the host supplies dispatch and owns all terminal UI."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass
from uuid import uuid4

from koder_agent.utils.async_tasks import await_owned_task


@dataclass(frozen=True)
class InputRequest:
    """One field addressed to a particular host session and UI generation."""

    request_id: str
    kind: str
    label: str
    default: str
    session_id: str
    ui_epoch: str
    context: str = ""
    # Display name of the subagent behind the request ("" = main session).
    # Bound by the producer from the child's own context (§13.3), never from
    # the arguments of the call being approved.
    requester: str = ""


async def _closed_dispatch(_request: InputRequest) -> str:
    """A retired port must not keep a bound Host callback alive."""
    raise EOFError("Input port is closed")


def _cancel_once(task: asyncio.Task) -> None:
    # Another owner may already be joining this same child's cleanup.
    if not task.done() and not task.cancelling():
        task.cancel()


async def _cancel_and_join(tasks: Iterable[asyncio.Task]) -> None:
    tasks = tuple(tasks)
    for task in tasks:
        _cancel_once(task)
    for task in tasks:
        with suppress(Exception, asyncio.CancelledError):
            await await_owned_task(task)


async def _wait_owned(task: asyncio.Task) -> None:
    """Separate child cancellation from cancellation of the waiting caller."""
    try:
        # Unlike directly awaiting the child, wait does not cancel the caller
        # when aclose cancels the child. The caller can check retirement first.
        await asyncio.wait((task,))
    except asyncio.CancelledError:
        _cancel_once(task)
        with suppress(Exception, asyncio.CancelledError):
            await await_owned_task(task)
        raise


class _InputLease:
    """A form's read capability, valid only inside its port.session context."""

    def __init__(self, port: InputPort, kind: str, request_id: str | None) -> None:
        self._port = port
        self._kind = kind
        self._request_id = request_id
        self._active = True
        self._tasks: set[asyncio.Task[str]] = set()

    def _check_active(self) -> None:
        self._port._check_active()
        if not self._active:
            raise EOFError("Input session is no longer active")

    async def read(
        self, label: str, *, default: str = "", context: str = "", requester: str = ""
    ) -> str:
        """Dispatch a fresh field, never reusing a previous field's identity."""
        self._check_active()
        field_id = uuid4().hex
        if self._request_id is not None:
            field_id = f"{self._request_id}:{field_id}"
        request = InputRequest(
            request_id=field_id,
            kind=self._kind,
            label=label,
            default=default,
            session_id=self._port.session_id,
            ui_epoch=self._port.ui_epoch,
            context=context,
            requester=requester,
        )

        async def dispatch() -> str:
            # Retirement may run after task creation but before its first step.
            self._check_active()
            try:
                return await self._port._dispatch(request)
            except KeyboardInterrupt as exc:
                # A child must not stop the loop or unrelated SDK owners.
                raise EOFError from exc

        task = asyncio.create_task(dispatch(), name="ui-input-dispatch")
        self._tasks.add(task)
        self._port._dispatch_tasks.add(task)
        try:
            await _wait_owned(task)
            # A host which suppresses cancellation cannot publish a late answer.
            self._check_active()
            return task.result()
        finally:
            self._tasks.discard(task)
            self._port._dispatch_tasks.discard(task)


class InputPort:
    """Serialize whole forms and own only their private input child tasks.

    ``dispatch`` must route to the host's separate response Buffer, not open a
    terminal reader. This module has no terminal dependency or stdin fallback.
    A port's identity is fixed; retire it with aclose before replacing its host.
    """

    def __init__(
        self,
        session_id: str,
        ui_epoch: str,
        dispatch: Callable[[InputRequest], Awaitable[str]],
    ) -> None:
        self._session_id = session_id
        self._ui_epoch = ui_epoch
        self._dispatch = dispatch
        self._active = True
        self._lock = asyncio.Lock()
        self._waiters: set[asyncio.Task[bool]] = set()
        self._dispatch_tasks: set[asyncio.Task[str]] = set()
        self._close_task: asyncio.Task[None] | None = None

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def ui_epoch(self) -> str:
        return self._ui_epoch

    def _check_active(self) -> None:
        if not self._active:
            raise EOFError("Input port is closed")

    @asynccontextmanager
    async def session(self, kind: str, request_id: str | None = None) -> AsyncIterator[_InputLease]:
        """Hold the port for the entire form, including gaps between fields.

        request_id is an optional correlation prefix; each read appends a fresh
        identifier, including retries and repeated uses of the same prefix.
        """
        self._check_active()
        acquire = asyncio.create_task(self._lock.acquire(), name="ui-input-acquire")
        self._waiters.add(acquire)
        lease = _InputLease(self, kind, request_id)
        try:
            await _wait_owned(acquire)
            self._check_active()
            acquire.result()
            self._waiters.discard(acquire)
            yield lease
        finally:
            self._waiters.discard(acquire)
            lease._active = False
            try:
                if lease._tasks:
                    await await_owned_task(asyncio.create_task(_cancel_and_join(lease._tasks)))
            finally:
                # Acquisition can win in the same turn as caller cancellation
                # or closure. Only this session may release its acquired lock.
                if acquire.done() and not acquire.cancelled() and acquire.exception() is None:
                    self._lock.release()

    async def aclose(self) -> None:
        """Reject reads, join owned children, then release the Host callback."""
        if self._close_task is None:
            self._active = False
            # Owned acquisition tasks let queued sessions fail without waiting
            # for a caller paused between fields to exit its context.
            tasks = (*self._waiters, *self._dispatch_tasks)

            async def close() -> None:
                await _cancel_and_join(tasks)
                # Keep this in the owned task so cancelling aclose's caller
                # cannot skip release or detach it from dispatch cleanup.
                self._dispatch = _closed_dispatch

            self._close_task = asyncio.create_task(close(), name="ui-input-close")
        await await_owned_task(self._close_task)


_input_port: ContextVar[InputPort | None] = ContextVar("owned_ui_input_port", default=None)


def get_input_port() -> InputPort | None:
    """Return only this task's captured owner; never discover a global Host."""
    return _input_port.get()


def bind_input_port(port: InputPort | None) -> Token:
    """Bind an owner, or explicitly mask inherited input for headless work."""
    if port is not None:
        port._check_active()
    return _input_port.set(port)


def reset_input_port(token: Token) -> None:
    # Inherited tasks retain the *old* port. Its owner's aclose, not a new
    # task's binding, determines whether those tasks may still request input.
    _input_port.reset(token)


@contextmanager
def input_port_scope(port: InputPort | None) -> Iterator[None]:
    token = bind_input_port(port)
    try:
        yield
    finally:
        reset_input_port(token)
