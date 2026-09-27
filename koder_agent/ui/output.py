"""Task-local, epoch-bound compatibility routing for completed Rich output."""

from __future__ import annotations

import asyncio
import sys
import threading
import weakref
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .host import TerminalHost


class PresentationOwnedText(str):
    """A response with an existing Host writer, possibly deferred by details.

    This only prevents a command caller from adding a second final printer. It
    does not acknowledge native-history commit, tool execution or delivery.
    """


class OutputPort:
    def __init__(self, host: TerminalHost) -> None:
        self._host = weakref.ref(host)
        self.owner = host.state.owner
        self.loop = asyncio.get_running_loop()

    def emit(self, renderable: Any) -> None:
        def publish() -> None:
            host = self._host()
            if host is not None and not host.closed and host.state.owner == self.owner:
                host.add_output(renderable)

        try:
            same_loop = asyncio.get_running_loop() is self.loop
        except RuntimeError:
            same_loop = False
        if same_loop:
            publish()
        elif not self.loop.is_closed():
            self.loop.call_soon_threadsafe(publish)


_output_port: ContextVar[OutputPort | None] = ContextVar("koder_ui_output_port", default=None)


def bind_output(host: TerminalHost) -> Token:
    return _output_port.set(OutputPort(host))


def reset_output(token: Token) -> None:
    """Must run in the same task/context that called bind_output."""
    _output_port.reset(token)


def route_output(renderable: Any) -> bool:
    port = _output_port.get()
    if port is None:
        return False
    # A retired managed binding is handled by dropping late output, never by
    # borrowing an unrelated active terminal or the unscoped fallback.
    port.emit(renderable)
    return True


@dataclass(frozen=True)
class _ExternalText:
    text: str

    def render_section(self, width: int, *, detail: bool = False):
        from .panels.tools import render_result

        return render_result(self.text, width=width, detail=detail)


class HostStdout:
    """Bounded, literal compatibility output owned by one terminal.

    This is not an ANSI parser or a second terminal writer. Complete writes
    become Host sections, including writes from threads with no AppSession.
    While history is paused, coalesce raw-only bursts into a bounded batch.
    Explicit semantic-output barriers release that batch to preserve order.
    Explicitly report overflow; never block a producer on human input.
    File-descriptor/binary writes are not intercepted.
    """

    max_chars = 64 * 1024

    def __init__(self, host: TerminalHost, original) -> None:
        self._host = weakref.ref(host)
        self.owner = host.state.owner
        self.loop = asyncio.get_running_loop()
        self.original_stdout = original
        self._lock = threading.Lock()
        self._pending = ""
        self._omitted = 0
        self._scheduled = False
        self._last_key = None
        self._publishing = False
        self.closed = False

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("stdout requires text")
        managed = _output_port.get()
        if managed is not None and (
            managed.owner != self.owner or managed._host() is not self._host()
        ):
            # print() resolves global stdout when called, not when its task was
            # created. A known old task must not borrow the replacement capture.
            return len(text)
        with self._lock:
            if self.closed:
                # A producer retaining this retired handle must not borrow
                # the next session's terminal or fall back to unscoped output.
                return len(text)
            room = max(0, self.max_chars - len(self._pending))
            self._pending += text[:room]
            self._omitted += max(0, len(text) - room)
            if "\n" in text or self._omitted:
                self._schedule_locked()
        return len(text)

    def _schedule_locked(self) -> None:
        if self._scheduled or self.loop.is_closed():
            return
        self._scheduled = True
        try:
            self.loop.call_soon_threadsafe(self.drain)
        except RuntimeError:
            self._scheduled = False

    def flush(self) -> None:
        with self._lock:
            if not self.closed and self._pending:
                self._schedule_locked()

    def retire(self) -> None:
        """Stop admission, keeping accepted text for the final owned drain."""
        with self._lock:
            self.closed = True
        self.drain(force=True)

    def drain(self, *, force: bool = False) -> None:
        """Run only on the owning loop; the Host calls again after each commit."""
        if self._publishing:
            return
        host = self._host()
        with self._lock:
            self._scheduled = False
            if host is None or host.closed or host.state.owner != self.owner:
                self._pending = ""
                self._omitted = 0
                return
            if (
                not force
                and self._last_key is not None
                and not host.state.is_committed(self._last_key)
            ):
                return
            text, self._pending = self._pending, ""
            omitted, self._omitted = self._omitted, 0
        if omitted:
            text = f"… external output truncated: {omitted} characters not retained.\n" + text
        if not text:
            return
        from .segments import sanitize_text

        text = sanitize_text(text)
        self._publishing = True
        try:
            self._last_key = host.add_output(_ExternalText(text), text=text)
        finally:
            self._publishing = False

    def isatty(self) -> bool:
        return bool(getattr(self.original_stdout, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self.original_stdout.fileno()

    @property
    def encoding(self):
        return getattr(self.original_stdout, "encoding", None) or "utf-8"

    @property
    def errors(self):
        return getattr(self.original_stdout, "errors", None) or "strict"


def host_owns_terminal() -> bool:
    """True while a mounted next host owns the terminal (semantic or raw stdio)."""
    return (
        _output_port.get() is not None
        or isinstance(sys.stdout, HostStdout)
        or isinstance(sys.stderr, HostStdout)
    )


def raw_terminal_stream():
    """The real terminal stream, bypassing HostStdout's literal-text capture.

    Only for zero-width terminal controls (bell, OSC notifications) that must
    reach the emulator instead of being sanitized into scrollback text.
    """
    stream = sys.stdout
    if isinstance(stream, HostStdout):
        return stream.original_stdout
    return stream


@contextmanager
def capture_host_stdout(host: TerminalHost):
    """Route compatibility text for the mounted lifecycle, then restore streams."""
    original_stdout, original_stderr = sys.stdout, sys.stderr
    proxy = HostStdout(host, original_stdout)
    host.stdout_proxy = proxy
    sys.stdout = sys.stderr = proxy
    try:
        yield proxy
    finally:
        try:
            proxy.retire()
        finally:
            if sys.stdout is proxy:
                sys.stdout = original_stdout
            if sys.stderr is proxy:
                sys.stderr = original_stderr
