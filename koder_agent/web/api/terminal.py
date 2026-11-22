"""Terminals for the session side panel: real shells on this machine, each behind a socket.

A terminal is a login shell on a pseudo-terminal, started in a project
directory with the gateway's environment. The gateway reads what the shell
prints whether or not a browser is attached and remembers the last 256 KiB,
so a page that reloads or reconnects gets its screen back. A shell that ends
stays listed, with its exit code and its last output, until the terminal is
deleted; stopping the gateway ends every shell.

The socket speaks JSON text frames. To the browser: ``snapshot`` first
(``data``: the remembered output in base64, ``alive``, ``exit_code``), then
``output`` (``data`` in base64) as the shell prints and one ``exit``
(``code``) when it ends. A browser that falls further behind than the
remembered output is sent a new ``snapshot`` instead of the backlog. From
the browser: ``input`` (``data``: text), ``resize`` (``cols``, ``rows``) and
``clear`` (forget the remembered output); a binary frame is input bytes as
they are. Anything else is ignored.

POSIX only. On Windows every endpoint answers 501.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import logging
import os
import secrets
import signal
import struct
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from aiohttp import WSCloseCode, WSMessage, WSMsgType, web

from ..http import ApiError, json_response, project_directory, read_json, text_field

try:  # Absent on Windows, where every endpoint answers 501.
    import fcntl
    import termios
except ImportError:
    fcntl = termios = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

POSIX = os.name == "posix" and fcntl is not None

MAX_TERMINALS = 8  # Shells running at once on one gateway.
MAX_ENDED = 8  # Ended shells still listed; the oldest is forgotten first.
SCROLLBACK_BYTES = 256 * 1024
READ_BYTES = 64 * 1024
INPUT_BACKLOG_BYTES = 1024 * 1024  # Typed or pasted text the pty has not taken yet.
MAX_FRAME_BYTES = 1024 * 1024
HANGUP_GRACE_SECONDS = 2.0
HEARTBEAT_SECONDS = 25
MAX_TITLE = 80
DEFAULT_COLS, DEFAULT_ROWS = 80, 24
MIN_COLS, MAX_COLS = 2, 1000
MIN_ROWS, MAX_ROWS = 1, 500

_FALLBACK_SHELLS = ("/bin/zsh", "/bin/bash", "/bin/sh")
# The gateway's own secret, and what described the terminal the gateway itself
# was started from: neither is true of a shell on a new pseudo-terminal.
_NOT_INHERITED = frozenset(
    {
        "KODER_WEB_TOKEN",
        "COLUMNS",
        "LINES",
        "TERM_PROGRAM",
        "TERM_PROGRAM_VERSION",
        "TERM_SESSION_ID",
        "ITERM_SESSION_ID",
        "LC_TERMINAL",
        "LC_TERMINAL_VERSION",
        "TMUX",
        "TMUX_PANE",
        "STY",
        "WINDOWID",
    }
)
# Runs in the child before it becomes the shell. The shell must find signals
# as a terminal leaves them, not as Python or the gateway's parent set them,
# and a new session has no controlling terminal (so no job control and no
# Ctrl+C) until its leader takes one.
_LAUNCHER = """\
import fcntl, os, signal, sys, termios
for number in range(1, signal.NSIG):
    try:
        signal.signal(number, signal.SIG_DFL)
    except (OSError, ValueError):
        pass
try:
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
except OSError:
    pass
try:
    os.execv(sys.argv[1], sys.argv[2:])
except OSError as error:
    sys.exit(f"{sys.argv[1]}: {error.strerror}")
"""


# -- the shell ---------------------------------------------------------------------


def _shell() -> str:
    """``$SHELL`` when it names a program, else the first common shell present."""
    for candidate in (os.environ.get("SHELL", ""), *_FALLBACK_SHELLS):
        if os.path.isabs(candidate) and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise ApiError(500, "No shell to start: $SHELL, /bin/zsh, /bin/bash and /bin/sh are missing.")


def _environment(shell: str) -> dict[str, str]:
    """The gateway's environment as a shell in a new terminal should see it."""
    environment = {name: value for name, value in os.environ.items() if name not in _NOT_INHERITED}
    environment.update(TERM="xterm-256color", COLORTERM="truecolor", SHELL=shell)
    return environment


def _set_window(descriptor: int, cols: int, rows: int) -> None:
    """Tell a pty its size; the job in its foreground is sent SIGWINCH."""
    fcntl.ioctl(descriptor, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def _open_pty(cols: int, rows: int) -> tuple[int, int]:
    """A pseudo-terminal of the given size that expects UTF-8: ``(master, slave)``."""
    master, slave = os.openpty()
    try:
        _set_window(slave, cols, rows)
        if hasattr(termios, "IUTF8"):
            attributes = termios.tcgetattr(slave)
            attributes[0] |= termios.IUTF8  # Erase a whole character, not its last byte.
            termios.tcsetattr(slave, termios.TCSANOW, attributes)
        os.set_blocking(master, False)
    except BaseException:
        os.close(master)
        os.close(slave)
        raise
    return master, slave


async def _start_shell(
    shell: str, cwd: str, cols: int, rows: int
) -> tuple[asyncio.subprocess.Process, int]:
    """Start ``shell`` as a login shell leading its own session on a new pty.

    Returns the process and the pty's master, which the caller owns. The
    program is entered through ``_LAUNCHER`` rather than a ``preexec_fn``,
    which is unsafe in a process that runs threads.
    """
    master, slave = _open_pty(cols, rows)
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-S",
            "-c",
            _LAUNCHER,
            shell,
            f"-{Path(shell).name}",  # A leading dash is how a shell is told it is a login shell.
            cwd=cwd,
            env=_environment(shell),
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
        )
    except BaseException:
        os.close(master)
        raise
    finally:
        os.close(slave)
    return process, master


# -- one terminal ------------------------------------------------------------------


class Terminal:
    """One shell on a pseudo-terminal and the tail of what it printed."""

    def __init__(
        self,
        terminal_id: str,
        title: str,
        cwd: str,
        process: asyncio.subprocess.Process,
        master: int,
    ) -> None:
        self.id = terminal_id
        self.title = title
        self.cwd = cwd
        self.pid = process.pid
        self.created = round(time.time(), 3)
        self.exit_code: int | None = None
        self.closed = False  # Deleted: viewers leave.
        self.printed = 0  # Bytes the shell has printed since it started.
        self._process = process
        self._master: int | None = master
        self._scrollback = bytearray()
        self._typed = bytearray()  # Input the pty has not accepted yet.
        self._watchers: set[asyncio.Event] = set()
        self._loop = asyncio.get_running_loop()
        self._loop.add_reader(master, self._read)
        self._ending = self._loop.create_task(self._end(), name=f"koder-web-terminal-{self.id}")

    @property
    def alive(self) -> bool:
        return self.exit_code is None

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "cwd": self.cwd,
            "pid": self.pid,
            "alive": self.alive,
            "exit_code": self.exit_code,
            "created": self.created,
        }

    # -- what the shell prints --

    def _read(self) -> None:
        """Take what the shell printed; runs whenever the pty has something."""
        try:
            data = os.read(self._master, READ_BYTES)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:  # Linux reports the far end closing as an error, not as an end.
            data = b""
        if data:
            self._remember(data)
        else:
            self._loop.remove_reader(self._master)

    def _remember(self, data: bytes) -> None:
        self.printed += len(data)
        self._scrollback += data
        excess = len(self._scrollback) - SCROLLBACK_BYTES
        if excess > 0:
            # Begin on a line where one starts nearby, so the snapshot does not
            # open in the middle of an escape sequence or a character.
            line = self._scrollback.find(b"\n", excess, excess + 4096) + 1
            del self._scrollback[: line or excess]
        self._notify()

    def screen(self) -> bytes:
        """The remembered output: what redraws this terminal in a new viewer."""
        return bytes(self._scrollback)

    def output_since(self, printed: int) -> bytes | None:
        """What the shell printed after its first ``printed`` bytes.

        ``None`` when part of that is no longer remembered, so the viewer
        needs the screen again.
        """
        missed = self.printed - printed
        if missed > len(self._scrollback):
            return None
        return bytes(self._scrollback[-missed:]) if missed else b""

    def clear(self) -> None:
        """Forget the remembered output, except the line being written (the prompt)."""
        del self._scrollback[: self._scrollback.rfind(b"\n") + 1]

    # -- viewers --

    def watch(self) -> asyncio.Event:
        """An event that is set whenever a viewer may have something to send."""
        changed = asyncio.Event()
        changed.set()
        self._watchers.add(changed)
        return changed

    def unwatch(self, changed: asyncio.Event) -> None:
        self._watchers.discard(changed)

    def _notify(self) -> None:
        for changed in self._watchers:
            changed.set()

    # -- what the person types --

    def write(self, data: bytes) -> None:
        """Type ``data`` into the shell.

        Dropped once the shell has ended, and while more is waiting than a
        person could have typed or pasted.
        """
        if self._master is None or len(self._typed) + len(data) > INPUT_BACKLOG_BYTES:
            return
        self._typed += data
        self._flush()

    def _flush(self) -> None:
        """Hand the pty as much pending input as it takes; wait for room for the rest."""
        try:
            taken = os.write(self._master, self._typed)
        except (BlockingIOError, InterruptedError):
            taken = 0
        except OSError:
            taken = len(self._typed)  # Nothing reads this pty any more.
        del self._typed[:taken]
        if self._typed:
            self._loop.add_writer(self._master, self._flush)
        else:
            self._loop.remove_writer(self._master)

    def resize(self, cols: int, rows: int) -> None:
        if self._master is not None:
            with suppress(OSError):
                _set_window(self._master, cols, rows)

    # -- its end --

    async def _end(self) -> None:
        """When the shell ends: keep its last output and exit code, release the pty."""
        status = await self._process.wait()
        self._drain()
        self._release()
        # Ended by signal N reads 128 + N, as a shell reports its own children.
        self.exit_code = status if status >= 0 else 128 - status
        self._notify()

    def _drain(self) -> None:
        """Take what the shell printed just before it ended."""
        for _ in range(16):
            if self._master is None:
                return
            try:
                data = os.read(self._master, READ_BYTES)
            except OSError:
                return
            if not data:
                return
            self._remember(data)

    def _release(self) -> None:
        """Stop watching the pty and close it; safe to repeat."""
        master, self._master = self._master, None
        if master is None:
            return
        self._loop.remove_reader(master)
        self._loop.remove_writer(master)
        self._typed.clear()
        os.close(master)

    def _signal(self, number: int) -> None:
        """Signal the process group the shell leads."""
        if self._process.returncode is None:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(self.pid, number)

    async def close(self) -> None:
        """Detach every viewer and end the shell.

        The shell's process group is hung up, and killed if it is still there
        after the grace. Closing the pty then hangs up whatever else holds it.
        """
        self.closed = True
        self._notify()
        for number in (signal.SIGHUP, signal.SIGKILL):
            if self._ending.done():
                break
            self._signal(number)
            await asyncio.wait({self._ending}, timeout=HANGUP_GRACE_SECONDS)
        self._release()


# -- every terminal of the gateway -------------------------------------------------


class Terminals:
    """The terminals of one gateway, in the order they were opened."""

    def __init__(self) -> None:
        self._terminals: dict[str, Terminal] = {}
        self._closing: set[asyncio.Future[None]] = set()
        self._starting = asyncio.Lock()
        self._stopped = False

    def get(self, terminal_id: str) -> Terminal | None:
        return self._terminals.get(terminal_id)

    def listed(self, cwd: str | None = None) -> list[Terminal]:
        """Every terminal, or those started in ``cwd``."""
        return [
            terminal for terminal in self._terminals.values() if cwd is None or terminal.cwd == cwd
        ]

    async def open(self, cwd: str, cols: int, rows: int, title: str = "") -> Terminal:
        """Start a shell in ``cwd``; refused while ``MAX_TERMINALS`` are running."""
        async with self._starting:
            if self._stopped:
                raise ApiError(503, "The gateway is stopping.")
            if sum(terminal.alive for terminal in self._terminals.values()) >= MAX_TERMINALS:
                raise ApiError(
                    409,
                    f"{MAX_TERMINALS} terminals are already running on this gateway. "
                    "Close one to open another.",
                )
            await self._forget_ended()
            shell = _shell()
            try:
                process, master = await _start_shell(shell, cwd, cols, rows)
            except OSError as error:
                reason = error.strerror or str(error)
                raise ApiError(500, f"Could not start {shell}: {reason}") from error
            terminal = Terminal(
                secrets.token_hex(8), title or self._name(shell, cwd), cwd, process, master
            )
            self._terminals[terminal.id] = terminal
            return terminal

    def _name(self, shell: str, cwd: str) -> str:
        """The shell's name, numbered when this project already has a terminal called that."""
        name = Path(shell).name
        taken = {terminal.title for terminal in self.listed(cwd)}
        candidates = itertools.chain([name], (f"{name} {number}" for number in itertools.count(2)))
        return next(candidate for candidate in candidates if candidate not in taken)

    async def _forget_ended(self) -> None:
        """Keep the newest ``MAX_ENDED`` ended terminals so a long-lived gateway stays small."""
        ended = [terminal for terminal in self._terminals.values() if not terminal.alive]
        for terminal in ended[: max(0, len(ended) - MAX_ENDED)]:
            del self._terminals[terminal.id]
            await terminal.close()

    async def close(self, terminal_id: str) -> bool:
        """End one terminal; ``False`` when there is none by that id."""
        terminal = self._terminals.pop(terminal_id, None)
        if terminal is None:
            return False
        await self._finish(terminal)
        return True

    async def _finish(self, terminal: Terminal) -> None:
        """Close ``terminal`` to the end, even if the caller stops waiting."""
        closing = asyncio.ensure_future(terminal.close())
        self._closing.add(closing)
        closing.add_done_callback(self._closing.discard)
        await asyncio.shield(closing)

    async def close_all(self) -> None:
        """End every shell; none is started afterwards."""
        async with self._starting:
            self._stopped = True
            terminals = list(self._terminals.values())
            self._terminals.clear()
        endings = (*self._closing, *(self._finish(terminal) for terminal in terminals))
        for result in await asyncio.gather(*endings, return_exceptions=True):
            if isinstance(result, Exception):
                logger.error("A terminal did not close cleanly", exc_info=result)


TERMINALS: web.AppKey[Terminals] = web.AppKey("terminals", Terminals)


# -- requests ----------------------------------------------------------------------


def _terminals(request: web.Request) -> Terminals:
    """The gateway's terminals; refused where there is no pseudo-terminal."""
    if not POSIX:
        raise ApiError(501, "Terminals need a POSIX pseudo-terminal, which Windows does not have.")
    return request.app[TERMINALS]


def _terminal(request: web.Request) -> Terminal:
    terminal = _terminals(request).get(request.match_info["id"])
    if terminal is None:
        raise ApiError(404, "No such terminal.")
    return terminal


def _bounded(value: int, least: int, most: int) -> int:
    return min(max(value, least), most)


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _window(body: dict[str, Any]) -> tuple[int, int]:
    """``(cols, rows)`` from a request body, kept within what a screen can be."""
    cols, rows = body.get("cols", DEFAULT_COLS), body.get("rows", DEFAULT_ROWS)
    if not _whole(cols) or not _whole(rows):
        raise ApiError(400, "`cols` and `rows` must be whole numbers.")
    return _bounded(cols, MIN_COLS, MAX_COLS), _bounded(rows, MIN_ROWS, MAX_ROWS)


def _title(body: dict[str, Any], *, required: bool) -> str:
    """A terminal's name on one line, without control characters."""
    text = text_field(body, "title", required=required, limit=MAX_TITLE)
    title = " ".join("".join(char if char.isprintable() else " " for char in text).split())
    if required and not title:
        raise ApiError(400, "`title` is required.")
    return title


async def list_terminals(request: web.Request) -> web.Response:
    terminals = _terminals(request)
    cwd = project_directory(request) if request.query.get("cwd") else None
    return json_response({"terminals": [item.describe() for item in terminals.listed(cwd)]})


async def create_terminal(request: web.Request) -> web.Response:
    terminals = _terminals(request)
    body = await read_json(request)
    cols, rows = _window(body)
    title = _title(body, required=False)
    cwd = project_directory(request, body.get("cwd"))
    terminal = await terminals.open(cwd, cols, rows, title)
    return json_response(terminal.describe(), status=201)


async def rename_terminal(request: web.Request) -> web.Response:
    terminal = _terminal(request)
    terminal.title = _title(await read_json(request), required=True)
    return json_response(terminal.describe())


async def delete_terminal(request: web.Request) -> web.Response:
    removed = await _terminals(request).close(request.match_info["id"])
    return json_response({"ok": True, "removed": removed})


# -- the socket --------------------------------------------------------------------


def _encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


async def _stream(socket: web.WebSocketResponse, terminal: Terminal) -> None:
    """Send one viewer the terminal's screen, then what it prints, then its exit.

    The viewer is brought up to date from the remembered output each time it
    is ready for more, so a slow browser costs no memory: it gets fewer,
    larger frames, or the screen again once it has missed more than is kept.
    Returns when the terminal is closed or the viewer is gone.
    """
    changed = terminal.watch()
    sent: int | None = None  # How much of the output this viewer has; None before the screen.
    told_exit = False
    try:
        while not terminal.closed:
            changed.clear()
            # Read together, with no await between: an exit code means all output is in.
            code, printed = terminal.exit_code, terminal.printed
            missed = None if sent is None else terminal.output_since(sent)
            frames: list[dict[str, Any]] = []
            if missed is None:
                screen = _encoded(terminal.screen())
                frames.append(
                    {"type": "snapshot", "data": screen, "alive": code is None, "exit_code": code}
                )
                told_exit = code is not None
            elif missed:
                frames.append({"type": "output", "data": _encoded(missed)})
            if code is not None and not told_exit:
                frames.append({"type": "exit", "code": code})
                told_exit = True
            sent = printed
            for frame in frames:
                await socket.send_str(json.dumps(frame))
            await changed.wait()
    except ConnectionError:
        return  # The viewer left while it was being written to.
    finally:
        terminal.unwatch(changed)


def _apply(terminal: Terminal, message: WSMessage) -> None:
    """Do what one frame from the browser asks; anything malformed is ignored."""
    if message.type is WSMsgType.BINARY:
        terminal.write(message.data)
        return
    if message.type is not WSMsgType.TEXT:
        return
    try:
        frame = json.loads(message.data)
    except (ValueError, RecursionError):
        return
    if not isinstance(frame, dict):
        return
    kind = frame.get("type")
    if kind == "input" and isinstance(frame.get("data"), str):
        terminal.write(frame["data"].encode("utf-8", "ignore"))
    elif kind == "resize" and _whole(frame.get("cols")) and _whole(frame.get("rows")):
        terminal.resize(
            _bounded(frame["cols"], MIN_COLS, MAX_COLS), _bounded(frame["rows"], MIN_ROWS, MAX_ROWS)
        )
    elif kind == "clear":
        terminal.clear()


async def _listen(socket: web.WebSocketResponse, terminal: Terminal) -> None:
    """Apply what the browser sends until it leaves."""
    async for message in socket:
        _apply(terminal, message)


async def attach(request: web.Request) -> web.WebSocketResponse:
    """The socket of one terminal: its frames are described at the top of this module."""
    terminal = _terminal(request)
    socket = web.WebSocketResponse(heartbeat=HEARTBEAT_SECONDS, max_msg_size=MAX_FRAME_BYTES)
    await socket.prepare(request)
    tasks = [
        asyncio.create_task(_stream(socket, terminal), name="koder-web-terminal-output"),
        asyncio.create_task(_listen(socket, terminal), name="koder-web-terminal-input"),
    ]
    try:
        # Either side ends the other: the terminal is closed, or the browser leaves.
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        for result in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(result, Exception):
                logger.error("A terminal socket failed", exc_info=result)
    await socket.close(
        code=WSCloseCode.GOING_AWAY if terminal.closed else WSCloseCode.OK,
        message=b"The terminal was closed." if terminal.closed else b"",
    )
    return socket


# -- wiring ------------------------------------------------------------------------


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/terminals", list_terminals)
    routes.add_post("/api/terminals", create_terminal)
    routes.add_patch("/api/terminals/{id}", rename_terminal)
    routes.add_delete("/api/terminals/{id}", delete_terminal)
    routes.add_get("/api/terminals/{id}/socket", attach)


def setup(app: web.Application) -> None:
    terminals = Terminals()
    app[TERMINALS] = terminals

    async def close_terminals(_app: web.Application) -> None:
        await terminals.close_all()

    # On shutdown so open sockets end before the server waits for them; on
    # cleanup for an application that is cleaned up without being shut down.
    app.on_shutdown.append(close_terminals)
    app.on_cleanup.append(close_terminals)
