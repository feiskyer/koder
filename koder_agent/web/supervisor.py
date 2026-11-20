"""Own the live sessions: one worker process each, a reduced snapshot, subscribers.

A browser may connect long after a turn began, or reconnect in the middle of
one. The supervisor therefore reduces every worker event into a snapshot of
the session (ordered transcript blocks, open requests, queue, status) and
numbers the events. A subscriber receives the snapshot once and then only the
events after it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .protocol import MAX_LINE_BYTES, decode, encode

logger = logging.getLogger(__name__)

Listener = Callable[[dict[str, Any]], None]

# Events kept for a subscriber that reconnects; older gaps are served a snapshot.
EVENT_LOG_SIZE = 4000
START_TIMEOUT = 120.0
STOP_TIMEOUT = 45.0
RPC_TIMEOUT = 20.0


class SessionError(Exception):
    """A request the session cannot serve right now, with a client-facing reason."""


@dataclass
class SessionOptions:
    """What starts a worker: where it runs and the CLI options it is given."""

    cwd: str
    agent: str | None = None
    bare: bool = False
    system_prompt: str | None = None
    append_system_prompt: str | None = None
    plugin_dirs: list[str] = field(default_factory=list)
    channels: str | None = None
    name: str | None = None
    # Any other `koder` session option, exactly as typed on the command line.
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    def arguments(self, session_id: str) -> list[str]:
        arguments = ["--session", session_id]
        if self.agent:
            arguments += ["--agent", self.agent]
        if self.bare:
            arguments.append("--bare")
        if self.system_prompt:
            arguments += ["--system-prompt", self.system_prompt]
        if self.append_system_prompt:
            arguments += ["--append-system-prompt", self.append_system_prompt]
        for directory in self.plugin_dirs:
            arguments += ["--plugin-dir", directory]
        if self.channels:
            arguments += ["--channels", self.channels]
        if self.name:
            arguments += ["--name", self.name]
        return [*arguments, *self.args]


class Snapshot:
    """The state a newly connected client needs, kept current event by event."""

    def __init__(self) -> None:
        self.blocks: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.omitted = 0
        self.requests: dict[str, dict[str, Any]] = {}
        self.queue: list[dict[str, Any]] = []
        self.status: dict[str, Any] = {}
        self.commands: list[dict[str, Any]] = []
        self.agents: list[dict[str, Any]] = []
        self.mode = "starting"
        self.activity: dict[str, Any] | None = None
        self.ready: dict[str, Any] | None = None
        self.suggestion = ""
        self.exit: dict[str, Any] | None = None

    def _place(self, identity: str, after: str | None, turn: str | None) -> None:
        if identity in self.order:
            return
        if after is None or after not in self.order:
            self.order.append(identity)
            return
        index = self.order.index(after) + 1
        if turn:
            # Records made while the turn ran (a decision, a steer message)
            # already follow ``after``; what the turn shows next comes later.
            prefix = f"{turn}:"
            while index < len(self.order) and not self.order[index].startswith(prefix):
                index += 1
        self.order.insert(index, identity)

    def apply(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "block":
            operation = event.get("op")
            if operation == "put":
                block = event["block"]
                identity = block["id"]
                if identity not in self.blocks:
                    self._place(identity, event.get("after"), event.get("turn"))
                self.blocks[identity] = block
            elif operation == "append":
                block = self.blocks.get(event["id"])
                if block is not None:
                    self.blocks[event["id"]] = {
                        **block,
                        "text": block.get("text", "") + event["text"],
                    }
            elif operation == "remove":
                if self.blocks.pop(event["id"], None) is not None:
                    self.order.remove(event["id"])
            elif operation == "order":
                wanted = [identity for identity in event.get("ids", []) if identity in self.blocks]
                slots = [index for index, identity in enumerate(self.order) if identity in wanted]
                for index, identity in zip(slots, wanted):
                    self.order[index] = identity
        elif kind == "history":
            self.blocks = {block["id"]: block for block in event.get("blocks", [])}
            self.order = list(self.blocks)
            self.omitted = int(event.get("omitted") or 0)
        elif kind == "request":
            if event.get("op") == "open":
                self.requests[event["id"]] = event
            else:
                self.requests.pop(event.get("id"), None)
        elif kind == "queue":
            self.queue = event.get("entries", [])
        elif kind == "status":
            self.status = event.get("status", {})
        elif kind == "commands":
            self.commands = event.get("commands", [])
            self.agents = event.get("agents", [])
        elif kind == "mode":
            self.mode = event.get("mode", self.mode)
        elif kind == "activity":
            self.activity = event.get("activity")
        elif kind == "ready":
            self.ready = event
        elif kind == "suggestion":
            self.suggestion = event.get("text", "")
        elif kind == "exit":
            self.exit = event
            self.mode = "closed"
            self.activity = None
            self.requests.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "blocks": [self.blocks[identity] for identity in self.order],
            "omitted": self.omitted,
            "requests": list(self.requests.values()),
            "queue": self.queue,
            "status": self.status,
            "commands": self.commands,
            "agents": self.agents,
            "mode": self.mode,
            "activity": self.activity,
            "ready": self.ready,
            "suggestion": self.suggestion,
            "exit": self.exit,
        }


class LiveSession:
    """One worker process and everything observed from it."""

    def __init__(self, session_id: str, options: SessionOptions, *, log_dir: Path) -> None:
        self.session_id = session_id
        self.options = options
        self.snapshot = Snapshot()
        self.seq = 0
        self.log: deque[dict[str, Any]] = deque(maxlen=EVENT_LOG_SIZE)
        self.listeners: set[Listener] = set()
        self.process: asyncio.subprocess.Process | None = None
        self.started_at = time.time()
        self.last_activity = time.monotonic()
        self.attention = False
        self._log_dir = log_dir
        self._reader: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._closed = asyncio.Event()
        self._rpcs: dict[str, asyncio.Future[Any]] = {}
        self._rpc_count = 0
        self.redirect: Callable[[str, bool], None] | None = None
        self.on_change: Callable[[LiveSession], None] | None = None
        self.announced: dict[str, Any] | None = None

    # -- state -----------------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.returncode is None and not self.closed

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    @property
    def state(self) -> str:
        """One word for the session list: what, if anything, needs the user."""
        if self.closed:
            return "stopped"
        if self.snapshot.requests:
            return "needs_input"
        if self.snapshot.mode in {"running", "cancelling", "awaiting_input"}:
            return "running"
        if self.snapshot.mode == "starting":
            return "starting"
        return "idle"

    def summary(self) -> dict[str, Any]:
        activity = self.snapshot.activity or {}
        return {
            "id": self.session_id,
            "live": not self.closed,
            "state": self.state,
            "cwd": self.options.cwd,
            "title": self.snapshot.status.get("title"),
            "activity": (activity.get("detail") or [None])[0] if activity else None,
        }

    # -- process ---------------------------------------------------------------

    async def start(self) -> None:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.session_id)
        log = open(self._log_dir / f"{safe}.log", "ab")  # noqa: SIM115 - handed to the child
        environment = {**os.environ, **self.options.env}
        # Diagnostics and self-invocation name the `koder` the person started.
        environment["KODER_WEB_ENTRYPOINT"] = sys.argv[0]
        # The worker's terminal type never selects its presentation.
        environment.setdefault("PYTHONUNBUFFERED", "1")
        try:
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "koder_agent.web.worker",
                *self.options.arguments(self.session_id),
                cwd=self.options.cwd,
                env=environment,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=log,
                limit=MAX_LINE_BYTES,
                start_new_session=os.name == "posix",
            )
        finally:
            log.close()
        self._reader = asyncio.create_task(self._read(), name=f"koder-web-session-{safe}")

    async def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        try:
            while True:
                try:
                    line = await self.process.stdout.readline()
                except ValueError:
                    continue  # An oversized line was discarded by the stream reader.
                if not line:
                    break
                event = decode(line)
                if event is not None:
                    self._observe(event)
        finally:
            code = await self.process.wait()
            if self.snapshot.exit is None:
                self._observe(
                    {
                        "type": "exit",
                        "code": code,
                        "error": "The session process ended unexpectedly.",
                    }
                )
            for future in self._rpcs.values():
                if not future.done():
                    future.set_exception(SessionError("The session ended."))
            self._rpcs.clear()
            self._closed.set()
            self._ready.set()
            if self.on_change is not None:
                self.on_change(self)

    def _observe(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "result":
            future = self._rpcs.pop(str(event.get("id")), None)
            if future is not None and not future.done():
                if event.get("ok"):
                    future.set_result(event.get("value"))
                else:
                    future.set_exception(SessionError(str(event.get("error") or "Request failed")))
            return
        if kind == "redirect":
            if self.redirect is not None:
                self.redirect(str(event.get("session_id")), bool(event.get("clear")))
            return
        before = self.state
        self.snapshot.apply(event)
        if kind == "ready":
            self._ready.set()
        if kind in {"block", "turn", "request"}:
            self.last_activity = time.monotonic()
        self.seq += 1
        numbered = {**event, "seq": self.seq, "session": self.session_id}
        self.log.append(numbered)
        for listener in tuple(self.listeners):
            try:
                listener(numbered)
            except Exception:
                logger.debug("A subscriber failed to take an event", exc_info=True)
        if self.on_change is not None and (
            self.state != before or kind in {"status", "activity", "exit"}
        ):
            self.on_change(self)

    def send(self, message: dict[str, Any]) -> None:
        if not self.alive or self.process is None or self.process.stdin is None:
            raise SessionError("The session is not running.")
        self.last_activity = time.monotonic()
        try:
            self.process.stdin.write(encode(message))
        except (BrokenPipeError, ConnectionResetError, RuntimeError) as error:
            raise SessionError("The session is not running.") from error

    async def wait_ready(self) -> None:
        try:
            await asyncio.wait_for(self._ready.wait(), START_TIMEOUT)
        except asyncio.TimeoutError as error:
            raise SessionError("The session did not start in time.") from error
        if self.closed:
            reason = (self.snapshot.exit or {}).get("error") or "The session could not start."
            raise SessionError(reason)

    async def rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        await self.wait_ready()
        self._rpc_count += 1
        identity = f"g{self._rpc_count}"
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._rpcs[identity] = future
        try:
            self.send({"type": "rpc", "id": identity, "method": method, "params": params or {}})
            return await asyncio.wait_for(future, RPC_TIMEOUT)
        except asyncio.TimeoutError as error:
            raise SessionError("The session did not answer in time.") from error
        finally:
            self._rpcs.pop(identity, None)

    async def stop(self) -> None:
        """Ask the worker to finish cleanly; force it only when it does not."""
        process = self.process
        if process is None:
            self._closed.set()
            return
        if process.returncode is None:
            with suppress(Exception):
                self.send({"type": "shutdown"})
            with suppress(Exception):
                if process.stdin is not None:
                    process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), STOP_TIMEOUT)
            except asyncio.TimeoutError:
                logger.warning("Session %s did not stop; terminating it", self.session_id)
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except asyncio.TimeoutError:
                    with suppress(ProcessLookupError):
                        process.kill()
        if self._reader is not None:
            with suppress(Exception, asyncio.CancelledError):
                await self._reader

    # -- subscription ----------------------------------------------------------

    def events_since(self, seq: int) -> list[dict[str, Any]] | None:
        """Events after ``seq``, or ``None`` when the log no longer reaches back that far."""
        if seq >= self.seq:
            return []
        if not self.log or self.log[0]["seq"] > seq + 1:
            return None
        return [event for event in self.log if event["seq"] > seq]


class Supervisor:
    def __init__(self, *, idle_seconds: float = 1800.0, log_dir: Path | None = None) -> None:
        self.sessions: dict[str, LiveSession] = {}
        self.drafts: dict[str, SessionOptions] = {}
        self.idle_seconds = idle_seconds
        self.log_dir = log_dir or Path.home() / ".koder" / "web" / "logs"
        self.index_listeners: set[Listener] = set()
        self._starting: dict[str, asyncio.Lock] = {}
        self._reaper: asyncio.Task | None = None

    def live(self, session_id: str) -> LiveSession | None:
        session = self.sessions.get(session_id)
        return session if session is not None and not session.closed else None

    def draft(self, session_id: str, options: SessionOptions) -> None:
        """Remember how a new session starts until its first message arrives."""
        self.drafts[session_id] = options
        self._announce({"type": "index", "op": "draft", "session": {"id": session_id}})

    def _announce(self, event: dict[str, Any]) -> None:
        for listener in tuple(self.index_listeners):
            try:
                listener(event)
            except Exception:
                logger.debug("An index subscriber failed", exc_info=True)

    def _changed(self, session: LiveSession) -> None:
        summary = session.summary()
        if summary == session.announced:
            return  # Status ticks that change nothing in the list stay quiet.
        session.announced = summary
        self._announce({"type": "index", "op": "update", "session": summary})

    async def ensure(self, session_id: str, options: SessionOptions) -> LiveSession:
        """The running worker for a session, starting one when there is none."""
        lock = self._starting.setdefault(session_id, asyncio.Lock())
        async with lock:
            session = self.live(session_id)
            if session is not None:
                return session
            session = LiveSession(session_id, options, log_dir=self.log_dir)
            session.on_change = self._changed
            session.redirect = lambda target, clear, origin=session: self._redirect(
                origin, target, clear
            )
            await session.start()
            self.sessions[session_id] = session
            self.drafts.pop(session_id, None)
            self._changed(session)
            if self._reaper is None:
                self._reaper = asyncio.create_task(self._reap(), name="koder-web-reaper")
            return session

    def _redirect(self, origin: LiveSession, target: str, clear: bool) -> None:
        if clear:
            # ``/clear`` starts a fresh session in the same project.
            self.drafts[target] = SessionOptions(
                cwd=origin.options.cwd, agent=origin.options.agent, env=dict(origin.options.env)
            )
        numbered = {
            "type": "redirect",
            "session": origin.session_id,
            "session_id": target,
            "clear": clear,
            "seq": origin.seq,
        }
        for listener in tuple(origin.listeners):
            with suppress(Exception):
                listener(numbered)

    async def stop(self, session_id: str) -> bool:
        session = self.sessions.get(session_id)
        if session is None:
            return False
        await session.stop()
        self.sessions.pop(session_id, None)
        self._changed(session)
        return True

    async def _reap(self) -> None:
        while True:
            await asyncio.sleep(30)
            now = time.monotonic()
            for session_id, session in list(self.sessions.items()):
                if session.closed:
                    if not session.listeners:
                        self.sessions.pop(session_id, None)
                    continue
                idle = session.state == "idle" and not session.listeners
                if (
                    idle
                    and self.idle_seconds > 0
                    and now - session.last_activity > self.idle_seconds
                ):
                    logger.info("Stopping idle session %s", session_id)
                    await self.stop(session_id)

    async def aclose(self) -> None:
        if self._reaper is not None:
            self._reaper.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await self._reaper
        await asyncio.gather(
            *(session.stop() for session in self.sessions.values()), return_exceptions=True
        )
        self.sessions.clear()
