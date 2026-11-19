"""Bounded, process-owned sandbox events; never a source of replay authority."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from koder_agent.utils.async_tasks import await_owned_task
from koder_agent.utils.sqlite_connections import sqlite_connection


class AuditUnavailableError(RuntimeError):
    """Admission must close when an event cannot be accepted."""


@dataclass(frozen=True)
class AuditEvent:
    """Allowlisted metadata only. URLs, headers, bodies and commands have no field."""

    kind: str
    owner_id: str
    generation: str
    phase: str
    epoch: int
    result: str
    operation_id: str | None = None
    rule_id: str | None = None
    host: str | None = None  # Only a trusted, configured hostname, never a rejected input.
    host_digest: str | None = None
    peer_ip: str | None = None  # The validated, pinned address actually connected.
    method: str | None = None
    path_digest: str | None = None
    credential_id: str | None = None
    request_bytes: int | None = None
    response_bytes: int | None = None
    file_count: int | None = None
    scope: str | None = None
    reason: str | None = None  # A fixed reason code, not an exception's message.
    denial_count: int | None = None
    credential_redacted: bool | None = None  # An injected secret's echo was masked.


@dataclass(frozen=True)
class EventReceipt:
    event_id: str
    durable: bool


@dataclass
class _Pending:
    event_id: str
    timestamp: float
    event: AuditEvent
    payload: str
    durable: bool
    completion: asyncio.Future[None] | None
    denial_key: tuple | None = None


class EventLog:
    """One SQLite writer with bounded admission and explicit durable receipts.

    Ordinary read events may be queued; durable events wait for a FULL-synchronous
    commit. Writer failures reject subsequent admission. Stopping compute must not
    depend on this writer, so callers keep their own bounded recovery state.
    """

    def __init__(
        self,
        path: Path,
        *,
        queue_size: int = 4096,
        event_bytes: int = 8192,
        disk_bytes: int = 100 * 1024 * 1024,
        retention_days: int = 30,
    ):
        if min(queue_size, event_bytes, retention_days) < 1 or disk_bytes < 65536:
            raise ValueError("invalid sandbox audit limits")
        self.path = Path(path)
        self.event_bytes = event_bytes
        self.disk_bytes = disk_bytes
        # DELETE journaling can temporarily copy the original database pages.
        # Reserve two thirds for that journal and its page/sector headers.
        self.database_bytes = disk_bytes // 3
        self.retention_seconds = retention_days * 86400
        self._queue: asyncio.Queue[_Pending | None] = asyncio.Queue(queue_size)
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[None] | None = None
        self._failed = False
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._failure_listeners: dict[tuple[str, str], list[Callable[[], None]]] = {}
        self._denials: dict[tuple, _Pending] = {}
        self._denial_keys_per_owner: dict[tuple[str, str], int] = {}

    def add_failure_listener(
        self, owner_id: str, generation: str, callback: Callable[[], None]
    ) -> Callable[[], None]:
        """Revoke the affected owner's authority before returning a failed emit."""
        key = (owner_id, generation)
        self._failure_listeners.setdefault(key, []).append(callback)

        def remove():
            listeners = self._failure_listeners.get(key, [])
            if callback in listeners:
                listeners.remove(callback)
            if not listeners:
                self._failure_listeners.pop(key, None)

        return remove

    def _notify_failure(self, event: AuditEvent | None = None) -> None:
        groups = (
            (self._failure_listeners.get((event.owner_id, event.generation), ()),)
            if event is not None
            else tuple(self._failure_listeners.values())
        )
        for callbacks in groups:
            for callback in tuple(callbacks):
                try:
                    callback()
                except Exception:
                    # Failure of one owner must not prevent the others' revocation.
                    self._failed = True

    @property
    def available(self) -> bool:
        return not self._failed and not self._closed

    async def start(self) -> None:
        self._check()
        if self._task is None:
            self._ready = asyncio.get_running_loop().create_future()
            self._ready.add_done_callback(_consume_exception)
            self._task = asyncio.create_task(self._write(), name="sandbox-audit")
        assert self._ready is not None
        await asyncio.shield(self._ready)
        self._check()

    def _check(self) -> None:
        if not self.available:
            raise AuditUnavailableError("sandbox audit is unavailable")

    async def emit(self, event: AuditEvent, *, durable: bool = True) -> EventReceipt:
        denial_key = None
        if event.result == "denied":
            owner_key = (event.owner_id, event.generation)
            denial_key = (*owner_key, event.phase, event.epoch, event.rule_id, event.reason)
            if (
                denial_key not in self._denials
                and self._denial_keys_per_owner.get(owner_key, 0) >= 128
            ):
                # Keep arbitrary rejected host/path data out of the overflow bucket.
                event = AuditEvent(
                    "denial_summary",
                    event.owner_id,
                    event.generation,
                    "mixed",
                    0,
                    "denied",
                    reason="denial_overflow",
                    scope="workspace",
                )
                denial_key = (*owner_key, "mixed", 0, None, "denial_overflow")
            pending = self._denials.get(denial_key)
            if pending is not None:
                self._check()
                summary = AuditEvent(
                    "denial_summary",
                    pending.event.owner_id,
                    pending.event.generation,
                    pending.event.phase,
                    pending.event.epoch,
                    "denied",
                    rule_id=pending.event.rule_id,
                    reason=pending.event.reason,
                    denial_count=min((pending.event.denial_count or 1) + 1, 2**63 - 1),
                    scope="workspace",
                )
                payload = json.dumps(asdict(summary), separators=(",", ":"), ensure_ascii=True)
                if len(payload.encode()) > self.event_bytes:
                    self._notify_failure(event)
                    raise AuditUnavailableError("sandbox audit event exceeds its size limit")
                pending.event, pending.payload = summary, payload
                if durable and pending.completion is None:
                    pending.completion = asyncio.get_running_loop().create_future()
                    pending.durable = True
                return await self._receipt(pending, durable=durable)
            event = replace(event, denial_count=1)
        payload = json.dumps(asdict(event), separators=(",", ":"), ensure_ascii=True)
        if len(payload.encode()) > self.event_bytes:
            self._notify_failure(event)
            raise AuditUnavailableError("sandbox audit event exceeds its size limit")
        try:
            await self.start()
        except AuditUnavailableError:
            self._notify_failure(event)
            raise
        event_id = uuid.uuid4().hex
        completion = asyncio.get_running_loop().create_future() if durable else None
        pending = _Pending(event_id, time.time(), event, payload, durable, completion, denial_key)
        try:
            self._queue.put_nowait(pending)
        except asyncio.QueueFull:
            self._notify_failure(event)
            raise AuditUnavailableError("sandbox audit queue is full") from None
        if denial_key is not None:
            self._denials[denial_key] = pending
            owner_key = denial_key[:2]
            self._denial_keys_per_owner[owner_key] = (
                self._denial_keys_per_owner.get(owner_key, 0) + 1
            )
        return await self._receipt(pending, durable=durable)

    @staticmethod
    async def _receipt(pending: _Pending, *, durable: bool) -> EventReceipt:
        if durable and pending.completion is not None:
            # Cancellation may abandon the caller, never the queued commit.
            try:
                await asyncio.shield(pending.completion)
            except asyncio.CancelledError:
                pending.completion.add_done_callback(_consume_exception)
                raise
        return EventReceipt(pending.event_id, durable)

    def _forget_denial(self, pending: _Pending) -> None:
        if pending.denial_key is not None:
            self._denials.pop(pending.denial_key, None)
            owner_key = pending.denial_key[:2]
            count = self._denial_keys_per_owner[owner_key] - 1
            if count:
                self._denial_keys_per_owner[owner_key] = count
            else:
                self._denial_keys_per_owner.pop(owner_key)

    async def _write(self) -> None:
        current: _Pending | None = None
        assert self._ready is not None
        try:
            if self.path.is_symlink() or self.path.parent.is_symlink():
                raise AuditUnavailableError("refusing a symlink sandbox audit path")
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.path.parent.chmod(0o700)
            # Create with private permissions before SQLite first opens it.
            self.path.touch(mode=0o600, exist_ok=True)
            self.path.chmod(0o600)
            async with sqlite_connection(self.path) as db:
                await db.execute("PRAGMA journal_mode=DELETE")
                await db.execute("PRAGMA synchronous=FULL")
                async with db.execute("PRAGMA page_size") as cursor:
                    page_size = (await cursor.fetchone())[0]
                async with db.execute("PRAGMA page_count") as cursor:
                    page_count = (await cursor.fetchone())[0]
                if page_count * page_size > self.database_bytes:
                    raise AuditUnavailableError("sandbox audit disk budget exhausted")
                await db.execute(f"PRAGMA max_page_count={self.database_bytes // page_size}")
                await db.execute(
                    "CREATE TABLE IF NOT EXISTS events ("
                    "id TEXT PRIMARY KEY, timestamp REAL NOT NULL, operation_id TEXT, "
                    "result TEXT NOT NULL, durable INTEGER NOT NULL, payload TEXT NOT NULL, "
                    "owner_id TEXT NOT NULL, generation TEXT NOT NULL)"
                )
                await db.execute(
                    "CREATE INDEX IF NOT EXISTS events_operation ON "
                    "events(owner_id, generation, operation_id, result)"
                )
                await db.commit()
                self._ready.set_result(None)
                next_prune = 0.0
                while True:
                    current = await self._queue.get()
                    if current is None:
                        self._queue.task_done()
                        break
                    self._forget_denial(current)
                    if current.timestamp >= next_prune:
                        # A begin with no end remains evidence of an unknown effect.
                        # Remove an operation only when every event is old enough.
                        cutoff = current.timestamp - self.retention_seconds
                        await db.execute(
                            "DELETE FROM events WHERE timestamp < ? AND (operation_id IS NULL "
                            "OR (owner_id, generation, operation_id) IN "
                            "(SELECT owner_id, generation, operation_id FROM events "
                            "WHERE operation_id IS NOT NULL GROUP BY owner_id, generation, operation_id "
                            "HAVING MAX(timestamp) < ? AND "
                            "((SUM(result = 'begin') = 0 AND "
                            "SUM(result NOT IN ('success', 'failure', 'cancelled', 'denied')) = 0) "
                            "OR (SUM(result = 'begin') = 1 AND "
                            "SUM(result IN ('success', 'failure', 'cancelled')) = 1 AND "
                            "SUM(result NOT IN ('begin', 'success', 'failure', 'cancelled')) = 0 AND "
                            "MAX(CASE WHEN result != 'begin' THEN timestamp END) >= "
                            "MAX(CASE WHEN result = 'begin' THEN timestamp END)))))",
                            (cutoff, cutoff),
                        )
                        next_prune = current.timestamp + 3600
                    await db.execute(
                        "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            current.event_id,
                            current.timestamp,
                            current.event.operation_id,
                            current.event.result,
                            int(current.durable),
                            current.payload,
                            current.event.owner_id,
                            current.event.generation,
                        ),
                    )
                    await db.commit()
                    if current.completion is not None:
                        current.completion.set_result(None)
                    self._queue.task_done()
                    current = None
        except BaseException:
            self._failed = True
            self._notify_failure()
            if not self._ready.done():
                self._ready.set_exception(AuditUnavailableError("sandbox audit could not start"))
            if current is not None:
                _fail(current)
                self._queue.task_done()
            while not self._queue.empty():
                pending = self._queue.get_nowait()
                if pending is not None:
                    self._forget_denial(pending)
                    _fail(pending)
                self._queue.task_done()

    async def aclose(self) -> None:
        if self._close_task is None:
            self._closed = True
            self._notify_failure()
            self._close_task = asyncio.create_task(self._close())
        await await_owned_task(self._close_task)

    async def recent(self, owner_id: str, generation: str, *, limit: int = 50) -> list[dict]:
        """Read only this owner's metadata; available even after admission closes."""
        if not 1 <= limit <= 200:
            raise ValueError("audit query limit must be between 1 and 200")
        if not self.path.exists():
            return []
        async with sqlite_connection(self.path) as db:
            async with db.execute(
                "SELECT id,timestamp,durable,payload FROM events "
                "WHERE json_extract(payload,'$.owner_id')=? AND "
                "json_extract(payload,'$.generation')=? ORDER BY rowid DESC LIMIT ?",
                (owner_id, generation, limit),
            ) as cursor:
                rows = await cursor.fetchall()
        return [
            {
                "event_id": identifier,
                "timestamp": timestamp,
                "durable": bool(durable),
                **json.loads(payload),
            }
            for identifier, timestamp, durable, payload in rows
        ]

    async def _close(self) -> None:
        if self._task is None:
            return
        # Never wait on a queue whose sole consumer has already failed.
        if not self._task.done():
            put = asyncio.create_task(self._queue.put(None))
            done, _ = await asyncio.wait((put, self._task), return_when=asyncio.FIRST_COMPLETED)
            if put not in done:
                put.cancel()
                await asyncio.gather(put, return_exceptions=True)
        await self._task
        if self._ready is not None and self._ready.done():
            self._ready.exception()


def _consume_exception(future: asyncio.Future) -> None:
    if not future.cancelled():
        future.exception()


def _fail(pending: _Pending) -> None:
    if pending.completion is not None and not pending.completion.done():
        pending.completion.set_exception(AuditUnavailableError("sandbox audit write failed"))
