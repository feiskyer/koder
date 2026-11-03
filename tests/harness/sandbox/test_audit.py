from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from koder_agent.harness.sandbox.audit import AuditEvent, AuditUnavailableError, EventLog


def event(**kwargs):
    return replace(AuditEvent("request", "owner", "generation", "RUN", 1, "begin"), **kwargs)


@pytest.mark.asyncio
async def test_durable_receipt_is_visible_before_send_and_contains_only_metadata(tmp_path):
    path = tmp_path / "audit.sqlite"
    log = EventLog(path)
    try:
        receipt = await log.emit(event(operation_id="request-1"))
        assert receipt.durable
        with sqlite3.connect(path) as db:
            row = db.execute(
                "SELECT payload FROM events WHERE id=?", (receipt.event_id,)
            ).fetchone()
        assert json.loads(row[0])["operation_id"] == "request-1"
        assert path.stat().st_mode & 0o777 == 0o600
        queued = await log.emit(event(result="success"), durable=False)
        assert not queued.durable
    finally:
        await log.aclose()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2


@pytest.mark.asyncio
async def test_queue_and_event_limits_reject_without_unbounded_buffers(tmp_path):
    log = EventLog(tmp_path / "audit.sqlite", queue_size=1)
    await log.start()
    try:
        # No await occurs between put and the next start's ready-future check.
        await log.emit(event(), durable=False)
        with pytest.raises(AuditUnavailableError, match="queue is full"):
            await log.emit(event(), durable=False)
        with pytest.raises(AuditUnavailableError, match="size limit"):
            await log.emit(event(reason="x" * 8192))
    finally:
        await log.aclose()


@pytest.mark.asyncio
async def test_writer_failure_and_disk_budget_fail_closed(tmp_path):
    log = EventLog(tmp_path / "audit.sqlite", disk_bytes=65536)
    failed = False
    try:
        for i in range(100):
            try:
                await log.emit(event(operation_id=str(i), reason="x" * 4000))
            except AuditUnavailableError:
                failed = True
                break
        assert failed
        with pytest.raises(AuditUnavailableError):
            await log.emit(event())
    finally:
        await asyncio.wait_for(log.aclose(), timeout=2)
    assert log.path.stat().st_size <= 65536


@pytest.mark.asyncio
async def test_disk_budget_reserves_room_for_sqlite_rollback_journal(tmp_path, monkeypatch):
    import aiosqlite

    budget = 256 * 1024
    log = EventLog(tmp_path / "audit.sqlite", disk_bytes=budget)
    observed = []
    original = aiosqlite.Connection.commit

    async def commit(connection):
        observed.append({path.name: path.stat().st_size for path in tmp_path.glob("audit.sqlite*")})
        await original(connection)

    monkeypatch.setattr(aiosqlite.Connection, "commit", commit)
    try:
        for index in range(200):
            try:
                await log.emit(event(operation_id=str(index), reason="bounded" * 256))
            except AuditUnavailableError:
                break
    finally:
        await log.aclose()
    assert observed and any("audit.sqlite-journal" in sample for sample in observed)
    assert all(sum(sample.values()) <= budget for sample in observed)
    assert log.path.stat().st_size <= budget // 3


@pytest.mark.asyncio
async def test_retention_keeps_unfinished_and_recent_operation_groups(tmp_path, monkeypatch):
    from koder_agent.harness.sandbox import audit

    path = tmp_path / "audit.sqlite"
    now = [1000.0]
    monkeypatch.setattr(audit.time, "time", lambda: now[0])
    log = EventLog(path, retention_days=1)
    await log.emit(event(operation_id="unfinished"))
    await log.emit(event(operation_id="complete"))
    await log.emit(event(operation_id="complete", result="success"))
    await log.aclose()
    now[0] += 86401
    log = EventLog(path, retention_days=1)
    await log.emit(event(operation_id="new"))
    await log.aclose()
    with sqlite3.connect(path) as db:
        operations = {row[0] for row in db.execute("SELECT operation_id FROM events")}
    assert operations == {"unfinished", "new"}


@pytest.mark.asyncio
async def test_failed_open_joins_writer_and_repeated_close(tmp_path):
    bad = tmp_path / "directory"
    bad.mkdir()
    log = EventLog(bad)
    with pytest.raises(AuditUnavailableError):
        await log.start()
    await asyncio.wait_for(log.aclose(), timeout=2)
    await log.aclose()


@pytest.mark.asyncio
async def test_operator_audit_query_is_owner_and_generation_scoped_after_close(tmp_path):
    log = EventLog(tmp_path / "audit.sqlite")
    await log.emit(event(owner_id="first", generation="one", result="success"))
    await log.emit(event(owner_id="first", generation="two", result="success"))
    await log.emit(event(owner_id="second", generation="one", result="success"))
    await log.aclose()
    rows = await log.recent("first", "one")
    assert len(rows) == 1
    assert rows[0]["owner_id"] == "first" and rows[0]["generation"] == "one"


@pytest.mark.asyncio
async def test_retention_never_joins_different_owners_or_generations(tmp_path, monkeypatch):
    from koder_agent.harness.sandbox import audit

    now = [1000.0]
    monkeypatch.setattr(audit.time, "time", lambda: now[0])
    path = tmp_path / "audit.sqlite"
    log = EventLog(path, retention_days=1)
    await log.emit(event(operation_id="same"))
    await log.emit(event(operation_id="same", result="success"))
    await log.emit(event(operation_id="same", owner_id="another-owner"))
    await log.emit(event(operation_id="same", generation="another-generation"))
    await log.aclose()
    now[0] += 86401
    log = EventLog(path, retention_days=1)
    await log.emit(event(operation_id="new"))
    await log.aclose()
    with sqlite3.connect(path) as db:
        remaining = set(
            db.execute("SELECT owner_id,generation FROM events WHERE operation_id='same'")
        )
    assert remaining == {("another-owner", "generation"), ("owner", "another-generation")}


@pytest.mark.asyncio
async def test_retention_keeps_reused_begin_and_unknown_effects(tmp_path, monkeypatch):
    from koder_agent.harness.sandbox import audit

    now = [1000.0]
    monkeypatch.setattr(audit.time, "time", lambda: now[0])
    path = tmp_path / "audit.sqlite"
    log = EventLog(path, retention_days=1)
    for result in ("begin", "success", "begin"):
        await log.emit(event(operation_id="reused", result=result))
    for result in ("begin", "unknown"):
        await log.emit(event(operation_id="uncertain", result=result))
    await log.emit(event(operation_id="denied", result="denied"))
    await log.aclose()
    now[0] += 86401
    log = EventLog(path, retention_days=1)
    await log.emit(event(operation_id="new"))
    await log.aclose()
    with sqlite3.connect(path) as db:
        remaining = {row[0] for row in db.execute("SELECT operation_id FROM events")}
    assert remaining == {"reused", "uncertain", "new"}


@pytest.mark.asyncio
async def test_denial_storm_coalesces_bounded_per_owner_buckets(tmp_path):
    log = EventLog(tmp_path / "audit.sqlite", queue_size=256)
    await log.start()
    first = await log.emit(
        event(result="denied", rule_id="one", reason="host_denied"), durable=False
    )
    for _ in range(499):
        receipt = await log.emit(
            event(result="denied", rule_id="one", reason="host_denied"), durable=False
        )
        assert receipt.event_id == first.event_id and not receipt.durable
    for index in range(300):
        await log.emit(
            event(result="denied", rule_id=f"rule-{index}", reason="host_denied"), durable=False
        )
    other = await log.emit(
        event(owner_id="another", result="denied", rule_id="one", reason="host_denied"),
        durable=False,
    )
    assert other.event_id != first.event_id
    assert log._queue.qsize() == 130
    assert len(log._denials) == 130
    await log.aclose()
    assert not log._denials and not log._denial_keys_per_owner
    with sqlite3.connect(log.path) as db:
        payloads = [json.loads(row[0]) for row in db.execute("SELECT payload FROM events")]
    assert sum(row["denial_count"] for row in payloads) == 801
    overflow = next(row for row in payloads if row["reason"] == "denial_overflow")
    assert overflow["denial_count"] == 173
    assert overflow["rule_id"] is None and overflow["host"] is None
    assert overflow["phase"] == "mixed" and overflow["epoch"] == 0


@pytest.mark.asyncio
async def test_denial_summary_does_not_assign_first_request_details_or_epoch_to_others(tmp_path):
    log = EventLog(tmp_path / "audit.sqlite")
    await log.start()
    first = await log.emit(
        event(
            result="denied",
            operation_id="first",
            method="POST",
            host_digest="a",
            peer_ip="192.0.2.1",
        ),
        durable=False,
    )
    merged = await log.emit(
        event(result="denied", operation_id="second", method="GET", host_digest="b"), durable=False
    )
    later = await log.emit(event(result="denied", epoch=2), durable=False)
    assert first.event_id == merged.event_id
    assert first.event_id != later.event_id
    await log.aclose()
    with sqlite3.connect(log.path) as db:
        rows = [
            json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY rowid")
        ]
    assert rows[0]["denial_count"] == 2 and rows[0]["epoch"] == 1
    assert rows[1]["denial_count"] == 1 and rows[1]["epoch"] == 2
    for field in ("operation_id", "method", "host_digest", "peer_ip"):
        assert rows[0][field] is None


@pytest.mark.asyncio
async def test_queue_failure_notifies_only_the_actual_owner_generation(tmp_path):
    log = EventLog(tmp_path / "audit.sqlite", queue_size=1)
    notifications = []
    remove = log.add_failure_listener(
        "owner", "generation", lambda: notifications.append("current")
    )
    log.add_failure_listener("owner", "old-generation", lambda: notifications.append("old"))
    log.add_failure_listener("other", "generation", lambda: notifications.append("other"))
    await log.start()
    await log.emit(event(), durable=False)
    with pytest.raises(AuditUnavailableError):
        await log.emit(event(), durable=False)
    assert notifications == ["current"]
    remove()
    remove()
    await log.aclose()
    assert notifications == ["current", "old", "other"]


@pytest.mark.asyncio
async def test_cancelled_emit_and_repeated_cancelled_close_retain_writer(tmp_path, monkeypatch):
    import aiosqlite

    log = EventLog(tmp_path / "audit.sqlite")
    await log.start()
    entered, release = asyncio.Event(), asyncio.Event()
    original = aiosqlite.Connection.commit

    async def commit(connection):
        entered.set()
        await release.wait()
        return await original(connection)

    monkeypatch.setattr(aiosqlite.Connection, "commit", commit)
    emit = asyncio.create_task(log.emit(event(operation_id="once")))
    await entered.wait()
    emit.cancel()
    with pytest.raises(asyncio.CancelledError):
        await emit
    close = asyncio.create_task(log.aclose())
    await asyncio.sleep(0)
    close.cancel()
    await asyncio.sleep(0)
    close.cancel()
    await asyncio.sleep(0)
    assert not close.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await close
    assert log._task.done() and log._close_task.done()
    await log.aclose()
    with sqlite3.connect(log.path) as db:
        assert (
            db.execute("SELECT COUNT(*) FROM events WHERE operation_id='once'").fetchone()[0] == 1
        )


@pytest.mark.asyncio
async def test_cancelled_start_is_still_owned_until_close(tmp_path, monkeypatch):
    from koder_agent.harness.sandbox import audit

    log = EventLog(tmp_path / "audit.sqlite")
    entered, release = asyncio.Event(), asyncio.Event()
    original = audit.sqlite_connection
    connections = []

    @asynccontextmanager
    async def connection(path):
        async with original(path) as db:
            connections.append(db)
            entered.set()
            await release.wait()
            yield db

    monkeypatch.setattr(audit, "sqlite_connection", connection)
    start = asyncio.create_task(log.start())
    await entered.wait()
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    close = asyncio.create_task(log.aclose())
    await asyncio.sleep(0)
    assert not close.done()
    release.set()
    await close
    assert log._task.done()
    assert not connections[0]._thread.is_alive()


@pytest.mark.asyncio
async def test_symlink_audit_rejects_without_changing_target(tmp_path):
    target = tmp_path / "external"
    target.write_text("preserve")
    target.chmod(0o644)
    path = tmp_path / "audit.sqlite"
    path.symlink_to(target)
    log = EventLog(path)
    with pytest.raises(AuditUnavailableError):
        await log.start()
    await log.aclose()
    assert target.read_text() == "preserve"
    assert target.stat().st_mode & 0o777 == 0o644
