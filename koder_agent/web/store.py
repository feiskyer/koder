"""Read and manage stored sessions for the gateway.

The gateway shows every session in ``~/.koder/koder.db``, including those the
terminal created, without starting a runtime for them. Reads go straight to
SQLite; anything that needs the session's own rules (history layout, titles)
goes through ``EnhancedSQLiteSession`` so both surfaces agree.
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .history import project_history, project_history_page

# Sessions that belong to a sub-agent run are reached through their parent.
_INTERNAL_PREFIXES = ("subagent-", "stats-probe")
_SESSION_TABLES = (
    "agent_messages",
    "agent_sessions",
    "session_metadata",
    "koder_pending_tool_calls",
    "session_goals",
    "koder_prompt_layouts",
)


def database_path() -> Path:
    return Path.home() / ".koder" / "koder.db"


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    return connection


def _tables(connection: sqlite3.Connection) -> set[str]:
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {row[0] for row in rows}


def _list_sessions(path: Path, include_internal: bool) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    sessions: dict[str, dict[str, Any]] = {}

    def entry(session_id: str) -> dict[str, Any]:
        return sessions.setdefault(
            session_id,
            {
                "id": session_id,
                "title": None,
                "cwd": None,
                "agent": None,
                "color": None,
                "tag": None,
                "created_at": None,
                "updated_at": None,
                "messages": 0,
            },
        )

    with closing(_connect(path)) as connection:
        tables = _tables(connection)
        if "agent_sessions" in tables:
            for row in connection.execute("SELECT session_id, created_at FROM agent_sessions"):
                entry(row["session_id"])["created_at"] = row["created_at"]
        if "agent_messages" in tables:
            query = (
                "SELECT session_id, COUNT(*) AS n, MAX(created_at) AS last, MIN(created_at) AS first "
                "FROM agent_messages GROUP BY session_id"
            )
            for row in connection.execute(query):
                item = entry(row["session_id"])
                item["messages"] = row["n"]
                item["updated_at"] = row["last"]
                item["created_at"] = item["created_at"] or row["first"]
        if "session_metadata" in tables:
            query = "SELECT session_id, title, tag, color, agent, cwd, created_at, updated_at FROM session_metadata"
            for row in connection.execute(query):
                item = entry(row["session_id"])
                for key in ("title", "tag", "color", "agent", "cwd"):
                    item[key] = row[key]
                item["created_at"] = item["created_at"] or row["created_at"]
                item["updated_at"] = item["updated_at"] or row["updated_at"]
    found = [
        item
        for item in sessions.values()
        if include_internal or not item["id"].startswith(_INTERNAL_PREFIXES)
    ]
    # Timestamps are UTC ``YYYY-MM-DD HH:MM:SS`` strings and sort as text.
    found.sort(key=lambda item: (item["updated_at"] or item["created_at"] or "", item["id"]))
    found.reverse()
    return found


async def list_sessions(*, include_internal: bool = False) -> list[dict[str, Any]]:
    return await asyncio.to_thread(_list_sessions, database_path(), include_internal)


async def session_summary(session_id: str) -> dict[str, Any] | None:
    for item in await list_sessions(include_internal=True):
        if item["id"] == session_id:
            return item
    return None


async def _close(session: Any) -> None:
    close = getattr(session, "close", None)
    if close is None:
        return
    if asyncio.iscoroutinefunction(close):
        await close()
    else:
        await asyncio.to_thread(close)


async def stored_history(session_id: str) -> tuple[list[dict[str, Any]], int]:
    """The stored conversation as blocks, with injected context left out."""
    if not database_path().exists():
        return [], 0
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.prompt_context import confirmed_layout, task_view

    session = EnhancedSQLiteSession(session_id=session_id)
    try:
        items = await session.get_items()
        items = task_view(items, await confirmed_layout(session))
    finally:
        await _close(session)
    return project_history(items)


async def stored_history_page(
    session_id: str, *, before: int | None = None, limit: int = 120
) -> tuple[list[dict[str, Any]], int, int]:
    """A page of older stored conversation blocks ending at index ``before``."""
    if not database_path().exists():
        return [], 0, 0
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.prompt_context import confirmed_layout, task_view

    session = EnhancedSQLiteSession(session_id=session_id)
    try:
        items = await session.get_items()
        items = task_view(items, await confirmed_layout(session))
    finally:
        await _close(session)
    return project_history_page(items, before=before, limit=limit)


async def rename_session(session_id: str, title: str) -> None:
    from koder_agent.core.session import EnhancedSQLiteSession

    session = EnhancedSQLiteSession(session_id=session_id)
    try:
        await session.set_title(title)
    finally:
        await _close(session)


def _delete_session(path: Path, session_id: str) -> bool:
    if not path.exists():
        return False
    removed = 0
    with closing(sqlite3.connect(path, timeout=10)) as connection:
        tables = _tables(connection)
        with connection:
            for table in _SESSION_TABLES:
                if table in tables:
                    cursor = connection.execute(
                        f"DELETE FROM {table} WHERE session_id = ?",  # noqa: S608 - fixed names
                        (session_id,),
                    )
                    removed += cursor.rowcount
    return removed > 0


async def delete_session(session_id: str) -> bool:
    """Remove a stored session and its usage snapshot; ``False`` when it did not exist."""
    removed = await asyncio.to_thread(_delete_session, database_path(), session_id)
    from koder_agent.core.usage_tracker import usage_snapshot_path

    snapshot = usage_snapshot_path(session_id)
    try:
        await asyncio.to_thread(snapshot.unlink, missing_ok=True)
    except OSError:
        pass
    return removed
