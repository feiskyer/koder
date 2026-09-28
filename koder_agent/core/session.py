"""Enhanced SQLiteSession with Koder-specific features.

This module extends the official agents.SQLiteSession to add:
- Session titles with LLM-based generation
- Token estimation helpers
- Separate metadata storage for extensibility

Conversation summarization is owned by the scheduler. Storage owns append-time
tool-output truncation, the read evidence invalidated by history mutations and
the first-turn prompt layout sidecar.
"""

import asyncio
import json
import logging
import os
import sqlite3
import threading
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional

import tiktoken
from agents import SQLiteSession
from agents.items import TResponseInputItem

from ..harness.prompt_context import PromptLayout, first_user_item
from ..utils.async_tasks import run_sync_owned
from ..utils.client import llm_completion
from ..utils.sqlite_connections import sqlite_connection
from .legacy_sessions import migrate_legacy_sessions as migrate_legacy_sessions

if TYPE_CHECKING:
    from aiosqlite import Connection

    from ..tools.file_state import ReadFileState

logger = logging.getLogger(__name__)


_METADATA_ADDITIONAL_COLUMNS = ("cwd", "agent", "tag", "color")


async def _metadata_columns(conn: "Connection") -> set[str]:
    cursor = await conn.execute("PRAGMA table_info(session_metadata)")
    try:
        return {row[1] for row in await cursor.fetchall()}
    finally:
        await cursor.close()


async def _ensure_metadata_schema(conn: "Connection") -> None:
    """Upgrade on a fresh, caller-owned connection; close rolls back failure.

    The fast path is read-only. If migration is needed, acquire the writer
    transaction *before* rechecking columns, so another opener cannot race
    between the schema inspection and ALTER TABLE.
    """
    if set(_METADATA_ADDITIONAL_COLUMNS).issubset(await _metadata_columns(conn)):
        return
    await conn.execute("BEGIN IMMEDIATE")
    await conn.execute("""CREATE TABLE IF NOT EXISTS session_metadata (
            session_id TEXT PRIMARY KEY,
            title TEXT,
            tag TEXT,
            color TEXT,
            agent TEXT,
            cwd TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
    columns = await _metadata_columns(conn)
    for name in _METADATA_ADDITIONAL_COLUMNS:
        if name not in columns:
            # Identifiers come only from the fixed migration list above.
            await conn.execute(f"ALTER TABLE session_metadata ADD COLUMN {name} TEXT")
    await conn.commit()


_IS_WINDOWS = os.name == "nt"


def _windows_pid_alive(pid: int) -> bool:
    """Non-destructive liveness probe for Windows.

    ``os.kill(pid, 0)`` on Windows calls ``TerminateProcess`` instead of
    probing, so we query the process handle's exit code instead.
    """
    import ctypes
    from ctypes import wintypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    )
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        # Access denied means the process exists but belongs to someone else.
        return ctypes.get_last_error() == error_access_denied
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _pid_owned_elsewhere(pid: int) -> bool:
    """Whether a journalled call belongs to another process that still exists.

    The probe must never signal the target: on Windows ``os.kill`` terminates
    the process, so a dedicated query is used there.
    """
    if pid == os.getpid():
        return False
    if _IS_WINDOWS:
        try:
            return _windows_pid_alive(pid)
        except (OSError, OverflowError, ValueError, AttributeError):
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, OverflowError, ValueError):
        return False
    return True


class _ReplacementCancelledError(Exception):
    """Internal signal that a cancelled async replacement rolled back."""


class _ReplacementOutcome(Enum):
    """Final transaction outcome observed by the async caller."""

    CANCELLED = "cancelled"
    COMMITTED = "committed"


class _ReplacementCoordinator:
    """Linearize async cancellation against the worker's commit decision."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancellation_requested = False
        self._commit_started = False

    def request_cancellation(self) -> bool:
        """Request rollback unless the worker already won the commit race."""
        with self._lock:
            if self._commit_started:
                return False
            self._cancellation_requested = True
            return True

    def raise_if_cancellation_requested(self) -> None:
        with self._lock:
            if self._cancellation_requested:
                raise _ReplacementCancelledError()

    def begin_commit(self) -> None:
        """Claim the operation for commit or observe a prior cancellation."""
        with self._lock:
            if self._cancellation_requested:
                raise _ReplacementCancelledError()
            self._commit_started = True


class EnhancedSQLiteSession(SQLiteSession):
    """Extended SQLiteSession with title and metadata management.

    This class wraps the official SQLiteSession and adds:
    1. Session titles stored in a separate metadata table
    2. LLM-based title generation from first user message
    3. Token estimation helpers used by the scheduler
    4. The first-turn prompt layout sidecar (``koder_prompt_layouts``)

    Conversation summarization is owned by the scheduler
    (``AutoCompactManager`` + ``llm_compact_messages``); ``add_items`` does not
    summarize. Ephemeral file-read evidence belongs to this actual Session and
    is invalidated when its stored context changes or the Session closes.
    """

    def __init__(
        self,
        session_id: str,
        db_path: Optional[str] = None,
        summarization_threshold: Optional[int] = None,
    ):
        """Initialize enhanced session.

        Args:
            session_id: Unique identifier for this session
            db_path: Path to SQLite database file (default: ~/.koder/koder.db)
            summarization_threshold: Deprecated/inert. Kept only for backwards
                                   compatibility with callers that still set it
                                   (e.g. the scheduler's legacy suppression
                                   hack). It no longer triggers any behavior.
        """
        # Read-before-write evidence is ephemeral conversation state, not
        # process-global state or persisted authorization. Initialize it lazily
        # so metadata-only Session users do not import the tool registry.
        self._file_read_state: Optional["ReadFileState"] = None
        # Set when a tool output was truncated as it was saved; see
        # take_storage_truncation.
        self._storage_truncated = False
        # Whether the route of this session's owner caches its history, set by
        # an owner that saves outside its runs; see _apply_micro_compaction.
        self.history_caching: Optional[bool] = None

        # Set up database path
        if db_path is None:
            home_dir = os.path.expanduser("~")
            koder_dir = os.path.join(home_dir, ".koder")
            os.makedirs(koder_dir, exist_ok=True)
            db_path = os.path.join(koder_dir, "koder.db")

        # Initialize base SQLiteSession
        super().__init__(session_id, db_path)

        # Inert attribute kept for backwards compatibility (see docstring).
        self.summarization_threshold = summarization_threshold
        self._title: Optional[str] = None
        self._tag: Optional[str] = None
        self._color: Optional[str] = None

        # Initialize tiktoken encoder for accurate token counting
        try:
            self.encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            try:
                self.encoder = tiktoken.encoding_for_model("gpt-4o")
            except Exception:
                # Fallback: approximate tokens using UTF-8 bytes
                class _NaiveEncoder:
                    def encode(self, text: str) -> list[int]:
                        return list(text.encode("utf-8"))

                self.encoder = _NaiveEncoder()

    @property
    def file_read_state(self) -> "ReadFileState":
        """Return this live Session's read evidence, shared across its turns."""
        with self._lock:
            if self._closed:
                raise RuntimeError("SQLiteSession is closed")
            if self._file_read_state is None:
                from ..tools.file_state import ReadFileState

                self._file_read_state = ReadFileState()
            return self._file_read_state

    def _invalidate_file_read_state(self) -> None:
        if self._file_read_state is not None:
            self._file_read_state.invalidate_all()

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._invalidate_file_read_state()

    async def clear_session(self) -> None:
        # SDK mutations can finish on their worker after cancellation. Invalidate
        # before admission rather than leaving stale evidence in that case.
        self._invalidate_file_read_state()
        await super().clear_session()
        await asyncio.to_thread(self._clear_session_sidecars_sync)

    def _clear_session_sidecars_sync(self) -> None:
        """Drop this session's started-tool journal and first-turn layout."""
        with self._replacement_connection() as conn:
            self._ensure_pending_table(conn)
            conn.execute(
                f"DELETE FROM {self._PENDING_TOOL_CALLS_TABLE} WHERE session_id = ?",
                (self.session_id,),
            )
            self._delete_prompt_layout(conn)
            conn.commit()

    async def pop_item(self) -> TResponseInputItem | None:
        self._invalidate_file_read_state()
        return await super().pop_item()

    async def _ensure_metadata_table(self) -> None:
        """Ensure the session_metadata table exists."""
        async with sqlite_connection(self.db_path) as conn:
            await _ensure_metadata_schema(conn)

    @classmethod
    async def collect_local_stats(cls, db_path: Optional[str] = None) -> dict[str, object]:
        resolved_db_path = cls._resolve_db_path(db_path)
        session = cls(session_id="stats-probe", db_path=resolved_db_path)
        summary = {
            "total_sessions": 0,
            "total_messages": 0,
            "active_days": 0,
            "first_session_date": None,
            "last_session_date": None,
            "peak_day": None,
        }

        try:
            await session._ensure_metadata_table()
            try:
                async with sqlite_connection(resolved_db_path) as conn:
                    cursor = await conn.execute("""
                        SELECT session_id, created_at, updated_at
                        FROM session_metadata
                        ORDER BY created_at ASC, session_id ASC
                        """)
                    rows = await cursor.fetchall()
                    if rows:
                        total_sessions = len(rows)
                        created_dates = [str(row[1])[:10] for row in rows if row[1]]
                        updated_dates = [str(row[2])[:10] for row in rows if row[2]]
                        all_dates = [*created_dates, *updated_dates]
                        peak_day = None
                        if created_dates:
                            counts = Counter(created_dates)
                            peak_day = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[
                                0
                            ][0]
                        summary.update(
                            {
                                "total_sessions": total_sessions,
                                "active_days": len(set(all_dates)),
                                "first_session_date": (
                                    min(created_dates) if created_dates else None
                                ),
                                "last_session_date": (
                                    max(updated_dates or created_dates)
                                    if (updated_dates or created_dates)
                                    else None
                                ),
                                "peak_day": peak_day,
                            }
                        )

                    for table_name in ("agent_messages", "items"):
                        cursor = await conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table' AND name = ?",
                            (table_name,),
                        )
                        if await cursor.fetchone():
                            cursor = await conn.execute(f"SELECT COUNT(*) FROM {table_name}")
                            row = await cursor.fetchone()
                            summary["total_messages"] = (
                                int(row[0]) if row and row[0] is not None else 0
                            )
                            break
            except Exception:
                return summary

            return summary
        finally:
            session.close()

    @staticmethod
    def _resolve_db_path(db_path: Optional[str] = None) -> str:
        if db_path is not None:
            return db_path
        home_dir = os.path.expanduser("~")
        os.makedirs(os.path.join(home_dir, ".koder"), exist_ok=True)
        return os.path.join(home_dir, ".koder", "koder.db")

    @classmethod
    async def record_session_cwd(
        cls,
        session_id: str,
        cwd: str,
        db_path: Optional[str] = None,
    ) -> None:
        resolved_db_path = cls._resolve_db_path(db_path)
        session = cls(session_id=session_id, db_path=resolved_db_path)
        try:
            await session._ensure_metadata_table()
            async with sqlite_connection(resolved_db_path) as conn:
                await conn.execute(
                    """INSERT INTO session_metadata (session_id, cwd, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(session_id) DO UPDATE SET
                        cwd = excluded.cwd,
                        updated_at = CURRENT_TIMESTAMP""",
                    (session_id, cwd),
                )
                await conn.commit()
        finally:
            session.close()

    @classmethod
    async def get_most_recent_session_for_cwd(
        cls,
        cwd: str,
        db_path: Optional[str] = None,
    ) -> Optional[str]:
        resolved_db_path = cls._resolve_db_path(db_path)
        session = cls(session_id="metadata-probe", db_path=resolved_db_path)
        try:
            await session._ensure_metadata_table()
            async with sqlite_connection(resolved_db_path) as conn:
                cursor = await conn.execute(
                    """SELECT session_id
                    FROM session_metadata
                    WHERE cwd = ?
                    ORDER BY updated_at DESC, created_at DESC, session_id DESC
                    LIMIT 1""",
                    (cwd,),
                )
                row = await cursor.fetchone()
                return row[0] if row else None
        except Exception:
            return None
        finally:
            session.close()

    @classmethod
    async def record_session_agent(
        cls,
        session_id: str,
        agent: str,
        db_path: Optional[str] = None,
    ) -> None:
        resolved_db_path = cls._resolve_db_path(db_path)
        session = cls(session_id=session_id, db_path=resolved_db_path)
        try:
            await session._ensure_metadata_table()
            async with sqlite_connection(resolved_db_path) as conn:
                await conn.execute(
                    """INSERT INTO session_metadata (session_id, agent, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(session_id) DO UPDATE SET
                        agent = excluded.agent,
                        updated_at = CURRENT_TIMESTAMP""",
                    (session_id, agent),
                )
                await conn.commit()
        finally:
            session.close()

    @classmethod
    async def get_session_agent(
        cls,
        session_id: str,
        db_path: Optional[str] = None,
    ) -> Optional[str]:
        resolved_db_path = cls._resolve_db_path(db_path)
        session = cls(session_id=session_id, db_path=resolved_db_path)
        try:
            return await session.get_agent()
        finally:
            session.close()

    async def add_items(self, items: list[TResponseInputItem]) -> None:
        """Persist items to the session storage.

        This session is a pure storage layer for *full* (LLM-based) compaction,
        which is owned entirely by the scheduler's ``AutoCompactManager`` +
        ``llm_compact_messages`` path. The legacy per-user-turn summarizer that
        previously lived here has been removed (it competed with the scheduler's
        modern path and used bare ``print()`` which corrupted the Rich Live UI).
        The ``summarization_threshold`` attribute is kept for backwards
        compatibility with callers that still set it, but it is now inert.

        ``add_items`` *is* the interception point for **micro-compaction**: the
        openai-agents Runner feeds tool outputs back into the conversation and
        then persists them here, so this is the one place we can truncate a
        single oversized tool result before it is written to disk (and re-read
        into future turns). Micro-compaction only *truncates* individual
        oversized outputs -- it never drops items or breaks
        tool_call/tool_result pairing, so item count and call ids are preserved.
        It is a no-op for small outputs, so normal operation is unchanged.

        Where the configured model caches its session history, outputs are
        stored exactly as this turn sent them instead: truncating them here
        would make the next turn's prefix diverge from what the provider cached
        (prompt cache design 7.2.2). Their tools shaped them once, at creation.

        Args:
            items: List of message dictionaries to add
        """
        if not items:
            await super().add_items(items)
            return

        compacted_items = self._apply_micro_compaction(items)
        if compacted_items != items:
            self._invalidate_file_read_state()
            self._storage_truncated = True
        await super().add_items(compacted_items)
        finished = [
            item["call_id"]
            for item in compacted_items
            if isinstance(item, dict)
            and item.get("type") == "function_call_output"
            and isinstance(item.get("call_id"), str)
        ]
        if finished:
            await asyncio.to_thread(self._clear_pending_tool_calls_sync, finished)

    # -- started-tool journal ---------------------------------------------------
    #
    # The SDK appends a turn's function_call/function_call_output items only
    # after its tools finish. A process killed mid-tool would therefore leave no
    # stored trace of the call: resume could not label it and the model would
    # see an unanswered request. Started calls are journalled here and cleared
    # once their result is persisted; leftovers are closed with an explicit
    # interrupted result, never re-executed.

    _PENDING_TOOL_CALLS_TABLE = "koder_pending_tool_calls"

    def _ensure_pending_table(self, conn) -> None:
        conn.execute(f"""CREATE TABLE IF NOT EXISTS {self._PENDING_TOOL_CALLS_TABLE} (
                session_id TEXT NOT NULL,
                call_id TEXT NOT NULL,
                name TEXT NOT NULL,
                arguments TEXT NOT NULL,
                pid INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (session_id, call_id)
            )""")

    async def record_tool_call_started(
        self, call_id: str, name: str, arguments: str, *, pid: Optional[int] = None
    ) -> None:
        """Journal a tool call that is about to execute in this process."""
        owner = os.getpid() if pid is None else pid
        await asyncio.to_thread(
            self._record_pending_tool_call_sync, call_id, name, arguments, owner
        )

    def _record_pending_tool_call_sync(
        self, call_id: str, name: str, arguments: str, pid: int
    ) -> None:
        with self._replacement_connection() as conn:
            self._ensure_pending_table(conn)
            conn.execute(
                f"""INSERT OR REPLACE INTO {self._PENDING_TOOL_CALLS_TABLE}
                (session_id, call_id, name, arguments, pid) VALUES (?, ?, ?, ?, ?)""",
                (self.session_id, call_id, name, arguments, pid),
            )
            conn.commit()

    def _clear_pending_tool_calls_sync(self, call_ids: list[str]) -> None:
        with self._replacement_connection() as conn:
            self._ensure_pending_table(conn)
            conn.executemany(
                f"DELETE FROM {self._PENDING_TOOL_CALLS_TABLE} "
                "WHERE session_id = ? AND call_id = ?",
                [(self.session_id, call_id) for call_id in call_ids],
            )
            conn.commit()

    async def recover_interrupted_tool_calls(self) -> list[str]:
        """Close journalled calls whose run can no longer report a result.

        Only calls owned by this process (callers invoke this at a run/startup
        boundary, when none of its tools is active) or by a process that no
        longer exists are closed. Each gets a synthetic interrupted output so
        call/result pairing stays valid; a call whose real result was already
        persisted is just dropped from the journal. Returns closed call IDs.
        """
        return await asyncio.to_thread(self._recover_interrupted_tool_calls_sync)

    def _recover_interrupted_tool_calls_sync(self) -> list[str]:
        from .tool_interruption import INTERRUPTED_TOOL_OUTPUT

        with self._replacement_connection() as conn:
            self._ensure_pending_table(conn)
            conn.commit()
            try:
                conn.execute("BEGIN IMMEDIATE")
                rows = conn.execute(
                    f"""SELECT call_id, name, arguments, pid
                    FROM {self._PENDING_TOOL_CALLS_TABLE}
                    WHERE session_id = ? ORDER BY created_at, rowid""",
                    (self.session_id,),
                ).fetchall()
                stale = [row for row in rows if not _pid_owned_elsewhere(row[3])]
                if not stale:
                    conn.rollback()
                    return []
                answered: set[str] = set()
                for (message_data,) in conn.execute(
                    f"SELECT message_data FROM {self.messages_table} WHERE session_id = ?",
                    (self.session_id,),
                ):
                    try:
                        stored = json.loads(message_data)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(stored, dict) and stored.get("type") == "function_call_output":
                        answered.add(stored.get("call_id"))
                recovered: list[str] = []
                recovered_items: list[dict] = []
                for call_id, name, arguments, _pid in stale:
                    if call_id not in answered:
                        recovered.append(call_id)
                        recovered_items.append(
                            {
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                                "arguments": arguments,
                            }
                        )
                    conn.execute(
                        f"DELETE FROM {self._PENDING_TOOL_CALLS_TABLE} "
                        "WHERE session_id = ? AND call_id = ?",
                        (self.session_id, call_id),
                    )
                # Calls first, then outputs: the Chat/Responses converters group a
                # parallel batch as one assistant tool_calls message + results.
                recovered_items.extend(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": INTERRUPTED_TOOL_OUTPUT,
                    }
                    for call_id in recovered
                )
                if recovered_items:
                    conn.execute(
                        f"INSERT OR IGNORE INTO {self.sessions_table} (session_id) VALUES (?)",
                        (self.session_id,),
                    )
                    conn.executemany(
                        f"INSERT INTO {self.messages_table} (session_id, message_data) "
                        "VALUES (?, ?)",
                        [(self.session_id, json.dumps(item)) for item in recovered_items],
                    )
                    conn.execute(
                        f"UPDATE {self.sessions_table} SET updated_at = CURRENT_TIMESTAMP "
                        "WHERE session_id = ?",
                        (self.session_id,),
                    )
                conn.commit()
                return recovered
            except BaseException:
                conn.rollback()
                raise

    # -- first-turn prompt layout -----------------------------------------------
    #
    # Prompt cache design 3.4: which blocks of the first user item are project
    # context, recalled memories or the task. A row holds kinds and digests,
    # never content (the stored item is the content), and applies only while
    # its digest matches the session's first stored user item exactly.

    _PROMPT_LAYOUTS_TABLE = "koder_prompt_layouts"

    def _prompt_layout_table_exists(self, conn) -> bool:
        # Reads never create the table, so reading an already migrated
        # database, or one without layouts, writes no schema.
        return (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (self._PROMPT_LAYOUTS_TABLE,),
            ).fetchone()
            is not None
        )

    def _write_prompt_layout(self, conn, layout: PromptLayout) -> None:
        """Upsert inside the caller's write transaction, creating the table on first use."""
        conn.execute(f"""CREATE TABLE IF NOT EXISTS {self._PROMPT_LAYOUTS_TABLE} (
                session_id TEXT PRIMARY KEY,
                format_version INTEGER NOT NULL,
                first_user_digest TEXT NOT NULL,
                blocks_json TEXT NOT NULL
            )""")
        conn.execute(
            f"""INSERT OR REPLACE INTO {self._PROMPT_LAYOUTS_TABLE}
            (session_id, format_version, first_user_digest, blocks_json)
            VALUES (?, ?, ?, ?)""",
            (
                self.session_id,
                layout.format_version,
                layout.first_user_digest,
                layout.blocks_json(),
            ),
        )

    def _read_prompt_layout_row(self, conn):
        if not self._prompt_layout_table_exists(conn):
            return None
        return conn.execute(
            f"""SELECT format_version, first_user_digest, blocks_json
            FROM {self._PROMPT_LAYOUTS_TABLE} WHERE session_id = ?""",
            (self.session_id,),
        ).fetchone()

    def _delete_prompt_layout(self, conn) -> None:
        if self._prompt_layout_table_exists(conn):
            conn.execute(
                f"DELETE FROM {self._PROMPT_LAYOUTS_TABLE} WHERE session_id = ?",
                (self.session_id,),
            )

    def _drop_stale_prompt_layout(self, conn, first_user) -> None:
        """Delete, in the caller's transaction, a layout that does not describe ``first_user``."""
        row = self._read_prompt_layout_row(conn)
        if row is None:
            return
        try:
            if PromptLayout.from_row(*row).describes(first_user):
                return
        except (TypeError, ValueError):
            pass
        self._delete_prompt_layout(conn)

    async def stage_prompt_layout(self, layout: PromptLayout) -> None:
        """Record the layout of a first user item before the SDK persists that item.

        Staging confirms nothing: the row applies only once the first stored
        user item matches its digest. A first turn that fails before its input
        is saved leaves an inert row, which the retried first turn replaces.
        """
        await run_sync_owned(self._stage_prompt_layout_sync, layout)

    def _stage_prompt_layout_sync(self, layout: PromptLayout) -> None:
        with self._replacement_connection() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._write_prompt_layout(conn, layout)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    async def get_prompt_layout(self) -> PromptLayout | None:
        """Return the first-turn layout only while it describes the first user item.

        No row, a staged row whose input was never saved, an unreadable row and
        a digest mismatch all read as no layout, so callers keep their legacy
        handling; the last two leave a local diagnostic. History is not changed.
        """
        row, first_user = await run_sync_owned(self._read_prompt_layout_sync)
        if row is None or first_user is None:
            return None
        try:
            layout = PromptLayout.from_row(*row)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Ignoring unreadable prompt layout of session %s: %s", self.session_id, exc
            )
            return None
        if not layout.describes(first_user):
            logger.warning(
                "Prompt layout of session %s does not match its first user item; "
                "treating the session as legacy",
                self.session_id,
            )
            return None
        return layout

    def _read_prompt_layout_sync(self) -> tuple[tuple | None, dict | None]:
        with self._replacement_connection() as conn:
            row = self._read_prompt_layout_row(conn)
            if row is None:
                return None, None
            rows = conn.execute(
                f"""SELECT message_data FROM {self.messages_table}
                WHERE session_id = ? ORDER BY id ASC""",
                (self.session_id,),
            )
            for (message_data,) in rows:
                try:
                    item = json.loads(message_data)
                except (TypeError, ValueError):
                    continue
                if isinstance(item, dict) and item.get("role") == "user":
                    return row, item
            return row, None

    async def replace_items(
        self,
        items: list[TResponseInputItem],
        *,
        prompt_layout: PromptLayout | None = None,
    ) -> None:
        """Atomically replace this session's ordered conversation items.

        The delete and inserts use the same SQLite connection inside one
        ``BEGIN IMMEDIATE`` transaction. Readers on other connections therefore
        observe either the previous committed history or the complete
        replacement, never an empty intermediate state. Existing serialized
        items retain their database timestamps, and the session metadata row is
        updated without replacing its original creation timestamp.

        The first-turn prompt layout changes in the same transaction:
        ``prompt_layout`` replaces it and must describe the new first user
        item; otherwise a layout that no longer describes it is removed.

        Cancellation is coordinated with the worker thread at the commit
        boundary. If cancellation wins, the transaction rolls back before this
        coroutine raises. If commit wins, this coroutine retrieves the committed
        outcome and returns successfully instead of reporting cancellation.
        """
        # Replacement is also the exact-restore primitive used by scheduler
        # rollback paths.  Do not run append-time micro-compaction here: the
        # supplied ordered snapshot must be persisted byte-for-byte.
        replacement_items = list(items)
        if prompt_layout is not None and not prompt_layout.describes(
            first_user_item(replacement_items)
        ):
            raise ValueError("prompt layout does not describe the replacement's first user item")
        coordinator = _ReplacementCoordinator()
        worker = asyncio.create_task(
            asyncio.to_thread(
                self._replace_items_sync,
                replacement_items,
                coordinator,
                prompt_layout,
            )
        )
        while True:
            try:
                outcome = await asyncio.shield(worker)
                break
            except asyncio.CancelledError:
                coordinator.request_cancellation()

        if outcome is _ReplacementOutcome.CANCELLED:
            raise asyncio.CancelledError

        # Exact replacement reports success only once commit has won. Clear the
        # owner's evidence here so compaction, rewind and repair share a boundary.
        self._invalidate_file_read_state()

    def _replace_items_sync(
        self,
        items: list[TResponseInputItem],
        coordinator: _ReplacementCoordinator,
        prompt_layout: PromptLayout | None = None,
    ) -> _ReplacementOutcome:
        with self._replacement_connection() as conn:
            try:
                coordinator.raise_if_cancellation_requested()
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    f"""SELECT message_data, created_at
                    FROM {self.messages_table}
                    WHERE session_id = ?
                    ORDER BY id ASC""",
                    (self.session_id,),
                )
                preserved_timestamps: dict[str, deque[str]] = defaultdict(deque)
                for message_data, created_at in cursor.fetchall():
                    preserved_timestamps[message_data].append(created_at)

                conn.execute(
                    f"DELETE FROM {self.messages_table} WHERE session_id = ?",
                    (self.session_id,),
                )
                self._before_replace_insert(conn)
                # Preserve the legacy insertion seam used by context-preflight
                # rollback tests. Production replacement inserts remain below
                # so existing message timestamps can be restored precisely.
                self._insert_items(conn, [])
                coordinator.raise_if_cancellation_requested()

                conn.execute(
                    f"INSERT OR IGNORE INTO {self.sessions_table} (session_id) VALUES (?)",
                    (self.session_id,),
                )
                for item in items:
                    message_data = json.dumps(item)
                    timestamps = preserved_timestamps.get(message_data)
                    created_at = timestamps.popleft() if timestamps else None
                    conn.execute(
                        f"""INSERT INTO {self.messages_table}
                        (session_id, message_data, created_at)
                        VALUES (?, ?, COALESCE(?, CURRENT_TIMESTAMP))""",
                        (self.session_id, message_data, created_at),
                    )

                coordinator.raise_if_cancellation_requested()
                conn.execute(
                    f"""UPDATE {self.sessions_table}
                    SET updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = ?""",
                    (self.session_id,),
                )
                if prompt_layout is not None:
                    self._write_prompt_layout(conn, prompt_layout)
                else:
                    self._drop_stale_prompt_layout(conn, first_user_item(items))
                self._before_replace_commit(conn)
                coordinator.begin_commit()
                self._commit_replace_transaction(conn)
                return _ReplacementOutcome.COMMITTED
            except _ReplacementCancelledError:
                self._rollback_replace_transaction_safely(conn)
                return _ReplacementOutcome.CANCELLED
            except BaseException:
                self._rollback_replace_transaction_safely(conn)
                raise

    @contextmanager
    def _replacement_connection(self):
        """Yield a transaction connection whose lifetime is owned by this worker.

        The SDK's normal file-backed path caches one connection in thread-local
        storage. ``replace_items`` runs through ``asyncio.to_thread``, whose
        worker can retire immediately after the call; caching there leaves an
        unclosed sqlite connection for garbage collection. Exact replacement
        still uses the SDK's shared per-database lock, but file-backed workers
        now close their dedicated connection before returning.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("SQLiteSession is closed")
            if self._is_memory_db:
                yield self._shared_connection
                return

            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                yield conn
            finally:
                conn.close()

    def _insert_items(self, conn, items: list[TResponseInputItem]) -> None:
        """Insert raw items for failure-injection compatibility.

        Exact replacement uses the timestamp-preserving loop in
        :meth:`_replace_items_sync`; this helper remains as a transaction-local
        seam so partial-insert failures can be injected and proven to roll back.
        """
        super()._insert_items(conn, items)

    def _before_replace_insert(self, _conn) -> None:
        """Test seam invoked after delete and before replacement inserts."""

    def _before_replace_commit(self, _conn) -> None:
        """Test seam invoked immediately before cancellation/commit linearization."""

    def _commit_replace_transaction(self, conn) -> None:
        """Commit seam used to exercise cancellation after commit has won."""
        conn.commit()

    def _rollback_replace_transaction(self, conn) -> None:
        """Rollback seam used to verify failures are surfaced, never hidden."""
        conn.rollback()

    def _rollback_replace_transaction_safely(self, conn) -> None:
        """Rollback and force the connection out of a failed transaction.

        The overridable rollback helper is a test seam and may itself fail. In
        that case, issue a direct connection rollback before surfacing the
        helper error so this session's thread-local connection cannot retain an
        uncommitted delete or an open failed transaction.
        """
        try:
            self._rollback_replace_transaction(conn)
        except BaseException:
            conn.rollback()
            if conn.in_transaction:
                raise RuntimeError("Forced session replacement rollback did not complete")
            raise

    def take_storage_truncation(self) -> bool:
        """Whether a tool output was truncated as it was saved since the last call.

        The run that saved it keeps sending the output whole; the next run
        reads the shortened copy, so its first request diverges from the
        previous one by design (prompt cache design 7.1, 8).
        """
        truncated, self._storage_truncated = self._storage_truncated, False
        return truncated

    def _apply_micro_compaction(self, items: list[TResponseInputItem]) -> list[TResponseInputItem]:
        """Truncate oversized tool outputs before persisting.

        Reuses ``micro_compact_messages`` (which handles both ``role=='tool'``
        content and ``type=='function_call_output'`` output shapes). Threshold
        and toggle come from environment variables via
        ``MicroCompactConfig.from_env``. Where this session's route caches its
        history the items are returned as sent (see ``storage_policy``); the
        route is only resolved when truncation would change something. This is
        intentionally defensive: any failure falls back to the original items
        so persistence is never broken.
        """
        try:
            from ..harness.memory.micro_compact import (
                MicroCompactConfig,
                micro_compact_messages,
            )
            from ..harness.memory.storage_policy import history_caching_effective

            config = MicroCompactConfig.from_env()
            if not config.enabled:
                return items
            compacted = micro_compact_messages(items, config=config)
            if compacted != items and history_caching_effective(
                self.session_id, policy=self.history_caching
            ):
                return items
            return compacted
        except Exception:
            return items

    def _estimate_tokens(self, messages: List[Dict]) -> int:
        """Estimate complete stored items, including tool arguments and output.

        Args:
            messages: List of message dictionaries

        Returns:
            Estimated total token count
        """
        from ..harness.memory.budget import estimate_serialized_tokens

        return sum(estimate_serialized_tokens(message) for message in messages)

    async def get_title(self) -> Optional[str]:
        """Get the title for this session.

        Returns:
            Session title or None if not set
        """
        try:
            await self._ensure_metadata_table()
            async with sqlite_connection(self.db_path) as conn:
                cursor = await conn.execute(
                    "SELECT title FROM session_metadata WHERE session_id = ?", (self.session_id,)
                )
                row = await cursor.fetchone()
                return row[0] if row and row[0] else None
        except Exception:
            return None

    async def set_title(self, title: str) -> None:
        """Set the title for this session.

        Args:
            title: Title to set
        """
        try:
            await self._ensure_metadata_table()
            async with sqlite_connection(self.db_path) as conn:
                await conn.execute(
                    """INSERT INTO session_metadata (session_id, title, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(session_id) DO UPDATE SET
                        title = excluded.title,
                        updated_at = CURRENT_TIMESTAMP""",
                    (self.session_id, title),
                )
                await conn.commit()
        except Exception as e:
            print(f"[Session] Error setting title: {e}")

    async def get_tag(self) -> Optional[str]:
        """Get the tag for this session."""
        try:
            await self._ensure_metadata_table()
            async with sqlite_connection(self.db_path) as conn:
                cursor = await conn.execute(
                    "SELECT tag FROM session_metadata WHERE session_id = ?",
                    (self.session_id,),
                )
                row = await cursor.fetchone()
                tag = row[0] if row and row[0] else None
                self._tag = tag
                return tag
        except Exception:
            return self._tag

    async def set_tag(self, tag: Optional[str]) -> None:
        """Set or clear the tag for this session."""
        try:
            await self._ensure_metadata_table()
            normalized = tag.strip() if tag and tag.strip() else None
            async with sqlite_connection(self.db_path) as conn:
                await conn.execute(
                    """INSERT INTO session_metadata (session_id, tag, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(session_id) DO UPDATE SET
                        tag = excluded.tag,
                        updated_at = CURRENT_TIMESTAMP""",
                    (self.session_id, normalized),
                )
                await conn.commit()
            self._tag = normalized
        except Exception as e:
            print(f"[Session] Error setting tag: {e}")

    async def get_color(self) -> Optional[str]:
        """Get the display color for this session."""
        try:
            await self._ensure_metadata_table()
            async with sqlite_connection(self.db_path) as conn:
                cursor = await conn.execute(
                    "SELECT color FROM session_metadata WHERE session_id = ?",
                    (self.session_id,),
                )
                row = await cursor.fetchone()
                color = row[0] if row and row[0] else None
                self._color = color
                return color
        except Exception:
            return self._color

    async def set_color(self, color: Optional[str]) -> None:
        """Set or clear the display color for this session."""
        try:
            await self._ensure_metadata_table()
            normalized = color.strip() if color and color.strip() else None
            async with sqlite_connection(self.db_path) as conn:
                await conn.execute(
                    """INSERT INTO session_metadata (session_id, color, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(session_id) DO UPDATE SET
                        color = excluded.color,
                        updated_at = CURRENT_TIMESTAMP""",
                    (self.session_id, normalized),
                )
                await conn.commit()
            self._color = normalized
        except Exception as e:
            print(f"[Session] Error setting color: {e}")

    async def get_cwd(self) -> Optional[str]:
        """Get the recorded working directory for this session."""
        try:
            await self._ensure_metadata_table()
            async with sqlite_connection(self.db_path) as conn:
                cursor = await conn.execute(
                    "SELECT cwd FROM session_metadata WHERE session_id = ?",
                    (self.session_id,),
                )
                row = await cursor.fetchone()
                return row[0] if row and row[0] else None
        except Exception:
            return None

    async def get_agent(self) -> Optional[str]:
        """Get the agent identity recorded for this session."""
        try:
            await self._ensure_metadata_table()
            async with sqlite_connection(self.db_path) as conn:
                cursor = await conn.execute(
                    "SELECT agent FROM session_metadata WHERE session_id = ?",
                    (self.session_id,),
                )
                row = await cursor.fetchone()
                return row[0] if row and row[0] else None
        except Exception:
            return None

    async def generate_title(self, user_message: str) -> str:
        """Generate a concise session title from the first user message.

        Uses LLM to create a 3-6 word title that captures the main intent.

        Args:
            user_message: First user message in the session

        Returns:
            Generated title (fallback to truncated message if generation fails)
        """
        if not user_message or not user_message.strip():
            return "New session"

        prompt = f"""Generate a very short, descriptive title (3-6 words max) for this coding session based on the user's first message. The title should capture the main intent or task. Only return the title text, nothing else.

User message: {user_message[:500]}

Examples of good titles:
- Fix authentication bug
- Add dark mode toggle
- Refactor database queries
- Setup CI/CD pipeline"""

        try:
            title = await llm_completion(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a concise title generator. Return only the title, no quotes or extra text.",
                    },
                    {"role": "user", "content": prompt},
                ],
                use_small=True,
                response_reserve=128,
            )
            # Clean up the title
            title = title.strip().strip("\"'").strip()
            # Limit length
            if len(title) > 50:
                title = title[:47] + "..."
            return title
        except Exception:
            # Fallback: use first 50 chars of user message
            fallback = user_message[:50].strip()
            if len(user_message) > 50:
                fallback += "..."
            return fallback

    async def get_display_name(self) -> str:
        """Get display name for session: 'title - YYYY-MM-DD HH:MM' or session ID.

        Returns:
            Formatted display name
        """
        title = await self.get_title()
        if title:
            from ..utils.sessions import parse_session_dt

            _, dt = parse_session_dt(self.session_id)
            if dt:
                date_suffix = dt.strftime("%Y-%m-%d %H:%M")
                return f"{title} - {date_suffix}"
            return title
        return self.session_id

    @staticmethod
    async def list_sessions_with_titles(
        db_path: Optional[str] = None,
    ) -> list[tuple[str, Optional[str]]]:
        """List all sessions with their titles from the database.

        This is a static method that queries all sessions, not just the current one.

        Args:
            db_path: Path to database (default: ~/.koder/koder.db)

        Returns:
            List of (session_id, title) tuples
        """
        if db_path is None:
            home_dir = os.path.expanduser("~")
            db_path = os.path.join(home_dir, ".koder", "koder.db")

        try:
            async with sqlite_connection(db_path) as conn:
                await _ensure_metadata_schema(conn)

                # Titles/cwd are optional metadata. Discover SDK session records
                # and stored messages even when title generation never ran.
                # Keep legacy items-only databases discoverable as well.
                history_tables = ("agent_sessions", "agent_messages", "items")
                cursor = await conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?, ?, ?)",
                    history_tables,
                )
                available_tables = {row[0] for row in await cursor.fetchall()}
                session_ids = set()
                for table_name in history_tables:
                    if table_name not in available_tables:
                        continue
                    # The identifier comes only from the fixed tuple above.
                    cursor = await conn.execute(f"SELECT DISTINCT session_id FROM {table_name}")
                    rows = await cursor.fetchall()
                    session_ids.update(row[0] for row in rows)

                # One metadata read retains metadata-only sessions and avoids
                # issuing a separate title query for every stored session.
                cursor = await conn.execute("SELECT session_id, title FROM session_metadata")
                titles = {row[0]: row[1] or None for row in await cursor.fetchall()}
                session_ids.update(titles)

                return [(session_id, titles.get(session_id)) for session_id in sorted(session_ids)]

        except Exception as e:
            print(f"[Session] Error listing sessions: {e}")
            return []
