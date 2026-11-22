"""The session library: pins, the archive, read marks, copies, exports and search.

Where the flags live
    ``session_metadata`` has a fixed set of columns (title, tag, color, agent,
    cwd) and the session class has no key-value metadata, so a pin, an archive
    time or a read mark cannot ride in the session database without changing a
    schema this client does not own. They are kept in
    ``~/.koder/web-sessions.json`` instead, written atomically under a file
    lock. To stay consistent with the database, the flags of a session are
    dropped as soon as the gateway deletes it, and whenever the flags are
    listed and a session turns out to be gone (deleted by another process).

How conversations are read
    A copy is written through ``EnhancedSQLiteSession``, so it is stored the
    way the runtime stores a session. Exports and search show each stored item
    through ``history.project_history``: they hold what the transcript shows
    and nothing else. Search reads the message table directly, as ``store.py``
    does for the session list, because it has to look at every session.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TypeVar

from aiohttp import web

from .. import store
from ..history import project_history
from ..http import SUPERVISOR, ApiError, blocking, json_response, read_json, text_field

logger = logging.getLogger(__name__)

TITLE_LIMIT = 200
COPY_SUFFIX = " (copy)"
MAX_TURNS = 100_000
BULK_LIMIT = 500
MAX_AGE_DAYS = 3650
SESSION_ID_LIMIT = 128

QUERY_MIN, QUERY_MAX = 2, 200
SEARCH_LIMIT, SEARCH_LIMIT_MAX = 30, 100
# A long session must not crowd every other one out of the results.
MATCHES_PER_SESSION = 3
SNIPPET_CHARS, SNIPPET_LEAD = 160, 48

EXPORT_FORMATS = ("markdown", "json")
# The newest part of a transcript one export holds; older entries are counted, not included.
EXPORT_BLOCKS, EXPORT_CHARS = 20_000, 8 * 1024 * 1024
EXPORT_ARGUMENT_CHARS, EXPORT_OUTPUT_LINES, EXPORT_OUTPUT_CHARS = 400, 12, 1200

# The tables the session list reads; a session is stored when any of them names it.
_ID_TABLES = {"agent_sessions", "agent_messages", "session_metadata"}
_LIKE_ESCAPE = "!"

Flags = dict[str, Any]
_T = TypeVar("_T")


def _now() -> str:
    """This instant in UTC as ISO 8601, to the second."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _whole_number(value: Any, name: str, low: int, high: int) -> int:
    """``value`` when it is an integer from ``low`` to ``high``; anything else is refused."""
    if type(value) is not int or not low <= value <= high:
        raise ApiError(400, f"`{name}` must be a whole number from {low} to {high}.")
    return value


# -- flags -------------------------------------------------------------------------


def flags_path() -> Path:
    return Path.home() / ".koder" / "web-sessions.json"


def _kept(entry: Any) -> Flags:
    """One stored entry reduced to its valid values that differ from the default."""
    if not isinstance(entry, dict):
        return {}
    kept: Flags = {"pinned": True} if entry.get("pinned") is True else {}
    for name in ("archived_at", "read_at"):
        if isinstance(entry.get(name), str) and entry[name]:
            kept[name] = entry[name]
    return kept


def _read_flags() -> dict[str, Flags]:
    """Stored flags by session id. A missing or damaged file holds none."""
    try:
        data = json.loads(flags_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    sessions = data.get("sessions") if isinstance(data, dict) else None
    if not isinstance(sessions, dict):
        return {}
    flags = {str(session_id): _kept(entry) for session_id, entry in sessions.items()}
    return {session_id: entry for session_id, entry in flags.items() if entry}


def _change_flags(change: Callable[[dict[str, Flags]], _T]) -> _T:
    """Let ``change`` edit the stored flags under the file lock and save what it leaves.

    Entries left without a flag are not written, and the file is untouched
    when nothing changed.
    """
    from filelock import FileLock

    from koder_agent.utils.atomic_file import write_text_atomic

    path = flags_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path.with_name(path.name + ".lock")), timeout=5):
        flags = _read_flags()
        before = copy.deepcopy(flags)
        result = change(flags)
        flags = {session_id: entry for session_id, entry in flags.items() if entry}
        if flags != before:
            text = json.dumps({"sessions": flags}, ensure_ascii=False, indent=2, sort_keys=True)
            write_text_atomic(path, text + "\n")
    return result


def _drop_flags(session_ids: set[str]) -> None:
    """Forget the flags of ``session_ids``; the file is left alone when it holds none."""
    if session_ids.isdisjoint(_read_flags()):
        return

    def drop(flags: dict[str, Flags]) -> None:
        for session_id in session_ids:
            flags.pop(session_id, None)

    _change_flags(drop)


def _view(entry: Flags) -> Flags:
    """Stored flags as the client reads them."""
    return {
        "pinned": bool(entry.get("pinned")),
        "archived": bool(entry.get("archived_at")),
        "archived_at": entry.get("archived_at"),
        "read_at": entry.get("read_at"),
    }


def _flag_change(body: dict[str, Any]) -> dict[str, bool]:
    """The flags a request sets: ``pinned`` and ``archived`` either way, ``read`` only on."""
    change = {
        name: body[name] for name in ("pinned", "archived", "read") if body.get(name) is not None
    }
    for name, value in change.items():
        if not isinstance(value, bool):
            raise ApiError(400, f"`{name}` must be true or false.")
    if change.get("read") is False:
        raise ApiError(400, "`read` can only be set to true.")
    if not change:
        raise ApiError(400, "Nothing to change.")
    return change


def _apply(entry: Flags, change: dict[str, bool]) -> Flags:
    """Edit one session's stored flags in place and return them.

    Archiving a session that is already archived keeps its first archive time.
    """
    now = _now()
    if change.get("pinned"):
        entry["pinned"] = True
    elif "pinned" in change:
        entry.pop("pinned", None)
    if change.get("archived"):
        entry.setdefault("archived_at", now)
    elif "archived" in change:
        entry.pop("archived_at", None)
    if change.get("read"):
        entry["read_at"] = now
    return dict(entry)


def _archive(session_ids: list[str], *, spare_pinned: bool) -> list[str]:
    """Archive ``session_ids`` now and return those that were not archived before."""
    now = _now()

    def change(flags: dict[str, Flags]) -> list[str]:
        archived = []
        for session_id in session_ids:
            entry = flags.get(session_id, {})
            if entry.get("archived_at") or (spare_pinned and entry.get("pinned")):
                continue
            flags[session_id] = {**entry, "archived_at": now}
            archived.append(session_id)
        return archived

    return _change_flags(change)


class _Forgetting:
    """Drops the flags of sessions the gateway removes, one file write per burst.

    It listens to the supervisor's index events, so every way the gateway
    deletes a session, here or in the session API, ends the session's flags.
    """

    def __init__(self) -> None:
        self._gone: set[str] = set()
        self._worker: asyncio.Task[None] | None = None

    def __call__(self, event: dict[str, Any]) -> None:
        session_id = (event.get("session") or {}).get("id")
        if event.get("op") != "remove" or not isinstance(session_id, str):
            return
        self._gone.add(session_id)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.ensure_future(self._work())

    async def _work(self) -> None:
        while self._gone:
            batch, self._gone = self._gone, set()
            try:
                await blocking(_drop_flags, batch)
            except Exception:  # noqa: BLE001 - listing the flags drops them later
                logger.warning("Could not drop the flags of deleted sessions", exc_info=True)

    async def settle(self, _app: web.Application | None = None) -> None:
        """Wait until every removal seen so far has been written."""
        if self._worker is not None:
            await self._worker


_FORGETTING: web.AppKey[_Forgetting] = web.AppKey("library_forgetting", _Forgetting)


# -- the session database ------------------------------------------------------------


@contextmanager
def _database() -> Iterator[sqlite3.Connection | None]:
    """A read-only connection to the session database; ``None`` before it exists."""
    path = store.database_path()
    if not path.exists():
        yield None
        return
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as connection:
        yield connection


def _tables(connection: sqlite3.Connection) -> set[str]:
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {row[0] for row in rows}


def _stored_ids() -> set[str]:
    """The id of every session the database holds."""
    with _database() as connection:
        if connection is None:
            return set()
        ids: set[str] = set()
        for table in _ID_TABLES & _tables(connection):
            # Fixed table names; the message table answers from its index.
            rows = connection.execute(f"SELECT DISTINCT session_id FROM {table}")
            ids.update(row[0] for row in rows)
        return ids


def _is_stored(session_id: str) -> bool:
    with _database() as connection:
        if connection is None:
            return False
        return any(
            connection.execute(
                f"SELECT 1 FROM {table} WHERE session_id = ? LIMIT 1", (session_id,)
            ).fetchone()
            for table in _ID_TABLES & _tables(connection)
        )


def _open_ids(request: web.Request) -> set[str]:
    """Sessions the gateway holds in memory: drafts and those with a runtime."""
    supervisor = request.app[SUPERVISOR]
    return {*supervisor.drafts, *supervisor.sessions}


async def _summary(session_id: str) -> dict[str, Any]:
    """The stored session as the session list describes it; unknown ids are refused."""
    summary = await store.session_summary(session_id)
    if summary is None:
        raise ApiError(404, "No such session.")
    return summary


async def _in_use(request: web.Request, session_ids: list[str]) -> set[str]:
    """Those of ``session_ids`` with a runtime here or driven by another process."""
    from koder_agent.harness import session_presence

    supervisor = request.app[SUPERVISOR]
    running = {session_id for session_id in session_ids if supervisor.live(session_id) is not None}
    others = [session_id for session_id in session_ids if session_id not in running]
    return running | set(await blocking(session_presence.holders, others))


# -- flag endpoints ------------------------------------------------------------------


async def _current_flags(request: web.Request) -> dict[str, Flags]:
    """Flags of the sessions that exist; what a vanished session left is dropped for good."""
    flags, stored = await blocking(lambda: (_read_flags(), _stored_ids()))
    # Read after the file: a session flagged since then is one the gateway knows now.
    gone = set(flags) - stored - _open_ids(request)
    if gone:
        await blocking(_drop_flags, gone)
    return {session_id: entry for session_id, entry in flags.items() if session_id not in gone}


async def get_library(request: web.Request) -> web.Response:
    flags = await _current_flags(request)
    sessions = {session_id: _view(entry) for session_id, entry in flags.items()}
    return json_response({"sessions": sessions})


async def patch_session(request: web.Request) -> web.Response:
    session_id = request.match_info["id"]
    change = _flag_change(await read_json(request))
    if session_id not in _open_ids(request) and not await blocking(_is_stored, session_id):
        raise ApiError(404, "No such session.")
    entry = await blocking(
        _change_flags, lambda flags: _apply(flags.setdefault(session_id, {}), change)
    )
    return json_response(_view(entry))


def _session_ids(value: Any) -> list[str]:
    """A request's list of session ids, without repeats."""
    valid = (
        isinstance(value, list)
        and 0 < len(value) <= BULK_LIMIT
        and all(isinstance(item, str) and 0 < len(item) <= SESSION_ID_LIMIT for item in value)
    )
    if not valid:
        raise ApiError(400, f"`ids` must list 1 to {BULK_LIMIT} session ids.")
    return list(dict.fromkeys(value))


async def _unused_for(request: web.Request, days: int) -> list[str]:
    """Listed sessions last active more than ``days`` days ago that nothing is driving."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    old = [
        item["id"]
        for item in await store.list_sessions()
        # Stored times are UTC ``YYYY-MM-DD HH:MM:SS`` and compare as text.
        if str(item["updated_at"] or item["created_at"] or cutoff) < cutoff
    ]
    in_use = await _in_use(request, old)
    return [session_id for session_id in old if session_id not in in_use]


async def archive_sessions(request: web.Request) -> web.Response:
    """Archive the listed sessions, or every session unused for a number of days.

    By age, pinned sessions and sessions in use stay: a pin says the session
    is wanted at hand however old it is.
    """
    body = await read_json(request)
    ids, days = body.get("ids"), body.get("older_than_days")
    if (ids is None) == (days is None):
        raise ApiError(400, "Send either `ids` or `older_than_days`.")
    missing: list[str] = []
    if ids is not None:
        wanted = _session_ids(ids)
        known = await blocking(_stored_ids) | _open_ids(request)
        missing = [session_id for session_id in wanted if session_id not in known]
        targets = [session_id for session_id in wanted if session_id in known]
    else:
        targets = await _unused_for(
            request, _whole_number(days, "older_than_days", 1, MAX_AGE_DAYS)
        )
    archived = await blocking(_archive, targets, spare_pinned=ids is None)
    return json_response({"archived": archived, "missing": missing})


async def delete_archived(request: web.Request) -> web.Response:
    """Delete every archived session that nothing is driving; report the ones left."""
    supervisor = request.app[SUPERVISOR]
    flags = await _current_flags(request)
    archived = [session_id for session_id, entry in flags.items() if entry.get("archived_at")]
    skipped = await _in_use(request, archived)
    deleted = [session_id for session_id in archived if session_id not in skipped]
    for session_id in deleted:
        # As the session API deletes: no runtime is running, so stopping only
        # clears what a stopped one left in the list.
        await supervisor.stop(session_id)
        supervisor.drafts.pop(session_id, None)
        await store.delete_session(session_id)
        supervisor._announce({"type": "index", "op": "remove", "session": {"id": session_id}})
    await request.app[_FORGETTING].settle()
    return json_response({"deleted": deleted, "skipped": sorted(skipped)})


# -- copies --------------------------------------------------------------------------


def _blocks(items: list[Any]) -> list[dict[str, Any]]:
    """Every transcript block of ``items``, whatever their size."""
    return project_history(items, max_blocks=sys.maxsize, max_chars=sys.maxsize)[0]


async def _conversation(session_id: str) -> tuple[list[Any], Any]:
    """A session's stored items and its confirmed first-turn layout."""
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.prompt_context import confirmed_layout

    session = await blocking(EnhancedSQLiteSession, session_id)
    try:
        return await session.get_items(), await confirmed_layout(session)
    finally:
        await blocking(session.close)


def _opens_turn(item: Any) -> bool:
    """Whether the transcript shows ``item`` as a message the person sent."""
    if not isinstance(item, dict) or item.get("role") != "user":
        return False
    return any(block["kind"] == "user" for block in _blocks([item]))


def _first_turns(items: list[Any], layout: Any, turns: int) -> list[Any]:
    """``items`` before the message that opens turn ``turns + 1``.

    A turn opens with a message the person sent, counted as the transcript
    shows them: injected context and goal continuations open no turn.
    """
    from koder_agent.harness.prompt_context import task_view

    opened = 0
    for index, item in enumerate(task_view(items, layout)):
        if _opens_turn(item):
            if opened == turns:
                return items[:index]
            opened += 1
    return items


async def _unused_session_id(request: web.Request) -> str:
    """An id no session has, in the runtime's form: local time to the millisecond."""
    from koder_agent.utils.sessions import default_session_local_ms

    while True:
        session_id = default_session_local_ms()
        if session_id not in _open_ids(request) and not await blocking(_is_stored, session_id):
            return session_id
        await asyncio.sleep(0.001)


def _copy_title(source: dict[str, Any]) -> str:
    """The source's title marked as a copy; an untitled session's copy stays untitled."""
    title = source.get("title") or ""
    return title[: TITLE_LIMIT - len(COPY_SUFFIX)] + COPY_SUFFIX if title else ""


async def _store_copy(
    session_id: str, items: list[Any], layout: Any, *, title: str, source: dict[str, Any]
) -> None:
    """Write ``items`` as the new session ``session_id`` with what lists it.

    The session's exact replacement stores every item as the source stores it
    and the first-turn layout with it, in one transaction, so injected context
    stays out of the copy's transcript. Nothing else is copied: no journal of
    started tool calls, no goal, no usage.
    """
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.prompt_context import first_user_item

    described = layout is not None and layout.describes(first_user_item(items))
    session = await blocking(EnhancedSQLiteSession, session_id)
    try:
        await session.replace_items(items, prompt_layout=layout if described else None)
        if title:
            await session.set_title(title)
    finally:
        await blocking(session.close)
    if source.get("cwd"):
        await EnhancedSQLiteSession.record_session_cwd(session_id, source["cwd"])
    if source.get("agent"):
        await EnhancedSQLiteSession.record_session_agent(session_id, source["agent"])


async def fork_session(request: web.Request) -> web.Response:
    """Copy a stored conversation, whole or up to a turn, into a new session."""
    body = await read_json(request)
    title = text_field(body, "title", required=False, limit=TITLE_LIMIT).strip()
    turns = body.get("upto")
    if turns is not None:
        turns = _whole_number(turns, "upto", 1, MAX_TURNS)
    source = await _summary(request.match_info["id"])
    items, layout = await _conversation(source["id"])
    if turns is not None:
        items = _first_turns(items, layout, turns)
    session_id = await _unused_session_id(request)
    await _store_copy(session_id, items, layout, title=title or _copy_title(source), source=source)
    return json_response({"id": session_id}, status=201)


# -- exports -------------------------------------------------------------------------


def _shortened(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _clipped_output(output: str) -> str:
    """The first lines of a tool's output and, when cut, how much was left out."""
    whole = output.strip("\n")
    kept = "\n".join(whole.split("\n")[:EXPORT_OUTPUT_LINES])[:EXPORT_OUTPUT_CHARS]
    left = len(whole) - len(kept)
    return kept if left <= 0 else f"{kept}\n… {left} more characters"


def _fenced(text: str) -> str:
    """``text`` as a code block whose fence is longer than any run of backticks inside."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def _tool_text(block: dict[str, Any]) -> str:
    """One tool call in a few lines: name, arguments, its state unless completed, output."""
    head = block["name"] or "tool"
    if block["inputs"]:
        arguments = json.dumps(block["inputs"], ensure_ascii=False)
        head += " " + _shortened(arguments, EXPORT_ARGUMENT_CHARS)
    if block["status"] != "completed":
        head += f" [{block['status']}]"
    output = _clipped_output(block["output"])
    return f"{head}\n{output}" if output else head


def _markdown_entry(block: dict[str, Any]) -> tuple[str, str] | None:
    """Whose words a block is and how it reads in the document; ``None`` leaves it out.

    Reasoning is left to the JSON export, which holds every block.
    """
    kind = block["kind"]
    if kind == "user":
        images = block.get("images") or 0
        note = f"_{images} image{'' if images == 1 else 's'} attached_" if images else ""
        return "You", "\n\n".join(part for part in (block["text"].strip(), note) if part)
    if kind == "assistant":
        return "Koder", block["text"].strip()
    if kind == "tool":
        return "Koder", _fenced(_tool_text(block))
    if kind == "notice":
        return "Koder", f"_{block['text']}_"
    return None


def _markdown(session: dict[str, Any], blocks: list[dict[str, Any]], omitted: int) -> str:
    """The transcript as a document: a heading, facts, then the turns in order."""
    title = " ".join((session.get("title") or "Untitled session").split())
    lines = [f"# {title}", "", f"- Session: `{session['id']}`"]
    started = session.get("created_at") or session.get("updated_at")
    if started:
        lines.append(f"- Date: {str(started)[:16]} UTC")
    if session.get("cwd"):
        lines.append(f"- Project: `{session['cwd']}`")
    if omitted:
        lines += ["", f"_{omitted} earlier entries are not included._"]
    speaker = None
    for block in blocks:
        entry = _markdown_entry(block)
        if entry is None:
            continue
        if entry[0] != speaker:
            speaker = entry[0]
            lines += ["", f"## {speaker}"]
        lines += ["", entry[1]]
    return "\n".join(lines) + "\n"


def _json_document(session: dict[str, Any], blocks: list[dict[str, Any]], omitted: int) -> str:
    """The transcript blocks with what the session list knows about the session."""
    names = ("id", "title", "cwd", "agent", "created_at", "updated_at")
    document = {
        "session": {name: session.get(name) for name in names},
        "exported_at": _now(),
        "omitted": omitted,
        "blocks": blocks,
    }
    return json.dumps(document, ensure_ascii=False, indent=2, default=str) + "\n"


def _file_stem(session: dict[str, Any]) -> str:
    """A file name for the session's export that is safe on any system."""
    stem = re.sub(r"[^\w.-]+", "-", session.get("title") or session["id"]).strip("-.")
    return stem[:80] or "session"


def _exported(session: dict[str, Any], items: list[Any], layout: Any, kind: str) -> dict[str, str]:
    """The download for one session: a file name, its text and its media type."""
    from koder_agent.harness.prompt_context import task_view

    blocks, omitted = project_history(
        task_view(items, layout), max_blocks=EXPORT_BLOCKS, max_chars=EXPORT_CHARS
    )
    stem = _file_stem(session)
    if kind == "json":
        content = _json_document(session, blocks, omitted)
        return {"filename": f"{stem}.json", "content": content, "mime": "application/json"}
    content = _markdown(session, blocks, omitted)
    return {"filename": f"{stem}.md", "content": content, "mime": "text/markdown"}


async def export_session(request: web.Request) -> web.Response:
    kind = request.query.get("format", "markdown")
    if kind not in EXPORT_FORMATS:
        raise ApiError(400, "`format` must be markdown or json.")
    session = await _summary(request.match_info["id"])
    items, layout = await _conversation(session["id"])
    return json_response(await blocking(_exported, session, items, layout, kind))


# -- search --------------------------------------------------------------------------


def _fold(text: str) -> str:
    """``text`` lowercased one character at a time, so its positions stay those of ``text``."""
    lowered = text.lower()
    if len(lowered) != len(text):
        # Only U+0130 lowercases to two characters; it stands for itself.
        lowered = "".join(char if len(char.lower()) != 1 else char.lower() for char in text)
    # ``str.lower`` spells a word-final sigma differently; one spelling matches both.
    return lowered.replace("ς", "σ")


def _like_literal(text: str) -> str:
    return re.sub(f"([%_{_LIKE_ESCAPE}])", rf"{_LIKE_ESCAPE}\1", text)


def _like_patterns(needle: str) -> list[str]:
    """``LIKE`` patterns that select every stored row able to hold ``needle``.

    Rows are JSON text. The SDK writes a character outside ASCII as
    ``\\uXXXX`` and another writer may keep it as it is, so both spellings
    are tried. ``LIKE`` ignores the case of ASCII letters only: a letter of
    another script that has a second case becomes a wildcard as wide as its
    spelling, and the check after decoding decides. (Only the Kelvin sign
    lowercases into ASCII; a ``k`` in the query does not find it.)
    """
    escaped, plain = "", ""
    for char in needle:
        spelled = json.dumps(char)[1:-1]
        if char.isascii():
            escaped += _like_literal(spelled)
            plain += _like_literal(spelled)
        elif char.lower() != char or char.upper() != char:
            escaped += re.sub("[0-9a-f]{4}", "____", spelled)
            plain += "_"
        else:
            escaped += spelled
            plain += char
    return list(dict.fromkeys(f"%{pattern}%" for pattern in (escaped, plain)))


def _candidate_query(patterns: list[str]) -> str:
    """Rows of one session that may hold the query in something a person or the model said.

    Messages carry a ``role`` key; a message typed while a tool ran is kept in
    that tool's result under the queue marker. Tool calls, other results and
    reasoning are never read.
    """
    hits = " OR ".join(f"message_data LIKE ? ESCAPE '{_LIKE_ESCAPE}'" for _ in patterns)
    return (
        f"SELECT message_data FROM agent_messages WHERE session_id = ? AND ({hits}) "
        "AND (message_data LIKE '%\"role\"%' OR message_data LIKE ?) ORDER BY id DESC"
    )


def _prompt_layout(connection: sqlite3.Connection, session_id: str) -> Any:
    """The session's first-turn layout row, which tells injected context from the task."""
    from koder_agent.harness.prompt_context import PromptLayout

    row = connection.execute(
        "SELECT format_version, first_user_digest, blocks_json FROM koder_prompt_layouts "
        "WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    try:
        return PromptLayout.from_row(*row) if row is not None else None
    except (TypeError, ValueError):
        return None


def _snippet(text: str, start: int, end: int) -> str:
    """About ``SNIPPET_CHARS`` characters of ``text`` around ``text[start:end]``, on one line."""
    lead = max(0, start - SNIPPET_LEAD)
    tail = min(len(text), max(end, lead + SNIPPET_CHARS))
    body = " ".join(text[lead:tail].split())
    return ("…" if lead else "") + body + ("…" if tail < len(text) else "")


def _found(text: str, needle: str) -> str | None:
    """A snippet of ``text`` around the first place it holds ``needle``, ignoring case."""
    at = _fold(text).find(needle)
    return None if at < 0 else _snippet(text, at, at + len(needle))


class _MessageSearch:
    """One query over the stored messages, a session at a time."""

    def __init__(self, connection: sqlite3.Connection, needle: str) -> None:
        from koder_agent.core.queued_input import QUEUED_TOOL_OUTPUT_HEADER

        tables = _tables(connection)
        patterns = _like_patterns(needle)
        self._connection = connection
        self._needle = needle
        self._searchable = "agent_messages" in tables
        self._layouts = "koder_prompt_layouts" in tables
        self._query = _candidate_query(patterns)
        self._parameters = (*patterns, f"%[{QUEUED_TOOL_OUTPUT_HEADER}]%")

    def _shown(self, session_id: str) -> Iterator[dict[str, Any]]:
        """Transcript blocks of the session's candidate rows, newest row first."""
        from koder_agent.harness.prompt_context import task_view

        layout, looked = None, not self._layouts
        rows = self._connection.execute(self._query, (session_id, *self._parameters))
        with closing(rows):
            for (data,) in rows:
                try:
                    item = json.loads(data)
                except ValueError:
                    continue
                if isinstance(item, dict) and item.get("role") == "user":
                    if not looked:
                        layout, looked = _prompt_layout(self._connection, session_id), True
                    item = task_view([item], layout)[0]
                yield from _blocks([item])

    def matches(self, session_id: str) -> list[tuple[str, str]]:
        """Role and snippet of the session's newest messages that hold the query."""
        found: list[tuple[str, str]] = []
        if not self._searchable:
            return found
        with closing(self._shown(session_id)) as blocks:
            for block in blocks:
                if block["kind"] not in ("user", "assistant"):
                    continue
                snippet = _found(block["text"], self._needle)
                if snippet is not None:
                    found.append((block["kind"], snippet))
                    if len(found) == MATCHES_PER_SESSION:
                        break
        return found


def _search(sessions: list[dict[str, Any]], query: str, limit: int) -> list[dict[str, Any]]:
    """Up to ``limit`` matches in titles and conversations, most recent session first."""
    needle = _fold(query)
    archived = {session_id for session_id, entry in _read_flags().items() if "archived_at" in entry}
    matches: list[dict[str, Any]] = []
    with _database() as connection:
        messages = _MessageSearch(connection, needle) if connection is not None else None
        for session in sessions:
            if len(matches) >= limit:
                break
            title = _found(session["title"] or "", needle)
            found = [("title", title)] if title is not None else []
            if messages is not None:
                found += messages.matches(session["id"])
            for role, snippet in found:
                matches.append(
                    {
                        "session": session["id"],
                        "title": session["title"],
                        "cwd": session["cwd"],
                        "role": role,
                        "snippet": snippet,
                        "updated_at": session["updated_at"] or session["created_at"],
                        "archived": session["id"] in archived,
                    }
                )
    return matches[:limit]


async def search_sessions(request: web.Request) -> web.Response:
    """Find text the person or the model wrote, and titles, across the listed sessions."""
    query = request.query.get("q", "").strip()
    if len(query) < QUERY_MIN:
        raise ApiError(400, f"Type at least {QUERY_MIN} characters to search.")
    if len(query) > QUERY_MAX:
        raise ApiError(400, f"Search for at most {QUERY_MAX} characters.")
    wanted = request.query.get("limit")
    if wanted is None:
        limit = SEARCH_LIMIT
    else:
        number = int(wanted) if wanted.isascii() and wanted.isdigit() else None
        limit = _whole_number(number, "limit", 1, SEARCH_LIMIT_MAX)
    sessions = await store.list_sessions()
    # One more than asked for tells whether anything was left out.
    matches = await blocking(_search, sessions, query, limit + 1)
    return json_response({"matches": matches[:limit], "truncated": len(matches) > limit})


# -- wiring --------------------------------------------------------------------------


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/library", get_library)
    routes.add_get("/api/library/search", search_sessions)
    routes.add_post("/api/library/archive", archive_sessions)
    routes.add_delete("/api/library/archived", delete_archived)
    routes.add_patch("/api/library/{id}", patch_session)
    routes.add_post("/api/library/{id}/fork", fork_session)
    routes.add_get("/api/library/{id}/export", export_session)


def setup(app: web.Application) -> None:
    forgetting = _Forgetting()
    app[_FORGETTING] = forgetting
    app[SUPERVISOR].index_listeners.add(forgetting)
    app.on_cleanup.append(forgetting.settle)
