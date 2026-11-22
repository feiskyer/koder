"""What Koder is told and what it remembers, as the files the runtime reads.

Three kinds of file shape a session before its first message: instruction
files (``AGENTS.md`` in the places ``instruction_paths`` names), memories (one
fact per markdown file in ``~/.koder/memory`` and ``<project>/.koder/memory``,
found again each turn by retrieval) and the notes a custom agent keeps for
itself (the ``agent-memory`` directories). This area lists them for one
project, serves their text and saves edits. A file is always named by the id
the list gave it, never by a path, so only listed files can be read, written or
deleted; a link that leads out of the project or the home directory is listed
but stays closed.

It also serves AutoDream, the consolidation that runs when a session ends:
what it last did, and the memories and skill drafts waiting for review.
Approving or rejecting goes through the runtime's own queue, so the terminal's
``/memory approve`` and this page are one decision.

AutoDream's own module is not imported here: it loads the model client, which
would cost the gateway a second and some 200 MB for a status line. Its state
file and task records are small JSON and are read as such.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import stat
import uuid
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from aiohttp import web

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field

MAX_FILE_BYTES = 512 * 1024
# Entries listed per directory, and agents listed per store.
MAX_LISTED = 500
MAX_AGENTS = 100
DREAM_RUNS = 5
_FRONTMATTER_BYTES = 16 * 1024
_TASK_BYTES = 64 * 1024
_INDEX = "MEMORY.md"
_DELETABLE = frozenset({"memory", "notes", "agent"})
_UNCHECKED = object()


@dataclass(frozen=True)
class MemoryFile:
    """One file of the list: what it is, where it is, and the directory it may not leave."""

    id: str
    kind: str  # instructions | index | memory | notes | agent
    scope: str  # user | project | agent
    label: str
    path: Path
    root: Path
    agent: str | None = None
    store: str | None = None


# -- the list --------------------------------------------------------------------


def _instruction_files(cwd: Path, home: Path) -> list[MemoryFile]:
    """The guides the runtime loads for ``cwd``, in its order."""
    from koder_agent.harness.instructions import instruction_paths

    files = []
    for path in instruction_paths(cwd):
        if path.is_relative_to(cwd):
            scope, root, label = "project", cwd, path.relative_to(cwd).as_posix()
        elif path.is_relative_to(home):
            scope, root, label = "user", home, "~/" + path.relative_to(home).as_posix()
        else:
            scope, root, label = "user", path.parent, str(path)
        files.append(MemoryFile(f"instructions:{label}", "instructions", scope, label, path, root))
    return files


def _markdown_below(directory: Path) -> list[Path]:
    """Markdown files below ``directory`` by name, bounded; linked directories are not entered."""
    found: list[Path] = []
    for folder, _folders, names in os.walk(directory):
        found.extend(Path(folder) / name for name in names if name.endswith(".md"))
        if len(found) > MAX_LISTED:
            break
    return sorted(found)[:MAX_LISTED]


def _memory_files(directory: Path, scope: str, root: Path) -> list[MemoryFile]:
    """The index and the memories of one directory, as retrieval scans it."""
    if not directory.is_dir():
        return []
    files = []
    for path in _markdown_below(directory):
        relative = path.relative_to(directory).as_posix()
        if relative == _INDEX:
            files.insert(
                0, MemoryFile(f"memory:{scope}:{_INDEX}", "index", scope, _INDEX, path, root)
            )
        elif path.name != _INDEX:
            files.append(
                MemoryFile(f"memory:{scope}:{relative}", "memory", scope, relative, path, root)
            )
    return files


def _session_notes(cwd: Path) -> list[MemoryFile]:
    """The notes the runtime appends to while it works in ``cwd``, once it has begun them."""
    from koder_agent.harness.memory.session_memory import SessionMemoryManager

    path = SessionMemoryManager(cwd).notes_path
    if not path.exists():
        return []
    label = path.relative_to(cwd).as_posix()
    return [MemoryFile("notes:project", "notes", "project", label, path, cwd)]


def _agent_names(directory_of: Callable[[str], Path]) -> list[str]:
    """The agents that have a folder in the store ``directory_of`` places them in."""
    try:
        with os.scandir(directory_of("agent").parent) as entries:
            names = [entry.name for entry in entries if entry.is_dir(follow_symlinks=False)]
    except OSError:
        return []
    return sorted(names)[:MAX_AGENTS]


def _agent_files(cwd: Path, home: Path) -> list[MemoryFile]:
    """What each agent keeps for itself, per store; its ``MEMORY.md`` is listed even before it exists."""
    from koder_agent.harness import paths

    stores: tuple[tuple[str, Callable[[str], Path], Path], ...] = (
        ("user", paths.user_agent_memory_dir, home),
        ("project", functools.partial(paths.project_agent_memory_dir, cwd), cwd),
        ("local", functools.partial(paths.local_agent_memory_dir, cwd), cwd),
    )
    files = []
    for store, directory_of, root in stores:
        for agent in _agent_names(directory_of):
            directory = directory_of(agent)
            notes = [path for path in _markdown_below(directory) if path != directory / _INDEX]
            for path in (directory / _INDEX, *notes):
                relative = f"{agent}/{path.relative_to(directory).as_posix()}"
                files.append(
                    MemoryFile(
                        id=f"agent:{store}:{relative}",
                        kind="agent",
                        scope="agent",
                        label=relative,
                        path=path,
                        root=root,
                        agent=agent,
                        store=store,
                    )
                )
    return files


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path))


def _files(cwd: Path) -> list[MemoryFile]:
    """Every file the runtime reads or keeps for memory in ``cwd``; one real file is listed once."""
    from koder_agent.harness.paths import harness_home_dir, harness_project_dir

    home = Path.home()
    listed = [
        *_instruction_files(cwd, home),
        *_memory_files(harness_home_dir() / "memory", "user", home),
        *_memory_files(harness_project_dir(cwd) / "memory", "project", cwd),
        *_session_notes(cwd),
        *_agent_files(cwd, home),
    ]
    unique: dict[Path, MemoryFile] = {}
    for file in listed:
        unique.setdefault(_real(file.path), file)
    return list(unique.values())


# -- one file --------------------------------------------------------------------


def _inside(path: Path, root: Path) -> bool:
    """Whether ``path``, with every link followed, is ``root`` or lies below it."""
    real, real_root = _real(path), _real(root)
    return real == real_root or real_root in real.parents


def _status(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None


def _refusal(file: MemoryFile) -> str | None:
    """Why ``file`` cannot be opened here, or ``None`` when it can."""
    real = _real(file.path)
    if not _inside(real, file.root):
        return f"This file is a link to {real}, outside {file.root}."
    status = _status(real)
    if status is None:
        return None
    if not stat.S_ISREG(status.st_mode):
        return "This is not a regular file."
    if status.st_size > MAX_FILE_BYTES:
        return f"The file is larger than {MAX_FILE_BYTES // 1024} KiB."
    return None


def _utc(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds")


def _frontmatter(path: Path) -> dict[str, str | None]:
    """A memory's type and description, as the runtime's own parser reads them."""
    from koder_agent.harness.memory.memory_files import parse_memory_file

    try:
        with path.open("rb") as stream:
            head = stream.read(_FRONTMATTER_BYTES).decode("utf-8", "replace")
        parsed = parse_memory_file(head)
    except Exception:  # noqa: BLE001 - a memory with damaged frontmatter is still listed
        return {}
    return {
        "type": parsed.memory_type if isinstance(parsed.memory_type, str) else None,
        "description": parsed.description[:300] if isinstance(parsed.description, str) else None,
    }


def _describe(file: MemoryFile) -> dict[str, Any]:
    real = _real(file.path)
    status = _status(real)
    reason = _refusal(file)
    unlinked = _real(file.root) / file.path.relative_to(file.root)
    described: dict[str, Any] = {
        "id": file.id,
        "kind": file.kind,
        "scope": file.scope,
        "label": file.label,
        "path": str(file.path),
        "link": str(real) if real != unlinked else None,
        "exists": status is not None,
        "size": status.st_size if status is not None else None,
        "modified": _utc(status.st_mtime) if status is not None else None,
        "editable": reason is None,
        "deletable": _deletable(file),
        "reason": reason,
        "agent": file.agent,
        "store": file.store,
        "type": None,
        "description": None,
    }
    if file.kind == "memory" and reason is None and status is not None:
        described.update(_frontmatter(real))
    return described


def _deletable(file: MemoryFile) -> bool:
    """Whether the runtime does without ``file``, and removing it stays inside its root."""
    present = file.path.is_symlink() or file.path.exists()
    return file.kind in _DELETABLE and present and _inside(file.path.parent, file.root)


def _locate(cwd: Path, file_id: str) -> MemoryFile:
    for file in _files(cwd):
        if file.id == file_id:
            return file
    raise ApiError(404, "No such memory file.")


def _opened(cwd: Path, file_id: str) -> MemoryFile:
    file = _locate(cwd, file_id)
    reason = _refusal(file)
    if reason is not None:
        raise ApiError(409, reason)
    return file


def _raw(file: MemoryFile) -> bytes | None:
    """The file's bytes, or ``None`` when it does not exist yet."""
    try:
        return _real(file.path).read_bytes()
    except FileNotFoundError:
        return None


def _revision(raw: bytes | None) -> str | None:
    """What a later save names to say which version it edited."""
    return None if raw is None else "sha256:" + hashlib.sha256(raw).hexdigest()


def _text(raw: bytes | None) -> str:
    if raw is None:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ApiError(409, "The file is not UTF-8 text, so it cannot be edited here.") from None


def _publish(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one step, keeping its mode; a new file gets the usual one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        with suppress(FileNotFoundError):
            os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
        os.replace(temporary, path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary)


def _with_line_endings(text: str, previous: bytes | None) -> str:
    """``text`` with the line endings the file already uses; a browser always sends ``\\n``."""
    if previous is not None and b"\r\n" in previous and "\r" not in text:
        return text.replace("\n", "\r\n")
    return text


def _read(cwd: Path, file_id: str) -> dict[str, Any]:
    file = _opened(cwd, file_id)
    raw = _raw(file)
    return {"file": _describe(file), "text": _text(raw), "revision": _revision(raw)}


def _write(cwd: Path, file_id: str, text: str, expected: Any) -> dict[str, Any]:
    file = _opened(cwd, file_id)
    current = _raw(file)
    if expected is not _UNCHECKED and expected != _revision(current):
        raise ApiError(
            409, "The file changed on disk since it was opened. Reload it, or overwrite it."
        )
    _publish(_real(file.path), _with_line_endings(text, current))
    return {"file": _describe(file), "revision": _revision(_raw(file))}


def _points_at(line: str, relative: str) -> bool:
    """Whether an index line has the skill's form ``- <description>: <relative path>``."""
    entry = line.strip()
    return entry[:1] in ("-", "*") and entry.rpartition(": ")[2].removeprefix("./") == relative


def _forget_in_index(file: MemoryFile, files: list[MemoryFile]) -> bool:
    """Drop the index line of a deleted memory, as the ``remember`` skill does."""
    index = next(
        (item for item in files if item.kind == "index" and item.scope == file.scope), None
    )
    if index is None or _refusal(index) is not None:
        return False
    try:
        lines = _text(_raw(index)).splitlines(keepends=True)
    except ApiError:
        return False
    kept = [line for line in lines if not _points_at(line, file.label)]
    if len(kept) == len(lines):
        return False
    _publish(_real(index.path), "".join(kept))
    return True


def _delete(cwd: Path, file_id: str) -> dict[str, Any]:
    files = _files(cwd)
    file = next((item for item in files if item.id == file_id), None)
    if file is None:
        raise ApiError(404, "No such memory file.")
    if file.kind not in _DELETABLE:
        raise ApiError(409, "Koder expects this file. Clear its text instead of deleting it.")
    if not _deletable(file):
        raise ApiError(409, "There is no file to delete here.")
    file.path.unlink()
    return {"ok": True, "index_updated": file.kind == "memory" and _forget_in_index(file, files)}


# -- AutoDream -------------------------------------------------------------------


def _count(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


def _dream_state(home: Path) -> dict[str, Any] | None:
    """The counters AutoDream keeps about itself; ``None`` before it has saved any."""
    try:
        data = json.loads((home / ".koder" / "auto_dream_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    last = data.get("last_dream_time")
    return {
        "last_run": _utc(last) if type(last) in (int, float) else None,
        "sessions_since": _count(data.get("session_count")),
        "runs": _count(data.get("dream_count")),
    }


def _dream_run(root: Path, name: str) -> dict[str, Any] | None:
    from koder_agent.harness.memory.approved_writer import read_trusted_file
    from koder_agent.harness.tasks.models import TaskRecord

    try:
        raw = read_trusted_file(root, name, maximum_bytes=_TASK_BYTES)
        task = TaskRecord.from_dict(json.loads(raw.decode("utf-8")))
    except Exception:  # noqa: BLE001 - one damaged record must not hide the others
        return None
    facts = task.metadata if isinstance(task.metadata, dict) else {}
    errors = facts.get("errors") if isinstance(facts.get("errors"), list) else []
    return {
        "id": str(task.id),
        "status": str(task.status),
        "started_at": facts.get("started_at") or task.created_at,
        "finished_at": facts.get("finished_at"),
        "memories_written": _count(facts.get("memories_written")),
        "memory_candidates_staged": _count(facts.get("memory_candidates_staged")),
        "skill_candidates_staged": _count(facts.get("skill_candidates_staged")),
        "errors": [str(error)[:320] for error in errors[:5]],
    }


def _dream_runs(home: Path) -> list[dict[str, Any]]:
    """AutoDream's latest runs, newest first, from the task records it writes."""
    root = home / ".koder" / "tasks" / "auto-dream"
    try:
        numbers = sorted(
            (int(path.stem) for path in root.glob("*.json") if path.stem.isdecimal()),
            reverse=True,
        )
    except OSError:
        return []
    runs = (_dream_run(root, f"{number}.json") for number in numbers[:DREAM_RUNS])
    return [run for run in runs if run is not None]


def _stores() -> list[Any]:
    """The review queues that exist; looking at a queue never creates it."""
    try:
        from koder_agent.harness.memory import candidates
    except ImportError:  # The queue locks with ``fcntl``; a platform without it has no queue.
        return []
    stores = (
        candidates.default_memory_candidate_store(),
        candidates.default_skill_candidate_store(),
    )
    return [store for store in stores if store.root.is_dir()]


def _candidate(record: Any, *, text: bool = False) -> dict[str, Any]:
    payload = record.payload
    described = {
        "id": record.id,
        "kind": record.kind,
        "state": record.state,
        "created_at": record.created_at,
        "scope": record.storage_scope,
        "project": record.origin_project_root,
        "session": record.origin_session_id,
        "type": payload.get("type"),
        "name": payload.get("name"),
        "description": payload.get("description", ""),
    }
    if text:
        described["text"] = payload.get("content") or payload.get("instructions") or ""
    return described


def _candidates() -> list[dict[str, Any]]:
    records = [record for store in _stores() for record in store.list()]
    records.sort(key=lambda record: (record.created_at, record.id))
    return [_candidate(record) for record in records]


def _find_candidate(candidate_id: str) -> dict[str, Any]:
    for store in _stores():
        try:
            record = store.get(candidate_id)
        except ValueError:
            break  # Not an id the queue could have issued.
        if record is not None:
            return {"candidate": _candidate(record, text=True)}
    raise ApiError(404, "No such candidate is waiting for review.")


def _queues() -> dict[str, Any]:
    stores = {store.kind: store for store in _stores()}
    return {"memory_store": stores.get("memory"), "skill_store": stores.get("skill")}


def _approve(candidate_id: str) -> dict[str, Any]:
    from koder_agent.harness.memory.candidates import approve_candidate

    _find_candidate(candidate_id)
    try:
        result = approve_candidate(
            candidate_id, skill_draft_dir=Path.home() / ".koder" / "skill-drafts", **_queues()
        )
    except KeyError:
        raise ApiError(404, "No such candidate is waiting for review.") from None
    except (ValueError, FileExistsError) as error:
        raise ApiError(409, f"The candidate could not be approved: {error}.") from error
    return {
        "ok": True,
        "kind": result.kind,
        "status": result.status,
        "path": str(result.output_path) if result.output_path else None,
    }


def _reject(candidate_id: str) -> dict[str, Any]:
    from koder_agent.harness.memory.candidates import reject_candidate

    _find_candidate(candidate_id)
    if not reject_candidate(candidate_id, **_queues()):
        raise ApiError(404, "No such candidate is waiting for review.")
    return {"ok": True}


def _overview(cwd: Path) -> dict[str, Any]:
    home = Path.home()
    return {
        "cwd": str(cwd),
        "home": str(home),
        "max_bytes": MAX_FILE_BYTES,
        "files": [_describe(file) for file in _files(cwd)],
        "auto_dream": {
            "state": _dream_state(home),
            "runs": _dream_runs(home),
            "candidates": _candidates(),
        },
    }


# -- requests --------------------------------------------------------------------


def _file_id(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise ApiError(400, "`id` names a file of the memory list.")
    return value


def _new_text(body: dict[str, Any]) -> str:
    text = body.get("text")
    if not isinstance(text, str):
        raise ApiError(400, "`text` must be a string.")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        raise ApiError(400, "`text` is not valid Unicode text.") from None
    if size > MAX_FILE_BYTES:
        raise ApiError(413, f"The text is larger than {MAX_FILE_BYTES // 1024} KiB.")
    return text


async def get_memory(request: web.Request) -> web.Response:
    cwd = Path(project_directory(request))
    return json_response(await blocking(_overview, cwd))


async def get_file(request: web.Request) -> web.Response:
    cwd = Path(project_directory(request))
    return json_response(await blocking(_read, cwd, _file_id(request.query.get("id"))))


async def put_file(request: web.Request) -> web.Response:
    body = await read_json(request)
    cwd = Path(project_directory(request, body.get("cwd")))
    text = _new_text(body)
    expected = body.get("expected", _UNCHECKED)
    if expected is not _UNCHECKED and expected is not None:
        expected = text_field(body, "expected", limit=128)
    return json_response(await blocking(_write, cwd, _file_id(body.get("id")), text, expected))


async def delete_file(request: web.Request) -> web.Response:
    cwd = Path(project_directory(request))
    return json_response(await blocking(_delete, cwd, _file_id(request.query.get("id"))))


async def get_candidate(request: web.Request) -> web.Response:
    return json_response(await blocking(_find_candidate, request.match_info["id"]))


async def approve_candidate(request: web.Request) -> web.Response:
    return json_response(await blocking(_approve, request.match_info["id"]))


async def reject_candidate(request: web.Request) -> web.Response:
    return json_response(await blocking(_reject, request.match_info["id"]))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/memory", get_memory)
    routes.add_get("/api/memory/file", get_file)
    routes.add_put("/api/memory/file", put_file)
    routes.add_delete("/api/memory/file", delete_file)
    routes.add_get("/api/memory/candidates/{id}", get_candidate)
    routes.add_post("/api/memory/candidates/{id}/approve", approve_candidate)
    routes.add_post("/api/memory/candidates/{id}/reject", reject_candidate)
