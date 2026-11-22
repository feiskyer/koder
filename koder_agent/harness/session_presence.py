"""Who is driving a session right now.

A conversation has one writer at a time. A terminal and a browser (or two
terminals) that both ran turns in the same session would interleave their
messages and overwrite each other's tool bookkeeping. Each process that drives
a session therefore claims it here, and a second one is told who holds it.

A claim is a small file named after the session and holding the claimant's
process id. A claim whose process is gone is stale and is taken over without
asking, so a crash never locks a session out.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

KINDS = {"terminal": "a terminal", "web": "the web client", "headless": "a headless run"}


@dataclass(frozen=True)
class Holder:
    """The process that holds a session."""

    pid: int
    kind: str
    started_at: float

    @property
    def where(self) -> str:
        return KINDS.get(self.kind, self.kind)


class SessionInUseError(ValueError):
    """The session is being driven by another live process."""

    def __init__(self, session_id: str, holder: Holder) -> None:
        self.session_id = session_id
        self.holder = holder
        super().__init__(describe(session_id, holder))


def describe(session_id: str, holder: Holder) -> str:
    """What to tell the person who wanted a session someone else is driving."""
    opening = f"Session {session_id} is open in {holder.where} (pid {holder.pid})."
    if holder.kind == "web":
        return (
            f"{opening} Stop its runtime there (session menu, Stop runtime) "
            "or continue in another session."
        )
    return f"{opening} Use it there, close it there first, or continue in another session."


_claimed: set[str] = set()
_registered = False


def _directory() -> Path:
    return Path.home() / ".koder" / "presence"


def _path(session_id: str) -> Path:
    digest = hashlib.sha256(session_id.encode("utf-8", "surrogatepass")).hexdigest()[:24]
    return _directory() / f"{digest}.json"


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # It exists and belongs to someone else.
    except OSError:
        return False
    return True


def _read(path: Path) -> Holder | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Holder(
            pid=int(data["pid"]),
            kind=str(data.get("kind") or "terminal"),
            started_at=float(data.get("started_at") or 0.0),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def holder(session_id: str) -> Holder | None:
    """The live process, other than this one, that holds ``session_id``."""
    found = _read(_path(session_id))
    if found is None or found.pid == os.getpid() or not _alive(found.pid):
        return None
    return found


def holders(session_ids: list[str]) -> dict[str, Holder]:
    """The live holders, other than this process, of the given sessions.

    Reads the claim directory once, so a long session list costs one listing.
    """
    try:
        present = {entry.name for entry in os.scandir(_directory()) if entry.name.endswith(".json")}
    except OSError:
        return {}
    found: dict[str, Holder] = {}
    for session_id in session_ids:
        if _path(session_id).name in present:
            other = holder(session_id)
            if other is not None:
                found[session_id] = other
    return found


def claim(session_id: str, kind: str) -> Holder | None:
    """Take ``session_id`` for this process.

    Returns ``None`` once it is ours, or the live holder that already has it,
    in which case nothing was changed. ``KODER_SESSION_TAKEOVER=1`` takes a
    session from a live holder, for the case where its process is stuck.
    """
    global _registered
    path = _path(session_id)
    other = holder(session_id)
    if other is not None and os.environ.get("KODER_SESSION_TAKEOVER") != "1":
        return other
    payload = json.dumps({"pid": os.getpid(), "kind": kind, "started_at": time.time()})
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}")
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        # Presence is a courtesy between processes; a read-only home must not
        # stop a session from running.
        return None
    # Two claimants racing both write; the file names the one that wrote last.
    written = _read(path)
    if written is not None and written.pid != os.getpid() and _alive(written.pid):
        return written
    _claimed.add(session_id)
    if not _registered:
        _registered = True
        atexit.register(release_all)
    return None


def release(session_id: str) -> None:
    """Give ``session_id`` up if this process holds it."""
    _claimed.discard(session_id)
    path = _path(session_id)
    found = _read(path)
    if found is not None and found.pid == os.getpid():
        try:
            path.unlink()
        except OSError:
            pass


def release_all() -> None:
    for session_id in list(_claimed):
        release(session_id)
