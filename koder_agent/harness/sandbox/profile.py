"""Lightweight owned sandbox references, available before SDK initialization."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from koder_agent.harness.paths import harness_home_dir

from .sessions import SandboxSessionError


def conversation_reference(origin: Path, session_id: str) -> Path:
    identity = f"{origin.resolve()}\0{session_id}".encode()
    key = hashlib.sha256(identity).hexdigest()
    return harness_home_dir().resolve() / "sandboxes" / "sessions" / f"{key}.json"


def native_graph_directory(origin: Path, session_id: str) -> Path:
    identity = f"{origin.resolve()}\0{session_id}".encode()
    return harness_home_dir().resolve() / "native-agents" / hashlib.sha256(identity).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    """Replace one owned record without exposing partially written JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    if os.name != "nt":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def remembered_workspace(origin: Path, session_id: str) -> Path | None:
    reference = conversation_reference(origin, session_id)
    if not reference.exists():
        return None
    try:
        payload = json.loads(reference.read_text(encoding="utf-8"))
        workspace_id = payload["workspace_id"]
        if not isinstance(workspace_id, str) or len(workspace_id) != 32:
            raise ValueError("invalid workspace id")
        int(workspace_id, 16)
        path = reference.parent.parent / workspace_id
        if not (path / "state.json").is_file() and not (path / "control.json").is_file():
            raise ValueError("missing workspace state")
        return path
    except (ValueError, KeyError, TypeError, OSError):
        raise SandboxSessionError(
            "sandbox recovery reference is invalid; inspect /sandbox workspace before retrying"
        ) from None


def remembered_settings_origin(origin: Path, session_id: str, *, data_root=None) -> Path:
    """Read the owned conversation's configuration source without starting compute."""
    origin = Path(origin).resolve()
    data_root = remembered_workspace(origin, session_id) if data_root is None else Path(data_root)
    record_name = "state.json"
    if data_root is None:
        native = native_graph_directory(origin, session_id)
        if (native / "source.json").exists():
            data_root, record_name = native, "source.json"
    elif not (data_root / record_name).exists() and (data_root / "control.json").is_file():
        record_name = "control.json"
    if data_root is None or not (data_root / record_name).exists():
        return origin
    try:
        record = json.loads((data_root / record_name).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("version") != 1:
            raise ValueError("unsupported record")
        if record.get("origin") != str(origin) or record.get("session_id") != session_id:
            raise ValueError("different conversation")
        value = record.get("settings_origin", str(origin))
        if not isinstance(value, str):
            raise ValueError("invalid settings origin")
        path = Path(value).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ValueError("settings origin is unavailable")
        return path.resolve()
    except (ValueError, TypeError, OSError):
        raise SandboxSessionError(
            "sandbox configuration source is invalid or unavailable"
        ) from None


def remember_workspace(origin: Path, session_id: str, data_root: Path) -> None:
    base = harness_home_dir().resolve() / "sandboxes"
    if data_root.parent != base:
        return
    write_json(conversation_reference(origin, session_id), {"workspace_id": data_root.name})


def forget_workspace(origin: Path, session_id: str) -> None:
    conversation_reference(origin, session_id).unlink(missing_ok=True)
