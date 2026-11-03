"""Serialize workspace state updates with the existing generation allocation lock."""

from __future__ import annotations

import json
import math
import os
import stat
from collections.abc import Callable
from pathlib import Path

from filelock import FileLock

from .profile import write_json
from .sessions import SandboxSessionError

MAX_WORKSPACE_STATE_BYTES = 64 * 1024 * 1024
_IDENTITY_UNSET = object()


def _read_record(path: Path) -> dict | None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode):
        raise SandboxSessionError("workspace state must be an ordinary file")
    with path.open("rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise SandboxSessionError("workspace state must be an ordinary file")
        raw = stream.read(MAX_WORKSPACE_STATE_BYTES + 1)
    if len(raw) > MAX_WORKSPACE_STATE_BYTES:
        raise SandboxSessionError("workspace state exceeds its metadata limit")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise SandboxSessionError("workspace state must be a JSON object")
    return record


def update_workspace_state(
    data_root: Path,
    update: Callable[[dict | None], dict | None],
    *,
    timeout_seconds: float = 10,
    expected_identity=_IDENTITY_UNSET,
) -> dict | None:
    """Read, update and atomically write one state under ``control.lock``.

    ``update`` runs synchronously under the lock and must validate the current
    ownership and expected before-image. Returning None leaves state unchanged;
    the current record is returned. Authorization belongs outside this call.
    A candidate cannot replace state after its control generation is superseded.
    Legacy workspaces without control.json do not require a control record.
    When supplied, ``expected_identity`` is checked before invoking ``update``
    against control.json (or the saved state when there is no control file).
    An explicit None requires that no control identity has appeared meanwhile.
    """
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("workspace state lock requires a finite positive timeout")
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(data_root / "control.lock"), mode=0o600, timeout=timeout_seconds):
        current = _read_record(data_root / "state.json")
        control = _read_record(data_root / "control.json")
        if control is not None:
            identity = control.get("identity")
            if not isinstance(identity, dict) or any(
                not isinstance(identity.get(key), str) or not identity[key]
                for key in ("runtime_id", "generation", "session_id", "node_id")
            ):
                raise SandboxSessionError("workspace control has an invalid identity")
        if expected_identity is not _IDENTITY_UNSET:
            selected_control = control if control is not None else (current or {}).get("control")
            identity = (selected_control or {}).get("identity")
            if identity != expected_identity:
                raise SandboxSessionError("workspace generation changed before state update")
        candidate = update(current)
        if candidate is None:
            return current
        if control is not None:
            identity = control.get("identity")
            proposed = (candidate.get("control") or {}).get("identity")
            if proposed != identity:
                raise SandboxSessionError("workspace generation changed before state update")
        write_json(data_root / "state.json", candidate)
        return candidate
