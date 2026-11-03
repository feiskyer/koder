"""Upgrade only complete, host-owned legacy input-accounting evidence."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path, PurePosixPath

from .content import MAX_ARTIFACT_BYTES, MAX_ARTIFACTS
from .sessions import SandboxSessionError
from .state_store import _read_record, update_workspace_state

_COUNTERS = {"bytes", "files", "entries", "staging_bytes"}


def _hex(value, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(char in "0123456789abcdef" for char in value)
    )


def _legacy_summary(record: dict, *, local_packages: bool, content_owner: str) -> dict | None:
    """Use the pre-shared-budget schema; never infer counters from live files.

    The caller has validated conversation, policy and package bindings through
    normal recovery. Legacy canonical Git is already included in the summary;
    only successful MCP content was separately recorded and needs adding.
    Local package traversal was not recorded, including unpublished lazy loads.
    """
    summary = record.get("input_summary")
    if (
        local_packages
        or not isinstance(summary, dict)
        or set(summary) != _COUNTERS
        or any(type(summary[key]) is not int or summary[key] < 0 for key in _COUNTERS)
        or summary["staging_bytes"] > summary["bytes"]
        or summary["files"] > summary["entries"]
        or record.get("version") != 1
        or record.get("status") != "closed"
    ):
        return None
    control = record.get("control")
    content = record.get("content")
    state = record.get("sandbox_state")
    snapshots = record.get("snapshots")
    if not all(isinstance(item, dict) for item in (control, content, state, snapshots)):
        return None
    if any(
        content.get(channel) not in (None, [])
        for channel in (
            "output_imports",
            "refreshes",
            "package_refreshes",
            "fetches",
            "package_preparations",
            "bridge_calls",
        )
    ):
        return None
    identity = control.get("identity")
    if (
        not isinstance(identity, dict)
        or set(identity) != {"runtime_id", "session_id", "node_id", "generation"}
        or any(not isinstance(value, str) or not value for value in identity.values())
        or identity["session_id"] != record.get("session_id")
        or not _hex(identity["generation"], 32)
        or control.get("version") != 1
        or control.get("phase") not in {"CLOSING", "CLOSED"}
        or not _hex(control.get("policy_digest"), 64)
        or control.get("lock_reasons") != []
        or control.get("had_active_operations") is not False
        or control.get("seal_started") is not False
    ):
        return None
    for name in ("setup_receipt", "seal_receipt"):
        receipt = control.get(name)
        if (
            not isinstance(receipt, dict)
            or receipt.get("generation") != identity["generation"]
            or receipt.get("policy_digest") != control.get("policy_digest")
        ):
            return None
    stop = control.get("stop_result")
    if stop is not None and (
        not isinstance(stop, dict) or stop.get("status") != "confirmed-deleted"
    ):
        return None
    if (
        content.get("version") != 1
        or content.get("owner") != content_owner
        or content.get("reconciliation_required") is not False
        or type(content.get("revision")) is not int
        or content["revision"] < 0
        or not isinstance(content.get("exports"), list)
    ):
        return None
    descriptor = state.get("snapshot")
    if (
        not isinstance(descriptor, dict)
        or not isinstance(descriptor.get("id"), str)
        or not descriptor["id"]
    ):
        return None
    snapshot = snapshots.get(descriptor.get("id"))
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("snapshot") != descriptor
        or snapshot.get("content_revision") != content["revision"]
        or snapshot.get("control_sealed") is not True
    ):
        return None
    packages = content.get("packages")
    if (
        not isinstance(packages, dict)
        or packages.get("version") != 1
        or packages.get("owner")
        != {"session_id": identity["session_id"], "node_id": identity["node_id"]}
        or not isinstance(packages.get("packages"), dict)
        or any(
            not isinstance(package, dict)
            or package.get("generation") != identity["generation"]
            or not _hex(package.get("git_commit"), 40)
            for package in packages["packages"].values()
        )
    ):
        return None
    artifacts = content.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) > MAX_ARTIFACTS:
        return None
    calls: dict[str, set[int]] = {}
    paths = set()
    total = 0
    for artifact in artifacts:
        if not isinstance(artifact, dict) or artifact.get("identity") != identity:
            return None
        identifier = artifact.get("id")
        path = artifact.get("path")
        if not isinstance(identifier, str) or not isinstance(path, str):
            return None
        for name in ("created_at", "expires_at"):
            timestamp = artifact.get(name)
            if name == "expires_at" and timestamp is None:
                continue
            if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
                return None
        call_id, separator, index = identifier.partition(":")
        relative = PurePosixPath(path)
        if (
            not _hex(call_id, 32)
            or separator != ":"
            or not index.isascii()
            or not index.isdecimal()
            or len(index) > 3
            or str(int(index)) != index
            or relative.parts[:3] != ("inputs", "mcp", call_id)
            or len(relative.parts) != 4
            or relative.parts[-1] in {".", ".."}
            or "\\" in path
            or "\0" in path
            or path != relative.as_posix()
            or path in paths
            or int(index) in calls.setdefault(call_id, set())
            or not _hex(artifact.get("sha256"), 64)
            or type(artifact.get("size")) is not int
            or not 0 <= artifact["size"] <= MAX_ARTIFACT_BYTES
        ):
            return None
        calls[call_id].add(int(index))
        paths.add(path)
        total += artifact["size"]
    if total > MAX_ARTIFACT_BYTES or any(
        indices != set(range(len(indices))) for indices in calls.values()
    ):
        return None
    return {
        "scope": "generation-inputs",
        "bytes": summary["bytes"] + total,
        "files": summary["files"] + len(artifacts),
        "entries": summary["entries"] + len(artifacts) + len(calls),
        "staging_bytes": summary["staging_bytes"] + total,
        "migrated_from": hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "migration_source_format": "pre-generation-inputs",
        "migration_algorithm_version": 1,
    }


def migrate_legacy_input_budget(
    path: Path,
    record: dict,
    *,
    local_packages: bool,
    current_control: Callable[[], dict] | None = None,
) -> dict:
    """Atomically upgrade an unchanged, validated recovery record or leave it alone.

    Only the supplied workspace's state/control records are accessed. A selected
    older snapshot remains unknown rather than replacing the current state.
    The caller must not restore the candidate budget until this write succeeds.
    A recovering runtime may supply its live control serializer after acquiring
    the new generation. Only that unchanged STARTING control may accompany the
    migrated summary; historical input and snapshot identities stay unchanged.
    """
    summary = _legacy_summary(
        record,
        local_packages=local_packages,
        content_owner=str(path.parent / "checkpoints" / "remote"),
    )
    if summary is None:
        return record
    migrated = deepcopy(record)
    migrated["input_summary"] = summary
    written = False

    def update(current):
        nonlocal written
        if current != record:
            return None
        if current_control is not None:
            control = current_control()
            published = _read_record(path.parent / "control.json")
            if (
                control.get("phase") != "STARTING"
                or control.get("lock_reasons") != []
                or control.get("stop_result") is not None
                or published is None
                or any(published.get(key) != value for key, value in control.items())
            ):
                raise SandboxSessionError(
                    "input budget migration requires the current STARTING control"
                )
            migrated["control"] = control
        written = True
        return migrated

    update_workspace_state(path.parent, update)
    return migrated if written else record
