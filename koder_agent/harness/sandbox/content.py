"""Versioned export receipts alongside the existing imported-file baseline."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manifest import PreparedManifest, workspace_relative_path

MAX_EXPORT_FILES = 256
MAX_EXPORT_BYTES = 100 * 1024 * 1024
MAX_EXPORT_BATCHES = 64
MAX_ARTIFACTS = 256
MAX_ARTIFACT_BYTES = 100 * 1024 * 1024
_STATES = {"pending", "intent", "applied", "conflict", "unknown"}


@dataclass(frozen=True)
class WorkspaceChange:
    path: str
    target: Path
    kind: str
    baseline_sha256: str | None
    sha256: str | None
    size: int
    source_mode: int
    materialized_mode: int


class ContentLedger:
    """Receipts reference PreparedManifest; they never duplicate its live index.

    ``owner`` is the host-owned workspace namespace, not a model-supplied ID.
    The complete state is persisted in the owning runtime's state.json.
    """

    def __init__(self, prepared: PreparedManifest, *, owner: str, state: Any = None):
        self.prepared = prepared
        self.owner = owner
        self.revision = 0
        self.exports: list[dict[str, Any]] = []
        self.artifacts: list[dict[str, Any]] = []
        self.outputs: list[dict[str, Any]] = []
        self.output_imports: list[dict[str, Any]] = []
        self.refreshes: list[dict[str, Any]] = []
        self.package_refreshes: list[dict[str, Any]] = []
        self.package_preparations: list[dict[str, Any]] = []
        self.fetches: list[dict[str, Any]] = []
        self.bridge_calls: list[dict[str, Any]] = []
        self.reconciliation_required = False
        if state is not None:
            self._load(state)

    def _load(self, state: Any) -> None:
        if (
            not isinstance(state, dict)
            or state.get("version") != 1
            or state.get("owner") != self.owner
            or type(state.get("revision")) is not int
            or state["revision"] < 0
            or type(state.get("reconciliation_required")) is not bool
            or not isinstance(state.get("exports"), list)
            or len(state["exports"]) > MAX_EXPORT_BATCHES
        ):
            raise ValueError("invalid workspace content ledger")
        for batch in state["exports"]:
            if (
                not isinstance(batch, dict)
                or not isinstance(batch.get("id"), str)
                or len(batch["id"]) != 32
                or any(char not in "0123456789abcdef" for char in batch["id"])
                or type(batch.get("checkpoint")) is not int
                or not isinstance(batch.get("items"), list)
                or not 1 <= len(batch["items"]) <= MAX_EXPORT_FILES
            ):
                raise ValueError("invalid workspace export batch")
            seen = set()
            for item in batch["items"]:
                if not isinstance(item, dict):
                    raise ValueError("invalid workspace export item")
                path = workspace_relative_path(item.get("path", "")).as_posix()
                if path in seen or item.get("target") != str(self.prepared.host_path(path)):
                    raise ValueError("export receipt does not match its authorized input binding")
                seen.add(path)
                if (
                    item.get("status") not in _STATES
                    or type(item.get("mode")) is not int
                    or not 0 <= item["mode"] <= 0o7777
                    or type(item.get("size")) is not int
                    or not 0 <= item["size"] <= MAX_EXPORT_BYTES
                ):
                    raise ValueError("invalid workspace export result")
                for name in ("old_sha256", "sha256"):
                    digest = item.get(name)
                    if digest is not None and (
                        not isinstance(digest, str)
                        or len(digest) != 64
                        or any(char not in "0123456789abcdef" for char in digest)
                    ):
                        raise ValueError("invalid workspace export digest")
        self.revision = state["revision"]
        self.exports = deepcopy(state["exports"])
        self.reconciliation_required = state["reconciliation_required"]
        artifacts = state.get("artifacts", [])
        if not isinstance(artifacts, list) or len(artifacts) > MAX_ARTIFACTS:
            raise ValueError("invalid workspace artifact ledger")
        total = 0
        seen = set()
        for artifact in artifacts:
            if not isinstance(artifact, dict):
                raise ValueError("invalid workspace artifact record")
            identifier = artifact.get("id")
            path = workspace_relative_path(artifact.get("path", "")).as_posix()
            identity = artifact.get("identity")
            if (
                not isinstance(identifier, str)
                or identifier in seen
                or len(identifier) > 96
                or not path.startswith("inputs/mcp/")
                or not isinstance(identity, dict)
                or set(identity) != {"runtime_id", "session_id", "node_id", "generation"}
                or any(
                    not isinstance(value, str) or not value or len(value) > 256
                    for value in identity.values()
                )
                or type(artifact.get("size")) is not int
                or not 0 <= artifact["size"] <= MAX_ARTIFACT_BYTES
                or not isinstance(artifact.get("sha256"), str)
                or len(artifact["sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in artifact["sha256"])
            ):
                raise ValueError("invalid workspace artifact identity or content")
            for name in ("created_at", "expires_at"):
                value = artifact.get(name)
                if value is None and name == "expires_at":
                    continue
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("invalid workspace artifact deadline")
            seen.add(identifier)
            total += artifact["size"]
        if total > MAX_ARTIFACT_BYTES:
            raise ValueError("workspace artifact ledger exceeds its byte limit")
        self.artifacts = deepcopy(artifacts)
        from .output_artifacts import validate_output_imports, validate_outputs

        outputs = state.get("outputs", [])
        validate_outputs(outputs)
        self.outputs = deepcopy(outputs)
        imports = state.get("output_imports", [])
        validate_output_imports(imports)
        self.output_imports = deepcopy(imports)
        from .input_refresh import validate_refreshes

        refreshes = state.get("refreshes", [])
        validate_refreshes(refreshes)
        self.refreshes = deepcopy(refreshes)
        from .capability_refresh import validate_package_refreshes

        package_refreshes = state.get("package_refreshes", [])
        validate_package_refreshes(package_refreshes)
        self.package_refreshes = deepcopy(package_refreshes)
        from .git_refresh import has_unresolved_git_fetches

        if has_unresolved_git_fetches(package_refreshes) or any(
            batch.get("source_update", {}).get("status") in {"fetching", "unknown"}
            for batch in package_refreshes
        ):
            self.prepared.input_budget.known = False
        from .package_preparation import validate_package_preparations

        preparations = state.get("package_preparations", [])
        validate_package_preparations(preparations)
        self.package_preparations = deepcopy(preparations)
        from .setup_fetch import has_unresolved_fetches, validate_fetches

        fetches = state.get("fetches", [])
        validate_fetches(fetches)
        self.fetches = deepcopy(fetches)
        from .file_bridge import validate_bridge_calls

        bridge_calls = state.get("bridge_calls", [])
        validate_bridge_calls(bridge_calls)
        self.bridge_calls = deepcopy(bridge_calls)
        if has_unresolved_fetches(fetches) and any(
            not record["charged"]
            for record in fetches
            if record["status"] in {"downloading", "unknown"}
        ):
            self.prepared.input_budget.known = False

    def state(self) -> dict[str, Any]:
        return {
            "version": 1,
            "owner": self.owner,
            "revision": self.revision,
            "reconciliation_required": self.reconciliation_required,
            "exports": deepcopy(self.exports),
            "artifacts": deepcopy(self.artifacts),
            "outputs": deepcopy(self.outputs),
            "output_imports": deepcopy(self.output_imports),
            "refreshes": deepcopy(self.refreshes),
            "package_refreshes": deepcopy(self.package_refreshes),
            "package_preparations": deepcopy(self.package_preparations),
            "fetches": deepcopy(self.fetches),
            "bridge_calls": deepcopy(self.bridge_calls),
        }

    @property
    def snapshot_revision(self) -> int | None:
        """A snapshot cannot repair a previously detected baseline mismatch."""
        return None if self.reconciliation_required else self.revision

    def restored_snapshot(self, revision: int | None) -> None:
        if revision is None:
            self.reconciliation_required = True
            return
        if type(revision) is not int or revision < 0 or revision > self.revision:
            raise ValueError("invalid snapshot content revision")
        self.reconciliation_required = revision != self.revision

    def require_coherent(self) -> None:
        if self.reconciliation_required:
            raise ValueError(
                "workspace content reconciliation-required: the recovered snapshot predates "
                "the host export baseline; recover the matching snapshot or explicitly resolve "
                "the files before exporting"
            )
        if any(
            item["status"] in {"intent", "unknown"}
            for batch in self.exports
            for item in batch["items"]
        ):
            raise ValueError("workspace export outcome is unknown; reconcile its receipts first")

    def require_export_ready(self) -> None:
        self.require_coherent()
        if len(self.exports) >= MAX_EXPORT_BATCHES:
            raise ValueError("workspace export receipt capacity reached; start a new workspace")


def snapshot_content_revision(record: dict[str, Any]) -> int | None:
    descriptor = record["sandbox_state"].get("snapshot", {})
    saved = record.get("snapshots", {}).get(descriptor.get("id"), {})
    return saved.get("content_revision", 0)
