"""Fetch a declared Git revision for review without publishing it to consumers."""

from __future__ import annotations

import math
import re
import time
import uuid
from copy import deepcopy
from dataclasses import asdict

from koder_agent.utils.async_tasks import run_sync_owned

from .capabilities import (
    MAX_PACKAGE_BYTES,
    MAX_PACKAGE_FILE_BYTES,
    MAX_PACKAGE_FILES,
    _source_revision,
)
from .control import Phase
from .git_materialization import git_url
from .manifest import workspace_relative_path
from .workspace_io import _candidate_bytes


def _hex(value, size):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{size}}}", value) is not None


def validate_git_fetch(fetch):
    """Validate durable candidate metadata before resolving any staging path."""
    if fetch is None:
        return
    if (
        not isinstance(fetch, dict)
        or fetch.get("version") != 1
        or not _hex(fetch.get("id"), 32)
        or fetch.get("status") not in {"planned", "fetching", "frozen", "ready", "unknown"}
        or not isinstance(fetch.get("identity"), dict)
        or set(fetch["identity"]) != {"runtime_id", "session_id", "node_id", "generation"}
        or any(not isinstance(v, str) or not v for v in fetch["identity"].values())
        or not isinstance(fetch.get("sources"), dict)
        or not 1 <= len(fetch["sources"]) <= 64
    ):
        raise ValueError("invalid Git candidate fetch receipt")
    for source_id, source in fetch["sources"].items():
        if (
            not isinstance(source_id, str)
            or not isinstance(source, dict)
            or not _hex(source.get("binding_digest"), 64)
            or not _hex(source.get("source_revision"), 64)
            or not _hex(source.get("git_commit"), 40)
            or source.get("status") not in {"planned", "fetching", "frozen"}
            or type(source.get("charged")) is not bool
            or not isinstance(source.get("views"), dict)
            or not source["views"]
        ):
            raise ValueError("invalid Git candidate source")
        for package_id, view in source["views"].items():
            if (
                not isinstance(package_id, str)
                or not isinstance(view, dict)
                or not _hex(view.get("binding_digest"), 64)
                or not _hex(view.get("source_revision"), 64)
                or type(view.get("published")) is not bool
            ):
                raise ValueError("invalid Git candidate view")
            workspace_relative_path(view["root"])
            if view.get("workspace_target") is not None:
                workspace_relative_path(view["workspace_target"])
        candidate = source.get("candidate")
        if source["status"] != "frozen":
            if candidate is not None or source["charged"]:
                raise ValueError("unconfirmed Git fetch cannot claim a frozen input")
            continue
        if not isinstance(candidate, dict) or not source["charged"]:
            raise ValueError("frozen Git input is missing its candidate or budget receipt")
        staging = candidate.get("staging")
        if not isinstance(staging, str):
            raise ValueError("invalid Git candidate staging path")
        parts = workspace_relative_path(staging).parts
        if (
            len(parts) != 2
            or parts[0] != "capability-inputs"
            or not parts[1].startswith("package-")
        ):
            raise ValueError("Git candidate staging escaped its owned directory")
        record = candidate.get("record")
        if (
            not isinstance(record, dict)
            or record.get("binding_digest") != source["binding_digest"]
            or source_id not in source["views"]
            or record.get("root") != source["views"][source_id]["root"]
            or record.get("generation") != fetch["identity"]["generation"]
            or not _hex(record.get("git_commit"), 40)
            or not isinstance(record.get("files"), dict)
            or not isinstance(record.get("directories"), dict)
            or "." not in record["directories"]
            or len(record["files"]) + len(record["directories"]) > MAX_PACKAGE_FILES
            or set(record["files"]) & set(record["directories"])
        ):
            raise ValueError("invalid frozen Git input manifest")
        total = 0
        for relative, metadata in (*record["files"].items(), *record["directories"].items()):
            if relative != ".":
                workspace_relative_path(relative)
            if not isinstance(metadata, dict) or any(
                type(metadata.get(key)) is not int or not 0 <= metadata[key] <= 0o777
                for key in ("source_mode", "materialized_mode")
            ):
                raise ValueError("invalid frozen Git input mode")
            if relative in record["files"]:
                if (
                    relative == "."
                    or not _hex(metadata.get("sha256"), 64)
                    or type(metadata.get("size")) is not int
                    or not 0 <= metadata["size"] <= MAX_PACKAGE_FILE_BYTES
                ):
                    raise ValueError("invalid frozen Git input file")
                total += metadata["size"]
        usage = source.get("usage")
        if (
            total > MAX_PACKAGE_BYTES
            or record.get("revision")
            != _source_revision(record["files"], record["directories"], record["git_commit"])
            or not isinstance(usage, dict)
            or any(
                type(usage.get(key)) is not int or usage[key] < 0
                for key in ("bytes", "files", "entries", "staging_bytes")
            )
            or usage.get("bytes") != total
            or usage.get("staging_bytes") != total
            or usage.get("files") != len(record["files"])
            or type(usage.get("entries")) is not int
            or usage["entries"] < len(record["files"]) + len(record["directories"])
        ):
            raise ValueError("Git candidate revision or input accounting is invalid")
    if fetch["status"] in {"frozen", "ready"} and any(
        source["status"] != "frozen" for source in fetch["sources"].values()
    ):
        raise ValueError("Git candidate fetch is incomplete")


def has_unresolved_git_fetches(batches):
    return any(
        source["status"] == "fetching" and not source["charged"]
        for batch in batches
        for source in batch.get("git_fetch", {}).get("sources", {}).values()
    )


class GitCandidateFetch:
    """One existing maintenance cycle devoted to candidate acquisition."""

    def __init__(self, runtime, batch_id, package_ids, *, timeout=None):
        self.runtime, self.batch_id, self.selected = runtime, batch_id, tuple(package_ids)
        self.operation_id = uuid.uuid4().hex
        self.timeout = timeout
        self.completed = False
        self.owner, self.workspace, self.plan = (
            runtime.control,
            runtime.workspace,
            runtime.control.plan,
        )
        self.batch = self.fetch = None
        self.approved = None
        self.service = None

    def _batch(self):
        from .capability_refresh import CapabilityRefresh

        if self.service is None:
            self.service = CapabilityRefresh(
                **self.runtime._content_refresh_options(),
                packages=self.runtime.capability_packages,
                data_root=self.runtime.data_root / "capability-refresh",
                authorize_workspace=self.runtime._authorize_operation,
            )
        return self.service._batch(self.batch_id)

    async def describe(self):
        batch = self._batch()
        if (
            not self.selected
            or len(self.selected) > 64
            or len(set(self.selected)) != len(self.selected)
        ):
            raise ValueError("Git fetch requires a bounded, unique package selection")
        if batch.get("git_fetch") is not None and batch["git_fetch"]["id"] != self.operation_id:
            raise ValueError("This Git fetch already has a receipt; do not replay it")
        maximum = min(
            self.owner.limits.inputs.timeout_seconds,
            self.owner.limits.setup_timeout_seconds,
            self.owner.limits.max_command_timeout_seconds,
        )
        if self.timeout is not None and (
            type(self.timeout) not in (int, float)
            or not math.isfinite(self.timeout)
            or not 0 < self.timeout <= maximum
        ):
            raise ValueError("Git fetch timeout exceeds its configured limit")
        packages = self.runtime.capability_packages
        canonical = {
            package.declaration.id: (target, package)
            for target, package in packages._git_sources.items()
        }
        selected = set()
        for package_id in self.selected:
            receipt = batch["packages"].get(package_id, {})
            if (
                receipt.get("status") != "requires_setup"
                or receipt.get("reason") != "source_fetch_requires_NEXT03"
            ):
                raise ValueError("Select an existing Git package refresh requiring a source fetch")
            if package_id in canonical:
                selected.add(package_id)
            elif package_id in packages._git_bindings:
                target, _ = packages._git_bindings[package_id]
                selected.add(packages._git_sources[target].declaration.id)
            else:
                raise ValueError("Selected package has no declared Git source")
        sources = {}
        for source_id in sorted(selected):
            target, source = canonical[source_id]
            if source.record is None:
                raise ValueError("Git source must have an existing frozen baseline")
            views = {source_id: source}
            views.update(
                {
                    name: packages.packages[name]
                    for name, (origin, _) in packages._git_bindings.items()
                    if origin == target
                }
            )
            sources[source_id] = {
                "binding_digest": source.binding_digest,
                "source_revision": source.record["revision"],
                "git_commit": source.record["git_commit"],
                "url": git_url(source.source),
                "ref": source.source.ref,
                "subpath": source.source.subpath,
                "views": {
                    name: {
                        "binding_digest": view.binding_digest,
                        "source_revision": view.record["revision"],
                        "root": view.root,
                        "workspace_target": view.workspace_target,
                        "published": view.published,
                    }
                    for name, view in views.items()
                },
            }
        description = {
            "operation": "fetch_git_candidates",
            "batch_id": self.batch_id,
            "sources": sources,
            "timeout_seconds": self.timeout or maximum,
        }
        self.approved = deepcopy(description)
        return description

    def _check(self, recheck, phase, stage):
        recheck()
        operation = self.owner.maintenance
        if (
            self.runtime.control is not self.owner
            or self.runtime.workspace is not self.workspace
            or self.owner.plan is not self.plan
            or not self.owner._maintenance_active
            or self.owner.phase != phase
            or operation is None
            or operation.operation_id != self.operation_id
            or operation.stage != stage
            or phase == Phase.SEALING
            and operation.cleanup_outcome != "confirmed"
        ):
            raise PermissionError("Git candidate fetch lost its maintenance window")

    async def _save(self, *, budget_changed=False):
        await self.service._save(budget_changed=budget_changed)

    async def prepare_inputs(self, recheck):
        self._check(recheck, Phase.SEALING, "quiescing")
        approved = deepcopy(self.approved)
        if approved is None or await self.describe() != approved:
            raise ValueError("Git fetch selection changed after approval")
        self.batch = self._batch()
        self.fetch = {
            "version": 1,
            "id": self.operation_id,
            "identity": asdict(self.owner.identity),
            "status": "planned",
            "sources": {
                name: {**deepcopy(value), "status": "planned", "charged": False}
                for name, value in approved["sources"].items()
            },
        }
        self.batch["git_fetch"] = self.fetch
        await self._save()
        recheck()

    async def setup(self, recheck):
        self._check(recheck, Phase.SETUP, "setup")
        if self.fetch is None or self.fetch["status"] != "planned":
            raise ValueError("Git candidate fetch cannot be replayed")
        budget = self.runtime.capability_packages.budget
        deadline = min(
            budget.operation_deadline(initial=False),
            time.monotonic() + self.approved["timeout_seconds"],
        )
        session = await self.runtime.workspace.start()
        recheck()
        self.fetch["status"] = "fetching"
        await self._save()
        for source_id, source in self.fetch["sources"].items():
            self._check(recheck, Phase.SETUP, "setup")
            source["status"] = "fetching"
            await self._save()
            async with budget.reserve(deadline):
                before = {
                    name: getattr(budget, name)
                    for name in ("bytes", "files", "entries", "staging_bytes")
                }
                candidate = await self.runtime.capability_packages.freeze_git_candidate(
                    source_id, session, deadline=deadline, recheck=recheck
                )
                source.update(
                    status="frozen",
                    charged=True,
                    candidate=candidate,
                    usage={name: getattr(budget, name) - value for name, value in before.items()},
                )
                await self._save(budget_changed=True)
            recheck()
        self.fetch["status"] = "frozen"
        await self._save()
        return 0

    async def seal(self, recheck):
        self._check(recheck, Phase.SEALING, "sealing")
        validate_git_fetch(self.fetch)
        if self.fetch is None or self.fetch["status"] != "frozen":
            raise ValueError("Git candidates have not been durably frozen")
        for source in self.fetch["sources"].values():
            candidate = source["candidate"]
            base = self.runtime.data_root / candidate["staging"]
            if base.is_symlink() or not base.resolve().is_relative_to(
                self.runtime.data_root.resolve()
            ):
                raise ValueError("Git candidate staging escaped its owned directory")
            for relative, metadata in candidate["record"]["files"].items():
                path = base / relative
                if not path.resolve().is_relative_to(base.resolve()):
                    raise ValueError("Git candidate file escaped its staging root")
                await run_sync_owned(_candidate_bytes, path, metadata)
                recheck()
        self.fetch["status"] = "ready"
        await self._save()
        recheck()
        self.completed = True

    async def refresh_skills(self, recheck):
        if not self.completed:
            raise ValueError("Git candidate acquisition remains unconfirmed")
        recheck()  # No published bytes changed, so existing indexes remain current.

    async def aclose(self):
        if self.fetch is not None and not self.completed:
            self.fetch["status"] = "unknown"
            if any(
                source["status"] == "fetching" and not source["charged"]
                for source in self.fetch["sources"].values()
            ):
                self.runtime.capability_packages.budget.known = False
            await self._save()
