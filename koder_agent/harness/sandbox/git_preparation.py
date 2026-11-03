"""Prepare all declared views of an already frozen Git candidate."""

from __future__ import annotations

import asyncio
import math
from copy import deepcopy
from dataclasses import asdict

from .control import Phase
from .directory_refresh import kind
from .git_apply import GitCandidateApply
from .input_refresh import InputRefreshError
from .package_preparation import MAX_PACKAGE_PREPARATIONS, PackagePreparationOperation
from .package_refresh_runtime import PackageRefreshOperation
from .setup_fetch import fetch_destination
from .workspace_io import WorkspaceConflictError


class GitPreparationRefresh(GitCandidateApply):
    async def plan_preparation(self, batch_id, package_ids, *, recheck):
        check = self._preparation_ticket(recheck)
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            if not self.budget.known:
                raise InputRefreshError("saved input budget is unknown; start a new generation")
            self.files.content.require_export_ready()
            batch = self._batch(batch_id)
            if set(package_ids) != set(self.sources) or batch.get(self.application_key, {}).get(
                "status"
            ) not in {None, "planned"}:
                raise InputRefreshError("Git preparation must select the whole frozen source group")
            session = await self._await(self.files.workspace.start(), check)
            await self._plan(batch, session, check, preparation=True)
            conflicts = [
                item["path"]
                for item in batch["items"]
                if item["package_id"] in self.sources and item["status"] == "conflict"
            ]
            if conflicts:
                raise WorkspaceConflictError("Git preparation conflicts: " + ", ".join(conflicts))
            return {
                "batch_id": batch_id,
                "package_ids": list(package_ids),
                "identity": asdict(self.owner.identity),
                "epoch": self.owner.epoch,
                "policy_digest": self.owner.plan.policy_digest,
                "packages": {
                    package_id: {
                        "record": deepcopy(self._package(package_id).record),
                        "workspace": {
                            item["relative"]: deepcopy(item["workspace"])
                            for item in batch["items"]
                            if item["package_id"] == package_id
                            and not item["workspace_target"]
                            and kind(item["workspace"]) != "missing"
                        },
                    }
                    for package_id in package_ids
                },
                "items": deepcopy(
                    [item for item in batch["items"] if item["package_id"] in self.sources]
                ),
            }

    async def apply_preparation(self, plan, *, preparation_id, recheck):
        check = self._preparation_ticket(recheck, preparation_id=preparation_id)
        if (
            plan["identity"] != asdict(self.owner.identity)
            or plan["epoch"] != self.owner.epoch
            or plan["policy_digest"] != self.owner.plan.policy_digest
        ):
            raise PermissionError("Git preparation plan belongs to another maintenance ticket")
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            batch = self._batch(plan["batch_id"])
            if set(plan["package_ids"]) != set(self.sources):
                raise PermissionError("Git preparation source group changed")
            session = await self._await(self.files.workspace.start(), check)
            for package_id in plan["package_ids"]:
                package = self._package(package_id)
                self._pending_preparation(package, batch, preparation_id)
                previous, current = (
                    deepcopy(plan["packages"][package_id]["record"]),
                    deepcopy(package.record),
                )
                current.pop("pending_preparation")
                for record in (previous, current):
                    record.pop("preparation_revision", None)
                    record.pop("preparation_context", None)
                if previous != current:
                    raise WorkspaceConflictError("Git package changed after preparation planning")
            for item in plan["items"]:
                current = await self._workspace_entry(
                    self._item_package(item), item["relative"], session, check
                )
                if current != item["workspace"]:
                    raise WorkspaceConflictError(
                        "Git workspace changed after its preparation preimage"
                    )
            # A full tree check also detects additions after the captured preimage.
            for package_id, writable in self.views:
                package = self._item_package(
                    {"package_id": package_id, "workspace_target": writable}
                )
                current = await self._workspace_tree(package, session, check)
                expected = {
                    item["relative"]: item["workspace"]
                    for item in plan["items"]
                    if item["package_id"] == package_id
                    and item["workspace_target"] == writable
                    and kind(item["workspace"]) != "missing"
                }
                if current != expected:
                    raise WorkspaceConflictError(
                        "Git workspace tree changed after preparation planning"
                    )
            for package_id in plan["package_ids"]:
                self._workspace_record(
                    self._package(package_id), plan["packages"][package_id]["workspace"]
                )
                batch["packages"][package_id].update(
                    status="preparing", preparation_id=preparation_id
                )
            batch[self.application_key].update(status="applying", preparation_id=preparation_id)
            await self._await(self._save(), check)
            await self._apply(
                batch, session, check, preparation_id=preparation_id, package_ids=self.sources
            )
            if any(
                item["status"] not in {"applied", "kept", "unchanged"}
                for item in batch["items"]
                if item["package_id"] in self.sources
            ):
                raise WorkspaceConflictError("Git preparation input writes were not confirmed")
            await self._finish(batch, check, preparation_id=preparation_id)
            return deepcopy(batch)

    async def complete_preparation(self, batch_id, package_ids, *, preparation_id, recheck):
        await super().complete_preparation(
            batch_id, package_ids, preparation_id=preparation_id, recheck=recheck
        )
        check = self._preparation_ticket(recheck, preparation_id=preparation_id, complete=True)
        batch = self._batch(batch_id)
        if batch[self.application_key].get("preparation_id") != preparation_id:
            raise PermissionError("Git preparation completion belongs to another operation")
        batch[self.application_key]["status"] = "complete"
        await self._await(self._save(), check)
        return deepcopy(batch)


class GitPreparationOperation(PackagePreparationOperation):
    def _service(self):
        if self.service is None:
            options = self.runtime._content_refresh_options()
            options["authorize_transfer"] = self.authorize_transfer
            self.service = GitPreparationRefresh(
                **options,
                packages=self.runtime.capability_packages,
                data_root=self.runtime.data_root / "capability-refresh",
                authorize_workspace=self.authorize_workspace,
            )
        return self.service

    async def describe(self):
        service = self._service()
        batch = service._batch(self.batch_id)
        if (
            not self.package_ids
            or len(set(self.package_ids)) != len(self.package_ids)
            or not set(self.package_ids) <= service.sources.keys()
        ):
            raise ValueError("select declared packages from this frozen Git candidate")
        if (
            batch.get("git_apply", {}).get("status") not in {None, "planned"}
            or len(self.runtime.files.content.package_preparations) >= MAX_PACKAGE_PREPARATIONS
        ):
            raise ValueError("Git preparation cannot be replayed or exceed receipt capacity")
        self.selected = tuple(service.sources)
        candidates = {}
        for package_id in self.selected:
            package = service._package(package_id)
            if package.record.get("pending_preparation") or package.record.get("refresh_intents"):
                raise ValueError("Git package has an unresolved operation")
            steps = package.declaration.setup
            if self.timeout is not None and (
                type(self.timeout) not in (int, float)
                or not math.isfinite(self.timeout)
                or self.timeout <= 0
            ):
                raise ValueError("Git preparation timeout must be finite and positive")
            for step in steps:
                maximum = (
                    self._owner.limits.max_command_timeout_seconds
                    if step.kind == "command"
                    else self._owner.limits.setup_timeout_seconds
                )
                if self.timeout is not None and self.timeout > min(maximum, step.timeout_seconds):
                    raise ValueError("Git preparation timeout exceeds its configured limit")
            view = service.views[package_id, False]
            candidates[package_id] = {
                "source_revision": view["source_revision"],
                "candidate_revision": view["record"]["revision"],
                "git_commit": view["record"]["git_commit"],
                "workspace_target": package.workspace_target,
                "steps": [
                    {
                        **asdict(step),
                        **(
                            {
                                "resolved_destination": fetch_destination(
                                    self.runtime, step, package_id=package_id
                                )
                            }
                            if step.kind == "fetch_artifact"
                            else {}
                        ),
                    }
                    for step in steps
                ],
            }
        if not any(value["steps"] for value in candidates.values()):
            raise ValueError("Git candidate has no setup recipe; use ordinary package continuation")
        self._described = deepcopy(candidates)
        return {
            "preparation_id": self.operation_id,
            "batch_id": self.batch_id,
            "package_ids": list(self.selected),
            "candidates": candidates,
            "step_timeout_override": self.timeout,
        }

    async def authorize_workspace(self, tool, arguments):
        self._check(self.runtime._recheck_operation, Phase.SEALING, "quiescing")
        with self.runtime.approved_operation_scope(tool, arguments):
            await PackageRefreshOperation.authorize_workspace(self, tool, arguments)
