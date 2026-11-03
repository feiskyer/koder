"""Trusted package placement and index authorization inside a content update."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from koder_agent.harness.permissions.results import PermissionEvaluationResult
from koder_agent.tools.permission_context import (
    _ALLOW_ALWAYS_RESULTS,
    _ALLOW_ONCE_RESULTS,
    _ALLOW_SESSION_RESULTS,
    _ask_once_only,
    get_tool_permission_context,
)
from koder_agent.tools.skill import SkillLoader
from koder_agent.utils.async_tasks import run_sync_owned

from .capability_refresh import CapabilityRefresh
from .manifest import workspace_relative_path
from .workspace_io import _candidate_bytes


class PackageRefreshOperation:
    def __init__(self, runtime, package_ids, *, batch_id=None, reconcile=False):
        self.runtime, self.package_ids = runtime, package_ids
        self.batch_id, self.reconcile = batch_id, reconcile
        self.service = None
        self.selected = ()

    async def authorize_workspace(self, tool, arguments):
        path = workspace_relative_path(arguments.get("path") or arguments.get("_sandbox_path"))
        for package_id in self.selected:
            package = self.runtime.capability_packages.packages[package_id]
            if path.is_relative_to(package.root):
                return await self.runtime._authorize_operation(
                    tool, arguments, package_id=package_id
                )
            if (
                package.workspace_target is not None
                and path.is_relative_to(package.workspace_target)
                and self.batch_id is not None
                and self.service.batch.get("git_fetch") is not None
            ):
                return await self.runtime._authorize_operation(tool, arguments)
        raise PermissionError("package refresh attempted to access an unselected package")

    async def run(self, recheck):
        if self.runtime.capability_packages is None:
            raise ValueError("workspace has no declared capability packages")
        service_type = CapabilityRefresh
        if self.batch_id is not None and any(
            batch["id"] == self.batch_id and batch.get("git_fetch") is not None
            for batch in self.runtime.files.content.package_refreshes
        ):
            from .git_apply import GitCandidateApply

            service_type = GitCandidateApply
        self.service = service_type(
            **self.runtime._content_refresh_options(),
            packages=self.runtime.capability_packages,
            data_root=self.runtime.data_root / "capability-refresh",
            authorize_workspace=self.authorize_workspace,
        )
        if self.batch_id is not None:
            batch = self.service._batch(self.batch_id)
            self.selected = tuple(batch["packages"])
            if batch.get("git_fetch") is not None:
                self.selected = tuple(
                    package_id
                    for source in batch["git_fetch"]["sources"].values()
                    for package_id in source["views"]
                )
            action = self.service.reconcile if self.reconcile else self.service.apply
            return await action(self.batch_id, recheck=recheck)
        self.selected = tuple(self.package_ids or ())
        return await self.service.refresh(self.selected, recheck=recheck)

    async def refresh_skills(self, batch, recheck):
        if (
            batch.get("git_fetch") is not None
            and batch.get("git_apply", {}).get("status") != "complete"
        ):
            return
        skills = self.runtime.skills
        if skills is None:
            return
        indexed = {}
        for package_id, receipt in batch["packages"].items():
            if receipt["status"] != "complete":
                continue
            package = self.runtime.capability_packages.packages[package_id]
            authorized = {}
            if (
                "get_skill" in self.runtime.allowed
                and self.runtime.policy.raw.get("skills") is not False
            ):
                definitions = set(self.runtime.capability_packages._definition_paths(package))
                for item in batch["items"]:
                    if (
                        item["package_id"] != package_id
                        or item.get("workspace_target")
                        or item["relative"] not in definitions
                        or item["status"] != "applied"
                        or item["candidate"] is None
                    ):
                        continue
                    directory = str(PurePosixPath(item["path"]).parent)
                    if directory in skills.saved_policies:
                        continue
                    raw = await run_sync_owned(
                        _candidate_bytes, self.service._candidate(item), item["host"]
                    )
                    recheck()
                    base = Path(directory)
                    definition = SkillLoader(base).parse_skill(
                        raw.decode("utf-8"),
                        skill_path=base / "SKILL.md",
                        base_dir=base,
                        source="sandbox",
                        sandbox_paths=True,
                    )
                    if definition is not None:
                        authorized[directory] = definition
                if authorized and not await self.authorize_index(package_id, package, authorized):
                    authorized = {}
                recheck()
            indexed[package_id] = await skills.refresh_package(
                package_id, authorized_definitions=authorized
            )
            recheck()
        batch["skill_index"] = indexed
        self.service._batch(batch["id"])["skill_index"] = indexed

    async def authorize_index(self, package_id, package, definitions):
        context = get_tool_permission_context()
        if context is None or context.approver is None:
            return False
        tool = "sandbox_skill_refresh"
        if tool in context.denied_tools:
            raise PermissionError(context.denied_tools[tool])
        payload = {
            "package_id": package_id,
            "source_revision": package.record["revision"],
            "definitions": {
                path: self.runtime.skills._policy(skill) for path, skill in definitions.items()
            },
        }
        if context.permission_service is not None:
            decision = await context.permission_service.evaluate_tool_call_async(tool, payload)
            if not decision.allowed and not decision.requires_approval:
                raise PermissionError(decision.reason)
        decision = PermissionEvaluationResult.approval_required(
            tool_name=tool,
            reason="Authorize these new skill definitions from the confirmed host package version. Existing workspace and tool restrictions still apply.",
        )
        verdict = await _ask_once_only(context.approver, tool, payload, decision)
        return verdict in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS)
