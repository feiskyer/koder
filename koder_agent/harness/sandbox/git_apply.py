"""Apply a frozen Git source to its declared views at a content quiet point."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
from pathlib import PurePosixPath

from koder_agent.utils.async_tasks import run_sync_owned

from .capabilities import _digest
from .capability_refresh import CapabilityRefresh, _manifest, _metadata
from .directory_refresh import kind, missing
from .git_views import project_git_views
from .input_refresh import InputRefreshError, _hex, _same
from .workspace_io import WorkspaceConflictError, _candidate_bytes


def validate_git_application(batch):
    application = batch.get("git_apply")
    if application is None:
        return
    from .package_preparation import validate_preparation_manifest

    fetch = batch.get("git_fetch")
    if (
        fetch is None
        or fetch["status"] != "ready"
        or not isinstance(application, dict)
        or application.get("status") not in {"planned", "applying", "preparing", "complete"}
        or application.get("status") == "preparing"
        and not _hex(application.get("preparation_id"), 32)
        or not isinstance(application.get("targets"), dict)
        or not application["targets"].keys() <= fetch["sources"].keys()
    ):
        raise ValueError("invalid Git application receipt")
    for record in application["targets"].values():
        if not isinstance(record, dict):
            raise ValueError("invalid Git writable view receipt")
        validate_preparation_manifest(
            record.get("workspace_files"), record.get("workspace_directories")
        )
    for item in batch["items"]:
        if (
            any(item["package_id"] in source["views"] for source in fetch["sources"].values())
            and type(item.get("workspace_target")) is not bool
        ):
            raise ValueError("invalid Git application view")


class GitCandidateApply(CapabilityRefresh):
    """Share candidate bytes and defer source publication until every write is known."""

    application_key = "git_apply"

    def _batch(self, identifier):
        batch = next((value for value in self.records if value["id"] == identifier), None)
        if batch is None or batch.get("git_fetch", {}).get("status") != "ready":
            raise InputRefreshError("Git candidate acquisition has not completed")
        self.batch = batch
        self.views, self.sources = {}, {}
        for source_id, source in batch["git_fetch"]["sources"].items():
            projected = project_git_views(self.packages, source)
            for package_id, view in projected["packages"].items():
                self.views[package_id, False] = view
                self.sources[package_id] = source_id
            if projected["workspace"] is not None:
                self.views[source_id, True] = projected["workspace"]
        result = super()._batch(identifier)
        for (package_id, writable), view in self.views.items():
            expected = (
                view["record"]["revision"]
                if batch.get(self.application_key, {}).get("status") in {"preparing", "complete"}
                else view["source_revision"]
            )
            if self._package(package_id).record["revision"] != expected:
                raise WorkspaceConflictError("Git source changed after candidate acquisition")
            if writable and batch.get(self.application_key) is not None:
                record = batch[self.application_key]["targets"].get(package_id)
                if (
                    record is None
                    or record.get("root") != view["package_root"]
                    or record.get("revision") != expected
                ):
                    raise ValueError("Git writable view lost its source binding")
        for item in batch["items"]:
            if item["package_id"] not in self.sources:
                continue
            view = self._view(item)
            desired = _manifest(view["record"]).get(item["relative"], missing())
            if not _same(item["host"], desired) or item["candidate"] != self._pointer(item):
                raise PermissionError("Git application differs from its frozen candidate")
        return result

    def _view(self, item):
        try:
            return self.views[item["package_id"], item["workspace_target"]]
        except KeyError:
            raise PermissionError("Git application selected an undeclared view") from None

    def _item_package(self, item):
        if item["package_id"] not in self.sources:
            return super()._item_package(item)
        package = self._package(item["package_id"])
        view = self._view(item)
        if view["writable"]:
            return replace(
                package,
                root=view["root"],
                record=self.batch[self.application_key]["targets"][item["package_id"]],
            )
        return package

    def _source_binding(self, package, relative):
        if package.declaration.id not in self.sources:
            return super()._source_binding(package, relative)
        source_id = self.sources[package.declaration.id]
        source = self.batch["git_fetch"]["sources"][source_id]
        view = self.views[package.declaration.id, package.root != package.record["root"]]
        path = (PurePosixPath(view["subpath"]) / relative).as_posix()
        return f"git:{source_id}@{source['candidate']['record']['git_commit']}/{path}"

    def _pointer(self, item):
        if kind(item["host"]) != "file":
            return None
        view = self._view(item)
        source = self.batch["git_fetch"]["sources"][self.sources[item["package_id"]]]
        paths = sorted(source["candidate"]["record"]["files"])
        return f"{self.batch['git_fetch']['id']}/{paths.index(view['sources'][item['relative']])}"

    def _candidate(self, item):
        if item["package_id"] not in self.sources:
            return super()._candidate(item)
        view = self._view(item)
        source = self.batch["git_fetch"]["sources"][self.sources[item["package_id"]]]
        root = self.packages.runtime.data_root / source["candidate"]["staging"]
        path = root / view["sources"][item["relative"]]
        if root.resolve(strict=True) != root or path.resolve(strict=True) != path:
            raise WorkspaceConflictError("Git candidate staging contains a redirected path")
        return path

    def _frozen_source(self, item, preparing):
        return item["package_id"] in self.sources or super()._frozen_source(item, preparing)

    def _item_mode(self, item, current):
        if not item.get("workspace_target"):
            return super()._item_mode(item, current)
        mode = item["host"]["mode"]
        if mode is None:
            return None
        if self.files.user is not None:
            mode = (mode & 0o707) | ((mode & 0o700) >> 3)
        return (
            (current["mode"] & 0o666) | (mode & 0o111)
            if kind(current) == kind(item["host"])
            else mode
        )

    async def _plan(self, batch, session, check, *, preparation=False):
        # Never replace the source baseline with a partly applied Git tree.
        for (package_id, writable), view in self.views.items():
            package = self._package(package_id)
            if package.record["revision"] != view["source_revision"]:
                raise WorkspaceConflictError("Git source changed after candidate acquisition")
            if not preparation and (
                package.declaration.setup
                or package.record.get("prepared_files")
                or package.record.get("prepared_directories")
            ):
                batch["packages"].setdefault(
                    package_id,
                    {
                        "binding_digest": package.binding_digest,
                        "source_revision": view["source_revision"],
                    },
                ).update(status="requires_setup", reason="git_preparation_requires_NEXT03")
                await self._await(self._save(), check)
                return False
        targets = {}
        items = [item for item in batch["items"] if item["package_id"] not in self.sources]
        for (package_id, writable), view in self.views.items():
            package = self._package(package_id)
            batch["packages"][package_id] = {
                "binding_digest": package.binding_digest,
                "source_revision": view["source_revision"],
                "candidate_revision": view["record"]["revision"],
                "status": "prepared",
            }
            if writable:
                package = replace(package, root=view["root"], record=deepcopy(package.record))
                for name in (
                    "preparation_context",
                    "preparation_revision",
                    "prepared_files",
                    "prepared_directories",
                    "pending_preparation",
                    "refresh_intents",
                ):
                    package.record.pop(name, None)
                targets[package_id] = package.record
            workspace = await self._workspace_tree(package, session, check)
            if not preparation or writable:
                self._workspace_record(package, workspace)
            baseline = _manifest(package.record)
            materialized = _manifest(package.record, materialized=not writable)
            if writable and self.files.user is not None:
                materialized = {
                    path: {
                        **value,
                        "mode": (value["mode"] & 0o707) | ((value["mode"] & 0o700) >> 3),
                    }
                    for path, value in materialized.items()
                }
            host = _manifest(view["record"])
            for relative, before, incoming, current, decision in self._decisions(
                baseline, materialized, host, workspace, preparation=preparation
            ):
                if (
                    preparation
                    and not writable
                    and kind(incoming) != "missing"
                    and (
                        relative in package.record.get("prepared_files", {})
                        or relative in package.record.get("prepared_directories", {})
                    )
                ):
                    decision = "conflict"
                item = {
                    "package_id": package_id,
                    "workspace_target": writable,
                    "relative": relative,
                    "path": (PurePosixPath(view["root"]) / relative).as_posix(),
                    "source": self._source_binding(package, relative),
                    "baseline": before,
                    "host": incoming,
                    "workspace": current,
                    "decision": decision,
                    "authorization": None,
                    "status": {
                        "unchanged": "unchanged",
                        "keep": "kept",
                        "conflict": "conflict",
                    }.get(decision, "pending"),
                }
                item["candidate"] = self._pointer(item)
                items.append(item)
        batch["items"] = items
        batch[self.application_key] = {"status": "planned", "targets": targets}
        await self._await(self._save(), check)
        return True

    def _applied(self, item, observed):
        if item["package_id"] not in self.sources:
            return super()._applied(item, observed)
        record = self._item_package(item).record
        relative = item["relative"]
        for field in ("workspace_files", "workspace_directories"):
            record[field].pop(relative, None)
        if kind(observed) != "missing":
            record["workspace_files" if kind(observed) == "file" else "workspace_directories"][
                relative
            ] = _metadata(observed)
        self._workspace_revision(record)
        record.get("refresh_intents", {}).pop(relative, None)
        if item["status"] != "applied":
            self.files.content.revision += 1
        item.update(status="applied", revision=self.files.content.revision)
        self.files.read_state.forget_workspace_read(self.files.namespace, item["path"])

    @staticmethod
    def _workspace_revision(record):
        record["workspace_revision"] = _digest(
            {
                "source_revision": record["revision"],
                "files": record["workspace_files"],
                "directories": record["workspace_directories"],
            }
        )

    async def _finish(self, batch, check, *, preparation_id=None):
        if batch.get(self.application_key, {}).get("status") != "applying":
            return
        if batch[self.application_key].get("preparation_id") != preparation_id:
            return
        if any(
            item["status"] not in {"applied", "kept", "unchanged"}
            for item in batch["items"]
            if item["package_id"] in self.sources
        ):
            return
        for (package_id, writable), view in self.views.items():
            record = self._item_package(
                {"package_id": package_id, "workspace_target": writable}
            ).record
            for key in ("files", "directories", "revision"):
                record[key] = deepcopy(view["record"][key])
            if "git_commit" in view["record"]:
                record["git_commit"] = view["record"]["git_commit"]
            else:
                record.pop("git_commit", None)
            self._workspace_revision(record)
            if "preparation_revision" in record:
                record["preparation_revision"] = _digest(
                    {
                        "source_revision": record["revision"],
                        "files": record.get("prepared_files", {}),
                        "directories": record.get("prepared_directories", {}),
                    }
                )
            if preparation_id is None:
                batch["packages"][package_id]["status"] = "complete"
        batch[self.application_key]["status"] = (
            "complete" if preparation_id is None else "preparing"
        )
        if preparation_id is not None:
            batch[self.application_key]["preparation_id"] = preparation_id
        await self._await(self._save(), check)

    async def apply(self, identifier, *, recheck):
        check = self._ticket(recheck)
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            if not self.budget.known:
                raise InputRefreshError("saved input budget is unknown; start a new generation")
            self.files.content.require_export_ready()
            batch = self._batch(identifier)
            state = batch.get(self.application_key, {}).get("status")
            if state != "complete" and batch.get(self.application_key, {}).get("preparation_id"):
                raise InputRefreshError(
                    "Git package preparation cannot be continued by ordinary apply"
                )
            if state == "complete":
                return deepcopy(batch)
            if any(
                item["status"] in {"intent", "unknown"}
                for item in batch["items"]
                if item["package_id"] in self.sources
            ):
                raise InputRefreshError(
                    "unknown Git writes require reconciliation before continuation"
                )
            session = await self._await(self.files.workspace.start(), check)
            if state != "applying" and not await self._plan(batch, session, check):
                return deepcopy(batch)
            if any(
                item["status"] == "conflict"
                for item in batch["items"]
                if item["package_id"] in self.sources
            ):
                return deepcopy(batch)
            # Validate every file before the first view write; no fetch or budget charge.
            for item in batch["items"]:
                if item["package_id"] in self.sources and item["candidate"] is not None:
                    await self._await(
                        run_sync_owned(_candidate_bytes, self._candidate(item), item["host"]), check
                    )
            batch[self.application_key]["status"] = "applying"
            await self._await(self._save(), check)
            await self._apply(batch, session, check, package_ids=self.sources)
            await self._finish(batch, check)
            return deepcopy(batch)

    async def reconcile(self, identifier, *, recheck):
        await super().reconcile(identifier, recheck=recheck)
        check = self._ticket(recheck)
        batch = self._batch(identifier)
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            session = await self._await(self.files.workspace.start(), check)
            for item in batch["items"]:
                if item["status"] != "conflict":
                    continue
                package = self._item_package(item)
                current = await self._workspace_entry(package, item["relative"], session, check)
                if _same(current, item["workspace"]):
                    item["status"] = "pending"
                    package.record.get("refresh_intents", {}).pop(item["relative"], None)
            await self._await(self._save(), check)
            await self._finish(batch, check)
        return deepcopy(batch)
