"""One explicitly approved rebuild of already frozen local capability inputs."""

from __future__ import annotations

import hashlib
import math
import shlex
import uuid
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import PurePosixPath

from koder_agent.utils.async_tasks import run_sync_owned

from .backend_control import BackendControlError, PreparationEnvironmentBackend
from .capabilities import MAX_PACKAGE_BYTES, MAX_PACKAGE_FILE_BYTES, MAX_PACKAGE_FILES, _digest
from .capability_refresh import CapabilityRefresh, _metadata
from .control import Phase
from .directory_refresh import directory
from .input_refresh import _hex, _same
from .manifest import workspace_relative_path
from .package_refresh_runtime import PackageRefreshOperation
from .path_arguments import resolve_bound_argument
from .profile import write_json
from .setup_commands import run_setup_command
from .setup_fetch import fetch_destination, run_setup_fetch
from .workspace_io import _stage_candidate

MAX_PACKAGE_PREPARATIONS = 64


def _valid_execution_environment(value):
    return (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(key, str) and isinstance(item, str) for key, item in value.items())
    )


async def current_preparation_environment(runtime):
    backend = runtime.backend_control
    if not isinstance(backend, PreparationEnvironmentBackend):
        raise BackendControlError("backend cannot verify the package preparation environment")
    execution = await backend.preparation_environment(runtime.workspace)
    if not _valid_execution_environment(execution):
        raise BackendControlError("invalid package preparation execution environment")
    return {
        "backend": runtime.state.backend,
        "host_platform": runtime.state.platform,
        "run_as": runtime.run_as.model_dump(mode="json") if runtime.run_as is not None else None,
        "policy_digest": runtime.control.plan.policy_digest,
        "authority_digest": runtime.control.plan.authority_digest,
        "execution": deepcopy(execution),
    }


def validate_preparation_manifest(files, directories, *, root=False, limits=None):
    maximum_entries = limits.max_entries if limits is not None else MAX_PACKAGE_FILES + 1
    maximum_bytes = limits.max_bytes if limits is not None else MAX_PACKAGE_BYTES
    maximum_file_bytes = limits.max_file_bytes if limits is not None else MAX_PACKAGE_FILE_BYTES
    if (
        not isinstance(files, dict)
        or not isinstance(directories, dict)
        or len(files) + len(directories) > maximum_entries
        or set(files) & set(directories)
        or root
        and "." not in directories
    ):
        raise ValueError("invalid capability preparation input manifest")
    total = 0
    for relative, metadata in (*files.items(), *directories.items()):
        if relative != ".":
            workspace_relative_path(relative)
        if (
            not isinstance(metadata, dict)
            or type(metadata.get("materialized_mode")) is not int
            or not 0 <= metadata["materialized_mode"] <= 0o777
        ):
            raise ValueError("invalid capability preparation input mode")
        if relative in files:
            if (
                relative == "."
                or not _hex(metadata.get("sha256"), 64)
                or type(metadata.get("size")) is not int
                or not 0 <= metadata["size"] <= maximum_file_bytes
            ):
                raise ValueError("invalid capability preparation input content")
            total += metadata["size"]
    if total > maximum_bytes:
        raise ValueError("capability preparation input exceeds its byte limit")


def input_revision(files, directories):
    return _digest({"files": files, "directories": directories})


def preparation_revision(record):
    return _digest(
        {
            "version": 2,
            "context": record["preparation_context"],
            "files": record.get("prepared_files", {}),
            "directories": record.get("prepared_directories", {}),
        }
    )


def validate_preparation_context(record, declaration, runtime, *, manifest_source=False):
    context = record["preparation_context"]
    if (
        not isinstance(context, dict)
        or context.get("version") != 2
        or not _hex(context.get("id"), 32)
        or context.get("source_revision") != record["revision"]
        or context.get("recipe_digest") != _digest([asdict(step) for step in declaration.setup])
        or not isinstance(context.get("environment"), dict)
        or context.get("environment_digest") != _digest(context["environment"])
        or context["environment"].get("backend") != runtime.state.backend
        or context["environment"].get("host_platform") != runtime.state.platform
        or not _valid_execution_environment(context["environment"].get("execution"))
        or context["environment"].get("run_as")
        != (runtime.run_as.model_dump(mode="json") if runtime.run_as is not None else None)
    ):
        raise ValueError("invalid capability preparation context")
    limits = None
    if manifest_source:
        source = next(
            (
                batch.get("source_update", {}).get("sources", {}).get(declaration.id)
                for batch in runtime.files.content.package_refreshes
                if batch.get("source_apply", {}).get("preparation_id") == context["id"]
            ),
            None,
        )
        if source is None or source.get("workspace_source") != record["root"]:
            raise ValueError("manifest preparation requires its trusted source transaction")
        limits = runtime.control.limits.inputs
    validate_preparation_manifest(
        context.get("input_files"), context.get("input_directories"), root=True, limits=limits
    )
    validate_preparation_manifest(
        record.get("prepared_files", {}), record.get("prepared_directories", {}), limits=limits
    )
    if context.get("input_revision") != input_revision(
        context["input_files"], context["input_directories"]
    ) or record.get("preparation_revision") != preparation_revision(record):
        raise ValueError("invalid capability preparation revision")
    # An input may be a user-owned W-only file. It never becomes generated output.
    if (set(context["input_files"]) | set(context["input_directories"])) & (
        set(record.get("prepared_files", {})) | set(record.get("prepared_directories", {}))
    ):
        raise ValueError("prepared outputs cannot replace protected workspace inputs")
    if record.get("workspace_files") != {
        **context["input_files"],
        **record.get("prepared_files", {}),
    } or record.get("workspace_directories") != {
        **context["input_directories"],
        **record.get("prepared_directories", {}),
    }:
        raise ValueError("prepared workspace differs from its input and output manifests")


def validate_pending_preparation(pending):
    if (
        not isinstance(pending, dict)
        or not _hex(pending.get("id"), 32)
        or not _hex(pending.get("batch_id"), 32)
        or pending.get("status") not in {"applying", "setup", "prepared"}
        or not isinstance(pending.get("preimage"), str)
    ):
        raise ValueError("invalid pending capability preparation")
    parts = pending["preimage"].split("/")
    if (
        len(parts) != 3
        or parts[0] != pending["id"]
        or not _hex(parts[1], 24)
        or parts[2] != "index.json"
    ):
        raise ValueError("invalid capability preparation preimage")
    if pending["status"] != "applying":
        validate_preparation_manifest(
            pending.get("input_files"), pending.get("input_directories"), root=True
        )
        if pending.get("input_revision") != input_revision(
            pending["input_files"], pending["input_directories"]
        ):
            raise ValueError("invalid pending capability preparation input revision")


def validate_package_preparations(records):
    if not isinstance(records, list) or len(records) > MAX_PACKAGE_PREPARATIONS:
        raise ValueError("invalid package preparation ledger")
    seen = set()
    for record in records:
        if (
            not isinstance(record, dict)
            or not _hex(record.get("id"), 32)
            or record["id"] in seen
            or not _hex(record.get("batch_id"), 32)
            or record.get("status") not in {"preparing", "setup", "prepared", "complete", "unknown"}
            or not isinstance(record.get("identity"), dict)
            or set(record["identity"]) != {"runtime_id", "session_id", "node_id", "generation"}
            or any(not isinstance(value, str) or not value for value in record["identity"].values())
            or not isinstance(record.get("policy_digest"), str)
            or not record["policy_digest"]
            or not isinstance(record.get("packages"), dict)
            or not 1 <= len(record["packages"]) <= 64
            or not isinstance(record.get("steps"), list)
        ):
            raise ValueError("invalid package preparation receipt")
        seen.add(record["id"])
        for package_id, item in record["packages"].items():
            if not isinstance(package_id, str) or not isinstance(item, dict):
                raise ValueError("invalid prepared package receipt")
            validate_pending_preparation(
                {
                    "id": record["id"],
                    "batch_id": record["batch_id"],
                    "status": "applying",
                    "preimage": item.get("preimage"),
                }
            )
            if record["status"] == "complete" and not all(
                _hex(item.get(field), 64)
                for field in (
                    "source_revision",
                    "input_revision",
                    "preparation_revision",
                    "workspace_revision",
                )
            ):
                raise ValueError("complete package preparation receipt is incomplete")
        for step in record["steps"]:
            if (
                not isinstance(step, dict)
                or step.get("package_id") not in record["packages"]
                or type(step.get("index")) is not int
                or step["index"] < 0
                or step.get("status") not in {"unknown", "success", "failed"}
                or step.get("exit_code") is not None
                and type(step["exit_code"]) is not int
            ):
                raise ValueError("invalid package preparation step receipt")
        if record["status"] in {"prepared", "complete"} and (
            not record["steps"]
            and record.get("operation")
            not in {"reprepare_current_workspace", "update_existing_sources"}
            or any(
                step["status"] != "success" or step["exit_code"] != 0 for step in record["steps"]
            )
        ):
            raise ValueError("complete package preparation has no successful setup receipt")


class PackagePreparationOperation(PackageRefreshOperation):
    def __init__(self, runtime, batch_id, package_ids, timeout=None):
        super().__init__(runtime, tuple(package_ids or ()), batch_id=batch_id)
        self.operation_id = uuid.uuid4().hex
        self.selected = self.package_ids
        self.timeout = timeout
        self.record = self.batch = None
        self.completed = False
        self._owner = runtime.control
        self._workspace = runtime.workspace
        self._plan = self._owner.plan
        self._leases = []
        self._described = None
        self._environment = None
        self.preimage_root = runtime.data_root / "package-preparations" / "preimages"

    def rebase_unstarted(self, owner):
        """Bind an approved recipe to replacement compute before its first write."""
        if (
            self.record is not None
            or self.batch is not None
            or any(
                item["id"] == self.batch_id for item in self.runtime.files.content.package_refreshes
            )
        ):
            raise PermissionError("started package preparation cannot change its owner")
        self._owner, self._plan = owner, owner.plan
        # Recreate the read/transfer service with the new adapter's bounded reader.
        # No source or preparation receipt exists yet, so nothing is replayed.
        self.service = None

    def _service(self):
        if self.service is None:
            if self.runtime.capability_packages is None:
                raise ValueError("workspace has no declared capability packages")
            options = self.runtime._content_refresh_options()
            options["authorize_transfer"] = self.authorize_transfer
            self.service = CapabilityRefresh(
                **options,
                packages=self.runtime.capability_packages,
                data_root=self.runtime.data_root / "capability-refresh",
                authorize_workspace=self.authorize_workspace,
            )
        return self.service

    async def describe(self):
        if self.timeout is not None and (
            type(self.timeout) not in (int, float)
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("package preparation timeout exceeds its configured limit")
        service = self._service()
        batch = service._batch(self.batch_id)
        if (
            not self.selected
            or len(self.selected) > 64
            or len(set(self.selected)) != len(self.selected)
        ):
            raise ValueError("package preparation requires a bounded, unique package selection")
        if len(self.runtime.files.content.package_preparations) >= MAX_PACKAGE_PREPARATIONS:
            raise ValueError("package preparation receipt capacity reached")
        candidates = {}
        for package_id in self.selected:
            package = service._package(package_id)
            receipt = batch["packages"].get(package_id, {})
            if (
                receipt.get("status") != "requires_setup"
                or receipt.get("reason") != "preparation_requires_NEXT03"
                or not package.declaration.setup
                or package.record.get("pending_preparation")
            ):
                raise ValueError("select an existing local package candidate with declared setup")
            for step in package.declaration.setup:
                maximum = (
                    self._owner.limits.max_command_timeout_seconds
                    if step.kind == "command"
                    else self._owner.limits.setup_timeout_seconds
                )
                if self.timeout is not None and self.timeout > min(maximum, step.timeout_seconds):
                    raise ValueError("package preparation timeout exceeds its configured limit")
            candidates[package_id] = {
                "source_revision": receipt["source_revision"],
                "candidate_revision": receipt["candidate_revision"],
                "paths": [
                    {"path": item["relative"], "decision": item["decision"]}
                    for item in batch["items"]
                    if item["package_id"] == package_id
                    and not _same(item["host"], item["baseline"])
                ],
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
                    for step in package.declaration.setup
                ],
            }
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
        path = workspace_relative_path(arguments.get("path") or arguments.get("_sandbox_path"))
        if not any(
            path.is_relative_to(self.runtime.capability_packages.packages[package_id].root)
            for package_id in self.selected
        ):
            raise PermissionError("package preparation write is outside its selection")
        with self.runtime.approved_operation_scope(tool, arguments):
            await super().authorize_workspace(tool, arguments)

    async def authorize_transfer(self, details):
        self._check(self.runtime._recheck_operation, Phase.SEALING, "quiescing")
        batch = self.service._batch(self.batch_id)
        for item in batch["items"]:
            package_id = item["package_id"]
            if package_id not in self.selected:
                continue
            pending = self.runtime.capability_packages.packages[package_id].record.get(
                "pending_preparation"
            )
            expected = {
                "source": {"path": item["source"], **item["host"]},
                "destination": {"backend": self._plan.backend, "path": item["path"]},
                "identity": asdict(self._owner.identity),
            }
            if pending and pending["id"] == self.operation_id and details == expected:
                with self.runtime.approved_operation_scope("sandbox_input_refresh", details):
                    return await self.runtime._authorize_input_transfer(details)
        raise PermissionError("package transfer is outside its approved frozen candidate")

    def _check(self, recheck, phase, stage):
        recheck()
        owner = self.runtime.control
        if (
            owner is not self._owner
            or self.runtime.workspace is not self._workspace
            or owner.plan is not self._plan
            or not owner._maintenance_active
            or owner.phase != phase
            or owner.maintenance.operation_id != self.operation_id
            or owner.maintenance.stage != stage
            or phase == Phase.SEALING
            and owner.maintenance.cleanup_outcome != "confirmed"
        ):
            raise PermissionError("package preparation requires its confirmed maintenance window")

    async def _save(self):
        try:
            await self.runtime._save_content_record()
        except BaseException:
            self._owner.revoke_access("package_preparation_persistence_failed")
            raise

    async def prepare_inputs(self, recheck):
        self._check(recheck, Phase.SEALING, "quiescing")
        if self.record is not None:
            raise ValueError("package preparation cannot be replayed")
        if self._described is not None:
            approved = deepcopy(self._described)
            if (await self.describe())["candidates"] != approved:
                raise ValueError("package candidates changed after preparation approval")
        service = self._service()
        plan = await service.plan_preparation(self.batch_id, self.selected, recheck=recheck)
        self._environment = await current_preparation_environment(self.runtime)
        recheck()
        packages = self.runtime.capability_packages
        record = {
            "id": self.operation_id,
            "batch_id": self.batch_id,
            "identity": asdict(self._owner.identity),
            "policy_digest": self._plan.policy_digest,
            "status": "preparing",
            "packages": {},
            "steps": [],
            "skill_index": {"status": "not_started"},
            "environment": deepcopy(self._environment),
        }
        if service._batch(self.batch_id).get("operation") in {
            "reprepare_current_workspace",
            "update_existing_sources",
        }:
            record["operation"] = service._batch(self.batch_id)["operation"]
        for package_id in self.selected:
            planned = plan["packages"][package_id]
            package = packages.packages[package_id]
            all_files, all_directories, bodies = await packages.preparation_tree(
                package, recheck, capture_bytes=True, include_ignored=True
            )
            files, directories = (
                {
                    path: value
                    for path, value in manifest.items()
                    if "__pycache__" not in PurePosixPath(path).parts
                }
                for manifest in (all_files, all_directories)
            )
            # Compare the content/modes supplied by the candidate planner without
            # coupling to extra metadata in either manifest representation.
            if {path: _metadata(value) for path, value in planned["workspace"].items()} != {
                **files,
                **directories,
            }:
                raise ValueError("package W changed before its preparation preimage")
            for name, actual in (("prepared_files", files), ("prepared_directories", directories)):
                for relative, expected in package.record.get(name, {}).items():
                    if actual.get(relative) != expected:
                        raise ValueError(
                            f"dirty prepared output conflicts with rebuild: {relative}"
                        )
            relative_index = f"{self.operation_id}/{hashlib.sha256(package_id.encode()).hexdigest()[:24]}/index.json"
            index = self.preimage_root / relative_index
            blobs = {}
            for number, (relative, data) in enumerate(bodies.items()):
                blobs[relative] = str(number)
                await run_sync_owned(_stage_candidate, index.parent / str(number), data)
                recheck()
            await run_sync_owned(
                write_json,
                index,
                {
                    "version": 1,
                    "preparation_id": self.operation_id,
                    "batch_id": self.batch_id,
                    "package_id": package_id,
                    "record": deepcopy(package.record),
                    "workspace": {
                        **{
                            path: {
                                "sha256": value["sha256"],
                                "size": value["size"],
                                "mode": value["materialized_mode"],
                            }
                            for path, value in all_files.items()
                        },
                        **{
                            path: directory(value["materialized_mode"])
                            for path, value in all_directories.items()
                        },
                    },
                    "blobs": blobs,
                },
            )
            recheck()
            record["packages"][package_id] = {"preimage": relative_index}
        self.record = record
        self.runtime.files.content.package_preparations.append(record)
        for package_id in self.selected:
            saved = packages.packages[package_id].record
            saved["pending_preparation"] = {
                "id": self.operation_id,
                "batch_id": self.batch_id,
                "status": "applying",
                "preimage": record["packages"][package_id]["preimage"],
            }
            saved.pop("preparation_revision", None)
            saved.pop("preparation_context", None)
        await self._save()
        recheck()
        self.batch = await service.apply_preparation(
            plan, preparation_id=self.operation_id, recheck=recheck
        )
        for package_id in self.selected:
            package = packages.packages[package_id]
            files, directories, _ = await packages.preparation_tree(package, recheck)
            original = plan["packages"][package_id]["record"]
            inputs = {
                path: value
                for path, value in files.items()
                if path not in original.get("prepared_files", {})
            }
            input_dirs = {
                path: value
                for path, value in directories.items()
                if path not in original.get("prepared_directories", {})
            }
            pending = package.record["pending_preparation"]
            pending.update(
                status="setup",
                input_files=inputs,
                input_directories=input_dirs,
                input_revision=input_revision(inputs, input_dirs),
            )
            self._leases.append(packages.acquire_preparation_lease(package_id, self.operation_id))
        await self._save()
        recheck()

    async def setup(self, recheck):
        self._check(recheck, Phase.SETUP, "setup")
        if self.record is None or self.record["status"] != "preparing":
            raise ValueError("package preparation setup cannot be replayed")
        self.record["status"] = "setup"
        await self._save()
        packages = self.runtime.capability_packages
        with packages.preparation_scope(self.operation_id):
            for package_id in self.selected:
                for number, declared in enumerate(packages.packages[package_id].declaration.setup):
                    recheck()
                    step = (
                        replace(
                            declared, timeout_seconds=min(declared.timeout_seconds, self.timeout)
                        )
                        if self.timeout is not None
                        else declared
                    )
                    receipt = {
                        "package_id": package_id,
                        "index": number,
                        "status": "unknown",
                        "exit_code": None,
                    }
                    self.record["steps"].append(receipt)
                    await self._save()
                    with ExitStack() as approvals:
                        if step.kind == "command":
                            root = await self.runtime.package_path(package_id)
                            workspace_root = str(packages.session.state.manifest.root)
                            command = shlex.join(
                                resolve_bound_argument(value, str(root), workspace_root)
                                for value in step.argv
                            )
                            approvals.enter_context(
                                self.runtime.approved_operation_scope(
                                    "run_shell", {"command": command}
                                )
                            )
                            code = await run_setup_command(
                                self.runtime, step, package_id=package_id
                            )
                        else:
                            destination = fetch_destination(
                                self.runtime, step, package_id=package_id
                            )
                            for tool in ("read_file", "write_file"):
                                approvals.enter_context(
                                    self.runtime.approved_operation_scope(
                                        tool, {"path": destination}
                                    )
                                )
                            code = await run_setup_fetch(self.runtime, step, package_id=package_id)
                    if type(code) is not int:
                        raise TypeError("package setup must return an observed integer exit code")
                    receipt.update(status="success" if code == 0 else "failed", exit_code=code)
                    await self._save()
                    recheck()
                    if code:
                        return code
        return 0

    async def seal(self, recheck):
        self._check(recheck, Phase.SEALING, "sealing")
        if (
            self.record is None
            or self.record["status"] != "setup"
            or self._owner.maintenance.setup_outcome != "success"
            or self._owner.maintenance.exit_code != 0
        ):
            raise ValueError("package preparation setup is not confirmed successful")
        packages = self.runtime.capability_packages
        for package_id in self.selected:
            await packages.finish_preparation(
                package_id, self.operation_id, recheck, expected_environment=self._environment
            )
            saved = packages.packages[package_id].record
            self.record["packages"][package_id].update(
                {
                    "source_revision": saved["revision"],
                    "input_revision": saved["preparation_context"]["input_revision"],
                    "preparation_revision": saved["preparation_revision"],
                    "workspace_revision": saved["workspace_revision"],
                }
            )
        self.record["status"] = "prepared"
        await self._save()
        recheck()
        pending = {
            package_id: packages.packages[package_id].record.pop("pending_preparation")
            for package_id in self.selected
        }
        self.record["status"] = "complete"
        try:
            self.batch = await self.service.complete_preparation(
                self.batch_id, self.selected, preparation_id=self.operation_id, recheck=recheck
            )
        except BaseException:
            for package_id, value in pending.items():
                packages.packages[package_id].record["pending_preparation"] = value
            self.record["status"] = "unknown"
            self._owner.revoke_access("package_preparation_commit_unconfirmed")
            raise
        self.completed = True

    async def refresh_skills(self, recheck):
        if not self.completed:
            raise ValueError("package files must be prepared before skill indexing")
        self.record["skill_index"] = {"status": "unknown"}
        await self._save()
        # Limit indexing to this preparation's selection, even for a mixed batch.
        batch = {
            **self.batch,
            "packages": {key: self.batch["packages"][key] for key in self.selected},
        }
        await super().refresh_skills(batch, recheck)
        self.record["skill_index"] = {
            "status": "complete",
            "packages": batch.get("skill_index", {}),
        }
        await self._save()
        recheck()

    async def aclose(self):
        for lease in self._leases:
            self.runtime.capability_packages.release_preparation_lease(lease)
        self._leases.clear()
