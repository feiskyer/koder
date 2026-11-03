"""Explicit network reload and preparation of the existing workspace bytes."""

from __future__ import annotations

import asyncio
import uuid
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import PurePosixPath

from koder_agent.harness.sandbox_settings import resolve_sandbox_policy
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .auth_runtime import RetiringAuthConsumers
from .authority import constrain_plan
from .backend_control import BackendControlError, prepare_backend_plan
from .capability_refresh import (
    MAX_PACKAGE_REFRESH_BATCHES,
    CapabilityRefresh,
    _manifest,
    validate_package_refreshes,
)
from .control import ControlDeniedError, Phase
from .coverage import require_covered_hooks, require_covered_tools
from .directory_refresh import missing
from .enforcement import sandbox_policy_digest
from .input_refresh import _same
from .package_preparation import MAX_PACKAGE_PREPARATIONS, PackagePreparationOperation
from .sessions import SandboxSessionError
from .setup_fetch import fetch_destination


class _WorkspacePreparationRefresh(CapabilityRefresh):
    """Use the saved source baseline, never reread a host or Git candidate."""

    def _batch(self, identifier):
        validate_package_refreshes(self.records)
        batch = next((item for item in self.records if item["id"] == identifier), None)
        if (
            batch is None
            or batch.get("operation") != "reprepare_current_workspace"
            or batch["identity"] != asdict(self.owner.identity)
            or batch["policy_digest"] != self.owner.plan.policy_digest
        ):
            raise PermissionError("workspace preparation belongs to another operation")
        for package_id, saved in batch["packages"].items():
            package = self._package(package_id)
            if (
                saved["binding_digest"] != package.binding_digest
                or not self._binding_matches(package)
                or saved["source_revision"] != package.record["revision"]
            ):
                raise PermissionError("workspace preparation source declaration changed")
        return batch

    def _preparation_selection(self, batch, package_ids):
        if tuple(batch["packages"]) != tuple(package_ids):
            raise PermissionError("workspace preparation must include its approved package group")
        return [self._package(package_id) for package_id in package_ids]

    async def _preparation_items(self, batch, package, workspace, check):
        check()
        baseline = _manifest(package.record)
        materialized = _manifest(package.record, materialized=True)
        items = []
        for relative in sorted(set(baseline) | set(workspace)):
            before = baseline.get(relative, missing())
            current = workspace.get(relative, missing())
            unchanged = _same(current, materialized.get(relative, missing()))
            items.append(
                {
                    "package_id": package.declaration.id,
                    "relative": relative,
                    "path": (PurePosixPath(package.root) / relative).as_posix(),
                    "source": f"stored-source:{package.declaration.id}/{relative}",
                    "baseline": before,
                    "host": before,
                    "workspace": current,
                    "candidate": None,
                    "authorization": None,
                    "charged": False,
                    "decision": "unchanged" if unchanged else "keep",
                    "status": "unchanged" if unchanged else "kept",
                }
            )
        return items


class WorkspaceRepreparation(PackagePreparationOperation):
    """Reuse durable preimages, original recipes, leases and output validation."""

    def __init__(self, runtime, package_ids):
        super().__init__(runtime, uuid.uuid4().hex, package_ids)
        self.declarations = {}
        self.proposed = {}

    def _service(self):
        if self.service is None:
            options = self.runtime._content_refresh_options()
            options["authorize_transfer"] = self.authorize_transfer
            self.service = _WorkspacePreparationRefresh(
                **options,
                packages=self.runtime.capability_packages,
                data_root=self.runtime.data_root / "capability-refresh",
                authorize_workspace=self.authorize_workspace,
            )
        return self.service

    async def describe(self):
        if (
            not self.selected
            or len(self.selected) > 64
            or len(self.runtime.files.content.package_preparations) >= MAX_PACKAGE_PREPARATIONS
            or len(self.runtime.files.content.package_refreshes) >= MAX_PACKAGE_REFRESH_BATCHES
            and not any(
                item["id"] == self.batch_id for item in self.runtime.files.content.package_refreshes
            )
        ):
            raise ValueError("workspace preparation exceeds its receipt or package capacity")
        candidates = {}
        for package_id in self.selected:
            package = (
                self.proposed.get(package_id)
                or self.runtime.capability_packages.packages[package_id]
            )
            if (
                not package.published and not package.record.get("pending_declaration")
            ) or package.record.get("pending_preparation"):
                raise ValueError("workspace package preparation is incomplete")
            candidates[package_id] = {
                "source_revision": package.record["revision"],
                "binding_digest": package.binding_digest,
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
                    for step in self.declarations.get(package_id, package.declaration).setup
                ],
            }
        self._described = deepcopy(candidates)
        return {
            "operation": "reprepare_current_workspace",
            "preparation_id": self.operation_id,
            "batch_id": self.batch_id,
            "package_ids": list(self.selected),
            "candidates": candidates,
            "source_refresh": False,
        }

    async def prepare_inputs(self, recheck):
        self._check(recheck, Phase.SEALING, "quiescing")
        if self.record is not None or any(
            item["id"] == self.batch_id for item in self.runtime.files.content.package_refreshes
        ):
            raise ValueError("workspace preparation cannot be replayed")
        batch = {
            "id": self.batch_id,
            "identity": asdict(self._owner.identity),
            "epoch": self._owner.epoch,
            "policy_digest": self._plan.policy_digest,
            "operation": "reprepare_current_workspace",
            "packages": {
                package_id: {
                    **{key: details[key] for key in ("binding_digest", "source_revision")},
                    "status": "requires_setup",
                }
                for package_id, details in self._described.items()
            },
            "items": [],
        }
        self.runtime.files.content.package_refreshes.append(batch)
        await self._save()
        recheck()
        await super().prepare_inputs(recheck)


class ConfigurationUpdate:
    @property
    def rebuilds_compute(self):
        return (
            self.plan.network_path != self.previous_plan.network_path
            or self.plan.config.network.proxy_route != self.previous_plan.config.network.proxy_route
        )

    def __init__(self, runtime, policy, plan):
        self.runtime, self.policy, self.plan = runtime, policy, plan
        self.settings_digest = sandbox_policy_digest(policy)
        self.credential_revisions = ()
        self.declarations = {
            declaration.id: declaration for declaration in plan.config.capabilities
        }
        self.control, self.previous_plan = runtime.control, runtime.control.plan
        self.previous_policy = runtime.policy
        self.workspace = runtime.workspace
        self.admission = self.control.capture_configuration()
        self.preparation = None
        self.source_update = None
        self.capability_update = None
        packages = runtime.capability_packages
        if packages is not None:
            selected = tuple(
                key
                for key, package in packages.packages.items()
                if package.published
                and (
                    package.declaration.setup
                    or self.declarations.get(key, package.declaration).setup
                    or package.record.get("preparation_context")
                )
            )
            if selected:
                self.preparation = WorkspaceRepreparation(runtime, selected)
        self.affected = tuple(runtime._active_authority_tree())
        self.descendants = {
            item: (
                item.control,
                item.control.identity,
                item.control.epoch,
                item.control.plan,
                item.workspace,
                item.control.phase,
                frozenset(item.control.lock_reasons),
            )
            for item in self.affected[1:]
        }
        self.consumers = {item: RetiringAuthConsumers(item) for item in self.affected}
        self.changed_descendants = set()
        self.captured = False
        self.attributes = ("configuration",)

    @classmethod
    async def resolve(cls, runtime):
        if runtime.control is None or runtime.workspace is None or runtime.backend_control is None:
            raise SandboxSessionError(
                "Configuration reload requires a prepared version 1 workspace"
            )
        runtime.control.capture_configuration()
        policy = await run_sync_owned(
            resolve_sandbox_policy,
            runtime.origin,
            settings_origin=runtime.settings_origin,
            overrides=runtime.settings_overrides,
        )
        old = runtime.policy
        if not policy.enabled or policy.enhancement is None or old.enhancement is None:
            raise ValueError("Configuration reload requires the existing enabled version 1 policy")
        network_keys = {
            "network",
            "networkAccess",
            "allowedDomains",
            "deniedDomains",
            "manifest",
            "credentials",
            "bootstrap",
            "capabilities",
        }
        previous_declarations = {item.id: item for item in old.enhancement.capabilities}
        requested_declarations = {item.id: item for item in policy.enhancement.capabilities}
        capability_changed = previous_declarations.keys() != requested_declarations.keys() or any(
            key not in previous_declarations
            or replace(item, setup=previous_declarations[key].setup) != previous_declarations[key]
            for key, item in requested_declarations.items()
        )
        if {key: value for key, value in old.raw.items() if key not in network_keys} != {
            key: value for key, value in policy.raw.items() if key not in network_keys
        } or replace(
            policy.enhancement,
            network=old.enhancement.network,
            credentials=old.enhancement.credentials,
            bootstrap=old.enhancement.bootstrap,
            capabilities=old.enhancement.capabilities,
        ) != old.enhancement:
            raise ValueError("Reload cannot change backend, limits or unrelated workspace settings")
        source_changes = None
        if old.raw.get("manifest") != policy.raw.get("manifest"):
            from .source_update import changed_sources

            if runtime.capability_packages is None:
                raise ValueError(
                    "source/declaration changes require existing materialized capabilities"
                )
            source_changes = changed_sources(runtime, policy)
        for phase in ("setup", "run"):
            if not set(getattr(old.enhancement.network, phase).denied_hosts) <= set(
                getattr(policy.enhancement.network, phase).denied_hosts
            ):
                raise ValueError("Network reload cannot remove existing denied hosts")
        if sandbox_policy_digest(policy) == runtime.digest:
            raise ValueError("Sandbox settings are already current")
        plan, adapter = prepare_backend_plan(policy, runtime.state)
        try:
            if plan.backend != runtime.control.plan.backend:
                raise BackendControlError("Configuration reload cannot change backend")
            adapter.check_required_capabilities(workspace_stdio=runtime._workspace_mcp_requested)
        finally:
            await adapter.aclose()
        plan = runtime._declared_execution_plan(policy=policy, prepared_plan=plan)
        plan = constrain_plan(
            replace(
                plan,
                authority_bounds=runtime.control.plan.authority_bounds,
            ),
            parent=runtime.control.parent,
        )
        require_covered_tools(plan, runtime.allowed, excluded_commands=policy.excluded_commands)
        await run_sync_owned(require_covered_hooks, plan, runtime.origin)
        if plan.config.network.tool_coverage == "complete" and runtime._uncovered_mcp:
            raise PermissionError(
                "Complete network coverage cannot include unadapted MCP processes/helpers"
            )
        update = cls(runtime, policy, plan)
        for child in update.affected[1:]:
            current = await run_sync_owned(
                resolve_sandbox_policy,
                child.origin,
                settings_origin=child.settings_origin,
                overrides=child.settings_overrides,
            )
            if sandbox_policy_digest(current) != child.digest:
                update.changed_descendants.add(child)
            update.recheck()
        if capability_changed:
            from .capability_update import CapabilityDeclarationUpdate

            if runtime.capability_packages is None:
                raise ValueError(
                    "Capability declaration reload requires its prepared package registry"
                )
            update.capability_update = CapabilityDeclarationUpdate(update)
            update.capability_update.configure_preparation(source_changes)
        elif source_changes is not None and source_changes[1]:
            from .source_update import SourceUpdatePreparation

            selected = tuple(
                dict.fromkeys(
                    [
                        *(update.preparation.selected if update.preparation is not None else ()),
                        *(
                            key
                            for change in source_changes[1].values()
                            for key in change["packages"]
                        ),
                    ]
                )
            )
            update.preparation = update.source_update = SourceUpdatePreparation(
                runtime, *source_changes, selected
            )
        if update.preparation is not None:
            update.preparation.declarations = update.declarations
        for item, consumers in update.consumers.items():
            for config in item._mcp_configurations:
                if not config.oauth or not config.url:
                    continue
                if item.mcp_oauth_consumer(config) is not None or await item.mcp_oauth_required(
                    config
                ):
                    consumers.vault_configs.append(config)
                elif config.name in consumers.legacy:
                    consumers.legacy_configs.append(config)
                update.recheck()
        return update

    def recheck(self):
        if (
            tuple(self.runtime._active_authority_tree()) != self.affected
            or self.runtime.control is not self.control
            or self.runtime.workspace is not self.workspace
            or self.control.plan is not self.previous_plan
            or self.runtime.policy is not self.previous_policy
            or self.control.capture_configuration() != self.admission
        ):
            raise ControlDeniedError("Workspace configuration changed while reload was pending")

    async def check_policy(self):
        current = await run_sync_owned(
            resolve_sandbox_policy,
            self.runtime.origin,
            settings_origin=self.runtime.settings_origin,
            overrides=self.runtime.settings_overrides,
        )
        if sandbox_policy_digest(current) != self.settings_digest:
            await self.control.lock_network("policy_changed")
            raise PermissionError("Sandbox settings changed after network reload approval")

    async def describe(self):
        result = {
            "previous_policy_digest": self.previous_plan.policy_digest,
            "requested_policy_digest": self.plan.policy_digest,
            "affected_workspaces": [asdict(item.control.identity) for item in self.affected],
            "descendants_requiring_reload": [
                item.node_id for item in self.affected if item in self.changed_descendants
            ],
            "previous_network": asdict(self.previous_plan.config.network),
            "requested_network": asdict(self.plan.config.network),
            "compute_replacement": self.rebuilds_compute,
            "network_bounds": [
                asdict(bound.config.network) for bound in self.plan.authority_bounds
            ],
            "previous_credentials": [
                asdict(binding) for binding in self.previous_plan.config.credentials
            ],
            "requested_credentials": [asdict(binding) for binding in self.plan.config.credentials],
            "requested_credential_declarations": [
                asdict(binding) for binding in self.policy.enhancement.credentials
            ],
            "previous_bootstrap": [asdict(step) for step in self.previous_plan.config.bootstrap],
            "requested_bootstrap": [asdict(step) for step in self.plan.config.bootstrap],
            "bootstrap_execution": "Only an explicitly selected --step runs; plain --reload executes no bootstrap steps",
            "package_recipe_changes": {
                package_id: {
                    "previous": [
                        asdict(step)
                        for step in self.runtime.capability_packages.packages[
                            package_id
                        ].declaration.setup
                    ],
                    "requested": [asdict(step) for step in declaration.setup],
                }
                for package_id, declaration in self.declarations.items()
                if self.runtime.capability_packages is not None
                and package_id in self.runtime.capability_packages.packages
                and self.runtime.capability_packages.packages[package_id].declaration != declaration
            },
            "oauth": "Vault grants require new binds; existing legacy clients restart with their cache",
            "retired_oauth_scopes": [
                scope
                for consumers in self.consumers.values()
                for helper in consumers.helpers
                for scope in helper.status()
            ],
            "requested_oauth_scopes": [],
            "vault_mcp_pending": [
                config.name for config in self.consumers[self.runtime].vault_configs
            ],
            "descendant_vault_mcp_pending": {
                item.node_id: [config.name for config in self.consumers[item].vault_configs]
                for item in self.affected[1:]
            },
            "legacy_mcp_restarts": [
                {"name": config.name, "url": config.url}
                for config in self.consumers[self.runtime].legacy_configs
            ],
        }
        if self.preparation is not None:
            result["package_preparation"] = await self.preparation.describe()
        if self.capability_update is not None:
            result["capability_declarations"] = self.capability_update.describe()
        return result

    async def authorize_credentials(self):
        from koder_agent.auth.vault import SecretRef, VaultLockedError

        from .credential_approval import authorize_credential_scope

        await authorize_credential_scope(
            self.runtime, plan=self.plan, recheck=self.recheck, check_policy=self.check_policy
        )
        self.recheck()
        if self.plan.config.credentials:
            vault = self.runtime.control_runtime.vault
            if not vault.is_unlocked:
                raise VaultLockedError(
                    "Unlock the selected Vault before reloading credential bindings"
                )
            revisions = []
            for binding in self.plan.config.credentials:
                record = await vault.get(SecretRef.from_uri(binding.secret_ref))
                self.recheck()
                revisions.append((record.ref.uri, record.revision))
            self.credential_revisions = tuple(dict.fromkeys(revisions))

    async def apply_declarations(self, recheck):
        if self.preparation is None:
            return
        from .capabilities import _digest

        preparation = self.preparation
        batch = preparation.service._batch(preparation.batch_id)
        for package_id in preparation.selected:
            package = self.runtime.capability_packages.packages[package_id]
            declaration = self.declarations.get(package_id, package.declaration)
            if package.declaration == declaration:
                continue
            package.declaration = declaration
            package.binding_digest = _digest(
                {
                    "declaration": asdict(declaration),
                    "source": package.source.model_dump(mode="python"),
                    "definition": str(package.definition) if package.definition else None,
                }
            )
            package.record["binding_digest"] = package.binding_digest
            batch["packages"][package_id]["binding_digest"] = package.binding_digest
            if self.source_update is not None:
                preparation.views[package_id, False]["record"]["binding_digest"] = (
                    package.binding_digest
                )
        await self.runtime._save_content_record()
        recheck()

    def check_runtime(self, runtime):
        self.recheck()
        if runtime is self.runtime:
            return
        control, identity, epoch, plan, workspace, phase, locks = self.descendants[runtime]
        if (
            runtime.control is not control
            or runtime.workspace is not workspace
            or control.identity != identity
            or control.epoch != epoch
            or control.plan is not plan
            or control.phase != phase
            or control.lock_reasons != locks
            or phase not in {Phase.RUN, Phase.LOCKED}
            or locks
            - (
                {"ancestor_revoked", "policy_changed"}
                if runtime in self.changed_descendants
                else {"ancestor_revoked"}
            )
            or control.deadline_reason() is not None
            or not control.audit.available
            or not control._receipts_valid()
            or control.maintenance is not None
            and control.maintenance.stage != "complete"
        ):
            raise SandboxSessionError("Descendant is not available for configuration reload")

    def check(self):
        self.recheck()
        for runtime, consumers in self.consumers.items():
            self.check_runtime(runtime)
            consumers.check()

    def capture(self):
        self.captured = True
        if self.capability_update is not None:
            self.capability_update.capture()
        for consumers in self.consumers.values():
            consumers.capture()

    async def wait(self):
        operations = [consumers.wait() for consumers in self.consumers.values()]
        if self.capability_update is not None:
            operations.append(self.capability_update.wait())
        results = await await_owned_task(asyncio.gather(*operations, return_exceptions=True))
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def finish(self, runtime):
        await self.consumers[runtime].finish(runtime)

    async def restart_descendant(self, runtime, restart_auth):
        if runtime in self.changed_descendants:
            runtime.control.revoke_access("policy_changed")
            if runtime.authority_parent.control.phase == Phase.RUN:
                runtime.control.lock_reasons.discard("ancestor_revoked")
            await runtime._save_record("active")
            return
        if runtime.authority_parent.control.lock_reasons:
            return
        await runtime.refresh_parent_authority(restart_auth=restart_auth)

    async def abort_unfinished(self):
        if self.captured:
            await self.wait()

    async def apply(self, plan, recheck):
        await self.check_policy()
        recheck()
        runtime = self.runtime
        if not self.rebuilds_compute:
            await runtime.backend_control.apply_limits(plan)
        recheck()
        runtime.policy, runtime.digest, runtime.execution_plan = (
            self.policy,
            self.settings_digest,
            plan,
        )
        runtime.state = replace(
            runtime.state,
            policy=self.policy,
            network_access=self.policy.network_access,
            allowed_domains=self.policy.allowed_domains,
            denied_domains=self.policy.denied_domains,
        )
        runtime.phase_access = None
        runtime._credential_scope_authorized = True
        self.control.credential_revisions = self.credential_revisions
        if self.capability_update is not None:
            await self.capability_update.apply_registry(recheck)
        if self.preparation is not None:
            self.preparation._plan = plan
