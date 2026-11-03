"""Operator-approved maintenance in an existing workspace and execution plan."""

from __future__ import annotations

import asyncio
import math
import shlex
import uuid
from contextlib import nullcontext
from dataclasses import asdict, replace

from koder_agent.core.security import SecurityGuard
from koder_agent.harness.permissions.results import PermissionEvaluationResult
from koder_agent.tools.permission_context import (
    _ALLOW_ALWAYS_RESULTS,
    _ALLOW_ONCE_RESULTS,
    _ALLOW_SESSION_RESULTS,
    _ask_once_only,
    get_tool_permission_context,
)
from koder_agent.utils.async_tasks import await_owned_task

from .auth_runtime import AuthTransitionBatch
from .backend_control import SetupReplacementControl
from .config import BootstrapStep
from .control import Phase
from .path_arguments import resolve_bound_argument
from .sessions import SandboxSessionError
from .setup_commands import run_setup_command


async def maintain_workspace(
    runtime,
    argv=None,
    *,
    timeout=None,
    bootstrap_step=None,
    package_preparation=None,
    configuration_update=None,
):
    if runtime.control is None or runtime.workspace is None or runtime.backend_control is None:
        raise SandboxSessionError("Maintenance requires a prepared version 1 workspace")
    if configuration_update is None:
        await runtime.check_policy()
    else:
        await configuration_update.check_policy()
        configuration_update.recheck()
    control = runtime.control
    admission = (
        control.capture() if configuration_update is None else configuration_update.admission
    )
    plan = control.plan
    requested_plan = plan if configuration_update is None else configuration_update.plan

    def recheck_admission():
        if configuration_update is None:
            control.recheck(admission)
        else:
            configuration_update.recheck()

    if package_preparation is not None:
        if argv or bootstrap_step is not None or timeout is not None:
            raise ValueError(
                "Package preparation cannot be combined with another maintenance request"
            )
        step = None
    elif bootstrap_step is not None:
        if (
            argv
            or type(bootstrap_step) is not int
            or not 1 <= bootstrap_step <= len(requested_plan.config.bootstrap)
        ):
            raise ValueError("Select one configured bootstrap step by its one-based number")
        step = requested_plan.config.bootstrap[bootstrap_step - 1]
    else:
        if not argv and configuration_update is None:
            raise ValueError("Maintenance requires an explicit command or configured step")
        step = None
    affected = runtime._active_authority_tree()
    replaces_compute = isinstance(runtime.backend_control, SetupReplacementControl)
    rebuilds_compute = configuration_update is not None and configuration_update.rebuilds_compute
    if configuration_update is not None:
        auth = configuration_update
        deferred_mcp = tuple(config.name for config in auth.consumers[runtime].vault_configs)
    elif replaces_compute:
        from .replacement_auth import ReplacementAuthRetirement

        auth = await ReplacementAuthRetirement.resolve(runtime)
        deferred_mcp = tuple(config.name for config in auth.consumers.vault_configs)
        recheck_admission()
    else:
        auth = AuthTransitionBatch(affected, "maintenance")
        deferred_mcp = ()
    revisions = {item: item.control.credential_revisions for item in affected}

    async def check_credentials():
        from koder_agent.auth.vault import SecretRef

        for item, captured in revisions.items():
            if captured:
                await item.control_runtime.vault.check_revisions(
                    tuple((SecretRef.from_uri(uri), revision) for uri, revision in captured)
                )

    def preflight():
        if (
            runtime.control is not control
            or control.plan is not plan
            or runtime._active_authority_tree() != affected
        ):
            raise SandboxSessionError("Maintenance workspace ownership changed")
        for item in affected:
            if (replaces_compute or rebuilds_compute) and any(
                record["identity"] == asdict(control.identity)
                and (
                    record["status"] != "complete"
                    or record["save_status"] in {"queued", "intent", "unknown", "corrupt"}
                )
                for record in runtime.files.content.outputs
            ):
                raise SandboxSessionError(
                    "Save or reconcile pending output artifacts before compute replacement"
                )
            if configuration_update is not None:
                configuration_update.check_runtime(item)
            else:
                item.control.require_content_update()
            if (
                item.pending_run is not None
                or item.memory is not None
                and item.memory.pending_run is not None
            ):
                raise SandboxSessionError("Finish paused work before maintenance")
            retained = set(item._command_activities.values())
            if any(key not in retained for key in item.control._activities):
                raise SandboxSessionError(
                    "Finish active calls and command starts before maintenance"
                )
            if item._has_unresolved_content():
                raise SandboxSessionError("Reconcile unconfirmed input writes before maintenance")
        auth.check()

    preflight()
    if package_preparation is not None:
        details = {"package_preparation": await package_preparation.describe()}
        recheck_admission()
        operation, arguments = None, None
    elif configuration_update is not None and not argv and step is None:
        if timeout is not None:
            raise ValueError("A reload timeout requires an explicit command or step")
        details = {"command": None}
        operation, arguments = None, None
    else:
        timeout_limit = (
            control.limits.setup_timeout_seconds
            if step is not None and step.kind == "fetch_artifact"
            else control.limits.max_command_timeout_seconds
        )
        timeout = (
            (
                min(step.timeout_seconds, timeout_limit)
                if step is not None
                else control.limits.command_timeout_seconds
            )
            if timeout is None
            else timeout
        )
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or not 0 < timeout <= timeout_limit
            or step is not None
            and timeout > step.timeout_seconds
        ):
            raise ValueError("Maintenance timeout exceeds its configured limit")
        if step is None:
            step = BootstrapStep(
                "command",
                "proxy" if requested_plan.network_path == "ForcedProxy" else "none",
                argv=tuple(argv),
            )
        step = replace(step, timeout_seconds=timeout)
        if step.kind == "command":
            session = await runtime.workspace.start()
            recheck_admission()
            root = str(session.state.manifest.root)
            argv = tuple(resolve_bound_argument(value, root, root) for value in step.argv)
            command = shlex.join(argv)
            reason = SecurityGuard.validate_command(command) or runtime._command_policy_violation(
                command, runtime.cwd or "."
            )
            if reason:
                raise PermissionError(reason)
            operation, arguments = "run_shell", {"command": command}
            details = {"command": command, "command_timeout_seconds": timeout}
        else:
            operation, arguments = "write_file", {"path": step.destination}
            details = {
                "fetch_timeout_seconds": timeout,
                "fetch": {
                    "rule_id": step.rule_id,
                    "path": step.path,
                    "query": dict(step.query),
                    "destination": step.destination,
                    "sha256": step.sha256,
                    "max_bytes": step.max_bytes,
                },
            }
    context = get_tool_permission_context()
    if context is None or context.approver is None:
        raise PermissionError("Maintenance requires explicit operator approval")
    tool = "sandbox_setup"
    approved_plan = plan if configuration_update is None else configuration_update.plan
    payload = {
        **details,
        "bootstrap_step": bootstrap_step,
        "plan_digest": approved_plan.policy_digest,
        "cwd": runtime.cwd or ".",
        "setup_timeout_seconds": control.limits.setup_timeout_seconds,
        "identity": asdict(control.identity),
        "absolute_expires_at": control.absolute_expires_at,
        "setup_network": asdict(approved_plan.config.network.setup),
        "network_bounds": [
            asdict(bound.config.network.setup) for bound in approved_plan.authority_bounds
        ],
        "credential_refs": [
            binding.secret_ref
            for binding in approved_plan.config.credentials
            if "setup" in binding.phases
        ],
    }
    if configuration_update is not None:
        payload["configuration_reload"] = await configuration_update.describe()
        recheck_admission()
    if replaces_compute or rebuilds_compute:
        payload["credential_transition"] = (
            "Retire old generation OAuth grants; Vault consumers require a fresh explicit bind."
        )
        payload["vault_mcp_pending"] = deferred_mcp
    if tool in context.denied_tools:
        raise PermissionError(context.denied_tools[tool])
    if context.permission_service is not None:
        decision = await context.permission_service.evaluate_tool_call_async(tool, payload)
        if not decision.allowed and not decision.requires_approval:
            raise PermissionError(decision.reason)
    decision = PermissionEvaluationResult.approval_required(
        tool_name=tool,
        reason=(
            "Stop existing workspace processes, apply the approved settings and source bindings, "
            "run the listed preparation commands against current workspace bytes, and reseal RUN. "
            "Existing Vault OAuth grants will require explicit rebinding; the workspace lifetime is unchanged."
            if configuration_update is not None
            else "Stop existing workspace processes, "
            + (
                "fetch declared Git revisions for review"
                if package_preparation is not None
                and details["package_preparation"].get("operation") == "fetch_git_candidates"
                else "prepare these selected packages"
                if package_preparation is not None
                else "run this command"
                if step.kind == "command"
                else "fetch this configured input"
            )
            + " under the existing SETUP rules, then reseal RUN. No new network scope or workspace lifetime is granted."
        ),
    )
    verdict = await _ask_once_only(context.approver, tool, payload, decision)
    if verdict not in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS):
        raise PermissionError("Maintenance was not approved")
    recheck_admission()

    if configuration_update is not None:
        await configuration_update.authorize_credentials()
        recheck_admission()
        package_preparation = configuration_update.preparation

    with (
        runtime.approved_operation_scope(operation, arguments)
        if operation is not None
        else nullcontext()
    ):
        operation_id = (
            package_preparation.operation_id
            if package_preparation is not None
            else uuid.uuid4().hex
        )
        try:
            # The same exact operation is approved, but ordinary deny/plan/skill rules
            # are still checked before the maintenance transition and at execution.
            if operation is not None and configuration_update is None:
                await runtime._authorize(operation, arguments)
            await (
                runtime.check_policy()
                if configuration_update is None
                else configuration_update.check_policy()
            )
            recheck_admission()
            preflight()

            async def quiesce():
                for item in affected:
                    retained = dict(item._command_activities)
                    processes = dict(item._processes)
                    await item.backend_control.seal(item.workspace)
                    for owner in tuple(item._mcp_owners):
                        await owner.suspend_for_workspace(item)
                    # seal confirmed the whole old process domain stopped. Retire
                    # only the already-returned command handles from that domain.
                    for process_id, command in processes.items():
                        if item._processes.get(process_id) == command:
                            item._processes.pop(process_id)
                    for process_id, activity in retained.items():
                        if item._command_activities.get(process_id) == activity:
                            item._command_activities.pop(process_id)
                            await item.control.end_activity(activity)
                    await await_owned_task(
                        asyncio.gather(*tuple(item._command_watchers), return_exceptions=True)
                    )
                if control.phase == Phase.SEALING and control.maintenance.stage == "quiescing":
                    await auth.wait()
                else:
                    await auth.abort_unfinished()

            async def package_call(callback, recheck):
                token = runtime._operation_check.set(recheck)
                try:
                    recheck()
                    result = await callback(recheck)
                    recheck()
                    return result
                finally:
                    runtime._operation_check.reset(token)

            async def prepare_inputs(recheck):
                await check_credentials()
                recheck()
                await package_call(package_preparation.prepare_inputs, recheck)
                if configuration_update is not None:
                    await configuration_update.apply_declarations(recheck)

            async def apply_plan(plan, recheck):
                await configuration_update.apply(plan, recheck)
                revisions[runtime] = configuration_update.credential_revisions

            async def fetch_inputs(recheck):
                await check_credentials()
                recheck()
                runtime.phase_access = None
                await runtime._prepare_phase_access()
                revisions[runtime] += control.credential_revisions
                await check_credentials()
                recheck()
                await package_call(configuration_update.source_update.fetch, recheck)

            async def complete_setup(recheck):
                if package_preparation is not None:
                    await package_call(package_preparation.seal, recheck)
                    if not package_preparation.completed:
                        raise SandboxSessionError("Package preparation remains unconfirmed")
                declarations = (
                    configuration_update.capability_update
                    if configuration_update is not None
                    else None
                )
                if declarations is not None:
                    await package_call(declarations.prepare_catalog, recheck)
                if package_preparation is not None:
                    await package_call(package_preparation.refresh_skills, recheck)
                if declarations is not None:
                    await package_call(declarations.finish, recheck)
                if runtime._has_unresolved_content():
                    raise SandboxSessionError("Package preparation remains unconfirmed")
                await runtime._save_content_record()
                recheck()

            async def setup(recheck):
                await check_credentials()
                recheck()
                runtime.phase_access = None
                await runtime._prepare_phase_access()
                revisions[runtime] += control.credential_revisions
                await check_credentials()
                recheck()
                await runtime.check_policy()
                recheck()
                if step is not None:
                    scoped_arguments = arguments
                    if rebuilds_compute and step.kind == "command":
                        session = await runtime.workspace.start()
                        recheck()
                        root = str(session.state.manifest.root)
                        scoped_arguments = {
                            "command": shlex.join(
                                resolve_bound_argument(value, root, root) for value in step.argv
                            )
                        }
                    # The approved command/fetch has not started. Its consent now
                    # binds the fresh generation, resolving the same workspace tokens.
                    with (
                        runtime.approved_operation_scope(operation, scoped_arguments)
                        if rebuilds_compute
                        else nullcontext()
                    ):
                        if step.kind == "command":
                            code = await run_setup_command(runtime, step)
                        else:
                            from .setup_fetch import run_setup_fetch

                            code = await run_setup_fetch(runtime, step)
                    if type(code) is not int:
                        raise TypeError(
                            "maintenance setup must return an observed integer exit code"
                        )
                    if code:
                        return code
                if package_preparation is not None:
                    return await package_call(package_preparation.setup, recheck)
                return 0

            async def restart():
                await check_credentials()
                runtime.phase_access = None
                await runtime._prepare_phase_access()
                if configuration_update is None:
                    await auth.finish(runtime)
                for owner in tuple(runtime._mcp_owners):
                    await owner.reinitialize(runtime)
                if configuration_update is not None:
                    await auth.finish(runtime)
                for item in affected[1:]:

                    async def restart_auth(item=item):
                        await auth.finish(item)

                    if configuration_update is None:
                        await item.refresh_parent_authority(restart_auth=restart_auth)
                    else:
                        await configuration_update.restart_descendant(item, restart_auth)

            async def replace_compute(adopt):
                nonlocal control

                def publish(replacement):
                    nonlocal control
                    adopt(replacement)
                    control = replacement

                await runtime._replace_setup_compute(adopt_maintenance=publish)

            async def rebuild_compute(adopt):
                nonlocal control

                def publish(replacement):
                    nonlocal control
                    adopt(replacement)
                    control = replacement
                    replacement.credential_revisions = configuration_update.credential_revisions
                    if package_preparation is not None:
                        package_preparation.rebase_unstarted(replacement)

                await runtime._replace_setup_compute(adopt_maintenance=publish)

            result = await control.maintain(
                operation_id=operation_id,
                preflight=preflight,
                capture_consumers=auth.capture if auth.attributes else None,
                quiesce=quiesce,
                setup=setup,
                cleanup_processes=lambda: runtime.backend_control.seal(runtime.workspace),
                apply_run_policy=runtime._seal_run_policy,
                start_consumers=restart,
                prepare_inputs=prepare_inputs if package_preparation is not None else None,
                complete_setup=complete_setup
                if package_preparation is not None
                or configuration_update is not None
                and configuration_update.capability_update is not None
                else None,
                replacement_plan=configuration_update.plan
                if configuration_update is not None
                else None,
                apply_plan=apply_plan if configuration_update is not None else None,
                fetch_inputs=fetch_inputs
                if configuration_update is not None
                and configuration_update.source_update is not None
                else None,
                replace_compute=replace_compute if replaces_compute else None,
                rebuild_compute=rebuild_compute if rebuilds_compute else None,
                deferred_mcp=deferred_mcp,
            )
            if replaces_compute or rebuilds_compute:
                runtime.snapshots[runtime._last_snapshot["id"]]["control_sealed"] = True
            return result
        finally:
            try:
                await auth.abort_unfinished()
            finally:
                try:
                    if package_preparation is not None:
                        await await_owned_task(asyncio.create_task(package_preparation.aclose()))
                finally:
                    if (
                        control.maintenance is not None
                        and control.maintenance.operation_id == operation_id
                    ):
                        try:
                            await await_owned_task(
                                asyncio.create_task(
                                    runtime._save_record(runtime.status)
                                    if runtime.workspace.state_available
                                    else control._save()
                                )
                            )
                        except BaseException:
                            control.revoke_access("maintenance_record_unconfirmed")
                            raise
