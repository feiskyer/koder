"""Koder run and tool bindings for an owned SDK sandbox workspace."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import math
import posixpath
import shlex
import time
import uuid
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
from functools import cache, partial
from pathlib import Path, PurePosixPath
from typing import Any

from agents.sandbox import SandboxAgent
from agents.sandbox.capabilities import Capability
from agents.sandbox.capabilities.tools.view_image import ViewImageTool
from agents.sandbox.types import User
from agents.tool_context import ToolContext
from pydantic import Field

from koder_agent.core.security import SecurityGuard
from koder_agent.harness.checkpoint import CheckpointStore, WorkspaceCheckpointStore
from koder_agent.harness.execution_context import execution_directory
from koder_agent.harness.hooks.runtime import dispatch_command_hooks_async
from koder_agent.harness.paths import harness_home_dir
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.sandbox_settings import (
    is_excluded_command,
    resolve_sandbox_policy,
    resolve_sandbox_settings,
    sandbox_settings_context,
)
from koder_agent.harness.session_env import (
    build_sandbox_env,
    is_probably_secret_env_name,
    load_session_env,
)
from koder_agent.tools.compat import (
    _dispatching_tool_error_function,
    _get_max_tool_output_chars,
    function_tool,
)
from koder_agent.tools.permission_context import (
    approve_sandbox_degradation,
    enforce_tool_permission,
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
)
from koder_agent.tools.plan_mode import _get_plan_service
from koder_agent.tools.skill_context import (
    get_active_restrictions,
    get_skill_activation_block_message,
)
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .backend_control import (
    BackendControl,
    BackendControlError,
    BoundedFileReader,
    LoopbackPairBackend,
    ProxyBackendControl,
    SetupReplacementControl,
    WorkspaceFilePolicyBackend,
    execution_identity_for,
)
from .command_environment import (
    build_forced_proxy_environment,
    cleanup_environment_file,
    prepare_command_environment,
)
from .compaction import SandboxCompaction
from .enforcement import (
    autoapproval_blockers,
    sandbox_degradation_reason,
    sandbox_policy_digest,
)
from .manifest import DEFAULT_EXCLUDES, prepare_manifest, workspace_relative_path
from .memory import SandboxMemory
from .provider_options import redact_provider_environment
from .recovery import (
    load_record,
    remember_workspace,
    remembered_settings_origin,
    remembered_workspace,
    restore_inputs,
)
from .registry import create_backend_client_and_options
from .run_state import PendingSandboxRun
from .runtime_inputs import runtime_path_grants
from .sessions import SandboxSessionError, SandboxWorkspace
from .skills import SandboxSkills
from .snapshots import SnapshotStore
from .state_store import update_workspace_state
from .workspace import protected_write_violation, read_only_violation
from .workspace_io import WorkspaceConflictError, WorkspaceFiles


@cache
def _command_timeout_script() -> str:
    return Path(__file__).with_name("command_timeout.py").read_text()


async def _sandbox_tool_error(context, error):
    message = (
        str(error)
        if isinstance(error, (PermissionError, WorkspaceConflictError, SandboxSessionError))
        else f"sandbox tool failed ({type(error).__name__}); inspect /sandbox status"
    )
    await _dispatching_tool_error_function(context, SandboxSessionError(message))
    return f"Error: {message}"


HOST_WORKSPACE_TOOLS = frozenset(
    {
        "read_file",
        "write_file",
        "append_file",
        "edit_file",
        "list_directory",
        "run_shell",
        "run_powershell",
        "git_command",
        "shell_output",
        "shell_kill",
        "glob_search",
        "grep_search",
        "code_intelligence",
        "notebook_edit",
        "enter_worktree",
        "exit_worktree",
        "get_skill",
    }
)


class _WorkspaceCapability(Capability):
    type: str = "koder_workspace"
    runtime: Any = Field(exclude=True)

    def clone(self):
        return self.model_copy(update={"session": None})

    async def instructions(self, manifest):
        with self.runtime.context_scope():
            memory_instructions = (
                await self.runtime.memory.instructions() if self.runtime.memory is not None else ""
            )
        return (
            (
                "Use the sandbox workspace tools for all repository work. Paths are relative to "
                f"{self.runtime.cwd or 'the workspace root'}. The host checkout is unchanged until "
                f"the user explicitly runs {self.runtime.command_prefix} export <paths>. Report this distinction when "
                "describing edits. Use read_file before apply_patch. exec_command may return a "
                "running session_id; use write_stdin to poll it. Start with tty=true to send Ctrl-C. "
                "Process handles belong to the current workspace connection. After snapshot recovery, "
                "use new commands to inspect or restart services instead of reusing old PTY handles."
            )
            + (
                "\n\n" + self.runtime.skills.instructions()
                if self.runtime.skills is not None
                else ""
            )
            + ("\n\n" + memory_instructions if memory_instructions else "")
        )


_AUTHORITY_UNSET = object()


def _merge_output_records(before, local, current):
    """Merge independent output IDs and reject competing edits to one receipt."""
    from .output_artifacts import validate_outputs

    if current != before:
        validate_outputs(current)
    missing = object()
    base = {record["id"]: record for record in before}
    ours = {record["id"]: record for record in local}
    theirs = {record["id"]: record for record in current}
    merged = []
    for identifier in dict.fromkeys([*theirs, *ours]):
        previous = base.get(identifier, missing)
        proposed = ours.get(identifier, missing)
        latest = theirs.get(identifier, missing)
        if proposed == previous:
            value = latest
        elif latest == previous or proposed == latest:
            value = proposed
        else:
            raise SandboxSessionError(f"output artifact {identifier} changed concurrently")
        if value is not missing:
            merged.append(deepcopy(value))
    return merged


class ManagedSandbox:
    """One Koder owner, one compute workspace, and separate host export authority."""

    def __init__(
        self,
        *,
        origin: Path,
        history,
        state,
        allowed_tools,
        data_root: Path | None = None,
        settings_origin=None,
        overrides=None,
        control_runtime=None,
        node_id="main",
    ):
        self.origin = origin.resolve()
        self.settings_origin = Path(settings_origin or origin).resolve()
        from copy import deepcopy

        self.settings_overrides = deepcopy(overrides)
        self.history = history
        self.state = state
        self.policy = state.policy
        self.control = None
        self.execution_plan = None
        self.backend_control: BackendControl | None = None
        self.control_runtime = control_runtime
        self._owns_control_runtime = False
        self.node_id = node_id
        self.root_session_id = getattr(
            history, "root_session_id", getattr(history, "session_id", None)
        )
        self.allocation_records = []
        self.allocation_issue = None
        self._allocation_receipts = {}
        self._allocation_adapters: dict[str, BackendControl] = {}
        self._published_control_generations = set()
        self._expected_control_generation = None
        self.enforcement = ()
        self.phase_access = None
        self.proxy = None
        self._relay = None
        self._remove_denial_approver = None
        self.inspector = None
        self._command_activities = {}
        self._command_watchers = set()
        self._turn_activity = None
        self._closing_memory = False
        self._closing_compute = ContextVar("sandbox_closing_compute", default=False)
        self._operation_check = ContextVar("sandbox_operation_check", default=None)
        self._mcp_configs = None
        self._mcp_configurations = ()
        self._mcp_oauth_lock = asyncio.Lock()
        self._mcp_migration_pending: set[str] = set()
        self._legacy_mcp_uses = {}
        self._legacy_mcp_lock = asyncio.Lock()
        self._required_mcp = ()
        self._eager_packages = ()
        self._mcp_server_names = frozenset()
        self._mcp_workspace_sources = frozenset()
        self._workspace_mcp_requested = False
        self._uncovered_mcp = False
        self._mcp_artifacts = None
        self._output_artifacts = None
        self._file_bridge = None
        self._provider_auth = None
        self._mcp_auth = None
        self._credential_scope_authorized = False
        self._mcp_owners = []
        self._mcp_owner_controls = {}
        self._mcp_close_tasks = set()
        self.authority_parent = None
        self.authority_children = set()
        self.authority_key = f"{getattr(history, 'session_id', 'unbound')}/{node_id}"
        self._authority_sources = {}
        self._handoff_lock = asyncio.Lock()
        self.capability_packages = None
        if self.policy.enhancement is not None and self.control_runtime is None:
            from koder_agent.harness.agents.runtime_context import get_bound_agent_service

            from .control import SandboxControlRuntime

            service = get_bound_agent_service()
            self._owns_control_runtime = service is None
            self.control_runtime = service.sandbox_runtime if service else SandboxControlRuntime()
        self.digest = sandbox_policy_digest(self.policy)
        self.allowed = frozenset(tool.name for tool in allowed_tools)
        from .coverage import require_covered_tools

        require_covered_tools(self.policy, self.allowed)
        deferred = self.policy.raw.get("deferredTools", [])
        if not isinstance(deferred, list) or not all(isinstance(name, str) for name in deferred):
            raise ValueError("sandbox.deferredTools must be an array of workspace tool names")
        self.deferred_tools = frozenset(deferred)
        self.data_root = (
            data_root or harness_home_dir() / "sandboxes" / uuid.uuid4().hex
        ).resolve()
        self.permission_root = self.data_root / "authority"
        self.permission_store = PermissionStore(self.data_root / "permissions.json")
        self.remote_permissions = None
        import_project = self.policy.raw.get("importProject", True)
        if not isinstance(import_project, bool):
            raise ValueError("sandbox.importProject must be a boolean")
        raw_cwd = self.policy.raw.get("cwd", "repo" if import_project else "")
        if raw_cwd is not None and not isinstance(raw_cwd, str):
            raise ValueError("sandbox.cwd must be a relative path string")
        self.cwd = raw_cwd or ""
        run_as = self.policy.raw.get("runAs")
        if run_as is not None and (not isinstance(run_as, str) or not run_as.strip()):
            raise ValueError("sandbox.runAs must be a nonempty sandbox user name")
        self.execution_identity = execution_identity_for(state.backend)
        if self.policy.enhancement is not None and run_as is None:
            run_as = self.execution_identity.default_user
        self.run_as = User(name=run_as) if run_as is not None else None
        if self.run_as is not None and state.backend == "unix-local":
            raise ValueError(
                "unix-local does not support sandbox account provisioning; use a container or hosted backend for runAs"
            )
        if not isinstance(self.policy.raw.get("clientOptions", {}), dict):
            raise ValueError("sandbox.clientOptions must be an object")
        excludes = self.policy.raw.get("exclude", DEFAULT_EXCLUDES)
        if not isinstance(excludes, (list, tuple)) or not all(
            isinstance(item, str) for item in excludes
        ):
            raise ValueError("sandbox.exclude must be an array of path patterns")
        if self.policy.raw.get("executionMode", "workspace") not in {"workspace", "shell"}:
            raise ValueError("sandbox.executionMode must be workspace or shell")
        if self.cwd:
            workspace_relative_path(self.cwd)
        self.prepared = None
        self.workspace = None
        self.files = None
        self.snapshot_store = None
        self.recovery_record = None
        self._outputs_before = []
        self._state_identity = None
        self.recovery_approved = False
        self.snapshots = {}
        self._last_snapshot = None
        self.status = "new"
        self.pending_run = None
        self.skills = None
        self.memory = None
        self._checkpoint_offset = None
        self._preparing = None
        self._preparation_cleanup = None
        self._close_task = None
        self._record_lock = asyncio.Lock()
        self._closed = False
        self.context_scope = nullcontext
        self.command_prefix = "/sandbox"
        self._tool_context = ContextVar("sandbox_tool_context", default=None)
        self._approval_run = ContextVar("sandbox_approval_run", default=None)
        self._processes: dict[int, str] = {}
        self._command_environment_directory = f".koder-env-{uuid.uuid4().hex}"
        self.compaction = SandboxCompaction(self)
        self.tools = self._make_tools()

    @classmethod
    async def from_settings(
        cls,
        *,
        origin: Path,
        history,
        allowed_tools,
        data_root=None,
        settings_origin=None,
        overrides=None,
        control_runtime=None,
        node_id="main",
        authority_parent=_AUTHORITY_UNSET,
    ):
        if settings_origin is None and history is not None:
            settings_origin = await run_sync_owned(
                remembered_settings_origin, origin, history.session_id, data_root=data_root
            )
        state = await run_sync_owned(
            resolve_sandbox_settings, origin, settings_origin=settings_origin, overrides=overrides
        )
        from .control import current_workspace_owner

        parent = (
            current_workspace_owner() if authority_parent is _AUTHORITY_UNSET else authority_parent
        )
        if (
            parent is not None
            and parent.policy.enhancement is not None
            and (
                not state.enabled
                or state.policy.enhancement is None
                or state.policy.raw.get("executionMode") == "shell"
            )
        ):
            raise PermissionError("enabled sandbox delegation requires a v1 workspace child")
        if not state.enabled or state.policy.raw.get("executionMode") == "shell":
            return None
        if data_root is None and history is not None:
            data_root = await run_sync_owned(remembered_workspace, origin, history.session_id)
        runtime = cls(
            origin=origin,
            history=history,
            state=state,
            allowed_tools=allowed_tools,
            data_root=data_root,
            settings_origin=settings_origin,
            overrides=overrides,
            control_runtime=control_runtime,
            node_id=node_id,
        )
        if parent is not None:
            runtime.bind_authority(parent)
        if history is not None:
            runtime.recovery_record = await run_sync_owned(
                load_record,
                runtime.data_root,
                origin=origin,
                session_id=history.session_id,
                backend=state.backend,
                policy_digest=runtime.digest,
            )
            if runtime.recovery_record:
                runtime._outputs_before = deepcopy(
                    (runtime.recovery_record.get("content") or {}).get("outputs", [])
                )
                runtime._state_identity = deepcopy(
                    (runtime.recovery_record.get("control") or {}).get("identity")
                )
                saved_origin = runtime.recovery_record.get("settings_origin")
                if (
                    saved_origin is not None
                    and Path(saved_origin).resolve() != runtime.settings_origin
                ):
                    raise SandboxSessionError(
                        "sandbox configuration source changed since the saved workspace"
                    )
                if "allowed_tools" in runtime.recovery_record:
                    runtime.allowed &= frozenset(runtime.recovery_record["allowed_tools"])
                    runtime.tools = runtime._make_tools()
                runtime.snapshots = dict(runtime.recovery_record.get("snapshots", {}))
                runtime.status = runtime.recovery_record["status"]
                if runtime.recovery_record.get("run_state") is not None:
                    runtime.pending_run = PendingSandboxRun(runtime.recovery_record["run_state"])
        runtime.compaction.restore(runtime.recovery_record)
        if runtime.policy.enhancement is not None:
            from .recovery import control_generation

            runtime._expected_control_generation = await run_sync_owned(
                control_generation, runtime.data_root
            )
            await runtime._refresh_allocations()
        return runtime

    @property
    def closed(self):
        return self._closed

    def select_tools(self, tools):
        replaced = HOST_WORKSPACE_TOOLS | ({"web_fetch"} if self.policy.enhancement else set())
        return [
            tool for tool in tools if tool.name not in replaced and tool.name in self.allowed
        ] + self.tools

    def bind_history(self, history):
        self.history = history
        if self.files is not None:
            self.files.read_state = history.file_read_state

    def filter_tools(self, original_filter):
        def apply(tools):
            kept = original_filter(tools) if original_filter else list(tools)
            names = {tool.name for tool in kept}
            # Memory phase agents borrow this same owner; retain its final limits.
            self.tools = [tool for tool in self.tools if tool.name in names]
            return kept

        return apply

    def inspect_memory(self):
        if self.memory is None:
            self.memory = SandboxMemory(self)
            self.memory.configure()
        return self.memory

    @contextmanager
    def approval_scope(self, pending):
        token = self._approval_run.set((pending,))
        try:
            yield
        finally:
            self._approval_run.reset(token)

    def agent(self, *, preserve_compaction_context=True, **kwargs):
        capabilities = [_WorkspaceCapability(runtime=self)]
        if self.compaction.enabled:
            kwargs["hooks"] = self.compaction.hooks(kwargs.get("hooks"))
            capabilities.append(
                self.compaction.capability(
                    kwargs.get("model"),
                    kwargs.get("model_settings"),
                    preserve_project=preserve_compaction_context,
                )
            )
        return SandboxAgent(**kwargs, capabilities=capabilities, run_as=self.run_as)

    @contextmanager
    def operation_scope(self):
        """Keep one authority ticket across nested checks and awaited approvals."""
        existing = self._operation_check.get()
        if existing is not None:
            existing()
            yield existing
            existing()
            return
        owner = admission = preservation = None

        def check():
            nonlocal owner, admission, preservation
            from .control import ControlDeniedError, Phase

            if owner is None:
                if self.control is None:
                    return
                owner = self.control
                if self._closing_compute.get():
                    preservation = (owner.identity, owner.epoch, owner.phase, owner.plan)
                else:
                    admission = owner.capture(setup=owner.phase == Phase.SETUP)
            if self.control is not owner:
                raise ControlDeniedError("sandbox owner changed while the operation was pending")
            if preservation is not None:
                remaining = owner.remaining_lease_seconds()
                if (
                    not self._closing_compute.get()
                    or owner.phase != Phase.CLOSING
                    or preservation != (owner.identity, owner.epoch, owner.phase, owner.plan)
                    or owner.lock_reasons
                    or not owner.audit.available
                    or remaining is None
                    or remaining <= 0
                ):
                    raise ControlDeniedError("sandbox result preservation was revoked or expired")
            else:
                owner.recheck(admission)

        token = self._operation_check.set(check)
        try:
            check()
            yield check
            check()
        finally:
            self._operation_check.reset(token)

    def _recheck_operation(self):
        check = self._operation_check.get()
        if check is not None:
            check()

    @contextmanager
    def invocation(self, context):
        token = self._tool_context.set(context)
        try:
            from .control import workspace_authority_scope

            with (
                sandbox_settings_context(
                    self.origin,
                    settings_origin=self.settings_origin,
                    overrides=self.settings_overrides,
                ),
                workspace_authority_scope(self),
                self.operation_scope(),
            ):
                yield
        finally:
            self._tool_context.reset(token)

    async def _host_authorize(self, tool, args):
        path = args.get("path")
        if path and tool == "read_file":
            self._check_read_path(Path(path))
        if path and tool in {"write_file", "edit_file", "append_file"}:
            self._check_write_path(Path(path))
        if tool == "run_shell" and (command := args.get("command")):
            if reason := self._command_policy_violation(command, self.cwd or ".", host=True):
                raise PermissionError(reason)
        with execution_directory(self.origin):
            blocked = await enforce_tool_permission(tool, json.dumps(args))
        if blocked:
            raise PermissionError(blocked)

    async def _read_source(self, path):
        self._check_read_path(path)
        await self._host_authorize("read_file", {"path": str(path)})

    def _check_read_path(self, path):
        for bound in self._base_authorities():
            for target, policy_root in bound.path_views(
                path, origin=self.origin, settings_origin=self.settings_origin
            ):
                for pattern in bound.deny_read:
                    expanded = Path(pattern).expanduser()
                    absolute = expanded if expanded.is_absolute() else policy_root / expanded
                    if (
                        target == absolute
                        or target.is_relative_to(absolute)
                        or fnmatch.fnmatchcase(str(target), str(absolute))
                    ):
                        raise PermissionError("sandbox denyRead policy blocks this path")

    def _base_authorities(self):
        from .authority import BaseAuthorityPolicy, plan_bounds

        own = BaseAuthorityPolicy.capture(
            self.policy,
            origin=self.origin,
            settings_origin=self.settings_origin,
            allowed_tools=self.allowed,
        )
        values = [own]
        if self.control is not None:
            values.extend(bound.base_policy for bound in self.control.plan.authority_bounds)
        for plan in self._authority_sources.values():
            values.extend(bound.base_policy for bound in plan_bounds(plan))
        if self.authority_parent is not None:
            values.extend(self.authority_parent._base_authorities())
        return tuple(dict.fromkeys(value for value in values if value is not None))

    def _check_write_path(self, path, *, package_input=False):
        from .policy import DEFAULT_PROTECTED_PATHS

        for bound in self._base_authorities():
            if bound.mode == "read-only":
                raise PermissionError("read-only sandbox policy blocks file changes")
            for target, root in bound.path_views(
                path, origin=self.origin, settings_origin=self.settings_origin
            ):
                policy = bound.policy()
                if package_input and policy.protected_paths == DEFAULT_PROTECTED_PATHS:
                    # Controlled placement into a registered package may update
                    # the reserved container. Other protections and denyWrite remain.
                    policy = replace(
                        policy,
                        protected_paths=tuple(p for p in policy.protected_paths if p != ".koder"),
                    )
                violation = protected_write_violation(
                    f"touch -- {shlex.quote(str(target))}", policy=policy, repo_root=root
                )
                if violation:
                    raise PermissionError(violation)

    async def _authorize(self, tool, args, *, host=False, package_id=None):
        with self.operation_scope() as recheck:
            await self._authorize_operation(tool, args, host=host, package_id=package_id)
            recheck()

    def _permission_arguments(self, args):
        payload = dict(args)
        if "path" in payload:
            if payload["path"] in {"", "."}:
                payload["path"] = str(self.permission_root)
            else:
                relative = workspace_relative_path(payload["path"])
                payload["path"] = str(self.permission_root.joinpath(*relative.parts))
        return payload

    @contextmanager
    def approved_operation_scope(self, tool, args):
        """Reuse prior consent for this exact operation; policy checks still run."""
        context = get_tool_permission_context()
        if context is None:
            yield
            return
        expected = self._permission_arguments(args)
        owner, task = self.control, asyncio.current_task()
        active = True

        async def approve(name, arguments, decision):
            if not active or self.control is not owner:
                return False
            if name == tool and arguments == expected and asyncio.current_task() is task:
                return True
            if context.approver is None:
                return False
            return await context.approver(name, arguments, decision)

        token = set_tool_permission_context(
            context.permission_service,
            approver=approve,
            denied_tools=context.denied_tools,
            hook_cwd=context.hook_cwd,
        )
        try:
            yield
        finally:
            active = False
            reset_tool_permission_context(token)

    async def _authorize_operation(
        self, tool, args, *, host=False, package_id=None, recheck_only=False
    ):
        from .coverage import require_covered_hooks

        if package_id is not None:
            from .control import Phase

            package = (
                self.capability_packages.packages.get(package_id)
                if self.capability_packages
                else None
            )
            path = args.get("path") or args.get("_sandbox_path")
            package_setup = (
                package is not None
                and package.record is not None
                and package.declaration.setup
                and self.control is not None
                and self.control.phase == Phase.SETUP
            )
            if (
                host
                or package is None
                or not path
                or self._operation_check.get() is None
                or self.control is None
                or not (
                    package_setup
                    or self.control.phase == Phase.SEALING
                    and (
                        self.control._content_update_active
                        or (
                            self.control._maintenance_active
                            and self.control.maintenance is not None
                            and self.control.maintenance.stage == "quiescing"
                            and self.control.maintenance.cleanup_outcome == "confirmed"
                        )
                    )
                )
                or not workspace_relative_path(path).is_relative_to(package.root)
            ):
                raise PermissionError("package input write requires its controlled content update")
            if package_setup:
                self.control.capture(setup=True)
                if package.record.get("pending_preparation"):
                    self.capability_packages._require_preparation_lease(package)
        await run_sync_owned(
            require_covered_hooks, self.control.plan if self.control else self.policy, self.origin
        )
        self._recheck_operation()
        context = self._tool_context.get()
        if context is not None:
            await self.check_policy()
        self._recheck_operation()
        actual_name = getattr(context, "tool_name", tool)
        if not host and self.prepared is not None:
            path = args.get("path") or args.get("_sandbox_path")
            mutation = tool in {"write_file", "edit_file", "append_file"} or "_sandbox_path" in args
            if mutation and any(bound.mode == "read-only" for bound in self._base_authorities()):
                raise PermissionError("read-only sandbox policy blocks file changes")
            if path and path != ".":
                target = self.prepared.host_path(path)
                if tool == "read_file":
                    self._check_read_path(target)
                if mutation:
                    self._check_write_path(target, package_input=package_id is not None)
        current = get_tool_permission_context()
        scoped_pending = self._approval_run.get()
        pending_run = scoped_pending[0] if scoped_pending is not None else self.pending_run
        saved_constraints = (
            pending_run.data.get("constraints", {})
            if pending_run is not None and pending_run.data["phase"] == "executing"
            else {}
        )
        denied = saved_constraints.get("denied_tools", {})
        if context is not None and (
            reason := saved_constraints.get("activation_blocks", {}).get(context.tool_call_id)
        ):
            raise PermissionError(reason)
        if reason := denied.get(actual_name) or denied.get(tool):
            raise PermissionError(reason)
        if current and (
            reason := current.denied_tools.get(actual_name) or current.denied_tools.get(tool)
        ):
            raise PermissionError(reason)
        if tool not in self.allowed:
            raise PermissionError(f"{tool} is not enabled for this agent")
        if any(tool not in bound.allowed_tools for bound in self._base_authorities()):
            raise PermissionError(f"{tool} was not delegated by the sandbox authority")
        plan = _get_plan_service()
        if (
            plan.is_plan_mode() or saved_constraints.get("plan_mode")
        ) and tool not in plan.get_allowed_tools_in_plan():
            raise PermissionError(f"{tool} is not permitted in plan mode")
        barrier = get_skill_activation_block_message(
            actual_name, getattr(context, "tool_call_id", None)
        )
        if barrier:
            raise PermissionError(barrier)
        restrictions = get_active_restrictions()
        if restrictions and not (
            restrictions.is_tool_allowed(tool, json.dumps(args))
            or restrictions.is_tool_allowed(actual_name, getattr(context, "tool_arguments", None))
        ):
            raise PermissionError(f"{actual_name} is not permitted by the active skill")
        if context is not None and not recheck_only:
            self._recheck_operation()
            hook_result = await dispatch_command_hooks_async(
                cwd=self.origin,
                event_name="PreToolUse",
                match_value=actual_name,
                payload={
                    "event": "PreToolUse",
                    "tool_name": actual_name,
                    "tool_aliases": [tool],
                    "tool_input": args,
                    "execution": "host" if host else "sandbox",
                    "sandbox_backend": self.state.backend,
                },
            )
            if hook_result.blocked:
                raise PermissionError(hook_result.block_reason or "Blocked by PreToolUse hook")
            self._recheck_operation()
        if host:
            await self._host_authorize(tool, args)
            return
        self.permission_root.mkdir(parents=True, exist_ok=True)
        base = current.permission_service if current else None
        if self.remote_permissions is None:
            self.remote_permissions = PermissionService.default(
                workspace_root=self.permission_root,
                store=self.permission_store,
                mode=base.mode if base else PermissionService.default().mode,
            )
            self.remote_permissions._workspace_owned = True
        if base is not None:
            self.remote_permissions.mode = base.mode
            rules = base.export_rules()
            source_prefix = str(self.origin)
            target_prefix = str(self.permission_root / self.cwd)
            for name in ("read_file", "write_file", "append_file", "edit_file"):
                for behavior, values in rules.get(name, {}).items():
                    rules[name][behavior] = [
                        value.replace(source_prefix, target_prefix) for value in values
                    ]
            own = self.permission_store.load().get("rules", {})
            for name, behaviors in own.items():
                for behavior, values in behaviors.items():
                    rules.setdefault(name, {}).setdefault(behavior, []).extend(values)
            self.remote_permissions.rules = rules
        original_approver = current.approver if current else None

        async def approve(name, arguments, decision):
            if pending_run is not None and pending_run.approves_context(context):
                return True
            if original_approver is None:
                return False
            return await original_approver(
                name,
                arguments,
                replace(decision, reason=f"Sandbox {self.state.backend}: {decision.reason}"),
            )

        payload = self._permission_arguments(args)
        if recheck_only:
            with execution_directory(self.permission_root):
                decision = await self.remote_permissions.evaluate_tool_call_async(tool, payload)
            if not decision.allowed and not decision.requires_approval:
                raise PermissionError(decision.reason)
            return
        token = set_tool_permission_context(
            self.remote_permissions,
            approver=approve if original_approver or pending_run is not None else None,
            hook_cwd=self.origin,
        )
        try:
            with execution_directory(self.permission_root):
                blocked = await enforce_tool_permission(tool, json.dumps(payload))
        finally:
            reset_tool_permission_context(token)
        if blocked:
            raise PermissionError(blocked)
        if context is not None:
            await self.check_policy()

    async def prepare(self):
        if self._closed:
            raise RuntimeError("sandbox workspace is closed")
        if self._preparing is None:
            token = self._operation_check.set(None)
            try:
                self._preparation_cleanup = None
                self._preparing = asyncio.create_task(self._prepare())
            finally:
                self._operation_check.reset(token)
        preparing = self._preparing
        try:
            await asyncio.shield(preparing)
        except asyncio.CancelledError:
            if preparing is self._preparing:
                if self._preparation_cleanup is None:
                    retry = (
                        not self._closed
                        and self._close_task is None
                        and (self.control is None or self.control._stop_task is None)
                    )
                    self._preparation_cleanup = asyncio.create_task(
                        self._cancel_preparation(preparing, retry=retry)
                    )
                with suppress(Exception, asyncio.CancelledError):
                    await await_owned_task(self._preparation_cleanup)
            raise
        except Exception:
            if self.control is not None:
                with suppress(Exception):
                    await self.control.lock_network("setup_failed")
                if self.workspace is not None:
                    await self.workspace.emergency_stop()
            with suppress(Exception):
                await self._record_allocation_failure()
            raise

    async def _cancel_preparation(self, preparing, *, retry):
        """Retire this attempt before its mutable slots can hold a new generation."""
        self._closed = True
        preparing.cancel()
        with suppress(Exception, asyncio.CancelledError):
            await await_owned_task(preparing)
        control, adapter = self.control, self.backend_control
        result = None
        try:
            if control is not None:
                result = await control.emergency_stop("initialization_cancelled")
                await control.aclose()
            if self.workspace is not None:
                await self.workspace.aclose()
            if self.prepared is not None:
                self.prepared.cleanup()
            if self.skills is not None:
                self.skills.cleanup()
            if self.capability_packages is not None:
                self.capability_packages.cleanup()
            if self.snapshot_store is not None:
                await self.snapshot_store.aclose()
        finally:
            if result is None or result.status != "confirmed-deleted":
                with suppress(Exception):
                    await self._record_allocation_failure()
            if adapter is not None:
                await adapter.aclose()
        if (
            retry
            and self._close_task is None
            and (result is None or result.status == "confirmed-deleted")
            and (control is None or control.lock_reasons <= {"initialization_cancelled"})
        ):
            self._preparing = None
            self.control = self.execution_plan = self.backend_control = None
            self.workspace = self.prepared = self.files = self.snapshot_store = None
            self.skills = self.memory = self.capability_packages = None
            self.phase_access = None
            self._closed = False

    async def _prepare(self):
        from .coverage import require_covered_hooks

        await run_sync_owned(require_covered_hooks, self.policy, self.origin)
        if self.policy.enhancement is not None:
            await self._refresh_allocations()
            if self.allocation_issue and not self.recovery_approved:
                raise SandboxSessionError(self.allocation_issue)
        record = self.recovery_record
        if (
            record is not None
            and record.get("status") not in {"closed", "checkpoint", "paused"}
            and not self.recovery_approved
        ):
            raise SandboxSessionError(
                "the saved sandbox did not close normally; inspect /sandbox workspace and use "
                "/sandbox recover to restore its saved snapshot, or /sandbox fresh to start over"
            )
        status = next(
            (item for item in self.state.backend_statuses if item.backend_id == self.state.backend),
            None,
        )
        if status is None or not status.available or not self.state.platform_enabled:
            raise RuntimeError(f"sandbox backend unavailable: {self.state.backend_reason}")
        if self.policy.enhancement is not None:
            await self._start_control(record)
            from .coverage import require_covered_tools

            require_covered_tools(
                self.execution_plan, self.allowed, excluded_commands=self.policy.excluded_commands
            )
            await run_sync_owned(require_covered_hooks, self.execution_plan, self.origin)
            if (
                self.execution_plan.config.network.tool_coverage == "complete"
                and self._uncovered_mcp
            ):
                raise PermissionError(
                    "complete network coverage cannot include unadapted MCP processes/helpers"
                )
            self.backend_control.check_required_capabilities(
                workspace_stdio=self._workspace_mcp_requested
            )
        blockers = tuple(
            dict.fromkeys(
                (
                    *autoapproval_blockers(self.policy, status.capabilities),
                    *(
                        item
                        for bound in self._base_authorities()[1:]
                        for item in autoapproval_blockers(
                            replace(
                                bound.policy(),
                                backend=self.policy.backend,
                                network_access=self.policy.network_access,
                                allowed_domains=self.policy.allowed_domains,
                                denied_domains=self.policy.denied_domains,
                            ),
                            status.capabilities,
                        )
                    ),
                )
            )
        )
        if blockers:
            reason = sandbox_degradation_reason(self.state.backend, blockers)
            with execution_directory(self.origin):
                approved = await approve_sandbox_degradation(
                    "run_shell", {"command": "initialize persistent sandbox"}, reason
                )
            if not approved:
                raise PermissionError(
                    f"sandbox initialization requires explicit degradation approval: {reason}"
                )
        await self.check_policy()
        self.snapshot_store = await SnapshotStore.from_config(
            self.policy.raw.get("snapshotStore"), self.data_root
        )
        factory_options = {
            "policy": self.policy,
            "dependencies": self.snapshot_store.dependencies
            if self.snapshot_store.client
            else None,
        }
        if self.state.backend == "docker":
            client, options = await run_sync_owned(
                create_backend_client_and_options, self.state.backend, **factory_options
            )
        else:
            client, options = create_backend_client_and_options(
                self.state.backend, **factory_options
            )
        if self.execution_plan is not None and self.execution_plan.network_path == "ForcedProxy":
            from urllib.parse import urlsplit

            if not isinstance(self.backend_control, ProxyBackendControl):
                raise BackendControlError("backend has no enforced proxy transport")
            from .backend_control import RelayProxyBackend

            if isinstance(
                self.backend_control, RelayProxyBackend
            ) and await self.backend_control.select_proxy_relay(client, options):
                from .proxy_relay import ProxyRelayService

                self.proxy = await self.control_runtime.relay_proxy()
                endpoint = urlsplit(await self.proxy.start())
                self.backend_control.configure_proxy(
                    "127.0.0.1", endpoint.port, public_ca=self.proxy.ca_certificate
                )
                self._relay = ProxyRelayService(self)
        self._register_denial_approver()
        if (
            self.execution_plan is not None
            and self.execution_plan.network_path == "ForcedProxy"
            and self._relay is None
        ):
            from urllib.parse import urlsplit

            proxy_host = await self.backend_control.proxy_host(client)
            route = self.execution_plan.config.network.proxy_route
            self.proxy = await self.control_runtime.proxy_for(
                proxy_host,
                **({"bind_host": route.bind_address} if route is not None else {}),
                **(
                    {"dual_loopback": True}
                    if isinstance(self.backend_control, LoopbackPairBackend)
                    and self.backend_control.requires_loopback_pair
                    else {}
                ),
            )
            endpoint = urlsplit(await self.proxy.start())
            self.backend_control.configure_proxy(
                proxy_host, endpoint.port, public_ca=self.proxy.ca_certificate
            )
        session_state = None
        snapshot = None
        self.skills = SandboxSkills(self)
        self.inspect_memory()
        skills_manifest = await self.skills.configure(
            self.policy.raw.get("manifest"), restoring=record is not None
        )
        if self.control is not None:
            from .capabilities import CapabilityPackages

            self.capability_packages = CapabilityPackages(self)
            skills_manifest = await self.capability_packages.configure(
                skills_manifest, eager_ids=self._eager_packages, restoring=record is not None
            )
        if record is None:
            skills_manifest = self.memory.prepare_manifest(skills_manifest)
        runtime_grants = await runtime_path_grants(
            self.state.backend,
            self._read_source,
            skills_manifest,
            mount_credential_exposure=self.policy.raw.get("mountCredentialExposure"),
        )
        if record is not None:
            self.prepared, session_state = await restore_inputs(
                record=record,
                client=client,
                options=options,
                origin=self.origin,
                data_root=self.data_root,
                policy=self.policy,
                authorize_read=self._read_source,
                runtime_grants=runtime_grants,
            )
            if not await session_state.snapshot.restorable(
                dependencies=self.snapshot_store.dependencies
            ):
                raise SandboxSessionError(
                    "the saved snapshot is unavailable; retained provider state was not modified"
                )
            session_state.snapshot = await self.snapshot_store.copy(session_state.snapshot)
        else:
            self.prepared = await prepare_manifest(
                origin=self.origin,
                staging_parent=self.data_root / "inputs",
                authorize_read=self._read_source,
                manifest_data=skills_manifest,
                environment=build_sandbox_env(backend_id=self.state.backend),
                import_project=self.policy.raw.get("importProject", True),
                import_user=self.run_as,
                mount_credential_exposure=self.policy.raw.get("mountCredentialExposure"),
                excludes=tuple(self.policy.raw.get("exclude", DEFAULT_EXCLUDES)),
                input_limits=self.control.plan.config.limits.inputs if self.control else None,
                input_budget=self.capability_packages.budget if self.control else None,
            )
            snapshot = await self.snapshot_store.seed(
                self.policy.raw.get("snapshot"),
                origin=self.origin,
                authorize_read=self._read_source,
            )
            self.prepared.manifest.extra_path_grants = (
                *self.prepared.manifest.extra_path_grants,
                *runtime_grants,
            )
        if self.run_as is not None:
            manifest = self.prepared.manifest
            users = [*manifest.users, *(user for group in manifest.groups for user in group.users)]
            if self.run_as not in users:
                manifest.users = [*manifest.users, self.run_as]
        if self.backend_control is not None:
            from agents.sandbox.entries import Dir
            from agents.sandbox.types import Permissions

            outputs = self.prepared.manifest.entries.get("outputs")
            if outputs is not None and not isinstance(outputs, Dir):
                raise ValueError("sandbox outputs must be a directory")
            self.prepared.manifest.entries.setdefault(
                "outputs", Dir(group=self.run_as, permissions=Permissions.from_mode(0o770))
            )
            self.control.require_initializing()
            environment = await self.prepared.manifest.environment.resolve()
            names = {
                binding.env for binding in self.execution_plan.config.credentials if binding.env
            }
            if names.intersection(environment):
                raise ValueError(
                    "sandbox credential binding conflicts with a manifest environment name"
                )
            if isinstance(self.backend_control, WorkspaceFilePolicyBackend):
                self.backend_control.bind_file_policy(
                    self.prepared, origin=self.origin, settings_origin=self.settings_origin
                )
            client, options = self.backend_control.configure(
                client, options, self.prepared.manifest
            )
            self.control.require_initializing()
        self.workspace = SandboxWorkspace(
            client=client,
            manifest=self.prepared.manifest,
            options=options,
            snapshot=snapshot,
            session_state=session_state,
            emergency_terminate=self.backend_control.terminate if self.backend_control else None,
            close_remaining=(lambda: self.control.remaining_lease_seconds())
            if self.control is not None
            else None,
            close_expired=self._preservation_expired if self.control is not None else None,
        )
        if record is not None:
            if self.capability_packages is not None:
                from agents.sandbox.entries import GitRepo

                from .input_migration import migrate_legacy_input_budget

                record = await run_sync_owned(
                    migrate_legacy_input_budget,
                    self.data_root / "state.json",
                    record,
                    local_packages=any(
                        not isinstance(package.source, GitRepo)
                        for package in self.capability_packages.packages.values()
                    ),
                    current_control=self.control.serialize,
                )
                self.recovery_record = record
                self.prepared.input_budget = self.capability_packages.budget
            self.prepared.input_budget.restore(
                record.get("input_summary"), require_complete=self.control is not None
            )
        session = await self._start_workspace(record is not None)
        if self.control is not None:
            await self._save_control(self.control.serialize())
            self.enforcement = await self.backend_control.verify(self.workspace)
            await self.control.enter_setup()
            await self._prepare_phase_access()
        if record is not None:
            self.history.file_read_state.invalidate_all()
        self.files = WorkspaceFiles(
            workspace=self.workspace,
            prepared=self.prepared,
            read_state=self.history.file_read_state,
            checkpoints=WorkspaceCheckpointStore("remote", root=self.data_root / "checkpoints"),
            authorize=self._authorize,
            authorize_export=self._host_authorize,
            operation_scope=self.operation_scope,
            cwd=self.cwd,
            user=self.run_as,
            root=session.state.manifest.root,
            content_state=record.get("content") if record else None,
            persist=self._save_content_record,
        )
        self._outputs_before = deepcopy(self.files.content.outputs)
        if self.capability_packages is not None:
            await self.capability_packages.prepare_sources(session)
            await self.capability_packages.bind(session)
        await self.skills.bind(session)
        self.memory.bind(session)
        if record is not None:
            from .content import snapshot_content_revision

            self.files.checkpoint = max(self.files.checkpoint, record.get("checkpoint", 0))
            await self.files.reconcile_exports(snapshot_revision=snapshot_content_revision(record))
        if self.control is not None:
            if record is None:
                await self._run_bootstrap()
            if isinstance(self.backend_control, SetupReplacementControl) and not getattr(
                self.backend_control, "prefers_in_place_seal", False
            ):
                await self._replace_setup_compute()
            await self.control.seal_setup(
                cleanup_processes=self._seal_compute,
                apply_run_policy=self._seal_run_policy,
                recovering=record is not None,
            )
            await self._prepare_phase_access()
            if self._has_unresolved_content():
                await self.control.lock_network("input_refresh_unconfirmed")
        await self._save_record("active")

    async def _start_workspace(self, restoring: bool):
        if self.control is None:
            await self._mark_allocation_requested()
            return await self.workspace.start()
        from .audit import AuditEvent

        owner = self.control
        owner.require_initializing()
        event = AuditEvent(
            "file_import",
            owner.identity.owner_id,
            owner.identity.generation,
            str(owner.phase),
            owner.epoch,
            "begin",
            operation_id=f"import:{owner.identity.generation}",
            request_bytes=self.prepared.input_bytes
            if getattr(self.prepared, "input_summary_known", False)
            else None,
            file_count=self.prepared.input_files
            if getattr(self.prepared, "input_summary_known", False)
            else None,
            scope="backend-file-channel",
            reason="snapshot_restore" if restoring else "manifest_materialization",
        )
        await owner.audit.emit(event)
        owner.require_initializing()
        await self._mark_allocation_requested()
        try:
            deadline = getattr(self.prepared, "input_deadline", None)
            remaining = (
                owner.plan.config.limits.inputs.timeout_seconds
                if deadline is None
                else max(0, deadline - time.monotonic())
            )
            async with asyncio.timeout(remaining):
                session = await self.workspace.start()
        except BaseException:
            with suppress(Exception, asyncio.CancelledError):
                await owner.audit.emit(replace(event, result="unknown"))
            raise
        await owner.audit.emit(replace(event, result="success"))
        owner.require_initializing()
        return session

    async def _seal_compute(self):
        if isinstance(self.backend_control, SetupReplacementControl) and not getattr(
            self.backend_control, "prefers_in_place_seal", False
        ):
            # This session entered on a pristine template after the old VM was
            # confirmed deleted. Only validated workspace bytes were restored.
            await self.backend_control.verify(self.workspace)
        else:
            await self.backend_control.seal(self.workspace)

    async def _replace_setup_compute(self, *, adopt_maintenance=None):
        from .backend_control import prepare_backend_plan
        from .control import Phase

        old_control, old_adapter = self.control, self.backend_control
        if adopt_maintenance is None:
            await old_control.begin_seal()
        else:
            old_control._require_sealing(old_control.epoch)
            if self._file_bridge is not None:
                await self._file_bridge.aclose()
        async with self.files.snapshot_scope() as content_revision:
            if isinstance(old_adapter, SetupReplacementControl):
                snapshot = await old_adapter.checkpoint(self.workspace, self.snapshot_store)
            else:
                from .snapshots import validate_workspace_archive

                session = await self.workspace.start()
                stream = await session.persist_workspace()
                try:
                    await run_sync_owned(validate_workspace_archive, stream)
                    snapshot = self.snapshot_store.spec.build(uuid.uuid4().hex)
                    await snapshot.persist(stream, dependencies=self.snapshot_store.dependencies)
                finally:
                    stream.close()
        old_control._require_sealing(old_control.epoch)
        if adopt_maintenance is not None:
            self._last_snapshot = snapshot.model_dump(mode="json")
            self.snapshots[self._last_snapshot["id"]] = {
                "snapshot": self._last_snapshot,
                "checkpoint": self.files.checkpoint,
                "content_revision": content_revision,
                "control_sealed": False,
            }
            await self._save_record(self.status)
            old_control._require_sealing(old_control.epoch)
        old_session = await self.workspace.start()
        identity = replace(old_control.identity, generation=uuid.uuid4().hex)
        plan, adapter = prepare_backend_plan(
            self.policy, self.state, prepared_plan=self.execution_plan
        )
        try:
            client, options = create_backend_client_and_options(
                self.state.backend,
                policy=self.policy,
                dependencies=self.snapshot_store.dependencies
                if self.snapshot_store.client
                else None,
            )
            if isinstance(old_adapter, SetupReplacementControl):
                options = await old_adapter.replacement_options(self.workspace, options)
            proxy = None
            use_relay = False
            if plan.network_path == "ForcedProxy":
                from urllib.parse import urlsplit

                from .backend_control import RelayProxyBackend

                if not isinstance(adapter, ProxyBackendControl):
                    raise BackendControlError("backend has no enforced proxy transport")
                use_relay = isinstance(
                    adapter, RelayProxyBackend
                ) and await adapter.select_proxy_relay(client, options)
                if use_relay:
                    if getattr(self, "_relay", None) is not None:
                        await self._relay.aclose()
                        self._relay = None
                    proxy = await self.control_runtime.relay_proxy()
                    endpoint = urlsplit(await proxy.start())
                    adapter.configure_proxy(
                        "127.0.0.1", endpoint.port, public_ca=proxy.ca_certificate
                    )
                else:
                    proxy_host = await adapter.proxy_host(client)
                    route = plan.config.network.proxy_route
                    proxy = await self.control_runtime.proxy_for(
                        proxy_host,
                        **({"bind_host": route.bind_address} if route is not None else {}),
                        **(
                            {"dual_loopback": True}
                            if isinstance(adapter, LoopbackPairBackend)
                            and adapter.requires_loopback_pair
                            else {}
                        ),
                    )
                    endpoint = urlsplit(await proxy.start())
                    adapter.configure_proxy(
                        proxy_host, endpoint.port, public_ca=proxy.ca_certificate
                    )
            # The fresh adapter must label allocation before the lifetime task starts it.
            adapter.owner = identity.generation
            old_alias = getattr(old_adapter, "preserved_alias_path", None)
            if old_alias and hasattr(adapter, "set_preserved_alias_path"):
                adapter.set_preserved_alias_path(old_alias)
            if isinstance(adapter, WorkspaceFilePolicyBackend):
                adapter.bind_file_policy(
                    self.prepared, origin=self.origin, settings_origin=self.settings_origin
                )
            client, options = adapter.configure(client, options, self.prepared.manifest)
        except BaseException:
            await adapter.aclose()
            raise
        publication_cancelled = False

        def check_publication():
            if publication_cancelled or self._closed or self._close_task is not None:
                raise SandboxSessionError("maintenance compute replacement was cancelled")

        async def publish_replacement():
            result = await old_adapter.terminate(None, old_session)
            if result.status != "confirmed-deleted":
                raise SandboxSessionError("setup process domain deletion is unconfirmed")
            control = await old_control.replacement_for_setup(
                identity,
                persist=self._save_control,
                terminate=partial(self._terminate_compute, generation=identity.generation),
                old_result=result,
                before_publish=check_publication if adopt_maintenance is not None else None,
                retained_children=tuple(
                    child for child in old_control.children if child.phase != Phase.CLOSED
                )
                if adopt_maintenance is not None
                else (),
            )
            self.execution_plan, self.backend_control, self.control = plan, adapter, control
            self.proxy = proxy
            if use_relay:
                from .proxy_relay import ProxyRelayService

                self._relay = ProxyRelayService(self)
            else:
                self._relay = None
            self.phase_access = None
            if adopt_maintenance is not None:
                adopt_maintenance(control)
                self._mcp_owner_controls = {id(owner): control for owner in self._mcp_owners}
                self._mcp_artifacts = self._output_artifacts = self._file_bridge = None
            adapter.bind_control(control)
            self.control_runtime.register(control)
            await control.begin_start()
            for child in control.children:
                await child._save()
            await self._mark_allocation_requested()

        replacement = self.workspace.replace_compute(
            client=client,
            manifest=self.prepared.manifest,
            options=options,
            snapshot=snapshot,
            emergency_terminate=adapter.terminate,
            before_create=publish_replacement,
        )
        try:
            if adopt_maintenance is None:
                session = await replacement
            else:
                task = asyncio.create_task(replacement)
                try:
                    async with asyncio.timeout(old_control.remaining_lease_seconds()):
                        session = await asyncio.shield(task)
                except BaseException:
                    # Stop publication immediately; the existing workspace lifetime
                    # retains responsibility for any provider handle returned late.
                    publication_cancelled = True
                    self.control.revoke_access("maintenance_replacement_unconfirmed")
                    task.cancel()
                    await await_owned_task(asyncio.gather(task, return_exceptions=True))
                    await await_owned_task(asyncio.create_task(self.workspace.emergency_stop()))
                    raise
        finally:
            if self.control is not old_control:
                await old_adapter.aclose()
            else:
                await adapter.aclose()
        await self._save_control(self.control.serialize())
        self.enforcement = await adapter.verify(self.workspace)
        await self.control.enter_setup()
        self.files.root = PurePosixPath(session.state.manifest.root)
        self.history.file_read_state.invalidate_all()
        if self.capability_packages is not None:
            await self.capability_packages.bind(session)
        await self.skills.bind(session)
        self.memory.bind(session)

    async def _seal_run_policy(self):
        self.enforcement = await self.backend_control.verify(self.workspace)
        if self.capability_packages is not None:
            await self.capability_packages.seal_preparation()
        if self.control is not None:
            await self.request_saved_allocation_cleanup(
                supersede=True, exclude_generation=self.control.identity.generation
            )

    async def prepare_for_mcp(self, configs):
        if self.policy.enhancement is None:
            return
        from koder_agent.mcp.file_adapters import get_file_adapter

        from .coverage import require_covered_mcp, uncovered_mcp

        bridge_selected = False
        for config in configs:
            for identifier in (
                config.execution.file_adapters if config.execution is not None else ()
            ):
                get_file_adapter(identifier)
                bridge_selected = True

        require_covered_mcp(self.policy, configs)
        self._uncovered_mcp = uncovered_mcp(configs)
        fingerprints = tuple(
            hashlib.sha256(config.model_dump_json().encode()).hexdigest() for config in configs
        )
        if self._mcp_configs is not None and self._mcp_configs != fingerprints:
            raise SandboxSessionError("MCP plan changed; start a fresh sandbox generation")
        if self.control is not None and self._mcp_configs is None and configs:
            raise SandboxSessionError("prepare the MCP plan before starting the sandbox workspace")
        self._mcp_configs = fingerprints
        self._mcp_configurations = tuple(config.model_copy(deep=True) for config in configs)
        self._mcp_server_names = frozenset(config.name for config in configs)
        self._mcp_workspace_sources = frozenset(
            config.name
            for config in configs
            if config.execution is not None and config.execution.location == "workspace"
        )
        self._workspace_mcp_requested = any(
            config.execution is not None and config.execution.location == "workspace"
            for config in configs
        )
        self._required_mcp = tuple(
            config.name
            for config in configs
            if config.execution is not None and config.execution.required
        )
        saved_packages = ((self.recovery_record or {}).get("content") or {}).get("packages") or {}
        retired_packages = saved_packages.get("retired_packages", {})
        self._eager_packages = tuple(
            config.execution.package
            for config in configs
            if config.execution is not None
            and config.execution.location == "workspace"
            and (config.execution.required or config.execution.package not in retired_packages)
        )
        if configs:
            await self.prepare()
        if bridge_selected:
            await self.file_bridge().initialize()

    async def mcp_ready(self, name):
        if self.control is not None and name in self._required_mcp:
            from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError

            config = next(item for item in self._mcp_configurations if item.name == name)
            if await self.mcp_oauth_required(config):
                self.mcp_unready(name)
                raise MCPOAuthConsumerDeniedError("MCP OAuth authorization is no longer current")
            consumer = self.mcp_oauth_consumer(config)

            def validate():
                if consumer is not None and self.mcp_oauth_consumer(config) is not consumer:
                    self.mcp_unready(name)
                    raise MCPOAuthConsumerDeniedError(
                        "MCP OAuth changed while publishing readiness"
                    )

            await self.control.mark_mcp_ready(name, validate=validate)

    def mcp_unready(self, name):
        if self.control is not None:
            self.control.ready_mcp.discard(name)

    def mcp_oauth_consumer(self, config):
        return self._mcp_auth.consumer(config) if self._mcp_auth is not None else None

    async def mcp_oauth_required(self, config):
        """Inspect migration metadata without reading tokens or starting HTTP."""
        if not config.oauth or not config.url:
            return False
        from koder_agent.harness.auth.vault_commands import _mcp_migration_identity
        from koder_agent.mcp.oauth import OAuthVaultRequiredError, _require_legacy_cache

        fingerprint = hashlib.sha256(config.model_dump_json().encode()).hexdigest()
        if fingerprint not in (self._mcp_configs or ()):
            raise SandboxSessionError("MCP OAuth config is outside the prepared plan")
        if config.name in self._mcp_migration_pending:
            return True
        if self.mcp_oauth_consumer(config) is not None:
            return False
        identity = await run_sync_owned(_mcp_migration_identity, config.name, configs=[config])
        try:
            await run_sync_owned(_require_legacy_cache, identity)
        except OAuthVaultRequiredError:
            return True
        return False

    async def bind_mcp_oauth(self, name, *, reauthorize=False):
        async with self._mcp_oauth_lock:
            return await self._bind_mcp_oauth(name, reauthorize=reauthorize)

    async def prepare_legacy_mcp(self, config):
        """Own legacy credential use before any header or connection is constructed."""
        import weakref

        from koder_agent.harness.auth.vault_commands import _mcp_migration_identity
        from koder_agent.mcp.legacy_consumers import LegacyMCPUse
        from koder_agent.mcp.oauth import OAuthVaultRequiredError
        from koder_agent.mcp.sandbox import MCPOAuthRequiredError
        from koder_agent.mcp.server_config import MCPServerType

        if (
            self.control is None
            or not config.oauth
            or config.transport_type not in {MCPServerType.HTTP, MCPServerType.SSE}
            or self.mcp_oauth_consumer(config) is not None
        ):
            return None
        async with self._legacy_mcp_lock:
            if config.name in self._mcp_migration_pending:
                raise MCPOAuthRequiredError("MCP credential requires an explicit Vault bind")
            existing = self._legacy_mcp_uses.get(config.name)
            if existing is not None:
                existing.require_current()
                return existing
            identity = await run_sync_owned(_mcp_migration_identity, config.name, configs=[config])
            reference = weakref.ref(self)
            name = config.name

            async def retire():
                runtime = reference()
                if runtime is None:
                    raise SandboxSessionError("Legacy MCP cleanup owner is unavailable")
                runtime._mcp_migration_pending.add(name)
                closing = [
                    (owner, owner.begin_oauth_migration(runtime, name))
                    for owner in tuple(runtime._mcp_owners)
                    if name in owner.server_names and not owner.is_closed
                ]
                for owner, constructing in closing:
                    await owner.wait_oauth_migration(name, constructing)

            use = LegacyMCPUse(identity, self.control, retire)
            try:
                await use.acquire()
            except OAuthVaultRequiredError as error:
                self._mcp_migration_pending.add(name)
                raise MCPOAuthRequiredError(
                    "MCP credential requires an explicit Vault bind"
                ) from error
            self._legacy_mcp_uses[name] = use
            return use

    def legacy_mcp_guard(self, config):
        use = self._legacy_mcp_uses.get(config.name)
        if use is not None:
            use.require_current()
        return use

    async def migrate_mcp_oauth(self, name):
        """Retire this workspace's selected connections before publishing its route."""
        from koder_agent.harness.auth.vault_commands import _mcp_migration_identity, migrate_mcp

        async with self._mcp_oauth_lock:
            configs = [config for config in self._mcp_configurations if config.name == name]
            if len(configs) != 1:
                raise ValueError("Select one exact MCP server name from this prepared workspace")
            if self.control is None or self.closed:
                raise SandboxSessionError("MCP OAuth migration requires a prepared workspace")
            if not self.control_runtime.vault.is_unlocked:
                raise SandboxSessionError("Unlock the selected Vault before MCP OAuth migration")
            control = self.control
            admission = control.capture()
            await self.check_policy()
            control.recheck(admission)
            await run_sync_owned(_mcp_migration_identity, name, configs=configs)
            control.recheck(admission)
            self._mcp_migration_pending.add(name)
            owners = [owner for owner in self._mcp_owners if name in owner.server_names]
            closing = [(owner, owner.begin_oauth_migration(self, name)) for owner in owners]
            async with asyncio.timeout(control.limits.command_timeout_seconds):
                if self._mcp_auth is not None:
                    await self._mcp_auth.retire_config(configs[0])
                for owner, connecting in closing:
                    await owner.wait_oauth_migration(name, connecting)
                    control.recheck(admission)
                result = await migrate_mcp(self.control_runtime.vault, name, configs=configs)
                control.recheck(admission)
            return result

    async def _bind_mcp_oauth(self, name, *, reauthorize=False):
        """Approve and reconnect only this prepared server in its existing owners."""
        from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError

        from .mcp_auth import MCPWorkspaceAuth

        if self.control is None or self.closed:
            raise SandboxSessionError("MCP OAuth binding requires a prepared version 1 workspace")
        configs = [config for config in self._mcp_configurations if config.name == name]
        if len(configs) != 1:
            raise ValueError("Select one exact MCP server name from this prepared workspace")
        owners = [owner for owner in self._mcp_owners if name in owner.server_names]
        if not owners:
            raise SandboxSessionError("Selected MCP server has no retained connection owner")
        control = self.control
        admission = control.capture()
        if control._activities:
            raise SandboxSessionError("Finish active workspace operations before binding MCP OAuth")

        def before_replace():
            if self.control is not control:
                raise SandboxSessionError("MCP workspace changed during authorization")
            control.recheck(admission)
            if control._activities:
                raise SandboxSessionError(
                    "Finish active workspace operations before binding MCP OAuth"
                )
            self.mcp_unready(name)
            self._mcp_migration_pending.discard(name)

        if self._mcp_auth is None:
            self._mcp_auth = MCPWorkspaceAuth(self)
        scope = await self._mcp_auth.bind(
            configs[0], before_replace=before_replace, reauthorize=reauthorize
        )
        consumer = self.mcp_oauth_consumer(configs[0])
        try:
            if consumer is None:
                raise MCPOAuthConsumerDeniedError("MCP OAuth binding was revoked")
            for owner in owners:
                await owner.restore_authorized_server(self, name, mark_ready=False)
                control.recheck(admission)
            await self.mcp_ready(name)
            control.recheck(admission)
            if self.mcp_oauth_consumer(configs[0]) is not consumer:
                raise MCPOAuthConsumerDeniedError("MCP OAuth changed before binding completed")
        except BaseException:
            self.mcp_unready(name)
            raise
        return scope

    def register_mcp_servers(self, owner):
        key = id(owner)
        if key in self._mcp_owner_controls:
            if self._mcp_owner_controls[key] is not self.control:
                raise ValueError("MCP owner cannot move to another workspace generation")
            return
        self._mcp_owner_controls[key] = self.control
        self._mcp_owners.append(owner)
        if self.control is not None:
            self.control.consumers_closed = False

    async def unregister_mcp_servers(self, owner):
        key = id(owner)
        if key not in self._mcp_owner_controls:
            return
        if not owner.is_closed:
            raise SandboxSessionError("MCP owner has not completed cleanup")
        control = self._mcp_owner_controls[key]
        if control is not None and all(
            existing.is_closed
            for existing in self._mcp_owners
            if self._mcp_owner_controls[id(existing)] is control
        ):
            await control.confirm_consumers_closed()
        self._mcp_owners = [existing for existing in self._mcp_owners if existing is not owner]
        self._mcp_owner_controls.pop(key, None)

    @property
    def authority_source_keys(self):
        return tuple(self._authority_sources)

    def bind_authority(self, parent=None, *, bounds=(), source_keys=(), key=None):
        if len(bounds) != len(source_keys):
            raise ValueError("authority source keys must identify every bound plan")
        if self.policy.enhancement is None:
            if bounds or parent is not None and parent.policy.enhancement is not None:
                raise PermissionError(
                    "an enabled sandbox cannot delegate to an unbounded local child"
                )
            return
        if parent is self:
            raise ValueError("sandbox cannot be its own authority parent")
        ancestor = parent
        while ancestor is not None:
            if ancestor is self:
                raise ValueError("sandbox authority parent cycle")
            ancestor = ancestor.authority_parent
        if self.control is not None and (parent is not self.authority_parent or bounds):
            raise SandboxSessionError("bind sandbox authority before preparing compute or MCP")
        if self.authority_parent is not None:
            self.authority_parent.authority_children.discard(self)
        self.authority_parent = parent
        if parent is not None:
            parent.authority_children.add(self)
        if parent is not None and parent.policy.enhancement is not None:
            self.control_runtime = parent.control_runtime
            self._owns_control_runtime = False
        if key is not None:
            self.authority_key = key
        self._authority_sources.update(zip(source_keys, bounds, strict=True))

    def _declared_execution_plan(self, *, policy=None, prepared_plan=None):
        from .authority import BaseAuthorityPolicy
        from .backend_control import prepare_backend_plan

        policy = self.policy if policy is None else policy
        if prepared_plan is None:
            plan, _adapter = prepare_backend_plan(policy, self.state)
        else:
            plan = prepared_plan
        plan = replace(
            plan,
            base_policy=BaseAuthorityPolicy.capture(
                policy,
                origin=self.origin,
                settings_origin=self.settings_origin,
                allowed_tools=self.allowed,
            ),
        )
        if self._mcp_configs:
            plan = replace(
                plan,
                policy_digest=hashlib.sha256(
                    (plan.policy_digest + ":" + ":".join(self._mcp_configs)).encode()
                ).hexdigest(),
                required_mcp=self._required_mcp,
            )
        return plan

    def _delegation_sources(self):
        inherited = (
            self.authority_parent._delegation_sources() if self.authority_parent is not None else {}
        )
        return {
            **inherited,
            **self._authority_sources,
            self.authority_key: self._declared_execution_plan(),
        }

    async def restrict_handoff(self, source, *, admission=None):
        if source is None or source.policy.enhancement is None:
            return
        if self.policy.enhancement is None:
            raise PermissionError("sandbox handoff cannot escape to an unbounded local target")
        await source.prepare()
        source_admission = admission or source.control.capture()
        source.control.recheck(source_admission)
        additions = source._delegation_sources()
        additions.pop(self.authority_key, None)
        async with self._handoff_lock:
            source.control.recheck(source_admission)
            self._authority_sources.update(additions)
            if self.control is None:
                return
            from .authority import constrain_plan

            plan = constrain_plan(
                self.execution_plan,
                parent=self.authority_parent.control if self.authority_parent is not None else None,
                bounds=tuple(self._authority_sources.values()),
            )
            if plan == self.execution_plan and not self.control.lock_reasons:
                return
            await self._replace_authority(plan, source, source_admission)

    async def refresh_parent_authority(self, *, restart_auth=None):
        if (
            self.control is None
            or self.authority_parent is None
            or self.control.lock_reasons != {"ancestor_revoked"}
        ):
            return
        from .authority import constrain_plan

        parent = self.authority_parent
        await parent.prepare()
        admission = parent.control.capture()
        async with self._handoff_lock:
            parent.control.recheck(admission)
            plan = constrain_plan(self.execution_plan, parent=parent.control)
            await self._replace_authority(plan, parent, admission, restart_auth=restart_auth)

    async def _replace_authority(self, plan, source, source_admission, *, restart_auth=None):
        async def restart_consumers():
            self.execution_plan = self.control.plan
            if self.prepared is not None:
                self.prepared.input_budget.limits = self.control.limits.inputs
            self.phase_access = None
            await self._prepare_phase_access()
            if restart_auth is not None:
                await restart_auth()
            for owner in tuple(self._mcp_owners):
                if owner.is_closed:
                    await self.unregister_mcp_servers(owner)
                    continue
                await owner.reinitialize(self)

        try:
            await self.control.rebind_authority(
                plan,
                quiesce=self._quiesce_authority_tree,
                apply_limits=self.backend_control.apply_limits,
                start_consumers=restart_consumers,
                validate_source=lambda: source.control.recheck_handoff_source(
                    source_admission, self.control
                ),
            )
            self.execution_plan = self.control.plan
            await self._save_record("active")
        except BaseException:
            await self.control.emergency_stop("handoff_authority_unconfirmed")
            raise

    async def _quiesce_authority_tree(self):
        from .control import Phase

        work = []
        remaining = [self]
        while remaining:
            runtime = remaining.pop()
            remaining.extend(runtime.authority_children)
            if (
                runtime.workspace is not None
                and runtime.control is not None
                and runtime.control.phase not in {Phase.CLOSING, Phase.CLOSED}
            ):
                work.append(runtime.backend_control.seal(runtime.workspace))
        await asyncio.gather(*work)

    async def package_path(self, package_id):
        packages = getattr(self, "capability_packages", None)
        if packages is None:
            raise SandboxSessionError("workspace MCP requires a materialized capability package")
        return await packages.path_for(package_id)

    def mcp_package_unavailable(self, config):
        execution = config.execution
        if execution is None or execution.location != "workspace":
            return False
        packages = self.capability_packages
        package = packages.packages.get(execution.package)
        return package is None or packages.unavailable(package)

    def _content_refresh_options(self):
        from .control import WorkspaceIdentity

        old = (self.recovery_record or {}).get("control") or {}
        return {
            "files": self.files,
            "owner": self.control,
            "authorize_host": self._read_source,
            "authorize_transfer": self._authorize_input_transfer,
            "persist": self._save_content_record,
            "backend": self.backend_control,
            "recovery_identity": WorkspaceIdentity(**old["identity"])
            if old.get("identity")
            else None,
            "read_bounded": partial(self.backend_control.read_bounded, self.workspace)
            if isinstance(self.backend_control, BoundedFileReader)
            else None,
        }

    def _has_unresolved_content(self):
        from .git_refresh import has_unresolved_git_fetches
        from .setup_fetch import has_unresolved_fetches

        if self.files is not None and has_unresolved_git_fetches(
            self.files.content.package_refreshes
        ):
            return True
        if self.files is not None and has_unresolved_fetches(self.files.content.fetches):
            return True
        if self.files is not None and any(
            batch.get("git_apply", {}).get("status") == "applying"
            or batch.get("source_update") is not None
            and batch["source_update"]["status"] != "complete"
            for batch in self.files.content.package_refreshes
        ):
            return True
        if self.files is not None and any(
            item["status"] != "complete" for item in self.files.content.package_preparations
        ):
            return True
        if self.files is not None and any(
            item["status"] in {"intent", "unknown", "staging"}
            for batch in (*self.files.content.refreshes, *self.files.content.package_refreshes)
            for item in batch["items"]
        ):
            return True
        return self.capability_packages is not None and any(
            package.record
            and (
                package.record.get("refresh_intents")
                or package.record.get("pending_preparation")
                or package.record.get("pending_declaration")
            )
            for package in self.capability_packages.packages.values()
        )

    async def refresh_inputs(self, paths=None, *, batch_id=None, reconcile=False):
        from .input_refresh import InputRefresh

        async def operation(recheck):
            service = InputRefresh(
                **self._content_refresh_options(),
                data_root=self.data_root / "input-refresh",
                authorize_workspace=self._authorize_operation,
                excludes=tuple(self.policy.raw.get("exclude", DEFAULT_EXCLUDES)),
            )
            if batch_id is not None:
                action = service.reconcile if reconcile else service.apply
                return await action(batch_id, recheck=recheck)
            return await service.refresh(paths, recheck=recheck)

        return await self._update_content_owned(operation, reconcile=reconcile)

    async def refresh_packages(self, package_ids=None, *, batch_id=None, reconcile=False):
        from .package_refresh_runtime import PackageRefreshOperation

        update = PackageRefreshOperation(self, package_ids, batch_id=batch_id, reconcile=reconcile)
        recovering = (
            reconcile
            or batch_id is not None
            and any(
                batch["id"] == batch_id and batch.get("git_apply", {}).get("status") == "applying"
                for batch in self.files.content.package_refreshes
            )
        )
        return await self._update_content_owned(
            update.run, reconcile=recovering, after_update=update.refresh_skills
        )

    async def maintain(self, argv=None, *, timeout=None, bootstrap_step=None):
        from .maintenance import maintain_workspace

        return await maintain_workspace(self, argv, timeout=timeout, bootstrap_step=bootstrap_step)

    async def reload_configuration(self, argv=None, *, timeout=None, bootstrap_step=None):
        from .configuration_update import ConfigurationUpdate
        from .maintenance import maintain_workspace

        update = await ConfigurationUpdate.resolve(self)
        return await maintain_workspace(
            self,
            argv,
            timeout=timeout,
            bootstrap_step=bootstrap_step,
            configuration_update=update,
        )

    async def prepare_packages(self, batch_id, package_ids, *, timeout=None):
        from .git_preparation import GitPreparationOperation
        from .git_refresh import GitCandidateFetch
        from .maintenance import maintain_workspace
        from .package_preparation import PackagePreparationOperation

        if self.control is None or self.workspace is None or self.backend_control is None:
            raise SandboxSessionError("Package preparation requires a prepared version 1 workspace")
        preparation = PackagePreparationOperation(self, batch_id, package_ids, timeout=timeout)
        batch = next(
            (item for item in self.files.content.package_refreshes if item["id"] == batch_id), None
        )
        if batch is not None and batch.get("git_fetch", {}).get("status") == "ready":
            preparation = GitPreparationOperation(self, batch_id, package_ids, timeout=timeout)
            preparation._service()._batch(batch_id)
        elif batch is not None and any(
            batch["packages"].get(package_id, {}).get("reason") == "source_fetch_requires_NEXT03"
            for package_id in package_ids
        ):
            preparation = GitCandidateFetch(self, batch_id, package_ids, timeout=timeout)
        return await maintain_workspace(self, package_preparation=preparation)

    def _active_authority_tree(self):
        from .control import Phase

        active, pending = [], [self]
        while pending:
            runtime = pending.pop(0)
            pending.extend(sorted(runtime.authority_children, key=lambda item: item.node_id))
            if runtime.control is not None and runtime.control.phase != Phase.CLOSED:
                active.append(runtime)
        return active

    async def _update_content_owned(self, operation, *, reconcile=False, after_update=None):
        """Refresh an existing workspace at a verified, bounded quiescent point."""
        from .auth_runtime import AuthTransitionBatch
        from .control import Phase

        if self.control is None or self.files is None or self.backend_control is None:
            raise SandboxSessionError("input refresh requires a prepared version 1 workspace")
        await self.check_policy()

        affected = self._active_authority_tree()
        auth = AuthTransitionBatch(affected, "content")

        def preflight():
            if self._active_authority_tree() != affected:
                raise SandboxSessionError("workspace descendants changed before input refresh")
            for runtime in affected:
                content_locks = {"input_refresh_unconfirmed", "content_update_unconfirmed"}
                recoverable = (
                    reconcile
                    and runtime.control.phase == Phase.LOCKED
                    and (
                        runtime is self
                        and not runtime.control.lock_reasons - content_locks
                        or runtime is not self
                        and runtime.control.lock_reasons == {"ancestor_revoked"}
                    )
                    and runtime.control.deadline_reason() is None
                    and runtime.control.audit.available
                )
                if not recoverable:
                    runtime.control.require_content_update()
                if (
                    runtime.control._activities
                    or runtime.pending_run is not None
                    or runtime.memory is not None
                    and runtime.memory.pending_run is not None
                ):
                    raise SandboxSessionError(
                        "finish active or paused work before refreshing inputs"
                    )
            auth.check()

        preflight()
        revisions = {runtime: runtime.control.credential_revisions for runtime in affected}

        async def quiesce():
            for runtime in affected:
                for owner in tuple(runtime._mcp_owners):
                    await owner.suspend_for_workspace(runtime)
                await runtime.backend_control.seal(runtime.workspace)
            await auth.wait()

        async def restart():
            from koder_agent.auth.vault import SecretRef

            for runtime in affected:
                if revisions[runtime]:
                    await runtime.control_runtime.vault.check_revisions(
                        tuple(
                            (SecretRef.from_uri(uri), revision)
                            for uri, revision in revisions[runtime]
                        )
                    )
            self.phase_access = None
            await self._prepare_phase_access()
            await auth.finish(self)
            for owner in tuple(self._mcp_owners):
                await owner.reinitialize(self)
            for runtime in affected[1:]:
                await runtime.refresh_parent_authority(restart_auth=partial(auth.finish, runtime))

        async def update(recheck):
            from koder_agent.tools.permission_context import (
                _ALLOW_ALWAYS_RESULTS,
                _ALLOW_ONCE_RESULTS,
                _ALLOW_SESSION_RESULTS,
            )

            context = get_tool_permission_context()
            granted = set()

            async def approve_once(tool, arguments, decision):
                key = (tool, json.dumps(arguments, sort_keys=True))
                if key in granted:
                    return True
                verdict = await context.approver(tool, arguments, decision)
                if verdict in (
                    _ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS
                ):
                    granted.add(key)
                return verdict

            permission_token = (
                set_tool_permission_context(
                    context.permission_service,
                    approver=approve_once,
                    denied_tools=context.denied_tools,
                    hook_cwd=context.hook_cwd,
                )
                if context is not None and context.approver is not None
                else None
            )
            token = self._operation_check.set(recheck)
            try:
                result = await operation(recheck)
                if self._has_unresolved_content():
                    self.control.revoke_access("input_refresh_unconfirmed")
                    raise SandboxSessionError("input refresh still has unconfirmed writes")
                if after_update is not None:
                    try:
                        await after_update(result, recheck)
                        recheck()
                        await self._save_content_record()
                        recheck()
                    except BaseException:
                        self.control.revoke_access("input_refresh_unconfirmed")
                        raise
                return result
            finally:
                self._operation_check.reset(token)
                if permission_token is not None:
                    reset_tool_permission_context(permission_token)

        try:
            result = await self.control.update_content(
                preflight=preflight,
                quiesce=quiesce,
                update=update,
                start_consumers=restart,
                recovering=reconcile,
                capture_consumers=auth.capture
                if all(runtime.control.phase == Phase.RUN for runtime in affected)
                and auth.attributes
                else None,
            )
        finally:
            await auth.abort_unfinished()
        await self._save_record("active")
        return result

    async def _authorize_input_transfer(self, details):
        from koder_agent.harness.permissions.results import PermissionEvaluationResult
        from koder_agent.tools.permission_context import (
            _ALLOW_ALWAYS_RESULTS,
            _ALLOW_ONCE_RESULTS,
            _ALLOW_SESSION_RESULTS,
            _ask_once_only,
        )

        context = get_tool_permission_context()
        if context is None or context.approver is None:
            return False
        tool = "sandbox_input_refresh"
        if tool in context.denied_tools:
            raise PermissionError(context.denied_tools[tool])
        if context.permission_service is not None:
            decision = await context.permission_service.evaluate_tool_call_async(tool, details)
            if not decision.allowed and not decision.requires_approval:
                raise PermissionError(decision.reason)
        decision = PermissionEvaluationResult.approval_required(
            tool_name=tool,
            reason=(
                "Authorize this bound host directory version in the workspace."
                if details["source"].get("kind") == "directory"
                else "Authorize deleting this workspace file because its bound host source is absent."
                if details["source"]["sha256"] is None
                else "Authorize this exact host file version to enter this workspace/backend."
            ),
        )
        verdict = await _ask_once_only(context.approver, tool, details, decision)
        return verdict in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS)

    async def materialize_mcp_result(self, server_name, tool_name, result, *, admission, call_id):
        from .artifacts import MCPArtifactStore

        if self.control is None or self.files is None:
            raise SandboxSessionError("MCP artifacts require a prepared, controlled workspace")
        if self._mcp_artifacts is None:
            self._mcp_artifacts = MCPArtifactStore(
                files=self.files,
                owner=self.control,
                data_root=self.data_root / "mcp-artifacts",
                authorize=self._authorize_mcp_artifact,
                user=self.run_as,
                input_budget=self.prepared.input_budget,
            )
        return await self._mcp_artifacts.materialize(
            server_name, tool_name, result, admission=admission, call_id=call_id
        )

    def output_artifacts(self, *, generation=None):
        """Return the artifact service for this exact prepared workspace owner."""
        from .output_artifacts import OutputArtifacts

        if self.control is None or self.files is None:
            raise SandboxSessionError("output artifacts require a prepared version 1 workspace")
        if generation is not None and generation != self.control.identity.generation:
            from .control import WorkspaceIdentity

            identities = {
                WorkspaceIdentity(**record["identity"])
                for record in self.files.content.outputs
                if record["identity"]["generation"] == generation
                and record["identity"]["session_id"] == self.history.session_id
                and record["identity"]["node_id"] == self.node_id
            }
            if len(identities) != 1:
                raise PermissionError(
                    "output generation is unknown or belongs to another workspace"
                )
            return OutputArtifacts(
                files=self.files,
                owner=self.control,
                source_identity=identities.pop(),
                data_root=self.data_root / "output-artifacts",
                authorize=partial(self._authorize_output_artifact, self.control),
                persist=self._save_output_content,
                validate_transfer=partial(self._validate_output_transfer, self.control),
            )
        if self._output_artifacts is None:
            self._output_artifacts = OutputArtifacts(
                files=self.files,
                owner=self.control,
                data_root=self.data_root / "output-artifacts",
                authorize=partial(self._authorize_output_artifact, self.control),
                persist=self._save_output_content,
                validate_transfer=partial(self._validate_output_transfer, self.control),
                read_bounded=partial(self.backend_control.read_bounded, self.workspace)
                if isinstance(self.backend_control, BoundedFileReader)
                else None,
            )
        if self._output_artifacts.owner is not self.control:
            raise SandboxSessionError("output artifacts belong to a retired workspace owner")
        return self._output_artifacts

    def file_bridge(self):
        from .file_bridge import MCPFileBridge
        from .mcp_file_bridge import authorize_bridge

        if self.control is None or self.files is None:
            raise SandboxSessionError("MCP file bridge requires a prepared version 1 workspace")
        if self._file_bridge is None:
            self._file_bridge = MCPFileBridge(self, partial(authorize_bridge, self))
        if self._file_bridge.owner is not self.control:
            raise SandboxSessionError("MCP file bridge belongs to a retired workspace")
        return self._file_bridge

    def _output_access_request(self, operation, details):
        path = details["path"]
        if operation == "transfer":
            source = details["source"]
            path = next(
                record["path"]
                for record in self.files.content.outputs
                if record["id"] == source["id"] and record["identity"] == source["identity"]
            )
        return ("write_file" if operation == "receive" else "read_file"), {"path": path}

    async def _validate_output_access(self, owner, operation, details):
        if self.control is not owner:
            raise PermissionError("output artifact owner changed during authorization")
        permission, arguments = self._output_access_request(operation, details)
        await self._authorize_operation(permission, arguments, recheck_only=True)
        context = get_tool_permission_context()
        if context is None:
            raise PermissionError("output artifact requires its current permission context")
        tool = f"sandbox_artifact_{'save' if operation in {'queue_save', 'save_pending'} else operation}"
        if tool in context.denied_tools:
            raise PermissionError(context.denied_tools[tool])
        if context.permission_service is not None:
            decision = await context.permission_service.evaluate_tool_call_async(tool, details)
            if not decision.allowed and not decision.requires_approval:
                raise PermissionError(decision.reason)
        if self.control is not owner:
            raise PermissionError("output artifact owner changed during authorization")

    async def _validate_output_transfer(self, owner, details):
        await self._validate_output_access(owner, "transfer", details)

    async def _authorize_output_artifact(self, owner, operation, details):
        from koder_agent.harness.permissions.results import PermissionEvaluationResult
        from koder_agent.tools.permission_context import (
            _ALLOW_ALWAYS_RESULTS,
            _ALLOW_ONCE_RESULTS,
            _ALLOW_SESSION_RESULTS,
            _ask_once_only,
        )

        from .control import Phase

        if self.control is not owner:
            raise PermissionError("output artifact request belongs to a retired workspace owner")
        if operation == "list":
            return True
        if operation != "capture":
            permission, arguments = self._output_access_request(operation, details)
            if owner.phase == Phase.CLOSED and operation in {"read_saved", "reconcile", "transfer"}:
                # This checks existing file/tool/plan authority for host-owned bytes.
                # No compute session or CLOSED admission is reopened.
                await self._authorize_operation(permission, arguments)
            else:
                await self._authorize(permission, arguments)
        context = get_tool_permission_context()
        if context is None or (operation != "save_pending" and context.approver is None):
            return False
        tool = f"sandbox_artifact_{'save' if operation in {'queue_save', 'save_pending'} else operation}"
        if tool in context.denied_tools:
            raise PermissionError(context.denied_tools[tool])
        if context.permission_service is not None:
            decision = await context.permission_service.evaluate_tool_call_async(tool, details)
            if not decision.allowed and not decision.requires_approval:
                raise PermissionError(decision.reason)
        if operation == "save_pending":
            return True
        decision = PermissionEvaluationResult.approval_required(
            tool_name=tool,
            reason=(
                "Authorize this exact output content version and its managed storage operation. "
                "This does not export to the original host project."
            ),
        )
        verdict = await _ask_once_only(
            context.approver, tool, {**details, "operation": operation}, decision
        )
        approved = verdict in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS)
        if approved:
            await self._validate_output_access(owner, operation, details)
        if self.control is not owner:
            raise PermissionError("output artifact owner changed during authorization")
        return approved

    async def _save_output_content(self):
        """Persist output receipts without reopening an already closed workspace."""
        if not self.closed:
            await self._save_content_record()
            return
        async with self._record_lock:
            local = deepcopy(self.files.content.outputs)

            def update(record):
                self._validate_state_owner(record)
                record["content"]["outputs"] = _merge_output_records(
                    self._outputs_before, local, record["content"].get("outputs", [])
                )
                return record

            saved = await run_sync_owned(update_workspace_state, self.data_root, update)
            self._accept_output_state(saved, local)

    async def _authorize_mcp_artifact(
        self, server_name, tool_name, admission, call_id, *, transfer
    ):
        self.control.recheck(admission)
        if server_name not in self._mcp_server_names or not tool_name:
            raise PermissionError("MCP result source is outside this workspace plan")
        if (
            not isinstance(call_id, str)
            or len(call_id) != 32
            or any(c not in "0123456789abcdef" for c in call_id)
        ):
            raise PermissionError("MCP artifact requires its host-issued call identity")
        if server_name not in self._mcp_workspace_sources:
            from koder_agent.harness.permissions.results import PermissionEvaluationResult
            from koder_agent.tools.permission_context import (
                _ALLOW_ALWAYS_RESULTS,
                _ALLOW_ONCE_RESULTS,
                _ALLOW_SESSION_RESULTS,
                _ask_once_only,
                get_tool_permission_context,
            )

            context = get_tool_permission_context()
            if context is None or context.approver is None:
                return False
            decision = PermissionEvaluationResult.approval_required(
                tool_name="mcp_artifact_transfer",
                reason="The MCP call completed. Allow its returned content to enter this sandbox workspace/backend?",
            )
            verdict = await _ask_once_only(
                context.approver,
                "mcp_artifact_transfer",
                {
                    "source": {"server": server_name, "tool": tool_name},
                    "destination": transfer,
                    "workspace_generation": self.control.identity.generation,
                },
                decision,
            )
            self.control.recheck(admission)
            return verdict in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS)
        return True

    async def phase_environment(self):
        from urllib.parse import quote, urlsplit, urlunsplit

        from .control import Phase

        if self.control is None:
            return {}
        self.control.capture(setup=self.control.phase == Phase.SETUP)
        if self.phase_access is None:
            return {}
        self.control.recheck(self.phase_access.admission)
        values = dict(self.phase_access.env)
        if self.proxy is not None:
            endpoint = urlsplit(await self.proxy.start())
            if self._relay is not None:
                # The guest reaches the host proxy only through its loopback relay.
                endpoint = urlsplit(await self._relay.url())
            self.control.recheck(self.phase_access.admission)
            auth = (
                quote(self.phase_access.username, safe="")
                + ":"
                + quote(self.phase_access.password, safe="")
            )
            url = urlunsplit((endpoint.scheme, auth + "@" + endpoint.netloc, "", "", ""))
            values.update(build_forced_proxy_environment(url))
            values.update(self.backend_control.client_environment)
            configured = self.control.plan.config.network.gateway_rules
            if configured:
                network = self.control.plan.config.network
                stage = network.setup if self.control.phase == Phase.SETUP else network.run
                routes = {}
                for rule in stage.rules:
                    if stage.mode != "disabled" and rule.id in configured:
                        access = await self.proxy.bind_rule(self.control, rule.id)
                        self.control.recheck(self.phase_access.admission)
                        routes[rule.id] = {
                            "base_url": access.base_url,
                            "headers": access.headers,
                        }
                values["KODER_GATEWAY_ROUTES"] = json.dumps(routes, separators=(",", ":"))
        return values

    async def workload_environment(self, overrides=None):
        """Compose explicit workload values without exposing them to SDK helpers."""
        values = dict(self.backend_control.workload_environment) if self.backend_control else {}
        values.update(await run_sync_owned(load_session_env, self.history.session_id))
        values.update(overrides or {})
        if self.control is not None and not self._closing_compute.get():
            phase = await self.phase_environment()
            if set(values).intersection(phase):
                raise ValueError(
                    "workload environment conflicts with managed sandbox credentials/proxy"
                )
            values.update(phase)
        return values

    async def _start_control(self, record):
        from .authority import constrain_plan
        from .backend_control import prepare_backend_plan
        from .control import WorkspaceControl, WorkspaceIdentity

        parent = self.authority_parent
        if parent is not None and parent.policy.enhancement is not None:
            await parent.prepare()
        parent_control = parent.control if parent is not None else None
        prepared = constrain_plan(
            self._declared_execution_plan(),
            parent=parent_control,
            bounds=tuple(self._authority_sources.values()),
        )
        self.execution_plan, self.backend_control = prepare_backend_plan(
            self.policy, self.state, prepared_plan=prepared
        )
        runtime = self.control_runtime
        config = self.execution_plan.config
        identity = WorkspaceIdentity(
            runtime.runtime_id, self.history.session_id, self.node_id, uuid.uuid4().hex
        )
        self.control = WorkspaceControl(
            identity,
            self.execution_plan,
            audit=runtime.audit_for(config.audit),
            persist=self._save_control,
            terminate=partial(self._terminate_compute, generation=identity.generation),
            parent=parent_control,
        )
        self.backend_control.bind_control(self.control)
        runtime.register(self.control)
        if record is not None:
            await self.backend_control.prepare_recovery(
                record, data_root=self.data_root, allocations=self.allocation_records
            )
        recovery = None
        if record is not None:
            descriptor = record["sandbox_state"].get("snapshot", {})
            metadata = record.get("snapshots", {}).get(descriptor.get("id"), {})
            if not metadata.get("control_sealed"):
                raise SandboxSessionError("snapshot has no confirmed sandbox preparation receipt")
            try:
                recovery = json.loads((self.data_root / "control.json").read_text())
            except (OSError, ValueError):
                raise SandboxSessionError(
                    "sandbox control recovery record is unavailable"
                ) from None
        await self.control.begin_start(recovery=recovery)
        if config.credentials:
            from koder_agent.auth.vault import SecretRef, UnlockSource, VaultLockedError

            from .credential_approval import authorize_credential_scope

            await authorize_credential_scope(self)
            self.control.require_initializing()
            if not runtime.vault.is_unlocked:
                if not runtime.vault.path.is_file():
                    raise VaultLockedError(
                        "initialize the configured Vault before starting sandbox"
                    )
                await runtime.vault.unlock(UnlockSource.keychain())
                self.control.require_initializing()
            for binding in config.credentials:
                await runtime.vault.get(SecretRef.from_uri(binding.secret_ref))
                self.control.require_initializing()

    async def _save_control(self, record):
        from .recovery import persist_control_allocation

        identity = record["identity"]
        generation = identity["generation"]
        allocation = self._allocation_receipts.get(generation)
        if allocation is None:
            allocation = {
                "version": 1,
                "generation": generation,
                "backend": self.state.backend,
                "origin": str(self.origin),
                "settings_origin": str(self.settings_origin),
                "session_id": identity["session_id"],
                "root_session_id": self.root_session_id,
                "node_id": identity["node_id"],
                "runtime_id": identity["runtime_id"],
                "data_root": str(self.data_root),
                "policy_digest": record["policy_digest"],
                "request_state": "intent",
                "creation_settled": True,
                "cleanup_requested": False,
                "backend_context": {},
                "resource_ids": {},
                "stop_result": None,
            }
            self._allocation_adapters[generation] = self.backend_control
        allocation = deepcopy(allocation)
        adapter = self._allocation_adapters.get(generation)
        if adapter is not None:
            resources = adapter.allocation_identity()
            if resources and allocation["request_state"] != "deleted":
                allocation["resource_ids"].update(resources)
                allocation["backend_context"] = adapter.allocation_context_hint()
                allocation["creation_settled"] = True
                allocation["request_state"] = "acquired"
        stop = record.get("stop_result")
        if stop is not None:
            allocation["cleanup_requested"] = True
            allocation["stop_result"] = stop
            allocation["request_state"] = (
                "deleted"
                if stop["status"] == "confirmed-deleted" and allocation["creation_settled"]
                else "unconfirmed"
            )
        control = {
            **record,
            **{
                key: allocation[key]
                for key in (
                    "backend",
                    "origin",
                    "settings_origin",
                    "session_id",
                    "root_session_id",
                    "node_id",
                )
            },
        }
        initial = generation not in self._published_control_generations
        stored = await run_sync_owned(
            persist_control_allocation,
            self.data_root,
            control=control,
            allocation=allocation,
            initial=initial,
            expected_generation=self._expected_control_generation,
        )
        self._allocation_receipts[generation] = stored
        self._published_control_generations.add(generation)
        if initial:
            self._expected_control_generation = generation
        if adapter is not None:
            await adapter.control_updated(record)
        if stored["request_state"] == "deleted" and stored["creation_settled"]:
            self._allocation_adapters.pop(generation, None)

    def allocation_scope(self, *, all_nodes=False):
        scope = {"settings_origin": self.settings_origin, "root_session_id": self.root_session_id}
        if not all_nodes:
            scope.update(session_id=self.history.session_id, node_id=self.node_id)
        return scope

    async def _refresh_allocations(self):
        from .recovery import allocation_blocker, load_allocations

        self.allocation_records = await run_sync_owned(load_allocations, **self.allocation_scope())
        self.allocation_issue = await run_sync_owned(
            allocation_blocker,
            self.data_root,
            origin=self.origin,
            session_id=self.history.session_id,
            node_id=self.node_id,
            records=self.allocation_records,
            sdk_record=self.recovery_record,
        )
        if self.allocation_issue:
            self.status = "allocation-unconfirmed"

    async def _mark_allocation_requested(self):
        if self.control is None:
            return
        from .recovery import save_allocation

        generation = self.control.identity.generation
        record = deepcopy(self._allocation_receipts[generation])
        record["backend_context"] = await self.backend_control.allocation_context()
        record.update(request_state="requesting", creation_settled=False)
        record = await run_sync_owned(save_allocation, record)
        if record["request_state"] != "requesting":
            raise SandboxSessionError("allocation generation was retired before compute creation")
        self._allocation_receipts[generation] = record

    async def _record_allocation_failure(self):
        if self.control is None or self.backend_control is None:
            return
        from .recovery import save_allocation

        generation = self.control.identity.generation
        record = self._allocation_receipts.get(generation)
        if record is None:
            return
        record = deepcopy(record)
        resources = self.backend_control.allocation_identity()
        if resources:
            record.update(resource_ids=resources, creation_settled=True, request_state="acquired")
            record["backend_context"] = self.backend_control.allocation_context_hint()
        elif not self.backend_control.allocation_started:
            record.update(creation_settled=True, request_state="deleted")
        else:
            record.update(creation_settled=False, request_state="unconfirmed")
        record["cleanup_requested"] = True
        stored = await run_sync_owned(save_allocation, record)
        self._allocation_receipts[generation] = stored
        if stored["request_state"] != "deleted":
            self._watch_allocations()

    async def cleanup_saved_allocations(
        self, *, requested_only=False, all_nodes=False, generation=None
    ):
        from .recovery import cleanup_allocations

        results = await cleanup_allocations(
            requested_only=requested_only,
            generation=generation,
            on_cleanup=self.control_runtime.confirm_allocation_cleanup
            if self.control_runtime is not None
            else None,
            **self.allocation_scope(all_nodes=all_nodes),
        )
        self._watch_allocations(all_nodes=all_nodes)
        if not results and self.allocation_issue:
            return [
                {
                    "generation": self._expected_control_generation,
                    "status": "unconfirmed",
                    "reason": "allocation-metadata-unavailable",
                }
            ]
        return results

    async def request_saved_allocation_cleanup(
        self, *, supersede=False, exclude_generation=None, all_nodes=False
    ):
        from .recovery import request_allocation_cleanup

        records = await run_sync_owned(
            request_allocation_cleanup,
            supersede=supersede,
            exclude_generation=exclude_generation,
            **self.allocation_scope(all_nodes=all_nodes),
        )
        if records:
            self._watch_allocations(all_nodes=all_nodes)
        return records

    def _watch_allocations(self, *, all_nodes=False):
        runtime = self.control_runtime
        if runtime is not None and runtime._close_task is None:
            runtime.watch_allocations(self.allocation_scope(all_nodes=all_nodes))

    async def authorize_allocation_replacement(self):
        """Bind an explicit recover request to the currently observed generation."""
        from .recovery import control_generation

        await self._refresh_allocations()
        self._expected_control_generation = await run_sync_owned(control_generation, self.data_root)

    async def _terminate_compute(self, *, generation=None):
        from .control import StopResult

        if generation is not None and (
            self.control is None or self.control.identity.generation != generation
        ):
            saved = self._allocation_receipts.get(generation, {}).get("stop_result")
            return (
                StopResult(**saved) if saved else StopResult("unconfirmed", "inactive-generation")
            )
        preparing, workspace, owners = self._preparing, self.workspace, tuple(self._mcp_owners)
        control = self.control
        if control is not None:
            control.consumers_closed = False
        self._closed = True
        if (
            preparing is not None
            and not preparing.done()
            and preparing is not asyncio.current_task()
        ):
            preparing.cancel()

        async def stop_compute():
            if workspace is None:
                result = StopResult("confirmed-deleted", "not-created")
            else:
                result = await workspace.emergency_stop()
            if control is not None:
                control.compute_stop_result = result
            return result

        compute, mcp = await asyncio.gather(
            stop_compute(), self._retire_mcp_owners(owners), return_exceptions=True
        )
        if control is not None and not isinstance(mcp, BaseException):
            control.consumers_closed = True
        if isinstance(compute, BaseException):
            raise compute
        if isinstance(mcp, BaseException):
            return StopResult("unconfirmed", "mcp-retirement-unconfirmed")
        return compute

    async def _prepare_phase_access(self):
        config = self.execution_plan.config
        if (
            config.credentials
            or config.network.run.mode != "disabled"
            or config.network.setup.mode != "disabled"
        ):
            self.phase_access = await self.control_runtime.egress.prepare_phase_access(self.control)
            self.control.credential_revisions = self.phase_access.credential_revisions
            await self.control._save()

    async def _run_bootstrap(self):
        from .setup_commands import run_setup_command
        from .setup_fetch import run_setup_fetch

        steps = [(None, step) for step in self.execution_plan.config.bootstrap]
        if self.capability_packages is not None:
            steps.extend(self.capability_packages.setup_steps)
        for package_id, step in steps:
            if step.kind == "command":
                exit_code = await run_setup_command(self, step, package_id=package_id)
                if exit_code:
                    raise SandboxSessionError("sandbox bootstrap command failed")
            else:
                await run_setup_fetch(self, step, package_id=package_id)

    async def execute_owned_argv(self, argv, *, timeout=30, cwd=None, tool_name="run_shell"):
        """Run a finite skill/helper command through the current workspace authority."""
        with self.operation_scope():
            from .control import Phase

            if self.workspace is None:
                raise SandboxSessionError("workspace command requires completed preparation")
            if tool_name not in {"run_shell", "run_powershell"}:
                raise ValueError("unsupported workspace command authority")
            directory = cwd or self.cwd or "."
            relative = self.files.relative(directory) if cwd else directory
            command = shlex.join(str(value) for value in argv)
            reason = SecurityGuard.validate_command(command) or self._command_policy_violation(
                command, relative
            )
            if reason:
                raise PermissionError(reason)
            await self._authorize(tool_name, {"command": command})
            admission = None
            activity = None
            if self.control is not None and not self._closing_compute.get():
                admission = self.control.capture(setup=self.control.phase == Phase.SETUP)
                activity = await self.control.begin_activity(command=True, timeout=timeout)
            session = await self.workspace.start()
            # Execute in the same root-relative directory that the policy checked.
            wrapped = f"cd -- {shlex.quote(relative)} || exit $?\nexec {command}"
            environment_file = None
            try:
                values = await self.workload_environment()
                wrapped, environment_file = await prepare_command_environment(
                    session,
                    wrapped,
                    values,
                    user=self.run_as,
                    directory=self._command_environment_directory,
                    backend=self.backend_control,
                )
                if admission is not None:
                    self.control.recheck(admission)
                self._recheck_operation()
                result = await session.exec(
                    wrapped, shell=["sh", "-c"], user=self.run_as, timeout=timeout
                )
                if admission is not None:
                    self.control.recheck(admission)
                return result
            except BaseException:
                if activity is not None:
                    await self.control.emergency_stop("command_outcome_unknown")
                raise
            finally:
                await cleanup_environment_file(
                    session, environment_file, user=self.run_as, backend=self.backend_control
                )
                if activity is not None:
                    await self.control.end_activity(activity)

    async def check_policy(self):
        current = await run_sync_owned(
            resolve_sandbox_policy,
            self.origin,
            settings_origin=self.settings_origin,
            overrides=self.settings_overrides,
        )
        if not current.enabled or sandbox_policy_digest(current) != self.digest:
            if self.control is not None:
                await self.control.lock_network("policy_changed")
            raise PermissionError(
                "sandbox settings changed; use /sandbox setup --reload for supported network/source "
                "changes, or close the workspace before starting a new configuration"
            )

    async def run_config(self, *, advance=True, checkpoint=None):
        await self.check_policy()
        await self.prepare()
        if self.control is not None:
            self.control.require_model()
            if self._turn_activity is None:
                self._turn_activity = await self.control.begin_activity()
        self.memory.bind_run_context()
        await self.compaction.refresh_pins()
        if checkpoint is not None:
            if self._checkpoint_offset is None:
                self._checkpoint_offset = max(0, self.files.checkpoint + 1 - checkpoint)
            self.files.checkpoint = checkpoint + self._checkpoint_offset
        elif advance:
            self.files.begin_turn()
        record_fast = getattr(self.backend_control, "record_fast_checkpoint", None)
        if callable(record_fast) and self.files is not None and self.files.checkpoint:
            with suppress(Exception):
                await record_fast(
                    self.workspace,
                    self.files.checkpoint,
                    self.data_root / "fast-checkpoints",
                )
        await self._save_record("active")
        return await self.model_run_config()

    async def model_run_config(self, base=None):
        if self.control is not None and not self._closing_compute.get():
            self.control.require_model()
        config = await self.workspace.run_config(base, cwd=self.cwd or None)
        return self.compaction.bind_config(config)

    async def recover(self, snapshot_id=None):
        if self.workspace is not None:
            raise SandboxSessionError(
                "a sandbox is already active; close it before recovering another state"
            )
        if self.recovery_record is None:
            raise SandboxSessionError("this conversation has no saved sandbox state")
        if snapshot_id is not None and snapshot_id not in self.snapshots:
            raise SandboxSessionError("unknown snapshot id; inspect /sandbox snapshots")
        # A file rollback cannot preserve which pending/completed tool effects exist.
        self.pending_run = None
        self.recovery_record["run_state"] = None
        self.recovery_record["memory_state"] = {}
        self.memory = None
        if snapshot_id is not None:
            from copy import deepcopy

            self.recovery_record = deepcopy(self.recovery_record)
            state = self.recovery_record["sandbox_state"]
            state["snapshot"] = self.snapshots[snapshot_id]["snapshot"]
            state["snapshot_fingerprint"] = None
            state["snapshot_fingerprint_version"] = None
        if self.control_runtime is not None:
            await self.authorize_allocation_replacement()
        self.recovery_approved = True
        self._preparing = None
        await self.prepare()

    async def snapshot(self, *, record_status="checkpoint"):
        await self.check_policy()
        await self.prepare()
        async with self.files.snapshot_scope() as revision:
            session = await self.workspace.start()
            snapshot = await self.snapshot_store.checkpoint(session)
            descriptor = snapshot.model_dump(mode="json")
            self.snapshots[snapshot.id] = {
                "snapshot": descriptor,
                "checkpoint": self.files.checkpoint,
                "content_revision": revision,
                "control_sealed": self.control._receipts_valid() if self.control else False,
            }
            self._last_snapshot = descriptor
            await self._save_record(record_status, snapshot=snapshot)
        return descriptor

    async def capture_result(self, result, *, agent):
        await self._end_turn_activity()
        if self.memory is not None:
            await self.memory.capture(result)
        interruptions = getattr(result, "interruptions", None)
        if isinstance(interruptions, list) and interruptions:
            self.pending_run = await PendingSandboxRun.capture(
                result,
                agent=agent,
                history=self.history,
                read_evidence=self.history.file_read_state.export_workspace_evidence(
                    self.files.namespace
                ),
            )
            await self.snapshot(record_status="paused")
            return self.pending_run.summary()
        if self.pending_run is not None:
            self.pending_run = None
            await self.snapshot()
        return None

    async def capture_failure(self, error, result=None):
        await self._end_turn_activity()
        if self.memory is not None and self.memory.session is not None:
            try:
                await await_owned_task(
                    asyncio.create_task(self.memory.capture_failure(error, result))
                )
            except Exception as capture_error:
                self.memory.status = "failed"
                self.memory.error = f"rollout capture: {type(capture_error).__name__}"

    async def _end_turn_activity(self):
        activity, self._turn_activity = self._turn_activity, None
        if activity is not None and self.control is not None:
            await self.control.end_activity(activity)

    async def save_run_decision(self, approval_id, approved):
        if self.pending_run is None:
            raise SandboxSessionError("this conversation has no paused sandbox run")
        self.pending_run.decide(approval_id, approved)
        await self._save_pending_metadata()

    async def _save_pending_metadata(self):
        if self.workspace is not None:
            await self._save_record(self.status)
            return
        await self._patch_recovery_metadata(
            "run_state", self.pending_run.data if self.pending_run is not None else None
        )

    async def save_memory_metadata(self):
        if self.workspace is not None:
            await self._save_record(self.status)
            return
        await self._patch_recovery_metadata("memory_state", self.memory.state())

    async def _patch_recovery_metadata(self, key, value):
        async with self._record_lock:
            if self.recovery_record is None:
                raise SandboxSessionError("sandbox recovery record is unavailable")

            def update(record):
                self._validate_state_owner(record)
                record[key] = deepcopy(value)
                return record

            self.recovery_record = await run_sync_owned(
                update_workspace_state, self.data_root, update
            )
            self._outputs_before = deepcopy(
                (self.recovery_record.get("content") or {}).get("outputs", [])
            )

    def _validate_state_owner(self, record):
        if record is None:
            raise SandboxSessionError("sandbox recovery record is unavailable")
        if record.get("origin") != str(self.origin) or record.get("session_id") != (
            self.history.session_id
        ):
            raise SandboxSessionError("workspace state belongs to another conversation")
        content = record.get("content")
        if content is not None and (
            not isinstance(content, dict)
            or content.get("owner") != str(self.data_root / "checkpoints" / "remote")
        ):
            raise SandboxSessionError("workspace state belongs to another file namespace")
        identity = (record.get("control") or {}).get("identity")
        current_identity = self.control.serialize()["identity"] if self.control else None
        if identity not in (self._state_identity, current_identity):
            raise SandboxSessionError("workspace state belongs to another generation")
        if identity is not None and (
            identity.get("session_id") != self.history.session_id
            or identity.get("node_id") != self.node_id
        ):
            raise SandboxSessionError("workspace state control belongs to another owner")

    def _accept_output_state(self, saved, submitted):
        outputs = (saved.get("content") or {}).get("outputs", [])
        if self.files is not None:
            merged_outputs = _merge_output_records(submitted, self.files.content.outputs, outputs)
            originals = {record["id"]: record for record in self.files.content.outputs}
            merged = []
            for record in merged_outputs:
                existing = originals.get(record["id"])
                if existing is None:
                    existing = deepcopy(record)
                else:
                    existing.clear()
                    existing.update(deepcopy(record))
                merged.append(existing)
            self.files.content.outputs[:] = merged
        self._outputs_before = deepcopy(outputs)
        self._state_identity = deepcopy((saved.get("control") or {}).get("identity"))

    async def discard_run(self):
        self.pending_run = None
        await self._save_pending_metadata()

    async def resume_input(self, agent):
        if self.pending_run is None:
            raise SandboxSessionError("this conversation has no paused sandbox run")
        state = await self.pending_run.restore(agent, self.history)
        await self.prepare()
        from koder_agent.tools.skill_context import restore_skill_restrictions

        constraints = self.pending_run.data.get("constraints", {})
        restore_skill_restrictions(constraints.get("skill_restrictions"))
        await self.skills.restore_hooks(constraints.get("skill_hooks", []))
        self.history.file_read_state.restore_workspace_evidence(
            self.files.namespace,
            self.pending_run.data["read_evidence"],
        )
        # Persist a current compute checkpoint before claiming the SDK continuation.
        await self.snapshot(record_status="paused")
        self.pending_run.data["phase"] = "executing"
        await self._save_record("active")
        return state

    async def export(self, paths):
        with self.operation_scope():
            await self.check_policy()
            await self.prepare()
            owner = self.control
            audit = None
            if owner is not None:
                from .audit import AuditEvent

                admission = owner.capture()

                async def audit(operation_id, result, relative, size):
                    if result == "begin":
                        owner.recheck(admission)
                    await owner.audit.emit(
                        AuditEvent(
                            "file_export",
                            admission.identity.owner_id,
                            admission.identity.generation,
                            str(admission.phase),
                            admission.epoch,
                            result,
                            operation_id=operation_id,
                            path_digest=hashlib.sha256(relative.encode()).hexdigest(),
                            request_bytes=size,
                            scope="explicit-host-export",
                        )
                    )
                    if result == "begin":
                        owner.recheck(admission)

            return await self.files.export(
                paths, host_checkpoints=CheckpointStore(self.history.session_id), audit=audit
            )

    async def prepare_skill(self, skill):
        await self.check_policy()
        await self.prepare()
        if skill.source != "sandbox":
            self.skills.adopt(skill)
        return await self.skills.get(skill.name, user_invoked=True, activate=False)

    async def rewind(self, checkpoint):
        with self.operation_scope():
            await self.check_policy()
            await self.prepare()
            fast_rewind = getattr(self.backend_control, "fast_rewind", None)
            if callable(fast_rewind):
                restored = await fast_rewind(self.workspace, checkpoint)
                if restored is not None:
                    self.files.checkpoints.consume_after(checkpoint, restored)
                    return restored
            return await self.files.rewind(checkpoint)

    async def preview(self, port: int, *, scheme: str = "http") -> str:
        if scheme not in {"http", "ws"}:
            raise ValueError("preview scheme must be http or ws")
        await self.check_policy()
        await self.prepare()
        session = await self.workspace.start()
        ports = self.policy.raw.get("exposedPorts", session.state.exposed_ports)
        if type(port) is not int or port not in ports:
            raise PermissionError(
                "preview port must be declared in sandbox.exposedPorts or clientOptions.exposed_ports"
            )
        endpoint = await session.resolve_exposed_port(port)
        return endpoint.url_for(scheme)

    def _register_denial_approver(self) -> None:
        """Wire network.onDenied "ask" to this session's interactive approver."""
        if (
            self.control is None
            or self.execution_plan is None
            or self.execution_plan.config.network.on_denied != "ask"
            or self._remove_denial_approver is not None
        ):
            return
        from koder_agent.tools.permission_context import (
            approve_sandbox_network,
            get_tool_permission_context,
        )

        context = get_tool_permission_context()
        if context is None or context.approver is None:
            return

        async def approver(*, url, methods, path_prefix, phase, reason):
            arguments = {
                "url": url,
                "methods": list(methods),
                "path_prefix": path_prefix or "(any path)",
                "phase": phase,
            }
            message = (
                f"Sandbox {phase} request denied ({reason}): allow "
                f"{','.join(methods)} {url}{path_prefix or ''} once or for this session?"
            )
            return await approve_sandbox_network(arguments, message, context=context)

        self._remove_denial_approver = self.control_runtime.egress.set_denial_approver(
            self.control, approver
        )

    async def aclose(self):
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_resources())
        await await_owned_task(self._close_task)

    async def _save_record(self, status, *, snapshot=None):
        async with self._record_lock:
            await self._write_record(status, snapshot=snapshot)

    async def _save_content_record(self):
        if self.workspace is None:
            raise SandboxSessionError("cannot persist a content receipt without its workspace")
        await self._save_record("active")

    async def _write_record(self, status, *, snapshot=None):
        from copy import deepcopy

        if self.workspace is None:
            return
        state = self.workspace.serialize_state()
        redact_provider_environment(state, self.policy.raw.get("clientOptions", {}))
        manifest = state.get("manifest", {})
        environment = manifest.get("environment", {}).get("value", {})
        for name, value in list(environment.items()):
            if is_probably_secret_env_name(name) or (
                isinstance(value, dict) and value.get("ephemeral")
            ):
                environment.pop(name)

        def keep_entries(entries):
            return {
                path: {**entry, "children": keep_entries(entry["children"])}
                if "children" in entry
                else entry
                for path, entry in entries.items()
                if not entry.get("ephemeral")
            }

        manifest["entries"] = keep_entries(manifest.get("entries", {}))
        descriptor = (
            snapshot.model_dump(mode="json")
            if snapshot is not None
            else (self._last_snapshot if status != "closed" else None)
        )
        if descriptor is not None:
            state["snapshot"] = descriptor
            state["snapshot_fingerprint"] = None
            state["snapshot_fingerprint_version"] = None
        if status == "closed":
            descriptor = state["snapshot"]
            self.snapshots[descriptor["id"]] = {
                "snapshot": descriptor,
                "checkpoint": self.files.checkpoint if self.files else 0,
                "content_revision": self.files.content.snapshot_revision if self.files else 0,
                "control_sealed": self.control._receipts_valid() if self.control else False,
            }
        payload = {
            "version": 1,
            "session_id": self.history.session_id,
            "backend": self.state.backend,
            "policy_digest": self.digest,
            "allowed_tools": sorted(self.allowed),
            "origin": str(self.origin),
            "settings_origin": str(self.settings_origin),
            "cwd": self.cwd,
            "status": status,
            "checkpoint": self.files.checkpoint if self.files is not None else 0,
            "snapshots": deepcopy(self.snapshots),
            "run_state": self.pending_run.data if self.pending_run is not None else None,
            "skill_policies": self.skills.saved_policies if self.skills is not None else {},
            "memory_state": self.memory.state() if self.memory is not None else {},
            "compaction_seen": sorted(self.compaction.seen),
            "compaction_pins": self.compaction.pins,
            "sandbox_state": state,
            "control": self.control.serialize() if self.control else None,
            "authority_sources": list(self.authority_source_keys),
            "input_summary": self.prepared.input_budget.summary() if self.prepared else None,
            "content": self.files.content.state() if self.files is not None else None,
            "imported": {
                path: {
                    "source": str(item.source),
                    "sha256": item.sha256,
                    "mode": item.mode,
                    "materialized_mode": item.materialized_mode,
                }
                for path, item in self.prepared.imported.items()
            }
            if self.prepared
            else {},
            "source_roots": {
                path: str(source) for path, source in self.prepared.source_roots.items()
            }
            if self.prepared
            else {},
        }
        if self.capability_packages is not None and payload["content"] is not None:
            payload["content"]["packages"] = self.capability_packages.saved_state()
        local = deepcopy((payload.get("content") or {}).get("outputs", []))

        def update(record):
            if record is not None:
                self._validate_state_owner(record)
            if payload["content"] is not None:
                payload["content"]["outputs"] = _merge_output_records(
                    self._outputs_before,
                    local,
                    (record.get("content") or {}).get("outputs", []) if record else [],
                )
            return payload

        saved = await run_sync_owned(update_workspace_state, self.data_root, update)
        self._accept_output_state(saved, local)
        self.status = status
        await run_sync_owned(
            remember_workspace, self.origin, self.history.session_id, self.data_root
        )

    async def _preservation_expired(self):
        await self.control.emergency_stop("preservation_deadline")

    async def _retire_mcp_owners(self, owners=None):
        owners = tuple(self._mcp_owners) if owners is None else owners
        if not owners:
            return

        def completed(task):
            self._mcp_close_tasks.discard(task)
            if not task.cancelled():
                task.exception()

        tasks = set()
        for owner in owners:
            task = asyncio.create_task(owner.aclose(), name="sandbox-mcp-retirement")
            self._mcp_close_tasks.add(task)
            task.add_done_callback(completed)
            tasks.add(task)
        done, pending = await asyncio.wait(tasks, timeout=5)
        for task in done:
            task.result()
        if pending or any(not owner.is_closed for owner in owners):
            raise SandboxSessionError("sandbox MCP cleanup remains unconfirmed")

    async def _close_resources(self):
        remove, self._remove_denial_approver = self._remove_denial_approver, None
        if remove is not None:
            remove()
        emergency_stopped = (
            self.control is not None
            and self.control.stop_result is not None
            or self.workspace is not None
            and self.workspace.emergency_result is not None
        )
        if self._preparing is not None:
            if not self._preparing.done():
                self._preparing.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(self._preparing)
        memory_error = None
        if self.control is not None:
            try:
                await asyncio.wait_for(self.control.begin_close(), timeout=5)
            except BaseException as error:
                memory_error = error
            try:
                self.control.consumers_closed = False
                await self._retire_mcp_owners()
                self.control.consumers_closed = True
            except BaseException as error:
                memory_error = memory_error or error
        if self._file_bridge is not None:
            try:
                await self._file_bridge.aclose()
            except BaseException as error:
                memory_error = memory_error or error
        if self._relay is not None:
            try:
                await self._relay.aclose()
            except BaseException as error:
                memory_error = memory_error or error
        if self.inspector is not None:
            try:
                await self.inspector.aclose()
            except BaseException as error:
                memory_error = memory_error or error
        if (
            self.control is not None
            and self.workspace is not None
            and self.workspace.state_available
            and not emergency_stopped
        ):
            try:
                await asyncio.wait_for(self.backend_control.seal(self.workspace), timeout=10)
            except BaseException as error:
                memory_error = error
                await self.control.emergency_stop("close_quiescence_unconfirmed")
                emergency_stopped = True
        if (
            self.memory is not None
            and self.memory.session is not None
            and self.memory.pending
            and memory_error is None
            and not emergency_stopped
        ):
            token = self._closing_compute.set(True)
            try:
                from .control import workspace_authority_scope

                with workspace_authority_scope(self):
                    if self.control is not None:
                        await asyncio.wait_for(
                            self.memory.generate(),
                            timeout=self.control.limits.max_command_timeout_seconds,
                        )
                    else:
                        await self.memory.generate()
            except BaseException as error:
                memory_error = error
            finally:
                self._closing_compute.reset(token)
            if self.control is not None and self.workspace is not None:
                try:
                    await asyncio.wait_for(self.backend_control.seal(self.workspace), timeout=10)
                except BaseException as error:
                    memory_error = memory_error or error
                    await self.control.emergency_stop("memory_quiescence_unconfirmed")
                    emergency_stopped = True
        if self._output_artifacts is not None and not emergency_stopped and memory_error is None:
            token = self._closing_compute.set(True)
            try:
                await self._output_artifacts.save_pending()
            except BaseException as error:
                memory_error = error
            finally:
                self._closing_compute.reset(token)
        if self._provider_auth is not None:
            try:
                await self._provider_auth.aclose()
            except BaseException as error:
                memory_error = memory_error or error
                if self.control is not None:
                    self.control.lock_reasons.add("revocation_unconfirmed")
        if self._mcp_auth is not None:
            try:
                await self._mcp_auth.aclose()
            except BaseException as error:
                memory_error = memory_error or error
                if self.control is not None:
                    self.control.lock_reasons.add("revocation_unconfirmed")
        for name, use in tuple(self._legacy_mcp_uses.items()):
            try:
                async with asyncio.timeout(5):
                    await asyncio.shield(use.aclose())
            except BaseException as error:
                memory_error = memory_error or error
                if self.control is not None:
                    self.control.lock_reasons.add("revocation_unconfirmed")
            else:
                self._legacy_mcp_uses.pop(name, None)
        self._closed = True
        primary_error = None
        try:
            if self.workspace is not None:
                scope = self.files.snapshot_scope() if self.files is not None else nullcontext()
                async with scope:
                    failure = None
                    try:
                        await self.workspace.aclose()
                    except BaseException as error:
                        failure = error
                        raise
                    finally:
                        try:
                            emergency_stopped = emergency_stopped or (
                                self.control is not None and self.control.stop_result is not None
                            )
                            if self.workspace.state_available:
                                await self._save_record(
                                    "cleanup_failed"
                                    if failure is not None
                                    else "stopped"
                                    if emergency_stopped
                                    else "closed"
                                )
                        except BaseException:
                            if failure is None:
                                raise
            if self.prepared is not None:
                self.prepared.cleanup()
            if self.skills is not None:
                self.skills.cleanup()
            if self.capability_packages is not None:
                self.capability_packages.cleanup()
        except BaseException as error:
            primary_error = error
            raise
        finally:
            for task in self._command_watchers:
                task.cancel()
            await asyncio.gather(*self._command_watchers, return_exceptions=True)
            if self.control is not None:
                from .control import StopResult

                result = self.control.stop_result or StopResult(
                    "unconfirmed", "normal-close-failed"
                )
                if (
                    result.status == "unconfirmed"
                    and primary_error is None
                    and memory_error is None
                    and self.workspace is not None
                    and self.workspace.emergency_result is not None
                ):
                    result = self.workspace.emergency_result
                if self.workspace is None and not self._mcp_owners:
                    result = StopResult("confirmed-deleted", "not-created")
                if (
                    self.control.stop_result is None
                    and primary_error is None
                    and self.workspace is not None
                ):
                    result = await self.backend_control.closed_result(self.workspace)
                if not self.control.consumers_closed:
                    result = StopResult("unconfirmed", "mcp-retirement-unconfirmed")
                await self.control.finish_close(result)
                await self.control.aclose()
            if self._owns_control_runtime and self.control_runtime is not None:
                await self.control_runtime.aclose()
            if self.backend_control is not None:
                await self.backend_control.aclose()
            if self.snapshot_store is not None:
                try:
                    await self.snapshot_store.aclose()
                except BaseException:
                    if primary_error is None:
                        raise
        if memory_error is not None:
            raise memory_error

    def _command_policy_violation(self, command, relative_dir, *, host=False, package_id=None):
        def workspace_target(path):
            root = self.files.root
            absolute = posixpath.normpath(str(root / relative_dir / path.as_posix()))
            return PurePosixPath("/" + absolute.lstrip("/"))

        package_root = None
        if package_id is not None:
            from .control import Phase

            package = self.capability_packages.packages[package_id]
            if host or self.control is None or self.control.phase != Phase.SETUP:
                return "package setup writes require the owned SETUP phase"
            if PurePosixPath(relative_dir) != PurePosixPath(package.root):
                return "package setup workdir differs from its declared root"
            package_root = self.files.root / package.root

        def protected_target(path):
            if host:
                return path if path.is_absolute() else self.origin / path
            root = self.files.root
            candidate = workspace_target(path)
            if not candidate.is_relative_to(root):
                return Path(candidate)
            relative = candidate.relative_to(root).as_posix()
            return (
                self.prepared.source_path(PurePosixPath(relative))
                if relative != "."
                else self.origin
            )

        for bound in self._base_authorities():
            policy = bound.policy()
            if reason := read_only_violation(command, policy=policy):
                return reason
            for root in dict.fromkeys((bound.origin, bound.settings_origin)):

                def resolve(path, *, root=root):
                    views = bound.path_views(
                        protected_target(path),
                        origin=self.origin,
                        settings_origin=self.settings_origin,
                    )
                    return next(
                        (target for target, base in views if str(base) == root), views[0][0]
                    )

                if reason := protected_write_violation(
                    command,
                    policy=policy,
                    repo_root=Path(root),
                    resolve_path=resolve,
                    allow_opaque_scripts=True,
                    package_setup_target=(
                        lambda path: workspace_target(path).is_relative_to(package_root)
                    )
                    if package_root is not None
                    else None,
                ):
                    return reason
        return None

    async def _command(self, command, workdir, tty, yield_time_ms, max_output_tokens, timeout):
        await self.prepare()
        await self.check_policy()
        if self.control is not None:
            limits = self.control.limits
            timeout = limits.command_timeout_seconds if timeout is None else timeout
            if (
                type(timeout) not in (int, float)
                or not math.isfinite(timeout)
                or not 0 < timeout <= limits.max_command_timeout_seconds
            ):
                raise ValueError("sandbox command timeout exceeds its configured limit")
        elif timeout is not None and not 1 <= timeout <= 600:
            raise ValueError("timeout must be between 1 and 600 seconds")
        if not 1 <= max_output_tokens <= 32000:
            raise ValueError("max_output_tokens must be between 1 and 32000")
        if workdir and PurePosixPath(workdir) != PurePosixPath("."):
            relative_dir = self.files.relative(workdir)
        else:
            relative_dir = self.cwd or "."
        reason = SecurityGuard.validate_command(command)
        if reason:
            raise PermissionError(reason)
        if await run_sync_owned(is_excluded_command, command, cwd=self.origin):
            from koder_agent.harness.tools.shell_executor import execute_shell_command

            await self._authorize("run_shell", {"command": command}, host=True)
            await self.check_policy()
            directory = (
                self.prepared.host_path(relative_dir) if relative_dir != "." else self.origin
            )
            if not directory.is_dir():
                raise PermissionError(
                    "the host directory is unavailable; export sandbox changes first"
                )
            with execution_directory(directory):
                self._recheck_operation()
                result = await execute_shell_command(
                    command, timeout=timeout or 120, session_id=self.history.session_id
                )
            return json.dumps(
                {
                    "execution": "configured host exclusion",
                    "output": result.output,
                    "exit_code": result.exit_code,
                    "session_id": None,
                }
            )

        policy_reason = self._command_policy_violation(command, relative_dir)
        if policy_reason:
            raise PermissionError(policy_reason)
        await self._authorize("run_shell", {"command": command})
        await self.check_policy()
        self._recheck_operation()
        activity = None
        admission = None
        if self.control is not None and not self._closing_compute.get():
            admission = self.control.capture()
            activity = await self.control.begin_activity(command=True, timeout=timeout)
        try:
            result = await self._launch_command(
                command, relative_dir, tty, yield_time_ms, max_output_tokens, timeout
            )
            if admission is not None:
                self.control.recheck(admission)
            update = json.loads(result)
            if (
                activity is not None
                and update.get("session_id") is not None
                and update.get("exit_code") is None
            ):
                process_id = update["session_id"]
                self._command_activities[process_id] = activity
                task = asyncio.create_task(self._watch_command(process_id, activity))
                self._command_watchers.add(task)
                task.add_done_callback(self._command_watchers.discard)
                activity = None
            return result
        except BaseException:
            if activity is not None:
                await self.control.emergency_stop("command_outcome_unknown")
            raise
        finally:
            if activity is not None:
                await self.control.end_activity(activity)

    async def _watch_command(self, process_id, activity):
        try:
            while not self._closed and self._command_activities.get(process_id) == activity:
                alive = await self.backend_control.command_running(self.workspace, process_id)
                if alive is False:
                    self._command_activities.pop(process_id, None)
                    await self.control.end_activity(activity)
                    return
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Unknown liveness retains the deadline; it never grants unlimited time.
            return

    async def _launch_command(
        self, command, relative_dir, tty, yield_time_ms, max_output_tokens, timeout
    ):
        session = await self.workspace.start()
        supports_pty = session.supports_pty()
        if tty and not supports_pty:
            raise ValueError("this backend does not support interactive PTY commands")
        wrapped = f"cd -- {shlex.quote(relative_dir)} || exit $?\n{command}"
        values = await self.workload_environment()
        wrapped, environment_file = await prepare_command_environment(
            session,
            wrapped,
            values,
            user=self.run_as,
            directory=self._command_environment_directory,
            backend=self.backend_control,
            setup_user=self.execution_identity.environment_user(
                enhanced=self.policy.enhancement is not None
            )
            if self.run_as
            else None,
        )
        execution_timeout = timeout if supports_pty else timeout or 120
        if execution_timeout is not None:
            wrapped = "exec " + shlex.join(
                ["python3", "-c", _command_timeout_script(), str(execution_timeout), wrapped]
            )
        if supports_pty:
            command_args: tuple[str, ...] = (wrapped,)
            execution_shell: bool | list[str] = ["sh", "-c"]
            execution_user = self.run_as
            if self.state.backend == "e2b" and tty and self.policy.enhancement is None:
                # E2B sends argv to an interactive PTY shell. Replace that shell
                # so its lifetime and exit status belong to the requested command.
                user_args = ("sudo", "-u", self.run_as.name, "--") if self.run_as else ()
                command_args = ("exec", *user_args, "sh", "-c", wrapped)
                execution_shell = False
                execution_user = None
            try:
                self._recheck_operation()
                update = await session.pty_exec_start(
                    *command_args,
                    shell=execution_shell,
                    tty=tty,
                    yield_time_s=min(max(yield_time_ms, 0), 10000) / 1000,
                    max_output_tokens=max_output_tokens,
                    timeout=timeout + 5 if timeout is not None else None,
                    user=execution_user,
                )
            except BaseException:
                await cleanup_environment_file(
                    session, environment_file, user=self.run_as, backend=self.backend_control
                )
                raise
            if update.exit_code is not None:
                await cleanup_environment_file(
                    session, environment_file, user=self.run_as, backend=self.backend_control
                )
            if update.process_id is not None and update.exit_code is None:
                self._processes[update.process_id] = command
            return json.dumps(
                {
                    "output": update.output.decode("utf-8", errors="replace"),
                    "exit_code": update.exit_code,
                    "session_id": update.process_id,
                }
            )
        try:
            self._recheck_operation()
            result = await session.exec(
                wrapped, timeout=execution_timeout + 5, shell=["sh", "-c"], user=self.run_as
            )
        finally:
            await cleanup_environment_file(
                session, environment_file, user=self.run_as, backend=self.backend_control
            )
        return json.dumps(
            {
                "stdout": result.stdout.decode("utf-8", errors="replace"),
                "stderr": result.stderr.decode("utf-8", errors="replace"),
                "exit_code": result.exit_code,
                "session_id": None,
            }
        )

    def _make_tools(self):
        async def workspace_permission(_name, _arguments):
            # Every body below authorizes its canonical remote operation.
            return None

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def web_fetch(context: ToolContext[Any], url: str, prompt: str) -> str:
            """Fetch an allowed HTTP(S) page through this workspace's network policy."""
            import httpx

            from koder_agent.tools.web import format_fetched_content

            from .egress import RequestIntent

            with self.invocation(context):
                await self.prepare()
                await self._authorize("web_fetch", {"url": url, "prompt": prompt}, host=True)
                response = await self.control_runtime.egress.send(
                    self.control,
                    RequestIntent("GET", url, headers=(("Accept-Encoding", "identity"),)),
                )
                if response.status != 200:
                    return f"Failed to fetch URL: HTTP {response.status}"
                if any(
                    key.lower() == "content-encoding" and value.lower() != "identity"
                    for key, value in response.headers
                ):
                    raise ValueError("managed page response used an unsupported content encoding")
                decoded = httpx.Response(
                    response.status, headers=response.headers, content=response.body
                )
                return format_fetched_content(
                    url, prompt, decoded.text, decoded.headers.get("content-type", "")
                )

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def read_file(
            context: ToolContext[Any],
            path: str,
            offset: int | None = None,
            limit: int | None = None,
        ) -> str:
            """Read a file in the isolated workspace. Paths are relative to the sandbox cwd."""
            with self.invocation(context):
                await self.prepare()
                return await self.files.read(
                    path, offset=offset, limit=limit, max_chars=_get_max_tool_output_chars()
                )

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def apply_patch(context: ToolContext[Any], patch: str) -> str:
            """Edit sandbox files using a *** Begin Patch / *** End Patch patch; read existing files first."""
            with self.invocation(context):
                await self.prepare()
                await self.check_policy()
                return await self.files.apply_patch(patch)

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def exec_command(
            context: ToolContext[Any],
            cmd: str,
            workdir: str | None = None,
            tty: bool = False,
            yield_time_ms: int = 1000,
            max_output_tokens: int = 4000,
            timeout: int | None = None,
        ) -> str:
            """Run a sandbox command. Poll session_id with write_stdin across turns.

            timeout bounds execution across polls (1–600 seconds; kills the command group).
            Omit it for a persistent service. Timed commands require python3 in compute.
            """
            with self.invocation(context):
                return await self._command(
                    cmd, workdir, tty, yield_time_ms, max_output_tokens, timeout
                )

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def write_stdin(
            context: ToolContext[Any],
            session_id: int,
            chars: str = "",
            yield_time_ms: int = 1000,
            max_output_tokens: int = 4000,
        ) -> str:
            """Poll or send input to this workspace's command. Ctrl-C requires a tty=true process."""
            with self.invocation(context):
                await self.prepare()
                await self.check_policy()
                command = self._processes.get(session_id)
                if command is None:
                    raise PermissionError("process does not belong to this sandbox workspace")
                if chars:
                    await self._authorize("run_shell", {"command": command + "\n" + chars})
                else:
                    await self._authorize("shell_output", {"shell_id": str(session_id)})
                session = await self.workspace.start()
                self._recheck_operation()
                update = await session.pty_write_stdin(
                    session_id=session_id,
                    chars=chars,
                    yield_time_s=min(max(yield_time_ms, 0), 10000) / 1000,
                    max_output_tokens=max_output_tokens,
                )
                if update.exit_code is not None:
                    self._processes.pop(session_id, None)
                    activity = self._command_activities.pop(session_id, None)
                    if activity is not None:
                        await self.control.end_activity(activity)
                return json.dumps(
                    {
                        "output": update.output.decode("utf-8", errors="replace"),
                        "exit_code": update.exit_code,
                        "session_id": update.process_id,
                    }
                )

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def view_image(context: ToolContext[Any], path: str) -> Any:
            """View a generated image in the sandbox workspace."""
            with self.invocation(context):
                await self.prepare()
                relative = self.files.relative(path)
                await self._authorize("read_file", {"path": relative})
                session = await self.workspace.start()
                self._recheck_operation()
                return await ViewImageTool(session=session, user=self.run_as).on_invoke_tool(
                    context, json.dumps({"path": relative})
                )

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def list_directory(context: ToolContext[Any], path: str = ".") -> str:
            """List entries in a directory in the isolated sandbox workspace."""
            with self.invocation(context):
                await self.prepare()
                relative = self.cwd if path == "." else self.files.relative(path)
                await self._authorize("read_file", {"path": relative})
                session = await self.workspace.start()
                self._recheck_operation()
                entries = await session.ls(relative, user=self.run_as)
                return "\n".join(
                    f"{entry.permissions} {entry.size} {entry.path}" for entry in entries
                )

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def preview_url(context: ToolContext[Any], port: int, scheme: str = "http") -> str:
            """Resolve a configured sandbox preview port to an HTTP or WebSocket URL."""
            with self.invocation(context):
                await self.prepare()
                await self._authorize("run_shell", {"command": f"expose-port {port}"})
                return await self.preview(port, scheme=scheme)

        @function_tool(
            permission_check=workspace_permission, failure_error_function=_sandbox_tool_error
        )
        async def get_skill(context: ToolContext[Any], skill_name: str) -> str:
            """Load a sandbox skill's instructions and materialize its scripts, references and assets."""
            with self.invocation(context):
                await self.prepare()
                await self._authorize("get_skill", {"skill_name": skill_name})
                skill = await self.skills.get(skill_name)
                return f"Sandbox skill directory: {skill.base_dir}\n\n" + skill.to_prompt()

        workspace_tools = (
            read_file,
            apply_patch,
            exec_command,
            write_stdin,
            view_image,
            list_directory,
            preview_url,
            get_skill,
            *((web_fetch,) if self.policy.enhancement else ()),
        )
        if self.policy.enhancement is not None:
            exec_command.description = (
                "Run a sandbox command. Poll session_id with write_stdin across turns. "
                "Omitting timeout uses the workspace's finite commandTimeoutSeconds default "
                "(120 seconds unless configured). An explicit timeout must be positive and "
                "cannot exceed the effective maxCommandTimeoutSeconds, including inherited "
                "limits (600 seconds unless configured). The deadline continues between polls "
                "and expiry may stop the entire workspace, including other commands. "
                "This tool does not create an unlimited service lease; managed MCP services "
                "have separate leases. Python 3 is required in compute."
            )
        unknown = self.deferred_tools - {tool.name for tool in workspace_tools}
        if unknown:
            raise ValueError("unknown deferred workspace tools: " + ", ".join(sorted(unknown)))
        for tool in workspace_tools:
            tool._koder_workspace_tool = True
            if tool.name in self.deferred_tools:
                tool.needs_approval = True
        tools = []
        if self.policy.enhancement is not None and "web_fetch" in self.allowed:
            tools.append(web_fetch)
        if "read_file" in self.allowed:
            tools.extend((read_file, view_image, list_directory))
        if "get_skill" in self.allowed:
            tools.append(get_skill)
        if self.allowed & {"write_file", "edit_file", "append_file"}:
            tools.append(apply_patch)
        if "run_shell" in self.allowed:
            tools.extend((exec_command, write_stdin))
            if self.policy.raw.get("exposedPorts") or self.policy.raw.get("clientOptions", {}).get(
                "exposed_ports"
            ):
                tools.append(preview_url)
        return tools
