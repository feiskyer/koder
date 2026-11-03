"""Build native SDK graphs from trusted Koder agent definitions."""

from __future__ import annotations

import json
import uuid
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from koder_agent.agentic.agent import create_dev_agent
from koder_agent.agentic.prompt_cache import session_prompt_cache_key
from koder_agent.agentic.request_context import (
    build_request_context,
    request_context_scope,
)
from koder_agent.core.usage_collector import SUBAGENT, current_usage_scope, usage_scope
from koder_agent.harness.execution_context import execution_directory
from koder_agent.harness.plan.mode import PlanModeService
from koder_agent.harness.sandbox.composition import (
    NativeAgentGraph,
    NativeAgentNode,
    NativeAgentSpec,
)
from koder_agent.harness.sandbox.profile import native_graph_directory, write_json
from koder_agent.harness.sandbox.run_state import digest
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox_settings import sandbox_settings_context
from koder_agent.harness.worktree.service import WorktreeService, _workspace_hooks
from koder_agent.tools import get_all_tools
from koder_agent.tools.fork_agent import SPAWNING_TOOLS
from koder_agent.tools.permission_context import (
    enforce_tool_permission,
    get_tool_permission_context,
    reset_tool_permission_context,
    subagent_permission_scope,
)
from koder_agent.tools.plan_mode import _get_plan_service, plan_service_scope
from koder_agent.tools.todo import (
    TodoRuntimeIdentity,
    TodoStore,
    reset_todo_context,
    set_todo_context,
)
from koder_agent.tools.tool_search import _set_deferred_tools, deferred_tool_scope
from koder_agent.utils.async_tasks import run_sync_owned

from .definitions import (
    build_agent_system_prompt,
    filter_tools_for_agent_definition,
    get_agent_definitions,
    resolve_agent_mcp_server_configs,
    resolve_agent_model,
)
from .hooks import SubagentLifecycleHooks
from .service import _cleanup_agent_mcp_servers, _deny_approver, agent_definition_provenance


def has_native_edges(definition):
    return definition is not None and bool(definition.handoffs or definition.agent_tools)


def _reachable_handoffs(entry, selected):
    result, remaining = set(), [entry]
    while remaining:
        profile = remaining.pop()
        if profile in result:
            continue
        if profile not in selected:
            raise ValueError("saved authority references an unavailable native profile")
        result.add(profile)
        remaining.extend(selected[profile].handoffs or ())
    return result


def _authority_plan(key, *, root, selected, data_root, origin, settings_origin):
    """Recompile a saved node reference from trusted definitions, never saved config."""
    from koder_agent.harness.sandbox.authority import BaseAuthorityPolicy
    from koder_agent.harness.sandbox.backend_control import prepare_backend_plan
    from koder_agent.harness.sandbox_settings import resolve_sandbox_policy

    parts = key.split("/") if isinstance(key, str) else []
    if not parts or parts[0] != "root" or len(parts) % 2:
        raise ValueError("invalid saved native authority key")
    entry = root
    for offset in range(1, len(parts) - 1, 2):
        profile, tool = parts[offset : offset + 2]
        if profile not in _reachable_handoffs(entry, selected) or tool not in (
            selected[profile].agent_tools or {}
        ):
            raise ValueError("saved authority key is outside the native graph")
        entry = selected[profile].agent_tools[tool]
    profile = parts[-1]
    if profile not in _reachable_handoffs(entry, selected):
        raise ValueError("saved authority profile is outside its handoff group")
    definition = selected[profile]
    cwd = origin
    if key != f"root/{root}" and definition.isolation == "worktree":
        marker = data_root / "nodes" / digest(key)[:24] / "worktree.json"
        saved = json.loads(marker.read_text())
        cwd = Path(saved["path"])
        if saved.get("origin") != str(origin) or not cwd.is_dir():
            raise ValueError("saved authority worktree is unavailable")
    policy = resolve_sandbox_policy(
        cwd, settings_origin=settings_origin, overrides=definition.sandbox
    )
    if policy.enhancement is None:
        raise ValueError("saved authority source is no longer an enabled v1 sandbox")
    plan, _adapter = prepare_backend_plan(policy, SimpleNamespace(backend=policy.backend))
    return replace(
        plan,
        base_policy=BaseAuthorityPolicy.capture(
            policy,
            origin=cwd,
            settings_origin=settings_origin,
            allowed_tools=(
                tool.name
                for tool in filter_tools_for_agent_definition(
                    definition,
                    [
                        tool
                        for tool in get_all_tools()
                        if key == f"root/{root}" or tool.name not in SPAWNING_TOOLS
                    ],
                )
            ),
        ),
    )


def prepare_root_authority(
    *, definition, sandbox, origin, settings_origin, history, definitions=None
):
    """Bind restored handoff bounds before eager root MCP/compute initialization."""
    if sandbox is None or sandbox.policy.enhancement is None:
        return
    origin, settings_origin = Path(origin).resolve(), Path(settings_origin or origin).resolve()
    definitions = definitions or get_agent_definitions(cwd=origin, settings_origin=settings_origin)
    selected = {
        item.agent_type: item
        for item in definitions.active_agents
        if item.agent_type not in definitions.denied_names
    }
    selected[definition.agent_type] = definition
    reference = native_graph_directory(origin, history.session_id)
    source_path = reference / "source.json"
    if not source_path.exists():
        return
    source = json.loads(source_path.read_text())
    graph_id = source.get("graph_id")
    if (
        not isinstance(graph_id, str)
        or len(graph_id) != 32
        or any(c not in "0123456789abcdef" for c in graph_id)
    ):
        raise ValueError("invalid native graph reference")
    data_root = reference / graph_id
    state_path = data_root / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    keys = (
        state.get("groups", {})
        .get("root", {})
        .get("authority_sources", {})
        .get(definition.agent_type, [])
    )
    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
        raise ValueError("invalid saved native authority sources")
    if not keys:
        return
    plans = tuple(
        _authority_plan(
            key,
            root=definition.agent_type,
            selected=selected,
            data_root=data_root,
            origin=origin,
            settings_origin=settings_origin,
        )
        for key in keys
    )
    sandbox.bind_authority(
        sandbox.authority_parent,
        bounds=plans,
        source_keys=keys,
        key=f"root/{definition.agent_type}",
    )


def _scope_model(model, scope):
    """Wrap public model calls while retaining provider type and cleanup methods."""
    response = model.get_response
    streaming = model.stream_response

    async def get_response(*args, **kwargs):
        with scope():
            return await response(*args, **kwargs)

    async def stream_response(*args, **kwargs):
        stream = streaming(*args, **kwargs)
        try:
            while True:
                with scope():
                    try:
                        event = await anext(stream)
                    except StopAsyncIteration:
                        break
                yield event
        finally:
            with scope():
                await stream.aclose()

    model.get_response = get_response
    model.stream_response = stream_response


async def create_native_graph(
    *, definition, root_agent, root_sandbox, origin, settings_origin, history, definitions=None
):
    origin = Path(origin).resolve()
    settings_origin = Path(settings_origin or origin).resolve()
    definitions = definitions or get_agent_definitions(cwd=origin, settings_origin=settings_origin)
    available = {item.agent_type: item for item in definitions.active_agents}
    available[definition.agent_type] = definition
    selected = {}

    def select(name):
        if name in selected:
            return
        if name in definitions.denied_names or name not in available:
            raise ValueError(f"native agent target is unavailable or denied: {name}")
        item = available[name]
        selected[name] = item
        targets = [*(item.handoffs or []), *(item.agent_tools or {}).values()]
        permitted = item.allowed_agent_types
        denied = {spec.split("(", 1)[0] for spec in item.disallowed_tools or []}
        if targets and denied.intersection({"*", "Agent", "Task", "agent_tool", "task_delegate"}):
            raise ValueError(f"agent {name} denies delegation but declares native targets")
        for target in targets:
            if permitted and target not in permitted:
                raise ValueError(f"native target {target} is outside {name}'s Agent allowlist")
            select(target)

    select(definition.agent_type)
    reference = native_graph_directory(origin, history.session_id)
    source_path = reference / "source.json"
    source = json.loads(source_path.read_text()) if source_path.exists() else {}
    graph_id = source.get("graph_id", uuid.uuid4().hex)
    if (
        not isinstance(graph_id, str)
        or len(graph_id) != 32
        or any(letter not in "0123456789abcdef" for letter in graph_id)
    ):
        raise ValueError("invalid native graph reference")
    data_root = reference / graph_id
    await run_sync_owned(
        write_json,
        source_path,
        {
            "version": 1,
            "session_id": history.session_id,
            "origin": str(origin),
            "settings_origin": str(settings_origin),
            "graph_id": graph_id,
        },
    )
    specs = {
        name: NativeAgentSpec(
            handoffs=tuple(item.handoffs or ()),
            agent_tools=dict(item.agent_tools or {}),
            max_turns=item.max_turns or 100,
        )
        for name, item in selected.items()
    }
    todo_stores = {}

    async def factory(profile, key, view, *, authority_parent=None, authority_sources=()):
        item = selected[profile]
        is_root = key == f"root/{definition.agent_type}"
        group_key = key.rsplit("/", 1)[0]
        todo_store = None
        if group_key != "root":
            if group_key not in todo_stores:
                todo_stores[group_key] = TodoStore(
                    TodoRuntimeIdentity(
                        session_id=f"{history.session_id}.native.{digest(group_key)[:24]}",
                        agent_id=profile,
                        run_id=group_key,
                    )
                )
            todo_store = todo_stores[group_key]
        cwd = origin
        node_root = data_root / "nodes" / digest(key)[:24]
        if not is_root and item.isolation == "worktree":
            marker = node_root / "worktree.json"
            if marker.exists():
                saved = json.loads(marker.read_text())
                cwd = Path(saved["path"])
                if saved["origin"] != str(origin) or not cwd.is_dir():
                    raise ValueError("native agent worktree is unavailable")
            else:
                service = WorktreeService(data_root / "worktrees", repo_root=origin)
                branch = f"native/{digest(str(data_root) + key)[:20]}"
                if _workspace_hooks():
                    created = await service.create_async(branch)
                else:
                    created = await run_sync_owned(service.create, branch)
                cwd = created.path
                await run_sync_owned(write_json, marker, {"origin": str(origin), "path": str(cwd)})

        agent = root_agent if is_root else None
        sandbox = root_sandbox if is_root else None
        plan = PlanModeService()
        restricted_plan = item.permission_mode == "plan" or definition.permission_mode == "plan"
        if restricted_plan:
            plan.enter_plan_mode(permission_mode="plan")

        @contextmanager
        def scope():
            from koder_agent.harness.agents.runtime_context import agent_session_scope

            inherited = get_tool_permission_context()
            with ExitStack() as stack:
                stack.enter_context(agent_session_scope(sandbox.history if sandbox else view))
                stack.enter_context(execution_directory(cwd))
                if sandbox is not None:
                    from koder_agent.harness.sandbox.control import workspace_authority_scope

                    stack.enter_context(workspace_authority_scope(sandbox))
                stack.enter_context(deferred_tool_scope())
                stack.enter_context(
                    sandbox_settings_context(
                        cwd, settings_origin=settings_origin, overrides=item.sandbox
                    )
                )
                if restricted_plan and not _get_plan_service().is_plan_mode():
                    stack.enter_context(plan_service_scope(plan))
                if not is_root:
                    token = subagent_permission_scope(
                        deny_approver=(
                            inherited.approver
                            if inherited and inherited.approver
                            else _deny_approver
                        ),
                        requester_label=profile,
                        requester_id=view.session_id,
                        denied_tools=inherited.denied_tools if inherited else None,
                    )
                    stack.callback(reset_tool_permission_context, token)
                if agent is not None and not is_root:
                    owner_id = history.session_id if is_root else view.session_id
                    cache = build_request_context(
                        owner_id=owner_id,
                        model=agent.model,
                        cache_key=session_prompt_cache_key(owner_id),
                        model_settings=agent.model_settings,
                    )
                    stack.enter_context(request_context_scope(cache))
                    usage = current_usage_scope()
                    if group_key != "root" and usage is not None:
                        stack.enter_context(
                            usage_scope(usage.owner, SUBAGENT, agent_run=True, run=usage.run)
                        )
                if agent is not None:
                    _set_deferred_tools(
                        agent.tools if getattr(agent, "_koder_tool_search_enabled", True) else None
                    )
                if todo_store is not None:
                    stack.callback(reset_todo_context, set_todo_context(todo_store))
                yield

        with scope():
            if not is_root:
                tools = filter_tools_for_agent_definition(
                    item,
                    [copy(tool) for tool in get_all_tools() if tool.name not in SPAWNING_TOOLS],
                )
                sandbox = await ManagedSandbox.from_settings(
                    origin=cwd,
                    settings_origin=settings_origin,
                    overrides=item.sandbox,
                    history=view,
                    allowed_tools=tools,
                    data_root=node_root / "workspace",
                    control_runtime=root_sandbox.control_runtime if root_sandbox else None,
                    node_id=f"{group_key}/{profile}",
                )
            if (
                sandbox is None
                and authority_parent is not None
                and authority_parent.policy.enhancement is not None
            ):
                raise PermissionError(
                    "native sandbox child cannot fall back to an unbounded host agent"
                )
            if sandbox is not None:
                plans = tuple(
                    _authority_plan(
                        source_key,
                        root=definition.agent_type,
                        selected=selected,
                        data_root=data_root,
                        origin=origin,
                        settings_origin=settings_origin,
                    )
                    for source_key in authority_sources
                )
                if sandbox.control is None:
                    sandbox.bind_authority(
                        sandbox.authority_parent if is_root else authority_parent,
                        bounds=plans,
                        source_keys=authority_sources,
                        key=key,
                    )
                elif tuple(authority_sources) != sandbox.authority_source_keys:
                    raise ValueError(
                        "root authority must be restored before eager MCP initialization"
                    )
                else:
                    sandbox.authority_key = key
            if not is_root:
                agent = await create_dev_agent(
                    tools,
                    name=profile,
                    instructions_override=build_agent_system_prompt(item, cwd=cwd),
                    model_override=resolve_agent_model(item),
                    extra_mcp_server_configs=resolve_agent_mcp_server_configs(
                        replace(item, execution_cwd=str(cwd))
                        if item.source == "projectSettings"
                        else item
                    ),
                    tool_filter=partial(filter_tools_for_agent_definition, item),
                    sandbox=sandbox,
                )

        async def authorize(target):
            blocked = await enforce_tool_permission(
                "agent_tool", json.dumps({"subagent_type": target}), force=True
            )
            if blocked:
                raise PermissionError(blocked)

        _scope_model(agent.model, scope)
        agent.handoff_description = item.when_to_use
        if sandbox is not None:
            sandbox.context_scope = scope
            sandbox.command_prefix = f"/sandbox node {key}"
        permissions = get_tool_permission_context()
        return NativeAgentNode(
            agent,
            sandbox,
            scope,
            SubagentLifecycleHooks(
                agent_definition=item,
                cwd=cwd,
                permission_service=permissions.permission_service
                if permissions is not None and group_key != "root"
                else None,
            ),
            partial(_cleanup_agent_mcp_servers, agent),
            authorize,
        )

    graph = await NativeAgentGraph.create(
        root=definition.agent_type,
        specs=specs,
        history=history,
        data_root=data_root,
        factory=factory,
        configuration_digest=digest(
            {
                "origin": str(origin),
                "settings_origin": str(settings_origin),
                "definitions": {
                    name: agent_definition_provenance(item) for name, item in selected.items()
                },
            }
        ),
    )
    return graph
