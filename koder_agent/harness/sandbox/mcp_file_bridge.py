"""Bind explicit bridge operations to the current agent's real MCP targets."""

from __future__ import annotations

import hashlib
from dataclasses import asdict

from koder_agent.harness.permissions.results import PermissionEvaluationResult
from koder_agent.mcp.file_adapters import BRIDGE_ROOT_ARGUMENT, get_file_adapter
from koder_agent.mcp.file_bridge_call import dispatch_bridge_call
from koder_agent.mcp.server_config import MCPServerType
from koder_agent.tools.permission_context import (
    _ALLOW_ALWAYS_RESULTS,
    _ALLOW_ONCE_RESULTS,
    _ALLOW_SESSION_RESULTS,
    _ask_once_only,
    get_tool_permission_context,
)


def operator_hooks(hooks):
    from koder_agent.agentic.approval_hooks import ApprovalHooks

    return hooks.for_operator_call() if isinstance(hooks, ApprovalHooks) else hooks


def bridge_stdio_arguments(runtime, config):
    """Resolve only a complete, explicitly declared private-root argument."""
    arguments = config.args or []
    if not any(BRIDGE_ROOT_ARGUMENT in value for value in arguments):
        return arguments
    if config.execution is None or not config.execution.file_adapters:
        raise ValueError("MCP bridge root requires selected file adapters")
    if any(BRIDGE_ROOT_ARGUMENT in value and value != BRIDGE_ROOT_ARGUMENT for value in arguments):
        raise ValueError("MCP bridge root must be a standalone stdio argument")
    root = str(runtime.file_bridge().copy_root.resolve())
    return [root if value == BRIDGE_ROOT_ARGUMENT else value for value in arguments]


def _config(runtime, receiver):
    matches = [item for item in runtime._mcp_configurations if item.name == receiver["server"]]
    if len(matches) != 1:
        raise PermissionError("MCP bridge server is outside the prepared plan")
    config = matches[0]
    fingerprint = hashlib.sha256(config.model_dump_json().encode()).hexdigest()
    if fingerprint != receiver["config_digest"] or fingerprint not in runtime._mcp_configs:
        raise PermissionError("MCP bridge server configuration changed")
    if config.execution is None or config.execution.location != "host":
        raise PermissionError("MCP file bridge requires an explicitly selected host server")
    return config


async def _policy(tool, details):
    context = get_tool_permission_context()
    if context is None:
        raise PermissionError("MCP file bridge requires an operator permission context")
    if tool in context.denied_tools:
        raise PermissionError(context.denied_tools[tool])
    if context.permission_service is not None:
        decision = await context.permission_service.evaluate_tool_call_async(tool, details)
        if not decision.allowed and not decision.requires_approval:
            raise PermissionError(decision.reason)
    return context


async def _approve(tool, details, reason):
    context = await _policy(tool, details)
    if context.approver is None:
        raise PermissionError("MCP file bridge requires explicit operator approval")
    verdict = await _ask_once_only(
        context.approver,
        tool,
        details,
        PermissionEvaluationResult.approval_required(tool_name=tool, reason=reason),
    )
    return verdict in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS)


async def authorize_bridge(runtime, operation, record):
    owner = runtime.control
    admission = owner.capture()
    if (
        record["identity"] != asdict(owner.identity)
        or record["policy_digest"] != owner.plan.policy_digest
        or record["authority_digest"] != owner.plan.authority_digest
    ):
        raise PermissionError("MCP file bridge authority changed")
    config = _config(runtime, record["receiver"])
    if record["adapter_id"] not in config.execution.file_adapters:
        raise PermissionError("MCP file adapter is no longer selected for this server")
    if operation == "receive":
        # The existing mcp_artifact_transfer prompt approves the exact returned files.
        await _policy("sandbox_bridge_receive", record)
        owner.recheck(admission)
        return True
    allowed = await _approve(
        "sandbox_bridge_send",
        record,
        "Send these exact captured files to this MCP server/tool/parameter using private copies. "
        "The host server's copy restrictions are cooperative; this does not export the host project.",
    )
    owner.recheck(admission)
    _config(runtime, record["receiver"])
    return allowed


def bridge_targets(runtime, agent):
    published = {tool.name for tool in agent.tools}
    configs = {config.name: config for config in runtime._mcp_configurations}
    entries = []
    for public_name, binding in getattr(agent, "_koder_mcp_bindings", {}).items():
        config = configs.get(binding.server.name)
        if public_name not in published or config is None or config.execution is None:
            continue
        if config.execution.location != "host":
            continue
        for identifier in config.execution.file_adapters:
            adapter = get_file_adapter(identifier)
            if adapter.tool_name == binding.tool_name:
                entries.append((public_name, identifier))
    return entries


async def call_bridge(runtime, agent, public_name, adapter_id, sources, arguments, *, hooks=None):
    await runtime.check_policy()
    runtime.control.require_model()
    if runtime.pending_run is not None or (
        runtime.memory is not None and runtime.memory.pending_run is not None
    ):
        raise PermissionError("finish the paused SDK run before starting a new MCP bridge call")
    if (public_name, adapter_id) not in bridge_targets(runtime, agent):
        raise PermissionError("MCP bridge target or adapter is not published for this agent")
    target = next(tool for tool in agent.tools if tool.name == public_name)
    binding = agent._koder_mcp_bindings[public_name]
    config = next(item for item in runtime._mcp_configurations if item.name == binding.server.name)
    adapter = get_file_adapter(adapter_id)
    path_contract = any(item.encoding == "path" for item in adapter.inputs) or any(
        item.parameter is not None for item in adapter.outputs
    )
    if path_contract and config.transport_type != MCPServerType.STDIO:
        raise PermissionError(
            "this path adapter requires local host stdio; remote paths are not host files"
        )
    receiver = {
        "server": config.name,
        "tool": binding.tool_name,
        "public_tool": public_name,
        "config_digest": hashlib.sha256(config.model_dump_json().encode()).hexdigest(),
    }

    async def recheck():
        await runtime.check_policy()
        _config(runtime, receiver)
        if (
            not any(tool is target for tool in agent.tools)
            or agent._koder_mcp_bindings.get(public_name) is not binding
        ):
            raise PermissionError("MCP bridge target changed after preparation")

    async def approve_target(name, actual, call_id):
        if not await _approve(name, actual, "Approve this exact MCP tool invocation."):
            raise PermissionError("MCP target invocation was not approved")
        await recheck()

    bridge = runtime.file_bridge()
    call = await bridge.prepare(
        adapter,
        receiver=receiver,
        sources=sources,
        arguments=arguments,
        recheck_receiver=recheck,
    )
    try:
        result = await dispatch_bridge_call(
            bridge,
            call,
            agent=agent,
            target=target,
            server_name=config.name,
            raw_tool_name=binding.tool_name,
            approve_target=approve_target,
            run_hooks=operator_hooks(hooks),
            recheck_binding=recheck,
        )
    except BaseException as error:
        error.bridge_call_id = call.call_id
        if call.record["call_outcome"] != "not_started":
            error.unsafe_to_replay = True
        raise
    return call.record, result
