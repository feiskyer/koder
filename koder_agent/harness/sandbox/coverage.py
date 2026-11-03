"""Reject configured host extensions outside complete network coverage."""

from __future__ import annotations


def require_covered_hooks(policy, origin):
    config = getattr(policy, "config", None) or getattr(policy, "enhancement", None)
    if config is None or config.network.tool_coverage != "complete":
        return
    from koder_agent.harness.hooks.runtime import _hooks_disabled_level, load_hook_scopes

    with load_hook_scopes(origin) as scopes:
        disabled = _hooks_disabled_level(origin, scopes)
        if disabled == "managed":
            return
        for scope in scopes:
            if disabled == "user" and scope.source != "policy_settings":
                continue
            if any(groups for groups in scope.hooks.values()):
                raise PermissionError(
                    "complete network coverage cannot include configured host hooks"
                )


def require_covered_tools(policy, allowed, *, excluded_commands=None):
    config = getattr(policy, "config", None) or getattr(policy, "enhancement", None)
    if config is None or config.network.tool_coverage != "complete":
        return
    excluded = (
        getattr(policy, "excluded_commands", ()) if excluded_commands is None else excluded_commands
    )
    if "web_search" in allowed or excluded:
        raise PermissionError(
            "complete network coverage cannot include web_search or host shell exclusions"
        )


def require_covered_mcp(policy, configs):
    config = getattr(policy, "config", None) or getattr(policy, "enhancement", None)
    if config is None or config.network.tool_coverage != "complete":
        return
    if uncovered_mcp(configs):
        raise PermissionError(
            "complete network coverage cannot include a host MCP process or headers helper"
        )


def uncovered_mcp(configs):
    for server in configs:
        workspace = server.execution is not None and server.execution.location == "workspace"
        if (
            str(server.transport_type) in {"stdio", "MCPServerType.STDIO"} and not workspace
        ) or server.headers_helper:
            return True
    return False
