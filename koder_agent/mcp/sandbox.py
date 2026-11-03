"""Bind MCP transport and calls to the prepared sandbox's actual owner."""

from __future__ import annotations

import asyncio
import functools

from agents.mcp import MCPServerSseParams, MCPServerStdioParams, MCPServerStreamableHttpParams

from koder_agent.harness.agents.runtime_context import (
    get_runtime_agent_session,
    has_agent_session_scope,
)
from koder_agent.harness.sandbox.control import ControlDeniedError

from .limits import get_timeout_seconds
from .managed_http import managed_http_client_factory
from .runtime_authorization import (
    _invoke_session_attribute,
    _iterate_session_attribute,
    _MCPClientSessionPath,
)
from .server_config import MCPServerType
from .server_factory import (
    ElicitationAwareHttp,
    ElicitationAwareSse,
    ElicitationAwareStdio,
    MCPServerFactory,
    _build_effective_headers,
)
from .workspace_transport import WorkspaceMCPTransport


class WorkspaceMCPServer(ElicitationAwareStdio):
    def __init__(self, *args, transport, **kwargs):
        super().__init__(*args, **kwargs)
        self._workspace_transport = transport

    def create_streams(self):
        return self._workspace_transport.streams()


class MCPOAuthRequiredError(PermissionError):
    """The selected migrated MCP record has no current explicit workspace grant."""


def _guard_server(server, sandbox, admission, *, config_name=None):
    owner = sandbox.control
    retired = False

    def check_caller():
        if retired:
            raise ControlDeniedError("MCP connection has been retired")
        if config_name in getattr(sandbox, "_mcp_migration_pending", ()):
            raise MCPOAuthRequiredError("MCP credential migration requires a new explicit bind")
        owner.recheck(admission)
        if has_agent_session_scope():
            session = get_runtime_agent_session()
            owns = getattr(sandbox, "owns_mcp_session", None)
            matches = owns(session) if owns is not None else session is sandbox.history
            if not matches:
                raise ControlDeniedError(
                    "MCP connection belongs to another or retired agent session"
                )

    def bind_session():
        raw = server.session
        if raw is None or isinstance(raw, _MCPClientSessionPath):
            return

        async def invoke(path, *args, **kwargs):
            check_caller()
            async with owner.activity(timeout=get_timeout_seconds()):
                result = await _invoke_session_attribute(raw, path, *args, **kwargs)
                check_caller()
                return result

        async def iterate(path, *args, **kwargs):
            check_caller()
            async with owner.activity(timeout=get_timeout_seconds()):
                async for item in _iterate_session_attribute(raw, path, *args, **kwargs):
                    check_caller()
                    yield item

        server.session = _MCPClientSessionPath(invoke, iterate)

    for name in (
        "connect",
        "call_tool",
        "list_tools",
        "list_prompts",
        "get_prompt",
        "list_resources",
        "read_resource",
        "list_resource_templates",
    ):
        original = getattr(server, name, None)
        if original is None:
            continue

        def wrap(method, operation):
            @functools.wraps(method)
            async def guarded(*args, **kwargs):
                check_caller()
                try:
                    async with owner.activity(timeout=get_timeout_seconds()):
                        check_caller()
                        result = await method(*args, **kwargs)
                        check_caller()
                        if operation == "connect":
                            bind_session()
                        return result
                except asyncio.CancelledError:
                    if operation == "call_tool":
                        owner.revoke_access("mcp_call_cancelled")
                        await server.cleanup()
                    raise
                except Exception as exc:
                    if operation == "call_tool":
                        # A failed response does not establish that the server's
                        # effect did not happen; callers must not retry this call.
                        exc.unsafe_to_replay = True
                    raise

            return guarded

        setattr(server, name, wrap(original, name))
    original_cleanup = server.cleanup

    async def retire():
        nonlocal retired
        retired = True
        await original_cleanup()

    server.cleanup = retire
    server._koder_sandbox_owner = owner
    server._koder_mcp_location = "workspace" if isinstance(server, WorkspaceMCPServer) else "host"


async def create_sandbox_server(
    config, sandbox, *, tool_filter=None, channel_callback=None, trusted=True
):
    owner = sandbox.control
    if owner is None:
        raise ValueError("managed MCP requires a prepared version 1 sandbox")
    admission = owner.capture()
    workspace = config.execution is not None and config.execution.location == "workspace"
    if owner.plan.config.network.tool_coverage == "complete" and (
        (config.transport_type == MCPServerType.STDIO and not workspace) or config.headers_helper
    ):
        raise ValueError(
            "complete network coverage cannot admit an unadapted host MCP process/helper"
        )
    if workspace:
        transport = WorkspaceMCPTransport(sandbox, config)
        server = WorkspaceMCPServer(
            transport=transport,
            params=MCPServerStdioParams(command=config.execution.launch.command),
            tool_filter=tool_filter,
            cache_tools_list=config.cache_tools_list,
            client_session_timeout_seconds=get_timeout_seconds(),
        )
        if channel_callback is not None:
            server._channel_callback = channel_callback
            server._channel_server_name = config.name
    elif config.transport_type == MCPServerType.STDIO:
        from koder_agent.harness.sandbox.mcp_file_bridge import bridge_stdio_arguments

        server = MCPServerFactory._create_stdio_server(
            config,
            tool_filter,
            channel_callback,
            args_override=bridge_stdio_arguments(sandbox, config),
        )
    else:
        required = getattr(sandbox, "mcp_oauth_required", None)
        if required is not None and await required(config):
            raise MCPOAuthRequiredError(
                f"MCP server '{config.name}' requires an explicit Vault bind"
            )
        consumer_for = getattr(sandbox, "mcp_oauth_consumer", None)
        consumer = consumer_for(config) if consumer_for is not None else None
        legacy_for = getattr(sandbox, "legacy_mcp_guard", None)
        legacy_guard = legacy_for(config) if consumer is None and legacy_for is not None else None
        if consumer is not None and (
            config.headers_helper
            or any(
                name.lower() in {"authorization", "proxy-authorization", "cookie"}
                for name in (config.headers or {})
            )
        ):
            raise PermissionError("MCP Vault OAuth forbids static or helper authentication")
        headers = (
            dict(config.headers or {})
            if consumer is not None
            else await _build_effective_headers(config, trusted=trusted)
        )
        owner.recheck(admission)
        if required is not None and await required(config):
            raise MCPOAuthRequiredError(
                f"MCP server '{config.name}' requires an explicit Vault bind"
            )
        factory = managed_http_client_factory(
            sandbox.control_runtime.egress,
            owner,
            admission,
            oauth_consumer=consumer,
            request_guard=legacy_guard,
        )
        parameters = {
            "url": config.url,
            "headers": headers,
            "timeout": get_timeout_seconds(),
            "httpx_client_factory": factory,
        }
        if config.transport_type == MCPServerType.SSE:
            server = ElicitationAwareSse(
                params=MCPServerSseParams(**parameters),
                tool_filter=tool_filter,
                cache_tools_list=config.cache_tools_list,
                client_session_timeout_seconds=get_timeout_seconds(),
            )
        else:
            server = ElicitationAwareHttp(
                params=MCPServerStreamableHttpParams(**parameters),
                tool_filter=tool_filter,
                cache_tools_list=config.cache_tools_list,
                client_session_timeout_seconds=get_timeout_seconds(),
            )
        if consumer is not None:
            server._koder_expected_exit_error = consumer.expected_disconnect
        elif legacy_guard is not None:
            server._koder_expected_exit_error = legacy_guard.expected_disconnect
    _guard_server(server, sandbox, admission, config_name=config.name)
    materialize = getattr(sandbox, "materialize_mcp_result", None)
    if materialize is not None:

        async def returned_content(tool_name, result, *, admission, call_id):
            owner.recheck(admission)
            return await materialize(
                config.name, tool_name, result, admission=admission, call_id=call_id
            )

        server._koder_materialize_result = returned_content
    return server
