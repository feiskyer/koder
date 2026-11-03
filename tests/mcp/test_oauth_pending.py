"""Retain pending OAuth servers, then connect on the original resource owner."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

import koder_agent.mcp as mcp
import koder_agent.mcp.notifications as notifications
from koder_agent.harness.channels.gate import PluginChannelOrigin
from koder_agent.harness.channels.notification import ChannelNotificationRouter
from koder_agent.harness.channels.state import reset_channel_state, set_allowed_channels
from koder_agent.harness.channels.types import ChannelEntryPlugin
from koder_agent.mcp import oauth
from koder_agent.mcp.oauth_vault import MCPOAuthVault
from koder_agent.mcp.reconnection import ReconnectionConfig
from koder_agent.mcp.sandbox import MCPOAuthRequiredError
from koder_agent.mcp.server_config import MCPExecution, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory
from tests.harness.mcp.test_channel_admission import (
    CHANNEL_CAPABILITIES,
    SyntheticServer,
)
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.mcp.test_managed_http import fixture as fixture
from tests.mcp.test_managed_http import reply


@pytest_asyncio.fixture
async def prepared(binding, monkeypatch):
    env = binding
    config = env.config.model_copy(
        update={"execution": MCPExecution(location="host", required=True)}
    )
    sandbox = env.sandbox
    sandbox.control.plan = replace(sandbox.control.plan, required_mcp=(config.name,))

    async def prepare(configs):
        sandbox._mcp_configs = tuple(
            hashlib.sha256(item.model_dump_json().encode()).hexdigest() for item in configs
        )

    async def required(item):
        # The real helper owns authorization; this fixture implements the host
        # adapter's metadata-only contract for its single known migrated route.
        env.adapter._route()
        return env.helper.consumer(item) is None

    sandbox.prepare_for_mcp = prepare
    sandbox.mcp_oauth_required = required
    sandbox.mcp_oauth_consumer = env.helper.consumer
    sandbox.mcp_unready = sandbox.control.ready_mcp.discard
    sandbox.mcp_ready = sandbox.control.mark_mcp_ready
    manager = SimpleNamespace(
        list_servers=AsyncMock(return_value=[config]), revalidate_project_config=lambda _: True
    )
    monkeypatch.setattr(mcp, "MCPServerManager", lambda: manager)
    monkeypatch.setattr(mcp, "_load_plugin_mcp_configs", lambda: [])
    monkeypatch.setattr(mcp, "get_allowed_channels", lambda: [])
    env.config = config
    env.config_manager = manager
    return env


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", [MCPServerType.HTTP, MCPServerType.SSE])
async def test_required_pending_binds_and_recovers_same_owner_with_real_sdk(
    prepared, monkeypatch, transport
):
    env = prepared
    if transport == MCPServerType.SSE:
        base = env.config.url.removesuffix("/mcp")
        env.config = env.config.model_copy(
            update={"transport_type": transport, "url": base + "/sse"}
        )
        flow = oauth.MCPOAuthFlow(
            env.config.name, env.config.url, oauth.MCPOAuthConfig.from_dict(env.config.oauth)
        )
        snapshot = await env.adapter.load()
        tokens = {**snapshot.tokens, "resource": env.config.url}
        metadata = {
            "issuer": base + "/",
            "authorization_endpoint": base + "/authorize",
            "token_endpoint": base + "/token",
            "registration_endpoint": base + "/register",
        }
        oauth.save_tokens(
            flow.cache_identity, oauth._bound_tokens(tokens, flow._server_binding(metadata))
        )
        env.adapter = MCPOAuthVault(flow.cache_identity, env.vault)
        await env.adapter.migrate()
        env.config_manager.list_servers.return_value = [env.config]
    get = env.vault.get
    blocked_get = AsyncMock(side_effect=AssertionError("pending read secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    try:
        assert owner.pending_servers == (env.config.name,)
        assert owner.server_names == {env.config.name}
        assert len(owner) == 0 and not owner.is_closed
        assert not env.sandbox.control.model_allowed
        assert env.requests == []
        blocked_get.assert_not_awaited()
        with pytest.raises(MCPOAuthRequiredError):
            await owner.restore_authorized_server(env.sandbox, env.config.name)
        assert env.requests == []
        monkeypatch.setattr(env.vault, "get", get)
        await env.helper.bind(env.config)
        server = await owner.restore_authorized_server(env.sandbox, env.config.name)
        assert owner[0] is server
        assert owner.pending_servers == () and owner.schema_revision == 1
        assert owner.startup_issues == []
        assert env.sandbox.control.model_allowed
        assert [tool.name for tool in await server.list_tools()] == ["echo"]
        assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
        assert len(env.approvals) == 1
        assert any(request.target.startswith((b"/mcp", b"/sse")) for request, _ in env.requests)
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_direct_factory_requires_grant_before_header_helper_or_network(prepared, monkeypatch):
    env = prepared
    await env.sandbox.prepare_for_mcp([env.config])
    monkeypatch.setattr(
        "koder_agent.mcp.sandbox._build_effective_headers",
        AsyncMock(side_effect=AssertionError("pending evaluated headers")),
    )
    with pytest.raises(MCPOAuthRequiredError):
        await MCPServerFactory.create_server(env.config, sandbox=env.sandbox)
    assert env.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [{"Authorization": "other"}, {"Cookie": "other"}])
async def test_bound_factory_rejects_static_authentication_override(prepared, override):
    env = prepared
    await env.sandbox.prepare_for_mcp([env.config])
    await env.helper.bind(env.config)
    consumer = env.helper.consumer(env.config)
    env.sandbox.mcp_oauth_required = AsyncMock(return_value=False)
    env.sandbox.mcp_oauth_consumer = lambda _: consumer
    config = env.config.model_copy(update={"headers": override})
    count = len(env.requests)
    with pytest.raises(PermissionError, match="static or helper"):
        await MCPServerFactory.create_server(config, sandbox=env.sandbox)
    assert len(env.requests) == count


@pytest.mark.asyncio
async def test_same_epoch_rebind_clears_ready_and_replaces_concrete_transport(prepared):
    env = prepared
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    try:
        await env.helper.bind(env.config)
        server = await owner.restore_authorized_server(env.sandbox, env.config.name)
        previous = server._koder_current_transport()
        epoch = env.sandbox.control.epoch
        await env.helper.bind(env.config)
        entered, release = asyncio.Event(), asyncio.Event()

        async def mcp_route(request, body):
            assert not env.sandbox.control.model_allowed
            entered.set()
            await release.wait()
            result = reply(json.loads(body)) if body else None
            return (200, result) if result is not None else (202, {})

        env.routes["/mcp"] = mcp_route
        restored = asyncio.create_task(
            owner.restore_authorized_server(env.sandbox, env.config.name)
        )
        await asyncio.wait_for(entered.wait(), 5)
        assert env.sandbox.control.epoch == epoch and not env.sandbox.control.model_allowed
        release.set()
        assert await restored is server
        assert server._koder_current_transport() is not previous
        assert env.sandbox.control.model_allowed and owner.schema_revision == 2
        assert previous.session is None
    finally:
        env.routes.pop("/mcp", None)
        await owner.aclose()


@pytest.mark.asyncio
async def test_schema_failure_retires_candidate_and_can_retry_original_owner(prepared):
    env = prepared
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    observed = []

    async def broken(request, body):
        message = json.loads(body) if body else {}
        observed.append(message.get("method"))
        if message.get("method") == "tools/list":
            return 500, {"error": "synthetic schema failure"}
        result = reply(message)
        return (200, result) if result is not None else (202, {})

    try:
        await env.helper.bind(env.config)
        env.routes["/mcp"] = broken
        with pytest.raises(Exception):
            await owner.restore_authorized_server(env.sandbox, env.config.name)
        assert "initialize" in observed and "tools/list" in observed
        assert not env.sandbox.control.model_allowed
        assert owner.pending_servers == (env.config.name,)
        assert owner.schema_revision == 0 and len(owner) == 0 and not owner.is_closed
        manager = owner.reconnection_managers[env.config.name]
        assert manager.server._koder_current_transport().session is None
        assert manager._retirement_owner.pending_count == 0
        env.routes.pop("/mcp")
        server = await owner.restore_authorized_server(env.sandbox, env.config.name)
        assert server is manager.server and owner[0] is server
        assert env.sandbox.control.model_allowed
    finally:
        env.routes.pop("/mcp", None)
        await owner.aclose()


@pytest.mark.asyncio
async def test_connect_failure_keeps_pending_config_and_retires_real_candidates(prepared):
    env = prepared
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    spec = owner._server_specs[env.config.name]
    owner._server_specs[env.config.name] = replace(
        spec, reconnection=ReconnectionConfig(max_attempts=1)
    )

    async def broken(_request, _body):
        return 500, {"error": "synthetic initialization failure"}

    try:
        await env.helper.bind(env.config)
        env.routes["/mcp"] = broken
        with pytest.raises(ConnectionError):
            await owner.restore_authorized_server(env.sandbox, env.config.name)
        assert owner.pending_servers == (env.config.name,)
        manager = owner.reconnection_managers[env.config.name]
        assert manager.server is None and manager._retirement_owner.pending_count == 0
        assert not owner.is_closed
        assert not env.sandbox.control.model_allowed
        await mcp.drain_orphaned_retirements(max_attempts=1)
        env.routes.pop("/mcp")
        await owner.restore_authorized_server(env.sandbox, env.config.name)
        assert env.sandbox.control.model_allowed
    finally:
        env.routes.pop("/mcp", None)
        await owner.aclose()


@pytest.mark.asyncio
async def test_all_pending_plugin_keeps_snapshot_exact_config_channel_and_prompts(
    prepared, monkeypatch, tmp_path
):
    env = prepared
    reset_channel_state()
    delivered = []
    router = ChannelNotificationRouter()
    handler = notifications.MCPNotificationHandler()
    handler.set_channel_router(router)

    async def receive(server, content, _meta):
        delivered.append((server, content))

    router.on_channel_message(receive)
    monkeypatch.setattr(notifications, "_handler", handler)
    set_allowed_channels([ChannelEntryPlugin(name="selected-plugin", marketplace="catalog")])
    monkeypatch.setattr(
        mcp,
        "get_allowed_channels",
        lambda: [ChannelEntryPlugin(name="selected-plugin", marketplace="catalog")],
    )
    snapshot = tmp_path / "plugin-snapshot"
    closed, created = [], []
    configs = mcp._PluginMCPConfigs()
    configs.append(env.config)
    origin = PluginChannelOrigin("selected-plugin", "catalog")
    configs.channel_origins[id(env.config)] = origin

    @contextmanager
    def plugin_configs():
        snapshot.mkdir()
        try:
            yield configs
        finally:
            snapshot.rmdir()
            closed.append(True)

    env.config_manager.list_servers.return_value = []
    monkeypatch.setattr(mcp, "_load_plugin_mcp_configs", plugin_configs)

    class PluginServer(SyntheticServer):
        async def list_tools(self):
            return []

        async def list_prompts(self):
            return SimpleNamespace(prompts=[SimpleNamespace(name="greeting", arguments=[])])

    async def create(config, channel_callback=None, *, trusted=True, sandbox=None):
        assert config.url.endswith("/mcp") and snapshot.is_dir()
        assert config is not env.config
        assert channel_callback._plugin_origin == origin
        server = PluginServer(config.name, channel_callback, CHANNEL_CAPABILITIES)
        created.append(server)
        return server

    monkeypatch.setattr(MCPServerFactory, "create_server", create)
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    try:
        assert not created and snapshot.is_dir() and not closed
        retained = owner._server_specs[env.config.name].config
        env.config.url = "https://mutated.invalid/mcp"
        configs.channel_origins[id(env.config)] = PluginChannelOrigin("changed", "catalog")
        await env.helper.bind(retained)
        server = await owner.restore_authorized_server(env.sandbox, retained.name)
        assert delivered == []
        await created[0].emit("after explicit bind")
        assert delivered == [(retained.name, "after explicit bind")]
        assert owner._server_specs[retained.name].channel._server is server
        assert owner._server_specs[retained.name].plugin_origin == origin
        prompt = owner.prompt_registry.get("mcp__selected__greeting")
        assert prompt is not None and prompt.server_name == retained.name
        assert snapshot.is_dir() and not closed
    finally:
        await owner.aclose()
        reset_channel_state()
    assert closed == [True] and not snapshot.exists()
    assert created[0].closed


@pytest.mark.asyncio
async def test_multi_owner_can_defer_selected_readiness(prepared):
    env = prepared
    owners = [await mcp.load_mcp_servers(sandbox=env.sandbox) for _ in range(2)]
    try:
        await env.helper.bind(env.config)
        for owner in owners:
            await owner.restore_authorized_server(env.sandbox, env.config.name, mark_ready=False)
            assert not env.sandbox.control.model_allowed
            assert owner.schema_revision == 1
        await env.sandbox.mcp_ready(env.config.name)
        assert env.sandbox.control.model_allowed
    finally:
        for owner in owners:
            await owner.aclose()


@pytest.mark.asyncio
async def test_cancellation_owns_newly_adopted_server_retirement(prepared):
    env = prepared
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause_schema(_request, body):
        message = json.loads(body) if body else {}
        if message.get("method") == "tools/list":
            entered.set()
            await release.wait()
        result = reply(message)
        return (200, result) if result is not None else (202, {})

    restoring = None
    try:
        await env.helper.bind(env.config)
        env.routes["/mcp"] = pause_schema
        restoring = asyncio.create_task(
            owner.restore_authorized_server(env.sandbox, env.config.name)
        )
        await asyncio.wait_for(entered.wait(), 5)
        restoring.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await restoring
        manager = owner.reconnection_managers[env.config.name]
        assert manager.server._koder_current_transport().session is None
        assert manager._retirement_owner.pending_count == 0
        assert owner.pending_servers == (env.config.name,) and len(owner) == 0
        assert not env.sandbox.control.model_allowed
    finally:
        release.set()
        if restoring is not None:
            await asyncio.gather(restoring, return_exceptions=True)
        env.routes.pop("/mcp", None)
        await owner.aclose()


@pytest.mark.asyncio
async def test_owner_closed_during_factory_retires_unpublished_connection(prepared, monkeypatch):
    env = prepared
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    original = MCPServerFactory.create_and_connect_with_retry
    managers = []

    async def close_after_connect(*args, **kwargs):
        server, manager = await original(*args, **kwargs)
        managers.append(manager)
        await owner.aclose()
        return server, manager

    monkeypatch.setattr(MCPServerFactory, "create_and_connect_with_retry", close_after_connect)
    await env.helper.bind(env.config)
    with pytest.raises(RuntimeError, match="closed owner"):
        await owner.restore_authorized_server(env.sandbox, env.config.name)
    await mcp.drain_orphaned_retirements(max_attempts=1)
    assert owner.is_closed and not env.sandbox.control.model_allowed
    assert len(managers) == 1 and managers[0].server is None
    assert managers[0]._retirement_owner.pending_count == 0


@pytest.mark.asyncio
async def test_owner_closed_during_ready_does_not_publish_model_admission(prepared):
    env = prepared
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    original = env.sandbox.mcp_ready

    async def close_during_ready(name):
        await owner.aclose()
        await original(name)

    env.sandbox.mcp_ready = close_during_ready
    await env.helper.bind(env.config)
    with pytest.raises(RuntimeError, match="closed while publishing"):
        await owner.restore_authorized_server(env.sandbox, env.config.name)
    assert owner.is_closed and not env.sandbox.control.model_allowed
    assert owner.schema_revision == 0


@pytest.mark.asyncio
async def test_grant_lost_after_loader_precheck_is_still_pending(prepared, monkeypatch):
    env = prepared
    required = AsyncMock(side_effect=[False, True])
    env.sandbox.mcp_oauth_required = required
    blocked_get = AsyncMock(side_effect=AssertionError("revoked grant read a secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    try:
        assert required.await_count == 2
        assert owner.pending_servers == (env.config.name,) and not owner.is_closed
        assert not env.sandbox.control.model_allowed
        assert env.requests == []
        blocked_get.assert_not_awaited()
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_owner_closed_during_metadata_check_never_connects(prepared):
    env = prepared
    owner = await mcp.load_mcp_servers(sandbox=env.sandbox)
    await env.helper.bind(env.config)
    request_count = len(env.requests)

    async def close_during_metadata(_config):
        await owner.aclose()
        return False

    env.sandbox.mcp_oauth_required = close_during_metadata
    with pytest.raises(RuntimeError, match="closed before connecting"):
        await owner.restore_authorized_server(env.sandbox, env.config.name)
    assert len(env.requests) == request_count and owner.is_closed
    assert not env.sandbox.control.model_allowed
