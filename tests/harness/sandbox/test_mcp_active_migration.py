"""Active legacy MCP migration retires one real SDK/TLS consumer at a time."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.mcp import oauth
from koder_agent.mcp import sandbox as mcp_sandbox
from koder_agent.mcp.managed_http import managed_http_client_factory
from koder_agent.mcp.server_factory import MCPServerFactory
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.harness.sandbox.test_mcp_runtime_auth import runtime_binding as runtime_binding
from tests.mcp.test_managed_http import fixture as fixture
from tests.mcp.test_managed_http import reply


@pytest_asyncio.fixture
async def legacy_runtime(runtime_binding, monkeypatch):
    env = runtime_binding
    selected = env.selected_config
    unselected = selected.model_copy(update={"name": "unselected", "url": selected.url + "-other"})
    tokens = oauth.load_tokens(env.adapter.identity)
    assert tokens is not None
    assert not (oauth._token_dir(env.adapter.identity) / "vault-route.json").exists()
    other_flow = oauth.MCPOAuthFlow(
        unselected.name, unselected.url, oauth.MCPOAuthConfig.from_dict(unselected.oauth)
    )
    oauth.save_tokens(
        other_flow.cache_identity,
        {
            **tokens,
            "access_token": "synthetic-unselected-access",
            "refresh_token": "synthetic-unselected-refresh",
            "resource": unselected.url,
        },
    )
    other_cache = oauth._token_file(other_flow.cache_identity)
    other_bytes = other_cache.read_bytes()
    env.config_manager.list_servers.return_value = [unselected, selected]

    async def legacy_headers(name, url, configuration):
        owner = env.runtime.control
        factory = managed_http_client_factory(env.gate, owner, owner.capture(), http_module="httpx")
        flow = oauth.MCPOAuthFlow(
            name,
            url,
            oauth.MCPOAuthConfig.from_dict(configuration),
            http_client_factory=factory,
        )
        return await flow.authenticate()

    monkeypatch.setattr(oauth, "resolve_oauth_headers", legacy_headers)
    yield SimpleNamespace(
        **vars(env),
        unselected_config=unselected,
        unselected_identity=other_flow.cache_identity,
        unselected_cache=other_cache,
        unselected_bytes=other_bytes,
    )


def tool_calls(env, target):
    return [
        (request, json.loads(body))
        for request, body in env.requests
        if request.target.decode() == target
        and body
        and json.loads(body).get("method") == "tools/call"
    ]


async def assert_unselected_unchanged(env, owner, handle, transport, epoch):
    assert env.runtime.control.epoch == epoch
    assert owner.reconnection_managers["unselected"].server is handle
    assert handle._koder_current_transport() is transport and transport.session is not None
    assert (await handle.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    assert "unselected" in env.runtime.control.ready_mcp
    assert env.unselected_cache.read_bytes() == env.unselected_bytes
    assert not (oauth._token_dir(env.unselected_identity) / "vault-route.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_live_migration_closes_selected_call_without_replay_or_peer_retirement(
    legacy_runtime,
):
    env = legacy_runtime
    owner = await env.load()
    selected = owner.reconnection_managers["selected"].server
    selected_transport = selected._koder_current_transport()
    peer = owner.reconnection_managers["unselected"].server
    peer_transport = peer._koder_current_transport()
    epoch = env.runtime.control.epoch
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_call(request, body):
        message = json.loads(body) if body else {}
        if message.get("method") == "tools/call":
            entered.set()
            await release.wait()
        result = reply(message)
        return (200, result) if result is not None else (202, {})

    env.routes["/mcp"] = held_call
    call = asyncio.create_task(selected.call_tool("echo", {}))
    migration = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
        migration = asyncio.create_task(env.command("migrate-mcp", "selected"))
        result = await asyncio.wait_for(asyncio.shield(migration), 3)
        assert result.startswith("Migrated MCP server selected:")
        assert selected_transport.session is None
        done, _pending = await asyncio.wait({call}, timeout=2)
        assert call in done, "migration left the selected business call connected"
        assert not call.cancelled(), (
            "retirement cancelled the business task instead of its transport"
        )
        error = call.exception()
        assert error is not None and getattr(error, "unsafe_to_replay", False)
        assert len(tool_calls(env, "/mcp")) == 1
        assert owner.pending_servers == ("selected",)
        assert not owner.is_closed and "selected" not in env.runtime.control.ready_mcp
        assert owner.reconnection_managers["selected"]._retirement_owner.pending_count == 0
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
        assert (await env.adapter.load()).tokens["access_token"] == "synthetic-access-old"
    finally:
        release.set()
        env.routes.pop("/mcp", None)
        operations = [call, *([migration] if migration is not None else [])]
        await asyncio.wait_for(
            asyncio.shield(asyncio.gather(*operations, return_exceptions=True)), 12
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_migration_aborts_unpublished_headers_then_explicit_bind_uses_original_owner(
    legacy_runtime, monkeypatch
):
    env = legacy_runtime
    original_headers = mcp_sandbox._build_effective_headers
    entered, release, exited = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def held_headers(config, **kwargs):
        headers = await original_headers(config, **kwargs)
        if config.name == "selected":
            assert headers["Authorization"] == "Bearer synthetic-access-old"
            entered.set()
            try:
                await release.wait()
            finally:
                exited.set()
        return headers

    monkeypatch.setattr(mcp_sandbox, "_build_effective_headers", held_headers)
    loading = asyncio.create_task(env.load())
    migration = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        owner = env.runtime._mcp_owners[0]
        peer = owner.reconnection_managers["unselected"].server
        peer_transport = peer._koder_current_transport()
        epoch = env.runtime.control.epoch
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
        migration = asyncio.create_task(env.command("migrate-mcp", "selected"))
        result = await asyncio.wait_for(asyncio.shield(migration), 3)
        assert result.startswith("Migrated MCP server selected:")
        assert exited.is_set(), "migration returned with stale header construction still running"
        release.set()
        assert await asyncio.wait_for(asyncio.shield(loading), 5) is owner
        assert owner.pending_servers == ("selected",) and not owner.is_closed
        assert not any(request.target == b"/mcp" for request, _ in env.requests)
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
        result = await env.command("bind-mcp", "selected")
        assert result.startswith("MCP OAuth bound:")
        assert owner in env.runtime._mcp_owners and owner.pending_servers == ()
        selected = owner.reconnection_managers["selected"].server
        assert (await selected.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
        assert len(tool_calls(env, "/mcp")) == 1
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
    finally:
        release.set()
        operations = [loading, *([migration] if migration is not None else [])]
        await asyncio.wait_for(
            asyncio.shield(asyncio.gather(*operations, return_exceptions=True)), 12
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_cancelled_migration_retains_cleanup_and_can_retry_without_retiring_peer(
    legacy_runtime, monkeypatch
):
    env = legacy_runtime
    owner = await env.load()
    manager = owner.reconnection_managers["selected"]
    transport = manager.server._koder_current_transport()
    peer = owner.reconnection_managers["unselected"].server
    peer_transport = peer._koder_current_transport()
    epoch = env.runtime.control.epoch
    cache = oauth._token_file(env.adapter.identity)
    original_cache = cache.read_bytes()
    route = oauth._token_dir(env.adapter.identity) / "vault-route.json"
    entered, release, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_cleanup = transport.cleanup
    cleanup_calls = 0

    async def held_cleanup():
        nonlocal cleanup_calls
        cleanup_calls += 1
        entered.set()
        await release.wait()
        await original_cleanup()
        cleaned.set()

    monkeypatch.setattr(transport, "cleanup", held_cleanup)
    migration = asyncio.create_task(env.command("migrate-mcp", "selected"))
    retry = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        migration.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(migration), 3)
        assert not route.exists() and cache.read_bytes() == original_cache
        assert not (await env.vault.list())
        assert owner.pending_servers == ("selected",)
        assert manager._retirement_owner.pending_count > 0 and not cleaned.is_set()
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
        release.set()
        retry = asyncio.create_task(env.command("migrate-mcp", "selected"))
        result = await asyncio.wait_for(asyncio.shield(retry), 5)
        assert result.startswith("Migrated MCP server selected:")
        assert cleaned.is_set() and cleanup_calls == 1
        assert transport.session is None and manager._retirement_owner.pending_count == 0
        assert route.is_file() and not cache.exists()
        assert (await env.adapter.load()).tokens["access_token"] == "synthetic-access-old"
        assert owner.pending_servers == ("selected",) and not owner.is_closed
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
    finally:
        release.set()
        operations = [migration, *([retry] if retry is not None else [])]
        await asyncio.wait_for(
            asyncio.shield(asyncio.gather(*operations, return_exceptions=True)), 12
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_new_owner_during_migration_keeps_selected_pending_without_legacy_connection(
    legacy_runtime, monkeypatch
):
    env = legacy_runtime
    first = await env.load()
    transport = first.reconnection_managers["selected"].server._koder_current_transport()
    peer = first.reconnection_managers["unselected"].server
    peer_transport = peer._koder_current_transport()
    epoch = env.runtime.control.epoch
    entered, release = asyncio.Event(), asyncio.Event()
    original_cleanup = transport.cleanup

    async def held_cleanup():
        entered.set()
        await release.wait()
        await original_cleanup()

    monkeypatch.setattr(transport, "cleanup", held_cleanup)
    migration = asyncio.create_task(env.command("migrate-mcp", "selected"))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        before = sum(request.target == b"/mcp" for request, _ in env.requests)
        second = await asyncio.wait_for(env.load(), 5)
        assert second is not first and second.pending_servers == ("selected",)
        assert sum(request.target == b"/mcp" for request, _ in env.requests) == before
        assert (
            await second.reconnection_managers["unselected"].server.call_tool("echo", {})
        ).content[0].text == "HTTP_MCP_OK"
        assert not (oauth._token_dir(env.adapter.identity) / "vault-route.json").exists()
        release.set()
        assert (await asyncio.wait_for(asyncio.shield(migration), 5)).startswith(
            "Migrated MCP server selected:"
        )
        assert first.pending_servers == second.pending_servers == ("selected",)
        assert first in env.runtime._mcp_owners and second in env.runtime._mcp_owners
        await assert_unselected_unchanged(env, first, peer, peer_transport, epoch)
    finally:
        release.set()
        await asyncio.wait_for(
            asyncio.shield(asyncio.gather(migration, return_exceptions=True)), 12
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_owner_closed_during_auth_precheck_never_starts_a_factory(
    legacy_runtime, monkeypatch
):
    env = legacy_runtime
    env.config_manager.list_servers.return_value = [env.selected_config]
    entered, release = asyncio.Event(), asyncio.Event()
    original_required = env.runtime.mcp_oauth_required
    original_factory = MCPServerFactory.create_and_connect_with_retry
    created = []

    async def held_precheck(config):
        required = await original_required(config)
        entered.set()
        await release.wait()
        return required

    async def observed_factory(config, *args, **kwargs):
        created.append(config.name)
        return await original_factory(config, *args, **kwargs)

    monkeypatch.setattr(env.runtime, "mcp_oauth_required", held_precheck)
    monkeypatch.setattr(MCPServerFactory, "create_and_connect_with_retry", observed_factory)
    loading = asyncio.create_task(env.load())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        owner = env.runtime._mcp_owners[0]
        await owner.aclose()
        assert owner.is_closed
        release.set()
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(asyncio.shield(loading), 5)
        assert created == [] and env.requests == []
        assert not owner._connecting and not owner._owner_state.unpublished_managers
    finally:
        release.set()
        await asyncio.wait_for(asyncio.shield(asyncio.gather(loading, return_exceptions=True)), 12)
