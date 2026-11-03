"""Migrated records cannot enter legacy discovery or header fallbacks."""

from unittest.mock import AsyncMock

import pytest

from koder_agent.mcp import oauth, server_factory
from koder_agent.mcp.server_config import MCPServerConfig
from tests.harness.mcp.test_oauth_vault import ISSUER_METADATA, tokens
from tests.harness.mcp.test_oauth_vault import setup as setup


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["authenticate", "refresh", "factory"])
async def test_migrated_unbound_record_stops_before_discovery_or_fallback(
    setup, monkeypatch, entry
):
    adapter, _ = setup
    await adapter.migrate()
    discovery = AsyncMock(return_value=ISSUER_METADATA)
    helper = AsyncMock(return_value={"Authorization": "synthetic-helper-fallback"})
    monkeypatch.setattr(oauth.MCPOAuthFlow, "_discover_fresh_metadata", discovery)
    monkeypatch.setattr(server_factory, "_resolve_headers_helper", helper)
    flow = oauth.MCPOAuthFlow(
        "selected", "https://mcp.example.invalid/resource", oauth.MCPOAuthConfig(scopes=["read"])
    )
    with pytest.raises(oauth.OAuthVaultRequiredError):
        if entry == "authenticate":
            await flow.authenticate()
        elif entry == "refresh":
            await flow.refresh_token()
        else:
            config = MCPServerConfig(
                name="selected",
                transport_type="http",
                url="https://mcp.example.invalid/resource",
                oauth={"scopes": ["read"]},
                headers={"Authorization": "synthetic-static-fallback"},
                headers_helper="synthetic helper must never execute",
            )
            await server_factory._build_effective_headers(config)
    discovery.assert_not_awaited()
    helper.assert_not_awaited()


@pytest.mark.asyncio
async def test_migration_before_refresh_cannot_start_a_replacement_login(setup, monkeypatch):
    adapter, _ = setup
    oauth.save_tokens(adapter.identity, {**tokens(), "obtained_at": 1, "expires_in": 1})
    monkeypatch.setattr(
        oauth.MCPOAuthFlow, "_discover_fresh_metadata", AsyncMock(return_value=ISSUER_METADATA)
    )
    flow = oauth.MCPOAuthFlow(
        "selected", "https://mcp.example.invalid/resource", oauth.MCPOAuthConfig(scopes=["read"])
    )
    refresh = flow.refresh_token

    async def migrated_refresh(**kwargs):
        await adapter.migrate()
        return await refresh(**kwargs)

    monkeypatch.setattr(flow, "refresh_token", migrated_refresh)

    def forbid_callback(*_args):
        raise AssertionError("Migrated record started an implicit replacement login")

    monkeypatch.setattr(oauth, "_start_callback_server", forbid_callback)
    with pytest.raises(oauth.OAuthVaultRequiredError):
        await flow.authenticate()
