"""Copilot grants use real Vault revisions and existing workspace transitions."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.auth.copilot_cache import tokens_from_cache
from koder_agent.auth.copilot_session import call_copilot
from koder_agent.auth.oauth_session import OAuthConsumerDeniedError, current_consumer
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.auth.vault import UnlockSource
from koder_agent.harness.auth.vault_commands import vault_session_command
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.auth.test_copilot_refresh import exchange as exchange
from tests.auth.test_copilot_session import bound_copilot as bound_copilot
from tests.harness.sandbox.test_provider_auth import binding as binding
from tests.harness.sandbox.test_provider_auth import setup as setup

pytestmark = pytest.mark.asyncio
PROVIDER = "github_copilot"


async def test_workspace_cli_grant_reaches_native_sdk_and_lock_stops_the_same_entry(
    binding, bound_copilot
):
    result = await vault_session_command(
        binding.sandbox.control_runtime, ["bind-provider", PROVIDER], sandbox=binding.sandbox
    )
    assert "Provider OAuth bound: github_copilot" in result
    with binding.helper.scope():
        response = await call_copilot(
            "responses", model="github_copilot/gpt-5.1-codex", input="hello"
        )
    assert response.model_dump()["output"][0]["content"][0]["text"] == "vault reply"
    assert len(bound_copilot.requests) == 1
    await binding.owner.lock_network("manual")
    with binding.helper.scope(), pytest.raises(OAuthVaultRequiredError):
        await call_copilot("responses", model="github_copilot/gpt-5.1-codex", input="blocked")
    assert len(bound_copilot.requests) == 1 and not binding.helper._consumer._sessions


@pytest_asyncio.fixture
async def copilot(binding, tmp_path, monkeypatch):
    cache = tmp_path / "copilot-cache"
    cache.mkdir()
    token = "synthetic-copilot-workspace-token"
    (cache / "access-token").write_text("synthetic-github-workspace-token")
    (cache / "api-key.json").write_text(
        json.dumps(
            {
                "token": token,
                "expires_at": int(time.time()) + 3600,
                "endpoints": {"api": "https://models.example.invalid/v1"},
            }
        )
    )
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(cache))
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_FILE", "api-key.json")
    issuer = "https://issuer.example.invalid/copilot-token"
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", issuer)
    adapter = ProviderOAuthVault(binding.source, binding.vault)
    await adapter.migrate(PROVIDER)

    def forbidden(*args, **kwargs):
        raise AssertionError("workspace binding must not construct native authentication")

    monkeypatch.setattr(
        "litellm.llms.github_copilot.authenticator.Authenticator.__init__", forbidden
    )
    return SimpleNamespace(binding=binding, adapter=adapter, token=token, issuer=issuer)


async def test_copilot_session_bind_status_and_rebind_use_exact_scope(copilot, monkeypatch):
    binding = copilot.binding
    result = await vault_session_command(
        binding.sandbox.control_runtime,
        ["bind-provider", PROVIDER],
        sandbox=binding.sandbox,
    )
    assert "Provider OAuth bound: github_copilot" in result
    name, scope = binding.approvals[0]
    assert name == "sandbox_provider_oauth"
    assert scope["origins"] == ["https://models.example.invalid"]
    assert scope["refresh_url"] == copilot.issuer
    assert scope["content_updates"] and scope["maintenance"]
    assert copilot.token not in json.dumps(scope)
    with binding.helper.scope():
        value = await current_consumer(binding.source, PROVIDER).tokens(PROVIDER)
        assert value.access_token == copilot.token
    old = binding.helper._consumer
    await binding.owner.lock_network("manual")
    await binding.owner.clear_lock("manual")
    rebound = await vault_session_command(
        binding.sandbox.control_runtime,
        ["rebind-provider", PROVIDER],
        sandbox=binding.sandbox,
    )
    assert "Provider OAuth bound" in rebound and len(binding.approvals) == 2
    assert binding.helper._consumer is not old
    with pytest.raises(OAuthConsumerDeniedError):
        await old.tokens(PROVIDER)
    get = AsyncMock(side_effect=AssertionError("status read credential"))
    monkeypatch.setattr(binding.vault, "get", get)
    status = await vault_session_command(
        binding.sandbox.control_runtime,
        ["provider-status", PROVIDER],
        sandbox=binding.sandbox,
    )
    assert "owner=current" in status and "https://models.example.invalid" in status
    assert copilot.token not in status
    get.assert_not_awaited()


async def test_copilot_approval_wait_cannot_bind_a_replaced_snapshot(copilot):
    binding = copilot.binding

    async def replace_during_approval(*args):
        current = await copilot.adapter.load(PROVIDER)
        tokens = deepcopy(current.tokens)
        tokens.access_token = "synthetic-replacement"
        tokens.extra["copilot_api_key_info"]["token"] = tokens.access_token
        tokens.extra["copilot_api_key_info"]["endpoints"]["api"] = "https://replacement.invalid"
        assert await copilot.adapter.replace(current, tokens)
        return True

    context = set_tool_permission_context(binding.permissions, approver=replace_during_approval)
    try:
        result = await vault_session_command(
            binding.sandbox.control_runtime,
            ["bind-provider", PROVIDER],
            sandbox=binding.sandbox,
        )
    finally:
        reset_tool_permission_context(context)
    assert result.startswith("Provider OAuth binding failed:")
    assert binding.helper.status(PROVIDER) == []
    assert binding.helper._consumer.bound_providers == frozenset()
    assert (await copilot.adapter.load(PROVIDER)).tokens.access_token == "synthetic-replacement"


async def test_copilot_locked_or_refused_bind_never_publishes_authority(copilot, monkeypatch):
    binding = copilot.binding
    await binding.vault.lock()
    with monkeypatch.context() as patch:
        get = AsyncMock(side_effect=AssertionError("locked bind read credential"))
        patch.setattr(binding.vault, "get", get)
        result = await vault_session_command(
            binding.sandbox.control_runtime,
            ["bind-provider", PROVIDER],
            sandbox=binding.sandbox,
        )
        assert "Unlock the selected Vault" in result
        get.assert_not_awaited()
    assert binding.approvals == []
    await binding.vault.unlock(UnlockSource.keychain())

    async def refuse(*args):
        return False

    context = set_tool_permission_context(binding.permissions, approver=refuse)
    try:
        with pytest.raises(PermissionError, match="not authorized"):
            await binding.helper.bind(PROVIDER)
    finally:
        reset_tool_permission_context(context)
    assert binding.helper._consumer is None and binding.helper.status(PROVIDER) == []


async def test_copilot_refresh_changed_origin_requires_second_explicit_bind(binding, exchange):
    old = await exchange.adapter.load(PROVIDER)
    expired = tokens_from_cache(
        old.tokens.extra["copilot_github_token"],
        {
            "token": old.tokens.access_token,
            "expires_at": 1,
            "endpoints": {"api": "https://old-api.invalid"},
        },
        exchange_url=exchange.url,
    )
    assert await exchange.adapter.replace(old, expired)
    with pytest.raises(OAuthConsumerDeniedError, match="endpoint changed"):
        await binding.helper.bind(PROVIDER)
    assert len(exchange.calls) == 1
    assert binding.helper.status(PROVIDER) == []
    assert PROVIDER not in binding.helper._consumer.bound_providers
    scope = await binding.helper.bind(PROVIDER)
    assert scope["origins"] == [exchange.base]
    assert scope["refresh_url"] == exchange.url
    assert len(binding.approvals) == 2 and len(exchange.calls) == 1
    with binding.helper.scope():
        assert (
            await current_consumer(binding.source, PROVIDER).tokens(PROVIDER)
        ).access_token == "synthetic-copilot-successor"


async def test_copilot_content_transition_preserves_scope_and_retires_old_consumer(copilot):
    binding = copilot.binding
    original = await binding.helper.bind(PROVIDER)
    old = binding.helper._consumer
    transition = None

    def capture():
        nonlocal transition
        transition = binding.helper.begin_transition("content")

    async def quiesce():
        await binding.helper.wait_transition(transition)

    async def finish():
        await binding.helper.finish_transition(transition)

    async def update(recheck):
        recheck()

    await binding.owner.update_content(
        preflight=binding.helper.require_content_continuation,
        capture_consumers=capture,
        quiesce=quiesce,
        update=update,
        start_consumers=finish,
    )
    current = binding.helper.status(PROVIDER)[0]
    assert current["epoch"] > original["epoch"]
    assert current["origins"] == original["origins"]
    assert current["refresh_url"] == original["refresh_url"]
    assert current["owner_admission"] == "current" and len(binding.approvals) == 1
    with pytest.raises(OAuthConsumerDeniedError):
        await old.tokens(PROVIDER)
    with binding.helper.scope():
        assert (
            await current_consumer(binding.source, PROVIDER).tokens(PROVIDER)
        ).access_token == copilot.token
    await binding.owner.lock_network("manual")
    assert binding.helper.status(PROVIDER)[0]["owner_admission"] == "revoked"
