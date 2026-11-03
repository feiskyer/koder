"""Provider and MCP grants share real runtime control and Vault lifecycle.

The reused fixture uses NoProcessCompute for compute allocation/snapshot only.
Runtime orchestration, policy, controls, encrypted Vault and MCP SDK/TLS are real.
Provider token authorization is exercised here; Provider model HTTP is covered
by its separate TLS and Docker acceptance tests.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import TokenStorage
from koder_agent.auth.vault import CredentialRecord, VaultError
from koder_agent.harness.auth.vault_commands import vault_session_command
from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError
from tests.auth.test_oauth_vault import Keychain, token
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.harness.sandbox.test_mcp_runtime_auth import runtime_binding as runtime_binding
from tests.mcp.test_managed_http import fixture as fixture


@pytest_asyncio.fixture
async def mixed(runtime_binding, tmp_path, monkeypatch):
    env = runtime_binding
    owner = await env.load()
    assert (await env.command("bind-mcp", env.selected_config.name)).startswith("MCP OAuth bound:")
    secure = Keychain()
    monkeypatch.setattr("koder_agent.auth.token_storage.SecureStorage", lambda: secure)
    source = TokenStorage(tmp_path / "mixed-provider-tokens")
    source._use_keychain = False
    original = token("google", "mixed")
    source.save(original)
    adapter = ProviderOAuthVault(source, env.vault)
    await adapter.migrate("google")
    result = await vault_session_command(
        env.controls, ["bind-provider", "google"], sandbox=env.runtime, source=source
    )
    assert result.startswith("Provider OAuth bound: google")
    provider = env.runtime._provider_auth
    assert provider._consumer.bound_providers == {"google"}
    assert env.runtime.control.model_allowed
    try:
        yield SimpleNamespace(
            **vars(env),
            owner=owner,
            provider=provider,
            provider_adapter=adapter,
            provider_token=original,
        )
    finally:
        await env.runtime.aclose()
        assert provider._consumer is None and provider._transition is None
        assert env.runtime._mcp_auth._close_task.done()
        assert not env.runtime._mcp_auth._grants
        assert owner.is_closed and not env.runtime.control._activities


@pytest.mark.asyncio
async def test_mixed_grants_capture_together_and_resume_on_same_runtime(mixed, monkeypatch):
    env = mixed
    runtime, control = env.runtime, env.runtime.control
    mcp = runtime._mcp_auth
    old_provider = env.provider._consumer
    old_mcp = runtime.mcp_oauth_consumer(env.selected_config)
    handle = env.owner[0]
    transport = handle._koder_current_transport()
    before = control.capture()
    approvals = len(env.approvals)
    captured, settled = set(), set()

    for name, helper in (("provider", env.provider), ("mcp", mcp)):
        begin, wait = helper.begin_transition, helper.wait_transition

        def capture(*args, name=name, begin=begin, **kwargs):
            assert control._authority_lock.locked() and control._content_update_active
            assert control.phase == Phase.RUN and control.epoch == before.epoch
            assert not control.model_allowed
            result = begin(*args, **kwargs)
            captured.add(name)
            return result

        async def settle(*args, name=name, wait=wait, **kwargs):
            assert captured == {"provider", "mcp"}
            assert control.phase == Phase.SEALING and control.epoch == before.epoch + 1
            assert old_provider._revoked and old_mcp._revoked
            await wait(*args, **kwargs)
            settled.add(name)

        monkeypatch.setattr(helper, "begin_transition", capture)
        monkeypatch.setattr(helper, "wait_transition", settle)

    finish_provider = env.provider.finish_transition

    async def finish(*args, **kwargs):
        await finish_provider(*args, **kwargs)
        assert control.phase == Phase.RUN and not control.model_allowed
        current = env.provider._consumer
        assert current is not old_provider
        # The Provider watcher must survive while required MCP is still unready.
        assert env.selected_config.name not in control.ready_mcp
        await asyncio.sleep(0.35)
        assert current.bound_providers == {"google"} and not current._watcher.done()
        with pytest.raises(OAuthConsumerDeniedError, match="ready model"):
            await current.tokens("google")

    monkeypatch.setattr(env.provider, "finish_transition", finish)

    async def operation(recheck):
        recheck()
        assert settled == {"provider", "mcp"}
        assert control.phase == Phase.SEALING
        assert transport.session is None
        with pytest.raises(OAuthConsumerDeniedError):
            await old_provider.tokens("google")
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await old_mcp.prepare_request("POST", env.selected_config.url, (), b"{}")
        return "mixed-auth-content-confirmed"

    assert await runtime._update_content_owned(operation) == "mixed-auth-content-confirmed"
    assert runtime.control is control and runtime.workspace is env.compute
    assert runtime._provider_auth is env.provider
    assert control.identity == before.identity and control.epoch == before.epoch + 1
    assert control.model_allowed and not control._content_update_active
    assert runtime._mcp_owners[0] is env.owner and env.owner[0] is handle
    assert handle._koder_current_transport() is not transport
    assert len(env.approvals) == approvals
    assert env.provider._consumer is not old_provider
    assert env.provider._admission.epoch == control.epoch
    assert runtime.mcp_oauth_consumer(env.selected_config).admission.epoch == control.epoch
    assert (
        await env.provider._consumer.tokens("google")
    ).access_token == env.provider_token.access_token
    assert (await handle.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["replace-provider", "lock-vault"])
async def test_mixed_grants_do_not_partially_resume_after_vault_change(
    mixed, monkeypatch, mutation
):
    env = mixed
    runtime, control = env.runtime, env.runtime.control
    old_provider = env.provider._consumer
    old_mcp = runtime.mcp_oauth_consumer(env.selected_config)
    snapshot = await env.provider_adapter.load("google")
    approvals = len(env.approvals)
    restored_mcp = []
    finish_mcp = runtime._mcp_auth.finish_transition

    async def finish(*args, **kwargs):
        await finish_mcp(*args, **kwargs)
        restored_mcp.append(runtime.mcp_oauth_consumer(env.selected_config))

    monkeypatch.setattr(runtime._mcp_auth, "finish_transition", finish)

    async def operation(recheck):
        recheck()
        assert control.phase == Phase.SEALING
        if mutation == "lock-vault":
            await env.vault.lock()
        else:
            await env.vault.put_record(
                CredentialRecord(
                    snapshot.record.ref, snapshot.record.value, metadata=snapshot.record.metadata
                ),
                expected_revision=snapshot.record.revision,
            )
        return "no-content-write-in-this-auth-test"

    with pytest.raises(
        (PermissionError, VaultError, OAuthConsumerDeniedError, MCPOAuthConsumerDeniedError)
    ):
        await runtime._update_content_owned(operation)
    assert control.phase == Phase.LOCKED and not control.model_allowed
    assert len(env.approvals) == approvals
    assert runtime.mcp_oauth_consumer(env.selected_config) is None
    assert env.provider._revoked and env.provider._transition is None
    assert all(scope["owner_admission"] == "revoked" for scope in runtime._mcp_auth.status())
    assert all(scope["owner_admission"] == "revoked" for scope in env.provider.status())
    if mutation == "replace-provider":
        assert len(restored_mcp) == 1 and restored_mcp[0]._revoked
    else:
        assert restored_mcp == []
    with pytest.raises(ControlDeniedError):
        control.require_model()
    with pytest.raises(OAuthConsumerDeniedError):
        await old_provider.tokens("google")
    with pytest.raises(MCPOAuthConsumerDeniedError):
        await old_mcp.prepare_request("POST", env.selected_config.url, (), b"{}")
