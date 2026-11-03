"""Local TLS/SDK smoke tests for the Docker acceptance fixture, not Docker proof."""

from contextvars import ContextVar
from types import SimpleNamespace

import aiohttp
import pytest
from agents import Runner

from koder_agent.agentic.agent import create_dev_agent
from koder_agent.auth import client_integration, providers
from koder_agent.auth.base import OAuthTokens
from koder_agent.auth.oauth_session import ProviderOAuthConsumer
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.providers.claude import ClaudeOAuthLLM
from koder_agent.auth.token_storage import TokenStorage
from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.harness.sandbox.control import Phase
from koder_agent.mcp import MCPServerSet
from scripts.docker_provider_oauth_checks import provider_peer, verified_session_factory
from tests.auth.test_vault import FakeKeychain


def runtime_state():
    return SimpleNamespace(
        control=SimpleNamespace(phase=Phase.RUN, epoch=2),
        _closing_compute=ContextVar("fixture-closing", default=False),
    )


@pytest.mark.asyncio
async def test_fixture_requires_private_ca_and_exact_authorization(tmp_path):
    runtime = runtime_state()
    async with provider_peer(tmp_path, lambda: runtime) as peer:
        payload = {"messages": [{"role": "user", "content": "synthetic request"}]}
        async with aiohttp.ClientSession(trust_env=False) as session:
            with pytest.raises(aiohttp.ClientConnectorCertificateError):
                await session.post(peer.origin + "/v1/messages", json=payload)
        assert peer.requests == []
        async with verified_session_factory(peer.client_context)(trust_env=False) as session:
            async with session.post(
                peer.origin + "/v1/messages",
                json=payload,
                headers={"Authorization": "Bearer incorrect-synthetic-value"},
            ) as response:
                assert response.status == 401
        assert peer.requests[0]["authorized"] is False
        assert peer.requests[0]["tls_version"]
    assert peer.closed and not peer.ca_path.parent.exists()


@pytest.mark.asyncio
async def test_fixture_serves_actual_provider_sdk_run_and_memory_response(tmp_path, monkeypatch):
    runtime = runtime_state()
    owner = MCPServerSet()
    vault = SecretStore(tmp_path / "vault.enc", secure_storage=FakeKeychain())
    await vault.unlock(UnlockSource.passphrase(b"synthetic-fixture-passphrase"))
    consumer = None
    try:
        async with provider_peer(tmp_path, lambda: runtime) as peer:
            source = TokenStorage(tmp_path / "tokens")
            source._use_keychain = False
            source.save(OAuthTokens("claude", peer.secret, "synthetic-refresh", 9_999_999_999_999))
            adapter = ProviderOAuthVault(source, vault)
            await adapter.migrate("claude")
            consumer = ProviderOAuthConsumer(adapter, lambda: None)
            await consumer.bind("claude", origins=(peer.origin,))
            monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
            monkeypatch.setattr(providers, "_claude_oauth_llm", ClaudeOAuthLLM())
            monkeypatch.setattr("koder_agent.auth.providers.claude.ANTHROPIC_API_BASE", peer.origin)
            monkeypatch.setattr(
                aiohttp, "ClientSession", verified_session_factory(peer.client_context)
            )
            with consumer.scope():
                agent = await create_dev_agent(
                    [],
                    instructions_override="Return a brief confirmation.",
                    model_override="claude/claude-sonnet-4-5",
                    _mcp_servers=owner,
                )
                result = await Runner.run(agent, "synthetic RUN request")
                assert result.final_output == "Provider request authorized"
                peer.stage = "normal-close"
                runtime.control.phase = Phase.CLOSING
                runtime.control.epoch = 3
                result = await Runner.run(agent, "synthetic memory request")
                assert (
                    '"rollout_slug"' in result.final_output
                    and '"raw_memory"' in result.final_output
                )
            assert [item["phase"] for item in peer.requests] == ["RUN", "CLOSING"]
            assert all(item["authorized"] and item["tls_version"] for item in peer.requests)
        assert peer.closed and not peer.ca_path.parent.exists()
    finally:
        if consumer is not None:
            await consumer.aclose()
        await owner.aclose()
        await vault.lock()
