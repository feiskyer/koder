"""Status reads route metadata without opening either credential store."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import pytest

from koder_agent.auth import copilot_cache
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.harness.auth import commands
from tests.auth.test_copilot_vault import cache as cache
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault import token

pytestmark = pytest.mark.asyncio


def forbidden(*args, **kwargs):
    raise AssertionError("status attempted credential access")


async def test_login_pending_status_uses_only_the_route_marker(cache, monkeypatch, capsys):
    await cache.adapter.migrate("github_copilot")
    attempt = await cache.adapter.begin_login("github_copilot")
    with monkeypatch.context() as patch:
        patch.setattr(cache.vault, "get", forbidden)
        patch.setattr(cache.vault, "unlock", forbidden)
        patch.setattr(commands, "get_token_storage", lambda: cache.source)
        await commands.handle_status_json("github_copilot")
        status = json.loads(capsys.readouterr().out)["providers"][0]
        assert status["status"] == "login_pending" and status["login_attempt_recorded"]
        assert status["token_status"] == "not_read"
        assert attempt.nonce not in json.dumps(status)
    assert await cache.adapter.cancel_login(attempt)


@pytest.mark.parametrize("command", ["list", "status", "json"])
async def test_mixed_status_keeps_vault_metadata_separate_from_legacy_tokens(
    cache, monkeypatch, capsys, command
):
    source, vault = cache.source, cache.vault
    await cache.adapter.migrate("github_copilot")
    source.save(token("google"))
    await ProviderOAuthVault(source, vault).migrate("google")
    source.save(replace(token("claude", "legacy"), models_fetched_at=int(time.time() * 1000)))
    load = source.load

    def legacy_only(provider):
        assert provider == "claude"
        return load(provider)

    monkeypatch.setattr(source, "load", legacy_only)
    monkeypatch.setattr(source, "get_all_tokens", forbidden)
    monkeypatch.setattr(vault, "get", forbidden)
    monkeypatch.setattr(vault, "unlock", forbidden)
    monkeypatch.setattr(copilot_cache, "resolve_cache_paths", forbidden)
    monkeypatch.setattr(commands, "get_token_storage", lambda: source)
    monkeypatch.setattr(commands, "get_provider", forbidden)
    monkeypatch.setattr(
        "litellm.llms.github_copilot.authenticator.Authenticator.__init__", forbidden
    )
    if command == "json":
        await commands.handle_status_json()
    elif command == "status":
        await commands.handle_status()
    else:
        await commands.handle_list()
    output = capsys.readouterr().out
    assert all(provider in output for provider in ("github_copilot", "google", "claude"))
    assert "synthetic-github-token" not in output and "synthetic-copilot-api-token" not in output
    assert "sentinel-access" not in output and "sentinel-refresh" not in output
    if command == "json":
        providers = {entry["provider"]: entry for entry in json.loads(output)["providers"]}
        assert providers["claude"]["status"] == "valid"
        for name in ("google", "github_copilot"):
            status = providers[name]
            assert status["storage"] == "vault" and status["status"] == "vault_managed"
            assert status["token_status"] == "not_read"
            assert "has_access_token" not in status
            assert status["vault_path"] == str(vault.path.absolute())
    assert not any(len(call) > 2 and call[2] == "github_copilot" for call in cache.secure.calls)


@pytest.mark.parametrize(
    "change,expected",
    [("pending", "migration_pending"), ("invalid", "route_invalid"), ("missing", "vault_missing")],
)
async def test_unusable_route_never_falls_back_to_restored_native_cache(
    cache, monkeypatch, capsys, change, expected
):
    await cache.adapter.migrate("github_copilot")
    path = cache.source.vault_route_path("github_copilot")
    if change == "pending":
        route = json.loads(path.read_text())
        route.update(phase="pending", cleanup_complete=False)
        path.write_text(json.dumps(route))
    elif change == "invalid":
        path.write_text('{"token":"do-not-print-invalid-route"}')
    else:
        cache.vault.path.unlink()
    cache.paths.access_token_file.write_text("restored-secret")
    cache.paths.api_key_file.write_text('{"token":"restored-secret","expires_at":9999999999}')
    monkeypatch.setattr(commands, "get_token_storage", lambda: cache.source)
    monkeypatch.setattr(cache.source, "load", forbidden)
    monkeypatch.setattr(cache.vault, "get", forbidden)
    monkeypatch.setattr(cache.vault, "unlock", forbidden)
    monkeypatch.setattr(copilot_cache, "resolve_cache_paths", forbidden)
    status = commands._github_copilot_status_dict()
    assert status["status"] == expected and status["token_status"] == "not_read"
    await commands.handle_status_json("copilot")
    output = capsys.readouterr().out
    assert json.loads(output)["providers"][0]["status"] == expected
    assert "restored-secret" not in output and "do-not-print-invalid-route" not in output


async def test_unmigrated_copilot_status_keeps_fields_without_constructing_cache_owner(
    cache, monkeypatch, capsys
):
    monkeypatch.setattr(commands, "get_token_storage", lambda: cache.source)
    monkeypatch.setattr(
        "litellm.llms.github_copilot.authenticator.Authenticator.__init__", forbidden
    )
    status = commands._github_copilot_status_dict()
    assert status == {
        "provider": "github_copilot",
        "status": "valid",
        "has_access_token": True,
        "expires_at": float(cache.info["expires_at"]),
        "token_cache": str(cache.paths.token_dir),
    }
    cache.paths.access_token_file.unlink()
    cache.paths.api_key_file.unlink()
    cache.paths.token_dir.rmdir()
    await commands.handle_status("copilot")
    assert not cache.paths.token_dir.exists()
    assert "NEEDS LOGIN" in capsys.readouterr().out


async def test_all_status_does_not_discover_unmigrated_native_caches(cache, monkeypatch, capsys):
    monkeypatch.setattr(commands, "get_token_storage", lambda: cache.source)
    monkeypatch.setattr(copilot_cache, "resolve_cache_paths", forbidden)
    cache.source._use_keychain = True
    assert cache.source.list_providers() == []
    await commands.handle_status_json()
    assert json.loads(capsys.readouterr().out) == {"providers": []}
    assert not any(len(call) > 2 and call[2] == "github_copilot" for call in cache.secure.calls)
