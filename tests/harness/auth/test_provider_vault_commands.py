from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from koder_agent.cli import _build_cli_parser
from koder_agent.harness.auth.vault_commands import handle_vault_subcommand, vault_session_command
from tests.auth.test_copilot_vault import cache as cache
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault import token
from tests.harness.auth.test_vault_commands import input_fd
from tests.harness.sandbox.test_provider_auth import binding as binding


@pytest.mark.asyncio
async def test_public_cli_migrates_copilot_pair_and_reports_exact_sources(cache, capsys):
    args = _build_cli_parser("vault").parse_args(["vault", "migrate-provider", "github_copilot"])
    assert await handle_vault_subcommand(args, store=cache.vault, source=cache.source) == 0
    output = capsys.readouterr()
    assert "Migrated provider github_copilot" in output.out
    assert str(cache.paths.access_token_file) in output.out
    assert str(cache.paths.api_key_file) in output.out
    assert not cache.paths.access_token_file.exists() and not cache.paths.api_key_file.exists()
    assert "synthetic-github-token" not in output.out + output.err
    assert "synthetic-copilot-api-token" not in output.out + output.err
    assert not cache.vault.is_unlocked


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["google", "claude", "chatgpt", "antigravity"])
async def test_cli_migrates_only_selected_provider_without_printing_tokens(setup, provider, capsys):
    source, vault, _ = setup
    selected = token(provider)
    source.save(selected)
    args = _build_cli_parser("vault").parse_args(["vault", "migrate-provider", provider])
    assert await handle_vault_subcommand(args, store=vault, source=source) == 0
    assert not source._get_token_path(provider).exists()
    route = json.loads(source.vault_route_path(provider).read_text())
    assert route["phase"] == "active" and route["cleanup_complete"]
    output = capsys.readouterr()
    assert f"Migrated provider {provider}" in output.out
    assert selected.access_token not in output.out + output.err
    assert selected.refresh_token not in output.out + output.err
    assert not vault.is_unlocked


@pytest.mark.asyncio
async def test_session_migration_does_not_bind_workspace_or_lock_session_vault(setup):
    source, vault, _ = setup
    source.save(token())
    runtime = SimpleNamespace(vault=vault)
    result = await vault_session_command(runtime, ["migrate-provider", "google"], source=source)
    assert "Migrated provider google" in result
    assert vault.is_unlocked
    assert "none" in await vault_session_command(runtime, ["provider-status"])


@pytest.mark.asyncio
async def test_session_bind_and_status_use_same_owned_helper(binding, monkeypatch):
    sandbox = binding.sandbox
    sandbox._provider_auth = binding.helper
    runtime = sandbox.control_runtime
    result = await vault_session_command(runtime, ["bind-provider", "google"], sandbox=sandbox)
    assert "Provider OAuth bound: google" in result
    monkeypatch.setattr(
        binding.helper, "bind", lambda *args: (_ for _ in ()).throw(AssertionError("status bound"))
    )
    status = await vault_session_command(runtime, ["provider-status", "google"], sandbox=sandbox)
    assert "owner=current" in status and "status does not refresh" in status
    assert "sentinel" not in status


@pytest.mark.parametrize("provider", ["google", "github_copilot"])
def test_actual_cli_process_migrates_file_backed_record(
    tmp_path, python_child_environment, provider
):
    home = tmp_path / "home"
    tokens = home / ".koder" / "tokens"
    tokens.mkdir(parents=True, mode=0o700)
    original = token()
    if provider == "google":
        sources = [tokens / "google.json"]
        sources[0].write_text(json.dumps(original.to_dict()))
    else:
        cache_dir = home / "native-copilot"
        cache_dir.mkdir(mode=0o700)
        sources = [cache_dir / "access-token", cache_dir / "api-key.json"]
        sources[0].write_text(original.refresh_token)
        sources[1].write_text(
            json.dumps({"token": original.access_token, "expires_at": original.expires_at / 1000})
        )
    for source in sources:
        source.chmod(0o600)
    environment = {
        **python_child_environment,
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_CACHE_HOME": str(home / "cache"),
        "XDG_DATA_HOME": str(home / "data"),
    }
    if provider == "github_copilot":
        environment.update(
            GITHUB_COPILOT_TOKEN_DIR=str(cache_dir),
            GITHUB_COPILOT_ACCESS_TOKEN_FILE="access-token",
            GITHUB_COPILOT_API_KEY_FILE="api-key.json",
            GITHUB_COPILOT_API_KEY_URL="https://issuer.invalid/token",
        )
    # The real CLI runs with its native Keychain boundary replaced; no real
    # profile or Keychain item is read while exercising file-backed migration.
    launch = (
        "from koder_agent.auth.secure_storage import SecureStorage;"
        "SecureStorage.is_available=lambda self:False;"
        "import runpy;runpy.run_module('koder_agent.cli',run_name='__main__')"
    )

    def call(action, *extra):
        with input_fd(tmp_path / "unlock", b"synthetic-passphrase") as descriptor:
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    launch,
                    "vault",
                    action,
                    *extra,
                    "--unlock-fd",
                    str(descriptor),
                ],
                cwd=tmp_path,
                env=environment,
                pass_fds=(descriptor,),
                capture_output=True,
                text=True,
                timeout=30,
            )
        assert result.returncode == 0, result.stdout + result.stderr
        assert original.access_token not in result.stdout + result.stderr
        assert original.refresh_token not in result.stdout + result.stderr
        return result.stdout

    assert "Initialized encrypted Vault" in call("init")
    assert f"Migrated provider {provider}" in call("migrate-provider", provider)
    assert all(not source.exists() for source in sources)
    route = json.loads((tokens / f".{provider}.vault.json").read_text())
    assert route["phase"] == "active"
    assert f"oauth/provider/{provider}/" in call("list")
    assert route["cleanup_complete"]
