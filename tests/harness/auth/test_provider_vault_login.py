"""Operator auth selects the routed Vault and never returns to native caches."""

from __future__ import annotations

import asyncio
import io
import json
import ssl
import sys
import time
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from aiohttp import web
from rich.console import Console

from koder_agent.auth import client_integration, token_storage
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import TokenStorage
from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.cli import _build_cli_parser
from koder_agent.harness.auth import commands, provider_vault
from koder_agent.harness.sandbox.proxy import _RuntimeCA
from tests.auth.test_oauth_vault import Keychain, token
from tests.harness.auth.test_vault_commands import input_fd

pytestmark = pytest.mark.asyncio
PROVIDER = "github_copilot"
PASSPHRASE = b"synthetic-routed-vault-passphrase"


@pytest_asyncio.fixture
async def routed(tmp_path, monkeypatch):
    secure = Keychain()
    monkeypatch.setattr(token_storage, "SecureStorage", lambda: secure)
    source = TokenStorage(tmp_path / "tokens")
    source._use_keychain = False
    for module in (commands, client_integration, token_storage):
        monkeypatch.setattr(module, "get_token_storage", lambda: source)
    vault = SecretStore(tmp_path / "selected" / "vault.enc", secure_storage=secure)
    await vault.unlock(UnlockSource.passphrase(PASSPHRASE))
    cache = tmp_path / "native"
    cache.mkdir()
    (cache / "access-token").write_text("synthetic-old-github")
    (cache / "api-key.json").write_text(
        json.dumps({"token": "synthetic-old-api", "expires_at": int(time.time()) + 3600})
    )
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(cache))
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_FILE", "api-key.json")
    monkeypatch.setenv("GITHUB_COPILOT_DEVICE_CODE_URL", "https://login.invalid/device/code")
    monkeypatch.setenv(
        "GITHUB_COPILOT_ACCESS_TOKEN_URL", "https://login.invalid/oauth/access_token"
    )
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", "https://issuer.invalid/copilot-token")
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate(PROVIDER)
    (cache / "access-token").write_text("poison-native-github")
    (cache / "api-key.json").write_text("poison-native-api")
    state = SimpleNamespace(
        source=source,
        vault=vault,
        adapter=adapter,
        secure=secure,
        cache=cache,
        calls=[],
        clients=[],
        opened=[],
        block=False,
        entered=asyncio.Event(),
        release=asyncio.Event(),
    )
    output = io.StringIO()
    monkeypatch.setattr(commands, "console", Console(file=output, force_terminal=False, width=120))
    state.output = output
    native_client = httpx.AsyncClient
    state.native_client = native_client

    async def handle(request):
        state.calls.append((request.method, request.url.path))
        if request.url.path == "/device/code":
            return httpx.Response(
                200,
                json={
                    "device_code": "private-device",
                    "user_code": "DISPLAY-CODE",
                    "verification_uri": "https://login.invalid/activate",
                    "interval": 0.01,
                },
            )
        if request.url.path == "/oauth/access_token":
            state.entered.set()
            if state.block:
                await state.release.wait()
            return httpx.Response(200, json={"access_token": "synthetic-new-github"})
        assert request.url.path == "/copilot-token"
        return httpx.Response(
            200,
            json={
                "token": "synthetic-new-api",
                "expires_at": int(time.time()) + 3600,
                "endpoints": {"api": "https://api.invalid"},
            },
        )

    def client(**kwargs):
        result = native_client(transport=httpx.MockTransport(handle), **kwargs)
        state.clients.append(result)
        return result

    def selected(path):
        result = SecretStore(path, secure_storage=secure)
        state.opened.append(result)
        return result

    def forbidden(*args, **kwargs):
        raise AssertionError("migrated auth opened native SDK cache")

    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(provider_vault, "SecretStore", selected)
    monkeypatch.setattr(
        "litellm.llms.github_copilot.authenticator.Authenticator.__init__", forbidden
    )
    try:
        yield state
    finally:
        state.release.set()
        for client in state.clients:
            assert client.is_closed
        for store in state.opened:
            assert not store.is_unlocked
        await vault.lock()


@pytest.mark.parametrize("global_flag", [False, True])
async def test_cli_login_unlocks_only_nondefault_route_and_keeps_native_files(
    routed, tmp_path, global_flag
):
    await routed.vault.lock()
    default = SimpleNamespace(path=tmp_path / "unrelated-default.enc")
    with input_fd(tmp_path / "unlock", PASSPHRASE) as descriptor:
        argv = (
            ["--vault-unlock-fd", str(descriptor), "auth", "login", PROVIDER]
            if global_flag
            else ["auth", "login", PROVIDER, "--unlock-fd", str(descriptor)]
        )
        args = _build_cli_parser("auth").parse_args(argv)
        assert (
            await commands.handle_auth_subcommand(
                args, runtime=SimpleNamespace(vault=default), source=routed.source
            )
            == 0
        )
    assert [store.path for store in routed.opened] == [routed.vault.path]
    await routed.vault.unlock(UnlockSource.passphrase(PASSPHRASE))
    current = await routed.adapter.load(PROVIDER)
    assert current.tokens.access_token == "synthetic-new-api"
    assert current.tokens.extra["copilot_github_token"] == "synthetic-new-github"
    assert (routed.cache / "access-token").read_text() == "poison-native-github"
    assert (routed.cache / "api-key.json").read_text() == "poison-native-api"
    assert len(routed.calls) == 3
    assert "Vault:" in routed.output.getvalue()
    assert not any(
        value in routed.output.getvalue()
        for value in ("synthetic-new-api", "synthetic-new-github", PASSPHRASE.decode())
    )


async def test_revoke_cancels_inflight_login_and_fresh_login_can_replace_absence(routed):
    routed.block = True
    signing = asyncio.create_task(
        commands.handle_login(PROVIDER, source=routed.source, store=routed.vault)
    )
    await asyncio.wait_for(routed.entered.wait(), 2)
    try:
        assert await commands.handle_revoke(PROVIDER, source=routed.source, store=routed.vault)
    finally:
        routed.release.set()
    assert not await signing
    assert await routed.adapter.load(PROVIDER) is None
    routed.block = False
    assert await commands.handle_login(PROVIDER, source=routed.source, store=routed.vault)
    assert (await routed.adapter.load(PROVIDER)).tokens.access_token == "synthetic-new-api"
    assert "GitHub OAuth app authorization is unchanged" in routed.output.getvalue()


async def test_migrated_login_rejects_plaintext_exchange_before_device_request(routed, monkeypatch):
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", "http://issuer.invalid/copilot-token")
    assert not await commands.handle_login(PROVIDER, source=routed.source, store=routed.vault)
    assert routed.calls == []
    assert (await routed.adapter.load(PROVIDER)).tokens.access_token == "synthetic-old-api"


async def test_existing_provider_vault_login_and_server_revoke_keep_original_flow(
    routed, monkeypatch
):
    from unittest.mock import AsyncMock

    routed.source.save(token("google"))
    await routed.adapter.migrate("google")
    acquire = AsyncMock(return_value=token("google", "new"))
    monkeypatch.setattr(commands, "_acquire_login_tokens", acquire)
    remote = AsyncMock(return_value=True)
    monkeypatch.setattr(
        "koder_agent.auth.providers.get_provider", lambda _: SimpleNamespace(revoke_token=remote)
    )
    assert await commands.handle_login("google", source=routed.source, store=routed.vault)
    assert (await routed.adapter.load("google")).tokens.access_token == "sentinel-access-new"
    assert await commands.handle_revoke("google", source=routed.source, store=routed.vault)
    remote.assert_awaited_once_with("sentinel-refresh-new")
    assert await routed.adapter.load("google") is None
    monkeypatch.setattr(sys, "stdin", io.StringIO("synthetic-stdin-token\n"))
    args = _build_cli_parser("auth").parse_args(["auth", "login", "google", "--token", "-"])
    assert (
        await commands.handle_auth_subcommand(args, source=routed.source, store=routed.vault) == 0
    )
    stored = await routed.adapter.load("google")
    assert (
        stored.tokens.access_token == "synthetic-stdin-token" and stored.tokens.refresh_token == ""
    )
    args.token = "synthetic-argv-token"
    assert (
        await commands.handle_auth_subcommand(args, source=routed.source, store=routed.vault) == 1
    )
    assert (await routed.adapter.load("google")).record == stored.record


async def test_actual_tls_device_flow_freezes_endpoints_and_publishes_to_vault(
    routed, tmp_path, monkeypatch
):
    calls = []
    directory = tmp_path / "issuer-ca"
    directory.mkdir(mode=0o700)
    ca = _RuntimeCA(directory, maximum_hosts=1)

    async def handle(request):
        calls.append(
            (
                request.method,
                request.path,
                request.headers.get("Authorization"),
                await request.read(),
            )
        )
        if request.path == "/device/code":
            monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", "https://unapproved.invalid/token")
            return web.json_response(
                {
                    "device_code": "private-device",
                    "user_code": "DISPLAY",
                    "verification_uri": "https://example.invalid/activate",
                    "interval": 0.01,
                }
            )
        if request.path == "/oauth/access_token":
            return web.json_response({"access_token": "synthetic-tls-github"})
        return web.json_response(
            {
                "token": "synthetic-tls-api",
                "expires_at": int(time.time()) + 3600,
                "endpoints": {"api": "https://api.invalid"},
            }
        )

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ca.context("127.0.0.1")).start()
    base = f"https://127.0.0.1:{runner.addresses[0][1]}"
    monkeypatch.setenv("GITHUB_COPILOT_DEVICE_CODE_URL", base + "/device/code")
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", base + "/oauth/access_token")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", base + "/copilot-token")
    context = ssl.create_default_context(cafile=ca.ca_certificate)

    def client(**kwargs):
        value = routed.native_client(verify=context, trust_env=False, **kwargs)
        routed.clients.append(value)
        return value

    monkeypatch.setattr(httpx, "AsyncClient", client)
    try:
        assert await commands.handle_login(PROVIDER, source=routed.source, store=routed.vault)
        current = await routed.adapter.load(PROVIDER)
        assert current.tokens.access_token == "synthetic-tls-api"
        assert current.tokens.extra["copilot_exchange_url"] == base + "/copilot-token"
        assert [item[:2] for item in calls] == [
            ("POST", "/device/code"),
            ("POST", "/oauth/access_token"),
            ("GET", "/copilot-token"),
        ]
        assert calls[-1][2] == "token synthetic-tls-github"
        assert (routed.cache / "api-key.json").read_text() == "poison-native-api"
        assert "synthetic-tls" not in routed.output.getvalue()
    finally:
        await runner.cleanup()
        assert not runner.sites


async def test_actual_cli_uses_global_fd_for_route_vault_then_revokes_locally(
    routed, tmp_path, python_child_environment
):
    await routed.vault.lock()
    home = tmp_path / "child-home"
    home.mkdir()
    script = r"""
import sys, time
from pathlib import Path
from koder_agent.auth import secure_storage, token_storage, client_integration, github_copilot
from koder_agent.harness.auth import commands
secure_storage.SecureStorage.is_available = lambda self: False
source = token_storage.TokenStorage(Path(sys.argv.pop(1)))
token_storage.get_token_storage = lambda: source
client_integration.get_token_storage = lambda: source
commands.get_token_storage = lambda: source
async def acquire(timeout, *, on_device_code, exchange_url=None):
    on_device_code('https://login.invalid/activate', 'DISPLAY-CODE')
    return github_copilot.CopilotCredentials('synthetic-process-github', {'token': 'synthetic-process-api', 'expires_at': int(time.time())+3600, 'endpoints': {'api': 'https://api.invalid'}}, 'https://issuer.invalid/copilot-token')
github_copilot.acquire_credentials = acquire
from koder_agent.cli import run
run()
"""
    environment = {
        **python_child_environment,
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_CACHE_HOME": str(home / "cache"),
        "XDG_DATA_HOME": str(home / "data"),
        "KODER_AUTH_TOKEN": "",
    }
    for action in ("login", "revoke"):
        with input_fd(tmp_path / (action + "-unlock"), PASSPHRASE) as descriptor:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                script,
                str(routed.source.base_dir),
                "--vault-unlock-fd",
                str(descriptor),
                "auth",
                action,
                PROVIDER,
                cwd=tmp_path,
                env=environment,
                pass_fds=(descriptor,),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(), 30)
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        assert process.returncode == 0, stderr.decode()
        assert not any(
            secret in stdout + stderr
            for secret in (PASSPHRASE, b"synthetic-process-github", b"synthetic-process-api")
        )
    assert not (home / ".koder/vault/v1/vault.enc").exists()
    await routed.vault.unlock(UnlockSource.passphrase(PASSPHRASE))
    assert await routed.adapter.load(PROVIDER) is None
    assert (routed.cache / "api-key.json").read_text() == "poison-native-api"
