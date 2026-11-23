"""``/api/accounts``: provider sign-in and the Vault, without ever returning a secret."""

import asyncio
import json
import socket
import time

import aiohttp
import httpx
import pytest

from koder_agent.auth.base import OAuthResult, OAuthTokens

ACCESS = "access-secret-value"
REFRESH = "refresh-secret-value"
SECRETS = (ACCESS, REFRESH, "gho-github-secret", "copilot-api-secret", "vault-secret-value")
PROVIDER_ENVIRONMENT = (
    "KODER_MODEL",
    "KODER_API_KEY",
    "KODER_BASE_URL",
    "OPENAI_API_KEY",
    "GITHUB_COPILOT_TOKEN_DIR",
    "GITHUB_COPILOT_ACCESS_TOKEN_FILE",
    "GITHUB_COPILOT_API_KEY_FILE",
)


@pytest.fixture(autouse=True)
def tokens(_isolated_user_home, monkeypatch):
    """This test's token store: files under its home, never the macOS Keychain."""
    from koder_agent.auth import token_storage

    for name in PROVIDER_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    storage = token_storage.TokenStorage(_isolated_user_home / ".koder" / "tokens")
    storage._use_keychain = False
    monkeypatch.setattr(token_storage, "_token_storage", storage)
    return storage


@pytest.fixture
def commands():
    from koder_agent.harness.auth import commands

    return commands


def _signed_in(provider="chatgpt", **changes):
    values = {
        "provider": provider,
        "access_token": ACCESS,
        "refresh_token": REFRESH,
        "expires_at": int(time.time() * 1000) + 3_600_000,
        "email": "user@example.com",
        "models": ["gpt-5.1-codex", "gpt-4.1"],
    }
    return OAuthTokens(**{**values, **changes})


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


async def _accounts(api):
    response = await api.get("/api/accounts")
    text = await response.text()
    assert response.status == 200, text
    assert not any(secret in text for secret in SECRETS)
    payload = json.loads(text)
    return payload, {entry["id"]: entry for entry in payload["providers"]}


async def _settled(api, login_id):
    """The sign-in once it has left ``pending``."""
    for _ in range(400):
        response = await api.get(f"/api/accounts/login/{login_id}")
        payload = await response.json()
        assert response.status == 200, payload
        if payload["state"] != "pending":
            return payload
        await asyncio.sleep(0.01)
    raise AssertionError("the sign-in did not finish")


class FakeProvider:
    """A browser-flow provider whose token endpoint is this object."""

    callback_path = "/auth/callback"

    def __init__(self, port=None):
        self.callback_port = port or _free_port()
        self.redirect_uri = f"http://localhost:{self.callback_port}{self.callback_path}"
        self.exchanged = []
        self.revoked = []

    def get_authorization_url(self):
        return "https://auth.example.invalid/authorize?state=expected-state", "pkce-verifier"

    async def exchange_code(self, code, verifier):
        self.exchanged.append((code, verifier))
        if code == "refused":
            return OAuthResult(success=False, error="Token exchange failed (400): invalid_grant")
        return OAuthResult(success=True, tokens=_signed_in(models=[]))

    async def list_models(self, _access_token):
        return ["gpt-5.1-codex"], {"source": "api"}

    async def revoke_token(self, token):
        self.revoked.append(token)
        return True


@pytest.fixture
def provider(commands, monkeypatch):
    fake = FakeProvider()
    monkeypatch.setattr(commands, "get_provider", lambda _provider_id: fake)
    return fake


async def _redirect(provider, query):
    """What the provider's sign-in page does last: send the browser to the callback."""
    async with aiohttp.ClientSession() as browser:
        async with browser.get(f"{provider.redirect_uri}?{query}") as response:
            return response.status


# -- listing ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_empty_home_lists_every_provider_signed_out(api):
    payload, providers = await _accounts(api)

    assert list(providers) == [
        "google",
        "claude",
        "chatgpt",
        "antigravity",
        "github_copilot",
        "openai",
    ]
    assert {key: entry["flow"] for key, entry in providers.items()} == {
        "google": "browser",
        "claude": "browser",
        "chatgpt": "browser",
        "antigravity": "browser",
        "github_copilot": "device",
        "openai": "key",
    }
    assert not any(entry["stored"] or entry["account"] for entry in providers.values())
    assert providers["chatgpt"]["name"] == "ChatGPT"
    assert providers["chatgpt"]["description"] == "ChatGPT Plus/Pro subscription"
    assert providers["chatgpt"]["callback_local"] is True
    assert providers["chatgpt"]["callback_url"] == "http://localhost:1455/auth/callback"
    assert providers["chatgpt"]["terminal_only"] is False
    # Claude's code is pasted into the terminal prompt; the page says so instead of faking it.
    assert providers["claude"]["terminal_only"] is True
    assert providers["claude"]["command"] == "koder auth login claude"
    assert providers["claude"]["callback_local"] is False
    assert providers["github_copilot"]["status"] == "needs_login"
    # The default model's provider takes an API key, and none is set here.
    assert payload["model"] == {"provider": "openai", "name": "gpt-4.1", "error": None}
    assert providers["openai"]["in_use"] is True
    assert providers["openai"]["key_env"] == "OPENAI_API_KEY"
    assert providers["openai"]["status"] == "not_configured"
    assert [key for key, entry in providers.items() if entry["in_use"]] == ["openai"]


@pytest.mark.asyncio
async def test_a_stored_credential_is_described_and_its_tokens_are_not(api, tokens):
    tokens.save(_signed_in())

    _payload, providers = await _accounts(api)
    chatgpt = providers["chatgpt"]

    assert chatgpt["stored"] is True and chatgpt["status"] == "valid"
    assert chatgpt["account"] == "user@example.com"
    assert chatgpt["renewable"] is True and chatgpt["can_sign_out"] is True
    assert chatgpt["models"] == ["gpt-4.1", "gpt-5.1-codex"]
    assert chatgpt["expires_at"].endswith("+00:00")
    assert "access_token" not in chatgpt and "refresh_token" not in chatgpt
    assert providers["google"]["stored"] is False


@pytest.mark.asyncio
async def test_an_expired_token_without_a_refresh_token_is_not_renewable(api, tokens):
    tokens.save(_signed_in("google", refresh_token="", expires_at=1_000, email=None))

    _payload, providers = await _accounts(api)

    assert providers["google"]["status"] == "expired"
    assert providers["google"]["renewable"] is False
    assert providers["google"]["expires_at"] == "1970-01-01T00:00:01+00:00"


@pytest.mark.asyncio
async def test_the_provider_of_the_configured_model_is_marked(api, tokens, monkeypatch):
    tokens.save(_signed_in())
    home = api.home / ".koder"
    (home / "config.yaml").write_text("model:\n  provider: chatgpt\n  name: gpt-5.1-codex\n")

    payload, providers = await _accounts(api)

    assert payload["model"]["provider"] == "chatgpt"
    assert [key for key, entry in providers.items() if entry["in_use"]] == ["chatgpt"]
    assert "openai" not in providers

    # KODER_MODEL wins over the file, and its provider prefix is the provider.
    monkeypatch.setenv("KODER_MODEL", "github_copilot/gpt-4o")
    _payload, providers = await _accounts(api)
    assert [key for key, entry in providers.items() if entry["in_use"]] == ["github_copilot"]


@pytest.mark.asyncio
async def test_an_api_key_is_reported_as_present_and_never_returned(api, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-environment-secret")

    response = await api.get("/api/accounts")
    text = await response.text()
    openai = {entry["id"]: entry for entry in json.loads(text)["providers"]}["openai"]

    assert "sk-live-environment-secret" not in text
    assert openai["stored"] is True and openai["status"] == "configured"
    assert openai["flow"] == "key" and openai["can_sign_out"] is False


@pytest.mark.asyncio
async def test_a_provider_that_needs_no_key_says_so(api):
    (api.home / ".koder" / "config.yaml").write_text("model:\n  provider: ollama\n  name: llama3\n")

    _payload, providers = await _accounts(api)

    assert providers["ollama"]["status"] == "provider_managed"
    assert providers["ollama"]["stored"] is True and providers["ollama"]["key_env"] is None


@pytest.mark.asyncio
async def test_an_invalid_configuration_is_reported_and_the_providers_still_list(api):
    (api.home / ".koder" / "config.yaml").write_text("model:\n  reasoning_effort: extreme\n")

    payload, providers = await _accounts(api)

    assert payload["model"]["provider"] is None and payload["model"]["error"]
    assert len(providers) == 5 and not any(entry["in_use"] for entry in providers.values())


@pytest.mark.asyncio
async def test_copilot_reads_its_cache_and_cannot_be_signed_out_here(api):
    cache = api.home / ".config" / "litellm" / "github_copilot"
    cache.mkdir(parents=True)
    (cache / "access-token").write_text("gho-github-secret")
    (cache / "api-key.json").write_text(
        json.dumps({"token": "copilot-api-secret", "expires_at": 2_000_000_000})
    )

    _payload, providers = await _accounts(api)
    copilot = providers["github_copilot"]
    refused = await api.delete("/api/accounts/github_copilot")
    text = await refused.text()

    assert copilot["stored"] is True and copilot["status"] == "valid"
    assert copilot["expires_at"] == "2033-05-18T03:33:20+00:00"
    assert copilot["renewable"] is True and copilot["can_sign_out"] is False
    assert refused.status == 409 and "koder auth login github_copilot" in text
    assert not any(secret in text for secret in SECRETS)
    assert (cache / "access-token").exists()


# -- signing out --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_signing_out_revokes_and_removes_the_stored_credential(api, tokens, provider):
    tokens.save(_signed_in())

    response = await api.delete("/api/accounts/chatgpt")
    text = await response.text()

    assert response.status == 200, text
    assert json.loads(text) == {"provider": "chatgpt", "stored": False}
    assert not any(secret in text for secret in SECRETS)
    # As `koder auth revoke`: the provider is told, then the local record goes.
    assert provider.revoked == [REFRESH]
    assert tokens.load("chatgpt") is None
    assert not (api.home / ".koder" / "tokens" / "chatgpt.json").exists()
    _payload, providers = await _accounts(api)
    assert providers["chatgpt"]["stored"] is False

    again = await api.delete("/api/accounts/chatgpt")
    assert again.status == 404 and "Not signed in" in (await again.json())["error"]


@pytest.mark.asyncio
async def test_signing_out_reports_what_the_command_line_printed(
    api, tokens, provider, monkeypatch
):
    tokens.save(_signed_in())

    def refuse(_provider_id):
        raise PermissionError("the token file is read-only")

    monkeypatch.setattr(tokens, "delete", refuse)

    response = await api.delete("/api/accounts/chatgpt")
    payload = await response.json()

    assert response.status == 409
    assert payload["error"] == "Unable to remove local tokens for chatgpt"
    assert tokens.load("chatgpt") is not None


@pytest.mark.asyncio
async def test_only_sign_in_providers_can_be_signed_out(api):
    unknown = await api.delete("/api/accounts/nope")
    keyed = await api.delete("/api/accounts/openai")

    assert unknown.status == 404 and "github_copilot" in (await unknown.json())["error"]
    assert keyed.status == 400 and "OPENAI_API_KEY" in (await keyed.json())["error"]


# -- signing in ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_terminal_only_provider_is_refused_with_its_command(api):
    response = await api.post("/api/accounts/claude/login")
    payload = await response.json()

    assert response.status == 409
    assert payload["terminal_only"] is True
    assert payload["command"] == "koder auth login claude"
    assert "koder auth login claude" in payload["error"]
    _payload, providers = await _accounts(api)
    assert providers["claude"]["login"] is None


@pytest.mark.asyncio
async def test_unknown_and_api_key_providers_cannot_start_a_sign_in(api):
    unknown = await api.post("/api/accounts/nope/login")
    keyed = await api.post("/api/accounts/openai/login")
    missing = await api.get("/api/accounts/login/nope")

    assert unknown.status == 404 and "nope" in (await unknown.json())["error"]
    assert keyed.status == 400 and "API key" in (await keyed.json())["error"]
    assert missing.status == 404


@pytest.mark.asyncio
async def test_a_browser_sign_in_waits_for_the_redirect_and_stores_the_tokens(
    api, tokens, provider
):
    started = await api.post("/api/accounts/chatgpt/login")
    login = await started.json()

    assert started.status == 200, login
    assert login["flow"] == "browser" and login["state"] == "pending"
    assert login["authorize_url"] == "https://auth.example.invalid/authorize?state=expected-state"
    assert login["callback_local"] is True and login["callback_url"] == provider.redirect_uri
    assert 0 < login["expires_in"] <= 300

    # Asking again while it waits returns the same sign-in; the port is taken once.
    again = await (await api.post("/api/accounts/chatgpt/login")).json()
    _payload, providers = await _accounts(api)
    assert again["login_id"] == login["login_id"]
    assert providers["chatgpt"]["login"]["login_id"] == login["login_id"]

    # A request without this sign-in's state does not finish it.
    assert await _redirect(provider, "code=stray") == 400
    assert (await (await api.get(f"/api/accounts/login/{login['login_id']}")).json())[
        "state"
    ] == "pending"

    assert await _redirect(provider, "code=synthetic-code&state=expected-state") == 200
    finished = await _settled(api, login["login_id"])

    assert finished["state"] == "done" and finished["error"] is None
    assert finished["authorize_url"] is None
    assert provider.exchanged == [("synthetic-code", "pkce-verifier")]
    stored = tokens.load("chatgpt")
    assert stored.access_token == ACCESS and stored.models == ["gpt-5.1-codex"]
    _payload, providers = await _accounts(api)
    assert providers["chatgpt"]["stored"] is True and providers["chatgpt"]["login"] is None
    assert providers["chatgpt"]["account"] == "user@example.com"
    for body in (login, again, finished):
        assert not any(secret in json.dumps(body) for secret in SECRETS)


@pytest.mark.asyncio
async def test_a_refused_code_fails_the_sign_in_and_stores_nothing(api, tokens, provider):
    login = await (await api.post("/api/accounts/chatgpt/login")).json()

    await _redirect(provider, "code=refused&state=expected-state")
    finished = await _settled(api, login["login_id"])

    assert finished["state"] == "failed"
    assert finished["error"] == "Token exchange failed: Token exchange failed (400): invalid_grant"
    assert tokens.load("chatgpt") is None


@pytest.mark.asyncio
async def test_a_sign_in_the_provider_denies_fails(api, tokens, provider):
    login = await (await api.post("/api/accounts/chatgpt/login")).json()

    await _redirect(provider, "error=access_denied&error_description=No&state=expected-state")
    finished = await _settled(api, login["login_id"])

    assert finished == {**finished, "state": "failed", "error": "access_denied: No"}
    assert tokens.load("chatgpt") is None


@pytest.mark.asyncio
async def test_cancelling_a_sign_in_frees_its_port(api, provider):
    first = await (await api.post("/api/accounts/chatgpt/login")).json()

    cancelled = await api.delete(f"/api/accounts/login/{first['login_id']}")
    gone = await api.get(f"/api/accounts/login/{first['login_id']}")
    second = await (await api.post("/api/accounts/chatgpt/login")).json()

    assert cancelled.status == 200 and (await cancelled.json())["cancelled"] is True
    assert gone.status == 404
    assert second["state"] == "pending" and second["login_id"] != first["login_id"]
    assert (await api.delete(f"/api/accounts/login/{second['login_id']}")).status == 200
    assert (await api.delete(f"/api/accounts/login/{second['login_id']}")).status == 404


@pytest.mark.asyncio
async def test_a_taken_callback_port_is_reported(api, provider):
    with socket.socket() as other:
        other.bind(("127.0.0.1", provider.callback_port))
        other.listen()

        response = await api.post("/api/accounts/chatgpt/login")
        payload = await response.json()

    assert response.status == 409
    assert f"localhost:{provider.callback_port}" in payload["error"]
    _payload, providers = await _accounts(api)
    assert providers["chatgpt"]["login"] is None


@pytest.mark.asyncio
async def test_a_sign_in_nobody_finishes_expires(api, tokens, provider, monkeypatch):
    from koder_agent.web.api import accounts

    monkeypatch.setattr(accounts, "LOGIN_TIMEOUT", 0.05)

    login = await (await api.post("/api/accounts/chatgpt/login")).json()
    finished = await _settled(api, login["login_id"])

    assert finished["state"] == "expired" and finished["expires_in"] == 0
    assert tokens.load("chatgpt") is None
    # Its listener is gone, so the next attempt can take the port.
    assert (await api.post("/api/accounts/chatgpt/login")).status == 200


@pytest.fixture
def github(tmp_path, monkeypatch):
    """GitHub's device endpoints and LiteLLM's Copilot cache, both synthetic."""
    from litellm.llms.github_copilot import authenticator as sdk

    state = {"answer": "authorization_pending"}
    cache = tmp_path / "copilot"
    cache.mkdir()

    class Authenticator:
        token_dir = str(cache)
        access_token_file = str(cache / "access-token")
        api_key_file = str(cache / "api-key.json")

        def _get_github_headers(self, access_token=None):
            return {"authorization": f"token {access_token}"} if access_token else {}

    async def respond(request):
        if request.url.path.endswith("/device/code"):
            if state["answer"] == "unavailable":
                return httpx.Response(503, text="gho-github-secret")
            return httpx.Response(
                200,
                json={
                    "device_code": "synthetic-device",
                    "user_code": "WDJB-MJHT",
                    "verification_uri": "https://github.example.invalid/login/device",
                    "interval": 0.01,
                },
            )
        if request.url.path.endswith("/oauth/access_token"):
            if state["answer"] == "approved":
                return httpx.Response(200, json={"access_token": "gho-github-secret"})
            return httpx.Response(200, json={"error": state["answer"]})
        return httpx.Response(
            200, json={"token": "copilot-api-secret", "expires_at": 2_000_000_000}
        )

    client_type = httpx.AsyncClient
    monkeypatch.setattr(sdk, "Authenticator", Authenticator)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **options: client_type(
            transport=httpx.MockTransport(respond), trust_env=False, **options
        ),
    )
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(cache))
    state["cache"] = cache
    return state


@pytest.mark.asyncio
async def test_a_device_sign_in_shows_its_code_and_finishes_in_the_background(api, github):
    # The command line's aliases name the same provider.
    started = await api.post("/api/accounts/copilot/login")
    login = await started.json()

    assert started.status == 200, login
    assert login["provider"] == "github_copilot" and login["flow"] == "device"
    assert login["user_code"] == "WDJB-MJHT"
    assert login["verification_url"] == "https://github.example.invalid/login/device"
    assert login["state"] == "pending" and 0 < login["expires_in"] <= 300
    _payload, providers = await _accounts(api)
    assert providers["github_copilot"]["login"]["user_code"] == "WDJB-MJHT"
    assert providers["github_copilot"]["stored"] is False

    github["answer"] = "approved"
    finished = await _settled(api, login["login_id"])

    assert finished["state"] == "done" and finished["user_code"] is None
    assert (github["cache"] / "access-token").read_text() == "gho-github-secret"
    _payload, providers = await _accounts(api)
    assert providers["github_copilot"]["stored"] is True
    assert providers["github_copilot"]["status"] == "valid"
    assert not any(secret in json.dumps([login, finished]) for secret in SECRETS)


@pytest.mark.asyncio
async def test_a_device_sign_in_github_rejects_fails_without_a_cache(api, github):
    login = await (await api.post("/api/accounts/github_copilot/login")).json()

    github["answer"] = "access_denied"
    finished = await _settled(api, login["login_id"])

    assert finished["state"] == "failed"
    assert finished["error"] == "GitHub Copilot device authorization was rejected"
    assert not (github["cache"] / "access-token").exists()


@pytest.mark.asyncio
async def test_a_device_code_that_never_arrives_is_an_error_not_a_pending_sign_in(api, github):
    github["answer"] = "unavailable"

    response = await api.post("/api/accounts/github_copilot/login")
    text = await response.text()

    assert response.status == 502
    assert json.loads(text) == {"error": "GitHub Copilot authentication service returned HTTP 503"}
    _payload, providers = await _accounts(api)
    assert providers["github_copilot"]["login"] is None


# -- vault --------------------------------------------------------------------------


class Keychain:
    """The macOS Keychain as the Vault uses it, kept in memory."""

    values: dict = {}

    def is_available(self):
        return True

    def store_checked(self, service, account, data):
        self.values[(service, account)] = data
        return True

    def retrieve_checked(self, service, account):
        return self.values.get((service, account))


@pytest.fixture
def keychain(monkeypatch):
    from koder_agent.auth import vault

    monkeypatch.setattr(Keychain, "values", {})
    monkeypatch.setattr(vault, "SecureStorage", Keychain)
    return vault


async def _vault_value(vault, name, source=None):
    store = vault.SecretStore()
    await store.unlock(source or vault.UnlockSource.keychain())
    try:
        return (await store.get(vault.SecretRef(name))).value
    finally:
        await store.lock()


async def _seed_vault(vault, entries, source=None):
    store = vault.SecretStore()
    await store.unlock(source or vault.UnlockSource.keychain())
    for name, value in entries.items():
        await store.put(vault.CredentialRecord(vault.SecretRef(name), value))
    await store.lock()


@pytest.mark.asyncio
async def test_a_missing_vault_points_at_the_command_that_creates_it(api, keychain):
    status = await (await api.get("/api/accounts/vault")).json()
    refused = await api.post(
        "/api/accounts/vault", json={"name": "github/work", "value": "vault-secret-value"}
    )
    payload = await refused.json()

    assert status["configured"] is False and status["state"] == "missing"
    assert status["entries"] == [] and status["backend"] is None
    assert status["terminal_only"] is True and status["command"] == "koder vault init"
    assert status["path"] == str(api.home / ".koder" / "vault" / "v1" / "vault.enc")
    assert refused.status == 409 and payload["command"] == "koder vault init"
    assert not (api.home / ".koder" / "vault" / "v1" / "vault.enc").exists()


@pytest.mark.asyncio
async def test_a_keychain_vault_lists_names_and_never_values(api, keychain):
    await _seed_vault(keychain, {"github/work": "vault-secret-value", "npm": "vault-secret-value"})

    response = await api.get("/api/accounts/vault")
    text = await response.text()
    status = json.loads(text)

    assert "vault-secret-value" not in text
    assert status["configured"] is True and status["backend"] == "keychain"
    assert status["state"] == "unlocked" and status["terminal_only"] is False
    assert status["entries"] == [
        {"name": "github/work", "uri": "vault://github/work", "revision": 1},
        {"name": "npm", "uri": "vault://npm", "revision": 2},
    ]


@pytest.mark.asyncio
async def test_vault_credentials_are_added_replaced_and_removed(api, keychain):
    await _seed_vault(keychain, {})

    added = await api.post(
        "/api/accounts/vault", json={"name": "vault://github/work", "value": "vault-secret-value"}
    )
    added_text = await added.text()
    duplicate = await api.post(
        "/api/accounts/vault", json={"name": "github/work", "value": "another"}
    )
    replaced = await api.post(
        "/api/accounts/vault",
        json={"name": "github/work", "value": "second-value", "expected_revision": 1},
    )
    stale = await api.post(
        "/api/accounts/vault",
        json={"name": "github/work", "value": "third-value", "expected_revision": 1},
    )

    assert added.status == 200, added_text
    assert json.loads(added_text) == {
        "name": "github/work",
        "uri": "vault://github/work",
        "revision": 1,
    }
    assert "vault-secret-value" not in added_text
    assert duplicate.status == 409 and "already exists" in (await duplicate.json())["error"]
    assert replaced.status == 200 and (await replaced.json())["revision"] == 2
    assert stale.status == 409 and "changed" in (await stale.json())["error"]
    assert await _vault_value(keychain, "github/work") == "second-value"

    wrong = await api.delete("/api/accounts/vault/github%2Fwork?revision=1")
    removed = await api.delete("/api/accounts/vault/github%2Fwork")
    missing = await api.delete("/api/accounts/vault/github/work")
    status = await (await api.get("/api/accounts/vault")).json()

    assert wrong.status == 409
    assert removed.status == 200 and await removed.json() == {"removed": "github/work"}
    assert missing.status == 404
    assert status["entries"] == []


@pytest.mark.asyncio
async def test_vault_input_is_validated_before_the_vault_is_opened(api, keychain):
    await _seed_vault(keychain, {})
    cases = [
        {"name": "../escape", "value": "x"},
        {"name": "has space", "value": "x"},
        {"name": "github/work"},
        {"value": "x"},
        {"name": "github/work", "value": "x" * 70_000},
        {"name": "github/work", "value": "é" * 40_000},
        {"name": "github/work", "value": "x", "expected_revision": 0},
        {"name": "github/work", "value": "x", "expected_revision": True},
    ]

    statuses = [(await api.post("/api/accounts/vault", json=body)).status for body in cases]
    bad_revision = await api.delete("/api/accounts/vault/github/work?revision=first")
    bad_name = await api.delete("/api/accounts/vault/a%20b")

    assert statuses == [400] * len(cases)
    assert bad_revision.status == 400 and bad_name.status == 400
    assert (await (await api.get("/api/accounts/vault")).json())["entries"] == []


@pytest.mark.asyncio
async def test_a_passphrase_vault_is_left_to_the_terminal(api, keychain):
    passphrase = keychain.UnlockSource.passphrase
    await _seed_vault(keychain, {"github/work": "vault-secret-value"}, passphrase(b"fixture"))

    status = await (await api.get("/api/accounts/vault")).json()
    added = await api.post("/api/accounts/vault", json={"name": "npm", "value": "x"})
    removed = await api.delete("/api/accounts/vault/github/work")

    assert status["backend"] == "passphrase" and status["state"] == "locked"
    assert status["entries"] is None and status["terminal_only"] is True
    assert status["command"] == "koder vault list --passphrase"
    assert added.status == 409
    assert await added.json() == {
        **(await added.json()),
        "terminal_only": True,
        "command": "koder vault import vault://npm --passphrase",
    }
    assert removed.status == 409
    assert (await removed.json())["command"] == (
        "koder vault remove vault://github/work --passphrase"
    )
    assert (
        await _vault_value(keychain, "github/work", passphrase(b"fixture")) == "vault-secret-value"
    )


@pytest.mark.asyncio
async def test_a_keychain_that_refuses_leaves_the_vault_locked(api, keychain, monkeypatch):
    await _seed_vault(keychain, {"github/work": "vault-secret-value"})
    monkeypatch.setattr(Keychain, "values", {})

    status = await (await api.get("/api/accounts/vault")).json()
    added = await api.post("/api/accounts/vault", json={"name": "npm", "value": "x"})

    assert status["state"] == "locked" and status["entries"] is None
    assert status["terminal_only"] is True and "Keychain" in status["error"]
    assert added.status == 409 and "Keychain" in (await added.json())["error"]


@pytest.mark.asyncio
async def test_manual_code_paste_sign_in_completes_for_claude(api, tokens, provider):
    started = await api.post("/api/accounts/claude/code-login")
    assert started.status == 200, await started.text()
    login = await started.json()
    assert login["flow"] == "code" and login["manual_code"] is True
    assert login["authorize_url"] == "https://auth.example.invalid/authorize?state=expected-state"
    assert "pkce-verifier" not in json.dumps(login)

    # Submitting a full callback URL extracts the code and completes sign-in
    done = await api.post(
        f"/api/accounts/login/{login['login_id']}/code",
        json={"code": "https://console.anthropic.com/oauth/code/callback?code=pasted-123"},
    )
    assert done.status == 200, await done.text()
    finished = await done.json()
    assert finished["state"] == "done" and finished["authorize_url"] is None
    assert provider.exchanged == [("pasted-123", "pkce-verifier")]
    assert not any(secret in json.dumps([login, finished]) for secret in SECRETS)


@pytest.mark.asyncio
async def test_passphrase_vault_unlock_manage_and_lock_in_web(api, keychain):
    passphrase = keychain.UnlockSource.passphrase
    await _seed_vault(
        keychain, {"github/work": "vault-secret-value"}, passphrase(b"my-secret-pass")
    )

    # Wrong passphrase returns 401 and leaves vault locked
    wrong = await api.post("/api/accounts/vault/unlock", json={"passphrase": "wrong-pass"})
    assert wrong.status == 401

    # Correct passphrase unlocks for the gateway session without returning secret values
    unlocked = await api.post("/api/accounts/vault/unlock", json={"passphrase": "my-secret-pass"})
    assert unlocked.status == 200, await unlocked.text()
    unlocked_text = await unlocked.text()
    assert "vault-secret-value" not in unlocked_text and "my-secret-pass" not in unlocked_text
    unlocked_data = json.loads(unlocked_text)
    assert unlocked_data["state"] == "unlocked" and unlocked_data["web_unlocked"] is True
    assert unlocked_data["terminal_only"] is False
    assert unlocked_data["entries"] == [
        {"name": "github/work", "uri": "vault://github/work", "revision": 1}
    ]

    # Add and delete work seamlessly while unlocked in Web
    added = await api.post("/api/accounts/vault", json={"name": "npm", "value": "npm-token-val"})
    assert added.status == 200, await added.text()
    assert await _vault_value(keychain, "npm", passphrase(b"my-secret-pass")) == "npm-token-val"

    deleted = await api.delete("/api/accounts/vault/npm")
    assert deleted.status == 200

    # Locking immediately clears memory and returns to locked state
    locked = await api.post("/api/accounts/vault/lock", json={})
    assert locked.status == 200
    locked_data = await locked.json()
    assert locked_data["state"] == "locked" and locked_data["terminal_only"] is True
    assert locked_data["entries"] is None
    refused = await api.post("/api/accounts/vault", json={"name": "again", "value": "x"})
    assert refused.status == 409
