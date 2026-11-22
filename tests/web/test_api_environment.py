"""``/api/environment``: what the gateway's environment sets, without its secrets."""

import pytest

from koder_agent.web.api.environment import CATALOGUE, MAX_VALUE_CHARS, is_secret_name

GROUPS = ["model", "auth", "behaviour", "paths", "web", "debugging"]


def _names() -> list[str]:
    return [name for _group, entries in CATALOGUE for name, _meaning, _shadows in entries]


async def _variables(client) -> dict[str, dict]:
    payload = await (await client.get("/api/environment")).json()
    return {item["name"]: item for group in payload["groups"] for item in group["variables"]}


@pytest.mark.asyncio
async def test_the_catalogue_is_grouped_and_reports_what_the_gateway_has(api, monkeypatch):
    monkeypatch.setenv("KODER_MODEL", "demo/model")
    monkeypatch.setenv("KODER_PROMPT_CACHE_MODE", "")
    monkeypatch.delenv("KODER_SMALL_MODEL", raising=False)

    response = await api.get("/api/environment")
    payload = await response.json()

    assert response.status == 200
    assert [group["id"] for group in payload["groups"]] == GROUPS
    assert all(group["variables"] for group in payload["groups"])
    model = {item["name"]: item for item in payload["groups"][0]["variables"]}
    assert model["KODER_MODEL"] == {
        "name": "KODER_MODEL",
        "meaning": "Model for every session, optionally written as provider/model.",
        "shadows": "model.name",
        "set": True,
        "secret": False,
        "value": "demo/model",
    }
    # Set but empty still counts: the runtime lets an empty override win.
    assert model["KODER_PROMPT_CACHE_MODE"]["set"] is True
    assert model["KODER_PROMPT_CACHE_MODE"]["value"] == ""
    assert (
        model["KODER_SMALL_MODEL"]["set"] is False and model["KODER_SMALL_MODEL"]["value"] is None
    )


@pytest.mark.asyncio
async def test_a_secret_named_variable_reports_presence_and_never_its_value(api, monkeypatch):
    names = _names()
    for index, name in enumerate(names):
        monkeypatch.setenv(name, f"sentinel-{index}-value")

    response = await api.get("/api/environment")
    text = await response.text()
    variables = {
        item["name"]: item
        for group in (await response.json())["groups"]
        for item in group["variables"]
    }

    secret_names = [name for name in names if is_secret_name(name)]
    assert {"KODER_API_KEY", "KODER_AUTH_TOKEN", "KODER_WEB_TOKEN", "MCP_CLIENT_SECRET"} <= set(
        secret_names
    )
    for index, name in enumerate(names):
        entry = variables[name]
        assert entry["set"] is True, name
        if name in secret_names:
            assert entry["secret"] is True and entry["value"] is None, name
            assert f"sentinel-{index}-value" not in text, name
        else:
            assert entry["value"] == f"sentinel-{index}-value", name


@pytest.mark.parametrize(
    "name",
    [
        "OPENAI_API_KEY",
        "REPLICATE_API_TOKEN",
        "mcp_client_secret",
        "DB_PASSWORD",
        "AWS_ACCESS_KEY_ID",
    ],
)
def test_names_that_hold_credentials_are_recognised(name):
    assert is_secret_name(name)


@pytest.mark.asyncio
async def test_a_value_that_embeds_credentials_is_withheld(api, monkeypatch):
    monkeypatch.setenv("KODER_BASE_URL", "https://user:hunter2@proxy.example/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example/v1?api_key=abc123")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("AZURE_API_BASE", "https://azure.example/openai?api-version=2025-01-01")

    response = await api.get("/api/environment")
    text = await response.text()
    variables = await _variables(api)

    assert "hunter2" not in text and "abc123" not in text
    for name in ("KODER_BASE_URL", "OPENAI_BASE_URL"):
        assert variables[name]["set"] is True
        assert variables[name]["secret"] is True and variables[name]["value"] is None
    assert variables["OLLAMA_BASE_URL"]["value"] == "http://localhost:11434"
    assert variables["AZURE_API_BASE"]["value"].endswith("api-version=2025-01-01")


@pytest.mark.asyncio
async def test_a_long_value_is_shortened(api, monkeypatch):
    monkeypatch.setenv("KODER_ADDITIONAL_DIRS", "/d" * 600)

    value = (await _variables(api))["KODER_ADDITIONAL_DIRS"]["value"]

    assert len(value) == MAX_VALUE_CHARS + 1 and value.endswith("…")


@pytest.mark.asyncio
async def test_the_catalogue_is_not_served_without_the_launch_token(api):
    response = await api.get("/api/environment", headers={"Authorization": "Bearer wrong"})

    assert response.status == 401


def test_every_variable_is_listed_once_with_a_meaning():
    names = _names()

    assert len(names) == len(set(names))
    for _group, entries in CATALOGUE:
        for name, meaning, shadows in entries:
            assert name and meaning.endswith("."), name
            assert shadows is None or "." in shadows, name


def test_every_config_override_the_command_line_knows_is_in_the_catalogue():
    from koder_agent.harness.config.commands import _EFFECTIVE_ENV_KEYS

    shadows = {
        name: shadowed for _group, entries in CATALOGUE for name, _meaning, shadowed in entries
    }

    for dotted, name in _EFFECTIVE_ENV_KEYS.items():
        assert shadows.get(name) == dotted, name


def test_every_provider_variable_the_runtime_reads_is_in_the_catalogue():
    from koder_agent.utils.client import PROVIDER_ENV_VARS

    names = set(_names())

    for provider, variables in PROVIDER_ENV_VARS.items():
        assert set(variables.values()) <= names, provider
