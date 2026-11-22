"""``/api/config``: the same file the command line edits, without leaking secrets."""

import pytest
import yaml


def _stored(client):
    return yaml.safe_load((client.home / ".koder" / "config.yaml").read_text())


@pytest.mark.asyncio
async def test_config_reports_schema_values_and_env_overrides(api, monkeypatch):
    monkeypatch.setenv("KODER_MODEL", "from-env")

    payload = await (await api.get("/api/config")).json()

    assert payload["exists"] is False and payload["error"] is None
    assert payload["values"]["model"]["name"] == "gpt-4.1"
    assert payload["schema"]["$defs"]["ModelConfig"]["properties"]["reasoning_effort"]["enum"]
    assert payload["env"]["model.name"] == {"name": "KODER_MODEL", "active": True}
    assert (
        "mcp_servers" not in payload["values"]
        and "mcp_servers" not in payload["schema"]["properties"]
    )


@pytest.mark.asyncio
async def test_a_stored_secret_is_reported_as_present_and_never_returned(api):
    home = api.home / ".koder"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  name: demo\n  api_key: sk-live-secret\n")

    response = await api.get("/api/config")
    text = await response.text()
    payload = await response.json()

    assert "sk-live-secret" not in text
    assert payload["values"]["model"]["api_key"] == {"$secret": True, "set": True}
    assert payload["values"]["voice"]["api_key"] == {"$secret": True, "set": False}


@pytest.mark.asyncio
async def test_patch_sets_and_resets_keys_in_the_file_the_cli_reads(api):
    response = await api.patch(
        "/api/config",
        json={
            "set": {
                "model.name": "demo-model",
                "model.reasoning_effort": "high",
                "model.api_key": "sk-new",
                "harness.brief_mode_enabled": True,
                "model.prompt_cache.mode": "passthrough",
            }
        },
    )
    payload = await response.json()

    assert response.status == 200, payload
    assert payload["values"]["model"]["name"] == "demo-model"
    stored = _stored(api)
    assert stored["model"]["api_key"] == "sk-new"
    assert stored["model"]["prompt_cache"]["mode"] == "passthrough"
    assert stored["harness"]["brief_mode_enabled"] is True

    # Sending the mask back leaves the secret alone; unset restores the default.
    again = await api.patch(
        "/api/config",
        json={
            "set": {"model.api_key": {"$secret": True, "set": True}},
            "unset": ["model.name"],
        },
    )
    assert again.status == 200
    stored = _stored(api)
    assert stored["model"]["api_key"] == "sk-new" and stored["model"]["name"] == "gpt-4.1"


@pytest.mark.asyncio
async def test_patch_refuses_unknown_keys_and_invalid_values_without_writing(api):
    unknown = await api.patch("/api/config", json={"set": {"model.nope": 1}})
    invalid = await api.patch("/api/config", json={"set": {"model.reasoning_effort": "extreme"}})
    elsewhere = await api.patch("/api/config", json={"set": {"mcp_servers": []}})
    empty = await api.patch("/api/config", json={})

    assert [unknown.status, invalid.status, elsewhere.status, empty.status] == [400, 400, 400, 400]
    assert "reasoning_effort" in (await invalid.json())["error"]
    assert not (api.home / ".koder" / "config.yaml").exists()


@pytest.mark.asyncio
async def test_patch_keeps_opaque_user_data_in_the_file(api):
    home = api.home / ".koder"
    home.mkdir()
    (home / "config.yaml").write_text(
        "harness:\n  companion:\n    name: Comet\n  companion_muted: true\n"
    )

    response = await api.patch("/api/config", json={"set": {"cli.stream": False}})

    assert response.status == 200
    stored = _stored(api)
    assert stored["harness"]["companion"] == {"name": "Comet"}
    assert stored["harness"]["companion_muted"] is True and stored["cli"]["stream"] is False


@pytest.mark.asyncio
async def test_an_invalid_file_is_reported_and_edits_wait_for_its_repair(api):
    home = api.home / ".koder"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  reasoning_effort: extreme\n")

    payload = await (await api.get("/api/config")).json()
    refused = await api.patch("/api/config", json={"set": {"cli.stream": False}})

    assert payload["error"] and payload["values"]["model"]["reasoning_effort"] == "medium"
    assert refused.status == 409
