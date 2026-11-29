"""``/api/prefs``: interface preferences shared by every browser of one gateway."""

import json

import pytest


@pytest.mark.asyncio
async def test_prefs_start_empty_and_round_trip_through_the_home_directory(api):
    assert (await (await api.get("/api/prefs")).json()) == {"prefs": {}}

    saved = await api.put("/api/prefs", json={"prefs": {"fontSize": "large", "vim": True}})

    assert saved.status == 200
    stored = json.loads((api.home / ".koder" / "web.json").read_text())
    assert stored == {"fontSize": "large", "vim": True}
    assert (await (await api.get("/api/prefs")).json())["prefs"] == stored


@pytest.mark.asyncio
async def test_prefs_round_trip_theme_config(api):
    theme_config = {
        "mode": "system",
        "lightTheme": "claude-light",
        "darkTheme": "tokyo-night",
        "accent": "#2563eb",
        "contrast": "high",
        "overrides": {"--paper": "#ffffff"},
    }
    saved = await api.put("/api/prefs", json={"prefs": {"themeConfig": theme_config}})

    assert saved.status == 200
    stored = json.loads((api.home / ".koder" / "web.json").read_text())
    assert stored["themeConfig"] == theme_config
    assert (await (await api.get("/api/prefs")).json())["prefs"]["themeConfig"] == theme_config


@pytest.mark.asyncio
async def test_prefs_refuse_what_is_not_an_object_or_is_too_large(api):
    wrong = await api.put("/api/prefs", json={"prefs": ["a"]})
    large = await api.put("/api/prefs", json={"prefs": {"blob": "x" * 70_000}})

    assert wrong.status == 400 and large.status == 413
    assert not (api.home / ".koder" / "web.json").exists()


@pytest.mark.asyncio
async def test_a_damaged_prefs_file_reads_as_empty(api):
    (api.home / ".koder").mkdir()
    (api.home / ".koder" / "web.json").write_text("{not json")

    assert (await (await api.get("/api/prefs")).json()) == {"prefs": {}}


@pytest.mark.asyncio
async def test_settings_sections_and_automations_are_client_routes(api):
    for path in ("/settings", "/settings/models", "/settings/mcp-servers", "/automations"):
        response = await api.get(path)
        assert response.status == 200 and "<title>Koder</title>" in await response.text(), path
    assert (await api.get("/api/settings-nope")).status == 404


def test_every_api_area_loads_and_registers():
    from aiohttp import web

    from koder_agent.web.api import areas, register_all
    from koder_agent.web.http import SETTINGS, SUPERVISOR
    from koder_agent.web.supervisor import Supervisor

    app = web.Application()
    app[SUPERVISOR] = Supervisor()
    app[SETTINGS] = {"token": "t", "cwd": "/", "allowed_hosts": None, "static": None}

    assert register_all(app) == []
    assert {"config", "prefs"} <= set(areas())
