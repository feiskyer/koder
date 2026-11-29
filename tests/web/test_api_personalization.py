"""``/api/personalization``: terminal theme and status line."""

import json

import pytest

from koder_agent.web.api.personalization import MAX_PADDING, THEMES


def _user_settings(client):
    return client.home / ".koder" / "settings.json"


def _stored(client):
    return json.loads(_user_settings(client).read_text())


async def _get(client, **query):
    response = await client.get("/api/personalization", params=query)
    assert response.status == 200, await response.text()
    return await response.json()


@pytest.mark.asyncio
async def test_nothing_configured_reads_as_the_defaults(api):
    payload = await _get(api)

    assert payload == {
        "cwd": str(api.project.resolve()),
        "settings": {"path": str(_user_settings(api)), "exists": False, "error": None},
        "theme": "adaptive",
        "statusLine": {"user": None, "effective": None},
    }


@pytest.mark.asyncio
async def test_the_theme_is_stored_where_the_terminal_reads_it(api):
    from koder_agent.harness.commands.interactive import VALID_OUTPUT_THEMES, _load_output_theme

    assert THEMES == VALID_OUTPUT_THEMES

    response = await api.patch("/api/personalization", json={"theme": "light"})

    assert response.status == 200 and (await response.json())["theme"] == "light"
    assert _stored(api) == {"outputStyle": {"theme": "light"}}
    assert _load_output_theme() == "light"


@pytest.mark.asyncio
async def test_an_unknown_stored_theme_reads_as_adaptive(api):
    _user_settings(api).parent.mkdir()
    _user_settings(api).write_text('{"outputStyle": {"theme": "sepia"}}')

    assert (await _get(api))["theme"] == "adaptive"


@pytest.mark.asyncio
async def test_the_status_line_is_written_for_the_terminal_and_removed_with_null(api):
    from koder_agent.harness.statusline_settings import resolve_statusline_config

    saved = await api.patch(
        "/api/personalization",
        json={"statusLine": {"command": "  ~/bin/status.sh  ", "padding": 2}},
    )
    payload = await saved.json()

    assert saved.status == 200, payload
    assert _stored(api)["statusLine"] == {
        "type": "command",
        "command": "~/bin/status.sh",
        "padding": 2,
    }
    assert payload["statusLine"]["user"] == {"command": "~/bin/status.sh", "padding": 2}
    assert payload["statusLine"]["effective"] == {
        "command": "~/bin/status.sh",
        "padding": 2,
        "scope": "user",
        "path": str(_user_settings(api)),
    }
    resolved = resolve_statusline_config(api.project)
    assert resolved.command == "~/bin/status.sh" and resolved.padding == 2

    removed = await api.patch("/api/personalization", json={"statusLine": None})

    assert removed.status == 200
    assert (await removed.json())["statusLine"] == {"user": None, "effective": None}
    assert "statusLine" not in _stored(api)


@pytest.mark.asyncio
async def test_a_project_status_line_is_reported_as_the_effective_one(api):
    local = api.project / ".koder" / "settings.local.json"
    local.parent.mkdir()
    local.write_text('{"statusLine": {"type": "command", "command": "echo local", "padding": 1}}')
    (api.project / ".koder" / "settings.json").write_text(
        '{"statusLine": {"type": "command", "command": "echo project"}}'
    )
    await api.patch("/api/personalization", json={"statusLine": {"command": "echo user"}})

    payload = await _get(api, cwd=str(api.project))

    assert payload["statusLine"]["user"] == {"command": "echo user", "padding": 0}
    assert payload["statusLine"]["effective"] == {
        "command": "echo local",
        "padding": 1,
        "scope": "local",
        "path": str(local.resolve()),
    }

    local.unlink()
    effective = (await _get(api, cwd=str(api.project)))["statusLine"]["effective"]
    assert effective["scope"] == "project" and effective["command"] == "echo project"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"cwd": "/"},
        {"theme": "sepia"},
        {"theme": ["dark"]},
        {"style": "terse"},
        {"statusLine": "echo hi"},
        {"statusLine": {}},
        {"statusLine": {"command": "   "}},
        {"statusLine": {"command": 5}},
        {"statusLine": {"command": "echo hi", "padding": -1}},
        {"statusLine": {"command": "echo hi", "padding": MAX_PADDING + 1}},
        {"statusLine": {"command": "echo hi", "padding": True}},
        {"statusLine": {"command": "echo hi", "padding": 1.5}},
        {"statusLine": {"command": "x" * 5000}},
    ],
)
async def test_invalid_changes_are_refused_without_writing(api, body):
    response = await api.patch("/api/personalization", json=body)

    assert response.status == 400, await response.text()
    assert (await response.json())["error"]
    assert not _user_settings(api).exists()


@pytest.mark.asyncio
async def test_one_invalid_part_stops_the_whole_change(api):
    response = await api.patch(
        "/api/personalization",
        json={"theme": "dark", "statusLine": {"command": "echo hi", "padding": -1}},
    )

    assert response.status == 400 and "padding" in (await response.json())["error"]
    assert not _user_settings(api).exists()


@pytest.mark.asyncio
async def test_a_damaged_settings_file_is_reported_and_never_replaced(api):
    _user_settings(api).parent.mkdir()
    _user_settings(api).write_text('{"hooks": {broken')

    payload = await _get(api)
    refused = await api.patch(
        "/api/personalization",
        json={"theme": "dark", "statusLine": {"command": "echo hi"}},
    )

    assert "JSON" in payload["settings"]["error"] and payload["theme"] == "adaptive"
    assert refused.status == 409 and "JSON" in (await refused.json())["error"]
    assert _user_settings(api).read_text() == '{"hooks": {broken'


@pytest.mark.asyncio
async def test_other_settings_survive_every_kind_of_change(api):
    _user_settings(api).parent.mkdir(parents=True, exist_ok=True)
    _user_settings(api).write_text(
        json.dumps({"permissions": {"allow": ["run_shell(ls)"]}, "sandbox": {"enabled": True}})
    )

    response = await api.patch(
        "/api/personalization",
        json={"theme": "dark", "statusLine": {"command": "echo hi"}},
    )

    assert response.status == 200, await response.text()
    assert _stored(api) == {
        "permissions": {"allow": ["run_shell(ls)"]},
        "sandbox": {"enabled": True},
        "outputStyle": {"theme": "dark"},
        "statusLine": {"type": "command", "command": "echo hi", "padding": 0},
    }


@pytest.mark.asyncio
async def test_a_project_directory_that_does_not_exist_is_refused(api):
    response = await api.get("/api/personalization", params={"cwd": "/no/such/project"})

    assert response.status == 400
