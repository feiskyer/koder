"""``/api/rawfiles``: the configuration files as text, and the settings bundle."""

import hashlib
import json

import pytest
import yaml

from koder_agent.web.api.rawfiles import MAX_TEXT_BYTES

SECRET = "sk-live-secret"
IDS = [
    "config",
    "user-settings",
    "project-settings",
    "local-settings",
    "permissions",
    "mcp",
    "managed-settings",
]


def _paths(client):
    home, project = client.home / ".koder", client.project
    return {
        "config": home / "config.yaml",
        "user-settings": home / "settings.json",
        "project-settings": project / ".koder" / "settings.json",
        "local-settings": project / ".koder" / "settings.local.json",
        "permissions": home / "permissions.json",
        "mcp": project / ".mcp.json",
        "managed-settings": home / "managed-settings.json",
    }


def _write(client, file_id, text):
    path = _paths(client)[file_id]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode() if isinstance(text, str) else text)
    return path


async def _open(client, file_id):
    return await client.get(f"/api/rawfiles/{file_id}", params={"cwd": str(client.project)})


async def _save(client, file_id, text, expected, **extra):
    body = {"cwd": str(client.project), "text": text, "expected": expected, **extra}
    return await client.put(f"/api/rawfiles/{file_id}", json=body)


def _bundle_entry(role, scope, content, relative_path):
    return {
        "role": role,
        "scope": scope,
        "relative_path": relative_path,
        "size": len(content.encode()),
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
        "content": content,
    }


def _bundle(*entries, **overrides):
    return {
        "format": "koder-settings-bundle",
        "version": 1,
        "created_at": "2026-01-01T00:00:00+00:00",
        "scope": "all",
        "files": list(entries),
        **overrides,
    }


async def _import(client, bundle, scope="all", dry_run=True):
    body = {"cwd": str(client.project), "bundle": bundle, "scope": scope, "dry_run": dry_run}
    return await client.post("/api/rawfiles/import", json=body)


# -- listing and reading --------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_files_are_listed_under_the_names_people_write(api):
    _write(api, "user-settings", "{}")
    _write(api, "mcp", "{}")

    response = await api.get("/api/rawfiles", params={"cwd": str(api.project)})
    payload = await response.json()
    files = {item["id"]: item for item in payload["files"]}

    assert response.status == 200 and payload["cwd"] == str(api.project.resolve())
    assert [item["id"] for item in payload["files"]] == IDS
    assert [item["label"] for item in payload["files"]] == [
        "~/.koder/config.yaml",
        "~/.koder/settings.json",
        ".koder/settings.json",
        ".koder/settings.local.json",
        "~/.koder/permissions.json",
        ".mcp.json",
        "~/.koder/managed-settings.json",
    ]
    assert [item["scope"] for item in payload["files"]] == [
        "user",
        "user",
        "project",
        "local",
        "user",
        "project",
        "managed",
    ]
    assert files["config"]["format"] == "yaml"
    assert all(item["format"] == "json" for item in payload["files"][1:])
    assert [item["id"] for item in payload["files"] if item["readonly"]] == ["managed-settings"]
    assert [item["id"] for item in payload["files"] if item["exists"]] == ["user-settings", "mcp"]
    assert files["mcp"]["path"] == str(_paths(api)["mcp"].resolve())


@pytest.mark.asyncio
async def test_a_file_is_returned_as_stored_and_a_missing_one_as_empty(api):
    stored = '{\r\n  "permissions": {"allow": ["run_shell(ls)"]},\r\n  "名字": "值"\r\n}\r\n'
    path = _write(api, "user-settings", stored)

    present = await (await _open(api, "user-settings")).json()
    missing = await (await _open(api, "local-settings")).json()

    assert present == {
        "id": "user-settings",
        "label": "~/.koder/settings.json",
        "scope": "user",
        "path": str(path),
        "exists": True,
        "format": "json",
        "readonly": False,
        "text": stored,
    }
    assert missing["exists"] is False and missing["text"] == ""
    assert missing["path"] == str(_paths(api)["local-settings"].resolve())


@pytest.mark.asyncio
async def test_unknown_files_are_not_found(api):
    for file_id in ("nope", "..%2Fconfig", "config.yaml"):
        assert (await _open(api, file_id)).status == 404
        assert (await _save(api, file_id, "{}", None)).status == 404
    assert (await api.get("/api/rawfiles/export")).status == 404


@pytest.mark.asyncio
async def test_a_file_that_cannot_be_shown_as_text_is_refused(api):
    _write(api, "user-settings", b"\xff\xfe\x00not utf-8")
    _write(api, "permissions", "x" * (MAX_TEXT_BYTES + 1))
    _paths(api)["mcp"].mkdir()

    binary = await _open(api, "user-settings")
    large = await _open(api, "permissions")
    folder = await _open(api, "mcp")

    assert [binary.status, large.status, folder.status] == [409, 409, 409]
    assert "UTF-8" in (await binary.json())["error"]
    assert "1 MB" in (await large.json())["error"]
    assert "regular file" in (await folder.json())["error"]
    # What cannot be shown cannot be replaced either: its content was never seen.
    assert (await _save(api, "user-settings", "{}", None)).status == 409
    assert _paths(api)["user-settings"].read_bytes().startswith(b"\xff\xfe")


@pytest.mark.asyncio
async def test_files_are_not_served_without_the_launch_token(api):
    _write(api, "config", f"model:\n  api_key: {SECRET}\n")

    response = await api.get("/api/rawfiles/config", headers={"Authorization": "Bearer wrong"})

    assert response.status == 401 and SECRET not in await response.text()


# -- config.yaml ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_config_yaml_is_created_and_replaced_with_the_text_as_typed(api):
    first = "# my notes\nmodel:\n  name: demo-model   # the fast one\n"

    created = await _save(api, "config", first, None)
    payload = await created.json()

    assert created.status == 200, payload
    assert payload["exists"] is True and payload["text"] == first
    assert _paths(api)["config"].read_text() == first
    assert (await (await api.get("/api/config")).json())["values"]["model"]["name"] == "demo-model"

    second = first + "cli:\n  stream: false\n"
    replaced = await _save(api, "config", second, first)

    assert replaced.status == 200 and _paths(api)["config"].read_text() == second
    assert yaml.safe_load(second)["cli"]["stream"] is False


@pytest.mark.asyncio
async def test_invalid_yaml_is_refused_with_its_position_and_without_its_content(api):
    text = f"model:\n  name: demo\n  api_key: {SECRET}\n   broken: [unclosed\n"

    response = await _save(api, "config", text, None)
    error = (await response.json())["error"]

    assert response.status == 400
    assert "YAML" in error and "line 4" in error
    assert SECRET not in error and "unclosed" not in error
    assert not _paths(api)["config"].exists()


@pytest.mark.asyncio
async def test_a_schema_error_names_the_key_and_never_the_value(api):
    original = _write(api, "config", "model:\n  name: kept\n").read_text()
    text = f"model:\n  api_key: {SECRET}\n  reasoning_effort: extreme\n  context_window: -4\n"

    response = await _save(api, "config", text, original)
    error = (await response.json())["error"]

    assert response.status == 400
    assert "model.reasoning_effort" in error and "model.context_window" in error
    assert SECRET not in error and "extreme" not in error
    assert _paths(api)["config"].read_text() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["- a\n- b\n", "just a sentence\n", "42\n"])
async def test_config_yaml_must_be_a_mapping(api, text):
    response = await _save(api, "config", text, None)

    assert response.status == 400 and not _paths(api)["config"].exists()


@pytest.mark.asyncio
async def test_a_stale_config_save_is_a_conflict_and_changes_nothing(api):
    loaded = _write(api, "config", "model:\n  name: loaded\n").read_text()
    newer = "model:\n  name: edited-in-the-terminal\n"
    _paths(api)["config"].write_text(newer)

    stale = await _save(api, "config", "model:\n  name: mine\n", loaded)
    as_new = await _save(api, "config", "model:\n  name: mine\n", None)

    assert [stale.status, as_new.status] == [409, 409]
    assert "changed" in (await stale.json())["error"]
    assert _paths(api)["config"].read_text() == newer

    _paths(api)["config"].unlink()
    vanished = await _save(api, "config", "model:\n  name: mine\n", newer)
    assert vanished.status == 409 and not _paths(api)["config"].exists()


@pytest.mark.asyncio
async def test_a_hook_that_refuses_the_change_leaves_config_yaml_as_it_was(api):
    veto = "echo 'configuration is frozen' >&2; exit 2"
    hooks = {
        "ConfigChange": [
            {"matcher": "user_settings", "hooks": [{"type": "command", "command": veto}]}
        ]
    }
    _write(api, "user-settings", json.dumps({"hooks": hooks}))
    original = _write(api, "config", "model:\n  name: kept\n").read_text()

    response = await _save(api, "config", "model:\n  name: mine\n", original)

    assert response.status == 409
    assert "configuration is frozen" in (await response.json())["error"]
    assert _paths(api)["config"].read_text() == original


# -- JSON files -----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_id", ["user-settings", "project-settings", "local-settings", "permissions", "mcp"]
)
async def test_a_json_file_is_created_then_replaced_with_the_text_as_typed(api, file_id):
    first = '{\n    "zeta": 1,\n\n    "alpha": {"list": [1, 2]}\n}\n'

    created = await _save(api, file_id, first, None)
    payload = await created.json()

    assert created.status == 200, payload
    assert payload["exists"] is True and payload["text"] == first
    assert _paths(api)[file_id].read_text() == first

    second = '{"zeta": 2}'
    replaced = await _save(api, file_id, second, first)

    assert replaced.status == 200 and _paths(api)[file_id].read_text() == second


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    ["", "{broken", '{"a": 1,}', '["a", "list"]', '"text"', "12", "null", "[" * 100_000],
)
async def test_text_that_is_not_a_json_object_is_refused(api, text):
    created = await _save(api, "project-settings", text, None)
    original = _write(api, "user-settings", '{"kept": true}').read_text()
    replaced = await _save(api, "user-settings", text, original)

    assert [created.status, replaced.status] == [400, 400]
    assert (await created.json())["error"]
    assert not _paths(api)["project-settings"].exists()
    assert _paths(api)["user-settings"].read_text() == original


@pytest.mark.asyncio
async def test_a_stale_json_save_is_a_conflict_until_the_newer_text_is_loaded(api):
    loaded = _write(api, "permissions", '{"rules": {}}').read_text()
    newer = '{"rules": {"run_shell": {"allow": ["ls"]}}}'
    _paths(api)["permissions"].write_text(newer)

    stale = await _save(api, "permissions", '{"rules": {"mine": {}}}', loaded)
    as_new = await _save(api, "permissions", '{"rules": {"mine": {}}}', None)

    assert [stale.status, as_new.status] == [409, 409]
    assert "changed on disk" in (await stale.json())["error"]
    assert _paths(api)["permissions"].read_text() == newer

    reloaded = (await (await _open(api, "permissions")).json())["text"]
    saved = await _save(api, "permissions", '{"rules": {"mine": {}}}', reloaded)
    assert saved.status == 200 and json.loads(_paths(api)["permissions"].read_text()) == {
        "rules": {"mine": {}}
    }


@pytest.mark.asyncio
async def test_the_managed_file_is_shown_and_never_written(api):
    stored = '{"disableAllHooks": true}'
    path = _write(api, "managed-settings", stored)

    shown = await (await _open(api, "managed-settings")).json()
    refused = await _save(api, "managed-settings", "{}", stored)

    assert shown["readonly"] is True and shown["text"] == stored
    assert refused.status == 403 and "read-only" in (await refused.json())["error"]
    assert path.read_text() == stored


@pytest.mark.asyncio
async def test_a_save_must_say_what_it_expects_and_stay_under_the_size_cap(api):
    path = "/api/rawfiles/user-settings"

    no_expected = await api.put(path, json={"text": "{}"})
    wrong_expected = await api.put(path, json={"text": "{}", "expected": 3})
    no_text = await api.put(path, json={"expected": None})
    wrong_text = await api.put(path, json={"text": {"a": 1}, "expected": None})
    too_large = await api.put(
        path, json={"text": '{"a": "' + "x" * MAX_TEXT_BYTES + '"}', "expected": None}
    )
    lone_surrogate = await api.put(
        path,
        data='{"text": "{\\"a\\": \\"\\ud800\\"}", "expected": null}',
        headers={"Content-Type": "application/json"},
    )

    assert [no_expected.status, wrong_expected.status, no_text.status, wrong_text.status] == [
        400,
        400,
        400,
        400,
    ]
    assert too_large.status == 413 and lone_surrogate.status == 400
    assert not _paths(api)["user-settings"].exists()


@pytest.mark.asyncio
async def test_a_project_file_that_leads_outside_the_project_is_not_opened(api, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text('{"private": true}')
    _paths(api)["mcp"].symlink_to(outside)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (api.project / ".koder").symlink_to(elsewhere, target_is_directory=True)

    for file_id in ("mcp", "project-settings", "local-settings"):
        opened = await _open(api, file_id)
        saved = await _save(api, file_id, '{"written": true}', None)
        assert [opened.status, saved.status] == [409, 409], file_id
        assert "outside the project" in (await opened.json())["error"]
    assert outside.read_text() == '{"private": true}' and list(elsewhere.iterdir()) == []


@pytest.mark.asyncio
async def test_a_linked_user_file_is_edited_through_its_link(api, tmp_path):
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    target = dotfiles / "koder-settings.json"
    target.write_text('{"from": "dotfiles"}')
    link = _paths(api)["user-settings"]
    link.parent.mkdir()
    link.symlink_to(target)

    saved = await _save(api, "user-settings", '{"from": "the web"}', '{"from": "dotfiles"}')

    assert saved.status == 200
    assert link.is_symlink() and target.read_text() == '{"from": "the web"}'


@pytest.mark.asyncio
async def test_saving_a_settings_file_tells_config_change_hooks_and_survives_their_failure(
    api, tmp_path
):
    marker = tmp_path / "announced.txt"
    hooks = {
        "ConfigChange": [
            {
                "matcher": "project_settings",
                "hooks": [{"type": "command", "command": f"cat >> '{marker}'"}],
            },
            {"matcher": "local_settings", "hooks": [{"type": "command", "command": "exit 2"}]},
        ]
    }
    _write(api, "user-settings", json.dumps({"hooks": hooks}))

    project = await _save(api, "project-settings", '{"agent": "reviewer"}', None)
    unchanged = await _save(
        api, "project-settings", '{"agent": "reviewer"}', '{"agent": "reviewer"}'
    )
    other = await _save(api, "mcp", '{"mcpServers": {}}', None)
    local = await _save(api, "local-settings", '{"agent": "mine"}', None)

    assert [project.status, unchanged.status, other.status, local.status] == [200, 200, 200, 200]
    announced = [json.loads(line) for line in marker.read_text().splitlines()]
    assert announced == [
        {
            "event": "ConfigChange",
            "source": "project_settings",
            "file_path": str(_paths(api)["project-settings"].resolve()),
        }
    ]
    assert _paths(api)["local-settings"].read_text() == '{"agent": "mine"}'


# -- the settings bundle --------------------------------------------------------------


@pytest.mark.asyncio
async def test_export_returns_the_bundle_the_command_line_writes(api):
    _write(api, "config", "model:\n  name: demo\n")
    _write(api, "user-settings", '{"outputStyle": {"theme": "dark"}}')
    _write(api, "project-settings", '{"agent": "reviewer"}')
    (api.home / ".koder" / "memory").mkdir()
    (api.home / ".koder" / "memory" / "note.md").write_text("remember this\n")

    everything = await api.post(
        "/api/rawfiles/export", json={"scope": "all", "cwd": str(api.project)}
    )
    user_only = await api.post("/api/rawfiles/export", json={"scope": "user"})
    payload = await everything.json()
    bundle = payload["bundle"]

    assert everything.status == 200 and payload["skipped"] == []
    assert bundle["format"] == "koder-settings-bundle" and bundle["version"] == 1
    assert bundle["scope"] == "all" and payload["file_count"] == len(bundle["files"]) == 4
    by_role = {item["role"]: item for item in bundle["files"]}
    assert by_role["user_config"]["content"] == "model:\n  name: demo\n"
    assert by_role["project_settings"]["content"] == '{"agent": "reviewer"}'
    assert by_role["user_memory"]["relative_path"] == "note.md"
    assert (
        by_role["user_settings"]["sha256"]
        == hashlib.sha256(b'{"outputStyle": {"theme": "dark"}}').hexdigest()
    )
    user_roles = {item["role"] for item in (await user_only.json())["bundle"]["files"]}
    assert user_roles == {"user_config", "user_settings", "user_memory"}


@pytest.mark.asyncio
async def test_bundle_requests_need_a_known_scope(api):
    for body in ({}, {"scope": "everything"}, {"scope": 3}):
        assert (await api.post("/api/rawfiles/export", json=body)).status == 400
        refused = await api.post(
            "/api/rawfiles/import", json={**body, "bundle": _bundle(), "dry_run": True}
        )
        assert refused.status == 400


@pytest.mark.asyncio
async def test_a_dry_run_says_what_an_import_would_write_and_writes_nothing(api):
    _write(api, "config", "model:\n  name: current\n")
    _write(api, "user-settings", '{"same": true}')
    bundle = _bundle(
        _bundle_entry("user_config", "user", "model:\n  name: imported\n", "config.yaml"),
        _bundle_entry("user_settings", "user", '{"same": true}', "settings.json"),
        _bundle_entry("project_settings", "project", '{"agent": "reviewer"}', "settings.json"),
        _bundle_entry("project_memory", "project", "a note\n", "notes/first.md"),
    )

    response = await _import(api, bundle)
    payload = await response.json()

    assert response.status == 200, payload
    assert payload["dry_run"] is True and payload["written"] == 3 and payload["unchanged"] == 1
    assert payload["backups"] == [] and payload["files_omitted"] == 0
    project = api.project.resolve()
    assert payload["files"] == [
        {
            "role": "user_config",
            "scope": "user",
            "path": str(_paths(api)["config"]),
            "state": "changed",
        },
        {
            "role": "user_settings",
            "scope": "user",
            "path": str(_paths(api)["user-settings"]),
            "state": "unchanged",
        },
        {
            "role": "project_settings",
            "scope": "project",
            "path": str(project / ".koder" / "settings.json"),
            "state": "new",
        },
        {
            "role": "project_memory",
            "scope": "project",
            "path": str(project / ".koder" / "memory" / "notes" / "first.md"),
            "state": "new",
        },
    ]
    assert _paths(api)["config"].read_text() == "model:\n  name: current\n"
    assert not _paths(api)["project-settings"].exists()


@pytest.mark.asyncio
async def test_an_import_writes_the_files_and_keeps_backups_of_what_it_replaced(api):
    _write(api, "config", "model:\n  name: before\n")
    _write(api, "user-settings", '{"before": true}')
    exported = (await (await api.post("/api/rawfiles/export", json={"scope": "user"})).json())[
        "bundle"
    ]
    _paths(api)["config"].write_text("model:\n  name: after\n")
    _paths(api)["user-settings"].unlink()

    response = await _import(api, exported, scope="user", dry_run=False)
    payload = await response.json()

    assert response.status == 200, payload
    assert payload["dry_run"] is False and payload["written"] == 2 and payload["unchanged"] == 0
    assert {item["state"] for item in payload["files"]} == {"changed", "new"}
    assert _paths(api)["config"].read_text() == "model:\n  name: before\n"
    assert _paths(api)["user-settings"].read_text() == '{"before": true}'
    assert len(payload["backups"]) == 1 and payload["backups"][0].startswith(
        str(_paths(api)["config"]) + ".bak-"
    )
    backup = next(_paths(api)["config"].parent.glob("config.yaml.bak-*"))
    assert backup.read_text() == "model:\n  name: after\n"


@pytest.mark.asyncio
async def test_an_import_can_be_limited_to_one_scope(api):
    bundle = _bundle(
        _bundle_entry("user_settings", "user", '{"user": true}', "settings.json"),
        _bundle_entry("project_settings", "project", '{"project": true}', "settings.json"),
    )

    response = await _import(api, bundle, scope="project", dry_run=False)
    payload = await response.json()

    assert response.status == 200 and payload["written"] == 1
    assert [item["role"] for item in payload["files"]] == ["project_settings"]
    assert _paths(api)["project-settings"].read_text() == '{"project": true}'
    assert not _paths(api)["user-settings"].exists()


@pytest.mark.asyncio
async def test_a_bundle_that_does_not_validate_is_refused_whole(api):
    good = _bundle_entry("user_settings", "user", '{"fine": true}', "settings.json")
    tampered = {
        **_bundle_entry("user_keybindings", "user", "{}", "keybindings.json"),
        "sha256": "0" * 64,
    }
    bad_config = _bundle_entry(
        "user_config",
        "user",
        f"model:\n  api_key: {SECRET}\n  reasoning_effort: extreme\n",
        "config.yaml",
    )
    not_object = _bundle_entry("project_settings", "project", "[1, 2]", "settings.json")
    escaping = _bundle_entry("user_memory", "user", "x", "../../escape.md")
    cases = [
        _bundle(good, format="something-else"),
        _bundle(good, version=2),
        _bundle(good, files="none"),
        _bundle(good, tampered),
        _bundle(good, bad_config),
        _bundle(good, not_object),
        _bundle(good, escaping),
        _bundle(good, {"role": "user_secrets", "scope": "user", "content": "x"}),
    ]

    for bundle in cases:
        for dry_run in (True, False):
            response = await _import(api, bundle, dry_run=dry_run)
            text = await response.text()
            assert response.status == 400, text
            assert SECRET not in text and "extreme" not in text
    assert not (api.home / ".koder" / "settings.json").exists()
    assert not (api.home / "escape.md").exists()


@pytest.mark.asyncio
async def test_an_import_needs_a_bundle_object_and_an_explicit_dry_run(api):
    not_object = await api.post(
        "/api/rawfiles/import", json={"bundle": "{}", "scope": "all", "dry_run": True}
    )
    no_choice = await api.post("/api/rawfiles/import", json={"bundle": _bundle(), "scope": "all"})
    truthy = await api.post(
        "/api/rawfiles/import", json={"bundle": _bundle(), "scope": "all", "dry_run": "no"}
    )

    assert [not_object.status, no_choice.status, truthy.status] == [400, 400, 400]
