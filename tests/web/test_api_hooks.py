"""``/api/hooks``: the hooks each settings file stores, edits to them, and project approval."""

import json

import pytest

from koder_agent.web.api.hooks import MAX_GROUPS

ECHO = {"type": "command", "command": "echo checked"}


def _file(client, scope):
    if scope == "user":
        return client.home / ".koder" / "settings.json"
    name = "settings.json" if scope == "project" else "settings.local.json"
    return client.project / ".koder" / name


def _stored(client, scope):
    return json.loads(_file(client, scope).read_text())


def _write(client, scope, data):
    path = _file(client, scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


async def _get(client, cwd=None):
    response = await client.get("/api/hooks", params={"cwd": str(cwd or client.project)})
    assert response.status == 200, await response.text()
    return await response.json()


async def _put(client, scope, event, groups, **extra):
    body = {"scope": scope, "cwd": str(client.project), "event": event, "groups": groups, **extra}
    return await client.put("/api/hooks", json=body)


def _scopes(payload):
    return {scope["scope"]: scope for scope in payload["scopes"]}


@pytest.mark.asyncio
async def test_every_event_the_runtime_dispatches_is_listed_with_its_meaning(api):
    from koder_agent.harness.hooks.runtime import HOOK_EVENTS

    payload = await _get(api)

    assert {event["name"] for event in payload["events"]} == HOOK_EVENTS
    assert len(payload["events"]) == len(HOOK_EVENTS)
    assert all(event["meaning"] for event in payload["events"])
    by_name = {event["name"]: event for event in payload["events"]}
    assert by_name["PreToolUse"]["matches"] == "tool" and by_name["Stop"]["matches"] is None
    assert payload["events"][0]["name"] == "PreToolUse"
    assert payload["types"] == ["command", "http", "prompt", "agent"]


@pytest.mark.asyncio
async def test_nothing_configured_reads_as_four_empty_scopes(api):
    payload = await _get(api)

    assert payload["cwd"] == str(api.project.resolve())
    assert [scope["scope"] for scope in payload["scopes"]] == [
        "user",
        "project",
        "local",
        "managed",
    ]
    for scope in payload["scopes"]:
        assert scope["exists"] is False and scope["error"] is None
        assert scope["hooks"] == {} and scope["disableAllHooks"] is False
        assert scope["readonly"] is (scope["scope"] == "managed")
    scopes = _scopes(payload)
    assert scopes["user"]["path"] == str(_file(api, "user"))
    assert scopes["local"]["path"] == str(_file(api, "local").resolve())
    assert scopes["managed"]["path"] == str(api.home / ".koder" / "managed-settings.json")
    assert payload["others"] == []
    assert payload["approval"]["required"] is False


@pytest.mark.asyncio
async def test_hooks_are_reported_as_each_file_stores_them(api):
    user = {"PreToolUse": [{"matcher": "run_shell", "hooks": [{**ECHO, "if": "run_shell(git *)"}]}]}
    _write(api, "user", {"hooks": user, "disableAllHooks": True})
    _write(
        api, "project", {"hooks": {"Stop": [{"hooks": [{"type": "prompt", "prompt": "Done?"}]}]}}
    )
    _write(api, "local", {"permissions": {"allow": []}})
    managed = {
        "SessionStart": [{"hooks": [{"type": "http", "url": "https://audit.example/start"}]}]
    }
    (api.home / ".koder" / "managed-settings.json").write_text(json.dumps({"hooks": managed}))

    scopes = _scopes(await _get(api))

    assert scopes["user"]["hooks"] == user and scopes["user"]["disableAllHooks"] is True
    assert scopes["project"]["hooks"]["Stop"][0]["hooks"][0]["prompt"] == "Done?"
    assert scopes["local"]["exists"] is True and scopes["local"]["hooks"] == {}
    assert scopes["managed"]["hooks"] == managed and scopes["managed"]["readonly"] is True


@pytest.mark.asyncio
async def test_put_replaces_the_groups_of_one_event_and_keeps_the_rest(api):
    _write(
        api,
        "user",
        {"permissions": {"allow": ["run_shell(ls)"]}, "hooks": {"Stop": [{"hooks": [ECHO]}]}},
    )
    groups = [
        {
            "matcher": "edit_file|write_file",
            "hooks": [{**ECHO, "timeout": 120, "once": True, "note": "kept as sent"}],
        }
    ]

    added = await _put(api, "user", "PostToolUse", groups)
    payload = await added.json()

    assert added.status == 200, payload
    assert _scopes(payload)["user"]["hooks"]["PostToolUse"] == groups
    assert _stored(api, "user") == {
        "permissions": {"allow": ["run_shell(ls)"]},
        "hooks": {"Stop": [{"hooks": [ECHO]}], "PostToolUse": groups},
    }

    replaced = await _put(api, "user", "PostToolUse", [{"hooks": [ECHO]}])
    assert replaced.status == 200
    assert _stored(api, "user")["hooks"]["PostToolUse"] == [{"hooks": [ECHO]}]

    removed = await _put(api, "user", "PostToolUse", [])
    assert removed.status == 200
    assert _stored(api, "user")["hooks"] == {"Stop": [{"hooks": [ECHO]}]}

    emptied = await _put(api, "user", "Stop", [])
    assert emptied.status == 200
    assert _stored(api, "user") == {"permissions": {"allow": ["run_shell(ls)"]}}


@pytest.mark.asyncio
async def test_project_and_local_hooks_are_written_into_the_project(api):
    project = await _put(api, "project", "Stop", [{"hooks": [ECHO]}])
    local = await _put(
        api, "local", "SessionEnd", [{"hooks": [{"type": "http", "url": "https://example.test/x"}]}]
    )

    assert project.status == 200 and local.status == 200
    assert _stored(api, "project") == {"hooks": {"Stop": [{"hooks": [ECHO]}]}}
    assert _stored(api, "local")["hooks"]["SessionEnd"][0]["hooks"][0]["type"] == "http"
    assert not _file(api, "user").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["command", "http", "prompt", "agent"])
async def test_every_hook_type_the_runtime_runs_is_accepted(api, kind):
    field = {"command": "command", "http": "url", "prompt": "prompt", "agent": "prompt"}[kind]
    value = "https://example.test/hook" if kind == "http" else "check it"

    response = await _put(api, "user", "Stop", [{"hooks": [{"type": kind, field: value}]}])

    assert response.status == 200, await response.text()
    assert _stored(api, "user")["hooks"]["Stop"][0]["hooks"][0] == {"type": kind, field: value}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event", "groups", "status"),
    [
        ("preToolUse", [{"hooks": [ECHO]}], 400),
        ("NotAnEvent", [{"hooks": [ECHO]}], 400),
        ("Stop", {"hooks": [ECHO]}, 400),
        ("Stop", ["echo hi"], 400),
        ("Stop", [{"hooks": ECHO}], 400),
        ("Stop", [{}], 400),
        ("Stop", [{"hooks": ["echo hi"]}], 400),
        ("Stop", [{"hooks": [{"command": "echo hi"}]}], 400),
        ("Stop", [{"hooks": [{"type": "shell", "command": "echo hi"}]}], 400),
        ("Stop", [{"hooks": [{"type": ["command"], "command": "echo hi"}]}], 400),
        ("Stop", [{"hooks": [{"type": "command"}]}], 400),
        ("Stop", [{"hooks": [{"type": "command", "command": "   "}]}], 400),
        ("Stop", [{"hooks": [{"type": "command", "url": "https://example.test"}]}], 400),
        ("Stop", [{"hooks": [{"type": "http", "command": "echo hi"}]}], 400),
        ("Stop", [{"hooks": [{"type": "http", "url": "file:///etc/passwd"}]}], 400),
        ("Stop", [{"hooks": [{"type": "prompt", "prompt": ""}]}], 400),
        ("Stop", [{"hooks": [{"type": "agent", "command": "echo hi"}]}], 400),
        ("Stop", [{"hooks": [{**ECHO, "timeout": 0}]}], 400),
        ("Stop", [{"hooks": [{**ECHO, "timeout": -5}]}], 400),
        ("Stop", [{"hooks": [{**ECHO, "timeout": "30"}]}], 400),
        ("Stop", [{"hooks": [{**ECHO, "timeout": True}]}], 400),
        ("Stop", [{"matcher": 7, "hooks": [ECHO]}], 400),
        ("Stop", [{"matcher": "x" * 600, "hooks": [ECHO]}], 400),
        ("Stop", [{"hooks": [ECHO]}] * (MAX_GROUPS + 1), 400),
        ("Stop", [{"hooks": [{**ECHO, "command": "x" * 200_000}]}], 413),
        ("", [{"hooks": [ECHO]}], 400),
        ("Stop", None, 400),
    ],
)
async def test_what_dispatch_would_not_run_is_refused_without_writing(api, event, groups, status):
    response = await _put(api, "user", event, groups)

    assert response.status == status, await response.text()
    assert (await response.json())["error"]
    assert not _file(api, "user").exists()


@pytest.mark.asyncio
async def test_a_timeout_json_cannot_store_is_refused(api):
    body = (
        '{"scope": "user", "event": "Stop", "groups": '
        '[{"hooks": [{"type": "command", "command": "echo hi", "timeout": NaN}]}]}'
    )

    response = await api.put("/api/hooks", data=body, headers={"Content-Type": "application/json"})

    assert response.status == 400 and not _file(api, "user").exists()


@pytest.mark.asyncio
async def test_unknown_and_managed_scopes_are_refused(api):
    unknown = await _put(api, "policy", "Stop", [{"hooks": [ECHO]}])
    missing = await api.put("/api/hooks", json={"event": "Stop", "groups": []})
    managed = await _put(api, "managed", "Stop", [{"hooks": [ECHO]}])
    disabled = await api.patch("/api/hooks/disabled", json={"scope": "managed", "value": True})

    assert [unknown.status, missing.status, managed.status, disabled.status] == [400, 400, 403, 403]
    assert not (api.home / ".koder" / "managed-settings.json").exists()


@pytest.mark.asyncio
async def test_a_misspelt_event_can_be_removed_but_not_written(api):
    _write(api, "user", {"hooks": {"preToolUse": [{"hooks": [ECHO]}], "Stop": [{"hooks": [ECHO]}]}})

    refused = await _put(api, "user", "preToolUse", [{"hooks": [ECHO]}])
    removed = await _put(api, "user", "preToolUse", [])

    assert refused.status == 400 and "case-sensitive" in (await refused.json())["error"]
    assert removed.status == 200
    assert _stored(api, "user") == {"hooks": {"Stop": [{"hooks": [ECHO]}]}}


@pytest.mark.asyncio
async def test_disable_all_hooks_is_set_and_cleared_per_scope(api):
    _write(api, "user", {"hooks": {"Stop": [{"hooks": [ECHO]}]}})

    on = await api.patch("/api/hooks/disabled", json={"scope": "user", "value": True})
    assert on.status == 200 and _scopes(await on.json())["user"]["disableAllHooks"] is True
    assert _stored(api, "user") == {"hooks": {"Stop": [{"hooks": [ECHO]}]}, "disableAllHooks": True}

    local = await api.patch(
        "/api/hooks/disabled", json={"scope": "local", "cwd": str(api.project), "value": True}
    )
    assert local.status == 200 and _stored(api, "local") == {"disableAllHooks": True}

    off = await api.patch("/api/hooks/disabled", json={"scope": "user", "value": False})
    assert off.status == 200 and _stored(api, "user") == {"hooks": {"Stop": [{"hooks": [ECHO]}]}}

    for value in ("yes", 1, None):
        wrong = await api.patch("/api/hooks/disabled", json={"scope": "user", "value": value})
        assert wrong.status == 400


@pytest.mark.asyncio
async def test_a_damaged_file_is_reported_and_never_overwritten(api):
    _write(api, "user", '{"hooks": {broken')
    _write(api, "project", {"hooks": ["not", "an", "object"]})

    scopes = _scopes(await _get(api))
    damaged = await _put(api, "user", "Stop", [{"hooks": [ECHO]}])
    misshapen = await _put(api, "project", "Stop", [{"hooks": [ECHO]}])
    toggled = await api.patch("/api/hooks/disabled", json={"scope": "user", "value": True})

    assert "JSON" in scopes["user"]["error"] and scopes["user"]["hooks"] == {}
    assert "not an object" in scopes["project"]["error"] and scopes["project"]["hooks"] == {}
    assert [damaged.status, misshapen.status, toggled.status] == [409, 409, 409]
    assert _file(api, "user").read_text() == '{"hooks": {broken'
    assert _stored(api, "project") == {"hooks": ["not", "an", "object"]}


@pytest.mark.asyncio
async def test_project_hooks_wait_for_approval_of_their_exact_content(api):
    from koder_agent.harness.hooks.project_approval import is_project_hooks_allowed

    await _put(api, "project", "PreToolUse", [{"matcher": "run_shell", "hooks": [ECHO]}])
    await _put(api, "local", "Stop", [{"hooks": [ECHO]}])
    pending = (await _get(api))["approval"]

    assert pending["project_root"] == str(api.project.resolve())
    assert pending["required"] is True and pending["approved"] is False
    assert "not been approved" in pending["reason"] and len(pending["digest"]) == 64
    assert [source["source"] for source in pending["payload"]["sources"]] == [
        "project_settings",
        "local_settings",
    ]
    assert not is_project_hooks_allowed(api.project)

    body = {"cwd": str(api.project)}
    malformed = await api.post("/api/hooks/approval", json={**body, "digest": "abc"})
    absent = await api.post("/api/hooks/approval", json=body)
    stale = await api.post("/api/hooks/approval", json={**body, "digest": "0" * 64})
    assert [malformed.status, absent.status, stale.status] == [400, 400, 409]
    assert not is_project_hooks_allowed(api.project)

    approved = await api.post("/api/hooks/approval", json={**body, "digest": pending["digest"]})
    state = (await approved.json())["approval"]
    assert approved.status == 200 and state["approved"] is True and state["reason"] is None
    assert is_project_hooks_allowed(api.project)

    # Any change to what would run needs a new approval.
    await _put(api, "project", "PreToolUse", [{"matcher": "run_shell", "hooks": [ECHO, ECHO]}])
    changed = (await _get(api))["approval"]
    assert changed["approved"] is False and "changed" in changed["reason"]
    assert changed["digest"] != pending["digest"]
    again = await api.post("/api/hooks/approval", json={**body, "digest": pending["digest"]})
    assert again.status == 409 and not is_project_hooks_allowed(api.project)


@pytest.mark.asyncio
async def test_approval_can_be_withdrawn_and_needs_something_to_approve(api):
    from koder_agent.harness.hooks.project_approval import is_project_hooks_allowed

    nothing = await api.post(
        "/api/hooks/approval", json={"cwd": str(api.project), "digest": "0" * 64}
    )
    assert nothing.status == 409

    await _put(api, "project", "Stop", [{"hooks": [ECHO]}])
    digest = (await _get(api))["approval"]["digest"]
    await api.post("/api/hooks/approval", json={"cwd": str(api.project), "digest": digest})
    assert is_project_hooks_allowed(api.project)

    revoked = await api.delete("/api/hooks/approval", params={"cwd": str(api.project)})
    state = (await revoked.json())["approval"]

    assert revoked.status == 200 and state["approved"] is False and state["required"] is True
    assert not is_project_hooks_allowed(api.project)
    # Withdrawing an approval that does not exist changes nothing and is not an error.
    assert (await api.delete("/api/hooks/approval", params={"cwd": str(api.project)})).status == 200


@pytest.mark.asyncio
async def test_hooks_from_a_parent_directory_are_listed_as_running_but_not_editable(api):
    _write(api, "project", {"hooks": {"PreToolUse": [{"matcher": "run_shell", "hooks": [ECHO]}]}})
    _write(api, "user", {"hooks": {"Stop": [{"hooks": [ECHO]}]}})
    nested = api.project / "packages" / "app"
    nested.mkdir(parents=True)

    payload = await _get(api, cwd=nested)

    assert _scopes(payload)["project"]["exists"] is False
    assert payload["others"] == [
        {
            "event": "PreToolUse",
            "matcher": "run_shell",
            "type": "command",
            "command": "echo checked",
            "source": "project_settings",
            "path": str(_file(api, "project").resolve()),
        }
    ]
    # Seen from the project itself the same hook is one of its own scopes.
    assert (await _get(api))["others"] == []
