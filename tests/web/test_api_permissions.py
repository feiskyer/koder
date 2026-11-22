"""``/api/permissions``: the rules a new session loads, edited one entry at a time."""

import json

import pytest

RULE = {"behavior": "allow", "tool": "run_shell", "content": "git status*"}


def _settings(client, scope):
    """The file a session started in the test project reads for ``scope``."""
    if scope == "user":
        return client.home / ".koder" / "settings.json"
    name = "settings.json" if scope == "project" else "settings.local.json"
    return client.project / ".koder" / name


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def _loaded(path, scope):
    """The rules the runtime's own loader takes from a settings file."""
    from koder_agent.harness.permissions.rule_sources import RuleHierarchy

    hierarchy = RuleHierarchy()
    hierarchy.load_from_settings(json.loads(path.read_text()), source=scope)
    return hierarchy.get_effective_rules()


@pytest.mark.asyncio
async def test_an_empty_home_reports_modes_files_and_the_tools_a_rule_can_name(api):
    response = await api.get("/api/permissions")
    payload = await response.json()

    assert response.status == 200, payload
    assert payload["cwd"] == str(api.project.resolve())
    assert payload["mode"] == {
        "key": "harness.permission_mode",
        "options": ["default", "strict", "bypass", "plan", "acceptEdits", "dontAsk"],
        "configured": "default",
        "effective": "default",
        "env": {"name": "KODER_PERMISSION_MODE", "active": False, "value": None},
    }
    assert [(item["scope"], item["path"], item["exists"]) for item in payload["files"]] == [
        (scope, str(_settings(api, scope).resolve()), False)
        for scope in ("user", "project", "local")
    ]
    assert all(item["error"] is None and item["ignored"] == [] for item in payload["files"])
    assert payload["rules"] == []
    assert payload["approvals"] == {
        "path": str(api.home / ".koder" / "permissions.json"),
        "exists": False,
        "error": None,
        "entries": [],
    }
    assert payload["tools"] == sorted(payload["tools"])
    assert {"run_shell", "edit_file", "web_fetch"} <= set(payload["tools"])
    assert payload["targets"]["run_shell"] == "command"
    assert payload["targets"]["edit_file"] == "path"
    assert "todo_write" not in payload["targets"]


@pytest.mark.asyncio
async def test_the_environment_overrides_the_configured_mode(api, monkeypatch):
    _write(api.home / ".koder" / "config.yaml", "harness:\n  permission_mode: acceptEdits\n")

    configured = (await (await api.get("/api/permissions")).json())["mode"]
    monkeypatch.setenv("KODER_PERMISSION_MODE", "plan")
    overridden = (await (await api.get("/api/permissions")).json())["mode"]
    monkeypatch.setenv("KODER_PERMISSION_MODE", "no-such-mode")
    unknown = (await (await api.get("/api/permissions")).json())["mode"]

    assert (configured["configured"], configured["effective"]) == ("acceptEdits", "acceptEdits")
    assert configured["env"]["active"] is False
    assert (overridden["configured"], overridden["effective"]) == ("acceptEdits", "plan")
    assert overridden["env"] == {"name": "KODER_PERMISSION_MODE", "active": True, "value": "plan"}
    # The runtime starts a session in the default mode when the value names none.
    assert unknown["effective"] == "default" and unknown["env"]["value"] == "no-such-mode"


@pytest.mark.asyncio
async def test_rules_are_listed_with_the_file_they_come_from(api):
    _write(
        _settings(api, "user"),
        {"permissions": {"allow": ["run_shell(npm test:*)"], "deny": ["run_shell(rm -rf *)"]}},
    )
    _write(_settings(api, "project"), {"permissions": {"allow": ["edit_file(/srv/app/src/)"]}})
    _write(
        _settings(api, "local"),
        {
            "permissions": {
                "allow": ["web_fetch(https://docs.example.com/*)", "WebSearch", "a b(c)"]
            }
        },
    )

    payload = await (await api.get("/api/permissions")).json()

    assert payload["rules"] == [
        {
            "scope": "user",
            "behavior": "allow",
            "tool": "run_shell",
            "content": "npm test:*",
            "raw": "run_shell(npm test:*)",
        },
        {
            "scope": "user",
            "behavior": "deny",
            "tool": "run_shell",
            "content": "rm -rf *",
            "raw": "run_shell(rm -rf *)",
        },
        {
            "scope": "project",
            "behavior": "allow",
            "tool": "edit_file",
            "content": "/srv/app/src/",
            "raw": "edit_file(/srv/app/src/)",
        },
        {
            "scope": "local",
            "behavior": "allow",
            "tool": "web_fetch",
            "content": "https://docs.example.com/*",
            "raw": "web_fetch(https://docs.example.com/*)",
        },
    ]
    files = {item["scope"]: item for item in payload["files"]}
    assert all(item["exists"] and item["error"] is None for item in files.values())
    # What a session skips is said, not hidden.
    assert files["local"]["ignored"] == ["WebSearch", "a b(c)"]
    assert files["user"]["ignored"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["user", "project", "local"])
async def test_a_rule_is_added_to_the_file_of_its_scope_and_unknown_keys_survive(api, scope):
    path = _settings(api, scope)
    _write(
        path,
        {
            "zeta": [1, 2],
            "permissions": {"allow": ["read_file(/tmp/)"], "ask": ["kept(as written)"]},
            "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "true"}]}]},
        },
    )

    response = await api.post(
        "/api/permissions/rules",
        json={"scope": scope, "behavior": "deny", "tool": " run_shell ", "content": " git push* "},
    )
    payload = await response.json()

    assert response.status == 200, payload
    stored = json.loads(path.read_text())
    assert list(stored) == ["zeta", "permissions", "hooks"]
    assert stored["zeta"] == [1, 2] and stored["hooks"]["Stop"][0]["hooks"][0]["command"] == "true"
    assert stored["permissions"] == {
        "allow": ["read_file(/tmp/)"],
        "ask": ["kept(as written)"],
        "deny": ["run_shell(git push*)"],
    }
    assert {
        "scope": scope,
        "behavior": "deny",
        "tool": "run_shell",
        "content": "git push*",
        "raw": "run_shell(git push*)",
    } in payload["rules"]
    assert _loaded(path, scope) == {
        "read_file": {"allow": ["/tmp/"]},
        "run_shell": {"deny": ["git push*"]},
    }
    # Only the file of that scope was created.
    others = [_settings(api, other) for other in ("user", "project", "local") if other != scope]
    assert not any(other.exists() for other in others)


@pytest.mark.asyncio
async def test_adding_a_rule_that_is_already_there_changes_nothing(api):
    body = {"scope": "user", **RULE}

    first = await api.post("/api/permissions/rules", json=body)
    written = _settings(api, "user").read_text()
    again = await api.post("/api/permissions/rules", json=body)
    # The same rule may be allowed in one file and denied in another: each list is its own.
    denied = await api.post("/api/permissions/rules", json={**body, "behavior": "deny"})

    assert first.status == 200 and again.status == 200 and denied.status == 200
    assert json.loads(written) == {"permissions": {"allow": ["run_shell(git status*)"]}}
    assert (await again.json())["rules"] == (await first.json())["rules"]
    assert json.loads(_settings(api, "user").read_text()) == {
        "permissions": {"allow": ["run_shell(git status*)"], "deny": ["run_shell(git status*)"]}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["user", "project", "local"])
async def test_a_rule_is_removed_from_the_file_of_its_scope(api, scope):
    path = _settings(api, scope)
    _write(
        path,
        {
            "outputStyle": {"theme": "dark"},
            "permissions": {
                "allow": ["run_shell(git status*)", "run_shell(ls)", "run_shell(git status*)"],
                "deny": ["run_shell(rm *)"],
            },
        },
    )

    removed = await api.delete("/api/permissions/rules", json={"scope": scope, **RULE})
    after_first = json.loads(path.read_text())
    last_deny = await api.delete(
        "/api/permissions/rules",
        json={"scope": scope, "behavior": "deny", "tool": "run_shell", "content": "rm *"},
    )
    last_allow = await api.delete(
        "/api/permissions/rules",
        json={"scope": scope, "behavior": "allow", "tool": "run_shell", "content": "ls"},
    )

    assert [removed.status, last_deny.status, last_allow.status] == [200, 200, 200]
    assert after_first == {
        "outputStyle": {"theme": "dark"},
        "permissions": {"allow": ["run_shell(ls)"], "deny": ["run_shell(rm *)"]},
    }
    # The lists an edit empties are dropped; what the page does not own stays.
    assert json.loads(path.read_text()) == {"outputStyle": {"theme": "dark"}}
    assert (await last_allow.json())["rules"] == []


@pytest.mark.asyncio
async def test_removing_a_rule_that_is_not_there_leaves_the_file_alone(api):
    path = _settings(api, "project")
    _write(path, '{"permissions": {"allow": ["run_shell(ls)"]}}')

    absent = await api.delete("/api/permissions/rules", json={"scope": "project", **RULE})
    other_list = await api.delete(
        "/api/permissions/rules",
        json={"scope": "project", "behavior": "deny", "tool": "run_shell", "content": "ls"},
    )
    no_file = await api.delete("/api/permissions/rules", json={"scope": "local", **RULE})

    assert [absent.status, other_list.status, no_file.status] == [200, 200, 200]
    assert path.read_text() == '{"permissions": {"allow": ["run_shell(ls)"]}}'
    assert not _settings(api, "local").exists()
    assert [rule["raw"] for rule in (await no_file.json())["rules"]] == ["run_shell(ls)"]


@pytest.mark.asyncio
async def test_project_and_local_rules_belong_to_the_project_the_request_names(api, tmp_path):
    other = tmp_path / "other project"
    other.mkdir()

    by_body = await api.post(
        "/api/permissions/rules", json={"scope": "project", "cwd": str(other), **RULE}
    )
    by_query = await api.post(
        f"/api/permissions/rules?cwd={other}",
        json={"scope": "local", "behavior": "deny", "tool": "read_file", "content": "/etc/"},
    )
    there = await (await api.get("/api/permissions", params={"cwd": str(other)})).json()
    here = await (await api.get("/api/permissions")).json()

    assert by_body.status == 200 and by_query.status == 200
    assert (await by_body.json())["cwd"] == str(other.resolve())
    assert json.loads((other / ".koder" / "settings.json").read_text()) == {
        "permissions": {"allow": ["run_shell(git status*)"]}
    }
    assert json.loads((other / ".koder" / "settings.local.json").read_text()) == {
        "permissions": {"deny": ["read_file(/etc/)"]}
    }
    assert [(rule["scope"], rule["raw"]) for rule in there["rules"]] == [
        ("project", "run_shell(git status*)"),
        ("local", "read_file(/etc/)"),
    ]
    assert here["rules"] == [] and not (api.project / ".koder").exists()


@pytest.mark.asyncio
async def test_a_damaged_file_is_reported_and_never_overwritten(api):
    path = _settings(api, "user")
    _write(path, '{"permissions": {"allow": ["run_shell(ls)"]')

    payload = await (await api.get("/api/permissions")).json()
    added = await api.post("/api/permissions/rules", json={"scope": "user", **RULE})
    removed = await api.delete("/api/permissions/rules", json={"scope": "user", **RULE})
    elsewhere = await api.post("/api/permissions/rules", json={"scope": "project", **RULE})

    user = next(item for item in payload["files"] if item["scope"] == "user")
    assert user["exists"] is True and "Not valid JSON" in user["error"]
    assert payload["rules"] == []
    assert added.status == 409 and removed.status == 409
    error = (await added.json())["error"]
    assert str(path) in error and "Not valid JSON" in error
    assert path.read_text() == '{"permissions": {"allow": ["run_shell(ls)"]'
    # A broken user file does not stop edits to the project's.
    assert elsewhere.status == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "problem"),
    [
        ('{"permissions": ["run_shell(ls)"]}', "`permissions` must be an object."),
        ('{"permissions": {"allow": "run_shell(ls)"}}', "`permissions.allow` must be a list."),
        ('{"permissions": {"allow": ["a(b)", 7]}}', "`permissions.allow` must hold only strings."),
        ("[1, 2]", "The file must hold a JSON object."),
    ],
)
async def test_a_shape_an_edit_would_destroy_is_refused(api, content, problem):
    path = _settings(api, "local")
    _write(path, content)

    payload = await (await api.get("/api/permissions")).json()
    added = await api.post("/api/permissions/rules", json={"scope": "local", **RULE})

    local = next(item for item in payload["files"] if item["scope"] == "local")
    assert local["error"] == problem and payload["rules"] == []
    assert added.status == 409 and problem in (await added.json())["error"]
    assert path.read_text() == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scope": "policy"}, "`scope` must be one of: user, project, local."),
        ({"scope": None}, "`scope` must be one of: user, project, local."),
        ({"behavior": "ask"}, "`behavior` must be one of: allow, deny."),
        ({"tool": ""}, "`tool` is required."),
        ({"tool": "   "}, "`tool` and `content` are required."),
        ({"tool": 5}, "`tool` must be a string."),
        ({"tool": "run-shell"}, "`tool` may hold only letters, digits and underscores."),
        ({"tool": "run shell"}, "`tool` may hold only letters, digits and underscores."),
        ({"tool": "run_shell(ls)"}, "`tool` may hold only letters, digits and underscores."),
        ({"tool": "t" * 129}, "`tool` is too long."),
        ({"content": None}, "`content` is required."),
        ({"content": " \t "}, "`tool` and `content` are required."),
        (
            {"content": "ls\nrm -rf /"},
            "`content` must be a single line without control characters.",
        ),
        ({"content": "x" * 2049}, "`content` is too long."),
        ({"cwd": "relative/path"}, "The project directory must be an absolute path."),
    ],
)
async def test_a_rule_that_cannot_be_loaded_is_refused_before_any_file_is_touched(
    api, change, message
):
    response = await api.post("/api/permissions/rules", json={"scope": "local", **RULE, **change})

    assert response.status == 400
    assert (await response.json())["error"] == message
    assert not (api.project / ".koder").exists() and not (api.home / ".koder").exists()


@pytest.mark.asyncio
async def test_requests_that_are_not_objects_or_name_no_directory_are_refused(api, tmp_path):
    not_an_object = await api.post("/api/permissions/rules", json=["scope", "user"])
    not_json = await api.post("/api/permissions/rules", data="{nope")
    missing = await api.get("/api/permissions", params={"cwd": str(tmp_path / "gone")})
    removal = await api.delete(
        "/api/permissions/rules", json={"scope": "user", "tool": "run_shell"}
    )

    assert [not_an_object.status, not_json.status, missing.status, removal.status] == [400] * 4
    assert "Not a directory" in (await missing.json())["error"]
    assert (await removal.json())["error"] == "`behavior` must be one of: allow, deny."


@pytest.mark.asyncio
async def test_a_pattern_may_hold_brackets_and_other_scripts(api):
    for content in ("echo $(date) (now)", "git commit -m 修复*", "a)"):
        response = await api.post(
            "/api/permissions/rules",
            json={"scope": "user", "behavior": "allow", "tool": "run_shell", "content": content},
        )
        assert response.status == 200, await response.json()

    payload = await (await api.get("/api/permissions")).json()
    removed = await api.delete(
        "/api/permissions/rules",
        json={"scope": "user", "behavior": "allow", "tool": "run_shell", "content": "a)"},
    )

    assert [rule["content"] for rule in payload["rules"]] == [
        "echo $(date) (now)",
        "git commit -m 修复*",
        "a)",
    ]
    assert "修复" in _settings(api, "user").read_text(encoding="utf-8")
    assert [rule["content"] for rule in (await removed.json())["rules"]] == [
        "echo $(date) (now)",
        "git commit -m 修复*",
    ]


def _store(client):
    return client.home / ".koder" / "permissions.json"


SAVED = {
    "note": "kept",
    "rules": {
        "run_shell": {"allow": ["npm test:*", "git status:*"], "deny": ["rm:*"]},
        "edit_file": {"allow": ["/srv/app/src/"]},
        "mcp__files-server__read": {"allow": ["/data/"]},
    },
}


@pytest.mark.asyncio
async def test_saved_approvals_are_listed_as_the_store_holds_them(api):
    _write(_store(api), SAVED)

    approvals = (await (await api.get("/api/permissions")).json())["approvals"]

    assert approvals["exists"] is True and approvals["error"] is None
    assert [(item["tool"], item["behavior"], item["content"]) for item in approvals["entries"]] == [
        ("run_shell", "allow", "npm test:*"),
        ("run_shell", "allow", "git status:*"),
        ("run_shell", "deny", "rm:*"),
        ("edit_file", "allow", "/srv/app/src/"),
        ("mcp__files-server__read", "allow", "/data/"),
    ]
    assert approvals["entries"][0]["raw"] == "run_shell(npm test:*)"


@pytest.mark.asyncio
async def test_removing_an_approval_rewrites_the_store_in_its_own_format(api):
    from koder_agent.harness.permissions.persistence import PermissionStore

    _write(_store(api), SAVED)

    one = await api.delete(
        "/api/permissions/approvals", json={"tool": "run_shell", "content": "npm test:*"}
    )
    after_one = _store(api).read_text()
    denied = await api.delete(
        "/api/permissions/approvals",
        json={"tool": "run_shell", "behavior": "deny", "content": "rm:*"},
    )
    whole_tool = await api.delete(
        "/api/permissions/approvals", json={"tool": "edit_file", "content": "/srv/app/src/"}
    )
    dashed = await api.delete(
        "/api/permissions/approvals", json={"tool": "mcp__files-server__read", "content": "/data/"}
    )

    assert [one.status, denied.status, whole_tool.status, dashed.status] == [200] * 4
    expected = {
        "note": "kept",
        "rules": {
            "run_shell": {"allow": ["git status:*"], "deny": ["rm:*"]},
            "edit_file": {"allow": ["/srv/app/src/"]},
            "mcp__files-server__read": {"allow": ["/data/"]},
        },
    }
    assert after_one == json.dumps(expected, indent=2, sort_keys=True)
    remaining = {"note": "kept", "rules": {"run_shell": {"allow": ["git status:*"]}}}
    assert json.loads(_store(api).read_text()) == remaining
    assert PermissionStore(_store(api)).load() == remaining
    assert (await dashed.json())["approvals"]["entries"] == [
        {
            "behavior": "allow",
            "tool": "run_shell",
            "content": "git status:*",
            "raw": "run_shell(git status:*)",
        }
    ]
    assert not _store(api).with_suffix(".json.tmp").exists()


@pytest.mark.asyncio
async def test_removing_an_approval_that_is_not_saved_leaves_the_store_untouched(api):
    text = json.dumps(SAVED)
    _write(_store(api), text)

    for body in (
        {"tool": "run_shell", "content": "npm run:*"},
        {"tool": "run_shell", "behavior": "deny", "content": "npm test:*"},
        {"tool": "write_file", "content": "/srv/app/src/"},
    ):
        response = await api.delete("/api/permissions/approvals", json=body)
        assert response.status == 200, await response.json()

    assert _store(api).read_text() == text


@pytest.mark.asyncio
async def test_an_approval_can_be_removed_before_any_store_exists(api):
    response = await api.delete(
        "/api/permissions/approvals", json={"tool": "run_shell", "content": "ls"}
    )

    assert response.status == 200
    assert (await response.json())["approvals"]["entries"] == []
    assert not _store(api).exists()


@pytest.mark.asyncio
async def test_a_damaged_store_is_reported_and_never_emptied(api):
    _write(_store(api), '{"rules": {"run_shell": {"allow": ["npm test:*"]')

    approvals = (await (await api.get("/api/permissions")).json())["approvals"]
    response = await api.delete(
        "/api/permissions/approvals", json={"tool": "run_shell", "content": "npm test:*"}
    )

    assert approvals["entries"] == [] and "Not valid JSON" in approvals["error"]
    assert response.status == 409
    assert str(_store(api)) in (await response.json())["error"]
    assert _store(api).read_text() == '{"rules": {"run_shell": {"allow": ["npm test:*"]'


@pytest.mark.asyncio
async def test_an_approval_must_be_named_in_full(api):
    _write(_store(api), SAVED)

    no_tool = await api.delete("/api/permissions/approvals", json={"content": "npm test:*"})
    no_content = await api.delete("/api/permissions/approvals", json={"tool": "run_shell"})
    behavior = await api.delete(
        "/api/permissions/approvals",
        json={"tool": "run_shell", "content": "npm test:*", "behavior": "always"},
    )

    assert [no_tool.status, no_content.status, behavior.status] == [400, 400, 400]
    assert json.loads(_store(api).read_text()) == SAVED


@pytest.mark.asyncio
async def test_a_store_of_another_shape_reads_as_empty(api):
    _write(_store(api), {"rules": {"run_shell": ["ls"], "edit_file": {"allow": "/tmp/"}, "x": 1}})

    approvals = (await (await api.get("/api/permissions")).json())["approvals"]

    assert approvals["entries"] == [] and approvals["error"] is None


@pytest.mark.asyncio
async def test_the_page_still_loads_when_the_tool_list_cannot_be_built(api, monkeypatch):
    import koder_agent.tools

    def broken():
        raise RuntimeError("tools are unavailable")

    monkeypatch.setattr(koder_agent.tools, "get_all_tools", broken)

    payload = await (await api.get("/api/permissions")).json()

    assert payload["tools"] == [] and payload["targets"] == {}
    assert payload["mode"]["configured"] == "default" and len(payload["files"]) == 3


@pytest.mark.asyncio
async def test_a_file_too_large_to_be_settings_is_not_listed(api):
    rules = [f"run_shell(echo {number:06d} {'x' * 80})" for number in range(3000)]
    _write(_settings(api, "user"), {"permissions": {"allow": rules}})

    payload = await (await api.get("/api/permissions")).json()

    user = next(item for item in payload["files"] if item["scope"] == "user")
    assert "larger than 256 KiB" in user["error"] and payload["rules"] == []
