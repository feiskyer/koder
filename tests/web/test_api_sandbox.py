"""``/api/sandbox``: the policy the runtime resolves, and edits to the files it reads."""

import json

import pytest

SCOPES = ("user", "project", "local")
V1 = {
    "version": 1,
    "enabled": True,
    "network": {"mode": "restricted", "allowedHosts": ["example.com"]},
}


@pytest.fixture(autouse=True)
def _known_machine(monkeypatch):
    """Two backends and one platform, so no test depends on what this machine has."""
    from koder_agent.harness import sandbox_settings
    from koder_agent.harness.sandbox.backend import SandboxBackendCapabilities as Capabilities
    from koder_agent.harness.sandbox.backend import SandboxBackendStatus as Status

    def statuses(requested=None, *, client_options=None):
        return [
            Status(
                backend_id="unix-local",
                selected=requested == "unix-local",
                available=True,
                reason="available",
                capabilities=Capabilities(supports_network_policy="unsupported"),
                setup_hint="Requires macOS.",
            ),
            Status(
                backend_id="docker",
                selected=requested == "docker",
                available=False,
                reason="docker CLI not found",
                dependency_errors=("docker CLI not found",),
                capabilities=Capabilities(supports_network_policy="enforced"),
                setup_hint="Start Docker.",
            ),
        ]

    monkeypatch.setattr(sandbox_settings, "get_backend_statuses", statuses)
    monkeypatch.setattr(sandbox_settings, "_detect_platform", lambda: "macos")


def _file(client, scope):
    if scope == "managed":
        return client.home / ".koder" / "managed-settings.json"
    if scope == "user":
        return client.home / ".koder" / "settings.json"
    name = "settings.json" if scope == "project" else "settings.local.json"
    return client.project / ".koder" / name


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def _stored(client, scope):
    return json.loads(_file(client, scope).read_text())


def _keys(payload):
    return {item["key"]: item for item in payload["keys"]}


async def _get(client, **params):
    response = await client.get("/api/sandbox", params=params or None)
    payload = await response.json()
    assert response.status == 200, payload
    return payload


async def _patch(client, scope="local", **body):
    response = await client.patch("/api/sandbox", json={"scope": scope, **body})
    return response.status, await response.json()


@pytest.mark.asyncio
async def test_an_unconfigured_project_reports_defaults_files_and_backends(api):
    payload = await _get(api)

    assert payload["cwd"] == str(api.project.resolve())
    assert payload["error"] is None and payload["policy_locked"] is False
    assert payload["state"] == {
        "enabled": False,
        "mode": "danger-full-access",
        "backend": "unix-local",
        "backend_available": True,
        "backend_reason": "available",
        "network_enforcement": "unsupported",
        "domain_enforcement": "unknown",
        "platform": "macos",
        "platform_supported": True,
        "platform_enabled": True,
        "dependency_errors": [],
        "version": None,
    }
    assert payload["sources"] == [
        {
            "scope": scope,
            "path": str(_file(api, scope)),
            "exists": False,
            "error": None,
            "sandbox": None,
        }
        for scope in ("managed", "local", "project", "user")
    ]
    assert payload["backends"] == [
        {
            "id": "unix-local",
            "selected": True,
            "available": True,
            "reason": "available",
            "setup_hint": "Requires macOS.",
        },
        {
            "id": "docker",
            "selected": False,
            "available": False,
            "reason": "docker CLI not found",
            "setup_hint": "Start Docker.",
        },
    ]
    keys = _keys(payload)
    assert list(keys) == [
        "enabled",
        "mode",
        "backend",
        "executionMode",
        "autoAllowBashIfSandboxed",
        "networkAccess",
        "allowedDomains",
        "deniedDomains",
        "excludedCommands",
        "protectedPaths",
        "denyWrite",
    ]
    assert all(
        item["value"] == item["default"] and item["origins"] == [] and item["lock"] is None
        for item in keys.values()
    )
    assert {name: item["type"] for name, item in keys.items() if item["type"] != "list"} == {
        "enabled": "boolean",
        "mode": "enum",
        "backend": "enum",
        "executionMode": "enum",
        "autoAllowBashIfSandboxed": "boolean",
        "networkAccess": "boolean",
    }
    assert keys["mode"]["options"] == ["read-only", "workspace-write", "danger-full-access"]
    assert keys["executionMode"]["options"] == ["workspace", "shell"]
    assert {"unix-local", "docker", "e2b"} <= set(keys["backend"]["options"])
    assert keys["enabled"]["options"] is None
    assert [name for name, item in keys.items() if item["merge"] == "union"] == ["excludedCommands"]
    assert (keys["enabled"]["default"], keys["autoAllowBashIfSandboxed"]["default"]) == (
        False,
        True,
    )
    assert keys["protectedPaths"]["default"] == [".git", ".koder", ".agents", ".codex"]
    assert ".env" in keys["denyWrite"]["default"]


@pytest.mark.asyncio
async def test_each_value_names_the_file_it_comes_from(api):
    _write(
        _file(api, "user"),
        {
            "sandbox": {
                "backend": "docker",
                "excludedCommands": ["make *"],
                "allowedDomains": ["user.example"],
            }
        },
    )
    _write(
        _file(api, "project"),
        {"sandbox": {"enabled": True, "allowedDomains": ["project.example"]}},
    )
    _write(
        _file(api, "local"),
        {"sandbox": {"excludedCommands": ["touch *", "make *"], "networkAccess": True}},
    )

    payload = await _get(api)

    state, keys = payload["state"], _keys(payload)
    assert (state["enabled"], state["mode"], state["backend"]) == (
        True,
        "workspace-write",
        "docker",
    )
    assert (state["backend_available"], state["backend_reason"]) == (False, "docker CLI not found")
    assert state["network_enforcement"] == "enforced"
    assert [item["selected"] for item in payload["backends"]] == [False, True]

    def origins(key):
        return [origin["scope"] for origin in keys[key]["origins"]]

    assert (keys["enabled"]["value"], origins("enabled")) == (True, ["project"])
    assert (keys["backend"]["value"], origins("backend")) == ("docker", ["user"])
    assert (keys["networkAccess"]["value"], origins("networkAccess")) == (True, ["local"])
    # The first file that sets a key wins; excluded commands are gathered from all of them.
    assert (keys["allowedDomains"]["value"], origins("allowedDomains")) == (
        ["project.example"],
        ["project"],
    )
    assert (keys["excludedCommands"]["value"], origins("excludedCommands")) == (
        ["touch *", "make *"],
        ["local", "user"],
    )
    assert (keys["mode"]["value"], origins("mode")) == ("workspace-write", [])
    assert keys["enabled"]["origins"][0]["path"] == str(_file(api, "project"))
    sources = {source["scope"]: source for source in payload["sources"]}
    assert sources["project"]["exists"] is True
    assert sources["project"]["sandbox"] == {
        "enabled": True,
        "allowedDomains": ["project.example"],
    }
    assert sources["managed"]["sandbox"] is None and sources["managed"]["exists"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", SCOPES)
async def test_an_edit_changes_one_file_and_keeps_what_it_does_not_own(api, scope):
    _write(
        _file(api, scope),
        {
            "zeta": 1,
            "sandbox": {"clientOptions": {"image": "python:3.13-slim"}, "backend": "docker"},
            "permissions": {"allow": ["run_shell(ls)"]},
        },
    )

    status, payload = await _patch(
        api,
        scope,
        set={
            "autoAllowBashIfSandboxed": False,
            "excludedCommands": [" docker * ", "docker *", "make *"],
            "allowedDomains": ["example.com"],
        },
    )

    assert status == 200, payload
    stored = _stored(api, scope)
    assert list(stored) == ["zeta", "sandbox", "permissions"]
    assert stored["zeta"] == 1 and stored["permissions"] == {"allow": ["run_shell(ls)"]}
    assert stored["sandbox"] == {
        "clientOptions": {"image": "python:3.13-slim"},
        "backend": "docker",
        "autoAllowBashIfSandboxed": False,
        "excludedCommands": ["docker *", "make *"],
        "allowedDomains": ["example.com"],
    }
    keys = _keys(payload)
    assert keys["autoAllowBashIfSandboxed"]["value"] is False
    assert keys["excludedCommands"]["value"] == ["docker *", "make *"]
    assert keys["allowedDomains"]["origins"] == [{"scope": scope, "path": str(_file(api, scope))}]
    assert not any(_file(api, other).exists() for other in SCOPES if other != scope)


@pytest.mark.asyncio
async def test_the_response_is_what_the_runtime_resolves_from_the_edited_files(api):
    from koder_agent.harness.sandbox_settings import resolve_sandbox_settings

    status, payload = await _patch(
        api,
        "project",
        set={
            "enabled": True,
            "backend": "docker",
            "networkAccess": True,
            "protectedPaths": [".git", "secrets"],
        },
    )

    state = resolve_sandbox_settings(api.project)
    assert status == 200, payload
    assert (state.enabled, state.backend, state.network_access) == (True, "docker", True)
    assert state.protected_paths == (".git", "secrets")
    assert payload["state"]["enabled"] is True and payload["state"]["backend"] == "docker"
    assert _keys(payload)["protectedPaths"]["value"] == [".git", "secrets"]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["excludedCommands", "allowedDomains"])
async def test_a_list_gains_and_loses_entries(api, key):
    first, second = ("npm publish*", "docker *") if key == "excludedCommands" else ("a.io", "b.io")

    added = await _patch(api, set={key: [first]})
    grown = await _patch(api, set={key: [first, second]})
    after_growth = _stored(api, "local")
    shrunk = await _patch(api, set={key: [second]})
    emptied = await _patch(api, set={key: []})
    after_emptying = _stored(api, "local")
    removed = await _patch(api, unset=[key])

    assert [added[0], grown[0], shrunk[0], emptied[0], removed[0]] == [200] * 5
    assert after_growth == {"sandbox": {key: [first, second]}}
    assert _keys(shrunk[1])[key]["value"] == [second]
    # An empty list is a value of its own; removing the key takes the file out of the answer.
    assert after_emptying == {"sandbox": {key: []}}
    assert _keys(emptied[1])[key]["origins"][0]["scope"] == "local"
    assert _stored(api, "local") == {}
    assert _keys(removed[1])[key]["origins"] == []


@pytest.mark.asyncio
async def test_turning_the_sandbox_on_and_off_stores_what_the_command_stores(api, tmp_path):
    from koder_agent.harness.sandbox_settings import update_local_sandbox_settings

    by_command = tmp_path / "by-command"
    by_command.mkdir()

    on = await _patch(api, set={"enabled": True})
    update_local_sandbox_settings(by_command, enabled=True)
    command_on = json.loads((by_command / ".koder" / "settings.local.json").read_text())
    stored_on = _stored(api, "local")
    off = await _patch(api, set={"enabled": False})
    update_local_sandbox_settings(by_command, enabled=False)
    command_off = json.loads((by_command / ".koder" / "settings.local.json").read_text())

    assert on[0] == 200 and off[0] == 200
    assert stored_on == command_on == {"sandbox": {"enabled": True, "mode": "workspace-write"}}
    assert on[1]["state"]["enabled"] is True and on[1]["state"]["mode"] == "workspace-write"
    assert _stored(api, "local") == command_off
    assert command_off == {"sandbox": {"enabled": False, "mode": "danger-full-access"}}
    assert off[1]["state"]["enabled"] is False


@pytest.mark.asyncio
async def test_a_mode_left_by_an_earlier_command_cannot_overrule_the_switch(api):
    # What `/sandbox disable` leaves behind: a mode that keeps the sandbox off by itself.
    _write(
        _file(api, "local"),
        {"sandbox": {"enabled": False, "mode": "danger-full-access", "backend": "docker"}},
    )

    on = await _patch(api, set={"enabled": True})
    strict = await _patch(api, set={"mode": "read-only"})
    still_strict = await _patch(api, set={"enabled": True})
    off_by_mode = await _patch(api, set={"mode": "danger-full-access"})

    assert [on[0], strict[0], still_strict[0], off_by_mode[0]] == [200] * 4
    assert (on[1]["state"]["enabled"], on[1]["state"]["mode"]) == (True, "workspace-write")
    assert (strict[1]["state"]["enabled"], strict[1]["state"]["mode"]) == (True, "read-only")
    # Enabling never loosens a stricter mode the file already names.
    assert still_strict[1]["state"]["mode"] == "read-only"
    assert off_by_mode[1]["state"]["enabled"] is False
    assert _stored(api, "local") == {
        "sandbox": {"enabled": False, "mode": "danger-full-access", "backend": "docker"}
    }


@pytest.mark.asyncio
async def test_keys_named_in_a_request_are_written_as_asked(api):
    both = await _patch(api, set={"enabled": True, "mode": "read-only"})
    after_both = _stored(api, "local")
    only_mode = await _patch(api, unset=["mode"])
    after_mode = _stored(api, "local")
    kept_mode = await _patch(api, set={"enabled": False}, unset=["mode"])
    absent = await _patch(api, unset=["denyWrite", "mode"])

    assert [both[0], only_mode[0], kept_mode[0], absent[0]] == [200] * 4
    assert after_both == {"sandbox": {"enabled": True, "mode": "read-only"}}
    assert after_mode == {"sandbox": {"enabled": True}}
    assert only_mode[1]["state"]["mode"] == "workspace-write"
    assert _stored(api, "local") == {"sandbox": {"enabled": False}}


@pytest.mark.asyncio
async def test_a_backend_is_stored_under_the_name_the_runtime_gives_it(api):
    status, payload = await _patch(api, "user", set={"backend": "SDK-Docker"})

    assert status == 200, payload
    assert _stored(api, "user") == {"sandbox": {"backend": "docker"}}
    assert payload["state"]["backend"] == "docker"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"scope": "managed", "set": {"enabled": True}}, "`scope` must be one of"),
        ({"set": {"enabled": True}}, "`scope` must be one of: user, project, local."),
        ({"scope": "local"}, "Nothing to change."),
        ({"scope": "local", "set": {}, "unset": []}, "Nothing to change."),
        ({"scope": "local", "set": ["enabled"]}, "`set` must be an object and `unset` a list."),
        ({"scope": "local", "unset": "enabled"}, "`set` must be an object and `unset` a list."),
        ({"scope": "local", "set": {"nope": 1}}, "`nope` is not a sandbox setting."),
        ({"scope": "local", "unset": ["sandbox.enabled"]}, "is not a sandbox setting."),
        ({"scope": "local", "unset": [{"enabled": True}]}, "is not a sandbox setting."),
        (
            {"scope": "local", "set": {"network": {"mode": "enabled"}}},
            "`network` is edited in the settings file, not here.",
        ),
        (
            {"scope": "local", "set": {"clientOptions": {"image": "x"}}},
            "`clientOptions` is edited in the settings file, not here.",
        ),
        ({"scope": "local", "unset": ["version"]}, "`version` is edited in the settings file"),
        (
            {"scope": "local", "set": {"writableRoots": ["build"]}},
            "`writableRoots` is edited in the settings file, not here.",
        ),
        ({"scope": "local", "set": {"enabled": "yes"}}, "`enabled` must be true or false."),
        ({"scope": "local", "set": {"networkAccess": 1}}, "`networkAccess` must be true or false."),
        ({"scope": "local", "set": {"mode": "sometimes"}}, "`mode` must be one of: read-only"),
        ({"scope": "local", "set": {"mode": None}}, "`mode` must be one of: read-only"),
        ({"scope": "local", "set": {"backend": "nope"}}, "`backend` must be one of: unix-local"),
        ({"scope": "local", "set": {"backend": ["docker"]}}, "`backend` must be one of"),
        ({"scope": "local", "set": {"backend": " "}}, "`backend` must be one of"),
        (
            {"scope": "local", "set": {"executionMode": "vm"}},
            "`executionMode` must be one of: workspace, shell.",
        ),
        (
            {"scope": "local", "set": {"excludedCommands": "git *"}},
            "`excludedCommands` must be a list of at most 256 strings.",
        ),
        (
            {"scope": "local", "set": {"allowedDomains": ["a.io"] * 257}},
            "`allowedDomains` must be a list of at most 256 strings.",
        ),
        (
            {"scope": "local", "set": {"allowedDomains": ["a.io", 5]}},
            "`allowedDomains` must hold short single-line strings.",
        ),
        (
            {"scope": "local", "set": {"denyWrite": ["  "]}},
            "`denyWrite` must hold short single-line strings.",
        ),
        (
            {"scope": "local", "set": {"excludedCommands": ["ls\nrm -rf /"]}},
            "`excludedCommands` must hold short single-line strings.",
        ),
        (
            {"scope": "local", "set": {"protectedPaths": ["x" * 1025]}},
            "`protectedPaths` must hold short single-line strings.",
        ),
        (
            {"scope": "local", "set": {"enabled": True}, "unset": ["enabled"]},
            "A key cannot be set and unset in one request.",
        ),
        (
            {"scope": "local", "set": {"enabled": True, "mode": "danger-full-access"}},
            "`enabled` and `mode` contradict each other.",
        ),
        (
            {"scope": "local", "cwd": "relative", "set": {"enabled": True}},
            "The project directory must be an absolute path.",
        ),
    ],
)
async def test_a_request_the_resolver_could_not_read_is_refused_before_any_write(
    api, body, message
):
    response = await api.patch("/api/sandbox", json=body)

    assert response.status == 400
    assert message in (await response.json())["error"]
    assert not (api.project / ".koder").exists() and not (api.home / ".koder").exists()


@pytest.mark.asyncio
async def test_requests_that_are_not_objects_or_name_no_directory_are_refused(api, tmp_path):
    not_an_object = await api.patch("/api/sandbox", json=["scope"])
    not_json = await api.patch("/api/sandbox", data="{nope")
    missing = await api.get("/api/sandbox", params={"cwd": str(tmp_path / "gone")})

    assert [not_an_object.status, not_json.status, missing.status] == [400, 400, 400]
    assert "Not a directory" in (await missing.json())["error"]


@pytest.mark.asyncio
async def test_a_damaged_file_is_reported_and_never_overwritten(api):
    _write(_file(api, "local"), '{"sandbox": {"enabled": true')
    _write(_file(api, "project"), {"sandbox": ["enabled"], "keep": 1})

    payload = await _get(api)
    local = await _patch(api, "local", set={"enabled": True})
    project = await _patch(api, "project", set={"enabled": True})
    user = await _patch(api, "user", set={"backend": "docker"})

    sources = {source["scope"]: source for source in payload["sources"]}
    assert "Not valid JSON" in sources["local"]["error"] and sources["local"]["sandbox"] is None
    assert sources["project"]["error"] == "`sandbox` must be an object."
    # The runtime reads both as empty, so the project still resolves.
    assert payload["error"] is None and payload["state"]["enabled"] is False
    assert local[0] == 409 and project[0] == 409
    assert str(_file(api, "local")) in local[1]["error"] and "Not valid JSON" in local[1]["error"]
    assert "`sandbox` must be an object. Repair the file first." in project[1]["error"]
    assert _file(api, "local").read_text() == '{"sandbox": {"enabled": true'
    assert _stored(api, "project") == {"sandbox": ["enabled"], "keep": 1}
    assert user[0] == 200 and _stored(api, "user") == {"sandbox": {"backend": "docker"}}


@pytest.mark.asyncio
async def test_a_locked_managed_policy_closes_every_key(api):
    _write(_file(api, "managed"), {"sandbox": {"enabled": True, "backend": "unix-local"}})
    _write(_file(api, "local"), {"sandbox": {"enabled": False, "backend": "docker"}})
    before = _file(api, "local").read_text()

    payload = await _get(api)
    switch = await _patch(api, "user", set={"enabled": False})
    unpinned = await _patch(api, "local", set={"allowedDomains": ["example.com"]})
    excluded = await _patch(api, "local", set={"excludedCommands": ["*"]})
    removal = await _patch(api, "local", unset=["backend"])

    keys = _keys(payload)
    assert payload["policy_locked"] is True
    assert {item["lock"] for item in keys.values()} == {"policy"}
    assert (payload["state"]["enabled"], payload["state"]["backend"]) == (True, "unix-local")
    assert keys["enabled"]["origins"] == [{"scope": "managed", "path": str(_file(api, "managed"))}]
    assert payload["sources"][0]["sandbox"] == {"enabled": True, "backend": "unix-local"}
    assert [switch[0], unpinned[0], excluded[0], removal[0]] == [409] * 4
    assert switch[1]["error"] == (
        f"`enabled` is locked by the managed policy in {_file(api, 'managed')}."
    )
    assert "`allowedDomains` is locked by the managed policy" in unpinned[1]["error"]
    assert _file(api, "local").read_text() == before
    assert not _file(api, "user").exists()


@pytest.mark.asyncio
async def test_a_policy_that_only_pins_a_key_closes_that_key(api):
    # Neither key is on the runtime's list of keys that lock the policy.
    _write(
        _file(api, "managed"),
        {"sandbox": {"executionMode": "workspace", "excludedCommands": ["git push*"]}},
    )

    payload = await _get(api)
    pinned = await _patch(api, set={"executionMode": "shell"})
    gathered = await _patch(api, set={"excludedCommands": ["docker *"]})
    free = await _patch(api, set={"enabled": True})

    keys = _keys(payload)
    assert payload["policy_locked"] is False
    assert {name for name, item in keys.items() if item["lock"]} == {"executionMode"}
    assert pinned[0] == 409 and "`executionMode` is locked" in pinned[1]["error"]
    # The policy's commands cannot be taken out, but a file may add its own.
    assert gathered[0] == 200
    assert _keys(gathered[1])["excludedCommands"]["value"] == ["git push*", "docker *"]
    assert free[0] == 200 and free[1]["state"]["enabled"] is True


@pytest.mark.asyncio
async def test_a_change_the_runtime_rejects_is_put_back_and_refused(api):
    # Enhancement blocks need `version: 1` as soon as the sandbox is enabled.
    _write(_file(api, "project"), {"sandbox": {"network": {"allowedHosts": ["example.com"]}}})
    _write(_file(api, "user"), {"keep": True, "sandbox": {"backend": "docker"}})
    before = _file(api, "user").read_text()

    in_new_file = await _patch(api, "local", set={"enabled": True})
    in_old_file = await _patch(api, "user", set={"enabled": True})
    payload = await _get(api)

    for status, body in (in_new_file, in_old_file):
        assert status == 400
        assert body["error"] == (
            "Koder rejects this sandbox configuration: "
            "sandbox enhancement fields require sandbox.version: 1"
        )
    assert json.loads(_file(api, "user").read_text()) == json.loads(before)
    assert "sandbox" not in _stored(api, "local")
    assert payload["error"] is None and payload["state"]["enabled"] is False


@pytest.mark.asyncio
async def test_a_configuration_that_is_already_rejected_can_be_repaired(api):
    _write(
        _file(api, "project"),
        {"sandbox": {"enabled": True, "network": {"allowedHosts": ["example.com"]}}},
    )

    broken = await _get(api)
    unrelated = await _patch(api, "user", set={"autoAllowBashIfSandboxed": False})
    repaired = await _patch(api, "local", set={"enabled": False})

    assert broken["error"] == "sandbox enhancement fields require sandbox.version: 1"
    assert broken["state"] is None and broken["backends"] == []
    assert all(item["value"] is None for item in broken["keys"])
    assert broken["sources"][2]["sandbox"]["enabled"] is True
    # Edits are accepted while the error stands; the answer keeps saying what is wrong.
    assert unrelated[0] == 200 and unrelated[1]["error"] == broken["error"]
    assert repaired[0] == 200 and repaired[1]["error"] is None
    assert repaired[1]["state"]["enabled"] is False


@pytest.mark.asyncio
async def test_version_1_keeps_its_network_policy_out_of_the_simple_keys(api):
    _write(_file(api, "project"), {"sandbox": V1})

    payload = await _get(api)
    network = await _patch(api, set={"networkAccess": False})
    hosts = await _patch(api, set={"allowedDomains": ["other.example"]})
    shell = await _patch(api, set={"executionMode": "shell"})
    off = await _patch(api, set={"mode": "danger-full-access"})

    keys = _keys(payload)
    assert payload["state"]["version"] == 1 and payload["state"]["enabled"] is True
    assert {name for name, item in keys.items() if item["lock"] == "version"} == {
        "networkAccess",
        "allowedDomains",
        "deniedDomains",
    }
    assert (keys["networkAccess"]["value"], keys["allowedDomains"]["value"]) == (
        True,
        ["example.com"],
    )
    assert network[0] == 409 and hosts[0] == 409
    assert network[1]["error"] == (
        "`networkAccess` belongs to the version 1 network policy; "
        "edit `sandbox.network` in the settings file."
    )
    assert shell[0] == 400
    assert "sandbox.version: 1 requires executionMode: workspace" in shell[1]["error"]
    # Turning it off for this machine stores `enabled` too, which version 1 insists on.
    assert off[0] == 200 and off[1]["state"]["enabled"] is False
    assert _stored(api, "local") == {"sandbox": {"mode": "danger-full-access", "enabled": False}}
    assert _stored(api, "project") == {"sandbox": V1}


@pytest.mark.asyncio
async def test_secrets_in_a_sandbox_object_never_leave_the_gateway(api):
    sandbox = {
        "enabled": True,
        "clientOptions": {"image": "python:3.13-slim", "api_key": "sk-live-option"},
        "manifest": {
            "environment": {
                "value": {"REGISTRY": "literal-registry-pass", "REFERENCE": {"$env": "MY_VAR"}}
            }
        },
        "snapshotStore": {"bucket": "snapshots", "secret_access_key": "aws-secret-value"},
        "credentials": {
            "bindings": [{"id": "api", "source": {"secretRef": "vault://team/api"}, "env": "API"}]
        },
    }
    _write(_file(api, "local"), {"sandbox": sandbox})

    response = await api.get("/api/sandbox")
    text = await response.text()
    shown = (await response.json())["sources"][1]["sandbox"]
    status, patched = await _patch(api, set={"backend": "docker"})

    for secret in ("sk-live-option", "literal-registry-pass", "aws-secret-value"):
        assert secret not in text and secret not in json.dumps(patched)
    mask = {"$secret": True, "set": True}
    assert shown["clientOptions"] == {"image": "python:3.13-slim", "api_key": mask}
    assert shown["manifest"]["environment"]["value"] == {
        "REGISTRY": mask,
        "REFERENCE": {"$env": "MY_VAR"},
    }
    assert shown["snapshotStore"] == {"bucket": "snapshots", "secret_access_key": mask}
    # References and names are not secrets.
    assert shown["credentials"] == sandbox["credentials"]
    # An edit leaves what it masked exactly as stored.
    assert status == 200
    assert _stored(api, "local") == {"sandbox": {**sandbox, "backend": "docker"}}


@pytest.mark.asyncio
async def test_settings_of_the_folders_above_a_project_are_listed_as_inherited(api, tmp_path):
    above = tmp_path / ".koder" / "settings.json"
    _write(above, {"sandbox": {"enabled": True, "excludedCommands": ["make *"]}})
    _write(_file(api, "user"), {"sandbox": {"excludedCommands": ["touch *"]}})

    nested = await _get(api)
    (api.project / ".git").mkdir()
    repository = await _get(api)

    assert [source["scope"] for source in nested["sources"]] == [
        "managed",
        "local",
        "project",
        "inherited",
        "user",
    ]
    assert nested["sources"][3]["path"] == str(above)
    keys = _keys(nested)
    assert nested["state"]["enabled"] is True
    assert keys["enabled"]["origins"] == [{"scope": "inherited", "path": str(above)}]
    assert [origin["scope"] for origin in keys["excludedCommands"]["origins"]] == [
        "inherited",
        "user",
    ]
    # A repository root ends the search, as it does for the runtime.
    assert [source["scope"] for source in repository["sources"]] == [
        "managed",
        "local",
        "project",
        "user",
    ]
    assert repository["state"]["enabled"] is False


@pytest.mark.asyncio
async def test_project_and_local_edits_belong_to_the_project_the_request_names(api, tmp_path):
    other = tmp_path / "other project"
    other.mkdir()

    by_body = await api.patch(
        "/api/sandbox", json={"scope": "local", "cwd": str(other), "set": {"enabled": True}}
    )
    by_query = await api.patch(
        f"/api/sandbox?cwd={other}", json={"scope": "project", "set": {"backend": "docker"}}
    )
    there = await _get(api, cwd=str(other))
    here = await _get(api)

    assert by_body.status == 200 and by_query.status == 200
    assert (await by_body.json())["cwd"] == str(other.resolve())
    assert json.loads((other / ".koder" / "settings.local.json").read_text()) == {
        "sandbox": {"enabled": True, "mode": "workspace-write"}
    }
    assert json.loads((other / ".koder" / "settings.json").read_text()) == {
        "sandbox": {"backend": "docker"}
    }
    assert (there["state"]["enabled"], there["state"]["backend"]) == (True, "docker")
    assert here["state"]["enabled"] is False and not (api.project / ".koder").exists()


@pytest.mark.asyncio
async def test_a_file_too_large_to_be_settings_is_not_shown(api):
    _write(_file(api, "user"), {"sandbox": {"enabled": True}, "padding": "x" * 300_000})

    payload = await _get(api)

    user = payload["sources"][-1]
    assert "larger than 256 KiB" in user["error"] and user["sandbox"] is None
    # The runtime still reads it, and the answer says so.
    assert payload["state"]["enabled"] is True and _keys(payload)["enabled"]["origins"] == []
