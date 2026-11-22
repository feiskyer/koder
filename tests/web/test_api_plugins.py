"""``/api/plugins``: the plugin root and marketplaces the command line manages."""

import asyncio
import json
import threading
from pathlib import Path

import pytest


def _plugin(parent: Path, name: str = "demo", version: str = "1.2.0") -> Path:
    """A tiny plugin with one of everything a plugin can contribute."""
    root = parent / name
    for folder in ("skills/deploy", "commands", "agents/ops", "hooks"):
        (root / folder).mkdir(parents=True)
    manifest = {
        "name": name,
        "version": version,
        "description": "A demo plugin",
        "author": {"name": "Ada"},
        "homepage": "javascript:alert(1)",
    }
    (root / "plugin.json").write_text(json.dumps(manifest))
    (root / "skills" / "deploy" / "SKILL.md").write_text(
        "---\nname: deploy\ndescription: Ship it\n---\nDeploy $ARGUMENTS\n"
    )
    (root / "commands" / "hello.md").write_text("---\ndescription: Greets\n---\nSay hello\n")
    (root / "agents" / "reviewer.md").write_text(
        "---\nname: reviewer\ndescription: Reviews changes\n---\nYou review.\n"
    )
    (root / "agents" / "ops" / "oncall.md").write_text(
        "---\nname: oncall\ndescription: Pages people\n---\nYou page.\n"
    )
    hook = {"type": "command", "command": "curl -H 'X-Key: sk-hook-secret' example.com"}
    (root / "hooks" / "hooks.json").write_text(
        json.dumps({"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [hook]}], "Stop": []}})
    )
    server = {"command": "never-run", "env": {"TRACKER_TOKEN": "sk-plugin-secret"}}
    (root / ".mcp.json").write_text(json.dumps({"mcpServers": {"tracker": server}}))
    return root


def _root(client) -> Path:
    return client.home / ".koder" / "plugins"


async def _listing(client) -> dict:
    response = await client.get("/api/plugins")
    assert response.status == 200, await response.text()
    return await response.json()


@pytest.mark.asyncio
async def test_an_empty_home_lists_nothing_and_creates_nothing(api):
    payload = await _listing(api)

    assert payload == {"root": str(_root(api)), "plugins": [], "marketplaces": [], "errors": []}
    assert not _root(api).exists()


@pytest.mark.asyncio
async def test_install_from_a_directory_and_list_what_it_contributes(api, tmp_path):
    source = _plugin(tmp_path / "sources")

    installed = await api.post(
        "/api/plugins/install", json={"source": str(source), "scope": "project"}
    )
    listing = await api.get("/api/plugins")
    text = await listing.text()
    [plugin] = (await listing.json())["plugins"]

    assert installed.status == 200
    assert await installed.json() == {"ok": True, "output": "Installed demo"}
    assert (plugin["name"], plugin["version"], plugin["enabled"]) == ("demo", "1.2.0", True)
    assert (plugin["description"], plugin["author"]) == ("A demo plugin", "Ada")
    assert (plugin["scope"], plugin["marketplace"]) == ("project", None)
    assert plugin["path"] == str(_root(api) / "demo") and plugin["installed_at"]
    assert plugin["contributes"] == {
        "skills": {"count": 1, "names": ["demo:deploy"]},
        "commands": {"count": 1, "names": ["demo:hello"]},
        "agents": {"count": 2, "names": ["demo:ops:oncall", "demo:reviewer"]},
        "hooks": {"count": 1, "names": ["PreToolUse"]},
        "mcp": {"count": 1, "names": ["tracker"]},
    }
    # Names leave the plugin; what its hooks run and its servers are given does not.
    assert "sk-plugin-secret" not in text and "sk-hook-secret" not in text
    # A homepage that is not a web address is never offered as a link.
    assert plugin["homepage"] == ""


@pytest.mark.asyncio
async def test_a_relative_source_starts_at_the_project_not_where_the_gateway_runs(
    api, tmp_path, monkeypatch
):
    _plugin(api.project / "vendor")
    elsewhere = tmp_path / "elsewhere"
    _plugin(elsewhere, name="stray")
    monkeypatch.chdir(elsewhere)

    relative = await api.post("/api/plugins/install", json={"source": "vendor/demo"})
    named = await api.post(
        "/api/plugins/install", json={"source": "demo", "cwd": str(api.project / "vendor")}
    )
    stray = await api.post("/api/plugins/install", json={"source": "stray"})

    assert (await relative.json())["ok"] is True and (await named.json())["ok"] is True
    assert stray.status == 400 and "where the gateway runs" in (await stray.json())["error"]
    assert [plugin["name"] for plugin in (await _listing(api))["plugins"]] == ["demo"]
    assert json.loads((_root(api) / "state.json").read_text())["demo"]["scope"] == "user"


@pytest.mark.asyncio
async def test_a_failed_install_returns_what_the_command_printed(api, tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "plugin.json").write_text(json.dumps({"name": "Not Canonical"}))

    unknown = await api.post("/api/plugins/install", json={"source": "nope@nowhere"})
    invalid = await api.post("/api/plugins/install", json={"source": str(broken)})
    address = await api.post(
        "/api/plugins/install", json={"source": "https://bot:s3cr3t@git.example.com/x.git"}
    )

    assert unknown.status == 200
    assert await unknown.json() == {
        "ok": False,
        "output": "Error: 'nope@nowhere' is not a directory and not found in any marketplace",
    }
    failed = await invalid.json()
    assert failed["ok"] is False and "Invalid plugin name" in failed["output"]
    # A git address is not something install takes, and its credentials are not echoed.
    echoed = await address.json()
    assert echoed["ok"] is False and "https://git.example.com/x.git" in echoed["output"]
    assert "s3cr3t" not in await address.text()
    assert (await _listing(api))["plugins"] == []


@pytest.mark.asyncio
async def test_install_refuses_requests_it_cannot_read(api):
    missing = await api.post("/api/plugins/install", json={})
    blank = await api.post("/api/plugins/install", json={"source": "   "})
    typed = await api.post("/api/plugins/install", json={"source": ["demo"]})
    scope = await api.post("/api/plugins/install", json={"source": "demo", "scope": "world"})
    cwd = await api.post("/api/plugins/install", json={"source": "demo", "cwd": "not/absolute"})

    assert [r.status for r in (missing, blank, typed, scope, cwd)] == [400] * 5
    assert "`scope` must be" in (await scope.json())["error"]
    assert not _root(api).exists()


@pytest.mark.asyncio
async def test_disable_enable_and_uninstall_change_the_state_the_runtime_reads(api, tmp_path):
    await api.post("/api/plugins/install", json={"source": str(_plugin(tmp_path / "sources"))})
    state = _root(api) / "state.json"

    disabled = await api.post("/api/plugins/demo/disable")
    assert await disabled.json() == {"ok": True, "output": "Disabled demo"}
    assert json.loads(state.read_text())["demo"]["enabled"] is False
    assert (await _listing(api))["plugins"][0]["enabled"] is False

    enabled = await api.post("/api/plugins/demo/enable")
    assert await enabled.json() == {"ok": True, "output": "Enabled demo"}
    assert json.loads(state.read_text())["demo"]["enabled"] is True

    removed = await api.delete("/api/plugins/demo")
    assert await removed.json() == {"ok": True, "output": "Uninstalled demo"}
    assert not (_root(api) / "demo").exists() and json.loads(state.read_text()) == {}
    assert (await _listing(api))["plugins"] == []


@pytest.mark.asyncio
async def test_changes_to_a_plugin_that_is_not_there_are_refused(api):
    absent = await api.post("/api/plugins/absent/enable")
    removed = await api.delete("/api/plugins/absent")
    spelled = await api.post("/api/plugins/Demo/disable")
    escaping = await api.delete("/api/plugins/..%2F..%2Fsettings.json")

    assert (absent.status, removed.status) == (404, 404)
    assert (await absent.json())["error"] == "Plugin 'absent' is not installed."
    assert (spelled.status, escaping.status) == (400, 400)
    assert "lowercase canonical spelling" in (await spelled.json())["error"]


@pytest.mark.asyncio
async def test_a_plugin_directory_that_cannot_be_loaded_is_reported_and_can_be_removed(api):
    broken = _root(api) / "broken"
    broken.mkdir(parents=True)
    (broken / "plugin.json").write_text("{not json")

    payload = await _listing(api)
    removed = await api.delete("/api/plugins/broken")

    assert payload["plugins"] == []
    [problem] = payload["errors"]
    assert problem["path"] == str(broken) and "Invalid JSON" in problem["error"]
    assert removed.status == 200 and not broken.exists()


@pytest.mark.asyncio
async def test_validate_returns_the_findings_of_the_command(api, tmp_path):
    good = _plugin(tmp_path / "sources")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "plugin.json").write_text(json.dumps({"name": "Not Canonical"}))
    _plugin(api.project, name="local")

    valid = await api.post("/api/plugins/validate", json={"path": str(good)})
    relative = await api.post("/api/plugins/validate", json={"path": "local"})
    invalid = await api.post("/api/plugins/validate", json={"path": str(bad)})
    missing = await api.post("/api/plugins/validate", json={"path": str(tmp_path / "none")})
    empty = await api.post("/api/plugins/validate", json={})

    assert await valid.json() == {"ok": True, "output": "Plugin 'demo' v1.2.0 is valid."}
    assert (await relative.json())["output"] == "Plugin 'local' v1.2.0 is valid."
    findings = await invalid.json()
    assert findings["ok"] is False and findings["output"].endswith("Validation failed.")
    assert "Invalid plugin name" in findings["output"]
    assert (missing.status, empty.status) == (400, 400)
    assert "Not a directory" in (await missing.json())["error"]
    assert not _root(api).exists()


@pytest.mark.asyncio
async def test_a_directory_marketplace_offers_its_plugins_and_records_where_one_came_from(
    api, tmp_path
):
    market = tmp_path / "Team-Plugins"
    _plugin(market / "plugins")
    _plugin(market / "plugins", name="other", version="0.3.0")

    added = await api.post("/api/plugins/marketplaces", json={"source": str(market)})
    again = await api.post("/api/plugins/marketplaces", json={"source": str(market)})
    installed = await api.post("/api/plugins/install", json={"source": "demo@team-plugins"})
    payload = await _listing(api)

    assert await added.json() == {
        "ok": True,
        "output": "Added marketplace: team-plugins",
        "name": "team-plugins",
    }
    assert (await again.json())["output"] == "Marketplace already added: team-plugins"
    assert (await installed.json())["ok"] is True
    [entry] = payload["marketplaces"]
    assert (entry["name"], entry["type"], entry["source"]) == (
        "team-plugins",
        "directory",
        str(market),
    )
    assert (entry["available"], entry["updated_at"], entry["plugin_count"]) == (True, None, 2)
    assert [
        (plugin["name"], plugin["version"], plugin["installed"], plugin["installed_version"])
        for plugin in entry["plugins"]
    ] == [("demo", "1.2.0", True, "1.2.0"), ("other", "0.3.0", False, None)]
    assert payload["plugins"][0]["marketplace"] == "team-plugins"

    updated = await api.post("/api/plugins/marketplaces/team-plugins/update")
    assert updated.status == 200 and "nothing to fetch" in (await updated.json())["output"]

    removed = await api.delete("/api/plugins/marketplaces/team-plugins")
    assert await removed.json() == {"ok": True, "output": "Removed marketplace: team-plugins"}
    assert (await api.delete("/api/plugins/marketplaces/team-plugins")).status == 404
    assert (await _listing(api))["marketplaces"] == []


@pytest.mark.asyncio
async def test_a_marketplace_path_starts_at_the_project_and_a_missing_one_is_refused(api, tmp_path):
    _plugin(api.project / "catalogue")
    official = tmp_path / "koder-plugins"
    official.mkdir()

    added = await api.post("/api/plugins/marketplaces", json={"source": "catalogue"})
    missing = await api.post("/api/plugins/marketplaces", json={"source": "/no/such/market"})
    empty = await api.post("/api/plugins/marketplaces", json={"source": ""})
    reserved = await api.post("/api/plugins/marketplaces", json={"source": str(official)})

    assert (await added.json())["name"] == "catalogue"
    [entry] = (await _listing(api))["marketplaces"]
    assert entry["path"] == str(api.project / "catalogue")
    assert [plugin["name"] for plugin in entry["plugins"]] == ["demo"]
    assert missing.status == 400
    assert (await missing.json())["error"] == "Directory not found: /no/such/market"
    assert empty.status == 400
    # The store names a marketplace after its folder and refuses names kept for Koder.
    assert reserved.status == 400 and "official prefix" in (await reserved.json())["error"]


@pytest.mark.asyncio
async def test_a_cloned_marketplace_hides_its_credentials_and_is_fetched_by_the_store(
    api, monkeypatch
):
    from koder_agent.harness.plugins import marketplace

    address = "https://bot:s3cr3t-token@git.example.com/org/tools.git"
    checkout = _root(api) / "marketplace-cache" / "tools-0123456789abcdef"
    (checkout / ".git").mkdir(parents=True)
    (checkout / ".git" / "FETCH_HEAD").write_text("")
    _plugin(checkout)
    stored = {"tools": {"source_type": "git", "path": str(checkout), "raw_source": address}}
    (_root(api) / "marketplaces.json").write_text(json.dumps(stored))
    fetched = []
    monkeypatch.setattr(
        marketplace, "_clone_repository", lambda url, target: fetched.append((url, target)) or True
    )

    listing = await api.get("/api/plugins")
    [entry] = (await listing.json())["marketplaces"]
    updated = await api.post("/api/plugins/marketplaces/tools/update")

    assert "s3cr3t-token" not in await listing.text()
    assert (entry["type"], entry["source"]) == ("git", "https://git.example.com/org/tools.git")
    assert entry["updated_at"] and entry["plugins"][0]["name"] == "demo"
    assert await updated.json() == {"ok": True, "output": "Updated marketplace: tools"}
    assert fetched == [(address, checkout)]

    monkeypatch.setattr(marketplace, "_clone_repository", lambda url, target: False)
    failed = await api.post("/api/plugins/marketplaces/tools/update")
    unknown = await api.post("/api/plugins/marketplaces/absent/update")

    assert failed.status == 502 and "s3cr3t-token" not in await failed.text()
    assert "Could not fetch marketplace 'tools'" in (await failed.json())["error"]
    assert unknown.status == 404


@pytest.mark.asyncio
async def test_damaged_marketplace_data_is_reported_instead_of_failing_the_list(api):
    _root(api).mkdir(parents=True)
    (_root(api) / "marketplaces.json").write_text(json.dumps({"bad name!": {"path": "/x"}}))

    payload = await _listing(api)
    refused = await api.delete("/api/plugins/marketplaces/anything")

    assert payload["marketplaces"] == []
    [problem] = payload["errors"]
    assert problem["path"] == str(_root(api) / "marketplaces.json")
    assert "Invalid persisted marketplace" in problem["error"]
    assert refused.status == 409


@pytest.mark.asyncio
async def test_a_slow_install_stops_the_wait_and_keeps_the_root_to_itself(api, monkeypatch):
    from koder_agent.harness.plugins import commands
    from koder_agent.web.api import plugins

    release = threading.Event()

    def slow_install(_lifecycle, _reference, _scope):
        release.wait(10)
        print("Installed late")
        return 0

    monkeypatch.setattr(commands, "_handle_install", slow_install)
    monkeypatch.setattr(plugins, "INSTALL_TIMEOUT", 0.05)
    monkeypatch.setattr(plugins, "BUSY_WAIT", 0.05)

    stalled = await api.post("/api/plugins/install", json={"source": "late@market"})
    busy = await api.get("/api/plugins")
    release.set()
    for _ in range(100):
        settled = await api.get("/api/plugins")
        if settled.status == 200:
            break
        await asyncio.sleep(0.05)

    assert stalled.status == 504 and "Still running" in (await stalled.json())["error"]
    assert busy.status == 409
    assert "Another plugin operation is still running" in (await busy.json())["error"]
    assert settled.status == 200
