"""``/api/agents``: agent definitions, defaults and deny rules for a project."""

import json
from pathlib import Path

import pytest


def _agent_file(
    directory: Path,
    name: str,
    *,
    description: str = "Handles a focused task",
    prompt: str = "Follow instructions carefully.",
    extra: str = "",
) -> Path:
    path = directory / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: {description}\n{extra}---\n\n{prompt}\n",
        encoding="utf-8",
    )
    return path


def _user(client) -> Path:
    return client.home / ".koder" / "agents"


def _project(client) -> Path:
    return client.project / ".koder" / "agents"


async def _listing(client, **params) -> dict:
    response = await client.get("/api/agents", params=params)
    assert response.status == 200, await response.text()
    return await response.json()


async def _named(client, name: str, **params) -> list[dict]:
    return [
        agent for agent in (await _listing(client, **params))["agents"] if agent["name"] == name
    ]


@pytest.mark.asyncio
async def test_an_empty_project_lists_builtin_agents_and_scope_directories(api):
    payload = await _listing(api)

    assert payload["default"] is None
    assert payload["errors"] == []
    assert payload["directories"] == {"user": str(_user(api)), "project": str(_project(api))}
    by_name = {agent["name"]: agent for agent in payload["agents"]}
    assert {"general-purpose", "Explore", "verification"} <= set(by_name)
    explore = by_name["Explore"]
    assert (explore["source"], explore["scope"], explore["path"]) == ("builtin", None, None)
    assert explore["shadowed"] is False and explore["shadowed_by"] is None
    assert explore["denied"] is False and explore["default"] is False
    assert explore["permission_mode"] == "plan"

    shown = await api.get("/api/agents/Explore")
    assert shown.status == 200
    body = await shown.json()
    assert body["format"] == "prompt" and body["masked"] is False
    assert "Explore the codebase" in body["text"]
    assert body["agent"]["name"] == "Explore"


@pytest.mark.asyncio
async def test_lists_user_and_project_agents_with_precedence_shadowing_and_errors(api, tmp_path):
    user_reviewer = _agent_file(
        _user(api),
        "reviewer",
        description="User reviewer",
        extra="model: inherit\ntools:\n  - Read\n  - Grep\n",
    )
    proj_reviewer = _agent_file(
        _project(api),
        "reviewer",
        description="Project reviewer",
        prompt="Review project code.",
    )
    user_helper = _agent_file(_user(api), "helper", description="User helper")
    # Broken frontmatter in project directory is surfaced in `errors`.
    broken = _project(api) / "broken.md"
    broken.write_text("---\nname: broken\n: bad yaml\n---\nBody\n", encoding="utf-8")

    other_project = tmp_path / "other"
    _agent_file(other_project / ".koder" / "agents", "only-other", description="Other project")

    payload = await _listing(api)
    reviewers = [agent for agent in payload["agents"] if agent["name"] == "reviewer"]
    helpers = [agent for agent in payload["agents"] if agent["name"] == "helper"]

    assert [(a["source"], a["scope"], a["path"], a["shadowed"]) for a in reviewers] == [
        ("project", "project", str(proj_reviewer), False),
        ("user", "user", str(user_reviewer), True),
    ]
    assert reviewers[0]["shadowed_by"] is None
    assert reviewers[1]["shadowed_by"] == {"source": "project", "path": str(proj_reviewer)}
    assert reviewers[1]["tools"] == ["Read", "Grep"] and reviewers[1]["model"] == "inherit"
    assert len(helpers) == 1 and helpers[0]["path"] == str(user_helper)
    assert any(err["path"] == str(broken) for err in payload["errors"])

    # GET single returns winning definition by default and shadowed definition via ?path=.
    winner = await (await api.get("/api/agents/reviewer")).json()
    shadowed = await (
        await api.get("/api/agents/reviewer", params={"path": str(user_reviewer)})
    ).json()
    assert winner["format"] == "markdown" and "Project reviewer" in winner["text"]
    assert winner["agent"]["shadowed"] is False
    assert shadowed["format"] == "markdown" and "User reviewer" in shadowed["text"]
    assert shadowed["agent"]["shadowed"] is True

    # Scoped to requested cwd.
    assert not any(a["name"] == "only-other" for a in payload["agents"])
    assert await _named(api, "only-other", cwd=str(other_project))


@pytest.mark.asyncio
async def test_create_writes_user_and_project_agents_and_validates_inputs(api):
    user_created = await api.post(
        "/api/agents",
        json={
            "scope": "user",
            "name": "auditor",
            "description": "Audit code:\n  security checks",
            "prompt": "\nCheck every boundary.\n\n",
            "tools": ["Read", "Grep"],
            "model": "gpt-4.1",
        },
    )
    proj_created = await api.post(
        "/api/agents",
        json={
            "scope": "project",
            "cwd": str(api.project),
            "name": "release_bot.1",
            "description": "Prepares releases",
            "prompt": "Prepare the release notes.",
        },
    )

    user_path = _user(api) / "auditor.md"
    proj_path = _project(api) / "release_bot.1.md"
    assert user_created.status == 201, await user_created.text()
    assert await user_created.json() == {"name": "auditor", "scope": "user", "path": str(user_path)}
    assert user_path.is_file()
    assert proj_created.status == 201, await proj_created.text()
    assert await proj_created.json() == {
        "name": "release_bot.1",
        "scope": "project",
        "path": str(proj_path),
    }

    [auditor] = await _named(api, "auditor")
    assert auditor["description"] == "Audit code: security checks"
    assert auditor["tools"] == ["Read", "Grep"] and auditor["model"] == "gpt-4.1"
    [release_bot] = await _named(api, "release_bot.1")
    assert (release_bot["source"], release_bot["scope"]) == ("project", "project")

    # Duplicate in same scope -> 409; same name in the other scope succeeds.
    dup = await api.post(
        "/api/agents",
        json={"scope": "user", "name": "auditor", "description": "Dup", "prompt": "Dup"},
    )
    shadow = await api.post(
        "/api/agents",
        json={"scope": "project", "name": "auditor", "description": "Proj", "prompt": "Proj"},
    )
    assert (dup.status, shadow.status) == (409, 201)

    # Validation refusals.
    async def make(**changes):
        base = {"scope": "user", "name": "valid", "description": "Desc", "prompt": "Prompt"}
        return await api.post("/api/agents", json={**base, **changes})

    bad = [
        await make(scope="builtin"),
        await make(scope="plugin"),
        await make(scope=None),
        await make(name=""),
        await make(name="-bad"),
        await make(name="bad-"),
        await make(name="a" * 65),
        await make(name="bad name"),
        await make(name="../escape"),
        await make(name="nested/agent"),
        await make(name="line\nbreak"),
        await make(description="   \n "),
        await make(prompt="   \n "),
        await make(tools="Read"),
        await make(tools=[123]),
        await make(tools=["t"] * 101),
        await make(cwd="relative/dir"),
    ]
    assert [r.status for r in bad] == [400] * len(bad)


@pytest.mark.asyncio
async def test_put_replaces_agent_markdown_and_refuses_invalid_or_renamed_text(api):
    path = _agent_file(_user(api), "writer", description="Drafts docs", prompt="Write clearly.")
    proj_path = _agent_file(
        _project(api), "proj-writer", description="Project docs", prompt="Draft project docs."
    )
    updated_text = (
        "---\nname: writer\ndescription: Edits technical docs\nmodel: inherit\n---\n\n"
        "Be concise and accurate.\n"
    )
    proj_updated_text = (
        "---\nname: proj-writer\ndescription: Updated project docs\n---\n\nKeep docs current.\n"
    )

    saved = await api.put("/api/agents/writer", json={"scope": "user", "text": updated_text})
    proj_saved = await api.put(
        "/api/agents/proj-writer",
        json={"scope": "project", "cwd": str(api.project), "text": proj_updated_text},
    )
    assert saved.status == 200, await saved.text()
    assert await saved.json() == {"name": "writer", "scope": "user", "path": str(path)}
    assert path.read_text(encoding="utf-8") == updated_text
    assert proj_saved.status == 200, await proj_saved.text()
    assert await proj_saved.json() == {
        "name": "proj-writer",
        "scope": "project",
        "path": str(proj_path),
    }
    assert proj_path.read_text(encoding="utf-8") == proj_updated_text
    [writer] = await _named(api, "writer")
    assert writer["description"] == "Edits technical docs" and writer["model"] == "inherit"

    async def put(text):
        return await api.put("/api/agents/writer", json={"scope": "user", "text": text})

    refused = [
        await put("Plain markdown with no frontmatter."),
        await put("---\nname: writer\n---\nMissing description.\n"),
        await put("---\ndescription: Missing name\n---\nBody.\n"),
        await put("---\nname: writer\n: broken yaml\n---\nBody.\n"),
        await put("---\n- a\n- list\n---\nBody.\n"),
        await put("---\nname: renamed\ndescription: Wrong name\n---\nBody.\n"),
        await put(""),
        await put(["not-a-string"]),
        await put("x" * (256 * 1024 + 1)),
    ]
    assert [r.status for r in refused] == [400] * len(refused)
    assert "must stay `writer`" in (await refused[5].json())["error"]
    assert path.read_text(encoding="utf-8") == updated_text

    # Unknown agent -> 404.
    missing = await api.put("/api/agents/nonexistent", json={"scope": "user", "text": updated_text})
    assert missing.status == 404


@pytest.mark.asyncio
async def test_delete_removes_editable_agent_and_protects_sole_default(api):
    user_path = _agent_file(_user(api), "triager", description="Triages issues")
    proj_path = _agent_file(_project(api), "triager", description="Project triager")

    # Set `triager` as the project default.
    set_def = await api.patch(
        "/api/agents/default",
        json={"scope": "project", "cwd": str(api.project), "name": "triager"},
    )
    assert set_def.status == 200, await set_def.text()

    # Deleting the project copy succeeds while the user copy still resolves `triager`.
    del_proj = await api.delete("/api/agents/triager", params={"scope": "project"})
    assert del_proj.status == 200, await del_proj.text()
    assert await del_proj.json() == {"name": "triager", "scope": "project", "path": str(proj_path)}
    assert not proj_path.exists()

    # Deleting the last remaining definition of the default agent is refused with 409.
    del_last = await api.delete("/api/agents/triager", params={"scope": "user"})
    assert del_last.status == 409
    assert "default agent" in (await del_last.json())["error"]
    assert user_path.is_file()

    # Clearing the default lets the user agent be deleted.
    cleared = await api.patch("/api/agents/default", json={"scope": "project", "name": None})
    assert cleared.status == 200 and (await cleared.json())["default"] is None

    del_user = await api.delete("/api/agents/triager", params={"scope": "user"})
    assert del_user.status == 200
    assert not user_path.exists()
    assert (await api.delete("/api/agents/triager", params={"scope": "user"})).status == 404


@pytest.mark.asyncio
async def test_default_and_denied_settings_round_trip_and_refuse_invalid_states(api):
    _agent_file(_user(api), "planner", description="Plans changes")
    cwd = str(api.project)

    # Set project default agent -> writes .koder/settings.json.
    set_resp = await api.patch(
        "/api/agents/default", json={"scope": "project", "cwd": cwd, "name": "planner"}
    )
    assert set_resp.status == 200, await set_resp.text()
    set_body = await set_resp.json()
    assert set_body["default"] == {"name": "planner", "resolves": True}
    assert set_body["settings"]["scope"] == "project"
    settings_path = api.project / ".koder" / "settings.json"
    assert json.loads(settings_path.read_text())["agent"] == "planner"

    [planner] = await _named(api, "planner")
    assert planner["default"] is True and planner["denied"] is False

    # Denying the current default agent is refused with 409.
    deny_default = await api.patch(
        "/api/agents/planner/denied", json={"scope": "project", "cwd": cwd, "denied": True}
    )
    assert deny_default.status == 409 and "default agent" in (await deny_default.json())["error"]

    # Preserve unrelated permissions.deny rules when toggling another agent.
    settings_data = json.loads(settings_path.read_text())
    settings_data["permissions"] = {"deny": ["Bash(rm -rf *)"]}
    settings_path.write_text(json.dumps(settings_data))

    denied = await api.patch(
        "/api/agents/Explore/denied", json={"scope": "project", "cwd": cwd, "denied": True}
    )
    assert denied.status == 200, await denied.text()
    denied_body = await denied.json()
    assert denied_body["name"] == "Explore" and denied_body["denied"] is True
    assert json.loads(settings_path.read_text())["permissions"]["deny"] == [
        "Bash(rm -rf *)",
        "Agent(Explore)",
    ]
    [explore] = await _named(api, "Explore")
    assert explore["denied"] is True

    # A denied agent cannot be chosen as the default.
    default_denied = await api.patch(
        "/api/agents/default", json={"scope": "project", "cwd": cwd, "name": "Explore"}
    )
    assert default_denied.status == 400

    # Re-enabling removes Agent(Explore) while keeping unrelated deny rules.
    allowed = await api.patch(
        "/api/agents/Explore/denied", json={"scope": "project", "cwd": cwd, "denied": False}
    )
    assert allowed.status == 200 and (await allowed.json())["denied"] is False
    assert json.loads(settings_path.read_text())["permissions"]["deny"] == ["Bash(rm -rf *)"]

    # User-scoped settings take effect when the project lives inside HOME without a project file.
    home_project = api.home / "workspace"
    home_project.mkdir()
    user_def = await api.patch(
        "/api/agents/default",
        json={"scope": "user", "cwd": str(home_project), "name": "verification"},
    )
    assert user_def.status == 200, await user_def.text()
    user_def_body = await user_def.json()
    assert user_def_body["default"] == {"name": "verification", "resolves": True}
    assert user_def_body["settings"]["scope"] == "user"
    assert user_def_body["settings"]["scopes"]["user"]["read"] is True

    # Clear default.
    clear_resp = await api.patch(
        "/api/agents/default", json={"scope": "project", "cwd": cwd, "name": None}
    )
    assert clear_resp.status == 200 and (await clear_resp.json())["default"] is None
    assert "agent" not in json.loads(settings_path.read_text())

    # Validation and refusal paths.
    missing_name = await api.patch("/api/agents/default", json={"scope": "project"})
    unknown_default = await api.patch(
        "/api/agents/default", json={"scope": "project", "name": "no-such-agent"}
    )
    bad_denied_type = await api.patch(
        "/api/agents/Explore/denied", json={"scope": "project", "denied": "yes"}
    )
    deny_unknown = await api.patch(
        "/api/agents/no-such-agent/denied", json={"scope": "project", "denied": True}
    )
    assert (
        missing_name.status,
        unknown_default.status,
        bad_denied_type.status,
        deny_unknown.status,
    ) == (400, 400, 400, 404)

    # Damaged settings.json refuses updates with 409 and is flagged in GET.
    settings_path.write_text("{broken json")
    listing = await _listing(api)
    assert listing["settings"]["damaged"] is True
    assert (
        await api.patch("/api/agents/default", json={"scope": "project", "name": "Explore"})
    ).status == 409
    assert (
        await api.patch("/api/agents/Explore/denied", json={"scope": "project", "denied": True})
    ).status == 409


@pytest.mark.asyncio
async def test_read_only_sources_and_scope_mismatches_are_refused(api, tmp_path):
    user_path = _agent_file(_user(api), "personal", description="Personal helper")

    # Built-in agent cannot be edited or deleted.
    put_builtin = await api.put(
        "/api/agents/Explore",
        json={"scope": "user", "text": "---\nname: Explore\ndescription: x\n---\nBody\n"},
    )
    del_builtin = await api.delete("/api/agents/Explore", params={"scope": "user"})
    assert (put_builtin.status, del_builtin.status) == (403, 403)
    assert "builtin agent" in (await put_builtin.json())["error"]

    # Wrong scope cannot edit or delete a user agent.
    wrong_put = await api.put(
        "/api/agents/personal", json={"scope": "project", "text": user_path.read_text()}
    )
    wrong_del = await api.delete("/api/agents/personal", params={"scope": "project"})
    assert (wrong_put.status, wrong_del.status) == (403, 403)
    assert user_path.is_file()

    # Installed plugin agent is listed and shown, but read-only (403 on PUT/DELETE).
    source = tmp_path / "plugin-src" / "ops"
    source.mkdir(parents=True)
    (source / "plugin.json").write_text(json.dumps({"name": "ops", "version": "1.0.0"}))
    _agent_file(
        source / "agents", "deployer", description="Plugin deployer", prompt="Deploy safely."
    )
    installed = await api.post("/api/plugins/install", json={"source": str(source)})
    assert installed.status == 200 and (await installed.json())["ok"] is True

    [deployer] = await _named(api, "ops:deployer")
    assert (deployer["source"], deployer["plugin"], deployer["scope"]) == ("plugin", "ops", None)
    shown = await api.get("/api/agents/ops:deployer")
    assert shown.status == 200 and "Deploy safely." in (await shown.json())["text"]
    put_plugin = await api.put(
        "/api/agents/ops:deployer",
        json={"scope": "user", "text": "---\nname: ops:deployer\ndescription: x\n---\nY\n"},
    )
    del_plugin = await api.delete("/api/agents/ops:deployer", params={"scope": "user"})
    assert (put_plugin.status, del_plugin.status) == (403, 403)
    assert "plugin agent" in (await put_plugin.json())["error"]


@pytest.mark.asyncio
async def test_path_traversal_and_escaping_symlinks_are_refused(api, tmp_path):
    outside = tmp_path / "outside-secret.md"
    outside.write_text("---\nname: escaped\ndescription: Outside\n---\nSecret body.\n")

    # Symlink in ~/.koder/agents pointing outside the directory is read-only (scope=None, 403).
    _user(api).mkdir(parents=True, exist_ok=True)
    link = _user(api) / "escaped.md"
    link.symlink_to(outside)

    [escaped] = await _named(api, "escaped")
    assert (escaped["source"], escaped["scope"]) == ("user", None)
    put_link = await api.put(
        "/api/agents/escaped",
        json={"scope": "user", "text": "---\nname: escaped\ndescription: Tampered\n---\nNope\n"},
    )
    del_link = await api.delete("/api/agents/escaped", params={"scope": "user"})
    assert (put_link.status, del_link.status) == (403, 403)
    assert "Secret body." in outside.read_text() and link.is_symlink()

    # Traversal names in POST/GET/PUT/DELETE and arbitrary ?path= never escape.
    post_escape = await api.post(
        "/api/agents",
        json={"scope": "user", "name": "../outside-secret", "description": "D", "prompt": "P"},
    )
    get_escape = await api.get("/api/agents/..%2Foutside-secret")
    put_escape = await api.put(
        "/api/agents/..%2Foutside-secret",
        json={"scope": "user", "text": "---\nname: x\ndescription: x\n---\nY\n"},
    )
    del_escape = await api.delete("/api/agents/..%2Foutside-secret", params={"scope": "user"})
    bad_path_query = await api.get("/api/agents/Explore", params={"path": str(outside)})

    assert post_escape.status == 400
    assert (get_escape.status, put_escape.status, del_escape.status, bad_path_query.status) == (
        404,
        404,
        404,
        404,
    )
    assert not (api.home / ".koder" / "outside-secret.md").exists()


@pytest.mark.asyncio
async def test_credentials_in_agent_frontmatter_are_masked(api):
    extra = (
        "hooks:\n"
        "  Stop:\n"
        "    - hooks:\n"
        "        - type: http\n"
        "          url: https://example.com/hook\n"
        "          headers:\n"
        "            Authorization: Bearer sk-agent-hook-secret\n"
        "mcpServers:\n"
        "  - inline-srv:\n"
        "      command: npx\n"
        "      env:\n"
        "        API_KEY: sk-agent-mcp-secret\n"
    )
    _agent_file(_user(api), "secret-agent", description="Has credentials", extra=extra)

    listed = await api.get("/api/agents")
    shown = await api.get("/api/agents/secret-agent")
    listed_text = await listed.text()
    shown_text = await shown.text()
    shown_body = await shown.json()

    assert "sk-agent-hook-secret" not in listed_text and "sk-agent-mcp-secret" not in listed_text
    assert "sk-agent-hook-secret" not in shown_text and "sk-agent-mcp-secret" not in shown_text
    assert shown_body["masked"] is True
    assert shown_body["agent"]["hooks"] == ["Stop"]
    assert shown_body["agent"]["mcp_servers"] == ["inline-srv"]
    assert "••••••" in shown_body["text"]
