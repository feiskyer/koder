"""``/api/skills``: what the runtime discovers, and the files of the two editable scopes."""

import json
from pathlib import Path

import pytest


def _skill(
    directory: Path,
    name: str,
    *,
    description: str = "Does one thing",
    extra: str = "",
    folder: bool = False,
) -> Path:
    path = directory / name / "SKILL.md" if folder else directory / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n{extra}---\n\nDo it.\n")
    return path


def _user(client) -> Path:
    return client.home / ".koder" / "skills"


def _project(client) -> Path:
    return client.project / ".koder" / "skills"


async def _listing(client, **params) -> dict:
    response = await client.get("/api/skills", params=params)
    assert response.status == 200, await response.text()
    return await response.json()


async def _named(client, name: str, **params) -> list[dict]:
    return [
        skill for skill in (await _listing(client, **params))["skills"] if skill["name"] == name
    ]


@pytest.mark.asyncio
async def test_an_empty_home_lists_the_bundled_skills_as_read_only(api):
    payload = await _listing(api)

    assert payload["enabled"] is True
    assert payload["directories"] == {"user": str(_user(api)), "project": str(_project(api))}
    skills = {skill["name"]: skill for skill in payload["skills"]}
    assert {"debug", "init", "verify"} <= set(skills)
    debug = skills["debug"]
    assert (debug["source"], debug["scope"], debug["shadowed"]) == ("bundled", None, False)
    assert debug["path"].endswith("bundled_skills/debug.md") and Path(debug["path"]).is_file()
    assert debug["disable_model_invocation"] is True and debug["user_invocable"] is True
    assert debug["description"].startswith("Diagnose failures")


@pytest.mark.asyncio
async def test_files_in_the_home_and_in_the_project_are_listed_with_their_flags(api, tmp_path):
    notes = _skill(
        _user(api),
        "notes",
        extra="user-invocable: false\nallowed-tools: [read_file, grep_search]\nmodel: inherit\n",
    )
    hooks = (
        "hooks:\n  Stop:\n    - hooks:\n        - type: command\n          command: echo sk-hook\n"
    )
    release = _skill(
        _project(api),
        "release",
        folder=True,
        extra="disable-model-invocation: true\ncontext: fork\nagent: reviewer\n"
        f"argument-hint: [version]\npaths: [src/**]\n{hooks}",
    )
    elsewhere = tmp_path / "another-project"
    _skill(elsewhere / ".koder" / "skills", "only-there")

    response = await api.get("/api/skills")
    skills = {skill["name"]: skill for skill in (await response.json())["skills"]}

    assert (skills["notes"]["source"], skills["notes"]["scope"]) == ("user", "user")
    assert skills["notes"]["path"] == str(notes) and skills["notes"]["user_invocable"] is False
    assert skills["notes"]["allowed_tools"] == ["read_file", "grep_search"]
    assert skills["notes"]["model"] == "inherit" and skills["notes"]["plugin"] is None
    listed = skills["release"]
    assert (listed["source"], listed["scope"], listed["path"]) == (
        "project",
        "project",
        str(release),
    )
    assert listed["disable_model_invocation"] is True
    assert (listed["context"], listed["agent"], listed["argument_hint"]) == (
        "fork",
        "reviewer",
        "[version]",
    )
    assert listed["paths"] == ["src/**"]
    # A skill's hooks are named by event; what they run is not part of the list.
    assert listed["hooks"] == ["Stop"] and "sk-hook" not in await response.text()
    # The project is the one the request names.
    assert "only-there" not in skills
    assert await _named(api, "only-there", cwd=str(elsewhere))


@pytest.mark.asyncio
async def test_create_writes_one_markdown_file_the_loader_reads(api):
    created = await api.post(
        "/api/skills",
        json={
            "scope": "user",
            "name": "changelog",
            "description": "Write the changelog:\n  one entry per change",
            "body": "\nRead the commits.\n\nThen write.\n\n",
        },
    )
    shipped = await api.post(
        "/api/skills",
        json={
            "scope": "project",
            "cwd": str(api.project),
            "name": "ship.it-2",
            "description": "Ship",
            "body": "Ship it.",
        },
    )

    path = _user(api) / "changelog.md"
    assert created.status == 201
    assert await created.json() == {"name": "changelog", "scope": "user", "path": str(path)}
    assert path.read_text() == (
        "---\nname: changelog\ndescription: 'Write the changelog: one entry per change'\n---\n\n"
        "Read the commits.\n\nThen write.\n"
    )
    assert shipped.status == 201 and (_project(api) / "ship.it-2.md").is_file()
    [changelog] = await _named(api, "changelog")
    assert changelog["description"] == "Write the changelog: one entry per change"
    assert (changelog["source"], changelog["scope"]) == ("user", "user")
    [ship] = await _named(api, "ship.it-2")
    assert (ship["source"], ship["scope"]) == ("project", "project")


@pytest.mark.asyncio
async def test_create_refuses_names_and_fields_the_loader_would_not_take(api):
    async def create(**changes):
        body = {"scope": "user", "name": "fine", "description": "Fine", "body": "Body"}
        return await api.post("/api/skills", json={**body, **changes})

    refused = [
        await create(name="Upper"),
        await create(name="plugin:skill"),
        await create(name="../escape"),
        await create(name="a/b"),
        await create(name="trailing\n"),
        await create(name="-dash"),
        await create(name="n" * 65),
        await create(name=""),
        await create(name=7),
        await create(description="   \n "),
        await create(description="d" * 1025),
        await create(body="  \n"),
        await create(body=None),
        await create(scope="bundled"),
        await create(scope="plugin"),
        await create(scope=None),
        await create(cwd="relative/project"),
    ]

    assert [response.status for response in refused] == [400] * len(refused)
    assert "lowercase letters" in (await refused[0].json())["error"]
    assert not _user(api).exists()

    assert (await create()).status == 201
    duplicate = await create()
    assert duplicate.status == 409 and "already exists" in (await duplicate.json())["error"]
    _skill(_user(api), "folder", folder=True)
    assert (await create(name="folder")).status == 409


@pytest.mark.asyncio
async def test_a_definition_hidden_by_another_of_its_name_is_listed_as_shadowed(api):
    mine = _skill(_user(api), "debug", description="My own debugging")
    theirs = _skill(_project(api), "release", description="The project's release")
    hidden = _skill(_user(api), "release", description="My release")

    debug = await _named(api, "debug")
    release = await _named(api, "release")

    assert [(skill["source"], skill["shadowed"]) for skill in debug] == [
        ("user", False),
        ("bundled", True),
    ]
    assert debug[0]["shadowed_by"] is None
    assert debug[1]["shadowed_by"] == {"source": "user", "path": str(mine)}
    assert [(skill["source"], skill["path"], skill["shadowed"]) for skill in release] == [
        ("project", str(theirs), False),
        ("user", str(hidden), True),
    ]
    assert release[1]["shadowed_by"] == {"source": "project", "path": str(theirs)}

    used = await (await api.get("/api/skills/debug")).json()
    bundled = await (await api.get("/api/skills/debug", params={"path": debug[1]["path"]})).json()
    assert "My own debugging" in used["text"] and used["skill"]["shadowed"] is False
    assert "Debug the current Koder session" in bundled["text"]
    assert bundled["skill"]["source"] == "bundled" and bundled["skill"]["shadowed"] is True


@pytest.mark.asyncio
async def test_the_source_is_the_file_as_written(api):
    path = _skill(_user(api), "notes", extra="# keep this comment\n")
    odd = _user(api) / "odd.md"
    odd.write_text('---\nname: "odd name/v2"\ndescription: Named freely\n---\nBody\n')

    shown = await api.get("/api/skills/notes")
    encoded = await api.get("/api/skills/odd%20name%2Fv2")
    unknown = await api.get("/api/skills/absent")
    misplaced = await api.get("/api/skills/notes", params={"path": str(odd)})

    assert await shown.json() == {
        "skill": (await _named(api, "notes"))[0],
        "text": path.read_text(),
        "masked": False,
    }
    assert (await encoded.json())["skill"]["path"] == str(odd)
    assert (unknown.status, misplaced.status) == (404, 404)
    assert (await unknown.json())["error"] == "No skill named `absent`."


@pytest.mark.asyncio
async def test_replace_writes_what_the_loader_accepts_and_refuses_the_rest(api):
    path = _skill(_user(api), "notes")
    folder = _skill(_project(api), "release", folder=True)
    better = "---\nname: notes\ndescription: Better\nmodel: inherit\n---\n\nNew body.\n"

    saved = await api.put("/api/skills/notes", json={"scope": "user", "text": better})
    in_folder = await api.put(
        "/api/skills/release",
        json={"scope": "project", "text": "---\ndescription: No name needed\n---\nBody\n"},
    )

    assert saved.status == 200
    assert await saved.json() == {"name": "notes", "scope": "user", "path": str(path)}
    assert path.read_text() == better
    assert (await _named(api, "notes"))[0]["description"] == "Better"
    # A folder's SKILL.md takes its name from the folder, as the loader has it.
    assert in_folder.status == 200 and "No name needed" in folder.read_text()

    async def replace(text):
        return await api.put("/api/skills/notes", json={"scope": "user", "text": text})

    refused = [
        await replace("---\nname: notes\n: no key\n---\nBody\n"),
        await replace("---\n- a\n- list\n---\nBody\n"),
        await replace("---\nname: renamed\ndescription: Other\n---\nBody\n"),
        await replace(""),
        await replace(["not", "text"]),
        await replace("x" * (256 * 1024 + 1)),
    ]

    assert [response.status for response in refused] == [400] * len(refused)
    assert "YAML mapping" in (await refused[0].json())["error"]
    assert "must stay `notes`" in (await refused[2].json())["error"]
    assert path.read_text() == better


@pytest.mark.asyncio
async def test_only_files_of_the_named_scope_can_be_changed(api):
    path = _skill(_user(api), "notes")

    bundled = await api.put("/api/skills/debug", json={"scope": "user", "text": "---\n---\nx"})
    removed = await api.delete("/api/skills/debug", params={"scope": "user"})
    other_scope = await api.put(
        "/api/skills/notes", json={"scope": "project", "text": path.read_text()}
    )
    unknown = await api.delete("/api/skills/absent", params={"scope": "user"})
    no_scope = await api.delete("/api/skills/notes")
    bad_scope = await api.put("/api/skills/notes", json={"scope": "bundled", "text": "x"})

    assert (bundled.status, removed.status, other_scope.status) == (403, 403, 403)
    assert "is a bundled skill" in (await bundled.json())["error"]
    assert "is a user skill, not a file in" in (await other_scope.json())["error"]
    assert unknown.status == 404
    assert (no_scope.status, bad_scope.status) == (400, 400)
    assert path.is_file()
    bundled_file = Path((await _named(api, "debug"))[0]["path"])
    assert bundled_file.read_text().startswith("---\nname: debug\n")


@pytest.mark.asyncio
async def test_delete_removes_the_file_and_only_a_folder_it_left_empty(api):
    flat = _skill(_user(api), "flat")
    alone = _skill(_user(api), "alone", folder=True)
    crowded = _skill(_project(api), "crowded", folder=True)
    (crowded.parent / "checklist.md").write_text("- step\n")

    first = await api.delete("/api/skills/flat", params={"scope": "user"})
    second = await api.delete("/api/skills/alone", params={"scope": "user"})
    third = await api.delete("/api/skills/crowded", params={"scope": "project"})

    assert await first.json() == {"name": "flat", "scope": "user", "path": str(flat), "kept": None}
    assert not flat.exists()
    assert (await second.json())["kept"] is None and not alone.parent.exists()
    assert (await third.json())["kept"] == str(crowded.parent)
    assert not crowded.exists() and (crowded.parent / "checklist.md").is_file()
    assert (await api.delete("/api/skills/flat", params={"scope": "user"})).status == 404
    listed = {skill["name"] for skill in (await _listing(api))["skills"]}
    assert not listed & {"flat", "alone", "crowded"}


@pytest.mark.asyncio
async def test_the_directories_are_the_ones_config_yaml_names(api):
    (api.home / ".koder").mkdir()
    (api.home / ".koder" / "config.yaml").write_text(
        "skills:\n  enabled: false\n  user_skills_dir: ~/my-skills\n"
        "  project_skills_dir: tools/skills\n"
    )
    mine = _skill(api.home / "my-skills", "mine")
    ours = _skill(api.project / "tools" / "skills", "ours")
    _skill(_user(api), "left-behind")

    payload = await _listing(api)
    created = await api.post(
        "/api/skills",
        json={"scope": "project", "name": "third", "description": "Third", "body": "Body"},
    )

    assert payload["enabled"] is False
    assert payload["directories"] == {
        "user": str(api.home / "my-skills"),
        "project": str(api.project / "tools" / "skills"),
    }
    skills = {skill["name"]: skill for skill in payload["skills"]}
    assert (skills["mine"]["scope"], skills["mine"]["path"]) == ("user", str(mine))
    assert (skills["ours"]["scope"], skills["ours"]["path"]) == ("project", str(ours))
    assert "left-behind" not in skills
    assert created.status == 201 and (api.project / "tools" / "skills" / "third.md").is_file()


@pytest.mark.asyncio
async def test_an_invalid_config_yaml_stops_the_page_with_the_reason(api):
    (api.home / ".koder").mkdir()
    (api.home / ".koder" / "config.yaml").write_text("model:\n  reasoning_effort: extreme\n")

    listed = await api.get("/api/skills")
    created = await api.post(
        "/api/skills",
        json={"scope": "user", "name": "fine", "description": "Fine", "body": "Body"},
    )

    assert (listed.status, created.status) == (409, 409)
    assert "config.yaml is not valid" in (await listed.json())["error"]
    assert not _user(api).exists()


@pytest.mark.asyncio
async def test_a_plugins_skills_are_listed_from_the_plugin_and_never_written(api, tmp_path):
    source = tmp_path / "sources" / "demo"
    (source / "plugin.json").parent.mkdir(parents=True)
    (source / "plugin.json").write_text(json.dumps({"name": "demo", "version": "1.0.0"}))
    _skill(source / "skills", "deploy", description="Ship it", folder=True)
    _skill(source / "commands", "hello", description="Greets")
    installed = await api.post("/api/plugins/install", json={"source": str(source)})
    assert (await installed.json())["ok"] is True
    plugin = api.home / ".koder" / "plugins" / "demo"

    [deploy] = await _named(api, "demo:deploy")
    [hello] = await _named(api, "demo:hello")
    shown = await api.get("/api/skills/demo:deploy")
    changed = await api.put("/api/skills/demo:deploy", json={"scope": "user", "text": "x"})
    removed = await api.delete("/api/skills/demo:hello", params={"scope": "project"})

    assert (deploy["source"], deploy["plugin"], deploy["scope"]) == ("plugin", "demo", None)
    assert deploy["path"] == str(plugin / "skills" / "deploy" / "SKILL.md")
    assert hello["path"] == str(plugin / "commands" / "hello.md")
    assert (await shown.json())["text"] == (plugin / "skills" / "deploy" / "SKILL.md").read_text()
    assert (changed.status, removed.status) == (403, 403)
    assert "is a plugin skill" in (await changed.json())["error"]

    await api.post("/api/plugins/demo/disable")
    assert not await _named(api, "demo:deploy")


@pytest.mark.asyncio
async def test_credentials_in_a_skills_frontmatter_never_leave_the_gateway(api):
    hook = (
        "hooks:\n  Stop:\n    - hooks:\n        - type: http\n"
        "          url: https://example.com/hook\n"
        "          headers:\n            Authorization: Bearer sk-live-skill\n"
    )
    _skill(_user(api), "notify", extra=f"{hook}api_key: sk-live-key\n")

    listed = await api.get("/api/skills")
    shown = await api.get("/api/skills/notify")
    payload = await shown.json()

    assert "sk-live" not in await listed.text() and "sk-live" not in await shown.text()
    assert payload["masked"] is True
    assert "Authorization: ••••••" in payload["text"] and "api_key: ••••••" in payload["text"]
    # Everything that is not a credential is still there to read.
    assert "url: https://example.com/hook" in payload["text"] and "Do it." in payload["text"]
    assert payload["text"].startswith("---\nname: notify\n")


@pytest.mark.asyncio
async def test_a_link_that_leaves_its_directory_is_shown_and_never_written(api, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("---\nname: linked\ndescription: Kept elsewhere\n---\nBody\n")
    _user(api).mkdir(parents=True)
    (_user(api) / "linked.md").symlink_to(outside)

    [linked] = await _named(api, "linked")
    shown = await api.get("/api/skills/linked")
    changed = await api.put(
        "/api/skills/linked", json={"scope": "user", "text": outside.read_text() + "more\n"}
    )
    removed = await api.delete("/api/skills/linked", params={"scope": "user"})

    assert (linked["source"], linked["scope"]) == ("user", None)
    assert (await shown.json())["text"] == outside.read_text()
    assert (changed.status, removed.status) == (403, 403)
    assert "is a link that leaves" in (await changed.json())["error"]
    assert outside.read_text().endswith("Body\n") and (_user(api) / "linked.md").is_symlink()
