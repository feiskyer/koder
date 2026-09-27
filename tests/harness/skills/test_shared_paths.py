"""Shared skills supplement, but never replace, existing Koder sources."""

import json
import os
from types import SimpleNamespace

import pytest

from koder_agent.harness.agents.definitions import AgentDefinition, build_agent_system_prompt
from koder_agent.harness.execution_context import execution_directory
from koder_agent.tools import skill as skills
from koder_agent.tools.skill_context import get_active_restrictions, skill_invocation_scope


def write_skill(path, name, body, extra=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: Shared fixture\n{extra}---\n{body}\n")
    return path


@pytest.fixture
def roots(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    (project / ".git").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        skills,
        "get_config",
        lambda: SimpleNamespace(
            skills=SimpleNamespace(
                enabled=True,
                user_skills_dir=str(home / ".koder/skills"),
                project_skills_dir=str(project / ".koder/skills"),
            )
        ),
    )
    monkeypatch.setattr(skills, "get_plugin_root", lambda: home / ".koder/plugins")
    monkeypatch.setattr(skills, "_additional_dirs_from_env", lambda: [])
    monkeypatch.setattr(skills, "_merged_skills", None)
    monkeypatch.setattr(skills, "_merged_skills_key", None)
    return home, project


def test_shared_project_overrides_shared_user_and_retains_policy(roots):
    home, project = roots
    write_skill(home / ".agents/skills/shared/SKILL.md", "shared", "global shared")
    target = write_skill(
        project / ".agents/skills/shared/SKILL.md",
        "shared",
        "project shared",
        "allowed-tools: [read_file]\ndisable-model-invocation: true\n",
    )
    result = skills.discover_merged_skills(cwd=project)["shared"]
    assert result.skill_path == target
    assert result.source == "project"
    assert result.content.strip() == "project shared"
    assert result.disable_model_invocation
    assert result.allowed_tools == ["read_file"]
    with skill_invocation_scope(result):
        assert get_active_restrictions().is_tool_allowed("read_file")
        assert not get_active_restrictions().is_tool_allowed("write_file")


@pytest.mark.parametrize(
    "existing", ["user", "project", "configured", "additional", "legacy", "bundled", "plugin"]
)
def test_all_existing_sources_win_over_shared_fallback(roots, tmp_path, existing):
    home, project = roots
    name = "fallback"
    kwargs = {"cwd": project}
    if existing == "bundled":
        name = "verify"
    elif existing == "plugin":
        name = "demo:fallback"
        plugin = home / ".koder/plugins/demo"
        plugin.mkdir(parents=True)
        (plugin / "plugin.json").write_text('{"name":"demo","version":"1.0.0"}')
        write_skill(plugin / "skills/fallback/SKILL.md", "fallback", "existing content")
    else:
        path = {
            "user": home / ".koder/skills/fallback/SKILL.md",
            "project": project / ".koder/skills/fallback/SKILL.md",
            "configured": tmp_path / "custom/fallback/SKILL.md",
            "additional": tmp_path / "extra/.koder/skills/fallback/SKILL.md",
            "legacy": project / ".koder/commands/fallback.md",
        }[existing]
        write_skill(path, name, "existing content")
        if existing == "configured":
            kwargs["project_dir"] = tmp_path / "custom"
        elif existing == "additional":
            kwargs["additional_dirs"] = [tmp_path / "extra"]
    write_skill(home / ".agents/skills/fixture/SKILL.md", name, "must not override")
    write_skill(project / ".agents/skills/fixture/SKILL.md", name, "must not override")
    result = skills.discover_merged_skills(**kwargs)[name]
    assert "must not override" not in result.content
    if existing != "bundled":
        assert result.content.strip() == "existing content"


def test_shared_discovery_has_repository_boundary_and_additional_directories(roots, tmp_path):
    _, project = roots
    write_skill(tmp_path / ".agents/skills/outside/SKILL.md", "outside", "outside")
    write_skill(project / ".agents/skills/inside/SKILL.md", "inside", "inside")
    nested = project / "src"
    nested.mkdir()
    extra = tmp_path / "extra"
    write_skill(extra / ".agents/skills/extra/SKILL.md", "extra", "extra")
    result = skills.discover_merged_skills(cwd=nested, additional_dirs=[extra])
    assert {"inside", "extra"} <= result.keys()
    assert "outside" not in result


def test_shared_discovery_uses_task_cwd_not_process_cwd(roots, tmp_path):
    _, origin = roots
    target = tmp_path / "target"
    write_skill(origin / ".agents/skills/origin/SKILL.md", "origin", "origin")
    write_skill(target / ".agents/skills/target/SKILL.md", "target", "target")
    (target / ".git").mkdir()
    with execution_directory(target):
        result = skills.discover_merged_skills()
        assert "target" in result and "origin" not in result


@pytest.mark.parametrize("scope", ["user", "project"])
@pytest.mark.parametrize("change", ["add", "edit", "remove"])
def test_shared_skill_cache_refreshes(roots, scope, change):
    home, project = roots
    directory = (home if scope == "user" else project) / ".agents/skills"
    path = directory / "mutable/SKILL.md"
    if change != "add":
        write_skill(path, "mutable", "before")
    before = skills._get_merged_skills()
    assert ("mutable" in before) == (change != "add")
    if change == "remove":
        path.unlink()
    else:
        write_skill(path, "mutable", "after")
    after = skills._get_merged_skills()
    assert ("mutable" in after) == (change != "remove")
    if change != "remove":
        assert after["mutable"].content.strip() == "after"


def test_nested_folder_links_and_retargeting_refresh_resolved_references(roots, tmp_path):
    home, _ = roots
    first = tmp_path / "first"
    second = tmp_path / "second"
    original = write_skill(first / "deep/linked/SKILL.md", "linked", "[Guide](guide.md)")
    replacement = second / "deep/linked/SKILL.md"
    replacement.parent.mkdir(parents=True)
    # A different target can share the exact inode/timestamps of the definition
    # while its relative references need a new resolved directory.
    os.link(original, replacement)
    directory = home / ".agents/skills"
    directory.mkdir(parents=True)
    link = directory / "library"
    link.symlink_to(first, target_is_directory=True)
    assert str(first / "deep/linked/guide.md") in skills._get_merged_skills()["linked"].content
    link.unlink()
    link.symlink_to(second, target_is_directory=True)
    assert str(second / "deep/linked/guide.md") in skills._get_merged_skills()["linked"].content


def test_linked_roots_files_and_cycles_do_not_break_other_skills(roots, tmp_path):
    home, _ = roots
    actual = tmp_path / "shared-library"
    path = write_skill(actual / "valid/SKILL.md", "valid", "valid instructions")
    (actual / "valid/back").symlink_to(actual, target_is_directory=True)
    (actual / "broken").symlink_to(tmp_path / "missing", target_is_directory=True)
    (actual / "loop.md").symlink_to(actual / "loop.md")
    (actual / "alias.md").symlink_to(path)
    root = home / ".agents/skills"
    root.parent.mkdir()
    root.symlink_to(actual, target_is_directory=True)
    result = skills._get_merged_skills()
    assert result["valid"].content.strip() == "valid instructions"
    assert not {"broken", "loop"} & result.keys()


def test_linked_skill_file_resolves_resources_from_its_real_location(roots, tmp_path):
    home, project = roots
    target = write_skill(
        tmp_path / "library/entry.md",
        "linked",
        "[Reference](reference.md)\nRead `${KODER_SKILL_DIR}/reference.md`.",
    )
    link = home / ".agents/skills/linked/SKILL.md"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    skill = skills._get_merged_skills()["linked"]
    assert skill.base_dir == target.parent
    assert str(target.parent / "reference.md") in skill.to_prompt()
    assert "${KODER_SKILL_DIR}" not in skill.to_prompt()
    definition = AgentDefinition(
        agent_type="test",
        source="projectSettings",
        when_to_use="test",
        system_prompt="base",
        skills=["linked"],
    )
    prompt = build_agent_system_prompt(definition, cwd=project)
    assert "${KODER_SKILL_DIR}" not in prompt
    assert str(target.parent / "reference.md") in prompt


def test_agent_preloads_shared_skills_after_existing_project_skills(roots):
    home, project = roots
    write_skill(home / ".agents/skills/shared/SKILL.md", "shared", "shared body")
    write_skill(project / ".agents/skills/conflict/SKILL.md", "conflict", "fallback body")
    write_skill(project / ".koder/skills/conflict/SKILL.md", "conflict", "primary body")
    definition = AgentDefinition(
        agent_type="test",
        source="projectSettings",
        when_to_use="test",
        system_prompt="base",
        skills=["shared", "conflict"],
    )
    prompt = build_agent_system_prompt(definition, cwd=project)
    assert "shared body" in prompt and "primary body" in prompt
    assert "fallback body" not in prompt


@pytest.mark.asyncio
async def test_model_get_skill_uses_shared_paths(roots):
    home, _ = roots
    write_skill(home / ".agents/skills/shared/SKILL.md", "shared", "model loaded shared")
    result = await skills.get_skill.on_invoke_tool(None, json.dumps({"skill_name": "shared"}))
    assert "model loaded shared" in result
