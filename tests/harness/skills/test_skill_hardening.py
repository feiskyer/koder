"""Regression tests for bundled skills, skill loader/guardrail, and review contracts."""

from __future__ import annotations

import json
from types import SimpleNamespace

from koder_agent.harness.permissions.path_policy import evaluate_path_access
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.review_flow import parse_review_arguments
from koder_agent.harness.skills.bundled import BUNDLED_SKILLS_DIR, get_bundled_skills
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from koder_agent.tools.skill import SkillLoader, get_skill
from koder_agent.tools.skill_context import SkillRestrictions


def test_bundled_skills_populate_skill_path_and_allow_reference_reads(tmp_path):
    skills = get_bundled_skills()
    for name, skill in skills.items():
        assert skill.skill_path is not None, name
        assert skill.skill_path.is_file(), name
        decision = evaluate_path_access(
            str(skill.skill_path), operation="read", workspace_root=tmp_path
        )
        assert decision.allowed and not decision.requires_approval, name

    ref_file = BUNDLED_SKILLS_DIR / "batch" / "worker-brief.md"
    ref_decision = evaluate_path_access(str(ref_file), operation="read", workspace_root=tmp_path)
    assert ref_decision.allowed and not ref_decision.requires_approval


def test_memory_file_read_is_allowed_without_approval(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    mem_dir = tmp_path / ".koder" / "memory"
    mem_dir.mkdir(parents=True)
    mem_file = mem_dir / "MEMORY.md"
    mem_file.write_text("# Memory\n", encoding="utf-8")
    workspace = tmp_path / "repo"
    workspace.mkdir()

    decision = evaluate_path_access(str(mem_file), operation="read", workspace_root=workspace)
    assert decision.allowed and not decision.requires_approval


def test_skill_loader_accepts_underscore_frontmatter_keys(tmp_path):
    skill_dir = tmp_path / "copied"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\n"
        "name: copied\n"
        "description: Copied from bundled skill\n"
        "argument_hint: '[focus]'\n"
        "disable_model_invocation: true\n"
        "user_invocable: false\n"
        "---\n"
        "Body.\n",
        encoding="utf-8",
    )
    loaded = SkillLoader(tmp_path).load_skill(skill_file, source="project")
    assert loaded is not None
    assert loaded.argument_hint == "[focus]"
    assert loaded.disable_model_invocation is True
    assert loaded.user_invocable is False


def test_get_skill_enforces_config_enabled_permission_deny_and_hides_manual_only(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    # 1. Missing skill should not leak disable_model_invocation=True skills (batch, debug, init)
    miss = get_skill.on_invoke_tool
    assert miss is not None
    from koder_agent.tools.skill import get_skill as skill_tool

    fn = skill_tool.__wrapped__ if hasattr(skill_tool, "__wrapped__") else None
    if fn is None:
        # FunctionTool wraps the original function in on_invoke_tool closure; test via asyncio
        import asyncio

        miss_text = asyncio.run(
            skill_tool.on_invoke_tool(None, json.dumps({"skill_name": "nonexistent"}))
        )
    else:
        miss_text = fn("nonexistent")
    assert "batch" not in miss_text
    assert "debug" not in miss_text
    assert "init" not in miss_text

    # 2. PermissionService deny rule blocks get_skill()
    permissions = PermissionService.default()
    permissions.add_rule("Skill", "deny", "Skill(simplify)")
    token = set_tool_permission_context(permissions)
    try:
        import asyncio

        blocked = asyncio.run(
            skill_tool.on_invoke_tool(None, json.dumps({"skill_name": "simplify"}))
        )
        assert "blocked by permissions" in blocked
    finally:
        reset_tool_permission_context(token)

    # 3. skills.enabled = False blocks get_skill()
    monkeypatch.setattr(
        "koder_agent.config.get_config",
        lambda: SimpleNamespace(skills=SimpleNamespace(enabled=False)),
    )
    import asyncio

    disabled = asyncio.run(skill_tool.on_invoke_tool(None, json.dumps({"skill_name": "simplify"})))
    assert "disabled" in disabled.lower()


def test_skill_restrictions_normalize_git_command_prefix():
    restrictions = SkillRestrictions(allowed_tools={"git_command:status", "git_command:git diff *"})
    assert restrictions.is_tool_allowed("git_command", json.dumps({"command": "git status"}))
    assert restrictions.is_tool_allowed("git_command", json.dumps({"command": "status"}))
    assert restrictions.is_tool_allowed("git_command", json.dumps({"command": "diff HEAD"}))
    assert restrictions.is_tool_allowed("git_command", json.dumps({"command": "git diff HEAD"}))
    assert not restrictions.is_tool_allowed("git_command", json.dumps({"command": "push origin"}))


def test_review_argument_contracts_for_security_code_and_pr_urls():
    sec = parse_review_arguments(["--mode", "security", "auth", "token", "handling"])
    assert sec["mode"] == "security"
    assert sec["focus"] == "auth token handling"
    assert sec["base"] is None

    code = parse_review_arguments(["high", "origin/main"])
    assert code["mode"] == "code"
    assert code["effort"] == "high"
    assert code["base"] == "origin/main"

    spec = parse_review_arguments(["--mode", "spec", "https://github.com/org/repo/pull/456"])
    assert spec["mode"] == "spec"
    assert spec["pr"] == "#456"
