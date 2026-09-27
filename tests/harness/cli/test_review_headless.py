from __future__ import annotations

import argparse
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness import review_flow
from koder_agent.harness.agents.definitions import filter_tools_for_agent_definition
from koder_agent.harness.cli.headless import handle_review_command
from koder_agent.harness.review_flow import ReviewResult
from koder_agent.harness.skills.bundled import get_bundled_skills
from koder_agent.tools.skill import Skill
from koder_agent.tools.skill_context import get_active_restrictions


def _fake_run(stdout="diff-content", *, returncode=0, stderr=""):
    return lambda cmd, **kwargs: subprocess.CompletedProcess(
        cmd, returncode, stdout=stdout, stderr=stderr
    )


@pytest.mark.parametrize(
    ("options", "command", "context"),
    [
        (
            {"base": "main"},
            ["git", "diff", "--no-ext-diff", "--no-textconv", "main...HEAD", "--"],
            "main...HEAD",
        ),
        (
            {"uncommitted": True},
            ["git", "diff", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
            "uncommitted changes",
        ),
        (
            {"base": "main..feature"},
            ["git", "diff", "--no-ext-diff", "--no-textconv", "main..feature", "--"],
            "main..feature",
        ),
        ({"pr": "#42"}, ["gh", "pr", "diff", "42"], "PR #42"),
    ],
)
def test_select_review_diff_pins_target(monkeypatch, tmp_path, options, command, context):
    captured = []

    def run(cmd, **kwargs):
        captured.append((cmd, kwargs["cwd"]))
        return _fake_run()(cmd)

    monkeypatch.setattr(review_flow.subprocess, "run", run)
    selection = review_flow.select_review_diff(**options, cwd=tmp_path)
    assert selection.diff == "diff-content"
    assert selection.context == context
    assert selection.error is None
    assert captured == [(command, tmp_path)]


@pytest.mark.parametrize("failure", ["missing", "timeout", "exit"])
def test_select_review_diff_reports_execution_errors(monkeypatch, failure):
    def run(cmd, **kwargs):
        if failure == "missing":
            raise FileNotFoundError("gh")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 30)
        return _fake_run(returncode=1, stderr="not a repository")(cmd)

    monkeypatch.setattr(review_flow.subprocess, "run", run)
    assert review_flow.select_review_diff(pr="#42").error


@pytest.mark.parametrize(
    "options",
    [{"base": "--output=bad"}, {"pr": "not-a-pr"}, {"pr": "#1", "base": "main"}],
)
def test_select_review_diff_rejects_ambiguous_or_option_targets(options):
    assert review_flow.select_review_diff(**options).error


def test_build_review_prompt_keeps_complete_diff():
    diff = "a" * 20_000 + "\nLAST_HUNK_MUST_BE_REVIEWED"
    prompt = review_flow.build_review_prompt(diff, "main...HEAD")
    assert diff in prompt
    assert "main...HEAD" in prompt
    assert "truncated" not in prompt


def test_review_keeps_originating_session_requirements_as_separate_context():
    prompt = review_flow.build_review_prompt(
        "+ new behavior", "HEAD", session_transcript="user: preserve existing settings"
    )
    assert "<session_context>\nuser: preserve existing settings\n</session_context>" in prompt
    assert "not proof that work is done" in prompt


def test_review_loads_only_relevant_builtin_references():
    skills = get_bundled_skills()
    low = review_flow.review_instructions(skills["code-review"], "code", "low", None, "HEAD")
    high = review_flow.review_instructions(skills["code-review"], "code", "high", None, "HEAD")
    spec = review_flow.review_instructions(skills["review-spec"], "spec", "medium", None, "HEAD")
    assert "## Finder instructions" not in low
    assert "## Finder instructions" in high
    assert "## Standards sources to collect" in spec
    assert "## Finder instructions" not in spec


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["code", "security", "spec"])
async def test_review_modes_share_tool_enabled_read_only_execution(monkeypatch, mode):
    monkeypatch.setattr(review_flow.subprocess, "run", _fake_run())
    service = SimpleNamespace(
        run_sync=AsyncMock(return_value="Found a concrete bug.\nKODER_REVIEW_RESULT: findings"),
        aclose=AsyncMock(),
    )
    result = await review_flow.run_review(
        mode=mode, uncommitted=True, agent_service=service, focus="authentication"
    )
    assert result.status == "findings"
    assert result.exit_code == 1
    assert result.text == "Found a concrete bug."
    invocation = service.run_sync.await_args.kwargs
    definition = invocation["agent_definition"]
    assert definition.permission_mode == "plan"
    assert "authentication" in invocation["prompt"]
    assert "diff-content" in invocation["prompt"]
    candidates = [
        SimpleNamespace(name=name)
        for name in (
            "read_file",
            "grep_search",
            "write_file",
            "edit_file",
            "run_shell",
            "agent_tool",
            "exit_plan_mode",
        )
    ]
    permitted = filter_tools_for_agent_definition(definition, candidates)
    assert {tool.name for tool in permitted} == {"read_file", "grep_search"}
    service.aclose.assert_not_awaited()
    assert get_active_restrictions() is None


@pytest.mark.asyncio
async def test_run_review_no_changes_does_not_start_an_agent(monkeypatch):
    monkeypatch.setattr(review_flow.subprocess, "run", _fake_run(stdout=""))
    service = SimpleNamespace(run_sync=AsyncMock())
    result = await review_flow.run_review(agent_service=service)
    assert result.status == "clean"
    assert "No changes to review" in result.text
    service.run_sync.assert_not_awaited()


@pytest.mark.asyncio
async def test_review_blocks_denied_skill_before_starting_agent(monkeypatch):
    monkeypatch.setattr(review_flow.subprocess, "run", _fake_run())
    service = SimpleNamespace(run_sync=AsyncMock())
    permissions = SimpleNamespace(
        evaluate_tool_call_async=AsyncMock(
            return_value=SimpleNamespace(allowed=False, requires_approval=False, reason="denied")
        )
    )
    result = await review_flow.run_review(agent_service=service, permission_service=permissions)
    assert result.status == "error"
    assert result.exit_code == 2
    service.run_sync.assert_not_awaited()


@pytest.mark.asyncio
async def test_review_wrapper_preserves_user_invocable_policy(monkeypatch):
    monkeypatch.setattr(review_flow.subprocess, "run", _fake_run())
    service = SimpleNamespace(run_sync=AsyncMock())
    result = await review_flow.run_review(
        skill=Skill(
            name="code-review",
            description="Automatic-only review",
            content="Do not invoke manually.",
            user_invocable=False,
        ),
        agent_service=service,
    )
    assert result.exit_code == 2
    assert "not user-invocable" in result.text
    service.run_sync.assert_not_awaited()


@pytest.mark.asyncio
async def test_review_closes_owned_service_on_failure(monkeypatch):
    monkeypatch.setattr(review_flow.subprocess, "run", _fake_run())
    service = SimpleNamespace(
        run_sync=AsyncMock(side_effect=RuntimeError("context limit")),
        aclose=AsyncMock(),
    )
    monkeypatch.setattr("koder_agent.harness.agents.service.AgentService", lambda **kwargs: service)
    result = await review_flow.run_review()
    assert result.status == "error"
    assert "context limit" in result.text
    service.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_review_does_not_publish_child_tool_index_or_console_output(monkeypatch):
    import asyncio
    import importlib

    from koder_agent.core.display_context import console_output_enabled

    search = importlib.import_module("koder_agent.tools.tool_search")
    parent_tools = [SimpleNamespace(name="write_file")]
    monkeypatch.setattr(search, "_deferred_tools", parent_tools)
    monkeypatch.setattr(review_flow.subprocess, "run", _fake_run())

    async def execute(**kwargs):
        assert not console_output_enabled()

        async def child():
            search._set_deferred_tools([SimpleNamespace(name="read_file")])
            assert [tool.name for tool in search._get_deferred_tools()] == ["read_file"]

        await asyncio.create_task(child())
        return "No actionable findings.\nKODER_REVIEW_RESULT: clean"

    result = await review_flow.run_review(agent_service=SimpleNamespace(run_sync=execute))
    assert result.exit_code == 0
    assert search._get_deferred_tools() is parent_tools
    assert console_output_enabled()


@pytest.mark.parametrize(
    ("text", "status", "exit_code"),
    [
        ("No actionable findings.\nKODER_REVIEW_RESULT: clean", "clean", 0),
        ("Bug at a.py:2.\nKODER_REVIEW_RESULT: findings", "findings", 1),
        ("Missing specification.\nKODER_REVIEW_RESULT: incomplete", "incomplete", 2),
        ("No issues found.", "incomplete", 2),
        ("", "incomplete", 2),
        ("KODER_REVIEW_RESULT: clean", "incomplete", 2),
        ("Some prose KODER_REVIEW_RESULT: clean", "incomplete", 2),
        (
            "Bug: inline KODER_REVIEW_RESULT: text is ambiguous.\nKODER_REVIEW_RESULT: findings",
            "findings",
            1,
        ),
        (
            "Bug.\nKODER_REVIEW_RESULT: findings\nKODER_REVIEW_RESULT: clean",
            "incomplete",
            2,
        ),
    ],
)
def test_review_verdict_is_explicit_and_fail_closed(text, status, exit_code):
    result = review_flow.parse_review_result(text)
    assert result.status == status
    assert result.exit_code == exit_code


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["#7"], {"pr": "#7"}),
        (["main"], {"base": "main"}),
        (["high"], {"effort": "high"}),
        (
            ["--mode", "security", "--focus", "authentication"],
            {"mode": "security", "focus": "authentication"},
        ),
        (["--mode", "security", "main"], {"mode": "security", "base": "main"}),
        (["--mode", "spec", "--base", "main"], {"mode": "spec", "base": "main"}),
    ],
)
def test_review_arguments_are_shared(argv, expected):
    options = review_flow.parse_review_arguments(argv)
    assert expected.items() <= options.items()


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "exit_code"), [("clean", 0), ("findings", 1), ("error", 2)])
async def test_headless_review_exit_code_and_options(monkeypatch, capsys, status, exit_code):
    run = AsyncMock(return_value=ReviewResult("review report", status))
    monkeypatch.setattr("koder_agent.harness.cli.headless.run_review", run)
    args = argparse.Namespace(
        target="#7", base=None, uncommitted=False, mode="security", effort="high", focus=["auth"]
    )
    assert await handle_review_command(args) == exit_code
    assert capsys.readouterr().out == "review report\n"
    assert run.await_args.kwargs == {
        "pr": "#7",
        "base": None,
        "uncommitted": False,
        "mode": "security",
        "effort": "high",
        "focus": "auth",
    }
