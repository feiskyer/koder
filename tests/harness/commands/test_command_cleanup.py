import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.commands.registry import CommandRegistry
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.tools.skill import Skill

RETIRED = (
    "commit",
    "commit-push-pr",
    "autofix-pr",
    "subscribe-pr",
    "issue",
    "oauth-refresh",
    "bughunter",
    "torch",
    "ultraplan",
    "init-verifiers",
    "color",
    "feedback",
    "bug",
    "reload-plugins",
    "onboarding",
    "magic-docs",
    "magic_docs",
    "output-style",
    "release-notes",
    "backfill-sessions",
    "version",
    "files",
    "advisor",
    "thinkback",
    "thinkback-play",
    "ctx_viz",
    "allowed-tools",
    "init-explore",
    "assistant",
)


@pytest.mark.parametrize("name", RETIRED)
def test_retired_commands_are_not_registered_or_dispatched(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    scheduler = SimpleNamespace(handle=AsyncMock())
    result = asyncio.run(handler.handle_slash_input(f"/{name}", scheduler))
    assert f"Unknown command '{name}'" in result
    assert handler.registry.get(name) is None
    assert name not in dict(handler.get_command_list())
    scheduler.handle.assert_not_awaited()


@pytest.mark.parametrize(
    ("alias", "canonical", "prefix"),
    [
        ("summary", "session", ["summary"]),
        ("cost", "usage", []),
        ("insights", "usage", ["details"]),
        ("schedule", "loop", []),
        ("pr_comments", "pr-comments", []),
        ("code-review", "review", []),
        ("security-review", "review", ["--mode", "security"]),
        ("review-spec", "review", ["--mode", "spec"]),
        ("?", "help", []),
    ],
)
def test_aliases_share_one_canonical_handler(alias, canonical, prefix):
    registry = CommandRegistry.with_all_commands()
    assert registry.get(alias) is registry.get(canonical)
    assert alias not in registry.list_names()
    assert registry.resolve(alias, ["example"]) == (canonical, [*prefix, "example"])
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    target = AsyncMock(return_value="shared result")
    handler.commands[canonical] = target
    result = asyncio.run(handler.handle_slash_input(f"/{alias} example", scheduler=None))
    assert result == "shared result"
    assert target.await_args.args[1] == [*prefix, "example"]
    assert alias not in dict(handler.get_command_list())


def test_retired_builtin_name_can_be_reused_by_a_project_skill(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / ".koder" / "skills" / "commit"
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        "---\nname: commit\ndescription: Project commit workflow\n---\nInspect $ARGUMENTS.",
        encoding="utf-8",
    )
    scheduler = SimpleNamespace(
        session=SimpleNamespace(session_id="project-commit"),
        handle=AsyncMock(return_value="project workflow"),
    )
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    assert asyncio.run(handler.handle_slash_input("/commit diff", scheduler)) == "project workflow"
    assert scheduler.handle.await_args.args[0] == "Inspect diff."


def test_manual_review_skill_in_plan_mode_keeps_named_denials_and_write_guard():
    permissions = PermissionService.default(mode=PermissionMode.PLAN)
    assert permissions.evaluate_tool_call("Skill", {"skill": "code-review"}).allowed
    permissions.add_rule("Skill", "deny", "Skill(code-review *)")
    assert not permissions.evaluate_tool_call(
        "Skill", {"skill": "code-review", "arguments": "HEAD"}
    ).allowed
    assert not permissions.evaluate_tool_call(
        "write_file", {"path": "app.py", "content": "changed"}
    ).allowed


def test_init_wrapper_preserves_user_invocable_policy(monkeypatch):
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    monkeypatch.setattr(
        handler,
        "_available_skills",
        lambda: {
            "init": Skill(
                name="init",
                description="Automatic-only init",
                content="Do not invoke manually.",
                user_invocable=False,
            )
        },
    )
    scheduler = SimpleNamespace(handle=AsyncMock())
    result = asyncio.run(handler.handle_slash_input("/init", scheduler))
    assert "unavailable" in result
    scheduler.handle.assert_not_awaited()


@pytest.mark.asyncio
async def test_commit_word_reaches_normal_prompt_parser_not_retired_shortcut(monkeypatch):
    from koder_agent.harness.session_flow import run_harness_session_flow

    class ReachedParser(Exception):
        pass

    def parser(first_arg):
        assert first_arg == "commit"
        raise ReachedParser

    monkeypatch.setattr("koder_agent.cli._build_cli_parser", parser)
    with pytest.raises(ReachedParser):
        await run_harness_session_flow(first_arg="commit", argv=["commit"])
