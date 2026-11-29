"""Regression tests for slash command dispatcher, security, and Responses API fixes."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from koder_agent.config import get_config_manager, reset_config_manager
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.commands.pr_comments import _parse_pr_metadata
from koder_agent.harness.commands.registry import CommandRegistry, CommandSpec
from koder_agent.harness.cron.loop import parse_loop_spec


def _run(command: str, *, handler: HarnessInteractiveCommandHandler | None = None, scheduler=None):
    handler = handler or HarnessInteractiveCommandHandler(emit_console=False)
    return asyncio.run(handler.handle_slash_input(command, scheduler=scheduler))


def test_leading_whitespace_slash_command_dispatches():
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    output = _run("   /help hooks", handler=handler)
    assert output.startswith("/hooks:")


def test_disabled_command_spec_is_hidden_and_rejected():
    registry = CommandRegistry.with_all_commands()
    registry._commands["vim"] = CommandSpec(name="vim", help_text="Toggle vim", enabled=False)
    handler = HarnessInteractiveCommandHandler(registry=registry, emit_console=False)

    assert "vim" not in dict(handler.get_command_list())
    assert "Unknown command 'vim'" in _run("/vim", handler=handler)


def test_help_supports_bundled_skills():
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    output = _run("/help simplify", handler=handler)
    assert output.startswith("/simplify:")


def test_config_command_redacts_api_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    reset_config_manager()
    try:
        manager = get_config_manager()
        cfg = manager.load()
        cfg.model.api_key = "sk-super-secret-model-key"
        cfg.voice.api_key = "sk-super-secret-voice-key"
        manager.save(cfg)
        reset_config_manager()

        output = _run("/config")
        assert "sk-super-secret-model-key" not in output
        assert "sk-super-secret-voice-key" not in output
        assert "[REDACTED]" in output
    finally:
        reset_config_manager()


def test_agents_create_and_delete_reject_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    create_out = _run("/agents create project ../../escape desc", handler=handler)
    delete_out = _run("/agents delete ../../escape", handler=handler)

    assert "invalid agent name" in create_out
    assert "invalid agent name" in delete_out


def test_agents_show_displays_disallowed_tools():
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    output = _run("/agents show verification", handler=handler)
    assert "disallowed_tools:" in output


def test_env_command_redacts_secret_session_vars(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    scheduler = SimpleNamespace(session=SimpleNamespace(session_id="env-secret-session"))
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    _run("/env MY_API_KEY=super-secret-123", handler=handler, scheduler=scheduler)
    _run("/env PLAIN_VAR=visible-value", handler=handler, scheduler=scheduler)
    output = _run("/env", handler=handler, scheduler=scheduler)

    assert "super-secret-123" not in output
    assert "MY_API_KEY=[REDACTED]" in output
    assert "PLAIN_VAR=visible-value" in output


def test_peers_bare_and_unknown_do_not_create_teams(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    bare = _run("/peers", handler=handler)
    unknown = _run("/peers bogus", handler=handler)
    listed = _run("/peers list", handler=handler)

    assert "peers: available" in bare
    assert "sample_team_id" not in bare
    assert "unknown subcommand 'bogus'" in unknown
    assert "no teams found" in listed


def test_debug_tool_call_handles_responses_api_and_true_indices():
    items = []
    for i in range(1, 13):
        items.append(
            {
                "type": "function_call",
                "call_id": f"call-{i}",
                "name": f"tool_{i}",
                "arguments": json.dumps({"n": i}),
            }
        )
        items.append({"type": "function_call_output", "call_id": f"call-{i}", "output": f"out-{i}"})

    class _Session:
        async def get_items(self):
            return items

    scheduler = SimpleNamespace(session=_Session())
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    listed = _run("/debug-tool-call", handler=handler, scheduler=scheduler)
    detail_24 = _run("/debug-tool-call show 24", handler=handler, scheduler=scheduler)

    assert "24 recorded item(s)" in listed
    assert "15. call tool_8" in listed
    assert "24. output tool_12" in listed
    assert "number: 24" in detail_24
    assert "out-12" in detail_24


def test_model_fork_voice_plan_statusline_argument_guards(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    assert "Usage: /model" in _run("/model --help", handler=handler)
    assert "Usage: /fork" in _run("/fork --help", handler=handler)
    assert "agent not found" in _run("/fork --resume nope do stuff", handler=handler)
    assert "Usage: /voice" in _run("/voice nonsense", handler=handler)
    assert "plan_mode: disabled" in _run("/plan status", handler=handler)
    assert "Entered plan mode" in _run("/plan on", handler=handler)
    assert "Already in plan mode" in _run("/plan on", handler=handler)
    assert "Exited plan mode" in _run("/plan off", handler=handler)
    assert "statusline: not configured" in _run("/statusline status", handler=handler)


def test_pr_comments_parses_fork_pr_base_repo_from_url():
    payload = json.dumps(
        {
            "number": 42,
            "url": "https://github.com/upstream-org/koder/pull/42",
            "headRepository": {"owner": {"login": "contributor"}, "name": "koder-fork"},
        }
    )
    assert _parse_pr_metadata(payload) == (42, "upstream-org", "koder")


def test_loop_every_multi_day_interval():
    spec = parse_loop_spec(["@every", "2d", "check", "health"])
    assert spec.cron == "0 0 */2 * *"
