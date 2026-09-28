"""X08: reasoning commands rebuild the agent only when requests would change.

Only native OpenAI requests carry reasoning parameters, and the scheduler reads
the display mode every turn. A rebuild restarts MCP servers and re-lists their
tools, so the commands compare the live agent with what a rebuild would send.
"""

import asyncio
from types import SimpleNamespace

import pytest

from koder_agent.agentic.agent import create_dev_agent
from koder_agent.config import reset_config_manager
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.tools.config_tool import config_tool

LITELLM_PROVIDER = ("anthropic/claude-sonnet-4-6", "ANTHROPIC_API_KEY")
NATIVE_OPENAI_PROVIDER = ("openai/gpt-5", "OPENAI_API_KEY")
NOT_SENT_NOTE = "note: current provider does not send reasoning parameters"
UNCHANGED_NOTE = "note: reasoning request settings are unchanged"


def _build_agent():
    return asyncio.run(create_dev_agent([]))


class _ResettableScheduler(SimpleNamespace):
    async def reset_agent(self):
        self.reset_count += 1
        self.dev_agent = None
        self._agent_initialized = False


class _RebuildingScheduler:
    """Holds a real agent and rebuilds it from the config on reset, as the next turn would."""

    def __init__(self):
        self.dev_agent = _build_agent()
        self._agent_initialized = True
        self.reset_count = 0

    async def reset_agent(self):
        self.reset_count += 1
        self.dev_agent = await create_dev_agent([])


def _assert_rebuild_sends_live_settings(scheduler) -> None:
    """A kept agent is only safe if a rebuild would send the same model settings."""
    rebuilt = _build_agent().model_settings.to_json_dict()
    assert rebuilt == scheduler.dev_agent.model_settings.to_json_dict()


def _run(command: str, *, handler, scheduler=None) -> str:
    return asyncio.run(handler.handle_slash_input(command, scheduler=scheduler))


@pytest.fixture
def select_provider(tmp_path, monkeypatch):
    """Select the main provider in an isolated HOME and working directory."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    # Build real agents in bare mode, without MCP servers, skills, or agent metadata.
    monkeypatch.setenv("KODER_SIMPLE", "1")
    # Set before the commands write them so teardown restores both variables.
    monkeypatch.setenv("KODER_REASONING_EFFORT", "medium")
    monkeypatch.setenv("KODER_REASONING_DISPLAY", "off")
    for name in ("KODER_API_KEY", "KODER_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    reset_config_manager()

    def select(provider: tuple[str, str]) -> None:
        model, key_env = provider
        monkeypatch.setenv("KODER_MODEL", model)
        monkeypatch.setenv(key_env, "synthetic-effort-rebuild-key")

    yield select
    reset_config_manager()


def test_reasoning_commands_keep_agent_when_provider_skips_reasoning_params(select_provider):
    select_provider(LITELLM_PROVIDER)
    scheduler = _RebuildingScheduler()
    agent = scheduler.dev_agent
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    effort_output = _run("/effort high", handler=handler, scheduler=scheduler)
    effort_config = _run("/config", handler=handler)
    reasoning_output = _run("/reasoning summary", handler=handler, scheduler=scheduler)
    auto_output = _run("/effort auto", handler=handler, scheduler=scheduler)
    final_config = _run("/config", handler=handler)

    for output in (effort_output, reasoning_output, auto_output):
        assert "agent_reloaded: False" in output
        assert NOT_SENT_NOTE in output
    assert scheduler.reset_count == 0
    assert scheduler.dev_agent is agent
    _assert_rebuild_sends_live_settings(scheduler)
    # The settings still persist, so a later switch to a native provider uses them.
    assert "reasoning_effort: high" in effort_config
    assert "reasoning_effort: medium" in final_config
    assert "reasoning_display: summary" in final_config


def test_native_openai_reloads_agent_only_when_effort_changes(select_provider):
    select_provider(NATIVE_OPENAI_PROVIDER)
    scheduler = _RebuildingScheduler()
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    changed_output = _run("/effort high", handler=handler, scheduler=scheduler)

    assert "agent_reloaded: True" in changed_output
    assert scheduler.reset_count == 1
    assert scheduler.dev_agent.model_settings.reasoning.effort == "high"

    # Native requests always carry the effort with a detailed summary, so neither
    # the same effort nor a display mode changes what the agent sends.
    for command in ("/effort high", "/reasoning full", "/reasoning off"):
        output = _run(command, handler=handler, scheduler=scheduler)
        assert "agent_reloaded: False" in output, command
        assert UNCHANGED_NOTE in output, command
        _assert_rebuild_sends_live_settings(scheduler)
    assert scheduler.reset_count == 1

    auto_output = _run("/effort auto", handler=handler, scheduler=scheduler)

    assert "agent_reloaded: True" in auto_output
    assert NOT_SENT_NOTE not in auto_output
    assert scheduler.reset_count == 2
    assert scheduler.dev_agent.model_settings.reasoning.effort == "medium"


def test_native_openai_keeps_agent_when_configured_effort_is_none(select_provider):
    """A hand-edited "none" effort becomes a null effort, which must still match."""
    select_provider(NATIVE_OPENAI_PROVIDER)
    config_tool("model.reasoning_effort", "none")
    scheduler = _RebuildingScheduler()
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    output = _run("/reasoning full", handler=handler, scheduler=scheduler)

    assert "agent_reloaded: False" in output
    assert UNCHANGED_NOTE in output
    assert scheduler.reset_count == 0
    assert scheduler.dev_agent.model_settings.reasoning.effort is None
    _assert_rebuild_sends_live_settings(scheduler)


@pytest.mark.parametrize("drift", ["provider", "effort"])
def test_reasoning_commands_compare_with_live_agent_not_config(select_provider, drift):
    """The config tool and hand edits change the config without rebuilding the agent."""
    select_provider(NATIVE_OPENAI_PROVIDER)
    scheduler = _RebuildingScheduler()
    assert scheduler.dev_agent.model_settings.reasoning.effort == "medium"
    if drift == "provider":
        select_provider(LITELLM_PROVIDER)
    else:
        config_tool("model.reasoning_effort", "high")
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    output = _run("/effort high", handler=handler, scheduler=scheduler)

    # The live agent still sends effort "medium", so the new setting needs a rebuild.
    assert "agent_reloaded: True" in output
    assert NOT_SENT_NOTE not in output
    assert scheduler.reset_count == 1
    _assert_rebuild_sends_live_settings(scheduler)


def test_instruction_change_still_reloads_agent_on_litellm_provider(select_provider, tmp_path):
    select_provider(LITELLM_PROVIDER)
    styles_dir = tmp_path / ".koder" / "output-styles"
    styles_dir.mkdir(parents=True)
    (styles_dir / "pirate.md").write_text("---\nname: pirate\n---\nTalk like a pirate.\n")
    scheduler = _ResettableScheduler(dev_agent=object(), _agent_initialized=True, reset_count=0)
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    output = _run("/output-style set pirate", handler=handler, scheduler=scheduler)

    assert "agent_reloaded: True" in output
    assert scheduler.reset_count == 1


def test_unresolved_provider_keeps_reloading_agent(select_provider, monkeypatch):
    select_provider(LITELLM_PROVIDER)

    def unresolved():
        raise RuntimeError("provider settings unavailable")

    monkeypatch.setattr(
        "koder_agent.harness.commands.interactive.should_use_reasoning_param", unresolved
    )
    scheduler = _ResettableScheduler(dev_agent=object(), _agent_initialized=True, reset_count=0)
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    output = _run("/effort high", handler=handler, scheduler=scheduler)

    assert "agent_reloaded: True" in output
    assert scheduler.reset_count == 1
