"""Tests for the system prompt's integration guidance."""

import pytest

from koder_agent.utils.prompts import KODER_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "section",
    [
        "# Harness",
        "# Using your tools",
        "# Task boundaries",
        "# Plan mode",
        "# Subagents",
        "# Skills",
        "# Goals",
        "# Memory",
        "# Commits",
        "# Environment",
    ],
)
def test_prompt_has_integration_sections(section):
    assert section in KODER_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "placeholder", ["{SKILLS_METADATA}", "{AGENTS_METADATA}", "{ENVIRONMENT_INFO}"]
)
def test_prompt_has_placeholders(placeholder):
    assert placeholder in KODER_SYSTEM_PROMPT


def test_prompt_has_denial_adjustment_doctrine():
    """A denied tool call means the user declined — adjust, don't retry."""
    assert "denied tool call means the user declined" in KODER_SYSTEM_PROMPT
    assert "do not retry the same call verbatim" in KODER_SYSTEM_PROMPT


def test_prompt_has_final_message_completeness():
    assert "final text message of your turn" in KODER_SYSTEM_PROMPT


def test_prompt_explains_harness_injected_context():
    assert "[Goal continuation]" in KODER_SYSTEM_PROMPT
    assert "prompt injection" in KODER_SYSTEM_PROMPT
    assert "you do not need to wrap up early" in KODER_SYSTEM_PROMPT


def test_prompt_has_subagent_briefing():
    assert "self-contained brief" in KODER_SYSTEM_PROMPT
    assert "run_in_background=true" in KODER_SYSTEM_PROMPT
    assert 'context="fork"' in KODER_SYSTEM_PROMPT


def test_prompt_explains_skill_loading():
    assert "get_skill" in KODER_SYSTEM_PROMPT


def test_prompt_has_memory_index_convention():
    assert ".koder/memory/" in KODER_SYSTEM_PROMPT
    assert "MEMORY.md" in KODER_SYSTEM_PROMPT
    assert "remember skill" in KODER_SYSTEM_PROMPT


def test_prompt_has_koder_branding_only():
    """Ensure prompt keeps Koder as the local product identity."""
    assert "You are Koder" in KODER_SYSTEM_PROMPT
    assert "Anthropic's official CLI" not in KODER_SYSTEM_PROMPT


def test_prompt_is_integration_focused():
    """The prompt covers Koder's systems, not general behavior rules."""
    assert len(KODER_SYSTEM_PROMPT.split()) < 1200
