"""Only explicit shell errors, not arbitrary stdout, may suggest a fix."""

import asyncio

import pytest

from koder_agent.core.interactive import InteractivePrompt
from koder_agent.harness.prompt_suggestion import PromptSuggestionEngine

QUIET_OUTPUTS = (
    "test_count=0",
    "build succeeded",
    "pytest finished: 12 passed",
    "The test suite failed",
    '{"error_count": 0}',
    "No errors found",
    "error handling configured",
    "See src/main.py",
    "/tmp/error_case.py",
    "installed dependencies",
    "documentation updated",
)
ERROR_OUTPUTS = (
    "synthetic command error",
    "Error: command failed.",
    "fatal: not a git repository",
    "zsh: command not found: missing-tool",
    "bash: syntax error near unexpected token",
    "Traceback (most recent call last):\nRuntimeError: controlled failure",
)


@pytest.mark.parametrize("output", QUIET_OUTPUTS)
def test_shell_policy_does_not_treat_stdout_as_assistant_instructions(output):
    assert (
        PromptSuggestionEngine([]).suggest_next_prompt(
            "!build and run tests", output, result_kind="shell"
        )
        is None
    )


@pytest.mark.parametrize("output", ERROR_OUTPUTS)
def test_shell_policy_retains_explicit_error_suggestions(output):
    assert (
        PromptSuggestionEngine([]).suggest_next_prompt("!command", output, result_kind="shell")
        == "Fix the error"
    )


@pytest.mark.parametrize("output", QUIET_OUTPUTS)
def test_prompt_layer_preserves_shell_discriminator_and_clears_stale_ghost(output):
    prompt = InteractivePrompt({})
    prompt.auto_suggest.set_speculative_suggestion("Build the project")
    assert (
        asyncio.run(
            prompt.refresh_prompt_suggestion("!build and run tests", output, result_kind="shell")
        )
        is None
    )
    assert prompt.auto_suggest.get_speculative_suggestion() is None


@pytest.mark.parametrize("output", ERROR_OUTPUTS)
def test_prompt_layer_keeps_useful_shell_error_control(output):
    prompt = InteractivePrompt({})
    assert (
        asyncio.run(prompt.refresh_prompt_suggestion("!command", output, result_kind="shell"))
        == "Fix the error"
    )
    assert prompt.auto_suggest.get_speculative_suggestion() == "Fix the error"


@pytest.mark.parametrize("at_start", [False, True])
def test_large_shell_output_preserves_diagnostics_at_both_ends(at_start):
    diagnostic = "Error: controlled command failure.\n"
    filler = "ordinary stdout\n" * 10_000
    output = diagnostic + filler if at_start else filler + diagnostic
    assert (
        PromptSuggestionEngine([]).suggest_next_prompt("!command", output, result_kind="shell")
        == "Fix the error"
    )
