"""Next-renderer slash presentation: / menu, /help, /status (WP3)."""

from __future__ import annotations

from koder_agent.harness.commands.next_view import (
    HIDDEN_MENU_COMMANDS,
    MENU_PRIORITY,
    SHORTCUT_GROUPS,
    menu_display,
    order_menu_commands,
    render_help,
    render_status_card,
)
from koder_agent.ui.segments import fragments_text, render_to_fragments


def _text(renderable, width=80):
    return fragments_text(render_to_fragments(renderable, width=width))


def test_menu_puts_common_commands_first_then_alphabetical():
    commands = [(name, f"{name} desc") for name in ("zeta", "add-dir", "help", "model", "clear")]
    ordered = [name for name, _ in order_menu_commands(commands)]
    assert ordered == ["help", "clear", "model", "add-dir", "zeta"]


def test_menu_hides_internal_and_duplicate_commands():
    commands = [(name, "d") for name in (*HIDDEN_MENU_COMMANDS, "pr-comments", "help")]
    ordered = [name for name, _ in order_menu_commands(commands)]
    assert ordered == ["help", "pr-comments"]
    assert {"backfill-sessions", "debug-tool-call", "summary", "pr_comments"} <= (
        HIDDEN_MENU_COMMANDS
    )


def test_menu_priority_has_no_duplicates_or_hidden_entries():
    assert len(MENU_PRIORITY) == len(set(MENU_PRIORITY))
    assert not set(MENU_PRIORITY) & HIDDEN_MENU_COMMANDS


def test_menu_display_bolds_the_matched_prefix():
    assert menu_display("help", "he") == [("bold", "/he"), ("", "lp")]
    assert menu_display("help", "") == [("", "/help")]


def test_help_lists_next_keybindings_by_group_without_markup():
    text = _text(render_help([("help", "Show help"), ("status", "Show status")]))
    for group, rows in SHORTCUT_GROUPS:
        assert group in text
        for key, action in rows:
            assert key in text and action in text
    for key in ("ctrl+o", "alt+↑", "ctrl+r", "esc"):
        assert key in text
    assert "/help" in text and "Show status" in text
    assert "[bold" not in text and "[dim" not in text and "[/" not in text
    assert "Harness" not in text and "📖" not in text
    assert "╭" not in text  # no legacy panel frame


def test_help_shows_only_a_short_curated_command_list():
    commands = [(f"cmd{index:02d}", "d") for index in range(40)] + [("help", "Show help")]
    text = _text(render_help(commands))
    assert "/help" in text
    assert text.count("/cmd") <= 11
    assert "Type / for all commands" in text


def test_help_fits_narrow_terminals():
    text = _text(render_help([("help", "Show help")]), width=40)
    assert max(len(line) for line in text.splitlines()) <= 40


def test_status_card_aligns_values():
    text = _text(render_status_card([("Model", "gpt"), ("Directory", "~/repo")]))
    lines = text.splitlines()
    assert lines[0] == "Status"
    model = next(line for line in lines if line.strip().startswith("Model"))
    directory = next(line for line in lines if line.strip().startswith("Directory"))
    assert model.index("gpt") == directory.index("~/repo")


def test_help_and_status_write_no_trailing_padding():
    for renderable in (
        render_help([("help", "Show help")]),
        render_status_card([("Model", "gpt"), ("Directory", "~/repo")]),
    ):
        assert not any(line.endswith(" ") for line in _text(renderable).splitlines())


def test_help_command_descriptions_stay_on_one_short_line():
    long = "Review the current diff for bugs at a chosen level. Use when the user asks " * 3
    text = _text(render_help([("code-review", long)]), width=120)
    line = next(line for line in text.splitlines() if "/code-review" in line)
    assert line.rstrip().endswith("chosen level")
    assert "Use when" not in text


def test_slash_completer_menu_bolds_the_typed_prefix():
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from koder_agent.core.interactive import SlashCommandCompleter

    completer = SlashCommandCompleter({"clear": "Clear", "compact": "Compact"})
    completions = list(completer.get_completions(Document("/cl"), CompleteEvent()))
    assert [c.text for c in completions] == ["clear"]
    assert list(completions[0].display) == [("bold", "/cl"), ("", "ear")]
    assert completions[0].display_text == "/clear"
