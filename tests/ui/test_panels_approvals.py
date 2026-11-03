"""Shared option list for approvals and questions (§11.3)."""

from rich.cells import cell_len

from koder_agent.ui import theme
from koder_agent.ui.panels.approvals import (
    APPROVAL_HINT,
    ApprovalPreview,
    ApprovalPrompt,
    OptionPrompt,
    choice_prompt,
    confirm_prompt,
    decision_record,
    render_option_block,
)

COMMAND = "echo hello > approved.txt && rm -rf ./tmp-scratch"


def shell_prompt(rule=None, **kwargs):
    fields = {
        "tool_name": "run_shell",
        "target": COMMAND,
        "reason": "command may mutate filesystem or execute code",
        "preview": ApprovalPreview(kind="command", text=COMMAND),
        "rule": rule,
    }
    fields.update(kwargs)
    return ApprovalPrompt("Permission required: run_shell", **fields)


def lines(text):
    return text.plain.split("\n")


def test_option_prompt_is_still_its_plain_label_for_legacy_consumers():
    prompt = confirm_prompt("Accept? [y/n]: ", question="Accept?", default=True)
    assert prompt == "Accept? [y/n]: "
    assert isinstance(prompt, str)
    assert [choice.value for choice in prompt.choices] == ["y", "n"]
    assert prompt.default_index == 0
    assert confirm_prompt("x", default=False).default_index == 1


def test_approval_offers_always_only_with_an_explainable_rule():
    without = shell_prompt()
    assert [c.value for c in without.choices] == ["y", "n"]
    assert [c.verdict for c in without.choices] == ["allow", "deny"]
    assert without.index_for_key("a") is None
    with_rule = shell_prompt(rule="echo hello:*")
    assert [c.value for c in with_rule.choices] == ["y", "a", "n"]
    assert [c.verdict for c in with_rule.choices] == ["allow", "always", "deny"]
    assert with_rule.choices[1].label == "Yes, always for `run_shell(echo hello:*)`"
    assert with_rule.index_for_key("a") == 1
    assert with_rule.index_for_key("A") == 1
    assert with_rule.index_for_key("3") == 2
    assert with_rule.index_for_key("4") is None
    assert with_rule.index_for_key("0") is None


def test_unknown_or_empty_answers_are_recorded_as_denied():
    prompt = shell_prompt(rule="echo hello:*")
    assert prompt.verdict_for("y") == "allow"
    assert prompt.verdict_for("a") == "always"
    assert prompt.verdict_for("n") == "deny"
    assert prompt.verdict_for("") == "deny"
    assert prompt.verdict_for("maybe") == "deny"
    assert shell_prompt().verdict_for("a") == "deny"


def test_shell_block_matches_the_spec_layout():
    block = render_option_block(shell_prompt(rule="echo hello:*"), 0, width=80)
    rows = lines(block)
    assert rows[0] == "─" * 80
    assert rows[1] == " Run shell command"
    assert rows[2] == f" $ {COMMAND}"
    assert rows[3] == " Reason: command may mutate filesystem or execute code"
    assert rows[4] == " Allow this command?"
    assert rows[5] == " › 1. Yes, once (y)"
    assert rows[6] == "   2. Yes, always for `run_shell(echo hello:*)` (a)"
    assert rows[7] == "   3. No, and tell Koder what to do instead (n / esc)"
    assert rows[8] == f" {APPROVAL_HINT}"
    assert APPROVAL_HINT == "↑↓ select · enter confirm · ctrl+o full details"
    assert all(cell_len(row) <= 80 for row in rows)


def test_selection_cursor_moves_and_is_accented(monkeypatch):
    monkeypatch.setenv("KODER_UI_THEME", "dark")
    theme.reset_theme()
    block = render_option_block(shell_prompt(), 1, width=60)
    rows = lines(block)
    assert "   1. Yes, once (y)" in rows
    assert " › 2. No, and tell Koder what to do instead (n / esc)" in rows
    accent = theme.rich_style("accent").color
    at = block.plain.index("2. No")
    styles = [span.style for span in block.spans if span.start <= at < span.end]
    assert any(style.color == accent and style.bold for style in styles)
    first = block.plain.index("1. Yes")
    assert not any(span.start <= first < span.end for span in block.spans)


def test_top_rule_and_title_use_the_accent_token(monkeypatch):
    monkeypatch.setenv("KODER_UI_THEME", "light")
    theme.reset_theme()
    try:
        block = render_option_block(shell_prompt(), 0, width=40)
        accent = theme.rich_style("accent")
        rule_spans = [span for span in block.spans if span.start == 0]
        assert any(span.style == accent for span in rule_spans)
        title_at = block.plain.index("Run shell command")
        title_styles = [s.style for s in block.spans if s.start <= title_at < s.end]
        assert any(getattr(s, "bold", False) for s in title_styles)
    finally:
        theme.reset_theme()


def test_edit_preview_reuses_the_diff_component():
    prompt = ApprovalPrompt(
        "Permission required: edit_file",
        tool_name="edit_file",
        target="sample.txt",
        reason="workspace mutation requires approval",
        preview=ApprovalPreview(
            kind="diff", path="sample.txt", old="line 3\nline 4", new="line THREE\nline 4"
        ),
    )
    rows = lines(render_option_block(prompt, 0, width=70))
    assert rows[1] == " Edit file"
    assert rows[2] == " sample.txt (+1 -1)"
    assert any("-" in row and "line 3" in row for row in rows)
    assert any("+" in row and "line THREE" in row for row in rows)
    assert " Allow this edit?" in rows


def test_unified_diff_preview_and_write_preview_titles():
    patch = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    edit = ApprovalPrompt(
        "p",
        tool_name="edit_file",
        target="x.py",
        preview=ApprovalPreview(kind="diff", path="x.py", patch=patch),
    )
    rows = lines(render_option_block(edit, 0, width=60))
    assert " x.py (+1 -1)" in rows
    write = ApprovalPrompt(
        "p",
        tool_name="write_file",
        target="new.txt",
        preview=ApprovalPreview(kind="diff", path="new.txt", old="", new="a\nb\n"),
    )
    rows = lines(render_option_block(write, 0, width=60))
    assert rows[1] == " Write file"
    assert " new.txt (+2 -0)" in rows
    assert " Allow writing this file?" in rows


def test_long_previews_fold_but_options_always_fit_the_row_budget():
    new = "\n".join(f"row {i}" for i in range(200))
    prompt = ApprovalPrompt(
        "p",
        tool_name="write_file",
        target="big.txt",
        preview=ApprovalPreview(kind="diff", path="big.txt", old="", new=new),
        rule="big.txt",
    )
    block = render_option_block(prompt, 0, width=60, max_rows=16)
    rows = lines(block)
    assert len(rows) <= 16
    assert any("(ctrl+o)" in row for row in rows)
    assert rows[-1] == f" {APPROVAL_HINT}"
    assert any(row.startswith(" › 1. Yes, once") for row in rows)
    assert any("No, and tell Koder" in row for row in rows)
    long_command = " && ".join(f"step{i}" for i in range(80))
    block = render_option_block(
        shell_prompt(target=long_command, preview=ApprovalPreview("command", long_command)),
        0,
        width=40,
        max_rows=12,
    )
    rows = lines(block)
    assert len(rows) <= 12
    assert rows[2].startswith(" $ step0")
    assert any("(ctrl+o)" in row for row in rows)
    assert all(cell_len(row) <= 40 for row in rows)


def test_short_terminal_sheds_optional_rows_before_options_or_the_command():
    command = "touch model-tool-created.txt"
    prompt = shell_prompt(
        target=command,
        reason="command may mutate filesystem or execute code",
        preview=ApprovalPreview("command", command),
        rule=command,
    )
    full = lines(render_option_block(prompt, 0, width=60))
    assert any(row.startswith(" Reason:") for row in full)
    rows = lines(render_option_block(prompt, 2, width=60, max_rows=7))
    assert len(rows) == 7
    assert rows[1] == " Run shell command"
    assert rows[2] == f" $ {command}"
    assert rows[-1] == f" {APPROVAL_HINT}"
    assert rows[-2].startswith(" › 3. No, and tell Koder")
    assert not any(row.startswith(" Reason:") for row in rows)
    # With room, nothing optional is dropped.
    assert lines(render_option_block(prompt, 0, width=60, max_rows=len(full))) == full


def test_short_terminal_keeps_the_diff_path_and_stats_over_the_preview():
    old = "\n".join(f"line {i}" for i in range(1, 11)) + "\n"
    prompt = ApprovalPrompt(
        "p",
        tool_name="edit_file",
        target="sample.txt",
        reason="edit requires approval",
        preview=ApprovalPreview(
            kind="diff", path="sample.txt", old=old, new=old.replace("line 3", "a\nb")
        ),
        rule="sample.txt",
    )
    for max_rows in (7, 8, 9):
        rows = lines(render_option_block(prompt, 0, width=60, max_rows=max_rows))
        assert len(rows) <= max_rows
        assert rows[1] == " Edit file"
        assert rows[2] == " sample.txt (+2 -1)"
        assert rows[-1] == f" {APPROVAL_HINT}"
        assert any("No, and tell Koder" in row for row in rows)


def test_hostile_text_is_inert_in_the_block_and_the_record():
    hostile = "ok\x1b[2K\rfake‮"
    prompt = shell_prompt(
        target=hostile, reason="why\x1b[31m", preview=ApprovalPreview("command", hostile)
    )
    block = render_option_block(prompt, 0, width=80)
    assert "\x1b" not in block.plain and "\r" not in block.plain
    assert "‮" not in block.plain
    record = decision_record(prompt, "y")
    assert "\x1b" not in record.plain and "\r" not in record.plain


def test_decision_records_state_the_outcome_in_one_line(color_terminal):
    prompt = shell_prompt(rule="echo hello:*")
    allowed = decision_record(prompt, "y")
    assert allowed.plain == f"✔ Allowed once: run_shell {COMMAND}"
    always = decision_record(prompt, "a")
    assert always.plain == "✔ Always allowed: run_shell(echo hello:*)"
    denied = decision_record(prompt, "")
    assert denied.plain == f"✗ Denied: run_shell {COMMAND}"
    assert decision_record(shell_prompt(), "a").plain.startswith("✗ Denied")
    assert allowed.no_wrap and "\n" not in allowed.plain
    success, error = theme.rich_style("success"), theme.rich_style("error")
    assert any(span.style == success for span in allowed.spans if span.start == 0)
    assert any(span.style == error for span in denied.spans if span.start == 0)


def test_questions_reuse_the_same_option_list():
    prompt = choice_prompt(
        "color *: ", question="color *", choices=[("red", "red"), ("blue", "blue")]
    )
    assert isinstance(prompt, OptionPrompt)
    rows = lines(render_option_block(prompt, 1, width=50))
    assert rows[0] == "─" * 50
    assert rows[1] == " color *"
    assert rows[2] == "   1. red"
    assert rows[3] == " › 2. blue"
    assert rows[4] == " ↑↓ select · enter confirm · esc cancel"
    confirm = confirm_prompt("Submit this response? [y/n]: ", question="Submit this response?")
    rows = lines(render_option_block(confirm, 0, width=50))
    assert " › 1. Yes (y)" in rows and "   2. No (n)" in rows


# -- §13.2 session approvals ---------------------------------------------------


def test_session_choice_sits_between_once_and_always_with_the_same_scope():
    prompt = shell_prompt(rule="npm test:*", session=True)
    assert [c.value for c in prompt.choices] == ["y", "s", "a", "n"]
    assert [c.verdict for c in prompt.choices] == ["allow", "session", "always", "deny"]
    assert prompt.choices[1].label == "Yes, for this session: `run_shell(npm test:*)`"
    assert prompt.choices[1].shortcut == "s"
    assert prompt.index_for_key("s") == 1
    assert prompt.index_for_key("S") == 1
    assert prompt.index_for_key("2") == 1
    assert prompt.index_for_key("4") == 3
    assert prompt.verdict_for("s") == "session"


def test_session_choice_needs_both_a_scope_and_a_session():
    no_scope = shell_prompt(rule=None, session=True)
    assert [c.value for c in no_scope.choices] == ["y", "n"]
    assert no_scope.index_for_key("s") is None
    assert no_scope.verdict_for("s") == "deny"
    no_session = shell_prompt(rule="npm test:*")
    assert [c.value for c in no_session.choices] == ["y", "a", "n"]
    assert no_session.verdict_for("s") == "deny"


def test_session_choice_appears_in_the_plain_fallback_and_block():
    from koder_agent.ui.panels.approvals import approval_prompt

    prompt = approval_prompt(
        tool_name="run_shell",
        target="npm test",
        preview=ApprovalPreview(kind="command", text="npm test"),
        rule="npm test:*",
        session=True,
    )
    assert "2. Yes, for this session: `run_shell(npm test:*)` (s)" in str(prompt)
    assert "3. Yes, always for `run_shell(npm test:*)` (a)" in str(prompt)
    block = lines(render_option_block(prompt, 1, width=100))
    assert any(row.strip().startswith("› 2. Yes, for this session") for row in block)


def test_session_decision_record_names_the_rule():
    prompt = shell_prompt(rule="npm test:*", session=True)
    record = decision_record(prompt, "s")
    assert record.plain == "✔ Allowed for this session: run_shell(npm test:*)"
    # Without an offered session choice the same answer is a denial record.
    assert decision_record(shell_prompt(rule="npm test:*"), "s").plain.startswith("✗ Denied")
    assert decision_record(prompt, "").plain.startswith("✗ Denied")


def test_option_key_table_includes_s():
    from types import SimpleNamespace

    from koder_agent.ui.panels.approvals import option_key_bindings

    kb = option_key_bindings(SimpleNamespace())
    keys = {binding.keys[0] for binding in kb.bindings}
    assert {"s", "S"} <= keys


# -- §13.3: requests routed from subagents ------------------------------------------


def test_child_request_names_the_agent_under_the_title():
    from koder_agent.ui.panels.approvals import APPROVAL_AGENT_HINT, approval_prompt

    prompt = approval_prompt(
        tool_name="run_shell",
        target=COMMAND,
        preview=ApprovalPreview(kind="command", text=COMMAND),
        rule="echo hello:*",
        session=True,
        requester="explorer",
        foreground_agent=True,
    )
    assert "Requested by agent: explorer" in prompt
    # Options match the main session's.
    assert [c.value for c in prompt.choices] == ["y", "s", "a", "n"]
    assert prompt.hint == APPROVAL_AGENT_HINT
    rows = lines(render_option_block(prompt, 0, width=80))
    assert rows[1].strip() == "Run shell command"
    assert rows[2].strip() == "Requested by agent: explorer"
    assert rows[-1].strip() == APPROVAL_AGENT_HINT


def test_background_child_keeps_the_plain_hint_and_main_requests_show_no_requester():
    background = shell_prompt(requester="worker · background")
    assert background.hint == APPROVAL_HINT
    assert (
        "Requested by agent: worker · background"
        in render_option_block(background, 0, width=80).plain
    )
    main = shell_prompt()
    assert main.requester == "" and not main.foreground_agent
    assert "Requested by agent" not in render_option_block(main, 0, width=80).plain
    # A foreground flag without a requester means nothing.
    assert not shell_prompt(foreground_agent=True).foreground_agent


def test_requester_row_survives_a_short_terminal():
    prompt = shell_prompt(requester="explorer", foreground_agent=True)
    rows = lines(render_option_block(prompt, 0, width=60, max_rows=7))
    assert len(rows) <= 7
    # Question and reason give way; who asks does not.
    assert not any("Reason:" in row or "Allow this command?" in row for row in rows)
    assert any("Requested by agent: explorer" in row for row in rows)
    assert any("Yes, once" in row for row in rows)


def test_hostile_requester_text_is_inert():
    prompt = shell_prompt(requester="evil\x1b[2J\nrow")
    text = render_option_block(prompt, 0, width=80).plain
    assert "\x1b" not in text
    assert "evil" in text


def test_child_decision_records_name_the_agent_up_front():
    prompt = shell_prompt(rule="echo hello:*", requester="explorer")
    assert decision_record(prompt, "y").plain.startswith("✔ Allowed once for agent explorer: ")
    assert decision_record(prompt, "n").plain.startswith("✗ Denied for agent explorer: ")
    assert decision_record(prompt, "").plain.startswith("✗ Denied for agent explorer: ")
    assert decision_record(prompt, "a").plain == (
        "✔ Always allowed for agent explorer: run_shell(echo hello:*)"
    )
