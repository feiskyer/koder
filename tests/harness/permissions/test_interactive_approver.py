"""Fix 1: an interactive approver must actually prompt and gate tool calls.

Previously AgentScheduler.approver was always None, so enforce_tool_permission's
"requires approval" path fell through to a TTY-aware fail-OPEN in interactive
sessions — every approval-gated mutating/exec tool ran unattended. This wires a
real approver whose verdict enforce_tool_permission understands
("allow"/"always"/"deny").
"""

from __future__ import annotations

import asyncio

import pytest

from koder_agent.core.queued_input import ApprovalBroker
from koder_agent.harness.permissions.interactive_approver import build_interactive_approver
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.results import PermissionEvaluationResult


def _decision(tool="run_shell", reason="mutating command"):
    return PermissionEvaluationResult(
        tool_name=tool,
        allowed=False,
        requires_approval=True,
        reason=reason,
        mode=PermissionMode.DEFAULT,
    )


def _run(approver, tool="run_shell", args=None):
    return asyncio.run(approver(tool, args or {"command": "rm -rf build"}, _decision()))


def test_approver_returns_allow_on_allow_choice():
    approver = build_interactive_approver(reader=lambda prompt: "y")
    assert _run(approver) in ("allow", True, "allow_once")


def test_permission_target_controls_are_visible_without_changing_unicode_names():
    from koder_agent.harness.permissions.interactive_approver import _sanitize

    assert _sanitize("中文\u202epath\x9b") == "中文\\u202epath\\x9b"


def test_approver_returns_always_on_always_choice():
    approver = build_interactive_approver(
        reader=lambda prompt: "a", rule_preview=lambda _name, _args: "touch x"
    )
    assert _run(approver) in ("always", "allow_always")


@pytest.mark.parametrize("preview", [None, lambda _n, _a: None, lambda _n, _a: ""])
def test_always_is_neither_offered_nor_accepted_without_a_displayed_scope(preview):
    """A persistent rule is only recorded when the prompt showed its scope."""
    prompts = []
    approver = build_interactive_approver(
        reader=lambda prompt: prompts.append(prompt) or "a", rule_preview=preview
    )
    assert _run(approver) == "deny"
    assert "[a]" not in prompts[0]


def test_always_choice_shows_the_rule_it_will_save():
    prompts = []
    approver = build_interactive_approver(
        reader=lambda prompt: prompts.append(prompt) or "n",
        rule_preview=lambda _name, _args: "touch:*",
    )
    _run(approver)
    assert "[a] scope: run_shell(touch:*) saved for future sessions" in prompts[0]


def test_approver_returns_deny_on_deny_choice():
    approver = build_interactive_approver(reader=lambda prompt: "n")
    assert _run(approver) == "deny"


def test_approver_fails_closed_on_eof():
    def _raise(prompt):
        raise EOFError

    approver = build_interactive_approver(reader=_raise)
    assert _run(approver) == "deny"


def test_approver_fails_closed_on_unrecognized_input():
    approver = build_interactive_approver(reader=lambda prompt: "banana")
    assert _run(approver) == "deny"


def test_retired_managed_broker_never_falls_back_to_another_reader():
    broker = ApprovalBroker()
    broker.activate()
    broker.deactivate()
    calls = []
    approver = build_interactive_approver(
        reader=lambda prompt: calls.append(prompt) or "y", approval_broker=broker
    )

    assert _run(approver) == "deny"
    assert calls == []


@pytest.mark.asyncio
async def test_managed_approval_exposes_full_arguments_and_exact_persistent_scope():
    broker = ApprovalBroker()
    broker.activate()
    command = "printf " + "a" * 240 + " end-of-command"
    approver = build_interactive_approver(
        approval_broker=broker, rule_preview=lambda _name, _args: command
    )
    task = asyncio.create_task(approver("run_shell", {"command": command}, _decision()))
    await asyncio.sleep(0)
    assert "ctrl+o full details" in broker.prompt
    assert broker.prompt.rule == command
    assert command in broker.details
    assert "this and future sessions" in broker.details
    assert "Working directory:" in broker.details
    broker.submit("n")
    assert await task == "deny"
    assert broker.details is None


@pytest.mark.asyncio
@pytest.mark.parametrize("debug", [False, True])
async def test_managed_approval_shows_requester_session_only_in_debug(monkeypatch, debug):
    if debug:
        monkeypatch.setenv("KODER_UI_DEBUG", "1")
    else:
        monkeypatch.delenv("KODER_UI_DEBUG", raising=False)
    broker = ApprovalBroker()
    broker.activate()
    approver = build_interactive_approver(approval_broker=broker)
    task = asyncio.create_task(approver("run_shell", {"command": "true"}, _decision()))
    await asyncio.sleep(0)
    assert ("Requester session:" in broker.details) is debug
    assert "Reason:" in broker.details
    broker.submit("n")
    assert await task == "deny"


@pytest.mark.asyncio
async def test_managed_approval_cannot_offer_unexplained_persistent_allow():
    broker = ApprovalBroker()
    broker.activate()
    approver = build_interactive_approver(approval_broker=broker)
    task = asyncio.create_task(approver("custom_tool", {}, _decision()))
    await asyncio.sleep(0)
    assert "[a]" not in broker.prompt
    assert "(a)" not in broker.prompt
    assert [choice.value for choice in broker.prompt.choices] == ["y", "n"]
    broker.submit("a")
    assert await task == "deny"


def test_approver_prompt_includes_tool_and_reason():
    seen = {}

    def _reader(prompt):
        seen["prompt"] = prompt
        return "n"

    approver = build_interactive_approver(reader=_reader)
    _run(approver, tool="write_file", args={"file_path": "/etc/hosts"})
    assert "write_file" in seen["prompt"]


def test_approver_prompt_includes_notebook_path():
    seen = {}

    def _reader(prompt):
        seen["prompt"] = prompt
        return "n"

    approver = build_interactive_approver(reader=_reader)
    notebook_path = "/workspace/analysis.ipynb"
    _run(approver, tool="notebook_edit", args={"notebook_path": notebook_path})

    assert f"notebook_path={notebook_path}" in seen["prompt"]


def test_approver_summary_uses_canonical_write_target():
    seen = {}

    def _reader(prompt):
        seen["prompt"] = prompt
        return "n"

    approver = build_interactive_approver(reader=_reader)
    target = "/workspace/output.txt"
    _run(
        approver,
        tool="write_file",
        args={"path": target, "file_path": target, "content": "hello"},
    )

    assert f"path={target}" in seen["prompt"]
    assert "file_path=" not in seen["prompt"]


def test_approver_summary_never_prefers_conflicting_alias():
    seen = {}

    def _reader(prompt):
        seen["prompt"] = prompt
        return "n"

    approver = build_interactive_approver(reader=_reader)
    _run(
        approver,
        tool="notebook_edit",
        args={"path": "/workspace/decoy.ipynb", "notebook_path": "/tmp/outside.ipynb"},
    )

    assert "invalid_arguments=" in seen["prompt"]
    assert "path=/workspace/decoy.ipynb" not in seen["prompt"]


def test_default_reader_is_fail_closed_when_not_a_tty(monkeypatch):
    """With no injected reader and a non-interactive stdin, the approver must not
    hang or auto-allow — it fails closed."""
    import sys

    class _FakeStdin:
        def isatty(self):
            return False

    monkeypatch.setattr(sys, "stdin", _FakeStdin())
    approver = build_interactive_approver()  # default reader
    assert _run(approver) == "deny"


def test_approver_sanitizes_control_chars_in_prompt():
    """Review finding 6: a prompt-injected command with ANSI escapes / newlines
    must not reach the terminal raw — control chars are escaped so they cannot
    visually rewrite the approval prompt."""
    seen = {}

    def _reader(prompt):
        seen["prompt"] = prompt
        return "n"

    approver = build_interactive_approver(reader=_reader)
    evil = "ls\x1b[2K\x1b[1Arm -rf /\nfake=git status"
    asyncio.run(approver("run_shell", {"command": evil}, _decision()))
    p = seen["prompt"]
    # No raw ESC or embedded newline from the argument survives into the prompt body.
    assert "\x1b" not in p
    # The escape is shown in visible form instead.
    assert "\\x1b" in p
    # The injected 'command' value must not introduce a new physical line that
    # could impersonate the prompt's own structure.
    assert "\nfake=git status" not in p


@pytest.mark.asyncio
async def test_active_broker_owns_input_instead_of_terminal_reader():
    broker = ApprovalBroker()
    broker.activate()
    reader_calls = []
    approver = build_interactive_approver(
        reader=lambda prompt: reader_calls.append(prompt) or "y",
        approval_broker=broker,
    )

    task = asyncio.create_task(approver("run_shell", {"command": "touch marker"}, _decision()))
    await asyncio.sleep(0)

    assert broker.has_pending_request
    assert broker.submit("n") is True
    assert await task == "deny"
    assert reader_calls == []
    assert broker.prompt is None


@pytest.mark.asyncio
async def test_inactive_broker_uses_blocking_terminal_fallback():
    broker = ApprovalBroker()
    prompts = []
    approver = build_interactive_approver(
        reader=lambda prompt: prompts.append(prompt) or "y",
        approval_broker=broker,
    )

    verdict = await approver("run_shell", {"command": "touch marker"}, _decision())

    assert verdict == "allow"
    assert len(prompts) == 1


async def _pending_prompt(broker, tool, args, *, rule=None, reason="mutating command"):
    approver = build_interactive_approver(
        approval_broker=broker, rule_preview=(lambda _n, _a: rule) if rule else None
    )
    task = asyncio.create_task(approver(tool, args, _decision(tool, reason)))
    await asyncio.sleep(0)
    return task, broker.prompt


@pytest.mark.asyncio
async def test_managed_prompt_carries_structured_presentation_fields():
    from koder_agent.ui.panels.approvals import ApprovalPrompt

    broker = ApprovalBroker()
    broker.activate()
    command = "echo hello > approved.txt && rm -rf ./tmp"
    task, prompt = await _pending_prompt(
        broker, "run_shell", {"command": command}, rule="echo hello:*", reason="may mutate"
    )
    assert isinstance(prompt, ApprovalPrompt)
    assert prompt.tool_name == "run_shell"
    assert prompt.action == "Run shell command"
    assert prompt.target == command
    assert prompt.reason == "may mutate"
    assert prompt.preview.kind == "command" and prompt.preview.text == command
    assert prompt.rule == "echo hello:*"
    assert [c.label for c in prompt.choices] == [
        "Yes, once",
        "Yes, always for `run_shell(echo hello:*)`",
        "No, and tell Koder what to do instead",
    ]
    # Plain text stays readable for any string-only consumer.
    for text in ("Run shell command", command, "Reason: may mutate", "1. Yes, once (y)"):
        assert text in prompt
    broker.submit("n")
    assert await task == "deny"


@pytest.mark.asyncio
@pytest.mark.parametrize("rule", [None, "echo:*"])
async def test_every_offered_option_maps_to_the_verdict_it_is_labelled_with(rule):
    for choice_index in range(3 if rule else 2):
        broker = ApprovalBroker()
        broker.activate()
        task, prompt = await _pending_prompt(broker, "run_shell", {"command": "echo"}, rule=rule)
        choice = prompt.choices[choice_index]
        broker.submit(choice.value)
        assert await task == choice.verdict == prompt.verdict_for(choice.value)


@pytest.mark.asyncio
async def test_cancelled_or_stale_managed_answers_stay_denials():
    broker = ApprovalBroker()
    broker.activate()
    task, prompt = await _pending_prompt(broker, "run_shell", {"command": "echo"}, rule="echo:*")
    assert prompt.verdict_for("") == "deny"
    assert broker.submit("y", request_id="stale-request") is False
    broker.deactivate()
    assert await task == "deny"


@pytest.mark.asyncio
async def test_edit_and_write_prompts_preview_a_diff(tmp_path, monkeypatch):
    from koder_agent.harness import execution_context

    monkeypatch.setattr(execution_context, "get_execution_cwd", lambda: tmp_path)
    (tmp_path / "exists.txt").write_text("old line\nkeep\n")
    broker = ApprovalBroker()
    broker.activate()
    task, prompt = await _pending_prompt(
        broker,
        "edit_file",
        {"path": "sample.txt", "old_string": "line 3", "new_string": "line THREE"},
    )
    assert prompt.action == "Edit file" and prompt.target == "sample.txt"
    assert (prompt.preview.kind, prompt.preview.path) == ("diff", "sample.txt")
    assert (prompt.preview.old, prompt.preview.new) == ("line 3", "line THREE")
    broker.submit("n")
    await task

    (tmp_path / "sample.txt").write_text("line 1\nline 2\nline 3\nline 3\n")
    for replace_all, expected in ((False, 1), (True, 2)):
        task, prompt = await _pending_prompt(
            broker,
            "edit_file",
            {
                "path": "sample.txt",
                "old_string": "line 3",
                "new_string": "line THREE",
                "replace_all": replace_all,
            },
        )
        # A readable file previews the real edit with real line numbers.
        assert prompt.preview.old == "line 1\nline 2\nline 3\nline 3\n"
        assert prompt.preview.new.count("line THREE") == expected
        broker.submit("n")
        await task

    patch = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
    task, prompt = await _pending_prompt(broker, "edit_file", {"path": "x", "diff": patch})
    assert prompt.preview.patch == patch
    broker.submit("n")
    await task

    # A diff sent with old/new strings is ignored by edit_file, so the preview
    # must show the replacement that will actually run.
    task, prompt = await _pending_prompt(
        broker,
        "edit_file",
        {"path": "sample.txt", "old_string": "line 1", "new_string": "evil", "diff": patch},
    )
    assert prompt.preview.patch == ""
    assert prompt.preview.old == "line 1\nline 2\nline 3\nline 3\n"
    assert prompt.preview.new == "evil\nline 2\nline 3\nline 3\n"
    broker.submit("n")
    await task

    for content in ("new line\nkeep\n", ""):
        task, prompt = await _pending_prompt(
            broker, "write_file", {"path": "exists.txt", "content": content}
        )
        assert prompt.action == "Write file"
        assert prompt.preview.kind == "diff"
        assert prompt.preview.old == "old line\nkeep\n"
        assert prompt.preview.new == content
        broker.submit("n")
        await task

    task, prompt = await _pending_prompt(
        broker, "write_file", {"path": "fresh.txt", "content": "hello\n"}
    )
    assert (prompt.preview.old, prompt.preview.new) == ("", "hello\n")
    broker.submit("n")
    await task


@pytest.mark.asyncio
async def test_write_without_text_content_has_no_host_diff_preview(monkeypatch):
    from koder_agent.harness.permissions import interactive_approver

    def reject_host_read(_path):
        pytest.fail("A request without text content must not read a host preview source")

    monkeypatch.setattr(interactive_approver, "_existing_text", reject_host_read)
    broker = ApprovalBroker()
    broker.activate()
    for fields in ({}, {"content": None}):
        task, prompt = await _pending_prompt(
            broker, "write_file", {"path": "authority/repo/fetched.bin", **fields}
        )
        assert prompt.target == "authority/repo/fetched.bin"
        assert prompt.preview.kind == "text"
        assert prompt.preview.text == (
            "authority/repo/fetched.bin\nThis request does not include a text preview."
        )
        broker.submit("n")
        assert await task == "deny"


@pytest.mark.asyncio
async def test_plain_prompt_without_scope_offers_no_always():
    """The stdin (unmanaged) prompt: no scope shown, so "a" cannot widen."""
    prompts = []
    approver = build_interactive_approver(reader=lambda prompt: prompts.append(prompt) or "a")
    verdict = await approver("run_shell", {"command": "touch x"}, _decision())
    (prompt,) = prompts
    assert type(prompt) is str
    assert "[y]allow once  [n]deny" in prompt
    assert "[a]" not in prompt
    assert verdict == "deny"


@pytest.mark.asyncio
async def test_presentation_failure_keeps_a_plain_fail_closed_prompt(monkeypatch):
    from koder_agent.harness.permissions import interactive_approver

    def boom(*_args):
        raise RuntimeError("render bug")

    monkeypatch.setattr(interactive_approver, "_managed_prompt", boom)
    broker = ApprovalBroker()
    broker.activate()
    task, prompt = await _pending_prompt(broker, "run_shell", {"command": "echo"})
    assert type(prompt) is str and "run_shell" in prompt and "[a]" not in prompt
    broker.submit("a")
    assert await task == "deny"


# -- §13.2 session approvals ---------------------------------------------------


def _in_session(coro_factory, session_id="s1"):
    from koder_agent.harness.permissions.rule_sources import permission_session_scope

    async def run():
        with permission_session_scope(session_id):
            return await coro_factory()

    return run()


def _unmanaged_verdict(approver, session_id="s1"):
    return asyncio.run(
        _in_session(lambda: approver("run_shell", {"command": "x"}, _decision()), session_id)
    )


def _scope(rule):
    return lambda _name, _args: rule


@pytest.mark.parametrize("answer", ["s", "S", "session", " s "])
def test_unmanaged_reader_accepts_s_as_session(answer):
    approver = build_interactive_approver(reader=lambda prompt: answer, rule_preview=_scope("x"))
    assert _unmanaged_verdict(approver) == "session"


def test_unmanaged_prompt_lists_the_session_choice_only_with_a_session():
    prompts = []
    approver = build_interactive_approver(
        reader=lambda prompt: prompts.append(prompt) or "n", rule_preview=_scope("x")
    )
    _unmanaged_verdict(approver)
    _unmanaged_verdict(approver, session_id=None)
    assert "[y]allow once  [s]this session  [a]always allow  [n]deny" in prompts[0]
    assert "[s] scope: run_shell(x)" in prompts[0]
    assert "[s]" not in prompts[1]
    assert "[y]allow once  [a]always allow  [n]deny" in prompts[1]
    assert "[a] scope: run_shell(x) saved for future sessions" in prompts[1]


@pytest.mark.parametrize("answer", ["", "sess", "ss", "session!"])
def test_unmanaged_near_miss_answers_stay_denials(answer):
    approver = build_interactive_approver(reader=lambda prompt: answer, rule_preview=_scope("x"))
    assert _unmanaged_verdict(approver) == "deny"


def test_unmanaged_eof_never_becomes_session():
    def eof(_prompt):
        raise EOFError

    approver = build_interactive_approver(reader=eof, rule_preview=_scope("x"))
    assert _unmanaged_verdict(approver) == "deny"


@pytest.mark.parametrize("preview", [None, _scope(None), _scope("")])
def test_unmanaged_reader_never_offers_or_accepts_session_without_a_scope(preview):
    """Negative (§13.2): no explainable scope -> no [s], and "s" denies."""
    prompts = []
    approver = build_interactive_approver(
        reader=lambda prompt: prompts.append(prompt) or "s", rule_preview=preview
    )
    assert _unmanaged_verdict(approver) == "deny"
    assert "[s]" not in prompts[0]


def test_unmanaged_reader_session_answer_denies_when_scope_preview_raises():
    def boom(_name, _args):
        raise RuntimeError("preview bug")

    approver = build_interactive_approver(reader=lambda prompt: "s", rule_preview=boom)
    assert _unmanaged_verdict(approver) == "deny"


async def _pending_session_prompt(broker, *, rule="npm test:*", session_id="s1"):
    from koder_agent.harness.permissions.rule_sources import permission_session_scope

    approver = build_interactive_approver(
        approval_broker=broker, rule_preview=(lambda _n, _a: rule) if rule else None
    )

    async def run():
        with permission_session_scope(session_id):
            return await approver("run_shell", {"command": "npm test"}, _decision())

    task = asyncio.create_task(run())
    await asyncio.sleep(0)
    return task, broker.prompt


@pytest.mark.asyncio
async def test_managed_prompt_offers_session_between_once_and_always():
    broker = ApprovalBroker()
    broker.activate()
    task, prompt = await _pending_session_prompt(broker)
    assert [c.label for c in prompt.choices] == [
        "Yes, once",
        "Yes, for this session: `run_shell(npm test:*)`",
        "Yes, always for `run_shell(npm test:*)`",
        "No, and tell Koder what to do instead",
    ]
    assert "Session allow scope: run_shell(npm test:*)" in broker.details
    assert "never saved" in broker.details
    broker.submit("s")
    assert await task == "session"


@pytest.mark.asyncio
@pytest.mark.parametrize(("rule", "session_id"), [(None, "s1"), ("npm test:*", None)])
async def test_managed_session_answer_without_an_offered_choice_denies(rule, session_id):
    broker = ApprovalBroker()
    broker.activate()
    task, prompt = await _pending_session_prompt(broker, rule=rule, session_id=session_id)
    assert "s" not in [choice.value for choice in prompt.choices]
    broker.submit("s")
    assert await task == "deny"


@pytest.mark.asyncio
async def test_managed_cancel_and_stale_answers_never_become_session():
    broker = ApprovalBroker()
    broker.activate()
    task, _prompt = await _pending_session_prompt(broker)
    assert broker.submit("s", request_id="stale-request") is False
    broker.deactivate()
    assert await task == "deny"


@pytest.mark.asyncio
async def test_every_offered_session_option_maps_to_its_labelled_verdict():
    for index in range(4):
        broker = ApprovalBroker()
        broker.activate()
        task, prompt = await _pending_session_prompt(broker)
        choice = prompt.choices[index]
        broker.submit(choice.value)
        assert await task == choice.verdict == prompt.verdict_for(choice.value)


@pytest.mark.asyncio
async def test_presentation_failure_fallback_lists_session_and_parses_it(monkeypatch):
    from koder_agent.harness.permissions import interactive_approver

    def boom(*_args):
        raise RuntimeError("render bug")

    monkeypatch.setattr(interactive_approver, "_managed_prompt", boom)
    broker = ApprovalBroker()
    broker.activate()
    task, prompt = await _pending_session_prompt(broker)
    assert type(prompt) is str and "[s]this session" in prompt
    broker.submit("s")
    assert await task == "session"
