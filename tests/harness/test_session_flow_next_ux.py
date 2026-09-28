"""Next-renderer startup header, startup issues, /clear divider and exit summary (WP3)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from koder_agent.core.usage_tracker import UsageSummary
from koder_agent.harness import session_flow
from koder_agent.ui.segments import fragments_text, render_to_fragments


def _text(renderable, width=100):
    return fragments_text(render_to_fragments(renderable, width=width)).rstrip("\n")


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


def test_startup_header_is_two_lines_with_version_model_cwd_branch_and_mode(tmp_path):
    header = session_flow._startup_header(
        version="0.6.4",
        model="litellm/openai/gpt-5.6-sol",
        cwd=tmp_path / "koder",
        branch="main",
        permission_mode="default",
    )
    lines = _text(header).splitlines()
    assert lines == [
        "Koder v0.6.4 · gpt-5.6-sol · ~/koder (main)",
        "permission: default · /help for commands · ? for shortcuts",
    ]


def test_startup_header_shows_loading_for_unknown_fields(tmp_path):
    header = session_flow._startup_header(
        version="0.6.4", model=None, cwd=Path("/opt/x"), branch=None, permission_mode=None
    )
    lines = _text(header).splitlines()
    assert lines[0] == "Koder v0.6.4 · loading · /opt/x"
    assert lines[1].startswith("permission: loading ·")
    assert "[" not in _text(header)


def test_git_branch_reads_head_without_subprocess(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/feature/x\n")
    nested = repo / "a" / "b"
    nested.mkdir(parents=True)
    assert session_flow._git_branch(nested) == "feature/x"

    (repo / ".git" / "HEAD").write_text("0123456789abcdef0123456789abcdef01234567\n")
    assert session_flow._git_branch(repo) == "0123456"


def test_git_branch_follows_worktree_gitdir_file(tmp_path):
    gitdir = tmp_path / "main" / ".git" / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/tui-p6/wp3\n")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {gitdir}\n")
    assert session_flow._git_branch(worktree) == "tui-p6/wp3"
    assert session_flow._git_branch(tmp_path / "nowhere") is None


def test_startup_issue_line_collapses_to_one_line():
    assert session_flow._startup_issue_line([], 0) is None
    one = _text(session_flow._startup_issue_line(["Trust workspace: init"], 0))
    assert one == "⚠ 1 startup issue · /onboarding"
    many = _text(session_flow._startup_issue_line(["a", "b"], 2))
    assert many == "⚠ 4 startup issues · /mcp"
    assert "\n" not in many


def test_clear_divider_is_one_full_width_rule():
    text = _text(session_flow._clear_divider(), width=40)
    assert text.splitlines() == [text]
    assert "Cleared" in text and len(text) == 40
    assert "─" in text


def test_exit_summary_has_tokens_and_resume_command():
    summary = UsageSummary(
        request_count=3, input_tokens=55_100, output_tokens=1_100, total_cost=0.123
    )
    lines = session_flow._exit_summary_lines(summary, "2026-09-24T06:18:39.828")
    assert lines == [
        "Tokens: 55.1k in · 1.1k out · $0.12",
        "Resume: koder --resume 2026-09-24T06:18:39.828",
    ]


def test_exit_summary_hides_unknown_cost_and_shows_cache():
    summary = UsageSummary(
        request_count=1,
        input_tokens=900,
        output_tokens=12,
        cache_read_tokens=4_000,
        cost_unavailable=True,
    )
    lines = session_flow._exit_summary_lines(summary, "sid")
    assert lines[0] == "Tokens: 900 in · 12 out · 4k cached"
    assert "$" not in lines[0]


@pytest.mark.parametrize(
    ("cache_hit_rate", "expected"),
    [(1024 / 2468, "41% cached"), (0.0, "0% cached"), (0.004, "<1% cached")],
)
def test_exit_summary_reports_the_cache_hit_rate_when_known(cache_hit_rate, expected):
    summary = UsageSummary(
        request_count=2,
        input_tokens=2_468,
        output_tokens=642,
        cache_read_tokens=1_024,
        cache_hit_rate=cache_hit_rate,
        cost_unavailable=True,
    )
    lines = session_flow._exit_summary_lines(summary, "sid")
    # The share replaces the raw cached count; an unknown cost is never shown.
    assert lines[0] == f"Tokens: 2.5k in · 642 out · {expected}"


def test_exit_summary_marks_a_partial_cost_as_a_known_subtotal():
    summary = UsageSummary(
        request_count=1,
        input_tokens=1_000,
        output_tokens=10,
        total_cost=0.123,
        cost_completeness="partial",
    )
    assert session_flow._exit_summary_lines(summary, "sid")[0] == (
        "Tokens: 1k in · 10 out · $0.12+"
    )


def test_exit_summary_without_requests_only_offers_resume():
    lines = session_flow._exit_summary_lines(UsageSummary(), "sid")
    assert lines == ["Resume: koder --resume sid"]


@pytest.mark.asyncio
async def test_collect_exit_summary_is_empty_for_empty_session():
    class Session:
        session_id = "sid"

        def __init__(self, items):
            self.items = items

        async def get_items(self, limit=None):
            return self.items[:limit]

    tracker = SimpleNamespace(summary=lambda: UsageSummary(request_count=1, input_tokens=5))
    empty = SimpleNamespace(session=Session([]), usage_tracker=tracker)
    assert await session_flow._collect_exit_summary(empty) is None

    used = SimpleNamespace(
        session=Session([{"role": "user", "content": "hi"}]), usage_tracker=tracker
    )
    assert await session_flow._collect_exit_summary(used) == [
        "Tokens: 5 in · 0 out",
        "Resume: koder --resume sid",
    ]


@pytest.mark.asyncio
async def test_collect_exit_summary_never_raises():
    class Broken:
        session_id = "sid"

        async def get_items(self, limit=None):
            raise RuntimeError("db closed")

    assert await session_flow._collect_exit_summary(SimpleNamespace(session=Broken())) is None
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_real_session_flow_startup_presentation(monkeypatch, tmp_path, capsys):
    """Production wiring: header once and one startup issue line, no setup panel."""
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input

    import koder_agent.harness.onboarding as onboarding
    from koder_agent.core.interactive import InteractivePrompt
    from koder_agent.core.queued_input import QueuedInputManager
    from tests.harness.test_session_flow_stdin import (
        _FakeScheduler,
        _FakeSchedulerSession,
        _patch_session_flow,
    )
    from tests.ui.test_host import RecordingOutput, until

    monkeypatch.chdir(tmp_path)
    _patch_session_flow(monkeypatch, "", stdin_is_tty=True)
    monkeypatch.setenv("KODER_ENABLE_PROMPT_SUGGESTION", "0")
    monkeypatch.setattr(
        onboarding, "check_onboarding_state", lambda *_a, **_k: SimpleNamespace(completed=False)
    )
    monkeypatch.setattr(onboarding, "get_onboarding_steps", lambda _state: ["Trust workspace"])
    panels = []
    original_print = session_flow.print_reflowable

    def observed_print(output, renderable, **kwargs):
        panels.append(renderable)
        return original_print(output, renderable, **kwargs)

    monkeypatch.setattr(session_flow, "print_reflowable", observed_print)
    prompts = []

    def create_prompt(*args, **kwargs):
        kwargs["usage_tracker"] = None
        prompt = InteractivePrompt(*args, **kwargs)
        prompts.append(prompt)
        return prompt

    async def get_items(_self, limit=None):
        return []

    class Backend(_FakeScheduler):
        def __init__(self, **kwargs):
            for key in ("plugin_root", "agent_service", "queued_input"):
                kwargs.pop(key, None)
            super().__init__(**kwargs)
            self.queued_input = QueuedInputManager()
            self.usage_tracker = None

    monkeypatch.setattr(_FakeSchedulerSession, "get_items", get_items)
    monkeypatch.setattr("koder_agent.core.scheduler.AgentScheduler", Backend)
    monkeypatch.setattr("koder_agent.core.interactive.InteractivePrompt", create_prompt)
    monkeypatch.setattr(
        session_flow.HarnessInteractiveCommandHandler,
        "is_slash_command",
        lambda _self, text: text.startswith("/"),
        raising=False,
    )

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=RecordingOutput()):
            task = asyncio.create_task(
                session_flow.run_harness_session_flow(first_arg=None, argv=[])
            )
            await until(lambda: bool(prompts) or task.done(), timeout=10)
            assert not task.done(), task.exception() if task.done() else ""
            prompt = prompts[0]
            await until(
                lambda: (
                    prompt._terminal_host is not None
                    and prompt._terminal_host._input_waiter is not None
                ),
                timeout=10,
            )
            host = prompt._terminal_host

            def painted():
                return [fragments_text(host._fragments(s.key)) for s in host.state.sections]

            await until(lambda: any("startup issue" in text for text in painted()), timeout=10)
            texts = painted()
            # Before the composer mounts the header goes to scrollback directly;
            # with an early-mounted composer it is a host section. Never both.
            printed = capsys.readouterr().out
            assert printed.count("Koder v") + sum("Koder v" in text for text in texts) == 1
            assert sum("⚠ 1 startup issue · /onboarding" in text for text in texts) == 1
            assert not any(type(p).__name__ == "Panel" for p in panels)
            assert not any("Setup Recommended" in text for text in texts)
            pipe.send_text("exit\r")
            assert await asyncio.wait_for(task, 10) == 0


def test_startup_header_uses_logical_cwd_spelling(tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.chdir(link)
    monkeypatch.setenv("PWD", str(link))
    printed = []
    monkeypatch.setattr(session_flow, "print_reflowable", lambda _out, item: printed.append(item))
    monkeypatch.setattr(session_flow, "get_model_name", lambda: "litellm/openai/koder-fixture")
    session_flow._print_startup_header(None, SimpleNamespace(mode=SimpleNamespace(value="plan")))
    first = _text(printed[0]).splitlines()[0]
    assert first.endswith("· koder-fixture · ~/link")


def test_unsent_queue_line_counts_held_items_left_at_exit():
    from koder_agent.core.queued_input import QueuedInputManager

    queue = QueuedInputManager()
    assert session_flow._unsent_queue_line(SimpleNamespace(queued_input=queue)) is None
    queue.enqueue("first follow-up")
    queue.enqueue("second follow-up")
    queue.hold_pending()  # a cancelled/failed turn keeps them held
    assert queue.has_held()
    line = session_flow._unsent_queue_line(SimpleNamespace(queued_input=queue))
    assert line == "2 queued messages not sent"
    queue.release_held()
    assert queue.claim_next_turn() == ("first follow-up", "second follow-up")
    queue.enqueue("only one")
    queue.hold_pending()
    assert session_flow._unsent_queue_line(SimpleNamespace(queued_input=queue)) == (
        "1 queued message not sent"
    )
    # Never raises on schedulers without a queue.
    assert session_flow._unsent_queue_line(SimpleNamespace()) is None
