from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytest_asyncio

from koder_agent.core.status_line import StatusLine
from koder_agent.harness.statusline_settings import StatusLineConfig
from koder_agent.utils.model_info import DEFAULT_CONTEXT_WINDOW


class _UsageTracker:
    def __init__(self):
        self.model = "gpt-5.4"
        self.session_usage = type(
            "_Usage",
            (),
            {
                "request_count": 1,
                "input_tokens": 12,
                "output_tokens": 8,
                "total_cost": 0.01,
                "last_input_tokens": 12,
                "last_output_tokens": 8,
                "current_context_tokens": 40,
            },
        )()


@pytest.fixture(autouse=True)
def _synthetic_statusline_config(monkeypatch):
    """Never discover or execute a developer's configured status command."""
    monkeypatch.setattr("koder_agent.core.status_line.resolve_statusline_config", lambda _cwd: None)


@pytest_asyncio.fixture
async def command_status(monkeypatch):
    config = {"value": StatusLineConfig(command="synthetic-status", padding=2)}
    monkeypatch.setattr(
        "koder_agent.core.status_line.resolve_statusline_config", lambda _cwd: config["value"]
    )
    monkeypatch.setattr(
        "koder_agent.core.status_line.get_configured_context_window", lambda _model: 128000
    )
    status = StatusLine(_UsageTracker(), "snapshot-session")
    try:
        yield status, config
    finally:
        await status.aclose()


def _rendered(status):
    return "".join(text for _, text in status.get_formatted_text())


async def _wait_for_thread(event):
    assert await asyncio.to_thread(event.wait, 3), "worker did not reach the expected boundary"


def _observe_idle(status, monkeypatch):
    """Observe completion without sleeps or requiring a successful publication."""
    idle = threading.Event()
    wait = status._command_ready.wait

    def observed_wait(timeout=None):
        idle.set()
        return wait(timeout)

    monkeypatch.setattr(status._command_ready, "wait", observed_wait)
    return idle


@pytest.mark.parametrize("source", ["environment", "config"])
def test_custom_model_context_override_in_both_status_paths(source, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("KODER_CONTEXT_WINDOW", raising=False)
    monkeypatch.setattr(
        "koder_agent.utils.client.get_config",
        lambda: SimpleNamespace(
            model=SimpleNamespace(context_window=128000 if source == "config" else None)
        ),
    )
    if source == "environment":
        monkeypatch.setenv("KODER_CONTEXT_WINDOW", "128000")
    _wide_terminal(monkeypatch)
    tracker = _UsageTracker()
    tracker.model = "litellm/openai/koder-fixture"
    tracker.session_usage.current_context_tokens = 64000
    status = StatusLine(tracker, "custom-context")

    rendered = "".join(text for _, text in status.get_formatted_text())
    assert "50% context" in rendered
    payload = status._build_statusline_payload()
    assert payload["context_window"]["context_window_size"] == 128000
    assert payload["context_window"]["used_percentage"] == 50.0


def test_unknown_model_without_context_override_uses_the_default_window(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("KODER_CONTEXT_WINDOW", raising=False)
    monkeypatch.setattr(
        "koder_agent.utils.client.get_config",
        lambda: SimpleNamespace(model=SimpleNamespace(context_window=None)),
    )
    tracker = _UsageTracker()
    tracker.model = "litellm/openai/koder-fixture"
    status = StatusLine(tracker, "unknown-context")
    # The footer stays visible and measures context against the 256K default.
    assert status.get_formatted_text()
    payload = status._build_statusline_payload()
    assert payload["context_window"]["context_window_size"] == DEFAULT_CONTEXT_WINDOW


def test_status_model_refreshes_without_losing_session_usage(tmp_path, monkeypatch):
    from koder_agent.core.usage_tracker import UsageTracker

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KODER_CONTEXT_WINDOW", "128000")
    active_model = "gpt-4.1"
    monkeypatch.setattr("koder_agent.core.usage_tracker.get_model_name", lambda: active_model)
    _wide_terminal(monkeypatch)
    tracker = UsageTracker()
    tracker.session_usage.total_cost = 0.42
    tracker.session_usage.input_tokens = 1000
    status = StatusLine(tracker, "switch-model")
    assert "gpt-4.1" in "".join(text for _, text in status.get_formatted_text())

    active_model = "litellm/openai/koder-fixture"
    rendered = "".join(text for _, text in status.get_formatted_text())
    assert "koder-fixture" in rendered
    assert "gpt-4.1" not in rendered
    assert "~$0.42" in rendered
    assert status._build_statusline_payload()["model"]["id"] == active_model
    assert tracker.session_usage.input_tokens == 1000


def test_mixed_unpriced_usage_is_marked_in_default_and_custom_status(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KODER_CONTEXT_WINDOW", "128000")
    tracker = _make_tracker(total_cost=0.42, input_tokens=1000, cost_unavailable=True)
    status = StatusLine(tracker, "mixed-pricing")
    # Unknown pricing is hidden rather than rendered as a cryptic "$?".
    assert status._format_cost_segment() is None
    payload = status._build_statusline_payload()
    assert payload["cost"]["total_cost_usd"] == 0.42
    assert payload["cost"]["cost_unavailable"] is True


@pytest.mark.asyncio
async def test_status_line_uses_configured_command_output(command_status, monkeypatch):
    status, _ = command_status
    run = Mock(return_value="\x1b[32mcustom:gpt-5.4\x1b[0m\n\n second line \n")
    monkeypatch.setattr(status, "_run_configured_command", run)
    changed = asyncio.Event()
    callback_threads = []

    def invalidate():
        callback_threads.append(threading.get_ident())
        changed.set()

    status.on_change(invalidate)
    status.get_formatted_text()
    await asyncio.wait_for(changed.wait(), 3)
    fragments = status.get_formatted_text()
    rendered = "".join(fragment for _, fragment in fragments)

    assert rendered == "  custom:gpt-5.4 | second line"
    assert any("ansigreen" in style for style, _ in fragments)
    assert "Model:" not in rendered
    assert callback_threads == [threading.get_ident()]
    run.assert_called_once()
    command, payload = run.call_args.args
    assert command == "synthetic-status"
    assert payload["session_id"] == "snapshot-session"
    assert payload["model"] == {"id": "gpt-5.4", "display_name": "gpt-5.4"}
    assert payload["context_window"]["context_window_size"] == 128000
    changed.clear()
    status.set_notice("working")
    await asyncio.wait_for(changed.wait(), 3)
    assert _rendered(status) == "  custom:gpt-5.4 | second line | Notice: working"
    run.assert_called_once()


@pytest.mark.asyncio
async def test_first_render_does_not_wait_for_command(command_status, monkeypatch):
    status, _ = command_status
    started = threading.Event()
    release = threading.Event()
    changed = asyncio.Event()
    worker_threads = []

    def run(_command, _payload):
        worker_threads.append(threading.get_ident())
        started.set()
        assert release.wait(3)
        return "completed"

    monkeypatch.setattr(status, "_run_configured_command", run)
    status.on_change(changed.set)
    try:
        before = time.monotonic()
        assert "completed" not in _rendered(status)
        assert time.monotonic() - before < 0.5
        await _wait_for_thread(started)
        assert not release.is_set()
        assert worker_threads != [threading.get_ident()]
        release.set()
        await asyncio.wait_for(changed.wait(), 3)
        assert _rendered(status) == "  completed"
    finally:
        release.set()


@pytest.mark.asyncio
async def test_concurrent_repaints_share_one_worker(command_status, monkeypatch):
    status, _ = command_status
    started = threading.Event()
    release = threading.Event()
    changed = asyncio.Event()

    def blocked_run(_command, _payload):
        started.set()
        assert release.wait(3)
        return "one result"

    run = Mock(side_effect=blocked_run)
    monkeypatch.setattr(status, "_run_configured_command", run)
    status.on_change(changed.set)
    try:
        status.get_formatted_text()
        await _wait_for_thread(started)
        worker = status._command_thread
        await asyncio.wait_for(
            asyncio.gather(*(asyncio.to_thread(status.get_formatted_text) for _ in range(40))),
            2,
        )
        assert status._command_thread is worker
        assert worker.is_alive()
        run.assert_called_once()
        release.set()
        await asyncio.wait_for(changed.wait(), 3)
        assert _rendered(status) == "  one result"
        run.assert_called_once()
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_times_out", [False, True])
async def test_pending_refreshes_coalesce_to_latest_payload(
    command_status, monkeypatch, first_times_out
):
    status, _ = command_status
    started = threading.Event()
    release = threading.Event()
    changed = asyncio.Event()
    calls = []

    def run(command, payload):
        calls.append((threading.get_ident(), payload))
        if len(calls) == 1:
            started.set()
            assert release.wait(3)
            if first_times_out:
                raise subprocess.TimeoutExpired(command, 2)
            return "obsolete"
        return f"tokens:{payload['context_window']['total_input_tokens']}"

    monkeypatch.setattr(status, "_run_configured_command", run)
    status.on_change(changed.set)
    try:
        status.get_formatted_text()
        await _wait_for_thread(started)
        for tokens in range(100, 120):
            status.usage_tracker.session_usage.input_tokens = tokens
            status.get_formatted_text()
        assert len(calls) == 1
        release.set()
        await asyncio.wait_for(changed.wait(), 3)
        assert _rendered(status) == "  tokens:119"
        assert len(calls) == 2
        assert calls[0][0] == calls[1][0]
        assert calls[0][1]["context_window"]["total_input_tokens"] == 12
        assert calls[1][1]["context_window"]["total_input_tokens"] == 119
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["command", "session", "title", "command-aba", "session-aba"])
async def test_obsolete_command_or_session_cannot_publish(command_status, monkeypatch, change):
    status, config = command_status
    started = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]
    published = asyncio.Event()
    calls = []
    notifications = []

    def run(command, payload):
        index = len(calls)
        calls.append((command, payload))
        started[index].set()
        assert release[index].wait(3)
        return "obsolete" if index == 0 else "current"

    def invalidate():
        notifications.append(status._cached_command_output)
        if status._cached_command_output is not None:
            published.set()

    monkeypatch.setattr(status, "_run_configured_command", run)
    status.on_change(invalidate)
    try:
        status.get_formatted_text()
        await _wait_for_thread(started[0])
        if change.startswith("command"):
            config["value"] = StatusLineConfig("new-command", padding=2)
            status.get_formatted_text()
            if change == "command-aba":
                config["value"] = StatusLineConfig("synthetic-status", padding=2)
        elif change.startswith("session"):
            status.update_session("new-session")
            if change == "session-aba":
                status.update_session("snapshot-session")
        else:
            status.update_display_name("new title")
        status.get_formatted_text()
        release[0].set()
        await _wait_for_thread(started[1])
        assert status._cached_command_output is None
        assert "obsolete" not in _rendered(status)
        assert "obsolete" not in notifications
        release[1].set()
        await asyncio.wait_for(published.wait(), 3)
        assert _rendered(status) == "  current"
        assert "obsolete" not in notifications
        assert len(calls) == 2
        if change == "session":
            assert calls[1][1]["session_id"] == "new-session"
        elif change == "title":
            assert calls[1][1]["session_name"] == "new title"
    finally:
        for event in release:
            event.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["session", "title", "direct-session", "direct-title", "disabled"]
)
async def test_invalidated_work_cannot_publish_without_a_replacement(
    command_status, monkeypatch, change
):
    status, config = command_status
    started = threading.Event()
    release = threading.Event()
    idle = _observe_idle(status, monkeypatch)
    outputs = []

    def run(_command, _payload):
        started.set()
        assert release.wait(3)
        return "obsolete"

    monkeypatch.setattr(status, "_run_configured_command", run)
    status.on_change(lambda: outputs.append(status._cached_command_output))
    try:
        status.get_formatted_text()
        await _wait_for_thread(started)
        if change == "session":
            status.update_session("new-session")
        elif change == "title":
            status.update_display_name("new title")
        elif change == "direct-session":
            # Session rollback paths can restore these attributes directly.
            status.session_id = "restored-session"
        elif change == "direct-title":
            status._display_name = "restored title"
        else:
            config["value"] = None
            status.get_formatted_text()
        release.set()
        await _wait_for_thread(idle)
        assert status._cached_command_output is None
        assert "obsolete" not in outputs
    finally:
        release.set()


@pytest.mark.asyncio
async def test_usage_refresh_keeps_warm_output_and_only_notifies_visible_changes(
    command_status, monkeypatch
):
    status, _ = command_status
    changed = asyncio.Event()
    notifications = Mock(side_effect=changed.set)
    run = Mock(side_effect=[" warm \n", "\nwarm\n", "updated"])
    monkeypatch.setattr(status, "_run_configured_command", run)
    idle = _observe_idle(status, monkeypatch)
    status.on_change(notifications)
    status.get_formatted_text()
    await asyncio.wait_for(changed.wait(), 3)
    await _wait_for_thread(idle)

    idle.clear()
    status.usage_tracker.session_usage.input_tokens += 1
    assert _rendered(status) == "  warm"
    await _wait_for_thread(idle)
    assert run.call_count == 2
    assert notifications.call_count == 1
    assert _rendered(status) == "  warm"

    changed.clear()
    status.usage_tracker.session_usage.input_tokens += 1
    status.get_formatted_text()
    await asyncio.wait_for(changed.wait(), 3)
    assert _rendered(status) == "  updated"
    assert notifications.call_count == 2
    assert run.call_count == 3


@pytest.mark.asyncio
async def test_aclose_joins_once_off_loop_and_retires_pending_work(command_status, monkeypatch):
    status, config = command_status
    started = threading.Event()
    release = threading.Event()
    join_started = threading.Event()
    join_heartbeats = []
    changed = Mock()

    def blocked_run(_command, _payload):
        started.set()
        assert release.wait(3)
        return "too late"

    run = Mock(side_effect=blocked_run)
    monkeypatch.setattr(status, "_run_configured_command", run)
    status.on_change(changed)
    closers = []
    try:
        status.get_formatted_text()
        await _wait_for_thread(started)
        worker = status._command_thread
        join = worker.join
        loop = asyncio.get_running_loop()

        def checked_join():
            join_started.set()
            heartbeat = threading.Event()
            loop.call_soon_threadsafe(heartbeat.set)
            join_heartbeats.append(heartbeat.wait(1))
            join()

        monkeypatch.setattr(worker, "join", checked_join)
        config["value"] = StatusLineConfig("pending-command")
        status.get_formatted_text()
        closers = [asyncio.create_task(status.aclose()) for _ in range(2)]
        await _wait_for_thread(join_started)
        assert status._closed
        assert all(not task.done() for task in closers)
        status.set_notice("late notice")
        status.update_session("late session")
        status.update_display_name("late title")
        status.on_change(changed)
        status.get_formatted_text()
        run.assert_called_once()
    finally:
        release.set()
        await asyncio.gather(*closers)
    assert not worker.is_alive()
    assert join_heartbeats == [True]
    assert status._cached_command_output is None
    changed.assert_not_called()
    await status.aclose()
    run.assert_called_once()


@pytest.mark.asyncio
async def test_cancelled_aclose_still_joins_owned_work(command_status, monkeypatch):
    status, _ = command_status
    started = threading.Event()
    release = threading.Event()

    def run(_command, _payload):
        started.set()
        assert release.wait(3)
        return "too late"

    monkeypatch.setattr(status, "_run_configured_command", run)
    closing = None
    try:
        status.get_formatted_text()
        await _wait_for_thread(started)
        closing = asyncio.create_task(status.aclose())
        await asyncio.sleep(0)
        for _ in range(2):
            closing.cancel()
            await asyncio.sleep(0)
        assert not closing.done()
        assert status._command_thread.is_alive()
    finally:
        release.set()
        if closing is not None:
            with pytest.raises(asyncio.CancelledError):
                await closing
    assert not status._command_thread.is_alive()
    await status.aclose()


@pytest.mark.asyncio
async def test_state_changes_notify_but_duplicate_setters_do_not():
    status = StatusLine(_UsageTracker(), "session")
    changed = Mock()
    unsubscribe = status.on_change(changed)
    try:
        actions = [
            (status.set_notice, "working"),
            (status.update_display_name, "title"),
            (status.update_session, "other"),
            (status.set_notice, None),
        ]
        for count, (update, value) in enumerate(actions, 1):
            update(value)
            await asyncio.sleep(0)
            assert changed.call_count == count
            update(value)
            await asyncio.sleep(0)
            assert changed.call_count == count
        assert status._display_name is None
        assert status._command_thread is None
        unsubscribe()
        unsubscribe()
        status.set_notice("unsubscribed")
        await asyncio.sleep(0)
        assert changed.call_count == len(actions)
    finally:
        await status.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("retire", ["unsubscribe", "close"])
async def test_queued_callbacks_cannot_redraw_after_retirement(retire):
    status = StatusLine(_UsageTracker(), "session")
    changed = Mock()
    unsubscribe = status.on_change(changed)
    status.set_notice("queued")
    if retire == "unsubscribe":
        unsubscribe()
    else:
        await status.aclose()
    await asyncio.sleep(0)
    changed.assert_not_called()
    await status.aclose()


def test_synchronous_listeners_can_unsubscribe_and_isolate_errors():
    status = StatusLine(_UsageTracker(), "session")
    broken = Mock(side_effect=RuntimeError("invalidator failed"))
    changed = Mock()
    status.on_change(broken)
    unsubscribe = status.on_change(changed)
    status.on_change(unsubscribe)
    status.set_notice("first")
    status.set_notice("second")
    assert broken.call_count == 2
    changed.assert_called_once_with()


def test_command_subprocess_preserves_payload_and_timeout(monkeypatch):
    completed = SimpleNamespace(returncode=0, stdout="synthetic output", stderr="")
    run = Mock(return_value=completed)
    monkeypatch.setattr("koder_agent.core.status_line.subprocess.run", run)
    monkeypatch.setenv("SHELL", "/synthetic/shell")
    status = StatusLine(_UsageTracker(), "session")
    payload = {"session_id": "session", "session_name": "中文"}
    assert status._run_configured_command("synthetic-command", payload) == "synthetic output"
    run.assert_called_once()
    assert run.call_args.args == (["/synthetic/shell", "-lc", "synthetic-command"],)
    assert run.call_args.kwargs["input"] == json.dumps(payload, ensure_ascii=False)
    assert run.call_args.kwargs["timeout"] == 2
    assert run.call_args.kwargs["capture_output"] is True
    assert run.call_args.kwargs["text"] is True


@pytest.mark.asyncio
async def test_worker_start_failure_can_retry_next_paint(command_status, monkeypatch):
    status, _ = command_status
    run = Mock(return_value="recovered")
    monkeypatch.setattr(status, "_run_configured_command", run)
    changed = asyncio.Event()
    status.on_change(changed.set)
    with monkeypatch.context() as patch:
        patch.setattr(
            threading.Thread, "start", Mock(side_effect=RuntimeError("cannot start thread"))
        )
        status.get_formatted_text()
    assert status._command_thread is None
    run.assert_not_called()
    status.get_formatted_text()
    await asyncio.wait_for(changed.wait(), 3)
    assert _rendered(status) == "  recovered"
    run.assert_called_once()


def test_status_line_compacts_default_output_to_terminal_width(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda fallback=None: os.terminal_size((80, 24))
    )

    status_line = StatusLine(
        usage_tracker=_UsageTracker(),
        session_id="2026-05-05T19:49:00-long-session-id",
    )
    fragments = status_line.get_formatted_text()
    rendered = "".join(fragment for _, fragment in fragments)

    assert len(rendered) <= 80
    fields = rendered.strip().split(" · ")
    assert fields[0] == "gpt-5.4"
    assert fields[1].endswith(tmp_path.name)
    assert "% context" in rendered
    for legacy in ("M: ", "Dir: ", "Tok: ", "▽", "$?"):
        assert legacy not in rendered


def _make_tracker(model="gpt-5.4", **usage_kwargs):
    """Build a UsageTracker-like double whose summary() reflects usage_kwargs."""
    from koder_agent.core.usage_tracker import UsageTracker

    class FixedModelTracker(UsageTracker):
        @property
        def model(self):
            return model

    tracker = FixedModelTracker()
    for key, value in usage_kwargs.items():
        setattr(tracker.session_usage, key, value)
    return tracker


def _wide_terminal(monkeypatch, columns=160):
    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda fallback=None: os.terminal_size((columns, 24))
    )


def test_token_cost_segment_known_pricing(monkeypatch):
    tracker = _make_tracker(input_tokens=40000, output_tokens=5000, cache_read_tokens=12000)
    tracker.get_model_costs = Mock(return_value=(0.000003, 0.000009))
    tracker.session_usage.total_cost = 0.14

    status_line = StatusLine(usage_tracker=tracker, session_id="s")
    segment = status_line._format_cost_segment()

    assert segment == "~$0.14"


def test_token_cost_segment_unknown_pricing(monkeypatch):
    tracker = _make_tracker(input_tokens=40000, output_tokens=5000, cache_read_tokens=12000)
    tracker.get_model_costs = Mock(return_value=(0.0, 0.0))
    tracker.session_usage.total_cost = 0.0

    status_line = StatusLine(usage_tracker=tracker, session_id="s")
    # Unknown cost is hidden entirely: neither a misleading $0.00 nor "$?".
    assert status_line._format_cost_segment() is None


def test_token_cost_segment_omits_cached_when_zero():
    tracker = _make_tracker(input_tokens=1000, output_tokens=500, cache_read_tokens=0)
    tracker.get_model_costs = Mock(return_value=(0.000003, 0.000009))
    tracker.session_usage.total_cost = 0.01

    status_line = StatusLine(usage_tracker=tracker, session_id="s")
    segment = status_line._format_cost_segment()
    assert segment == "~$0.01"
    assert "cached" not in segment


def test_absolute_token_warning_fires_past_limit():
    tracker = _make_tracker()
    status_line = StatusLine(usage_tracker=tracker, session_id="s")

    # Default 200k threshold.
    assert status_line.absolute_token_warning(150_000) is None
    warning = status_line.absolute_token_warning(250_000)
    assert warning is not None
    assert "250k" in warning
    assert "200k" in warning


def test_absolute_token_warning_respects_explicit_limit():
    tracker = _make_tracker()
    status_line = StatusLine(usage_tracker=tracker, session_id="s")

    assert status_line.absolute_token_warning(5_000, limit=10_000) is None
    assert status_line.absolute_token_warning(15_000, limit=10_000) is not None


def test_absolute_token_warning_env_override(monkeypatch):
    monkeypatch.setenv("KODER_TOKEN_WARN_LIMIT", "50000")
    tracker = _make_tracker()
    status_line = StatusLine(usage_tracker=tracker, session_id="s")

    # 60k exceeds the overridden 50k limit even though below the 200k default.
    assert status_line.absolute_token_warning(60_000) is not None
    assert status_line.absolute_token_warning(40_000) is None


def test_wide_statusline_renders_token_cost_segment(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _wide_terminal(monkeypatch, columns=200)
    _fixed_window(monkeypatch, 128_000)

    tracker = _make_tracker(
        input_tokens=40000,
        output_tokens=5000,
        cache_read_tokens=12000,
        request_count=3,
        current_context_tokens=45000,
    )
    tracker.get_model_costs = Mock(return_value=(0.000003, 0.000009))
    tracker.session_usage.total_cost = 0.14

    status_line = StatusLine(usage_tracker=tracker, session_id="s")
    fragments = status_line.get_formatted_text()
    rendered = "".join(fragment for _, fragment in fragments)

    assert "▽" not in rendered
    assert "35% context" in rendered
    assert rendered.rstrip().endswith("~$0.14")


def test_wide_statusline_renders_absolute_token_warning(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _wide_terminal(monkeypatch, columns=220)
    # Force a huge context window so the percentage warning would NOT trigger,
    # proving the absolute-threshold warning is independent of context %.
    monkeypatch.setattr(
        "koder_agent.core.status_line.get_configured_context_window", lambda model: 2_000_000
    )

    tracker = _make_tracker(
        input_tokens=250000,
        output_tokens=10000,
        request_count=5,
        current_context_tokens=250000,
    )
    tracker.get_model_costs = Mock(return_value=(0.000003, 0.000009))
    tracker.session_usage.total_cost = 1.23

    status_line = StatusLine(usage_tracker=tracker, session_id="s")
    fragments = status_line.get_formatted_text()
    rendered = "".join(fragment for _, fragment in fragments)

    assert "⚠" in rendered
    assert "250k tokens" in rendered
    # Context percentage is tiny (250k / 2M = 12.5%) so this warning is purely absolute.
    assert "13% context" in rendered


def test_wide_statusline_hides_unknown_cost(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _wide_terminal(monkeypatch, columns=200)
    _fixed_window(monkeypatch, 128_000)

    tracker = _make_tracker(
        input_tokens=40000,
        output_tokens=5000,
        request_count=3,
        current_context_tokens=45000,
    )
    tracker.get_model_costs = Mock(return_value=(0.0, 0.0))
    tracker.session_usage.total_cost = 0.0

    status_line = StatusLine(usage_tracker=tracker, session_id="s")
    fragments = status_line.get_formatted_text()
    rendered = "".join(fragment for _, fragment in fragments)

    assert "$?" not in rendered
    assert "$" not in rendered
    assert "35% context" in rendered


# --- M11: CJK/emoji display width tests ---


def test_display_width_ascii():
    """ASCII characters are each 1 column wide."""
    assert StatusLine._display_width("hello") == 5
    assert StatusLine._display_width("") == 0
    assert StatusLine._display_width("abc123") == 6


def test_display_width_cjk():
    """CJK ideographs occupy 2 columns each."""
    assert StatusLine._display_width("中文") == 4
    assert StatusLine._display_width("日本語") == 6
    assert StatusLine._display_width("a中b") == 4  # 1 + 2 + 1


def test_display_width_fullwidth():
    """Fullwidth Latin letters occupy 2 columns each."""
    # U+FF21 = FULLWIDTH LATIN CAPITAL LETTER A
    assert StatusLine._display_width("ＡＢ") == 4


def test_truncate_respects_cjk_width():
    """Truncation accounts for double-width CJK characters."""
    status_line = StatusLine(usage_tracker=_UsageTracker(), session_id="s")
    # "中文测试" is 8 columns wide. Truncating to max_len=7 should produce
    # a result fitting in 7 columns.
    result = status_line._truncate("中文测试", 7)
    assert StatusLine._display_width(result) <= 7
    assert "..." in result


def test_truncate_cjk_no_truncation_needed():
    """When CJK string fits, it's returned unchanged."""
    status_line = StatusLine(usage_tracker=_UsageTracker(), session_id="s")
    result = status_line._truncate("中文", 4)
    assert result == "中文"


def test_truncate_cjk_from_start():
    """From-start truncation also respects CJK width."""
    status_line = StatusLine(usage_tracker=_UsageTracker(), session_id="s")
    result = status_line._truncate("中文测试数据", 9, from_start=True)
    assert StatusLine._display_width(result) <= 9
    assert result.endswith("...")


def test_compact_cwd_cjk_path(tmp_path, monkeypatch):
    """CJK path segments are measured by display width, not character count."""
    status_line = StatusLine(usage_tracker=_UsageTracker(), session_id="s")
    # A path with CJK characters: "中文" = 4 cols but len() = 2
    cjk_path = "/home/用户/项目/代码"
    # display width = 1+4+1+2+1+4+1+2+1+4 = all ASCII separators (/) + CJK
    # Actually: /home/用户/项目/代码 = 18 display cols
    # With max_len=10, it must truncate
    result = status_line._compact_cwd(cjk_path, 10)
    assert StatusLine._display_width(result) <= 10


# --- WP4: "model · ~/rel/cwd (branch) · 12% context · permission mode" ---


def _fixed_window(monkeypatch, window=100_000):
    monkeypatch.setattr(
        "koder_agent.core.status_line.get_configured_context_window", lambda _model: window
    )


def _git_repo(path, branch="main"):
    git = path / ".git"
    git.mkdir(parents=True)
    (git / "HEAD").write_text(f"ref: refs/heads/{branch}\n")
    return path


def _render(status, columns=120):
    return "".join(text for _, text in status.get_formatted_text(columns=columns))


def _fields(status, columns=160):
    return _render(status, columns=columns).strip().split(" · ")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-5.4", "gpt-5.4"),
        ("litellm/openai/koder-fixture", "koder-fixture"),
        ("openai/gpt-4.1", "gpt-4.1"),
        ("github_copilot/gpt-5.1-codex", "gpt-5.1-codex"),
        ("", ""),
    ],
)
def test_display_model_name_is_shared_short_form(model, expected):
    from koder_agent.core.status_line import display_model_name

    assert display_model_name(model) == expected


def test_status_line_uses_middle_dot_fields_in_spec_order(monkeypatch, tmp_path):
    home = tmp_path / "home"
    repo = _git_repo(home / "work" / "repo", branch="feature/x")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("PWD", str(repo))
    _fixed_window(monkeypatch)
    tracker = _make_tracker(model="litellm/openai/koder-fixture", request_count=1)
    tracker.session_usage.current_context_tokens = 12_000
    tracker.get_model_costs = Mock(return_value=(0.0, 0.0))
    status = StatusLine(tracker, "s")
    status.permission_mode_getter = lambda: "default"

    rendered = _render(status)
    assert rendered == " koder-fixture · ~/work/repo (feature/x) · 12% context · default mode"


def test_status_line_prefers_logical_pwd_over_resolved_symlink(monkeypatch, tmp_path):
    real = tmp_path / "private" / "repo"
    real.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "private")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(real)
    monkeypatch.setenv("PWD", str(link / "repo"))
    _fixed_window(monkeypatch)
    status = StatusLine(_make_tracker(), "s")

    fields = _render(status, columns=200).strip().split(" · ")
    assert fields[1] == "~/link/repo"


def test_status_line_ignores_stale_pwd(monkeypatch, tmp_path):
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(here)
    monkeypatch.setenv("PWD", str(tmp_path))
    _fixed_window(monkeypatch)
    status = StatusLine(_make_tracker(), "s")

    fields = _render(status, columns=200).strip().split(" · ")
    assert fields[1] == "~/here"


def test_status_line_detached_head_and_worktree_gitdir(monkeypatch, tmp_path):
    gitdir = tmp_path / "main" / ".git" / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("0123456789abcdef0123456789abcdef01234567\n")
    worktree = tmp_path / "wt"
    (worktree / "sub").mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {gitdir}\n")
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
    monkeypatch.chdir(worktree / "sub")
    monkeypatch.delenv("PWD", raising=False)
    _fixed_window(monkeypatch)
    status = StatusLine(_make_tracker(), "s")

    assert "sub (0123456)" in _render(status, columns=200)


def test_status_line_branch_follows_head_changes(monkeypatch, tmp_path):
    repo = _git_repo(tmp_path / "repo")
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
    monkeypatch.chdir(repo)
    monkeypatch.delenv("PWD", raising=False)
    _fixed_window(monkeypatch)
    status = StatusLine(_make_tracker(), "s")
    assert "(main)" in _render(status, columns=200)

    head = repo / ".git" / "HEAD"
    head.write_text("ref: refs/heads/topic\n")
    stat = head.stat()
    os_utime = __import__("os").utime
    os_utime(head, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    assert "(topic)" in _render(status, columns=200)


def test_context_omitted_before_first_request(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    tracker = _make_tracker(request_count=0, current_context_tokens=0)
    status = StatusLine(tracker, "s")

    assert not any(field.endswith(" context") for field in _fields(status))


def test_context_style_escalates(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    tracker = _make_tracker(request_count=1, current_context_tokens=95_000)
    status = StatusLine(tracker, "s")
    fragments = status.get_formatted_text(columns=120)
    styles = [style for style, text in fragments if text.endswith("% context")]
    assert styles == ["class:status-context-critical"]


def test_tiny_context_shows_less_than_one_percent(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch, window=1_000_000)
    tracker = _make_tracker(request_count=1, current_context_tokens=100)
    assert "<1% context" in _render(StatusLine(tracker, "s"))


@pytest.mark.parametrize(
    ("mode", "label", "style"),
    [
        ("default", "default mode", "class:status-label"),
        ("plan", "plan mode", "class:status-context-warn"),
        ("acceptEdits", "accept edits mode", "class:status-context-warn"),
        ("dontAsk", "don't ask mode", "class:status-context-critical"),
        ("bypass", "bypass mode", "class:status-context-critical"),
        ("strict", "strict mode", "class:status-label"),
    ],
)
def test_permission_mode_labels(monkeypatch, tmp_path, mode, label, style):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    status = StatusLine(_make_tracker(), "s")
    status.permission_mode_getter = lambda: mode
    fragments = status.get_formatted_text(columns=160)
    assert (style, label) in fragments


def test_permission_mode_enum_and_no_env_fallback(monkeypatch, tmp_path):
    from koder_agent.harness.permissions.modes import PermissionMode

    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    status = StatusLine(_make_tracker(), "s")
    status.permission_mode_getter = lambda: PermissionMode.PLAN
    assert "plan mode" in _render(status, columns=160)

    # The env var is only one input to the effective mode (CLI > ENV > config,
    # plus runtime /plan switches), so it must never be shown as the mode.
    status.permission_mode_getter = None
    monkeypatch.setenv("KODER_PERMISSION_MODE", "acceptEdits")
    assert not any(field.endswith(" mode") for field in _fields(status))


def test_broken_permission_mode_getter_is_omitted(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    status = StatusLine(_make_tracker(), "s")

    def boom():
        raise RuntimeError("synthetic")

    status.permission_mode_getter = boom
    assert not any(field.endswith(" mode") for field in _fields(status))


@pytest.mark.parametrize("columns", [40, 60, 72, 100, 140])
def test_status_line_fits_width_and_keeps_model_first(monkeypatch, tmp_path, columns):
    home = tmp_path / "home"
    repo = _git_repo(home / "a-rather-long-directory-name" / "another-long-segment" / "repo")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("PWD", str(repo))
    _fixed_window(monkeypatch)
    tracker = _make_tracker(model="openai/koder-fixture", request_count=1)
    tracker.session_usage.current_context_tokens = 12_000
    tracker.get_model_costs = Mock(return_value=(0.000003, 0.000009))
    tracker.session_usage.total_cost = 1.5
    status = StatusLine(tracker, "s")
    status.permission_mode_getter = lambda: "plan"

    rendered = _render(status, columns=columns)
    assert StatusLine._display_width(rendered) <= columns
    assert rendered.strip().startswith("koder-fixture")
    assert "12% context" in rendered


def test_status_line_never_renders_legacy_glyphs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    tracker = _make_tracker(request_count=3, input_tokens=9000, current_context_tokens=9000)
    tracker.get_model_costs = Mock(return_value=(0.0, 0.0))
    for columns in (60, 80, 100, 140, 200):
        rendered = _render(StatusLine(tracker, "s"), columns=columns)
        for legacy in ("▽", "$?", " | ", "M: ", "Tok: ", "Dir: "):
            assert legacy not in rendered


def test_notice_and_pr_status_use_the_same_separator(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    status = StatusLine(_make_tracker(), "s")
    status.set_notice("Voice ready")
    rendered = _render(status, columns=200)
    assert rendered.endswith(" · Voice ready")


def test_session_wires_status_line_to_live_permission_service(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.session_flow import _wire_status_line_permission_mode

    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    # A stale env var must not win over the live service (CLI > ENV > config).
    monkeypatch.setenv("KODER_PERMISSION_MODE", "default")
    status = StatusLine(_make_tracker(), "s")
    service = SimpleNamespace(mode=PermissionMode.BYPASS)
    _wire_status_line_permission_mode(SimpleNamespace(status_line=status), service)
    assert "bypass mode" in _render(status, columns=160)

    service.mode = PermissionMode.PLAN  # e.g. /plan at runtime
    assert "plan mode" in _render(status, columns=160)
    assert "bypass mode" not in _render(status, columns=160)


# --- Prompt-cache hit rate: sum(cache_read) / sum(input_total) (design 6.3) ---


def _record_chat(tracker, total, read, *, write=0, output=10, kind="main", model="gpt-4.1"):
    """Record one request-level chat usage; ``write=None`` leaves writes unreported."""
    from dataclasses import replace

    from koder_agent.core.usage_accounting import normalize_chat_usage

    details = {"cached_tokens": read}
    if write is not None:
        details["cache_write_tokens"] = write
    usage = normalize_chat_usage(
        {"prompt_tokens": total, "completion_tokens": output, "prompt_tokens_details": details}
    )
    return tracker.record_request(
        replace(usage, public_model=model, transport_kind="litellm_chat", operation_kind=kind)
    )


def test_cache_hit_rate_follows_the_context_field_in_a_neutral_style(monkeypatch, tmp_path):
    home = tmp_path / "home"
    repo = _git_repo(home / "work" / "repo")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("PWD", str(repo))
    _fixed_window(monkeypatch)
    tracker = _make_tracker(model="litellm/openai/koder-fixture", request_count=2)
    tracker.session_usage.current_context_tokens = 12_000
    # A cold request, then one reading a warm 1024-token prefix: 1024 / 2468.
    _record_chat(tracker, 1234, 0, model="openai/koder-fixture")
    _record_chat(tracker, 1234, 1024, model="openai/koder-fixture")
    status = StatusLine(tracker, "s")
    status.permission_mode_getter = lambda: "default"

    assert _render(status) == (
        " koder-fixture · ~/work/repo (main) · 12% context · cache 41% · default mode"
    )
    assert ("class:status-label", "cache 41%") in status.get_formatted_text(columns=120)


@pytest.mark.parametrize(
    "case", ["no requests", "unreported writes", "legacy cache tokens", "zero input", "stub"]
)
def test_cache_hit_rate_is_hidden_until_known_details_cover_some_input(monkeypatch, tmp_path, case):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch)
    tracker = _make_tracker(request_count=1, current_context_tokens=1_000)
    if case == "unreported writes":
        # A gateway that reports reads but no write counter: details stay unknown.
        _record_chat(tracker, 1234, 1_000, write=None)
    elif case == "legacy cache tokens":
        tracker.record_usage(1234, 10, context_tokens=1_000, cache_read_tokens=1_000, model="m")
    elif case == "zero input":
        _record_chat(tracker, 0, 0, output=0)
    elif case == "stub":
        tracker = _UsageTracker()

    fields = _fields(StatusLine(tracker, "s"), columns=200)
    assert any(field.endswith(" context") for field in fields)
    assert not any(field.startswith("cache ") for field in fields)


@pytest.mark.parametrize(
    ("read", "label"),
    [
        (0, "0%"),
        (4, "<1%"),
        (9, "<1%"),
        (10, "1%"),
        (125, "13%"),
        (994, "99%"),
        (995, "100%"),
        (1_000, "100%"),
    ],
)
def test_cache_hit_rate_rounds_like_the_context_field(monkeypatch, tmp_path, read, label):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch, window=1_000)
    tracker = _make_tracker(model="openai/koder-fixture", request_count=1)
    tracker.session_usage.current_context_tokens = read
    _record_chat(tracker, 1_000, read, model="openai/koder-fixture")

    fields = _fields(StatusLine(tracker, "s"), columns=200)
    # The same share of the context window renders the same whole percent.
    assert f"{label} context" in fields
    assert f"cache {label}" in fields


def test_narrow_status_line_drops_cost_then_cache_then_the_existing_order(monkeypatch, tmp_path):
    home = tmp_path / "home"
    repo = _git_repo(home / "a-rather-long-directory-name" / "another-long-segment" / "repo")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("PWD", str(repo))
    _fixed_window(monkeypatch)
    tracker = _make_tracker(model="openai/koder-fixture", request_count=1)
    tracker.session_usage.current_context_tokens = 12_000
    _record_chat(tracker, 100_000, 41_000, output=1_000)  # A priced gpt-4.1 request.
    status = StatusLine(tracker, "s")
    status.permission_mode_getter = lambda: "plan"

    layouts = set()
    for columns in range(200, 29, -1):
        rendered = _render(status, columns=columns)
        assert StatusLine._display_width(rendered) <= columns
        assert "12% context" in rendered
        present = (
            "~$" in rendered,
            "cache 41%" in rendered,
            "(main)" in rendered,
            "plan mode" in rendered,
        )
        cost, cache, branch, mode = present
        assert not cost or cache, "the cache rate outlives the cost"
        assert not cache or (branch and mode), "branch and mode outlive the cache rate"
        layouts.add(present)
    assert {
        (True, True, True, True),
        (False, True, True, True),
        (False, False, True, True),
    } <= layouts


def test_partial_cost_is_marked_as_a_known_subtotal(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    tracker = _make_tracker(model="gpt-4.1")
    _record_chat(tracker, 100_000, 41_000, output=1_000)
    status = StatusLine(tracker, "s")
    assert tracker.summary().cost_completeness == "complete"
    assert status._format_cost_segment() == f"~${tracker.summary().total_cost:.2f}"

    _record_chat(tracker, 100_000, 41_000, output=1_000, write=None)
    summary = tracker.summary()
    assert (summary.cost_completeness, summary.cost_unavailable) == ("partial", False)
    assert status._format_cost_segment() == f"~${summary.total_cost:.2f}+"


def test_status_command_payload_reports_the_cache_split_and_rates(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch, window=128_000)
    tracker = _make_tracker(model="openai/koder-fixture")
    _record_chat(tracker, 1234, 0, model="openai/koder-fixture")
    _record_chat(tracker, 2_000, 1_024, write=200, output=50, model="openai/koder-fixture")
    # A later auxiliary request is not the conversation's current usage.
    _record_chat(tracker, 11, 0, output=7, kind="title", write=None, model="openai/koder-fixture")

    payload = StatusLine(tracker, "s")._build_statusline_payload()
    window = payload["context_window"]
    assert tracker.session_usage.last_input_tokens == 2_000
    # Split like the vendor schema: the three input fields sum to the request total.
    assert window["current_usage"] == {
        "input_tokens": 776,
        "output_tokens": 50,
        "cache_creation_input_tokens": 200,
        "cache_read_input_tokens": 1_024,
    }
    assert (window["total_cache_read_tokens"], window["total_cache_write_tokens"]) == (1_024, 200)
    assert window["cache_hit_rate"] == round(1_024 / 3_234, 4)
    assert window["cache_coverage"] == round(2 / 3, 4)
    # The corrected current_usage basis is marked with a version (design 6.4).
    assert window["usage_schema_version"] == 2
    assert payload["cost"]["cost_unavailable"] is True
    assert payload["cost"]["cost_completeness"] == "unknown"
    assert json.loads(json.dumps(payload)) == payload


def test_status_command_payload_keeps_the_total_while_the_split_is_unknown(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch, window=128_000)
    tracker = _make_tracker(model="gpt-4.1")
    fresh = StatusLine(tracker, "s")._build_statusline_payload()
    assert (
        fresh["context_window"]["cache_hit_rate"],
        fresh["context_window"]["cache_coverage"],
    ) == (
        None,
        None,
    )
    assert fresh["cost"]["cost_completeness"] == "complete"

    _record_chat(tracker, 1234, 1_000, write=None)
    window = StatusLine(tracker, "s")._build_statusline_payload()["context_window"]
    assert window["current_usage"] == {
        "input_tokens": 1234,
        "output_tokens": 10,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    # Reads without a write counter are not a known split and never a known miss.
    assert (window["cache_hit_rate"], window["cache_coverage"]) == (None, 0.0)

    stub = StatusLine(_UsageTracker(), "s")._build_statusline_payload()["context_window"]
    assert stub["current_usage"]["input_tokens"] == 12
    assert stub["current_usage"]["cache_read_input_tokens"] == 0
    assert stub["cache_hit_rate"] is None


def test_status_command_payload_reports_unexpected_prefix_changes(monkeypatch, tmp_path):
    from koder_agent.agentic.prefix_diagnostics import fingerprint_request
    from koder_agent.agentic.request_context import forget_prompt_cache_owner, prompt_cache_state

    monkeypatch.chdir(tmp_path)
    _fixed_window(monkeypatch, window=128_000)
    owner = "prefix-status-session"
    turn = [{"role": "user", "content": "Read the notes."}]
    try:
        # A changed system prompt with no declared event breaks the prefix unexpectedly.
        for instructions in ("You are Koder.", "You are Koder, rebuilt."):
            prompt_cache_state().record_prefix(
                fingerprint_request(instructions=instructions, input_items=turn),
                owner_id=owner,
                lane="main",
            )
        payload = StatusLine(_make_tracker(model="gpt-4.1"), owner)._build_statusline_payload()
        assert payload["context_window"]["prefix_unexpected"] == 1
    finally:
        forget_prompt_cache_owner(owner)
    retired = StatusLine(_make_tracker(model="gpt-4.1"), owner)._build_statusline_payload()
    assert retired["context_window"]["prefix_unexpected"] == 0
