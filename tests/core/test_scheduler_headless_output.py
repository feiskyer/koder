"""Machine-output turns keep streaming and cancellation without terminal rendering."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from agents import RawResponsesStreamEvent
from openai.types.responses.response_text_delta_event import ResponseTextDeltaEvent

from koder_agent.core.turn_cancellation import current_turn_cancellation_scope
from koder_agent.harness.memory.compact import CompactionResult
from tests.core.test_scheduler_streaming_overflow import (
    _make_streaming_scheduler,
    _patched_scheduler_env,
)


class _HeadlessStream:
    final_output = "headless answer"

    def __init__(self, outcome):
        self.outcome = outcome
        self.cancel_calls = []

    def cancel(self, **kwargs):
        self.cancel_calls.append(kwargs)

    async def stream_events(self):
        yield RawResponsesStreamEvent(
            data=ResponseTextDeltaEvent(
                content_index=0,
                delta="headless answer",
                item_id="message_headless",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
        )
        if self.outcome == "error":
            raise RuntimeError("synthetic provider failure")
        if self.outcome == "cancelled":
            current_turn_cancellation_scope().cancel()


def _prepare_scheduler(session):
    scheduler = _make_streaming_scheduler()
    session.get_items.return_value = [{"role": "user", "content": "earlier context"}]
    scheduler._preflight_main_model_call = AsyncMock()
    scheduler._capture_available_usage = AsyncMock()
    scheduler.goal_runtime.next_continuation_prompt = AsyncMock(return_value=None)
    return scheduler


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error", "cancelled"])
@pytest.mark.parametrize("with_ui", [False, True])
async def test_render_disabled_stream_preserves_result_without_terminal_rendering(
    monkeypatch, capsys, outcome, with_ui
):
    import koder_agent.core.scheduler as module

    ui = (
        SimpleNamespace(
            update_sections=Mock(),
            finish_sections=Mock(),
            set_final_text=Mock(),
            set_cancel_callback=Mock(),
        )
        if with_ui
        else None
    )
    listeners = []

    @asynccontextmanager
    async def observe_listener(*args, **kwargs):
        listeners.append(kwargs["enabled"])
        yield

    monkeypatch.setattr(module, "escape_listener", observe_listener)
    # Preserve the existing TTY Escape owner without reading any real input.
    monkeypatch.setattr(module.sys.stdin, "isatty", lambda: True)
    with _patched_scheduler_env() as session:
        scheduler = _prepare_scheduler(session)
        stream = _HeadlessStream(outcome)
        with (
            patch.object(module.Runner, "run_streamed", return_value=stream) as run,
            patch.object(module.Runner, "run", new_callable=AsyncMock) as nonstream,
            patch.object(module, "Live") as live,
        ):
            try:
                response = await scheduler.handle("request", render_output=False, streaming_ui=ui)
            finally:
                await scheduler.cleanup()

    captured = capsys.readouterr()
    assert captured.out == ""
    live.assert_not_called()
    assert listeners.count(True) == (0 if with_ui else 1)
    run.assert_called_once()
    assert run.call_args.args[1] == "request"
    nonstream.assert_not_awaited()
    if ui:
        for name, callback in vars(ui).items():
            if name == "set_cancel_callback":
                assert callback.call_count == 2
                assert callable(callback.call_args_list[0].args[0])
                callback.assert_called_with(None)
                continue
            callback.assert_not_called()
    if outcome == "error":
        assert "synthetic provider failure" in response
        assert scheduler._last_turn_errored
    else:
        assert response == "headless answer"
        assert scheduler._last_turn_cancelled is (outcome == "cancelled")
    if outcome == "cancelled":
        assert stream.cancel_calls


@pytest.mark.asyncio
async def test_nonstream_render_disabled_stays_nonstream(capsys):
    import koder_agent.core.scheduler as module
    from koder_agent.agentic.hooks import ToolDisplayHooks

    async def run_with_display_hooks(agent, _input, *, hooks, **_kwargs):
        await hooks.on_agent_start(None, agent)
        await hooks.on_tool_start(None, agent, SimpleNamespace(name="read_file"))
        await hooks.on_tool_end(None, agent, SimpleNamespace(name="read_file"), "fixture output")
        return SimpleNamespace(final_output="headless answer")

    with _patched_scheduler_env() as session:
        scheduler = _prepare_scheduler(session)
        scheduler.streaming = False
        scheduler.dev_agent = SimpleNamespace(name="Koder")
        scheduler.hooks = ToolDisplayHooks(streaming_mode=False)
        with (
            patch.object(
                module.Runner,
                "run",
                new_callable=AsyncMock,
                side_effect=run_with_display_hooks,
            ) as run,
            patch.object(module.Runner, "run_streamed") as stream,
        ):
            try:
                response = await scheduler.handle("request", render_output=False)
            finally:
                await scheduler.cleanup()
    assert response == "headless answer"
    assert capsys.readouterr().out == ""
    run.assert_awaited_once()
    stream.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["json", "stream-json"])
async def test_headless_compaction_keeps_status_on_stderr(mode, capsys):
    import koder_agent.core.scheduler as module

    with _patched_scheduler_env() as session:
        scheduler = _prepare_scheduler(session)
        scheduler._run_auto_compact = module.AgentScheduler._run_auto_compact.__get__(scheduler)
        scheduler.refresh_context_usage_from_session = AsyncMock(side_effect=[1000, 100])
        scheduler._append_post_compact_file_restoration = AsyncMock(return_value=[])
        scheduler._dispatch_compact_hooks = AsyncMock()
        session.replace_items = AsyncMock()

        async def compact_before_request(_request):
            await scheduler._run_auto_compact()

        scheduler._preflight_main_model_call = compact_before_request
        with (
            patch.object(module.Runner, "run_streamed", return_value=_HeadlessStream("success")),
            patch.object(
                module,
                "llm_compact_messages",
                new_callable=AsyncMock,
                return_value=CompactionResult(
                    summary="retained synthetic history",
                    kept_messages=[],
                    token_count=100,
                    original_count=1,
                ),
            ) as compact,
        ):
            try:
                if mode == "stream-json":
                    response = await scheduler.handle_stream_json(
                        "request", on_event=lambda _: None
                    )
                else:
                    response = await scheduler.handle("request", render_output=False)
            finally:
                await scheduler.cleanup()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "compacting..." in captured.err
    assert "1,000 -> 100" in captured.err
    assert response == "headless answer"
    compact.assert_awaited_once()
    session.replace_items.assert_awaited_once()
    assert "retained synthetic history" in session.replace_items.call_args.args[0][0]["content"]


@pytest.mark.asyncio
async def test_output_scope_is_task_local_and_restored_after_failure(capsys):
    from koder_agent.core.display_context import console_output_scope
    from koder_agent.core.scheduler import _print_scheduler_status

    ready = asyncio.Event()

    async def late_status():
        await ready.wait()
        _print_scheduler_status("headless child")

    with pytest.raises(ValueError):
        with console_output_scope(False):
            task = asyncio.create_task(late_status())
            raise ValueError("synthetic failure")
    _print_scheduler_status("foreground")
    ready.set()
    await task

    captured = capsys.readouterr()
    assert captured.out.strip() == "foreground"
    assert captured.err.strip() == "headless child"


@pytest.mark.asyncio
async def test_stream_json_cost_rejection_preserves_failed_status(capsys):
    import koder_agent.core.scheduler as module

    with _patched_scheduler_env() as session:
        scheduler = _prepare_scheduler(session)
        scheduler._check_session_cost_limit = lambda: "session cost limit reached"
        events = []
        with patch.object(module.Runner, "run_streamed", return_value=_HeadlessStream("success")):
            try:
                response = await scheduler.handle_stream_json("request", on_event=events.append)
            finally:
                await scheduler.cleanup()
    assert response == "session cost limit reached"
    assert scheduler._last_turn_errored
    assert events[-1]["type"] == "error"
    assert capsys.readouterr().out == ""
