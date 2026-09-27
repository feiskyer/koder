"""Regression: CONTEXT_OVERFLOW retry must fire on the DEFAULT streaming path.

The single compact+retry guard in ``_run_turn_unlocked`` used to be dead code on
the default interactive path: streaming is ON by default, and ``_handle_streaming``
swallowed a mid-stream overflow into ``execution_error`` and RETURNED a normal
error string instead of raising — so the ``except Exception`` retry block never
saw the overflow and ``_run_auto_compact`` was never called.

The fix makes ``_handle_streaming`` re-raise a context-overflow error (after the
Rich Live context has closed cleanly) so the caller's guard fires. These tests
drive the real streaming method via a fake ``Runner.run_streamed`` and a fake
streaming UI (which avoids Rich Live), asserting:

* an overflow mid-stream propagates out of ``_handle_streaming`` (re-raised),
* a NON-overflow error is still swallowed into a returned error string,
* end-to-end, a streaming turn that overflows once compacts and re-runs once.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from agents import RawResponsesStreamEvent, RunItemStreamEvent
from openai.types.responses.response_text_delta_event import ResponseTextDeltaEvent

from koder_agent.harness.memory.auto_compact import AutoCompactManager


class _ContextOverflowError(Exception):
    """Exception whose message classifies as CONTEXT_OVERFLOW."""

    def __init__(self):
        super().__init__("This model's maximum context length is 200000 tokens")


class _GenericError(Exception):
    """A non-overflow error that must NOT be retried."""


class _FakeStreamResult:
    """Stand-in for the object Runner.run_streamed returns.

    Its ``stream_events`` is an async generator that raises ``exc`` immediately,
    simulating a model error surfaced mid-stream.
    """

    def __init__(self, exc: Exception):
        self._exc = exc

    def stream_events(self):
        exc = self._exc

        async def _gen():
            raise exc
            yield  # pragma: no cover - unreachable, makes this an async generator

        return _gen()


class _PartialThenErrorStreamResult:
    """Stream one visible text delta before surfacing a provider error."""

    final_output = None

    async def stream_events(self):
        yield RawResponsesStreamEvent(
            data=ResponseTextDeltaEvent(
                content_index=0,
                delta="partial output before failure",
                item_id="msg_1",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
        )
        raise _GenericError("boom")


class _FakeStreamingUI:
    """Minimal StreamingOutputUI so _handle_streaming avoids Rich Live."""

    def __init__(self, failure=None):
        self.failure = failure
        self.manager = None
        self.finished = None
        self.final_text = None

    def update_sections(self, manager):
        self.manager = manager
        if self.failure == "update":
            raise ValueError("synthetic presentation update failure")

    def finish_sections(self, phase=None, *, notice=None):
        if self.failure == "finish":
            raise ValueError("synthetic presentation finish failure")
        self.finished = (phase, notice)

    def set_final_text(self, text: str) -> None:
        self.final_text = text

    def set_cancel_callback(self, _cb) -> None:
        pass


@contextmanager
def _patched_scheduler_env():
    with (
        patch("koder_agent.core.scheduler.get_all_tools", return_value=[]),
        patch("koder_agent.core.scheduler.get_display_hooks"),
        patch("koder_agent.core.scheduler.ApprovalHooks"),
        patch("koder_agent.core.scheduler.EnhancedSQLiteSession") as mock_session_cls,
        patch("koder_agent.core.scheduler.get_companion", return_value=None),
    ):
        mock_session = AsyncMock()
        mock_session.session_id = "test"
        mock_session.db_path = ":memory:"
        mock_session.get_items = AsyncMock(return_value=[])
        mock_session.clear_session = AsyncMock()
        mock_session.add_items = AsyncMock()
        mock_session.summarization_threshold = None
        mock_session_cls.return_value = mock_session
        yield mock_session


def _make_streaming_scheduler():
    from koder_agent.core.scheduler import AgentScheduler

    scheduler = AgentScheduler(session_id="test", streaming=True)
    scheduler.dev_agent = object()
    scheduler._agent_initialized = True
    scheduler._migration_done = True
    scheduler._auto_compact = AutoCompactManager(context_window=200_000, max_output_tokens=20_000)
    scheduler._capture_usage = AsyncMock()
    scheduler._refresh_magic_docs_after_turn = AsyncMock()
    scheduler._repair_unreplayable_session_items = AsyncMock()
    scheduler._reconnect_unhealthy_mcp_servers = AsyncMock()
    scheduler._run_auto_compact = AsyncMock()
    scheduler._finish_goal_turn = AsyncMock()
    return scheduler


class _SuccessfulEventStream:
    final_output = "provider succeeded"

    def __init__(self, events=()):
        self.events = events

    async def stream_events(self):
        for event in self.events:
            yield event


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["update", "finish"])
async def test_semantic_observer_failure_does_not_replace_provider_success(failure):
    with _patched_scheduler_env():
        scheduler = _make_streaming_scheduler()
        ui = _FakeStreamingUI(failure)
        with patch(
            "koder_agent.core.scheduler.Runner.run_streamed",
            return_value=_SuccessfulEventStream(),
        ):
            assert await scheduler._handle_streaming("hi", streaming_ui=ui) == "provider succeeded"
        assert not scheduler._last_turn_errored


@pytest.mark.asyncio
@pytest.mark.parametrize("identified", [False, True])
async def test_distinct_handoffs_survive_strict_semantic_projection(identified):
    events = []
    for number in (1, 2):
        item = SimpleNamespace(raw_item={"call_id": f"handoff-{number}"} if identified else {})
        events.extend(
            [
                RunItemStreamEvent(name="handoff_requested", item=item),
                RunItemStreamEvent(name="handoff_occured", item=item),
            ]
        )
    with _patched_scheduler_env():
        scheduler = _make_streaming_scheduler()
        ui = _FakeStreamingUI()
        with patch(
            "koder_agent.core.scheduler.Runner.run_streamed",
            return_value=_SuccessfulEventStream(events),
        ):
            await scheduler._handle_streaming("hi", streaming_ui=ui)
    notices = [section for section in ui.manager.sections if "handoff" in section.content]
    assert len(notices) == 4
    assert [section.source_id for section in notices] == (
        ["handoff-1", "handoff-1", "handoff-2", "handoff-2"] if identified else [None] * 4
    )


class TestHandleStreamingReRaisesOverflow:
    @pytest.mark.asyncio
    async def test_overflow_reraised_not_returned(self):
        """A mid-stream overflow must propagate out of _handle_streaming."""
        with _patched_scheduler_env():
            scheduler = _make_streaming_scheduler()
            ui = _FakeStreamingUI()
            with patch(
                "koder_agent.core.scheduler.Runner.run_streamed",
                return_value=_FakeStreamResult(_ContextOverflowError()),
            ):
                with pytest.raises(_ContextOverflowError):
                    await scheduler._handle_streaming("hi", streaming_ui=ui)

    @pytest.mark.asyncio
    async def test_non_overflow_error_still_returned_as_string(self):
        """Non-regression: a generic error is still swallowed into a string."""
        with _patched_scheduler_env():
            scheduler = _make_streaming_scheduler()
            ui = _FakeStreamingUI()
            with patch(
                "koder_agent.core.scheduler.Runner.run_streamed",
                return_value=_FakeStreamResult(_GenericError("boom")),
            ):
                result = await scheduler._handle_streaming("hi", streaming_ui=ui)
        assert "Execution error" in result
        assert scheduler._last_turn_errored is True

    @pytest.mark.asyncio
    async def test_non_overflow_error_keeps_partial_output_and_reports_failure(self):
        """The TUI keeps streamed output and settles the turn as FAILED once."""
        from koder_agent.ui.contracts import SectionPhase

        with _patched_scheduler_env():
            scheduler = _make_streaming_scheduler()
            ui = _FakeStreamingUI()
            with patch(
                "koder_agent.core.scheduler.Runner.run_streamed",
                return_value=_PartialThenErrorStreamResult(),
            ):
                result = await scheduler._handle_streaming("hi", streaming_ui=ui)

        assert "Execution error: boom" in result
        assert result.endswith("Please provide new instructions.")
        assert ui.manager.get_final_text() == "partial output before failure"
        phase, notice = ui.finished
        assert phase is SectionPhase.FAILED
        assert notice.splitlines()[0] == "■ Request failed: boom"
        assert ui.final_text is None


class TestStreamingOverflowEndToEnd:
    @pytest.mark.asyncio
    async def test_streaming_turn_overflow_compacts_and_retries(self):
        """Full handle() on the streaming path: overflow -> compact -> re-run."""
        with _patched_scheduler_env():
            scheduler = _make_streaming_scheduler()

            attempts = {"n": 0}

            async def fake_handle_streaming(
                user_input, *, render_output=True, streaming_ui=None, run_input=None
            ):
                assert render_output is False
                attempts["n"] += 1
                if attempts["n"] == 1:
                    # Simulate the real post-fix behavior: overflow re-raised.
                    raise _ContextOverflowError()
                return "recovered output"

            scheduler._handle_streaming = fake_handle_streaming
            response = await scheduler.handle("do the thing", render_output=False)
            await scheduler.cleanup()

        assert attempts["n"] == 2  # original + one retry
        scheduler._run_auto_compact.assert_called_once()
        assert "recovered output" in response

    @pytest.mark.asyncio
    async def test_streaming_second_overflow_gives_up(self):
        """A second overflow on the retry falls through to terminal error."""
        with _patched_scheduler_env():
            scheduler = _make_streaming_scheduler()

            attempts = {"n": 0}

            async def always_overflow(
                user_input, *, render_output=True, streaming_ui=None, run_input=None
            ):
                assert render_output is False
                attempts["n"] += 1
                raise _ContextOverflowError()

            scheduler._handle_streaming = always_overflow
            response = await scheduler.handle("do the thing", render_output=False)
            await scheduler.cleanup()

        assert attempts["n"] == 2  # original + exactly one retry
        scheduler._run_auto_compact.assert_called_once()
        assert "Execution error" in response
