"""The UI control path must remain separate from scheduler turn admission."""

import asyncio
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.session_flow import _SchedulerState


@pytest.mark.asyncio
async def test_ui_factory_is_used_for_nonstreaming_turns_too():
    scheduler = SimpleNamespace(
        session=SimpleNamespace(session_id="test"),
        streaming=False,
        handle=AsyncMock(return_value="answer"),
    )
    state = _SchedulerState(SimpleNamespace(), scheduler)
    calls = []
    ui = SimpleNamespace()

    @asynccontextmanager
    async def factory(active):
        calls.append(active)
        yield ui

    state.ui_stream_factory = factory
    assert await state.dispatch_handle("question") == "answer"
    assert calls == [scheduler]
    scheduler.handle.assert_awaited_once_with("question", streaming_ui=ui)


@pytest.mark.asyncio
async def test_explicit_ui_or_headless_output_does_not_nest_a_host():
    scheduler = SimpleNamespace(
        session=SimpleNamespace(session_id="test"), handle=AsyncMock(return_value="answer")
    )
    state = _SchedulerState(SimpleNamespace(), scheduler)
    state.ui_stream_factory = lambda _active: pytest.fail("must not create a second UI context")
    ui = object()

    assert await state.dispatch_handle("explicit", streaming_ui=ui) == "answer"
    assert await state.dispatch_handle("headless", render_output=False) == "answer"
    assert scheduler.handle.await_count == 2


@pytest.mark.parametrize(
    ("term", "interactive", "prompt", "print_prompt", "stdin", "stream_input", "expected"),
    [
        ("xterm-256color", True, [], None, None, False, True),
        ("dumb", True, [], None, None, False, False),
        ("xterm-256color", False, [], None, None, False, False),
        ("xterm-256color", True, ["question"], None, None, False, False),
        ("xterm-256color", True, [], ["question"], None, False, False),
        ("xterm-256color", True, [], None, "piped input", False, False),
        ("xterm-256color", True, [], None, None, True, False),
    ],
)
def test_channel_bootstrap_is_deferred_only_for_actual_next_interactive_mode(
    term, interactive, prompt, print_prompt, stdin, stream_input, expected, monkeypatch
):
    from koder_agent.harness.session_flow import _defer_channel_bootstrap_for_tui

    monkeypatch.setenv("TERM", term)

    args = SimpleNamespace(prompt=prompt, print_prompt=print_prompt)
    assert (
        _defer_channel_bootstrap_for_tui(
            args,
            interactive_terminal=interactive,
            stdin_text=stdin,
            has_stream_json_input=stream_input,
        )
        is expected
    )


@pytest.mark.asyncio
async def test_deferred_channel_connection_captures_the_bound_host_handler():
    from koder_agent.harness.session_flow import _bootstrap_channel_servers
    from koder_agent.mcp.elicitation import (
        elicitation_handler_scope,
        get_elicitation_handler,
    )
    from koder_agent.ui.interactions import InputPort

    retained = []

    async def initialize():
        retained.append(get_elicitation_handler())

    async def dispatch(_request):
        return "unused"

    scheduler = SimpleNamespace(_ensure_agent_initialized=initialize)
    port = InputPort("session", "epoch", dispatch)
    try:
        with elicitation_handler_scope() as pre_host:
            await _bootstrap_channel_servers(scheduler, defer_until_ui=True)
            assert retained == []
            with elicitation_handler_scope(input_port=port) as bound:
                await _bootstrap_channel_servers(scheduler, defer_until_ui=False)
                assert retained == [bound]
                assert retained[0] is not pre_host
                assert retained[0]._input_port is port
    finally:
        await port.aclose()


@pytest.mark.asyncio
async def test_resume_picker_uses_owned_form_port_not_legacy_stdin(monkeypatch):
    import koder_agent.utils as utils
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.session_flow import prompt_select_session
    from koder_agent.ui.interactions import InputPort

    async def sessions():
        return [("session-a", "One"), ("session-b", "Two")]

    monkeypatch.setattr(EnhancedSQLiteSession, "list_sessions_with_titles", sessions)
    monkeypatch.setattr(
        utils,
        "picker_arrows_with_titles",
        lambda *_args: (_ for _ in ()).throw(AssertionError("second stdin reader")),
    )
    labels = []

    async def dispatch(request):
        labels.append(request.label)
        assert request.kind == "resume"
        return "1"

    port = InputPort("active", "epoch", dispatch)
    try:
        assert await prompt_select_session(input_port=port) in {"session-a", "session-b"}
        assert len(labels) == 1
        assert "session-a" in labels[0] and "session-b" in labels[0]
    finally:
        await port.aclose()


@pytest.mark.asyncio
async def test_retired_resume_port_cancels_without_fallback(monkeypatch):
    import koder_agent.utils as utils
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.session_flow import prompt_select_session
    from koder_agent.ui.interactions import InputPort

    async def sessions():
        return [("session-a", "One")]

    async def unexpected(_request):
        raise AssertionError("retired input read")

    monkeypatch.setattr(EnhancedSQLiteSession, "list_sessions_with_titles", sessions)
    monkeypatch.setattr(
        utils,
        "picker_arrows_with_titles",
        lambda *_args: (_ for _ in ()).throw(AssertionError("stdin fallback")),
    )
    port = InputPort("active", "epoch", unexpected)
    await port.aclose()
    assert await prompt_select_session(input_port=port) is None


@pytest.mark.asyncio
async def test_command_response_retains_single_presentation_owner():
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from koder_agent.harness.session_flow import _SchedulerState
    from koder_agent.ui.output import PresentationOwnedText

    scheduler = SimpleNamespace(
        session=SimpleNamespace(session_id="s"),
        handle=AsyncMock(return_value="already owned answer"),
    )
    state = _SchedulerState(SimpleNamespace(), scheduler)
    stream = SimpleNamespace()

    @asynccontextmanager
    async def factory(_scheduler):
        yield stream

    state.ui_stream_factory = factory
    result = await state.handle("prompt command")
    assert isinstance(result, PresentationOwnedText)
    assert result == "already owned answer"
    assert scheduler.handle.call_args.kwargs["streaming_ui"] is stream
    plain = await state.handle("headless command", render_output=False)
    assert type(plain) is str


def test_model_owned_response_cannot_be_reinterpreted_as_session_control():
    from koder_agent.harness.session_flow import _parse_session_switch
    from koder_agent.ui.output import PresentationOwnedText

    assert _parse_session_switch(PresentationOwnedText("session_switch:other")) is None
    assert _parse_session_switch(PresentationOwnedText("session_switch_clear:other")) is None
    assert _parse_session_switch("session_switch:other") == ("other", False)


@pytest.mark.asyncio
async def test_startup_update_does_not_block_input_and_cleanup_joins_worker(monkeypatch):
    from koder_agent.harness.session_flow import _check_startup_update, _SessionCleanupOwner

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    printed = []

    def check(*, interactive):
        assert interactive is True
        entered.set()
        try:
            assert release.wait(3)
            return "synthetic available update"
        finally:
            finished.set()

    monkeypatch.setattr("koder_agent.harness.version_info.check_for_update", check)
    monkeypatch.setattr(
        "koder_agent.harness.session_flow.print_reflowable",
        lambda *_args: printed.append(True),
    )
    owner = _SessionCleanupOwner(SimpleNamespace(), bare_mode=False, previous_simple=None)
    owner.update_check_task = asyncio.create_task(_check_startup_update())
    stop = None
    try:
        async with asyncio.timeout(1):
            while not entered.is_set():
                await asyncio.sleep(0.001)
        # The event loop can process input/cancellation while the update server
        # is slow. Cancellation cannot leave the actual synchronous worker live.
        stop = asyncio.create_task(owner._stop_update_check())
        await asyncio.sleep(0.02)
        assert not stop.done()
        assert not finished.is_set()
        release.set()
        await asyncio.wait_for(stop, 1)
        assert finished.is_set()
        assert printed == []
    finally:
        release.set()
        if stop is not None:
            await asyncio.gather(stop, return_exceptions=True)
        await owner._stop_update_check()


@pytest.mark.asyncio
async def test_shell_caller_identifies_its_result_for_suggestions(monkeypatch, tmp_path):
    from koder_agent.harness import session_flow
    from tests.harness.test_session_flow_stdin import (
        _FakeInteractivePrompt,
        _patch_session_flow,
    )

    monkeypatch.chdir(tmp_path)
    _patch_session_flow(monkeypatch, "", stdin_is_tty=True)
    inputs = iter(["!synthetic-command", "exit"])
    suggestion = AsyncMock()

    async def get_input(_self):
        return next(inputs)

    monkeypatch.setattr(_FakeInteractivePrompt, "get_input", get_input)
    monkeypatch.setattr(
        _FakeInteractivePrompt, "refresh_prompt_suggestion", suggestion, raising=False
    )
    monkeypatch.setattr(
        session_flow,
        "execute_shell_command",
        AsyncMock(return_value=SimpleNamespace(output="synthetic command error")),
    )
    code = await session_flow.run_harness_session_flow(first_arg=None, argv=["--bare"])
    assert code == 0
    suggestion.assert_awaited_once_with(
        "!synthetic-command", "synthetic command error", result_kind="shell"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("errored", "cancelled", "marked"), [(True, False, 1), (False, False, 0), (True, True, 0)]
)
async def test_error_reported_as_text_marks_the_stream_failed(errored, cancelled, marked):
    """Cost-ceiling/preflight errors return text; the host must not settle COMPLETE."""
    scheduler = SimpleNamespace(
        session=SimpleNamespace(session_id="test"),
        handle=AsyncMock(return_value="Session cost limit reached"),
        _last_turn_errored=errored,
        _last_turn_cancelled=cancelled,
    )
    state = _SchedulerState(SimpleNamespace(), scheduler)
    calls = []
    ui = SimpleNamespace(
        mark_failed=lambda: calls.append("failed"),
        final_content=object(),
        set_final_text=lambda _text: None,
    )

    @asynccontextmanager
    async def factory(_active):
        yield ui

    state.ui_stream_factory = factory
    await state.dispatch_handle("question")
    assert len(calls) == marked
