"""WP6 queue and turn lifecycle on the mounted next host (§3.3 2026-09-24, §11.3)."""

import asyncio
from contextlib import suppress

import pytest
import pytest_asyncio
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from rich.console import Console

from koder_agent.core.queued_input import QueuedInputManager, QueuePhase
from koder_agent.ui.contracts import InputMode, SectionKind
from koder_agent.ui.copy import DEBUG_ONLY_TERMS
from tests.ui.test_host import capture_stream, claim_all_attached, mounted_terminal, until

RUNNING_HEADER = "delivered after the next tool call, or sent when this turn ends"
HELD_SUFFIX = "enter send · alt+↑ edit"
INTERRUPTED = "■ Interrupted · tell Koder what to do differently"


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        yield mounted


def section_texts(host, kind):
    return [section.text for section in host.state.sections if section.kind is kind]


async def next_input(prompt, timeout=2):
    return await asyncio.wait_for(prompt.get_input(), timeout)


async def assert_no_input(prompt, host):
    waiting = asyncio.create_task(prompt.get_input())
    try:
        await until(lambda: host._input_waiter is not None)
        await asyncio.sleep(0.05)
        assert not waiting.done()
    finally:
        waiting.cancel()
        with suppress(asyncio.CancelledError, EOFError):
            await waiting


def semantic_turn(stream, text="partial answer"):
    from koder_agent.core.streaming_display import StreamingDisplayManager

    manager = StreamingDisplayManager(Console())
    manager.handle_text_delta(0, text)
    stream.update_sections(manager)
    return manager


# -- preview (§11.3) -----------------------------------------------------------


@pytest.mark.asyncio
async def test_running_preview_states_delivery_timing_and_lists_items(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        queue.enqueue("first follow-up")
        queue.enqueue("second follow-up")
        lines = host.queue_view.visible_lines()
        assert lines == [
            f"Steer (2) · {RUNNING_HEADER}",
            "↳ first follow-up",
            "↳ second follow-up",
            "esc interrupt and send · alt+↑ edit",
        ]
        text = "\n".join(lines).lower()
        assert "queued: " not in text
        assert not any(term in text for term in DEBUG_ONLY_TERMS)
        assert [entry.text for entry in queue.entries] == ["first follow-up", "second follow-up"]


@pytest.mark.asyncio
async def test_preview_shows_at_most_three_items_and_counts_the_rest(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        for index in range(5):
            queue.enqueue(f"item {index}")
        lines = host.queue_view.visible_lines()
        assert lines[0] == f"Steer (5) · {RUNNING_HEADER}"
        assert lines[1:4] == ["↳ item 0", "↳ item 1", "↳ item 2"]
        assert lines[4] == "+2 more"
        assert lines[5] == "esc interrupt and send · alt+↑ edit"
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()


@pytest.mark.asyncio
async def test_long_or_multiline_item_uses_one_bounded_row_and_keeps_source(terminal):
    _prompt, host, queue, _pipe, output = terminal
    output.size = Size(rows=40, columns=40)
    original = "queued-wrap-alpha-" + "0123456789" * 7 + "\nqueued-second-line"
    queue.enqueue(original)
    lines = host.queue_view.visible_lines()
    item = lines[1]
    assert item.startswith("↳ queued-wrap-alpha")
    assert item.endswith("…")
    from prompt_toolkit.utils import get_cwidth

    assert get_cwidth(item) <= 40
    assert queue.entries[0].text == original


# -- (b) normal completion sends leftovers as one next turn (D1) ---------------


@pytest.mark.asyncio
async def test_plain_turn_completion_sends_queue_as_one_next_turn(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        queue.enqueue("follow up one")
        queue.enqueue("follow up two")
        stream.finish_sections()
    assert not queue.has_pending()
    assert await next_input(prompt) == "follow up one\n\nfollow up two"
    assert "follow up one\n\nfollow up two" in section_texts(host, SectionKind.USER)
    assert host.state.mode is InputMode.RUNNING
    assert queue.recent_events[-1].phase is QueuePhase.SUBMITTED
    # Exactly once: nothing else is waiting to be submitted.
    host.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_commands_are_not_merged_with_chat_and_keep_their_order(terminal):
    prompt, _host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        for text in ("a", "b", "/status", "!pwd", "c"):
            queue.enqueue(text)
    assert [await next_input(prompt) for _ in range(4)] == ["a\n\nb", "/status", "!pwd", "c"]


@pytest.mark.asyncio
async def test_background_turn_end_delivers_to_a_waiting_composer(terminal):
    """A turn the main loop is not awaiting (e.g. cron) must not strand input."""
    prompt, host, queue, _pipe, _output = terminal
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    async with host.capture_stream(queue):
        queue.enqueue("typed during background turn")
    assert await asyncio.wait_for(waiting, 2) == "typed during background turn"
    assert not queue.has_pending()


@pytest.mark.asyncio
async def test_item_being_edited_is_excluded_and_sent_on_its_own(terminal):
    prompt, host, queue, _pipe, _output = terminal
    host.buffer.set_document(Document("independent draft", cursor_position=3))
    async with capture_stream(prompt, queue):
        queue.enqueue("edit me")
        queue.enqueue("send me")
        host.retrieve_queued()
        assert host.buffer.text == "edit me"
    assert await next_input(prompt) == "send me"
    host.state.set_mode(InputMode.IDLE)
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    host.buffer.set_document(Document("edited text"))
    host.submit(host.buffer)
    assert await asyncio.wait_for(waiting, 2) == "edited text"
    assert host.buffer.text == "independent draft"
    assert not queue.has_pending()


@pytest.mark.asyncio
async def test_operation_completion_sends_queue_and_cancel_holds_it(terminal):
    prompt, host, queue, _pipe, _output = terminal

    async def slash_command():
        queue.enqueue("after command")
        return "done"

    assert await host.run_operation(slash_command()) == "done"
    assert await next_input(prompt) == "after command"
    host.state.set_mode(InputMode.IDLE)

    started = asyncio.Event()

    async def slow_command():
        queue.enqueue("kept after cancel")
        started.set()
        await asyncio.sleep(10)

    from koder_agent.ui.host import TerminalOperationCancelledError

    task = asyncio.create_task(host.run_operation(slow_command()))
    await started.wait()
    assert host.request_cancel()
    with pytest.raises(TerminalOperationCancelledError):
        await task
    assert [entry.text for entry in queue.entries] == ["kept after cancel"]
    assert host.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"


# -- (c) cancel / failure keeps the queue --------------------------------------


@pytest.mark.asyncio
async def test_cancel_keeps_queue_draft_and_shows_interrupt_copy(terminal):
    prompt, host, queue, _pipe, _output = terminal
    host.buffer.set_document(Document("my draft 中文", cursor_position=4))
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        queue.enqueue("keep me")
        stream.set_cancel_callback(lambda: None)
        assert host.request_cancel()
        # The scheduler reports the cancelled outcome with its own wording.
        from koder_agent.ui.contracts import SectionPhase

        stream.finish_sections(SectionPhase.CANCELLED, notice="Operation cancelled by user")
    assert host.buffer.text == "my draft 中文"
    assert host.buffer.cursor_position == 4
    assert [entry.text for entry in queue.entries] == ["keep me"]
    notices = section_texts(host, SectionKind.NOTICE)
    assert INTERRUPTED in notices
    assert "Operation cancelled by user" not in notices
    assert not any(text.startswith("✻ Worked") for text in notices)
    lines = host.queue_view.visible_lines()
    # The draft is still there, so Enter would send it rather than the queue.
    assert lines == ["Queued (1) · alt+↑ edit queued", "↳ keep me"]
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_failed_turn_keeps_queue_without_sending(terminal):
    prompt, host, queue, _pipe, _output = terminal
    with pytest.raises(RuntimeError):
        async with capture_stream(prompt, queue):
            queue.enqueue("keep after failure")
            raise RuntimeError("synthetic provider failure")
    assert [entry.text for entry in queue.entries] == ["keep after failure"]
    assert host.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_cancel_then_enter_sends_held_queue_exactly_once(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("held one")
        queue.enqueue("held two")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    assert host.buffer.text == ""
    host.submit(host.buffer)  # Enter on an empty composer sends the queue.
    host.submit(host.buffer)  # A second Enter has nothing left to send.
    assert await asyncio.wait_for(waiting, 2) == "held one\n\nheld two"
    assert section_texts(host, SectionKind.USER).count("held one\n\nheld two") == 1
    assert not queue.has_pending()
    assert host.queue_view.visible_lines() == []
    host.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_enter_with_a_draft_sends_the_draft_and_keeps_the_held_queue(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("still held")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    host.buffer.set_document(Document("new instruction"))
    host.submit(host.buffer)
    assert await asyncio.wait_for(waiting, 2) == "new instruction"
    assert [entry.text for entry in queue.entries] == ["still held"]


@pytest.mark.asyncio
async def test_held_queue_hint_does_not_promise_enter_while_a_draft_exists(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("still held")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
    waiting = asyncio.create_task(prompt.get_input())
    try:
        await until(lambda: host._input_waiter is not None)
        # Enter would send the draft, not the queue, so only offer alt+↑.
        host.buffer.set_document(Document("new instruction"))
        assert host.queue_view.visible_lines()[0] == "Queued (1) · alt+↑ edit queued"
        # Whitespace counts as empty for Enter, so Enter still sends the queue.
        host.buffer.set_document(Document("   \n"))
        assert host.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"
        host.buffer.set_document(Document(""))
        assert host.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"
    finally:
        waiting.cancel()
        with suppress(asyncio.CancelledError, EOFError):
            await waiting


@pytest.mark.asyncio
async def test_turn_end_and_explicit_send_cannot_double_submit(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        queue.enqueue("only once")
    # The turn end already claimed it; an explicit send finds nothing.
    assert host.send_queued() == 0
    assert await next_input(prompt) == "only once"
    host.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, host)
    submitted = [event for event in queue.recent_events if event.phase is QueuePhase.SUBMITTED]
    assert [event.text for event in submitted] == ["only once"]


@pytest.mark.asyncio
async def test_tool_boundary_attachment_is_unchanged_and_not_resent(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        queue.enqueue("rides on the tool result")
        assert claim_all_attached(queue) == ["rides on the tool result"]
        await asyncio.sleep(0)
    await host.flush()
    assert any("rides on the tool result" in text for text in section_texts(host, SectionKind.USER))
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_rotation_keeps_unsent_followups(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        queue.enqueue("claimed but not yet dispatched")
    assert host._followups
    prompt.update_session("other")
    await prompt.start_terminal(QueuedInputManager())
    prompt.update_session("local")
    restored_queue = QueuedInputManager()
    restored = await prompt.start_terminal(restored_queue)
    assert [entry.text for entry in restored_queue.entries] == ["claimed but not yet dispatched"]
    # Restored work is held for an explicit send, never replayed silently.
    assert restored.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"


# -- turn-end line ---------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(2.9, None), (3.0, "✻ Worked for 3s"), (7.6, "✻ Worked for 7s"), (65, "✻ Worked for 1m 05s")],
)
async def test_turn_end_line_reports_work_time_for_completed_model_turns(
    terminal, seconds, expected
):
    prompt, host, queue, _pipe, _output = terminal
    clock = FakeClock()
    host._clock = clock
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        clock.now += seconds
        stream.finish_sections()
    worked = [text for text in section_texts(host, SectionKind.NOTICE) if "Worked" in text]
    assert worked == ([] if expected is None else [expected])


@pytest.mark.asyncio
async def test_turn_end_line_is_dim_and_omitted_for_cancelled_turns(terminal):
    from koder_agent.ui import theme

    prompt, host, queue, _pipe, _output = terminal
    clock = FakeClock()
    host._clock = clock
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        clock.now += 30
    key = next(s.key for s in host.state.sections if s.text.startswith("✻ Worked"))
    assert host._renderables[key].style == theme.rich_style("muted")

    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
        clock.now += 30
    worked = [text for text in section_texts(host, SectionKind.NOTICE) if "Worked" in text]
    assert len(worked) == 1


# -- notices do not overwrite each other ------------------------------------------


@pytest.mark.asyncio
async def test_state_notice_does_not_erase_an_event_notice(terminal):
    _prompt, host, _queue, _pipe, _output = terminal
    host.post_notice("Queued message updated")
    host.notice = "Cancelling turn…"
    assert host.notice == "Cancelling turn…"
    host.dismiss_notice("Cancelling turn…")
    assert host.notice == "Queued message updated"


@pytest.mark.asyncio
async def test_event_notices_expire_and_newer_events_do_not_drop_older_ones(terminal):
    _prompt, host, _queue, _pipe, _output = terminal
    clock = FakeClock()
    host._clock = clock
    host.notice = "Stored conversation available"
    host.post_notice("first receipt")
    host.post_notice("second receipt")
    assert host.notice == "second receipt"
    clock.now += 10
    assert host.notice == "first receipt"
    clock.now += 10
    assert host.notice == "Stored conversation available"


@pytest.mark.asyncio
async def test_restoring_a_saved_notice_reveals_it_without_making_it_sticky(terminal):
    """The Ctrl+C exit prompt saves and restores the previous notice."""
    _prompt, host, _queue, _pipe, _output = terminal
    clock = FakeClock()
    host._clock = clock
    host.post_notice("receipt")
    saved = host.notice
    host.notice = "Press Ctrl+C again to exit"
    assert host.notice == "Press Ctrl+C again to exit"
    host.notice = saved
    assert host.notice == "receipt"
    clock.now += 10
    assert host.notice == ""
    # Restoring an already expired event does not resurrect it either.
    host.notice = "Press Ctrl+C again to exit"
    host.notice = saved
    assert host.notice == ""


@pytest.mark.asyncio
async def test_cancelling_notice_clears_without_erasing_other_notices(terminal):
    prompt, host, queue, _pipe, _output = terminal
    host.notice = "Stored conversation available"
    async with capture_stream(prompt, queue) as stream:
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
        assert host.notice == "Cancelling turn…"
    assert host.notice == "Stored conversation available"


@pytest.mark.asyncio
async def test_queue_notices_use_short_user_copy(terminal):
    prompt, host, queue, _pipe, _output = terminal
    host.retrieve_queued()
    assert host.notice == "Nothing queued to edit"
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("edit me")
        host.retrieve_queued()
        assert host.notice == "Editing queued message · enter save · esc cancel"
        host.submit(host.buffer)
        assert host.notice == "Queued message updated"
        host.retrieve_queued()
        host.request_cancel()
        assert host.notice == "Edit cancelled · message still queued"
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
    for text in (host.notice, *host.queue_view.visible_lines()):
        lowered = text.lower()
        assert "delivery" not in lowered and "unconfirmed" not in lowered
        assert not any(term in lowered for term in DEBUG_ONLY_TERMS)


# -- held items wait for an explicit send (review W3) ------------------------------


async def cancelled_turn(prompt, host, queue, *enqueue):
    async with capture_stream(prompt, queue) as stream:
        for text in enqueue:
            queue.enqueue(text)
        stream.set_cancel_callback(lambda: None)
        assert host.request_cancel()


@pytest.mark.asyncio
async def test_cancelling_a_followup_turn_stops_the_remaining_followups(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        for text in ("a", "!echo danger", "/status"):
            queue.enqueue(text)
    assert await next_input(prompt) == "a"
    await cancelled_turn(prompt, host, queue)
    assert not host._followups
    assert [entry.text for entry in queue.entries] == ["!echo danger", "/status"]
    assert host.queue_view.visible_lines()[0] == f"Queued (2) · {HELD_SUFFIX}"
    await assert_no_input(prompt, host)
    # Enter on an empty composer releases them, in order.
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    host.submit(host.buffer)
    assert await asyncio.wait_for(waiting, 2) == "!echo danger"
    assert await next_input(prompt) == "/status"


@pytest.mark.asyncio
async def test_failed_followup_turn_stops_the_remaining_followups(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        queue.enqueue("a")
        queue.enqueue("!rm -rf build")
    assert await next_input(prompt) == "a"
    with pytest.raises(RuntimeError):
        async with capture_stream(prompt, queue):
            raise RuntimeError("synthetic provider failure")
    assert [entry.text for entry in queue.entries] == ["!rm -rf build"]
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_held_queue_is_not_sent_after_a_new_prompt_finishes(terminal):
    prompt, host, queue, _pipe, _output = terminal
    await cancelled_turn(prompt, host, queue, "stale held")
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    host.buffer.set_document(Document("new instruction"))
    host.submit(host.buffer)
    assert await asyncio.wait_for(waiting, 2) == "new instruction"
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        # The running turn does not promise to deliver kept items.
        assert host.queue_view.visible_lines()[0].endswith(
            "kept until you press enter · alt+↑ edit"
        )
        queue.enqueue("typed during the new turn")
        stream.finish_sections()
    # Only the item queued during the finished turn is sent.
    assert await next_input(prompt) == "typed during the new turn"
    host.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, host)
    assert [entry.text for entry in queue.entries] == ["stale held"]
    assert host.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"


@pytest.mark.asyncio
async def test_held_queue_does_not_ride_on_a_later_tool_result(terminal):
    prompt, host, queue, _pipe, _output = terminal
    await cancelled_turn(prompt, host, queue, "stale held")
    async with capture_stream(prompt, queue):
        queue.enqueue("fresh")
        assert claim_all_attached(queue) == ["fresh"]
    assert [entry.text for entry in queue.entries] == ["stale held"]


@pytest.mark.asyncio
async def test_queue_editing_notice_follows_the_live_mode(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("item 1")
        host.retrieve_queued()
        assert host.notice == "Editing queued message · enter save · esc cancel"
        stream.set_cancel_callback(lambda: None)
    host.state.set_mode(InputMode.IDLE)
    assert host.notice == "Editing queued message · enter send · esc cancel"


@pytest.mark.asyncio
async def test_interrupt_line_uses_the_error_token(terminal):
    from koder_agent.ui import theme
    from koder_agent.ui.contracts import SectionPhase

    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
        stream.finish_sections(SectionPhase.CANCELLED, notice="Operation cancelled by user")
    key = next(s.key for s in host.state.sections if s.text == INTERRUPTED)
    rendered = host._renderables[key].render_section(80)
    assert rendered.style == theme.rich_style("error")


@pytest.mark.asyncio
async def test_queue_header_truncates_with_an_ellipsis_at_narrow_widths(terminal):
    from prompt_toolkit.utils import get_cwidth

    prompt, host, queue, _pipe, output = terminal
    output.size = Size(rows=40, columns=30)
    async with capture_stream(prompt, queue):
        queue.enqueue("short")
        header = host.queue_view.visible_lines()[0]
    assert header.startswith("Steer (1) · ")
    assert header.endswith("…")
    assert get_cwidth(header) <= 30


@pytest.mark.asyncio
async def test_failed_turn_has_no_worked_line_and_holds_the_queue(terminal):
    from koder_agent.ui.contracts import SectionPhase

    prompt, host, queue, _pipe, _output = terminal
    clock = FakeClock()
    host._clock = clock
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        queue.enqueue("wait for me")
        clock.now += 30
        stream.finish_sections(SectionPhase.FAILED, notice="■ Connection lost\nSend again")
    worked = [text for text in section_texts(host, SectionKind.NOTICE) if "Worked" in text]
    assert worked == []
    assert host.queue_held
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_error_returned_as_text_after_complete_sections_holds_the_queue(terminal):
    """Cost ceiling / preflight errors return text; mark_failed keeps the queue."""
    prompt, host, queue, _pipe, _output = terminal
    clock = FakeClock()
    host._clock = clock
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        stream.finish_sections()
        queue.enqueue("do not auto-send")
        clock.now += 30
        stream.mark_failed()
    worked = [text for text in section_texts(host, SectionKind.NOTICE) if "Worked" in text]
    assert worked == []
    assert host.queue_held
    await assert_no_input(prompt, host)
