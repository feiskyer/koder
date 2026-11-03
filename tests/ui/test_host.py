"""Real prompt-toolkit lifecycle tests with owned pipe input, no model or profile."""

import asyncio
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace

import pytest
import pytest_asyncio
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.text import Text

from koder_agent.core.interactive import InteractivePrompt
from koder_agent.core.queued_input import QueuedInputManager
from koder_agent.ui.contracts import InputMode, SectionKind
from koder_agent.ui.selection import resolve_renderer


class RecordingOutput(DummyOutput):
    def __init__(self):
        self.size = Size(rows=32, columns=80)
        self.writes = []

    def get_size(self):
        return self.size

    def write(self, text):
        self.writes.append(text)

    def write_raw(self, text):
        self.writes.append(text)


def claim_all_attached(queue) -> list[str]:
    """Claim every pending entry and record it as attached to a tool result."""
    claim = queue.claim_pending()
    if claim.entries:
        queue.finish_claim(claim, attached=True)
    return [entry.text for entry in claim.entries]


async def until(predicate, *, timeout=2):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


@asynccontextmanager
async def mounted_terminal():
    output = RecordingOutput()
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=output):
            prompt = InteractivePrompt({"version": "Show version", "help": "Show help"})
            prompt.configure_renderer(resolve_renderer(environ={}))
            queue = QueuedInputManager()
            host = await asyncio.wait_for(prompt.start_terminal(queue), timeout=3)
            try:
                yield prompt, host, queue, pipe, output
            finally:
                await asyncio.wait_for(prompt.aclose(), timeout=3)


@asynccontextmanager
async def capture_stream(prompt, queue):
    """Open one streaming turn on the mounted host, as session_flow does."""
    host = await prompt.start_terminal(queue)
    async with host.capture_stream(queue) as stream:
        yield stream


def stream_text(stream, text, manager=None):
    """Feed model text through the semantic stream port, as the scheduler does."""
    from rich.console import Console

    from koder_agent.core.streaming_display import StreamingDisplayManager

    manager = manager or StreamingDisplayManager(Console())
    manager.handle_text_delta(0, text)
    stream.update_sections(manager)
    stream.flush_sections()
    return manager


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        yield mounted


@pytest.mark.asyncio
async def test_submission_before_runtime_waiter_is_delivered_once(terminal):
    prompt, host, queue, pipe, _output = terminal
    pipe.send_text("!pwd\r")
    await until(lambda: host._pending_submission is not None)
    assert await asyncio.wait_for(prompt.get_input(), 2) == "!pwd"
    assert host._pending_submission is None
    assert not queue.has_pending()
    assert host.app.is_running


@pytest.mark.asyncio
async def test_next_layout_uses_only_owner_local_matching_paint_adapters(terminal):
    from prompt_toolkit.layout import Window

    from koder_agent.ui.window import _copy_body, _supported_body

    _prompt, host, _queue, _pipe, _output = terminal
    original = Window._copy_body
    # Conditional layout branches can expose the same owned Window twice.
    windows = tuple({id(window): window for window in host.app.layout.find_all_windows()}.values())
    adapted = [window for window in windows if window._copy_body.__func__ is _copy_body]
    if _supported_body(original):
        assert host.window_body_adapter_count == len(adapted) > 0
    else:
        assert host.window_body_adapter_count == len(adapted) == 0
    assert Window._copy_body is original


@pytest.mark.asyncio
@pytest.mark.parametrize("notice", ["", "Running command · Esc to stop", "Cancelling turn…"])
async def test_presentation_warning_stays_visible_without_hiding_current_notices(terminal, notice):
    from koder_agent.ui.segments import fragments_text

    prompt, host, _queue, _pipe, _output = terminal
    host.notice = notice
    fallback = "Display fallback: literal content · execution outcome unchanged"

    class BrokenRender:
        def render_section(self, _width, *, detail=False):
            raise ValueError("synthetic layout error")

    key = host.add_output(BrokenRender(), text="retained literal source")
    assert "retained literal source" in fragments_text(host._fragments(key))
    assert host.presentation_degraded
    assert host.notice == notice

    def visible_text():
        screen = host.app.renderer.last_rendered_screen
        if screen is None:
            return ""
        return "\n".join(
            "".join(cells[column].char for column in sorted(cells))
            for _, cells in sorted(screen.data_buffer.items())
        )

    host.invalidate()
    await until(lambda: (notice or fallback) in visible_text())
    if notice:
        assert fallback not in visible_text()
        host.notice = ""
        host.invalidate()
        await until(lambda: fallback in visible_text())
    assert host.buffer.text == ""
    assert host.app.is_running and host._failure is None


@pytest.mark.asyncio
async def test_semantic_fallback_does_not_replace_active_cancellation_notice(terminal):
    _prompt, host, queue, _pipe, _output = terminal
    async with host.capture_stream(queue) as stream:
        host.notice = "Cancelling turn…"
        stream.recover_sections()
        assert stream.semantic_fault and host.presentation_degraded
        assert host.notice == "Cancelling turn…"


@pytest.mark.asyncio
async def test_external_thread_stdout_uses_host_history_without_another_writer():
    import sys

    async with mounted_terminal() as (_prompt, host, _queue, _pipe, output):
        marker = "external-thread-owned-output"
        draft = Document("retained draft 中", cursor_position=5)
        host.buffer.set_document(draft)

        def external_write():
            sys.stdout.write(marker + "\n")
            sys.stdout.flush()

        await asyncio.to_thread(external_write)
        await until(lambda: any(marker in section.text for section in host.state.sections))
        await host.flush()
        sections = [section for section in host.state.sections if marker in section.text]
        assert len(sections) == 1
        assert host.state.is_committed(sections[0].key)
        assert "".join(output.writes).count(marker) == 1
        assert host.buffer.document == draft


@pytest.mark.asyncio
async def test_external_stdout_respects_details_frontier_and_never_executes_controls():
    import sys

    async with mounted_terminal() as (_prompt, host, _queue, _pipe, output):
        host.toggle_details()
        marker = "external-deferred-output"
        sys.stdout.write(marker + "\x1b[2J\x1b]52;c;untrusted\x07\n")
        sys.stdout.flush()
        await until(lambda: any(marker in section.text for section in host.state.sections))
        section = next(section for section in host.state.sections if marker in section.text)
        assert "\x1b" not in section.text and "\x07" not in section.text
        assert not host.state.is_committed(section.key)
        host.toggle_details()
        await host.flush()
        assert host.state.is_committed(section.key)
        assert marker in "".join(output.writes)
        assert "\x1b]52;c;untrusted\x07" not in "".join(output.writes)


@pytest.mark.asyncio
async def test_retired_task_raw_stdout_cannot_borrow_the_next_capture():
    import sys

    from rich.console import Console

    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.output import bind_output, reset_output

    release = asyncio.Event()

    async def late_producer():
        await release.wait()
        print("retired-owner-raw", flush=True)
        print_reflowable(Console(), Text("retired-owner-rich"))

    async with mounted_terminal() as (_prompt, old_host, _queue, _pipe, _output):
        token = bind_output(old_host)
        try:
            producer = asyncio.create_task(late_producer())
        finally:
            reset_output(token)
    try:
        async with mounted_terminal() as (_prompt, host, _queue, _pipe, output):
            release.set()
            await producer
            sys.stdout.flush()
            await asyncio.sleep(0)
            await host.flush()
            assert not any("retired-owner" in section.text for section in host.state.sections)
            assert "retired-owner" not in "".join(output.writes)
    finally:
        release.set()
        await asyncio.gather(producer, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("details", [False, True])
async def test_semantic_output_cannot_overtake_flushed_or_deferred_stdout(details):
    from rich.console import Console

    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.output import bind_output, reset_output
    from koder_agent.ui.segments import fragments_text

    async with mounted_terminal() as (_prompt, host, _queue, _pipe, _output):
        token = bind_output(host)
        try:
            if details:
                host.toggle_details()
            print("raw-first", flush=True)
            await asyncio.sleep(0)
            print("raw-second", flush=True)
            print_reflowable(Console(), Text("rich-third"))
            await asyncio.sleep(0)
            rendered = [
                fragments_text(host._fragments(section.key)) for section in host.state.sections
            ]
            assert len(rendered) == 3
            assert "raw-first" in rendered[0]
            assert "raw-second" in rendered[1]
            assert "rich-third" in rendered[2]
        finally:
            reset_output(token)


@pytest.mark.asyncio
async def test_enter_during_history_flush_cannot_strand_the_input_waiter(terminal, monkeypatch):
    prompt, host, _queue, _pipe, _output = terminal
    entered, release = asyncio.Event(), asyncio.Event()
    original_flush = host.flush

    async def gated_flush():
        entered.set()
        await release.wait()
        await original_flush()

    monkeypatch.setattr(host, "flush", gated_flush)
    waiting = asyncio.create_task(prompt.get_input())
    await entered.wait()
    host.buffer.set_document(Document("submitted during flush"))
    host.submit(host.buffer)
    release.set()
    assert await asyncio.wait_for(waiting, 1) == "submitted during flush"
    assert host._pending_submission is None


@pytest.mark.asyncio
async def test_concurrent_session_rotation_creates_only_one_replacement(monkeypatch):
    from koder_agent.ui import host as host_module

    prompt = InteractivePrompt({})
    prompt.configure_renderer(resolve_renderer(environ={}))
    entered, release = asyncio.Event(), asyncio.Event()
    closes = []

    class OldHost:
        state = SimpleNamespace(owner=SimpleNamespace(session_id="old"))

        async def aclose(self):
            closes.append(True)
            entered.set()
            await release.wait()

    created = []

    class Replacement:
        def __init__(self, _prompt, *, session_id, **_kwargs):
            self.state = SimpleNamespace(owner=SimpleNamespace(session_id=session_id))
            self.closed = False
            created.append(self)

        async def start(self):
            await asyncio.sleep(0)

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr(host_module, "TerminalHost", Replacement)
    prompt._terminal_host = OldHost()
    prompt.session_id = "new"
    first = asyncio.create_task(prompt.start_terminal())
    await entered.wait()
    second = asyncio.create_task(prompt.start_terminal())
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(first, second)
    assert len(closes) == len(created) == 1
    assert results[0] is results[1] is created[0]
    await prompt.aclose()


@pytest.mark.asyncio
async def test_commands_and_stream_share_one_application_and_preserve_draft(terminal):
    prompt, host, queue, pipe, output = terminal
    app = host.app
    buffer = host.buffer
    first = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    pipe.send_text("!pwd\r")
    assert await asyncio.wait_for(first, 2) == "!pwd"
    assert host.app is app and app.is_running
    await prompt.show_result("/synthetic/workspace", kind="shell")

    async with capture_stream(prompt, queue) as stream:
        pipe.send_text("中文 draft")
        await until(lambda: buffer.text == "中文 draft")
        manager = stream_text(stream, "Streaming **answer**")
        await host.flush()
        assert any("bold" in style for style, _ in host.visible_fragments())
        stream_text(stream, "\n\nFinal answer", manager)

    assert host.app is app and host.buffer is buffer
    assert app.is_running
    assert buffer.text == "中文 draft"
    assert host.state.draft.text == "中文 draft"
    assert host.state.pending_commits() == []
    assert "Final answer" in output.writes
    assert not any(part.startswith("[('") for part in output.writes)
    assert [section.kind for section in host.state.sections] == [
        SectionKind.USER,
        SectionKind.SHELL,
        # The empty stream placeholder is sealed before semantic blocks arrive.
        SectionKind.OPAQUE,
        SectionKind.ASSISTANT,
        SectionKind.ASSISTANT,
    ]
    second = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    pipe.send_text("\r")
    assert await asyncio.wait_for(second, 2) == "中文 draft"
    assert host.app is app and app.is_running


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["shell", "command"])
async def test_oversized_literal_result_keeps_a_bounded_truthful_details_prefix(terminal, kind):
    from koder_agent.ui.segments import fragments_text

    prompt, host, _queue, _pipe, output = terminal
    source = "LARGE_DETAILS_HEAD\n" + "x" * (3 * 1024 * 1024) + "\nUNRETAINED_TAIL"
    await prompt.show_result(source, kind=kind)
    assert host.state.pending_commits() == []
    native_before = "".join(output.writes).count("LARGE_DETAILS_HEAD")
    host.state.open_details()
    # The whole pager document, not only the rows that fit the viewport.
    details = host.details_text()
    assert "LARGE_DETAILS_HEAD" in fragments_text(host.visible_fragments())
    assert "LARGE_DETAILS_HEAD" in details
    assert "only the beginning of this output was kept" in details
    assert "UNRETAINED_TAIL" not in details
    assert len(host.state.sections[-1].text) <= 64 * 1024
    retained = host._renderables[host.state.sections[-1].key]
    assert retained.text == host.state.sections[-1].text
    assert source.endswith("UNRETAINED_TAIL") and len(source) > 3 * 1024 * 1024
    host.state.close_details()
    await host.flush()
    assert "".join(output.writes).count("LARGE_DETAILS_HEAD") == native_before


@pytest.mark.asyncio
async def test_details_defer_new_history_and_restore_same_composer(terminal):
    prompt, host, _queue, _pipe, _output = terminal
    host.buffer.set_document(Document("unfinished", cursor_position=4))
    host.add_output(Text("already committed"), kind=SectionKind.NOTICE)
    await host.flush()
    host.toggle_details()
    key = host.add_output(Text("arrived during details"), kind=SectionKind.NOTICE)
    await host.flush()
    assert host.state.details_open
    assert key not in host.state._committed
    assert host.buffer.text == "unfinished"
    host.toggle_details()
    await host.flush()
    assert key in host.state._committed
    assert host.buffer.text == "unfinished"
    assert host.buffer.cursor_position == 4
    assert host.app.layout.current_control is host.input_control


@pytest.mark.asyncio
async def test_approval_uses_separate_buffer_and_cannot_submit_chat(terminal):
    prompt, host, queue, pipe, _output = terminal
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    host.buffer.set_document(Document("keep chat draft", cursor_position=4))
    approval = asyncio.create_task(queue.approval_broker.request("Allow command?"))
    await until(lambda: host.state.interaction is not None)
    assert host.app.current_buffer is host.response_buffer
    pipe.send_text("n\r")
    assert await asyncio.wait_for(approval, 2) == "n"
    await until(lambda: host.state.interaction is None)
    assert not waiting.done()
    assert host.buffer.text == "keep chat draft"
    assert host.buffer.cursor_position == 4
    assert "n" not in list(prompt.history.get_strings())
    waiting.cancel()
    with suppress(asyncio.CancelledError):
        await waiting


@pytest.mark.asyncio
async def test_secret_uses_owned_masked_buffer_without_history_or_undo(terminal):
    prompt, host, _queue, pipe, output = terminal
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    host.buffer.set_document(Document("keep draft"))

    async def ask():
        async with host.input_port.session("secret") as lease:
            return await lease.read("Vault passphrase: ")

    task = asyncio.create_task(ask())
    await until(lambda: host.state.interaction is not None)
    assert host.interaction_secret
    secret = "fixture-hidden-passphrase"
    pipe.send_text(secret)
    await until(lambda: host.response_buffer.text == secret)
    await until(lambda: "****" in "".join(output.writes))
    assert secret not in "".join(output.writes)
    pipe.send_text("\r")
    assert await asyncio.wait_for(task, 2) == secret
    await until(lambda: host.state.interaction is None)
    host.response_buffer.undo()
    assert host.response_buffer.text == ""
    assert host.buffer.text == "keep draft"
    assert secret not in "".join(output.writes)
    assert secret not in list(prompt.history.get_strings())
    assert not waiting.done()
    waiting.cancel()
    with suppress(asyncio.CancelledError):
        await waiting


@pytest.mark.asyncio
async def test_approval_response_bypasses_the_held_turn_admission_lock(terminal):
    from koder_agent.harness.session_flow import _SchedulerState

    _prompt, host, queue, pipe, _output = terminal

    async def handle(_prompt, **_kwargs):
        return await queue.approval_broker.request("Approve while turn lock is held?")

    scheduler = SimpleNamespace(session=SimpleNamespace(session_id="test"), handle=handle)
    scheduler_state = _SchedulerState(SimpleNamespace(), scheduler)

    @asynccontextmanager
    async def stream_factory(_active):
        async with host.capture_stream(queue) as controller:
            yield controller

    scheduler_state.ui_stream_factory = stream_factory
    task = asyncio.create_task(scheduler_state.dispatch_handle("request"))
    await until(lambda: host.state.interaction is not None)
    assert scheduler_state._lifecycle_lock.locked()
    pipe.send_text("n\r")
    assert await asyncio.wait_for(task, 2) == "n"
    assert not scheduler_state._lifecycle_lock.locked()
    assert host.app.is_running


@pytest.mark.asyncio
async def test_whole_form_lease_serializes_a_concurrent_approval(terminal):
    _prompt, host, queue, pipe, _output = terminal
    answers = []

    async def form():
        async with host.input_port.session("form") as lease:
            answers.append(await lease.read("First", default="one"))
            answers.append(await lease.read("Second", default="two"))

    form_task = asyncio.create_task(form())
    await until(lambda: host.state.interaction is not None)
    approval = asyncio.create_task(queue.approval_broker.request("Permission"))
    pipe.send_text("\r")
    await until(
        lambda: host.state.interaction is not None and host.state.interaction.prompt == "Second"
    )
    assert not approval.done()
    pipe.send_text("\r")
    await asyncio.wait_for(form_task, 2)
    assert answers == ["one", "two"]
    await until(
        lambda: host.state.interaction is not None and host.state.interaction.prompt == "Permission"
    )
    pipe.send_text("n\r")
    assert await asyncio.wait_for(approval, 2) == "n"


@pytest.mark.asyncio
async def test_close_retires_input_and_joins_the_application(terminal):
    prompt, host, _queue, _pipe, _output = terminal

    async def read():
        async with host.input_port.session("form") as lease:
            return await lease.read("Pending")

    task = asyncio.create_task(read())
    await until(lambda: host.state.interaction is not None)
    await asyncio.wait_for(prompt.aclose(), 2)
    with pytest.raises(EOFError):
        await task
    assert host.closed and host.state.closed
    assert host._run_task.done()
    assert not host.app.is_running
    await prompt.aclose()


@pytest.mark.asyncio
async def test_close_commits_completed_history_even_when_details_are_open(terminal):
    prompt, host, _queue, _pipe, output = terminal
    host.toggle_details()
    key = host.add_output(Text("must survive shutdown"), kind=SectionKind.NOTICE)
    assert key not in host.state._committed
    await asyncio.wait_for(prompt.aclose(), 2)
    assert key in host.state._committed
    assert "must survive shutdown" in output.writes
    assert host.closed


@pytest.mark.asyncio
async def test_exit_request_drains_pending_history_before_stopping_application(terminal):
    _prompt, host, _queue, _pipe, output = terminal
    key = host.add_output(Text("pending at exit"), kind=SectionKind.NOTICE)
    host.request_exit()
    await asyncio.wait_for(host.aclose(), 2)
    assert host.exit_requested
    assert key in host.state._committed
    assert "pending at exit" in output.writes
    assert host.closed


@pytest.mark.asyncio
async def test_manual_operation_cancellation_joins_cleanup_without_exiting_host(terminal):
    from koder_agent.ui.host import TerminalOperationCancelledError

    _prompt, host, _queue, pipe, _output = terminal
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def operation():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()

    task = asyncio.create_task(host.run_operation(operation()))
    await started.wait()
    assert host.request_cancel()
    await cleaning.wait()
    assert not task.done()
    assert host.app.is_running
    pipe.send_text("draft during cleanup")
    await until(lambda: host.buffer.text == "draft during cleanup")
    release.set()
    with pytest.raises(TerminalOperationCancelledError):
        await asyncio.wait_for(task, 2)
    assert host.app.is_running
    assert host.buffer.text == "draft during cleanup"
    assert host.state.mode is InputMode.IDLE


@pytest.mark.asyncio
async def test_parent_cancellation_is_not_relabelled_as_manual_operation_cancel(terminal):
    _prompt, host, _queue, _pipe, _output = terminal
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def operation():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    task = asyncio.create_task(host.run_operation(operation()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()
    assert host._operation_task is None


@pytest.mark.asyncio
async def test_voice_submission_does_not_exit_the_application(terminal):
    prompt, host, _queue, _pipe, _output = terminal
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    app = host.app
    token = host.begin_voice()
    host.finish_voice(token, "voice input")
    assert await asyncio.wait_for(waiting, 2) == "voice input"
    assert host.app is app and app.is_running


@pytest.mark.asyncio
async def test_voice_changed_context_preserves_result_without_overwriting_draft(terminal):
    _prompt, host, _queue, _pipe, _output = terminal
    token = host.begin_voice()
    host.buffer.set_document(Document("new draft", cursor_position=3))
    host.finish_voice(token, "voice result")
    assert host.buffer.text == "new draft"
    assert host.buffer.cursor_position == 3
    assert host._restored == ["voice result"]
    host.retrieve_restored()
    assert host.buffer.text == "voice result"
    assert host._restored == ["new draft"]


@pytest.mark.asyncio
async def test_stream_cancellation_is_control_not_a_new_submission(terminal):
    prompt, host, queue, _pipe, _output = terminal
    cancelled = []
    async with capture_stream(prompt, queue) as stream:
        stream.set_cancel_callback(lambda: cancelled.append(True))
        assert host.request_cancel()
        assert host.state.mode is InputMode.CANCELLING
        assert cancelled == [True]
        stream_text(stream, "Cancelled after partial output")
    assert host.state.mode is InputMode.IDLE
    assert not queue.has_pending()
    assert host.app.is_running


@pytest.mark.asyncio
async def test_escape_dismisses_completion_before_cancelling_stream(terminal):
    from prompt_toolkit.completion import WordCompleter

    prompt, host, queue, pipe, _output = terminal
    cancelled = []
    host.app.ttimeoutlen = 0.01
    host.app.timeoutlen = 0.01
    host.buffer.completer = WordCompleter(["sample_completion"])
    async with capture_stream(prompt, queue) as stream:
        stream.set_cancel_callback(lambda: cancelled.append(True))
        host.buffer.set_document(Document("sample"))
        host.buffer.start_completion()
        await until(lambda: host.buffer.complete_state is not None)
        pipe.send_text("\x1b")
        await until(lambda: host.buffer.complete_state is None)
        assert cancelled == []
        assert host.buffer.text == "sample"
        pipe.send_text("\x1b")
        await until(lambda: cancelled == [True])


@pytest.mark.asyncio
async def test_next_keeps_queue_on_cancel_and_queue_editor_restores_exact_draft(terminal):
    prompt, host, queue, _pipe, _output = terminal
    host.buffer.set_document(Document("original 中文 draft", cursor_position=3))
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("!different input type")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
    assert host.buffer.text == "original 中文 draft"
    assert queue.has_pending()
    host.retrieve_queued()
    assert host.buffer.text == "!different input type"
    assert not queue.has_pending()
    host.buffer.set_document(Document("edited but cancelled"))
    assert host.request_cancel()
    assert host.buffer.text == "original 中文 draft"
    assert host.buffer.cursor_position == 3
    assert queue.entries[0].text == "!different input type"


@pytest.mark.asyncio
async def test_explicit_queue_submission_does_not_merge_another_draft(terminal):
    prompt, host, queue, _pipe, _output = terminal
    host.buffer.set_document(Document("keep independent draft", cursor_position=4))
    queue.enqueue("/status")
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    assert host.buffer.text == "keep independent draft"
    host.retrieve_queued()
    host.submit(host.buffer)
    assert await asyncio.wait_for(waiting, 2) == "/status"
    assert host.buffer.text == "keep independent draft"
    assert host.buffer.cursor_position == 4
    assert not queue.has_pending()


@pytest.mark.asyncio
async def test_approval_details_are_scrollable_and_enter_cannot_approve_them(terminal):
    _prompt, host, queue, pipe, _output = terminal
    host.buffer.set_document(Document("keep draft", cursor_position=2))
    target = "exact target " + "x" * 400 + " end-of-target"
    task = asyncio.create_task(queue.approval_broker.request("Permission required", details=target))
    await until(lambda: host.state.interaction is not None)
    host.toggle_details()
    assert host.interaction_details_open
    assert "end-of-target" in "".join(text for _, text in host.visible_fragments())
    assert host.app.layout.current_control is host.stream_control
    pipe.send_text("\r")
    await until(lambda: not host.interaction_details_open)
    assert not task.done()
    assert host.app.current_buffer is host.response_buffer
    pipe.send_text("n\r")
    assert await asyncio.wait_for(task, 2) == "n"
    await until(lambda: host.state.interaction is None)
    assert host.buffer.text == "keep draft"
    assert host.buffer.cursor_position == 2
    assert not queue.has_pending()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["idle", "stream", "approval"])
async def test_narrow_resize_keeps_focused_editor_and_independent_draft(terminal, mode):
    prompt, host, queue, pipe, output = terminal
    text = "\n".join(f"draft line {index} 中文 " + "wide text " * 8 for index in range(14))
    draft = Document(text, cursor_position=len(text) - 7)
    host.buffer.set_document(draft)
    approval = None
    response = Document("n", cursor_position=1)
    queued = [f"queued-{i} 中文 " + ("pending text " * 15).rstrip() for i in range(8)]

    @asynccontextmanager
    async def operation():
        if mode == "idle":
            yield
        else:
            async with capture_stream(prompt, queue) as stream:
                stream_text(stream, "\n\n".join(f"stream line {i}" for i in range(40)))
                for entry in queued:
                    queue.enqueue(entry)
                yield

    try:
        async with operation():
            if mode == "approval":
                approval = asyncio.create_task(
                    queue.approval_broker.request(
                        "Permission required: run_shell\n"
                        + "\n".join(f"request line {i}" for i in range(10))
                        + "\nAllow? [y/n]",
                        details="Working directory: synthetic\nexact target",
                    )
                )
                await until(lambda: host.state.interaction is not None)
                host.response_buffer.set_document(response)

            for columns, rows in (
                (160, 48),
                (100, 32),
                (72, 24),
                (60, 12),
                (72, 24),
                (100, 32),
                (160, 48),
            ):
                output.size = Size(rows=rows, columns=columns)
                painted = asyncio.Event()

                def after_render(_app):
                    painted.set()

                host.app.after_render += after_render
                try:
                    host.invalidate()
                    await asyncio.wait_for(painted.wait(), 2)
                finally:
                    host.app.after_render -= after_render
                screen = host.app.renderer.last_rendered_screen
                focused = host.app.layout.current_window
                position = screen.visible_windows_to_write_positions.get(focused)
                assert position is not None, (mode, columns, rows, "focused editor disappeared")
                assert position.height >= 1
                cursor = screen.get_cursor_position(focused)
                assert position.ypos <= cursor.y < position.ypos + position.height
                assert 0 <= cursor.y < rows
                assert 0 <= cursor.x < columns
                assert host.buffer.document == draft
                if mode == "approval":
                    assert host.app.current_buffer is host.response_buffer
                    assert host.response_buffer.document == response
                    assert not approval.done()
                else:
                    assert host.app.current_buffer is host.buffer
            if approval is not None:
                pipe.send_text("\r")
                assert await asyncio.wait_for(approval, 2) == "n"
                await until(lambda: host.state.interaction is None)
                assert host.buffer.document == draft
            assert [entry.text for entry in queue.entries] == ([] if mode == "idle" else queued)
    finally:
        if approval is not None and not approval.done():
            approval.cancel()
            with suppress(asyncio.CancelledError):
                await approval


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_large_bracketed_paste_keeps_exact_unicode_and_is_never_implicit_submit(
    terminal, streaming
):
    prompt, host, queue, pipe, output = terminal
    output.size = Size(rows=12, columns=60)
    text = "\n".join(
        f"paste-{index:03d}: 中文 e\u0301 👩\u200d💻 " + "body" * 16 for index in range(120)
    )

    @asynccontextmanager
    async def operation():
        if streaming:
            async with capture_stream(prompt, queue) as stream:
                stream_text(stream, "active model output")
                yield
        else:
            yield

    token = "[Pasted text #1 +120 lines]"
    async with operation():
        pipe.send_text("\x1b[200~" + text + "\x1b[201~")
        # Folded for display (P2-16); the source is kept exactly, never cut.
        await until(lambda: host.buffer.text == token)
        assert host.buffer.cursor_position == len(token)
        assert prompt._paste_store.expand(host.buffer.text) == text
        assert host._pending_submission is None
        assert not queue.has_pending()
        assert host.app.current_buffer is host.buffer
    assert host.buffer.text == token
    assert prompt._paste_store.expand(host.buffer.text) == text
    assert not queue.has_pending()


@pytest.mark.asyncio
async def test_no_color_rebuilds_live_fragments_without_foreground_or_background(
    terminal, monkeypatch
):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        stream_text(stream, "# Styled heading\n\n`styled literal`")
        await host.flush()
        assert any("fg:" in style for style, _ in host.visible_fragments())
        monkeypatch.setenv("NO_COLOR", "")
        assert all(
            "fg:" not in style and "bg:" not in style for style, _ in host.visible_fragments()
        )


@pytest.mark.asyncio
async def test_paint_reads_chrome_snapshot_not_configuration_files(terminal, monkeypatch):
    import threading

    prompt, host, _queue, _pipe, _output = terminal
    main_thread = threading.get_ident()
    original = host._chrome_service.load
    calls = []

    def check_background_load():
        calls.append(threading.get_ident())
        assert calls[-1] != main_thread
        return original()

    monkeypatch.setattr(host._chrome_service, "load", check_background_load)
    monkeypatch.setattr(
        prompt._config_service,
        "load",
        lambda: (_ for _ in ()).throw(AssertionError("paint read live config")),
    )
    host.chrome.request()
    await until(lambda: bool(calls))
    for _ in range(5):
        host.invalidate()
        await asyncio.sleep(0.015)
    assert host.app.is_running
    assert host._failure is None


@pytest.mark.asyncio
async def test_session_roundtrip_preserves_draft_and_moves_only_unclaimed_queue(terminal):
    from prompt_toolkit.selection import SelectionState, SelectionType

    prompt, first_host, first_queue, _pipe, _output = terminal
    draft = Document(
        "中文 independent draft",
        cursor_position=4,
        selection=SelectionState(1, SelectionType.LINES),
    )
    first_host.buffer.set_document(draft)
    first_host.buffer.selection_state = draft.selection
    first_queue.enqueue("already claimed")
    claimed = first_queue.claim_pending()
    first_queue.enqueue("!still queued")
    prompt.update_session("session-b")
    second = await prompt.start_terminal(QueuedInputManager())
    assert first_host.closed
    assert second.buffer.text == ""
    assert claim_all_attached(first_queue) == []
    assert first_queue.finish_claim(claimed, attached=True)
    second.buffer.set_document(Document("draft B"))
    prompt.update_session("local")
    restored_queue = QueuedInputManager()
    restored = await prompt.start_terminal(restored_queue)
    assert second.closed
    assert restored.buffer.text == draft.text
    assert restored.buffer.cursor_position == draft.cursor_position
    assert restored.buffer.selection_state.original_cursor_position == 1
    assert restored.buffer.selection_state.type is SelectionType.LINES
    assert [entry.text for entry in restored_queue.entries] == ["!still queued"]


@pytest.mark.asyncio
async def test_renderer_failure_signals_foreground_cancellation_before_retirement(terminal):
    prompt, host, queue, _pipe, _output = terminal
    cancelled = []
    async with capture_stream(prompt, queue) as stream:
        stream.set_cancel_callback(lambda: cancelled.append(True))
        host.app.exit(exception=RuntimeError("synthetic renderer failure"))
        await until(lambda: host.closed)
        assert cancelled == [True]
    with pytest.raises(RuntimeError, match="Terminal rendering failed"):
        await host.get_input()


@pytest.mark.asyncio
async def test_repaint_exception_fails_the_host_instead_of_a_nested_enter_prompt(
    terminal, monkeypatch
):
    """J17: a raising repaint must not open prompt_toolkit's "Press ENTER" prompt
    (which kept raw mode after exit); it retires the host as a render failure."""
    prompt, host, _queue, _pipe, output = terminal
    armed = []
    original = type(host).visible_fragments

    def exploding(self):
        if armed:
            raise RuntimeError("synthetic repaint failure")
        return original(self)

    monkeypatch.setattr(type(host), "visible_fragments", exploding)
    armed.append(True)
    host.invalidate()
    await until(lambda: host.closed)
    assert isinstance(host._failure, RuntimeError)
    assert "Press ENTER" not in "".join(output.writes)
    with pytest.raises(RuntimeError, match="Terminal rendering failed"):
        await host.get_input()
    armed.clear()


@pytest.mark.asyncio
async def test_queued_multiline_preview_is_bounded_without_flattening_or_changing_source(
    terminal,
):
    _prompt, host, queue, _pipe, output = terminal
    output.size = Size(rows=40, columns=72)
    original = "queued-wrap-alpha-" + "0123456789" * 7 + "-omega\nqueued-second-line"
    queue.enqueue(original)
    lines = host.queue_view.visible_lines()
    # One "↳" row per item (§11.3): later lines are marked, never joined in.
    assert lines[0].startswith("Steer (1) · ")
    assert lines[1].startswith("↳ queued-wrap-alpha") and lines[1].endswith("…")
    assert "queued-second-line" not in "\n".join(lines)
    assert len(lines) <= 4
    assert queue.entries[0].text == original


@pytest.mark.asyncio
async def test_semantic_projection_failure_preserves_literal_source_and_releases_turn(
    terminal, monkeypatch
):
    from rich.console import Console

    from koder_agent.core.streaming_display import StreamingDisplayManager
    from koder_agent.ui.adapters import StreamingPresentationAdapter

    prompt, host, queue, _pipe, _output = terminal
    manager = StreamingDisplayManager(Console())
    manager.handle_text_delta(0, "exact source after a display failure")

    def broken_projection(*_args, **_kwargs):
        raise ValueError("synthetic projection failure")

    monkeypatch.setattr(StreamingPresentationAdapter, "sync", broken_projection)
    async with capture_stream(prompt, queue) as stream:
        stream.update_sections(manager)
        stream.finish_sections()
    assert host.active_stream is None
    assert stream.ended
    assert host.state.mode is InputMode.IDLE
    assert any(
        section.text == "exact source after a display failure" for section in host.state.sections
    )
    assert host.app.is_running


@pytest.mark.asyncio
async def test_typing_spaces_uses_cached_voice_configuration(terminal):
    prompt, host, _queue, pipe, _output = terminal

    def forbidden_config_read():
        raise AssertionError("Space read voice config synchronously")

    prompt._voice_controller.config_getter = forbidden_config_read
    pipe.send_text("words with ordinary spaces")
    await until(lambda: host.buffer.text == "words with ordinary spaces")
    assert host._failure is None


@pytest.mark.asyncio
async def test_slow_first_frame_receipt_does_not_block_input_and_is_joined(tmp_path, monkeypatch):
    import threading

    from koder_agent.ui.selection import RendererProbe

    entered, release = threading.Event(), threading.Event()
    threads = []
    original = RendererProbe.record_first_frame

    def delayed(probe, *args, **kwargs):
        threads.append(threading.get_ident())
        entered.set()
        assert release.wait(3)
        return original(probe, *args, **kwargs)

    monkeypatch.setattr(RendererProbe, "record_first_frame", delayed)
    monkeypatch.setenv("TERM", "xterm-256color")
    receipt = tmp_path / "frame.json"
    monkeypatch.setenv("KODER_TUI_PROBE_PATH", str(receipt))
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=RecordingOutput()):
            prompt = InteractivePrompt({})
            prompt.configure_renderer(resolve_renderer(environ={}))
            try:
                host = await prompt.start_terminal(QueuedInputManager())
                await until(entered.is_set)
                pipe.send_text("input while receipt waits")
                await until(lambda: host.buffer.text == "input while receipt waits")
                assert threads == [threads[0]] and threads[0] != threading.get_ident()
                closing = asyncio.create_task(prompt.aclose())
                await asyncio.sleep(0.02)
                assert not closing.done()
                release.set()
                await asyncio.wait_for(closing, 2)
                assert receipt.is_file()
            finally:
                release.set()
                await prompt.aclose()


@pytest.mark.asyncio
async def test_rotation_preserves_the_active_queue_editor_and_its_saved_draft(terminal):
    from prompt_toolkit.selection import SelectionState

    prompt, host, queue, _pipe, _output = terminal
    host.buffer.set_document(Document("independent draft", cursor_position=4))
    host.buffer.selection_state = SelectionState(1)
    queue.enqueue("original queued request")
    host.retrieve_queued()
    host.buffer.set_document(Document("edited queued request", cursor_position=3))
    prompt.update_session("other")
    await prompt.start_terminal(QueuedInputManager())
    prompt.update_session("local")
    restored_queue = QueuedInputManager()
    restored = await prompt.start_terminal(restored_queue)
    assert restored.buffer.text == "edited queued request"
    assert restored.buffer.cursor_position == 3
    assert restored._queue_edit is not None
    assert restored.request_cancel()
    assert restored.buffer.text == "independent draft"
    assert restored.buffer.cursor_position == 4
    assert restored.buffer.selection_state.original_cursor_position == 1
    assert [entry.text for entry in restored_queue.entries] == ["original queued request"]


@pytest.mark.asyncio
async def test_rotation_retains_accepted_unconsumed_input_without_automatic_replay(terminal):
    prompt, host, _queue, _pipe, _output = terminal
    host.buffer.set_document(Document("accepted before switch"))
    host.submit(host.buffer)
    assert host._pending_submission == "accepted before switch"
    prompt.update_session("other")
    other = await prompt.start_terminal(QueuedInputManager())
    assert other._pending_submission is None and not other.queue_manager.has_pending()
    prompt.update_session("local")
    restored = await prompt.start_terminal(QueuedInputManager())
    assert restored._pending_submission is None
    assert [entry.text for entry in restored.queue_manager.entries] == ["accepted before switch"]
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: restored._input_waiter is not None)
    assert not waiting.done()
    restored.retrieve_queued()
    restored.submit(restored.buffer)
    assert await asyncio.wait_for(waiting, 2) == "accepted before switch"
    assert not restored.queue_manager.has_pending()


@pytest.mark.asyncio
async def test_history_commit_acknowledges_an_actual_synchronous_write(terminal, monkeypatch):
    from prompt_toolkit.application.current import get_app_or_none

    _prompt, host, _queue, _pipe, output = terminal
    original = host.state.mark_committed
    receipts = []

    def acknowledge(key, revision):
        if host.state.section(key).text == "write-before-ack":
            assert get_app_or_none() is host.app
            assert "write-before-ack" in "".join(output.writes)
            receipts.append(key)
        return original(key, revision)

    monkeypatch.setattr(host.state, "mark_committed", acknowledge)
    key = host.add_output(Text("write-before-ack"), text="write-before-ack")
    await host.flush()
    assert receipts == [key]


@pytest.mark.asyncio
async def test_rotation_retains_submission_while_delivery_waits_for_flush(terminal, monkeypatch):
    prompt, host, _queue, _pipe, _output = terminal
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    entered, release = asyncio.Event(), asyncio.Event()
    original = host.flush
    first = True

    async def gated_flush():
        nonlocal first
        if first:
            first = False
            entered.set()
            await release.wait()
        await original()

    monkeypatch.setattr(host, "flush", gated_flush)
    host.buffer.set_document(Document("accepted during handoff"))
    host.submit(host.buffer)
    await entered.wait()
    prompt.update_session("other")
    await prompt.start_terminal(QueuedInputManager())
    with pytest.raises(EOFError):
        await waiting
    release.set()
    prompt.update_session("local")
    restored = await prompt.start_terminal(QueuedInputManager())
    assert [entry.text for entry in restored.queue_manager.entries] == ["accepted during handoff"]


@pytest.mark.asyncio
async def test_literal_recovery_cannot_reuse_stale_warm_tail_fragments(terminal, monkeypatch):
    from rich.console import Console

    from koder_agent.core.streaming_display import StreamingDisplayManager
    from koder_agent.ui.contracts import SectionPhase

    prompt, host, queue, _pipe, _output = terminal
    manager = StreamingDisplayManager(Console())
    async with capture_stream(prompt, queue) as stream:
        manager.handle_text_delta(0, "Stable prefix\n\nOld live tail")
        stream.update_sections(manager)
        stream.flush_sections()
        await host.flush()
        live = next(
            section for section in host.state.sections if section.phase is SectionPhase.LIVE
        )
        assert "Old live tail" in "".join(text for _, text in host._fragments(live.key))
        manager.handle_text_delta(0, " + final suffix")
        manager.finalize_text_sections()

        def fail(*_args, **_kwargs):
            raise ValueError("synthetic projection failure")

        monkeypatch.setattr(stream.semantic_adapter, "sync", fail)
        stream.finish_sections()
        updated = host.state.section(live.key)
        assert updated.revision > live.revision
        assert "Old live tail + final suffix" in "".join(
            text for _, text in host._fragments(live.key)
        )


@pytest.mark.asyncio
async def test_history_separates_turn_level_blocks_of_different_kinds(terminal):
    import re

    _prompt, host, _queue, _pipe, output = terminal
    host.add_output(Text("assistant says"), kind=SectionKind.ASSISTANT)
    host.add_output(Text("● Explored"), kind=SectionKind.TOOL)
    host.add_output(Text("  └ more tool rows"), kind=SectionKind.TOOL)
    host.add_output(Text("■ failed"), kind=SectionKind.NOTICE)
    await asyncio.wait_for(host.flush(), 2)
    plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", "".join(output.writes)).replace("\r", "")
    assert "assistant says\n\n● Explored\n  └ more tool rows\n\n■ failed\n" in plain


@pytest.mark.asyncio
async def test_interaction_freezes_the_working_indicator(terminal):
    from koder_agent.core.working_indicator import working_indicator

    _prompt, host, queue, pipe, _output = terminal
    working_indicator.begin()
    try:
        approval = asyncio.create_task(queue.approval_broker.request("Permission"))
        await until(lambda: host.state.interaction is not None)
        assert working_indicator.is_paused
        assert "waiting for approval" in working_indicator.status_text()
        pipe.send_text("n\r")
        assert await asyncio.wait_for(approval, 2) == "n"
        assert not working_indicator.is_paused
    finally:
        working_indicator.finish()


@pytest.mark.asyncio
async def test_untrusted_text_is_literal_while_koder_markup_is_styled():
    """§4.1 #6: model text wrapped as Text keeps its brackets; our markup renders."""
    from rich.console import Console

    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.output import bind_output, reset_output
    from koder_agent.ui.segments import fragments_text

    untrusted = (
        "- [x] done\narr[i] = 0 and [link=https://e.vil]click[/link] [conceal]secret[/conceal]"
    )
    async with mounted_terminal() as (_prompt, host, _queue, _pipe, _output):
        token = bind_output(host)
        try:
            print_reflowable(Console(), Text(untrusted))
            print_reflowable(Console(), "[dim]koder note[/dim]")
            await asyncio.sleep(0)
            rendered = [
                fragments_text(host._fragments(section.key)) for section in host.state.sections
            ]
        finally:
            reset_output(token)
    assert "- [x] done" in rendered[0]
    assert (
        "arr[i] = 0 and [link=https://e.vil]click[/link] [conceal]secret[/conceal]" in rendered[0]
    )
    assert rendered[1].strip() == "koder note"
