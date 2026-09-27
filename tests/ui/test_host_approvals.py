"""WP7 approval panel on the mounted next host: option list, single keys, records."""

import asyncio
from contextlib import suppress

import pytest
import pytest_asyncio
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.key_binding.vi_state import InputMode as ViInputMode

from koder_agent.core.queued_input import ApprovalBroker
from koder_agent.harness.permissions.interactive_approver import build_interactive_approver
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.results import PermissionEvaluationResult
from koder_agent.ui.contracts import SectionKind
from koder_agent.ui.panels.approvals import ApprovalPrompt
from koder_agent.ui.segments import fragments_text
from tests.ui.test_host import mounted_terminal, until

COMMAND = "echo hello > approved.txt && rm -rf ./tmp-scratch"
DOWN = "\x1b[B"


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        yield mounted


def _decision():
    return PermissionEvaluationResult(
        tool_name="run_shell",
        allowed=False,
        requires_approval=True,
        reason="command may mutate filesystem or execute code",
        mode=PermissionMode.DEFAULT,
    )


def screen_text(host):
    screen = host.app.renderer.last_rendered_screen
    if screen is None:
        return ""
    return "\n".join(
        "".join(cells[column].char for column in sorted(cells))
        for _, cells in sorted(screen.data_buffer.items())
    )


async def request_approval(host, queue, *, rule=None, command=COMMAND):
    approver = build_interactive_approver(
        approval_broker=queue.approval_broker,
        rule_preview=(lambda _name, _args: rule) if rule else None,
    )
    task = asyncio.create_task(approver("run_shell", {"command": command}, _decision()))
    await until(lambda: host.state.interaction is not None)
    return task


def notices(host):
    return [
        section.text
        for section in host.state.sections
        if section.kind is SectionKind.NOTICE and section.text[:1] in {"✔", "✗"}
    ]


async def settle(host):
    await asyncio.sleep(0.05)
    await host.flush()


@pytest.mark.asyncio
async def test_y_allows_once_without_enter_and_leaves_one_record(terminal):
    prompt, host, queue, pipe, _output = terminal
    host.buffer.set_document(Document("keep chat draft", cursor_position=4))
    task = await request_approval(host, queue, rule="echo hello:*")
    assert isinstance(host.state.interaction.prompt, ApprovalPrompt)
    assert host.app.layout.current_control is host.option_control
    await until(lambda: "Run shell command" in screen_text(host))
    screen = screen_text(host)
    for text in (
        f"$ {COMMAND}",
        "Allow this command?",
        "› 1. Yes, once (y)",
        "2. Yes, always for `run_shell(echo hello:*)` (a)",
        "3. No, and tell Koder what to do instead (n / esc)",
        "↑↓ select · enter confirm · ctrl+o full details",
    ):
        assert text in screen
    assert "answer ›" not in screen
    pipe.send_text("y")
    assert await asyncio.wait_for(task, 2) == "allow"
    await until(lambda: host.state.interaction is None)
    await settle(host)
    assert notices(host) == [f"✔ Allowed once: run_shell {COMMAND}"]
    assert host.app.layout.current_control is host.input_control
    assert host.buffer.text == "keep chat draft"
    assert host.buffer.cursor_position == 4
    assert "y" not in list(prompt.history.get_strings())
    assert not queue.has_pending()


@pytest.mark.asyncio
async def test_a_does_nothing_without_a_persistent_scope_and_n_denies(terminal):
    _prompt, host, queue, pipe, _output = terminal
    task = await request_approval(host, queue)
    pipe.send_text("a")
    await asyncio.sleep(0.1)
    assert not task.done() and host.state.interaction is not None
    pipe.send_text("n")
    assert await asyncio.wait_for(task, 2) == "deny"
    await settle(host)
    assert notices(host) == [f"✗ Denied: run_shell {COMMAND}"]


@pytest.mark.asyncio
async def test_arrow_keys_and_enter_choose_the_persistent_rule(terminal):
    _prompt, host, queue, pipe, _output = terminal
    task = await request_approval(host, queue, rule="echo hello:*")
    pipe.send_text(DOWN)
    await until(lambda: host.option_index == 1)
    assert "› 2. Yes, always" in fragments_text(host.option_fragments())
    pipe.send_text("\r")
    assert await asyncio.wait_for(task, 2) == "always"
    await settle(host)
    assert notices(host) == ["✔ Always allowed: run_shell(echo hello:*)"]


async def request_session_approval(host, queue, *, rule="npm test:*", session_id="s1"):
    from koder_agent.harness.permissions.rule_sources import permission_session_scope

    approver = build_interactive_approver(
        approval_broker=queue.approval_broker,
        rule_preview=(lambda _name, _args: rule) if rule else None,
    )

    async def run():
        with permission_session_scope(session_id):
            return await approver("run_shell", {"command": "npm test"}, _decision())

    task = asyncio.create_task(run())
    await until(lambda: host.state.interaction is not None)
    return task


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["s", "S", "2"])
async def test_s_allows_for_this_session_and_records_the_rule(terminal, key):
    _prompt, host, queue, pipe, _output = terminal
    task = await request_session_approval(host, queue)
    await until(lambda: "Yes, for this session" in screen_text(host))
    screen = screen_text(host)
    for text in (
        "› 1. Yes, once (y)",
        "2. Yes, for this session: `run_shell(npm test:*)` (s)",
        "3. Yes, always for `run_shell(npm test:*)` (a)",
        "4. No, and tell Koder what to do instead (n / esc)",
    ):
        assert text in screen
    pipe.send_text(key)
    assert await asyncio.wait_for(task, 2) == "session"
    await settle(host)
    assert notices(host) == ["✔ Allowed for this session: run_shell(npm test:*)"]


@pytest.mark.asyncio
async def test_s_does_nothing_without_a_session_choice(terminal):
    _prompt, host, queue, pipe, _output = terminal
    task = await request_session_approval(host, queue, session_id=None)
    pipe.send_text("s")
    await asyncio.sleep(0.1)
    assert not task.done() and host.state.interaction is not None
    pipe.send_text("\x1b")
    assert await asyncio.wait_for(task, 2) == "deny"
    await settle(host)
    assert notices(host) == ["✗ Denied: run_shell npm test"]


@pytest.mark.asyncio
async def test_digit_keys_choose_by_position(terminal):
    _prompt, host, queue, pipe, _output = terminal
    task = await request_approval(host, queue, rule="echo hello:*")
    pipe.send_text("3")
    assert await asyncio.wait_for(task, 2) == "deny"


@pytest.mark.asyncio
@pytest.mark.parametrize("vi", [False, True])
async def test_escape_denies_at_once_even_for_vim_users(terminal, vi):
    _prompt, host, queue, pipe, _output = terminal
    if vi:
        host.app.editing_mode = EditingMode.VI
        host.app.vi_state.input_mode = ViInputMode.INSERT
    host.buffer.set_document(Document("draft", cursor_position=5))
    task = await request_approval(host, queue, rule="echo hello:*")
    pipe.send_text("\x1b")
    assert await asyncio.wait_for(task, 2) == "deny"
    await settle(host)
    assert notices(host) == [f"✗ Denied: run_shell {COMMAND}"]
    assert host.buffer.text == "draft"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["\x03", "\x04"], ids=["ctrl-c", "ctrl-d"])
async def test_ctrl_c_and_ctrl_d_cancel_an_option_approval_as_a_denial(terminal, key):
    _prompt, host, queue, pipe, _output = terminal
    task = await request_approval(host, queue, rule="echo hello:*")
    pipe.send_text(" x")
    await asyncio.sleep(0.05)
    assert not task.done()
    pipe.send_text(key)
    assert await asyncio.wait_for(task, 2) == "deny"
    assert host.app.is_running


@pytest.mark.asyncio
async def test_ctrl_o_details_do_not_approve_and_return_to_the_list(terminal):
    _prompt, host, queue, pipe, _output = terminal
    task = await request_approval(host, queue, rule="echo hello:*")
    pipe.send_text("\x0f")
    await until(lambda: host.interaction_details_open)
    assert COMMAND in fragments_text(host.visible_fragments())
    assert "Request:" not in fragments_text(host.visible_fragments())
    pipe.send_text("y")
    pipe.send_text("\r")
    await until(lambda: not host.interaction_details_open)
    assert not task.done()
    assert host.app.layout.current_control is host.option_control
    pipe.send_text("n")
    assert await asyncio.wait_for(task, 2) == "deny"


@pytest.mark.asyncio
async def test_closing_the_host_during_an_option_approval_denies(terminal):
    prompt, host, queue, _pipe, _output = terminal
    task = await request_approval(host, queue, rule="echo hello:*")
    await asyncio.wait_for(prompt.aclose(), 2)
    assert await asyncio.wait_for(task, 2) == "deny"


@pytest.mark.asyncio
async def test_stale_answer_after_the_request_ended_is_not_an_allow():
    broker = ApprovalBroker()
    broker.activate()
    approver = build_interactive_approver(approval_broker=broker)
    task = asyncio.create_task(approver("run_shell", {"command": "echo"}, _decision()))
    await asyncio.sleep(0)
    stale = broker.request_id
    broker.submit("n", request_id=stale)
    assert await task == "deny"
    assert broker.submit("y", request_id=stale) is False


@pytest.mark.asyncio
async def test_options_stay_visible_on_a_short_terminal_with_a_long_command(terminal):
    from prompt_toolkit.data_structures import Size

    _prompt, host, queue, pipe, output = terminal
    output.size = Size(rows=14, columns=60)
    long_command = " && ".join(f"step{index}" for index in range(120))
    task = await request_approval(host, queue, rule="step0:*", command=long_command)
    host.invalidate()
    await until(lambda: "No, and tell Koder" in screen_text(host))
    assert "(ctrl+o)" in screen_text(host)
    pipe.send_text("n")
    assert await asyncio.wait_for(task, 2) == "deny"


@pytest.mark.asyncio
async def test_block_height_is_reserved_so_hint_and_deny_row_are_never_clipped(terminal):
    from prompt_toolkit.data_structures import Size

    _prompt, host, queue, pipe, output = terminal
    output.size = Size(rows=12, columns=60)
    task = await request_approval(host, queue, rule="touch", command="touch created.txt")
    host.invalidate()
    await until(lambda: "enter confirm" in screen_text(host))
    rendered = fragments_text(host.option_fragments()).rstrip("\n").split("\n")
    assert host.option_block_height() == len(rendered) <= host.option_block_rows()
    screen = screen_text(host)
    assert "$ touch created.txt" in screen
    assert "No, and tell Koder" in screen
    pipe.send_text("n")
    assert await asyncio.wait_for(task, 2) == "deny"
    await settle(host)
    assert host.option_prompt is None


@pytest.mark.asyncio
async def test_mcp_free_text_fields_keep_the_answer_box_and_its_feedback(terminal, monkeypatch):
    from unittest.mock import AsyncMock

    from mcp.types import ElicitRequestFormParams

    _prompt, host, _queue, pipe, _output = terminal
    handler = host.elicitation_handler
    monkeypatch.setattr(handler, "_try_hook_auto_response", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "_dispatch_result_hook", AsyncMock())
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
    }
    task = asyncio.create_task(
        handler(None, ElicitRequestFormParams(message="Pick a count", requestedSchema=schema))
    )
    try:
        await until(lambda: host.state.interaction is not None)
        assert host.app.current_buffer is host.response_buffer
        first = host.state.interaction.request_id
        pipe.send_text("abc\r")
        await until(
            lambda: (
                host.state.interaction is not None and host.state.interaction.request_id != first
            )
        )
        assert "Enter a valid value" in fragments_text(host.visible_fragments())
        pipe.send_text("7\r")
        await until(
            lambda: host.state.interaction is not None and "Submit" in host.state.interaction.prompt
        )
        assert host.app.layout.current_control is host.option_control
        pipe.send_text("y")
        result = await asyncio.wait_for(task, 2)
        assert result.action == "accept" and result.content == {"count": 7}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("vi", [False, True])
async def test_escape_cancels_a_free_text_field_even_for_vim_users(terminal, vi):
    _prompt, host, _queue, pipe, _output = terminal
    if vi:
        host.app.editing_mode = EditingMode.VI
        host.app.vi_state.input_mode = ViInputMode.INSERT

    async def read():
        async with host.input_port.session("form") as lease:
            return await lease.read("Name: ")

    task = asyncio.create_task(read())
    await until(lambda: host.state.interaction is not None)
    assert host.app.current_buffer is host.response_buffer
    pipe.send_text("\x1b")
    with pytest.raises(EOFError):
        await asyncio.wait_for(task, 2)
    with suppress(asyncio.CancelledError):
        task.cancel()


@pytest.mark.asyncio
async def test_typeahead_right_after_the_request_never_approves(terminal, monkeypatch):
    monkeypatch.setattr("koder_agent.ui.host.OPTION_ARM_SECONDS", 0.3)
    _prompt, host, queue, pipe, _output = terminal
    task = await request_approval(host, queue, rule="echo hello:*")
    # A stray Enter and a queued message typed as the block appears.
    pipe.send_text("\r")
    await asyncio.sleep(0.05)
    for char in "and then run tests\r":
        pipe.send_text(char)
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.1)
    assert not task.done() and host.state.interaction is not None
    assert host.option_index == 0
    # Once the typing pauses, keys answer again.
    await asyncio.sleep(0.35)
    pipe.send_text("n")
    assert await asyncio.wait_for(task, 2) == "deny"


@pytest.mark.asyncio
async def test_escape_denies_even_inside_the_typeahead_window(terminal, monkeypatch):
    monkeypatch.setattr("koder_agent.ui.host.OPTION_ARM_SECONDS", 5.0)
    _prompt, host, queue, pipe, _output = terminal
    task = await request_approval(host, queue)
    pipe.send_text("y")
    await asyncio.sleep(0.05)
    pipe.send_text("\x1b")
    assert await asyncio.wait_for(task, 2) == "deny"


@pytest.mark.asyncio
async def test_stdin_eof_while_an_approval_is_showing_denies_and_closes_the_host(terminal):
    """J17: true input EOF (closed pipe) during an approval is a denial, never an allow."""
    _prompt, host, queue, pipe, _output = terminal
    task = await request_approval(host, queue, rule="echo hello:*")
    pipe.send_text(" ")  # typeahead must not turn into an answer on EOF
    pipe.close()
    assert await asyncio.wait_for(task, 3) == "deny"
    await until(lambda: host.closed)
    assert not host.accepting
    assert "✔" not in "".join(notices(host))
    with pytest.raises(EOFError):
        await asyncio.wait_for(host.get_input(), 2)
