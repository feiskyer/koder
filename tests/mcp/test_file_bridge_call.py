"""Explicit bridge dispatch checks the actual target arguments once."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents import (
    FunctionTool,
    ToolGuardrailFunctionOutput,
    ToolInputGuardrail,
    ToolOutputGuardrail,
)
from mcp.types import CallToolResult, TextContent

from koder_agent.mcp.file_bridge_call import current_bridge_call, dispatch_bridge_call
from koder_agent.mcp.server_factory import _install_output_truncation
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)


def dispatch_fixture(*, guard=None, failure=None):
    events = []
    owner = object()
    call = SimpleNamespace(call_id="a" * 32, arguments={"path": "/owned/copy/input.csv"})

    async def before(prepared, *, recheck_target=None):
        assert prepared is call
        events.append("before-send")
        if recheck_target is not None:
            await recheck_target()

    async def complete(prepared, result):
        assert prepared is call
        events.append("complete")
        return result

    async def rpc(tool_name, arguments):
        assert tool_name == "edit_file" and arguments == call.arguments
        events.append("rpc")
        if failure:
            raise failure
        return CallToolResult(content=[TextContent(type="text", text="edited")])

    server = SimpleNamespace(
        call_tool=rpc,
        _koder_sandbox_owner=owner,
        _koder_materialize_result=AsyncMock(
            side_effect=AssertionError("duplicate materialization")
        ),
    )
    _install_output_truncation(server, "files")

    async def invoke(context, arguments):
        assert context.tool_call_id == call.call_id
        return (await server.call_tool("edit_file", json.loads(arguments))).model_dump_json()

    async def approval(context, arguments, call_id):
        assert context.tool_name == "mcp__files__edit_file"
        assert arguments == call.arguments and call_id == call.call_id
        events.append("approval-policy")
        return True

    async def approve(name, arguments, call_id):
        assert name == "mcp__files__edit_file" and arguments == call.arguments
        events.append("approve")

    async def input_guard(data):
        assert json.loads(data.context.tool_arguments) == call.arguments
        events.append("input-guard")
        return await guard(data) if guard else ToolGuardrailFunctionOutput.allow()

    async def output_guard(data):
        assert "edited" in data.output
        events.append("output-guard")
        return ToolGuardrailFunctionOutput.allow()

    target = FunctionTool(
        name="mcp__files__edit_file",
        description="Edit a file",
        params_json_schema={"type": "object"},
        on_invoke_tool=invoke,
        needs_approval=approval,
        tool_input_guardrails=[ToolInputGuardrail(input_guard)],
        tool_output_guardrails=[ToolOutputGuardrail(output_guard)],
    )
    hooks = SimpleNamespace(
        on_tool_start=AsyncMock(side_effect=lambda *args: events.append("start")),
        on_tool_end=AsyncMock(side_effect=lambda *args: events.append("end")),
    )
    bridge = SimpleNamespace(
        runtime=SimpleNamespace(control=owner),
        before_send=before,
        complete=complete,
        fail=AsyncMock(),
    )

    async def run():
        return await dispatch_bridge_call(
            bridge,
            call,
            agent=SimpleNamespace(hooks=None),
            target=target,
            server_name="files",
            raw_tool_name="edit_file",
            approve_target=approve,
            run_hooks=hooks,
        )

    return SimpleNamespace(run=run, events=events, bridge=bridge, server=server)


@pytest.mark.asyncio
async def test_real_sdk_dispatch_keeps_actual_approval_guards_and_single_result_handler():
    test = dispatch_fixture()
    result = await test.run()
    assert "edited" in result
    assert test.events == [
        "approval-policy",
        "approve",
        "input-guard",
        "start",
        "before-send",
        "rpc",
        "complete",
        "output-guard",
        "end",
    ]
    test.server._koder_materialize_result.assert_not_awaited()
    test.bridge.fail.assert_not_awaited()
    assert current_bridge_call() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["permission", "guard", "changed_arguments"])
async def test_target_denial_or_changed_arguments_never_send(denial):
    async def guard(data):
        if denial == "changed_arguments":
            data.context.tool_arguments = '{"path":"/unapproved/file"}'
            return ToolGuardrailFunctionOutput.allow()
        return ToolGuardrailFunctionOutput.reject_content("guard denied")

    test = dispatch_fixture(guard=guard)
    token = set_tool_permission_context(
        None,
        denied_tools={"mcp__files__edit_file": "target denied"} if denial == "permission" else {},
    )
    try:
        with pytest.raises(PermissionError):
            await test.run()
    finally:
        reset_tool_permission_context(token)
    assert "rpc" not in test.events and "before-send" not in test.events
    test.bridge.fail.assert_awaited_once()
    assert current_bridge_call() is None


@pytest.mark.asyncio
async def test_failed_mcp_call_is_not_replayed_or_reported_as_a_completed_result():
    error = ConnectionError("response lost after sending")
    test = dispatch_fixture(failure=error)
    with pytest.raises(ConnectionError):
        await test.run()
    assert error.unsafe_to_replay
    assert error.bridge_call_id == "a" * 32
    assert test.events.count("rpc") == 1 and "complete" not in test.events
    assert test.events.count("end") == 1
    test.bridge.fail.assert_awaited_once()
    assert current_bridge_call() is None
