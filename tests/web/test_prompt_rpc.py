"""Requests the gateway makes of a live session's prompt."""

from types import SimpleNamespace

import pytest

from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.web.worker.prompt import WebPrompt


class _Channel:
    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(message)


def _prompt(*, planning=False):
    service = SimpleNamespace(mode=PermissionMode.DEFAULT)
    handler = SimpleNamespace(
        plan_mode_service=SimpleNamespace(is_plan_mode=lambda: planning),
        _pre_plan_permission_mode=PermissionMode.DEFAULT,
    )
    channel = _Channel()
    prompt = WebPrompt(channel, {}, command_handler=handler, permission_service=service)
    return prompt, service, handler, channel


async def _rpc(prompt, channel, method, **params):
    await prompt.handle_rpc({"id": "1", "method": method, "params": params})
    return next(message for message in reversed(channel.sent) if message["type"] == "result")


@pytest.mark.asyncio
async def test_the_permission_mode_of_a_live_session_can_be_changed():
    prompt, service, _handler, channel = _prompt()

    reply = await _rpc(prompt, channel, "set_permission_mode", mode="acceptEdits")

    assert reply["ok"] and reply["value"]["permission_mode"] == "acceptEdits"
    assert service.mode is PermissionMode.ACCEPT_EDITS
    assert any(
        message["type"] == "status" and message["status"]["permission_mode"] == "acceptEdits"
        for message in channel.sent
    )


@pytest.mark.asyncio
async def test_plan_mode_is_not_entered_through_the_mode_request():
    prompt, service, _handler, channel = _prompt()

    plan = await _rpc(prompt, channel, "set_permission_mode", mode="plan")
    unknown = await _rpc(prompt, channel, "set_permission_mode", mode="everything")

    assert not plan["ok"] and "/plan" in plan["error"]
    assert not unknown["ok"] and "Unknown permission mode" in unknown["error"]
    assert service.mode is PermissionMode.DEFAULT


@pytest.mark.asyncio
async def test_a_mode_chosen_while_planning_applies_when_the_plan_is_left():
    prompt, service, handler, channel = _prompt(planning=True)

    reply = await _rpc(prompt, channel, "set_permission_mode", mode="dontAsk")

    assert reply["ok"]
    assert service.mode is PermissionMode.DEFAULT  # Still planning.
    assert handler._pre_plan_permission_mode is PermissionMode.DONT_ASK
