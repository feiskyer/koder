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


@pytest.mark.asyncio
async def test_complete_rpc_tags_kinds_and_supports_skills_mcp_and_shell_history(tmp_path):
    from koder_agent.core.file_index import ProjectFileIndex
    from koder_agent.harness.commands.registry import CommandRegistry

    (tmp_path / "alpha.py").write_text("x = 1\n", encoding="utf-8")
    channel = _Channel()
    handler = SimpleNamespace(
        registry=CommandRegistry.with_defaults(),
        plan_mode_service=SimpleNamespace(is_plan_mode=lambda: False),
        _pre_plan_permission_mode=PermissionMode.DEFAULT,
    )
    commands = {
        "status": "Show status",
        "code-review": "Review current diff",
        "mcp__docs__search": "Search MCP docs",
    }
    prompt = WebPrompt(
        channel,
        commands,
        file_index=ProjectFileIndex(cwd=tmp_path),
        agents=[("Explore", "Explore codebase")],
        command_handler=handler,
    )
    assert prompt.at_completer is not None
    prompt.at_completer.update_mcp_resources([("docs:file://guide.md", "Guide")])
    prompt.remember_input("!git status")

    slash_reply = await _rpc(prompt, channel, "complete", text="/")
    assert slash_reply["ok"]
    slash_by_name = {item["text"]: item for item in slash_reply["value"]}
    assert slash_by_name["status"]["kind"] == "command"
    assert slash_by_name["code-review"]["kind"] == "skill"
    assert slash_by_name["mcp__docs__search"]["kind"] == "mcp_prompt"

    # Substring fallback finds `code-review` on `/review`
    sub_reply = await _rpc(prompt, channel, "complete", text="/review")
    assert sub_reply["ok"]
    assert any(item["text"] == "code-review" for item in sub_reply["value"])

    # `@` returns agents, MCP resources, and files with semantic kinds
    at_reply = await _rpc(prompt, channel, "complete", text="@")
    assert at_reply["ok"]
    at_kinds = {item["kind"] for item in at_reply["value"]}
    assert {"agent", "mcp_resource", "file"} <= at_kinds

    # `!` combines extra_history (resumed session) and live history
    bang_reply = await _rpc(prompt, channel, "complete", text="!", history=["!pytest -q"])
    assert bang_reply["ok"]
    texts = [item["text"] for item in bang_reply["value"]]
    assert texts[:2] == ["git status", "pytest -q"]
    assert all(item["kind"] == "shell_history" for item in bang_reply["value"][:2])
