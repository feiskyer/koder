"""Trusted SDK run checkpoints and decisions for paused sandbox workflows."""

from __future__ import annotations

import hashlib
import json
import uuid
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from agents import Agent, RunState

from .sessions import SandboxSessionError

CONTINUE_SANDBOX_RUN = "[Koder: continue the approved sandbox run]"


class PausedSandboxRun(str):
    def __new__(cls, text, *, session_id, resumable=True, consumed_input=True):
        value = super().__new__(cls, text)
        value.session_id = session_id
        value.resumable = resumable
        value.consumed_input = consumed_input
        return value

    def __getnewargs_ex__(self):
        return (str(self),), {
            "session_id": self.session_id,
            "resumable": self.resumable,
            "consumed_input": self.consumed_input,
        }


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def connection_authority(agent, *, agents=None) -> str:
    """Bind approvals to current MCP connection configuration, without storing its secrets."""
    seen, records = set(), []

    def visit(current):
        if id(current) in seen:
            return
        seen.add(id(current))
        owner = getattr(current, "_koder_mcp_servers", None)
        managers = getattr(owner, "reconnection_managers", {}) if owner is not None else {}
        if managers:
            configurations = {
                name: manager.config_ref.model_dump(mode="json")
                for name, manager in managers.items()
                if manager.config_ref is not None
            }
        else:
            configurations = {
                server.name: dict(getattr(server, "params", {}) or {})
                for server in current.mcp_servers
            }
        records.append({"agent": current.name, "connections": configurations})
        for handoff in current.handoffs:
            if isinstance(handoff, Agent):
                visit(handoff)

    for current in agents if agents is not None else [agent]:
        visit(current)
    return digest(records)


def approval_description(item) -> dict[str, Any]:
    return {
        "call_id": item.call_id,
        "agent": item.agent.name,
        "tool": item.name,
        "arguments": item.arguments,
    }


def capture_constraints(calls=()):
    from koder_agent.harness.hooks.runtime import active_skill_hook_names
    from koder_agent.tools.permission_context import get_tool_permission_context
    from koder_agent.tools.plan_mode import _get_plan_service
    from koder_agent.tools.skill_context import (
        get_skill_activation_block_message,
        snapshot_skill_restrictions,
    )

    permissions = get_tool_permission_context()
    return {
        "plan_mode": _get_plan_service().is_plan_mode(),
        "denied_tools": dict(permissions.denied_tools) if permissions else {},
        "skill_restrictions": snapshot_skill_restrictions(),
        "skill_hooks": active_skill_hook_names(),
        "activation_blocks": {
            call_id: reason
            for name, call_id in calls
            if (reason := get_skill_activation_block_message(name or "", call_id))
        },
    }


@dataclass
class PendingSandboxRun:
    data: dict[str, Any]

    @classmethod
    async def capture(cls, result, *, agent, history, read_evidence, agents=None):
        state = result.to_state()
        pause_id = uuid.uuid4().hex[:12]
        return cls(
            {
                "sdk": state.to_json(strict_context=True),
                "phase": "paused",
                "history_digest": digest(await history.get_items()),
                "connection_authority": connection_authority(agent, agents=agents),
                "read_evidence": read_evidence,
                "constraints": capture_constraints(
                    (item.name, item.call_id) for item in state.get_interruptions()
                ),
                "approvals": [
                    {"id": f"{pause_id}-{index}", **approval_description(item)}
                    for index, item in enumerate(state.get_interruptions(), 1)
                ],
                "decisions": {},
            }
        )

    @property
    def resumable(self):
        return self.data["phase"] == "paused"

    @property
    def ready(self):
        return self.resumable and all(
            row["id"] in self.data["decisions"] for row in self.data["approvals"]
        )

    def summary(self, *, command_prefix="/sandbox"):
        if not self.resumable:
            return (
                "The previous sandbox continuation did not settle. Its tools may already have run. "
                f"Use /sandbox recover for saved files or {command_prefix} discard-run to abandon the "
                "pending workflow; it will not be replayed automatically."
            )
        lines = ["Sandbox run paused for approval:"]
        for row in self.data["approvals"]:
            decision = self.data["decisions"].get(row["id"], "pending")
            lines.append(
                f"{row['id']} [{decision}] {row['agent']} / {row['tool']}: {row['arguments'] or '{}'}"
            )
        lines.append(
            f"Use {command_prefix} approve <id> or {command_prefix} reject <id>, then {command_prefix} continue."
        )
        return "\n".join(lines)

    def decide(self, approval_id, approved, *, command_prefix="/sandbox"):
        if not self.resumable:
            raise SandboxSessionError("an unsettled run cannot accept new approval decisions")
        if approval_id not in {row["id"] for row in self.data["approvals"]}:
            raise SandboxSessionError(
                f"unknown or expired approval id; inspect {command_prefix} approvals"
            )
        self.data["decisions"][approval_id] = "approved" if approved else "rejected"

    async def restore(self, agent, history, *, agents=None):
        if not self.ready:
            raise SandboxSessionError(self.summary())
        if digest(await history.get_items()) != self.data["history_digest"]:
            raise SandboxSessionError(
                "conversation history changed since the pause; discard the pending run before continuing"
            )
        if connection_authority(agent, agents=agents) != self.data["connection_authority"]:
            raise SandboxSessionError(
                "MCP connection configuration changed since approval was requested; discard the pending run"
            )
        state = await RunState.from_json(agent, deepcopy(self.data["sdk"]), strict_context=True)
        items = state.get_interruptions()
        rows = self.data["approvals"]
        if len(items) != len(rows) or any(
            approval_description(item) != {key: row[key] for key in approval_description(item)}
            for item, row in zip(items, rows, strict=True)
        ):
            raise SandboxSessionError(
                "saved tool approval identities no longer match the SDK checkpoint"
            )
        for item, row in zip(items, rows, strict=True):
            if self.data["decisions"][row["id"]] == "approved":
                state.approve(item)
            else:
                state.reject(item, rejection_message="The user rejected this paused tool call.")
        return state

    def approves_context(self, context) -> bool:
        if context is None or self.data["phase"] != "executing":
            return False
        agent = getattr(context, "agent", None)
        if agent is None:
            return False
        for row in self.data["approvals"]:
            if self.data["decisions"].get(row["id"]) != "approved":
                continue
            if row["call_id"] != context.tool_call_id or row["tool"] != context.tool_name:
                continue
            if row["agent"] != agent.name:
                continue
            try:
                if json.loads(row["arguments"] or "{}") != json.loads(context.tool_arguments):
                    continue
            except (ValueError, TypeError):
                return False
            # The SDK also binds the decision to the actual agent, arguments,
            # namespace and native agent-tool invocation that owns the call.
            from agents.items import ToolApprovalItem
            from agents.tool_context import ToolContext

            if not isinstance(context, ToolContext) or context.tool_call is None:
                return False
            invocation = ToolApprovalItem(agent=agent, raw_item=context.tool_call)
            return (
                context.get_approval_status(
                    context.tool_name,
                    context.tool_call_id,
                    current_invocation=invocation,
                )
                is True
            )
        return False
