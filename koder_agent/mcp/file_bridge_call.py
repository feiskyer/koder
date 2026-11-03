"""One explicit CLI bridge operation through the real MCP facade's checks.

This dispatches a new operator request; it does not resume an SDK RunState call.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from agents import (
    RunContextWrapper,
    ToolInputGuardrailData,
    ToolOutputGuardrailData,
)
from agents.tool import invoke_function_tool
from agents.tool_context import ToolContext

from koder_agent.tools.permission_context import (
    enforce_tool_permission,
    get_tool_permission_context,
)

_active_call = ContextVar("mcp_file_bridge_call", default=None)


@dataclass(frozen=True)
class MCPToolBinding:
    server: Any
    tool_name: str


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


@dataclass
class BridgeCallScope:
    bridge: object
    call: object
    owner: object
    server_name: str
    tool_name: str
    recheck_target: Any = None
    sent: bool = False
    completed: bool = False
    active: bool = True
    error: BaseException | None = None

    async def invoke(self, original, args, kwargs, *, owner, server_name):
        tool_name = args[0] if args else kwargs.get("tool_name")
        arguments = args[1] if len(args) > 1 else kwargs.get("arguments")
        if (
            not self.active
            or self.sent
            or owner is not self.owner
            or server_name != self.server_name
            or tool_name != self.tool_name
            or _json(arguments or {}) != _json(self.call.arguments)
        ):
            raise PermissionError("MCP call does not match its prepared file bridge")
        try:
            await self.bridge.before_send(self.call, recheck_target=self.recheck_target)
            self.sent = True
            result = await original(*args, **kwargs)
            result = await self.bridge.complete(self.call, result)
            self.completed = True
            return result
        except BaseException as error:
            self.error = error
            raise


def current_bridge_call():
    return _active_call.get()


@contextmanager
def _call_scope(scope):
    token = _active_call.set(scope)
    try:
        yield
    finally:
        scope.active = False
        _active_call.reset(token)


def _guard_result(result):
    behavior = result.behavior
    if behavior["type"] != "allow":
        raise PermissionError(
            behavior.get("message") or "MCP file bridge blocked by tool guardrail"
        )


async def _guard(guard, data):
    _guard_result(await guard.run(data))


async def dispatch_bridge_call(
    bridge,
    call,
    *,
    agent,
    target,
    server_name,
    raw_tool_name,
    approve_target,
    run_hooks=None,
    recheck_binding=None,
):
    """Check the final parameters once and invoke exactly one bound MCP call."""
    actual_json = _json(call.arguments)
    context = ToolContext.from_agent_context(
        RunContextWrapper(context=None),
        call.call_id,
        agent=agent,
        tool_name=target.name,
        tool_arguments=actual_json,
    )
    scope = BridgeCallScope(bridge, call, bridge.runtime.control, server_name, raw_tool_name)
    hooks = [hook for hook in (run_hooks, agent.hooks) if hook is not None]
    started = ended = False
    try:
        denied = await enforce_tool_permission(target.name, actual_json, force=True)
        if denied is not None:
            raise PermissionError(denied)
        approval_policy = target.needs_approval
        approval = approval_policy
        if callable(approval):
            approval = await approval(context, call.arguments, call.call_id)
        if approval:
            await approve_target(target.name, call.arguments, call.call_id)
        for guard in target.tool_input_guardrails or ():
            await _guard(guard, ToolInputGuardrailData(context=context, agent=agent))
            if context.tool_arguments != actual_json or _json(call.arguments) != actual_json:
                raise PermissionError("MCP guardrail changed the prepared file bridge arguments")

        async def recheck_target():
            from koder_agent.agentic.plan_guardrail import plan_mode_tool_restriction_guardrail
            from koder_agent.agentic.skill_guardrail import skill_tool_restriction_guardrail

            if recheck_binding is not None:
                await recheck_binding()
            if (
                context.tool_arguments != actual_json
                or _json(call.arguments) != actual_json
                or target.needs_approval is not approval_policy
            ):
                raise PermissionError("MCP target approval or arguments changed")
            permission = get_tool_permission_context()
            if permission is not None:
                if target.name in permission.denied_tools:
                    raise PermissionError(permission.denied_tools[target.name])
                if permission.permission_service is not None:
                    decision = await permission.permission_service.evaluate_tool_call_async(
                        target.name, call.arguments
                    )
                    # Reuse the exact admitted call's consent, but never a later denial.
                    if not decision.allowed and not decision.requires_approval:
                        raise PermissionError(decision.reason)
            data = ToolInputGuardrailData(context=context, agent=agent)
            _guard_result(plan_mode_tool_restriction_guardrail(data))
            _guard_result(skill_tool_restriction_guardrail(data))

        scope.recheck_target = recheck_target
        for hook in hooks:
            await hook.on_tool_start(context, agent, target)
        started = True
        with _call_scope(scope):
            result = await invoke_function_tool(
                function_tool=target, context=context, arguments=actual_json
            )
        if not scope.completed:
            if scope.error is not None:
                raise scope.error
            raise RuntimeError("MCP file bridge has no confirmed source call result")
        for guard in target.tool_output_guardrails or ():
            await _guard(
                guard, ToolOutputGuardrailData(context=context, agent=agent, output=result)
            )
        ended = True
        for hook in hooks:
            await hook.on_tool_end(context, agent, target, result)
        return result
    except BaseException as error:
        error.bridge_call_id = call.call_id
        if scope.sent:
            error.unsafe_to_replay = True
        await bridge.fail(call, error)
        if started and not ended:
            for hook in hooks:
                await hook.on_tool_end(context, agent, target, f"Error: {error}")
        raise
