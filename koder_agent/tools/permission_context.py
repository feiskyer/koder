"""Argument-level tool permission enforcement for the main agent chain.

The main agent's tools are plain SDK ``function_tool``s that the runner executes
directly — they never pass through ``harness/tools/registry.py``'s ``guarded_invoke``.
That left a gap: ``ApprovalHooks.on_tool_start`` only sees the tool *name* (not its
arguments), so the permission service could never make an argument-level decision for
the main chain. A shell command the policy would *deny* still ran, because the
"validation deferred until invocation" branch had no one to defer to.

This module closes that gap. The scheduler publishes the active
``PermissionService`` (and an optional interactive approver) into a context variable
right before invoking ``Runner.run`` / ``Runner.run_streamed``. Because the SDK runs
tools inside a task that copies the context captured at that call, the value is
visible inside each tool's ``on_invoke_tool``. The ``function_tool`` wrapper
(``tools/compat.py``) then calls :func:`enforce_tool_permission` with the *real*
arguments and blocks denied calls by returning an error string to the model (rather
than raising, so the model can adapt).

Reading a contextvar that was set *before* the run works fine; only mutations made
*inside* a tool fail to propagate back out (the SDK copies the context for tool
invocation). Enforcement only reads, so it is unaffected.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from koder_agent.harness.execution_context import get_execution_cwd
from koder_agent.harness.permissions.tool_arguments import (
    ToolArgumentError,
    normalize_tool_arguments,
)
from koder_agent.harness.sandbox.backend import SandboxExecutionRequirement

if TYPE_CHECKING:
    from koder_agent.core.queued_input import ApprovalBroker, ApprovalRequester
    from koder_agent.harness.permissions.results import PermissionEvaluationResult
    from koder_agent.harness.permissions.service import PermissionService

logger = logging.getLogger(__name__)

# Tools whose *arguments* materially affect safety and therefore warrant an
# argument-level permission check. Reads also need their actual path/URL/URI:
# a name-only check cannot enforce target-specific deny rules.
GUARDED_TOOLS: frozenset[str] = frozenset(
    {
        "run_shell",
        "run_powershell",
        "git_command",
        "read_file",
        "write_file",
        "edit_file",
        "append_file",
        "notebook_edit",
        "web_fetch",
        "read_mcp_resource",
        "exec_command",
        "write_stdin",
        "apply_patch",
        "view_image",
    }
)

# Env flag controlling what happens when a call *requires approval* but no
# interactive approver is wired into the context. When set, an explicit value
# always wins ("1/true/yes/on" -> fail closed; "0/false/no/off" -> allow + log).
# When unset/empty the default is TTY-aware: fail closed on a non-interactive
# (headless/piped) stdin — where nobody can approve, so silent-allow would be the
# real security hole — and preserve the legacy allow + log when a TTY is attached,
# since no interactive approver is currently wired and hard-denying every
# workspace write would brick the tool in a live session.
_ENFORCE_APPROVAL_ENV = "KODER_ENFORCE_TOOL_APPROVAL"

# Approver signature: (tool_name, arguments, decision) -> awaitable[decision].
# The awaited result may be:
#   * ``bool``            — True allow-once, False deny (legacy contract, still supported)
#   * ``"deny"``          — deny the call
#   * ``"allow"`` / ``"allow_once"`` — allow only this call
#   * ``"session"`` / ``"allow_session"`` — allow this call AND record the same
#     scope ``approval_rule_for`` previews as an in-memory rule for the session
#     that was active when the request was shown (§13.2; never persisted).
#   * ``"always"`` / ``"allow_always"`` — allow this call AND persist a generalized
#     allow rule via ``PermissionService.add_approval_rule`` so equivalent calls
#     are auto-approved in this and future sessions.
Approver = Callable[[str, dict, "PermissionEvaluationResult"], Awaitable["bool | str"]]

_ALLOW_ONCE_RESULTS = frozenset({True, "allow", "allow_once", "yes"})
_ALLOW_SESSION_RESULTS = frozenset({"session", "allow_session"})
_ALLOW_ALWAYS_RESULTS = frozenset({"always", "allow_always", "always_allow"})


@dataclass
class ToolPermissionContext:
    """Active permission context for the current agent run.

    ``denied_tools`` maps tool names this scope never runs to the reason the
    model is told, such as the spawning tools a fork keeps in its schema
    (prompt cache design 7.3.1). They are denied with or without a service.
    """

    permission_service: "PermissionService | None"
    approver: Optional[Approver] = None
    denied_tools: Mapping[str, str] = field(default_factory=dict)
    hook_cwd: Path | None = None


@dataclass(frozen=True)
class ToolExecutionRequirement:
    """Execution constraint produced by argument-level permission evaluation."""

    tool_name: str
    command: str
    sandbox: SandboxExecutionRequirement


_tool_permission_ctx: ContextVar[Optional[ToolPermissionContext]] = ContextVar(
    "tool_permission_context", default=None
)
_tool_execution_requirement: ContextVar[Optional[ToolExecutionRequirement]] = ContextVar(
    "tool_execution_requirement", default=None
)


def begin_tool_invocation() -> Token:
    """Clear any stale execution requirement for one FunctionTool invocation."""

    return _tool_execution_requirement.set(None)


def reset_tool_invocation(token: Token) -> None:
    """Restore the previous invocation requirement."""

    try:
        _tool_execution_requirement.reset(token)
    except (ValueError, LookupError):
        _tool_execution_requirement.set(None)


def required_sandbox_execution(tool_name: str, command: str) -> SandboxExecutionRequirement | None:
    """Return the immutable sandbox snapshot for this auto-approved invocation."""

    requirement = _tool_execution_requirement.get()
    if requirement is None:
        return None
    if requirement.tool_name != tool_name or requirement.command != command:
        return None
    return requirement.sandbox


def set_tool_permission_context(
    permission_service: "PermissionService | None",
    *,
    approver: Optional[Approver] = None,
    denied_tools: Mapping[str, str] | None = None,
    hook_cwd: Path | None = None,
) -> Token:
    """Publish the active permission context; returns a token for :func:`reset`.

    Passing ``permission_service=None`` clears enforcement (a no-op context), which
    is what subagents / tests without a service want; ``denied_tools`` still
    apply then.
    """
    ctx = (
        ToolPermissionContext(
            permission_service=permission_service,
            approver=approver,
            denied_tools=dict(denied_tools or {}),
            hook_cwd=hook_cwd,
        )
        if permission_service is not None or denied_tools
        else None
    )
    return _tool_permission_ctx.set(ctx)


def reset_tool_permission_context(token: Token) -> None:
    """Restore the previous permission context.

    Leaving a subagent scope retires its routing approver: requests the child
    still has pending are denied and leave the shared queue.
    """
    current = _tool_permission_ctx.get()
    if current is not None and isinstance(current.approver, RoutingApprover):
        try:
            current.approver.retire()
        except Exception:
            logger.debug("Failed to retire subagent approval requests", exc_info=True)
    try:
        _tool_permission_ctx.reset(token)
    except (ValueError, LookupError):
        # Token created in a different context (e.g. across task boundaries);
        # best-effort clear instead.
        _tool_permission_ctx.set(None)


def get_tool_permission_context() -> Optional[ToolPermissionContext]:
    return _tool_permission_ctx.get()


class RoutingApprover:
    """A subagent's approver: forwards to the main session's managed queue (§13.3).

    The requester identity is bound here, from the child's own spawn context,
    and never read from the arguments of the call being approved. Requests
    share the main session's single serialized broker queue. When the scope
    ends (the child finished, failed or was cancelled) every request it still
    has pending is denied and dropped; a late answer then matches no request.
    """

    def __init__(self, parent: Approver, broker: "ApprovalBroker", requester: "ApprovalRequester"):
        self._parent = parent
        self._broker = broker
        self.requester = requester

    async def __call__(self, tool_name: str, arguments: dict, decision) -> "bool | str":
        return await self._parent(tool_name, arguments, decision, requester=self.requester)

    async def approve_by_name(self, tool_name: str, decision) -> bool:
        """Name-level approval (no arguments): only "once" can allow."""
        try:
            verdict = await self._parent(
                tool_name, {}, decision, requester=self.requester, name_only=True
            )
        except Exception:
            logger.debug("Name-level approver raised for %s", tool_name, exc_info=True)
            return False
        return verdict in _ALLOW_ONCE_RESULTS

    def retire(self) -> None:
        self._broker.deny_owned(self.requester.owner)


def _subagent_channel(approver: Optional[Approver]):
    """``(parent approver, managed broker)`` when children may route, else ``None``."""
    if isinstance(approver, RoutingApprover):
        approver = approver._parent
    channel = getattr(approver, "subagent_channel", None)
    if approver is None or not callable(channel):
        return None
    from koder_agent.core.queued_input import ApprovalBroker

    try:
        broker = channel()
    except Exception:
        return None
    # Only a real broker is a channel: anything else (a mock, a coroutine,
    # a truthy stand-in) keeps the child on the deny approver.
    if asyncio.iscoroutine(broker):
        broker.close()
    return (approver, broker) if isinstance(broker, ApprovalBroker) else None


def subagent_permission_scope(
    permission_service: "PermissionService | None" = None,
    deny_approver: Optional[Approver] = None,
    *,
    requester_label: str | None = None,
    requester_id: str = "",
    background: bool = False,
    denied_tools: Mapping[str, str] | None = None,
) -> Token:
    """Set up the permission scope for a subagent run.

    Resolves the effective service from the explicit argument or the inherited
    context. When the inherited approver has a managed approval channel (the
    next renderer's host broker) and the caller names the child
    (``requester_label``), the child gets a :class:`RoutingApprover`; otherwise
    (headless, non-TTY, plain ``-p`` stdin prompts: D4) it keeps ``deny_approver``.
    ``denied_tools`` are refused inside the child's scope whatever the service
    decides. Returns a token for :func:`reset_tool_permission_context`, which
    also retires the routing approver's pending requests.
    """
    import uuid

    inherited = get_tool_permission_context()
    effective = (
        permission_service
        if permission_service is not None
        else (inherited.permission_service if inherited is not None else None)
    )
    approver = deny_approver
    route = _subagent_channel(inherited.approver if inherited is not None else None)
    if route is not None and requester_label is not None and effective is not None:
        from koder_agent.core.queued_input import ApprovalRequester

        parent, broker = route
        approver = RoutingApprover(
            parent,
            broker,
            ApprovalRequester(
                label=requester_label,
                agent_id=requester_id,
                background=background,
                owner=uuid.uuid4().hex,
                generation=broker.activation_generation,
            ),
        )
    return set_tool_permission_context(effective, approver=approver, denied_tools=denied_tools)


def _enforce_approval_when_unattended() -> bool:
    raw = os.environ.get(_ENFORCE_APPROVAL_ENV)
    if raw:
        lowered = raw.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    # No explicit override: decide by interactivity. A non-interactive stdin
    # means there is genuinely nobody to approve, so we fail closed. Inability
    # to detect a TTY is treated as non-interactive (fail closed) as well.
    try:
        return not sys.stdin.isatty()
    except Exception:
        return True


def _denial_message(tool_name: str, reason: str) -> str:
    base = f"Permission denied for {tool_name}"
    return f"{base}: {reason}" if reason else base


async def _dispatch_permission_hooks(
    event_name: str, tool_name: str, payload: dict
) -> object | None:
    """Best-effort hook dispatch for permission events on the main tool chain.

    Returns the hook result (for ``PermissionRequest`` decision inspection) or
    ``None`` when dispatch is unavailable or fails — hooks must never break a
    tool call.
    """
    try:
        from koder_agent.harness.hooks.runtime import dispatch_command_hooks_async

        context = _tool_permission_ctx.get()
        return await dispatch_command_hooks_async(
            cwd=(
                context.hook_cwd
                if context and context.hook_cwd is not None
                else get_execution_cwd()
            ),
            event_name=event_name,
            match_value=tool_name,
            payload=payload,
        )
    except Exception:
        logger.debug("%s hook dispatch failed for %s", event_name, tool_name, exc_info=True)
        return None


async def enforce_tool_permission(
    tool_name: str, input_json: str, *, force: bool = False
) -> Optional[str]:
    """Return a denial message if the call is blocked, else ``None`` to allow.

    A tool the active scope denies (``denied_tools``) is refused first, guarded
    or not. Otherwise this is a no-op (returns ``None``) when the tool is not
    guarded, when no permission service is active, or when arguments can't be
    parsed (the tool's own validation will then handle the malformed input).

    Dispatches the permission hook events on this path:

    - ``PermissionRequest`` + ``Notification`` when a call needs approval; a
      hook may resolve the request via ``permissionRequestResult`` with
      behavior ``allow`` (optionally ``updatedInput`` is ignored here since
      arguments are already bound) or ``deny``.
    - ``PermissionDenied`` when the final outcome is a denial.
    """
    ctx = _tool_permission_ctx.get()
    scope_denial = ctx.denied_tools.get(tool_name) if ctx is not None else None
    if scope_denial is not None:
        try:
            tool_input = json.loads(input_json) if input_json else {}
        except (TypeError, ValueError):
            tool_input = {}
        await _dispatch_permission_hooks(
            "PermissionDenied",
            tool_name,
            {
                "event": "PermissionDenied",
                "tool_name": tool_name,
                "tool_input": tool_input if isinstance(tool_input, dict) else {},
                "reason": scope_denial,
            },
        )
        return _denial_message(tool_name, scope_denial)

    if tool_name not in GUARDED_TOOLS and not force:
        return None

    if ctx is None or ctx.permission_service is None:
        return None

    try:
        arguments = json.loads(input_json) if input_json else {}
    except (TypeError, ValueError):
        return None
    if not isinstance(arguments, dict):
        return None

    try:
        arguments = normalize_tool_arguments(tool_name, arguments)
    except ToolArgumentError as exc:
        reason = f"invalid tool arguments: {exc}"
        await _dispatch_permission_hooks(
            "PermissionDenied",
            tool_name,
            {
                "event": "PermissionDenied",
                "tool_name": tool_name,
                "tool_input": arguments,
                "reason": reason,
            },
        )
        return _denial_message(tool_name, reason)

    async def _deny(reason: str) -> str:
        await _dispatch_permission_hooks(
            "PermissionDenied",
            tool_name,
            {
                "event": "PermissionDenied",
                "tool_name": tool_name,
                "tool_input": arguments,
                "reason": reason,
            },
        )
        return _denial_message(tool_name, reason)

    try:
        decision = await ctx.permission_service.evaluate_tool_call_async(tool_name, arguments)
    except Exception as exc:
        # A local command guard does not implement the user's permission rules.
        # An unavailable evaluator therefore cannot authorize an invocation.
        logger.warning("Permission evaluation failed for %s (%s)", tool_name, type(exc).__name__)
        return await _deny("permission evaluation failed; tool was not executed")

    if decision.requires_approval:
        request_result = await _dispatch_permission_hooks(
            "PermissionRequest",
            tool_name,
            {
                "event": "PermissionRequest",
                "tool_name": tool_name,
                "tool_input": arguments,
                "reason": decision.reason,
            },
        )
        await _dispatch_permission_hooks(
            "Notification",
            "permission_prompt",
            {
                "event": "Notification",
                "notification_type": "permission_prompt",
                "tool_name": tool_name,
                "reason": decision.reason,
            },
        )
        hook_decision = getattr(request_result, "permission_request_result", None)
        if isinstance(hook_decision, dict):
            behavior = hook_decision.get("behavior")
            if behavior == "allow":
                return None
            if behavior == "deny":
                return await _deny(hook_decision.get("message") or decision.reason)
        if ctx.approver is not None:
            # Bind the session the request is shown for before awaiting: a
            # session answer applies to that session only, whatever happens
            # while the prompt is pending.
            from koder_agent.harness.permissions.rule_sources import (
                current_permission_session_id,
            )

            request_session_id = current_permission_session_id()
            try:
                verdict = await ctx.approver(tool_name, arguments, decision)
            except Exception:
                logger.debug("Tool approver raised for %s", tool_name, exc_info=True)
                verdict = False
            if isinstance(verdict, str) and verdict in _ALLOW_SESSION_RESULTS:
                # The rule is the very scope the prompt displayed (same
                # derivation, same arguments); without a session or a scope
                # this approves the call once and records nothing.
                try:
                    rule = ctx.permission_service.approval_rule_for(tool_name, arguments)
                    if request_session_id and rule:
                        ctx.permission_service.add_session_rule(request_session_id, tool_name, rule)
                except Exception:
                    logger.debug(
                        "Failed to record session allow rule for %s", tool_name, exc_info=True
                    )
                return None
            if verdict in _ALLOW_ALWAYS_RESULTS:
                # Persist a generalized allow rule so equivalent calls stop
                # prompting (this session and future ones). Never let a
                # persistence failure turn an approved call into a denial.
                try:
                    ctx.permission_service.add_approval_rule(tool_name, arguments)
                except Exception:
                    logger.debug(
                        "Failed to persist always-allow rule for %s", tool_name, exc_info=True
                    )
                return None
            if verdict in _ALLOW_ONCE_RESULTS:
                return None
            return await _deny(decision.reason)
        # No interactive approver available.
        if _enforce_approval_when_unattended():
            return await _deny(
                f"{decision.reason}. No approver is available (non-interactive run); "
                "set KODER_ENFORCE_TOOL_APPROVAL=0 to opt out, or use acceptEdits/"
                "bypass mode or an allow rule to permit this call"
            )
        # Interactive fail-open: log at warning so a silent allow is at least
        # visible in a live session.
        logger.warning(
            "Tool %s requires approval but no approver is wired; allowing (%s)",
            tool_name,
            decision.reason,
        )
        return None

    if not decision.allowed:
        return await _deny(decision.reason)

    sandbox_backend = getattr(decision, "sandbox_backend", None)
    if sandbox_backend is not None:
        command = arguments.get("command")
        sandbox_cwd = getattr(decision, "sandbox_cwd", None)
        policy_digest = getattr(decision, "sandbox_policy_digest", None)
        capability_digest = getattr(decision, "sandbox_capability_digest", None)
        if (
            isinstance(command, str)
            and isinstance(sandbox_cwd, str)
            and isinstance(policy_digest, str)
            and isinstance(capability_digest, str)
        ):
            _tool_execution_requirement.set(
                ToolExecutionRequirement(
                    tool_name=tool_name,
                    command=command,
                    sandbox=SandboxExecutionRequirement(
                        backend_id=sandbox_backend,
                        canonical_cwd=sandbox_cwd,
                        policy_digest=policy_digest,
                        capability_digest=capability_digest,
                    ),
                )
            )

    return None


async def _ask_once_only(approver: Approver, tool_name: str, arguments: dict, decision):
    """Ask an interactive approver for a one-off consent (no session/always choices)."""
    from koder_agent.harness.permissions.interactive_approver import InteractiveApprover

    if isinstance(approver, RoutingApprover):
        parent = approver._parent
        if isinstance(parent, InteractiveApprover):
            return await parent(
                tool_name, arguments, decision, requester=approver.requester, once_only=True
            )
    if isinstance(approver, InteractiveApprover):
        return await approver(tool_name, arguments, decision, once_only=True)
    return await approver(tool_name, arguments, decision)


async def approve_sandbox_network(
    arguments: dict, reason: str, *, context: ToolPermissionContext | None = None
) -> str | None:
    """Ask whether a denied sandbox request may proceed once or for this session.

    Returns ``"once"``, ``"session"`` or ``None``. Nothing is persisted: an
    "always" answer is treated as this session only.
    """
    from koder_agent.harness.permissions.results import PermissionEvaluationResult

    ctx = context or _tool_permission_ctx.get()
    if ctx is None or ctx.approver is None:
        return None
    decision = PermissionEvaluationResult.approval_required(
        tool_name="sandbox_network", reason=reason
    )
    from koder_agent.harness.permissions.interactive_approver import InteractiveApprover

    scope = f"{','.join(arguments.get('methods', ()))} {arguments.get('url', '')}" + (
        arguments.get("path_prefix", "") if arguments.get("path_prefix", "").startswith("/") else ""
    )
    approver = ctx.approver
    try:
        if isinstance(approver, RoutingApprover) and isinstance(
            approver._parent, InteractiveApprover
        ):
            verdict = await approver._parent(
                "sandbox_network",
                arguments,
                decision,
                requester=approver.requester,
                session_scope=scope,
            )
        elif isinstance(approver, InteractiveApprover):
            verdict = await approver("sandbox_network", arguments, decision, session_scope=scope)
        else:
            verdict = await approver("sandbox_network", arguments, decision)
    except Exception:
        logger.debug("Sandbox network approver raised", exc_info=True)
        return None
    if verdict in _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS:
        return "session"
    return "once" if verdict in _ALLOW_ONCE_RESULTS else None


async def approve_sandbox_degradation(
    tool_name: str,
    arguments: dict,
    reason: str,
) -> bool:
    """Request a distinct approval before any degraded sandbox execution."""

    ctx = _tool_permission_ctx.get()
    if ctx is None or ctx.approver is None:
        return False

    from koder_agent.harness.permissions.results import PermissionEvaluationResult

    warning = f"sandbox degradation approval required before execution: {reason}"
    decision = PermissionEvaluationResult.approval_required(
        tool_name=tool_name,
        reason=warning,
    )
    request_result = await _dispatch_permission_hooks(
        "PermissionRequest",
        tool_name,
        {
            "event": "PermissionRequest",
            "tool_name": tool_name,
            "tool_input": arguments,
            "reason": warning,
            "sandbox_degradation": True,
        },
    )
    await _dispatch_permission_hooks(
        "Notification",
        "permission_prompt",
        {
            "event": "Notification",
            "notification_type": "permission_prompt",
            "tool_name": tool_name,
            "reason": warning,
            "sandbox_degradation": True,
        },
    )
    hook_decision = getattr(request_result, "permission_request_result", None)
    if isinstance(hook_decision, dict):
        behavior = hook_decision.get("behavior")
        if behavior == "allow":
            return True
        if behavior == "deny":
            return False
    try:
        verdict = await _ask_once_only(ctx.approver, tool_name, arguments, decision)
    except Exception:
        logger.debug("Sandbox degradation approver raised for %s", tool_name, exc_info=True)
        return False
    # A degraded run is its own one-off consent: no answer records a rule here.
    return verdict in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS)
