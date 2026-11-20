"""Interactive tool-approval prompt for the main agent session.

Wires the missing piece behind ``enforce_tool_permission``'s "requires approval"
branch: without an approver, that branch fell through to a TTY-aware fail-OPEN, so
every approval-gated mutating/exec tool ran unattended in an interactive session.

``build_interactive_approver`` returns an async callable matching the
``Approver`` contract expected by ``koder_agent.tools.permission_context``:

    approver(tool_name: str, arguments: dict, decision)
        -> "allow" | "session" | "always" | "deny"

The verdict strings map onto the sets ``enforce_tool_permission`` recognizes
(``_ALLOW_ONCE_RESULTS`` / ``_ALLOW_SESSION_RESULTS`` / ``_ALLOW_ALWAYS_RESULTS``);
``"deny"`` blocks the call.
The prompt reader is injectable so the decision logic is unit-testable without a
live terminal, and every failure mode (EOF, unrecognized input, reader error)
fails CLOSED (deny) rather than silently allowing.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Optional

from koder_agent.core.queued_input import (
    ApprovalBroker,
    ApprovalBrokerUnavailableError,
    ApprovalRequester,
)

from .tool_arguments import (
    ToolArgumentError,
    canonical_target_field,
    extract_canonical_tool_target,
    normalize_tool_arguments,
)

# Verdict strings understood by enforce_tool_permission.
_ALLOW = "allow"
_SESSION = "session"
_ALWAYS = "always"
_DENY = "deny"

# Single-key answers -> verdict.
_ANSWER_MAP = {
    "y": _ALLOW,
    "yes": _ALLOW,
    "allow": _ALLOW,
    "o": _ALLOW,  # "once"
    "once": _ALLOW,
    "s": _SESSION,
    "session": _SESSION,
    "a": _ALWAYS,
    "always": _ALWAYS,
    "n": _DENY,
    "no": _DENY,
    "d": _DENY,
    "deny": _DENY,
}

Reader = Callable[[str], str]
_BIDI_CONTROLS = {0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)}


def _default_reader(prompt: str) -> str:
    """Read a line from the real terminal, failing closed on non-TTY or error."""
    try:
        if not sys.stdin.isatty():
            return ""
        return input(prompt)
    except Exception:
        return ""


def _sanitize(text: str) -> str:
    """Escape control characters so a malicious argument cannot spoof the prompt.

    A prompt-injected command/reason containing ANSI escapes, carriage returns,
    or newlines could otherwise visually rewrite the approval prompt (e.g. move
    the cursor up and overwrite the tool name) to trick the human into approving
    a disguised call. Render control chars (incl. ESC/CSI) as visible ``\\xNN``.
    """
    out = []
    for ch in text:
        code = ord(ch)
        if code < 0x20 or 0x7F <= code < 0xA0:
            out.append(f"\\x{code:02x}")
        elif code in _BIDI_CONTROLS or 0xD800 <= code < 0xE000:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


def _summarize_arguments(tool_name: str, arguments: dict) -> str:
    """Render the most decision-relevant argument for the prompt line."""
    if not isinstance(arguments, dict):
        return ""
    try:
        normalized = normalize_tool_arguments(tool_name, arguments)
    except ToolArgumentError as exc:
        return f"invalid_arguments={_sanitize(str(exc))}"
    target = extract_canonical_tool_target(tool_name, normalized)
    target_field = canonical_target_field(tool_name)
    if target is not None and target_field is not None:
        shown = target if len(target) <= 200 else target[:197] + "..."
        return f"{target_field}={_sanitize(shown)}"
    for key in ("args",):
        value = normalized.get(key)
        if isinstance(value, str) and value.strip():
            shown = value if len(value) <= 200 else value[:197] + "..."
            return f"{key}={_sanitize(shown)}"
    return ""


_SHELL_TOOLS = frozenset({"run_shell", "run_powershell", "git_command"})
# Preview sources are bounded before the renderer diffs or highlights them.
_PREVIEW_CHARS = 64 * 1024


def _existing_text(path: str) -> tuple[bool, str | None]:
    """``(exists, content)`` of a file about to be overwritten, for the preview.

    Read-only and bounded. ``content`` is ``None`` when an existing file is
    unreadable or too large, so it is never shown as an empty original.
    """
    from pathlib import Path

    from koder_agent.harness.execution_context import get_execution_cwd

    try:
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = Path(get_execution_cwd()) / target
        if not target.is_file():
            return False, None
        if target.stat().st_size > _PREVIEW_CHARS:
            return True, None
        return True, target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True, None


def _approval_preview(tool_name: str, normalized: dict | None, target: str | None):
    """Presentation-only preview of what an approval would authorize."""
    from koder_agent.ui.panels.approvals import ApprovalPreview

    if normalized is None or not target:
        return ApprovalPreview()

    def text(key: str) -> str:
        value = normalized.get(key)
        return value[:_PREVIEW_CHARS] if isinstance(value, str) else ""

    if tool_name in _SHELL_TOOLS:
        return ApprovalPreview(kind="command", text=target[:_PREVIEW_CHARS])
    if tool_name == "edit_file":
        # Mirror edit_file's dispatch: old/new strings win and a ``diff`` sent
        # alongside them is ignored, so it must never be what is previewed.
        replacing = isinstance(normalized.get("old_string"), str) and isinstance(
            normalized.get("new_string"), str
        )
        if not replacing and text("diff"):
            return ApprovalPreview(kind="diff", path=target, patch=text("diff"))
        old, new = text("old_string"), text("new_string")
        _exists, content = _existing_text(target)
        if content and old and old in content:
            # Diff the whole file so line numbers and context are the real ones.
            count = -1 if normalized.get("replace_all") is True else 1
            return ApprovalPreview(
                kind="diff", path=target, old=content, new=content.replace(old, new, count)
            )
        return ApprovalPreview(kind="diff", path=target, old=old, new=new)
    if tool_name == "write_file":
        if not isinstance(normalized.get("content"), str):
            return ApprovalPreview(
                kind="text", text=f"{target}\nThis request does not include a text preview."
            )
        exists, existing = _existing_text(target)
        if exists and existing is None:
            return ApprovalPreview(kind="text", text=f"{target} (replaces an existing file)")
        return ApprovalPreview(kind="diff", path=target, old=existing or "", new=text("content"))
    if tool_name == "append_file":
        return ApprovalPreview(kind="diff", path=target, old="", new=text("content"))
    return ApprovalPreview()


def _managed_prompt(
    tool_name: str,
    arguments: dict,
    reason: str,
    persistent_scope: str | None,
    session: bool = False,
    *,
    requester: ApprovalRequester | None = None,
    persistent: bool = True,
):
    """The next renderer's structured request (presentation only).

    Its options mirror ``_ANSWER_MAP`` (``y`` once, ``s`` this session and
    ``a`` persistent only with an explainable scope — ``s`` also needs a
    session — and ``n`` deny); the submitted answer is still parsed by the
    approver exactly as before.
    """
    from koder_agent.ui.panels.approvals import ApprovalPreview, approval_prompt

    normalized = None
    target = None
    if isinstance(arguments, dict):
        try:
            normalized = normalize_tool_arguments(tool_name, arguments)
        except ToolArgumentError:
            normalized = None
        else:
            target = extract_canonical_tool_target(tool_name, normalized)
    summary = _summarize_arguments(tool_name, arguments)
    preview = _approval_preview(tool_name, normalized, target)
    if not preview.kind and summary:
        preview = ApprovalPreview(kind="text", text=summary)
    return approval_prompt(
        tool_name=tool_name,
        target=target if target is not None else summary,
        reason=reason,
        preview=preview,
        rule=persistent_scope,
        session=session,
        requester=requester.display if requester is not None else "",
        foreground_agent=requester is not None and not requester.background,
        persistent=persistent,
    )


class InteractiveApprover:
    """Prompt the user to allow/session/always/deny one tool call.

    Main-session calls use it directly. A subagent call reaches it only
    through a routing approver (``tools.permission_context``), which binds
    ``requester`` from the child's own context; such a request is shown only
    on the managed (next renderer) channel and fails closed everywhere else
    (D4). ``name_only`` requests carry no arguments, so only "once" and
    "deny" are offered.
    """

    def __init__(
        self,
        reader: Optional[Reader] = None,
        approval_broker: ApprovalBroker | None = None,
        rule_preview: Callable[[str, dict], str | None] | None = None,
    ) -> None:
        self._reader = reader
        self._broker = approval_broker
        self._rule_preview = rule_preview

    def subagent_channel(self) -> ApprovalBroker | None:
        """The managed broker subagent requests may be routed to, if any.

        Only the interactive TUI's host broker qualifies: plain stdin prompts,
        headless runs and retired hosts return ``None`` (children keep the
        always-deny approver).
        """
        broker = self._broker
        if broker is not None and broker.is_managed and broker.is_active:
            return broker
        return None

    async def __call__(
        self,
        tool_name: str,
        arguments: dict,
        decision: Any,
        *,
        requester: ApprovalRequester | None = None,
        name_only: bool = False,
        once_only: bool = False,
        session_scope: str | None = None,
    ) -> str:
        from .rule_sources import current_permission_session_id

        approval_broker = self._broker
        read = self._reader or _default_reader
        if requester is not None and (approval_broker is None or not approval_broker.is_managed):
            # A child request is never read from a terminal: only the
            # managed queue can attribute and serialize it (D4).
            return _DENY
        reason = getattr(decision, "reason", "") or ""
        # A session answer is only meaningful when there is a session to keep
        # the rule for; enforce_tool_permission binds the same id.
        has_session = current_permission_session_id() is not None
        # The rule a session/persistent answer would record, derived exactly as
        # enforce_tool_permission derives it. "This session" is offered — and
        # accepted — on every channel only when this scope exists and is shown,
        # so the recorded rule is never wider than what the human read (§13.2).
        persistent_scope = None
        # A one-off consent (sandbox degradation) records nothing, so it only
        # offers "once" or "deny" instead of choices that would be downgraded.
        if self._rule_preview is not None and not name_only and not once_only:
            try:
                persistent_scope = self._rule_preview(tool_name, arguments) or None
            except Exception:
                persistent_scope = None
        session_offered = bool(persistent_scope) and has_session
        # The scope a session answer covers; equals the persistent one unless the
        # caller holds a session-only grant (never saved, so no "always" choice).
        session_display = persistent_scope
        if session_scope and not once_only and not name_only:
            session_display, persistent_scope, session_offered = session_scope, None, True
        arg_summary = _summarize_arguments(tool_name, arguments)
        # tool_name comes from our own registry, but arguments/reason may echo
        # untrusted, prompt-injected content — sanitize control chars so they
        # can't rewrite the prompt the human reads.
        lines = [f"\nPermission required: {_sanitize(tool_name)}"]
        if arg_summary:
            lines.append(f"  {arg_summary}")
        if reason:
            lines.append(f"  reason: {_sanitize(reason)}")
        if session_offered:
            lines.append(
                f"  [s] scope: {_sanitize(tool_name)}({_sanitize(session_display)})"
                " until this session ends; never saved"
            )
        if persistent_scope:
            # "Always" writes a rule to disk: show exactly which one first.
            lines.append(
                f"  [a] scope: {_sanitize(tool_name)}({_sanitize(persistent_scope)})"
                " saved for future sessions"
            )
        lines.append(
            "  [y]allow once  "
            + ("[s]this session  " if session_offered else "")
            + ("[a]always allow  " if persistent_scope else "")
            + "[n]deny > "
        )
        prompt = "\n".join(lines)
        details = None
        if approval_broker is not None and approval_broker.is_managed:
            from koder_agent.harness.agents.runtime_context import get_runtime_agent_session
            from koder_agent.harness.execution_context import get_execution_cwd

            session_owner = get_runtime_agent_session()
            requester_id = getattr(session_owner, "session_id", None)
            from koder_agent.ui.copy import ui_debug_enabled

            # Session identity is a diagnostic, not consent content (§11.5).
            requester_line = (
                [
                    "Requester session: "
                    + (_sanitize(str(requester_id)) if requester_id else "(not supplied)")
                ]
                if ui_debug_enabled()
                else []
            )
            agent_line = (
                [f"Requested by agent: {_sanitize(requester.display)}"]
                if requester is not None
                else []
            )
            if name_only:
                argument_lines = ["Arguments: not available (this tool is checked by name only)."]
            else:
                argument_lines = [
                    "Arguments (literal; controls are escaped):",
                    json.dumps(arguments, ensure_ascii=False, indent=2, default=str).translate(
                        {
                            code: f"\\u{code:04x}"
                            for code in (
                                *range(0x7F, 0xA0),
                                *_BIDI_CONTROLS,
                                *range(0xD800, 0xE000),
                            )
                        }
                    ),
                ]
            details = "\n".join(
                [
                    f"Permission required: {_sanitize(tool_name)}",
                    *agent_line,
                    f"Working directory: {_sanitize(str(get_execution_cwd()))}",
                    *requester_line,
                    f"Reason: {_sanitize(reason)}",
                    "Allow once: this call only.",
                    *(
                        [
                            f"Session allow scope: {_sanitize(tool_name)}"
                            f"({_sanitize(session_display)})"
                            "\nThis rule lasts until this session ends or Koder exits;"
                            " it is never saved."
                        ]
                        if session_offered
                        else []
                    ),
                    (
                        f"Always allow scope: {_sanitize(tool_name)}({_sanitize(persistent_scope)})"
                        "\nThis rule persists for this and future sessions."
                        if persistent_scope
                        else "Persistent approval unavailable: no explainable rule scope."
                    ),
                    "Deny / Esc / EOF: do not authorize this call.",
                    *argument_lines,
                ]
            )
            try:
                prompt = _managed_prompt(
                    tool_name,
                    arguments,
                    reason,
                    session_display,
                    session_offered,
                    requester=requester,
                    persistent=persistent_scope is not None,
                )
            except Exception:
                # Presentation must never block the request: keep the plain
                # prompt; the answer is parsed identically either way.
                prompt = "\n".join(
                    part
                    for part in (
                        f"Permission required: {_sanitize(tool_name)}",
                        (
                            f"Requested by agent: {_sanitize(requester.display)}"
                            if requester is not None
                            else ""
                        ),
                        "[y]allow once  "
                        + ("[s]this session  " if session_offered else "")
                        + ("[a]persistent rule  " if persistent_scope else "")
                        + "[n]deny · Ctrl+O details",
                        arg_summary,
                    )
                    if part
                )

        try:
            if approval_broker is not None:
                try:
                    if requester is not None:
                        answer = await approval_broker.request(
                            prompt, details=details, requester=requester
                        )
                    elif details is not None:
                        answer = await approval_broker.request(prompt, details=details)
                    else:
                        answer = await approval_broker.request(prompt)
                except ApprovalBrokerUnavailableError:
                    if approval_broker.is_managed:
                        return _DENY
                else:
                    verdict = _ANSWER_MAP.get(answer.strip().lower(), _DENY)
                    if verdict == _ALWAYS and not persistent_scope:
                        return _DENY
                    if verdict == _SESSION and not session_offered:
                        return _DENY
                    return verdict

            # The default reader blocks on terminal input; run it off the event
            # loop so a pending prompt cannot freeze streaming, background agents,
            # channel consumers, or the ESC-cancel path (review findings 4/8). A
            # custom (test) reader is called directly to keep tests deterministic.
            if self._reader is None:
                import asyncio

                answer = await asyncio.to_thread(read, prompt)
            else:
                answer = read(prompt)
        except Exception:
            # Any reader failure (including EOFError) fails closed.
            return _DENY

        if not isinstance(answer, str):
            return _DENY
        verdict = _ANSWER_MAP.get(answer.strip().lower(), _DENY)
        if verdict == _SESSION and not session_offered:
            # Never record a session rule the prompt did not display.
            return _DENY
        if verdict == _ALWAYS and not persistent_scope:
            # Never persist a rule the prompt did not display.
            return _DENY
        return verdict


def build_interactive_approver(
    reader: Optional[Reader] = None,
    approval_broker: ApprovalBroker | None = None,
    rule_preview: Callable[[str, dict], str | None] | None = None,
) -> InteractiveApprover:
    """Build an async approver that prompts the user to allow/session/always/deny.

    Args:
        reader: Optional callable ``(prompt) -> answer`` used to obtain the user's
            choice. Injectable for tests; defaults to a fail-closed terminal reader.
        approval_broker: Optional prompt-toolkit broker. When its queued-input app
            is active, it owns stdin and supplies the answer instead of ``reader``.

    Returns:
        An :class:`InteractiveApprover`: an async callable
        ``(tool_name, arguments, decision) -> str`` returning ``"allow"``,
        ``"session"``, ``"always"``, or ``"deny"``.
    """
    return InteractiveApprover(
        reader=reader, approval_broker=approval_broker, rule_preview=rule_preview
    )
