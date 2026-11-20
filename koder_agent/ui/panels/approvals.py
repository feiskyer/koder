"""Shared option list for approvals and questions (§11.3).

Producers (the permission approver, MCP elicitation, questionnaires) describe
a choice as an :class:`OptionPrompt`: a ``str`` subclass whose text is the
unchanged plain label, plus structured ``choices``. Every existing consumer
(the approval broker, input requests, plain stdin readers, answer parsing) keeps
seeing the same string and receives the same answer strings; only the next
renderer looks at the structure and paints a numbered list with single-key
shortcuts.

The option list never decides anything. A choice submits its ``value`` (for
approvals ``y`` / ``s`` / ``a`` / ``n``) through the existing answer path, where the
approver maps it to a verdict; cancel, EOF and stale answers stay denials.

This module is import-light: Rich and the diff component load only when a
block is actually painted.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rich.text import Text

__all__ = [
    "ALLOW",
    "ALWAYS",
    "APPROVAL_AGENT_HINT",
    "APPROVAL_HINT",
    "DENY",
    "QUESTION_HINT",
    "SESSION",
    "ApprovalPreview",
    "ApprovalPrompt",
    "Choice",
    "OptionPrompt",
    "approval_prompt",
    "choice_prompt",
    "confirm_prompt",
    "decision_record",
    "option_key_bindings",
    "render_option_block",
]

ALLOW = "allow"
ALWAYS = "always"
DENY = "deny"
SESSION = "session"

APPROVAL_HINT = "↑↓ select · enter confirm · ctrl+o full details"
# A foreground child's request: Esc denies the call, Ctrl+C also interrupts
# the parent turn that owns the child (§13.3).
APPROVAL_AGENT_HINT = "↑↓ select · enter confirm · ctrl+c interrupt · ctrl+o full details"
QUESTION_HINT = "↑↓ select · enter confirm · esc cancel"

# Preview caps. The diff limit follows §11.3; commands are short by nature
# and anything longer belongs in the Ctrl+O details view.
_DIFF_ROWS = 40
_COMMAND_ROWS = 6
_TEXT_ROWS = 3
# Preview sources are bounded before any diffing or highlighting work.
PREVIEW_SOURCE_CHARS = 64 * 1024
_RECORD_TARGET_CHARS = 160
_INDENT = " "

_TITLES = {
    "run_shell": "Run shell command",
    "run_powershell": "Run PowerShell command",
    "git_command": "Run git command",
    "write_file": "Write file",
    "append_file": "Append to file",
    "edit_file": "Edit file",
    "notebook_edit": "Edit notebook",
    "web_fetch": "Fetch URL",
    "read_mcp_resource": "Read MCP resource",
}
_QUESTIONS = {
    "run_shell": "Allow this command?",
    "run_powershell": "Allow this command?",
    "git_command": "Allow this command?",
    "write_file": "Allow writing this file?",
    "append_file": "Allow this edit?",
    "edit_file": "Allow this edit?",
    "notebook_edit": "Allow this edit?",
    "web_fetch": "Allow this request?",
}


@dataclass(frozen=True)
class Choice:
    """One selectable option; ``value`` is the answer string it submits."""

    label: str
    value: str
    key: str = ""
    keys_hint: str = ""
    verdict: str = ""

    @property
    def shortcut(self) -> str:
        return self.keys_hint or self.key


class OptionPrompt(str):
    """A prompt label that also carries a structured, ordered option list."""

    choices: tuple[Choice, ...]
    question: str
    default_index: int
    hint: str

    def __new__(
        cls,
        text: str,
        *,
        choices: Iterable[Choice],
        question: str = "",
        default_index: int = 0,
        hint: str = QUESTION_HINT,
    ) -> OptionPrompt:
        prompt = super().__new__(cls, text)
        prompt.choices = tuple(choices)
        if not prompt.choices:
            raise ValueError("an option prompt needs at least one choice")
        prompt.question = question or str(text).strip().rstrip(":").strip()
        prompt.default_index = min(max(0, default_index), len(prompt.choices) - 1)
        prompt.hint = hint
        return prompt

    def index_for_key(self, key: str) -> int | None:
        """Digit 1-9 selects by position; letters select a choice's own key."""
        if not key:
            return None
        if key.isdigit():
            index = int(key) - 1
            return index if 0 <= index < len(self.choices) else None
        key = key.lower()
        for index, choice in enumerate(self.choices):
            if choice.key and choice.key == key:
                return index
        return None


def confirm_prompt(text: str, *, question: str = "", default: bool = True) -> OptionPrompt:
    """Yes/No question whose answers are the existing ``y`` / ``n`` strings."""
    return OptionPrompt(
        text,
        choices=(Choice("Yes", "y", key="y"), Choice("No", "n", key="n")),
        question=question,
        default_index=0 if default else 1,
    )


def choice_prompt(
    text: str,
    *,
    question: str = "",
    choices: Sequence[tuple[str, str]],
    default_index: int = 0,
) -> OptionPrompt:
    """Numbered choices from ``(label, value)`` pairs (digits select)."""
    return OptionPrompt(
        text,
        choices=(Choice(label, value) for label, value in choices),
        question=question,
        default_index=default_index,
    )


@dataclass(frozen=True)
class ApprovalPreview:
    """What the approval block previews: a command, a diff, or plain text.

    ``diff`` previews come either from ``old``/``new`` text (a string edit or a
    file write) or from a unified ``patch``. Sources are already bounded by
    the producer; nothing here reads files.
    """

    kind: str = ""  # "command" | "diff" | "text"
    text: str = ""
    path: str = ""
    old: str = ""
    new: str = ""
    patch: str = ""


def _approval_choices(
    tool_name: str, rule: str | None, session: bool = False, persistent: bool = True
) -> tuple[Choice, ...]:
    choices = [Choice("Yes, once", "y", key="y", verdict=ALLOW)]
    if rule and session:
        # Same scope as the persistent rule, kept in memory for this session.
        choices.append(
            Choice(
                f"Yes, for this session: `{tool_name}({rule})`",
                "s",
                key="s",
                verdict=SESSION,
            )
        )
    if rule and persistent:
        choices.append(
            Choice(f"Yes, always for `{tool_name}({rule})`", "a", key="a", verdict=ALWAYS)
        )
    choices.append(
        Choice(
            "No, and tell Koder what to do instead",
            "n",
            key="n",
            keys_hint="n / esc",
            verdict=DENY,
        )
    )
    return tuple(choices)


class ApprovalPrompt(OptionPrompt):
    """A permission request: action, target, preview, reason and choices.

    The persistent ``a`` choice exists only when the permission service
    supplied an explainable ``rule``; its label spells that rule out. The
    ``s`` choice (same rule, this session only) additionally needs
    ``session`` — a session the rule can be kept for.

    ``requester`` names the subagent that asked (bound by the routing
    approver, never taken from the call's arguments); it is empty for the
    main session. ``foreground_agent`` marks a child of the running turn.
    """

    tool_name: str
    action: str
    target: str
    reason: str
    preview: ApprovalPreview
    rule: str | None
    session: bool
    requester: str
    foreground_agent: bool

    def __new__(
        cls,
        text: str,
        *,
        tool_name: str,
        target: str = "",
        reason: str = "",
        preview: ApprovalPreview | None = None,
        rule: str | None = None,
        session: bool = False,
        action: str = "",
        question: str = "",
        requester: str = "",
        foreground_agent: bool = False,
        persistent: bool = True,
    ) -> ApprovalPrompt:
        foreground_agent = bool(requester) and foreground_agent
        prompt = super().__new__(
            cls,
            text,
            choices=_approval_choices(tool_name, rule, session, persistent),
            question=question or _QUESTIONS.get(tool_name, "Allow this action?"),
            hint=APPROVAL_AGENT_HINT if foreground_agent else APPROVAL_HINT,
        )
        prompt.tool_name = tool_name
        prompt.action = action or _TITLES.get(tool_name, f"Use {tool_name}")
        prompt.target = target
        prompt.reason = reason
        prompt.preview = preview or ApprovalPreview()
        prompt.rule = rule or None
        prompt.session = bool(rule and session)
        # A session-only scope (e.g. a sandbox network grant) is never saved.
        prompt.persistent = persistent
        prompt.requester = requester
        prompt.foreground_agent = foreground_agent
        return prompt

    def verdict_for(self, answer: str) -> str:
        """The outcome an answer stands for; anything unknown is a denial."""
        value = (answer or "").strip().lower()
        for choice in self.choices:
            if choice.value == value:
                return choice.verdict or DENY
        return DENY


def _plain(value: str, limit: int = 200) -> str:
    from .tools import _safe

    safe, clipped = _safe(value, limit, inline=True)
    return safe + ("…" if clipped else "")


def approval_prompt(
    *,
    tool_name: str,
    target: str = "",
    reason: str = "",
    preview: ApprovalPreview | None = None,
    rule: str | None = None,
    session: bool = False,
    requester: str = "",
    foreground_agent: bool = False,
    persistent: bool = True,
) -> ApprovalPrompt:
    """Build a request whose plain text is a readable fallback of the block."""
    preview = preview or ApprovalPreview()
    lines = [_TITLES.get(tool_name, f"Use {tool_name}")]
    if requester:
        lines.append(requester_line(requester))
    if target:
        lines.append(("$ " if preview.kind == "command" else "") + _plain(target))
    if reason:
        lines.append(f"Reason: {_plain(reason, 140)}")
    lines.append(_QUESTIONS.get(tool_name, "Allow this action?"))
    for index, choice in enumerate(_approval_choices(tool_name, rule, session, persistent), 1):
        lines.append(f"{index}. {_plain(choice.label, 400)} ({choice.shortcut})")
    foreground_agent = bool(requester) and foreground_agent
    lines.append(APPROVAL_AGENT_HINT if foreground_agent else APPROVAL_HINT)
    return ApprovalPrompt(
        "\n".join(lines),
        tool_name=tool_name,
        target=target,
        reason=reason,
        preview=preview,
        rule=rule,
        session=session,
        requester=requester,
        foreground_agent=foreground_agent,
        persistent=persistent,
    )


def requester_line(requester: str) -> str:
    """The row naming the subagent behind a request (§13.3)."""
    return f"Requested by agent: {_plain(requester, 120)}"


# -- rendering -----------------------------------------------------------------


def _safe_line(value: str, width: int) -> str:
    from .tools import _inline

    text, _ = _inline(value, max(1, width), budget=4096)
    return text


def _chop(text: Text, width: int) -> list[Text]:
    """Fold styled text into rows of at most ``width`` cells, by grapheme cells."""
    from rich.cells import cell_len

    rows: list[Text] = []
    for logical in text.split("\n", allow_blank=True):
        if not logical.plain:
            rows.append(logical)
            continue
        offsets: list[int] = []
        used = 0
        for index, char in enumerate(logical.plain):
            size = cell_len(char)
            if used + size > width and used:
                offsets.append(index)
                used = 0
            used += size
        rows.extend(logical.divide(offsets))
    return rows


def _command_rows(command: str, width: int) -> list[Text]:
    from rich.text import Text

    from .diff import _highlight
    from .tools import _safe

    source = command[:PREVIEW_SOURCE_CHARS].replace("\t", "    ")
    safe, _ = _safe(source, PREVIEW_SOURCE_CHARS)
    rows = _chop(_highlight(safe, "command.sh"), max(1, width - 2))
    out = []
    for index, row in enumerate(rows):
        line = Text("$ " if index == 0 else "  ")
        line.append_text(row)
        out.append(line)
    return out


def _diff_files(preview: ApprovalPreview):
    from .diff import diff_from_texts, parse_unified_diff

    if preview.patch:
        return parse_unified_diff(preview.patch[:PREVIEW_SOURCE_CHARS])[0]
    return diff_from_texts(
        preview.old[:PREVIEW_SOURCE_CHARS],
        preview.new[:PREVIEW_SOURCE_CHARS],
        preview.path or "file",
    )


def _option_rows(prompt: OptionPrompt, selected: int, width: int) -> list[Text]:
    from rich.style import Style
    from rich.text import Text

    from .. import theme

    accent = theme.rich_style("accent")
    muted = theme.rich_style("muted")
    rows = []
    for index, choice in enumerate(prompt.choices):
        chosen = index == selected
        row = Text(no_wrap=True, overflow="ellipsis")
        row.append("› " if chosen else "  ", accent if chosen else None)
        number = f"{index + 1}. "
        shortcut = f" ({choice.shortcut})" if choice.shortcut else ""
        room = max(1, width - 2 - len(number) - len(shortcut))
        row.append(
            number + _safe_line(choice.label, room), accent + Style(bold=True) if chosen else None
        )
        if shortcut:
            row.append(shortcut, muted)
        rows.append(row)
    return rows


def _preview(approval: ApprovalPrompt, width: int) -> tuple[Text | None, list[Text], int, int]:
    """``(target row, preview rows, rows not built, row cap)`` for a request."""
    from rich.text import Text

    from .. import theme

    preview = approval.preview
    if preview.kind == "command":
        return None, _command_rows(preview.text or approval.target, width), 0, _COMMAND_ROWS
    if preview.kind == "diff":
        from .diff import diff_rows, diff_stats, stat_label

        files = _diff_files(preview)
        added, removed = diff_stats(files)
        stats = f" {stat_label(added, removed)}"
        target = Text(no_wrap=True, overflow="ellipsis")
        target.append(
            _safe_line(approval.target or preview.path, max(1, width - len(stats))), "bold"
        )
        target.append(stats, theme.rich_style("muted"))
        rows, omitted = diff_rows(files, width=width, max_lines=_DIFF_ROWS, indent=1)
        if not rows:
            rows = [Text("(no changes)", theme.rich_style("muted"))]
        return target, rows, omitted, _DIFF_ROWS
    source = preview.text or approval.target
    if not source:
        return None, [], 0, 0
    from .tools import _safe

    safe, _ = _safe(source[:PREVIEW_SOURCE_CHARS], PREVIEW_SOURCE_CHARS)
    return None, _chop(Text(safe), width), 0, _TEXT_ROWS


def _append_row(block: Text, row: Text | str, style=None) -> None:
    block.append("\n" + _INDENT)
    if isinstance(row, str):
        block.append(row, style)
    else:
        block.append_text(row)


def render_option_block(
    prompt: OptionPrompt,
    selected: int,
    *,
    width: int,
    max_rows: int | None = None,
) -> Text:
    """Paint the §11.3 block.

    Every row fits ``width`` and the block fits ``max_rows``: the preview folds
    to a ``… +N lines (ctrl+o)`` hint first; when even a one-row preview does
    not fit, the question, reason and target rows give way (they stay in
    Ctrl+O details). A diff keeps its target row (path and stats) over the
    preview. Rule, title, options and hint are never dropped.
    """
    from rich.style import Style
    from rich.text import Text

    from .. import theme
    from ..copy import more_lines

    width = max(8, width)
    inner = width - len(_INDENT)
    accent = theme.rich_style("accent")
    muted = theme.rich_style("muted")
    selected = min(max(0, selected), len(prompt.choices) - 1)
    approval = prompt if isinstance(prompt, ApprovalPrompt) else None

    target, rows, unbuilt, cap = (None, [], 0, 0)
    reason = ""
    if approval is not None:
        target, rows, unbuilt, cap = _preview(approval, inner)
        reason = approval.reason
    options = _option_rows(prompt, selected, inner)

    # rule + title + options + hint, then the approval-only rows.
    fixed = 2 + len(options) + 1
    requester = approval.requester if approval is not None else ""
    # Who asks is consent content: never shed for space, like the title.
    fixed += bool(requester)
    show_question = approval is not None
    if approval is not None:
        fixed += 1 + (target is not None) + bool(reason)
        # A short terminal keeps the decision on screen: shed the optional
        # rows (least informative first) until one preview row fits too.
        preview_row = 1 if rows or unbuilt else 0
        # A diff's target row carries the path and +A -R stats; it outranks a
        # lone preview row (which would only be the fold hint).
        keep_target = approval.preview.kind == "diff"
        while max_rows is not None and fixed + preview_row > max_rows:
            if show_question:
                show_question = False
            elif reason:
                reason = ""
            elif keep_target and target is not None and preview_row:
                rows, unbuilt, preview_row = [], 0, 0
                continue
            elif target is not None:
                target = None
            else:
                break
            fixed -= 1
    budget = cap if max_rows is None else min(cap, max(1, max_rows - fixed))
    total = len(rows) + unbuilt
    if total > budget:
        keep = max(0, budget - 1)
        rows = rows[:keep] + [Text(more_lines(total - keep), muted)]

    block = Text(no_wrap=True, overflow="ellipsis")
    block.append("─" * width, accent)
    head = approval.action if approval is not None else prompt.question
    _append_row(block, _safe_line(head, inner), accent + Style(bold=True))
    if requester:
        _append_row(block, _safe_line(requester_line(requester), inner), accent)
    if target is not None:
        _append_row(block, target)
    for row in rows:
        row.truncate(inner, overflow="ellipsis")
        _append_row(block, row)
    if reason:
        _append_row(block, _safe_line(f"Reason: {reason}", inner), muted)
    if show_question:
        _append_row(block, _safe_line(prompt.question, inner))
    for row in options:
        _append_row(block, row)
    _append_row(block, _safe_line(prompt.hint, inner), muted)
    return block


def _record_target(prompt: ApprovalPrompt) -> str:
    target = (prompt.target or "").strip()
    if not target:
        return prompt.tool_name
    first = target.splitlines()[0] if target.splitlines() else target
    suffix = " …" if len(first) < len(target) else ""
    return f"{prompt.tool_name} {first}{suffix}"


def decision_record(prompt: ApprovalPrompt, answer: str) -> Text:
    """One history line: ``✔ Allowed once: …`` / ``✔ Allowed for this session:
    <rule>`` / ``✔ Always allowed: <rule>`` / ``✗ Denied: …``. It reports the
    verdict the answer maps to, never more."""
    from rich.text import Text

    from .. import theme
    from .tools import _inline

    verdict = prompt.verdict_for(answer)
    record = Text(no_wrap=True, overflow="ellipsis")
    # A child's decision names the child up front, where clipping cannot hide it.
    who = f" for agent {prompt.requester}" if prompt.requester else ""
    if verdict == SESSION and prompt.rule and prompt.session:
        record.append("✔ ", theme.rich_style("success"))
        subject = f"Allowed for this session{who}: {prompt.tool_name}({prompt.rule})"
    elif verdict == ALWAYS and prompt.rule and getattr(prompt, "persistent", True):
        record.append("✔ ", theme.rich_style("success"))
        subject = f"Always allowed{who}: {prompt.tool_name}({prompt.rule})"
    elif verdict == ALLOW:
        record.append("✔ ", theme.rich_style("success"))
        subject = f"Allowed once{who}: {_record_target(prompt)}"
    else:
        record.append("✗ ", theme.rich_style("error"))
        subject = f"Denied{who}: {_record_target(prompt)}"
    safe, _ = _inline(subject, _RECORD_TARGET_CHARS, budget=4096)
    record.append(safe)
    return record


def option_key_bindings(host):
    """Keys of the focused option list; they take priority over the composer's.

    ``y`` / ``s`` / ``a`` / ``n`` and digits act on a single key; ↑↓ (and Ctrl+P/N)
    move, Enter confirms, Esc cancels through the host (an approval cancel is
    a denial). Keys arriving right after the list appears are typeahead and
    are swallowed (``host.option_keys_armed``). Bindings are eager and local to the list, so an Escape is never
    first swallowed by vi insert mode, and other keys are inert.
    """
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.keys import Keys

    kb = KeyBindings()

    @kb.add("up", eager=True)
    @kb.add("c-p", eager=True)
    def _up(event) -> None:
        if host.option_keys_armed():
            host.move_option(-1)

    @kb.add("down", eager=True)
    @kb.add("c-n", eager=True)
    @kb.add("tab", eager=True)
    def _down(event) -> None:
        if host.option_keys_armed():
            host.move_option(1)

    @kb.add("enter", eager=True)
    def _confirm(event) -> None:
        if host.option_keys_armed():
            host.choose_option()

    @kb.add("escape", eager=True)
    def _cancel(event) -> None:
        host.request_cancel()

    def _shortcut(event) -> None:
        prompt = host.option_prompt
        if prompt is None or not host.option_keys_armed():
            return
        index = prompt.index_for_key(event.data)
        if index is not None:
            host.choose_option(index)

    for key in (*"123456789", "y", "s", "a", "n", "Y", "S", "A", "N"):
        kb.add(key, eager=True)(_shortcut)

    @kb.add(Keys.Any)
    def _inert(event) -> None:
        """Typed text has nowhere to go while a choice is pending."""
        host.option_keys_armed()  # typing keeps the typeahead guard up

    return kb
