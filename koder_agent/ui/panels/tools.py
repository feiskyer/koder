"""Pure, bounded Rich tool content (§11.3); callers own execution and data.

Compact grammar::

    ● <Verb> <target> · <elapsed>
      └ <count summary | head-3 preview | failure reason>
        … +N lines (ctrl+o)

The dot color is the status (theme tokens only). No markup or ANSI parser is
used: unsafe terminal controls are displayed as literal escapes. Previews and
detail views have separate byte/physical-line budgets. Internal diagnostics
(call IDs, retention, display budgets) only appear with ``KODER_UI_DEBUG``.
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence

from rich.cells import cell_len, split_graphemes
from rich.style import Style
from rich.text import Text

from .. import theme
from ..copy import format_duration, more_lines, plural, ui_debug_enabled

PREVIEW_MAX_LINES = 48
PREVIEW_MAX_BYTES = 32 * 1024
DETAIL_MAX_LINES = 2048
DETAIL_MAX_BYTES = 64 * 1024
PREVIEW_OUTPUT_LINES = 3

DOT = "●"
BRANCH = "└ "
# Reserved bytes per styled span: SGR open (truecolor fg + bg) and reset.
_SPAN_BYTES = 40

VERBS = {
    "read_file": "Read",
    "write_file": "Wrote",
    "edit_file": "Edited",
    "append_file": "Edited",
    "notebook_edit": "Edited",
    "list_directory": "Listed",
    "glob_search": "Searched",
    "grep_search": "Searched",
    "run_shell": "Ran",
    "exec_command": "Ran",
    "write_stdin": "Polled",
    "apply_patch": "Patched",
    "view_image": "Viewed",
    "run_powershell": "Ran",
    "git_command": "Ran",
    "web_search": "Searched web",
    "web_fetch": "Fetched",
    "task_delegate": "Agent",
    "agent_tool": "Agent",
    "todo_write": "Updated plan",
    "todo_read": "Read plan",
}
READ_ONLY_TOOLS = frozenset({"read_file", "list_directory", "glob_search", "grep_search"})
SHELL_TOOLS = frozenset(
    {"run_shell", "run_powershell", "git_command", "exec_command", "write_stdin"}
)
FILE_EDIT_TOOLS = frozenset({"write_file", "edit_file", "append_file", "notebook_edit"})
TODO_TOOLS = frozenset({"todo_write", "todo_read"})

_STATUS_TOKENS = {
    "running": "muted",
    "completed": "success",
    "failed": "error",
    "cancelled": "warning",
    "interrupted": "warning",
    "unknown": "muted",
    "blocked": "warning",
    "awaiting approval": "warning",
    "awaiting_approval": "warning",
    "rejected": "warning",
    "idle": "muted",
}
_STATUS_NOTES = {
    "cancelled": "Cancelled",
    "interrupted": "Interrupted",
    "blocked": "Blocked",
    "awaiting approval": "Waiting for approval",
    "awaiting_approval": "Waiting for approval",
    "rejected": "Rejected by user",
}
_CLIPPED_HINT = "… (ctrl+o)"
_DETAIL_CLIPPED = "… shortened in this view"
_EXIT_CODE = re.compile(r"^\[exit code\]: (-?\d+)\s*$")
_READ_ROW = re.compile(r"^\s*\d+\|")
_UNCHANGED = re.compile(r"^File unchanged since last read \((\d+) lines?\)")
_BYTES = re.compile(r"\((\d+) bytes\)")
_GREP_LINE = re.compile(r"^(.+?)[:-](\d+)[:-]")


def fold_hint(omitted: int) -> str:
    """``… +N lines (ctrl+o)``."""
    return more_lines(omitted)


def _row_bytes(line: str, style: object = "") -> int:
    return len(line.encode("utf-8")) + 1 + (_SPAN_BYTES if style else 0)


def _text_bytes(text: Text) -> int:
    spans = len(text.spans) + (1 if text.style else 0)
    return len(text.plain.encode("utf-8")) + 1 + _SPAN_BYTES * spans


def _safe(value: str, budget: int, *, inline: bool = False) -> tuple[str, bool]:
    """Bound sanitation itself, including expansion of hostile control text."""
    pieces: list[str] = []
    used = 0
    for character in value:
        code = ord(character)
        if character == "\n":
            piece = r"\n" if inline else "\n"
        elif code < 32 or 0x7F <= code < 0xA0:
            piece = f"\\x{code:02x}"
        elif unicodedata.category(character) in {"Cf", "Cs", "Zl", "Zp"}:
            # Make bidi/hidden formatting inert as well as terminal escapes.
            piece = f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"
        else:
            piece = character
        size = len(piece.encode("utf-8"))
        if used + size > budget:
            return "".join(pieces), True
        pieces.append(piece)
        used += size
    return "".join(pieces), False


def _inline(value: str, width: int, *, budget: int = 1024) -> tuple[str, bool]:
    if width <= 0:
        return "", bool(value)
    safe, clipped = _safe(value, max(0, budget - 3), inline=True)
    if clipped:
        safe += "…"
    text = Text(safe)
    clipped |= cell_len(safe) > width
    text.truncate(width, overflow="ellipsis")
    return text.plain, clipped


def _lines(value: str, width: int) -> Iterator[str]:
    """Fold literal text by terminal cells without constructing a Console."""
    for logical in value.split("\n"):
        spans, _ = split_graphemes(logical)
        parts: list[str] = []
        cells = 0
        for start, end, size in spans:
            if cells + size > width and parts:
                yield "".join(parts)
                parts, cells = [], 0
            # A two-cell glyph cannot fit a one-cell viewport.
            parts.append(logical[start:end] if size <= width else "�")
            cells += min(size, width)
        yield "".join(parts)


def _token(name: str) -> Style:
    return theme.rich_style(name)


class _View:
    """A literal physical-line builder shared by the tool/agent/todo views."""

    def __init__(
        self,
        width: int,
        *,
        max_lines: int,
        max_bytes: int,
        footer_reserve: str = "",
    ) -> None:
        self.width = max(1, width)
        self.max_lines = max_lines
        self.max_bytes = max_bytes
        reserve = list(_lines(footer_reserve, self.width)) if footer_reserve else []
        # At impractically narrow widths, even the notice can exceed the whole
        # preview budget. Keep body space and bound the footer again at finish.
        self.lines_left = max_lines - min(len(reserve), max_lines // 2)
        self.bytes_left = max_bytes - min(
            sum(_row_bytes(line, "muted") for line in reserve), max_bytes // 2
        )
        self.rows: list[Text] = []
        self.clipped = False

    def add_row(self, row: Text) -> bool:
        """Admit one prebuilt, already sanitized row (truncated to the width)."""
        if cell_len(row.plain) > self.width:
            row = row.copy()
            row.truncate(self.width, overflow="ellipsis")
        size = _text_bytes(row)
        if not self.lines_left or size > self.bytes_left:
            self.clipped = True
            return False
        self.rows.append(row)
        self.lines_left -= 1
        self.bytes_left -= size
        return True

    def add(
        self,
        value: str,
        style: str | Style = "",
        *,
        max_bytes: int | None = None,
        max_lines: int | None = None,
        prefix: str = "",
        prefix_style: str | Style | None = None,
    ) -> bool:
        """Sanitize and fold literal text; the first row gets ``prefix``."""
        byte_budget = min(self.bytes_left, max_bytes if max_bytes is not None else self.bytes_left)
        line_budget = min(self.lines_left, max_lines if max_lines is not None else self.lines_left)
        lead = cell_len(prefix)
        if prefix and lead >= self.width:
            prefix, lead = "", 0
        fold = self.width - lead
        lead_style = prefix_style if prefix_style is not None else _token("muted")
        safe, clipped = _safe(value, byte_budget)
        if fold == 1:
            clipped |= any(cell_len(character) > 1 for character in safe)
        for index, line in enumerate(_lines(safe, fold)):
            head = prefix if index == 0 else " " * lead
            row = Text(no_wrap=True, overflow="crop")
            if head:
                row.append(head, lead_style)
            row.append(line, style)
            size = _text_bytes(row)
            if not line_budget:
                clipped = True
                break
            stop = size > byte_budget
            if stop:
                # A single grapheme can contain thousands of combining marks.
                # Keep a useful literal prefix rather than dropping the reason
                # or entire output just because its first row is byte-heavy.
                short, _ = _inline(
                    line,
                    fold,
                    budget=max(0, byte_budget - _text_bytes(Text(head, lead_style)) - _SPAN_BYTES),
                )
                row = Text(no_wrap=True, overflow="crop")
                if head:
                    row.append(head, lead_style)
                row.append(short, style)
                size = _text_bytes(row)
                clipped = True
                if size > byte_budget:
                    break
            self.rows.append(row)
            self.lines_left -= 1
            self.bytes_left -= size
            line_budget -= 1
            byte_budget -= size
            if stop:
                break
        self.clipped |= clipped
        return not clipped

    def finish(self, footer: str = "") -> Text:
        result = Text(no_wrap=True, overflow="crop")
        rows = list(self.rows)
        muted = _token("muted")
        if footer:
            rows.extend(Text(line, muted) for line in _lines(footer, self.width))
        used = 0
        for index, row in enumerate(rows[: self.max_lines]):
            if index == self.max_lines - 1 and len(rows) > self.max_lines:
                row = Text("…", muted)
            size = _text_bytes(row)
            if used + size > self.max_bytes:
                break
            if index:
                result.append("\n")
            result.append_text(row)
            used += size
        return result


def _status(value: object) -> tuple[str, str, Style]:
    label = value if isinstance(value, str) and value else "unknown"
    return label, DOT, _token(_STATUS_TOKENS.get(label, "muted"))


# --- grammar helpers ---------------------------------------------------------


def _mcp_parts(name: str) -> tuple[str, str] | None:
    if not name.startswith("mcp__"):
        return None
    server, _, tool = name[5:].partition("__")
    return (server, tool) if server and tool else None


def tool_verb(name: str) -> str:
    """Human verb for a tool (§11.3 verb table); MCP → ``Called server.tool``."""
    if name in VERBS:
        return VERBS[name]
    mcp = _mcp_parts(name)
    if mcp is not None:
        return f"Called {mcp[0]}.{mcp[1]}"
    return name


def _current_dir(cwd: str | None) -> str:
    if cwd is not None:
        return cwd
    try:
        return os.getcwd()
    except OSError:
        return ""


def relative_path(path: str, cwd: str | None = None) -> str:
    """Display ``path`` relative to ``cwd`` (string-only; no filesystem access)."""
    base = _current_dir(cwd).rstrip("/\\")
    if not base or not os.path.isabs(path):
        return path
    normalized = os.path.normpath(path)
    if normalized == base:
        return "."
    for separator in ("/", "\\"):
        if normalized.startswith(base + separator):
            return normalized[len(base) + 1 :]
    home = os.path.expanduser("~").rstrip("/\\")
    if home and home != "~" and normalized.startswith(home + os.sep):
        return "~" + normalized[len(home) :]
    return path


def _single_line(value: str) -> str:
    first, _, rest = value.strip().partition("\n")
    return first.rstrip() + (" …" if rest.strip() else "")


def _string(inputs: Mapping | None, *keys: str) -> str:
    if not isinstance(inputs, Mapping):
        return ""
    for key in keys:
        value = inputs.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def tool_target(name: str, inputs: Mapping | None, *, cwd: str | None = None) -> str:
    """Relevant argument only: paths relative to cwd, one-line commands."""
    if not isinstance(inputs, Mapping) or not inputs:
        return ""
    if name == "grep_search":
        pattern = _string(inputs, "pattern")
        where = _string(inputs, "path")
        target = json.dumps(pattern, ensure_ascii=False) if pattern else ""
        if where and relative_path(where, cwd) not in {".", "./"}:
            target += f" in {relative_path(where, cwd)}"
        return target.strip()
    if name == "web_search":
        query = _string(inputs, "query")
        return json.dumps(query, ensure_ascii=False) if query else ""
    if name == "glob_search":
        pattern = _string(inputs, "pattern")
        where = _string(inputs, "path")
        if where and relative_path(where, cwd) not in {".", "./"}:
            return f"{pattern} in {relative_path(where, cwd)}".strip()
        return pattern
    if name in SHELL_TOOLS:
        if name == "write_stdin":
            return f"session {inputs.get('session_id', '')}".rstrip()
        command = _single_line(_string(inputs, "command", "cmd", "args"))
        if name == "git_command" and command and not command.startswith("git"):
            command = f"git {command}"
        return command
    if name in {"task_delegate", "agent_tool"}:
        tasks = inputs.get("tasks")
        if isinstance(tasks, list) and len(tasks) > 1:
            return plural(len(tasks), "task")
        if isinstance(tasks, list) and tasks and isinstance(tasks[0], Mapping):
            return _single_line(_string(tasks[0], "description", "prompt"))
        return _single_line(_string(inputs, "description", "prompt", "subagent_type"))
    if name in TODO_TOOLS or _mcp_parts(name) is not None:
        return ""
    path = _string(inputs, "path", "file_path", "filename", "directory", "notebook_path")
    if path:
        return relative_path(path, cwd)
    return _single_line(_string(inputs, "url", "query", "agent_id", "task_id"))


def _content_lines(output: str) -> list[str]:
    stripped = output.strip("\n")
    return stripped.split("\n") if stripped.strip() else []


def summarize_tool(name: str, inputs: Mapping | None, output: str | None) -> str:
    """A count-type summary (``12 lines``, ``3 matches in 2 files`` ...)."""
    if not output or not output.strip():
        return "(no output)" if name in SHELL_TOOLS else ""
    text = output[: DETAIL_MAX_BYTES * 4]
    first = text.strip().split("\n", 1)[0]
    if name == "read_file":
        unchanged = _UNCHANGED.match(first)
        if unchanged:
            return plural(int(unchanged.group(1)), "line") + " (unchanged)"
        rows = _content_lines(text)
        numbered = sum(1 for row in rows if _READ_ROW.match(row))
        return plural(numbered or len(rows), "line")
    if name == "glob_search":
        if first.startswith("No matches found") or first.startswith("No files found"):
            return "No files"
        rows = _content_lines(text)
        directories = sum(1 for row in rows if row.startswith("[DIR]"))
        files = len(rows) - directories
        parts = [plural(files, "file")] if files or not directories else []
        if directories:
            parts.append(plural(directories, "directory", "directories"))
        return ", ".join(parts)
    if name == "grep_search":
        if first.startswith("No matches found") or first.startswith("No files found"):
            return "No matches"
        rows = _content_lines(text)
        mode = _string(inputs, "output_mode") or "files_with_matches"
        if mode == "count":
            total = next(
                (row.rsplit(":", 1)[1].strip() for row in rows if row.startswith("Total matches:")),
                "",
            )
            files = sum(1 for row in rows if row and not row.startswith("Total matches:"))
            if total.isdigit():
                return f"{plural(int(total), 'match')} in {plural(files, 'file')}"
        if mode == "content":
            matches = [match.group(1) for row in rows if (match := _GREP_LINE.match(row))]
            if matches:
                return f"{plural(len(matches), 'match')} in {plural(len(set(matches)), 'file')}"
            return plural(len(rows), "match")
        return plural(len(rows), "file")
    if name == "list_directory":
        if first.startswith("Directory is empty"):
            return "Empty directory"
        return plural(len(_content_lines(text)), "item")
    if name in {"write_file", "append_file"}:
        size = _BYTES.search(first)
        if size:
            return plural(int(size.group(1)), "byte")
        return ""
    if name in {"web_fetch"}:
        return plural(len(_content_lines(text)), "line")
    if name in {"task_delegate", "agent_tool"} | TODO_TOOLS:
        return ""
    if first.lstrip().startswith(("{", "[", "--- ", "---DIFF---")):
        # Structured results belong in details, not a default JSON dump.
        return ""
    return first.strip()


def format_elapsed(seconds: float | None, *, running: bool = False) -> str:
    """Completed: ``""`` under 1s, ``1.2s``, ``1m 05s``. Running: whole seconds."""
    if seconds is None or not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        return ""
    if not math.isfinite(seconds) or seconds < 1:
        return ""
    if running and seconds < 60:
        return f"{int(seconds)}s"
    return format_duration(seconds)


def _header(
    verb: str,
    target: str,
    status: str,
    width: int,
    *,
    suffix: str = "",
) -> Text:
    """``● Verb target <suffix>``; the target shrinks first, then everything."""
    _, symbol, dot = _status(status)
    verb_text, _ = _inline(verb, max(1, width))
    tail = f" {suffix}" if suffix else ""
    fixed = cell_len(f"{symbol} {verb_text}") + cell_len(tail)
    header = Text(no_wrap=True, overflow="ellipsis")
    header.append(symbol, dot)
    header.append(" ")
    header.append(verb_text, "bold")
    if target:
        room = width - fixed - 1
        short, _ = _inline(target, room) if room > 0 else ("", True)
        if short:
            header.append(" " + short)
    if tail:
        header.append(tail, _token("muted"))
    if cell_len(header.plain) > width:
        header.truncate(max(1, width), overflow="ellipsis")
    return header


def _split_exit(output: str) -> tuple[list[str], int | None]:
    rows = output.rstrip("\n").split("\n") if output.strip() else []
    code = None
    if rows:
        found = _EXIT_CODE.match(rows[-1].strip())
        if found:
            code = int(found.group(1))
            rows = rows[:-1]
    while rows and not rows[-1].strip():
        rows.pop()
    return rows, code


def _diff_files(name: str, output: str | None):
    if name not in FILE_EDIT_TOOLS or not output:
        return ()
    from .diff import parse_unified_diff

    marker = "---DIFF---\n"
    head = output[: 64 * 1024]
    if marker in head:
        body = output.split(marker, 1)[1]
    elif output.startswith("--- ") and "\n+++ " in head:
        body = output
    else:
        return ()
    # Display only a caller-provided unified diff, never generate one from inputs.
    files, _ = parse_unified_diff(body)
    return tuple(file for file in files if file.hunks)


def _body_rows(
    view: _View,
    rows: Sequence[str],
    style: str | Style,
    *,
    tail: bool = False,
    limit: int = PREVIEW_OUTPUT_LINES,
    extra: Sequence[str] = (),
) -> None:
    """Head (or tail) ``limit`` rows under ``└``, with a fold hint for the rest."""
    shown = list(rows[-limit:] if tail else rows[:limit])
    omitted = len(rows) - len(shown)
    lines: list[tuple[str, str | Style]] = []
    if omitted and tail:
        lines.append((fold_hint(omitted), _token("muted")))
    lines.extend((row.replace("\t", "    "), style) for row in shown)
    lines.extend((row, style) for row in extra)
    if omitted and not tail:
        lines.append((fold_hint(omitted), _token("muted")))
    for index, (line, line_style) in enumerate(lines):
        prefix = "  " + BRANCH if index == 0 else "    "
        if not view.add(line, line_style, prefix=prefix, max_lines=2, max_bytes=4096):
            view.clipped = True
            if not view.lines_left:
                break


def _failure_rows(name: str, output: str | None, summary: str | None, view: _View) -> None:
    error = _token("error")
    source = summary if summary else output
    if not source or not source.strip():
        view.add("Failed", error, prefix="  " + BRANCH)
        return
    if name in SHELL_TOOLS:
        rows, code = _split_exit(source)
        extra = [f"exit {code}"] if code is not None else []
        _body_rows(view, rows, error, tail=True, extra=extra)
        return
    rows = [row for row in source.strip("\n").split("\n")]
    _body_rows(view, rows, error)


def _duration_suffix(status: str, duration: float | None) -> str:
    return format_elapsed(duration, running=status == "running")


def render_tool(
    name: str,
    *,
    inputs: dict | None = None,
    output: str | None = None,
    status: str = "running",
    call_id: str | None = None,
    duration: float | None = None,
    width: int = 80,
    detail: bool = False,
    retention: str = "unknown",
    summary: str | None = None,
    cwd: str | None = None,
) -> Text:
    """Render supplied tool truth, without executing tools or retaining state.

    ``duration`` is the finished duration, or the elapsed time while running.
    """
    width = max(1, width)
    if detail:
        return _detail(
            name, inputs, output, status, call_id, duration, width, retention, summary, cwd
        )
    if name in TODO_TOOLS and status not in {"failed"}:
        from .todo import render_todo

        return render_todo(name, inputs=inputs, output=output, status=status, width=width)
    view = _View(
        width,
        max_lines=PREVIEW_MAX_LINES,
        max_bytes=PREVIEW_MAX_BYTES,
        footer_reserve=_CLIPPED_HINT,
    )
    files = _diff_files(name, output) if status == "completed" else ()
    elapsed = _duration_suffix(status, duration)
    target = tool_target(name, inputs, cwd=cwd)
    suffix_parts = []
    if files:
        from .diff import diff_stats, stat_label

        added, removed = diff_stats(files)
        if len(files) > 1:
            target = plural(len(files), "file")
        elif not target:
            target = relative_path(files[0].path, cwd)
        suffix_parts.append(stat_label(added, removed))
    if elapsed:
        suffix_parts.append(("· " if suffix_parts else "· ") + elapsed)
    view.add_row(
        _header(
            "Awaiting approval"
            if status == "awaiting_approval"
            else "Rejected"
            if status == "rejected"
            else tool_verb(name),
            target,
            status,
            width,
            suffix=" ".join(suffix_parts).strip(),
        )
    )
    muted = _token("muted")
    if status == "failed":
        _failure_rows(name, output, summary, view)
    elif status in _STATUS_NOTES:
        view.add(_STATUS_NOTES[status], _status(status)[2], prefix="  " + BRANCH)
    elif status == "completed" and files:
        from .diff import diff_rows

        rows, omitted = diff_rows(files, width=width, indent=4)
        for row in rows:
            if not view.add_row(row):
                break
        if omitted:
            view.add(fold_hint(omitted), muted, prefix="    ")
    elif status == "completed" and name in SHELL_TOOLS and summary is None:
        rows, code = _split_exit(output or "")
        if rows:
            _body_rows(view, rows, muted)
        else:
            view.add("(no output)", muted, prefix="  " + BRANCH)
    elif status in {"completed", "unknown"}:
        short = summary if summary is not None else summarize_tool(name, inputs, output)
        if short:
            text, _ = _inline(short, 1 << 20, budget=512)
            view.add(text, muted, prefix="  " + BRANCH, max_lines=2)
    return view.finish(_CLIPPED_HINT if view.clipped else "")


def render_explored(
    members: Sequence[Mapping],
    *,
    width: int = 80,
    detail: bool = False,
    cwd: str | None = None,
) -> Text:
    """``● Explored`` block for consecutive read-only tools of one turn."""
    width = max(1, width)
    if detail:
        return _explored_detail(members, width, cwd)
    running = any(member.get("status") == "running" for member in members)
    view = _View(
        width,
        max_lines=PREVIEW_MAX_LINES,
        max_bytes=PREVIEW_MAX_BYTES,
        footer_reserve=_CLIPPED_HINT,
    )
    view.add_row(_header("Explored", "", "running" if running else "completed", width))
    muted, error = _token("muted"), _token("error")
    for index, member in enumerate(members):
        name = str(member.get("name") or "tool")
        status = member.get("status") if isinstance(member.get("status"), str) else "unknown"
        output = member.get("output") if isinstance(member.get("output"), str) else None
        inputs = member.get("inputs") if isinstance(member.get("inputs"), Mapping) else None
        row = f"{tool_verb(name)} {tool_target(name, inputs, cwd=cwd)}".strip()
        style: str | Style = ""
        if status == "failed":
            reason = (output or "Failed").strip().split("\n", 1)[0]
            row += f" ({reason})"
            style = error
        elif status == "completed":
            short = summarize_tool(name, inputs, output)
            if short:
                row += f" ({short})"
        elif status in _STATUS_NOTES:
            row += f" ({_STATUS_NOTES[status].lower()})"
            style = _token("warning")
        else:
            style = muted
        text, _ = _inline(row, 1 << 20, budget=1024)
        prefix = "  " + BRANCH if index == 0 else "    "
        if not view.add(text, style, prefix=prefix, max_lines=1):
            if not view.lines_left:
                break
    return view.finish(_CLIPPED_HINT if view.clipped else "")


def _explored_detail(members: Sequence[Mapping], width: int, cwd: str | None) -> Text:
    count = max(1, len(members))
    result = Text(no_wrap=True, overflow="crop")
    result.append("Explored", "bold")
    share_lines = max(8, (DETAIL_MAX_LINES - count - 1) // count)
    share_bytes = max(512, (DETAIL_MAX_BYTES - 64 * count) // count)
    used_lines, used_bytes = 1, 16
    for member in members:
        if (
            used_lines + share_lines > DETAIL_MAX_LINES
            or used_bytes + share_bytes > DETAIL_MAX_BYTES
        ):
            result.append("\n")
            result.append(_DETAIL_CLIPPED, _token("muted"))
            break
        block = _detail(
            str(member.get("name") or "tool"),
            member.get("inputs") if isinstance(member.get("inputs"), dict) else None,
            member.get("output") if isinstance(member.get("output"), str) else None,
            member.get("status") if isinstance(member.get("status"), str) else "unknown",
            member.get("call_id") if isinstance(member.get("call_id"), str) else None,
            member.get("duration"),
            width,
            str(member.get("retention") or "unknown"),
            None,
            cwd,
            max_lines=share_lines,
            max_bytes=share_bytes,
        )
        result.append("\n\n")
        result.append_text(block)
        used_lines += len(block.plain.split("\n")) + 1
        used_bytes += len(block.plain.encode("utf-8")) + _SPAN_BYTES * len(block.spans) + 2
    return result


def _input_json(inputs: dict | None, budget: int = DETAIL_MAX_BYTES) -> tuple[str, bool]:
    if inputs is None:
        return "(not supplied)", False
    chunks: list[str] = []
    remaining = budget
    try:
        for chunk in json.JSONEncoder(ensure_ascii=False, indent=2).iterencode(inputs):
            safe, clipped = _safe(chunk, remaining)
            chunks.append(safe)
            remaining -= len(safe.encode("utf-8"))
            if clipped:
                return "".join(chunks), True
    except (TypeError, ValueError, RecursionError):
        chunks.append("\n[input display stopped: non-JSON or circular value]")
        return "".join(chunks), True
    return "".join(chunks), False


def _retention(retention: str) -> tuple[str, bool]:
    label, clipped = _inline(retention or "unknown", 80, budget=256)
    if retention == "complete":
        return "Upstream retention: complete (caller-reported).", False
    if retention == "truncated":
        return "Upstream retention: truncated (caller-reported).", False
    return f"Upstream retention: {label}; completeness unverified.", clipped


def _detail_duration(value: float | None) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "invalid"
    if not math.isfinite(value) or value < 0:
        return "invalid"
    return format_duration(value) or "under 1s"


def _detail(
    name: str,
    inputs: dict | None,
    output: str | None,
    status: str,
    call_id: str | None,
    duration: float | None,
    width: int,
    retention: str,
    summary: str | None,
    cwd: str | None = None,
    *,
    max_lines: int = DETAIL_MAX_LINES,
    max_bytes: int = DETAIL_MAX_BYTES,
) -> Text:
    debug = ui_debug_enabled()
    upstream, retention_clipped = _retention(retention)
    budget_note = f"Display budget: {max_bytes // 1024} KiB / {max_lines} physical lines."
    if debug:
        reserve = f"Local display: truncated; caller data unchanged.\n{budget_note}\n{upstream}"
    else:
        reserve = _DETAIL_CLIPPED
    view = _View(width, max_lines=max_lines, max_bytes=max_bytes, footer_reserve=reserve)
    if debug:
        view.clipped |= retention_clipped
    label, _, style = _status(status)
    view.add_row(_header(tool_verb(name), tool_target(name, inputs, cwd=cwd), status, width))
    view.add(f"Status: {label}", style, max_bytes=1024, max_lines=8)
    view.add(f"Tool: {name}", "bold", max_bytes=2048, max_lines=16)
    if debug:
        view.add(
            f"Call ID: {call_id if call_id is not None else '(not supplied)'}",
            max_bytes=2048,
            max_lines=16,
        )
    if duration is not None:
        view.add(f"Duration: {_detail_duration(duration)}")
    if summary is None and status == "completed":
        summary = summarize_tool(name, inputs, output) or None
    if summary is not None:
        view.add(f"Summary: {summary}", max_bytes=2048, max_lines=16)
    input_text, input_clipped = _input_json(inputs, max_bytes)
    output_text, output_clipped = _safe(
        output if output is not None else "(not supplied)", max_bytes
    )
    view.clipped |= input_clipped or output_clipped
    # Reserve output space even when the argument dictionary is enormous.
    output_cost = sum(len(line.encode("utf-8")) + 1 for line in _lines(output_text, view.width))
    output_lines = sum(1 for _ in _lines(output_text, view.width))
    view.add("Inputs:", "bold")
    view.add(
        input_text,
        max_bytes=max(0, view.bytes_left - min(output_cost, view.bytes_left // 2) - 32),
        max_lines=max(0, view.lines_left - min(output_lines, view.lines_left // 2) - 1),
    )
    view.add("Output:", "bold")
    view.add(output_text)
    if not debug:
        return view.finish(_DETAIL_CLIPPED if view.clipped else "")
    local = (
        "Local display: truncated; caller data unchanged."
        if view.clipped
        else "Local display: not truncated; caller data unchanged."
    )
    return view.finish(f"{local}\n{budget_note}\n{upstream}")


def render_result(
    text: str, *, width: int = 80, detail: bool = False, local_truncated: bool = False
) -> Text:
    """Render literal shell/slash output without framing or retention claims."""
    debug = ui_debug_enabled()
    if detail and debug:
        note = (
            "Local display: truncated; caller data unchanged.\n"
            "Display budget: 64 KiB / 2048 physical lines."
        )
        if local_truncated:
            note = (
                "Local retention: truncated; full result is not retained in this view.\n"
                "Caller data unchanged.\nDisplay budget: 64 KiB / 2048 physical lines."
            )
    elif detail:
        note = (
            "… only the beginning of this output was kept" if local_truncated else _DETAIL_CLIPPED
        )
    else:
        note = _CLIPPED_HINT
    view = _View(
        width,
        max_lines=DETAIL_MAX_LINES if detail else PREVIEW_MAX_LINES,
        max_bytes=DETAIL_MAX_BYTES if detail else PREVIEW_MAX_BYTES,
        footer_reserve=note,
    )
    view.add(text)
    return view.finish(note if view.clipped or local_truncated else "")
