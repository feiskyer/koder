"""Reusable, pure diff presentation (§11.3) for tool history and approvals.

``parse_unified_diff`` reads caller-supplied unified diff text; it never reads
files. ``diff_rows`` turns parsed files into width-bounded Rich rows with a
right-aligned line-number gutter, whole-line add/delete backgrounds from theme
tokens, syntax highlighting without the code theme's background, and ``⋮``
between hunks. ``render_diff`` is the one-call entry point for other panels
(for example the approval preview).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from functools import lru_cache

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text

from .. import theme
from .tools import _inline, fold_hint

__all__ = [
    "DIFF_PREVIEW_LINES",
    "DiffHunk",
    "DiffLine",
    "FileDiff",
    "diff_from_texts",
    "diff_rows",
    "diff_stats",
    "parse_unified_diff",
    "render_diff",
]

DIFF_PREVIEW_LINES = 40
# Parsing is bounded independently of the display: a huge caller string is
# never scanned in full just to draw a 40-line preview.
DIFF_SCAN_BYTES = 256 * 1024
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_TAB = "    "


@dataclass(frozen=True)
class DiffLine:
    kind: str  # "add" | "del" | "ctx"
    text: str
    old_no: int | None
    new_no: int | None


@dataclass(frozen=True)
class DiffHunk:
    lines: tuple[DiffLine, ...]


@dataclass(frozen=True)
class FileDiff:
    path: str
    hunks: tuple[DiffHunk, ...]
    added: int
    removed: int
    created: bool = False
    deleted: bool = False


def _strip_side(value: str) -> str:
    value = value.split("\t", 1)[0].strip()
    if value.startswith(("a/", "b/")):
        return value[2:]
    return value


def parse_unified_diff(
    text: str, *, max_bytes: int = DIFF_SCAN_BYTES
) -> tuple[tuple[FileDiff, ...], bool]:
    """Parse ``--- / +++ / @@`` unified diff text into files and hunks.

    Returns ``(files, clipped)``; ``clipped`` is true when only a bounded
    prefix of ``text`` was scanned. Text without a file header is not a diff.
    """
    if not isinstance(text, str) or not text:
        return (), False
    clipped = len(text) > max_bytes
    source = text[:max_bytes] if clipped else text
    rows = source.split("\n")
    files: list[FileDiff] = []
    index = 0
    while index < len(rows):
        row = rows[index]
        if not (row.startswith("--- ") and index + 1 < len(rows)):
            index += 1
            continue
        if not rows[index + 1].startswith("+++ "):
            index += 1
            continue
        old_path, new_path = row[4:].strip(), rows[index + 1][4:].strip()
        created = old_path.split("\t", 1)[0] == "/dev/null"
        deleted = new_path.split("\t", 1)[0] == "/dev/null"
        path = _strip_side(old_path if deleted else new_path)
        index += 2
        hunks: list[DiffHunk] = []
        added = removed = 0
        while index < len(rows):
            header = _HUNK.match(rows[index])
            if header is None:
                if rows[index].startswith("--- "):
                    break
                index += 1
                continue
            old_no, new_no = int(header.group(1)), int(header.group(3))
            old_left = int(header.group(2)) if header.group(2) is not None else 1
            new_left = int(header.group(4)) if header.group(4) is not None else 1
            index += 1
            lines: list[DiffLine] = []
            while index < len(rows) and (old_left > 0 or new_left > 0):
                row = rows[index]
                if row.startswith("\\"):
                    index += 1  # "\ No newline at end of file"
                    continue
                marker, body = row[:1], row[1:]
                if marker == "+":
                    lines.append(DiffLine("add", body, None, new_no))
                    new_no, new_left, added = new_no + 1, new_left - 1, added + 1
                elif marker == "-":
                    lines.append(DiffLine("del", body, old_no, None))
                    old_no, old_left, removed = old_no + 1, old_left - 1, removed + 1
                elif marker == " " or row == "":
                    if row == "" and index == len(rows) - 1:
                        break  # trailing newline of the whole text
                    lines.append(DiffLine("ctx", body, old_no, new_no))
                    old_no, new_no = old_no + 1, new_no + 1
                    old_left, new_left = old_left - 1, new_left - 1
                else:
                    break
                index += 1
            if lines:
                hunks.append(DiffHunk(tuple(lines)))
        files.append(FileDiff(path, tuple(hunks), added, removed, created, deleted))
    return tuple(files), clipped


def diff_from_texts(old: str, new: str, path: str) -> tuple[FileDiff, ...]:
    """Build a preview diff from two strings (e.g. an edit awaiting approval)."""
    text = "\n".join(
        difflib.unified_diff(
            (old or "").splitlines(),
            (new or "").splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
        )
    )
    return parse_unified_diff(text)[0]


def diff_stats(files: tuple[FileDiff, ...] | list[FileDiff]) -> tuple[int, int]:
    """Total ``(added, removed)`` lines."""
    return sum(f.added for f in files), sum(f.removed for f in files)


def stat_label(added: int, removed: int) -> str:
    return f"(+{added} -{removed})"


@lru_cache(maxsize=64)
def _lexer_for(path: str):
    """Resolve (and cache) a Pygments lexer by file name; ``None`` if unknown."""
    try:
        from pygments.lexers import get_lexer_for_filename
        from pygments.util import ClassNotFound
    except ImportError:  # pragma: no cover - Rich depends on Pygments
        return None
    try:
        return get_lexer_for_filename(path, stripnl=False, ensurenl=False)
    except (ClassNotFound, Exception):
        return None


@lru_cache(maxsize=16)
def _syntax_theme(name: str):
    from rich.syntax import Syntax

    try:
        return Syntax.get_theme(name)
    except Exception:
        return None


def _plain_style(style: Style) -> Style:
    """Keep highlight color/attributes, drop any theme background."""
    return Style(
        color=style.color,
        bold=style.bold,
        italic=style.italic,
        underline=style.underline,
    )


def _highlight(code: str, path: str) -> Text:
    lexer = _lexer_for(path.rsplit("/", 1)[-1]) if path else None
    syntax_theme = _syntax_theme(theme.code_theme())
    text = Text(code)
    if lexer is None or syntax_theme is None or not code:
        return text
    try:
        from pygments.token import Token

        base = syntax_theme.get_style_for_token(Token.Text).color
        offset = 0
        for token_type, value in lexer.get_tokens(code):
            size = len(value)
            if not size:
                continue
            style = _plain_style(syntax_theme.get_style_for_token(token_type))
            if style.color == base:
                # Plain text uses the terminal's default foreground.
                style = Style(bold=style.bold, italic=style.italic, underline=style.underline)
            if style:
                text.stylize(style, offset, min(offset + size, len(code)))
            offset += size
            if offset >= len(code):
                break
    except Exception:
        return Text(code)
    return text


def _clean(code: str) -> str:
    safe, _ = _inline(code.replace("\t", _TAB), 1 << 30, budget=4096)
    return safe


def _gutter_width(files: tuple[FileDiff, ...] | list[FileDiff]) -> int:
    largest = 1
    for file in files:
        for hunk in file.hunks:
            for line in hunk.lines:
                number = line.new_no if line.kind != "del" else line.old_no
                largest = max(largest, number or 0)
    return len(str(largest))


def _code_row(line: DiffLine, path: str, width: int, digits: int, indent: int) -> Text:
    number = line.new_no if line.kind != "del" else line.old_no
    sign = {"add": "+", "del": "-"}.get(line.kind, " ")
    background = {"add": "diff_add_bg", "del": "diff_del_bg"}.get(line.kind)
    bg = theme.rich_style(background) if background else Style.null()
    gutter = f"{' ' * indent}{number if number is not None else '':>{digits}} "
    row = Text(no_wrap=True, overflow="ellipsis")
    row.append(gutter, theme.rich_style("diff_gutter"))
    body = Text(f"{sign} ")
    body.append_text(_highlight(_clean(line.text), path))
    body.stylize(bg)
    if line.kind == "add":
        body.stylize(theme.rich_style("success"), 0, 1)
    elif line.kind == "del":
        body.stylize(theme.rich_style("error"), 0, 1)
    row.append_text(body)
    if cell_len(row.plain) > width:
        row.truncate(width, overflow="ellipsis")
    elif bg.bgcolor is not None:
        row.append(" " * (width - cell_len(row.plain)), bg)
    return row


def diff_rows(
    files: tuple[FileDiff, ...] | list[FileDiff],
    *,
    width: int,
    max_lines: int = DIFF_PREVIEW_LINES,
    indent: int = 4,
) -> tuple[list[Text], int]:
    """Width-bounded rows for at most ``max_lines`` lines; returns omitted count.

    Multi-file diffs get a ``└ path (+a -r)`` sub-header per file.
    """
    width = max(1, width)
    muted = theme.rich_style("muted")
    digits = _gutter_width(files)
    rows: list[Text] = []
    omitted = 0
    multi = len(files) > 1

    def admit(row: Text) -> None:
        nonlocal omitted
        if len(rows) >= max_lines:
            omitted += 1
            return
        if cell_len(row.plain) > width:
            row.truncate(width, overflow="ellipsis")
        rows.append(row)

    for index, file in enumerate(files):
        if multi:
            header = Text(no_wrap=True, overflow="ellipsis")
            header.append(" " * max(0, indent - 2) + ("└ " if index == 0 else "  "), muted)
            name, _ = _inline(file.path, max(1, width - indent - 12))
            header.append(name, "bold")
            header.append(f" {stat_label(file.added, file.removed)}", muted)
            admit(header)
        for number, hunk in enumerate(file.hunks):
            if number:
                admit(Text(" " * indent + " " * max(0, digits - 1) + "⋮", muted))
            for line in hunk.lines:
                if len(rows) >= max_lines:
                    omitted += 1
                    continue
                admit(_code_row(line, file.path, width, digits, indent))
    return rows, omitted


def render_diff(
    source: str | tuple[FileDiff, ...] | list[FileDiff],
    *,
    width: int = 80,
    max_lines: int = DIFF_PREVIEW_LINES,
    indent: int = 4,
) -> Text:
    """Render a diff body (no tool header) with a ``… +N lines (ctrl+o)`` hint."""
    files = parse_unified_diff(source)[0] if isinstance(source, str) else tuple(source)
    rows, omitted = diff_rows(files, width=width, max_lines=max_lines, indent=indent)
    result = Text(no_wrap=True, overflow="crop")
    for index, row in enumerate(rows):
        if index:
            result.append("\n")
        result.append_text(row)
    if omitted:
        hint, _ = _inline(" " * indent + fold_hint(omitted), max(1, width))
        result.append("\n")
        result.append(hint, theme.rich_style("muted"))
    return result
