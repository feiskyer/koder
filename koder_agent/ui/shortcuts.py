"""``?`` shortcut overlay for the next composer (§11.4).

The rows come from the same table as ``/help`` so the two never drift. Three
columns (Compose / Session / Details) when the terminal is wide enough, then
two, then one stacked column; a short terminal gets one row per binding. Styles only through :mod:`koder_agent.ui.theme`.
"""

from __future__ import annotations

import textwrap

from prompt_toolkit.utils import get_cwidth

from koder_agent.harness.commands.next_view import SHORTCUT_GROUPS

from .theme import ptk_style

__all__ = ["SHORTCUT_GROUPS", "overlay_fragments", "overlay_text"]

_GAP = 3
_KEY_GAP = 2
_MIN_COLUMN = 24
_MIN_ONE_ROW_COLUMN = 18  # key + a few words; cut actions need less room

Fragment = tuple[str, str]


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - get_cwidth(text))


def _column(group: str, rows, width: int, *, wrap: bool = True) -> list[list[Fragment]]:
    """Fragment rows for one group; actions wrap under themselves to ``width``,
    or are cut to one row with an ellipsis when ``wrap`` is off."""
    key_width = max(get_cwidth(keys) for keys, _ in rows) + _KEY_GAP
    action_width = max(8, width - key_width)
    lines: list[list[Fragment]] = [[("title", group)]]
    for keys, action in rows:
        if wrap:
            parts = textwrap.wrap(action, action_width) or [""]
        else:
            parts = [textwrap.shorten(action, action_width, placeholder=" …")]
        lines.append([("key", _pad(keys, key_width)), ("action", parts[0])])
        lines.extend([("space", " " * key_width), ("action", part)] for part in parts[1:])
    return lines


def _columns(width: int, count: int, *, wrap: bool) -> list[list[Fragment]] | None:
    """Groups laid out in ``count`` side-by-side columns (the last column
    stacks the remaining groups), or None when the columns would be too narrow."""
    column_width = (width - _GAP * (count - 1)) // count
    if count > 1 and column_width < (_MIN_COLUMN if wrap else _MIN_ONE_ROW_COLUMN):
        return None
    groups = list(SHORTCUT_GROUPS)
    buckets = [groups[i : i + 1] for i in range(count - 1)] + [groups[count - 1 :]]
    columns: list[list[list[Fragment]]] = []
    for bucket in buckets:
        stacked: list[list[Fragment]] = []
        for index, (group, rows) in enumerate(bucket):
            if index:
                stacked.append([])
            stacked.extend(_column(group, rows, column_width, wrap=wrap))
        columns.append(stacked)
    height = max(len(lines) for lines in columns)
    out: list[list[Fragment]] = []
    for row in range(height):
        line: list[Fragment] = []
        for index, lines in enumerate(columns):
            cell = lines[row] if row < len(lines) else []
            if index < count - 1:
                used = sum(get_cwidth(text) for _kind, text in cell)
                cell = [*cell, ("space", " " * (column_width - used + _GAP))]
            line.extend(cell)
        out.append(line)
    return out


def _layout(width: int, rows: int | None = None) -> list[list[Fragment]]:
    """The roomiest layout that fits: three columns, two, or one stacked
    column with wrapped actions; when ``rows`` is too few for any of those,
    one row per binding (actions cut), and only as a last resort a cut list."""
    groups = len(SHORTCUT_GROUPS)
    wrapped = [(count, True) for count in range(groups, 0, -1)]
    one_row = [(count, False) for count in (2, groups, 1) if count <= groups]
    candidates = [
        layout
        for count, wrap in (*wrapped, *one_row)
        if (layout := _columns(width, count, wrap=wrap)) is not None
    ]
    for layout in candidates:
        if rows is None or len(layout) <= rows:
            return layout
    shortest = min(candidates, key=len)
    keep = max(1, rows - 1)
    return [*shortest[:keep], [("action", "… (enlarge the terminal for more)")]]


def _strip_trailing(line: list[Fragment]) -> list[Fragment]:
    while line and not line[-1][1].strip():
        line = line[:-1]
    if line:
        kind, text = line[-1]
        line = [*line[:-1], (kind, text.rstrip())]
    return line


def overlay_text(width: int, rows: int | None = None) -> str:
    """Plain text of the overlay (for tests and non-styled output)."""
    lines = (_strip_trailing(line) for line in _layout(max(20, width), rows))
    return "\n".join("".join(text for _kind, text in line) for line in lines)


def overlay_fragments(width: int, rows: int | None = None) -> list[Fragment]:
    """prompt_toolkit fragments of the overlay, styled with theme tokens.

    ``rows`` bounds the height so every group stays visible on a short
    terminal (the overlay window does not scroll)."""
    styles = {
        "title": f"{ptk_style('accent')} bold".strip(),
        "key": ptk_style("accent"),
        "action": ptk_style("muted"),
        "space": "",
    }
    fragments: list[Fragment] = []
    lines = [_strip_trailing(line) for line in _layout(max(20, width), rows)]
    for index, line in enumerate(lines):
        fragments.extend((styles[kind], text) for kind, text in line)
        if index < len(lines) - 1:
            fragments.append(("", "\n"))
    return fragments
