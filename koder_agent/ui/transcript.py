"""Details pager for the next renderer (§11.3, WP8).

The pager is a pure view over transcript *blocks* supplied by the host. It
owns only presentation state: the top line, the search query and the current
match. Each block is rendered once per (revision, width, key) and split into
lines; paint slices the visible rows out of the assembled document, so a large
transcript does not rebuild every fragment on each frame.

The frame it returns is self-contained and exactly as tall as it may be: a
fixed title row (``Transcript · N%``), the visible body rows and a key-hint
footer. The host window therefore never scrolls it; it stays inline (no
alternate screen) and never touches native scrollback or the commit frontier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Hashable, Sequence

from rich.cells import cell_len, chop_cells

from .theme import ptk_style

__all__ = [
    "EMPTY",
    "FOOTER_KEYS",
    "TITLE",
    "TranscriptBlock",
    "TranscriptDocument",
    "TranscriptPager",
]

Fragment = tuple[str, str]
Line = tuple[Fragment, ...]

TITLE = "Transcript"
FOOTER_KEYS = "↑↓ scroll · g/G top/bottom · / search · {/} prev/next prompt · q close"
EMPTY = "Nothing to show yet"
SEARCH_KEYS = "n/N next/prev · esc clear"
NO_MATCHES = "no matches"

# Upper bound on highlighted matches; a count past it reads ``N+``.
MAX_MATCHES = 10_000


@dataclass(frozen=True)
class TranscriptBlock:
    """One transcript block; ``render(width)`` returns its fragments."""

    id: Hashable
    revision: Hashable
    render: Callable[[int], Sequence[Fragment]] = field(compare=False)
    prompt: bool = False


def _split_lines(fragments: Sequence[Fragment]) -> list[Line]:
    """Physical lines without newlines; blank edge lines are dropped."""
    lines: list[list[Fragment]] = [[]]
    for fragment in fragments:
        style, text = fragment[0], fragment[1]
        parts = text.split("\n")
        for index, part in enumerate(parts):
            if index:
                lines.append([])
            if part:
                lines[-1].append((style, part))

    def blank(line: list[Fragment]) -> bool:
        return not "".join(text for _style, text in line).strip()

    start, end = 0, len(lines)
    while start < end and blank(lines[start]):
        start += 1
    while end > start and blank(lines[end - 1]):
        end -= 1
    return [tuple(line) for line in lines[start:end]]


@dataclass
class TranscriptDocument:
    """Assembled lines plus the indexes the pager navigates by."""

    lines: list[Line]
    plain: list[str]
    starts: dict[Hashable, int]
    order: list[Hashable]
    prompts: list[int]

    def block_at(self, line: int) -> tuple[Hashable, int] | None:
        """The block containing ``line`` and the offset inside it."""
        found = None
        for block_id in self.order:
            start = self.starts[block_id]
            if start > line:
                break
            found = (block_id, line - start)
        return found


def _empty_document() -> TranscriptDocument:
    return TranscriptDocument([], [], {}, [], [])


class TranscriptPager:
    """Scroll, search and jump state over a block-cached transcript."""

    def __init__(self) -> None:
        self.is_open = False
        self.top = 0
        self.query = ""
        self.typing = False
        self._anchor: Hashable | None = None
        self._resolve_anchor = False
        self._search_origin = 0
        self._matches: list[tuple[int, int, int]] = []
        self._current = -1
        self._doc = _empty_document()
        self._signature: tuple | None = None
        self._lines_cache: dict[tuple, list[Line]] = {}
        self._width = 80
        self._rows = 24
        self._frame_key: tuple | None = None
        self._frame: list[Fragment] = []
        self._revision = 0

    # -- lifecycle ---------------------------------------------------------

    def open(self, anchor: Hashable | None = None) -> None:
        """Open at ``anchor`` (a block id), or at the newest block."""
        self.is_open = True
        self._anchor = anchor
        self._resolve_anchor = True
        self._clear_search()

    def close(self) -> None:
        self.is_open = False
        self._resolve_anchor = False
        self._clear_search()

    # -- document ----------------------------------------------------------

    @property
    def total(self) -> int:
        return len(self._doc.lines)

    @property
    def height(self) -> int:
        """Rows of the frame: title, body and footer."""
        return max(3, min(self._rows, max(1, self.total) + 2))

    @property
    def body_height(self) -> int:
        return self.height - 2

    @property
    def max_top(self) -> int:
        return max(0, self.total - self.body_height)

    def document_text(self) -> str:
        return "\n".join(self._doc.plain)

    def update(
        self,
        blocks: Sequence[TranscriptBlock],
        *,
        width: int,
        rows: int,
        key: Hashable = (),
    ) -> None:
        """Adopt the current blocks and viewport; rebuild only what changed."""
        width = max(1, width)
        previous_body = self.body_height
        self._rows = max(3, rows)
        signature = (tuple((b.id, b.revision) for b in blocks), width, key)
        if signature != self._signature:
            at_bottom = (
                self._signature is not None
                and not self._resolve_anchor
                and self.top >= max(0, self.total - previous_body)
            )
            position = self._doc.block_at(self.top) if self._doc.lines else None
            self._signature = signature
            self._width = width
            self._rebuild(blocks, width, key)
            if at_bottom:
                self.top = self.max_top
            elif position is not None and position[0] in self._doc.starts:
                self.top = self._doc.starts[position[0]] + position[1]
            if self.query:
                self._find_matches(keep_current=True)
        if self._resolve_anchor:
            self._resolve_anchor = False
            newest = self._doc.order[-1] if self._doc.order else None
            target = self._anchor if self._anchor in self._doc.starts else newest
            self.top = self._doc.starts.get(target, 0)
        self.top = min(self.max_top, max(0, self.top))

    def _rebuild(self, blocks: Sequence[TranscriptBlock], width: int, key: Hashable) -> None:
        lines: list[Line] = []
        starts: dict[Hashable, int] = {}
        order: list[Hashable] = []
        prompts: list[int] = []
        cache: dict[tuple, list[Line]] = {}
        for block in blocks:
            cache_key = (block.id, block.revision, width, key)
            block_lines = self._lines_cache.get(cache_key)
            if block_lines is None:
                block_lines = _split_lines(block.render(width))
            cache[cache_key] = block_lines
            if not block_lines or block.id in starts:
                continue
            if lines:
                lines.append(())
            starts[block.id] = len(lines)
            order.append(block.id)
            if block.prompt:
                prompts.append(len(lines))
            lines.extend(block_lines)
        # Keep only blocks still present: the cache is bounded by the view.
        self._lines_cache = cache
        plain = ["".join(text for _style, text in line) for line in lines]
        self._doc = TranscriptDocument(lines, plain, starts, order, prompts)
        self._revision += 1

    # -- navigation --------------------------------------------------------

    def scroll(self, delta: int) -> None:
        self.top = min(self.max_top, max(0, self.top + delta))

    def page(self, direction: int) -> None:
        self.scroll(direction * max(1, self.body_height - 1))

    def home(self) -> None:
        self.top = 0

    def end(self) -> None:
        self.top = self.max_top

    def jump_prompt(self, direction: int) -> None:
        """Move to the previous/next user message (``{`` / ``}``)."""
        if direction > 0:
            targets = [line for line in self._doc.prompts if line > self.top]
            if targets and targets[0] <= self.max_top:
                self.top = targets[0]
            elif targets:
                self.top = self.max_top
        else:
            targets = [line for line in self._doc.prompts if line < self.top]
            self.top = targets[-1] if targets else 0

    # -- search ------------------------------------------------------------

    def search_begin(self) -> None:
        self._clear_search()
        self.typing = True
        self._search_origin = self.top

    def search_type(self, text: str) -> None:
        if not self.typing:
            return
        text = "".join(char for char in text if char.isprintable())
        if not text:
            return
        self.query += text
        self._find_matches()

    def search_backspace(self) -> None:
        if not self.typing:
            return
        if not self.query:
            self.typing = False
            return
        self.query = self.query[:-1]
        self._find_matches()

    def search_accept(self) -> None:
        self.typing = False
        if not self.query:
            self._clear_search()

    def search_escape(self) -> None:
        """Abandon typing (restoring the position) or clear the search."""
        if self.typing:
            self.top = self._search_origin
        self._clear_search()
        self.top = min(self.max_top, max(0, self.top))

    def search_next(self, direction: int) -> None:
        if not self._matches:
            return
        self._current = (self._current + direction) % len(self._matches)
        self._reveal(self._matches[self._current][0])

    def escape(self) -> bool:
        """Esc inside the pager: True when it cleared a search, else False."""
        if self.typing or self.query:
            self.search_escape()
            return True
        return False

    def _clear_search(self) -> None:
        self.query = ""
        self.typing = False
        self._matches = []
        self._current = -1

    def _find_matches(self, *, keep_current: bool = False) -> None:
        previous = self._matches[self._current] if 0 <= self._current < len(self._matches) else None
        query = self.query
        self._matches = []
        self._current = -1
        if not query:
            if not keep_current:
                self.top = self._search_origin
            return
        fold = query == query.lower()
        needle = query.lower() if fold else query
        for index, text in enumerate(self._doc.plain):
            haystack = text.lower() if fold else text
            if len(haystack) != len(text):
                haystack, probe = text, query
            else:
                probe = needle
            start = haystack.find(probe)
            while start >= 0:
                self._matches.append((index, start, start + len(probe)))
                if len(self._matches) >= MAX_MATCHES:
                    break
                start = haystack.find(probe, start + max(1, len(probe)))
            if len(self._matches) >= MAX_MATCHES:
                break
        if not self._matches:
            return
        if keep_current and previous in self._matches:
            self._current = self._matches.index(previous)
            return
        origin = self._search_origin
        self._current = next((i for i, match in enumerate(self._matches) if match[0] >= origin), 0)
        self._reveal(self._matches[self._current][0])

    def _reveal(self, line: int) -> None:
        if not self.top <= line < self.top + self.body_height:
            self.top = min(self.max_top, max(0, line - self.body_height // 3))

    # -- paint -------------------------------------------------------------

    def percent(self) -> int:
        if self.total <= self.body_height:
            return 100
        return min(100, (self.top + self.body_height) * 100 // self.total)

    def frame(self) -> list[Fragment]:
        """Title, visible body rows and footer, joined by newlines."""
        key = (
            self._revision,
            self.top,
            self.height,
            self._width,
            self.query,
            self.typing,
            self._current,
            len(self._matches),
        )
        if key == self._frame_key:
            return self._frame
        width = self._width
        rows: list[list[Fragment]] = [_clip([("bold", f"{TITLE} · {self.percent()}%")], width)]
        body = self.body_height
        if not self._doc.lines:
            rows.append(_clip([(ptk_style("muted"), EMPTY)], width))
            rows.extend([] for _ in range(body - 1))
        else:
            by_line: dict[int, list[tuple[int, int, bool]]] = {}
            for index, (line, start, end) in enumerate(self._matches):
                if self.top <= line < self.top + body:
                    by_line.setdefault(line, []).append((start, end, index == self._current))
            for line in range(self.top, self.top + body):
                if line >= len(self._doc.lines):
                    rows.append([])
                    continue
                fragments = list(self._doc.lines[line])
                if line in by_line:
                    fragments = _highlight(fragments, by_line[line])
                rows.append(fragments)
        rows.append(_clip(self._footer(), width))
        frame: list[Fragment] = []
        for index, row in enumerate(rows):
            if index:
                frame.append(("", "\n"))
            frame.extend(row)
        self._frame_key, self._frame = key, frame
        return frame

    def _count(self) -> str:
        if not self._matches:
            return NO_MATCHES
        total = f"{len(self._matches)}+" if len(self._matches) >= MAX_MATCHES else ""
        return f"{self._current + 1}/{total or len(self._matches)}"

    def _footer(self) -> list[Fragment]:
        muted = ptk_style("muted")
        if self.typing:
            fragments: list[Fragment] = [("bold", "/"), ("", self.query), ("reverse", " ")]
            if self.query:
                fragments.append((muted, f"  {self._count()}"))
            return fragments
        if self.query:
            return [
                ("bold", f"/{self.query}"),
                (muted, f" · {self._count()} · {SEARCH_KEYS}"),
            ]
        return [(muted, FOOTER_KEYS)]


def _clip(fragments: list[Fragment], width: int) -> list[Fragment]:
    """Chop fragments to ``width`` cells, marking a cut with an ellipsis."""
    if sum(cell_len(text) for _style, text in fragments) <= width:
        return fragments
    clipped: list[Fragment] = []
    remaining = max(0, width - 1)
    for style, text in fragments:
        if remaining <= 0:
            break
        piece = chop_cells(text, remaining)[0] if text else ""
        clipped.append((style, piece))
        remaining -= cell_len(piece)
    clipped.append(("", "…"))
    return clipped


def _highlight(fragments: list[Fragment], spans: list[tuple[int, int, bool]]) -> list[Fragment]:
    """Split fragments at match offsets; matches render reversed."""
    current_style = f"{ptk_style('accent')} reverse bold".strip()
    result: list[Fragment] = []
    offset = 0
    for style, text in fragments:
        end = offset + len(text)
        cursor = offset
        for start, stop, current in spans:
            if stop <= cursor or start >= end:
                continue
            lo, hi = max(start, cursor), min(stop, end)
            if lo > cursor:
                result.append((style, text[cursor - offset : lo - offset]))
            mark = current_style if current else "reverse"
            result.append((f"{style} {mark}".strip(), text[lo - offset : hi - offset]))
            cursor = hi
        if cursor < end:
            result.append((style, text[cursor - offset :]))
        offset = end
    return result
