"""Conservative, lossless Markdown blocks and inert Rich rendering.

This is a presentation helper, not a complete incremental CommonMark parser.
Top-level paragraphs/tables end at blank lines; headings, thematic breaks and
closed fences have explicit boundaries. Lists, quotes and indented constructs
stay together across blanks until a block-parser check proves an outside
boundary. Ambiguous tails wait for ``final``.

The renderer deliberately does not resolve reference links or images. Reference
syntax (including shortcut/collapsed references) is literal, as are definition
paragraphs. Inline links still work, with terminal hyperlinks disabled. This
policy, also applied to live tails, prevents later definitions from restyling
already committed history. Raw HTML is literal, not a cross-block construct.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass
from threading import local

from markdown_it import MarkdownIt
from markdown_it.rules_inline import StateInline
from markdown_it.token import Token
from pygments.token import Token as PygmentsToken
from rich import box
from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import (
    CodeBlock,
    Heading,
    HorizontalRule,
    ListItem,
    Markdown,
    TableElement,
)
from rich.rule import Rule
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.table import Table

from .theme import Theme, current_theme, markdown_rich_theme

__all__ = ["MarkdownBlock", "MarkdownUpdate", "MarkdownStream", "render_markdown"]

_FENCE_OPEN = re.compile(r" {0,3}(`{3,}|~{3,})(.*)\Z")
_FENCE_CLOSE = re.compile(r" {0,3}(`{3,}|~{3,})[ \t]*\Z")
_ATX_HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]|\Z)")
_SETEXT_HEADING = re.compile(r" {0,3}(?:=+|-+)[ \t]*\Z")
_THEMATIC_BREAK = re.compile(r" {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})\Z")
_LIST_MARKER = re.compile(r" {0,3}(?:[-+*]|[0-9]{1,9}[.)])(?:[ \t]|\Z)")
_CONTROL_REPLACEMENTS = {
    code: "\ufffd" for code in (*range(32), *range(127, 160)) if code not in (9, 10)
}


@dataclass(frozen=True, slots=True)
class MarkdownBlock:
    """An exact source slice; an evolving tail retains its index on commit."""

    index: int
    source: str


@dataclass(frozen=True, slots=True)
class MarkdownUpdate:
    """New stable blocks only, plus the complete current uncommitted tail."""

    committed: tuple[MarkdownBlock, ...]
    tail: MarkdownBlock | None


def _container_line(line: str) -> bool:
    # Any indentation is conservative: it might continue a list or code block.
    return line.startswith((" ", "\t", ">")) or _LIST_MARKER.match(line) is not None


class MarkdownStream:
    """Split cumulative source snapshots without rewriting stable history.

    Before the first commit, a non-prefix replacement is allowed and retires
    the old tail's index. After any commit, snapshots must extend the *entire*
    preceding source, not merely its committed prefix. Violations raise
    ``ValueError`` without changing the stream. Finalization seals even an empty
    stream; identical snapshots/final calls remain idempotent.

    Only new characters are searched for LF/CRLF and each completed line is
    visited once by the scanner. Ambiguous container and setext/table boundaries
    are checked by a block-only parser over the uncommitted tail; committed
    Markdown is never reparsed. Validating a cumulative snapshot still requires a prefix
    comparison, and returning a full live tail requires a string slice; this API
    cannot promise constant time per snapshot or linear total copying/parsing
    for an arbitrarily large, ambiguous tail.

    Blank lines belong to exactly one block: a paragraph/table/container keeps
    the blank lines that end it; blank lines after a heading, rule or closed
    fence lead the next block. The renderer turns either into one blank line.
    """

    def __init__(self) -> None:
        self._source = ""
        self._committed_end = 0
        self._next_index = 0
        self._tail_index: int | None = None
        self._final = False
        self._boundary_parser: MarkdownIt | None = None
        self._reset_scanner()

    @property
    def source(self) -> str:
        return self._source

    @property
    def committed_source(self) -> str:
        return self._source[: self._committed_end]

    def _reset_scanner(self) -> None:
        self._line_start = 0
        self._search_start = 0
        # Whether committed output ends with a blank source line (true at the
        # start: leading blank lines of a message are not a block separator).
        self._committed_ends_blank = True
        self._reset_block()

    def _reset_block(self) -> None:
        self._mode: str | None = None
        self._fence = ""
        self._after_blank = False

    def _index(self) -> int:
        if self._tail_index is None:
            self._tail_index = self._next_index
            self._next_index += 1
        return self._tail_index

    def _commit_to(self, end: int, committed: list[MarkdownBlock]) -> None:
        if end > self._committed_end:
            source = self._source[self._committed_end : end]
            committed.append(MarkdownBlock(self._index(), source))
            self._committed_end = end
            self._tail_index = None
            lines = source.split("\n")
            if len(lines) > 1 and not lines[-1]:
                lines.pop()
            self._committed_ends_blank = not lines[-1].strip(" \t\r")
        self._reset_block()

    def _pending_is_blank(self, start: int) -> bool:
        return self._mode is None and not self._source[self._committed_end : start].strip(" \t\r\n")

    def _commit_before(self, start: int, committed: list[MarkdownBlock]) -> None:
        """Seal pending content before a new block, keeping held blank lines.

        Blank lines that follow a block which did not itself end with a blank
        line (a heading, fence or rule) are held as the *leading* blank of the
        next block, so the separator is rendered once instead of being split
        into an invisible whitespace-only block.
        """
        if not self._pending_is_blank(start):
            self._commit_to(start, committed)

    def _live_block_tokens(self, end: int) -> list[Token]:
        """Use the renderer's block grammar without revisiting committed source."""
        if self._boundary_parser is None:
            self._boundary_parser = (
                MarkdownIt("commonmark", {"html": False})
                .enable("table")
                .disable(["reference", "inline"])
            )
        source = (
            self._source[self._committed_end : end]
            .replace("\r\n", "\n")
            .translate(_CONTROL_REPLACEMENTS)
        )
        return self._boundary_parser.parse(source)

    def _top_level_boundary(self, start: int, end: int) -> bool:
        """Resolve indentation/lazy continuations only within the live block.

        A fence/heading may interrupt a container without a blank line, but the
        same spelling may belong to a nested item. Let the renderer's block
        grammar decide rather than guessing from the marker or indentation.
        """
        boundary_line = self._source.count("\n", self._committed_end, start)
        depth = 0
        for token in self._live_block_tokens(end):
            if depth == 0 and token.map is not None and token.map[0] == boundary_line:
                return True
            depth += token.nesting
        return False

    def _inside_table(self, start: int, end: int) -> bool:
        """A delimiter or body row may look like a setext underline.

        Checking the token's line span handles both a one-column ``---``
        delimiter and an ``===`` row inside an already established table.
        A pipe alone is insufficient evidence: it can belong to a real heading.
        """
        line = self._source.count("\n", self._committed_end, start)
        return any(
            token.type == "table_open"
            and token.map is not None
            and token.map[0] <= line < token.map[1]
            for token in self._live_block_tokens(end)
        )

    def _consume_line(
        self, line: str, start: int, end: int, committed: list[MarkdownBlock]
    ) -> None:
        """Classify one complete line, excluding its LF or CRLF terminator."""
        if self._mode == "fence":
            closing = _FENCE_CLOSE.fullmatch(line)
            if closing and closing[1][0] == self._fence[0] and len(closing[1]) >= len(self._fence):
                self._commit_to(end, committed)
            return

        blank = not line.strip(" \t")
        opening = _FENCE_OPEN.fullmatch(line)
        if opening and opening[1][0] == "`" and "`" in opening[2]:
            opening = None
        heading = _ATX_HEADING.match(line)
        thematic_break = _THEMATIC_BREAK.fullmatch(line)
        if self._mode == "container":
            if blank:
                self._after_blank = True
                return
            candidate = (
                (self._after_blank and not _container_line(line))
                or opening
                or heading
                or thematic_break
            )
            if candidate and self._top_level_boundary(start, end):
                self._commit_to(start, committed)
            else:
                self._after_blank = False
                return

        if blank:
            if self._pending_is_blank(start) and not self._committed_ends_blank:
                return  # Hold as the leading separator of the next block.
            self._commit_to(end, committed)
            return

        if opening:
            # A top-level fence interrupts an ordinary paragraph/table.
            self._commit_before(start, committed)
            self._mode = "fence"
            self._fence = opening[1]
            return

        if heading:
            self._commit_before(start, committed)
            self._commit_to(end, committed)
        elif self._mode == "paragraph" and _SETEXT_HEADING.fullmatch(line):
            # Paragraph mode also owns potential/active tables. Resolve table
            # precedence before sealing an apparent setext heading.
            if not self._inside_table(start, end):
                self._commit_to(end, committed)
        elif thematic_break:
            self._commit_before(start, committed)
            self._commit_to(end, committed)
        elif _container_line(line):
            self._mode = "container"
        else:
            # Includes potential table headers/delimiters/rows: never split
            # ordinary prose or a table solely because a line is complete.
            self._mode = "paragraph"

    def update(self, source: str, *, final: bool = False) -> MarkdownUpdate:
        if not isinstance(source, str):
            raise TypeError("Markdown source must be a string")
        if not isinstance(final, bool):
            raise TypeError("final must be a boolean")
        if self._final:
            if source != self._source:
                raise ValueError("Markdown stream is final; source changes are not allowed")
            return MarkdownUpdate((), None)

        committed: list[MarkdownBlock] = []
        if source != self._source:
            if not source.startswith(self._source):
                if self._committed_end:
                    raise ValueError("Markdown snapshots must be append-only after a commit")
                self._reset_scanner()
                self._tail_index = None
            self._source = source
            while (newline := source.find("\n", self._search_start)) >= 0:
                end = newline + 1
                line = source[self._line_start : newline]
                if line.endswith("\r"):
                    line = line[:-1]
                self._consume_line(line, self._line_start, end, committed)
                self._line_start = self._search_start = end
            # Do not repeatedly search a growing incomplete line from its start.
            self._search_start = len(source)

        if final:
            self._commit_to(len(source), committed)
            self._final = True

        tail = (
            MarkdownBlock(self._index(), source[self._committed_end :])
            if self._committed_end < len(source)
            else None
        )
        return MarkdownUpdate(tuple(committed), tail)


def _literal_reference(state: StateInline, silent: bool) -> bool:
    """Keep reference labels verbatim, even emphasis or nested brackets."""
    start = state.pos
    image = state.src.startswith("![", start)
    if not image and state.src[start] != "[":
        return False
    label_end = state.md.helpers.parseLinkLabel(state, start + int(image))
    if label_end < 0:
        return False
    end = label_end + 1
    if end < state.posMax and state.src[end] == "(":
        return False  # Let markdown-it handle ordinary inline links/images.
    if end < state.posMax and state.src[end] == "[":
        reference_end = state.md.helpers.parseLinkLabel(state, end)
        if reference_end >= 0:
            end = reference_end + 1
    line_start = state.src.rfind("\n", 0, start) + 1
    if (
        not image
        and end < state.posMax
        and state.src[end] == ":"
        and not state.src[line_start:start].strip(" \t")
    ):
        # Definitions may have multiline destinations/titles. The entire
        # remaining inline paragraph is literal rather than half interpreted.
        end = state.posMax
    if not silent:
        state.push("text", "", 0).content = state.src[start:end]
    state.pos = end
    return True


def _sanitize_tokens(tokens: list[Token]) -> None:
    for token in tokens:
        # Entities can introduce control characters *after* source sanitizing.
        token.content = token.content.translate(_CONTROL_REPLACEMENTS)
        for key, value in token.attrs.items():
            if isinstance(value, str):
                token.attrs[key] = value.translate(_CONTROL_REPLACEMENTS)
        if token.children:
            _sanitize_tokens(token.children)


_TRAILING_BLANK = re.compile(r"\n[ \t]*\n[ \t\n]*\Z")
_TASK_MARKER = re.compile(r"\[([ xX])\] ")
_TASK_GLYPHS = {" ": "☐", "x": "☑", "X": "☑"}


def _hard_breaks(tokens: list[Token]) -> None:
    """Model output uses single newlines deliberately: keep them as line breaks."""
    for token in tokens:
        if token.type == "softbreak":
            token.type = "hardbreak"
        if token.children:
            _hard_breaks(token.children)


def _mark_task_items(tokens: list[Token]) -> None:
    """Turn a leading ``[ ]``/``[x]`` in a bullet item into ballot-box metadata.

    The marker is removed from the item's text and recorded on the
    ``list_item_open`` token; the item renders the glyph in place of the
    bullet. Ordered lists and markers without a following space stay literal.
    """
    lists: list[str] = []
    for index, token in enumerate(tokens):
        if token.type in ("bullet_list_open", "ordered_list_open"):
            lists.append(token.type)
        elif token.type in ("bullet_list_close", "ordered_list_close"):
            if lists:
                lists.pop()
        elif (
            token.type == "list_item_open"
            and lists
            and lists[-1] == "bullet_list_open"
            and index + 2 < len(tokens)
            and tokens[index + 1].type == "paragraph_open"
            and tokens[index + 2].type == "inline"
        ):
            inline = tokens[index + 2]
            children = inline.children or []
            if not children or children[0].type != "text":
                continue
            # Adjacent text children (a literal "[x]" label, then " rest").
            leading = ""
            for child in children:
                if child.type != "text":
                    break
                leading += child.content
                if len(leading) >= 4:
                    break
            match = _TASK_MARKER.match(leading)
            if match is None:
                continue
            token.meta = {**(token.meta or {}), "task": _TASK_GLYPHS[match[1]]}
            remaining = len(match[0])
            inline.content = inline.content[remaining:]
            while remaining and children and children[0].type == "text":
                child = children[0]
                if len(child.content) <= remaining:
                    remaining -= len(child.content)
                    children.pop(0)
                else:
                    child.content = child.content[remaining:]
                    remaining = 0


def _default_text_color(segments: Iterable[Segment], code_theme: str) -> Iterable[Segment]:
    """Plain code text uses the terminal foreground, not the style's base color.

    Pygments styles hard-code a base text color (monokai near-white; Rich
    substitutes black when a style has none). Keyword/string colors stay, but
    unhighlighted text follows the terminal like prose does.
    """
    base = Syntax.get_theme(code_theme).get_style_for_token(PygmentsToken).color
    for segment in segments:
        style = segment.style
        if style is not None and base is not None and style.color == base:
            style = style.without_color + Style.from_color(bgcolor=style.bgcolor)
            segment = Segment(segment.text, style, segment.control)
        yield segment


class _CompactCodeBlock(CodeBlock):
    """Keep source indentation without a decorative column in native copies."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        for renderable in super().__rich_console__(console, options):
            if isinstance(renderable, Syntax):
                # The parent creates a new Syntax for this render. Change only
                # its presentation padding, never the source or shared Rich
                # element registry; language indentation/highlighting survive.
                renderable.padding = 0
                yield from _default_text_color(console.render(renderable, options), self.theme)
            else:
                yield renderable


class _LeftHeading(Heading):
    """Headings are left-aligned; emphasis comes from the theme style."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        text = self.text.copy()
        text.justify = "left"
        yield text


class _Rule(HorizontalRule):
    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield Rule(style=console.get_style("markdown.hr", default="none"), characters="─")


class _ListItem(ListItem):
    """Task items show a ballot box instead of a bullet; numbers get a period."""

    task: str | None = None

    @classmethod
    def create(cls, markdown: Markdown, token: Token) -> _ListItem:
        item = cls()
        item.task = (token.meta or {}).get("task")
        return item

    def render_bullet(self, console: Console, options: ConsoleOptions) -> RenderResult:
        if self.task is None:
            yield from super().render_bullet(console, options)
            return
        render_options = options.update(width=options.max_width - 3)
        lines = console.render_lines(self.elements, render_options, style=self.style)
        marker = Segment(f" {self.task} ", console.get_style("markdown.item", default="none"))
        padding = Segment("   ")
        for index, line in enumerate(lines):
            yield marker if index == 0 else padding
            yield from line
            yield Segment.line()

    def render_number(
        self, console: Console, options: ConsoleOptions, number: int, last_number: int
    ) -> RenderResult:
        digits = len(str(last_number))
        number_width = digits + 3
        render_options = options.update(width=max(1, options.max_width - number_width))
        lines = console.render_lines(self.elements, render_options, style=self.style)
        number_style = console.get_style("markdown.item.number", default="none")
        numeral = Segment(" " + f"{number}.".rjust(digits + 1) + " ", number_style)
        padding = Segment(" " * number_width)
        for index, line in enumerate(lines):
            yield numeral if index == 0 else padding
            yield from line
            yield Segment.line()


class _Table(TableElement):
    """Header rule only, no blank edge rows; long cells wrap inside the cell."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        table = Table(
            box=box.SIMPLE_HEAD,
            show_edge=False,
            pad_edge=False,
            collapse_padding=True,
            border_style="markdown.table.border",
        )
        if self.header is not None and self.header.row is not None:
            for column in self.header.row.cells:
                heading = column.content.copy()
                heading.stylize("markdown.table.header")
                table.add_column(heading, overflow="fold", justify=column.justify)
        if self.body is not None:
            for row in self.body.rows:
                cells = []
                for element in row.cells:
                    content = element.content.copy()
                    content.overflow = "fold"
                    cells.append(content)
                table.add_row(*cells)
        yield table


def _visible_padding(style: Style | None) -> bool:
    return style is not None and bool(
        style.bgcolor is not None or style.reverse or style.underline or style.strike
    )


def _trim_line(line: list[Segment]) -> list[Segment]:
    """Drop trailing layout padding (spaces that paint nothing)."""
    while line:
        segment = line[-1]
        if _visible_padding(segment.style):
            break
        text = segment.text.rstrip(" ")
        if text:
            line[-1] = Segment(text, segment.style)
            break
        line.pop()
    return line


class _InertMarkdown(Markdown):
    elements = {
        **Markdown.elements,
        "fence": _CompactCodeBlock,
        "code_block": _CompactCodeBlock,
        "heading_open": _LeftHeading,
        "hr": _Rule,
        "list_item_open": _ListItem,
        "table_open": _Table,
    }
    # Per-render presentation, set by ``render_markdown`` on each copy.
    koder_theme: Theme | None = None
    leading_blank = False
    trailing_blank = False

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        palette = self.koder_theme or current_theme()
        with console.use_theme(markdown_rich_theme(palette)):
            segments = [
                Segment(
                    segment.text.translate(_CONTROL_REPLACEMENTS),
                    _inert_style(segment.style),
                )
                for segment in super().__rich_console__(console, options)
                if segment.control is None
            ]
        lines = list(Segment.split_lines(segments))
        # Rich emits separator newlines before container elements and after
        # rules; block spacing comes from the source instead (§11.2).
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        if not lines:
            return
        if self.leading_blank:
            yield Segment.line()
        for line in lines:
            yield from _trim_line(line)
            yield Segment.line()
        if self.trailing_blank:
            yield Segment.line()


def _inert_style(style: Style | None) -> Style | None:
    """No links/metadata, and no background: backgrounds are theme tokens only,
    so a code style never paints its own block (e.g. monokai's rectangle)."""
    if style is None:
        return None
    style = style.clear_meta_and_links()
    if style.bgcolor is not None:
        style = style.without_color + Style.from_color(style.color)
    return style


_render_state = local()


def _render_tools() -> tuple[MarkdownIt, _InertMarkdown]:
    """Reuse immutable configuration, never a document/token/environment.

    MarkdownIt's HTML renderer owns bound rule methods, so rebuilding parsers
    creates reference cycles even when we only need tokens for Rich. Keep one
    configured parser and one empty Rich template per thread. Each parse gets
    a fresh implicit environment; each returned renderable gets fresh tokens.
    No process-wide GC policy or cross-thread mutable parser is involved.
    """
    tools = getattr(_render_state, "tools", None)
    if tools is None:
        parser = MarkdownIt("commonmark", {"html": False})
        parser.enable(["table", "strikethrough"]).disable("reference")
        parser.inline.ruler.before("link", "literal_reference", _literal_reference)
        tools = (parser, _InertMarkdown("", hyperlinks=False))
        _render_state.tools = tools
    return tools


def _source_blank_edges(source: str, tokens: list[Token]) -> tuple[bool, bool]:
    """Whether the block starts/ends with blank source lines outside any token."""
    blocks = [token for token in tokens if token.level == 0 and token.map]
    if not blocks:
        return False, False
    leading = blocks[0].map[0] > 0
    trailing = _TRAILING_BLANK.search(source) is not None
    last = blocks[-1]
    if trailing and last.type in ("fence", "code_block"):
        # Blank lines inside an unclosed fence are code, not a separator.
        line_count = source.count("\n") + (0 if source.endswith("\n") else 1)
        trailing = last.map[1] < line_count
    return leading, trailing


def render_markdown(source: str, *, theme: Theme | None = None) -> Markdown:
    """Return an inert Rich renderable for a stable block or the current tail.

    Presentation (§11.1/§11.2): single newlines stay line breaks; headings are
    left-aligned; styles come from theme tokens (``theme`` or the current
    theme), and no element paints a background; task items show ☐/☑; tables
    keep a header rule and wrap inside cells; trailing layout padding is
    dropped. Blank source lines at the edges of a block render as exactly one
    blank line, so separately committed blocks keep paragraph spacing.

    Fenced code uses Rich's Syntax renderer (including the ``diff`` lexer)
    without decorative padding that would contaminate native multi-line copies.
    Literal HTML/references, disabled hyperlinks, visible U+FFFD replacements
    for C0/C1 controls (except LF/TAB), and stripped segment metadata keep the
    normal Rich-to-fragments path inert. CRLF is a layout newline. Source slices
    owned by ``MarkdownStream`` are never normalized, escaped or reconstructed.
    No terminal, network, provider, or persistence work is performed here.
    """
    if not isinstance(source, str):
        raise TypeError("Markdown source must be a string")
    safe_source = source.replace("\r\n", "\n").translate(_CONTROL_REPLACEMENTS)
    parser, template = _render_tools()
    tokens = parser.parse(safe_source)
    _sanitize_tokens(tokens)
    _hard_breaks(tokens)
    _mark_task_items(tokens)
    # Rich owns layout/highlighting; local element subclasses adjust only
    # presentation and the token stream implements the stable reference policy.
    selected = theme or current_theme()
    renderable = copy(template)
    renderable.markup = safe_source
    renderable.parsed = tokens
    renderable.koder_theme = selected
    renderable.code_theme = selected.code_theme
    renderable.leading_blank, renderable.trailing_blank = _source_blank_edges(safe_source, tokens)
    return renderable
