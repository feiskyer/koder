"""Pure, bounded display summaries of error strings, including HTML proxy pages."""

from __future__ import annotations

import re
from html import unescape
from html.parser import HTMLParser

_DOCUMENT = re.compile(r"<!doctype\s+html(?=[\s/>])|<html(?=[\s/>])", re.IGNORECASE)
# Bound the metadata match, and do not let a failed candidate consume another
# "data:" prefix. Repeated malformed prefixes must not cause quadratic scans.
_DATA_URL = re.compile(
    r"\bdata:(?:image/[^\s,;<>\"':]{1,128}(?:;[^\s,<>\"':]{0,256})?"
    r"|[^\s,<>\"':]{0,256};base64),[^\s<>\"']*",
    re.IGNORECASE,
)
_WORDS = re.compile(r"\s+|\S+")
_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_BLOCKS = frozenset(
    "address article aside blockquote br caption dd div dl dt fieldset figcaption "
    "figure footer form h1 h2 h3 h4 h5 h6 header hr li main nav ol p pre section "
    "table tbody td th thead title tr ul".split()
)
_MAX_HTML_EVENTS = 4096
_HTML_OMITTED = "[HTML markup/payload omitted]"


class _EnoughTextError(Exception):
    """Stop parsing once the display budget or markup-work budget is exhausted."""


class _DocumentText(HTMLParser):
    def __init__(self, limit: int):
        # Decode references ourselves, without introducing terminal controls.
        super().__init__(convert_charrefs=False)
        self.limit = limit
        self.parts: list[str] = []
        self.size = 0
        self.events = 0
        self.hidden: str | None = None
        self.pre_depth = 0

    def _tick(self) -> None:
        self.events += 1
        if self.events > _MAX_HTML_EVENTS:
            raise _EnoughTextError

    def _append(self, value: str) -> None:
        if value in {" ", "\n"}:
            if not self.parts:
                return
            if self.parts[-1] in {" ", "\n"}:
                if value == "\n":
                    self.parts[-1] = "\n"
                return
        remaining = self.limit - self.size
        if len(value) > remaining:
            self.parts.append(value[:remaining])
            self.size = self.limit
            raise _EnoughTextError
        self.parts.append(value)
        self.size += len(value)

    def _text(self, data: str, start: int, end: int, *, keep_lines: bool) -> None:
        for match in _WORDS.finditer(data, start, end):
            if data[match.start()].isspace():
                line_break = keep_lines and data.find("\n", match.start(), match.end()) >= 0
                self._append("\n" if line_break else " ")
            else:
                # Do not copy an enormous visible word or base64-like token.
                stop = min(match.end(), match.start() + self.limit - self.size + 1)
                word = data[match.start() : stop]
                word = _CONTROLS.sub(lambda control: f"\\x{ord(control[0]):02x}", word)
                self._append(word)

    def add_preamble(self, text: str, end: int) -> None:
        # This is exception text, not markup: retain code-like <angle brackets>.
        self._text(text, 0, end, keep_lines=True)
        self._append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._tick()
        if tag in {"script", "style"}:
            self.hidden = tag
        elif not self.hidden:
            if tag in _BLOCKS:
                self._append("\n")
            if tag == "pre":
                self.pre_depth += 1
        # Attributes (including images, CSS, links and inline handlers) are not
        # display text. They are neither emitted nor dereferenced.

    def handle_endtag(self, tag: str) -> None:
        self._tick()
        if self.hidden:
            if tag == self.hidden:
                self.hidden = None
            return
        if tag in _BLOCKS:
            self._append("\n")
        if tag == "pre":
            self.pre_depth = max(0, self.pre_depth - 1)

    def handle_data(self, data: str) -> None:
        self._tick()
        if self.hidden:
            return
        start = 0
        for match in _DATA_URL.finditer(data):
            self._text(data, start, match.start(), keep_lines=bool(self.pre_depth))
            self._append(" ")
            start = match.end()
        self._text(data, start, len(data), keep_lines=bool(self.pre_depth))

    def _reference(self, reference: str) -> None:
        # Never decode Python/JSON/URL escapes. HTML references are decoded only
        # when they produce printable text (NBSP is normalized as whitespace).
        decoded = unescape(reference) if len(reference) <= 64 else reference
        if not decoded or any(not char.isprintable() and char != "\xa0" for char in decoded):
            decoded = reference
        self.handle_data(decoded)

    def handle_entityref(self, name: str) -> None:
        self._reference(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._reference(f"&#{name};")

    def handle_comment(self, data: str) -> None:
        self._tick()

    def handle_decl(self, decl: str) -> None:
        self._tick()

    def unknown_decl(self, data: str) -> None:
        self._tick()

    def handle_pi(self, data: str) -> None:
        self._tick()


def _bounded(text: str, max_chars: int, max_lines: int, marker: str = "") -> str:
    if not marker and len(text) <= max_chars and len(text.splitlines()) <= max_lines:
        return text
    marker = marker or "[truncated]"
    if len(marker) > max_chars:
        marker = "…"
    # The marker and its separator count against both limits.
    remaining = max_chars - len(marker) - 1
    if remaining <= 0:
        return marker
    lines = text[:remaining].splitlines()
    body = "\n".join(lines[: max(1, max_lines - 1)]).rstrip()
    if not body:
        return marker
    separator = "\n" if max_lines > 1 else " "
    return body + separator + marker


def compact_error_details(text: str, *, max_chars: int = 1800, max_lines: int = 12) -> str:
    """Return a bounded display string without I/O or exception introspection.

    Short non-HTML errors are returned unchanged. Only a doctype/html document
    signature enables lossy HTML extraction; arbitrary code-like tags do not.
    HTML summaries retain the exception preamble and readable text, not script,
    style, attributes or data-URI payloads. Omission/truncation markers are
    included in the limits; tiny budgets use an ellipsis, and non-positive
    budgets return an empty string.

    This is not a general redactor, terminal sanitizer, or raw-error archive.
    API classification and provider-specific detail hiding remain with callers.
    """
    if max_chars <= 0 or max_lines <= 0:
        return ""
    document = _DOCUMENT.search(text)
    if document is None:
        return _bounded(text, max_chars, max_lines)

    parser = _DocumentText(max_chars + 1)
    try:
        parser.add_preamble(text, document.start())
        # Feed once: chunking a giant attribute or unclosed raw-text block can
        # repeatedly concatenate and rescan HTMLParser's incomplete buffer.
        parser.feed(text[document.start() :])
        # Deliberately do not close(): it can emit an incomplete tag/attribute
        # as text. Keep any already-extracted detail and omit that broken tail.
    except (_EnoughTextError, AssertionError, ValueError):
        # Malformed declarations can raise in the stdlib parser. Never fall
        # back to the raw page (which is precisely the flood being avoided).
        pass
    return _bounded("".join(parser.parts).strip(), max_chars, max_lines, _HTML_OMITTED)
