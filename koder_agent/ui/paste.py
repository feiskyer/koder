"""Large-paste folding for the next composer (§11.1, P2-16).

A bracketed paste above :data:`PASTE_FOLD_CHARS` characters or
:data:`PASTE_FOLD_LINES` lines is shown as one atomic placeholder such as
``[Pasted text #1 +60 lines]``. The placeholder only changes what the composer
shows: :meth:`PasteStore.expand` restores the exact pasted source on submit,
so input is never truncated.
"""

from __future__ import annotations

import re

from .copy import plural

__all__ = [
    "PASTE_FOLD_CHARS",
    "PASTE_FOLD_LINES",
    "PasteStore",
    "normalize_paste",
    "should_fold",
]

PASTE_FOLD_CHARS = 800
PASTE_FOLD_LINES = 10

_TOKEN = re.compile(r"\[Pasted text #\d+ \+\d+ lines?\]")


def normalize_paste(data: str) -> str:
    """Line endings as prompt_toolkit's own bracketed-paste handler stores them."""
    return data.replace("\r\n", "\n").replace("\r", "\n")


def _line_count(text: str) -> int:
    return max(1, len(text.splitlines()))


def should_fold(text: str) -> bool:
    """True when a paste is large enough to show as a placeholder."""
    return len(text) > PASTE_FOLD_CHARS or _line_count(text) > PASTE_FOLD_LINES


class PasteStore:
    """Placeholder → exact pasted text, numbered per composer lifetime."""

    def __init__(self) -> None:
        self._contents: dict[str, str] = {}
        self._counter = 0

    def fold(self, text: str) -> str:
        """Register ``text`` and return its placeholder token."""
        self._counter += 1
        token = f"[Pasted text #{self._counter} +{plural(_line_count(text), 'line')}]"
        self._contents[token] = text
        return token

    def _spans(self, text: str):
        for match in _TOKEN.finditer(text):
            if match.group(0) in self._contents:
                yield match.start(), match.end()

    def has_tokens(self, text: str) -> bool:
        return next(self._spans(text), None) is not None

    def expand(self, text: str) -> str:
        """Replace every registered placeholder with its exact source."""
        if not self._contents:
            return text
        return _TOKEN.sub(lambda m: self._contents.get(m.group(0), m.group(0)), text)

    def token_ending_at(self, text: str, cursor: int) -> tuple[int, int] | None:
        """Span Backspace at ``cursor`` should remove as a unit."""
        for start, end in self._spans(text):
            if start < cursor <= end:
                return start, end
        return None

    def token_starting_at(self, text: str, cursor: int) -> tuple[int, int] | None:
        """Span forward-delete at ``cursor`` should remove as a unit."""
        for start, end in self._spans(text):
            if start <= cursor < end:
                return start, end
        return None
