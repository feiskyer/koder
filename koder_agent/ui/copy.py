"""User-visible copy helpers and shared strings for the next renderer (§11.5).

Copy is English, short and action-oriented. Implementation terms (see
:data:`DEBUG_ONLY_TERMS`) only appear when :func:`ui_debug_enabled` is true.
"""

from __future__ import annotations

import math
import os

__all__ = [
    "DEBUG_ONLY_TERMS",
    "INTERRUPTED",
    "LOADING_TOOLS",
    "PRESS_CTRL_C_AGAIN",
    "format_duration",
    "format_elapsed",
    "format_tokens",
    "more_lines",
    "plural",
    "ui_debug_enabled",
    "unsent_queue_notice",
]

# Words that must not appear in the default view (debug sections excepted).
DEBUG_ONLY_TERMS = ("receipt", "retention", "budget", "caller data", "epoch", "owner")

PRESS_CTRL_C_AGAIN = "Press Ctrl+C again to exit"
INTERRUPTED = "Interrupted · tell Koder what to do differently"
# Startup: the runtime is adopted, integrations (MCP, plugins) still loading.
LOADING_TOOLS = "Loading tools…"


def format_elapsed(seconds: float) -> str:
    """Running/turn clock: whole ``7s`` under a minute, then ``1m 05s`` (§11.5)."""
    try:
        value = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "0s"
    if not math.isfinite(value):
        return "0s"
    return f"{int(value)}s" if value < 60 else format_duration(value)


def unsent_queue_notice(count: int) -> str:
    """Exit line for queued messages that were never delivered."""
    return f"{plural(count, 'queued message')} not sent"


_TRUTHY = {"1", "true", "yes", "on"}


def ui_debug_enabled() -> bool:
    """True when ``KODER_UI_DEBUG`` asks for internal diagnostics."""
    return os.environ.get("KODER_UI_DEBUG", "").strip().lower() in _TRUTHY


def format_duration(seconds: float) -> str:
    """``""`` under 1s, then ``1.2s``, ``1m 05s``, ``1h 02m``."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value) or value < 1:
        return ""
    if round(value, 1) < 60:
        return f"{value:.1f}s"
    whole = max(int(value), 60)
    if whole < 3600:
        return f"{whole // 60}m {whole % 60:02d}s"
    return f"{whole // 3600}h {whole % 3600 // 60:02d}m"


def plural(n: int, word: str, plural_word: str | None = None) -> str:
    """``1 line`` / ``12 lines``; words ending in s/x/z/ch/sh take ``es``."""
    if n == 1:
        return f"{n} {word}"
    if plural_word is None:
        suffix = "es" if word.endswith(("s", "x", "z", "ch", "sh")) else "s"
        plural_word = word + suffix
    return f"{n} {plural_word}"


def format_tokens(n: int) -> str:
    """Compact token count: ``999``, ``1.2k``, ``55.1k``, ``1.2M``."""
    count = max(int(n), 0)
    if count < 1000:
        return str(count)
    for divisor, unit in ((1000, "k"), (1_000_000, "M")):
        scaled = f"{count / divisor:.1f}"
        if unit == "k" and float(scaled) >= 1000:
            continue
        return scaled.removesuffix(".0") + unit
    return ""  # pragma: no cover - loop always returns


def more_lines(n: int) -> str:
    """Fold hint shown under truncated output."""
    return f"… +{plural(n, 'line')} (ctrl+o)"
