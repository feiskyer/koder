"""Shared marker for tool calls that never reported a result.

The SDK persists a turn's ``function_call`` and ``function_call_output`` items
only after its tools finish, so a process killed mid-tool would otherwise leave
no stored trace of the call. ``EnhancedSQLiteSession`` journals started calls
and, on the next startup/run, closes each unfinished one with this synthetic
output. Keeping the text here (dependency-free) lets the read-only UI history
projection label it without importing storage.
"""

from __future__ import annotations

from typing import Any

INTERRUPTED_TOOL_OUTPUT = (
    "[Interrupted tool call] Koder stopped before this tool call reported a result. "
    "It may have partially run; its outcome is unknown and it was not re-executed."
)


def is_interrupted_tool_output(output: Any) -> bool:
    """Return whether a stored tool output is the synthetic interruption record."""
    return isinstance(output, str) and output.startswith("[Interrupted tool call]")
