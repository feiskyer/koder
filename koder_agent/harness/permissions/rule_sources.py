"""Multi-source permission rule hierarchy.

Rules come from multiple sources with defined priority.
Higher-priority sources can override lower ones.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from copy import deepcopy
from dataclasses import dataclass

# Sources ordered from highest to lowest priority
SOURCE_PRIORITY = [
    "policy",  # Enterprise managed settings (highest)
    "project",  # .koder/settings.json (committed)
    "local",  # .koder/settings.local.json (gitignored)
    "user",  # ~/.koder/settings.json (global)
    "cli",  # CLI arguments
    "command",  # Slash command frontmatter
    "session",  # In-memory session rules (lowest)
]

# Regex for parsing ToolName(ruleContent) format
_TOOL_RULE_RE = re.compile(r"^(\w+)\((.+)\)$")


@dataclass
class RuleEntry:
    """A single permission rule with source tracking."""

    tool_name: str
    behavior: str  # "allow", "deny"
    content: str
    source: str


class RuleHierarchy:
    """Manages permission rules from multiple sources with priority ordering."""

    def __init__(self):
        self._rules: list[RuleEntry] = []

    def add_rule(self, tool_name: str, behavior: str, content: str, *, source: str) -> None:
        """Add a rule from a specific source."""
        if source not in SOURCE_PRIORITY:
            raise ValueError(f"Unknown source: {source}. Must be one of {SOURCE_PRIORITY}")
        # Remove duplicate if exists
        self._rules = [
            r
            for r in self._rules
            if not (
                r.tool_name == tool_name
                and r.behavior == behavior
                and r.content == content
                and r.source == source
            )
        ]
        self._rules.append(
            RuleEntry(
                tool_name=tool_name,
                behavior=behavior,
                content=content,
                source=source,
            )
        )

    def remove_rule(self, tool_name: str, behavior: str, content: str, *, source: str) -> None:
        """Remove a rule from a specific source."""
        self._rules = [
            r
            for r in self._rules
            if not (
                r.tool_name == tool_name
                and r.behavior == behavior
                and r.content == content
                and r.source == source
            )
        ]

    def load_from_settings(self, settings: dict, *, source: str) -> None:
        """Load rules from a settings dict (e.g., from settings.json).

        Expected format:
        {
            "permissions": {
                "allow": ["ToolName(ruleContent)", ...],
                "deny": ["ToolName(ruleContent)", ...],
            }
        }
        """
        perms = settings.get("permissions", {})
        for behavior in ("allow", "deny"):
            for rule_str in perms.get(behavior, []):
                match = _TOOL_RULE_RE.match(rule_str)
                if match:
                    tool_name, content = match.groups()
                    self.add_rule(tool_name, behavior, content, source=source)

    def get_effective_rules(self) -> dict[str, dict[str, list[str]]]:
        """Compute effective rules by merging all sources.

        For deny rules: a deny at ANY priority level takes effect.
        For allow rules: merged from all sources (deduplicated).
        If the same content appears as both allow and deny, deny wins
        if its source has equal or higher priority.
        """
        result: dict[str, dict[str, list[str]]] = {}

        # Group by tool+content, track highest-priority deny
        deny_set: set[tuple[str, str]] = set()
        for rule in self._rules:
            if rule.behavior == "deny":
                deny_set.add((rule.tool_name, rule.content))

        for rule in self._rules:
            tool_rules = result.setdefault(rule.tool_name, {})
            bucket = tool_rules.setdefault(rule.behavior, [])

            # Skip allow if there's a deny for same tool+content
            if rule.behavior == "allow" and (rule.tool_name, rule.content) in deny_set:
                continue

            if rule.content not in bucket:
                bucket.append(rule.content)

        return result

    def get_rules_for_tool(self, tool_name: str) -> dict[str, list[str]]:
        """Get effective rules for a specific tool."""
        all_rules = self.get_effective_rules()
        return all_rules.get(tool_name, {})

    def export_rules(self) -> dict[str, dict[str, list[str]]]:
        """Export effective rules as a deep copy."""
        return deepcopy(self.get_effective_rules())


# --- Session-scoped approvals (§13.2) ---------------------------------------
#
# "Yes, for this session" approvals live ONLY in process memory, partitioned by
# the runtime session id (D2): ``/clear`` starts a new id so nothing applies,
# ``/resume`` back to the old id finds its rules again, and process exit drops
# them all. They are deliberately NOT stored in :class:`RuleHierarchy` (whose
# effective rules are merged into ``PermissionService.rules``, the dict that
# ``add_rule`` saves to ``permissions.json``) and hold allow rules only, so they
# can never outrank or remove a deny from any source.

_PERMISSION_SESSION: ContextVar[str | None] = ContextVar(
    "koder_permission_session_id", default=None
)


def _clean_session_id(session_id: object) -> str | None:
    if not isinstance(session_id, str) or not session_id.strip():
        return None
    return session_id


def current_permission_session_id() -> str | None:
    """Session id whose session rules apply to the current evaluation.

    Published once per turn by the scheduler and inherited through copied
    contexts, so subagents started from that turn (foreground or background)
    evaluate against their parent session's rules (D3).
    """
    return _PERMISSION_SESSION.get()


def set_permission_session_id(session_id: str | None) -> Token:
    return _PERMISSION_SESSION.set(_clean_session_id(session_id))


def reset_permission_session_id(token: Token) -> None:
    try:
        _PERMISSION_SESSION.reset(token)
    except (ValueError, LookupError):
        _PERMISSION_SESSION.set(None)


@contextmanager
def permission_session_scope(session_id: str | None) -> Iterator[None]:
    token = set_permission_session_id(session_id)
    try:
        yield
    finally:
        reset_permission_session_id(token)


class SessionRuleStore:
    """In-memory allow rules keyed by session id; never persisted anywhere."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rules: dict[str, list[tuple[str, str]]] = {}

    def add(self, session_id: str | None, tool_name: str, content: str | None) -> bool:
        """Record an allow rule; returns whether a new rule was added."""
        session_id = _clean_session_id(session_id)
        if session_id is None or not tool_name or not isinstance(content, str):
            return False
        if not content.strip():
            return False
        entry = (tool_name, content)
        with self._lock:
            bucket = self._rules.setdefault(session_id, [])
            if entry in bucket:
                return False
            bucket.append(entry)
            return True

    def rules_for(self, session_id: str | None, tool_name: str) -> list[str]:
        session_id = _clean_session_id(session_id)
        if session_id is None:
            return []
        with self._lock:
            return [
                content for tool, content in self._rules.get(session_id, ()) if tool == tool_name
            ]

    def list(self, session_id: str | None) -> list[tuple[str, str]]:
        session_id = _clean_session_id(session_id)
        if session_id is None:
            return []
        with self._lock:
            return list(self._rules.get(session_id, ()))

    def revoke(self, session_id: str | None, number: int) -> tuple[str, str] | None:
        """Remove the ``number``-th (1-based, as listed) rule of a session."""
        session_id = _clean_session_id(session_id)
        if session_id is None or isinstance(number, bool) or not isinstance(number, int):
            return None
        with self._lock:
            bucket = self._rules.get(session_id)
            if not bucket or not 1 <= number <= len(bucket):
                return None
            removed = bucket.pop(number - 1)
            if not bucket:
                del self._rules[session_id]
            return removed
