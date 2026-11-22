"""CLI-parity composer completion for ``/`` commands/skills, ``@`` files/agents, and ``!`` paths.

Used by the Welcome screen (before a session worker exists) and as an instant
fallback when a stored session has not warmed its runtime yet. Runs the exact
same ``SlashCommandCompleter`` and ``AtMentionCompleter`` classes as the CLI,
grounded in the chosen project directory without mutating process ``cwd``.
"""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from aiohttp import web

from .. import store
from ..http import ApiError, blocking, json_response, project_directory, read_json

MAX_COMPLETIONS = 30
MAX_TEXT_LENGTH = 8192
_CACHE_TTL = 15.0
_MAX_CACHED_PROJECTS = 8
_AT_TOKEN = re.compile(r"(?:^|\s)(@([^\s@]*))$")


class _CachedContext:
    def __init__(
        self,
        *,
        stamp: float,
        file_index: Any,
        commands: dict[str, str],
        agents: list[tuple[str, str]],
    ) -> None:
        self.stamp = stamp
        self.file_index = file_index
        self.commands = commands
        self.agents = agents


_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, _CachedContext] = {}


def _plain(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    from prompt_toolkit.formatted_text import to_plain_text

    try:
        return to_plain_text(value)
    except Exception:
        return str(value)


def _commands_for(cwd: str) -> dict[str, str]:
    from koder_agent.harness.commands.next_view import order_menu_commands
    from koder_agent.harness.commands.registry import CommandRegistry

    registry = CommandRegistry.with_defaults()
    pairs: list[tuple[str, str]] = []
    for name in registry.list_names():
        spec = registry.get(name)
        if spec is None or not spec.enabled:
            continue
        pairs.append((name, spec.help_text or f"Execute /{name}"))

    try:
        from .skills import _discover

        _places, found = _discover(cwd)
        for item in found:
            if item.hidden_by is not None:
                continue
            skill = item.skill
            if getattr(skill, "user_invocable", True) is False:
                continue
            if registry.get(skill.name) is not None:
                continue
            desc = (getattr(skill, "description", "") or "Execute skill").strip()
            hint = getattr(skill, "argument_hint", None)
            if hint:
                desc = f"{desc} {hint}"
            pairs.append((skill.name, desc))
    except Exception:
        pass

    ordered = order_menu_commands(sorted(pairs, key=lambda item: item[0]))
    return {name: desc for name, desc in ordered}


def _agents_for(cwd: str) -> list[tuple[str, str]]:
    try:
        from .agents import _load

        loaded = _load(cwd)
        return [
            (item.agent.agent_type, (item.agent.when_to_use or "")[:60])
            for item in loaded.found
            if item.chosen
        ]
    except Exception:
        return []


def _context_for(cwd: str) -> _CachedContext:
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(cwd)
        if cached is not None and now - cached.stamp < _CACHE_TTL:
            return cached

    from koder_agent.core.file_index import ProjectFileIndex

    ctx = _CachedContext(
        stamp=now,
        file_index=ProjectFileIndex(cwd=Path(cwd)),
        commands=_commands_for(cwd),
        agents=_agents_for(cwd),
    )
    with _CACHE_LOCK:
        if len(_CACHE) >= _MAX_CACHED_PROJECTS:
            oldest = min(_CACHE.items(), key=lambda pair: pair[1].stamp)[0]
            _CACHE.pop(oldest, None)
        _CACHE[cwd] = ctx
    return ctx


def _shell_path_completions(text: str, cwd: Path) -> list[dict[str, Any]]:
    if not text.startswith("!"):
        return []
    shell_input = text[1:]
    parts = shell_input.split()
    if not parts:
        return []
    if len(parts) == 1 and not shell_input.endswith(" "):
        prefix = parts[0]
    else:
        prefix = parts[-1] if not shell_input.endswith(" ") else ""

    directory, sep, partial = prefix.rpartition("/")
    head = f"{directory}/" if sep else ""
    if not sep:
        search = cwd
    elif not directory:
        search = Path("/")
    else:
        expanded = Path(os.path.expanduser(directory))
        search = expanded if expanded.is_absolute() else cwd / expanded

    names: list[str] = []
    try:
        with os.scandir(search) as entries:
            for entry in entries:
                if not entry.name.startswith(partial):
                    continue
                if entry.name.startswith(".") and not partial.startswith("."):
                    continue
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    is_dir = False
                names.append(entry.name + ("/" if is_dir else ""))
    except OSError:
        return []

    out: list[dict[str, Any]] = []
    for name in sorted(names)[:15]:
        path = head + name
        out.append(
            {
                "text": path,
                "start": -len(prefix),
                "display": path,
                "meta": "path",
            }
        )
    return out


def session_completions(text: str, *, exclude_session: str | None = None) -> list[dict[str, Any]]:
    """Offer ``@session:<id>`` completions referencing other stored sessions."""
    match = _AT_TOKEN.search(text)
    if not match:
        return []
    token, fragment = match.group(1), match.group(2)
    lowered = fragment.lower()

    try:
        sessions = [
            item
            for item in store._list_sessions(store.database_path(), include_internal=False)
            if item.get("id") and item["id"] != exclude_session
        ]
    except Exception:
        return []

    if not sessions:
        return []

    if lowered.startswith("session:"):
        query = lowered[len("session:") :]
        out: list[dict[str, Any]] = []
        for item in sessions:
            sid = str(item["id"])
            title = str(item.get("title") or "").strip()
            if query and query not in sid.lower() and query not in title.lower():
                continue
            meta = title[:48] if title else "session"
            out.append(
                {
                    "text": f"@session:{sid} ",
                    "start": -len(token),
                    "display": f"@session:{sid}",
                    "meta": meta,
                }
            )
            if len(out) >= 15:
                break
        return out

    if "session".startswith(lowered):
        return [
            {
                "text": "@session:",
                "start": -len(token),
                "display": "@session:",
                "meta": "reference a past session",
            }
        ]
    return []


def _complete(text: str, cwd: str, *, exclude_session: str | None = None) -> list[dict[str, Any]]:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from koder_agent.core.at_completer import AtMentionCompleter
    from koder_agent.core.interactive import SlashCommandCompleter
    from koder_agent.core.skill_usage import SkillUsageTracker

    text = text[:MAX_TEXT_LENGTH]
    if not text:
        return []

    ctx = _context_for(cwd)
    document = Document(text, cursor_position=len(text))
    event = CompleteEvent(completion_requested=True)

    found: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    def _add(item: dict[str, Any]) -> bool:
        key = (item["text"], item["start"])
        if key in seen:
            return False
        seen.add(key)
        found.append(item)
        return len(found) >= MAX_COMPLETIONS

    slash = SlashCommandCompleter(ctx.commands, usage_tracker=SkillUsageTracker())
    at = AtMentionCompleter(
        file_index=ctx.file_index,
        agent_names=ctx.agents,
        cwd=Path(cwd),
    )

    for item in session_completions(text, exclude_session=exclude_session):
        if _add(item):
            return found

    for completer in (slash, at):
        for completion in completer.get_completions(document, event):
            if _add(
                {
                    "text": completion.text,
                    "start": completion.start_position,
                    "display": _plain(completion.display) or completion.text,
                    "meta": _plain(completion.display_meta),
                }
            ):
                return found

    for item in _shell_path_completions(text, Path(cwd)):
        if _add(item):
            return found

    return found


async def post_complete(request: web.Request) -> web.Response:
    body = await read_json(request)
    raw_text = body.get("text")
    if not isinstance(raw_text, str):
        raise ApiError(400, "`text` must be a string.")
    cwd = project_directory(request, body.get("cwd"))
    raw_session = body.get("session")
    exclude_session = str(raw_session).strip() if isinstance(raw_session, str) else None
    items = await blocking(_complete, raw_text, cwd, exclude_session=exclude_session or None)
    return json_response({"items": items})


def register(routes: web.UrlDispatcher) -> None:
    routes.add_post("/api/complete", post_complete)
