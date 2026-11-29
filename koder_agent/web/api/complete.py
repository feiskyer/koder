"""CLI-parity composer completion for ``/`` commands/skills, ``@`` files/agents, and ``!`` shell.

Used by the Welcome screen (before a session worker exists), as an instant
fallback when a stored session has not warmed its runtime yet, and as the
shared formatting/classification layer for live session workers. Runs the exact
same ``SlashCommandCompleter`` and ``AtMentionCompleter`` classes as the CLI,
grounded in the chosen project directory without mutating process ``cwd``.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from aiohttp import web

from .. import store
from ..http import ApiError, blocking, json_response, project_directory, read_json

MAX_COMPLETIONS = 40
MAX_SLASH_COMPLETIONS = 200
MAX_SHELL_COMPLETIONS = 15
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
        command_kinds: dict[str, str],
        agents: list[tuple[str, str]],
    ) -> None:
        self.stamp = stamp
        self.file_index = file_index
        self.commands = commands
        self.command_kinds = command_kinds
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


def slash_item_kind(name: str, command_kinds: dict[str, str] | None = None) -> str:
    """Return ``'command'``, ``'skill'``, or ``'mcp_prompt'`` for a slash entry."""
    if name.startswith("mcp__"):
        return "mcp_prompt"
    if command_kinds and name in command_kinds:
        return command_kinds[name]
    return "command"


def classify_at_completion(display: str, meta: str) -> str:
    """Infer the semantic kind of an ``AtMentionCompleter`` result."""
    if display.startswith("* "):
        return "agent"
    if display.startswith("◇ "):
        return "mcp_resource"
    if display.startswith("▸ ") or meta == "dir":
        return "dir"
    return "file"


def _commands_for(cwd: str) -> tuple[dict[str, str], dict[str, str]]:
    from koder_agent.harness.commands.next_view import order_menu_commands
    from koder_agent.harness.commands.registry import CommandRegistry

    registry = CommandRegistry.with_defaults()
    pairs: list[tuple[str, str]] = []
    kinds: dict[str, str] = {}
    for name in registry.list_names():
        spec = registry.get(name)
        if spec is None or not spec.enabled:
            continue
        pairs.append((name, spec.help_text or f"Execute /{name}"))
        kinds[name] = "command"

    try:
        from .skills import _discover

        places, found = _discover(cwd)
        if places.enabled:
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
                kinds[skill.name] = "skill"
    except Exception:
        pass

    ordered = order_menu_commands(sorted(pairs, key=lambda item: item[0]))
    return {name: desc for name, desc in ordered}, kinds


def _agents_for(cwd: str) -> list[tuple[str, str]]:
    try:
        from .agents import _load

        loaded = _load(cwd)
        return [
            (item.agent.agent_type, (item.agent.when_to_use or "")[:60])
            for item in loaded.found
            if item.chosen and item.agent.agent_type not in loaded.denied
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

    commands, command_kinds = _commands_for(cwd)
    ctx = _CachedContext(
        stamp=now,
        file_index=ProjectFileIndex(cwd=Path(cwd)),
        commands=commands,
        command_kinds=command_kinds,
        agents=_agents_for(cwd),
    )
    with _CACHE_LOCK:
        if len(_CACHE) >= _MAX_CACHED_PROJECTS:
            oldest = min(_CACHE.items(), key=lambda pair: pair[1].stamp)[0]
            _CACHE.pop(oldest, None)
        _CACHE[cwd] = ctx
    return ctx


def collect_slash_completions(
    text: str,
    commands: dict[str, str],
    *,
    command_kinds: dict[str, str] | None = None,
    usage_tracker: Any = None,
    turn_running: Callable[[], bool] | None = None,
    limit: int = MAX_SLASH_COMPLETIONS,
) -> list[dict[str, Any]]:
    """Collect ``/`` completions using CLI's ``SlashCommandCompleter`` plus secondary matches.

    Primary results come directly from ``SlashCommandCompleter`` (preserving CLI
    curation, recently-used ordering, and running-turn hints). When the user
    types a non-empty query, case-insensitive prefix and substring matches (e.g.
    ``/review`` surfacing ``code-review`` and ``security-review``) follow after
    the primary prefix matches so large skill libraries stay discoverable.
    """
    if not (text == "/" or (text.startswith("/") and " " not in text)):
        return []

    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from koder_agent.core.interactive import SlashCommandCompleter

    slash = SlashCommandCompleter(
        commands,
        usage_tracker=usage_tracker,
        turn_running=turn_running,
    )
    document = Document(text, cursor_position=len(text))
    event = CompleteEvent(completion_requested=True)

    out: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for completion in slash.get_completions(document, event):
        name = completion.text
        if name in seen_names:
            continue
        seen_names.add(name)
        out.append(
            {
                "text": name,
                "start": completion.start_position,
                "display": _plain(completion.display) or f"/{name}",
                "meta": _plain(completion.display_meta),
                "kind": slash_item_kind(name, command_kinds),
            }
        )
        if len(out) >= limit:
            return out

    search_text = text[1:]
    if not search_text:
        return out

    search_lower = search_text.lower()
    hint = SlashCommandCompleter.RUNNING_HINT if turn_running is not None and turn_running() else ""
    ci_prefix: list[tuple[str, str]] = []
    substring: list[tuple[str, str]] = []
    for name, desc in commands.items():
        if name in seen_names:
            continue
        lowered = name.lower()
        if lowered == search_lower:
            continue
        if lowered.startswith(search_lower):
            ci_prefix.append((name, desc))
        elif search_lower in lowered:
            substring.append((name, desc))

    for name, desc in (*ci_prefix, *substring):
        if len(out) >= limit:
            break
        seen_names.add(name)
        out.append(
            {
                "text": name,
                "start": -len(search_text),
                "display": f"/{name}",
                "meta": f"{hint}{desc}" if hint else desc,
                "kind": slash_item_kind(name, command_kinds),
            }
        )
    return out


def collect_shell_completions(
    text: str,
    cwd: Path,
    *,
    history: Sequence[str] = (),
    limit: int = MAX_SHELL_COMPLETIONS,
) -> list[dict[str, Any]]:
    """Mirror ``ShellCompleter`` (``!`` history + filesystem paths) without mutating ``cwd``."""
    if not text.startswith("!"):
        return []
    shell_input = text[1:]
    parts = shell_input.split()
    in_command_pos = not parts or (len(parts) == 1 and not shell_input.endswith(" "))

    out: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    if in_command_pos:
        prefix = parts[0] if parts else ""
        # History completions: most recent first, deduplicated.
        for entry in reversed(list(history)):
            if not isinstance(entry, str) or not entry.startswith("!") or "\n" in entry:
                continue
            command = entry[1:].strip()
            if command and command != prefix and command.startswith(prefix):
                if command not in seen_texts:
                    seen_texts.add(command)
                    out.append(
                        {
                            "text": command,
                            "start": -len(prefix),
                            "display": command,
                            "meta": "history",
                            "kind": "shell_history",
                        }
                    )
                    if len(out) >= limit:
                        return out
        if not prefix:
            return out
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
        return out

    for name in sorted(names):
        if len(out) >= limit:
            break
        path = head + name
        if path in seen_texts:
            continue
        seen_texts.add(path)
        out.append(
            {
                "text": path,
                "start": -len(prefix),
                "display": path,
                "meta": "path",
                "kind": "dir" if name.endswith("/") else "shell_path",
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
                    "kind": "session",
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
                "kind": "session",
            }
        ]
    return []


def is_exact_slash_command(text: str, commands: dict[str, str]) -> bool:
    """Whether *text* is already a complete slash command or skill name."""
    if not text.startswith("/") or " " in text:
        return False
    typed = text[1:]
    if not typed:
        return False
    return typed in commands


def _complete(
    text: str,
    cwd: str,
    *,
    exclude_session: str | None = None,
    history: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], bool]:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from koder_agent.core.at_completer import AtMentionCompleter
    from koder_agent.core.skill_usage import SkillUsageTracker

    text = text[:MAX_TEXT_LENGTH]
    if not text:
        return [], False

    ctx = _context_for(cwd)
    exact = is_exact_slash_command(text, ctx.commands)

    if text == "/" or (text.startswith("/") and " " not in text):
        items = collect_slash_completions(
            text,
            ctx.commands,
            command_kinds=ctx.command_kinds,
            usage_tracker=SkillUsageTracker(),
            limit=MAX_SLASH_COMPLETIONS,
        )
        return items, exact

    if text.startswith("!"):
        return (
            collect_shell_completions(
                text, Path(cwd), history=history, limit=MAX_SHELL_COMPLETIONS
            ),
            False,
        )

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

    at = AtMentionCompleter(
        file_index=ctx.file_index,
        agent_names=ctx.agents,
        cwd=Path(cwd),
    )

    for item in session_completions(text, exclude_session=exclude_session):
        if _add(item):
            return found, False

    for completion in at.get_completions(document, event):
        display = _plain(completion.display) or completion.text
        meta = _plain(completion.display_meta)
        if _add(
            {
                "text": completion.text,
                "start": completion.start_position,
                "display": display,
                "meta": meta,
                "kind": classify_at_completion(display, meta),
            }
        ):
            return found, False

    return found, False


def _commands_catalog(cwd: str) -> list[dict[str, str]]:
    ctx = _context_for(cwd)
    return [
        {
            "name": name,
            "description": desc,
            "kind": slash_item_kind(name, ctx.command_kinds),
        }
        for name, desc in ctx.commands.items()
    ]


async def post_complete(request: web.Request) -> web.Response:
    body = await read_json(request)
    raw_text = body.get("text")
    if not isinstance(raw_text, str):
        raise ApiError(400, "`text` must be a string.")
    cwd = project_directory(request, body.get("cwd"))
    raw_session = body.get("session")
    exclude_session = str(raw_session).strip() if isinstance(raw_session, str) else None
    raw_history = body.get("history")
    history: list[str] = (
        [str(item) for item in raw_history[-200:] if isinstance(item, str)]
        if isinstance(raw_history, list)
        else []
    )
    if not history and exclude_session and raw_text.startswith("!"):
        try:
            blocks, _ = await store.stored_history(exclude_session)
            history = [
                str(block.get("text") or "")
                for block in blocks
                if block.get("kind") == "user" and str(block.get("text") or "").startswith("!")
            ]
        except Exception:
            history = []
    items, exact = await blocking(
        _complete,
        raw_text,
        cwd,
        exclude_session=exclude_session or None,
        history=history,
    )
    return json_response({"items": items, "exact": exact})


async def get_complete_commands(request: web.Request) -> web.Response:
    cwd = project_directory(request, request.query.get("cwd"))
    commands = await blocking(_commands_catalog, cwd)
    return json_response({"commands": commands})


def register(routes: web.UrlDispatcher) -> None:
    routes.add_post("/api/complete", post_complete)
    routes.add_get("/api/complete/commands", get_complete_commands)
