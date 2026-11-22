"""How Koder writes and what its terminal shows: output style, theme and status line.

All three live in the user's ``settings.json`` and are written by the functions
behind the terminal's ``/output-style``, ``/theme`` and ``/statusline`` commands,
so both clients store them the same way. An output style is a persona appended
to the system prompt; the theme and the status line belong to the terminal
interface and change nothing in the browser.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from aiohttp import web
from filelock import FileLock, Timeout

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field
from ..jsonfile import get_path, read_object, settings_file

# The values ``/theme`` accepts; ``adaptive`` follows the terminal.
THEMES = ("adaptive", "dark", "light")
MAX_STYLES = 200
MAX_STYLE_NAME_CHARS = 200
MAX_DESCRIPTION_CHARS = 400
MAX_COMMAND_CHARS = 4096
MAX_PADDING = 200


def _style_entry(style: Any) -> dict[str, Any]:
    return {
        "name": style.name,
        "description": style.description[:MAX_DESCRIPTION_CHARS],
        "source": style.source,
        "path": str(style.path),
    }


def _stored_status_line(settings: dict[str, Any]) -> dict[str, Any] | None:
    """The status line in one settings object, read as the runtime reads it."""
    raw = settings.get("statusLine")
    if not isinstance(raw, dict) or str(raw.get("type") or "").strip().lower() != "command":
        return None
    command = str(raw.get("command") or "").strip()
    if not command:
        return None
    try:
        padding = max(0, int(raw.get("padding", 0)))
    except (TypeError, ValueError):
        padding = 0
    return {"command": command, "padding": padding}


def _effective_status_line(cwd: str) -> dict[str, Any] | None:
    """The status line a terminal session in ``cwd`` runs, and the file that sets it."""
    from koder_agent.harness.statusline_settings import resolve_statusline_config

    config = resolve_statusline_config(cwd)
    if config is None or config.source_path is None:
        return None
    path = config.source_path
    if path == settings_file("user"):
        scope = "user"
    else:
        scope = "local" if path.name == "settings.local.json" else "project"
    return {"command": config.command, "padding": config.padding, "scope": scope, "path": str(path)}


def _describe(cwd: str) -> dict[str, Any]:
    from koder_agent.harness.output_styles import (
        discover_output_styles,
        load_active_output_style_name,
    )

    path = settings_file("user")
    settings, error = read_object(path)
    styles = discover_output_styles(cwd)
    stored = load_active_output_style_name()
    active = styles.get(stored.lower()) if stored else None
    theme = get_path(settings, "outputStyle.theme")
    return {
        "cwd": cwd,
        "settings": {"path": str(path), "exists": path.exists(), "error": error},
        "styles": [_style_entry(styles[key]) for key in sorted(styles)[:MAX_STYLES]],
        "style": active.name if active else stored,
        "style_missing": bool(stored) and active is None,
        "theme": theme if theme in THEMES else "adaptive",
        "statusLine": {
            "user": _stored_status_line(settings),
            "effective": _effective_status_line(cwd),
        },
    }


def _style_change(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_STYLE_NAME_CHARS:
        raise ApiError(400, "`style` must be the name of an output style, or null for none.")
    return value.strip()


def _status_line_change(value: Any) -> dict[str, Any] | None:
    """The ``statusLine`` object to store, or ``None`` to remove it."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ApiError(400, "`statusLine` must be an object, or null to remove it.")
    command = text_field(value, "command", limit=MAX_COMMAND_CHARS).strip()
    if not command:
        raise ApiError(400, "`command` is required.")
    padding = value.get("padding", 0)
    if isinstance(padding, bool) or not isinstance(padding, int) or not 0 <= padding <= MAX_PADDING:
        raise ApiError(400, f"`padding` must be a whole number from 0 to {MAX_PADDING}.")
    return {"type": "command", "command": command, "padding": padding}


def _parse_change(body: dict[str, Any]) -> dict[str, Any]:
    """The requested edits, each checked as far as it can be without reading files."""
    change: dict[str, Any] = {}
    if "style" in body:
        change["style"] = _style_change(body["style"])
    if "theme" in body:
        if body["theme"] not in THEMES:
            raise ApiError(400, f"`theme` must be one of: {', '.join(THEMES)}.")
        change["theme"] = body["theme"]
    if "statusLine" in body:
        change["statusLine"] = _status_line_change(body["statusLine"])
    if not change:
        raise ApiError(400, "Nothing to change.")
    return change


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold the lock the other settings editors take, so no edit is lost between them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(path.with_name(path.name + ".lock")), timeout=5):
            yield
    except Timeout as error:
        raise ApiError(409, f"{path} is being written by another process; try again.") from error


def _save_theme(theme: str) -> None:
    """Store the theme with the function behind ``/theme``."""
    from koder_agent.harness.commands.interactive import _save_output_theme

    _save_output_theme(theme)


def _apply(cwd: str, change: dict[str, Any]) -> dict[str, Any]:
    from koder_agent.harness.output_styles import find_output_style, save_active_output_style_name
    from koder_agent.harness.statusline_settings import update_user_statusline_config

    if change.get("style"):
        style = find_output_style(change["style"], cwd)
        if style is None:
            raise ApiError(400, f"Unknown output style: {change['style']}")
        change["style"] = style.name
    path = settings_file("user")
    with _locked(path):
        _, error = read_object(path)
        if error:
            # The runtime's writers start from an empty object when the file cannot be read.
            raise ApiError(409, f"{path} cannot be edited until it is repaired: {error}")
        if "style" in change:
            save_active_output_style_name(change["style"])
        if "theme" in change:
            _save_theme(change["theme"])
        if "statusLine" in change:
            update_user_statusline_config(change["statusLine"])
    return _describe(cwd)


async def get_personalization(request: web.Request) -> web.Response:
    return json_response(await blocking(_describe, project_directory(request)))


async def patch_personalization(request: web.Request) -> web.Response:
    body = await read_json(request)
    cwd = project_directory(request, body.get("cwd"))
    return json_response(await blocking(_apply, cwd, _parse_change(body)))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/personalization", get_personalization)
    routes.add_patch("/api/personalization", patch_personalization)
