"""Permission rules as data: what a session may do unasked, and which file says so.

A session loads its rules once, when it starts: ``permissions.allow`` and
``permissions.deny`` from the user, project and local settings files, plus the
"always allow" answers kept in ``~/.koder/permissions.json``. The runtime has
no writer for the settings rules and no way to take a saved answer back, so
this module edits one entry at a time and leaves the rest of each file as
written. An edit reaches the sessions started after it.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

from aiohttp import web
from filelock import Timeout

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field
from ..jsonfile import (
    SCOPES,
    SettingsFileError,
    delete_path,
    read_object,
    set_path,
    settings_file,
    update_object,
)

BEHAVIORS = ("allow", "deny")
MODE_KEY = "harness.permission_mode"
# Read over the configured mode when a session starts (harness/runtime.py).
MODE_ENV = "KODER_PERMISSION_MODE"
MAX_FILE_BYTES = 256 * 1024
MAX_TOOL_LENGTH = 128
MAX_CONTENT_LENGTH = 2048
MAX_SHOWN_LENGTH = 200

# The store rewrites its whole file without a lock; this keeps the gateway's own
# removals from undoing each other.
_STORE_LOCK = threading.Lock()


# -- reading ----------------------------------------------------------------------


def _read(path: Path) -> tuple[dict[str, Any], str | None]:
    """``read_object`` for a file small enough to be a settings file."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            limit = MAX_FILE_BYTES // 1024
            return {}, f"The file is larger than {limit} KiB and is not shown here."
    except OSError:
        pass  # Missing or unreadable: read_object says which.
    return read_object(path)


def _parse(raw: str) -> tuple[str, str] | None:
    """``(tool, content)`` when a session would load ``raw`` as a rule, else ``None``.

    The runtime's own loader decides, so the page never shows a rule that a
    session skips, and never writes one it cannot read back.
    """
    from koder_agent.harness.permissions.rule_sources import RuleHierarchy

    loaded = RuleHierarchy()
    loaded.load_from_settings({"permissions": {"allow": [raw]}}, source="user")
    for tool, behaviors in loaded.get_effective_rules().items():
        return tool, behaviors["allow"][0]
    return None


def _listed(data: dict[str, Any], behavior: str) -> tuple[list[Any], str | None]:
    """The ``behavior`` entries of a settings object, or why they cannot be used."""
    permissions = data.get("permissions")
    if permissions is None:
        return [], None
    if not isinstance(permissions, dict):
        return [], "`permissions` must be an object."
    entries = permissions.get(behavior)
    if entries is None:
        return [], None
    if not isinstance(entries, list):
        return [], f"`permissions.{behavior}` must be a list."
    if not all(isinstance(entry, str) for entry in entries):
        return [], f"`permissions.{behavior}` must hold only strings."
    return entries, None


def _file(scope: str, cwd: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """One settings file, and the rules a session started in ``cwd`` loads from it."""
    path = settings_file(scope, cwd)
    data, error = _read(path)
    rules: list[dict[str, str]] = []
    ignored: list[str] = []
    for behavior in BEHAVIORS:
        entries, problem = _listed(data, behavior)
        error = error or problem
        for raw in entries:
            parsed = _parse(raw)
            if parsed is None:
                ignored.append(raw[:MAX_SHOWN_LENGTH])
                continue
            tool, content = parsed
            rules.append(
                {"scope": scope, "behavior": behavior, "tool": tool, "content": content, "raw": raw}
            )
    described = {
        "scope": scope,
        "path": str(path),
        "exists": path.exists(),
        "error": error,
        # Entries that are not `tool(content)`: a session skips them without a word.
        "ignored": ignored,
    }
    return described, rules


def _store_path() -> Path:
    from koder_agent.harness.paths import harness_home_dir

    return harness_home_dir() / "permissions.json"


def _saved(data: dict[str, Any]) -> Iterator[tuple[str, str, str]]:
    """``(tool, behavior, content)`` for every usable entry of the store's document."""
    saved = data.get("rules")
    if not isinstance(saved, dict):
        return
    for tool, behaviors in saved.items():
        if not isinstance(behaviors, dict):
            continue
        for behavior in BEHAVIORS:
            contents = behaviors.get(behavior)
            for content in contents if isinstance(contents, list) else ():
                if isinstance(content, str):
                    yield str(tool), behavior, content


def _approvals() -> dict[str, Any]:
    """What ``permissions.json`` holds: the answers given with "always"."""
    path = _store_path()
    data, error = _read(path)
    entries = [
        {"behavior": behavior, "tool": tool, "content": content, "raw": f"{tool}({content})"}
        for tool, behavior, content in _saved(data)
    ]
    return {"path": str(path), "exists": path.exists(), "error": error, "entries": entries}


def _mode() -> dict[str, Any]:
    """The modes that exist, the configured default and what overrides it."""
    import yaml
    from pydantic import ValidationError

    from koder_agent.config import get_config_manager
    from koder_agent.harness.config.schema import RuntimeConfig
    from koder_agent.harness.permissions.modes import PermissionMode

    manager = get_config_manager()
    try:
        configured = manager.load().harness.permission_mode
    except (ValidationError, yaml.YAMLError, ValueError, TypeError):
        # config.yaml cannot be read; /api/config says why.
        configured = RuntimeConfig().harness.permission_mode
    options = [mode.value for mode in PermissionMode]
    override = os.environ.get(MODE_ENV)
    effective = manager.get_effective_value(configured, MODE_ENV)
    return {
        "key": MODE_KEY,
        "options": options,
        "configured": configured,
        # A value that names no mode starts the session in the default one.
        "effective": effective if effective in options else PermissionMode.DEFAULT.value,
        "env": {
            "name": MODE_ENV,
            "active": override is not None,
            "value": None if override is None else override[:MAX_SHOWN_LENGTH],
        },
    }


def _tools() -> tuple[list[str], dict[str, str]]:
    """Tool names a rule can use, and for each tool that has one, the argument rules match."""
    try:
        from koder_agent.harness.permissions.tool_arguments import canonical_target_field
        from koder_agent.tools import get_all_tools

        names = sorted(
            {tool.name for tool in get_all_tools() if isinstance(getattr(tool, "name", None), str)}
        )
        targets = {name: field for name in names if (field := canonical_target_field(name))}
    except Exception:  # noqa: BLE001 - the form still takes a name typed by hand
        return [], {}
    return names, targets


def _describe(cwd: str) -> dict[str, Any]:
    """Everything the page shows for the project at ``cwd``."""
    files: list[dict[str, Any]] = []
    rules: list[dict[str, str]] = []
    for scope in SCOPES:
        described, loaded = _file(scope, cwd)
        files.append(described)
        rules.extend(loaded)
    tools, targets = _tools()
    return {
        "cwd": cwd,
        "mode": _mode(),
        "files": files,
        "rules": rules,
        "approvals": _approvals(),
        "tools": tools,
        "targets": targets,
    }


# -- writing ----------------------------------------------------------------------


def _choice(body: dict[str, Any], name: str, allowed: tuple[str, ...]) -> str:
    value = body.get(name)
    if not isinstance(value, str) or value not in allowed:
        raise ApiError(400, f"`{name}` must be one of: {', '.join(allowed)}.")
    return value


def _new_rule(body: dict[str, Any]) -> tuple[str, str]:
    """The tool and pattern of a rule to add, checked by reading the rule back."""
    tool = text_field(body, "tool", limit=MAX_TOOL_LENGTH).strip()
    content = text_field(body, "content", limit=MAX_CONTENT_LENGTH).strip()
    if not tool or not content:
        raise ApiError(400, "`tool` and `content` are required.")
    if any(ord(char) < 32 or ord(char) == 127 for char in content):
        raise ApiError(400, "`content` must be a single line without control characters.")
    if _parse(f"{tool}({content})") != (tool, content):
        raise ApiError(400, "`tool` may hold only letters, digits and underscores.")
    return tool, content


def _edit(path: Path, change: Callable[[dict[str, Any]], Any]) -> None:
    """Apply ``change`` to a settings file; a file that cannot take it is a conflict."""
    try:
        update_object(path, change)
    except SettingsFileError as error:
        raise ApiError(409, str(error)) from error
    except Timeout as error:
        raise ApiError(409, f"{path} is being written right now; try again.") from error
    except OSError as error:
        raise ApiError(409, f"Could not write {path}: {error.strerror or error}") from error


def _entries(path: Path, data: dict[str, Any], behavior: str) -> list[str]:
    """The entries an edit may rewrite; a shape it would destroy is refused."""
    entries, problem = _listed(data, behavior)
    if problem:
        raise SettingsFileError(f"{path}: {problem} Repair the file first.")
    return entries


def _add_rule(cwd: str, body: dict[str, Any]) -> dict[str, Any]:
    scope = _choice(body, "scope", SCOPES)
    behavior = _choice(body, "behavior", BEHAVIORS)
    rule = _new_rule(body)
    path = settings_file(scope, cwd)

    def change(data: dict[str, Any]) -> None:
        entries = _entries(path, data, behavior)
        if not any(_parse(entry) == rule for entry in entries):
            set_path(data, f"permissions.{behavior}", [*entries, f"{rule[0]}({rule[1]})"])

    _edit(path, change)
    return _describe(cwd)


def _remove_rule(cwd: str, body: dict[str, Any]) -> dict[str, Any]:
    scope = _choice(body, "scope", SCOPES)
    behavior = _choice(body, "behavior", BEHAVIORS)
    rule = (text_field(body, "tool"), text_field(body, "content"))
    path = settings_file(scope, cwd)

    def change(data: dict[str, Any]) -> None:
        entries = _entries(path, data, behavior)
        kept = [entry for entry in entries if _parse(entry) != rule]
        if len(kept) == len(entries):
            return
        if kept:
            set_path(data, f"permissions.{behavior}", kept)
        else:
            delete_path(data, f"permissions.{behavior}")

    _edit(path, change)
    return _describe(cwd)


def _remove_approval(cwd: str, body: dict[str, Any]) -> dict[str, Any]:
    """Take one saved answer out of ``permissions.json`` through the runtime's store."""
    from koder_agent.harness.permissions.persistence import PermissionStore

    tool, content = text_field(body, "tool"), text_field(body, "content")
    behavior = _choice(body, "behavior", BEHAVIORS) if "behavior" in body else BEHAVIORS[0]
    path = _store_path()
    with _STORE_LOCK:
        # The store reads a damaged file as empty; saving that would erase it.
        data, error = read_object(path)
        if error:
            raise ApiError(409, f"{path}: {error}")
        if (tool, behavior, content) in set(_saved(data)):
            behaviors = data["rules"][tool]
            behaviors[behavior] = [item for item in behaviors[behavior] if item != content]
            if not behaviors[behavior]:
                del behaviors[behavior]
            if not behaviors:
                del data["rules"][tool]
            try:
                PermissionStore(path).save(data)
            except OSError as failure:
                detail = failure.strerror or failure
                raise ApiError(409, f"Could not write {path}: {detail}") from failure
    return _describe(cwd)


# -- handlers ---------------------------------------------------------------------


async def get_permissions(request: web.Request) -> web.Response:
    return json_response(await blocking(_describe, project_directory(request)))


async def _perform(
    request: web.Request, work: Callable[[str, dict[str, Any]], dict[str, Any]]
) -> web.Response:
    """Run one edit for the project the request names and answer with the new state."""
    body = await read_json(request)
    cwd = project_directory(request, body.get("cwd"))
    return json_response(await blocking(work, cwd, body))


async def add_rule(request: web.Request) -> web.Response:
    return await _perform(request, _add_rule)


async def remove_rule(request: web.Request) -> web.Response:
    return await _perform(request, _remove_rule)


async def remove_approval(request: web.Request) -> web.Response:
    return await _perform(request, _remove_approval)


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/permissions", get_permissions)
    routes.add_post("/api/permissions/rules", add_rule)
    routes.add_delete("/api/permissions/rules", remove_rule)
    routes.add_delete("/api/permissions/approvals", remove_approval)
