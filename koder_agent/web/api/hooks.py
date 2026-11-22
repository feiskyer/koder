"""Hooks as the settings files store them: what runs when a session reaches an event.

Hooks have no service in the runtime: every dispatch reads the ``hooks`` object
of the user, project, local and managed settings files again, so an edit applies
to running sessions at once. This module shows those objects and replaces the
groups of one event in one file, checked against what dispatch accepts. A
project's hooks run only after the person approved their exact content, so that
approval is shown, given and withdrawn here too.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from aiohttp import web
from filelock import Timeout

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field
from ..jsonfile import SCOPES, SettingsFileError, read_object, settings_file, update_object

MAX_GROUPS = 64
MAX_HOOKS_PER_GROUP = 64
MAX_MATCHER_CHARS = 512
MAX_EVENT_CHARS = 64
MAX_EVENT_BYTES = 128 * 1024
MAX_SHOWN_BYTES = 512 * 1024
MAX_OTHER_HOOKS = 200
MAX_OTHER_COMMAND_CHARS = 2000

# The field each hook type cannot run without (dispatch skips a hook that lacks it).
_REQUIRED_FIELD = {"command": "command", "http": "url", "prompt": "prompt", "agent": "prompt"}
_DIGEST = re.compile(r"[0-9a-f]{64}")

# Order, meaning and the kind of value a matcher is tested against, from docs/hooks.md.
# ``None`` means the event offers nothing to match, so only an empty matcher runs.
_EVENT_NOTES: tuple[tuple[str, str, str | None], ...] = (
    ("PreToolUse", "Before each tool call.", "tool"),
    ("PostToolUse", "After each tool call completes.", "tool"),
    ("PostToolUseFailure", "When a tool raises an error.", "tool"),
    (
        "PermissionRequest",
        "When a guarded tool call needs approval; a hook can decide it.",
        "tool",
    ),
    ("PermissionDenied", "When a guarded tool call is denied.", "tool"),
    ("Notification", "When an approval prompt is shown.", "notification"),
    ("UserPromptSubmit", "On every submitted prompt; blocking rejects the prompt.", None),
    ("SessionStart", "Once when a session starts; blocking aborts the start.", "session"),
    ("SessionEnd", "When a session exits.", None),
    ("Stop", "When the agent finishes a turn; blocking halts the turn with an error.", None),
    ("StopFailure", "When a turn fails with an error.", None),
    ("Setup", "At startup when onboarding steps are missing.", None),
    ("PreCompact", "Before the conversation is compacted.", "compaction"),
    ("PostCompact", "After the conversation is compacted.", "compaction"),
    (
        "InstructionsLoaded",
        "When AGENTS.md is loaded at session start; blocking skips its content.",
        None,
    ),
    ("CwdChanged", "When the working directory changes.", None),
    ("FileChanged", "When a watched file changes.", "file"),
    ("ConfigChange", "When configuration is saved; blocking rolls the change back.", "settings"),
    ("SubagentStart", "Before a sub-agent runs.", "agent"),
    ("SubagentStop", "After a sub-agent runs.", "agent"),
    ("TaskCreated", "When a team task is created; blocking reverts it.", "task"),
    ("TaskCompleted", "When a team task is completed; blocking reverts it.", "task"),
    ("TeammateIdle", "When a teammate becomes idle.", "teammate"),
    ("WorktreeCreate", "When an agent worktree is created; a hook can move it.", None),
    ("WorktreeRemove", "When a clean agent worktree is removed.", None),
    ("Elicitation", "When an MCP server asks for input; a hook can answer.", None),
    ("ElicitationResult", "After an MCP request for input is answered.", None),
)


# -- reading ----------------------------------------------------------------------


def _events() -> list[dict[str, Any]]:
    """Every event dispatch knows, described where the documentation describes it."""
    from koder_agent.harness.hooks.runtime import HOOK_EVENTS

    described = [
        {"name": name, "meaning": meaning, "matches": matches}
        for name, meaning, matches in _EVENT_NOTES
        if name in HOOK_EVENTS
    ]
    known = {event["name"] for event in described}
    undescribed = [
        {"name": name, "meaning": "", "matches": None} for name in sorted(HOOK_EVENTS - known)
    ]
    return described + undescribed


def _scope(
    name: str, path: Path, exists: bool, data: dict[str, Any], error: str | None, *, readonly: bool
) -> dict[str, Any]:
    hooks = data.get("hooks")
    if hooks is not None and not isinstance(hooks, dict):
        error = error or "`hooks` in this file is not an object, so the runtime ignores it."
        hooks = None
    elif hooks and len(json.dumps(hooks)) > MAX_SHOWN_BYTES:
        error = error or "The hooks in this file are too many to show here."
        hooks = None
    return {
        "scope": name,
        "path": str(path),
        "exists": exists,
        "error": error,
        "readonly": readonly,
        "disableAllHooks": data.get("disableAllHooks") is True,
        "hooks": hooks or {},
    }


def _scopes(cwd: str) -> list[dict[str, Any]]:
    from koder_agent.harness.managed_settings import load_managed_settings

    scopes = []
    for name in SCOPES:
        path = settings_file(name, cwd)
        data, error = read_object(path)
        scopes.append(_scope(name, path, path.exists(), data, error, readonly=False))
    managed = load_managed_settings()
    scopes.append(
        _scope("managed", managed.path, managed.exists, managed.data, managed.error, readonly=True)
    )
    return scopes


def _other_hooks(cwd: str, shown: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hooks that also run in ``cwd`` but live elsewhere: plugins and parent directories."""
    from koder_agent.harness.hooks.runtime import list_configured_hooks

    edited_here = {Path(scope["path"]).resolve() for scope in shown}
    others = [
        {
            "event": listing.event,
            "matcher": listing.matcher,
            "type": listing.hook_type,
            "command": listing.command[:MAX_OTHER_COMMAND_CHARS] if listing.command else None,
            "source": listing.source,
            "path": listing.file_path,
        }
        for listing in list_configured_hooks(cwd)
        if Path(listing.file_path).resolve() not in edited_here
    ]
    return others[:MAX_OTHER_HOOKS]


def _project_sources(cwd: str) -> dict[str, dict[str, Any]]:
    from koder_agent.harness.hooks.project_approval import load_project_hook_settings

    return load_project_hook_settings(Path(cwd))


def _approval(cwd: str, sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Whether the hooks of the project in ``cwd`` may run, and exactly what was or would be approved."""
    from koder_agent.harness.hooks import project_approval

    payload = json.loads(project_approval.canonical_project_hooks_payload(sources))
    reason = project_approval.project_hooks_approval_error(Path(cwd), sources)
    return {
        "project_root": cwd,
        "required": bool(payload.get("sources")),
        "approved": reason is None,
        "reason": reason,
        "digest": project_approval.project_hooks_digest(sources),
        "payload": payload,
    }


def _describe(cwd: str) -> dict[str, Any]:
    scopes = _scopes(cwd)
    return {
        "cwd": cwd,
        "events": _events(),
        "types": list(_REQUIRED_FIELD),
        "scopes": scopes,
        "others": _other_hooks(cwd, scopes),
        "approval": _approval(cwd, _project_sources(cwd)),
    }


# -- checking what is about to be stored --------------------------------------------


def _clean_hook(hook: Any, where: str) -> dict[str, Any]:
    """One hook dispatch would run: a known type with the field that type needs."""
    if not isinstance(hook, dict):
        raise ApiError(400, f"{where} must be an object.")
    kind = hook.get("type")
    if not isinstance(kind, str) or kind not in _REQUIRED_FIELD:
        raise ApiError(400, f"{where}: `type` must be one of: {', '.join(_REQUIRED_FIELD)}.")
    field = _REQUIRED_FIELD[kind]
    text = hook.get(field)
    if not isinstance(text, str) or not text.strip():
        raise ApiError(400, f"{where}: a {kind} hook needs `{field}`.")
    if kind == "http" and not text.strip().lower().startswith(("http://", "https://")):
        raise ApiError(400, f"{where}: `url` must start with http:// or https://.")
    timeout = hook.get("timeout")
    if timeout is not None and not _is_timeout(timeout):
        raise ApiError(400, f"{where}: `timeout` must be a positive number of seconds.")
    return hook


def _is_timeout(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def _clean_group(group: Any, where: str) -> dict[str, Any]:
    if not isinstance(group, dict):
        raise ApiError(400, f"{where} must be an object.")
    matcher = group.get("matcher")
    if matcher is not None and (not isinstance(matcher, str) or len(matcher) > MAX_MATCHER_CHARS):
        raise ApiError(
            400, f"{where}: `matcher` must be text of at most {MAX_MATCHER_CHARS} characters."
        )
    hooks = group.get("hooks")
    if not isinstance(hooks, list) or len(hooks) > MAX_HOOKS_PER_GROUP:
        raise ApiError(
            400, f"{where}: `hooks` must be a list of at most {MAX_HOOKS_PER_GROUP} hooks."
        )
    for index, hook in enumerate(hooks):
        _clean_hook(hook, f"{where}.hooks[{index}]")
    return group


def _clean_groups(value: Any) -> list[dict[str, Any]]:
    """The groups of one event as they will be stored; anything dispatch would skip is refused."""
    if not isinstance(value, list) or len(value) > MAX_GROUPS:
        raise ApiError(400, f"`groups` must be a list of at most {MAX_GROUPS} groups.")
    groups = [_clean_group(group, f"groups[{index}]") for index, group in enumerate(value)]
    try:
        size = len(json.dumps(groups, allow_nan=False))
    except ValueError as error:
        raise ApiError(400, "`groups` holds a number JSON cannot store.") from error
    if size > MAX_EVENT_BYTES:
        raise ApiError(413, "These hooks are too large to store from here.")
    return groups


def _editable_scope(body: dict[str, Any]) -> str:
    scope = body.get("scope")
    if scope == "managed":
        raise ApiError(403, "Managed settings are read-only here.")
    if not isinstance(scope, str) or scope not in SCOPES:
        raise ApiError(400, f"`scope` must be one of: {', '.join(SCOPES)}.")
    return scope


# -- writing ------------------------------------------------------------------------


def _edit(path: Path, change: Callable[[dict[str, Any]], Any]) -> None:
    """Apply ``change`` to a settings file; a file that cannot be edited safely is a conflict."""
    try:
        update_object(path, change)
    except SettingsFileError as error:
        raise ApiError(409, str(error)) from error
    except Timeout as error:
        raise ApiError(409, f"{path} is being written by another process; try again.") from error


def _stored_hooks(data: dict[str, Any]) -> dict[str, Any]:
    hooks = data.get("hooks")
    if hooks is None:
        return {}
    if not isinstance(hooks, dict):
        raise ApiError(409, "`hooks` in this file is not an object; repair the file first.")
    return hooks


def _replace_event(
    scope: str, cwd: str, event: str, groups: list[dict[str, Any]]
) -> dict[str, Any]:
    from koder_agent.harness.hooks.runtime import HOOK_EVENTS

    # Removing is allowed for any name, so a misspelt event can be cleaned up.
    if groups and event not in HOOK_EVENTS:
        raise ApiError(400, f"Unknown hook event: {event}. Event names are case-sensitive.")

    def change(data: dict[str, Any]) -> None:
        hooks = _stored_hooks(data)
        if groups:
            hooks[event] = groups
        else:
            hooks.pop(event, None)
        if hooks:
            data["hooks"] = hooks
        else:
            data.pop("hooks", None)

    _edit(settings_file(scope, cwd), change)
    return _describe(cwd)


def _set_disabled(scope: str, cwd: str, value: bool) -> dict[str, Any]:
    def change(data: dict[str, Any]) -> None:
        if value:
            data["disableAllHooks"] = True
        else:
            data.pop("disableAllHooks", None)

    _edit(settings_file(scope, cwd), change)
    return _describe(cwd)


def _approve(cwd: str, digest: str) -> dict[str, Any]:
    """Approve the project's hooks if they are still the ones that were reviewed."""
    from koder_agent.harness.hooks.project_approval import (
        HookApprovalStorageError,
        approve_project_hooks,
    )

    sources = _project_sources(cwd)
    state = _approval(cwd, sources)
    if not state["required"]:
        raise ApiError(409, "This project has no hooks to approve.")
    if digest != state["digest"]:
        raise ApiError(409, "The project's hooks changed after they were shown; review them again.")
    try:
        approve_project_hooks(Path(cwd), sources, expected_digest=digest)
    except HookApprovalStorageError as error:
        raise ApiError(500, str(error)) from error
    return _describe(cwd)


def _revoke(cwd: str) -> dict[str, Any]:
    from koder_agent.harness.hooks.project_approval import (
        HookApprovalStorageError,
        revoke_project_hooks,
    )

    try:
        revoke_project_hooks(Path(cwd))
    except HookApprovalStorageError as error:
        raise ApiError(500, str(error)) from error
    return _describe(cwd)


# -- handlers -----------------------------------------------------------------------


async def get_hooks(request: web.Request) -> web.Response:
    return json_response(await blocking(_describe, project_directory(request)))


async def put_hooks(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = _editable_scope(body)
    cwd = project_directory(request, body.get("cwd"))
    event = text_field(body, "event", limit=MAX_EVENT_CHARS)
    groups = _clean_groups(body.get("groups"))
    return json_response(await blocking(_replace_event, scope, cwd, event, groups))


async def patch_disabled(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = _editable_scope(body)
    cwd = project_directory(request, body.get("cwd"))
    value = body.get("value")
    if not isinstance(value, bool):
        raise ApiError(400, "`value` must be true or false.")
    return json_response(await blocking(_set_disabled, scope, cwd, value))


async def post_approval(request: web.Request) -> web.Response:
    body = await read_json(request)
    cwd = project_directory(request, body.get("cwd"))
    digest = body.get("digest")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ApiError(400, "`digest` must be the full SHA-256 of the hooks that were reviewed.")
    return json_response(await blocking(_approve, cwd, digest))


async def delete_approval(request: web.Request) -> web.Response:
    return json_response(await blocking(_revoke, project_directory(request)))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/hooks", get_hooks)
    routes.add_put("/api/hooks", put_hooks)
    routes.add_patch("/api/hooks/disabled", patch_disabled)
    routes.add_post("/api/hooks/approval", post_approval)
    routes.add_delete("/api/hooks/approval", delete_approval)
