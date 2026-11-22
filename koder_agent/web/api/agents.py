"""Agent definitions: what the runtime loads for a project, and the files a person may edit.

The list is ``get_agent_definitions`` for that project, so precedence between
built-in, plugin, user and project definitions and the ``Agent(name)`` deny
rules are the runtime's. A definition in the user or project ``agents``
directory is one Markdown file (frontmatter, then the system prompt) and may be
created, replaced or deleted here; built-in and plugin agents are read-only.

The default agent (``agent``) and the deny rules (``permissions.deny``) are
keys of ``settings.json``. The runtime reads them from one file only, the
nearest ``.koder/settings.json`` at or above the project, so every answer says
which file that is. A session whose default agent cannot be resolved does not
start, so changes that would leave it unresolved are refused.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from aiohttp import web

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field
from ..jsonfile import SettingsFileError, delete_path, set_path, settings_file, update_object
from .plugins import PluginFile, clip, exclusive, plugin_files
from .skills import (
    MAX_TEXT,
    SCOPES,
    create_definition,
    editable_scope,
    lies_in,
    one_line,
    read_definition,
    render_definition,
    replace_definition,
    shown_source,
)

NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?")
MAX_TOOLS = 100
_SOURCES = {
    "built-in": "builtin",
    "plugin": "plugin",
    "userSettings": "user",
    "projectSettings": "project",
    "flagSettings": "cli",
}


# -- discovery ---------------------------------------------------------------------


@dataclass(frozen=True)
class _Found:
    """One agent definition: the loader's record, where its text is and whether it is kept."""

    agent: Any
    path: Path | None
    file: PluginFile | None
    scope: str | None
    # Precedence keeps this definition for its name; a deny rule may still switch it off.
    chosen: bool

    @property
    def identity(self) -> str:
        if self.path is not None:
            return os.path.realpath(self.path)
        return f"{self.agent.source}:{self.agent.agent_type}"


@dataclass(frozen=True)
class _Loaded:
    """Everything the runtime read for one project."""

    found: list[_Found]
    denied: frozenset[str]
    failed: list[dict[str, str]]
    default_name: str | None
    # The definition a session starts as; ``None`` with a name set means it would not start.
    default_agent: Any | None

    def named(self, name: str) -> list[_Found]:
        return [item for item in self.found if item.agent.agent_type == name]

    def is_default(self, item: _Found) -> bool:
        if self.default_name is None or not item.chosen:
            return False
        if self.default_agent is not None:
            return item.agent is self.default_agent
        return item.agent.agent_type == self.default_name


def _directories(cwd: str) -> dict[str, Path]:
    from koder_agent.harness.paths import project_agents_dir, user_agents_dir

    return {"user": user_agents_dir(), "project": project_agents_dir(cwd)}


def _found(
    agent: Any, directories: dict[str, Path], files: dict[str, PluginFile], chosen: bool
) -> _Found:
    if agent.source == "plugin":
        # The loader read a private copy that is gone by now; the plugin holds the file.
        file = files.get(agent.agent_type)
        return _Found(agent, file.path if file else None, file, None, chosen)
    path = Path(agent.source_path) if agent.source_path else None
    scope = next((name for name in SCOPES if path and lies_in(path, directories[name])), None)
    return _Found(agent, path, None, scope, chosen)


def _load(cwd: str) -> _Loaded:
    """What the runtime loads for ``cwd``, one entry per definition file.

    A user directory above the project is read once as user and once as
    project definitions; the entry kept for such a file is the one precedence
    chose, so its source says how the runtime treats it.
    """
    from koder_agent.harness.agents.definitions import (
        get_active_agents_from_list,
        get_agent_definitions,
        get_configured_agent_name,
        resolve_agent_definition,
    )

    with exclusive():  # Loading opens the plugin root.
        result = get_agent_definitions(cwd=cwd)
        files = plugin_files("agents")
    directories = _directories(cwd)
    kept = {id(agent) for agent in get_active_agents_from_list(result.all_agents)}
    entries: dict[str, _Found] = {}
    for agent in result.all_agents:
        found = _found(agent, directories, files, id(agent) in kept)
        previous = entries.get(found.identity)
        if previous is None or found.chosen or not previous.chosen:
            entries[found.identity] = found
    name = get_configured_agent_name(cwd)
    return _Loaded(
        found=sorted(
            entries.values(), key=lambda item: (item.agent.agent_type.lower(), not item.chosen)
        ),
        denied=frozenset(result.denied_names),
        failed=list(result.failed_files or []),
        default_name=name,
        default_agent=resolve_agent_definition(name, result) if name else None,
    )


def _names(values: Any) -> list[str] | None:
    return None if values is None else [clip(value, 200) for value in list(values)[:MAX_TOOLS]]


def _servers(declared: Any) -> list[str] | None:
    """Names of the MCP servers an agent declares; their commands and credentials stay put."""
    if not declared:
        return None
    names: list[str] = []
    for item in declared:
        if isinstance(item, dict):
            names.extend(str(name) for name in item)
        else:
            names.append(str(item))
    return _names(names)


def _sandbox(value: Any) -> bool | str | None:
    """``True``/``False`` as written, ``custom`` for a settings object, ``None`` when inherited."""
    return "custom" if isinstance(value, dict) else value


def _public(loaded: _Loaded, item: _Found) -> dict[str, Any]:
    agent = item.agent
    winner = None
    if not item.chosen:
        winner = next((other for other in loaded.named(agent.agent_type) if other.chosen), None)
    return {
        "name": agent.agent_type,
        "description": clip(agent.when_to_use),
        "source": _SOURCES.get(agent.source, agent.source),
        "plugin": agent.plugin,
        "path": str(item.path) if item.path else None,
        "scope": item.scope,
        "shadowed": not item.chosen,
        "shadowed_by": (
            {
                "source": _SOURCES.get(winner.agent.source, winner.agent.source),
                "path": str(winner.path) if winner.path else None,
            }
            if winner
            else None
        ),
        "denied": agent.agent_type in loaded.denied,
        "default": loaded.is_default(item),
        "tools": _names(agent.tools),
        "disallowed_tools": _names(agent.disallowed_tools),
        "model": agent.model,
        "permission_mode": agent.permission_mode,
        "max_turns": agent.max_turns,
        "background": agent.background,
        "memory": agent.memory,
        "isolation": agent.isolation,
        "effort": agent.effort,
        "color": agent.color,
        "skills": _names(agent.skills),
        "handoffs": _names(agent.handoffs),
        "agent_tools": dict(list(agent.agent_tools.items())[:MAX_TOOLS])
        if agent.agent_tools
        else None,
        "sandbox": _sandbox(agent.sandbox),
        "mcp_servers": _servers(agent.mcp_servers),
        # Events only: what a hook runs, and with which headers, stays in the file.
        "hooks": _names(sorted(str(event) for event in agent.hooks)) if agent.hooks else None,
    }


# -- the settings file in effect ---------------------------------------------------


def _settings_walk(cwd: str) -> Iterator[Path]:
    """The settings files the runtime tries for agent settings, nearest first.

    The walk of ``load_agent_settings``: up from the project, ending at the
    home directory, a repository root or the filesystem root.
    """
    from koder_agent.harness.paths import settings_path

    current = Path(cwd).resolve()
    home = Path.home().resolve()
    while True:
        yield settings_path(current)
        if current == home or current.parent == current or (current / ".git").exists():
            return
        current = current.parent


def _settings_in_effect(cwd: str) -> tuple[Path | None, bool]:
    """The one file whose ``agent`` and deny rules the runtime uses, and whether it is damaged.

    The runtime takes the nearest file that holds a JSON object. A file that
    is not JSON ends its search with nothing in effect.
    """
    for candidate in _settings_walk(cwd):
        if not candidate.exists():
            continue
        try:
            held = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return candidate, True
        if isinstance(held, dict):
            return candidate, False
    return None, False


def _settings_view(cwd: str) -> dict[str, Any]:
    """Which file is in effect, and whether a write to each editable scope would be read.

    A scope's file is read for this project when no nearer file is in effect:
    the project's own file always is, the user's only when the walk reaches the
    home directory and finds nothing before it.
    """
    in_effect, damaged = _settings_in_effect(cwd)
    walk = [os.path.realpath(path) for path in _settings_walk(cwd)]
    effective = os.path.realpath(in_effect) if in_effect else None
    files = {scope: settings_file(scope, cwd) for scope in SCOPES}

    def read(path: Path) -> bool:
        real = os.path.realpath(path)
        return real in walk and (effective is None or walk.index(real) <= walk.index(effective))

    return {
        "path": str(in_effect) if in_effect else None,
        "damaged": damaged,
        "scope": next(
            (scope for scope, path in files.items() if os.path.realpath(path) == effective), None
        ),
        "scopes": {scope: {"path": str(path), "read": read(path)} for scope, path in files.items()},
    }


def _default_view(loaded: _Loaded) -> dict[str, Any] | None:
    if loaded.default_name is None:
        return None
    return {"name": loaded.default_name, "resolves": loaded.default_agent is not None}


def _list(cwd: str) -> dict[str, Any]:
    loaded = _load(cwd)
    return {
        "agents": [_public(loaded, item) for item in loaded.found],
        "default": _default_view(loaded),
        "settings": _settings_view(cwd),
        "directories": {scope: str(path) for scope, path in _directories(cwd).items()},
        "errors": [
            {"path": str(item.get("path", "")), "error": clip(one_line(str(item.get("error", ""))))}
            for item in loaded.failed[:MAX_TOOLS]
        ],
    }


def _show(cwd: str, name: str, path: str | None) -> dict[str, Any]:
    """The definition called ``name``: the one at ``path``, else the one precedence keeps."""
    from koder_agent.harness.agents.definitions import FRONTMATTER_RE

    loaded = _load(cwd)
    named = loaded.named(name)
    if path:
        named = [item for item in named if item.path is not None and str(item.path) == path]
    else:
        named = [item for item in named if item.chosen]
    if not named:
        raise ApiError(404, f"No agent named `{name}`.")
    item = named[0]
    if item.agent.source == "built-in":
        # A built-in agent has no file: its system prompt is what there is to read.
        shown = {"text": item.agent.system_prompt, "format": "prompt", "masked": False}
    else:
        text, masked = shown_source(_text(item), FRONTMATTER_RE)
        shown = {"text": text, "format": "markdown", "masked": masked}
    return {"agent": _public(loaded, item), **shown}


def _text(item: _Found) -> str:
    if item.file is not None:
        with item.file.opened() as handle:
            return read_definition(handle, name=item.file.path)
    if item.path is None:
        raise ApiError(404, f"`{item.agent.agent_type}` has no file to show.")
    return read_definition(item.path)


# -- definition files --------------------------------------------------------------


def _editable(loaded: _Loaded, cwd: str, scope: str, name: str) -> Path:
    """The file of the agent ``name`` kept in the directory of ``scope``."""
    named = loaded.named(name)
    kept = [item for item in named if item.scope == scope and item.path is not None]
    if kept:
        return next((item for item in kept if item.chosen), kept[-1]).path
    if not named:
        raise ApiError(404, f"No agent named `{name}`.")
    source = _SOURCES.get(named[0].agent.source, named[0].agent.source)
    raise ApiError(
        403,
        f"`{name}` is a {source} agent, not a file in {_directories(cwd)[scope]}; "
        "it cannot be changed here.",
    )


def _read_back(text: str, name: str) -> None:
    """Refuse text the loader would not read back as the agent ``name``."""
    from koder_agent.harness.agents.definitions import parse_agent_markdown_file

    with tempfile.TemporaryDirectory(prefix="koder-agent-check-") as scratch:
        candidate = Path(scratch) / "definition.md"
        candidate.write_text(text, encoding="utf-8")
        try:
            agent = parse_agent_markdown_file(
                candidate, base_dir=Path(scratch), source="userSettings"
            )
        except Exception as error:  # The loader skips a file on any failure; so does a save.
            reason = clip(one_line(str(error)), 400)
            raise ApiError(400, f"The loader cannot read this text: {reason}") from error
    if agent is None:
        raise ApiError(
            400,
            "The loader reads no agent from this text: its frontmatter needs "
            "`name` and `description`.",
        )
    if agent.agent_type != name:
        raise ApiError(
            400,
            f"The text names the agent `{agent.agent_type}`. It must stay `{name}`; "
            "create a new agent to rename it.",
        )


def _create(cwd: str, scope: str, fields: dict[str, Any], prompt: str) -> dict[str, Any]:
    name = fields["name"]
    directory = _directories(cwd)[scope]
    target = directory / f"{name}.md"
    taken = any(item.scope == scope for item in _load(cwd).named(name))
    if taken or os.path.lexists(target):
        raise ApiError(409, f"An agent named `{name}` already exists in {directory}.")
    text = render_definition(fields, prompt)
    _read_back(text, name)
    create_definition(target, text)
    return {"name": name, "scope": scope, "path": str(target)}


def _replace(cwd: str, scope: str, name: str, text: str) -> dict[str, Any]:
    path = _editable(_load(cwd), cwd, scope, name)
    _read_back(text, name)
    replace_definition(path, text)
    return {"name": name, "scope": scope, "path": str(path)}


def _delete(cwd: str, scope: str, name: str) -> dict[str, Any]:
    loaded = _load(cwd)
    path = _editable(loaded, cwd, scope, name)
    if name == loaded.default_name and len(loaded.named(name)) == 1:
        raise ApiError(
            409,
            f"`{name}` is the default agent for this project, and sessions would no longer "
            "start. Choose another default first.",
        )
    try:
        path.unlink()
    except OSError as error:
        raise ApiError(409, f"Could not delete {path}: {error}") from error
    return {"name": name, "scope": scope, "path": str(path)}


# -- settings.json -----------------------------------------------------------------


def _edit_settings(scope: str, cwd: str, change: Callable[[dict[str, Any]], Any]) -> None:
    try:
        update_object(settings_file(scope, cwd), change)
    except (SettingsFileError, OSError) as error:
        raise ApiError(409, str(error)) from error


def _set_default(cwd: str, scope: str, name: str | None) -> dict[str, Any]:
    from koder_agent.harness.agents.definitions import (
        get_agent_definitions,
        resolve_agent_definition,
    )

    if name is not None:
        with exclusive():
            definitions = get_agent_definitions(cwd=cwd)
        if resolve_agent_definition(name, definitions) is None:
            raise ApiError(
                400,
                f"`{name}` cannot be the default: no agent of that name can be started "
                "in this project.",
            )

    def change(data: dict[str, Any]) -> None:
        if name is None:
            data.pop("agent", None)
        else:
            data["agent"] = name

    _edit_settings(scope, cwd, change)
    return {"default": _default_view(_load(cwd)), "settings": _settings_view(cwd)}


def _denies(rule: Any, name: str) -> bool:
    """Whether a deny rule switches off the agent ``name``, read as the runtime reads it."""
    if not isinstance(rule, str):
        return False
    text = rule.strip()
    return text.startswith("Agent(") and text.endswith(")") and text[6:-1].strip() == name


def _deny_rules(data: dict[str, Any], path: Path) -> list[Any]:
    """The ``permissions.deny`` list of a settings object; refused when it has another shape."""
    permissions = data.get("permissions")
    if permissions is None:
        return []
    if not isinstance(permissions, dict):
        raise SettingsFileError(f"{path}: `permissions` must be an object.")
    rules = permissions.get("deny")
    if rules is None:
        return []
    if not isinstance(rules, list):
        raise SettingsFileError(f"{path}: `permissions.deny` must be a list.")
    return list(rules)


def _set_denied(cwd: str, scope: str, name: str, denied: bool) -> dict[str, Any]:
    from koder_agent.harness.agents.definitions import get_denied_agent_names

    if denied:
        loaded = _load(cwd)
        if not loaded.named(name):
            raise ApiError(404, f"No agent named `{name}`.")
        if name == loaded.default_name:
            raise ApiError(
                409,
                f"`{name}` is the default agent for this project, and sessions would no "
                "longer start. Choose another default first.",
            )
    path = settings_file(scope, cwd)

    def change(data: dict[str, Any]) -> None:
        rules = _deny_rules(data, path)
        if denied == any(_denies(rule, name) for rule in rules):
            return
        if denied:
            rules.append(f"Agent({name})")
        else:
            rules = [rule for rule in rules if not _denies(rule, name)]
        if rules:
            set_path(data, "permissions.deny", rules)
        else:
            delete_path(data, "permissions.deny")

    _edit_settings(scope, cwd, change)
    return {
        "name": name,
        "denied": name in get_denied_agent_names(cwd),
        "settings": _settings_view(cwd),
    }


# -- handlers ----------------------------------------------------------------------


def _agent_name(request: web.Request) -> str:
    name = request.match_info["name"]
    if not name.strip() or len(name) > 200:
        raise ApiError(400, "That is not an agent name.")
    return name


def _tools(value: Any) -> list[str]:
    """The ``tools`` of a new agent: a list of short names; empty means every tool."""
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_TOOLS:
        raise ApiError(400, f"`tools` must be a list of at most {MAX_TOOLS} names.")
    if not all(isinstance(item, str) and len(item) <= 200 for item in value):
        raise ApiError(400, "Every entry of `tools` must be a short string.")
    return [name for name in (one_line(item) for item in value) if name]


def _new_agent(body: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The frontmatter and system prompt of the agent a request asks for."""
    name = text_field(body, "name", limit=200)
    if not NAME.fullmatch(name):
        raise ApiError(
            400,
            "An agent name has at most 64 letters, digits, dots, hyphens and underscores, "
            "and starts and ends with a letter or a digit.",
        )
    fields: dict[str, Any] = {
        "name": name,
        "description": one_line(text_field(body, "description")),
    }
    prompt = text_field(body, "prompt", limit=MAX_TEXT).strip()
    if not fields["description"] or not prompt:
        raise ApiError(400, "`description` and `prompt` are required.")
    tools = _tools(body.get("tools"))
    if tools:
        fields["tools"] = tools
    model = one_line(text_field(body, "model", required=False, limit=200))
    if model:
        fields["model"] = model
    return fields, prompt


async def list_agents(request: web.Request) -> web.Response:
    return json_response(await blocking(_list, project_directory(request)))


async def get_agent(request: web.Request) -> web.Response:
    cwd = project_directory(request)
    path = request.query.get("path")
    return json_response(await blocking(_show, cwd, _agent_name(request), path))


async def create_agent(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = editable_scope(body.get("scope"))
    cwd = project_directory(request, body.get("cwd"))
    fields, prompt = _new_agent(body)
    return json_response(await blocking(_create, cwd, scope, fields, prompt), status=201)


async def replace_agent(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = editable_scope(body.get("scope"))
    cwd = project_directory(request, body.get("cwd"))
    text = text_field(body, "text", limit=MAX_TEXT)
    return json_response(await blocking(_replace, cwd, scope, _agent_name(request), text))


async def delete_agent(request: web.Request) -> web.Response:
    scope = editable_scope(request.query.get("scope"))
    cwd = project_directory(request)
    return json_response(await blocking(_delete, cwd, scope, _agent_name(request)))


async def set_default_agent(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = editable_scope(body.get("scope"))
    cwd = project_directory(request, body.get("cwd"))
    if "name" not in body:
        raise ApiError(400, "`name` is required; `null` clears the default agent.")
    name = None if body["name"] is None else text_field(body, "name", limit=200)
    return json_response(await blocking(_set_default, cwd, scope, name))


async def set_agent_denied(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = editable_scope(body.get("scope"))
    cwd = project_directory(request, body.get("cwd"))
    denied = body.get("denied")
    if not isinstance(denied, bool):
        raise ApiError(400, "`denied` must be true or false.")
    return json_response(await blocking(_set_denied, cwd, scope, _agent_name(request), denied))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/agents", list_agents)
    routes.add_post("/api/agents", create_agent)
    routes.add_patch("/api/agents/default", set_default_agent)
    routes.add_patch("/api/agents/{name}/denied", set_agent_denied)
    routes.add_get("/api/agents/{name}", get_agent)
    routes.add_put("/api/agents/{name}", replace_agent)
    routes.add_delete("/api/agents/{name}", delete_agent)
