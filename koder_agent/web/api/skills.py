"""Skills: what the runtime discovers for a project, and the files a person may edit.

The list is the runtime's own discovery (``discover_merged_skills``), so it is
what a session in that project loads, with the same precedence. The user and
project directories named in ``config.yaml`` are the two editable scopes. A
skill created here is one Markdown file with YAML frontmatter, the flat format
the loader reads. Bundled and plugin skills are shown and never written.

The helpers for Markdown definition files are shared with the agents area.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from aiohttp import web

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field
from .plugins import PluginFile, clip, exclusive, plugin_files

SCOPES = ("user", "project")
# Characters accepted for one definition, and bytes of a file that are shown.
MAX_TEXT = 256 * 1024
MAX_FILE = 1024 * 1024
LIST_LIMIT = 1000
MASK = "••••••"

_SECRET_KEY = re.compile(r"(?i)(api[_-]?key|token|secret|password|passwd|authorization)$")
# Mappings whose values are credentials whatever their names are.
_CREDENTIAL_MAPS = frozenset({"env", "env_vars", "headers"})


# -- Markdown definition files (shared with the agents area) -----------------------


def editable_scope(value: Any) -> str:
    """``value`` as one of the two scopes whose files may be written."""
    if value not in SCOPES:
        raise ApiError(400, "`scope` must be `user` or `project`.")
    return value


def one_line(text: str) -> str:
    """``text`` with every run of whitespace, line breaks included, as one space."""
    return " ".join(text.split())


def lies_in(path: str | Path, directory: str | Path) -> bool:
    """Whether the file really is under ``directory`` once every link is followed."""
    return Path(os.path.realpath(path)).is_relative_to(os.path.realpath(directory))


def read_definition(path: Path, *, name: Path | None = None) -> str:
    """The text of a definition file; ``name`` is the path to show when ``path`` is a handle."""
    shown = name or path
    try:
        if path.stat().st_size > MAX_FILE:
            raise ApiError(413, f"{shown} is too large to show.")
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ApiError(404, f"{shown} no longer exists.") from error
    except (OSError, UnicodeDecodeError) as error:
        raise ApiError(409, f"Could not read {shown}: {error}") from error


def create_definition(path: Path, text: str) -> None:
    """Write a new definition file; one that appeared meanwhile is never replaced."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "x", encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError as error:
        raise ApiError(409, f"{path} already exists.") from error
    except OSError as error:
        raise ApiError(409, f"Could not write {path}: {error}") from error


def replace_definition(path: Path, text: str) -> None:
    """Publish ``text`` as the whole file, atomically and with the file's mode kept."""
    from koder_agent.utils.atomic_file import write_text_atomic

    try:
        write_text_atomic(path, text)
    except OSError as error:
        raise ApiError(409, f"Could not write {path}: {error}") from error


def render_definition(fields: dict[str, Any], body: str) -> str:
    """A Markdown definition: ``fields`` as YAML frontmatter, then ``body``."""
    front = yaml.safe_dump(fields, sort_keys=False, allow_unicode=True, width=10_000)
    return f"---\n{front}---\n\n{body.strip()}\n"


def _masked(value: Any, *, key: str = "", hide: bool = False) -> tuple[Any, bool]:
    """``value`` with credentials replaced by a mask, and whether any were found."""
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        found = False
        for name, item in value.items():
            result[name], hit = _masked(
                item, key=str(name), hide=hide or str(name) in _CREDENTIAL_MAPS
            )
            found = found or hit
        return result, found
    if isinstance(value, list):
        items = [_masked(item, key=key, hide=hide) for item in value]
        return [item for item, _hit in items], any(hit for _item, hit in items)
    secret = hide or bool(_SECRET_KEY.search(key))
    if (
        secret
        and isinstance(value, (str, int, float))
        and not isinstance(value, bool)
        and value != ""
    ):
        return MASK, True
    return value, False


def shown_source(text: str, frontmatter: re.Pattern[str]) -> tuple[str, bool]:
    """``text`` as it may leave the gateway, and whether credentials were hidden.

    A definition's frontmatter can carry credentials: the environment and
    headers of an inline MCP server or an HTTP hook, an OAuth client secret.
    When it does, the frontmatter is rewritten with those values masked, so the
    result is for reading only. Text without credentials comes back as written.
    """
    match = frontmatter.match(text.lstrip("\ufeff"))
    if match is None:
        return text, False
    try:
        fields = yaml.safe_load(match.group("yaml"))
    except yaml.YAMLError:
        return text, False
    masked, found = _masked(fields)
    if not found:
        return text, False
    front = yaml.safe_dump(masked, sort_keys=False, allow_unicode=True, width=10_000)
    return f"---\n{front}---\n{match.group('body')}", True


# -- where skills live -------------------------------------------------------------


@dataclass(frozen=True)
class _Places:
    """Where ``config.yaml`` puts skills for one project."""

    enabled: bool
    user: Path
    project: Path

    def of(self, scope: str) -> Path:
        return self.user if scope == "user" else self.project

    def scope_of(self, path: Path | None) -> str | None:
        """The editable scope whose directory really holds ``path``."""
        if path is None:
            return None
        return next((scope for scope in SCOPES if lies_in(path, self.of(scope))), None)


def _place(value: Any, cwd: str) -> Path:
    """A configured directory; a relative one starts at the project, as in a session."""
    path = Path(os.path.expanduser(str(value)))
    return (path if path.is_absolute() else Path(cwd) / path).resolve()


def _places(cwd: str) -> _Places:
    from koder_agent.config import get_config

    try:
        skills = get_config().skills
    except (yaml.YAMLError, ValueError, TypeError) as failure:
        reason = clip(one_line(str(failure)), 400)
        raise ApiError(409, f"config.yaml is not valid; repair the file first ({reason}).") from (
            failure
        )
    return _Places(
        enabled=bool(skills.enabled),
        user=_place(skills.user_skills_dir, cwd),
        project=_place(skills.project_skills_dir, cwd),
    )


# -- discovery ---------------------------------------------------------------------


@dataclass(frozen=True)
class _Found:
    """One skill definition: the loader's record, where its text is and what hides it."""

    skill: Any
    path: Path | None
    file: PluginFile | None
    scope: str | None
    hidden_by: _Found | None = None

    @property
    def identity(self) -> str:
        if self.path is not None:
            return os.path.realpath(self.path)
        return f"{self.skill.source}:{self.skill.name}"


def _file_of(skill: Any) -> Path | None:
    """The file a skill was read from; a bundled one is ``<name>.md`` in its directory."""
    if skill.skill_path is not None:
        return Path(skill.skill_path)
    if skill.source == "bundled" and skill.base_dir is not None:
        return Path(skill.base_dir) / f"{skill.name}.md"
    return None


def _found(
    skill: Any, places: _Places, files: dict[str, PluginFile], hidden_by: _Found | None = None
) -> _Found:
    if skill.source == "plugin":
        # The loader read a private copy that is gone by now; the plugin holds the file.
        file = files.get(skill.name)
        return _Found(skill, file.path if file else None, file, None, hidden_by)
    path = _file_of(skill)
    scope = None if skill.source == "bundled" else places.scope_of(path)
    return _Found(skill, path, None, scope, hidden_by)


def _discover(cwd: str) -> tuple[_Places, list[_Found]]:
    """What the runtime loads for ``cwd``, then the definitions one of those hides.

    Precedence is never decided here: a bundled, user or project definition is
    hidden exactly when the runtime kept another file for its name.
    """
    from koder_agent.harness.skills.bundled import get_bundled_skills
    from koder_agent.tools.skill import SkillLoader, discover_merged_skills

    places = _places(cwd)
    with exclusive():  # Discovery opens the plugin root.
        merged = discover_merged_skills(cwd=cwd, user_dir=places.user, project_dir=places.project)
        files = plugin_files("skills")
    winners = {name: _found(skill, places, files) for name, skill in merged.items()}
    found = list(winners.values())
    seen = {item.identity for item in found}
    candidates = [
        *get_bundled_skills().values(),
        *SkillLoader(places.user).discover_skills(source="user"),
        *SkillLoader(places.project).discover_skills(source="project"),
    ]
    for skill in candidates:
        winner = winners.get(skill.name)
        hidden = _found(skill, places, files, winner)
        if winner is None or hidden.identity in seen:
            continue
        seen.add(hidden.identity)
        found.append(hidden)
    return places, found


def _names(values: Any) -> list[str] | None:
    return None if values is None else [clip(value, 200) for value in list(values)[:100]]


def _public(found: _Found) -> dict[str, Any]:
    skill = found.skill
    winner = found.hidden_by
    return {
        "name": skill.name,
        "description": clip(skill.description),
        "source": skill.source,
        "plugin": skill.plugin_name,
        "path": str(found.path) if found.path else None,
        "scope": found.scope,
        "shadowed": winner is not None,
        "shadowed_by": (
            {"source": winner.skill.source, "path": str(winner.path) if winner.path else None}
            if winner
            else None
        ),
        "user_invocable": bool(skill.user_invocable),
        "disable_model_invocation": bool(skill.disable_model_invocation),
        "allowed_tools": _names(skill.allowed_tools),
        "argument_hint": clip(skill.argument_hint, 200) if skill.argument_hint else None,
        "model": skill.model,
        "effort": skill.effort,
        "context": skill.execution_context,
        "agent": skill.agent,
        "paths": _names(skill.paths),
        "shell": skill.shell,
        # Events only: what a hook runs, and with which headers, stays in the file.
        "hooks": _names(sorted(str(event) for event in skill.hooks)) if skill.hooks else None,
    }


def _list(cwd: str) -> dict[str, Any]:
    places, found = _discover(cwd)
    found.sort(key=lambda item: (item.skill.name.lower(), item.hidden_by is not None))
    return {
        "enabled": places.enabled,
        "directories": {"user": str(places.user), "project": str(places.project)},
        "skills": [_public(item) for item in found[:LIST_LIMIT]],
    }


def _text(found: _Found) -> str:
    if found.file is not None:
        with found.file.opened() as handle:
            return read_definition(handle, name=found.file.path)
    if found.path is None:
        raise ApiError(404, f"`{found.skill.name}` has no file to show.")
    return read_definition(found.path)


def _show(cwd: str, name: str, path: str | None) -> dict[str, Any]:
    """The definition called ``name``: the one at ``path``, else the one the runtime uses."""
    from koder_agent.tools.skill import SkillLoader

    _where, found = _discover(cwd)
    named = [item for item in found if item.skill.name == name]
    if path:
        named = [item for item in named if item.path is not None and str(item.path) == path]
    else:
        named = [item for item in named if item.hidden_by is None]
    if not named:
        raise ApiError(404, f"No skill named `{name}`.")
    text, masked = shown_source(_text(named[0]), SkillLoader.FRONTMATTER_RE)
    return {"skill": _public(named[0]), "text": text, "masked": masked}


# -- changes -----------------------------------------------------------------------


def _editable(cwd: str, scope: str, name: str) -> Path:
    """The file of the skill ``name`` kept in the directory of ``scope``."""
    from koder_agent.tools.skill import SkillLoader

    directory = _places(cwd).of(scope)
    for skill in SkillLoader(directory).discover_skills(source=scope):
        if skill.name != name or skill.skill_path is None:
            continue
        if not lies_in(skill.skill_path, directory):
            raise ApiError(
                403,
                f"{skill.skill_path} is a link that leaves {directory}; "
                "change the file it points to.",
            )
        return Path(skill.skill_path)
    _where, found = _discover(cwd)
    elsewhere = next((item for item in found if item.skill.name == name), None)
    if elsewhere is None:
        raise ApiError(404, f"No skill named `{name}`.")
    raise ApiError(
        403,
        f"`{name}` is a {elsewhere.skill.source} skill, not a file in {directory}; "
        "it cannot be changed here.",
    )


def _read_back(text: str, path: Path, scope: str, name: str) -> None:
    """Refuse text the loader would not read back as the skill ``name``."""
    from koder_agent.tools.skill import SkillLoader

    skill = SkillLoader(path.parent).parse_skill(
        text, skill_path=path, base_dir=path.parent, source=scope
    )
    if skill is None:
        raise ApiError(
            400,
            "The loader cannot read this text: the frontmatter between the `---` lines "
            "must be a YAML mapping.",
        )
    if skill.name != name:
        raise ApiError(
            400,
            f"The text names the skill `{skill.name}`. It must stay `{name}`; "
            "create a new skill to rename it.",
        )


def _create(cwd: str, scope: str, name: str, description: str, body: str) -> dict[str, Any]:
    from koder_agent.tools.skill import (
        MAX_DESCRIPTION_LENGTH,
        MAX_NAME_LENGTH,
        NAME_PATTERN,
        SkillLoader,
    )

    if len(name) > MAX_NAME_LENGTH or ":" in name or not NAME_PATTERN.fullmatch(name):
        raise ApiError(
            400,
            f"A skill name has at most {MAX_NAME_LENGTH} lowercase letters, digits, dots and "
            "hyphens, and starts and ends with a letter or a digit.",
        )
    if len(description) > MAX_DESCRIPTION_LENGTH:
        raise ApiError(400, f"A description has at most {MAX_DESCRIPTION_LENGTH} characters.")
    directory = _places(cwd).of(scope)
    target = directory / f"{name}.md"
    taken = {skill.name for skill in SkillLoader(directory).discover_skills(source=scope)}
    if name in taken or os.path.lexists(target):
        raise ApiError(409, f"A skill named `{name}` already exists in {directory}.")
    text = render_definition({"name": name, "description": description}, body)
    _read_back(text, target, scope, name)
    create_definition(target, text)
    return {"name": name, "scope": scope, "path": str(target)}


def _replace(cwd: str, scope: str, name: str, text: str) -> dict[str, Any]:
    path = _editable(cwd, scope, name)
    _read_back(text, path, scope, name)
    replace_definition(path, text)
    return {"name": name, "scope": scope, "path": str(path)}


def _delete(cwd: str, scope: str, name: str) -> dict[str, Any]:
    """Remove the skill's file; a folder it leaves empty goes with it, other files stay."""
    path = _editable(cwd, scope, name)
    try:
        path.unlink()
    except OSError as error:
        raise ApiError(409, f"Could not delete {path}: {error}") from error
    kept = None
    if path.name == "SKILL.md":
        try:
            path.parent.rmdir()
        except OSError:
            kept = str(path.parent)
    return {"name": name, "scope": scope, "path": str(path), "kept": kept}


# -- handlers ----------------------------------------------------------------------


async def list_skills(request: web.Request) -> web.Response:
    return json_response(await blocking(_list, project_directory(request)))


async def get_skill(request: web.Request) -> web.Response:
    cwd = project_directory(request)
    path = request.query.get("path")
    return json_response(await blocking(_show, cwd, request.match_info["name"], path))


async def create_skill(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = editable_scope(body.get("scope"))
    cwd = project_directory(request, body.get("cwd"))
    name = text_field(body, "name", limit=256)
    description = one_line(text_field(body, "description"))
    content = text_field(body, "body", limit=MAX_TEXT).strip()
    if not description or not content:
        raise ApiError(400, "`description` and `body` are required.")
    created = await blocking(_create, cwd, scope, name, description, content)
    return json_response(created, status=201)


async def replace_skill(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = editable_scope(body.get("scope"))
    cwd = project_directory(request, body.get("cwd"))
    text = text_field(body, "text", limit=MAX_TEXT)
    return json_response(await blocking(_replace, cwd, scope, request.match_info["name"], text))


async def delete_skill(request: web.Request) -> web.Response:
    scope = editable_scope(request.query.get("scope"))
    cwd = project_directory(request)
    return json_response(await blocking(_delete, cwd, scope, request.match_info["name"]))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/skills", list_skills)
    routes.add_post("/api/skills", create_skill)
    routes.add_get("/api/skills/{name}", get_skill)
    routes.add_put("/api/skills/{name}", replace_skill)
    routes.add_delete("/api/skills/{name}", delete_skill)
