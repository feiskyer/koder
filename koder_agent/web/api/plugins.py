"""Plugins and their marketplaces, through the services behind ``koder plugin``.

Koder keeps one plugin root for every project: a plugin's scope is a label
recorded when it is installed, and enabling or disabling one applies
everywhere. Listing, installing and removing go through
``PluginLifecycleService`` and ``MarketplaceStore``. The two commands that
report only by printing (install, validate) run as the command line runs them,
and what they print comes back as ``output``.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import threading
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

from aiohttp import web

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field

INSTALL_SCOPES = ("user", "project", "local")
INSTALL_TIMEOUT = 120.0
# A clone or a pull; the store stops its own git commands after 135 seconds.
FETCH_TIMEOUT = 180.0
BUSY_WAIT = 10.0
OUTPUT_LIMIT = 16_000
TEXT_LIMIT = 2_000
LIST_LIMIT = 200

# kind → (manifest attribute, default location, what it is), as the runtime resolves them.
_COMPONENTS = {
    "skills": ("skills", "skills", "directory"),
    "commands": ("commands", "commands", "directory"),
    "agents": ("agents", "agents", "directory"),
    "hooks": ("hooks", "hooks/hooks.json", "file"),
    "mcp": ("mcp_servers", ".mcp.json", "file"),
}
_USERINFO = re.compile(r"(?<=://)[^/\s@]+@")
# One plugin operation at a time in this process: opening the root rolls back a
# transaction it finds in progress, and captured output passes through `sys.stdout`.
_BUSY = threading.RLock()
_T = TypeVar("_T")


# -- shared with the skills and agents areas ---------------------------------------


@contextmanager
def exclusive() -> Iterator[None]:
    """Hold the plugin root for one operation; give up after a short wait."""
    if not _BUSY.acquire(timeout=BUSY_WAIT):
        raise ApiError(409, "Another plugin operation is still running. Try again shortly.")
    try:
        yield
    finally:
        _BUSY.release()


def clip(text: Any, limit: int = TEXT_LIMIT) -> str:
    """``text`` as a string of at most ``limit`` characters."""
    value = "" if text is None else str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def plugin_root() -> Path:
    """The one directory every session loads plugins from."""
    from koder_agent.harness.plugins.session_root import default_plugin_root

    return default_plugin_root()


@dataclass(frozen=True)
class PluginFile:
    """A definition file inside an installed plugin."""

    plugin: str
    directory: Path
    relative: str

    @property
    def path(self) -> Path:
        return self.directory.joinpath(*self.relative.split("/"))

    @contextmanager
    def opened(self) -> Iterator[Path]:
        """The file held open without following links, as the runtime opens plugin files."""
        from koder_agent.harness.plugins.path_safety import open_plugin_component

        try:
            with open_plugin_component(
                self.directory,
                self.relative,
                default=self.relative,
                field_name="definition",
                expect="file",
            ) as file:
                if file is None:
                    raise ApiError(404, f"{self.path} no longer exists.")
                yield file
        except (OSError, ValueError) as error:
            raise ApiError(409, f"Could not read {self.path}: {error}") from error


def plugin_files(kind: str) -> dict[str, PluginFile]:
    """Definition files of the enabled plugins, by the name the runtime gives each.

    ``kind`` is ``agents``, or ``skills`` for a plugin's skills and its
    commands, which the runtime loads as skills. A plugin that cannot be read
    contributes nothing, as in the runtime.
    """
    kinds = ("agents",) if kind == "agents" else ("skills", "commands")
    files: dict[str, PluginFile] = {}
    with exclusive():
        if not plugin_root().is_dir():
            return files
        try:
            lifecycle = _lifecycle()
            installed = lifecycle.installed_plugins()
        except (OSError, ValueError):
            return files
        for manifest, state in installed:
            if not state.enabled:
                continue
            directory = lifecycle.resolve_plugin_target(manifest.name)
            for component in kinds:
                try:
                    found = _definitions(directory, manifest, component)
                except (OSError, ValueError):
                    continue
                for name, relative in found.items():
                    files[name] = PluginFile(manifest.name, directory, relative)
    return files


# -- what a plugin contributes -----------------------------------------------------


def _lifecycle() -> Any:
    from koder_agent.harness.plugins.lifecycle import PluginLifecycleService

    return PluginLifecycleService(plugin_root())


def _store() -> Any:
    from koder_agent.harness.plugins.marketplace import MarketplaceStore

    return MarketplaceStore.default()


def _location(manifest: Any, kind: str) -> str:
    attribute, default, _expect = _COMPONENTS[kind]
    return getattr(manifest, attribute) or default


def _opened(stack: ExitStack, directory: Path, manifest: Any, kind: str) -> Path | None:
    """A plugin's component opened as the runtime opens it; ``None`` when it has none."""
    from koder_agent.harness.plugins.path_safety import open_plugin_component

    attribute, default, expect = _COMPONENTS[kind]
    return stack.enter_context(
        open_plugin_component(
            directory,
            getattr(manifest, attribute),
            default=default,
            field_name=kind,
            expect=expect,
        )
    )


def _skills_in(folder: Path, plugin: str, location: str) -> dict[str, str]:
    from koder_agent.tools.skill import SkillLoader

    return {
        skill.name: f"{location}/{skill.skill_path.relative_to(folder).as_posix()}"
        for skill in SkillLoader(folder).discover_skills(source="plugin", plugin_name=plugin)
        if skill.skill_path is not None
    }


def _agents_in(folder: Path, plugin: str, location: str) -> dict[str, str]:
    from koder_agent.harness.agents.definitions import _load_markdown_agents_from_dir

    agents, _failed = _load_markdown_agents_from_dir(folder, source="plugin", plugin_name=plugin)
    root = folder.resolve()
    return {
        agent.agent_type: f"{location}/{Path(agent.source_path).relative_to(root).as_posix()}"
        for agent in agents
        if agent.source_path
    }


def _definitions(directory: Path, manifest: Any, kind: str) -> dict[str, str]:
    """Names the runtime gives a plugin's ``kind`` definitions → their files inside it."""
    with ExitStack() as stack:
        folder = _opened(stack, directory, manifest, kind)
        if folder is None:
            return {}
        read = _agents_in if kind == "agents" else _skills_in
        return read(folder, manifest.name, _location(manifest, kind))


def _declared(directory: Path, manifest: Any, kind: str, key: str) -> Any:
    """The ``key`` entry of a plugin's JSON component; ``None`` when absent or damaged."""
    with ExitStack() as stack:
        file = _opened(stack, directory, manifest, kind)
        if file is None:
            return None
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except ValueError:
            return None
    return data.get(key) if isinstance(data, dict) else None


def _hook_events(declared: Any) -> list[str]:
    """Events for which a hooks file declares at least one hook."""
    if not isinstance(declared, dict):
        return []
    return [
        str(event)
        for event, groups in declared.items()
        if isinstance(groups, list)
        and any(
            isinstance(hook, dict)
            for group in groups
            if isinstance(group, dict) and isinstance(group.get("hooks"), list)
            for hook in group["hooks"]
        )
    ]


def _names(directory: Path, manifest: Any, kind: str) -> list[str]:
    """What a plugin adds of one kind: definition names, hooked events or MCP server names.

    Only names leave the plugin: the commands, environment and headers its
    hooks and servers declare stay on disk.
    """
    if kind == "hooks":
        return _hook_events(_declared(directory, manifest, kind, "hooks"))
    if kind == "mcp":
        servers = _declared(directory, manifest, kind, "mcpServers")
        return [str(name) for name in servers] if isinstance(servers, dict) else []
    return list(_definitions(directory, manifest, kind))


def _contributes(
    directory: Path, manifest: Any, errors: list[dict[str, str]]
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for kind in _COMPONENTS:
        try:
            found = _names(directory, manifest, kind)
        except (OSError, ValueError) as error:
            errors.append({"path": str(directory / _location(manifest, kind)), "error": str(error)})
            found = []
        result[kind] = {
            "count": len(found),
            "names": [clip(name, 200) for name in found[:LIST_LIMIT]],
        }
    return result


# -- listing -----------------------------------------------------------------------


def _without_credentials(text: str) -> str:
    """``text`` with the user and password of every URL in it removed."""
    return _USERINFO.sub("", text)


def _link(value: str) -> str:
    """A manifest's homepage when it is a web address; anything else is not offered as a link."""
    return clip(value, 500) if value.startswith(("https://", "http://")) else ""


def _plugin_entry(
    lifecycle: Any, manifest: Any, state: Any, errors: list[dict[str, str]]
) -> dict[str, Any]:
    directory = lifecycle.resolve_plugin_target(manifest.name)
    return {
        "name": manifest.name,
        "version": clip(manifest.version, 100),
        "description": clip(manifest.description),
        "author": clip(manifest.author, 200),
        "homepage": _link(manifest.homepage),
        "scope": clip(state.scope, 40),
        "enabled": bool(state.enabled),
        "installed_at": str(state.installed_at) or None,
        "marketplace": state.origin.marketplace if state.origin else None,
        "path": str(directory),
        "contributes": _contributes(directory, manifest, errors),
    }


def _installed(errors: list[dict[str, str]]) -> list[dict[str, Any]]:
    root = plugin_root()
    if not root.is_dir():
        return []
    try:
        lifecycle = _lifecycle()
        failures = lifecycle.manifest_errors()
        installed = lifecycle.installed_plugins()
    except (OSError, ValueError) as error:
        errors.append({"path": str(root), "error": str(error)})
        return []
    errors.extend({"path": str(path), "error": reason} for path, reason in failures)
    entries = [_plugin_entry(lifecycle, manifest, state, errors) for manifest, state in installed]
    return sorted(entries, key=lambda entry: entry["name"])


def _fetched_at(source: Any) -> str | None:
    """When a cloned marketplace was last fetched; a local directory is read in place.

    Git rewrites ``FETCH_HEAD`` on every fetch; a checkout that was only cloned
    has ``HEAD`` from the clone.
    """
    if source.source_type == "directory":
        return None
    for name in ("FETCH_HEAD", "HEAD"):
        try:
            modified = (Path(source.path) / ".git" / name).stat().st_mtime
        except OSError:
            continue
        return datetime.fromtimestamp(modified, timezone.utc).isoformat(timespec="seconds")
    return None


def _marketplace_entry(
    store: Any, source: Any, stored: dict[str, Any], installed: dict[str, str]
) -> dict[str, Any]:
    offered = store.discover_plugins(source.name)
    return {
        "name": source.name,
        "type": source.source_type,
        # A git address may carry a token; the address is shown, the token never.
        "source": _without_credentials(str(stored.get("raw_source") or source.path)),
        "path": source.path,
        "available": Path(source.path).is_dir(),
        "updated_at": _fetched_at(source),
        "plugin_count": len(offered),
        "plugins": [
            {
                "name": plugin.name,
                "version": clip(plugin.version, 100),
                "description": clip(plugin.description),
                "installed": plugin.name in installed,
                "installed_version": installed.get(plugin.name),
            }
            for plugin in offered[:LIST_LIMIT]
        ],
    }


def _marketplaces(installed: dict[str, str], errors: list[dict[str, str]]) -> list[dict[str, Any]]:
    store = _store()
    try:
        # The address a marketplace was added from is kept only in the stored entry.
        stored = store._load()
        return [
            _marketplace_entry(store, source, stored.get(source.name, {}), installed)
            for source in store.list_all()
        ]
    except (OSError, ValueError) as error:
        errors.append({"path": str(plugin_root() / "marketplaces.json"), "error": str(error)})
        return []


def _describe() -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    with exclusive():
        plugins = _installed(errors)
        versions = {plugin["name"]: plugin["version"] for plugin in plugins}
        marketplaces = _marketplaces(versions, errors)
    return {
        "root": str(plugin_root()),
        "plugins": plugins,
        "marketplaces": marketplaces,
        "errors": [
            {"path": item["path"], "error": clip(_without_credentials(item["error"]))}
            for item in errors[:LIST_LIMIT]
        ],
    }


# -- changes -----------------------------------------------------------------------


@contextmanager
def _operation() -> Iterator[None]:
    """One change to the plugin root: exclusive, with a service's refusal shown as written."""
    with exclusive():
        try:
            yield
        except (OSError, ValueError) as error:
            raise ApiError(409, _without_credentials(str(error))) from error


def _captured(handler: Callable[..., int], *arguments: Any) -> dict[str, Any]:
    """Run a command-line handler that reports by printing; return what it printed."""
    printed = io.StringIO()
    with redirect_stdout(printed):
        code = handler(*arguments)
    return {
        "ok": code == 0,
        "output": clip(_without_credentials(printed.getvalue().strip()), OUTPUT_LIMIT),
    }


def _local(text: str, cwd: str) -> Path:
    """``text`` as a path: ``~`` is the home directory, a relative path starts at the project."""
    path = Path(os.path.expanduser(text))
    return path if path.is_absolute() else Path(cwd) / path


def _install_reference(source: str, cwd: str) -> str:
    """``source`` as the install handler must receive it.

    The handler installs an existing directory as a path and looks anything
    else up in the marketplaces. A relative path is taken from the project,
    never from the directory the gateway happens to run in.
    """
    path = _local(source, cwd)
    if path.is_dir():
        return str(path)
    if Path(source).is_dir():
        raise ApiError(
            400,
            f"`{source}` is a directory where the gateway runs, not in this project. "
            "Give its absolute path, or `name@marketplace` for a marketplace plugin.",
        )
    return source


def _install(source: str, scope: str, cwd: str) -> dict[str, Any]:
    from koder_agent.harness.plugins.commands import _handle_install

    reference = _install_reference(source, cwd)
    with _operation():
        return _captured(_handle_install, _lifecycle(), reference, scope)


def _validate(path: str, cwd: str) -> dict[str, Any]:
    from koder_agent.harness.plugins.commands import _handle_validate

    directory = _local(path, cwd)
    if not directory.is_dir():
        raise ApiError(400, f"Not a directory: {directory}")
    with _operation():
        return _captured(_handle_validate, directory.resolve())


def _change(name: str, action: str) -> dict[str, Any]:
    """Enable, disable or uninstall the installed plugin ``name``."""
    with _operation():
        lifecycle = _lifecycle()
        try:
            directory = lifecycle.resolve_plugin_target(name)
        except ValueError as error:
            raise ApiError(400, str(error)) from error
        if not os.path.lexists(directory):
            raise ApiError(404, f"Plugin '{name}' is not installed.")
        result = getattr(lifecycle, action)(name)
    if not result.success:
        raise ApiError(409, result.message or f"Could not {action} '{name}'.")
    return {"ok": True, "output": result.message}


def _marketplace_reference(source: str, cwd: str) -> str:
    """``source`` as the store must receive it: a local directory as an absolute path."""
    from koder_agent.harness.plugins.marketplace import _parse_marketplace_input

    kind, _name, _resolved = _parse_marketplace_input(source)
    return str(_local(source, cwd)) if kind == "directory" else source


def _add_marketplace(source: str, cwd: str) -> dict[str, Any]:
    with _operation():
        added, message = _store().add(_marketplace_reference(source, cwd))
    if added is None:
        raise ApiError(400, _without_credentials(message))
    return {"ok": True, "output": message, "name": added.name}


def _update_marketplace(name: str) -> dict[str, Any]:
    """Fetch a cloned marketplace again; a local directory has nothing to fetch.

    The store has no update of its own: adding a registered source again
    returns early. Its checkout helper is what refreshes an existing clone
    (same origin, fast-forward only), so that is called on the stored entry.
    """
    from koder_agent.harness.plugins import marketplace

    with _operation():
        store = _store()
        source = store.get(name)
        if source is None:
            raise ApiError(404, f"Marketplace '{name}' not found.")
        if source.source_type not in ("github", "git"):
            return {
                "ok": True,
                "output": f"{source.name} is a local directory, read as it is: nothing to fetch.",
            }
        address = store._load().get(source.name, {}).get("raw_source")
        fetch = (
            marketplace._clone_github_repo
            if source.source_type == "github"
            else marketplace._clone_repository
        )
        if not isinstance(address, str) or not fetch(address, Path(source.path)):
            raise ApiError(
                502,
                f"Could not fetch marketplace '{source.name}'. Check the network, and that "
                "its checkout still follows the address it was added from.",
            )
    return {"ok": True, "output": f"Updated marketplace: {source.name}"}


def _remove_marketplace(name: str) -> dict[str, Any]:
    with _operation():
        removed = _store().remove(name)
    if not removed:
        raise ApiError(404, f"Marketplace '{name}' not found.")
    return {"ok": True, "output": f"Removed marketplace: {name}"}


# -- handlers ----------------------------------------------------------------------


async def _within(seconds: float, work: Callable[..., _T], *arguments: Any) -> _T:
    """Run blocking ``work`` off the event loop and stop waiting after ``seconds``."""
    try:
        return await asyncio.wait_for(blocking(work, *arguments), seconds)
    except asyncio.TimeoutError as error:
        raise ApiError(
            504,
            f"Still running after {seconds:g} seconds. Reload to see whether it finished.",
        ) from error


def _source(body: dict[str, Any], name: str = "source") -> str:
    value = text_field(body, name).strip()
    if not value:
        raise ApiError(400, f"`{name}` is required.")
    return value


def _name(request: web.Request) -> str:
    name = request.match_info["name"]
    if len(name) > 255:
        raise ApiError(400, "The name is too long.")
    return name


async def list_plugins(_request: web.Request) -> web.Response:
    return json_response(await blocking(_describe))


async def install_plugin(request: web.Request) -> web.Response:
    body = await read_json(request)
    source = _source(body)
    scope = body.get("scope") or "user"
    if scope not in INSTALL_SCOPES:
        raise ApiError(400, "`scope` must be `user`, `project` or `local`.")
    cwd = project_directory(request, body.get("cwd"))
    return json_response(await _within(INSTALL_TIMEOUT, _install, source, scope, cwd))


async def validate_plugin(request: web.Request) -> web.Response:
    body = await read_json(request)
    path = _source(body, "path")
    cwd = project_directory(request, body.get("cwd"))
    return json_response(await _within(INSTALL_TIMEOUT, _validate, path, cwd))


async def enable_plugin(request: web.Request) -> web.Response:
    return json_response(await _within(INSTALL_TIMEOUT, _change, _name(request), "enable"))


async def disable_plugin(request: web.Request) -> web.Response:
    return json_response(await _within(INSTALL_TIMEOUT, _change, _name(request), "disable"))


async def uninstall_plugin(request: web.Request) -> web.Response:
    return json_response(await _within(INSTALL_TIMEOUT, _change, _name(request), "uninstall"))


async def add_marketplace(request: web.Request) -> web.Response:
    body = await read_json(request)
    source = _source(body)
    cwd = project_directory(request, body.get("cwd"))
    return json_response(await _within(FETCH_TIMEOUT, _add_marketplace, source, cwd))


async def update_marketplace(request: web.Request) -> web.Response:
    return json_response(await _within(FETCH_TIMEOUT, _update_marketplace, _name(request)))


async def remove_marketplace(request: web.Request) -> web.Response:
    return json_response(await _within(INSTALL_TIMEOUT, _remove_marketplace, _name(request)))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/plugins", list_plugins)
    routes.add_post("/api/plugins/install", install_plugin)
    routes.add_post("/api/plugins/validate", validate_plugin)
    routes.add_post("/api/plugins/marketplaces", add_marketplace)
    routes.add_post("/api/plugins/marketplaces/{name}/update", update_marketplace)
    routes.add_delete("/api/plugins/marketplaces/{name}", remove_marketplace)
    routes.add_post("/api/plugins/{name}/enable", enable_plugin)
    routes.add_post("/api/plugins/{name}/disable", disable_plugin)
    routes.add_delete("/api/plugins/{name}", uninstall_plugin)
