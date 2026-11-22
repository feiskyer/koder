"""The configuration files themselves, for the edits no page covers and for repairs.

A fixed set of files can be read and replaced as text: ``config.yaml``, the
settings files, the saved permission rules and the project's MCP servers. The
managed policy file is shown and never written. Text is checked before it
replaces a file, and a save is refused when the file changed after it was
loaded. The settings bundle the command line exports and imports is offered
here as a download and an upload.

Text is returned as stored, including any key a file holds: this is an editor
for those files, reached only with the launch token. Nothing here logs it.
"""

from __future__ import annotations

import json
import logging
import stat
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml
from aiohttp import web
from filelock import FileLock, Timeout
from pydantic import ValidationError

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field
from ..jsonfile import settings_file

logger = logging.getLogger(__name__)

MAX_TEXT_BYTES = 1024 * 1024
MAX_BUNDLE_BYTES = 32 * 1024 * 1024
MAX_PLAN_ENTRIES = 500
MAX_SKIPPED_ENTRIES = 100
BUNDLE_SCOPES = ("all", "user", "project")

# The settings files, by id, and the name ``ConfigChange`` hooks know each by.
_SETTINGS_SOURCES = {
    "user-settings": "user_settings",
    "project-settings": "project_settings",
    "local-settings": "local_settings",
}
_PROJECT_SCOPES = ("project", "local")
_STALE = "The file changed on disk after it was loaded."
_WRITES = threading.Lock()


@dataclass(frozen=True)
class _File:
    """One file that may be opened here: where it is and how its text is checked."""

    id: str
    scope: str
    path: Path
    format: str
    label: str

    @property
    def readonly(self) -> bool:
        """Managed policy is an administrator's to set, not this client's."""
        return self.scope == "managed"


# -- the files ----------------------------------------------------------------------


def _file(file_id: str, scope: str, path: Path, cwd: str, *, kind: str = "json") -> _File:
    """A file under the name people write: relative to its project, or to the home directory."""
    root, prefix = (Path(cwd), "") if scope in _PROJECT_SCOPES else (Path.home(), "~/")
    try:
        label = prefix + path.relative_to(root).as_posix()
    except ValueError:
        label = str(path)
    return _File(file_id, scope, path, kind, label)


def _files(cwd: str) -> list[_File]:
    from koder_agent.config import get_config_manager
    from koder_agent.harness.managed_settings import managed_settings_path
    from koder_agent.harness.paths import harness_home_dir

    config = Path(get_config_manager().config_path)
    return [
        _file("config", "user", config, cwd, kind="yaml"),
        _file("user-settings", "user", settings_file("user"), cwd),
        _file("project-settings", "project", settings_file("project", cwd), cwd),
        _file("local-settings", "local", settings_file("local", cwd), cwd),
        _file("permissions", "user", harness_home_dir() / "permissions.json", cwd),
        _file("mcp", "project", Path(cwd) / ".mcp.json", cwd),
        _file("managed-settings", "managed", managed_settings_path(), cwd),
    ]


def _entry(file_id: str, cwd: str) -> _File:
    for entry in _files(cwd):
        if entry.id == file_id:
            return entry
    raise ApiError(404, f"Unknown file: {file_id[:64]}")


def _summary(entry: _File) -> dict[str, Any]:
    return {
        "id": entry.id,
        "label": entry.label,
        "scope": entry.scope,
        "path": str(entry.path),
        "exists": entry.path.is_file(),
        "format": entry.format,
        "readonly": entry.readonly,
    }


def _confine(entry: _File, cwd: str) -> None:
    """A project's file must lie inside the project, whatever a link says."""
    if entry.scope not in _PROJECT_SCOPES:
        return
    try:
        inside = entry.path.resolve().is_relative_to(Path(cwd))
    except (OSError, RuntimeError):  # A link that leads back to itself.
        inside = False
    if not inside:
        raise ApiError(409, f"{entry.path} leads outside the project, so it is not opened here.")


def _text(entry: _File) -> str | None:
    """The file's text, or ``None`` when there is no file; one that cannot be shown is refused."""
    path = entry.path
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ApiError(409, f"{path} is not a regular file.")
        with path.open("rb") as stream:
            data = stream.read(MAX_TEXT_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ApiError(409, f"Cannot read {path}: {error.strerror or error}") from error
    if len(data) > MAX_TEXT_BYTES:
        raise ApiError(409, f"{path} is larger than 1 MB, so it is not opened here.")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ApiError(409, f"{path} is not UTF-8 text.") from error


def _document(entry: _File, cwd: str) -> dict[str, Any]:
    _confine(entry, cwd)
    text = _text(entry)
    return {**_summary(entry), "exists": text is not None, "text": text or ""}


def _open(file_id: str, cwd: str) -> dict[str, Any]:
    return _document(_entry(file_id, cwd), cwd)


def _listing(cwd: str) -> dict[str, Any]:
    return {"cwd": cwd, "files": [_summary(entry) for entry in _files(cwd)]}


# -- saving -------------------------------------------------------------------------


def _yaml_problem(error: yaml.YAMLError) -> str:
    """Where the YAML stops parsing and why, without quoting text that may hold a key."""
    problem = getattr(error, "problem", None) or "the document cannot be parsed"
    mark = getattr(error, "problem_mark", None)
    if mark is None:
        return f"Not valid YAML: {problem}."
    return f"Not valid YAML at line {mark.line + 1}, column {mark.column + 1}: {problem}."


def _schema_problems(failure: ValidationError) -> str:
    """The keys the schema refuses and why, never the values that were submitted."""
    parts = []
    for item in failure.errors()[:6]:
        where = ".".join(str(piece) for piece in item.get("loc", ())) or "(root)"
        parts.append(f"{where}: {item.get('msg', 'invalid value')}")
    return "; ".join(parts) or "The configuration is not valid."


def _write_failure(path: Path, error: OSError) -> ApiError:
    if isinstance(error, Timeout):
        return ApiError(409, f"{path} is being written by another process; try again.")
    return ApiError(500, f"Could not write {path}: {error.strerror or error}")


def _save_config(entry: _File, text: str, expected: str | None) -> None:
    """Replace ``config.yaml`` through the service behind ``koder config edit``."""
    from koder_agent.harness.config.service import RuntimeConfigService

    try:
        RuntimeConfigService(entry.path).save_text(text, expected_text=expected)
    except yaml.YAMLError as error:
        raise ApiError(400, _yaml_problem(error)) from error
    except ValidationError as error:
        raise ApiError(400, _schema_problems(error)) from error
    except RecursionError as error:
        raise ApiError(400, "Not valid YAML: it is nested too deeply.") from error
    except RuntimeError as error:
        # A newer file on disk, or a ConfigChange hook that refused the change.
        raise ApiError(409, str(error)) from error
    except OSError as error:
        raise _write_failure(entry.path, error) from error


def _require_json_object(text: str) -> None:
    try:
        data = json.loads(text)
    except RecursionError as error:
        raise ApiError(400, "Not valid JSON: it is nested too deeply.") from error
    except ValueError as error:
        raise ApiError(400, f"Not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ApiError(400, "The file must hold a JSON object.")


@contextmanager
def _exclusive(entry: _File) -> Iterator[None]:
    """Hold what the other writers of this file hold.

    The settings files share ``<name>.lock`` with the pages that edit single
    keys. The runtime has no lock for the other files, so their saves are
    serialized inside this process only.
    """
    with _WRITES:
        if entry.id not in _SETTINGS_SOURCES:
            yield
            return
        entry.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(entry.path.with_name(entry.path.name + ".lock")), timeout=5):
            yield


def _announce(entry: _File, cwd: str) -> None:
    """Tell ``ConfigChange`` hooks a settings file was saved; a failing hook does not undo it."""
    source = _SETTINGS_SOURCES.get(entry.id)
    if source is None:
        return
    try:
        from koder_agent.harness.hooks.runtime import dispatch_command_hooks

        dispatch_command_hooks(
            cwd=cwd,
            event_name="ConfigChange",
            match_value=source,
            payload={"event": "ConfigChange", "source": source, "file_path": str(entry.path)},
        )
    except Exception:  # noqa: BLE001 - the file is saved; the hook's failure is not the edit's
        logger.warning("ConfigChange hooks failed after saving %s", entry.path, exc_info=True)


def _save_json(entry: _File, cwd: str, text: str, expected: str | None) -> None:
    """Replace a JSON file atomically if it still holds the text that was loaded."""
    from koder_agent.utils.atomic_file import write_text_atomic

    _require_json_object(text)
    try:
        with _exclusive(entry):
            if _text(entry) != expected:
                raise ApiError(409, _STALE)
            if text == expected:
                return
            write_text_atomic(entry.path, text)
    except OSError as error:
        raise _write_failure(entry.path, error) from error
    _announce(entry, cwd)


def _save(file_id: str, cwd: str, text: str, expected: str | None) -> dict[str, Any]:
    entry = _entry(file_id, cwd)
    if entry.readonly:
        raise ApiError(403, f"{entry.path} is read-only here.")
    _confine(entry, cwd)
    if entry.format == "yaml":
        _save_config(entry, text, expected)
    else:
        _save_json(entry, cwd, text, expected)
    return _document(entry, cwd)


# -- the settings bundle --------------------------------------------------------------


def _export(scope: str, cwd: str) -> dict[str, Any]:
    """The bundle ``koder config export`` writes, read back from a private temporary file."""
    from koder_agent.harness.config.settings_bundle import export_settings_bundle

    with tempfile.TemporaryDirectory(prefix="koder-bundle-") as folder:
        target = Path(folder) / "bundle.json"
        try:
            result = export_settings_bundle(target, scope=scope, cwd=cwd)
        except (OSError, ValueError) as error:
            raise ApiError(500, f"The settings could not be exported: {error}") from error
        if target.stat().st_size > MAX_BUNDLE_BYTES:
            raise ApiError(
                409,
                "The bundle is too large to download here; "
                "run `koder config export <path>` in a terminal.",
            )
        bundle = json.loads(target.read_text(encoding="utf-8"))
    return {
        "bundle": bundle,
        "file_count": result.file_count,
        "skipped": result.skipped[:MAX_SKIPPED_ENTRIES],
    }


def _run_import(source: Path, scope: str, cwd: str, *, dry_run: bool) -> Any:
    from koder_agent.harness.config.settings_bundle import import_settings_bundle

    try:
        return import_settings_bundle(source, scope=scope, cwd=cwd, dry_run=dry_run)
    except ValidationError as error:
        problems = _schema_problems(error)
        raise ApiError(400, f"The bundle's config.yaml is not valid: {problems}") from error
    except ValueError as error:
        raise ApiError(400, f"The bundle cannot be imported: {error}") from error
    except RuntimeError as error:
        # A file changed while it was imported, or a ConfigChange hook refused the import.
        raise ApiError(409, str(error)) from error
    except Timeout as error:
        raise ApiError(409, "A configuration file is being written; try again.") from error
    except OSError as error:
        raise ApiError(500, f"The bundle could not be imported: {error}") from error


def _plan(bundle: dict[str, Any], scope: str, cwd: str) -> list[dict[str, Any]]:
    """What importing does to each file. Only for a bundle the import already validated."""
    from koder_agent.harness.config import settings_bundle
    from koder_agent.harness.config.service import read_config_text

    plan = []
    for entry in bundle["files"]:
        if not settings_bundle._scope_included(entry["scope"], scope):
            continue
        target = settings_bundle._target_path_for_entry(
            entry["role"], entry.get("relative_path"), Path.home(), Path(cwd)
        )
        existing = read_config_text(target)
        if existing == entry["content"]:
            state = "unchanged"
        else:
            state = "new" if existing is None else "changed"
        plan.append(
            {"role": entry["role"], "scope": entry["scope"], "path": str(target), "state": state}
        )
    return plan


def _import(bundle: dict[str, Any], scope: str, cwd: str, dry_run: bool) -> dict[str, Any]:
    """Check a bundle with ``koder config import``'s own rules and, unless ``dry_run``, apply it."""
    encoded = json.dumps(bundle)
    if len(encoded) > MAX_BUNDLE_BYTES:
        raise ApiError(413, "The bundle is too large to import here.")
    with tempfile.TemporaryDirectory(prefix="koder-bundle-") as folder:
        source = Path(folder) / "bundle.json"
        source.write_text(encoded, encoding="utf-8")
        result = _run_import(source, scope, cwd, dry_run=True)
        plan = _plan(bundle, scope, cwd)
        if not dry_run:
            result = _run_import(source, scope, cwd, dry_run=False)
    return {
        "dry_run": dry_run,
        "written": result.written,
        "unchanged": result.unchanged,
        "backups": [str(path) for path in result.backups],
        "skipped": result.skipped[:MAX_SKIPPED_ENTRIES],
        "files": plan[:MAX_PLAN_ENTRIES],
        "files_omitted": max(0, len(plan) - MAX_PLAN_ENTRIES),
    }


# -- handlers -----------------------------------------------------------------------


def _submitted_text(body: dict[str, Any]) -> str:
    text = body.get("text")
    if not isinstance(text, str):
        raise ApiError(400, "`text` must be a string.")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise ApiError(400, "`text` is not valid Unicode.") from error
    if size > MAX_TEXT_BYTES:
        raise ApiError(413, "The text is larger than 1 MB.")
    return text


def _expected_text(body: dict[str, Any]) -> str | None:
    """What the editor loaded; required, so a save can never overwrite unseen content."""
    if "expected" not in body or not isinstance(body["expected"], (str, type(None))):
        raise ApiError(
            400, "`expected` must be the text that was loaded, or null when there was no file."
        )
    return body["expected"]


def _bundle_scope(body: dict[str, Any]) -> str:
    scope = text_field(body, "scope", limit=16)
    if scope not in BUNDLE_SCOPES:
        raise ApiError(400, f"`scope` must be one of: {', '.join(BUNDLE_SCOPES)}.")
    return scope


async def list_files(request: web.Request) -> web.Response:
    return json_response(await blocking(_listing, project_directory(request)))


async def get_file(request: web.Request) -> web.Response:
    cwd = project_directory(request)
    return json_response(await blocking(_open, request.match_info["id"], cwd))


async def put_file(request: web.Request) -> web.Response:
    body = await read_json(request)
    cwd = project_directory(request, body.get("cwd"))
    text, expected = _submitted_text(body), _expected_text(body)
    return json_response(await blocking(_save, request.match_info["id"], cwd, text, expected))


async def export_bundle(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = _bundle_scope(body)
    cwd = project_directory(request, body.get("cwd"))
    return json_response(await blocking(_export, scope, cwd))


async def import_bundle(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = _bundle_scope(body)
    cwd = project_directory(request, body.get("cwd"))
    bundle, dry_run = body.get("bundle"), body.get("dry_run")
    if not isinstance(bundle, dict):
        raise ApiError(400, "`bundle` must be the JSON object of a settings bundle.")
    if not isinstance(dry_run, bool):
        raise ApiError(400, "`dry_run` must be true or false.")
    return json_response(await blocking(_import, bundle, scope, cwd, dry_run))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/rawfiles", list_files)
    routes.add_post("/api/rawfiles/export", export_bundle)
    routes.add_post("/api/rawfiles/import", import_bundle)
    routes.add_get("/api/rawfiles/{id}", get_file)
    routes.add_put("/api/rawfiles/{id}", put_file)
