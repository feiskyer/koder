"""Read-modify-write for the JSON settings files the runtime reads itself.

``settings.json`` has no owner in the runtime: each subsystem reads the keys it
knows. An editor must therefore change only what it was asked to change, keep
every other key as written, and never leave a half-written file behind.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock

SCOPES = ("user", "project", "local")


class SettingsFileError(ValueError):
    """The file cannot be edited as asked; the message is shown to the user."""


def settings_file(scope: str, cwd: str | Path | None = None) -> Path:
    """Where the settings of ``scope`` live; project scopes need ``cwd``."""
    if scope == "user":
        return Path.home() / ".koder" / "settings.json"
    if scope not in {"project", "local"}:
        raise SettingsFileError(f"Unknown settings scope: {scope}")
    if not cwd:
        raise SettingsFileError("A project directory is required for project settings.")
    name = "settings.json" if scope == "project" else "settings.local.json"
    return Path(cwd) / ".koder" / name


def read_object(path: Path) -> tuple[dict[str, Any], str | None]:
    """The file as an object and why it could not be read, if it could not.

    A missing file is an empty object; a damaged one is reported, not hidden,
    so an edit never silently replaces content the user still wants.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, None
    except OSError as error:
        return {}, str(error)
    if not text.strip():
        return {}, None
    try:
        data = json.loads(text)
    except ValueError as error:
        return {}, f"Not valid JSON: {error}"
    if not isinstance(data, dict):
        return {}, "The file must hold a JSON object."
    return data, None


def update_object(
    path: Path, change: Callable[[dict[str, Any]], Any], *, notify: bool = True
) -> dict[str, Any]:
    """Apply ``change`` to the object in ``path`` and write it back atomically.

    ``change`` edits the mapping it is given. Unknown keys and their order are
    kept. A damaged file is refused rather than overwritten.
    """
    from koder_agent.utils.atomic_file import write_text_atomic

    path = Path(path)
    if path.is_symlink():
        raise SettingsFileError(f"Refusing to write through a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path.with_name(path.name + ".lock")), timeout=5):
        data, error = read_object(path)
        if error:
            raise SettingsFileError(f"{path}: {error}")
        before = copy.deepcopy(data)
        change(data)
        if data != before:
            write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            if notify:
                _notify(path)
    return data


def _notify(path: Path) -> None:
    """Tell ``ConfigChange`` hooks, as importing a settings bundle does."""
    try:
        from koder_agent.harness.hooks.runtime import dispatch_command_hooks
    except Exception:  # noqa: BLE001 - hooks are optional to an edit
        return
    name = path.name
    if name == "settings.local.json":
        source = "local_settings"
    elif path.parent == Path.home() / ".koder":
        source = "user_settings"
    else:
        source = "project_settings"
    try:
        dispatch_command_hooks(
            cwd=path.parent.parent if source != "user_settings" else Path.cwd(),
            event_name="ConfigChange",
            match_value=source,
            payload={"event": "ConfigChange", "source": source, "file_path": str(path)},
        )
    except Exception:  # noqa: BLE001 - a failing hook must not undo a saved edit
        return


def get_path(data: dict[str, Any], dotted: str) -> Any:
    current: Any = data
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def set_path(data: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    current = data
    for key in keys[:-1]:
        nested = current.get(key)
        if not isinstance(nested, dict):
            nested = {}
            current[key] = nested
        current = nested
    current[keys[-1]] = value


def delete_path(data: dict[str, Any], dotted: str) -> None:
    """Remove ``dotted`` and any object it leaves empty."""
    keys = dotted.split(".")
    trail: list[tuple[dict[str, Any], str]] = []
    current: Any = data
    for key in keys[:-1]:
        if not isinstance(current, dict) or not isinstance(current.get(key), dict):
            return
        trail.append((current, key))
        current = current[key]
    if isinstance(current, dict):
        current.pop(keys[-1], None)
    for holder, key in reversed(trail):
        if holder[key] == {}:
            del holder[key]
        else:
            break
