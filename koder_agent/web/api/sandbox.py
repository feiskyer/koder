"""A project's sandbox policy: what is in effect, which file says so, and edits to those files.

The runtime merges the ``sandbox`` object of several settings files (managed
policy first, then the project's local and shared files, then the user's) and
reads them again before each shell command. This module reports that merge
through the runtime's own resolver and edits one file at a time. The resolver
is also the judge of an edit: a change it rejects is put back and refused.
"""

from __future__ import annotations

import copy
import re
import threading
from pathlib import Path
from typing import Any, Callable, get_args

from aiohttp import web
from filelock import Timeout

from ..http import ApiError, blocking, json_response, project_directory, read_json
from ..jsonfile import SCOPES, SettingsFileError, read_object, settings_file, update_object

MAX_FILE_BYTES = 256 * 1024
MAX_ITEMS = 256
MAX_ITEM_LENGTH = 1024
MAX_REASON_LENGTH = 400

# The keys this page edits, with the attribute of the resolved policy that holds
# each: what `/sandbox status` reports, and `denyWrite`, which the write check
# reads together with `protectedPaths`. The rest of `sandbox` (the path lists no
# backend is given, manifest, provider options, the version 1 blocks) is shown
# as the files have it and edited there.
_POLICY_FIELDS: dict[str, str | None] = {
    "enabled": "enabled",
    "mode": "mode",
    "backend": "backend",
    "executionMode": None,  # Kept as written; see _value.
    "autoAllowBashIfSandboxed": "auto_allow_bash_if_sandboxed",
    "networkAccess": "network_access",
    "allowedDomains": "allowed_domains",
    "deniedDomains": "denied_domains",
    "excludedCommands": "excluded_commands",
    "protectedPaths": "protected_paths",
    "denyWrite": "deny_write",
}
# The two values the runtime accepts (sandbox/sdk_binding.py); a missing key means the first.
EXECUTION_MODES = ("workspace", "shell")
# Gathered from every file. For every other key the first file that sets it wins.
UNION_KEYS = frozenset({"excludedCommands"})
# Under `version: 1` the runtime folds these into `sandbox.network`, which has rules of its own.
VERSION_1_NETWORK_KEYS = frozenset({"networkAccess", "allowedDomains", "deniedDomains"})
# The modes `/sandbox disable` and `/sandbox enable` store beside `enabled`.
OFF_MODE = "danger-full-access"
ON_MODE = "workspace-write"

_SECRET_NAME = re.compile(
    r"(?i)(api_?key|access_?key|secret_?key|private_?key|token|secret|password|passwd|authorization)$"
)
_SECRET_HOLDER = re.compile(r"(?i)^(env|envs|environment|env_vars|headers|secrets)$")
_MASK = {"$secret": True, "set": True}

# One edit at a time: an edit is written, judged by the resolver and, if refused, put back.
_WRITE_LOCK = threading.Lock()


# -- the runtime's view -----------------------------------------------------------


def _resolve(cwd: str) -> tuple[Any, str | None]:
    """The runtime's resolved sandbox state for ``cwd``, or why there is none.

    The explicit ``None`` arguments leave out an agent's own sandbox settings,
    which exist only inside a session.
    """
    from koder_agent.harness.sandbox_settings import resolve_sandbox_settings

    try:
        return resolve_sandbox_settings(cwd, settings_origin=None, overrides=None), None
    except Exception as error:  # noqa: BLE001 - whatever stops the runtime is shown, not raised
        return None, str(error) or type(error).__name__


def _policy(cwd: str) -> tuple[Any, str | None]:
    """The merged policy for ``cwd`` without probing any backend, or why it is rejected."""
    from koder_agent.harness.sandbox_settings import resolve_sandbox_policy

    try:
        return resolve_sandbox_policy(cwd, settings_origin=None, overrides=None), None
    except Exception as error:  # noqa: BLE001 - whatever stops the runtime is shown, not raised
        return None, str(error) or type(error).__name__


def _default_policy() -> Any:
    from koder_agent.harness.sandbox.policy import SandboxPolicy

    return SandboxPolicy.from_config({})


def _options() -> dict[str, tuple[str, ...]]:
    """The allowed values of the keys that have a fixed set, as the runtime defines them."""
    from koder_agent.harness.sandbox.policy import SandboxMode
    from koder_agent.harness.sandbox.registry import BACKEND_IDS

    return {
        "mode": get_args(SandboxMode),
        "backend": tuple(BACKEND_IDS),
        "executionMode": EXECUTION_MODES,
    }


def _value(policy: Any, key: str) -> Any:
    """What ``key`` resolves to in ``policy``, in the shape the settings file uses."""
    field = _POLICY_FIELDS[key]
    if field is None:
        return policy.raw.get(key, EXECUTION_MODES[0])
    value = getattr(policy, field)
    return list(value) if isinstance(value, tuple) else value


def _kind(default: Any) -> str:
    if isinstance(default, bool):
        return "boolean"
    return "list" if isinstance(default, list) else "enum"


def _managed_sandbox() -> dict[str, Any]:
    """The ``sandbox`` object of the managed policy file, as the runtime reads it."""
    from koder_agent.harness.managed_settings import load_managed_settings

    managed = load_managed_settings()
    sandbox = managed.data.get("sandbox") if managed.valid else None
    return sandbox if isinstance(sandbox, dict) else {}


def _policy_locked(managed: dict[str, Any], state: Any) -> bool:
    """Whether managed policy closes the settings, as ``/sandbox enable`` would find.

    Nothing is locked when the policy file sets no sandbox key. When it does and
    the configuration cannot be resolved, the settings stay closed.
    """
    if not managed:
        return False
    return state.policy_locked if state is not None else True


def _locks(managed: dict[str, Any], policy_locked: bool, policy: Any) -> dict[str, str]:
    """Why each key that cannot be edited is closed: ``policy`` or ``version``.

    A locked policy closes every key, as it stops ``/sandbox enable``, ``disable``
    and ``exclude``. Otherwise a key the policy file sets is closed, because that
    value wins over every other file; the gathered keys stay open to additions.
    """
    version_1 = policy is not None and policy.raw.get("version") == 1
    locks: dict[str, str] = {}
    for key in _POLICY_FIELDS:
        if policy_locked or (key in managed and key not in UNION_KEYS):
            locks[key] = "policy"
        elif version_1 and key in VERSION_1_NETWORK_KEYS:
            locks[key] = "version"
    return locks


# -- the files --------------------------------------------------------------------


def _read(path: Path) -> tuple[dict[str, Any], str | None]:
    """``read_object`` for a file small enough to be a settings file."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            limit = MAX_FILE_BYTES // 1024
            return {}, f"The file is larger than {limit} KiB and is not shown here."
    except OSError:
        pass  # Missing or unreadable: read_object says which.
    return read_object(path)


def _is_reference(value: Any) -> bool:
    """``{"$env": NAME}`` names a variable; it does not hold the variable's value."""
    return isinstance(value, dict) and set(value) == {"$env"}


def _hidden(value: Any) -> Any:
    """``value`` with every literal string replaced by the mark of a stored secret."""
    if _is_reference(value):
        return value
    if isinstance(value, dict):
        return {key: _hidden(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_hidden(item) for item in value]
    return _MASK if isinstance(value, str) and value else value


def _masked(value: Any, name: str = "") -> Any:
    """``value`` without the secrets a ``sandbox`` object may carry.

    Environment and header maps are hidden whole; elsewhere a string is hidden
    when the key that holds it is named like a credential.
    """
    if _is_reference(value):
        return value
    if isinstance(value, dict):
        if _SECRET_HOLDER.match(name):
            return _hidden(value)
        return {key: _masked(item, str(key)) for key, item in value.items()}
    if isinstance(value, list):
        return [_masked(item, name) for item in value]
    if isinstance(value, str) and value and _SECRET_NAME.search(name):
        return _MASK
    return value


def _source(scope: str, path: Path) -> dict[str, Any]:
    """One settings file and the ``sandbox`` object it contributes."""
    data, error = _read(path)
    sandbox = data.get("sandbox")
    if sandbox is not None and not isinstance(sandbox, dict):
        error = error or "`sandbox` must be an object."
        sandbox = None
    return {
        "scope": scope,
        "path": str(path),
        "exists": path.exists(),
        "error": error,
        "sandbox": None if sandbox is None else _masked(sandbox),
    }


def _sources(cwd: str) -> list[dict[str, Any]]:
    """Every settings file the resolver reads for ``cwd``, most authoritative first.

    Besides the four usual files, the resolver reads the settings of the folders
    between ``cwd`` and its repository root; those are listed as ``inherited``.
    """
    from koder_agent.harness.managed_settings import managed_settings_path
    from koder_agent.harness.sandbox_settings import _iter_effective_sources

    managed = managed_settings_path()
    local, project, user = (settings_file(scope, cwd) for scope in ("local", "project", "user"))
    # Compared resolved: the resolver may spell a file under a linked home differently.
    usual = {path.resolve() for path in (managed, local, project, user)}
    inherited = [path for path in _iter_effective_sources(cwd) if path.resolve() not in usual]
    return [
        _source("managed", managed),
        _source("local", local),
        _source("project", project),
        *(_source("inherited", path) for path in inherited),
        _source("user", user),
    ]


def _origins(sources: list[dict[str, Any]], key: str) -> list[dict[str, str]]:
    """The files the effective value of ``key`` comes from; none means the default."""
    holders = [
        {"scope": source["scope"], "path": source["path"]}
        for source in sources
        if source["sandbox"] is not None and key in source["sandbox"]
    ]
    return holders if key in UNION_KEYS else holders[:1]


# -- reading ----------------------------------------------------------------------


def _summary(state: Any) -> dict[str, Any] | None:
    """The facts of the resolved state that no single key carries."""
    if state is None:
        return None
    from koder_agent.harness.sandbox.backend import SandboxBackendCapabilities

    capabilities = next(
        (
            status.capabilities
            for status in state.backend_statuses
            if status.backend_id == state.backend
        ),
        SandboxBackendCapabilities(),  # An unknown backend promises nothing.
    )
    return {
        "enabled": state.enabled,
        "mode": state.policy_mode,
        "backend": state.backend,
        "backend_available": state.backend_available,
        "backend_reason": state.backend_reason[:MAX_REASON_LENGTH],
        # Anything but "enforced" means the setting is recorded, not imposed by the backend.
        "network_enforcement": capabilities.supports_network_policy,
        "domain_enforcement": capabilities.supports_domain_policy,
        "platform": state.platform,
        "platform_supported": state.platform_supported,
        "platform_enabled": state.platform_enabled,
        "dependency_errors": list(state.dependency_errors),
        "version": state.policy.raw.get("version"),
    }


def _backends(state: Any) -> list[dict[str, Any]]:
    """What the runtime's own availability checks say about each backend."""
    return [
        {
            "id": status.backend_id,
            "selected": status.selected,
            "available": status.available,
            "reason": status.reason[:MAX_REASON_LENGTH],
            "setup_hint": status.setup_hint,
        }
        for status in (state.backend_statuses if state is not None else ())
    ]


def _describe(cwd: str) -> dict[str, Any]:
    """Everything the page shows for the project at ``cwd``."""
    sources = _sources(cwd)
    state, error = _resolve(cwd)
    policy = state.policy if state is not None else None
    managed = _managed_sandbox()
    policy_locked = _policy_locked(managed, state)
    locks = _locks(managed, policy_locked, policy)
    defaults, options = _default_policy(), _options()
    keys = []
    for key in _POLICY_FIELDS:
        default = _value(defaults, key)
        keys.append(
            {
                "key": key,
                "type": _kind(default),
                "options": list(options[key]) if key in options else None,
                "merge": "union" if key in UNION_KEYS else "first",
                "default": default,
                "value": None if policy is None else _value(policy, key),
                "origins": _origins(sources, key),
                "lock": locks.get(key),
            }
        )
    return {
        "cwd": cwd,
        "error": error,
        "state": _summary(state),
        "policy_locked": policy_locked,
        "sources": sources,
        "keys": keys,
        "backends": _backends(state),
    }


# -- writing ----------------------------------------------------------------------


def _strings(key: str, value: Any) -> list[str]:
    """A list of entries as the resolver reads one: trimmed, non-empty, without repeats."""
    if not isinstance(value, list) or len(value) > MAX_ITEMS:
        raise ApiError(400, f"`{key}` must be a list of at most {MAX_ITEMS} strings.")
    entries: list[str] = []
    for item in value:
        text = item.strip() if isinstance(item, str) else ""
        if not text or len(text) > MAX_ITEM_LENGTH or any(ord(char) < 32 for char in text):
            raise ApiError(400, f"`{key}` must hold short single-line strings.")
        if text not in entries:
            entries.append(text)
    return entries


def _checked(key: str, value: Any) -> Any:
    """``value`` as it will be stored under ``key``; one the resolver would not read is refused."""
    kind = _kind(_value(_default_policy(), key))
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ApiError(400, f"`{key}` must be true or false.")
        return value
    if kind == "list":
        return _strings(key, value)
    choices = _options()[key]
    if key == "backend" and isinstance(value, str) and value.strip():
        from koder_agent.harness.sandbox.registry import normalize_backend_id

        value = normalize_backend_id(value)  # "sdk-docker" and "docker" are one backend.
    if not isinstance(value, str) or value not in choices:
        raise ApiError(400, f"`{key}` must be one of: {', '.join(choices)}.")
    return value


def _requested(body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The checked values to set and the keys to remove."""
    from koder_agent.harness.sandbox.config import SANDBOX_KEYS

    changes, removals = body.get("set") or {}, body.get("unset") or []
    if not isinstance(changes, dict) or not isinstance(removals, list):
        raise ApiError(400, "`set` must be an object and `unset` a list.")
    if not changes and not removals:
        raise ApiError(400, "Nothing to change.")
    for key in (*changes, *removals):
        if isinstance(key, str) and key in _POLICY_FIELDS:
            continue
        if isinstance(key, str) and key in SANDBOX_KEYS:
            raise ApiError(400, f"`{key}` is edited in the settings file, not here.")
        raise ApiError(400, f"`{key}` is not a sandbox setting.")
    if set(changes) & set(removals):
        raise ApiError(400, "A key cannot be set and unset in one request.")
    values = {key: _checked(key, value) for key, value in changes.items()}
    if {"enabled", "mode"} <= set(values) and values["enabled"] != (values["mode"] != OFF_MODE):
        raise ApiError(400, "`enabled` and `mode` contradict each other.")
    return values, list(dict.fromkeys(removals))


def _paired(values: dict[str, Any], current: dict[str, Any], removals: list[str]) -> dict[str, Any]:
    """``values`` with ``enabled`` and ``mode`` telling one story.

    A mode written in a file decides whether the sandbox is on, whatever
    ``enabled`` says, which is why ``/sandbox enable`` and ``disable`` store
    both. A lone ``enabled`` would leave an earlier mode in charge, and a lone
    ``mode`` would leave ``enabled`` contradicting it. Enabling keeps a stricter
    mode the file already names.
    """
    paired = dict(values)
    if "mode" in values and "enabled" not in values and "enabled" not in removals:
        paired["enabled"] = values["mode"] != OFF_MODE
    elif "enabled" in values and "mode" not in values and "mode" not in removals:
        mode = current.get("mode")
        keep = isinstance(mode, str) and mode in _options()["mode"] and mode != OFF_MODE
        paired["mode"] = (mode if keep else ON_MODE) if values["enabled"] else OFF_MODE
    return paired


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


def _rewrite(path: Path, values: dict[str, Any], removals: list[str]) -> dict[str, Any] | None:
    """Edit the ``sandbox`` object in ``path``; return the object it held before."""
    previous: dict[str, Any] | None = None

    def change(data: dict[str, Any]) -> None:
        nonlocal previous
        current = data.get("sandbox")
        if current is not None and not isinstance(current, dict):
            raise SettingsFileError(f"{path}: `sandbox` must be an object. Repair the file first.")
        previous = copy.deepcopy(current)
        sandbox = {**(current or {}), **_paired(values, current or {}, removals)}
        for key in removals:
            sandbox.pop(key, None)
        if sandbox:
            data["sandbox"] = sandbox
        else:
            data.pop("sandbox", None)

    _edit(path, change)
    return previous


def _restore(path: Path, previous: dict[str, Any] | None) -> None:
    """Put back the ``sandbox`` object an edit replaced."""

    def change(data: dict[str, Any]) -> None:
        if previous is None:
            data.pop("sandbox", None)
        else:
            data["sandbox"] = previous

    _edit(path, change)


def _refusal(key: str, lock: str) -> str:
    if lock == "version":
        return (
            f"`{key}` belongs to the version 1 network policy; "
            "edit `sandbox.network` in the settings file."
        )
    from koder_agent.harness.managed_settings import managed_settings_path

    return f"`{key}` is locked by the managed policy in {managed_settings_path()}."


def _apply(cwd: str, body: dict[str, Any]) -> dict[str, Any]:
    """Edit the ``sandbox`` object of one settings file and describe the result."""
    scope = body.get("scope")
    if not isinstance(scope, str) or scope not in SCOPES:
        raise ApiError(400, f"`scope` must be one of: {', '.join(SCOPES)}.")
    values, removals = _requested(body)
    path = settings_file(scope, cwd)
    with _WRITE_LOCK:
        policy, rejected_before = _policy(cwd)
        managed = _managed_sandbox()
        # Only a managed policy can lock anything; without one the backends need no probing.
        state = _resolve(cwd)[0] if managed else None
        locks = _locks(managed, _policy_locked(managed, state), policy)
        for key in (*values, *removals):
            if key in locks:
                raise ApiError(409, _refusal(key, locks[key]))
        previous = _rewrite(path, values, removals)
        # A configuration that was already rejected may be repaired one edit at a time.
        if rejected_before is None and (problem := _policy(cwd)[1]):
            _restore(path, previous)
            raise ApiError(400, f"Koder rejects this sandbox configuration: {problem}")
    return _describe(cwd)


# -- handlers ---------------------------------------------------------------------


async def get_sandbox(request: web.Request) -> web.Response:
    return json_response(await blocking(_describe, project_directory(request)))


async def patch_sandbox(request: web.Request) -> web.Response:
    body = await read_json(request)
    cwd = project_directory(request, body.get("cwd"))
    return json_response(await blocking(_apply, cwd, body))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/sandbox", get_sandbox)
    routes.add_patch("/api/sandbox", patch_sandbox)
