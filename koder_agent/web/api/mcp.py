"""MCP servers as ``koder mcp`` keeps them: list, add, change, remove, test and approve.

Reads and writes go through ``MCPServerManager``, the service behind the
``koder mcp`` commands, so a server added here is the one a terminal session
loads. The values of environment variables and headers, and OAuth secrets,
never leave the gateway: a value is reported as present and is kept unless a
request replaces it.

A connection test runs this module as a program in the project directory,
where a session would start the server. That process connects through the
runtime's own factory, lists the tools and prints one JSON object; the gateway
waits for it and stops it when it overruns.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import signal
import sys
import threading
import weakref
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable, Coroutine, TypeVar

import yaml
from aiohttp import web
from filelock import Timeout
from pydantic import ValidationError

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field
from ..jsonfile import read_object

SCOPES = ("user", "project", "local")
TRANSPORTS = ("stdio", "http", "sse")
PROJECT_FILE = ".mcp.json"
# Seconds a server gets to connect and list its tools.
TEST_TIMEOUT = 15.0
# Starting the test process, its imports and its cleanup, on top of that.
TEST_OVERHEAD = 12.0
MAX_TESTS = 4
MAX_TOOLS = 500
MAX_IMPORT_CHARS = 64 * 1024
MAX_IMPORTED = 50
MAX_ENTRIES = 256
MAX_VALUE_CHARS = 16_384
OUTPUT_LIMIT = 4_000

_REDACTED = "<redacted>"
# In a request: keep the stored value of this environment variable or header.
_KEEP = object()
_UNREADABLE = (ValueError, TypeError, OSError, yaml.YAMLError)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_ENTRY_NAME = {
    "env": re.compile(r"[^=\s\x00-\x1f\x7f]{1,256}"),
    "headers": re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]{1,256}"),
}
_LOG_MARKER = re.compile(r"--- \S+ start ---")
# The configuration service behind the manager caches one mutable document per process.
_runtime_lock = threading.Lock()
_test_slots: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)
_T = TypeVar("_T")


# -- the runtime -------------------------------------------------------------------


def _manager():
    from koder_agent.mcp.server_manager import MCPServerManager

    return MCPServerManager()


async def _runtime(work: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
    """Run the manager's coroutines on a private loop in a worker thread.

    They read files, take file locks and run ``ConfigChange`` hooks inline,
    none of which may stall the gateway's loop. What the runtime refuses comes
    back as the error the client shows.
    """

    def run() -> _T:
        with _runtime_lock:
            return asyncio.run(work())

    try:
        return await blocking(run)
    except ApiError:
        raise
    except Exception as failure:
        refusal = _refusal(failure)
        if refusal is None:
            raise
        raise refusal from failure


def _refusal(failure: Exception) -> ApiError | None:
    """The runtime's refusal as an HTTP error; ``None`` when it is a fault instead."""
    if isinstance(failure, (ValidationError, yaml.YAMLError)):
        return ApiError(409, f"{_unreadable(failure)} Repair the file first.")
    if isinstance(failure, Timeout):
        return ApiError(409, "The configuration is locked by another Koder process. Try again.")
    if isinstance(failure, (ValueError, RuntimeError, OSError)):
        return ApiError(409, str(failure))
    return None


def _validation_message(failure: ValidationError) -> str:
    """Which fields are wrong and why, without the values that were given."""
    parts = []
    for item in failure.errors()[:6]:
        where = ".".join(str(piece) for piece in item.get("loc", ()))
        message = str(item.get("msg", "invalid value")).removeprefix("Value error, ")
        message = message.replace("MCPServerType.", "")
        parts.append(f"{where}: {message}" if where else message)
    return "; ".join(parts) or "The definition is not valid."


def _unreadable(failure: Exception) -> str:
    """Why configuration could not be read, without quoting what it holds."""
    if isinstance(failure, ValidationError):
        return f"config.yaml is not valid ({_validation_message(failure)})."
    if isinstance(failure, yaml.YAMLError):
        return "config.yaml is not valid YAML."
    return str(failure)


# -- requests ----------------------------------------------------------------------


def _scope_of(value: Any) -> str:
    if value not in SCOPES:
        raise ApiError(400, "`scope` must be user, project or local.")
    return value


def _directories(
    request: web.Request, scope: str, value: Any = None
) -> tuple[str | None, str | None]:
    """Where a scope keeps its servers, and the project whose list the response shows.

    The user scope is kept in no project. The others need theirs named: the
    gateway's own directory is never assumed.
    """
    named = value or request.query.get("cwd")
    if scope != "user" and not named:
        raise ApiError(400, f"A project directory (`cwd`) is required for the {scope} scope.")
    project = project_directory(request, value) if named else None
    return (None if scope == "user" else project), project


def _route_name(request: web.Request) -> str:
    name = request.match_info["name"]
    if not name or len(name) > 256:
        raise ApiError(400, "The server name is not valid.")
    return name


def _new_name(value: Any) -> str:
    """A name the runtime can address: its tools are called ``mcp__<name>__<tool>``."""
    from koder_agent.mcp.prompts import normalize_mcp_name

    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, "`name` is required.")
    name = value.strip()
    if len(name) > 128 or _CONTROL.search(name):
        raise ApiError(400, "`name` must be at most 128 characters on one line.")
    if not normalize_mcp_name(name):
        raise ApiError(400, "`name` needs at least one letter, digit or hyphen (a-z, 0-9, -).")
    return name


def _strings(value: Any, label: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ApiError(400, f"`{label}` must be a list of strings.")
    if len(value) > MAX_ENTRIES or any(
        len(item) > MAX_VALUE_CHARS or "\0" in item for item in value
    ):
        raise ApiError(400, f"`{label}` is too long.")
    return list(value)


def _pairs(value: Any, label: str) -> dict[str, Any]:
    """Names and values of ``env`` or ``headers``; ``{"$secret": true}`` keeps a stored value."""
    if value is None:
        return {}
    if not isinstance(value, dict) or len(value) > MAX_ENTRIES:
        raise ApiError(400, f"`{label}` must be an object of at most {MAX_ENTRIES} entries.")
    # A variable may span lines (a PEM key); a header may not.
    forbidden = _CONTROL if label == "headers" else re.compile("\0")
    pairs: dict[str, Any] = {}
    for name, item in value.items():
        if not _ENTRY_NAME[label].fullmatch(name):
            raise ApiError(400, f"`{label}` has a name that cannot be used: {name[:80]!r}.")
        if isinstance(item, dict) and item.get("$secret") is True:
            pairs[name] = _KEEP
        elif isinstance(item, str) and len(item) <= MAX_VALUE_CHARS and not forbidden.search(item):
            pairs[name] = item
        else:
            raise ApiError(
                400, f"`{label}.{name}` must be text of at most {MAX_VALUE_CHARS} characters."
            )
    return pairs


def _oauth_input(value: Any) -> dict[str, Any] | None:
    """Validate structured OAuth fields; ``None`` clears OAuth config."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ApiError(400, "`oauth` must be an object or null.")
    out: dict[str, Any] = {}

    raw_cid = value.get("client_id", value.get("clientId"))
    if raw_cid is not None:
        if not isinstance(raw_cid, str) or len(raw_cid) > 512 or _CONTROL.search(raw_cid):
            raise ApiError(400, "`oauth.client_id` must be single-line text.")
        if raw_cid.strip():
            out["clientId"] = raw_cid.strip()

    if "client_secret" in value or "clientSecret" in value:
        raw_secret = value.get("client_secret", value.get("clientSecret"))
        if isinstance(raw_secret, dict) and raw_secret.get("$secret") is True:
            out["clientSecret"] = _KEEP
        elif raw_secret is None or raw_secret == "":
            pass
        elif (
            isinstance(raw_secret, str)
            and len(raw_secret) <= MAX_VALUE_CHARS
            and not _CONTROL.search(raw_secret)
        ):
            out["clientSecret"] = raw_secret
        else:
            raise ApiError(400, "`oauth.client_secret` must be single-line text.")

    raw_port = value.get("callback_port", value.get("callbackPort"))
    if raw_port is not None and raw_port != "":
        if isinstance(raw_port, bool):
            raise ApiError(400, "`oauth.callback_port` must be an integer between 1 and 65535.")
        try:
            port = int(raw_port)
        except (TypeError, ValueError) as error:
            raise ApiError(
                400, "`oauth.callback_port` must be an integer between 1 and 65535."
            ) from error
        if not 1 <= port <= 65535:
            raise ApiError(400, "`oauth.callback_port` must be between 1 and 65535.")
        out["callbackPort"] = port

    raw_meta = value.get("auth_server_metadata_url", value.get("authServerMetadataUrl"))
    if raw_meta is not None:
        if not isinstance(raw_meta, str) or len(raw_meta) > 4096 or _CONTROL.search(raw_meta):
            raise ApiError(400, "`oauth.auth_server_metadata_url` must be a valid URL.")
        cleaned_meta = raw_meta.strip()
        if cleaned_meta:
            if not cleaned_meta.startswith(("https://", "http://")):
                raise ApiError(
                    400, "`oauth.auth_server_metadata_url` must start with http:// or https://."
                )
            out["authServerMetadataUrl"] = cleaned_meta

    if "scopes" in value and value["scopes"] is not None:
        scopes = [
            item.strip() for item in _strings(value["scopes"], "oauth.scopes") if item.strip()
        ]
        if scopes:
            out["scopes"] = list(dict.fromkeys(scopes))

    return out or None


def _changes(server: dict[str, Any]) -> dict[str, Any]:
    """The fields a request names, validated, under the runtime's own field names."""
    fields: dict[str, Any] = {}
    if "transport" in server:
        if server["transport"] not in TRANSPORTS:
            raise ApiError(400, "`transport` must be stdio, http or sse.")
        fields["transport_type"] = server["transport"]
    for name in ("command", "url"):
        if name in server:
            fields[name] = text_field(server, name, required=False, limit=8192).strip() or None
    if "args" in server:
        fields["args"] = _strings(server["args"], "args")
    if "env" in server:
        fields["env_vars"] = _pairs(server["env"], "env")
    if "headers" in server:
        fields["headers"] = _pairs(server["headers"], "headers")
    if "oauth" in server:
        fields["oauth"] = _oauth_input(server["oauth"])
    if "cache_tools_list" in server:
        if not isinstance(server["cache_tools_list"], bool):
            raise ApiError(400, "`cache_tools_list` must be true or false.")
        fields["cache_tools_list"] = server["cache_tools_list"]
    for name in ("allowed_tools", "blocked_tools"):
        if name in server:
            tools = [tool.strip() for tool in _strings(server[name], name) if tool.strip()]
            # No list is no filter; the runtime reads an empty allow list as "allow nothing".
            fields[name] = list(dict.fromkeys(tools)) or None
    return fields


def _with_kept(values: dict[str, Any], stored: Any = None) -> dict[str, Any]:
    """``values`` with every kept variable, header, and OAuth secret filled in from ``stored``."""
    for field, label in (("env_vars", "env"), ("headers", "headers")):
        before = getattr(stored, field, None) or {}
        filled = {}
        for name, value in (values.get(field) or {}).items():
            if value is _KEEP:
                if name not in before:
                    raise ApiError(400, f"`{label}.{name}` has no stored value to keep.")
                value = before[name]
            filled[name] = value
        values[field] = filled
    oauth = values.get("oauth")
    if isinstance(oauth, dict) and oauth.get("clientSecret") is _KEEP:
        before_oauth = getattr(stored, "oauth", None) or {}
        stored_secret = before_oauth.get("clientSecret") or before_oauth.get("client_secret")
        if not stored_secret:
            raise ApiError(400, "`oauth.client_secret` has no stored value to keep.")
        values["oauth"] = {**oauth, "clientSecret": stored_secret}
    return values


def _definition(values: dict[str, Any], scope: str):
    """The server ``values`` describe, built and checked as ``koder mcp add`` builds it."""
    from koder_agent.mcp.server_config import MCPAddRequest

    try:
        config = MCPAddRequest(**values).to_server_config()
    except ValidationError as failure:
        raise ApiError(400, _validation_message(failure)) from failure
    _check(config, scope)
    return config


def _check(config: Any, scope: str) -> None:
    """Refuse what could never connect: no command, no http(s) URL, a tool allowed and blocked."""
    from koder_agent.mcp.server_factory import MCPServerFactory

    checked = config
    if scope == "project" and config.url and "${" in config.url:
        # Expanded when the file is loaded; its scheme is the runtime's to check then.
        checked = config.model_copy(update={"url": "https://expanded.invalid/"})
    problem = MCPServerFactory.validate_config(checked)
    if problem:
        raise ApiError(400, f"{config.name}: {problem.replace('MCPServerType.', '')}.")


# -- what a server looks like to the client ----------------------------------------


def _masked(values: dict[str, str] | None) -> dict[str, dict[str, bool]]:
    return {name: {"$secret": True, "set": bool(value)} for name, value in (values or {}).items()}


def _shown_argv(argv: list[str]) -> str:
    """A command line for display, secret-looking values hidden as the CLI's review hides them."""
    from koder_agent.harness.mcp.commands import _redact_argv

    return " ".join(_redact_argv([str(value) for value in argv])).strip()


def _shown_url(url: str) -> str:
    """A URL for display: its password and secret-looking query values hidden."""
    from koder_agent.harness.mcp.commands import _redact_url

    try:
        shown = _redact_url(url)
    except ValueError:  # A port or host that only makes sense once ``${VAR}`` is expanded.
        return url.split("?", 1)[0]
    if "redacted" not in shown:
        return url
    return shown.replace("%3Credacted%3E", _REDACTED)


def _target(config: Any) -> str:
    """What the server runs or where it is reached."""
    if config.url:
        return _shown_url(config.url)
    launch = getattr(config.execution, "launch", None)
    if not config.command and launch is not None:
        return _shown_argv([launch.command, *launch.args])
    return _shown_argv([config.command or "", *(config.args or [])])


def _execution(execution: Any) -> dict[str, Any] | None:
    """Where the server runs when its definition says so; launch values stay names only."""
    if execution is None:
        return None
    described: dict[str, Any] = {
        "location": execution.location,
        "package": execution.package,
        "required": execution.required,
        "file_adapters": list(execution.file_adapters),
    }
    if execution.launch is not None:
        described["launch"] = {
            "command": _shown_argv([execution.launch.command, *execution.launch.args]),
            "cwd": execution.launch.cwd,
            "env": sorted(execution.launch.env),
        }
    return described


def _signed_in(config: Any) -> bool | None:
    """Whether a saved OAuth sign-in will do for the next connection; ``None`` if unknown.

    Only the token cache is read. Nothing is discovered, refreshed or opened.
    """
    from koder_agent.mcp.oauth import MCPOAuthConfig, MCPOAuthFlow, load_tokens

    try:
        flow = MCPOAuthFlow(config.name, config.url, MCPOAuthConfig.from_dict(config.oauth))
        tokens = load_tokens(flow.cache_identity)
    except Exception:  # noqa: BLE001 - a Vault-bound or unreadable cache is unknown, not a failure
        return None
    if not tokens:
        return False
    usable = tokens.get("access_token") and not flow._is_expired(tokens)
    return bool(usable or tokens.get("refresh_token"))


def _oauth(written: Any, resolved: Any) -> dict[str, Any]:
    configured = bool(written.oauth)
    known = configured and resolved is not None and bool(resolved.url)
    return {"configured": configured, "authenticated": _signed_in(resolved) if known else None}


def _oauth_config(written: Any) -> dict[str, Any] | None:
    """Non-secret OAuth fields for the editor form; ``clientSecret`` never leaves the gateway."""
    raw = getattr(written, "oauth", None)
    if not isinstance(raw, dict) or not raw:
        return None
    return {
        "client_id": raw.get("clientId") or raw.get("client_id") or None,
        "client_secret_set": bool(raw.get("clientSecret") or raw.get("client_secret")),
        "callback_port": raw.get("callbackPort") or raw.get("callback_port") or None,
        "auth_server_metadata_url": (
            raw.get("authServerMetadataUrl") or raw.get("auth_server_metadata_url") or None
        ),
        "scopes": list(raw.get("scopes") or []),
    }


def _blank(name: str, scope: str, directory: str | None, source: str) -> dict[str, Any]:
    """The shape of every server entry, for a definition nothing can be read from."""
    return {
        "name": name,
        "scope": scope,
        "transport": None,
        "command": None,
        "args": [],
        "url": None,
        "target": "",
        "env": {},
        "headers": {},
        "headers_helper": False,
        "cache_tools_list": False,
        "allowed_tools": [],
        "blocked_tools": [],
        "execution": None,
        "oauth": {"configured": False, "authenticated": None},
        "oauth_config": None,
        "source": source,
        "directory": directory,
        "editable": False,
        "loaded": True,
        "problem": None,
        "approval": None,
        "overridden_by": None,
    }


def _entry(
    written: Any, scope: str, directory: str | None, source: str, *, resolved: Any
) -> dict[str, Any]:
    """One server for the client: everything except the values that are secrets.

    ``written`` is the definition as stored; ``resolved`` is what the runtime
    connects with (the same thing outside the project scope, ``None`` for a
    project server it does not load).
    """
    return {
        **_blank(written.name, scope, directory, source),
        "transport": written.transport_type.value,
        "command": written.command,
        "args": list(written.args or []),
        "url": written.url,
        "target": _target(written),
        "env": _masked(written.env_vars),
        "headers": _masked(written.headers),
        "headers_helper": bool(written.headers_helper),
        "cache_tools_list": bool(written.cache_tools_list),
        "allowed_tools": list(written.allowed_tools or []),
        "blocked_tools": list(written.blocked_tools or []),
        "execution": _execution(written.execution),
        "oauth": _oauth(written, resolved),
        "oauth_config": _oauth_config(written),
        # A workspace launch has no command, URL or variables for a form to hold.
        "editable": getattr(written.execution, "location", None) != "workspace",
    }


# -- listing -----------------------------------------------------------------------


async def _user_entries(manager: Any) -> list[dict[str, Any]]:
    source = str(manager.config_manager.config_path)
    servers = await manager.list_servers(scope="user")
    return [_entry(config, "user", None, source, resolved=config) for config in servers]


def _local_owners(manager: Any, cwd: str) -> dict[str, str]:
    """The project root each local server is registered for; roots that contain ``cwd`` apply."""
    here = Path(cwd)
    owners: dict[str, str] = {}
    for registered in manager.config_manager.load().mcp_local_projects:
        root = Path(registered.project_root).resolve()
        if root == here or root in here.parents:
            owners.update({server.name: str(root) for server in registered.servers})
    return owners


async def _local_entries(manager: Any, cwd: str) -> list[dict[str, Any]]:
    source = str(manager.config_manager.config_path)
    owners = _local_owners(manager, cwd)
    servers = await manager.list_servers(scope="local", cwd=cwd)
    return [
        _entry(config, "local", owners.get(config.name), source, resolved=config)
        for config in servers
    ]


def _project_files(cwd: str) -> list[Path]:
    """Every ``.mcp.json`` the runtime reads for ``cwd``: the repository root's first."""
    here = Path(cwd)
    root = _manager().project_boundary(here)
    directories = [here, *here.parents]
    directories = directories[: directories.index(root) + 1]
    return [directory / PROJECT_FILE for directory in reversed(directories)]


def _project_definitions(path: Path) -> dict[str, Any]:
    """The servers ``path`` declares, as written. A missing file declares none."""
    data, error = read_object(path)
    if error:
        raise ValueError(f"{path}: {error}")
    servers = data.get("mcpServers")
    if servers is None:
        return {}
    if not isinstance(servers, dict):
        raise ValueError(f"{path}: `mcpServers` must be an object.")
    return servers


def _as_written(manager: Any, name: str, mapping: Any, source: Path, *, expand: bool = False):
    """A ``.mcp.json`` entry as a definition; ``${VAR}`` stays as written unless ``expand``."""
    from koder_agent.mcp.server_config import MCPServerScope

    if not isinstance(mapping, dict):
        raise ValueError(f"MCP server '{name}' must be an object")
    return manager._config_from_mapping(
        name, mapping, scope=MCPServerScope.PROJECT, source_path=str(source), expand_env=expand
    )


def _definition_problem(failure: Exception) -> str:
    if isinstance(failure, ValidationError):
        return _validation_message(failure)
    return str(failure).replace("MCPServerType.", "")


def _project_entry(manager: Any, name: str, mapping: Any, source: Path, loaded: Any):
    """A project server as its file writes it, and what the runtime makes of it."""
    directory = str(source.parent)
    try:
        written = _as_written(manager, name, mapping, source)
    except (ValueError, TypeError) as failure:
        entry = _blank(name, "project", directory, str(source))
        entry["problem"] = _definition_problem(failure)
    else:
        entry = _entry(written, "project", directory, str(source), resolved=loaded)
    entry["loaded"] = loaded is not None
    if loaded is None and entry["problem"] is None:
        # The runtime skips it without saying why; an unset ``${VAR}`` is the cause it names.
        try:
            _as_written(manager, name, mapping, source, expand=True)
        except (ValueError, TypeError) as failure:
            entry["problem"] = _definition_problem(failure)
    return entry


def _source_refusal(source: Path, root: Path) -> str | None:
    """Why the runtime does not read ``source`` at all, if it does not."""
    try:
        _manager().validate_project_source_path(source, root)
    except (OSError, ValueError) as failure:
        return str(failure)
    return None


def _approval(config: Any) -> str:
    """``approved``, ``rejected`` or ``pending`` for the file that defines ``config``."""
    from koder_agent.mcp.project_approvals import is_project_source_approved

    decision = is_project_source_approved(
        project_root=config.project_root,
        source_path=config.source_path,
        source_digest=config.source_digest,
    )
    return "pending" if decision is None else "approved" if decision else "rejected"


def _reviewed(config: Any) -> dict[str, Any]:
    """What approving covers for one server: the fields ``koder mcp approve`` prints."""
    from koder_agent.harness.mcp.commands import _redact_argv, _redact_expanded_url

    descriptor = config.execution_descriptor or {}
    written = (config.source_template or {}).get(config.name)
    written = written if isinstance(written, dict) else {}
    review: dict[str, Any] = {
        "name": config.name,
        "transport": config.transport_type.value,
        "cwd": descriptor.get("cwd") or config.execution_cwd,
        "path": descriptor.get("path"),
        "env": sorted(config.env_vars or {}),
        "headers": sorted(config.headers or {}),
        "oauth": sorted(config.oauth or {}),
    }
    stdio = descriptor.get("stdio")
    if isinstance(stdio, dict):
        argv = [str(value) for value in stdio.get("argv") or []]
        as_written = [str(written.get("command") or ""), *map(str, written.get("args") or [])]
        review["executable"] = stdio.get("executable")
        review["argv"] = _redact_argv(argv, as_written)
        review["sha256"] = (stdio.get("fingerprint") or {}).get("sha256")
    elif config.url:
        shown = _redact_expanded_url(config.url, written.get("url"))
        review["url"] = shown.replace("%3Credacted%3E", _REDACTED)
    else:
        review["execution"] = _execution(config.execution)
    helper = descriptor.get("headersHelper")
    if isinstance(helper, dict):
        try:
            as_written = shlex.split(str(written.get("headersHelper") or ""))
        except ValueError:
            as_written = []
        argv = [str(value) for value in helper.get("argv") or []]
        review["headers_helper"] = _redact_argv(argv, as_written or None)
    return review


def _source(group: list[Any], approval: str) -> dict[str, Any]:
    """One project file as ``koder mcp approve`` reviews it."""
    first = group[0]
    return {
        "path": first.source_path,
        "project_root": first.project_root,
        "execution_cwd": first.execution_cwd,
        "digest": first.source_digest,
        "approval": approval,
        "servers": [_reviewed(config) for config in group],
    }


def _project_entries(manager: Any, cwd: str):
    """Project servers as written, the review of each loadable file, and files that are damaged."""
    root = manager.project_boundary(cwd)
    groups = manager.project_source_config_groups(cwd)
    loaded = {(config.source_path, config.name): config for group in groups for config in group}
    approvals = {group[0].source_path: _approval(group[0]) for group in groups}
    entries: list[dict[str, Any]] = []
    damaged: list[str] = []
    for source in _project_files(cwd):
        try:
            definitions = _project_definitions(source)
        except ValueError as failure:
            damaged.append(str(failure))
            continue
        refusal = _source_refusal(source, root) if definitions else None
        for name in sorted(definitions):
            config = loaded.get((str(source), name))
            entry = _project_entry(manager, name, definitions[name], source, config)
            entry["problem"] = refusal or entry["problem"]
            entry["approval"] = approvals.get(str(source)) if config is not None else None
            entries.append(entry)
    sources = [_source(group, approvals[group[0].source_path]) for group in groups]
    return entries, sources, damaged


def _project_write_refusal(cwd: str) -> str | None:
    """Why ``<cwd>/.mcp.json`` is not edited here, if it is not."""
    path = Path(cwd) / PROJECT_FILE
    if path.is_symlink():
        return f"{path} is a symlink. Koder does not load it, and it is not edited here."
    error = read_object(path)[1]
    return f"{path}: {error}. Repair the file first." if error else None


def _scope_state(manager: Any, scope: str, cwd: str | None, error: str | None) -> dict[str, Any]:
    """Where a scope is kept, whether it can be written, and why it could not be read."""
    if scope == "project":
        path = str(Path(cwd or "") / PROJECT_FILE)
        refusal = _project_write_refusal(cwd or "")
    else:
        path = str(manager.config_manager.config_path)
        try:
            manager.config_manager.load()
            refusal = None
        except _UNREADABLE as failure:
            refusal = _unreadable(failure)
    return {"scope": scope, "path": path, "writable": refusal is None, "error": error or refusal}


async def _mark_overridden(manager: Any, servers: list[dict[str, Any]], cwd: str) -> None:
    """Note the entries that lose to a server of the same name in another scope or file."""
    try:
        effective = {config.name: config for config in await manager.list_servers(cwd=cwd)}
    except _UNREADABLE:
        return
    for entry in servers:
        winner = effective.get(entry["name"])
        scope = getattr(getattr(winner, "scope", None), "value", None)
        elsewhere = scope == "project" and winner.source_path != entry["source"]
        if winner is not None and (scope != entry["scope"] or elsewhere):
            entry["overridden_by"] = scope


async def _listing(cwd: str | None) -> dict[str, Any]:
    """Every server of every scope that applies to ``cwd``; without one, the user's only."""
    manager = _manager()
    servers: list[dict[str, Any]] = []
    scopes: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for scope in SCOPES if cwd else SCOPES[:1]:
        entries: list[dict[str, Any]] = []
        error = None
        try:
            if scope == "user":
                entries = await _user_entries(manager)
            elif scope == "local":
                entries = await _local_entries(manager, cwd)
            else:
                entries, sources, damaged = _project_entries(manager, cwd)
                error = "; ".join(damaged) or None
        except _UNREADABLE as failure:
            error = _unreadable(failure)
        servers.extend(entries)
        scopes.append(_scope_state(manager, scope, cwd, error))
    if cwd:
        await _mark_overridden(manager, servers, cwd)
    return {"cwd": cwd, "scopes": scopes, "servers": servers, "sources": sources}


# -- changes -----------------------------------------------------------------------


def _refuse_unwritable(scope: str, owner: str | None) -> None:
    refusal = _project_write_refusal(owner) if scope == "project" and owner else None
    if refusal:
        raise ApiError(409, refusal)


def _missing(name: str, scope: str, owner: str | None) -> ApiError:
    where = f" for {owner}" if owner else ""
    return ApiError(404, f"There is no server named {name} in the {scope} scope{where}.")


async def _add(scope: str, owner: str | None, server: dict[str, Any]) -> None:
    values = {"name": _new_name(server.get("name")), "transport_type": "stdio", **_changes(server)}
    config = _definition(_with_kept(values), scope)
    _refuse_unwritable(scope, owner)
    manager = _manager()
    # The manager looks at one project root; a parent's entry of the same name
    # would leave every session under it unable to read the local scope.
    if scope == "local" and await manager.server_exists(config.name, scope=scope, cwd=owner):
        raise ApiError(409, f"MCP server already exists in local scope: {config.name}")
    await manager.add_server(config, scope=scope, cwd=owner)


async def _stored(manager: Any, name: str, scope: str, owner: str | None):
    """The definition to change, as it is written; ``None`` when ``owner`` does not hold it."""
    if scope == "project":
        source = Path(owner or "") / PROJECT_FILE
        mapping = _project_definitions(source).get(name)
        if mapping is None:
            return None
        try:
            return _as_written(manager, name, mapping, source)
        except (ValueError, TypeError) as failure:
            raise ApiError(
                409, f"{name} is not a valid definition in {source}. Edit the file or remove it."
            ) from failure
    if scope == "local" and _local_owners(manager, owner or "").get(name) != owner:
        return None
    return await manager.get_server(name, scope=scope, cwd=owner)


def _cleared_by_switch(stored: Any, fields: dict[str, Any]) -> dict[str, Any]:
    """Empty values for what the other kind of transport used, when a request changes kind."""
    before = stored.transport_type.value
    after = fields.get("transport_type", before)
    if (before == "stdio") == (after == "stdio"):
        return {}
    if after == "stdio":
        return {"url": None, "headers": {}, "headers_helper": None, "oauth": None}
    return {"command": None, "args": [], "env_vars": {}}


async def _update(name: str, scope: str, owner: str | None, server: dict[str, Any]) -> None:
    """Replace the fields a request names; the rest of the definition stays as stored."""
    from koder_agent.mcp.server_config import MCPAddRequest

    if server.get("name") not in (None, name):
        raise ApiError(
            400, "A server cannot be renamed. Add it under the new name, then remove it."
        )
    _refuse_unwritable(scope, owner)
    manager = _manager()
    stored = await _stored(manager, name, scope, owner)
    if stored is None:
        raise _missing(name, scope, owner)
    fields = _changes(server)
    values = {field: getattr(stored, field) for field in MCPAddRequest.model_fields}
    values.update(_cleared_by_switch(stored, fields))
    values.update(fields)
    config = _definition(_with_kept(values, stored), scope)
    try:
        await manager.update_server(config, scope=scope, cwd=owner)
    except Exception:
        # The manager removes, then adds. If the add failed, put the old definition back.
        with suppress(Exception):
            await manager.add_server(stored, scope=scope, cwd=owner)
        raise


async def _remove(name: str, scope: str, owner: str | None) -> None:
    _refuse_unwritable(scope, owner)
    if not await _manager().remove_server(name, scope=scope, cwd=owner):
        raise _missing(name, scope, owner)


def _pasted(text: str, name: str) -> dict[str, Any]:
    """Definitions by name from pasted JSON.

    With ``name`` the JSON is one definition, as ``koder mcp add-json`` takes
    it. Without, it names its servers: a whole ``{"mcpServers": {...}}`` file
    or the object inside it.
    """
    try:
        data = json.loads(text)
    except ValueError as failure:
        raise ApiError(400, f"Not valid JSON: {failure}") from failure
    if not isinstance(data, dict):
        raise ApiError(400, "The JSON must be an object.")
    named = isinstance(data.get("mcpServers"), dict)
    single = any(isinstance(data.get(key), str) for key in ("command", "url", "type"))
    if name:
        if named or not single:
            raise ApiError(400, "With a name, the JSON must be one server definition.")
        return {name: data}
    if single and not named:
        raise ApiError(400, "This JSON is one definition without a name. Give the server a name.")
    servers = data["mcpServers"] if named else data
    if not servers or len(servers) > MAX_IMPORTED:
        raise ApiError(400, f"The JSON must name between 1 and {MAX_IMPORTED} servers.")
    return servers


async def _import(scope: str, owner: str | None, text: str, name: str) -> list[str]:
    """Add every pasted definition through ``import_json_server``, or none of them."""
    from koder_agent.mcp.server_config import MCPServerScope

    servers = _pasted(text, _new_name(name) if name else "")
    _refuse_unwritable(scope, owner)
    manager = _manager()
    for each, mapping in servers.items():
        _new_name(each)
        try:
            if not isinstance(mapping, dict):
                raise ValueError("the definition must be an object")
            config = manager._config_from_mapping(
                each, mapping, scope=MCPServerScope(scope), source_path="", expand_env=False
            )
        except (ValueError, TypeError) as failure:
            raise ApiError(400, f"{each}: {_definition_problem(failure)}") from failure
        _check(config, scope)
        if await _stored(manager, each, scope, owner) is not None or (
            scope == "local" and await manager.server_exists(each, scope=scope, cwd=owner)
        ):
            raise ApiError(409, f"MCP server already exists in {scope} scope: {each}")
    added: list[str] = []
    try:
        for each, mapping in servers.items():
            await manager.import_json_server(each, json.dumps(mapping), scope=scope, cwd=owner)
            added.append(each)
    except Exception:
        for each in reversed(added):
            with suppress(Exception):
                await manager.remove_server(each, scope=scope, cwd=owner)
        raise
    return added


# -- project approval --------------------------------------------------------------


def _declared(cwd: str, name: str) -> bool:
    """Whether some ``.mcp.json`` that applies to ``cwd`` names this server."""
    for source in _project_files(cwd):
        with suppress(ValueError):
            if name in _project_definitions(source):
                return True
    return False


async def _decide(name: str, cwd: str, decision: str, digest: str) -> dict[str, Any]:
    """Record a decision about the file that defines a project server.

    Approval is the runtime's: it covers one file at one digest, so every
    server in that file is approved or rejected together. ``reset`` forgets
    every decision for the project, as ``koder mcp reset-project-choices`` does.
    """
    from koder_agent.mcp.project_approvals import reset_project_choices, set_project_approval

    manager = _manager()
    if decision == "reset":
        return {"reset": reset_project_choices(project_root=manager.project_boundary(cwd))}
    groups = manager.project_source_config_groups(cwd)
    group = next((g for g in reversed(groups) if any(c.name == name for c in g)), None)
    if group is None:
        if _declared(cwd, name):
            raise ApiError(409, f"Koder does not load {name}, so there is nothing to approve.")
        raise _missing(name, "project", cwd)
    first = group[0]
    if digest and digest != first.source_digest:
        raise ApiError(409, f"{first.source_path} changed since it was shown. Review it again.")
    set_project_approval(
        project_root=first.project_root,
        source_path=first.source_path,
        source_digest=first.source_digest,
        approved=decision == "approve",
    )
    return {}


# -- testing a connection: the gateway's side --------------------------------------


def _failed(error: str, output: str = "") -> dict[str, Any]:
    return {"ok": False, "tools": [], "error": error, "output": output or None}


async def _presence(name: str, scope: str, cwd: str) -> bool | None:
    """True when the runtime loads the server, False when a file only declares it, else None."""
    if await _manager().server_exists(name, scope=scope, cwd=cwd):
        return True
    return False if scope == "project" and _declared(cwd, name) else None


def _slots() -> asyncio.Semaphore:
    """The few test processes that may run at once on this loop."""
    return _test_slots.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(MAX_TESTS))


async def _stopped(process: asyncio.subprocess.Process) -> None:
    """Make sure the test process, and what it started in its group, is gone."""
    if process.returncode is None:
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
    with suppress(Exception):
        await asyncio.wait_for(process.wait(), 5)


def _reported(output: bytes, errors: bytes, code: int | None) -> dict[str, Any]:
    """The result the test process printed, or what is known about why it printed none."""
    for line in reversed(output.decode("utf-8", "replace").splitlines()):
        with suppress(ValueError):
            result = json.loads(line)
            if isinstance(result, dict) and isinstance(result.get("ok"), bool):
                return result
    last = (errors.decode("utf-8", "replace").strip().splitlines() or [""])[-1][:300]
    return _failed(f"The test ended without a result (exit code {code}). {last}".strip())


async def _test(name: str, scope: str, cwd: str) -> dict[str, Any]:
    """Run the test process in ``cwd`` and return its result; stop it when it overruns."""
    limit = TEST_TIMEOUT + TEST_OVERHEAD
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",  # The project's own modules must not shadow the runtime's.
        "-m",
        __name__,
        cwd=cwd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=os.name == "posix",
    )
    request = {"name": name, "scope": scope, "cwd": cwd, "timeout": TEST_TIMEOUT}
    try:
        answer = process.communicate(json.dumps(request).encode())
        output, errors = await asyncio.wait_for(answer, limit)
    except asyncio.TimeoutError:
        return _failed(f"The test did not finish within {limit:g} seconds and was stopped.")
    finally:
        await _stopped(process)
    return _reported(output, errors, process.returncode)


# -- testing a connection: the test process ----------------------------------------


def _single_attempt():
    """A connection owner that tries once and lets the failure through.

    The loader's own owner retries with backoff and then reports only how
    often it tried. A test wants the first failure as the transport gave it.
    """
    from koder_agent.mcp.reconnection import ReconnectionManager

    class SingleAttempt(ReconnectionManager):
        async def reconnect_with_backoff(self, connect_fn):
            await connect_fn()
            return True

    return SingleAttempt()


def _clip(text: Any, limit: int) -> str:
    value = "" if text is None else str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


async def _connected_tools(config: Any, attempt: Any) -> list[dict[str, str]]:
    """Connect as the agent's loader does and return the tools a session would get."""
    from koder_agent.mcp.server_factory import MCPServerFactory

    server, _ = await MCPServerFactory.create_and_connect_with_retry(
        config, trusted=True, reconnection_manager=attempt
    )
    tools = await server.list_tools()
    return [
        {"name": _clip(tool.name, 200), "description": _clip(tool.description, 400)}
        for tool in tools[:MAX_TOOLS]
    ]


def _connect_refusal(manager: Any, config: Any) -> str | None:
    """Why a session would not start connecting to ``config``, if it would not."""
    project = getattr(config.scope, "value", None) == "project"
    if project and not manager.revalidate_project_config(config):
        return (
            f"Approval required for project MCP server '{config.name}' from "
            f"{config.source_path}. Review and approve that file to enable it."
        )
    if config.oauth and config.url and _signed_in(config) is False:
        return (
            "This server signs in with OAuth and no sign-in is saved. Koder opens the sign-in "
            "page in a browser on the machine it runs on when a session connects to the server."
        )
    return None


def _reason(failure: BaseException) -> str:
    """What stopped a connection, in the words of whatever stopped it."""
    if isinstance(failure, BaseExceptionGroup):
        return "; ".join(dict.fromkeys(_reason(inner) for inner in failure.exceptions))
    return str(failure).strip() or type(failure).__name__


def _scrubber(config: Any) -> Callable[[str], str]:
    """Hide the server's own secrets in text it, or the transport, produced."""
    from koder_agent.harness.mcp.commands import _is_secret_name, _redact_argv
    from koder_agent.mcp.oauth import MCPOAuthConfig

    secrets = [value for name, value in (config.env_vars or {}).items() if _is_secret_name(name)]
    secrets += list((config.headers or {}).values())
    secrets.append(getattr(MCPOAuthConfig.from_dict(config.oauth), "client_secret", None) or "")
    argv = [config.command or "", *(config.args or [])]
    for written, shown in zip(argv, _redact_argv(argv)):
        if shown != written:  # ``<redacted>`` or ``NAME=<redacted>``
            secrets.append(written.partition("=")[2] if "=" in shown else written)
    secrets = [secret for secret in secrets if len(secret) >= 6]
    shown_url = _shown_url(config.url) if config.url else ""

    def scrub(text: str) -> str:
        if config.url and shown_url != config.url:
            text = text.replace(config.url, shown_url)
        for secret in secrets:
            text = text.replace(secret, _REDACTED)
        return text

    return scrub


def _log_since(path: Path, start: int) -> str:
    """What a stdio server wrote to its log from ``start`` on, without the runtime's marker."""
    try:
        with path.open("rb") as log:
            log.seek(max(start, log.seek(0, os.SEEK_END) - 16 * OUTPUT_LIMIT))
            text = log.read().decode("utf-8", "replace")
    except OSError:
        return ""
    lines = [line for line in text.splitlines() if not _LOG_MARKER.fullmatch(line)]
    return "\n".join(lines).strip()[-OUTPUT_LIMIT:]


async def _probe(name: str, scope: str, cwd: str, timeout: float) -> dict[str, Any]:
    """Connect to one server as a session in ``cwd`` would, list its tools and disconnect."""
    from koder_agent.mcp.server_factory import mcp_stderr_log_path
    from koder_agent.ui.frontend import claim_process

    # As a session worker does: a stdio server's stderr goes to its log, not to ours.
    claim_process()
    manager = _manager()
    config = await manager.get_server(name, scope=scope, cwd=cwd)
    if config is None:
        return _failed("Koder does not load this server.")
    refusal = _connect_refusal(manager, config)
    if refusal:
        return _failed(refusal)
    scrub = _scrubber(config)
    log = mcp_stderr_log_path(config.name)
    start = log.stat().st_size if log.exists() else 0
    attempt = _single_attempt()
    try:
        tools = await asyncio.wait_for(_connected_tools(config, attempt), timeout)
    except asyncio.TimeoutError:
        error = f"No answer within {timeout:g} seconds."
    except Exception as failure:  # noqa: BLE001 - whatever stopped the connection is the result
        error = _reason(failure)
    else:
        return {"ok": True, "tools": tools, "error": None, "output": None}
    finally:
        # A server that will not close is the gateway's to stop.
        with suppress(Exception):
            await asyncio.wait_for(attempt.cleanup(), 5)
    return _failed(scrub(error), scrub(_log_since(log, start)))


def _probe_main() -> int:
    """The test process: one request on stdin, one JSON result on stdout."""
    logging.basicConfig(level=logging.FATAL)  # As the command line: the result is the report.
    request = json.loads(sys.stdin.read())
    result = asyncio.run(_probe(**request))
    sys.stdout.write(json.dumps(result) + "\n")
    sys.stdout.flush()
    return 0


# -- handlers ----------------------------------------------------------------------


def _server_body(body: dict[str, Any]) -> dict[str, Any]:
    server = body.get("server")
    if not isinstance(server, dict):
        raise ApiError(400, "`server` must be an object.")
    return server


async def list_servers(request: web.Request) -> web.Response:
    view = _directories(request, "user")[1]
    return json_response(await _runtime(lambda: _listing(view)))


async def add_server(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = _scope_of(body.get("scope"))
    owner, view = _directories(request, scope, body.get("cwd"))
    server = _server_body(body)

    async def work() -> dict[str, Any]:
        await _add(scope, owner, server)
        return await _listing(view)

    return json_response(await _runtime(work), status=201)


async def update_server(request: web.Request) -> web.Response:
    body = await read_json(request)
    name = _route_name(request)
    scope = _scope_of(body.get("scope"))
    owner, view = _directories(request, scope, body.get("cwd"))
    server = _server_body(body)

    async def work() -> dict[str, Any]:
        await _update(name, scope, owner, server)
        return await _listing(view)

    return json_response(await _runtime(work))


async def remove_server(request: web.Request) -> web.Response:
    name = _route_name(request)
    scope = _scope_of(request.query.get("scope"))
    owner, view = _directories(request, scope)

    async def work() -> dict[str, Any]:
        await _remove(name, scope, owner)
        return await _listing(view)

    return json_response(await _runtime(work))


async def import_servers(request: web.Request) -> web.Response:
    body = await read_json(request)
    scope = _scope_of(body.get("scope"))
    owner, view = _directories(request, scope, body.get("cwd"))
    text = text_field(body, "json", limit=MAX_IMPORT_CHARS)
    name = text_field(body, "name", required=False, limit=128).strip()

    async def work() -> dict[str, Any]:
        added = await _import(scope, owner, text, name)
        return {**await _listing(view), "added": added}

    return json_response(await _runtime(work), status=201)


async def decide_approval(request: web.Request) -> web.Response:
    body = await read_json(request)
    name = _route_name(request)
    decision = body.get("decision")
    if decision not in ("approve", "reject", "reset"):
        raise ApiError(400, "`decision` must be approve, reject or reset.")
    cwd = _directories(request, "project", body.get("cwd"))[1]
    digest = text_field(body, "digest", required=False, limit=128)

    async def work() -> dict[str, Any]:
        outcome = await _decide(name, cwd, decision, digest)
        return {**await _listing(cwd), **outcome}

    return json_response(await _runtime(work))


async def test_server(request: web.Request) -> web.Response:
    body = await read_json(request)
    name = _route_name(request)
    scope = _scope_of(body.get("scope"))
    owner, view = _directories(request, scope, body.get("cwd"))
    # A session starts its servers in its project; without one, where the gateway runs.
    cwd = view or project_directory(request)
    present = await _runtime(lambda: _presence(name, scope, cwd))
    if present is None:
        raise _missing(name, scope, owner)
    if not present:
        return json_response(_failed("Koder does not load this server, so it cannot be tested."))
    async with _slots():
        return json_response(await _test(name, scope, cwd))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/mcp", list_servers)
    routes.add_post("/api/mcp", add_server)
    routes.add_post("/api/mcp/import", import_servers)
    routes.add_put("/api/mcp/{name}", update_server)
    routes.add_delete("/api/mcp/{name}", remove_server)
    routes.add_post("/api/mcp/{name}/test", test_server)
    routes.add_post("/api/mcp/{name}/approval", decide_approval)


if __name__ == "__main__":
    raise SystemExit(_probe_main())
