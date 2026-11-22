"""``config.yaml`` as data: its schema, its values and edits to single keys.

Reads and writes go through the configuration service the command line uses,
so validation, the write lock, backups and ``ConfigChange`` hooks all apply.
Stored secrets never leave the gateway: a secret is reported as present or
absent and can only be replaced or cleared.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml
from aiohttp import web
from pydantic import ValidationError

from ..http import ApiError, blocking, json_response, read_json

# Managed on their own pages, with their own masking rules.
_ELSEWHERE = ("mcp_servers", "mcp_local_projects")
_SECRET = re.compile(r"(?i)(api_key|token|secret|password)$")


def _is_secret(dotted: str) -> bool:
    return bool(_SECRET.search(dotted.rsplit(".", 1)[-1]))


def _mask(value: Any, prefix: str = "") -> Any:
    if isinstance(value, dict):
        return {
            key: _mask(item, f"{prefix}.{key}" if prefix else str(key))
            for key, item in value.items()
        }
    if prefix and _is_secret(prefix):
        return {"$secret": True, "set": bool(value)}
    return value


def _manager():
    from koder_agent.config import get_config_manager

    return get_config_manager()


def _env_overrides() -> dict[str, dict[str, Any]]:
    from koder_agent.harness.config.commands import _EFFECTIVE_ENV_KEYS

    return {
        dotted: {"name": name, "active": name in os.environ}
        for dotted, name in _EFFECTIVE_ENV_KEYS.items()
    }


def _effective_env_values() -> dict[str, str]:
    from koder_agent.harness.config.commands import _EFFECTIVE_ENV_KEYS

    return {
        dotted: os.environ[name]
        for dotted, name in _EFFECTIVE_ENV_KEYS.items()
        if name in os.environ and not _is_secret(dotted)
    }


def _describe() -> dict[str, Any]:
    from koder_agent.harness.config.schema import RuntimeConfig

    manager = _manager()
    path = Path(manager.config_path)
    error = None
    try:
        config = manager.load()
    except (ValidationError, yaml.YAMLError, ValueError, TypeError) as failure:
        # A file edited by hand into an invalid state is still shown and repairable.
        config = RuntimeConfig()
        error = str(failure)
    values = config.model_dump(exclude_none=False)
    defaults = RuntimeConfig().model_dump(exclude_none=False)
    for key in _ELSEWHERE:
        values.pop(key, None)
        defaults.pop(key, None)
    schema = RuntimeConfig.model_json_schema()
    for key in _ELSEWHERE:
        schema.get("properties", {}).pop(key, None)
    return {
        "path": str(path),
        "exists": path.exists(),
        "schema": schema,
        "values": _mask(values),
        "defaults": _mask(defaults),
        "env": _env_overrides(),
        "effective": _effective_env_values(),
        "error": error,
    }


def _walk(data: dict[str, Any], dotted: str) -> tuple[dict[str, Any], str]:
    """The mapping that holds ``dotted`` and its last segment; unknown keys are refused."""
    keys = dotted.split(".")
    if not dotted or keys[0] in _ELSEWHERE:
        raise ApiError(400, f"`{dotted}` is not set here.")
    current: Any = data
    for key in keys[:-1]:
        if not isinstance(current, dict) or key not in current:
            raise ApiError(400, f"Unknown configuration key: {dotted}")
        if current[key] is None:
            current[key] = {}
        current = current[key]
    if not isinstance(current, dict) or keys[-1] not in current:
        raise ApiError(400, f"Unknown configuration key: {dotted}")
    return current, keys[-1]


def _validation_message(failure: ValidationError) -> str:
    parts = []
    for item in failure.errors()[:6]:
        where = ".".join(str(piece) for piece in item.get("loc", ()))
        parts.append(f"{where}: {item.get('msg', 'invalid value')}")
    return "; ".join(parts) or "The configuration is not valid."


def _apply(changes: dict[str, Any], removals: list[str]) -> dict[str, Any]:
    from koder_agent.harness.config.schema import RuntimeConfig

    manager = _manager()
    try:
        current = manager.load()
    except (ValidationError, yaml.YAMLError, ValueError, TypeError) as failure:
        raise ApiError(
            409, f"config.yaml is not valid; repair the file first ({failure})."
        ) from failure
    data = current.model_dump(exclude_none=False)
    defaults = RuntimeConfig().model_dump(exclude_none=False)
    for dotted, value in changes.items():
        if isinstance(value, dict) and value.get("$secret"):
            continue  # The mask sent back unchanged.
        holder, key = _walk(data, dotted)
        holder[key] = value
    for dotted in removals:
        holder, key = _walk(data, dotted)
        default_holder, _ = _walk(copy.deepcopy(defaults), dotted)
        holder[key] = default_holder.get(key)
    try:
        updated = RuntimeConfig(**data)
    except ValidationError as failure:
        raise ApiError(400, _validation_message(failure)) from failure
    try:
        manager.save(updated)
    except (RuntimeError, OSError, ValueError) as failure:
        raise ApiError(409, str(failure)) from failure
    return _describe()


async def get_config(_request: web.Request) -> web.Response:
    return json_response(await blocking(_describe))


async def patch_config(request: web.Request) -> web.Response:
    body = await read_json(request)
    changes = body.get("set") or {}
    removals = body.get("unset") or []
    if not isinstance(changes, dict) or not isinstance(removals, list):
        raise ApiError(400, "`set` must be an object and `unset` a list.")
    if not changes and not removals:
        raise ApiError(400, "Nothing to change.")
    return json_response(await blocking(_apply, changes, [str(item) for item in removals]))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/config", get_config)
    routes.add_patch("/api/config", patch_config)
