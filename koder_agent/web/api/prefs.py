"""Interface preferences kept in ``~/.koder/web.json`` so every browser shares them.

These are choices about the web client itself (text size, notifications,
shortcuts). Anything the command line also reads lives in ``config.yaml`` or
``settings.json`` and is served by the configuration endpoints instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aiohttp import web

from ..http import ApiError, blocking, json_response, read_json

MAX_PREFS_BYTES = 64 * 1024


def prefs_path() -> Path:
    return Path.home() / ".koder" / "web.json"


def _read() -> dict[str, Any]:
    try:
        data = json.loads(prefs_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict[str, Any]) -> dict[str, Any]:
    from koder_agent.utils.atomic_file import write_text_atomic

    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if len(text.encode("utf-8")) > MAX_PREFS_BYTES:
        raise ApiError(413, "The preferences are too large.")
    path = prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, text)
    return data


async def get_prefs(_request: web.Request) -> web.Response:
    return json_response({"prefs": await blocking(_read)})


async def put_prefs(request: web.Request) -> web.Response:
    body = await read_json(request)
    prefs = body.get("prefs")
    if not isinstance(prefs, dict):
        raise ApiError(400, "`prefs` must be an object.")
    return json_response({"prefs": await blocking(_write, prefs)})


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/prefs", get_prefs)
    routes.add_put("/api/prefs", put_prefs)
