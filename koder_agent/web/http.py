"""What every gateway handler shares: errors, JSON bodies and the project directory."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable, TypeVar

from aiohttp import web

from .supervisor import Supervisor

SUPERVISOR: web.AppKey[Supervisor] = web.AppKey("supervisor", Supervisor)
SETTINGS: web.AppKey[dict] = web.AppKey("settings", dict)

_T = TypeVar("_T")


class ApiError(web.HTTPException):
    """An error the client shows as written."""

    def __init__(self, status: int, message: str) -> None:
        self.status_code = status
        super().__init__(
            text=json.dumps({"error": message}, ensure_ascii=False),
            content_type="application/json",
        )


def json_response(payload: Any, *, status: int = 200) -> web.Response:
    return web.json_response(
        payload,
        status=status,
        dumps=lambda value: json.dumps(value, ensure_ascii=False, default=str),
    )


async def read_json(request: web.Request) -> dict[str, Any]:
    if not request.can_read_body:
        return {}
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError) as error:
        raise ApiError(400, "The request body is not valid JSON.") from error
    if not isinstance(payload, dict):
        raise ApiError(400, "The request body must be a JSON object.")
    return payload


def directory(value: Any, *, fallback: str) -> str:
    """``value`` (or ``fallback``) as an existing absolute directory."""
    path = Path(os.path.expanduser(str(value or fallback)))
    if not path.is_absolute():
        raise ValueError("The project directory must be an absolute path.")
    if not path.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")
    return str(path.resolve())


def project_directory(request: web.Request, value: Any = None) -> str:
    """The project a request is about: ``value``, its ``cwd`` query, or the gateway's."""
    try:
        return directory(value or request.query.get("cwd"), fallback=request.app[SETTINGS]["cwd"])
    except (ValueError, OSError) as error:
        raise ApiError(400, str(error)) from error


async def blocking(function: Callable[..., _T], *arguments: Any, **keywords: Any) -> _T:
    """Run file and subprocess work off the event loop."""
    return await asyncio.to_thread(function, *arguments, **keywords)


def text_field(body: dict[str, Any], name: str, *, required: bool = True, limit: int = 4096) -> str:
    """A bounded string from a request body."""
    value = body.get(name)
    if value is None or value == "":
        if required:
            raise ApiError(400, f"`{name}` is required.")
        return ""
    if not isinstance(value, str):
        raise ApiError(400, f"`{name}` must be a string.")
    if len(value) > limit:
        raise ApiError(400, f"`{name}` is too long.")
    return value
