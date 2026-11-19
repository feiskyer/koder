"""Request validation shared by the HTTP, streaming and Codex endpoints."""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass
from urllib.parse import quote, unquote_to_bytes, urlsplit

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
EXEC_FIELDS = frozenset({"command", "cwd", "env", "stdin", "timeoutMs", "maxOutputBytes"})


class InvalidRequestError(ValueError):
    """A request field is malformed or out of range."""


def integral(value, low: int, high: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidRequestError(f"{name} must be an integer")
    if isinstance(value, float) and not value.is_integer():
        raise InvalidRequestError(f"{name} must be an integer")
    if not low <= value <= high:
        raise InvalidRequestError(f"{name} must be between {low} and {high}")
    return int(value)


def text(value, name: str, *, limit: int, nul: bool = False) -> str:
    if not isinstance(value, str):
        raise InvalidRequestError(f"{name} must be a string")
    if not nul and "\0" in value:
        raise InvalidRequestError(f"{name} must not contain NUL")
    if len(value.encode("utf-8", "surrogatepass")) > limit:
        raise InvalidRequestError(f"{name} is too long")
    return value


def environment(value, name: str = "env") -> dict[str, str]:
    if not isinstance(value, dict):
        raise InvalidRequestError(f"{name} must be an object")
    if len(value) > 128:
        raise InvalidRequestError(f"{name} has too many entries")
    total = 0
    for key, item in value.items():
        if not NAME.match(key):
            raise InvalidRequestError(f"{name} has an invalid variable name")
        text(item, f"{name} value", limit=32768)
        total += len(key.encode()) + len(item.encode()) + 2
    if total > 32768:
        raise InvalidRequestError(f"{name} is too large")
    return dict(value)


def absolute(value, name: str) -> str:
    path = text(value, name, limit=4096)
    if not path.startswith("/"):
        raise InvalidRequestError(f"{name} must be an absolute guest path")
    return path


@dataclass(frozen=True)
class ExecRequest:
    command: str
    cwd: str | None
    env: dict[str, str]
    stdin: str | bool
    timeout_ms: int
    max_output: int


def exec_request(data, *, stream: bool = False) -> ExecRequest:
    if not isinstance(data, dict):
        raise InvalidRequestError("the request must be a JSON object")
    unknown = set(data) - EXEC_FIELDS
    if unknown:
        raise InvalidRequestError("unknown field")
    if "command" not in data:
        raise InvalidRequestError("command is required")
    command = text(data["command"], "command", limit=65536)
    if not command.strip():
        raise InvalidRequestError("command must not be blank")
    cwd = absolute(data["cwd"], "cwd") if "cwd" in data else None
    if stream:
        stdin = data.get("stdin", True)
        if not isinstance(stdin, bool):
            raise InvalidRequestError("stdin must be a boolean")
    else:
        stdin = text(data.get("stdin", ""), "stdin", limit=32768, nul=True)
    return ExecRequest(
        command,
        cwd,
        environment(data.get("env", {})),
        stdin,
        integral(data.get("timeoutMs", 30000), 1, 300000, "timeoutMs"),
        integral(data.get("maxOutputBytes", 4194304), 1, 16777216, "maxOutputBytes"),
    )


def canonical_base64(value, *, limit: int) -> bytes:
    if not isinstance(value, str):
        raise InvalidRequestError("data must be base64 text")
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise InvalidRequestError("invalid base64") from None
    if base64.b64encode(data).decode("ascii") != value:
        raise InvalidRequestError("noncanonical base64")
    if len(data) > limit:
        raise InvalidRequestError("chunk is too large")
    return data


def file_path(value) -> str:
    """Decode a strict local file URI to an absolute guest path."""
    if not isinstance(value, str) or "\\" in value or any(ord(c) < 32 for c in value):
        raise InvalidRequestError("path must be a local file URI")
    parts = urlsplit(value)
    if (
        parts.scheme != "file"
        or parts.netloc not in {"", "localhost"}
        or not value.startswith(("file:///", "file://localhost/"))
        or parts.query
        or parts.fragment
        or "?" in value
        or "#" in value
    ):
        raise InvalidRequestError("path must be a local file URI")
    raw = parts.path
    if re.search(r"%(?![0-9A-Fa-f]{2})", raw) or re.search(r"%2[Ff]", raw):
        raise InvalidRequestError("path has a malformed or encoded-slash escape")
    try:
        path = unquote_to_bytes(raw).decode("utf-8")
    except UnicodeDecodeError:
        raise InvalidRequestError("path is not UTF-8") from None
    if any(ord(c) < 32 for c in path) or len(path.encode()) > 4096 or not path.startswith("/"):
        raise InvalidRequestError("path is invalid")
    return path


def file_uri(path: str) -> str:
    return "file://" + quote(path, safe="/!~*'()")
