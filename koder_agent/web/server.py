"""The ``koder web`` gateway: static client, session API and the event socket.

Everything under ``/api`` requires the launch token (as the cookie set by
opening the launch URL, or as a bearer token). Requests must also name this
server in ``Host`` and, when they carry an ``Origin``, come from it; a page on
another site therefore cannot reach a session even while the cookie exists.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import shlex
import signal
import sys
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from . import store
from .api import register_all
from .http import SETTINGS, SUPERVISOR, ApiError, json_response, read_json
from .http import directory as _directory
from .supervisor import LiveSession, SessionError, SessionOptions, Supervisor

logger = logging.getLogger(__name__)

COOKIE = "koder_web"
STATIC_DIR = Path(__file__).parent / "static"
MAX_BODY = 48 * 1024 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_CLIENT_ROUTE = re.compile(r"/(s/[^/\\]+|settings(/[a-z-]+)?|automations|inbox)?")
# A missing file of these types is a 404; any other unknown path is a client route.
_FILE_SUFFIXES = {
    ".js",
    ".css",
    ".map",
    ".json",
    ".txt",
    ".ico",
    ".png",
    ".svg",
    ".jpg",
    ".webp",
    ".woff2",
    ".webmanifest",
    ".py",
}


# -- request trust ---------------------------------------------------------------


def _hostname(value: str) -> str:
    host = value.strip().lower()
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def _authorized(request: web.Request) -> bool:
    token = request.app[SETTINGS]["token"]
    offered = request.cookies.get(COOKIE, "")
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer "):
        offered = header[7:].strip()
    return bool(offered) and hmac.compare_digest(offered.encode(), token.encode())


@web.middleware
async def trust_middleware(request: web.Request, handler):
    settings = request.app[SETTINGS]
    allowed = settings["allowed_hosts"]
    if allowed is not None and _hostname(request.headers.get("Host", "")) not in allowed:
        raise ApiError(403, "This address is not served here.")
    origin = request.headers.get("Origin")
    is_socket = request.headers.get("Upgrade", "").lower() == "websocket"
    if origin and (request.method in _UNSAFE_METHODS or is_socket):
        if urlsplit(origin).netloc.lower() != request.headers.get("Host", "").lower():
            raise ApiError(403, "Cross-origin requests are not accepted.")
    if request.headers.get("Sec-Fetch-Site", "").lower() == "cross-site" and (
        request.method in _UNSAFE_METHODS or request.path.startswith("/api/")
    ):
        raise ApiError(403, "Cross-site requests are not accepted.")
    if request.path.startswith("/api/") and not _authorized(request):
        raise ApiError(401, "Open the link printed by `koder web` to sign in.")
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except SessionError as error:
        raise ApiError(409, str(error)) from error
    except (ValueError, FileNotFoundError, NotADirectoryError, PermissionError) as error:
        raise ApiError(400, str(error)) from error
    except Exception as error:
        logger.exception("Request failed: %s %s", request.method, request.path)
        raise ApiError(500, f"{type(error).__name__}: {error}") from error


# -- sessions ---------------------------------------------------------------------


# Parsed session options that would make the worker something other than one
# interactive session.
_NOT_A_SESSION_OPTION = (
    "prompt",
    "print_prompt",
    "continue_session",
    "resume",
    "resume_all",
    "version",
    "image",
    "json_schema",
)
_SESSION_ID = re.compile(r"[^\x00-\x1f\x7f/\\]{1,128}")


def _session_arguments(value: Any) -> list[str]:
    """Extra ``koder`` options for a session, checked by the CLI's own parser."""
    if not value:
        return []
    if isinstance(value, str):
        try:
            value = shlex.split(value)
        except ValueError as error:
            raise ValueError(f"Could not read the session options: {error}") from error
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("Session options must be a list of strings.")
    from koder_agent.cli import _build_cli_parser

    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
            parsed = _build_cli_parser(None).parse_args(["--session", "placeholder", *value])
    except SystemExit:
        lines = errors.getvalue().strip().splitlines()
        raise ValueError(lines[-1] if lines else "Unsupported session options.") from None
    if parsed.session != "placeholder" or any(
        getattr(parsed, name, None) for name in _NOT_A_SESSION_OPTION
    ):
        raise ValueError("A web session takes session options only, not a prompt or another mode.")
    return list(value)


async def _options_for(request: web.Request, session_id: str) -> SessionOptions:
    supervisor = request.app[SUPERVISOR]
    draft = supervisor.drafts.get(session_id)
    if draft is not None:
        return draft
    stored = await store.session_summary(session_id)
    if stored is None:
        raise ApiError(404, "No such session.")
    cwd = stored.get("cwd") or request.app[SETTINGS]["cwd"]
    if not Path(cwd).is_dir():
        raise ApiError(409, f"The session's directory is unavailable: {cwd}")
    return SessionOptions(cwd=cwd)


def _held(holder: Any) -> dict[str, Any]:
    return {"kind": holder.kind, "pid": holder.pid}


async def _ensure(request: web.Request) -> LiveSession:
    session_id = request.match_info["id"]
    supervisor = request.app[SUPERVISOR]
    session = supervisor.live(session_id)
    if session is None:
        from koder_agent.harness import session_presence

        # A session a terminal is driving is read here, not written. A worker
        # of this gateway that was just stopped gets a moment to let go.
        holder = await asyncio.to_thread(session_presence.holder, session_id)
        for _ in range(20):
            if holder is None or holder.kind != "web":
                break
            await asyncio.sleep(0.1)
            holder = await asyncio.to_thread(session_presence.holder, session_id)
        if holder is not None:
            raise ApiError(409, session_presence.describe(session_id, holder))
        session = await supervisor.ensure(session_id, await _options_for(request, session_id))
    return session


def _live(request: web.Request) -> LiveSession:
    session = request.app[SUPERVISOR].live(request.match_info["id"])
    if session is None:
        raise ApiError(409, "The session is not running.")
    return session


async def list_sessions(request: web.Request) -> web.Response:
    supervisor = request.app[SUPERVISOR]
    sessions = {
        item["id"]: {**item, "live": False, "state": "stored"}
        for item in await store.list_sessions()
    }
    for session_id, options in supervisor.drafts.items():
        sessions.setdefault(
            session_id,
            {
                "id": session_id,
                "title": None,
                "cwd": options.cwd,
                "agent": options.agent,
                "messages": 0,
            },
        ).update(live=False, state="draft")
    for session_id, live in supervisor.sessions.items():
        item = sessions.setdefault(session_id, {"id": session_id, "messages": 0})
        summary = live.summary()
        item.update(live=summary["live"], state=summary["state"], activity=summary["activity"])
        item["cwd"] = item.get("cwd") or summary["cwd"]
        item["title"] = summary["title"] or item.get("title")
    from koder_agent.harness import session_presence

    idle = [session_id for session_id in sessions if session_id not in supervisor.sessions]
    for session_id, holder in (await asyncio.to_thread(session_presence.holders, idle)).items():
        sessions[session_id]["held"] = _held(holder)
    return json_response({"sessions": list(sessions.values())})


async def create_session(request: web.Request) -> web.Response:
    from koder_agent.utils.sessions import default_session_local_ms

    body = await read_json(request)
    settings = request.app[SETTINGS]
    options = SessionOptions(
        cwd=_directory(body.get("cwd"), fallback=settings["cwd"]),
        agent=str(body["agent"]) if body.get("agent") else None,
        bare=bool(body.get("bare")),
        system_prompt=str(body["system_prompt"]) if body.get("system_prompt") else None,
        append_system_prompt=(
            str(body["append_system_prompt"]) if body.get("append_system_prompt") else None
        ),
        plugin_dirs=[str(path) for path in body.get("plugin_dirs") or []],
        channels=str(body["channels"]) if body.get("channels") else None,
        name=str(body["name"]) if body.get("name") else None,
        args=_session_arguments(body.get("args")),
    )
    mode = body.get("permission_mode")
    if mode:
        from koder_agent.harness.permissions.modes import PermissionMode

        # The same choice `KODER_PERMISSION_MODE` makes when a terminal session starts.
        options.env["KODER_PERMISSION_MODE"] = PermissionMode(str(mode)).value
    model = body.get("model")
    if model is not None and str(model).strip():
        options.env["KODER_MODEL"] = str(model).strip()
    effort = body.get("reasoning_effort")
    if effort is not None and str(effort).strip():
        chosen_effort = str(effort).strip().lower()
        allowed_efforts = {"none", "minimal", "low", "medium", "high", "xhigh", "max", "auto"}
        if chosen_effort not in allowed_efforts:
            raise ValueError(f"Unknown reasoning effort: {effort}")
        if chosen_effort != "auto":
            options.env["KODER_REASONING_EFFORT"] = chosen_effort
    # A chosen id names the session as `koder --session <id>` does; an existing
    # one is opened with these options instead of being replaced.
    session_id = str(body.get("id") or "") or default_session_local_ms()
    if not _SESSION_ID.fullmatch(session_id):
        raise ValueError("A session id is 1 to 128 characters without slashes.")
    supervisor = request.app[SUPERVISOR]
    if supervisor.live(session_id) is not None:
        raise ApiError(409, "That session is already running.")
    supervisor.draft(session_id, options)
    return json_response({"id": session_id, "cwd": options.cwd}, status=201)


async def _snapshot(request: web.Request, session_id: str) -> dict[str, Any]:
    supervisor = request.app[SUPERVISOR]
    live = supervisor.sessions.get(session_id)
    if live is not None:
        return {
            "session": session_id,
            "live": not live.closed,
            "state": live.state,
            "seq": live.seq,
            "cwd": live.options.cwd,
            "snapshot": live.snapshot.to_dict(),
        }
    draft = supervisor.drafts.get(session_id)
    stored = None if draft is not None else await store.session_summary(session_id)
    if draft is None and stored is None:
        raise ApiError(404, "No such session.")
    blocks, omitted = ([], 0) if draft is not None else await store.stored_history(session_id)
    from koder_agent.harness import session_presence

    holder = await asyncio.to_thread(session_presence.holder, session_id)
    return {
        "session": session_id,
        "live": False,
        "state": "draft" if draft is not None else "stored",
        "seq": 0,
        "cwd": draft.cwd if draft is not None else stored.get("cwd"),
        "held": _held(holder) if holder is not None else None,
        "snapshot": {
            "blocks": blocks,
            "omitted": omitted,
            "requests": [],
            "queue": [],
            "status": {"title": stored.get("title") if stored else None},
            "commands": [],
            "agents": [],
            "mode": "stored",
            "activity": None,
            "ready": None,
            "suggestion": "",
            "exit": None,
        },
    }


async def get_session(request: web.Request) -> web.Response:
    return json_response(await _snapshot(request, request.match_info["id"]))


async def session_history(request: web.Request) -> web.Response:
    """Return a page of older conversation blocks before index ``before``."""
    session_id = request.match_info["id"]
    supervisor = request.app[SUPERVISOR]
    exists = (
        session_id in supervisor.sessions
        or session_id in supervisor.drafts
        or await store.session_summary(session_id) is not None
    )
    if not exists:
        raise ApiError(404, "No such session.")
    before: int | None = None
    raw_before = request.query.get("before")
    if raw_before is not None and raw_before != "":
        try:
            before = max(0, int(raw_before))
        except ValueError as error:
            raise ApiError(400, "`before` must be a non-negative integer.") from error
    limit = 120
    raw_limit = request.query.get("limit")
    if raw_limit is not None and raw_limit != "":
        try:
            limit = max(1, min(400, int(raw_limit)))
        except ValueError as error:
            raise ApiError(400, "`limit` must be an integer.") from error
    blocks, omitted, total = await store.stored_history_page(session_id, before=before, limit=limit)
    return json_response({"blocks": blocks, "omitted": omitted, "total": total})


async def patch_session(request: web.Request) -> web.Response:
    title = str((await read_json(request)).get("title") or "").strip()
    if not title:
        raise ApiError(400, "A title is required.")
    session_id = request.match_info["id"]
    await store.rename_session(session_id, title[:200])
    live = request.app[SUPERVISOR].live(session_id)
    if live is not None and live.snapshot.ready is not None:
        # Its runtime caches the title; have it read the store again.
        with suppress(SessionError):
            await live.rpc("refresh")
    return json_response({"ok": True})


async def delete_session(request: web.Request) -> web.Response:
    session_id = request.match_info["id"]
    supervisor = request.app[SUPERVISOR]
    await supervisor.stop(session_id)
    supervisor.drafts.pop(session_id, None)
    removed = await store.delete_session(session_id)
    supervisor._announce({"type": "index", "op": "remove", "session": {"id": session_id}})
    return json_response({"ok": True, "removed": removed})


async def warm_session(request: web.Request) -> web.Response:
    session = await _ensure(request)
    return json_response({"ok": True, "state": session.state})


def _save_images(session_id: str, images: list[Any]) -> list[str]:
    if not images:
        return []
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in session_id)
    folder = Path.home() / ".koder" / "web" / "uploads" / safe
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for image in images[:8]:
        if not isinstance(image, dict):
            raise ValueError("Each image needs a name and base64 data.")
        suffix = Path(str(image.get("name") or "image.png")).suffix.lower()
        if suffix not in _IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image type: {suffix or 'unknown'}")
        try:
            data = base64.b64decode(str(image.get("data") or ""), validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("Image data is not valid base64.") from error
        path = folder / f"{uuid.uuid4().hex}{suffix}"
        path.write_bytes(data)
        paths.append(str(path))
    return paths


MAX_ATTACHED_FILES = 10
MAX_ATTACHED_FILE_BYTES = 20 * 1024 * 1024


def _save_files(session_id: str, files: list[Any]) -> list[str]:
    """Keep attached files beside the session's images and return their paths.

    The model reads them with its file tools, so a file is stored under its
    own name (reduced to safe characters) inside a folder of its own.
    """
    if not files:
        return []
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in session_id)
    folder = Path.home() / ".koder" / "web" / "uploads" / safe
    paths = []
    for entry in files[:MAX_ATTACHED_FILES]:
        if not isinstance(entry, dict):
            raise ValueError("Each file needs a name and base64 data.")
        name = Path(str(entry.get("name") or "file")).name
        name = "".join(c if c.isalnum() or c in "-_. " else "_" for c in name).strip(" .")[:120]
        try:
            data = base64.b64decode(str(entry.get("data") or ""), validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("File data is not valid base64.") from error
        if len(data) > MAX_ATTACHED_FILE_BYTES:
            raise ValueError(f"{name or 'The file'} is larger than 20 MB.")
        target = folder / uuid.uuid4().hex[:12] / (name or "file")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        paths.append(str(target))
    return paths


_SESSION_MENTION = re.compile(r"(?:^|(?<=\s))@session:([A-Za-z0-9._-]+)")
_MAX_SESSION_MENTIONS = 3
_MAX_SESSION_MENTION_CHARS = 12 * 1024


async def _expand_session_mentions(current_session: str, text: str) -> str:
    """Inline concise excerpts for any ``@session:<id>`` references in ``text``."""
    seen: list[str] = []
    for match in _SESSION_MENTION.finditer(text):
        ref_id = match.group(1)
        if ref_id == current_session or ref_id in seen:
            continue
        seen.append(ref_id)
        if len(seen) >= _MAX_SESSION_MENTIONS:
            break
    if not seen:
        return text

    sections: list[str] = []
    for ref_id in seen:
        summary = await store.session_summary(ref_id)
        if summary is None:
            continue
        blocks, _ = await store.stored_history(ref_id)
        lines: list[str] = []
        used = 0
        for block in reversed(blocks):
            kind = block.get("kind")
            if kind not in {"user", "assistant"}:
                continue
            body = str(block.get("text") or "").strip()
            if not body:
                continue
            role = "User" if kind == "user" else "Assistant"
            entry = f"[{role}]\n{body}"
            if used + len(entry) > _MAX_SESSION_MENTION_CHARS:
                remaining = _MAX_SESSION_MENTION_CHARS - used
                if remaining > 120:
                    lines.append(entry[:remaining] + "…")
                break
            lines.append(entry)
            used += len(entry) + 2
        lines.reverse()
        if not lines:
            continue
        title = str(summary.get("title") or "").replace('"', "'")
        attr = f' title="{title}"' if title else ""
        sections.append(f'<session id="{ref_id}"{attr}>\n' + "\n\n".join(lines) + "\n</session>")

    if not sections:
        return text
    return "\n\n".join(sections) + f"\n\nUser request: {text}"


async def submit(request: web.Request) -> web.Response:
    body = await read_json(request)
    text = str(body.get("text") or "")
    if not text.strip():
        raise ApiError(400, "Nothing to send.")
    session = await _ensure(request)
    try:
        images = await asyncio.to_thread(_save_images, session.session_id, body.get("images") or [])
        files = await asyncio.to_thread(_save_files, session.session_id, body.get("files") or [])
    except ValueError as error:
        raise ApiError(400, str(error)) from error
    if files:
        text += "\n\nAttached files:\n" + "\n".join(f"- {path}" for path in files)
    text = await _expand_session_mentions(session.session_id, text)
    session.send({"type": "submit", "text": text, "images": images})
    return json_response({"ok": True})


async def interrupt(request: web.Request) -> web.Response:
    body = await read_json(request)
    _live(request).send({"type": "interrupt", "send": bool(body.get("send"))})
    return json_response({"ok": True})


async def respond(request: web.Request) -> web.Response:
    body = await read_json(request)
    _live(request).send(
        {"type": "respond", "id": str(body.get("id") or ""), "value": str(body.get("value") or "")}
    )
    return json_response({"ok": True})


async def cancel_request(request: web.Request) -> web.Response:
    body = await read_json(request)
    _live(request).send({"type": "cancel_request", "id": str(body.get("id") or "")})
    return json_response({"ok": True})


async def queue(request: web.Request) -> web.Response:
    body = await read_json(request)
    operation = str(body.get("op") or "")
    if operation not in {"send", "edit", "remove"}:
        raise ApiError(400, "Unknown queue operation.")
    _live(request).send(
        {
            "type": "queue",
            "op": operation,
            "id": str(body.get("id") or ""),
            "text": str(body.get("text") or ""),
        }
    )
    return json_response({"ok": True})


async def rpc(request: web.Request) -> web.Response:
    body = await read_json(request)
    session = await _ensure(request)
    value = await session.rpc(str(body.get("method") or ""), body.get("params") or {})
    return json_response({"value": value})


async def stop_session(request: web.Request) -> web.Response:
    stopped = await request.app[SUPERVISOR].stop(request.match_info["id"])
    return json_response({"ok": True, "stopped": stopped})


# -- working tree changes ----------------------------------------------------------

DIFF_LIMIT = 512 * 1024
_GIT_ENV = {"GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}


async def _git(cwd: str, *arguments: str) -> tuple[int, str]:
    """Run a read-only git query in a session's directory."""
    try:
        process = await asyncio.create_subprocess_exec(
            "git",
            *arguments,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={**os.environ, **_GIT_ENV},
        )
    except OSError:
        return 127, ""
    try:
        output, _ = await asyncio.wait_for(process.communicate(), 20)
    except asyncio.TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        return 124, ""
    return process.returncode or 0, output.decode("utf-8", "replace")


async def _session_directory(request: web.Request) -> str:
    session_id = request.match_info["id"]
    supervisor = request.app[SUPERVISOR]
    live = supervisor.sessions.get(session_id)
    draft = supervisor.drafts.get(session_id)
    if live is not None:
        cwd = live.options.cwd
    elif draft is not None:
        cwd = draft.cwd
    else:
        stored = await store.session_summary(session_id)
        if stored is None:
            raise ApiError(404, "No such session.")
        cwd = stored.get("cwd") or ""
    if not cwd or not Path(cwd).is_dir():
        raise ApiError(409, "The session's directory is unavailable.")
    return cwd


async def session_changes(request: web.Request) -> web.Response:
    """Uncommitted changes in a session's project, or one file's diff with ``?path=``."""
    cwd = await _session_directory(request)
    path = request.query.get("path")
    if path:
        if os.path.isabs(path) or ".." in Path(path).parts or path.startswith("-"):
            raise ApiError(400, "The path must be inside the project.")
        base = ("--no-color", "--no-ext-diff", "--no-textconv")
        code, diff = await _git(cwd, "diff", *base, "HEAD", "--", path)
        if code != 0 or not diff.strip():
            # Not in HEAD (a new file, or a repository without commits yet).
            _, diff = await _git(cwd, "diff", *base, "--no-index", "--", os.devnull, path)
        return json_response(
            {"path": path, "diff": diff[:DIFF_LIMIT], "truncated": len(diff) > DIFF_LIMIT}
        )
    code, status = await _git(cwd, "status", "--porcelain=v1", "--untracked-files=all")
    if code != 0:
        return json_response({"repository": False, "branch": None, "files": []})
    _, branch = await _git(cwd, "rev-parse", "--abbrev-ref", "HEAD")
    code, numstat = await _git(cwd, "diff", "--numstat", "HEAD")
    if code != 0:
        _, numstat = await _git(cwd, "diff", "--numstat", "--cached")
    counts: dict[str, tuple[int | None, int | None]] = {}
    for line in numstat.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            name = parts[2]
            counts[name] = (
                int(parts[0]) if parts[0].isdigit() else None,
                int(parts[1]) if parts[1].isdigit() else None,
            )
    files = []
    for line in status.splitlines()[:2000]:
        if len(line) < 4:
            continue
        code_letters, name = line[:2], line[3:]
        if " -> " in name and code_letters[0] in "RC":
            name = name.split(" -> ", 1)[1]
        name = name.strip('"')
        added, removed = counts.get(name, (None, None))
        files.append(
            {
                "path": name,
                "status": "untracked" if code_letters == "??" else code_letters.strip() or "M",
                "added": added,
                "removed": removed,
            }
        )
    return json_response({"repository": True, "branch": branch.strip() or None, "files": files})


# -- bootstrap and filesystem ------------------------------------------------------


async def bootstrap(request: web.Request) -> web.Response:
    from koder_agent.harness.version_info import resolve_runtime_version

    settings = request.app[SETTINGS]
    return json_response(
        {
            "version": resolve_runtime_version(),
            "cwd": settings["cwd"],
            "home": str(Path.home()),
            "platform": os.sys.platform,
        }
    )


def _list_directory(path: str) -> dict[str, Any]:
    directory = Path(path)
    entries = []
    try:
        children = sorted(directory.iterdir(), key=lambda child: child.name.lower())
    except PermissionError:
        children = []
    for child in children:
        if child.name.startswith(".") or not child.is_dir():
            continue
        entries.append(
            {"name": child.name, "path": str(child), "project": (child / ".git").exists()}
        )
        if len(entries) >= 500:
            break
    parent = str(directory.parent) if directory.parent != directory else None
    return {"path": str(directory), "parent": parent, "entries": entries}


async def list_directory(request: web.Request) -> web.Response:
    settings = request.app[SETTINGS]
    path = _directory(request.query.get("path"), fallback=settings["cwd"])
    return json_response(await asyncio.to_thread(_list_directory, path))


# -- command line ------------------------------------------------------------------

CLI_OUTPUT_LIMIT = 2 * 1024 * 1024
CLI_TIMEOUT = 900.0
# Forms of a subcommand that need a terminal or never finish.
_CLI_NEEDS_TERMINAL = {
    ("config", "edit"): "`koder config edit` opens an editor. Use `config set`, or edit the file.",
    ("mcp", "serve"): "`koder mcp serve` is a server for another program's stdio.",
    ("sandbox", "serve"): "`koder sandbox serve` runs until stopped; start it from a terminal.",
}


def _cli_arguments(body: dict[str, Any]) -> list[str]:
    from koder_agent.harness.cli.entrypoint import SUBCOMMANDS

    arguments = body.get("args")
    if arguments is None:
        try:
            arguments = shlex.split(str(body.get("line") or ""))
        except ValueError as error:
            raise ValueError(f"Could not read the command: {error}") from error
    if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
        raise ValueError("The command must be a list of words.")
    if arguments[:1] == ["koder"]:
        arguments = arguments[1:]
    if not arguments:
        raise ValueError("Type a koder command, for example `doctor` or `config show`.")
    command = arguments[0]
    if command == "web":
        raise ValueError("This is `koder web` already.")
    if command not in SUBCOMMANDS and command not in {"--help", "-h", "--version", "-v"}:
        raise ValueError(
            f"`{command}` is not a koder command. Sessions are started from the session list."
        )
    blocked = _CLI_NEEDS_TERMINAL.get(tuple(arguments[:2]))
    if blocked:
        raise ValueError(blocked)
    return arguments


def _koder_command() -> list[str]:
    """The `koder` this gateway was started as, so its commands are the same ones."""
    entrypoint = Path(sys.argv[0])
    if entrypoint.name.startswith("koder") and os.access(entrypoint, os.X_OK):
        return [str(entrypoint)]
    return [sys.executable, "-m", "koder_agent.cli"]


async def run_cli(request: web.Request) -> web.StreamResponse:
    """Run one `koder <command>` here and stream what it prints.

    The response is one JSON object per line: ``{"out": text}`` as output
    arrives, then ``{"exit": code}``. Closing the request stops the command.
    """
    body = await read_json(request)
    arguments = _cli_arguments(body)
    cwd = _directory(body.get("cwd"), fallback=request.app[SETTINGS]["cwd"])
    process = await asyncio.create_subprocess_exec(
        *_koder_command(),
        *arguments,
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=os.name == "posix",
    )
    response = web.StreamResponse(
        headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"}
    )
    await response.prepare(request)

    async def line(payload: dict[str, Any]) -> None:
        await response.write(json.dumps(payload, ensure_ascii=False).encode() + b"\n")

    async def relay() -> None:
        sent = 0
        assert process.stdout is not None
        while chunk := await process.stdout.read(16384):
            if sent < CLI_OUTPUT_LIMIT:
                await line({"out": chunk.decode("utf-8", "replace")})
                sent += len(chunk)
                if sent >= CLI_OUTPUT_LIMIT:
                    await line({"out": "\n… output limit reached; the rest is not shown\n"})

    try:
        await asyncio.wait_for(relay(), CLI_TIMEOUT)
        await line({"exit": await process.wait()})
    except asyncio.TimeoutError:
        await line({"out": "\n… stopped: the command ran too long\n", "exit": 124})
    finally:
        if process.returncode is None:
            # The browser went away or the command overran: stop the whole group.
            with suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
            with suppress(Exception):
                await asyncio.wait_for(process.wait(), 5)
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
    return response


# -- events ------------------------------------------------------------------------


async def events(request: web.Request) -> web.WebSocketResponse:
    """One socket per browser tab: session snapshots, then numbered events."""
    socket = web.WebSocketResponse(heartbeat=25, max_msg_size=1024 * 1024)
    await socket.prepare(request)
    supervisor = request.app[SUPERVISOR]
    outbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    wanted: set[str] = set()
    attached: dict[str, LiveSession] = {}

    def push(event: dict[str, Any]) -> None:
        outbox.put_nowait(event)

    def detach(session_id: str) -> None:
        session = attached.pop(session_id, None)
        if session is not None:
            session.listeners.discard(push)

    async def attach(session_id: str, since: int | None) -> None:
        live = supervisor.sessions.get(session_id)
        if live is None:
            detach(session_id)
            push({"type": "snapshot", **(await _snapshot(request, session_id))})
            return
        if attached.get(session_id) is live:
            return
        detach(session_id)
        missed = live.events_since(since) if since is not None else None
        if missed is None:
            push({"type": "snapshot", **(await _snapshot(request, session_id))})
        else:
            for event in missed:
                push(event)
        if not live.closed:
            live.listeners.add(push)
            attached[session_id] = live

    def on_index(event: dict[str, Any]) -> None:
        push(event)
        session_id = (event.get("session") or {}).get("id")
        # A session this tab is viewing just got a runtime: follow it.
        if session_id in wanted and attached.get(session_id) is not supervisor.sessions.get(
            session_id
        ):
            task = asyncio.ensure_future(attach(session_id, None))
            task.add_done_callback(lambda done: done.cancelled() or done.exception())

    async def write() -> None:
        while True:
            event = await outbox.get()
            if event is None:
                return
            await socket.send_str(json.dumps(event, ensure_ascii=False, default=str))

    supervisor.index_listeners.add(on_index)
    writer = asyncio.create_task(write(), name="koder-web-socket")
    try:
        async for message in socket:
            if message.type is not WSMsgType.TEXT:
                continue
            try:
                command = json.loads(message.data)
                operation = command.get("op")
                session_id = str(command.get("session") or "")
            except (ValueError, AttributeError):
                continue
            if operation == "subscribe" and session_id:
                wanted.add(session_id)
                since = command.get("since")
                try:
                    await attach(session_id, since if isinstance(since, int) else None)
                except ApiError:
                    push({"type": "gone", "session": session_id})
            elif operation == "unsubscribe":
                wanted.discard(session_id)
                detach(session_id)
            elif operation == "ping":
                push({"type": "pong"})
    finally:
        supervisor.index_listeners.discard(on_index)
        for session_id in list(attached):
            detach(session_id)
        outbox.put_nowait(None)
        writer.cancel()
        with suppress(Exception, asyncio.CancelledError):
            await writer
    return socket


# -- static client -----------------------------------------------------------------

_NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>Koder</title>
<body style="font:15px/1.6 system-ui;margin:12vh auto;max-width:34rem;padding:0 1.5rem;color:#1a1816">
<h1 style="font-size:1.25rem">The Koder web client is not built</h1>
<p>This checkout has no built client under <code>koder_agent/web/static</code>.
Build it with <code>npm --prefix webui install &amp;&amp; npm --prefix webui run build</code>, then reload.</p>
"""


async def index(request: web.Request) -> web.StreamResponse:
    settings = request.app[SETTINGS]
    offered = request.query.get("token")
    if offered is not None:
        if not hmac.compare_digest(offered.encode(), settings["token"].encode()):
            raise ApiError(403, "This link has expired. Use the one printed by `koder web`.")
        # Return to the client route the link named; never to another site.
        known = _CLIENT_ROUTE.fullmatch(request.path) is not None
        target = request.rel_url.raw_path if known else "/"
        response = web.Response(status=302, headers={"Location": target})
        response.set_cookie(
            COOKIE,
            settings["token"],
            httponly=True,
            samesite="Strict",
            max_age=30 * 24 * 3600,
            path="/",
        )
        return response
    page = settings["static"] / "index.html"
    if not page.is_file():
        return web.Response(text=_NOT_BUILT, content_type="text/html")
    return web.FileResponse(page, headers={"Cache-Control": "no-cache"})


async def static_file(request: web.Request) -> web.StreamResponse:
    root: Path = request.app[SETTINGS]["static"]
    relative = request.match_info["path"]
    target = (root / relative).resolve()
    if root.resolve() in target.parents and target.is_file():
        cache = (
            "public, max-age=31536000, immutable" if relative.startswith("assets/") else "no-cache"
        )
        return web.FileResponse(target, headers={"Cache-Control": cache})
    if relative.startswith(("api/", "assets/")) or Path(relative).suffix.lower() in _FILE_SUFFIXES:
        raise web.HTTPNotFound()
    return await index(request)  # Client-side routes all load the app.


# -- application -------------------------------------------------------------------


def create_app(
    supervisor: Supervisor,
    *,
    token: str | None = None,
    cwd: str | None = None,
    host: str = "127.0.0.1",
    allowed_hosts: list[str] | None = None,
    static_dir: Path | None = None,
) -> web.Application:
    app = web.Application(middlewares=[trust_middleware], client_max_size=MAX_BODY)
    loopback = _hostname(host) in _LOOPBACK_HOSTS
    hosts: set[str] | None = None
    if loopback or allowed_hosts:
        # A loopback server answers only to loopback names (DNS rebinding);
        # elsewhere the token is the gate unless hosts are listed explicitly.
        hosts = {*_LOOPBACK_HOSTS, _hostname(host), *(_hostname(h) for h in allowed_hosts or [])}
    app[SUPERVISOR] = supervisor
    app[SETTINGS] = {
        "token": token or secrets.token_urlsafe(24),
        "cwd": str(Path(cwd or os.getcwd()).resolve()),
        "allowed_hosts": hosts,
        "static": static_dir or STATIC_DIR,
    }
    routes = app.router
    routes.add_get("/api/bootstrap", bootstrap)
    routes.add_get("/api/events", events)
    routes.add_get("/api/fs/list", list_directory)
    routes.add_post("/api/cli", run_cli)
    routes.add_get("/api/sessions", list_sessions)
    routes.add_post("/api/sessions", create_session)
    routes.add_get("/api/sessions/{id}", get_session)
    routes.add_get("/api/sessions/{id}/history", session_history)
    routes.add_patch("/api/sessions/{id}", patch_session)
    routes.add_delete("/api/sessions/{id}", delete_session)
    routes.add_get("/api/sessions/{id}/changes", session_changes)
    for name, handler in (
        ("warm", warm_session),
        ("submit", submit),
        ("interrupt", interrupt),
        ("respond", respond),
        ("cancel-request", cancel_request),
        ("queue", queue),
        ("rpc", rpc),
        ("stop", stop_session),
    ):
        routes.add_post(f"/api/sessions/{{id}}/{name}", handler)
    register_all(app)
    routes.add_get("/", index)
    routes.add_get("/{path:.*}", static_file)

    async def close_sessions(_app: web.Application) -> None:
        await supervisor.aclose()

    app.on_cleanup.append(close_sessions)
    return app
