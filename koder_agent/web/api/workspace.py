"""A project's files: one directory level, name and content search, previews and edits.

Paths in a request are relative to the project directory (``cwd``). Each one is
resolved before it is used: a path that leaves the project, directly or through
a symlink, is refused, and the repository's own ``.git`` directory is never
served. The bounded command runner here is shared with the Git endpoints.
"""

from __future__ import annotations

import asyncio
import base64
import codecs
import json
import os
import re
import secrets
import shutil
import signal
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Callable, NamedTuple
from urllib.parse import quote

from aiohttp import web

from ..http import ApiError, blocking, json_response, project_directory, read_json

TREE_LIMIT = 2000
SEARCH_LIMIT = 200
GREP_LIMIT = 500
TEXT_LIMIT = 1024 * 1024
RAW_LIMIT = 25 * 1024 * 1024
WRITE_LIMIT = 4 * 1024 * 1024
WALK_LIMIT = 50_000
LINE_CLIP = 300
OUTPUT_LIMIT = 16 * 1024 * 1024
ERROR_LIMIT = 64 * 1024

# -- commands ----------------------------------------------------------------------

_CHUNK = 64 * 1024
_USERINFO = re.compile(r"\b([a-z][a-z0-9+.-]*://)[^/\s@]+@", re.IGNORECASE)

# Stable output in English, no lock taken by a read, and nothing that could
# open a prompt: credential helpers still answer, a missing credential fails.
GIT_ENV = {
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_OPTIONAL_LOCKS": "0",
    "LC_ALL": "C",
    "GIT_ASKPASS": "",
    "SSH_ASKPASS_REQUIRE": "never",
    "GCM_INTERACTIVE": "never",
}
# What Git prints must not depend on the user's configuration.
GIT_OPTIONS = (
    "-c",
    "core.quotePath=false",
    "-c",
    "color.ui=false",
    "-c",
    "diff.suppressBlankEmpty=false",
)


def redact(text: str) -> str:
    """``text`` without the credentials some remote URLs carry."""
    return _USERINFO.sub(r"\1***@", text)


@dataclass(frozen=True)
class Completed:
    """A finished command. ``code`` is 124 after a timeout and 127 when it could not start."""

    code: int
    stdout: bytes
    stderr: bytes
    truncated: bool = False

    @property
    def text(self) -> str:
        return self.stdout.decode("utf-8", "replace")

    @property
    def message(self) -> str:
        """What the command reported, fit to show to the person who asked."""
        said = (self.stderr or self.stdout).decode("utf-8", "replace").strip()
        return redact(said) or f"The command failed with exit code {self.code}."


def _stop(process: asyncio.subprocess.Process) -> None:
    """Kill a command that is still running, together with everything it started."""
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError, PermissionError):
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()


async def _drain(
    stream: asyncio.StreamReader,
    sink: bytearray,
    limit: int,
    when_full: Callable[[], None] | None = None,
) -> None:
    """Copy ``stream`` into ``sink`` up to ``limit`` bytes, then stop or keep discarding."""
    while chunk := await stream.read(_CHUNK):
        sink.extend(chunk[: limit - len(sink)])
        if len(sink) >= limit and when_full is not None:
            when_full()
            return


async def _feed(stream: asyncio.StreamWriter | None, data: bytes | None) -> None:
    if stream is None or data is None:
        return
    with suppress(BrokenPipeError, ConnectionResetError):
        stream.write(data)
        await stream.drain()
    stream.close()


async def run(
    program: str,
    *arguments: str,
    cwd: str,
    timeout: float = 20.0,
    limit: int = OUTPUT_LIMIT,
    stdin: bytes | None = None,
    env: dict[str, str] | None = None,
) -> Completed:
    """Run a command without a shell and keep at most ``limit`` bytes of its output.

    Output beyond the limit stops the command and marks the result truncated.
    The command gets its own session: it has no terminal to prompt on, and a
    timeout or an abandoned request stops everything it started.
    """
    try:
        process = await asyncio.create_subprocess_exec(
            program,
            *arguments,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, **(env or {})},
            start_new_session=os.name == "posix",
        )
    except OSError as error:
        return Completed(127, b"", str(error).encode())
    stdout, stderr = bytearray(), bytearray()
    pipes = asyncio.gather(
        _drain(process.stdout, stdout, limit + 1, lambda: _stop(process)),
        _drain(process.stderr, stderr, ERROR_LIMIT),
        _feed(process.stdin, stdin),
    )
    try:
        code = await asyncio.wait_for(process.wait(), timeout)
        # A helper the command left behind may hold a pipe open; do not wait for it.
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(pipes, 2)
    except asyncio.TimeoutError:
        _stop(process)
        await process.wait()
        note = f"The command did not finish within {timeout:g} seconds."
        return Completed(124, bytes(stdout[:limit]), note.encode())
    finally:
        pipes.cancel()
        _stop(process)
    truncated = len(stdout) > limit
    return Completed(0 if truncated else code, bytes(stdout[:limit]), bytes(stderr), truncated)


async def git(cwd: str, *arguments: str, literal: bool = True, **options: Any) -> Completed:
    """Run ``git`` in ``cwd`` with stable output and no prompts.

    Paths are taken as they are written, without globs or pathspec magic;
    ``literal`` turns that off for the commands that do not accept it.
    """
    spelling = ("--literal-pathspecs",) if literal else ()
    return await run("git", *GIT_OPTIONS, *spelling, *arguments, cwd=cwd, env=GIT_ENV, **options)


# -- paths -------------------------------------------------------------------------


class Target(NamedTuple):
    """A path from a request: where it is on disk, and how the request named it."""

    path: Path
    relative: str


def _parts(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, str) or "\x00" in value:
        raise ApiError(400, f"`{name}` must be a path.")
    path = PurePath(value)
    if path.anchor:
        raise ApiError(400, f"`{name}` must be relative to the project directory.")
    if ".." in path.parts:
        raise ApiError(400, "The path leaves the project directory.")
    return path.parts


def _refuse_repository_data(parts: tuple[str, ...]) -> None:
    if any(part.casefold() == ".git" for part in parts):
        raise ApiError(400, "The .git directory is not available here.")


def inside(cwd: str, value: Any, *, name: str = "path") -> Target:
    """``value`` as a location inside the project, with every symlink followed.

    An absolute path, one with ``..``, one that resolves outside ``cwd`` and
    one inside ``.git`` are refused with 400.
    """
    parts = _parts(value, name)
    _refuse_repository_data(parts)
    root = Path(cwd)
    try:
        resolved = root.joinpath(*parts).resolve()
    except (OSError, RuntimeError) as error:
        raise ApiError(400, f"`{name}` cannot be resolved: {error}") from error
    if resolved != root and root not in resolved.parents:
        raise ApiError(400, "The path leaves the project directory.")
    _refuse_repository_data(resolved.relative_to(root).parts)
    return Target(resolved, "/".join(parts))


def entry_inside(cwd: str, value: Any, *, name: str = "path") -> Target:
    """Like ``inside`` for a directory entry itself: its folder is resolved, a final symlink is kept.

    Git and deletion act on a link, not on what it points to.
    """
    parts = _parts(value, name)
    if not parts:
        raise ApiError(400, f"`{name}` must name a file.")
    folder = inside(cwd, "/".join(parts[:-1]), name=name)
    _refuse_repository_data(parts[-1:])
    return Target(folder.path / parts[-1], "/".join(parts))


def _query_text(request: web.Request, name: str, limit: int) -> str:
    """A required one-line query parameter."""
    value = request.query.get(name, "")
    if not value.strip():
        raise ApiError(400, f"`{name}` is required.")
    if len(value) > limit or any(mark in value for mark in "\n\r\x00"):
        raise ApiError(400, f"`{name}` must be one line of at most {limit} characters.")
    return value


def query_count(request: web.Request, name: str, default: int, maximum: int) -> int:
    """A positive whole number from the query, capped at ``maximum``."""
    raw = request.query.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ApiError(400, f"`{name}` must be a number.") from error
    if value < 1:
        raise ApiError(400, f"`{name}` must be at least 1.")
    return min(value, maximum)


# -- one directory level -----------------------------------------------------------


def _entry(entry: os.DirEntry[str], parent: str) -> dict[str, Any]:
    try:
        folder = entry.is_dir()
    except OSError:
        folder = False
    size = None
    if not folder:
        with suppress(OSError):
            size = entry.stat().st_size
    return {
        "name": entry.name,
        "path": f"{parent}/{entry.name}" if parent else entry.name,
        "kind": "dir" if folder else "file",
        "size": size,
        "ignored": False,
    }


def _list_directory(target: Target) -> dict[str, Any]:
    try:
        with os.scandir(target.path) as scan:
            entries = [
                _entry(entry, target.relative) for entry in scan if entry.name.casefold() != ".git"
            ]
    except FileNotFoundError as error:
        raise ApiError(404, f"No such folder: {target.relative}") from error
    except NotADirectoryError as error:
        raise ApiError(400, f"{target.relative} is not a folder.") from error
    entries.sort(key=lambda item: (item["kind"] != "dir", item["name"].casefold(), item["name"]))
    return {
        "path": target.relative,
        "entries": entries[:TREE_LIMIT],
        "truncated": len(entries) > TREE_LIMIT,
    }


async def _ignored(folder: Path, names: list[str]) -> set[str]:
    """The entries of ``folder`` its repository ignores; none where there is no repository."""
    if not names:
        return set()
    # ``./`` keeps a name that starts with a colon from reading as pathspec magic.
    asked = "\0".join(f"./{name}" for name in names).encode()
    found = await git(str(folder), "check-ignore", "--stdin", "-z", stdin=asked, literal=False)
    if found.code != 0:
        return set()
    return {name.removeprefix("./") for name in found.text.split("\0")}


async def tree(request: web.Request) -> web.Response:
    """One directory level: folders first, then files, each marked when Git ignores it."""
    cwd = project_directory(request)
    target = inside(cwd, request.query.get("path", ""))
    listing = await blocking(_list_directory, target)
    ignored = await _ignored(target.path, [entry["name"] for entry in listing["entries"]])
    for entry in listing["entries"]:
        entry["ignored"] = entry["name"] in ignored
    return json_response(listing)


# -- file names --------------------------------------------------------------------

_SKIPPED_FOLDERS = {".git", "node_modules", ".venv", "__pycache__"}
_WORD_BREAKS = "/_-. "


def _walk(root: str) -> list[str]:
    """Files under ``root`` where no repository can list them, up to ``WALK_LIMIT``."""
    found: list[str] = []
    for folder, folders, files in os.walk(root):
        folders[:] = sorted(name for name in folders if name not in _SKIPPED_FOLDERS)
        base = Path(folder).relative_to(root).as_posix()
        for name in sorted(files):
            found.append(name if base == "." else f"{base}/{name}")
            if len(found) >= WALK_LIMIT:
                return found
    return found


async def _project_files(cwd: str) -> list[str]:
    """Every file Git tracks or would track; a bounded walk where there is no repository."""
    listed = await git(cwd, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if listed.code != 0:
        return await blocking(_walk, cwd)
    return list(dict.fromkeys(filter(None, listed.text.split("\0"))))


def _word_start(path: str, at: int) -> bool:
    if at == 0 or path[at - 1] in _WORD_BREAKS:
        return True
    return path[at].isupper() and path[at - 1].islower()


def _latest(needle: str, hay: str, start: int) -> list[int] | None:
    """The rightmost place each character of ``needle`` can take in ``hay[start:]``, in order."""
    positions: list[int] = []
    end = len(hay)
    for char in reversed(needle):
        end = hay.rfind(char, start, end)
        if end < 0:
            return None
        positions.append(end)
    positions.reverse()
    return positions


def _at_word_start(char: str, hay: str, path: str, after: int, bound: int) -> int:
    """The first ``char`` in ``hay[after:bound + 1]`` that starts a word; ``bound`` if none does."""
    at = hay.find(char, after, bound + 1)
    while at >= 0 and not _word_start(path, at):
        at = hay.find(char, at + 1, bound + 1)
    return at if at >= 0 else bound


def _scattered(needle: str, hay: str, path: str, start: int) -> list[int] | None:
    """Where ``needle`` matches ``hay[start:]`` in order, preferring runs and starts of words.

    No character sits later than its rightmost possible place, so the rest of
    the needle always still fits after it.
    """
    latest = _latest(needle, hay, start)
    if latest is None:
        return None
    positions: list[int] = []
    after = start
    for char, bound in zip(needle, latest):
        run_on = bool(positions) and hay[after] == char
        positions.append(after if run_on else _at_word_start(char, hay, path, after, bound))
        after = positions[-1] + 1
    return positions


def _score(needle: str, hay: str, path: str) -> tuple[float, list[int]] | None:
    """How well ``needle`` matches ``path``, and at which characters.

    An unbroken match in the file name ranks first, then one elsewhere in the
    path, then scattered characters in the name, then scattered characters
    anywhere. Runs and starts of words add to a scattered match; a longer
    path loses a little.
    """
    name = hay.rfind("/") + 1
    size = len(needle)
    if (at := hay.find(needle, name)) >= 0:
        score = 100.0 + (30 if at == name else 10 if _word_start(path, at) else 0)
        if at == name and hay[at + size : at + size + 1] in ("", "."):
            score += 30  # The whole name, or all of it before the extension.
        positions = list(range(at, at + size))
    elif (at := hay.rfind(needle)) >= 0:
        score = 60.0 + (10 if _word_start(path, at) else 0)
        positions = list(range(at, at + size))
    else:
        found, score = _scattered(needle, hay, path, name), 30.0
        if found is None:
            found, score = _scattered(needle, hay, path, 0), 10.0
        if found is None:
            return None
        positions = found
        score += 2 * sum(1 for left, right in zip(positions, positions[1:]) if right == left + 1)
        score += 1.5 * sum(1 for position in positions if _word_start(path, position))
    return score - 0.05 * len(path), positions


def _rank(root: str, query: str, paths: list[str], limit: int) -> tuple[list[dict], bool]:
    """The ``limit`` best existing files for ``query`` and whether more matched."""
    exact_case = query != query.lower()
    scored = []
    for path in paths:
        lowered = path if exact_case else path.lower()
        # Lowering can change a string's length; positions must index ``path``.
        hit = _score(query, lowered if len(lowered) == len(path) else path, path)
        if hit is not None:
            scored.append((-hit[0], path, hit[1]))
    scored.sort()
    matches: list[dict] = []
    for _, path, positions in scored:
        if len(matches) >= limit:
            return matches, True
        if os.path.isfile(os.path.join(root, path)):
            matches.append({"path": path, "positions": positions})
    return matches, False


async def search(request: web.Request) -> web.Response:
    """File names that contain ``q`` as a subsequence, best match first."""
    cwd = project_directory(request)
    query = "".join(_query_text(request, "q", 256).split())
    limit = query_count(request, "limit", 50, SEARCH_LIMIT)
    paths = await _project_files(cwd)
    matches, more = await blocking(_rank, cwd, query, paths, limit)
    return json_response({"query": query, "matches": matches, "truncated": more})


# -- file contents -----------------------------------------------------------------

_LEAD = 60
_GREP_OUTPUT = 4 * 1024 * 1024


def _excerpt(line: bytes, start: int, end: int) -> dict[str, Any]:
    """A matched line clipped to ``LINE_CLIP`` characters, with the match's place in it."""
    lead = line[:start].decode("utf-8", "replace").lstrip()
    if len(lead) > _LEAD:
        lead = "…" + lead[-_LEAD:]
    matched = line[start:end].decode("utf-8", "replace")
    text = lead + matched + line[end:].decode("utf-8", "replace").rstrip("\r\n")
    if len(text) > LINE_CLIP:
        text = text[: LINE_CLIP - 1] + "…"
    return {"text": text, "start": len(lead), "end": min(len(lead) + len(matched), len(text))}


def _field(value: dict[str, str]) -> bytes:
    """A ripgrep text field, which is base64 when it is not UTF-8."""
    if "text" in value:
        return value["text"].encode()
    return base64.b64decode(value.get("bytes", ""))


def _ripgrep_matches(output: bytes, limit: int) -> tuple[list[dict], bool]:
    matches: list[dict] = []
    for row in output.split(b"\n"):
        try:
            event = json.loads(row)
        except ValueError:
            continue  # Blank, or the last row of an output that was cut.
        if event.get("type") != "match":
            continue
        if len(matches) >= limit:
            return matches, True
        data = event["data"]
        first = (data.get("submatches") or [{"start": 0, "end": 0}])[0]
        path = _field(data["path"]).decode("utf-8", "replace").removeprefix("./")
        excerpt = _excerpt(_field(data["lines"]), first["start"], first["end"])
        matches.append({"path": path, "line": data.get("line_number") or 0, **excerpt})
    return matches, False


async def _ripgrep(program: str, cwd: str, query: str, limit: int) -> tuple[list[dict], bool]:
    found = await run(
        program,
        "--json",
        "--fixed-strings",
        "--smart-case",
        "--hidden",
        "--glob=!.git",
        "--sort=path",
        "--max-filesize=2M",
        f"--regexp={query}",
        "--",
        "./",
        cwd=cwd,
        limit=_GREP_OUTPUT,
    )
    matches, more = _ripgrep_matches(found.stdout, limit)
    return matches, more or found.truncated


def _git_grep_matches(output: bytes, width: int, limit: int) -> tuple[list[dict], bool]:
    matches: list[dict] = []
    for row in output.split(b"\n"):
        fields = row.split(b"\0", 3)
        if len(fields) < 4 or not fields[1].isdigit() or not fields[2].isdigit():
            continue
        if len(matches) >= limit:
            return matches, True
        start = int(fields[2]) - 1
        excerpt = _excerpt(fields[3], start, start + width)
        path = fields[0].decode("utf-8", "replace")
        matches.append({"path": path, "line": int(fields[1]), **excerpt})
    return matches, False


async def _git_grep(cwd: str, query: str, limit: int) -> tuple[list[dict], bool]:
    arguments = ["grep", "-n", "--column", "-I", "-F", "--no-color", "-z"]
    if query == query.lower():
        arguments.append("-i")
    found = await git(cwd, *arguments, "--untracked", "-e", query, limit=_GREP_OUTPUT)
    if found.code == 128:
        # Not a repository: search the folder as plain files.
        found = await git(cwd, *arguments, "--no-index", "-e", query, limit=_GREP_OUTPUT)
    matches, more = _git_grep_matches(found.stdout, len(query.encode()), limit)
    return matches, more or found.truncated


async def grep(request: web.Request) -> web.Response:
    """Lines that contain ``q`` literally; case matters only when ``q`` has capitals."""
    cwd = project_directory(request)
    query = _query_text(request, "q", 512)
    limit = query_count(request, "limit", 100, GREP_LIMIT)
    payload: dict[str, Any] = {"query": query, "matches": [], "truncated": False}
    if program := shutil.which("rg"):
        payload["matches"], payload["truncated"] = await _ripgrep(program, cwd, query, limit)
    elif shutil.which("git"):
        payload["matches"], payload["truncated"] = await _git_grep(cwd, query, limit)
    else:
        payload["unavailable"] = True
    return json_response(payload)


# -- one file ----------------------------------------------------------------------

_RAW_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".ico": "image/x-icon",
    ".avif": "image/avif",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
}
# Names highlight.js knows; anything else is shown without colour.
_LANGUAGES = {
    "bash": "bash",
    "c": "c",
    "cc": "cpp",
    "cfg": "ini",
    "cjs": "javascript",
    "conf": "ini",
    "cpp": "cpp",
    "cs": "csharp",
    "css": "css",
    "cts": "typescript",
    "cxx": "cpp",
    "diff": "diff",
    "go": "go",
    "gql": "graphql",
    "graphql": "graphql",
    "h": "c",
    "hh": "cpp",
    "hpp": "cpp",
    "htm": "xml",
    "html": "xml",
    "ini": "ini",
    "java": "java",
    "js": "javascript",
    "json": "json",
    "jsonc": "json",
    "jsx": "javascript",
    "kt": "kotlin",
    "kts": "kotlin",
    "less": "less",
    "lua": "lua",
    "m": "objectivec",
    "markdown": "markdown",
    "md": "markdown",
    "mdx": "markdown",
    "mjs": "javascript",
    "mk": "makefile",
    "mm": "objectivec",
    "mts": "typescript",
    "patch": "diff",
    "php": "php",
    "pl": "perl",
    "pm": "perl",
    "py": "python",
    "pyi": "python",
    "r": "r",
    "rb": "ruby",
    "rs": "rust",
    "scss": "scss",
    "sh": "bash",
    "sql": "sql",
    "svg": "xml",
    "swift": "swift",
    "toml": "ini",
    "ts": "typescript",
    "tsx": "typescript",
    "vb": "vbnet",
    "vue": "xml",
    "wat": "wasm",
    "xml": "xml",
    "yaml": "yaml",
    "yml": "yaml",
    "zsh": "bash",
}
_NAMED_LANGUAGES = {"makefile": "makefile", "gnumakefile": "makefile"}
_MTIME_SLACK = 0.001


def language_of(name: str) -> str:
    """The highlight.js language for a file name, or an empty string."""
    known = _NAMED_LANGUAGES.get(name.lower())
    return known or _LANGUAGES.get(PurePath(name).suffix[1:].lower(), "")


def _kind(path: Path) -> str | None:
    """``image`` or ``pdf`` for a file a browser can show as it is."""
    content_type = _RAW_TYPES.get(path.suffix.lower())
    if content_type is None:
        return None
    return "pdf" if content_type == "application/pdf" else "image"


def _regular(target: Target) -> os.stat_result:
    """The file's facts; a folder, a device and a missing file are refused."""
    try:
        facts = target.path.stat()
    except (FileNotFoundError, NotADirectoryError) as error:
        raise ApiError(404, f"No such file: {target.relative}") from error
    if stat.S_ISDIR(facts.st_mode):
        raise ApiError(400, f"{target.relative or 'The project directory'} is a folder.")
    if not stat.S_ISREG(facts.st_mode):
        raise ApiError(400, f"{target.relative} is not a regular file.")
    return facts


def _decode(data: bytes, complete: bool) -> str | None:
    """``data`` as UTF-8 text, or ``None`` when it is binary."""
    if b"\x00" in data:
        return None
    try:
        # A cut may fall inside a character; the decoder holds that tail back.
        return codecs.getincrementaldecoder("utf-8")().decode(data, final=complete)
    except UnicodeDecodeError:
        return None


def _facts(target: Target, facts: os.stat_result) -> dict[str, Any]:
    return {"path": target.relative, "size": facts.st_size, "mtime": facts.st_mtime}


def _read_file(target: Target) -> dict[str, Any]:
    facts = _regular(target)
    kind = _kind(target.path)
    payload = {
        **_facts(target, facts),
        "kind": kind or "binary",
        "language": language_of(target.path.name),
        "truncated": False,
    }
    if kind is None or target.path.suffix.lower() == ".svg":
        with target.path.open("rb") as stream:
            data = stream.read(TEXT_LIMIT + 1)
        text = _decode(data[:TEXT_LIMIT], complete=len(data) <= TEXT_LIMIT)
        if text is not None:
            payload.update(kind=kind or "text", text=text, truncated=len(data) > TEXT_LIMIT)
    return payload


async def get_file(request: web.Request) -> web.Response:
    """A file's facts, and its text when it is UTF-8 (the first megabyte of a long one)."""
    cwd = project_directory(request)
    target = inside(cwd, request.query.get("path"))
    return json_response(await blocking(_read_file, target))


async def raw(request: web.Request) -> web.StreamResponse:
    """The bytes of an image or a PDF, for the browser to show in place.

    An SVG is an image only to an ``<img>``; opened any other way it is plain
    text, so nothing in it can run with this site's rights.
    """
    cwd = project_directory(request)
    target = inside(cwd, request.query.get("path"))
    content_type = _RAW_TYPES.get(target.path.suffix.lower())
    if content_type is None:
        raise ApiError(415, "Only images and PDF files are served this way.")
    facts = await blocking(_regular, target)
    if facts.st_size > RAW_LIMIT:
        raise ApiError(413, f"{target.relative} is larger than {RAW_LIMIT // 1024 // 1024} MB.")
    headers = {
        "Content-Type": content_type,
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(target.path.name)}",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-cache",
    }
    if content_type == "image/svg+xml":
        headers["Content-Security-Policy"] = "sandbox"
        if request.headers.get("Sec-Fetch-Dest", "").lower() != "image":
            headers["Content-Type"] = "text/plain; charset=utf-8"
    return web.FileResponse(target.path, headers=headers)


# -- saving ------------------------------------------------------------------------


def _replace(path: Path, data: bytes, mode: int | None) -> None:
    """Put ``data`` at ``path`` in one step, byte for byte.

    A file that exists keeps its ``mode``; a new one gets the mode any new
    file gets. Runtime state files have their own writer (private, text);
    a source file needs neither of those.
    """
    temporary = path.with_name(f".koder-{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(temporary, flags, 0o666 if mode is None else mode)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            os.chmod(temporary, mode)  # The umask may have narrowed it.
        os.replace(temporary, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(temporary)
        raise


def _make_folder(folder: Path, create: bool) -> None:
    if folder.is_dir():
        return
    if not create:
        raise ApiError(400, "The folder does not exist; send `create: true` to make it.")
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ApiError(400, f"The folder cannot be made: {error.strerror}.") from error


def _save(target: Target, data: bytes, expected: float | None, create: bool) -> dict[str, Any]:
    """Write ``data`` unless the file changed since ``expected``; the new facts are returned."""
    path = target.path
    try:
        current = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        current = None
    if current is None:
        if expected is not None:
            raise ApiError(409, f"{target.relative} was deleted after it was opened.")
        _make_folder(path.parent, create)
    elif not stat.S_ISREG(current.st_mode):
        raise ApiError(400, f"{target.relative or 'The project directory'} is not a file.")
    elif expected is not None and abs(current.st_mtime - expected) > _MTIME_SLACK:
        raise ApiError(409, f"{target.relative} changed on disk after it was opened.")
    _replace(path, data, None if current is None else stat.S_IMODE(current.st_mode))
    return _facts(target, path.stat())


def _expected_mtime(body: dict[str, Any]) -> float | None:
    value = body.get("expected_mtime")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(400, "`expected_mtime` must be a number.")
    return float(value)


async def put_file(request: web.Request) -> web.Response:
    """Replace a file's text; refused when the file changed since ``expected_mtime``."""
    body = await read_json(request)
    cwd = project_directory(request, body.get("cwd"))
    target = inside(cwd, body.get("path"))
    text = body.get("text")
    if not isinstance(text, str):
        raise ApiError(400, "`text` must be a string.")
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ApiError(400, "`text` is not valid Unicode.") from error
    if len(data) > WRITE_LIMIT:
        raise ApiError(413, f"The text is larger than {WRITE_LIMIT // 1024 // 1024} MB.")
    saved = await blocking(_save, target, data, _expected_mtime(body), body.get("create") is True)
    return json_response(saved)


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/workspace/tree", tree)
    routes.add_get("/api/workspace/search", search)
    routes.add_get("/api/workspace/grep", grep)
    routes.add_get("/api/workspace/file", get_file)
    routes.add_put("/api/workspace/file", put_file)
    routes.add_get("/api/workspace/raw", raw)
