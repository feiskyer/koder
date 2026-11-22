"""A project's Git repository: what changed, by scope, and the steps from a change to a pull request.

Git runs without a shell, with a timeout and with prompts disabled. Paths in
requests and responses are relative to the project directory (``cwd``), which
may be a folder inside a larger repository; changes outside it are not shown
and cannot be reached.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import stat
from pathlib import Path, PurePath
from typing import Any, NamedTuple

from aiohttp import web

from ..http import ApiError, blocking, json_response, project_directory, read_json, text_field
from .workspace import Completed, entry_inside, git, query_count, redact, run

DIFF_LIMIT = 512 * 1024
PATCH_LIMIT = 2 * 1024 * 1024
STATUS_LIMIT = 2000
LOG_LIMIT = 200
BRANCH_LIMIT = 500
# How many untracked files a whole-scope diff renders, and how many are read to count lines.
UNTRACKED_PATCHES = 200
COUNTED_FILES = 200
COUNTED_BYTES = 256 * 1024
SCOPES = ("unstaged", "staged", "all", "branch", "commit")

# -- the repository ----------------------------------------------------------------


class Repository(NamedTuple):
    """A project directory inside a working tree."""

    cwd: str
    root: str
    # Where ``cwd`` is inside ``root``: empty, or ``packages/app/``.
    prefix: str


async def _find_repository(cwd: str) -> Repository | None:
    found = await git(cwd, "rev-parse", "--show-toplevel", "--show-prefix")
    if found.code != 0:
        return None
    root, _, rest = found.text.partition("\n")
    return Repository(cwd, root, rest.partition("\n")[0])


async def _repository(request: web.Request, value: Any = None) -> Repository:
    """The repository a request is about; 409 when the project has none."""
    cwd = project_directory(request, value)
    repository = await _find_repository(cwd)
    if repository is None:
        installed = shutil.which("git") is not None
        raise ApiError(
            409, "This folder is not a Git repository." if installed else "Git is not installed."
        )
    return repository


def _checked(result: Completed, status: int = 409) -> Completed:
    """``result`` when the command succeeded; otherwise what it reported, as an error."""
    if result.code != 0:
        raise ApiError(status, result.message)
    return result


def _paths(cwd: str, value: Any) -> list[str]:
    """The ``paths`` of a request, each checked to stay inside the project."""
    if not isinstance(value, list) or not 0 < len(value) <= STATUS_LIMIT:
        raise ApiError(400, f"`paths` must list 1 to {STATUS_LIMIT} paths.")
    return [entry_inside(cwd, item, name="paths").relative for item in value]


async def _revision(cwd: str, value: Any, name: str) -> str:
    """The commit ``value`` names, as a full hash; 400 when it names none."""
    if (
        not isinstance(value, str)
        or not 0 < len(value) <= 200
        or value.startswith("-")
        or any(mark.isspace() or mark == "\x00" for mark in value)
    ):
        raise ApiError(400, f"`{name}` must name a commit.")
    found = await git(cwd, "rev-parse", "--verify", "--quiet", f"{value}^{{commit}}")
    if found.code != 0:
        raise ApiError(400, f"No such commit: {value}")
    return found.text.strip()


async def _has_commits(cwd: str) -> bool:
    return (await git(cwd, "rev-parse", "--verify", "--quiet", "HEAD")).code == 0


async def _current_branch(cwd: str) -> str | None:
    found = await git(cwd, "symbolic-ref", "--quiet", "--short", "HEAD")
    return found.text.strip() or None if found.code == 0 else None


async def _branch_name(cwd: str, value: Any, name: str) -> str:
    """A name Git accepts for a branch; 400 otherwise."""
    if not isinstance(value, str) or not 0 < len(value) <= 200 or value.startswith("-"):
        raise ApiError(400, f"`{name}` must be a branch name.")
    checked = await git(cwd, "check-ref-format", "--branch", value)
    if checked.code != 0:
        raise ApiError(400, f"{value} is not a valid branch name.")
    return checked.text.strip()


async def _branch_exists(cwd: str, name: str) -> bool:
    return (await git(cwd, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}")).code == 0


# -- status ------------------------------------------------------------------------

_NO_REPOSITORY = {
    "repository": False,
    "root": None,
    "branch": None,
    "detached": False,
    "head": None,
    "upstream": None,
    "ahead": None,
    "behind": None,
    "staged": [],
    "unstaged": [],
    "untracked": [],
    "conflicted": [],
    "truncated": False,
}
_GROUPS = ("staged", "unstaged", "untracked", "conflicted")
_AHEAD_BEHIND = re.compile(r"\+(\d+) -(\d+)")


def _local(path: str, prefix: str) -> str | None:
    """A repository path as the project names it; ``None`` outside the project."""
    if not prefix:
        return path
    return path[len(prefix) :] if path.startswith(prefix) else None


def _changed(groups: dict[str, list], codes: str, path: str | None, origin: str | None) -> None:
    """File one entry under ``staged`` and ``unstaged`` by its two status letters."""
    if path is None:
        return
    for group, letter in (("staged", codes[:1]), ("unstaged", codes[1:2])):
        if letter in ("", "."):
            continue
        entry = {"path": path, "status": letter}
        if origin and letter in "RC":
            entry["old_path"] = origin
        groups[group].append(entry)


def _branch_facts(headers: dict[str, str]) -> dict[str, Any]:
    head = headers.get("branch.head")
    commit = headers.get("branch.oid")
    counts = _AHEAD_BEHIND.fullmatch(headers.get("branch.ab", ""))
    detached = head == "(detached)"
    return {
        "branch": None if detached else head,
        "detached": detached,
        "head": None if commit in (None, "(initial)") else commit,
        "upstream": headers.get("branch.upstream"),
        "ahead": int(counts[1]) if counts else None,
        "behind": int(counts[2]) if counts else None,
    }


def _parse_status(text: str, prefix: str) -> dict[str, Any]:
    """``git status --porcelain=v2 --branch -z`` as branch facts and four lists of files."""
    headers: dict[str, str] = {}
    groups: dict[str, list] = {name: [] for name in _GROUPS}
    records = iter(text.split("\0"))
    for record in records:
        kind, _, rest = record.partition(" ")
        if kind == "#":
            name, _, value = rest.partition(" ")
            headers[name] = value
        elif kind == "1" and len(fields := rest.split(" ", 7)) == 8:
            _changed(groups, fields[0], _local(fields[7], prefix), None)
        elif kind == "2" and len(fields := rest.split(" ", 8)) == 9:
            origin = _local(next(records, ""), prefix)
            _changed(groups, fields[0], _local(fields[8], prefix), origin)
        elif kind == "u" and len(fields := rest.split(" ", 9)) == 10:
            if (path := _local(fields[9], prefix)) is not None:
                groups["conflicted"].append({"path": path, "status": "U", "conflict": fields[0]})
        elif kind == "?" and (path := _local(rest, prefix)) is not None:
            groups["untracked"].append({"path": path, "status": "?"})
    return {**_branch_facts(headers), **groups}


def _count(text: str) -> int | None:
    return int(text) if text.isdigit() else None


def _parse_counts(text: str) -> dict[str, tuple[int | None, int | None]]:
    """``--numstat -z`` as lines added and removed by path; ``None`` for a binary file."""
    counts: dict[str, tuple[int | None, int | None]] = {}
    records = iter(text.split("\0"))
    for record in records:
        added, _, rest = record.partition("\t")
        removed, tab, path = rest.partition("\t")
        if not tab:
            continue
        if not path:  # A rename: the old and the new name follow.
            next(records, "")
            path = next(records, "")
        counts[path] = (_count(added), _count(removed))
    return counts


async def _counts(cwd: str, *comparison: str) -> dict[str, tuple[int | None, int | None]]:
    listed = await git(cwd, "diff", *comparison, "--numstat", "-z", "-M", "--relative")
    return _parse_counts(listed.text)


def _line_count(path: str) -> int | None:
    """Lines a new file adds; ``None`` when it is binary, large or not a file."""
    try:
        facts = os.lstat(path)
        if stat.S_ISLNK(facts.st_mode):
            return 1
        if not stat.S_ISREG(facts.st_mode) or facts.st_size > COUNTED_BYTES:
            return None
        with open(path, "rb") as stream:
            data = stream.read()
    except OSError:
        return None
    if b"\x00" in data[:8000]:
        return None
    return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)


def _untracked_entries(cwd: str, paths: list[str]) -> list[dict[str, Any]]:
    """Untracked files as status entries; only the first ones are read for their size."""
    return [
        {
            "path": path,
            "status": "?",
            "added": _line_count(os.path.join(cwd, path)) if at < COUNTED_FILES else None,
            "removed": 0,
        }
        for at, path in enumerate(paths)
    ]


def _with_counts(
    entries: list[dict[str, Any]], counts: dict[str, tuple[int | None, int | None]]
) -> list[dict[str, Any]]:
    for entry in entries:
        entry["added"], entry["removed"] = counts.get(entry["path"], (None, None))
    return entries


async def status(request: web.Request) -> web.Response:
    """The branch and what is staged, unstaged, untracked and in conflict in the project."""
    cwd = project_directory(request)
    repository = await _find_repository(cwd)
    if repository is None:
        return json_response(_NO_REPOSITORY)
    listed, unstaged, staged = await asyncio.gather(
        git(cwd, "status", "--porcelain=v2", "--branch", "-z", "--untracked-files=all", "--", "."),
        _counts(cwd, "--ours"),
        _counts(cwd, "--cached"),
    )
    state = _parse_status(_checked(listed).text, repository.prefix)
    truncated = any(len(state[name]) > STATUS_LIMIT for name in _GROUPS)
    for name in _GROUPS:
        del state[name][STATUS_LIMIT:]
    untracked = [entry["path"] for entry in state["untracked"]]
    state.update(
        repository=True,
        root=repository.root,
        staged=_with_counts(state["staged"], staged),
        unstaged=_with_counts(state["unstaged"], unstaged),
        conflicted=_with_counts(state["conflicted"], unstaged),
        untracked=await blocking(_untracked_entries, cwd, untracked),
        truncated=truncated,
    )
    return json_response(state)


# -- scopes ------------------------------------------------------------------------


class Comparison(NamedTuple):
    """What a scope compares, as the Git command that shows it."""

    arguments: tuple[str, ...]
    # The newer side is the working tree, so untracked files are part of it.
    untracked: bool
    base: str | None = None


def _scope(request: web.Request) -> str:
    scope = request.query.get("scope", "unstaged")
    if scope not in SCOPES:
        raise ApiError(400, f"`scope` must be one of: {', '.join(SCOPES)}.")
    return scope


async def _default_base(cwd: str) -> str | None:
    """The branch new work is compared with: the remote's default branch, else main or master."""
    remote = "origin"
    if branch := await _current_branch(cwd):
        configured = await git(cwd, "config", "--get", f"branch.{branch}.remote")
        remote = configured.text.strip().strip(".") or remote
    head = await git(cwd, "symbolic-ref", "--quiet", "--short", f"refs/remotes/{remote}/HEAD")
    if head.code == 0 and head.text.strip():
        return head.text.strip()
    candidates = (
        f"refs/remotes/{remote}/main",
        f"refs/remotes/{remote}/master",
        "refs/heads/main",
        "refs/heads/master",
    )
    listed = await git(cwd, "for-each-ref", "--format=%(refname)", *candidates)
    present = set(listed.text.split())
    return next((ref.split("/", 2)[2] for ref in candidates if ref in present), None)


async def _committed_tree(cwd: str) -> str:
    """``HEAD``, or the empty tree in a repository that has no commit yet."""
    if await _has_commits(cwd):
        return "HEAD"
    empty = _checked(await git(cwd, "hash-object", "-t", "tree", "--stdin", stdin=b""))
    return empty.text.strip()


async def _branch_point(cwd: str, base: str) -> str:
    await _revision(cwd, base, "base")
    fork = await git(cwd, "merge-base", base, "HEAD")
    if fork.code != 0 or not fork.text.strip():
        raise ApiError(409, f"This branch shares no history with {base}.")
    return fork.text.strip()


async def _comparison(cwd: str, scope: str, base: Any, commit: Any) -> Comparison:
    """How ``scope`` reads as a Git command; a bad ``base`` or ``commit`` is refused."""
    if scope == "unstaged":
        # ``--ours`` shows a file in conflict against our side instead of a three-way diff.
        return Comparison(("diff", "--ours"), True)
    if scope == "staged":
        return Comparison(("diff", "--cached"), False)
    if scope == "all":
        return Comparison(("diff", await _committed_tree(cwd)), True)
    if scope == "branch":
        name = base or await _default_base(cwd)
        if not name:
            raise ApiError(409, "No base branch was found; name one with `base`.")
        return Comparison(("diff", await _branch_point(cwd, name)), True, name)
    shown = await _revision(cwd, commit, "commit")
    return Comparison(("show", "--format=", "-m", "--first-parent", shown), False)


async def _untracked(cwd: str, paths: list[str]) -> list[str]:
    """Files Git neither tracks nor ignores, under ``paths`` or in the whole project."""
    listed = await git(cwd, "ls-files", "-z", "--others", "--exclude-standard", "--", *paths)
    return [path for path in listed.text.split("\0") if path]


def _parse_changes(text: str) -> list[dict[str, Any]]:
    """``--raw --numstat -z`` as one entry per file, in Git's order."""
    files: dict[str, dict[str, Any]] = {}
    records = iter(text.split("\0"))
    for record in records:
        if not record.startswith(":"):
            continue
        letter = record.rsplit(" ", 1)[-1][:1]
        path = next(records, "")
        entry: dict[str, Any] = {"status": letter}
        if letter in "RC":
            entry["old_path"], path = path, next(records, "")
        # A file in conflict is listed twice; it stays a conflict.
        if files.get(path, {}).get("status") != "U":
            files[path] = {"path": path, **entry}
    return _with_counts(list(files.values()), _parse_counts(text))


async def _scope_files(cwd: str, scope: str, comparison: Comparison) -> list[dict[str, Any]]:
    listed = await git(cwd, *comparison.arguments, "--raw", "--numstat", "-z", "-M", "--relative")
    files = _parse_changes(_checked(listed).text)
    if scope == "staged":
        files = [entry for entry in files if entry["status"] != "U"]
    if comparison.untracked:
        files += await blocking(_untracked_entries, cwd, await _untracked(cwd, []))
    return files


async def changes(request: web.Request) -> web.Response:
    """The files a scope changes, with the lines each adds and removes."""
    repository = await _repository(request)
    cwd, scope = repository.cwd, _scope(request)
    comparison = await _comparison(
        cwd, scope, request.query.get("base"), request.query.get("commit")
    )
    files = await _scope_files(cwd, scope, comparison)
    return json_response(
        {
            "scope": scope,
            "base": comparison.base,
            "files": files[:STATUS_LIMIT],
            "truncated": len(files) > STATUS_LIMIT,
        }
    )


# -- patches -----------------------------------------------------------------------

_PATCH_FLAGS = (
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "-M",
)
_UNMERGED_NOTE = re.compile(rb"^\* Unmerged path [^\n]*\n", re.MULTILINE)
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)", re.DOTALL)


def _reads_as_file(path: str) -> bool:
    """Whether Git can read ``path`` without waiting: a file, or a link that leads to no device."""
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return False
    if not stat.S_ISLNK(mode):
        return stat.S_ISREG(mode)
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return True  # A link to nothing: Git shows where it points.
    return stat.S_ISREG(mode) or stat.S_ISDIR(mode)


async def _addition(cwd: str, path: str, limit: int) -> Completed:
    """An untracked file as the patch that would add it; empty for what is not a file."""
    if not await blocking(_reads_as_file, os.path.join(cwd, path)):
        return Completed(0, b"", b"")
    return await git(cwd, "diff", "--no-index", *_PATCH_FLAGS, "--", "/dev/null", path, limit=limit)


async def _patch(cwd: str, comparison: Comparison, paths: list[str]) -> tuple[bytes, bool]:
    """The patch of ``paths`` (the whole project when empty) and whether it was cut."""
    tracked = await git(
        cwd, *comparison.arguments, *_PATCH_FLAGS, "--relative", "--", *paths, limit=DIFF_LIMIT
    )
    data = _UNMERGED_NOTE.sub(b"", _checked(tracked).stdout)
    if tracked.truncated or not comparison.untracked or (paths and data):
        return data, tracked.truncated
    untracked = await _untracked(cwd, paths)
    for path in untracked[:UNTRACKED_PATCHES]:
        if len(data) >= DIFF_LIMIT:
            return data, True
        added = await _addition(cwd, path, DIFF_LIMIT - len(data))
        data += added.stdout
        if added.truncated:
            return data, True
    return data, len(untracked) > UNTRACKED_PATCHES


def _recounted(header: str, body: list[str]) -> str:
    """A hunk header whose line counts match the lines that follow it."""
    match = _HUNK.fullmatch(header)
    if match is None:
        return header
    old = sum(1 for line in body if line.startswith((" ", "-")))
    new = sum(1 for line in body if line.startswith((" ", "+")))
    # A side without lines is written as the line before it.
    old_start = int(match[1]) - (1 if old == 0 and match[2] != "0" else 0)
    new_start = int(match[3]) - (1 if new == 0 and match[4] != "0" else 0)
    return f"@@ -{old_start},{old} +{new_start},{new} @@{match[5]}"


def _whole_patch(text: str) -> str:
    """A patch that was cut, ended where it is a valid patch again.

    A file whose header was cut is dropped. The last hunk keeps the lines that
    arrived, and its header is recounted to match them.
    """
    lines = text.split("\n")[:-1]
    file_at = max(
        (at for at, line in enumerate(lines) if line.startswith("diff --git ")), default=0
    )
    hunk_at = max((at for at, line in enumerate(lines) if line.startswith("@@ ")), default=-1)
    if hunk_at < file_at:
        lines = lines[:file_at]
    elif hunk_at == len(lines) - 1:
        lines = lines[:hunk_at]
    else:
        lines[hunk_at] = _recounted(lines[hunk_at], lines[hunk_at + 1 :])
    return "".join(line + "\n" for line in lines)


def _patch_text(data: bytes, truncated: bool) -> tuple[str, bool]:
    """The patch as text, and whether bytes that are not UTF-8 had to be replaced."""
    if truncated:
        data = data[: data.rfind(b"\n") + 1]
    try:
        text, lossy = data.decode("utf-8"), False
    except UnicodeDecodeError:
        text, lossy = data.decode("utf-8", "replace"), True
    return (_whole_patch(text) if truncated else text), lossy


async def diff(request: web.Request) -> web.Response:
    """A scope's unified diff, for one file with ``path`` or for the whole project."""
    repository = await _repository(request)
    cwd, scope = repository.cwd, _scope(request)
    names = (request.query.get("old_path"), request.query.get("path"))
    paths = [entry_inside(cwd, name).relative for name in names if name]
    comparison = await _comparison(
        cwd, scope, request.query.get("base"), request.query.get("commit")
    )
    data, truncated = await _patch(cwd, comparison, paths)
    text, lossy = _patch_text(data, truncated)
    return json_response(
        {
            "scope": scope,
            "base": comparison.base,
            "diff": text,
            "truncated": truncated,
            "lossy": lossy,
        }
    )


# -- the index ---------------------------------------------------------------------

_APPLY = {
    "stage": ("--cached",),
    "unstage": ("--cached", "--reverse"),
    "discard": ("--reverse",),
}


async def stage(request: web.Request) -> web.Response:
    """Add the paths' working tree state, deletions included, to the index."""
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    paths = _paths(repository.cwd, body.get("paths"))
    _checked(await git(repository.cwd, "add", "-A", "--", *paths))
    return json_response({"ok": True})


async def unstage(request: web.Request) -> web.Response:
    """Take the paths out of the index; the working tree is not touched."""
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    paths = _paths(repository.cwd, body.get("paths"))
    _checked(await git(repository.cwd, "reset", "--quiet", "--", *paths))
    return json_response({"ok": True})


async def _listed(cwd: str, paths: list[str], *which: str) -> set[str]:
    listed = await git(cwd, "ls-files", "-z", *which, "--", *paths)
    return set(_checked(listed).text.split("\0"))


def _delete_files(cwd: str, paths: list[str]) -> None:
    for path in paths:
        Path(cwd, path).unlink(missing_ok=True)


async def discard(request: web.Request) -> web.Response:
    """Drop unstaged changes: a tracked file returns to the index's copy, an untracked one is deleted."""
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    cwd = repository.cwd
    if body.get("confirm") is not True:
        raise ApiError(400, "Discarding cannot be undone; send `confirm: true`.")
    paths = _paths(cwd, body.get("paths"))
    tracked = await _listed(cwd, paths, "--cached")
    untracked = await _listed(cwd, paths, "--others", "--exclude-standard")
    for path in paths:
        if path not in tracked and path not in untracked:
            raise ApiError(400, f"There is nothing to discard at {path}.")
    restored = [path for path in paths if path in tracked]
    deleted = [path for path in paths if path not in tracked]
    if restored:
        _checked(await git(cwd, "checkout", "--", *restored))
    await blocking(_delete_files, cwd, deleted)
    return json_response({"ok": True, "restored": restored, "deleted": deleted})


async def apply(request: web.Request) -> web.Response:
    """Stage, unstage or discard exactly the hunks of ``patch``."""
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    action, patch = body.get("action"), body.get("patch")
    if not isinstance(action, str) or action not in _APPLY:
        raise ApiError(400, f"`action` must be one of: {', '.join(_APPLY)}.")
    if not isinstance(patch, str) or not patch.strip() or len(patch) > PATCH_LIMIT:
        raise ApiError(400, "`patch` must be a unified diff of at most 2 MB.")
    try:
        data = (patch if patch.endswith("\n") else patch + "\n").encode("utf-8")
    except UnicodeEncodeError as error:
        raise ApiError(400, "`patch` is not valid Unicode.") from error
    arguments = ["apply", "--whitespace=nowarn", *_APPLY[action]]
    if repository.prefix:
        # The patch names files from the project directory; Git expects them from its root.
        arguments.append(f"--directory={repository.prefix}")
    _checked(await git(repository.cwd, *arguments, "--check", stdin=data))
    _checked(await git(repository.cwd, *arguments, stdin=data))
    return json_response({"ok": True})


# -- commits -----------------------------------------------------------------------

_LOG_FORMAT = "%H%x00%h%x00%an%x00%at%x00%s%x00%b%x1e"
_BODY_CLIP = 4000


async def _refuse_hidden_changes(repository: Repository) -> None:
    """Refuse a commit that would take along staged files the project does not show."""
    if not repository.prefix:
        return
    listed = await git(repository.cwd, "diff", "--cached", "--name-only", "-z")
    elsewhere = [
        path for path in listed.text.split("\0") if path and not path.startswith(repository.prefix)
    ]
    if elsewhere:
        raise ApiError(
            409,
            f"{len(elsewhere)} staged files are outside this folder ({elsewhere[0]}); "
            "commit from the repository root or unstage them.",
        )


async def commit(request: web.Request) -> web.Response:
    """Commit what is staged; ``all`` stages every change in the project first."""
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    cwd = repository.cwd
    message = text_field(body, "message", required=False, limit=64 * 1024)
    if not message.strip():
        raise ApiError(400, "Write a commit message first.")
    amend, everything = body.get("amend") is True, body.get("all") is True
    if everything:
        _checked(await git(cwd, "add", "-A", "--", "."))
    if not amend and (await git(cwd, "diff", "--cached", "--quiet")).code == 0:
        raise ApiError(
            400,
            "There is nothing to commit."
            if everything
            else "Nothing is staged. Stage changes first, or commit all changes.",
        )
    await _refuse_hidden_changes(repository)
    arguments = ["commit", "--quiet", "--file=-", *(["--amend"] if amend else [])]
    _checked(await git(cwd, *arguments, stdin=message.encode(), timeout=120))
    made = _checked(await git(cwd, "log", "--max-count=1", "--format=%H%x00%h%x00%s"))
    sha, short, summary = made.text.rstrip("\n").split("\0", 2)
    return json_response({"commit": sha, "short": short, "summary": summary})


def _log_entry(record: str) -> dict[str, Any]:
    sha, short, author, time, subject, body = record.lstrip("\n").split("\0", 5)
    return {
        "sha": sha,
        "short": short,
        "subject": subject,
        "author": author,
        "time": int(time),
        "body": body.strip()[:_BODY_CLIP],
    }


async def log(request: web.Request) -> web.Response:
    """The most recent commits on the current branch, newest first."""
    repository = await _repository(request)
    limit = query_count(request, "limit", 30, LOG_LIMIT)
    if not await _has_commits(repository.cwd):
        return json_response({"commits": []})
    listed = await git(repository.cwd, "log", f"--max-count={limit}", f"--format={_LOG_FORMAT}")
    records = _checked(listed).text.split("\x1e")
    return json_response({"commits": [_log_entry(record) for record in records if record.strip()]})


# -- branches ----------------------------------------------------------------------

_BRANCH_FORMAT = "%00".join(
    (
        "%(refname:lstrip=2)",
        "%(HEAD)",
        "%(upstream:short)",
        "%(upstream:track,nobracket)",
        "%(objectname:short)",
        "%(committerdate:unix)",
        "%(contents:subject)",
    )
)


def _tracked_count(track: str, word: str) -> int:
    found = re.search(rf"{word} (\d+)", track)
    return int(found[1]) if found else 0


def _branch_entry(line: str) -> dict[str, Any]:
    name, head, upstream, track, sha, time, subject = line.split("\0", 6)
    return {
        "name": name,
        "current": head == "*",
        "upstream": upstream or None,
        "ahead": _tracked_count(track, "ahead") if upstream else None,
        "behind": _tracked_count(track, "behind") if upstream else None,
        "sha": sha,
        "time": int(time) if time.isdigit() else None,
        "subject": subject,
    }


async def branches(request: web.Request) -> web.Response:
    """Local branches, the most recently committed first."""
    repository = await _repository(request)
    listed = await git(
        repository.cwd,
        "for-each-ref",
        "--sort=-committerdate",
        f"--count={BRANCH_LIMIT}",
        f"--format={_BRANCH_FORMAT}",
        "refs/heads",
    )
    entries = [_branch_entry(line) for line in _checked(listed).text.split("\n") if line]
    current = next((entry["name"] for entry in entries if entry["current"]), None)
    return json_response({"branches": entries, "current": current})


async def create_branch(request: web.Request) -> web.Response:
    """Create a branch, switch to one, or both.

    Git refuses a switch that would overwrite local changes; nothing moves then.
    """
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    cwd = repository.cwd
    name = await _branch_name(cwd, body.get("name"), "name")
    checkout = body.get("checkout") is True
    start = [await _revision(cwd, body["from"], "from")] if body.get("from") else []
    exists = await _branch_exists(cwd, name)
    if exists and (start or not checkout):
        raise ApiError(409, f"A branch named {name} already exists.")
    if exists:
        arguments = ["switch", name]
    elif checkout:
        arguments = ["switch", "--no-track", "-c", name, *start]
    else:
        arguments = ["branch", "--no-track", name, *start]
    _checked(await git(cwd, *arguments, timeout=60))
    return json_response({"branch": name, "created": not exists, "checked_out": checkout})


# -- remotes -----------------------------------------------------------------------

_GH_ENV = {
    "GH_PROMPT_DISABLED": "1",
    "GH_NO_UPDATE_NOTIFIER": "1",
    "NO_COLOR": "1",
    "CLICOLOR": "0",
}
_GH_MISSING = "The GitHub CLI (gh) is not installed."
_PR_FIELDS = "number,url,title,state,isDraft,statusCheckRollup"
_CHECK_PASSED = {"SUCCESS", "NEUTRAL", "SKIPPED"}
_CHECK_PENDING = {"", "QUEUED", "IN_PROGRESS", "WAITING", "PENDING", "REQUESTED", "EXPECTED"}
_URL = re.compile(r"https?://\S+")


async def _push_remote(cwd: str) -> str:
    remotes = (await git(cwd, "remote")).text.split()
    if not remotes:
        raise ApiError(409, "This repository has no remote to push to.")
    return "origin" if "origin" in remotes else remotes[0]


async def push(request: web.Request) -> web.Response:
    """Push the current branch; ``set_upstream`` publishes one that has no upstream yet.

    A refusal by the remote is an answer, not an error: ``ok`` is false and
    ``output`` holds what Git said.
    """
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    cwd = repository.cwd
    arguments = ["push"]
    if body.get("set_upstream") is True:
        branch = await _current_branch(cwd)
        if branch is None:
            raise ApiError(409, "No branch is checked out, so there is nothing to publish.")
        arguments += ["--set-upstream", await _push_remote(cwd), branch]
    pushed = await git(cwd, *arguments, timeout=60)
    said = "\n".join(
        part.decode("utf-8", "replace").strip() for part in (pushed.stderr, pushed.stdout) if part
    )
    return json_response({"ok": pushed.code == 0, "output": redact(said.strip())})


def _check_outcome(check: Any) -> str:
    """One check as ``passed``, ``failed`` or ``pending``.

    A check run has a status and, once complete, a conclusion; a commit status
    has only a state.
    """
    if not isinstance(check, dict):
        return "pending"
    progress = str(check.get("status") or "COMPLETED").upper()
    result = str(check.get("conclusion") or check.get("state") or "").upper()
    if progress != "COMPLETED" or result in _CHECK_PENDING:
        return "pending"
    return "passed" if result in _CHECK_PASSED else "failed"


def _checks(rollup: Any) -> dict[str, Any] | None:
    """A pull request's checks as counts and one word; ``None`` when it has none."""
    if not isinstance(rollup, list) or not rollup:
        return None
    counts = {"passed": 0, "failed": 0, "pending": 0}
    for check in rollup:
        counts[_check_outcome(check)] += 1
    state = "failing" if counts["failed"] else "pending" if counts["pending"] else "passing"
    return {"state": state, "total": len(rollup), **counts}


def _viewed(viewed: Completed) -> dict[str, Any]:
    """What ``gh pr view`` said, as the fields of the answer it changes."""
    if viewed.code == 0:
        try:
            data = json.loads(viewed.text)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return {"reason": "The GitHub CLI answered with something that is not a pull request."}
        return {
            "available": True,
            "pr": {
                "number": data.get("number"),
                "url": data.get("url"),
                "title": data.get("title"),
                "state": str(data.get("state") or "").lower(),
                "draft": bool(data.get("isDraft")),
                "checks": _checks(data.get("statusCheckRollup")),
            },
        }
    if "no pull requests found" in viewed.message:
        return {"available": True}
    if viewed.code == 4:
        return {"reason": "The GitHub CLI is not signed in. Run `gh auth login`."}
    return {"reason": viewed.message.splitlines()[0]}


async def pull_request(request: web.Request) -> web.Response:
    """The current branch's pull request, and whether the GitHub CLI can be used here."""
    cwd = project_directory(request)
    payload: dict[str, Any] = {"available": False, "reason": None, "pr": None}
    if shutil.which("gh") is None:
        payload["reason"] = _GH_MISSING
    else:
        fields = ("pr", "view", "--json", _PR_FIELDS)
        payload.update(_viewed(await run("gh", *fields, cwd=cwd, env=_GH_ENV, timeout=30)))
    return json_response(payload)


async def create_pull_request(request: web.Request) -> web.Response:
    """Open a pull request for the current branch, which must already be pushed."""
    body = await read_json(request)
    cwd = project_directory(request, body.get("cwd"))
    title = text_field(body, "title", required=False, limit=256).strip()
    if not title:
        raise ApiError(400, "Give the pull request a title.")
    arguments = ["pr", "create", "--title", title]
    arguments += ["--body", text_field(body, "body", required=False, limit=64 * 1024)]
    if body.get("draft") is True:
        arguments.append("--draft")
    if body.get("base"):
        arguments += ["--base", await _branch_name(cwd, body["base"], "base")]
    if shutil.which("gh") is None:
        raise ApiError(409, _GH_MISSING)
    created = _checked(await run("gh", *arguments, cwd=cwd, env=_GH_ENV, timeout=60))
    links = _URL.findall(created.text)
    return json_response({"url": links[-1] if links else None})


# -- worktrees ---------------------------------------------------------------------


def _worktree_folder(cwd: str) -> str:
    """Where Koder keeps worktrees, relative to the project directory."""
    from koder_agent.harness.paths import worktrees_dir

    return worktrees_dir(cwd).relative_to(Path(cwd).resolve()).as_posix()


def _inside_project(cwd: str, path: str) -> str | None:
    """``path`` relative to the project directory; ``None`` when it is elsewhere."""
    location = PurePath(path)
    if location == PurePath(cwd) or not location.is_relative_to(cwd):
        return None
    return location.relative_to(cwd).as_posix()


def _parse_worktrees(text: str, repository: Repository) -> list[dict[str, Any]]:
    """``git worktree list --porcelain`` as entries; the first is the main working tree."""
    entries: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        fields = dict(line.partition(" ")[::2] for line in block.split("\n") if line)
        if "worktree" not in fields:
            continue
        path = fields["worktree"]
        entries.append(
            {
                "path": path,
                "relative": _inside_project(repository.cwd, path),
                "branch": fields.get("branch", "").removeprefix("refs/heads/") or None,
                "head": fields.get("HEAD"),
                "detached": "detached" in fields,
                "locked": "locked" in fields,
                "prunable": "prunable" in fields,
                "main": not entries,
                "current": path == repository.root,
            }
        )
    return entries


async def _worktrees(repository: Repository) -> list[dict[str, Any]]:
    listed = await git(repository.cwd, "worktree", "list", "--porcelain")
    return _parse_worktrees(_checked(listed).text, repository)


async def worktrees(request: web.Request) -> web.Response:
    """Every working tree of the repository, and the folder new ones go to."""
    repository = await _repository(request)
    return json_response(
        {
            "worktrees": await _worktrees(repository),
            "directory": _worktree_folder(repository.cwd),
        }
    )


async def add_worktree(request: web.Request) -> web.Response:
    """Check a branch out into its own folder inside the project, creating the branch if needed."""
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    cwd = repository.cwd
    branch = await _branch_name(cwd, body.get("branch"), "branch")
    default = f"{_worktree_folder(cwd)}/{branch.replace('/', '-')}"
    target = entry_inside(cwd, body.get("path") or default)
    if os.path.lexists(target.path):
        raise ApiError(409, f"{target.relative} already exists.")
    if await _branch_exists(cwd, branch):
        arguments = ["worktree", "add", str(target.path), branch]
    else:
        arguments = ["worktree", "add", "-b", branch, str(target.path)]
    _checked(await git(cwd, *arguments, timeout=120))
    added = [
        entry for entry in await _worktrees(repository) if entry["relative"] == target.relative
    ]
    return json_response({"worktree": added[0] if added else None}, status=201)


async def remove_worktree(request: web.Request) -> web.Response:
    """Remove a linked working tree inside the project; ``force`` drops its uncommitted changes."""
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    target = entry_inside(repository.cwd, body.get("path"))
    linked = [entry for entry in await _worktrees(repository) if not entry["main"]]
    entry = next((item for item in linked if item["relative"] == target.relative), None)
    if entry is None:
        raise ApiError(404, f"No worktree at {target.relative}.")
    force = ["--force"] if body.get("force") is True else []
    _checked(await git(repository.cwd, "worktree", "remove", *force, entry["path"], timeout=60))
    return json_response({"ok": True})


# -- AI commit & PR message generation --------------------------------------------

_GEN_DIFF_LIMIT = 14 * 1024


def _infer_scope(paths: list[str]) -> str | None:
    if not paths:
        return None
    buckets: dict[str, int] = {}
    for path in paths:
        parts = [p for p in Path(path).parts if p not in (".", "src", "lib", "app")]
        key = parts[0] if len(parts) > 1 else Path(path).stem
        if key:
            buckets[key] = buckets.get(key, 0) + 1
    if len(buckets) == 1:
        only = next(iter(buckets))
        return re.sub(r"[^a-zA-Z0-9_-]", "", only)[:24] or None
    top, count = max(buckets.items(), key=lambda pair: pair[1])
    if count >= max(2, len(paths) * 0.6):
        return re.sub(r"[^a-zA-Z0-9_-]", "", top)[:24] or None
    return None


def _heuristic_message(
    kind: str,
    files: list[dict[str, Any]],
    branch: str | None,
) -> dict[str, str]:
    paths = [str(item.get("path") or "") for item in files if item.get("path")]
    statuses = {str(item.get("status") or "") for item in files}
    added = sum(int(item.get("added") or 0) for item in files)
    removed = sum(int(item.get("removed") or 0) for item in files)

    all_tests = bool(paths) and all(
        "test" in p.lower() or p.endswith(("_test.py", ".test.ts", ".spec.ts")) for p in paths
    )
    all_docs = bool(paths) and all(
        p.lower().endswith((".md", ".rst", ".txt")) or p.startswith("docs/") for p in paths
    )
    if all_tests:
        prefix = "test"
    elif all_docs:
        prefix = "docs"
    elif statuses <= {"A", "?"}:
        prefix = "feat"
    elif branch and branch.startswith(("fix/", "bugfix/", "hotfix/")):
        prefix = "fix"
    elif branch and branch.startswith(("refactor/", "chore/")):
        prefix = branch.split("/", 1)[0]
    else:
        prefix = "feat" if added >= removed else "refactor"

    scope = _infer_scope(paths)
    header_prefix = f"{prefix}({scope})" if scope else prefix
    if len(paths) == 1:
        action = "add" if statuses <= {"A", "?"} else "update"
        subject = f"{header_prefix}: {action} {Path(paths[0]).name}"
    else:
        action = "add" if statuses <= {"A", "?"} else "update"
        subject = f"{header_prefix}: {action} {len(paths)} files"

    if kind == "pr":
        if branch and "/" in branch:
            slug = branch.split("/", 1)[1].replace("-", " ").replace("_", " ").strip()
            if slug:
                subject = f"{header_prefix}: {slug}"
        bullets = []
        for item in files[:15]:
            p = item.get("path", "")
            a = item.get("added")
            r = item.get("removed")
            delta = f" (+{a}/-{r})" if a is not None and r is not None else ""
            bullets.append(f"- `{p}`{delta}")
        if len(files) > 15:
            bullets.append(f"- … and {len(files) - 15} more files")
        body = (
            "## Summary\n\n"
            + f"Updates {len(paths)} file(s) (+{added} / -{removed}).\n\n"
            + "## Changed Files\n\n"
            + "\n".join(bullets)
        )
        return {"message": f"{subject}\n\n{body}", "title": subject, "body": body}

    return {"message": subject, "title": subject, "body": ""}


def _parse_pr_output(raw: str) -> tuple[str, str]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    title = ""
    body_lines: list[str] = []
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not title and stripped:
            title = re.sub(r"^(?:title\s*:\s*|#+\s*)", "", stripped, flags=re.I).strip()
            body_lines = lines[idx + 1 :]
            break
    body = "\n".join(body_lines).strip()
    body = re.sub(r"^body\s*:\s*\n?", "", body, flags=re.I).strip()
    return title[:160], body


async def generate_message(request: web.Request) -> web.Response:
    """Draft a commit message or PR title/body from the repository's active diff."""
    body = await read_json(request)
    repository = await _repository(request, body.get("cwd"))
    cwd = repository.cwd
    kind = str(body.get("kind") or "commit").strip().lower()
    if kind not in {"commit", "pr"}:
        raise ApiError(400, "`kind` must be 'commit' or 'pr'.")

    requested_scope = str(body.get("scope") or "").strip().lower()
    base = str(body.get("base") or "").strip() or None
    branch = await _current_branch(cwd)

    if kind == "pr":
        scopes_to_try = ["branch", "all"]
    elif requested_scope in {"staged", "all", "unstaged"}:
        scopes_to_try = [requested_scope, "all"] if requested_scope != "all" else ["all"]
    else:
        scopes_to_try = ["staged", "all"]

    chosen_files: list[dict[str, Any]] = []
    chosen_comparison: Comparison | None = None
    for candidate in scopes_to_try:
        try:
            comp = await _comparison(cwd, candidate, base if candidate == "branch" else None, None)
            listed = await _scope_files(cwd, candidate, comp)
        except ApiError:
            continue
        if listed:
            chosen_files = listed
            chosen_comparison = comp
            break

    if not chosen_files or chosen_comparison is None:
        raise ApiError(409, "There are no changes to summarize.")

    patch_bytes, _ = await _patch(cwd, chosen_comparison, [])
    diff_excerpt = patch_bytes[:_GEN_DIFF_LIMIT].decode("utf-8", "replace")
    recent_log = await git(cwd, "log", "-n", "5", "--format=%s")
    recent = recent_log.text.strip() if recent_log.code == 0 else ""
    fallback = _heuristic_message(kind, chosen_files, branch)

    # Try the user's configured model first; fall back seamlessly when offline or unconfigured.
    source = "heuristic"
    result = dict(fallback)
    if not os.environ.get("KODER_TEST_ISOLATION"):
        try:
            from koder_agent.utils.client import llm_completion

            file_summary = "\n".join(
                f"- {f['path']} ({f.get('status', 'M')}, +{f.get('added')}/-{f.get('removed')})"
                for f in chosen_files[:40]
            )
            if kind == "commit":
                system_prompt = (
                    "You write concise conventional commit messages (type(scope): summary). "
                    "Return only the commit message text (no code fences or quotes). "
                    "Keep the subject line under 72 characters."
                )
                user_prompt = (
                    f"Branch: {branch or 'detached'}\n"
                    f"Recent commits:\n{recent or '(none)'}\n\n"
                    f"Changed files:\n{file_summary}\n\n"
                    f"Diff excerpt:\n{diff_excerpt}"
                )
                generated = await asyncio.wait_for(
                    llm_completion(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        use_small=True,
                        response_reserve=256,
                    ),
                    timeout=15.0,
                )
                cleaned = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", generated.strip()).strip()
                if cleaned:
                    first_line = cleaned.splitlines()[0].strip()
                    result = {"message": cleaned, "title": first_line, "body": ""}
                    source = "llm"
            else:
                system_prompt = (
                    "You draft concise GitHub pull request titles and Markdown descriptions. "
                    "Put the PR title on the first line (plain text, <= 72 chars), then a blank "
                    "line, then a clear Markdown summary with bullet points. Do not wrap in code fences."
                )
                user_prompt = (
                    f"Branch: {branch or 'detached'}\n"
                    f"Recent commits:\n{recent or '(none)'}\n\n"
                    f"Changed files:\n{file_summary}\n\n"
                    f"Diff excerpt:\n{diff_excerpt}"
                )
                generated = await asyncio.wait_for(
                    llm_completion(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        use_small=True,
                        response_reserve=512,
                    ),
                    timeout=15.0,
                )
                title, pr_body = _parse_pr_output(generated)
                if title:
                    result = {
                        "message": f"{title}\n\n{pr_body}".strip(),
                        "title": title,
                        "body": pr_body or fallback["body"],
                    }
                    source = "llm"
        except Exception:
            pass

    return json_response({"kind": kind, "source": source, **result})


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/git/status", status)
    routes.add_get("/api/git/changes", changes)
    routes.add_get("/api/git/diff", diff)
    routes.add_post("/api/git/stage", stage)
    routes.add_post("/api/git/unstage", unstage)
    routes.add_post("/api/git/discard", discard)
    routes.add_post("/api/git/apply", apply)
    routes.add_post("/api/git/commit", commit)
    routes.add_post("/api/git/generate-message", generate_message)
    routes.add_get("/api/git/log", log)
    routes.add_get("/api/git/branches", branches)
    routes.add_post("/api/git/branch", create_branch)
    routes.add_post("/api/git/push", push)
    routes.add_get("/api/git/pr", pull_request)
    routes.add_post("/api/git/pr", create_pull_request)
    routes.add_get("/api/git/worktrees", worktrees)
    routes.add_post("/api/git/worktrees", add_worktree)
    routes.add_delete("/api/git/worktrees", remove_worktree)
