"""Fetch declared Git objects in controlled SETUP, without checking out code."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import io
import math
import re
import shlex
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from agents.sandbox.entries import Dir, File, GitRepo
from agents.sandbox.types import Permissions

from koder_agent.core.security import SecurityGuard
from koder_agent.utils.async_tasks import await_owned_task

from .command_environment import cleanup_environment_file, prepare_command_environment
from .manifest import DEFAULT_EXCLUDES, workspace_relative_path
from .sessions import SandboxSessionError


def declared_git_sources(raw):
    """Only inspect declaration fields, never file contents or arbitrary config values."""

    def visit(value):
        if isinstance(value, GitRepo):
            yield value
        elif isinstance(value, Dir):
            for child in value.children.values():
                yield from visit(child)
        elif isinstance(value, dict):
            if value.get("type") in {"git_repo", "koder_git_repo"}:
                yield GitRepo.model_validate({**value, "type": "git_repo"})
            elif value.get("type") == "dir":
                for child in value.get("children", {}).values():
                    yield from visit(child)

    for entry in (raw.get("manifest") or {}).get("entries", {}).values():
        yield from visit(entry)
    skills = raw.get("skills")
    if isinstance(skills, dict):
        yield from visit(skills.get("from_"))
        lazy = skills.get("lazy_from")
        if isinstance(lazy, dict):
            yield from visit(lazy.get("source"))


def git_url(source):
    """V1 supports explicit HTTPS hosts/paths and one ref, without helpers or credentials."""
    if source.ephemeral:
        raise ValueError("Git sources are frozen inputs; ephemeral recovery refetch is unsupported")
    endpoint = urlsplit("https://" + source.host)
    try:
        port = endpoint.port
    except ValueError as error:
        raise ValueError("Git source host has an invalid HTTPS port") from error
    if (
        not endpoint.hostname
        or endpoint.username is not None
        or endpoint.password is not None
        or endpoint.path
        or endpoint.query
        or endpoint.fragment
        or not re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]+)?", source.host)
        or port == 0
    ):
        raise ValueError("Git sources require an HTTPS hostname, without credentials or a scheme")
    path = workspace_relative_path(source.repo)
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in path.parts):
        raise ValueError("Git sources require a repository path, not a URL or SSH transport")
    if (
        not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./-]*", source.ref)
        or ".." in source.ref
        or "//" in source.ref
        or source.ref.endswith(("/", ".lock"))
    ):
        raise ValueError("Git source ref must be an explicit branch, tag, or commit")
    if source.subpath not in {None, "", "."}:
        workspace_relative_path(source.subpath)
    suffix = "" if source.repo.endswith(".git") else ".git"
    return f"https://{source.host}/{source.repo}{suffix}"


def parse_git_tree(data, *, max_entries, max_bytes, max_file_bytes):
    entries, seen, total = [], set(), 0
    records = data.split(b"\0")
    if records[-1] != b"" or len(records) - 1 > max_entries:
        raise ValueError("Git package exceeds its entry limit or has an invalid tree")
    for record in records[:-1]:
        try:
            header, name = record.split(b"\t", 1)
            mode, kind, oid, length = header.split()
            relative = workspace_relative_path(name.decode("utf-8"))
        except (ValueError, UnicodeError) as error:
            raise ValueError("Git package contains an invalid path or tree entry") from error
        if relative.as_posix() in seen:
            raise ValueError("Git package contains duplicate paths")
        seen.add(relative.as_posix())
        if kind != b"blob" or mode not in {b"100644", b"100755"}:
            raise ValueError(
                "Git packages support regular files only; links/submodules are unsupported"
            )
        if not re.fullmatch(rb"[0-9a-f]{40}", oid) or not length.isdigit():
            raise ValueError("Git package contains an invalid object")
        size = int(length)
        total += size
        if size > max_file_bytes or total > max_bytes:
            raise ValueError("Git package exceeds its byte limit")
        if any(
            fnmatch.fnmatchcase(part, pattern)
            for part in relative.parts
            for pattern in (*DEFAULT_EXCLUDES, ".gitmodules", ".gitattributes")
        ):
            continue
        entries.append((relative, oid.decode(), size, int(mode, 8) & 0o777))
    directories = {parent for path, *_ in entries for parent in path.parents}
    if len(entries) + len(directories) > max_entries:
        raise ValueError("Git package exceeds its entry limit")
    return entries


def compile_git_blobs(stream, entries):
    root = Dir()
    for path, oid, size, mode in entries:
        if stream.readline(128) != f"{oid} blob {size}\n".encode():
            raise ValueError("Git object header does not match the frozen tree")
        data = stream.read(size)
        if len(data) != size or stream.read(1) != b"\n":
            raise ValueError("Git object content is incomplete")
        # Git's blob id binds the streamed bytes to the fetched commit tree.
        if hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest() != oid:
            raise ValueError("Git object content does not match the fetched commit")
        directory = root
        for part in path.parts[:-1]:
            child = directory.children.setdefault(part, Dir())
            if not isinstance(child, Dir):
                raise ValueError("Git package file/directory paths overlap")
            directory = child
        if path.name in directory.children:
            raise ValueError("Git package file/directory paths overlap")
        directory.children[path.name] = File(content=data, permissions=Permissions.from_mode(mode))
    if stream.read(1):
        raise ValueError("Git object stream contains unexpected data")
    return root


async def materialize_git(runtime, session, source, *, max_entries, max_bytes, max_file_bytes):
    url = git_url(source)
    admission = runtime.control.capture(setup=True)
    timeout = min(
        runtime.execution_plan.config.limits.inputs.timeout_seconds,
        runtime.execution_plan.config.limits.max_command_timeout_seconds,
    )
    relative = Path(".koder-git-" + uuid.uuid4().hex)
    session.register_persist_workspace_skip_path(relative)
    scratch = Path(session.state.manifest.root) / relative
    repo, tree, requests, blobs = (scratch / name for name in ("repo", "tree", "requests", "blobs"))
    values = await runtime.workload_environment()
    # This is a data importer, not a user workload: retain only managed proxy
    # access, excluding PATH/loader/shell/Git overrides and unrelated secrets.
    values = {
        name: value
        for name, value in values.items()
        if name
        in {"HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "NO_PROXY", "no_proxy"}
    }
    values.update(
        {
            "PATH": "/usr/bin:/bin",
            "HOME": str(scratch),
            "LC_ALL": "C.UTF-8",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ALLOW_PROTOCOL": "https",
        }
    )
    ca = runtime.backend_control.proxy_ca_path
    git = [
        "/usr/bin/git",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "credential.helper=",
        "-c",
        "http.proxyAuthMethod=basic",
        "-c",
        "protocol.allow=never",
        "-c",
        "protocol.https.allow=always",
        "-c",
        "http.sslVerify=true",
        "-c",
        "http.proxySSLVerify=true",
        "-c",
        f"http.sslCAInfo={ca}",
        "-c",
        f"http.proxySSLCAInfo={ca}",
        "-c",
        "http.followRedirects=false",
        "-c",
        "fetch.unpackLimit=1",
        "-c",
        "transfer.unpackLimit=1",
        "-c",
        "gc.auto=0",
    ]

    async def execute(argv, *, stdin=None, stdout=None):
        command = shlex.join(str(value) for value in argv)
        reason = SecurityGuard.validate_command(command) or runtime._command_policy_violation(
            command, "."
        )
        if reason:
            raise PermissionError(reason)
        await runtime._authorize("run_shell", {"command": command})
        runtime.control.recheck(admission)
        if stdin is not None:
            command += " < " + shlex.quote(str(stdin))
        if stdout is not None:
            command += " > " + shlex.quote(str(stdout))
        if argv[0] == "/usr/bin/git":
            command += " 2> " + shlex.quote(str(scratch / "stderr"))
        # One shallow pack and bounded tree/blob files; avoid unpacking loose objects.
        blocks = math.ceil((max_bytes + max_entries * 4096 + 65536) / 512)
        command = f"ulimit -f {blocks} && exec " + command
        wrapped, env_file = await prepare_command_environment(
            session,
            command,
            values,
            user=runtime.run_as,
            directory=runtime._command_environment_directory,
        )
        try:
            runtime.control.recheck(admission)
            result = await session.exec(
                wrapped, shell=["sh", "-c"], user=runtime.run_as, timeout=timeout
            )
        finally:
            await cleanup_environment_file(session, env_file, user=runtime.run_as)
        runtime.control.recheck(admission)
        if result.exit_code:
            raise SandboxSessionError(
                "controlled Git package preparation failed; inspect its SETUP network rules, ref, and image Git support"
            )
        return result

    primary_error = None
    try:
        async with (
            runtime.control.activity(command=True, timeout=timeout),
            asyncio.timeout(timeout),
        ):
            await execute(["/bin/mkdir", "-p", "--", scratch])
            await execute([*git, "init", "--bare", "--template=", repo])
            await execute(
                [
                    *git,
                    "-C",
                    repo,
                    "fetch",
                    "--depth=1",
                    "--no-tags",
                    "--no-recurse-submodules",
                    "--",
                    url,
                    source.ref,
                ]
            )
            result = await execute(
                [*git, "-C", repo, "rev-parse", "--verify", "FETCH_HEAD^{commit}"]
            )
            commit = result.stdout.decode().strip()
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise ValueError("Git source did not resolve to one commit")
            if re.fullmatch(r"[0-9a-fA-F]{40}", source.ref) and commit != source.ref.lower():
                raise ValueError("Git source resolved to a different explicit commit")
            selector = commit + (
                ":" + source.subpath if source.subpath not in {None, "", "."} else ""
            )
            await execute([*git, "-C", repo, "ls-tree", "-r", "-l", "-z", selector], stdout=tree)
            runtime.control.recheck(admission)
            with await session.read(tree, user=runtime.run_as) as stream:
                data = stream.read(max_entries * 4096 + 1)
            if len(data) > max_entries * 4096:
                raise ValueError("Git tree exceeds its entry/path budget")
            entries = parse_git_tree(
                data, max_entries=max_entries, max_bytes=max_bytes, max_file_bytes=max_file_bytes
            )
            runtime.control.recheck(admission)
            await session.write(
                requests,
                io.BytesIO("".join(oid + "\n" for _, oid, *_ in entries).encode()),
                user=runtime.run_as,
            )
            await execute([*git, "-C", repo, "cat-file", "--batch"], stdin=requests, stdout=blobs)
            runtime.control.recheck(admission)
            with await session.read(blobs, user=runtime.run_as) as stream:
                directory = compile_git_blobs(stream, entries)
            runtime.control.recheck(admission)
            return directory, commit
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            await await_owned_task(asyncio.create_task(session.rm(scratch, recursive=True)))
        except Exception:
            if primary_error is None:
                raise
