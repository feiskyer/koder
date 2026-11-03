"""Bounded SETUP downloads with durable input and no-clobber file receipts."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import time
import uuid
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .audit import AuditEvent
from .config import BootstrapStep
from .egress import RequestIntent
from .manifest import workspace_relative_path
from .workspace_io import _candidate_bytes, _stage_candidate

MAX_FETCHES = 256
_UNRESOLVED = {"downloading", "ready", "intent", "unknown"}
_STATES = _UNRESOLVED | {"applied", "reused", "conflict", "failed"}


class SetupFetchError(RuntimeError):
    """A fetch failed; the saved receipt determines whether any write is known."""


def _hex(value, length):
    return (
        isinstance(value, str)
        and len(value) == length
        and all(char in "0123456789abcdef" for char in value)
    )


def validate_fetches(records):
    """Check persisted receipts without granting authority from their contents."""
    if not isinstance(records, list) or len(records) > MAX_FETCHES:
        raise ValueError("invalid SETUP fetch ledger")
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid SETUP fetch record")
        identity = record.get("identity")
        if (
            not _hex(record.get("id"), 32)
            or record["id"] in seen
            or not isinstance(identity, dict)
            or set(identity) != {"runtime_id", "session_id", "node_id", "generation"}
            or any(
                not isinstance(value, str) or not value or len(value) > 256
                for value in identity.values()
            )
            or not _hex(record.get("step_fingerprint"), 64)
            or not _hex(record.get("sha256"), 64)
            or not isinstance(record.get("policy_digest"), str)
            or not isinstance(record.get("authority_digest"), str)
            or not isinstance(record.get("rule_id"), str)
            or not record["rule_id"]
            or record.get("status") not in _STATES
            or type(record.get("charged")) is not bool
            or type(record.get("max_bytes")) is not int
            or record["max_bytes"] <= 0
            or type(record.get("size")) is not int
            or not 0 <= record["size"] <= record["max_bytes"]
            or any(
                type(record.get(key)) is not int or record[key] < 0
                for key in ("epoch", "checkpoint", "revision")
            )
            or record.get("maintenance_operation_id") is not None
            and not _hex(record["maintenance_operation_id"], 32)
            or workspace_relative_path(record.get("path", "")).as_posix() != record["path"]
        ):
            raise ValueError("invalid SETUP fetch identity or content")
        if record["status"] in {"ready", "intent", "applied"} and not record["charged"]:
            raise ValueError("SETUP fetch receipt lacks committed input usage")
        seen.add(record["id"])


def has_unresolved_fetches(records):
    return any(record["status"] in _UNRESOLVED for record in records)


async def _checked(operation, recheck):
    try:
        recheck()
    except BaseException:
        if inspect.iscoroutine(operation):
            operation.close()
        raise
    result = await operation
    recheck()
    return result


async def _metadata(runtime, session, path, timeout, recheck):
    return (await _inspect(runtime, session, path, 0, timeout, recheck))["kind"]


async def _inspect(runtime, session, path, maximum, timeout, recheck):
    path = Path(path)
    if path.is_absolute():
        path = path.relative_to(Path(session.state.manifest.root))
    result = await _checked(
        _control(runtime, session, "inspect", path.as_posix(), str(maximum), timeout),
        recheck,
    )
    if result.exit_code:
        raise SetupFetchError(
            "fetch file changed or could not be inspected without following links"
        )
    return json.loads(result.stdout)


async def _destination(runtime, session, path, maximum, timeout, recheck):
    missing = []
    for parent in reversed(PurePosixPath(path).parents):
        if parent == PurePosixPath("."):
            continue
        kind = await _metadata(runtime, session, parent.as_posix(), timeout, recheck)
        if kind is None:
            missing.append(parent.as_posix())
        elif kind != "d":
            raise SetupFetchError("fetch destination parent is not a workspace directory")
    version = await _inspect(runtime, session, path, maximum, timeout, recheck)
    return version["kind"], version, missing


# Metadata, bounded hashes and publication use no-follow directory/file
# descriptors. The helper returns metadata only, never file contents.
_FILE_CONTROL = """\
import hashlib, json, os, stat, sys
from contextlib import contextmanager
action, root, relative, argument = sys.argv[1:]
flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
root_fd = os.open(root, flags)

@contextmanager
def directory(parts, create=False):
    fd = os.dup(root_fd)
    try:
        for name in parts:
            if create:
                try:
                    os.mkdir(name, mode=0o755, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)

def version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

try:
    parts = relative.split('/')
    if action == 'inspect':
        maximum = int(argument)
        try:
            with directory(parts[:-1]) as parent:
                initial = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                result = {'kind': 'd' if stat.S_ISDIR(initial.st_mode) else 'other', 'size': 0, 'sha256': None}
                if stat.S_ISREG(initial.st_mode):
                    fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                    with os.fdopen(fd, 'rb') as stream:
                        opened = os.fstat(stream.fileno())
                        if not stat.S_ISREG(opened.st_mode) or version(initial) != version(opened):
                            raise RuntimeError('file changed before inspection')
                        result = {'kind': '-', 'size': opened.st_size, 'sha256': None}
                        if opened.st_size <= maximum:
                            digest, remaining = hashlib.sha256(), maximum + 1
                            while remaining:
                                chunk = stream.read(min(65536, remaining))
                                if not chunk:
                                    break
                                digest.update(chunk)
                                remaining -= len(chunk)
                            if maximum + 1 - remaining != opened.st_size:
                                raise RuntimeError('file size changed during inspection')
                            result['sha256'] = digest.hexdigest()
                        current = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                        if version(opened) != version(os.fstat(stream.fileno())) or version(opened) != version(current):
                            raise RuntimeError('file changed during inspection')
        except FileNotFoundError:
            result = {'kind': None, 'size': 0, 'sha256': None}
        print(json.dumps(result))
    elif action == 'prepare':
        staging = argument.split('/')
        with directory(staging[:-1]) as parent:
            os.mkdir(staging[-1], mode=0o700, dir_fd=parent)
            os.fsync(parent)
    else:
        with directory(argument.split('/')) as source, directory(parts[:-1], create=True) as parent:
            os.link('payload', parts[-1], src_dir_fd=source, dst_dir_fd=parent, follow_symlinks=False)
            os.fsync(parent)
finally:
    os.close(root_fd)
"""


async def _control(runtime, session, action, relative, argument, timeout):
    return await session.exec(
        "/usr/bin/env",
        "-i",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "python3",
        "-I",
        "-S",
        "-c",
        _FILE_CONTROL,
        action,
        str(session.state.manifest.root),
        relative,
        argument,
        shell=False,
        user=runtime.run_as,
        timeout=timeout,
    )


async def _publish(runtime, session, record, data, timeout, recheck):
    root = Path(session.state.manifest.root)
    parent = PurePosixPath(record["path"]).parent
    while parent != PurePosixPath("."):
        kind = await _metadata(runtime, session, parent.as_posix(), timeout, recheck)
        if kind == "d":
            break
        if kind is not None:
            raise SetupFetchError("fetch staging parent is not a workspace directory")
        parent = parent.parent
    relative_staging = parent / (".koder-fetch-" + record["id"])
    staging = root / relative_staging
    session.register_persist_workspace_skip_path(relative_staging)

    async def execute(action):
        return await _control(
            runtime, session, action, record["path"], relative_staging.as_posix(), timeout
        )

    created = False
    try:
        recheck()
        preparation = asyncio.create_task(execute("prepare"))
        try:
            result = await await_owned_task(preparation)
        finally:
            if not preparation.cancelled() and preparation.exception() is None:
                created = preparation.result().exit_code == 0
        recheck()
        if result.exit_code:
            raise SetupFetchError("fetch staging directory could not be created exclusively")
        await _checked(
            session.write(staging / "payload", io.BytesIO(data), user=runtime.run_as), recheck
        )
        staged = await _inspect(runtime, session, staging / "payload", len(data), timeout, recheck)
        if staged["sha256"] != record["sha256"] or staged["size"] != len(data):
            raise SetupFetchError("fetch staging bytes did not match the approved content")
        result = await _checked(execute("publish"), recheck)
        if result.exit_code:
            raise SetupFetchError(
                "fetch destination could not be published without replacing existing work"
            )
        actual = await _inspect(runtime, session, record["path"], len(data), timeout, recheck)
        if actual["sha256"] != record["sha256"] or actual["size"] != len(data):
            raise SetupFetchError("published fetch bytes were not confirmed")
    finally:
        if created:

            async def remove():
                async with asyncio.timeout(5):
                    await session.rm(staging, recursive=True, user=runtime.run_as)

            await await_owned_task(asyncio.create_task(remove()))


def fetch_destination(runtime, step: BootstrapStep, *, package_id=None) -> str:
    """Resolve the explicit package prefix; ordinary targets remain workspace-relative."""
    destination = step.destination
    if destination.startswith("${PACKAGE}/"):
        if package_id is None:
            raise ValueError("package fetch destination requires a declared package")
        package = runtime.capability_packages.packages[package_id]
        suffix = workspace_relative_path(destination.removeprefix("${PACKAGE}/"))
        return (workspace_relative_path(package.root) / suffix).as_posix()
    return workspace_relative_path(destination).as_posix()


async def run_setup_fetch(runtime, step: BootstrapStep, *, package_id=None) -> int:
    """Fetch one compiled step and return zero only after its file receipt saves."""
    if step.kind != "fetch_artifact" or step.network != "host_tools":
        raise ValueError("SETUP fetch requires a fetch_artifact step")
    owner, workspace, files = runtime.control, runtime.workspace, runtime.files
    admission = owner.capture(setup=True)
    plan = owner.plan
    path = fetch_destination(runtime, step, package_id=package_id)
    source_path = workspace_relative_path(step.path).as_posix()
    rule = next((item for item in plan.config.network.setup.rules if item.id == step.rule_id), None)
    if rule is None or not _hex(step.sha256, 64):
        raise ValueError("SETUP fetch requires its compiled rule and content digest")
    budget = runtime.prepared.input_budget
    records = files.content.fetches
    if has_unresolved_fetches(records):
        raise SetupFetchError("unconfirmed SETUP fetch cannot be replayed")
    if len(records) >= MAX_FETCHES:
        raise SetupFetchError("SETUP fetch receipt limit reached")
    deadline = time.monotonic() + step.timeout_seconds
    budget_deadline = budget.operation_deadline(initial=not owner._maintenance_active)
    if budget_deadline is not None:
        deadline = min(deadline, budget_deadline)

    def recheck():
        if (
            runtime.control is not owner
            or runtime.workspace is not workspace
            or owner.plan is not plan
        ):
            raise PermissionError("SETUP fetch workspace or plan changed")
        owner.recheck(admission)

    async def save(*, budget_changed=False):
        try:
            await files._persist_content()
        except BaseException:
            if budget_changed:
                budget.known = False
            owner.revoke_access("setup_fetch_persistence_failed")
            raise

    package_target = None
    if package_id is not None:
        if PurePosixPath(path).is_relative_to(
            runtime.capability_packages.packages[package_id].root
        ):
            package_target = package_id

    async def authorize(tool):
        await runtime._authorize(tool, {"path": path}, package_id=package_target)

    async with files.snapshot_scope(), asyncio.timeout_at(deadline), AsyncExitStack() as approvals:
        files.content.require_coherent()
        if package_id is not None:
            await _checked(runtime.package_path(package_id), recheck)
        await _checked(authorize("read_file"), recheck)
        await _checked(authorize("write_file"), recheck)
        approvals.enter_context(runtime.approved_operation_scope("write_file", {"path": path}))
        session = await _checked(workspace.start(), recheck)
        maximum = (
            min(step.max_bytes, budget.limits.max_file_bytes) if budget.limits else step.max_bytes
        )
        kind, existing, parents = await _destination(
            runtime, session, path, maximum, step.timeout_seconds, recheck
        )
        if kind is None and not budget.known:
            raise SetupFetchError("saved input budget is unknown; start a new generation")
        record = {
            "id": uuid.uuid4().hex,
            "identity": asdict(owner.identity),
            "epoch": owner.epoch,
            "policy_digest": plan.policy_digest,
            "authority_digest": plan.authority_digest,
            "step_fingerprint": hashlib.sha256(
                json.dumps(
                    {
                        "step": asdict(step),
                        "package_id": package_id,
                        "policy_digest": plan.policy_digest,
                        "authority_digest": plan.authority_digest,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest(),
            "maintenance_operation_id": owner.maintenance.operation_id
            if owner._maintenance_active
            else None,
            "rule_id": rule.id,
            "path": path,
            "sha256": step.sha256,
            "max_bytes": step.max_bytes,
            "size": 0,
            "charged": False,
            "status": "downloading",
            "checkpoint": files.checkpoint + 1,
            "revision": files.content.revision,
        }
        records.append(record)
        if kind is not None:
            record["status"] = (
                "reused"
                if existing["sha256"] == step.sha256 and existing["size"] <= maximum
                else "conflict"
            )
            record["size"] = existing["size"] if existing["size"] <= maximum else 0
            await _checked(save(), recheck)
            if record["status"] == "conflict":
                raise SetupFetchError("fetch destination conflicts with existing workspace content")
            return 0
        candidate = runtime.data_root / "setup-fetch" / record["id"]
        network_started = False
        try:
            await _checked(save(), recheck)
            async with budget.reserve(deadline):
                maximum = min(maximum, budget.maximum_file_bytes(maximum))
                if maximum < 0:
                    raise SetupFetchError("SETUP fetch exceeds remaining input budget")
                budget.count_entries(1 + len(parents))
                query = "?" + urlencode(step.query) if step.query else ""
                request = RequestIntent(
                    "GET",
                    f"{rule.scheme}://{rule.host}:{rule.port}/{source_path}{query}",
                    rule_id=rule.id,
                    admission=admission,
                )
                data = bytearray()
                exceeded = False
                network_started = True
                async with runtime.control_runtime.egress.stream(owner, request) as response:
                    if not 200 <= response.status < 300:
                        raise SetupFetchError("SETUP fetch returned an unsuccessful HTTP status")
                    async for chunk in response.body:
                        recheck()
                        if len(data) + len(chunk) > maximum:
                            exceeded = True
                            break
                        data.extend(chunk)
                recheck()
                if exceeded:
                    raise SetupFetchError("SETUP fetch exceeds its input byte or staging limit")
                if hashlib.sha256(data).hexdigest() != step.sha256:
                    raise SetupFetchError("SETUP fetch content digest did not match")
                payload = bytes(data)
                await _checked(run_sync_owned(_stage_candidate, candidate, payload), recheck)
                record["size"] = len(payload)
                await _checked(run_sync_owned(_candidate_bytes, candidate, record), recheck)
                budget.count_file(len(payload))
            record.update(charged=True, status="ready")
            await _checked(save(budget_changed=True), recheck)
            # No reservation surrounds the publication: a lost write outcome
            # retains its already committed input usage and private candidate.
            await _checked(authorize("write_file"), recheck)
            if package_id is not None:
                await _checked(
                    runtime.capability_packages.enable_setup_writes(package_id, recheck), recheck
                )
            kind, _data, _parents = await _destination(
                runtime, session, path, maximum, step.timeout_seconds, recheck
            )
            if kind is not None:
                record["status"] = "conflict"
                await _checked(save(), recheck)
                raise SetupFetchError("fetch destination changed before publication")
            await _checked(
                run_sync_owned(files.checkpoints.record_content, path, record["checkpoint"], None),
                recheck,
            )
            record["status"] = "intent"
            await _checked(save(), recheck)
            files.read_state.forget_workspace_read(files.namespace, path)
            await _publish(runtime, session, record, payload, step.timeout_seconds, recheck)
            files.checkpoint = record["checkpoint"]
            files.content.revision += 1
            record.update(status="applied", revision=files.content.revision)
            await _checked(save(), recheck)
            await _checked(
                owner.audit.emit(
                    AuditEvent(
                        "file_fetch",
                        owner.identity.owner_id,
                        owner.identity.generation,
                        str(owner.phase),
                        owner.epoch,
                        "success",
                        operation_id=record["id"],
                        path_digest=hashlib.sha256(path.encode()).hexdigest(),
                        request_bytes=record["size"],
                        file_count=1,
                        scope="backend-file-channel",
                    )
                ),
                recheck,
            )
            return 0
        except BaseException:
            if record["status"] != "conflict":
                record["status"] = "unknown" if network_started or record["charged"] else "failed"
            if not record["charged"]:
                try:
                    await run_sync_owned(candidate.unlink, missing_ok=True)
                except BaseException:
                    budget.known = False
                    record["status"] = "unknown"
            if record["status"] == "unknown":
                owner.revoke_access("setup_fetch_unconfirmed")
            try:
                await save()
            except BaseException:
                pass
            raise
