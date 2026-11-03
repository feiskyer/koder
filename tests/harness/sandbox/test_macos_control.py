"""Real Unix SDK file/PTY paths with a synthetic native domain; no ES/profile calls."""

import asyncio
import fcntl
import fnmatch
import io
import json
import os
import re
import signal
import sys
import termios
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents.sandbox import Manifest
from agents.sandbox.entries import File
from agents.sandbox.errors import ExecTimeoutError
from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient
from agents.sandbox.snapshot import LocalSnapshot

from koder_agent.harness.sandbox.authority import AuthorityBound, BaseAuthorityPolicy
from koder_agent.harness.sandbox.backend_control import BackendControlError
from koder_agent.harness.sandbox.control import (
    SandboxControlRuntime,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.macos_control import (
    _glob_suffix,
    macos_profile,
    prepare_unix_local_plan,
    runtime_read_roots,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy


class FakeProcess:
    def __init__(self, domain, process, command_id):
        self.domain, self.process, self.command_id = domain, process, command_id
        self.pid = process.pid
        self.stdin, self.stdout, self.stderr = process.stdin, process.stdout, process.stderr

    @property
    def returncode(self):
        return self.process.returncode

    async def wait(self):
        return await self.process.wait()

    async def communicate(self):
        return await self.process.communicate()

    async def terminate(self, timeout=5):
        await self.domain.stop(command_id=self.command_id, timeout=timeout)


class FakeDomain:
    domains = {}
    controller_id = "synthetic-controller"
    _controller_id = controller_id
    real_profile = False

    def __init__(self, owner):
        self.owner, self.accepting = owner, False
        self.processes, self.calls = {}, []
        self.valid = True

    @classmethod
    async def create(cls, owner):
        assert owner not in cls.domains
        value = cls(owner)
        cls.domains[owner] = value
        return value

    @classmethod
    def lookup(cls, owner):
        return cls.domains.get(owner)

    async def set_admission(self, value):
        self.accepting = value

    async def spawn(self, argv, *, cwd, env, stdio=None):
        assert self.accepting
        assert argv[:2] == ["/usr/bin/sandbox-exec", "-p"]
        self.calls.append((argv, cwd, env, stdio))
        # Exercise payload execution only. Profile behavior is asserted from the
        # generated policy; this synthetic domain deliberately does not apply it.
        options = {"start_new_session": True}
        if stdio is not None:

            def prepare_terminal():
                os.setsid()
                fcntl.ioctl(stdio[0], termios.TIOCSCTTY, 0)

            options = {"preexec_fn": prepare_terminal}
        process = await asyncio.create_subprocess_exec(
            *(argv if self.real_profile else argv[3:]),
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE if stdio is None else stdio[0],
            stdout=asyncio.subprocess.PIPE if stdio is None else stdio[1],
            stderr=asyncio.subprocess.PIPE if stdio is None else stdio[2],
            **options,
        )
        handle = FakeProcess(self, process, len(self.processes) + 1)
        self.processes[handle.command_id] = handle
        return handle

    async def status(self, command_id=0):
        selected = self.processes.values() if command_id == 0 else (self.processes[command_id],)
        active = sum(process.returncode is None for process in selected)
        return {
            "active_processes": active,
            "pending_spawns": 0,
            "last_sequence": len(self.calls),
            "accepting": self.accepting,
            "stopping": False,
            "valid": self.valid,
            "quiescent": not active,
            "exit_observed": not active,
            "wait_status": 0,
        }

    async def stop(self, *, command_id=0, timeout=5):
        self.accepting = False
        selected = self.processes.values() if command_id == 0 else (self.processes[command_id],)
        for process in selected:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            await process.wait()

    async def aclose(self):
        await self.stop()
        if not self.valid:
            raise BackendControlError("synthetic unconfirmed native close")
        self.domains.pop(self.owner)


@pytest.fixture
def native(monkeypatch, tmp_path):
    roots = tmp_path / "workspaces"
    roots.mkdir()
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.macos_control.tempfile.gettempdir", lambda: str(roots)
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.macos_control._native_api",
        lambda: SimpleNamespace(MacOSProcessDomain=FakeDomain, check_native_runtime=lambda: None),
    )
    return FakeDomain


def configured(**values):
    policy = SandboxPolicy.from_config(
        {"enabled": True, "version": 1, "backend": "unix-local", **values}
    )
    return prepare_unix_local_plan(policy, policy.enhancement)


async def noop(*args):
    pass


@asynccontextmanager
async def workspace(tmp_path, *, adapter=None, manifest=None, snapshot=None, setup_phase=False):
    plan, adapter = configured() if adapter is None else (adapter.plan, adapter)
    runtime = SandboxControlRuntime(audit_path=tmp_path / (adapter.owner + ".sqlite"))
    owner = WorkspaceControl(
        WorkspaceIdentity(runtime.runtime_id, "session", "node", adapter.owner),
        plan,
        audit=runtime.audit_for(plan.config.audit),
        persist=adapter.control_updated,
        terminate=lambda: adapter.terminate(None, None),
    )
    adapter.bind_control(owner)
    runtime.register(owner)
    client, options = adapter.configure(UnixLocalSandboxClient(), None, manifest or Manifest())
    await owner.begin_start()
    session = await client.create(
        manifest=manifest or Manifest(), options=options, snapshot=snapshot
    )
    await session.start()

    async def start():
        return session

    wrapper = SimpleNamespace(start=start)
    try:
        await adapter.verify(wrapper)
        await owner.enter_setup()
        if not setup_phase:
            await owner.seal_setup(
                cleanup_processes=lambda: adapter.seal(wrapper), apply_run_policy=noop
            )
        yield SimpleNamespace(
            adapter=adapter,
            owner=owner,
            session=session,
            client=client,
            wrapper=wrapper,
            runtime=runtime,
        )
    finally:
        await runtime.aclose()
        await adapter.aclose()


def test_profile_has_no_path_environment_expansion_and_exact_proxy_only(native, monkeypatch):
    monkeypatch.setenv("PATH", "/Users/other/private-bin:/tmp/arbitrary")
    roots = runtime_read_roots()
    profile = macos_profile("/private/tmp/owned", read_roots=roots)
    assert "(deny default)" in profile and "(allow default)" not in profile
    assert (
        "network-outbound" not in profile
        and "mach-lookup" not in profile
        and "lsopen" not in profile
    )
    assert "/Users/other/private-bin" not in profile and "/tmp/arbitrary" not in profile
    assert "(target same-sandbox)" in profile and "target others" not in profile
    assert "ttys" not in profile
    terminal = macos_profile("/private/tmp/owned", read_roots=roots, terminal="/dev/ttys123")
    assert '(literal "/dev/ttys123")' in terminal and "regex" not in terminal
    readonly = macos_profile("/private/tmp/owned", read_only_roots=("/private/tmp/owned/frozen",))
    assert '(deny file-write* (subpath "/private/tmp/owned/frozen"))' in readonly
    nested = macos_profile(
        "/private/tmp/owned", read_only_roots=("/private/tmp/owned/nested/frozen",)
    )
    assert '(deny file-write-unlink (literal "/private/tmp/owned/nested"))' in nested
    allowed = macos_profile("/private/tmp/owned", read_roots=roots, proxy=("127.0.0.1", 12345))
    assert '(remote tcp "localhost:12345")' in allowed and '"*:*"' not in allowed
    with pytest.raises(BackendControlError, match="quota"):
        configured(limits={"resources": {"memoryMiB": 64}})
    with pytest.raises(BackendControlError, match="expiry"):
        configured(limits={"requireNativeExpiry": True})
    with pytest.raises(BackendControlError, match="loopback"):
        configured(
            network={
                "transport": "proxy",
                "proxyRoute": {"bindAddress": "0.0.0.0", "advertisedAddress": "127.0.0.1"},
            }
        )


@pytest.mark.asyncio
async def test_stop_during_native_allocation_waits_for_the_owned_result(
    native, tmp_path, monkeypatch
):
    _, adapter = configured()
    client, options = adapter.configure(UnixLocalSandboxClient(), None, Manifest())
    await adapter.allocation_context()
    assert native.lookup(adapter.owner) is None
    entered, release = asyncio.Event(), asyncio.Event()
    create = native.create

    async def delayed(cls, owner):
        entered.set()
        await release.wait()
        return await create(owner)

    monkeypatch.setattr(native, "create", classmethod(delayed))
    starting = asyncio.create_task(client.create(manifest=Manifest(), options=options))
    await entered.wait()
    stopping = asyncio.create_task(adapter.terminate(None, None))
    await asyncio.sleep(0)
    assert adapter.allocation_started and not stopping.done()
    release.set()
    with pytest.raises(BackendControlError, match="revoked"):
        await starting
    assert (await stopping).status == "confirmed-deleted"
    assert native.lookup(adapter.owner) is None and not adapter.directory.exists()
    await adapter.aclose()


@pytest.mark.asyncio
async def test_proxy_probe_failure_precedes_workspace_materialization(
    native, tmp_path, monkeypatch
):
    _, adapter = configured(network={"transport": "proxy"})
    assert adapter.requires_loopback_pair
    adapter.configure_proxy("127.0.0.1", 12345, tmp_path / "public-ca.pem")
    probe = AsyncMock(side_effect=BackendControlError("synthetic TLS407 failure"))
    monkeypatch.setattr(adapter, "_probe_proxy", probe)
    manifest = Manifest(entries={"payload": File(content=b"not materialized")})
    client, options = adapter.configure(UnixLocalSandboxClient(), None, manifest)
    try:
        with pytest.raises(BackendControlError, match="TLS407"):
            await client.create(manifest=manifest, options=options)
        probe.assert_awaited_once()
        assert adapter.session is None and not (adapter.root / "payload").exists()
        assert not adapter._profile_ready
    finally:
        assert (await adapter.terminate(None, None)).status == "confirmed-deleted"
        await adapter.aclose()


def test_profile_maps_own_and_inherited_file_policy_from_current_source_bindings(native, tmp_path):
    _, adapter = configured()
    origin, parent, external = tmp_path / "project", tmp_path / "parent", tmp_path / "external"
    own = BaseAuthorityPolicy(
        str(origin),
        str(origin),
        "workspace-write",
        (),
        deny_read=("private/*",),
        deny_write=("locked", ".env.*"),
        protected_paths=(".git",),
    )
    inherited = BaseAuthorityPolicy(
        str(parent), str(parent), "workspace-write", (), deny_write=("frozen",)
    )
    adapter.plan = replace(
        adapter.plan,
        base_policy=own,
        authority_bounds=(AuthorityBound("parent", adapter.plan.config, inherited),),
    )
    prepared = SimpleNamespace(
        origin=origin, source_roots={"repo": origin, "vendor": external}, imported={}
    )
    adapter.bind_file_policy(prepared, origin=origin, settings_origin=origin)
    profile = adapter.profile(Manifest())
    for relative in ("repo/locked", "repo/frozen", "repo/.git"):
        assert "(subpath " + json.dumps(str(adapter.root / relative)) + ")" in profile
    assert str(adapter.root / "vendor/locked") not in profile
    prepared.source_roots["repo"] = external
    assert "(subpath " + json.dumps(str(adapter.root / "repo/locked")) + ")" not in adapter.profile(
        Manifest()
    )
    adapter.plan = replace(adapter.plan, base_policy=replace(own, mode="read-only"))
    profile = adapter.profile(Manifest())
    assert "(deny file-write* (subpath " + json.dumps(str(adapter.root)) + "))" in profile
    assert (
        "(allow file-read* file-write* (subpath "
        + json.dumps(str(adapter.directory / "scratch"))
        + "))"
        in profile
    )


def test_mapped_globs_keep_fnmatch_semantics_without_python_atomic_regex():
    for pattern, prefix in (
        ("/host/*/secret?.txt", "/host/project"),
        ("/host/project/private/*", "/host/project"),
        ("*/.env.[ab]*", "/host/project"),
        ("/other/*", "/host/project"),
    ):
        suffix = _glob_suffix(pattern, prefix)
        if suffix is not None:
            assert "(?>" not in suffix and "(?s:" not in suffix
        for tail in (
            "",
            "/secret1.txt",
            "/nested/secret2.txt",
            "/private/one",
            "/.env.apple",
            "/.env.other",
        ):
            assert bool(suffix is not None and re.fullmatch(suffix, tail)) == fnmatch.fnmatchcase(
                prefix + tail, pattern
            )


@pytest.mark.asyncio
async def test_owned_root_finite_exec_environment_and_safe_file_api(native, tmp_path, monkeypatch):
    host = tmp_path / "host-existing"
    host.mkdir()
    (host / "keep").write_text("host baseline")
    monkeypatch.setenv("MACOS_HOST_SECRET", "must-not-inherit")
    manifest = Manifest(root=str(host), entries={"seed": File(content=b"seed")})
    async with workspace(tmp_path, manifest=manifest) as value:
        assert value.adapter.root != host
        assert value.session.state.workspace_root_owned
        result = await value.session.exec(
            sys.executable,
            "-c",
            "import os;print(os.getenv('MACOS_HOST_SECRET'));print(os.getcwd())",
            shell=False,
        )
        assert result.stdout == f"None\n{value.adapter.root}\n".encode()
        with await value.session.read(Path("seed")) as stream:
            assert stream.read() == b"seed"
        with pytest.raises(BackendControlError, match="host identity"):
            await value.session.write(Path("seed"), io.BytesIO(b"bad"), user="root")
        assert (
            await value.adapter.read_bounded(
                value.wrapper, Path("seed"), user=None, max_bytes=2, timeout=2
            )
            == b"se"
        )
        (value.adapter.root / "escape").symlink_to(host, target_is_directory=True)
        with pytest.raises(Exception):
            await value.session.write(Path("escape/changed"), io.BytesIO(b"bad"))
        assert not (host / "changed").exists()
        process, _, _ = await value.session._inner.spawn_workload(
            [sys.executable, "-c", "pass"],
            env={"DYLD_INSERT_LIBRARIES": "", "MACOS_WORKLOAD_MARKER": "workload-value"},
        )
        call = value.adapter.domain.calls[-1]
        assert "DYLD_INSERT_LIBRARIES" not in call[2] and "workload-value" not in repr(call[0])
        await process.communicate()
        root = value.adapter.root
    assert not root.exists(), value.owner.stop_result
    assert (host / "keep").read_text() == "host baseline"


@pytest.mark.asyncio
async def test_timeout_and_stage_seal_close_only_owned_commands(native, tmp_path):
    async with workspace(tmp_path) as value:
        with pytest.raises(ExecTimeoutError):
            await value.session.exec(
                sys.executable, "-c", "import time;time.sleep(30)", shell=False, timeout=0.05
            )
        assert (await value.adapter.domain.status())["quiescent"]
        assert value.adapter.domain.accepting
        process, _, _ = await value.session._inner.spawn_workload(
            [sys.executable, "-c", "import time;time.sleep(30)"]
        )
        await value.owner.lock_network("test-lock")
        if value.adapter._revoke_task is not None:
            await value.adapter._revoke_task
        assert process.returncode is not None and not value.adapter.domain.accepting
        assert (await value.adapter.domain.status())["quiescent"]


@pytest.mark.asyncio
async def test_cancelled_exec_joins_its_owned_process_before_returning(native, tmp_path):
    async with workspace(tmp_path) as value:
        before = len(value.adapter.domain.calls)
        task = asyncio.create_task(
            value.session.exec(sys.executable, "-c", "import time;time.sleep(30)", shell=False)
        )
        while len(value.adapter.domain.calls) == before:
            await asyncio.sleep(0)
        while len(value.adapter.domain.processes) < len(value.adapter.domain.calls):
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await value.adapter.domain.status())["quiescent"]
        assert value.adapter.domain.accepting


@pytest.mark.asyncio
async def test_non_tty_pty_output_preserves_sdk_process_ids(native, tmp_path):
    async with workspace(tmp_path) as value:
        result = await value.session.pty_exec_start(
            sys.executable, "-c", "print('plain output')", shell=False, tty=False, yield_time_s=0.2
        )
        output = result.output
        if result.process_id is not None:
            result = await value.session.pty_write_stdin(
                session_id=result.process_id, chars="", yield_time_s=0.2
            )
            output += result.output
        assert output == b"plain output\n" and result.exit_code == 0


@pytest.mark.asyncio
async def test_typed_publication_is_atomic_and_never_overwrites_destination(native, tmp_path):
    async with workspace(tmp_path) as value:
        for directory, content in (("source", "new"), ("existing", "old")):
            await value.session.mkdir(directory)
            await value.session.write(Path(directory) / "value", io.BytesIO(content.encode()))
        assert (
            await value.adapter.publish_directory(value.session, Path("source"), Path("existing"))
        ).exit_code == 1
        assert (value.adapter.root / "existing/value").read_text() == "old"
        assert (
            await value.adapter.publish_directory(value.session, Path("source"), Path("published"))
        ).exit_code == 0
        assert not (value.adapter.root / "source").exists()
        assert (value.adapter.root / "published/value").read_text() == "new"
        await value.adapter.seal(value.wrapper)
        assert not value.adapter.domain.accepting
        assert (await value.adapter.workspace_metadata(value.session, Path("published")))[0] == "d"
        assert await value.adapter.workspace_metadata(value.session, Path("absent")) is None
        await value.adapter.chmod_workspace(value.session, Path("published/value"), 0o640)
        assert (value.adapter.root / "published/value").stat().st_mode & 0o777 == 0o640
        with pytest.raises(OSError):
            await value.adapter.remove_empty_directory(value.session, Path("published"))
        await value.session.mkdir("empty")
        await value.adapter.remove_empty_directory(value.session, Path("empty"))
        assert not (value.adapter.root / "empty").exists()


@pytest.mark.asyncio
async def test_typed_command_env_cleanup_waits_for_running_pty_and_clears_context(native, tmp_path):
    from koder_agent.harness.sandbox.command_environment import (
        cleanup_environment_file,
        prepare_command_environment,
    )

    async with workspace(tmp_path) as value:
        command, path = await prepare_command_environment(
            value.session,
            f"{sys.executable} -c 'import os,time;print(os.environ[\"PRIVATE_MARKER\"],flush=True);time.sleep(.1)'",
            {"PRIVATE_MARKER": "private-sentinel"},
            user=None,
            directory="unused",
            backend=value.adapter,
        )
        result = await value.session.pty_exec_start(
            command, shell=True, tty=False, yield_time_s=0.005
        )
        await cleanup_environment_file(value.session, path, user=None, backend=value.adapter)
        assert not value.adapter._command_environment.get()
        output = result.output
        while result.process_id is not None:
            result = await value.session.pty_write_stdin(
                session_id=result.process_id, chars="", yield_time_s=0.2
            )
            output += result.output
        assert output == b"private-sentinel\n" and not path.exists()
        assert all(
            "private-sentinel" not in repr(call[0]) and "PRIVATE_MARKER" not in call[2]
            for call in value.adapter.domain.calls
        )


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "darwin", reason="one actual Seatbelt adapter scenario")
async def test_package_setup_scope_is_exact_and_restores_directory_modes(
    native, tmp_path, monkeypatch
):
    from hashlib import sha256

    monkeypatch.setattr(native, "real_profile", True)
    _, adapter = configured(capabilities={"tools": {"manifestTarget": "source"}})
    origin = tmp_path / "origin"
    policy = SandboxPolicy.from_config({"enabled": True, "version": 1, "backend": "unix-local"})
    base = BaseAuthorityPolicy.capture(
        policy, origin=origin, settings_origin=origin, allowed_tools=()
    )
    adapter.plan = replace(adapter.plan, base_policy=base)
    prepared = SimpleNamespace(
        origin=origin, source_roots={}, imported={}, source_path=lambda path: origin / path
    )
    adapter.bind_file_policy(prepared, origin=origin, settings_origin=origin)
    async with workspace(tmp_path, adapter=adapter, setup_phase=True) as value:
        root = value.adapter.root / ".koder/capabilities" / sha256(b"tools").hexdigest()[:24]
        staged = root.with_name(".loading-tools")
        await value.session.mkdir(staged, parents=True)
        await value.session.write(staged / "source", io.BytesIO(b"frozen source"))
        assert (await value.adapter.publish_directory(value.session, staged, root)).ok()
        os.chmod(root, 0o500)
        exclusion = "(require-not (subpath " + json.dumps(str(root)) + "))"
        assert exclusion not in value.adapter.profile(value.session.state.manifest)
        async with value.adapter.package_setup_scope(value.session, root):
            assert root.stat().st_mode & 0o700 == 0o700
            assert exclusion in value.adapter.profile(value.session.state.manifest)
            await value.session.exec(
                sys.executable,
                "-c",
                "import pathlib,sys;pathlib.Path(sys.argv[1]).write_text('built')",
                root / "built",
                shell=False,
            )
        assert root.stat().st_mode & 0o777 == 0o500
        assert exclusion not in value.adapter.profile(value.session.state.manifest)
        value.adapter.plan = replace(
            value.adapter.plan, base_policy=replace(base, deny_write=(".koder",))
        )
        with pytest.raises(BackendControlError, match="not authorized"):
            async with value.adapter.package_setup_scope(value.session, root):
                pass
        value.adapter.plan = value.owner.plan
        await value.owner.seal_setup(
            cleanup_processes=lambda: value.adapter.seal(value.wrapper), apply_run_policy=noop
        )
        denied = await value.session.exec(
            sys.executable,
            "-c",
            "import os,pathlib,sys;os.chmod(sys.argv[1],0o700);pathlib.Path(sys.argv[1],'built').write_text('changed')",
            root,
            shell=False,
        )
        assert denied.exit_code != 0 and (root / "built").read_text() == "built"
        await value.adapter.seal(value.wrapper)
        calls = len(value.adapter.domain.calls)
        assert (await value.adapter.workspace_metadata(value.session, root / "built"))[0] == "-"
        await value.adapter.chmod_workspace(value.session, root / "built", 0o640)
        assert len(value.adapter.domain.calls) == calls and not value.adapter.domain.accepting


@pytest.mark.asyncio
async def test_non_pty_stdio_separates_bytes_and_closes_native_stdin(native, tmp_path):
    async with workspace(tmp_path) as value:
        process = await value.adapter.prepare_stdio(value.wrapper, cwd=str(value.adapter.root))
        await process.start(
            [
                sys.executable,
                "-c",
                "import sys;data=sys.stdin.buffer.read();sys.stdout.buffer.write(data);sys.stderr.buffer.write(b'error')",
            ]
        )
        await process.write(b"\x00\xffbinary\n")
        process.close_stdin()
        output = {"stdout": b"", "stderr": b""}
        while (chunk := await process.read(3)) is not None:
            channel, data = chunk
            assert len(data) <= 3
            output[channel] += data
        assert await process.wait() == 0
        assert output == {"stdout": b"\x00\xffbinary\n", "stderr": b"error"}
        await process.aclose()


@pytest.mark.asyncio
async def test_pty_uses_native_stdio_and_sdk_output_lifecycle(native, tmp_path):
    async with workspace(tmp_path) as value:
        result = await value.session.pty_exec_start(
            sys.executable,
            "-c",
            "import os,sys;print(os.isatty(0),flush=True);print(input(),flush=True)",
            shell=False,
            tty=True,
            yield_time_s=0.05,
        )
        assert b"True" in result.output and result.process_id is not None
        assert await value.adapter.command_running(value.wrapper, result.process_id)
        done = await value.session.pty_write_stdin(
            session_id=result.process_id, chars="terminal-input\n", yield_time_s=0.2
        )
        assert b"terminal-input" in done.output
        if done.process_id is not None:
            done = await value.session.pty_write_stdin(
                session_id=done.process_id, chars="", yield_time_s=0.2
            )
        assert done.exit_code == 0 and done.process_id is None
        assert value.adapter.domain.calls[-1][3] is not None


@pytest.mark.asyncio
async def test_cleanup_requires_same_controller_and_exact_directory_identity(native, tmp_path):
    async with workspace(tmp_path) as value:
        context = await value.adapter.allocation_context()
        other = {**context, "controller_id": "older-controller"}
        result = await value.adapter.terminate_by_owner(value.adapter.owner, expected_context=other)
        assert result.status == "unconfirmed" and value.adapter.root.exists()
        root = value.adapter.root
        held = root.with_name(root.name + "-held")
        root.rename(held)
        root.mkdir()
        (root / "unowned").write_text("keep")
        result = await value.adapter.terminate(None, None)
        assert result.status == "unconfirmed" and (root / "unowned").read_text() == "keep"
        (root / "unowned").unlink()
        root.rmdir()
        held.rename(root)


@pytest.mark.asyncio
async def test_snapshot_mode_restore_uses_new_owned_root_after_confirmed_close(native, tmp_path):
    snapshot = LocalSnapshot(id="modes", base_path=tmp_path / "snapshots")
    async with workspace(tmp_path, snapshot=snapshot) as value:
        await value.session.write(Path("private"), io.BytesIO(b"snapshot bytes"))
        os.chmod(value.adapter.root / "private", 0o640)
        with await value.session.persist_workspace() as archive:
            await snapshot.persist(archive)
        saved = value.session.state
        old_root = value.adapter.root
        old_owner = value.adapter.owner
    plan, adapter = configured()
    client, options = adapter.configure(UnixLocalSandboxClient(), None, saved.manifest)
    with pytest.raises(BackendControlError, match="confirmed prior"):
        await client.resume(saved)
    adapter.control = SimpleNamespace(
        identity=SimpleNamespace(session_id="session", node_id="node")
    )
    await adapter.prepare_recovery(
        {"control": {"identity": {"generation": old_owner}}},
        data_root=tmp_path,
        allocations=[
            {
                "generation": old_owner,
                "session_id": "session",
                "node_id": "node",
                "stop_result": {"status": "confirmed-deleted"},
            }
        ],
    )
    restored = await client.resume(saved)
    try:
        await restored.start()
        assert adapter.root != old_root and not old_root.exists()
        assert (adapter.root / "private").read_bytes() == b"snapshot bytes"
        assert (adapter.root / "private").stat().st_mode & 0o777 == 0o640
    finally:
        assert (await adapter.terminate(None, restored)).status == "confirmed-deleted"
        await adapter.aclose()
