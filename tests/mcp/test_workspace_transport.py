"""Real MCP negotiation/process I/O through a synthetic Docker attach boundary.

The fixture exercises multiplexing and client lifecycle, not Docker isolation.
Live Docker execution is covered by the sandbox backend acceptance run.
"""

from __future__ import annotations

import asyncio
import json
import socket
import struct
import subprocess
import sys
import threading
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.harness.agents.runtime_context import agent_session_scope
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.docker_control import (
    _STDIO_LAUNCH,
    _STDIO_RECLAIM,
    DockerStdioProcess,
)
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType, MCPWorkspaceLaunch
from koder_agent.mcp.server_factory import MCPServerFactory
from koder_agent.mcp.workspace_transport import resolve_workspace_launch

PEER = """
import json, os, sys, time
from pathlib import Path
sys.stderr.write("MCP_STDERR_ONLY\\n")
sys.stderr.flush()
def reply(request, result):
    print(json.dumps({"jsonrpc":"2.0", "id":request["id"], "result":result}, ensure_ascii=False), flush=True)
for line in sys.stdin:
    request=json.loads(line)
    method=request.get("method")
    if method=="initialize":
        reply(request,{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"workspace-fixture","version":"1"}})
    elif method=="tools/list":
        reply(request,{"tools":[{"name":"files","description":"Workspace fixture","inputSchema":{"type":"object","properties":{}}}]})
    elif method=="tools/call":
        args=request["params"].get("arguments",{})
        if args.get("delay"): time.sleep(args["delay"])
        if args.get("env"): value=os.environ.get(args["env"], "missing")
        else:
            path=Path(args.get("path","work.txt"))
            if "write" in args: path.write_text(args["write"])
            value=path.read_text()
        reply(request,{"content":[{"type":"text","text":value}]})
    elif "id" in request:
        print(json.dumps({"jsonrpc":"2.0","id":request["id"],"error":{"code":-32601,"message":"Method not found"}}),flush=True)
"""


class DockerSocketFixture:
    def __init__(self, environment):
        self.environment = environment
        self.process = None
        self.options = None
        self.threads = []
        self.peer = None
        self.socket_timeout = None
        self.reclaimed = False

    def exec_create(self, *, cmd, **options):
        if cmd[:3] == ["/bin/sh", "-c", _STDIO_RECLAIM]:
            # Revocation's group kill runs as a separate, same-user exec.
            assert options["user"] == self.options["user"] and not options["privileged"]
            self.reclaimed = True
            return {"Id": "reclaim-exec"}
        # Strip the PID-recording launch wrapper; the host child stands in for its exec.
        assert cmd[:3] == ["/bin/sh", "-c", _STDIO_LAUNCH] and cmd[3].startswith("/tmp/.koder-")
        self.options = {"cmd": cmd[4:], **options}
        return {"Id": "owned-exec"}

    def exec_start(self, exec_id, *, socket=False, tty=False):
        if exec_id == "reclaim-exec":
            self.kill()
            return b""
        assert exec_id == "owned-exec" and socket and not tty
        import socket as sockets

        client, self.peer = sockets.socketpair()
        client.settimeout(self.socket_timeout)
        options = self.options
        assert not options["privileged"] and not options["tty"] and options["stdin"]
        self.process = subprocess.Popen(
            [sys.executable, *options["cmd"][1:]],
            cwd=options["workdir"],
            env={**self.environment, **options["environment"]},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        process = self.process
        write_lock = threading.Lock()

        def feed():
            try:
                while chunk := self.peer.recv(4096):
                    process.stdin.write(chunk)
                    process.stdin.flush()
            except (OSError, ValueError):
                pass
            finally:
                process.stdin.close()

        def drain(stream, channel):
            try:
                while chunk := stream.read1(37):
                    with write_lock:
                        self.peer.sendall(
                            bytes([channel, 0, 0, 0]) + struct.pack("!I", len(chunk)) + chunk
                        )
            except OSError:
                pass
            finally:
                stream.close()

        def finish():
            process.wait()
            for task in self.threads[1:3]:
                task.join()
            try:
                self.peer.shutdown(sockets.SHUT_WR)
            except OSError:
                pass

        self.threads = [
            threading.Thread(target=feed),
            threading.Thread(target=drain, args=(process.stdout, 1)),
            threading.Thread(target=drain, args=(process.stderr, 2)),
            threading.Thread(target=finish),
        ]
        for task in self.threads:
            task.start()
        # Match docker-py's actual Unix HTTP hijack: readable SocketIO whose
        # public fd is still duplex, rather than a read/write test surrogate.
        stream = client.makefile("rb", buffering=0)
        client.close()
        return stream

    def exec_inspect(self, exec_id):
        assert exec_id == "owned-exec"
        return {
            "Running": self.process is not None and self.process.poll() is None,
            "ExitCode": self.process.poll() if self.process else None,
        }

    def kill(self):
        if self.process and self.process.poll() is None:
            self.process.kill()
            self.process.wait()

    def close(self):
        self.kill()
        if self.peer is not None:
            try:
                self.peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.peer.close()
        for task in self.threads:
            task.join(timeout=2)
            assert not task.is_alive()


@pytest_asyncio.fixture
async def sandbox(tmp_path, python_child_environment):
    root = tmp_path / "workspace"
    package = root / "packages/tools"
    repo = root / "repo"
    package.mkdir(parents=True)
    repo.mkdir()
    (package / "server.py").write_text(PEER)
    (repo / "work.txt").write_text("沙箱新版本")
    host = tmp_path / "host"
    host.mkdir()
    (host / "work.txt").write_text("host old version")
    api = DockerSocketFixture(python_child_environment)
    audit = EventLog(tmp_path / "audit.sqlite")

    async def persist(_):
        pass

    async def terminate():
        await asyncio.to_thread(api.kill)
        return StopResult("confirmed-deleted", "synthetic container")

    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", "node", "generation"),
        ExecutionPlan("docker", "policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=persist,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()

    async def done():
        pass

    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)

    async def package_path(name):
        assert name == "tools"
        return str(package)

    async def phase_environment():
        return {"MCP_PHASE": "marker-only"}

    async def workload_environment(overrides=None):
        return await ManagedSandbox.workload_environment(value, overrides)

    async def start():
        return SimpleNamespace(state=SimpleNamespace(manifest=SimpleNamespace(root=str(root))))

    async def prepare_stdio(workspace, *, cwd, user, env):
        assert workspace is value.workspace
        return DockerStdioProcess(
            api,
            {
                "container": "owned-container",
                "workdir": cwd,
                "user": user.name,
                "environment": env,
                "privileged": False,
                "tty": False,
                "stdin": True,
                "stdout": True,
                "stderr": True,
            },
        )

    value = SimpleNamespace(
        control=owner,
        backend_control=SimpleNamespace(
            prepare_stdio=prepare_stdio,
            workload_environment={"IMAGE_INPUT": "image", "HOME": "/image/home"},
        ),
        workspace=SimpleNamespace(start=start),
        package_path=package_path,
        phase_environment=phase_environment,
        workload_environment=workload_environment,
        _closing_compute=ContextVar("closing", default=False),
        run_as=SimpleNamespace(name="runner"),
        history=SimpleNamespace(session_id="mcp-environment-fixture"),
        api=api,
        root=root,
        repo=repo,
        host=host,
    )
    try:
        yield value
    finally:
        await owner.emergency_stop()
        await asyncio.to_thread(api.close)
        await audit.aclose()
        if owner._timer is not None:
            await owner._timer


def config(**launch):
    return MCPServerConfig(
        name="files",
        transport_type=MCPServerType.STDIO,
        execution={
            "location": "workspace",
            "package": "tools",
            "required": True,
            "launch": {
                "command": "python3",
                "args": ["${PACKAGE}/server.py"],
                "cwd": "${WORKSPACE}/repo",
                "env": {"DECLARED": "yes"},
                **launch,
            },
        },
    )


@pytest.mark.asyncio
async def test_real_mcp_wire_uses_declared_workspace_files_env_and_separate_stderr(sandbox):
    from koder_agent.harness.session_env import set_session_env_var

    set_session_env_var(sandbox.history.session_id, "HOME", "/session/home")
    set_session_env_var(sandbox.history.session_id, "SESSION_INPUT", "session")
    server = await MCPServerFactory.create_server(
        config(env={"DECLARED": "yes", "PATH": "/package/bin"}), sandbox=sandbox
    )
    try:
        await server.connect()
        assert not server._workspace_transport.process.stream.writable()
        assert [tool.name for tool in await server.list_tools()] == ["files"]
        result = await server.call_tool("files", {})
        assert result.content[0].text == "沙箱新版本"
        await server.call_tool("files", {"write": "after-MCP"})
        assert (sandbox.repo / "work.txt").read_text() == "after-MCP"
        assert (sandbox.host / "work.txt").read_text() == "host old version"
        assert (await server.call_tool("files", {"env": "MCP_PHASE"})).content[
            0
        ].text == "marker-only"
        assert (await server.call_tool("files", {"env": "DECLARED"})).content[0].text == "yes"
        for name, expected in (
            ("IMAGE_INPUT", "image"),
            ("SESSION_INPUT", "session"),
            ("HOME", "/session/home"),
            ("PATH", "/package/bin"),
        ):
            assert (await server.call_tool("files", {"env": name})).content[0].text == expected
        assert b"MCP_STDERR_ONLY" in server._workspace_transport.stderr
        assert sandbox.api.options["user"] == "runner"
        assert sandbox.api.options["workdir"] == str(sandbox.repo)
    finally:
        await server.cleanup()
    assert sandbox.api.process.poll() == 0
    assert server._workspace_transport.exit_code == 0


@pytest.mark.asyncio
async def test_idle_attach_outlives_control_http_timeout_and_still_revokes(sandbox):
    # docker-py returns the upgraded HTTP socket with its request timeout intact.
    sandbox.api.socket_timeout = 0.25
    server = await MCPServerFactory.create_server(config(), sandbox=sandbox)
    try:
        await server.connect()
        assert [tool.name for tool in await server.list_tools()] == ["files"]
        await asyncio.sleep(0.5)
        sandbox.control.require_model()
        assert (await server.call_tool("files", {})).content[0].text == "沙箱新版本"
        sandbox.control.revoke_access("explicit-stop")
        with pytest.raises(ControlDeniedError):
            await server.call_tool("files", {})
    finally:
        await server.cleanup()
    assert server._workspace_transport._close_task.done()


@pytest.mark.asyncio
async def test_other_session_and_old_epoch_cannot_use_workspace_mcp(sandbox):
    server = await MCPServerFactory.create_server(config(), sandbox=sandbox)
    await server.connect()
    try:
        with agent_session_scope(object()):
            with pytest.raises(ControlDeniedError, match="another"):
                await server.call_tool("files", {})
            with pytest.raises(ControlDeniedError, match="another"):
                await server.session.list_tools()
        with agent_session_scope(sandbox.history):
            assert (await server.call_tool("files", {})).content[0].text == "沙箱新版本"
        sandbox.control.revoke_access("policy_changed")
        with pytest.raises(ControlDeniedError):
            await server.call_tool("files", {})
    finally:
        await server.cleanup()


@pytest.mark.asyncio
async def test_captured_session_handle_is_retired_with_its_connection(sandbox):
    server = await MCPServerFactory.create_server(config(), sandbox=sandbox)
    await server.connect()
    session = server.session
    await server.cleanup()
    with pytest.raises(ControlDeniedError, match="retired"):
        await session.list_tools()


async def protocol_server(sandbox):
    from scripts.docker_mcp_checks import PEER

    (sandbox.root / "packages/tools/server.py").write_text(PEER)
    server = await MCPServerFactory.create_server(config(), sandbox=sandbox)
    notifications = []
    notified = asyncio.Event()

    async def receive(message):
        if getattr(message, "method", None) == "notifications/message":
            notifications.append(message.params.data)
            notified.set()

    server.message_handler = receive
    await server.connect()
    return server, notifications, notified


@pytest.mark.asyncio
async def test_server_notification_is_delivered_by_actual_client_session(sandbox):
    server, notifications, notified = await protocol_server(sandbox)
    try:
        result = await server.call_tool("operate", {"operation": "notify", "value": "wire-notice"})
        await asyncio.wait_for(notified.wait(), timeout=2)
        assert result.content[0].text == "notification sent"
        assert notifications == [{"event": "notification", "value": "wire-notice"}]
    finally:
        await server.cleanup()


@pytest.mark.asyncio
async def test_inflight_cancel_retires_process_without_replaying_effect(sandbox):
    server, notifications, notified = await protocol_server(sandbox)
    captured = server.session
    pending = asyncio.create_task(server.call_tool("operate", {"operation": "cancel"}))
    try:
        await asyncio.wait_for(notified.wait(), timeout=2)
        assert notifications[-1]["event"] == "started"
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, timeout=3)
        assert server._workspace_transport.exit_code == 0
        assert not sandbox.control.model_allowed
        with pytest.raises(ControlDeniedError):
            await captured.call_tool("operate", {"operation": "cancel"})
        trace = [
            json.loads(line)
            for line in (sandbox.repo / "mcp-protocol.jsonl").read_text().splitlines()
        ]
        assert sum(item["event"] == "started" for item in trace) == 1
        assert not any(item["event"] == "late-effect" for item in trace)
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await server.cleanup()


@pytest.mark.asyncio
async def test_unexpected_eof_preserves_exit_code_and_refuses_old_session(sandbox):
    server, _, _ = await protocol_server(sandbox)
    captured = server.session
    try:
        with pytest.raises(Exception) as error:
            await asyncio.wait_for(server.call_tool("operate", {"operation": "eof"}), timeout=3)
        assert getattr(error.value, "unsafe_to_replay", False)
        await server.cleanup()
        assert server._workspace_transport.exit_code == 23
        assert not sandbox.control.model_allowed
        with pytest.raises(ControlDeniedError):
            await captured.list_tools()
        with pytest.raises(ControlDeniedError):
            await server.connect()
        trace = [
            json.loads(line)
            for line in (sandbox.repo / "mcp-protocol.jsonl").read_text().splitlines()
        ]
        assert len(trace) == 1 and trace[0]["event"] == "eof-effect"
    finally:
        await server.cleanup()


@pytest.mark.asyncio
async def test_workspace_never_falls_back_to_host_when_backend_or_binding_missing(sandbox):
    with pytest.raises(ValueError, match="host fallback"):
        await MCPServerFactory.create_server(config())
    sandbox.backend_control = object()
    server = await MCPServerFactory.create_server(config(), sandbox=sandbox)
    try:
        with pytest.raises(ValueError, match="unsupported"):
            await server.connect()
    finally:
        await server.cleanup()
    assert sandbox.api.process is None


@pytest.mark.asyncio
async def test_required_launch_error_keeps_safe_first_exit_after_admission_closes(monkeypatch):
    from koder_agent.mcp.reconnection import ReconnectionConfig

    transport = SimpleNamespace(exit_code=None, stderr=b"SECRET_STDERR")
    calls = 0

    async def connect():
        raise RuntimeError("SECRET_EXCEPTION https://secret.invalid?token=SECRET_URL")

    async def cleanup():
        transport.exit_code = 127

    candidate = SimpleNamespace(
        name="files",
        connect=connect,
        cleanup=cleanup,
        _workspace_transport=transport,
    )

    async def create(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise PermissionError("SECRET_CURRENT_APPROVAL")
        return candidate

    monkeypatch.setattr(MCPServerFactory, "create_server", staticmethod(create))
    declaration = config(
        command="${PACKAGE}/SECRET_DIRECTORY/missing-tool",
        args=["SECRET_ARGUMENT"],
        env={"TOKEN": "SECRET_ENV"},
    )
    with pytest.raises(ConnectionError) as error:
        await MCPServerFactory.create_and_connect_with_retry(
            declaration,
            reconnection_config=ReconnectionConfig(
                initial_delay=0,
                max_delay=0,
                max_attempts=3,
            ),
        )
    text = str(error.value)
    assert text.startswith("Failed to connect to MCP server 'files' after 3 attempts")
    assert "workspace executable 'missing-tool' exited with code 127" in text
    assert "SECRET" not in text
    assert calls == 2


@pytest.mark.asyncio
async def test_managed_phase_env_conflict_is_rejected_before_exec(sandbox):
    server = await MCPServerFactory.create_server(
        config(env={"MCP_PHASE": "override"}), sandbox=sandbox
    )
    try:
        with pytest.raises(ValueError, match="conflicts"):
            await server.connect()
    finally:
        await server.cleanup()
    assert sandbox.api.process is None


@pytest.mark.parametrize(
    "value",
    [
        "${PACKAGE}/../../escape",
        "${HOST}/private",
        "--root=${WORKSPACE}/../outside",
    ],
)
def test_path_variables_cannot_escape_or_use_host_paths(value):
    launch = MCPWorkspaceLaunch(command="python3", args=[value])
    with pytest.raises(ValueError):
        resolve_workspace_launch(launch, "/workspace/packages/tools", "/workspace")


def test_launch_expands_only_bound_paths_and_package_relative_cwd():
    launch = MCPWorkspaceLaunch(
        command="bin/server",
        args=["${PACKAGE}/data", "--root", "${WORKSPACE}/repo", "plain"],
        cwd="subdir",
    )
    argv, cwd = resolve_workspace_launch(launch, "/workspace/packages/tools", "/workspace")
    assert argv == [
        "/workspace/packages/tools/bin/server",
        "/workspace/packages/tools/data",
        "--root",
        "/workspace/repo",
        "plain",
    ]
    assert cwd == "/workspace/packages/tools/subdir"


def test_option_path_prefixes_are_expanded_but_literal_arguments_are_preserved():
    launch = MCPWorkspaceLaunch(
        command="python3",
        args=[
            "--config=${PACKAGE}/config.json",
            r"regex=\d+",
            "/image-owned/literal",
            "--root=${WORKSPACE}/repo",
        ],
    )
    argv, _ = resolve_workspace_launch(launch, "/workspace/tools", "/workspace")
    assert argv == [
        "python3",
        "--config=/workspace/tools/config.json",
        r"regex=\d+",
        "/image-owned/literal",
        "--root=/workspace/repo",
    ]
    for value in ("${UNKNOWN}/data", "${PACKAGE}/../outside"):
        with pytest.raises(ValueError):
            resolve_workspace_launch(
                MCPWorkspaceLaunch(command=value), "/workspace/tools", "/workspace"
            )
