"""RelayedForcedProxy through each cloud backend's real stdio class.

Each provider SDK is replaced by a stand-in that runs the requested command as
a local child, so the pinned guest relay, the backend's own stdio framing, the
host relay, the TLS forward proxy and the gate carry real HTTPS traffic.
"""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import quote

import pytest


async def _pump(stream, name, queue):
    while chunk := await stream.read(65536):
        await queue.put((name, chunk))
    await queue.put((name, None))


class LocalChild:
    """One local command with separate output queues and real stdin EOF."""

    async def start(self, command: str):
        self.process = await asyncio.create_subprocess_exec(
            "/bin/sh",
            "-c",
            command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self.queue = asyncio.Queue()
        self.pumps = [
            asyncio.create_task(_pump(self.process.stdout, "stdout", self.queue)),
            asyncio.create_task(_pump(self.process.stderr, "stderr", self.queue)),
        ]
        return self.process.pid

    async def output(self):
        open_streams = 2
        while open_streams:
            name, chunk = await self.queue.get()
            if chunk is None:
                open_streams -= 1
                continue
            yield name, chunk

    async def write(self, data: bytes):
        self.process.stdin.write(data)
        await self.process.stdin.drain()

    def close_stdin(self):
        if not self.process.stdin.is_closing():
            self.process.stdin.close()

    async def stop(self):
        if self.process.returncode is None:
            self.process.kill()
        await self.process.wait()
        for task in self.pumps:
            task.cancel()


def _control():
    scope = SimpleNamespace(epoch=1)

    def recheck(value):
        if value != scope.epoch:
            raise PermissionError("old owner epoch")

    return SimpleNamespace(capture=lambda: scope.epoch, recheck=recheck)


async def _plain_environment(session, command, values, **kwargs):
    return command, None


def e2b_process(monkeypatch, children):
    from e2b.envd.process import process_pb as pb
    from e2b.envd.versions import ENVD_ENVD_CLOSE
    from protobuf import Oneof

    from koder_agent.harness.sandbox.e2b_stdio import E2BStdioProcess

    def event(name, value):
        return pb.StartResponse(event=pb.ProcessEvent(event=Oneof(name, value)))

    def start(request, **kwargs):
        child = LocalChild()
        children.append(child)

        async def stream():
            pid = await child.start(request.process.args[-1])
            yield event("start", pb.ProcessEvent.StartEvent(pid=pid))
            async for name, chunk in child.output():
                yield event("data", pb.ProcessEvent.DataEvent(output=Oneof(name, chunk)))
            code = await child.process.wait()
            yield event("end", pb.ProcessEvent.EndEvent(exit_code=code, exited=True))

        return stream()

    async def send_stdin(pid, value, **kwargs):
        await children[-1].write(value)

    async def close_stdin(pid, **kwargs):
        children[-1].close_stdin()

    commands = SimpleNamespace(
        _rpc=SimpleNamespace(start=start),
        _envd_version=ENVD_ENVD_CLOSE,
        send_stdin=send_stdin,
        close_stdin=close_stdin,
    )
    adapter = SimpleNamespace(
        control=_control(),
        sandbox=SimpleNamespace(commands=commands),
        launcher_path="/root/koder-control/launch.py",
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.e2b_stdio.prepare_command_environment", _plain_environment
    )
    return E2BStdioProcess(adapter, object(), cwd=os.getcwd(), env={})


@asynccontextmanager
async def relayed_client(tmp_path, process):
    """Gate + proxy + host relay over ``process``; yields a guest proxy URL."""
    from koder_agent.harness.sandbox.conformance.tls_fixture import SyntheticUpstreamFixture
    from koder_agent.harness.sandbox.egress import EgressGate
    from koder_agent.harness.sandbox.proxy import ProxyServer
    from koder_agent.harness.sandbox.proxy_relay import ControlPipeProxyRelay
    from tests.harness.sandbox.conformance.targets import network_settings
    from tests.harness.sandbox.test_egress import MemoryVault, owner_for

    async with SyntheticUpstreamFixture(tmp_path / "upstream") as upstream:
        network = network_settings(upstream)
        network.pop("transport")
        async with owner_for(tmp_path, network=network) as owner:
            gate = EgressGate(MemoryVault(), upstream_ca_bundle=upstream.ca_bundle)
            proxy = ProxyServer(gate)
            failures = []
            relay = None
            try:
                port = int((await proxy.start()).rsplit(":", 1)[1])
                relay = ControlPipeProxyRelay(
                    process, proxy_port=port, python=sys.executable, on_failure=failures.append
                )
                await relay.start()
                access = await gate.prepare_phase_access(owner)
                credentials = quote(access.username, safe="") + ":" + quote(access.password)
                yield SimpleNamespace(
                    url=f"http://{credentials}@127.0.0.1:{relay.guest_port}",
                    ca=str(proxy.ca_certificate),
                    upstream=upstream,
                    failures=failures,
                )
            finally:
                if relay is not None:
                    await relay.aclose()
                await proxy.aclose()
                await gate.aclose()


async def fetch_through(route, path="/ok"):
    from koder_agent.harness.sandbox.command_environment import build_forced_proxy_environment

    environment = {
        "PATH": os.environ.get("PATH", ""),
        **build_forced_proxy_environment(route.url, route.ca),
    }
    client = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        "import sys,urllib.request\n"
        "print(urllib.request.urlopen(sys.argv[1],timeout=20).read().decode())\n",
        route.upstream.url(path),
        env=environment,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    async with asyncio.timeout(30):
        stdout, stderr = await client.communicate()
    return client.returncode, stdout.decode(), stderr.decode()


@pytest.mark.asyncio
async def test_e2b_stdio_carries_relayed_https(monkeypatch, tmp_path):
    pytest.importorskip("e2b")
    children = []
    process = e2b_process(monkeypatch, children)
    try:
        async with relayed_client(tmp_path, process) as route:
            code, stdout, stderr = await fetch_through(route)
            assert code == 0, stderr
            assert stdout.strip(), "the upstream answered through the E2B stdio relay"
            assert route.failures == []
    finally:
        for child in children:
            await child.stop()


class _Aio:
    """The ``.aio`` call style of Modal's synchronicity wrappers."""

    def __init__(self, function):
        self.aio = function


class _ModalStream:
    def __init__(self, reader):
        self.reader = reader
        self.aclose = _Aio(self._aclose)

    def __aiter__(self):
        return self

    async def __anext__(self):
        chunk = await self.reader.read(65536)
        if not chunk:
            raise StopAsyncIteration
        return chunk

    async def _aclose(self):
        return None


class _ModalStdin:
    def __init__(self, writer):
        self.writer = writer
        self.drain = _Aio(writer.drain)

    def write(self, data):
        self.writer.write(data)

    def write_eof(self):
        if not self.writer.is_closing():
            self.writer.close()


def modal_process(monkeypatch, children):
    from koder_agent.harness.sandbox.modal_stdio import ModalStdioProcess

    async def execute(*argv, env=None, workdir=None, timeout=None, text=True):
        assert text is False and argv[-3:-1] == ("/bin/sh", "-c")
        child = await asyncio.create_subprocess_exec(
            "/bin/sh",
            "-c",
            argv[-1],
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        children.append(child)
        return SimpleNamespace(
            stdout=_ModalStream(child.stdout),
            stderr=_ModalStream(child.stderr),
            stdin=_ModalStdin(child.stdin),
            wait=_Aio(child.wait),
        )

    adapter = SimpleNamespace(
        control=_control(),
        sandbox=SimpleNamespace(exec=_Aio(execute)),
        launcher_path="/root/koder-control/launch.py",
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.modal_stdio.prepare_command_environment", _plain_environment
    )
    return ModalStdioProcess(adapter, object(), cwd=os.getcwd(), env={})


@pytest.mark.asyncio
async def test_modal_stdio_carries_relayed_https(monkeypatch, tmp_path):
    children = []
    process = modal_process(monkeypatch, children)
    try:
        async with relayed_client(tmp_path, process) as route:
            code, stdout, stderr = await fetch_through(route)
            assert code == 0, stderr
            assert stdout.strip(), "the upstream answered through the Modal stdio relay"
            assert route.failures == []
    finally:
        for child in children:
            if child.returncode is None:
                child.kill()
            await child.wait()


def blaxel_process(monkeypatch, children):
    import base64
    import json
    import shlex
    from unittest.mock import AsyncMock

    from koder_agent.harness.sandbox.blaxel_stdio import BlaxelStdioProcess

    state = {}

    class Result:
        def __init__(self, name, pid):
            self.name, self.pid, self.started_at, self.stdin = (
                name,
                pid,
                "2026-11-20T00:00:00Z",
                True,
            )
            self.status, self.exit_code = "running", None

        def to_dict(self):
            return {"restartOnFailure": False, "restartCount": 0}

    async def execute(request):
        assert request["stdin"] is True and request["wait_for_completion"] is False
        child = LocalChild()
        await child.start(shlex.split(request["command"])[-1])
        children.append(child)
        state.update(child=child, result=Result(request["name"], str(child.process.pid)))
        return state["result"]

    async def get(name, retry=False):
        result, child = state["result"], state["child"]
        if child.process.returncode is not None:
            result.status, result.exit_code = "completed", child.process.returncode
        return result

    class Response:
        status_code = 200
        headers = {"content-type": "application/x-ndjson"}

        async def _records(self):
            async for name, chunk in state["child"].output():
                record = {
                    "type": name,
                    "data": base64.b64encode(chunk).decode(),
                    "encoding": "base64",
                }
                yield (json.dumps(record) + "\n").encode()

        def aiter_bytes(self):
            return self._records()

        async def aclose(self):
            return None

    class Client:
        def build_request(self, method, url, **kwargs):
            assert method == "GET" and url.endswith("/logs/stream")
            return url

        async def send(self, request, stream=True):
            return Response()

    async def write_stdin(name, value):
        await state["child"].write(value)

    async def close_stdin(name):
        state["child"].close_stdin()

    api = SimpleNamespace(
        exec=execute,
        get=get,
        write_stdin=write_stdin,
        close_stdin=close_stdin,
        get_client=lambda: Client(),
    )
    adapter = SimpleNamespace(
        control=_control(),
        sandbox=SimpleNamespace(process=api),
        launcher_path="/root/koder-control/launch.py",
        _applied_network={},
        _verify_native=AsyncMock(),
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.blaxel_stdio.prepare_command_environment", _plain_environment
    )
    return BlaxelStdioProcess(adapter, object(), cwd=os.getcwd(), env={})


@pytest.mark.asyncio
async def test_blaxel_stdio_carries_relayed_https(monkeypatch, tmp_path):
    children = []
    process = blaxel_process(monkeypatch, children)
    try:
        async with relayed_client(tmp_path, process) as route:
            code, stdout, stderr = await fetch_through(route)
            assert code == 0, stderr
            assert stdout.strip(), "the upstream answered through the Blaxel stdio relay"
            assert route.failures == []
    finally:
        for child in children:
            await child.stop()
