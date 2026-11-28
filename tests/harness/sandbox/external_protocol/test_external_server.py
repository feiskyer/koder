"""External Sandbox server: access checks and wire semantics without a backend.

The real guest supervisor and filesystem helper run as local child processes
behind a stand-in stdio backend; the Docker run of the upstream conformance
runner is the backend evidence.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import platform
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from koder_agent.harness.sandbox.external_protocol.process import GuestCommand
from koder_agent.harness.sandbox.external_protocol.server import ExternalSandboxServer
from koder_agent.harness.sandbox.external_protocol.validation import (
    InvalidRequestError,
    canonical_base64,
    exec_request,
    file_path,
    file_uri,
)
from tests.harness.sandbox.conformance.targets import _HostProcess

TOKEN = "test-token"


class LocalHost:
    """A stand-in workspace whose stdio processes are local children."""

    def __init__(self, root):
        self.root = self.default_cwd = self.home = str(root)
        self.backend, self.architecture = "local-test", platform.machine()
        self.workspace = object()

        async def prepare_stdio(workspace, *, cwd, user=None, env=None):
            return _HostProcess(
                root, {"PATH": os.environ.get("PATH", ""), **(env or {})}, truncate=False
            )

        self.backend_control = SimpleNamespace(prepare_stdio=prepare_stdio)

    async def launch(self, spec):
        return await GuestCommand.launch(self.backend_control, self.workspace, self.root, spec)


@pytest_asyncio.fixture
async def served(tmp_path):
    server = ExternalSandboxServer(LocalHost(tmp_path), token=TOKEN)
    client = TestClient(TestServer(server.app()))
    await client.start_server()
    client.headers = {"Authorization": f"Bearer {TOKEN}"}
    try:
        yield server, client
    finally:
        await client.close()


async def call(client, method, path, **kwargs):
    headers = {**client.headers, **kwargs.pop("headers", {})}
    response = await client.request(method, path, headers=headers, **kwargs)
    return response.status, response.headers, await response.text()


def test_validation_rejects_out_of_contract_values():
    request = exec_request({"command": "true", "timeoutMs": 100.0, "env": {"A": "b"}})
    assert request.timeout_ms == 100 and request.env == {"A": "b"}
    for bad in (
        {"command": " "},
        {"command": "true", "timeoutMs": True},
        {"command": "true", "timeoutMs": 1.5},
        {"command": "true", "env": {"A": "x" * 32768}},
        {"command": "true", "cwd": "relative"},
        {"command": "true", "extra": 1},
    ):
        with pytest.raises(InvalidRequestError):
            exec_request(bad)
    assert file_path("file:///tmp/a%20b") == "/tmp/a b"
    assert file_uri("/tmp/a b é") == "file:///tmp/a%20b%20%C3%A9"
    for uri in (
        "/tmp/x",
        "file://other/x",
        "file:///x?q",
        "file:///a%2fb",
        "file:///a%zz",
        "file:///a\\b",
    ):
        with pytest.raises(InvalidRequestError):
            file_path(uri)
    assert canonical_base64("YQ==", limit=1) == b"a"
    for value in ("YQ", "YR=="):
        with pytest.raises(InvalidRequestError):
            canonical_base64(value, limit=10)


@pytest.mark.asyncio
async def test_access_requires_loopback_host_token_and_no_browser_origin(served):
    server, client = served
    status, headers, body = await call(client, "GET", "/health")
    assert status == 200 and json.loads(body)["status"] == "ready"
    assert headers["Cache-Control"] == "no-store" and headers["X-Content-Type-Options"] == "nosniff"
    assert (await call(client, "GET", "/health", headers={"Authorization": "Bearer wrong"}))[
        0
    ] == 403
    assert (await call(client, "GET", "/health", headers={"Origin": "http://evil.invalid"}))[
        0
    ] == 403
    assert (await call(client, "GET", "/health", headers={"Sec-Fetch-Site": "same-origin"}))[
        0
    ] == 403
    assert (await call(client, "GET", "/mounts", headers={"Host": "evil.invalid"}))[0] == 403
    status, headers, _ = await call(client, "GET", "/exec")
    assert status == 405 and "POST" in headers["Allow"]
    assert (await call(client, "GET", "/nothing"))[0] == 404


@pytest.mark.asyncio
async def test_buffered_exec_streams_status_limits_and_body_rules(served, tmp_path):
    server, client = served
    status, _, body = await call(
        client,
        "POST",
        "/exec",
        json={
            "command": 'printf "%s" "$V"; cat; printf err >&2; exit 7',
            "env": {"V": "x;$(no)"},
            "stdin": "a\0b",
        },
    )
    result = json.loads(body)
    assert status == 200 and result["stdout"] == "x;$(no)a\0b" and result["stderr"] == "err"
    assert result["exitCode"] == 7 and result["signal"] is None
    _, _, body = await call(client, "POST", "/exec", json={"command": "sleep 30", "timeoutMs": 100})
    result = json.loads(body)
    assert result["timedOut"] and result["exitCode"] is None and result["signal"] == 9
    _, _, body = await call(
        client, "POST", "/exec", json={"command": "yes | head -c 9000", "maxOutputBytes": 64}
    )
    result = json.loads(body)
    assert result["outputLimitExceeded"] and len(result["stdout"]) == 64 and result["signal"]
    status, _, _ = await call(
        client, "POST", "/exec", data=b" " * 262145, headers={"Content-Type": "application/json"}
    )
    assert status == 413
    status, _, _ = await call(
        client, "POST", "/exec", data=b"{}", headers={"Content-Type": "text/plain"}
    )
    assert status == 415
    status, _, _ = await call(
        client, "POST", "/exec", json={"command": "true", "cwd": str(tmp_path / "missing")}
    )
    assert status == 500
    assert server.active == 0


@pytest.mark.asyncio
async def test_stream_exec_acknowledges_input_and_reports_one_input_close(served):
    server, client = served
    ws = await client.ws_connect("/exec/ws", headers=client.headers)
    await ws.send_json({"type": "start", "command": "cat; exit 3"})
    events, output = [], bytearray()
    assert (await ws.receive_json())["type"] == "started"
    await ws.send_json({"type": "stdin", "id": 0, "data": base64.b64encode(b"\0\xff").decode()})
    await ws.send_json({"type": "stdin_eof"})
    async with asyncio.timeout(20):
        while True:
            message = await ws.receive()
            if message.type != 1:
                break
            event = json.loads(message.data)
            events.append(event["type"])
            if event["type"] == "stdout":
                output += base64.b64decode(event["data"])
            if event["type"] == "exit":
                assert event["exitCode"] == 3 and event["signal"] is None
    assert bytes(output) == b"\0\xff" and events.count("stdin_closed") == 1
    assert events.index("stdin_ack") < events.index("exit") and ws.close_code == 1000
    ws = await client.ws_connect("/exec/ws", headers=client.headers)
    await ws.send_json({"type": "start", "command": "sleep 30", "stdin": False})
    assert (await ws.receive_json())["type"] == "started"
    await ws.send_json({"type": "stdin", "id": 0, "data": "YQ=="})
    assert (await ws.receive_json())["type"] == "error"
    await ws.close()
    async with asyncio.timeout(15):
        while server.active:
            await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_codex_processes_and_files_round_trip(served, tmp_path):
    server, client = served
    ws = await client.ws_connect("/codex", headers=client.headers)

    async def rpc(identifier, method, params=None):
        await ws.send_json({"id": identifier, "method": method, "params": params or {}})
        while True:
            message = await ws.receive_json()
            if message.get("id") == identifier:
                return message

    assert (await rpc(1, "environment/info"))["error"]["code"] == -32002
    assert "sessionId" in (await rpc(2, "initialize", {"clientName": "test"}))["result"]
    await ws.send_json({"method": "initialized", "params": {}})
    cwd = file_uri(str(tmp_path))
    started = await rpc(
        3,
        "process/start",
        {
            "processId": "p",
            "argv": ["/bin/sh", "-c", "printf hi; exit 4"],
            "cwd": cwd,
            "env": {},
            "tty": False,
        },
    )
    assert started["result"] == {"processId": "p", "sandboxType": "none"}
    notes = []
    async with asyncio.timeout(20):
        while not any(note["method"] == "process/closed" for note in notes):
            notes.append(await ws.receive_json())
    assert [note["params"]["seq"] for note in notes] == list(range(1, len(notes) + 1))
    exited = next(note for note in notes if note["method"] == "process/exited")
    assert exited["params"]["exitCode"] == 4
    path = file_uri(str(tmp_path / "file é.bin"))
    data = base64.b64encode(bytes(range(256))).decode()
    assert (await rpc(4, "fs/writeFile", {"path": path, "dataBase64": data}))["result"] == {}
    assert (await rpc(5, "fs/readFile", {"path": path}))["result"]["dataBase64"] == data
    missing = await rpc(6, "fs/readFile", {"path": file_uri(str(tmp_path / "missing"))})
    assert missing["error"]["code"] == -32004
    await ws.close()
    async with asyncio.timeout(15):
        while server.active:
            await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_mounts_report_the_private_copy_and_export_needs_a_token(served, tmp_path):
    server, client = served
    server.host.mounts = [
        {
            "name": "workspace",
            "hostPath": "/host/project",
            "guestPath": "/workspace/repo",
            "mode": "rw",
            "copy": True,
        }
    ]
    _, _, body = await call(client, "GET", "/health")
    assert json.loads(body)["mounts"] == server.host.mounts
    _, _, body = await call(client, "GET", "/mounts")
    assert json.loads(body) == {"mounts": server.host.mounts}
    # Execution token alone must be refused on /koder/export (requires separate export token)
    status, _, body = await call(client, "POST", "/koder/export", json={"paths": ["a.txt"]})
    assert status == 403 and "export token" in json.loads(body)["error"]
    assert (await call(client, "GET", "/koder/changes"))[0] == 404
    open_server = ExternalSandboxServer(LocalHost(tmp_path), token=None)
    open_client = TestClient(TestServer(open_server.app()))
    await open_client.start_server()
    open_client.headers = {}
    try:
        status, _, body = await call(open_client, "POST", "/koder/export", json={"paths": ["a"]})
        assert status == 403 and "export token" in json.loads(body)["error"]
    finally:
        await open_client.close()


def test_sandbox_cli_parses_every_action():
    import argparse

    from koder_agent.harness.cli.sandbox_serve import add_sandbox_arguments

    parser = argparse.ArgumentParser()
    add_sandbox_arguments(parser.add_subparsers(dest="command"))
    serve = parser.parse_args(
        ["sandbox", "serve", "--port", "127.0.0.1:9", "--token-fd", "5", "--preserve-source-path"]
    )
    assert (serve.listen, serve.token_fd, serve.preserve_source_path) == ("127.0.0.1:9", 5, True)
    export = parser.parse_args(["sandbox", "export", "--url", "http://127.0.0.1:9", "a", "b"])
    assert export.paths == ["a", "b"]
    assert parser.parse_args(["sandbox", "status"]).sandbox_action == "status"
    conformance = parser.parse_args(["sandbox", "conformance", "--", "--backend", "docker"])
    assert conformance.arguments[-2:] == ["--backend", "docker"]
