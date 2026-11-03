"""Real WSS clients reuse the owned gateway fixture, policy and cleanup lifecycle."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import tarfile
from contextlib import asynccontextmanager
from pathlib import Path

from docker_gateway_checks import CLIENT as GATEWAY_CLIENT
from docker_gateway_checks import gateway_upstream, verify_gateway

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

WEBSOCKET_PATH = "/allowed/websocket"
STREAM_MARKER = "/workspace/repo/websocket-stream-ready"
TEXT = "websocket text 你好"
BINARY = b"\x00\x01websocket\xff"
FRAGMENTS = ("fragment-", "with-", "ping")
PING = b"fragment-ping"
SERVER_PING = b"upstream-ping"

_CLIENT = r"""
import sys
sys.dont_write_bytecode = True
import asyncio
import base64
import hashlib
import json
import os
import ssl
from pathlib import Path
from urllib.parse import urlsplit
import websockets
import websockets.frames
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidProxyStatus, InvalidStatus

settings = __CLIENT_SETTINGS__
kind = sys.argv[1] if len(sys.argv) > 1 else "normal"
assert kind in ("normal", "stream", "stale")
project = Path(__file__).resolve().parent
package_file = Path(websockets.__file__).resolve()
assert package_file.is_relative_to(project / "websockets")
assert websockets.frames.apply_mask.__module__ == "websockets.utils"
proxy = os.environ["HTTPS_PROXY"]
assert urlsplit(proxy).scheme == "https"
context = ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
context.set_alpn_protocols(["http/1.1"])
proxy_context = ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
proxy_context.set_alpn_protocols(["http/1.1"])
result = {
    "client": "websockets.asyncio.client.connect", "uid": os.getuid(), "kind": kind,
    "path": settings["path"] + "?case=" + kind, "http_status": 0, "http_connect": None,
    "authentication_input": "HTTPS_PROXY runtime environment", "proxy_bypassed": False,
    "ca_from": "SSL_CERT_FILE for both HTTPS proxy and WSS target", "exit_code": 0,
    "connection_attempts": 1, "automatic_reconnect": False,
    "messages": [], "first_received": False, "closed": False,
    "package": {"version": websockets.__version__, "file": str(package_file),
                "sha256": hashlib.sha256(package_file.read_bytes()).hexdigest(),
                "pure_python_masking": True},
    "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}

async def main():
    # One context-managed connection has no automatic reconnect loop.
    try:
        async with connect(
            "wss://api.test:" + str(settings["port"]) + result["path"],
            proxy=proxy, ssl=context, proxy_ssl=proxy_context,
            compression=None, ping_interval=None, open_timeout=3, close_timeout=1,
            max_size=65536,
        ) as websocket:
            result["http_status"] = websocket.response.status_code
            connection = websocket.transport.get_extra_info("ssl_object")
            result["inner_tls_version"] = connection.version()
            result["inner_alpn"] = connection.selected_alpn_protocol()
            result["handshake_protocol_validation"] = "websockets HTTP/1.1 response parser"
            assert result["http_status"] == 101
            if kind == "stale":
                raise AssertionError("stale RUN credentials completed a new WSS handshake")
            if kind == "stream":
                await websocket.send("first")
                message = await websocket.recv()
                assert message == "first"
                result["messages"].append({"type": "text", "data": message})
                result["first_received"] = True
                Path(settings["marker"]).write_text("first")
                try:
                    await websocket.recv()
                except ConnectionClosed as error:
                    result["closure_exception"] = type(error).__name__
                    result["close_received"] = error.rcvd.code if error.rcvd else None
                else:
                    raise AssertionError("unexpected message after stream readiness")
            else:
                await websocket.send(settings["text"])
                text = await websocket.recv()
                assert text == settings["text"]
                result["messages"].append({"type": "text", "data": text})
                binary = base64.b64decode(settings["binary"])
                await websocket.send(binary)
                received = await websocket.recv()
                assert received == binary
                result["messages"].append({"type": "binary", "base64": base64.b64encode(received).decode()})

                async def fragments():
                    yield settings["fragments"][0]
                    pong = await websocket.ping(settings["ping"].encode())
                    await asyncio.wait_for(pong, 2)
                    result["fragment_ping_pong"] = True
                    for fragment in settings["fragments"][1:]:
                        yield fragment

                await websocket.send(fragments())
                fragmented = await websocket.recv()
                assert fragmented == "".join(settings["fragments"])
                result["messages"].append({"type": "text", "data": fragmented})
                result["fragment_api"] = "send(AsyncIterable[str]); ping after first fragment"
                result["fragment_count"] = len(settings["fragments"])
                await websocket.close(code=1000, reason="fixture complete")
            await websocket.wait_closed()
            result["closed"] = True
            result["close_code"] = websocket.close_code
            result["close_reason"] = websocket.close_reason
    except InvalidProxyStatus as error:
        result["http_connect"] = error.response.status_code
        result["rejection_stage"] = "HTTPS proxy CONNECT"
        result["rejection_exception"] = type(error).__name__
    except InvalidStatus as error:
        result["http_status"] = error.response.status_code
        result["rejection_stage"] = "WSS HTTP Upgrade"
        result["rejection_exception"] = type(error).__name__

async def bounded():
    async with asyncio.timeout(8):
        await main()

asyncio.run(bounded())
print(json.dumps(result))
"""


def websocket_client_source(port):
    """The same public websockets client can be used by the owned TUI fixture."""
    return _CLIENT.replace(
        "__CLIENT_SETTINGS__",
        repr(
            {
                "port": port,
                "path": WEBSOCKET_PATH,
                "marker": STREAM_MARKER,
                "text": TEXT,
                "binary": base64.b64encode(BINARY).decode(),
                "fragments": FRAGMENTS,
                "ping": PING.decode(),
            }
        ),
    )


def copy_websocket_package(project):
    """Copy only the installed public package's Python sources into owned input."""
    package = Path(next(iter(importlib.util.find_spec("websockets").submodule_search_locations)))
    copied = {}
    for source in sorted(package.rglob("*.py")):
        relative = source.relative_to(package)
        if "__pycache__" in relative.parts:
            continue
        destination = project / "websockets" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = source.read_bytes()
        destination.write_bytes(payload)
        copied[str(Path("websockets") / relative)] = hashlib.sha256(payload).hexdigest()
    return {"version": importlib.metadata.version("websockets"), "source_sha256": copied}


def websocket_handler_factory(peer, default_handler):
    """Add actual WSS to the fixture's existing TLS listener and held credentials."""
    from aiohttp import WSMsgType, web

    peer.websocket_requests = []
    peer.websocket_closed = {}

    async def handle(request):
        if request.headers.get("Upgrade", "").lower() != "websocket":
            return await default_handler(request)
        connection = request.transport.get_extra_info("ssl_object")
        record = {
            "method": request.method,
            "path": request.path_qs,
            "authenticated": request.headers.get("Authorization") == "Bearer " + peer.secret,
            "gateway_auth_forwarded": "X-Koder-Gateway-Authorization" in request.headers,
            "proxy_auth_forwarded": "Proxy-Authorization" in request.headers,
            "tls_version": connection.version(),
            "alpn": connection.selected_alpn_protocol(),
            "phase": peer.runtime.control.phase.value,
            "epoch": peer.runtime.control.epoch,
            "messages": [],
            "pings": [],
            "pongs": [],
            "closed": False,
        }
        peer.websocket_requests.append(record)
        if not record["authenticated"]:
            return web.Response(status=403)
        kind = request.query["case"]
        closed = peer.websocket_closed[kind] = asyncio.Event()
        websocket = web.WebSocketResponse(autoping=False, autoclose=False, compress=False)
        await websocket.prepare(request)
        record["http_status"] = websocket.status
        transport = request.transport
        try:
            while True:
                message = await websocket.receive()
                if message.type == WSMsgType.TEXT:
                    record["messages"].append({"type": "text", "data": message.data})
                    await websocket.send_str(message.data)
                    if kind == "normal" and len(record["messages"]) == 1:
                        await websocket.ping(SERVER_PING)
                elif message.type == WSMsgType.BINARY:
                    record["messages"].append(
                        {"type": "binary", "base64": base64.b64encode(message.data).decode()}
                    )
                    await websocket.send_bytes(message.data)
                elif message.type == WSMsgType.PING:
                    record["pings"].append(message.data.decode())
                    await websocket.pong(message.data)
                elif message.type == WSMsgType.PONG:
                    record["pongs"].append(message.data.decode())
                else:
                    record["terminal_message"] = message.type.name
                    if message.type == WSMsgType.CLOSE:
                        record["close_received"] = message.data
                        record["close_reason"] = message.extra
                        await websocket.close(code=message.data)
                    break
        finally:
            record["closed"] = websocket.closed
            record["close_code"] = websocket.close_code
            record["transport_closing"] = transport.is_closing()
            closed.set()
        return websocket

    return handle


@asynccontextmanager
async def websocket_upstream(base, report):
    async with gateway_upstream(base, report, handler_factory=websocket_handler_factory) as peer:
        project = base / "project"
        source = websocket_client_source(peer.port)
        (project / "websocket_client.py").write_text(source)
        report["websocket_client_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        report["websocket_client_package"] = copy_websocket_package(project)
        # Only the shared stale observer is redirected. Its HTTP baseline remains
        # unchanged, and WebSocket 101 is never represented as HTTP 200.
        (project / "gateway_client.py").write_text(
            "import os, sys\nfrom pathlib import Path\n"
            "if sys.argv[1] == 'stale':\n"
            "    os.execv(sys.executable, [sys.executable, "
            "str(Path(__file__).with_name('websocket_client.py')), 'stale'])\n" + GATEWAY_CLIENT
        )
        try:
            yield peer
        finally:
            report["websocket_upstream_requests"] = peer.websocket_requests


async def verify_websocket(*, base, workspace, report, client, run_as=None, evidence_output=None):
    """Exercise real WSS while retaining the gateway fixture's full ownership checks."""
    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/docker_websocket_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in ("websocket", "proxy", "egress", "control", "sdk_binding")
        ],
    )
    report["websocket_runtime"] = {
        "versions": {name: importlib.metadata.version(name) for name in ("websockets", "aiohttp")},
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "scope": "Real WSS via HTTPS HTTP/1.1 CONNECT; text, binary, fragmented text with interleaved ping/pong, normal close, active owner revoke and stale credentials; shared HTTP gateway baseline and owned resource cleanup",
    }
    owners = []
    additional_keys = []
    proxy_directories = []
    websocket_request_count = []

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    @asynccontextmanager
    async def probe(runtime, peer, container, environment):
        owners.append(runtime)
        normal = await runtime.execute_owned_argv(
            ["python3", "websocket_client.py", "normal"], timeout=10
        )
        assert normal.exit_code == 0, (normal.exit_code, normal.stderr.decode())
        value = report["websocket_normal"] = json.loads(normal.stdout)
        persist()
        assert value["uid"] == (1000 if run_as else 0)
        assert value["http_status"] == 101 and value["fragment_ping_pong"]
        assert value["closed"] and value["close_code"] == 1000
        async with asyncio.timeout(3):
            await peer.websocket_closed["normal"].wait()

        command = ["python3", "/workspace/repo/websocket_client.py", "stream"]
        running = asyncio.create_task(
            run_sync_owned(
                container.exec_run,
                command,
                user=run_as or "0",
                environment=environment,
                workdir="/workspace/repo",
            )
        )
        try:
            marker_command = [
                "python3",
                "-c",
                "from pathlib import Path; p=Path("
                + repr(STREAM_MARKER)
                + "); print(p.read_text() if p.exists() else '')",
            ]
            async with asyncio.timeout(3):
                while True:
                    observed = await run_sync_owned(
                        container.exec_run, marker_command, user=run_as or "0", environment={}
                    )
                    if observed.exit_code == 0 and observed.output.strip() == b"first":
                        break
                    if running.done():
                        result = await running
                        raise AssertionError(
                            ("WSS exited before first message", result.exit_code, result.output)
                        )
                    await asyncio.sleep(0.05)
            report["websocket_stream"] = {
                "observer": "raw Docker SDK exec with captured RUN environment; command admission only is bypassed",
                "command": command,
                "marker_command": marker_command,
                "first_received_before_lock": True,
                "retries": 0,
            }
            proxy_directories.append(runtime.proxy._directory)
            key_files = list(runtime.proxy._directory.glob("key-*.pem"))
            additional_keys.extend(path.read_bytes() for path in key_files)
            report["websocket_stream"]["ephemeral_leaf_key_files_observed"] = len(key_files)
            persist()
            yield
        finally:
            result = await await_owned_task(running)
            assert result.exit_code == 0, result.output
            value = json.loads(result.output)
            report.setdefault("websocket_stream", {})["result"] = value
            persist()
            assert value["uid"] == (1000 if run_as else 0)
            assert value["http_status"] == 101 and value["first_received"] and value["closed"]
            assert value["messages"] == [{"type": "text", "data": "first"}]
            assert value["close_code"] != 1000
            async with asyncio.timeout(3):
                await peer.websocket_closed["stream"].wait()
            assert len(peer.websocket_requests) == 2
            assert all(item["closed"] for item in peer.websocket_requests)
            websocket_request_count.append(len(peer.websocket_requests))

    def stale(value):
        assert value["client"] == "websockets.asyncio.client.connect"
        assert value["uid"] == (1000 if run_as else 0)
        assert value["http_status"] == 0 and value["http_connect"] in (403, 407)
        assert value["rejection_stage"] == "HTTPS proxy CONNECT"
        assert value["rejection_exception"] == "InvalidProxyStatus"
        assert value["connection_attempts"] == 1 and not value["automatic_reconnect"]

    try:
        await verify_gateway(
            base=base,
            workspace=workspace,
            report=report,
            client=client,
            run_as=run_as,
            evidence_output=evidence_output,
            upstream_factory=websocket_upstream,
            revocation_probe=probe,
            stale_validator=stale,
        )
        package = report["websocket_client_package"]
        assert package["version"] == "16.1.1"
        for value in (
            report["websocket_normal"],
            report["websocket_stream"]["result"],
            report["gateway_revocation"]["result"],
        ):
            assert value["package"]["version"] == package["version"]
            assert value["package"]["sha256"] == package["source_sha256"]["websockets/__init__.py"]
            assert value["client_sha256"] == report["websocket_client_sha256"]
            assert value["package"]["pure_python_masking"]
            assert value["connection_attempts"] == 1 and not value["automatic_reconnect"]
            assert not value["proxy_bypassed"]
        requests = report["websocket_upstream_requests"]
        assert len(requests) == websocket_request_count[0] == 2
        normal, stream = requests
        expected = [
            {"type": "text", "data": TEXT},
            {"type": "binary", "base64": base64.b64encode(BINARY).decode()},
            {"type": "text", "data": "".join(FRAGMENTS)},
        ]
        assert normal["messages"] == report["websocket_normal"]["messages"] == expected
        # The Gate terminates control frames at each connection. The real client
        # receives a pong during fragmentation; the real upstream independently
        # receives a pong for its ping, without relaying the client's ping.
        assert normal["pings"] == [] and normal["pongs"] == [SERVER_PING.decode()]
        assert normal["close_received"] == normal["close_code"] == 1000
        assert normal["close_reason"] == "fixture complete"
        assert stream["messages"] == [{"type": "text", "data": "first"}]
        assert stream["transport_closing"] and stream["close_code"] != 1000
        for item, kind in zip(requests, ("normal", "stream"), strict=True):
            assert item["method"] == "GET" and item["path"] == WEBSOCKET_PATH + "?case=" + kind
            assert item["http_status"] == 101 and item["authenticated"] and item["tls_version"]
            assert item["alpn"] is None and item["closed"]
            assert not item["proxy_auth_forwarded"] and not item["gateway_auth_forwarded"]
        terminal = [
            event
            for event in report["gateway_audit"]
            if event["scope"] == "forced-proxy-websocket"
            and event["result"] in ("success", "unknown")
        ]
        assert len(terminal) == 2
        assert sorted(event["result"] for event in terminal) == ["success", "unknown"]
        assert len({event["operation_id"] for event in terminal}) == 2
        assert all(event["credential_id"] == "gateway-auth" for event in terminal)
        # Leaf key files are normally unlinked immediately after SSLContext load.
        # Scan any actually observed values; the shared fixture always scans its
        # held CA key, credentials, state, audit and bounded snapshot already.
        assert all(not directory.exists() for directory in proxy_directories)
        if additional_keys:
            retained = [path for path in owners[0].data_root.rglob("*") if path.is_file()]
            for path in retained:
                payload = path.read_bytes()
                assert all(key not in payload for key in additional_keys), path.name
            snapshot = json.loads((owners[0].data_root / "state.json").read_text())[
                "sandbox_state"
            ]["snapshot"]
            with tarfile.open(
                owners[0].data_root / "snapshots" / (snapshot["id"] + ".tar")
            ) as archive:
                for member in archive:
                    if member.isfile():
                        with archive.extractfile(member) as source:
                            payload = source.read(member.size + 1)
                        assert len(payload) == member.size
                        assert all(key not in payload for key in additional_keys)
        assert all(key not in json.dumps(report).encode() for key in additional_keys)
        assert all(report["gateway_listener_cleanup"].values())
        report["websocket_observed"] = {
            "normal_status": 101,
            "normal_close_code": normal["close_code"],
            "upstream_alpn": None,
            "upstream_request_count": len(requests),
            "stale_upstream_effects": len(requests) - websocket_request_count[0],
            "unknown_terminal_count": 1,
            "unknown_terminal_reason": next(
                event["reason"] for event in terminal if event["result"] == "unknown"
            ),
            "request_replays": 0,
            "both_stream_endpoints_closed": stream["closed"]
            and report["websocket_stream"]["result"]["closed"],
            "ephemeral_leaf_key_files_observed": len(additional_keys),
            "proxy_ca_and_leaf_directory_removed": True,
            "observed_leaf_keys_scan": "passed"
            if additional_keys
            else "not-needed-no-files-observed",
        }
        report["checks"].append(
            "Real websockets 16.1.1 client completes WSS 101 through HTTPS CONNECT with text, binary and fragmented text; client and upstream independently complete ping/pong at the Gate; normal close is 1000; owner lock after the first message closes both stream endpoints and audits unknown without replay; stale proxy credentials cause an observed CONNECT rejection with no additional WSS effect"
        )
    finally:
        persist()
