"""Real gateway and inspected H2 WebSockets share the owned gateway lifecycle."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.metadata
import json
from contextlib import asynccontextmanager
from pathlib import Path

from docker_gateway_checks import CLIENT as GATEWAY_CLIENT
from docker_gateway_checks import gateway_upstream, verify_gateway
from docker_trailers_checks import copy_h2_packages
from docker_websocket_checks import (
    BINARY,
    FRAGMENTS,
    PING,
    SERVER_PING,
    TEXT,
    WEBSOCKET_PATH,
    copy_websocket_package,
    websocket_handler_factory,
)

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

ENTRIES = ("gateway-h1", "gateway-h2", "inner-h2", "outer-h2-inner-h2")
STREAM_MARKER = "/workspace/repo/websocket-entries-stream-ready"

_CLIENT = r"""
import sys
sys.dont_write_bytecode = True
import asyncio
import base64
import hashlib
import json
import os
import ssl
from collections import deque
from pathlib import Path
from urllib.parse import unquote, urlsplit
import h2
import h2.config
import h2.connection
import h2.events
import h2.settings
import hpack
import hyperframe
import websockets
import websockets.frames
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus
from websockets.frames import OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT, Close
from websockets.protocol import CLIENT, OPEN, Protocol

settings = __CLIENT_SETTINGS__
entries = ("gateway-h1", "gateway-h2", "inner-h2", "outer-h2-inner-h2")
entry = sys.argv[1] if len(sys.argv) > 1 else "gateway-h1"
kind = sys.argv[2] if len(sys.argv) > 2 else "normal"
if len(sys.argv) > 3:
    settings["path"] = sys.argv[3]
assert entry in (*entries, "all", "stale") and kind in ("normal", "stream", "stale")
project = Path(__file__).resolve().parent
packages = {}
for name, module in (("websockets", websockets), ("h2", h2), ("hpack", hpack), ("hyperframe", hyperframe)):
    source = Path(module.__file__).resolve()
    assert source.is_relative_to(project / name)
    packages[name] = {"version": module.__version__, "file": str(source),
                      "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
assert websockets.frames.apply_mask.__module__ == "websockets.utils"
routes = json.loads(os.environ["KODER_GATEWAY_ROUTES"])
assert set(routes) == {"api"}
route = routes["api"]
gateway = urlsplit(route["base_url"])
proxy = urlsplit(os.environ["HTTPS_PROXY"])
assert gateway.scheme == proxy.scheme == "https"
assert gateway.username is None

def trust(alpn):
    context = ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
    context.set_alpn_protocols([alpn])
    return context

def initial(selected, operation):
    return {
        "entry": selected, "kind": operation, "uid": os.getuid(),
        "client": "websockets.asyncio.client.connect" if selected == "gateway-h1"
                  else "h2.H2Connection + websockets.Protocol(CLIENT, OPEN)",
        "http_status": 0, "http_connect": None, "messages": [],
        "first_received": False, "closed": False,
        "connection_attempts": 1, "automatic_reconnect": False,
        "authentication_input": "HTTPS_PROXY runtime environment" if selected in ("inner-h2", "outer-h2-inner-h2")
                                else "KODER_GATEWAY_ROUTES runtime environment",
        "network_path": "HTTPS CONNECT then inspected TLS" if selected in ("inner-h2", "outer-h2-inner-h2")
                        else "bound HTTPS gateway route",
        "ca_from": "SSL_CERT_FILE", "packages": packages,
        "pure_python_masking": True,
        "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

def message(value):
    return ({"type": "text", "data": value} if isinstance(value, str)
            else {"type": "binary", "base64": base64.b64encode(value).decode()})

async def gateway_h1(result):
    path = settings["path"].lstrip("/") + "?case=" + result["kind"]
    try:
        async with connect(
            route["base_url"].replace("https://", "wss://", 1) + path,
            additional_headers=route["headers"], proxy=None, ssl=trust("http/1.1"),
            compression=None, ping_interval=None, open_timeout=3, close_timeout=1,
            max_size=65536,
        ) as websocket:
            result["http_status"] = websocket.response.status_code
            result["response_headers"] = list(websocket.response.headers.raw_items())
            tls = websocket.transport.get_extra_info("ssl_object")
            result["alpn"] = tls.selected_alpn_protocol()
            result["tls_version"] = tls.version()
            result["handshake_protocol_validation"] = "websockets HTTP/1.1 response parser"
            assert result["http_status"] == 101 and result["alpn"] == "http/1.1"
            assert result["kind"] == "normal", "stale gateway WSS was accepted"
            for payload in (settings["text"], base64.b64decode(settings["binary"])):
                await websocket.send(payload)
                received = await websocket.recv()
                assert received == payload
                result["messages"].append(message(received))

            async def fragments():
                yield settings["fragments"][0]
                await asyncio.wait_for(await websocket.ping(settings["ping"].encode()), 2)
                result["fragment_ping_pong"] = True
                for fragment in settings["fragments"][1:]:
                    yield fragment

            await websocket.send(fragments())
            received = await websocket.recv()
            assert received == "".join(settings["fragments"])
            result["messages"].append(message(received))
            await websocket.close(code=1000, reason="fixture complete")
            await websocket.wait_closed()
            result["closed"] = True
            result["close_code"] = websocket.close_code
            result["close_reason"] = websocket.close_reason
    except InvalidStatus as error:
        result["http_status"] = error.response.status_code
        result["rejection_stage"] = "gateway HTTP/1.1 Upgrade"
        result["rejection_exception"] = type(error).__name__

class H2WebSocket:
    def __init__(self, reader, writer, result):
        self.reader, self.writer, self.result = reader, writer, result
        self.http = h2.connection.H2Connection(
            config=h2.config.H2Configuration(client_side=True, header_encoding="utf-8"))
        self.codec = None
        self.codec_eof_received = False
        self.frames = deque()
        self.result.update(settings_received=[], end_stream_received=False,
                           stream_reset=None, connection_eof=False, goaway=None,
                           sent_masked_frames=0)

    async def flush(self):
        pending = self.http.data_to_send()
        if pending:
            self.writer.write(pending)
            await self.writer.drain()

    async def flush_frames(self):
        for data in self.codec.data_to_send():
            if not data:
                continue
            assert data[1] & 0x80, "RFC 8441 client frame was not masked"
            assert len(data) <= min(self.http.local_flow_control_window(1), self.http.max_outbound_frame_size)
            self.http.send_data(1, data)
            self.result["sent_masked_frames"] += 1
        await self.flush()

    def ended(self):
        return (self.result["end_stream_received"] or self.result["stream_reset"] is not None
                or self.result["connection_eof"] or self.result["goaway"] is not None)

    def websocket_eof(self):
        if self.codec is not None and not self.codec_eof_received:
            self.codec_eof_received = True
            self.codec.receive_eof()
            self.frames.extend(self.codec.events_received())
            self.result["closed"] = self.codec.state.name == "CLOSED"
            self.result["close_code"] = self.codec.close_code
            self.result["close_reason"] = self.codec.close_reason

    async def receive(self):
        try:
            data = await self.reader.read(16384)
        except (ConnectionError, ssl.SSLError) as error:
            self.result["transport_exception"] = type(error).__name__
            data = b""
        if not data:
            self.result["connection_eof"] = True
            self.websocket_eof()
            return
        for event in self.http.receive_data(data):
            if isinstance(event, h2.events.RemoteSettingsChanged):
                setting = event.changed_settings.get(h2.settings.SettingCodes.ENABLE_CONNECT_PROTOCOL)
                if setting is not None:
                    self.result["settings_received"].append(setting.new_value)
            elif isinstance(event, h2.events.ResponseReceived):
                assert event.stream_id == 1
                headers = dict(event.headers)
                self.result["http_status"] = int(headers[":status"])
                self.result["response_headers"] = list(event.headers)
                if self.result["http_status"] == 200:
                    self.codec = Protocol(CLIENT, state=OPEN, max_size=65536)
            elif isinstance(event, h2.events.DataReceived):
                assert event.stream_id == 1 and self.codec is not None
                self.codec.receive_data(event.data)
                assert self.codec.parser_exc is None
                self.frames.extend(self.codec.events_received())
                self.http.acknowledge_received_data(event.flow_controlled_length, 1)
            elif isinstance(event, h2.events.StreamEnded):
                assert event.stream_id == 1
                self.result["end_stream_received"] = True
                self.websocket_eof()
            elif isinstance(event, h2.events.StreamReset):
                assert event.stream_id == 1
                self.result["stream_reset"] = int(event.error_code)
                self.websocket_eof()
            elif isinstance(event, h2.events.ConnectionTerminated):
                self.result["goaway"] = int(event.error_code)
                self.websocket_eof()
        if self.codec is not None and not self.ended():
            await self.flush_frames()
        elif not self.ended():
            await self.flush()

    async def open(self, authority, path, authentication):
        self.http.initiate_connection()
        await self.flush()
        while 1 not in self.result["settings_received"]:
            assert not self.ended(), "connection ended before ENABLE_CONNECT_PROTOCOL=1"
            await self.receive()
        self.result["enable_connect_observed_before_request"] = True
        headers = [(":method", "CONNECT"), (":protocol", "websocket"),
                   (":scheme", "https"), (":authority", authority), (":path", path),
                   ("sec-websocket-version", "13"), *authentication]
        self.result["request_header_names"] = [name for name, _ in headers]
        self.http.send_headers(1, headers, end_stream=False)
        await self.flush()
        while not self.result["http_status"] and not self.ended():
            await self.receive()
        assert self.result["http_status"], "H2 ended without response headers"

    async def frame(self, opcode):
        while True:
            while self.frames:
                frame = self.frames.popleft()
                if frame.opcode == OP_PING:
                    continue  # Protocol already queued the genuine automatic pong.
                assert frame.opcode == opcode, (frame.opcode.name, opcode.name)
                return frame
            assert not self.ended(), "WS stream ended before the expected frame"
            await self.receive()

    async def normal(self):
        self.codec.send_text(settings["text"].encode())
        await self.flush_frames()
        received = await self.frame(OP_TEXT)
        assert received.fin and received.data.decode() == settings["text"]
        self.result["messages"].append(message(received.data.decode()))
        binary = base64.b64decode(settings["binary"])
        self.codec.send_binary(binary)
        await self.flush_frames()
        received = await self.frame(OP_BINARY)
        assert received.fin and received.data == binary
        self.result["messages"].append(message(bytes(received.data)))
        self.codec.send_text(settings["fragments"][0].encode(), fin=False)
        await self.flush_frames()
        self.codec.send_ping(settings["ping"].encode())
        await self.flush_frames()
        assert (await self.frame(OP_PONG)).data == settings["ping"].encode()
        self.result["fragment_ping_pong"] = True
        remaining = settings["fragments"][1:]
        for index, fragment in enumerate(remaining):
            self.codec.send_continuation(fragment.encode(), fin=index == len(remaining) - 1)
            await self.flush_frames()
        received = await self.frame(OP_TEXT)
        assert received.fin and received.data.decode() == "".join(settings["fragments"])
        self.result["messages"].append(message(received.data.decode()))
        self.codec.send_close(1000, "fixture complete")
        await self.flush_frames()
        closed = Close.parse((await self.frame(OP_CLOSE)).data)
        self.result["close_received"] = closed.code
        assert closed.code == 1000
        self.http.end_stream(1)
        await self.flush()
        self.result["end_stream_sent_after_close"] = True
        while not self.ended():
            await self.receive()
        assert self.result["end_stream_received"] and self.result["stream_reset"] is None
        assert self.result["close_code"] == 1000

    async def stream(self):
        self.codec.send_text(b"first")
        await self.flush_frames()
        received = await self.frame(OP_TEXT)
        assert received.fin and received.data == b"first"
        self.result["messages"].append(message("first"))
        self.result["first_received"] = True
        Path(settings["marker"]).write_text("first")
        while not self.ended():
            await self.receive()
            while self.frames:
                frame = self.frames.popleft()
                assert frame.opcode in (OP_CLOSE, OP_PING, OP_PONG), "unexpected post-lock message"
                if frame.opcode == OP_CLOSE:
                    self.result["close_received"] = Close.parse(frame.data).code
        assert self.result["closed"] and self.result["close_code"] != 1000

class H2ConnectTLS:
    # Small independent MemoryBIO client carried by one ordinary H2 CONNECT.
    def __init__(self, reader, writer, result):
        self.reader, self.writer, self.result = reader, writer, result
        self.http = h2.connection.H2Connection(
            config=h2.config.H2Configuration(client_side=True, header_encoding="utf-8"))
        self.incoming, self.outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        self.tls = None
        self.eof = False
        self.result.update(outer_end_stream_received=False, outer_stream_reset=None,
                           outer_connection_eof=False, outer_goaway=None,
                           outer_end_stream_sent=False)

    async def flush(self):
        data = self.http.data_to_send()
        if data:
            self.writer.write(data)
            await self.writer.drain()

    async def receive(self):
        data = await self.reader.read(16384)
        if not data:
            self.result["outer_connection_eof"] = True
        else:
            for event in self.http.receive_data(data):
                if isinstance(event, h2.events.ResponseReceived):
                    assert event.stream_id == 1
                    self.result["http_connect"] = int(dict(event.headers)[":status"])
                elif isinstance(event, h2.events.DataReceived):
                    assert event.stream_id == 1 and self.result["http_connect"] == 200
                    self.incoming.write(event.data)
                    assert self.incoming.pending <= 131072, "owned TLS input exceeds its bound"
                    self.http.acknowledge_received_data(event.flow_controlled_length, 1)
                elif isinstance(event, h2.events.StreamEnded):
                    self.result["outer_end_stream_received"] = True
                elif isinstance(event, h2.events.StreamReset):
                    self.result["outer_stream_reset"] = int(event.error_code)
                elif isinstance(event, h2.events.ConnectionTerminated):
                    self.result["outer_goaway"] = int(event.error_code)
        ended = (self.result["outer_end_stream_received"]
                 or self.result["outer_stream_reset"] is not None
                 or self.result["outer_goaway"] is not None
                 or self.result["outer_connection_eof"])
        if ended and not self.eof:
            self.incoming.write_eof()
            self.eof = True
        if not ended:
            await self.flush()

    async def open(self, authority, authorization):
        self.http.initiate_connection()
        headers = [(":method", "CONNECT"), (":authority", authority),
                   ("proxy-authorization", authorization)]
        self.result["outer_connect_header_names"] = [name for name, _ in headers]
        self.http.send_headers(1, headers, end_stream=False)
        await self.flush()
        while self.result["http_connect"] is None:
            assert not self.eof, "outer H2 CONNECT ended without response headers"
            await self.receive()

    async def drain(self):
        assert self.outgoing.pending <= 131072, "owned TLS output exceeds its bound"
        data = self.outgoing.read()
        while data:
            available = min(self.http.local_flow_control_window(1),
                            self.http.max_outbound_frame_size, len(data))
            if not available:
                assert not self.eof, "outer CONNECT closed during TLS write"
                await self.receive()
                continue
            self.http.send_data(1, data[:available])
            data = data[available:]
            await self.flush()

    async def handshake(self):
        self.tls = trust("h2").wrap_bio(
            self.incoming, self.outgoing, server_hostname=settings["host"])
        while True:
            try:
                self.tls.do_handshake()
                await self.drain()
                assert self.tls.selected_alpn_protocol() == "h2"
                self.result["inner_tls_engine"] = "ssl.SSLObject with MemoryBIO"
                return
            except ssl.SSLWantReadError:
                await self.drain()
                await self.receive()

    def write(self, data):
        assert self.tls.write(data) == len(data)

    async def read(self, size=16384):
        while True:
            try:
                data = self.tls.read(size)
                await self.drain()
                return data
            except ssl.SSLWantReadError:
                await self.drain()
                await self.receive()
            except ssl.SSLZeroReturnError:
                return b""

    async def close(self):
        try:
            self.tls.unwrap()
        except ssl.SSLWantReadError:
            pass  # Flush close_notify before ending the ordinary CONNECT stream.
        await self.drain()
        if self.result["outer_stream_reset"] is None:
            self.http.end_stream(1)
            await self.flush()
            self.result["outer_end_stream_sent"] = True

async def h2_entry(result):
    reader, writer = None, None
    nested = None
    try:
        if result["entry"] in ("inner-h2", "outer-h2-inner-h2"):
            outer_alpn = "h2" if result["entry"] == "outer-h2-inner-h2" else "http/1.1"
            reader, writer = await asyncio.open_connection(
                proxy.hostname, proxy.port, ssl=trust(outer_alpn), server_hostname=proxy.hostname)
            result["outer_alpn"] = writer.get_extra_info("ssl_object").selected_alpn_protocol()
            assert result["outer_alpn"] == outer_alpn
            authorization = "Basic " + base64.b64encode(
                (unquote(proxy.username) + ":" + unquote(proxy.password)).encode()).decode()
            authority = settings["host"] + ":" + str(settings["port"])
            if outer_alpn == "h2":
                nested = H2ConnectTLS(reader, writer, result)
                await nested.open(authority, authorization)
                if result["http_connect"] != 200:
                    result["rejection_stage"] = "HTTPS proxy HTTP/2 CONNECT"
                    return
                await nested.handshake()
                client_reader = client_writer = nested
                tls = nested.tls
            else:
                writer.write(("CONNECT " + authority + " HTTP/1.1\r\nHost: " + authority
                              + "\r\nProxy-Authorization: " + authorization + "\r\n\r\n").encode())
                await writer.drain()
                response = await reader.readuntil(b"\r\n\r\n")
                first = response.split(b"\r\n", 1)[0].split(b" ", 2)
                assert first[0] == b"HTTP/1.1"
                result["http_connect"] = int(first[1])
                if result["http_connect"] != 200:
                    result["rejection_stage"] = "HTTPS proxy HTTP/1.1 CONNECT"
                    return
                await writer.start_tls(trust("h2"), server_hostname=settings["host"], ssl_handshake_timeout=3)
                client_reader, client_writer = reader, writer
                tls = writer.get_extra_info("ssl_object")
            path = settings["path"] + "?case=" + result["kind"]
            authentication = []  # Authority is inherited from the ordinary CONNECT.
        else:
            reader, writer = await asyncio.open_connection(
                gateway.hostname, gateway.port, ssl=trust("h2"), server_hostname=gateway.hostname)
            client_reader, client_writer = reader, writer
            tls = writer.get_extra_info("ssl_object")
            authority = gateway.netloc
            path = gateway.path + settings["path"].lstrip("/") + "?case=" + result["kind"]
            authentication = [(name.lower(), value) for name, value in route["headers"].items()]
        result["alpn"] = tls.selected_alpn_protocol()
        result["tls_version"] = tls.version()
        assert result["alpn"] == "h2"
        client = H2WebSocket(client_reader, client_writer, result)
        await client.open(authority, path, authentication)
        if result["http_status"] != 200:
            result["rejection_stage"] = "gateway H2 extended CONNECT" if result["entry"] == "gateway-h2" else "inspected H2 extended CONNECT"
            return
        assert result["kind"] != "stale", "stale RFC 8441 request was accepted"
        headers = {name.lower(): value for name, value in result["response_headers"]}
        assert not {"connection", "upgrade", "sec-websocket-accept", "sec-websocket-key"} & headers.keys()
        if result["kind"] == "stream":
            await client.stream()
        else:
            await client.normal()
    finally:
        if nested is not None and nested.tls is not None:
            try:
                async with asyncio.timeout(1):
                    await nested.close()
            except (ConnectionError, ssl.SSLError, TimeoutError) as error:
                result["inner_tls_close_exception"] = type(error).__name__
        if writer is not None:
            writer.close()
            try:
                async with asyncio.timeout(1):
                    await writer.wait_closed()
            except (ConnectionError, ssl.SSLError, TimeoutError) as error:
                result["transport_close_exception"] = type(error).__name__

async def run(selected, operation):
    result = initial(selected, operation)
    async with asyncio.timeout(8):
        if selected == "gateway-h1":
            await gateway_h1(result)
        else:
            await h2_entry(result)
    return result

async def main():
    if entry in ("all", "stale"):
        operation = "stale" if entry == "stale" else "normal"
        return {"client": "four real WebSocket entries", "uid": os.getuid(),
                "results": [await run(selected, operation) for selected in entries]}
    assert kind != "stream" or entry == "gateway-h2"
    return await run(entry, kind)

print(json.dumps(asyncio.run(main())))
"""


def websocket_entries_client_source(port, *, host="api.test"):
    """Generate the same four native entry clients for Docker and owned TUI use."""
    return _CLIENT.replace(
        "__CLIENT_SETTINGS__",
        repr(
            {
                "port": port,
                "host": host,
                "path": WEBSOCKET_PATH,
                "marker": STREAM_MARKER,
                "text": TEXT,
                "binary": base64.b64encode(BINARY).decode(),
                "fragments": FRAGMENTS,
                "ping": PING.decode(),
            }
        ),
    )


def copy_websocket_entries_packages(project):
    """Reuse the existing pure-Python-only package import and hashing helpers."""
    return {"websockets": copy_websocket_package(project), **copy_h2_packages(project)}


@asynccontextmanager
async def entries_upstream(base, report):
    def handler_factory(peer, default_handler):
        handle = websocket_handler_factory(peer, default_handler)

        async def observed(request):
            before = len(peer.websocket_requests)
            try:
                return await handle(request)
            finally:
                if len(peer.websocket_requests) > before:
                    record = peer.websocket_requests[before]
                    record["header_names"] = sorted(name.lower() for name in request.headers)
                    record["host"] = request.headers.get("Host")
                    record["authorization_header_count"] = len(
                        request.headers.getall("Authorization", [])
                    )

        return observed

    async with gateway_upstream(base, report, handler_factory=handler_factory) as peer:
        project = base / "project"
        report["websocket_entries_upstream_authority"] = f"api.test:{peer.port}"
        source = websocket_entries_client_source(peer.port)
        (project / "websocket_entries_client.py").write_text(source)
        report["websocket_entries_client_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        report["websocket_entries_packages"] = copy_websocket_entries_packages(project)
        (project / "gateway_client.py").write_text(
            "import os, sys\nfrom pathlib import Path\n"
            "if sys.argv[1] == 'stale':\n"
            "    os.execv(sys.executable, [sys.executable, "
            "str(Path(__file__).with_name('websocket_entries_client.py')), 'stale'])\n"
            + GATEWAY_CLIENT
        )
        try:
            yield peer
        finally:
            report["websocket_entries_upstream_requests"] = peer.websocket_requests


async def verify_websocket_entries(
    *, base, workspace, report, client, run_as=None, evidence_output=None
):
    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/docker_websocket_entries_checks.py",
        "scripts/docker_websocket_checks.py",
        "scripts/docker_trailers_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in ("gateway", "proxy", "http2_server", "websocket", "egress", "control")
        ],
    )
    report["websocket_entries_runtime"] = {
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("websockets", "h2", "hpack", "hyperframe")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "scope": "H1 gateway WSS; RFC 8441 on H2 gateway and inside ordinary HTTPS H1/H2 CONNECT; four normal exchanges, one live H2 gateway revoke, four stale entry refusals, shared owned gateway policy and cleanup",
    }
    report["websocket_entries_normal"] = []
    before_stale = []

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    @asynccontextmanager
    async def probe(runtime, peer, container, environment):
        for entry in ENTRIES:
            argv = ["python3", "websocket_entries_client.py", entry]
            result = await runtime.execute_owned_argv(argv, timeout=10)
            assert result.exit_code == 0, (result.exit_code, result.stderr.decode())
            value = json.loads(result.stdout)
            report["websocket_entries_normal"].append({"argv": argv, **value})
            persist()
            assert value["http_status"] == (101 if entry == "gateway-h1" else 200)
            assert value["uid"] == (1000 if run_as else 0)
            assert value["fragment_ping_pong"] and value["closed"] and value["close_code"] == 1000
            async with asyncio.timeout(3):
                await peer.websocket_closed["normal"].wait()
        assert len(peer.websocket_requests) == len(ENTRIES)

        command = [
            "python3",
            "/workspace/repo/websocket_entries_client.py",
            "gateway-h2",
            "stream",
        ]
        running = asyncio.create_task(
            run_sync_owned(
                container.exec_run,
                command,
                user=run_as or "0",
                environment=environment,
                workdir="/workspace/repo",
                demux=True,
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
                            ("H2 WS exited before first message", result.exit_code, result.output)
                        )
                    await asyncio.sleep(0.05)
            report["websocket_entries_stream"] = {
                "observer": "raw Docker SDK exec with captured RUN environment; command admission only is bypassed",
                "command": command,
                "marker_command": marker_command,
                "first_received_before_lock": True,
                "retries": 0,
            }
            persist()
            yield
        finally:
            result = await await_owned_task(running)
            stdout, stderr = (part or b"" for part in result.output)
            report.setdefault("websocket_entries_stream", {})["process_output"] = {
                "exit_code": result.exit_code,
                "stdout_bytes": len(stdout),
                "stderr_bytes": len(stderr),
                "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
            }
            assert result.exit_code == 0, stderr
            value = json.loads(stdout)
            report["websocket_entries_stream"]["result"] = value
            persist()
            assert value["uid"] == (1000 if run_as else 0)
            assert value["http_status"] == 200 and value["first_received"] and value["closed"]
            assert value["messages"] == [{"type": "text", "data": "first"}]
            assert value["close_code"] != 1000
            async with asyncio.timeout(3):
                await peer.websocket_closed["stream"].wait()
            assert len(peer.websocket_requests) == len(ENTRIES) + 1
            assert all(item["closed"] for item in peer.websocket_requests)
            before_stale.append(len(peer.websocket_requests))

    def stale(result):
        assert result["uid"] == (1000 if run_as else 0)
        assert [value["entry"] for value in result["results"]] == list(ENTRIES)
        for value in result["results"]:
            if value["entry"] in ("inner-h2", "outer-h2-inner-h2"):
                assert value["http_connect"] == 407 and value["http_status"] == 0
                assert value["rejection_stage"] == (
                    "HTTPS proxy HTTP/1.1 CONNECT"
                    if value["entry"] == "inner-h2"
                    else "HTTPS proxy HTTP/2 CONNECT"
                )
                if value["entry"] == "outer-h2-inner-h2":
                    assert value["outer_alpn"] == "h2"
                    assert value["outer_connect_header_names"] == [
                        ":method",
                        ":authority",
                        "proxy-authorization",
                    ]
            else:
                assert value["http_status"] == 401 and value["http_connect"] is None
            assert value["messages"] == []

    try:
        await verify_gateway(
            base=base,
            workspace=workspace,
            report=report,
            client=client,
            run_as=run_as,
            evidence_output=evidence_output,
            upstream_factory=entries_upstream,
            revocation_probe=probe,
            stale_validator=stale,
            rule_methods=("GET", "POST", "CONNECT"),
        )
        observed = [
            *report["websocket_entries_normal"],
            report["websocket_entries_stream"]["result"],
            *report["gateway_revocation"]["result"]["results"],
        ]
        for value in observed:
            assert value["uid"] == (1000 if run_as else 0)
            assert value["connection_attempts"] == 1 and not value["automatic_reconnect"]
            assert value["pure_python_masking"]
            assert value["client_sha256"] == report["websocket_entries_client_sha256"]
            for name, package in value["packages"].items():
                copied = report["websocket_entries_packages"][name]
                assert package["version"] == copied["version"]
                assert package["sha256"] == copied["source_sha256"][name + "/__init__.py"]
            if value["entry"] != "gateway-h1" and value["http_status"]:
                assert value["alpn"] == "h2"
                assert value["enable_connect_observed_before_request"]
                assert 1 in value["settings_received"]
                assert "proxy-authorization" not in value["request_header_names"]
        requests = report["websocket_entries_upstream_requests"]
        assert len(requests) == before_stale[0] == len(ENTRIES) + 1
        expected = [
            {"type": "text", "data": TEXT},
            {"type": "binary", "base64": base64.b64encode(BINARY).decode()},
            {"type": "text", "data": "".join(FRAGMENTS)},
        ]
        for received, value in zip(requests[:-1], report["websocket_entries_normal"], strict=True):
            assert received["messages"] == value["messages"] == expected
            assert received["pings"] == [] and received["pongs"] == [SERVER_PING.decode()]
            assert received["close_received"] == received["close_code"] == 1000
            assert received["close_reason"] == "fixture complete"
            if value["entry"] != "gateway-h1":
                assert value["sent_masked_frames"] > 0
                assert value["end_stream_sent_after_close"] and value["end_stream_received"]
                assert value["stream_reset"] is None
            if value["entry"] == "inner-h2":
                assert value["http_connect"] == 200 and value["outer_alpn"] == "http/1.1"
            elif value["entry"] == "outer-h2-inner-h2":
                assert value["http_connect"] == 200 and value["outer_alpn"] == "h2"
                assert value["inner_tls_engine"] == "ssl.SSLObject with MemoryBIO"
                assert value["outer_connect_header_names"] == [
                    ":method",
                    ":authority",
                    "proxy-authorization",
                ]
                assert value["outer_end_stream_sent"]
                assert "inner_tls_close_exception" not in value
        assert requests[-1]["messages"] == [{"type": "text", "data": "first"}]
        assert requests[-1]["transport_closing"] and requests[-1]["close_code"] != 1000
        for index, received in enumerate(requests):
            assert received["method"] == "GET" and received["http_status"] == 101
            assert received["host"] == report["websocket_entries_upstream_authority"]
            assert received["path"] == WEBSOCKET_PATH + (
                "?case=normal" if index < len(ENTRIES) else "?case=stream"
            )
            assert received["authenticated"] and received["authorization_header_count"] == 1
            assert not received["gateway_auth_forwarded"] and not received["proxy_auth_forwarded"]
            assert not any(name.startswith("x-koder-") for name in received["header_names"])
            assert received["tls_version"] and received["alpn"] is None
        terminal = [
            event
            for event in report["gateway_audit"]
            if event["scope"] == "forced-proxy-websocket"
            and event["result"] in ("success", "unknown")
        ]
        assert len(terminal) == len(ENTRIES) + 1
        assert len({event["operation_id"] for event in terminal}) == len(terminal)
        assert sum(event["result"] == "unknown" for event in terminal) == 1
        assert sorted(event["method"] for event in terminal) == [
            "CONNECT",
            "CONNECT",
            "CONNECT",
            "CONNECT",
            "GET",
        ]
        assert all(event["credential_id"] == "gateway-auth" for event in terminal)
        assert all(report["gateway_listener_cleanup"].values())
        report["websocket_entries_observed"] = {
            "entry_statuses": {
                value["entry"]: value["http_status"] for value in report["websocket_entries_normal"]
            },
            "unknown_terminal_count": 1,
            "unknown_terminal_reason": next(
                event["reason"] for event in terminal if event["result"] == "unknown"
            ),
            "upstream_request_count": len(requests),
            "stale_upstream_effects": len(requests) - before_stale[0],
            "request_replays": 0,
            "both_active_endpoints_closed": requests[-1]["closed"]
            and report["websocket_entries_stream"]["result"]["closed"],
        }
        report["checks"].append(
            "Four real guest WebSocket entries complete text/binary/fragmented text and ping/pong with normal close: H1 gateway returns 101; H2 gateway and inner H2 carried by ordinary HTTPS H1/H2 CONNECT return 200 after observed SETTINGS_ENABLE_CONNECT_PROTOCOL=1; an active H2 gateway closes both peers on lock with exactly one unknown terminal and no replay; all four stale entries get actual HTTP rejection without another upstream effect"
        )
    finally:
        persist()
