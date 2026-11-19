"""A disposable local HTTPS upstream for black-box sandbox conformance runs.

Each fixture creates its own EC P-256 root valid for 24 hours and a leaf for
its loopback address. Only the public root is written to disk, for one
EgressGate's upstream trust; it is never added to a system keychain. HTTP/1.1
and HTTP/2 are selected by ALPN; ``/ws-echo`` accepts an HTTP/1.1 WebSocket.
"""

from __future__ import annotations

import asyncio
import datetime
import ipaddress
import json
import os
import shutil
import ssl
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

import h11
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import ConnectionTerminated, DataReceived, RequestReceived, StreamEnded, StreamReset
from h2.exceptions import H2Error

OK_BODY = b"koder-conformance-ok\n"
FORBIDDEN_PATH = "/admin/secret"
# An event stream, so forwarding proxies deliver each tick instead of buffering.
SLOW_TICK = b"data: tick\n\n"
ROUTES = ("/ok", "/echo-auth", "/redirect-forbidden", "/slow-stream", "/ws-echo")


@dataclass(frozen=True)
class RecordedRequest:
    method: str
    path: str
    headers: tuple[tuple[str, str], ...] = field(repr=False)
    body: bytes = field(repr=False)
    protocol: str

    def header(self, name: str) -> str | None:
        name = name.lower()
        return next((value for key, value in self.headers if key.lower() == name), None)


@dataclass
class StreamRecord:
    """One ``/slow-stream`` response; ``closed`` is set when the peer goes away."""

    protocol: str
    opened_at: float
    ticks: int = 0
    closed_at: float | None = None
    closed: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    def close(self) -> None:
        if self.closed_at is None:
            self.closed_at = time.monotonic()
            self.closed.set()


def _certificates(host: str, validity: datetime.timedelta):
    now = datetime.datetime.now(datetime.UTC)
    root_key = ec.generate_private_key(ec.SECP256R1())
    root_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Koder conformance root")])
    root = (
        x509.CertificateBuilder()
        .subject_name(root_name)
        .issuer_name(root_name)
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + validity)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(root_key.public_key()), critical=False
        )
        .sign(root_key, hashes.SHA256())
    )
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)]))
        .issuer_name(root_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + validity)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address(host)), x509.DNSName("localhost")]
            ),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(root_key.public_key()),
            critical=False,
        )
        .sign(root_key, hashes.SHA256())
    )
    return root, leaf, leaf_key


class SyntheticUpstreamFixture:
    """Deterministic routes with a host-side request log.

    ``/ok`` answers a fixed body, ``/echo-auth`` deliberately echoes the received
    ``Authorization`` value in a header and the body, ``/redirect-forbidden``
    redirects to ``/admin/secret``, and ``/slow-stream`` sends a tick until the
    peer disconnects. Every request is recorded, including forbidden targets.
    """

    def __init__(
        self,
        directory: Path | None = None,
        *,
        host: str = "127.0.0.1",
        alpn: tuple[str, ...] = ("h2", "http/1.1"),
        validity: datetime.timedelta = datetime.timedelta(hours=24),
        slow_interval: float = 0.1,
        slow_ticks: int = 600,
    ):
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError("the conformance upstream binds loopback only")
        self.host, self.alpn, self.validity = host, tuple(alpn), validity
        self.slow_interval, self.slow_ticks = slow_interval, slow_ticks
        self._owned_directory = directory is None
        self.directory = Path(directory) if directory is not None else None
        self.requests: list[RecordedRequest] = []
        self.streams: list[StreamRecord] = []
        self.port: int | None = None
        self.ca_bundle: Path | None = None
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task] = set()

    @property
    def origin(self) -> str:
        if self.port is None:
            raise RuntimeError("upstream fixture has not started")
        return f"https://{self.host}:{self.port}"

    def url(self, path: str) -> str:
        return self.origin + path

    def requests_for(self, path: str) -> list[RecordedRequest]:
        return [request for request in self.requests if request.path.partition("?")[0] == path]

    def client_context(self) -> ssl.SSLContext:
        """Verify this fixture only; callers configure their own ALPN."""
        if self.ca_bundle is None:
            raise RuntimeError("upstream fixture has not started")
        return ssl.create_default_context(cafile=str(self.ca_bundle))

    async def __aenter__(self) -> SyntheticUpstreamFixture:
        await self.start()
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.aclose()

    async def start(self) -> None:
        if self._server is not None:
            return
        if self.directory is None:
            self.directory = Path(tempfile.mkdtemp(prefix="koder-conformance-upstream-"))
        self.directory.mkdir(parents=True, exist_ok=True)
        root, leaf, key = _certificates(self.host, self.validity)
        self.ca_bundle = self.directory / "conformance-root.pem"
        self.ca_bundle.write_bytes(root.public_bytes(serialization.Encoding.PEM))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.set_alpn_protocols(list(self.alpn))
        # The leaf key exists on disk only for the duration of load_cert_chain.
        material = Path(tempfile.mkdtemp(prefix="koder-conformance-leaf-"))
        try:
            certificate, private = material / "leaf.pem", material / "leaf.key"
            certificate.write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
            descriptor = os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(
                    key.private_bytes(
                        serialization.Encoding.PEM,
                        serialization.PrivateFormat.PKCS8,
                        serialization.NoEncryption(),
                    )
                )
            context.load_cert_chain(certificate, private)
        finally:
            shutil.rmtree(material, ignore_errors=True)
        self._server = await asyncio.start_server(self._accept, self.host, 0, ssl=context)
        self.port = self._server.sockets[0].getsockname()[1]

    async def aclose(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for task in tuple(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for stream in self.streams:
            stream.close()
        if self._owned_directory and self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)

    def _record(self, method, path, headers, body, protocol) -> RecordedRequest:
        request = RecordedRequest(method, path, tuple(headers), bytes(body), protocol)
        self.requests.append(request)
        return request

    @staticmethod
    def _route(request: RecordedRequest):
        path = request.path.partition("?")[0]
        if path == "/ok":
            return 200, [("content-type", "text/plain")], OK_BODY
        if path == "/echo-auth":
            value = request.header("authorization") or ""
            body = json.dumps({"authorization": value}).encode() + b"\n"
            return (
                200,
                [("content-type", "application/json"), ("x-echo-authorization", value)],
                body,
            )
        if path == "/redirect-forbidden":
            return 302, [("location", FORBIDDEN_PATH)], b"redirect\n"
        if path == FORBIDDEN_PATH:
            return 200, [("content-type", "text/plain")], b"forbidden-target-reached\n"
        return 404, [("content-type", "text/plain")], b"not found\n"

    def _accept(self, reader, writer) -> None:
        task = asyncio.create_task(self._connection(reader, writer), name="conformance-upstream")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _connection(self, reader, writer) -> None:
        try:
            tls = writer.get_extra_info("ssl_object")
            if tls is not None and tls.selected_alpn_protocol() == "h2":
                await self._serve_h2(reader, writer)
            else:
                await self._serve_h1(reader, writer)
        except (
            ConnectionError,
            ssl.SSLError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            h11.ProtocolError,
            H2Error,
        ):
            pass
        finally:
            writer.close()
            with suppress(ConnectionError, ssl.SSLError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), 1)

    async def _serve_h1(self, reader, writer) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        if b"\r\nupgrade: websocket" in head.lower():
            await self._serve_websocket(head, reader, writer)
            return
        protocol = h11.Connection(h11.SERVER)
        protocol.receive_data(head)
        request, body = None, bytearray()
        while True:
            event = protocol.next_event()
            if event is h11.NEED_DATA:
                protocol.receive_data(await reader.read(65536))
            elif isinstance(event, h11.Request):
                request = event
            elif isinstance(event, h11.Data):
                body += event.data
            elif isinstance(event, h11.EndOfMessage):
                break
            else:
                return
        recorded = self._record(
            request.method.decode(),
            request.target.decode(),
            ((name.decode(), value.decode("latin-1")) for name, value in request.headers),
            body,
            "HTTP/1.1",
        )
        if recorded.path.partition("?")[0] == "/slow-stream":
            await self._slow_h1(protocol, reader, writer)
            return
        status, headers, payload = self._route(recorded)
        writer.write(
            protocol.send(
                h11.Response(
                    status_code=status,
                    headers=[
                        *headers,
                        ("content-length", str(len(payload))),
                        ("connection", "close"),
                    ],
                )
            )
        )
        if recorded.method != "HEAD":
            writer.write(protocol.send(h11.Data(data=payload)))
        writer.write(protocol.send(h11.EndOfMessage()))
        await writer.drain()

    async def _slow_h1(self, protocol, reader, writer) -> None:
        stream = StreamRecord("HTTP/1.1", time.monotonic())
        self.streams.append(stream)
        try:
            writer.write(
                protocol.send(
                    h11.Response(
                        status_code=200,
                        headers=[
                            ("content-type", "text/event-stream"),
                            ("transfer-encoding", "chunked"),
                            ("connection", "close"),
                        ],
                    )
                )
            )
            while stream.ticks < self.slow_ticks:
                writer.write(protocol.send(h11.Data(data=SLOW_TICK)))
                await writer.drain()
                stream.ticks += 1
                with suppress(TimeoutError):
                    if not await asyncio.wait_for(reader.read(1), self.slow_interval):
                        return
            writer.write(protocol.send(h11.EndOfMessage()))
            await writer.drain()
        finally:
            stream.close()

    async def _serve_h2(self, reader, writer) -> None:
        connection = H2Connection(H2Configuration(client_side=False, header_encoding="utf-8"))
        connection.initiate_connection()
        writer.write(connection.data_to_send())
        await writer.drain()
        heads, bodies, slow = {}, {}, {}

        async def flush():
            data = connection.data_to_send()
            if data:
                writer.write(data)
                await writer.drain()

        async def tick(stream_id, record):
            try:
                while record.ticks < self.slow_ticks:
                    connection.send_data(stream_id, SLOW_TICK)
                    await flush()
                    record.ticks += 1
                    await asyncio.sleep(self.slow_interval)
                connection.end_stream(stream_id)
                await flush()
            except (H2Error, ConnectionError, ssl.SSLError):
                pass
            finally:
                record.close()

        try:
            while True:
                data = await reader.read(65536)
                if not data:
                    return
                for event in connection.receive_data(data):
                    if isinstance(event, RequestReceived):
                        heads[event.stream_id] = dict(event.headers)
                        bodies[event.stream_id] = bytearray()
                    elif isinstance(event, DataReceived):
                        bodies[event.stream_id] += event.data
                        connection.acknowledge_received_data(
                            event.flow_controlled_length, event.stream_id
                        )
                    elif isinstance(event, StreamEnded):
                        head = heads.pop(event.stream_id)
                        recorded = self._record(
                            head[":method"],
                            head[":path"],
                            ((k, v) for k, v in head.items() if not k.startswith(":")),
                            bodies.pop(event.stream_id),
                            "HTTP/2",
                        )
                        if recorded.path.partition("?")[0] == "/slow-stream":
                            connection.send_headers(
                                event.stream_id,
                                [(":status", "200"), ("content-type", "text/event-stream")],
                            )
                            record = StreamRecord("HTTP/2", time.monotonic())
                            self.streams.append(record)
                            slow[event.stream_id] = asyncio.create_task(
                                tick(event.stream_id, record)
                            )
                            continue
                        status, headers, payload = self._route(recorded)
                        connection.send_headers(
                            event.stream_id,
                            [
                                (":status", str(status)),
                                *headers,
                                ("content-length", str(len(payload))),
                            ],
                        )
                        connection.send_data(
                            event.stream_id,
                            b"" if recorded.method == "HEAD" else payload,
                            end_stream=True,
                        )
                    elif isinstance(event, StreamReset) and event.stream_id in slow:
                        slow.pop(event.stream_id).cancel()
                    elif isinstance(event, ConnectionTerminated):
                        return
                await flush()
        finally:
            for task in slow.values():
                task.cancel()
            await asyncio.gather(*slow.values(), return_exceptions=True)

    async def _serve_websocket(self, head, reader, writer) -> None:
        from websockets.frames import OP_BINARY, OP_CONT, OP_TEXT
        from websockets.http11 import Request
        from websockets.protocol import CLOSED
        from websockets.server import ServerProtocol

        protocol = ServerProtocol()
        protocol.receive_data(head)
        request = next(event for event in protocol.events_received() if isinstance(event, Request))
        self._record(
            "GET", request.path, tuple(request.headers.raw_items()), b"", "HTTP/1.1-websocket"
        )
        protocol.send_response(protocol.accept(request))
        while True:
            for data in protocol.data_to_send():
                if data:
                    writer.write(data)
            await writer.drain()
            if protocol.state is CLOSED:
                return
            data = await reader.read(65536)
            if data:
                protocol.receive_data(data)
            else:
                protocol.receive_eof()
            for frame in protocol.events_received():
                send = {
                    OP_TEXT: protocol.send_text,
                    OP_BINARY: protocol.send_binary,
                    OP_CONT: protocol.send_continuation,
                }.get(frame.opcode)
                if send is not None:
                    send(frame.data, fin=frame.fin)
            if not data:
                return
