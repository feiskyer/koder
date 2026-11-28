"""Bounded forward proxy and HTTP/1.1 or HTTP/2 CONNECT inspection inside Koder.

The proxy adapts protocols only. EgressGate owns destination policy, pinned
upstream TLS, credential injection and audit. No system trust store is changed.
"""

from __future__ import annotations

import asyncio
import ipaddress
import math
import os
import shutil
import ssl
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from weakref import WeakSet

import h11
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from koder_agent.utils.async_tasks import await_owned_task

from .config import normalize_host
from .control import Admission, WorkspaceControl
from .websocket import WebSocketError

GATEWAY_AUTH_HEADER = "x-koder-gateway-authorization"


class ProxyError(Exception):
    def __init__(self, status: int, reason: str):
        self.status = status
        self.reason = reason
        super().__init__(reason)


class ProxyCloseError(RuntimeError):
    pass


_HOP_HEADERS = {
    "connection",
    "proxy-connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "expect",
}


def _host(value: str) -> str:
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return normalize_host(value)


def _authority(value: str, *, default_port: int | None) -> tuple[str, int]:
    if any(character in value for character in "/\\?#@%") or value != value.strip():
        raise ProxyError(400, "invalid proxy authority")
    try:
        parsed = urlsplit("//" + value)
        if parsed.hostname is None or parsed.username is not None:
            raise ValueError
        host = _host(parsed.hostname)
        port = parsed.port if parsed.port is not None else default_port
        if port is None or not 1 <= port <= 65535:
            raise ValueError
    except (TypeError, ValueError):
        raise ProxyError(400, "invalid proxy authority") from None
    return host, port


def _url_authority(host: str, port: int, scheme: str) -> str:
    name = f"[{host}]" if ":" in host else host
    default = 443 if scheme == "https" else 80
    return name if port == default else f"{name}:{port}"


class _PrefixedReader:
    """Return the one consumed classification byte before the original stream."""

    def __init__(self, reader, prefix):
        self.reader, self.prefix = reader, prefix

    async def read(self, n=-1):
        if n < 0:
            prefix, self.prefix = self.prefix, b""
            return prefix + await self.reader.read(n)
        if self.prefix and n:
            result, self.prefix = self.prefix[:n], self.prefix[n:]
            return result
        return await self.reader.read(n)

    async def readexactly(self, n):
        result = bytearray()
        while len(result) < n:
            chunk = await self.read(n - len(result))
            if not chunk:
                raise asyncio.IncompleteReadError(bytes(result), n)
            result.extend(chunk)
        return bytes(result)


class _RuntimeCA:
    """Private runtime keys; only ca_certificate is suitable for compute."""

    def __init__(self, directory: Path, *, maximum_hosts: int):
        self.directory = directory
        self.maximum_hosts = maximum_hosts
        self.contexts: OrderedDict[tuple[str, tuple[str, ...]], ssl.SSLContext] = OrderedDict()
        self.key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.now(timezone.utc)
        # Authority still ends with the process and phase credentials. Avoid an
        # unrelated 24-hour transport deadline for a continuously active session.
        self.expires = now + timedelta(days=3650)
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Koder runtime proxy CA")])
        self.certificate = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(subject)
            .public_key(self.key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(self.expires)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(self.key.public_key()), critical=False
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(self.key.public_key()),
                critical=False,
            )
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=True,
                    crl_sign=True,
                    encipher_only=None,
                    decipher_only=None,
                ),
                critical=True,
            )
            .sign(self.key, hashes.SHA256())
        )
        self.ca_certificate = directory / "ca.pem"
        self._write_private(
            self.ca_certificate, self.certificate.public_bytes(serialization.Encoding.PEM)
        )

    @staticmethod
    def _write_private(path: Path, value: bytes) -> None:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)

    def context(self, host: str, *, alpn_protocols=("http/1.1",)) -> ssl.SSLContext:
        cache_key = (host, alpn_protocols)
        if cache_key in self.contexts:
            self.contexts.move_to_end(cache_key)
            return self.contexts[cache_key]
        if len(self.contexts) >= self.maximum_hosts:
            self.contexts.popitem(last=False)
        key = ec.generate_private_key(ec.SECP256R1())
        try:
            san = x509.IPAddress(ipaddress.ip_address(host))
        except ValueError:
            san = x509.DNSName(host)
        now = datetime.now(timezone.utc)
        certificate = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host[:64])]))
            .issuer_name(self.certificate.subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(self.expires)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(self.key.public_key()),
                critical=False,
            )
            .add_extension(x509.SubjectAlternativeName([san]), critical=False)
            .add_extension(
                x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
            )
            .sign(self.key, hashes.SHA256())
        )
        # Filenames reveal no requested hostname and never contain a business secret.
        number = len(self.contexts)
        certificate_path, key_path = (
            self.directory / f"leaf-{number}.pem",
            self.directory / f"key-{number}.pem",
        )
        self._write_private(certificate_path, certificate.public_bytes(serialization.Encoding.PEM))
        self._write_private(
            key_path,
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ),
        )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.set_alpn_protocols(list(alpn_protocols))
        try:
            context.load_cert_chain(certificate_path, key_path)
        finally:
            certificate_path.unlink(missing_ok=True)
            key_path.unlink(missing_ok=True)

        def check_name(_socket, server_name, _context):
            if server_name is not None:
                try:
                    if _host(server_name) != host:
                        return ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME
                except ValueError:
                    return ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME
            return None

        context.set_servername_callback(check_name)
        self.contexts[cache_key] = context
        return context


@dataclass
class _Connection:
    task: asyncio.Task
    owner: WorkspaceControl | None = None
    admission: Admission | None = None
    protocol: h11.Connection | None = None


class ProxyServer:
    """A process-owned proxy with no unauthenticated relay mode.

    HTTP/1.1 requests use a fresh client connection. CONNECT either inspects
    HTTP or uses the explicitly authorized selective TLS path. The default bind
    stays loopback. Explicit non-loopback routes require outer TLS and an
    advertised address; backend reachability is checked before workspace use.
    """

    _outer_alpn_protocols = ("http/1.1",)

    def __init__(
        self,
        gate,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        tls: bool = False,
        advertised_host: str | None = None,
        dual_loopback: bool = False,
        maximum_connections: int = 64,
        header_bytes: int = 16384,
        header_count: int = 100,
        body_bytes: int = 8 * 1024 * 1024,
        response_bytes: int = 8 * 1024 * 1024,
        request_timeout: float = 30,
        handshake_timeout: float = 10,
        connection_timeout: float = 300,
        close_timeout: float = 5,
        maximum_certificates: int = 128,
        transport: str = "direct",
    ):
        try:
            address = ipaddress.ip_address(host)
            if address.is_multicast or (
                not address.is_loopback and (not tls or advertised_host is None)
            ):
                raise ValueError
        except ValueError:
            raise ValueError(
                "proxy listener requires literal loopback or explicit TLS routing"
            ) from None
        advertised_host = _host(advertised_host) if advertised_host is not None else host
        if not tls and advertised_host != host:
            raise ValueError("advertising a non-loopback proxy path requires TLS")
        if dual_loopback and (not tls or host != "127.0.0.1" or advertised_host != host):
            raise ValueError("paired loopback listeners require TLS and canonical IPv4 advertising")
        bounds = (
            maximum_connections,
            header_bytes,
            header_count,
            body_bytes,
            response_bytes,
            request_timeout,
            handshake_timeout,
            connection_timeout,
            close_timeout,
            maximum_certificates,
        )
        if (
            type(port) is not int
            or not 0 <= port <= 65535
            or any(
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                for value in bounds
            )
            or any(
                type(value) is not int
                for value in (
                    maximum_connections,
                    header_bytes,
                    header_count,
                    body_bytes,
                    response_bytes,
                    maximum_certificates,
                )
            )
        ):
            raise ValueError("invalid proxy resource limits")
        self.gate, self.host, self.port = gate, host, port
        self.tls, self.advertised_host = tls, advertised_host
        self.dual_loopback = dual_loopback
        self.maximum_connections = maximum_connections
        self.header_bytes, self.header_count, self.body_bytes = (
            header_bytes,
            header_count,
            body_bytes,
        )
        self.response_bytes = response_bytes
        self.request_timeout, self.handshake_timeout = request_timeout, handshake_timeout
        self.connection_timeout, self.close_timeout = connection_timeout, close_timeout
        self.maximum_certificates = maximum_certificates
        self.transport = transport
        self._server: asyncio.Server | None = None
        self._extra_servers: list[asyncio.Server] = []
        self._ca: _RuntimeCA | None = None
        self._outer_tls: ssl.SSLContext | None = None
        self._directory: Path | None = None
        self._connections: dict[asyncio.StreamWriter, _Connection] = {}
        self._h2_active_streams = 0
        self._owners: WeakSet[WorkspaceControl] = WeakSet()
        self._start_task: asyncio.Task[str] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def ca_certificate(self) -> Path:
        if self._ca is None:
            raise RuntimeError("proxy has not started")
        return self._ca.ca_certificate

    async def start(self) -> str:
        if self._closed:
            raise RuntimeError("proxy is closed")
        if self._start_task is None:
            self._start_task = asyncio.create_task(self._start(), name="sandbox-proxy-start")
        return await asyncio.shield(self._start_task)

    async def _start(self) -> str:
        self._directory = Path(tempfile.mkdtemp(prefix="koder-proxy-"))
        try:
            self._ca = _RuntimeCA(self._directory, maximum_hosts=self.maximum_certificates)
            if self.tls:
                self._outer_tls = self._ca.context(
                    self.advertised_host, alpn_protocols=self._outer_alpn_protocols
                )
            self._server = await asyncio.start_server(
                self._accept,
                self.host,
                self.port,
                limit=self.header_bytes,
                backlog=self.maximum_connections,
            )
            port = self._server.sockets[0].getsockname()[1]
            if self.dual_loopback:
                self._extra_servers.append(
                    await asyncio.start_server(
                        self._accept,
                        "::1",
                        port,
                        limit=self.header_bytes,
                        backlog=self.maximum_connections,
                    )
                )
            scheme = "https" if self.tls else "http"
            return f"{scheme}://{_url_authority(self.advertised_host, port, scheme)}"
        except BaseException:
            listeners = self._close_listeners()
            tasks = []
            for writer, connection in tuple(self._connections.items()):
                writer.transport.abort()
                connection.task.cancel()
                tasks.append(connection.task)
            if tasks:
                async with asyncio.timeout(self.close_timeout):
                    await asyncio.gather(*tasks, return_exceptions=True)
            async with asyncio.timeout(self.close_timeout):
                await asyncio.gather(*(server.wait_closed() for server in listeners))
            shutil.rmtree(self._directory)
            self._directory = None
            self._ca = None
            raise

    def _close_listeners(self):
        servers = ([self._server] if self._server is not None else []) + self._extra_servers
        for server in servers:
            server.close()
        return servers

    def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._closed or len(self._connections) >= self.maximum_connections:
            writer.close()
            return
        if self._outer_tls is not None:
            # Hold early ClientHello bytes until start_tls owns the transport.
            writer.transport.pause_reading()
        task = asyncio.create_task(self._serve(reader, writer), name="sandbox-proxy-client")
        self._connections[writer] = _Connection(task)

    def _bind(self, writer, owner: WorkspaceControl, admission: Admission) -> None:
        connection = self._connections[writer]
        if connection.owner is not None and (
            connection.owner is not owner or connection.admission != admission
        ):
            raise ProxyError(403, "connection belongs to another workspace admission")
        connection.owner, connection.admission = owner, admission
        if owner not in self._owners:
            self._owners.add(owner)
            owner.add_revoker(lambda: self.revoke(owner))

    def revoke(self, owner: WorkspaceControl) -> None:
        """Close sockets synchronously before a new phase can issue credentials."""
        for writer, connection in tuple(self._connections.items()):
            if connection.owner is owner:
                writer.transport.abort()
                connection.task.cancel()

    async def _serve(self, reader, writer) -> None:
        protocol = h11.Connection(h11.SERVER, max_incomplete_event_size=self.header_bytes)
        self._connections[writer].protocol = protocol
        try:
            async with asyncio.timeout(self.connection_timeout):
                if self._outer_tls is not None:
                    await writer.start_tls(
                        self._outer_tls, ssl_handshake_timeout=self.handshake_timeout
                    )
                await self._handle(reader, writer, protocol)
        except asyncio.CancelledError:
            raise
        except ProxyError as exc:
            await self._error(writer, self._connections[writer].protocol, exc.status, exc.reason)
        except TimeoutError:
            await self._error(
                writer, self._connections[writer].protocol, 408, "proxy request deadline exceeded"
            )
        except (h11.RemoteProtocolError, UnicodeError, ValueError, WebSocketError):
            await self._error(
                writer, self._connections[writer].protocol, 400, "invalid HTTP/1.1 proxy request"
            )
        except (PermissionError,):
            await self._error(
                writer, self._connections[writer].protocol, 403, "proxy request denied"
            )
        except (ConnectionError, ssl.SSLError, OSError):
            pass
        except Exception:
            await self._error(
                writer, self._connections[writer].protocol, 502, "proxy upstream request failed"
            )
        finally:
            if self._closed or asyncio.current_task().cancelling():
                # Abort owns socket termination; a cancelled connection need
                # not wait for the peer's graceful TLS shutdown waiter.
                writer.transport.abort()
            else:
                if not writer.is_closing():
                    writer.close()
                try:
                    async with asyncio.timeout(self.close_timeout):
                        await writer.wait_closed()
                except (Exception, asyncio.CancelledError):
                    writer.transport.abort()
            self._connections.pop(writer, None)

    async def _event(self, reader, protocol):
        while True:
            event = protocol.next_event()
            if event is h11.NEED_DATA:
                protocol.receive_data(await reader.read(min(self.header_bytes, 16384)))
                continue
            return event

    async def _head(self, reader, protocol) -> h11.Request:
        async with asyncio.timeout(self.request_timeout):
            event = await self._event(reader, protocol)
        if not isinstance(event, h11.Request) or event.http_version != b"1.1":
            raise ProxyError(400, "proxy requires an HTTP/1.1 request")
        size = len(event.target) + len(event.method) + 16
        size += sum(len(name) + len(value) + 4 for name, value in event.headers)
        if size > self.header_bytes or len(event.headers) > self.header_count:
            raise ProxyError(431, "proxy request headers exceed their limit")
        return event

    @classmethod
    def _headers(cls, request, *, allow_websocket=False) -> dict[str, str]:
        return cls._request_headers(
            (
                (name.decode("ascii").lower(), value.decode("latin-1"))
                for name, value in request.headers
            ),
            allow_websocket=allow_websocket,
        )

    @staticmethod
    def _request_headers(items, *, join_cookie=False, allow_websocket=False) -> dict[str, str]:
        headers = {}
        for name, value in items:
            if name in headers:
                if join_cookie and name == "cookie":
                    headers[name] += "; " + value
                    continue
                raise ProxyError(400, "duplicate proxy request header")
            headers[name] = value
        if "upgrade" in headers or "upgrade" in {
            name.strip().lower() for name in headers.get("connection", "").split(",")
        }:
            if not allow_websocket or headers.get("upgrade", "").lower() != "websocket":
                raise ProxyError(501, "HTTP upgrade is unsupported")
        if headers.get("expect", "").lower() not in {"", "100-continue"}:
            raise ProxyError(417, "unsupported proxy expectation")
        return headers

    async def _body(self, reader, writer, protocol, headers):
        if headers.get("expect", "").lower() == "100-continue":
            writer.write(protocol.send(h11.InformationalResponse(status_code=100, headers=[])))
            await writer.drain()
        data = bytearray()
        async with asyncio.timeout(self.request_timeout):
            while True:
                event = await self._event(reader, protocol)
                if isinstance(event, h11.EndOfMessage):
                    trailers = tuple(
                        (name.decode("ascii"), value.decode("latin-1"))
                        for name, value in event.headers
                    )
                    if (
                        len(headers) + len(trailers) > self.header_count
                        or sum(
                            len(name) + len(value) + 4
                            for name, value in (*headers.items(), *trailers)
                        )
                        > self.header_bytes
                    ):
                        raise ProxyError(431, "proxy trailers exceed header limits")
                    return bytes(data), trailers
                if not isinstance(event, h11.Data):
                    raise ProxyError(400, "incomplete proxy request")
                if len(data) + len(event.data) > self.body_bytes:
                    raise ProxyError(413, "proxy request body exceeds its limit")
                data.extend(event.data)

    @staticmethod
    def _forward_headers(headers):
        removed = _HOP_HEADERS | {
            name.strip().lower() for name in headers.get("connection", "").split(",")
        }
        return tuple(
            (name, value)
            for name, value in headers.items()
            if (name not in removed and name != "content-length")
            or (name == "te" and value.strip().lower() == "trailers")
        )

    async def _handle(self, reader, writer, protocol):
        request = await self._head(reader, protocol)
        headers = self._headers(request, allow_websocket=self.tls and request.method != b"CONNECT")
        return await self._handle_request(reader, writer, protocol, request, headers)

    def _proxy_identity(self, headers):
        if GATEWAY_AUTH_HEADER in headers:
            raise ProxyError(400, "forward proxy does not accept gateway authentication")
        authorization = headers.get("proxy-authorization")
        if authorization is None:
            raise ProxyError(407, "proxy authentication required")
        try:
            owner, admission = self.gate.authorize_proxy(authorization)
        except (PermissionError, ValueError):
            raise ProxyError(407, "proxy authentication rejected") from None
        return owner, admission, authorization

    async def _handle_request(self, reader, writer, protocol, request, headers):
        owner, admission, authorization = self._proxy_identity(headers)
        self._bind(writer, owner, admission)
        target = request.target.decode("ascii")
        websocket = headers.get("upgrade", "").lower() == "websocket"
        if request.method == b"CONNECT":
            host, port = _authority(target, default_port=None)
            if _authority(headers.get("host", ""), default_port=port) != (host, port):
                raise ProxyError(400, "CONNECT authority does not match Host")
            if headers.get("transfer-encoding") or headers.get("content-length", "0") != "0":
                raise ProxyError(400, "CONNECT request body is unsupported")
            connect_body, connect_trailers = await self._body(reader, writer, protocol, headers)
            if connect_body or connect_trailers:
                raise ProxyError(400, "CONNECT request body is unsupported")
            if protocol.trailing_data[0]:
                raise ProxyError(400, "early CONNECT protocol data is unsupported")
            owner.recheck(admission)
            authority = target
            schemes, opaque, connect_grants = await self._connect_policy(
                owner, authority, admission
            )
            writer.write(protocol.send(h11.Response(status_code=200, headers=[])))
            await writer.drain()
            return await self._serve_connect_payload(
                reader,
                writer,
                owner,
                admission,
                authorization,
                authority,
                host,
                port,
                schemes,
                opaque,
                native_tls=True,
                connect_grants=connect_grants,
            )
        else:
            parsed = urlsplit(target)
            if websocket and parsed.scheme in {"ws", "wss"}:
                parsed = parsed._replace(scheme="http" if parsed.scheme == "ws" else "https")
                target = parsed.geturl()
            if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.fragment:
                raise ProxyError(400, "proxy requires an absolute HTTP URL")
            default = 443 if parsed.scheme == "https" else 80
            destination = _authority(parsed.netloc, default_port=default)
            if _authority(headers.get("host", ""), default_port=default) != destination:
                raise ProxyError(400, "request Host does not match URL")
        body, trailers = await self._body(reader, writer, protocol, headers)
        if protocol.trailing_data[0] and not websocket:
            raise ProxyError(400, "proxy request pipelining is unsupported")
        owner.recheck(admission)
        from .egress import RequestIntent

        intent = RequestIntent(
            url=target,
            method=request.method.decode("ascii"),
            headers=tuple(headers.items()) if websocket else self._forward_headers(headers),
            body=body,
            admission=admission,
            via_proxy=True,
            trailers=trailers,
            transport=self.transport,
        )
        if websocket:
            await self._respond_websocket(
                reader, writer, owner, intent, initial_bytes=protocol.trailing_data[0]
            )
        else:
            await self._respond_http1(reader, writer, protocol, owner, intent)
        return protocol

    async def _connect_policy(self, owner, authority, admission):
        owner.recheck(admission)
        has_authorize = hasattr(self.gate, "authorize_connect")
        if has_authorize:
            schemes, connect_grants = await self.gate.authorize_connect(
                owner, authority, admission, transport=self.transport
            )
        else:
            schemes, connect_grants = self.gate.connect_schemes(owner, authority, admission), ()
        opaque = (
            "https" in schemes
            and not connect_grants
            and owner.plan.config.network.tls_inspection == "selective"
            and self.gate.can_tunnel(owner, authority, admission)
        )
        validate_kwargs = (
            {"extra": connect_grants, "transport": self.transport} if has_authorize else {}
        )
        if schemes == ("http",):
            if not self.tls:
                raise ProxyError(403, "plaintext origin requires a TLS proxy transport")
            await self.gate.validate_connect(
                owner,
                authority,
                admission=admission,
                scheme="http",
                **validate_kwargs,
            )
        elif len(schemes) == 1 and not opaque:
            await self.gate.validate_connect(
                owner,
                authority,
                admission=admission,
                **validate_kwargs,
            )
        owner.recheck(admission)
        return schemes, opaque, connect_grants

    async def _serve_connect_payload(
        self,
        reader,
        writer,
        owner,
        admission,
        authorization,
        authority,
        host,
        port,
        schemes,
        opaque,
        *,
        native_tls=False,
        connect_grants=(),
    ):
        from .tls_stream import open_tls_stream

        prefixed = len(schemes) > 1
        scheme = schemes[0]
        if prefixed:
            async with asyncio.timeout(self.handshake_timeout):
                first = await reader.readexactly(1)
            if first not in {b"G", b"\x16"}:
                raise ProxyError(400, "CONNECT payload requires WebSocket GET or TLS")
            scheme = "http" if first == b"G" else "https"
            reader = _PrefixedReader(reader, first)
            if scheme == "http" or not opaque:
                validate_kwargs = (
                    {"extra": connect_grants, "transport": self.transport}
                    if hasattr(self.gate, "authorize_connect")
                    else {}
                )
                await self.gate.validate_connect(
                    owner,
                    authority,
                    admission=admission,
                    scheme=scheme,
                    **validate_kwargs,
                )
        if scheme == "http":
            if not self.tls:
                raise ProxyError(403, "plaintext origin requires a TLS proxy transport")
            return await self._serve_inspected_tunnel(
                reader,
                writer,
                owner,
                admission,
                authorization,
                host,
                port,
                scheme="http",
                cancel_on_eof=native_tls,
                connect_grants=connect_grants,
            )
        if opaque:
            return await self._relay_selective(reader, writer, owner, admission, authority, host)
        assert self._ca is not None
        context = self._ca.context(host, alpn_protocols=("h2", "http/1.1"))
        if native_tls and not prefixed:
            await writer.start_tls(context, ssl_handshake_timeout=self.handshake_timeout)
            owner.recheck(admission)
            return await self._serve_inspected_tunnel(
                reader,
                writer,
                owner,
                admission,
                authorization,
                host,
                port,
                connect_grants=connect_grants,
            )
        async with open_tls_stream(
            reader,
            writer,
            context,
            handshake_timeout=self.handshake_timeout,
            check=lambda: owner.recheck(admission),
            max_buffer_bytes=max(self.body_bytes, self.response_bytes) + self.header_bytes + 65536,
        ) as tls:
            return await self._serve_inspected_tunnel(
                tls,
                tls,
                owner,
                admission,
                authorization,
                host,
                port,
                cancel_on_eof=native_tls,
                connect_grants=connect_grants,
            )

    async def _relay_selective(self, reader, writer, owner, admission, authority, host):
        from .tls_hello import ClientHelloError, read_client_hello

        try:
            try:
                async with asyncio.timeout(self.handshake_timeout):
                    hello = await read_client_hello(reader)
            except (ClientHelloError, TimeoutError):
                writer.close()
                await self.gate.record_tunnel_denial(
                    owner,
                    authority,
                    admission,
                    "invalid_client_hello",
                    transport=self.transport,
                )
                return
            if hello.server_name != host:
                writer.close()
                await self.gate.record_tunnel_denial(
                    owner, authority, admission, "sni_mismatch", transport=self.transport
                )
                return
            owner.recheck(admission)
            await self.gate.relay_tunnel(
                owner,
                authority,
                reader,
                writer,
                hello.wire_bytes,
                admission=admission,
                max_request_bytes=self.body_bytes,
                max_response_bytes=self.response_bytes,
                transport=self.transport,
            )
        finally:
            if not writer.is_closing():
                writer.close()

    async def _serve_inspected_tunnel(
        self,
        reader,
        writer,
        owner,
        admission,
        authorization,
        host,
        port,
        *,
        cancel_on_eof=True,
        scheme="https",
        connect_grants=(),
    ):
        from .egress import RequestIntent

        owner.recheck(admission)
        if (
            scheme == "https"
            and writer.get_extra_info("ssl_object").selected_alpn_protocol() == "h2"
        ):
            return await self._serve_h2_tunnel(
                reader,
                writer,
                owner,
                admission,
                authorization,
                host,
                port,
                connect_grants=connect_grants,
            )
        protocol = h11.Connection(h11.SERVER, max_incomplete_event_size=self.header_bytes)
        upgraded = False

        async def error(status, reason):
            if not upgraded:
                await self._error(writer, protocol, status, reason)

        try:
            request = await self._head(reader, protocol)
            headers = self._headers(request, allow_websocket=True)
            if scheme == "http" and headers.get("upgrade", "").lower() != "websocket":
                raise ProxyError(501, "plaintext CONNECT requires a WebSocket Upgrade")
            target = self._tunneled_target(
                request.method.decode("ascii"),
                request.target.decode("ascii"),
                headers,
                owner,
                admission,
                authorization,
                host,
                port,
                scheme=scheme,
            )
            body, trailers = await self._body(reader, writer, protocol, headers)
            if headers.get("upgrade", "").lower() == "websocket":
                intent = RequestIntent(
                    request.method.decode("ascii"),
                    target,
                    tuple(headers.items()),
                    body,
                    admission=admission,
                    via_proxy=True,
                    trailers=trailers,
                    transport=self.transport,
                    extra_rules=connect_grants,
                )
                async with self.gate.websocket(
                    owner,
                    intent,
                    writer,
                    max_request_bytes=self.body_bytes,
                    max_response_bytes=self.response_bytes,
                    max_header_bytes=self.header_bytes,
                ) as response:
                    upgraded = True
                    await response.relay(reader, writer, initial_bytes=protocol.trailing_data[0])
                return
            if protocol.trailing_data[0]:
                raise ProxyError(400, "proxy request pipelining is unsupported")
            intent = RequestIntent(
                request.method.decode("ascii"),
                target,
                self._forward_headers(headers),
                body,
                admission=admission,
                via_proxy=True,
                trailers=trailers,
                transport=self.transport,
                extra_rules=connect_grants,
            )
            await self._respond_http1(
                reader, writer, protocol, owner, intent, cancel_on_eof=cancel_on_eof
            )
        except asyncio.CancelledError:
            raise
        except ProxyError as exc:
            await error(exc.status, exc.reason)
        except TimeoutError:
            await error(408, "proxy request deadline exceeded")
        except (h11.RemoteProtocolError, UnicodeError, ValueError, WebSocketError):
            await error(400, "invalid HTTP/1.1 proxy request")
        except PermissionError:
            await error(403, "proxy request denied")
        except (ConnectionError, OSError):
            pass
        except Exception:
            await error(502, "proxy upstream request failed")

    async def _respond_http1(
        self, reader, writer, protocol, owner, intent, *, transform_headers=None, cancel_on_eof=True
    ):
        watcher = None
        try:
            owner.recheck(intent.admission)
            async with self.gate.stream(owner, intent) as response:
                headers = (
                    response.headers
                    if transform_headers is None
                    else transform_headers(response.headers)
                )
                if (
                    response.is_sse
                    and intent.method != "HEAD"
                    and response.status not in {204, 304}
                ):
                    watcher = self._watch_client_disconnect(
                        reader, asyncio.current_task(), cancel_on_eof=cancel_on_eof
                    )
                body = await self._relay_response(
                    reader,
                    writer,
                    protocol,
                    response,
                    owner,
                    intent.admission,
                    headers=headers,
                    head=intent.method == "HEAD",
                )
                self._response_headers(response.status, [*headers, *response.trailers])
                if response.trailers and (intent.method == "HEAD" or response.status in {204, 304}):
                    raise ProxyError(502, "HTTP/1.1 cannot frame trailers for this response")
            owner.recheck(intent.admission)
            if body is None:
                await self._finish_stream(writer, protocol, response)
            else:
                await self._response(
                    writer,
                    protocol,
                    response.status,
                    headers,
                    body,
                    head=intent.method == "HEAD",
                    trailers=response.trailers,
                    deadline=response.deadline,
                )
        finally:
            if watcher is not None:
                watcher.cancel()
                await await_owned_task(asyncio.gather(watcher, return_exceptions=True))

    async def _respond_websocket(
        self,
        reader,
        writer,
        owner,
        intent,
        *,
        initial_bytes=b"",
        extended_connect=False,
        send_headers=None,
        transform_headers=None,
    ):
        async with self.gate.websocket(
            owner,
            intent,
            writer,
            max_request_bytes=self.body_bytes,
            max_response_bytes=self.response_bytes,
            max_header_bytes=self.header_bytes,
            extended_connect=extended_connect,
        ) as response:
            if transform_headers is not None:
                response.headers = transform_headers(response.headers)
            connection = self._connections.get(writer)
            if connection is not None:
                connection.protocol = None
            await response.relay(
                reader, writer, initial_bytes=initial_bytes, send_headers=send_headers
            )

    def _tunneled_target(
        self,
        method,
        target,
        headers,
        owner,
        admission,
        authorization,
        host,
        port,
        *,
        extended_connect=False,
        scheme="https",
    ):
        if GATEWAY_AUTH_HEADER in headers:
            raise ProxyError(400, "forward proxy does not accept gateway authentication")
        if (
            (method == "CONNECT" and not extended_connect)
            or not target.startswith("/")
            or target.startswith("//")
        ):
            raise ProxyError(400, "invalid tunneled request target")
        if _authority(headers.get("host", ""), default_port=443 if scheme == "https" else 80) != (
            host,
            port,
        ):
            raise ProxyError(403, "tunneled Host does not match CONNECT")
        if "proxy-authorization" in headers and headers["proxy-authorization"] != authorization:
            raise ProxyError(407, "tunneled proxy authentication mismatch")
        # Inner requests inherit the authenticated CONNECT identity.
        checked_owner, checked_admission = self.gate.authorize_proxy(authorization)
        if checked_owner is not owner or checked_admission != admission:
            raise ProxyError(407, "proxy authority changed")
        owner.recheck(admission)
        return f"{scheme}://{_url_authority(host, port, scheme)}{target}"

    def _split_http2_headers(self, values):
        pseudo, ordinary = {}, []
        regular_seen = False
        for name, value in values:
            if name != name.lower():
                raise ProxyError(400, "uppercase HTTP/2 header")
            if name.startswith(":"):
                if regular_seen or name in pseudo:
                    raise ProxyError(400, "invalid HTTP/2 pseudo headers")
                pseudo[name] = value
            else:
                regular_seen = True
                ordinary.append((name, value))
        headers = self._request_headers(ordinary, join_cookie=True)
        if set(headers) & {
            "connection",
            "proxy-connection",
            "keep-alive",
            "transfer-encoding",
            "upgrade",
        }:
            raise ProxyError(400, "HTTP/2 connection header is forbidden")
        if "te" in headers and headers["te"].lower() != "trailers":
            raise ProxyError(400, "HTTP/2 TE must be trailers")
        return pseudo, headers

    def _http2_request_headers(self, values, *, schemes=("https",)):
        pseudo, headers = self._split_http2_headers(values)
        if set(pseudo) != {":method", ":scheme", ":authority", ":path"}:
            raise ProxyError(400, "invalid HTTP/2 pseudo headers")
        if pseudo[":scheme"] not in schemes:
            raise ProxyError(400, "HTTP/2 endpoint does not support this scheme")
        default_port = 443 if pseudo[":scheme"] == "https" else 80
        authority = _authority(pseudo[":authority"], default_port=default_port)
        if (
            "host" in headers
            and _authority(headers["host"], default_port=default_port) != authority
        ):
            raise ProxyError(400, "HTTP/2 Host does not match authority")
        headers.setdefault("host", pseudo[":authority"])
        return pseudo[":method"], pseudo[":path"], headers

    def _prepare_h2_forward(self, writer, values):
        from .egress import RequestIntent

        method, path, headers = self._http2_request_headers(values, schemes=("http", "https"))
        if method == "CONNECT" or not path.startswith("/") or path.startswith("//"):
            raise ProxyError(400, "HTTP/2 forward proxy requires an origin-form path")
        owner, admission, _ = self._proxy_identity(headers)
        self._bind(writer, owner, admission)
        scheme = dict(values)[":scheme"]
        host, port = _authority(headers["host"], default_port=443 if scheme == "https" else 80)
        intent = RequestIntent(
            method,
            f"{scheme}://{_url_authority(host, port, scheme)}{path}",
            self._forward_headers(headers),
            admission=admission,
            via_proxy=True,
            transport=self.transport,
        )
        return self._reserve_h2_stream(self._h2_response_handler(owner, intent))

    def _http2_websocket_headers(self, values):
        pseudo, _ = self._split_http2_headers(values)
        if (
            set(pseudo) != {":method", ":scheme", ":authority", ":path", ":protocol"}
            or pseudo[":method"] != "CONNECT"
            or pseudo[":protocol"] != "websocket"
        ):
            raise ProxyError(400, "invalid WebSocket extended CONNECT")
        return self._http2_request_headers(
            tuple((name, value) for name, value in values if name != ":protocol")
        )

    def _h2_websocket_handler(self, owner, intent, *, transform_headers=None):
        from .http2_server import Http2StreamError, Http2TunnelHandler

        async def handle(channel, responder):
            async def send_headers(status, headers, *, deadline):
                await responder.send_headers(
                    status, self._response_headers(status, headers, http2=True), deadline=deadline
                )

            try:
                await self._respond_websocket(
                    channel,
                    channel,
                    owner,
                    intent,
                    extended_connect=True,
                    send_headers=send_headers,
                    transform_headers=transform_headers,
                )
            except ProxyError as exc:
                raise self._http2_error(exc) from None
            except WebSocketError:
                raise Http2StreamError(400, "invalid WebSocket request") from None
            except PermissionError:
                raise Http2StreamError(403, "WebSocket request denied") from None
            except TimeoutError:
                raise Http2StreamError(504, "WebSocket deadline exceeded") from None

        maximum = max(self.body_bytes, self.response_bytes) + self.header_bytes + 65536
        return Http2TunnelHandler(handle, maximum)

    @staticmethod
    def _http2_error(error):
        from .http2_server import Http2StreamError

        headers = (
            (("proxy-authenticate", 'Basic realm="Koder sandbox"'),) if error.status == 407 else ()
        )
        return Http2StreamError(error.status, error.reason, headers=headers)

    def _prepare_h2_connect(self, writer, values):
        from .http2_server import Http2StreamError, Http2TunnelHandler

        pseudo, headers = self._split_http2_headers(values)
        if set(pseudo) != {":method", ":authority"} or pseudo[":method"] != "CONNECT":
            raise ProxyError(400, "CONNECT requires only method and authority pseudo headers")
        if "content-length" in headers:
            raise ProxyError(400, "CONNECT does not carry an HTTP request body length")
        owner, admission, authorization = self._proxy_identity(headers)
        host, port = _authority(pseudo[":authority"], default_port=None)
        if "host" in headers and _authority(headers["host"], default_port=port) != (host, port):
            raise ProxyError(400, "CONNECT authority does not match Host")
        self._bind(writer, owner, admission)
        authority = pseudo[":authority"]
        maximum = max(self.body_bytes, self.response_bytes) + self.header_bytes + 65536

        async def connect(channel, responder):
            try:
                schemes, opaque, connect_grants = await self._connect_policy(
                    owner, authority, admission
                )
                await responder.send_headers(
                    200,
                    (),
                    deadline=asyncio.get_running_loop().time() + self.handshake_timeout,
                )
                await self._serve_connect_payload(
                    channel,
                    channel,
                    owner,
                    admission,
                    authorization,
                    authority,
                    host,
                    port,
                    schemes,
                    opaque,
                    connect_grants=connect_grants,
                )
            except ProxyError as exc:
                raise self._http2_error(exc) from None
            except PermissionError:
                raise Http2StreamError(403, "CONNECT request denied") from None
            except TimeoutError:
                raise Http2StreamError(504, "CONNECT deadline exceeded") from None
            except (ConnectionError, OSError):
                raise Http2StreamError(502, "CONNECT transport failed") from None
            finally:
                channel.close()
                try:
                    async with asyncio.timeout(self.close_timeout):
                        await channel.wait_closed()
                except (ConnectionError, OSError, TimeoutError):
                    pass

        return self._reserve_h2_stream(Http2TunnelHandler(connect, maximum))

    def _reserve_h2_stream(self, handler):
        if self._h2_active_streams >= self.maximum_connections:
            raise ProxyError(503, "proxy stream capacity exceeded")
        self._h2_active_streams += 1

        def release():
            self._h2_active_streams -= 1

        return handler, release

    def _h2_response_handler(self, owner, intent, *, transform_headers=None):
        from .egress import EgressRequestError
        from .http2_server import Http2StreamError

        async def handle(body, trailers, responder):
            request = replace(intent, body=body, trailers=trailers)
            try:
                owner.recheck(intent.admission)
                async with self.gate.stream(owner, request) as response:
                    headers = (
                        response.headers
                        if transform_headers is None
                        else transform_headers(response.headers)
                    )
                    defer_headers = response.headers_end_stream
                    if not defer_headers:
                        await responder.send_headers(
                            response.status,
                            self._response_headers(response.status, headers, http2=True),
                            deadline=response.deadline,
                        )
                    received = 0
                    async for chunk in response.body:
                        received += len(chunk)
                        if received > self.response_bytes:
                            raise ProxyError(502, "proxy response exceeds its limit")
                        owner.recheck(intent.admission)
                        if intent.method != "HEAD":
                            await responder.send_data(chunk, deadline=response.deadline)
                    owner.recheck(intent.admission)
                    self._response_headers(
                        response.status, [*headers, *response.trailers], http2=True
                    )
                # Gate commits the result before the client sees END_STREAM.
                owner.recheck(intent.admission)
                if defer_headers:
                    await responder.send_headers(
                        response.status,
                        self._response_headers(response.status, headers, http2=True),
                        deadline=response.deadline,
                        end_stream=not response.trailers,
                    )
                if not defer_headers or response.trailers:
                    await responder.end_stream(
                        deadline=response.deadline, trailers=response.trailers
                    )
            except ProxyError as exc:
                raise self._http2_error(exc) from None
            except PermissionError:
                raise Http2StreamError(403, "proxy request denied") from None
            except TimeoutError:
                raise Http2StreamError(504, "proxy request deadline exceeded") from None
            except (EgressRequestError, ConnectionError, OSError):
                raise Http2StreamError(502, "proxy upstream request failed") from None

        return handle

    async def _serve_h2_tunnel(
        self,
        reader,
        writer,
        owner,
        admission,
        authorization,
        host,
        port,
        *,
        connect_grants=(),
    ):
        from .egress import RequestIntent
        from .http2_server import serve_http2

        remaining_grants = connect_grants

        def check():
            owner.recheck(admission)

        def prepare(_identifier, values):
            nonlocal remaining_grants
            try:
                websocket = any(name == ":protocol" for name, _ in values)
                method, path, headers = (
                    self._http2_websocket_headers(values)
                    if websocket
                    else self._http2_request_headers(values)
                )
                target = self._tunneled_target(
                    method,
                    path,
                    headers,
                    owner,
                    admission,
                    authorization,
                    host,
                    port,
                    extended_connect=websocket,
                )
                # One-shot CONNECT grants authorize only the first tunneled request.
                stream_grants = remaining_grants
                remaining_grants = ()
                intent = RequestIntent(
                    method,
                    target,
                    tuple(headers.items()) if websocket else self._forward_headers(headers),
                    admission=admission,
                    via_proxy=True,
                    transport=self.transport,
                    extra_rules=stream_grants,
                )
                return self._reserve_h2_stream(
                    self._h2_websocket_handler(owner, intent)
                    if websocket
                    else self._h2_response_handler(owner, intent)
                )
            except ProxyError as exc:
                raise self._http2_error(exc) from None

        await serve_http2(
            reader,
            writer,
            on_headers=prepare,
            check=check,
            max_streams=self.maximum_connections,
            header_bytes=self.header_bytes,
            header_count=self.header_count,
            body_bytes=self.body_bytes,
            body_timeout=self.request_timeout,
            enable_connect_protocol=True,
        )

    def _response_headers(self, status, headers, *, length=None, proxy_error=False, http2=False):
        items = list(headers.items()) if isinstance(headers, dict) else list(headers)
        normalized = {name.lower(): value for name, value in items}
        if status == 101:
            raise ProxyError(501, "HTTP upgrade is unsupported")
        removed = _HOP_HEADERS | {
            name.strip().lower() for name in normalized.get("connection", "").split(",")
        }
        if proxy_error:
            removed.discard("proxy-authenticate")
        output = [
            (name.encode("ascii"), value.encode("latin-1"))
            for name, value in items
            if name.lower() not in removed and name.lower() != "content-length"
        ]
        if length is not None:
            if not length.isascii() or not length.isdecimal():
                raise ProxyError(502, "invalid upstream content length")
            output.append((b"content-length", length.encode()))
        if not http2:
            output.append((b"connection", b"close"))
        extra_count, extra_bytes = (1, len(str(status)) + 7 + 32) if http2 else (0, 0)
        if (
            len(output) + extra_count > self.header_count
            or sum(len(name) + len(value) + (32 if http2 else 4) for name, value in output)
            + extra_bytes
            > self.header_bytes
        ):
            raise ProxyError(502, "proxy response headers exceed their limit")
        if http2:
            return [
                (name.decode("ascii").lower(), value.decode("latin-1")) for name, value in output
            ]
        return output

    async def _relay_response(
        self, reader, writer, protocol, response, owner, admission, *, headers=None, head=False
    ):
        headers = response.headers if headers is None else headers
        streaming = response.is_sse and not head and response.status not in {204, 304}
        body = bytearray()
        received = 0
        # The upstream timer alone cannot interrupt a stalled downstream drain.
        async with asyncio.timeout_at(response.deadline):
            if streaming:
                output = self._response_headers(response.status, headers)
                owner.recheck(admission)
                writer.write(
                    protocol.send(h11.Response(status_code=response.status, headers=output))
                )
                await writer.drain()
            async for chunk in response.body:
                received += len(chunk)
                if received > self.response_bytes:
                    raise ProxyError(502, "proxy response exceeds its limit")
                owner.recheck(admission)
                if streaming:
                    writer.write(protocol.send(h11.Data(data=chunk)))
                    await writer.drain()
                else:
                    body.extend(chunk)
            owner.recheck(admission)
            if streaming:
                return None
        return bytes(body)

    @staticmethod
    def _watch_client_disconnect(reader, request_task, *, cancel_on_eof=True):
        async def watch():
            try:
                data = await reader.read(1)
                # H2 END_STREAM half-closes input; RST is owned by its driver.
                if not data and not cancel_on_eof:
                    return
            except OSError:
                pass
            if not request_task.done() and not request_task.cancelling():
                request_task.cancel()

        return asyncio.create_task(watch(), name="sandbox-proxy-disconnect")

    @staticmethod
    async def _finish_stream(writer, protocol, response):
        async with asyncio.timeout_at(response.deadline):
            if (
                response.deadline is not None
                and asyncio.get_running_loop().time() >= response.deadline
            ):
                raise TimeoutError("proxy response deadline expired")
            writer.write(
                protocol.send(
                    h11.EndOfMessage(
                        headers=[
                            (name.encode("ascii"), value.encode("latin-1"))
                            for name, value in response.trailers
                        ]
                    )
                )
            )
            await writer.drain()

    async def _response(
        self,
        writer,
        protocol,
        status,
        headers,
        body,
        *,
        head=False,
        proxy_error=False,
        trailers=(),
        deadline=None,
    ):
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("proxy response deadline exceeded")
        items = list(headers.items()) if isinstance(headers, dict) else list(headers)
        normalized = {name.lower(): value for name, value in items}
        if trailers and (head or status in {204, 304}):
            raise ProxyError(502, "HTTP/1.1 cannot frame trailers for this response")
        length = (
            None if trailers else normalized.get("content-length", "0") if head else str(len(body))
        )
        output = self._response_headers(status, items, length=length, proxy_error=proxy_error)
        if trailers:
            output.extend(
                [
                    (b"transfer-encoding", b"chunked"),
                    (b"trailer", ", ".join(name for name, _ in trailers).encode("ascii")),
                ]
            )
            if (
                len(output) > self.header_count
                or sum(len(name) + len(value) + 4 for name, value in output) > self.header_bytes
            ):
                raise ProxyError(502, "proxy response headers exceed their limit")
        writer.write(protocol.send(h11.Response(status_code=status, headers=output)))
        writer.write(protocol.send(h11.Data(data=b"" if head else body)))
        writer.write(
            protocol.send(
                h11.EndOfMessage(
                    headers=[
                        (name.encode("ascii"), value.encode("latin-1")) for name, value in trailers
                    ]
                )
            )
        )
        async with asyncio.timeout_at(deadline):
            await writer.drain()

    async def _error(self, writer, protocol, status, reason):
        if protocol is None:
            return
        headers = {"content-type": "text/plain; charset=utf-8"}
        if status == 407:
            headers["proxy-authenticate"] = 'Basic realm="Koder sandbox"'
        try:
            async with asyncio.timeout(self.close_timeout):
                await self._response(
                    writer, protocol, status, headers, reason.encode(), proxy_error=True
                )
        except (Exception, asyncio.CancelledError):
            pass

    async def aclose(self) -> None:
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close(), name="sandbox-proxy-close")
        await await_owned_task(self._close_task)

    async def _close(self) -> None:
        if self._start_task is not None:
            try:
                await self._start_task
            except (Exception, asyncio.CancelledError):
                pass
        listeners = self._close_listeners()
        tasks = []
        for writer, connection in tuple(self._connections.items()):
            writer.transport.abort()
            connection.task.cancel()
            tasks.append(connection.task)
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=self.close_timeout)
            if pending:
                raise ProxyCloseError("proxy stopped listening but active requests did not close")
        async with asyncio.timeout(self.close_timeout):
            await asyncio.gather(*(server.wait_closed() for server in listeners))
        if self._directory is not None:
            shutil.rmtree(self._directory)
            self._directory = None
            self._ca = None
            self._outer_tls = None
        self._owners.clear()
