"""Bounded, non-terminating inspection of the first TLS ClientHello.

This exposes only the plaintext SNI and offered ALPN protocols, not the
encrypted application protocol or authority. Callers own timeout, admission,
and connection lifetime checks before forwarding the unchanged wire bytes.
"""

from __future__ import annotations

import asyncio
import ipaddress
from dataclasses import dataclass

import idna


class ClientHelloError(ValueError):
    """The initial handshake cannot safely identify a supported TLS tunnel."""


@dataclass(frozen=True)
class ClientHello:
    wire_bytes: bytes
    server_name: str
    protocols: tuple[str, ...]


class _Fields:
    """Read exact TLS length-prefixed fields within one bounded message."""

    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def take(self, size: int) -> bytes:
        end = self.offset + size
        if end > len(self.data):
            raise ClientHelloError("truncated ClientHello field")
        value = self.data[self.offset : end]
        self.offset = end
        return value

    def number(self, size: int) -> int:
        return int.from_bytes(self.take(size), "big")

    def vector(self, size: int) -> bytes:
        return self.take(self.number(size))

    def finish(self) -> None:
        if self.offset != len(self.data):
            raise ClientHelloError("trailing bytes in ClientHello field")


def _server_name(data: bytes) -> str:
    # RFC 6066 section 3: one host_name, encoded as an ASCII DNS hostname.
    extension = _Fields(data)
    names = _Fields(extension.vector(2))
    extension.finish()
    if names.number(1) != 0:
        raise ClientHelloError("unsupported SNI name type")
    encoded = names.vector(2)
    if names.offset != len(names.data):
        raise ClientHelloError("SNI must contain exactly one host_name")
    try:
        hostname = encoded.decode("ascii").lower()
    except UnicodeDecodeError as exc:
        raise ClientHelloError("SNI must use ASCII DNS A-labels") from exc
    if not hostname or hostname.endswith("."):
        raise ClientHelloError("SNI requires a DNS hostname without a trailing dot")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise ClientHelloError("SNI cannot be an IP literal")
    try:
        # idna validates label lengths, LDH syntax, and A-label round trips.
        # ASCII was checked first; do not translate Unicode or resolve DNS.
        idna.encode(hostname, strict=True)
    except idna.IDNAError as exc:
        raise ClientHelloError("SNI is not a valid DNS hostname") from exc
    return hostname


def _protocols(data: bytes) -> tuple[str, ...]:
    # RFC 7301 section 3.1: exact, nonempty ProtocolNameList and names.
    extension = _Fields(data)
    names = _Fields(extension.vector(2))
    extension.finish()
    protocols = []
    while names.offset < len(names.data):
        protocol = names.vector(1)
        if not protocol:
            raise ClientHelloError("empty ALPN protocol")
        if protocol not in {b"http/1.1", b"h2"}:
            raise ClientHelloError("unsupported ALPN protocol")
        decoded = protocol.decode("ascii")
        if decoded in protocols:
            raise ClientHelloError("duplicate ALPN protocol")
        protocols.append(decoded)
    if not protocols:
        raise ClientHelloError("ALPN requires a nonempty protocol list")
    return tuple(protocols)


def _parse_hello(body: bytes, wire_bytes: bytes) -> ClientHello:
    # RFC 8446 sections 4.1.2 and 4.2. Unknown extensions remain opaque,
    # but every outer vector must be complete and each type must be unique.
    fields = _Fields(body)
    if fields.take(2) != b"\x03\x03":
        raise ClientHelloError("only TLS 1.2/1.3 ClientHello is supported")
    fields.take(32)  # random
    if len(fields.vector(1)) > 32:
        raise ClientHelloError("ClientHello session ID exceeds 32 bytes")
    ciphers = fields.vector(2)
    if not ciphers or len(ciphers) % 2:
        raise ClientHelloError("ClientHello cipher suites must be nonempty pairs")
    if fields.vector(1) != b"\0":
        raise ClientHelloError("ClientHello requires null compression only")
    if fields.offset == len(fields.data):
        raise ClientHelloError("ClientHello requires SNI and ALPN extensions")
    extensions = _Fields(fields.vector(2))
    fields.finish()
    seen = set()
    server_name = None
    protocols = None
    while extensions.offset < len(extensions.data):
        kind = extensions.number(2)
        data = extensions.vector(2)
        if kind in seen:
            raise ClientHelloError("duplicate ClientHello extension")
        seen.add(kind)
        if kind in {0xFE0D, 0xFFCE}:
            # RFC 9849 section 5, plus the former ESNI extension codepoint.
            raise ClientHelloError("ECH/ESNI ClientHello is unsupported")
        if kind == 42:
            raise ClientHelloError("TLS early_data is unsupported")
        if kind == 0:
            server_name = _server_name(data)
        elif kind == 16:
            protocols = _protocols(data)
    if server_name is None:
        raise ClientHelloError("ClientHello requires SNI")
    if protocols is None:
        raise ClientHelloError("ClientHello requires ALPN")
    return ClientHello(wire_bytes, server_name, protocols)


async def read_client_hello(reader: asyncio.StreamReader, *, max_bytes: int = 65536) -> ClientHello:
    """Read only complete records containing the first, unencrypted ClientHello.

    The byte budget includes all record headers. No oversized record payload
    is consumed, and no bytes after the ClientHello's final record are read.
    ALPN is an offer, not proof of a negotiated or inspected HTTP protocol.
    """
    if max_bytes < 9:
        raise ValueError("ClientHello byte budget is too small")
    wire = bytearray()
    handshake = bytearray()
    message_size = None
    try:
        while True:
            if len(wire) + 5 > max_bytes:
                raise ClientHelloError("ClientHello exceeds byte budget")
            header = await reader.readexactly(5)
            if header[0] != 22:
                raise ClientHelloError("expected a TLS handshake record")
            # The initial ClientHello may use 0301 for compatibility, including
            # when fragmented across records (RFC 8446 section 5.1).
            if header[1:3] not in {b"\x03\x01", b"\x03\x03"}:
                raise ClientHelloError("unsupported TLS record version")
            size = int.from_bytes(header[3:5], "big")
            if not 0 < size <= 16384:
                raise ClientHelloError("invalid TLS handshake record length")
            if len(wire) + 5 + size > max_bytes:
                raise ClientHelloError("ClientHello exceeds byte budget")
            if message_size is not None and len(handshake) + size > message_size:
                raise ClientHelloError("extra bytes after ClientHello in TLS record")
            fragment = await reader.readexactly(size)
            wire.extend(header)
            wire.extend(fragment)
            handshake.extend(fragment)
            if handshake[0] != 1:
                raise ClientHelloError("first TLS handshake must be ClientHello")
            if message_size is None and len(handshake) >= 4:
                message_size = 4 + int.from_bytes(handshake[1:4], "big")
                if message_size + len(wire) - len(handshake) > max_bytes:
                    raise ClientHelloError("ClientHello exceeds byte budget")
            if message_size is not None:
                if len(handshake) > message_size:
                    raise ClientHelloError("extra bytes after ClientHello in TLS record")
                if len(handshake) == message_size:
                    return _parse_hello(bytes(handshake[4:]), bytes(wire))
    except asyncio.IncompleteReadError as exc:
        raise ClientHelloError("truncated TLS ClientHello") from exc
