"""Real OpenSSL ClientHello bytes and adversarial plaintext framing."""

from __future__ import annotations

import asyncio
import ssl

import pytest

from koder_agent.harness.sandbox.tls_hello import ClientHelloError, read_client_hello


def vector(data: bytes, width: int = 2) -> bytes:
    return len(data).to_bytes(width, "big") + data


def extension(kind: int, data: bytes) -> bytes:
    return kind.to_bytes(2, "big") + vector(data)


def sni(host: bytes = b"upstream.test") -> bytes:
    return extension(0, vector(b"\0" + vector(host)))


def alpn(protocols: tuple[bytes, ...] = (b"http/1.1",)) -> bytes:
    return extension(16, vector(b"".join(vector(name, 1) for name in protocols)))


def hello(
    extensions: bytes | None = None,
    *,
    legacy_version: bytes = b"\x03\x03",
    session_id: bytes = b"",
    ciphers: bytes = b"\x13\x01",
    compression: bytes = b"\0",
) -> bytes:
    if extensions is None:
        extensions = sni() + alpn()
    body = (
        legacy_version
        + bytes(32)
        + vector(session_id, 1)
        + vector(ciphers)
        + vector(compression, 1)
        + vector(extensions)
    )
    return b"\x01" + vector(body, 3)


def record(data: bytes, *, kind: int = 22, version: bytes = b"\x03\x01") -> bytes:
    return bytes([kind]) + version + vector(data)


def reader_for(data: bytes) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


def openssl_hello(version: ssl.TLSVersion) -> bytes:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = version
    context.maximum_version = version
    context.set_alpn_protocols(["h2", "http/1.1"])
    outgoing = ssl.MemoryBIO()
    client = context.wrap_bio(ssl.MemoryBIO(), outgoing, server_hostname="UPSTREAM.test")
    with pytest.raises(ssl.SSLWantReadError):
        client.do_handshake()
    return outgoing.read()


def reframe(wire: bytes, chunk_size: int) -> bytes:
    payload = bytearray()
    offset = 0
    while offset < len(wire):
        size = int.from_bytes(wire[offset + 3 : offset + 5], "big")
        assert wire[offset] == 22
        payload.extend(wire[offset + 5 : offset + 5 + size])
        offset += 5 + size
    assert offset == len(wire)
    return b"".join(
        record(bytes(payload[start : start + chunk_size]))
        for start in range(0, len(payload), chunk_size)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3])
@pytest.mark.parametrize("chunk_size", [None, 1, 2, 37])
async def test_real_openssl_hello_preserves_wire_and_survives_fragmented_records(
    version, chunk_size
):
    wire = openssl_hello(version)
    if chunk_size is not None:
        wire = reframe(wire, chunk_size)
    reader = reader_for(wire + b"after-client-hello")
    parsed = await read_client_hello(reader)
    assert parsed.wire_bytes == wire
    assert parsed.server_name == "upstream.test"
    assert parsed.protocols == ("h2", "http/1.1")
    assert await reader.read() == b"after-client-hello"


@pytest.mark.asyncio
async def test_real_openssl_hello_survives_one_byte_network_reads():
    wire = openssl_hello(ssl.TLSVersion.TLSv1_3)
    reader = asyncio.StreamReader()

    async def send():
        for byte in wire:
            reader.feed_data(bytes([byte]))
            await asyncio.sleep(0)
        reader.feed_eof()

    sender = asyncio.create_task(send())
    try:
        parsed = await read_client_hello(reader)
    finally:
        await sender
    assert parsed.wire_bytes == wire
    assert parsed.server_name == "upstream.test"


@pytest.mark.asyncio
@pytest.mark.parametrize("host", [b"EXAMPLE.test", b"xn--bcher-kva.example", b"XN--FA-HIA.de"])
async def test_sni_normalizes_ascii_case_and_accepts_valid_idna_alabels(host):
    parsed = await read_client_hello(reader_for(record(hello(sni(host) + alpn()))))
    assert parsed.server_name == host.decode().lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host",
    [
        b"",
        b"example.test.",
        b"127.0.0.1",
        b"2001:db8::1",
        b"[2001:db8::1]",
        b"example\x00.test",
        b"example\n.test",
        b"example test",
        b"example/test",
        b"example..test",
        b"-example.test",
        b"example-.test",
        b"under_score.test",
        b"*.test",
        b"\xc3\xbc.example",
        b"xn--.test",
        b"xn--a.test",
        b"a" * 64 + b".test",
        b".".join([b"a" * 63] * 4),
    ],
)
async def test_sni_rejects_non_dns_names_and_ip_literals(host):
    with pytest.raises(ClientHelloError, match="SNI"):
        await read_client_hello(reader_for(record(hello(sni(host) + alpn()))))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extensions,reason",
    [
        (alpn(), "requires SNI"),
        (sni(), "requires ALPN"),
        (sni() + alpn() + sni(), "duplicate ClientHello extension"),
        (sni() + alpn() + extension(1234, b"") * 2, "duplicate ClientHello extension"),
        (sni() + alpn() + extension(0xFE0D, b"\0"), "ECH/ESNI"),
        (sni() + alpn() + extension(0xFFCE, b"\0"), "ECH/ESNI"),
        (sni() + alpn() + extension(42, b""), "early_data"),
        (sni() + alpn(()), "nonempty protocol list"),
        (sni() + alpn((b"",)), "empty ALPN"),
        (sni() + alpn((b"http/1.1", b"http/1.1")), "duplicate ALPN"),
        (sni() + alpn((b"h3",)), "unsupported ALPN"),
        (sni() + alpn((b"http/1.1", b"ssh")), "unsupported ALPN"),
        (sni() + alpn((b"\xff",)), "unsupported ALPN"),
        (extension(0, vector(b"\1" + vector(b"example.test"))) + alpn(), "SNI name type"),
        (extension(0, vector((b"\0" + vector(b"example.test")) * 2)) + alpn(), "one host_name"),
    ],
)
async def test_required_visible_extensions_and_supported_protocol_offers(extensions, reason):
    with pytest.raises(ClientHelloError, match=reason):
        await read_client_hello(reader_for(record(hello(extensions))))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"legacy_version": b"\x03\x01"}, "TLS 1.2/1.3"),
        ({"session_id": bytes(33)}, "session ID"),
        ({"ciphers": b""}, "cipher suites"),
        ({"ciphers": b"\x13"}, "cipher suites"),
        ({"compression": b""}, "null compression"),
        ({"compression": b"\1"}, "null compression"),
        ({"compression": b"\0\1"}, "null compression"),
    ],
)
async def test_client_hello_structural_requirements(changes, reason):
    with pytest.raises(ClientHelloError, match=reason):
        await read_client_hello(reader_for(record(hello(**changes))))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extensions",
    [
        sni() + alpn() + b"\0",  # incomplete extension header
        sni() + alpn() + b"\x12\x34\0\x02x",  # short extension body
        extension(0, b"\0\xff" + b"\0" + vector(b"example.test")) + alpn(),
        extension(0, vector(b"\0" + b"\0\xffx")) + alpn(),
        extension(0, vector(b"\0" + vector(b"example.test")) + b"x") + alpn(),
        sni() + extension(16, b"\0\xff\x02h2"),
        sni() + extension(16, vector(b"\x08h2")),
        sni() + extension(16, vector(b"\x02h2") + b"x"),
    ],
)
async def test_nested_lengths_must_be_exact(extensions):
    with pytest.raises(ClientHelloError, match="truncated|trailing"):
        await read_client_hello(reader_for(record(hello(extensions))))


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", [1, 10, 35, 38, 40])
async def test_handshake_body_cannot_truncate_fixed_fields_or_vectors(cut):
    body = hello()[4:cut]
    with pytest.raises(ClientHelloError, match="truncated"):
        await read_client_hello(reader_for(record(b"\1" + vector(body, 3))))


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [-1, 1])
async def test_handshake_length_must_match_records(delta):
    body = hello()[4:]
    message = b"\1" + (len(body) + delta).to_bytes(3, "big") + body
    with pytest.raises(ClientHelloError, match="truncated|extra bytes"):
        await read_client_hello(reader_for(record(message)))


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [-1, 1])
async def test_total_extension_vector_length_must_match_handshake(delta):
    # The default fixture's extension vector follows the empty session ID,
    # single cipher suite and null compression method.
    body = hello()[4:]
    extensions = sni() + alpn()
    prefix = body[: -len(extensions) - 2]
    changed = prefix + (len(extensions) + delta).to_bytes(2, "big") + extensions
    with pytest.raises(ClientHelloError, match="truncated|trailing"):
        await read_client_hello(reader_for(record(b"\1" + vector(changed, 3))))


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", [0, 1, 4, 5, 8, 40, -1])
async def test_eof_in_record_or_handshake_is_rejected(cut):
    wire = record(hello())
    with pytest.raises(ClientHelloError, match="truncated"):
        await read_client_hello(reader_for(wire[:cut]))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [0, 20, 21, 23])
@pytest.mark.parametrize("prefix", [b"", record(hello()[:7])])
async def test_non_handshake_records_before_complete_client_hello_are_rejected(kind, prefix):
    reader = reader_for(prefix + record(b"unread", kind=kind))
    with pytest.raises(ClientHelloError, match="handshake record"):
        await read_client_hello(reader)
    assert await reader.read() == b"unread"


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [b"\x02\x00", b"\x03\x00", b"\x03\x02", b"\x03\x04"])
async def test_unsupported_record_version_is_rejected_without_reading_body(version):
    reader = reader_for(record(b"unread", version=version))
    with pytest.raises(ClientHelloError, match="record version"):
        await read_client_hello(reader)
    assert await reader.read() == b"unread"


@pytest.mark.asyncio
async def test_server_hello_cannot_replace_initial_client_hello():
    with pytest.raises(ClientHelloError, match="first TLS handshake"):
        await read_client_hello(reader_for(record(b"\x02" + hello()[1:])))


@pytest.mark.asyncio
async def test_empty_record_does_not_allow_unbounded_no_progress_loop():
    reader = reader_for(record(b"") + record(hello()))
    with pytest.raises(ClientHelloError, match="record length"):
        await read_client_hello(reader)
    assert await reader.read() == record(hello())


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [b"\0", b"\x0b\0\0\0", hello()])
@pytest.mark.parametrize("split", [False, True])
async def test_extra_plaintext_after_client_hello_in_same_record_is_rejected(extra, split):
    message = hello()
    wire = record(message + extra)
    if split:
        wire = record(message[:7]) + record(message[7:] + extra)
    with pytest.raises(ClientHelloError, match="extra bytes after ClientHello"):
        await read_client_hello(reader_for(wire))


@pytest.mark.asyncio
async def test_oversized_record_is_rejected_before_its_body_is_read():
    reader = reader_for(record(bytes(16385)))
    with pytest.raises(ClientHelloError, match="record length"):
        await read_client_hello(reader)
    assert await reader.read() == bytes(16385)


@pytest.mark.asyncio
async def test_maximum_plaintext_record_size_is_accepted():
    base = hello()
    padding = extension(21, bytes(16384 - len(base) - 4))
    wire = record(hello(sni() + alpn() + padding))
    assert len(wire) == 16389
    assert (await read_client_hello(reader_for(wire))).wire_bytes == wire


@pytest.mark.asyncio
async def test_total_budget_includes_record_headers_and_never_consumes_over_budget_body():
    message = hello()
    wire = b"".join(record(bytes([byte])) for byte in message)
    assert (await read_client_hello(reader_for(wire), max_bytes=len(wire))).wire_bytes == wire
    reader = reader_for(wire)
    with pytest.raises(ClientHelloError, match="byte budget"):
        await read_client_hello(reader, max_bytes=len(wire) - 1)
    assert await reader.read() == message[-1:]


@pytest.mark.asyncio
async def test_continuation_header_counts_against_body_budget():
    message = hello()
    reader = reader_for(record(message[:4]) + record(message[4:]))
    with pytest.raises(ClientHelloError, match="byte budget"):
        await read_client_hello(reader, max_bytes=len(message) + 9)
    assert await reader.read() == message[4:]


@pytest.mark.asyncio
async def test_insufficient_budget_for_next_header_leaves_that_header_unread():
    following = record(hello()[1:])
    reader = reader_for(record(hello()[:1]) + following)
    with pytest.raises(ClientHelloError, match="byte budget"):
        await read_client_hello(reader, max_bytes=9)
    assert await reader.read() == following


@pytest.mark.asyncio
async def test_default_64k_wire_budget_accepts_exact_boundary_and_rejects_next_byte():
    # Four maximum-sized-or-smaller records consume twenty header bytes.
    padding_size = 65536 - 20 - len(hello()) - 4
    accepted = reframe(record(hello(sni() + alpn() + extension(21, bytes(padding_size)))), 16384)
    assert len(accepted) == 65536
    assert (await read_client_hello(reader_for(accepted))).wire_bytes == accepted
    rejected = reframe(
        record(hello(sni() + alpn() + extension(21, bytes(padding_size + 1)))), 16384
    )
    assert len(rejected) == 65537
    reader = reader_for(rejected)
    with pytest.raises(ClientHelloError, match="byte budget"):
        await read_client_hello(reader)
    # The final record body exceeds the remaining budget, so remains unread.
    assert await reader.read() == rejected[3 * (16384 + 5) + 5 :]


@pytest.mark.asyncio
async def test_declared_handshake_over_budget_is_rejected_after_bounded_record():
    reader = reader_for(record(b"\x01\xff\xff\xff") + b"unread")
    with pytest.raises(ClientHelloError, match="byte budget"):
        await read_client_hello(reader)
    assert await reader.read() == b"unread"


@pytest.mark.asyncio
async def test_timeout_remains_owned_by_caller():
    reader = asyncio.StreamReader()
    reader.feed_data(record(hello())[:8])
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await read_client_hello(reader)
