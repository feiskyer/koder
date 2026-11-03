"""Real TLS peers exercise MemoryBIO over fragmented asynchronous byte streams."""

from __future__ import annotations

import asyncio
import ssl
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.tls_stream import open_tls_stream
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


class FragmentedReader:
    def __init__(self, reader, fragment):
        self.reader, self.fragment = reader, fragment

    async def read(self, size):
        return await self.reader.read(min(size, self.fragment))


class StreamWriter:
    def __init__(self, writer, fragment):
        self.writer, self.fragment = writer, fragment
        self.close_calls = 0

    def write(self, data):
        for offset in range(0, len(data), self.fragment):
            self.writer.write(data[offset : offset + self.fragment])

    async def drain(self):
        await self.writer.drain()

    def close(self):
        self.close_calls += 1
        self.writer.close()

    async def wait_closed(self):
        await self.writer.wait_closed()


@asynccontextmanager
async def endpoint(tls, handler, *, fragment=16384, budget=262144, timeout=2, check=lambda: None):
    state = SimpleNamespace(
        task=None, error=None, ready=asyncio.Event(), done=asyncio.Event(), raw=None
    )

    async def accept(reader, writer):
        state.task = asyncio.current_task()
        state.raw = StreamWriter(writer, fragment)
        try:
            async with open_tls_stream(
                FragmentedReader(reader, fragment),
                state.raw,
                tls[0],
                handshake_timeout=timeout,
                check=check,
                max_buffer_bytes=budget,
            ) as stream:
                state.stream = stream
                state.ready.set()
                await handler(stream, state)
        except BaseException as exc:
            state.error = exc
        finally:
            state.done.set()

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1], state
    finally:
        if state.task is not None:
            if not state.task.done():
                state.task.cancel()
            await asyncio.gather(state.task, return_exceptions=True)
        server.close()
        await server.wait_closed()
    assert not [
        task for task in asyncio.all_tasks() if task.get_name().startswith("sandbox-tls-stream-")
    ]


@asynccontextmanager
async def client(port, context):
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", port, ssl=context, server_hostname="api.test"
    )
    try:
        yield reader, writer
    finally:
        writer.close()
        try:
            async with asyncio.timeout(1):
                await writer.wait_closed()
        except (TimeoutError, ConnectionError, ssl.SSLError):
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3])
async def test_fragmented_tls_duplex_large_payload_and_ssl_metadata(tls_contexts, version):
    for context in tls_contexts:
        context.minimum_version = context.maximum_version = version
        context.set_alpn_protocols(["http/1.1"])
    upload, download = b"request-" * 16384, b"response-" * 16384

    async def handle(stream, state):
        reading = asyncio.create_task(stream.readexactly(len(upload)))
        try:
            stream.write(download)
            await stream.drain()
            assert await reading == upload
            state.version = stream.get_extra_info("ssl_object").version()
            state.alpn = stream.get_extra_info("ssl_object").selected_alpn_protocol()
            assert await stream.read(1) == b""
        finally:
            if not reading.done():
                reading.cancel()
            await asyncio.gather(reading, return_exceptions=True)

    async with endpoint(tls_contexts, handle, fragment=97) as (port, state):
        async with client(port, tls_contexts[1]) as (reader, writer):
            writer.write(upload)
            _, received = await asyncio.gather(writer.drain(), reader.readexactly(len(download)))
            assert received == download
        await asyncio.wait_for(state.done.wait(), 2)
        assert state.error is None
        assert state.version == ("TLSv1.2" if version == ssl.TLSVersion.TLSv1_2 else "TLSv1.3")
        assert state.alpn == "http/1.1" and state.raw.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("truncated", [False, True], ids=["close-notify", "transport-eof"])
async def test_close_notify_and_truncated_tls_are_distinct(tls_contexts, truncated):
    async def handle(stream, state):
        await stream.readexactly(8)

    async with endpoint(tls_contexts, handle) as (port, state):
        if truncated:
            # A raw half-close gives a deterministic EOF without close_notify;
            # SSL transport.abort() can instead surface a platform TCP reset.
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
            peer = tls_contexts[1].wrap_bio(incoming, outgoing, server_hostname="api.test")
            try:
                async with asyncio.timeout(1):
                    while True:
                        try:
                            peer.do_handshake()
                            break
                        except ssl.SSLWantReadError:
                            writer.write(outgoing.read())
                            await writer.drain()
                            data = await reader.read(65536)
                            assert data
                            incoming.write(data)
                    peer.write(b"part")
                    writer.write(outgoing.read())
                    await writer.drain()
                    writer.write_eof()
                    await state.done.wait()
            finally:
                writer.close()
                await writer.wait_closed()
        else:
            async with client(port, tls_contexts[1]) as (_, writer):
                await asyncio.wait_for(state.ready.wait(), 1)
                writer.write(b"part")
                await writer.drain()
                writer.close()
                await asyncio.wait_for(state.done.wait(), 2)
        if truncated:
            assert isinstance(state.error, ssl.SSLEOFError)
        else:
            assert isinstance(state.error, asyncio.IncompleteReadError)
            assert state.error.partial == b"part" and state.error.expected == 8
        assert state.raw.close_calls == 1


@pytest.mark.asyncio
async def test_plaintext_write_exact_read_and_read_to_eof_budgets(tls_contexts):
    budget = 32768

    async def handle(stream, state):
        with pytest.raises(BufferError, match="plaintext output"):
            stream.write(b"x" * (budget + 1))
        with pytest.raises(ValueError, match="exact read"):
            await stream.readexactly(budget + 1)
        await stream.read()

    async with endpoint(tls_contexts, handle, budget=budget) as (port, state):
        async with client(port, tls_contexts[1]) as (_, writer):
            writer.write(b"x" * (budget + 1))
            await writer.drain()
            await asyncio.wait_for(state.done.wait(), 2)
        assert isinstance(state.error, BufferError)
        assert "read-to-EOF" in str(state.error)
        assert state.raw.close_calls == 1


@pytest.mark.asyncio
async def test_handshake_timeout_closes_only_supplied_stream_and_joins_pumps(tls_contexts):
    async def handle(stream, state):
        pytest.fail("an idle raw peer cannot finish TLS handshake")

    async with endpoint(tls_contexts, handle, timeout=0.05) as (port, state):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            assert await asyncio.wait_for(reader.read(), 1) == b""
            await asyncio.wait_for(state.done.wait(), 1)
            assert isinstance(state.error, TimeoutError) and state.raw.close_calls == 1
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.asyncio
async def test_owner_revocation_is_checked_after_wait_before_plaintext_delivery(tls_contexts):
    revoked = False

    def checked():
        if revoked:
            raise PermissionError("synthetic owner revoked")

    async def handle(stream, state):
        state.delivered = await stream.read(100)

    async with endpoint(tls_contexts, handle, check=checked) as (port, state):
        async with client(port, tls_contexts[1]) as (_, writer):
            await asyncio.wait_for(state.ready.wait(), 1)
            revoked = True
            writer.write(b"not-delivered")
            await writer.drain()
            await asyncio.wait_for(state.done.wait(), 2)
        assert isinstance(state.error, PermissionError)
        assert not hasattr(state, "delivered") and state.raw.close_calls == 1


@pytest.mark.asyncio
async def test_repeated_cancellation_joins_tls_tasks_and_sends_clean_close(tls_contexts):
    async def handle(stream, state):
        await asyncio.Event().wait()

    async with endpoint(tls_contexts, handle) as (port, state):
        async with client(port, tls_contexts[1]) as (reader, _):
            await asyncio.wait_for(state.ready.wait(), 1)
            state.task.cancel()
            await asyncio.sleep(0)
            state.task.cancel()
            assert await asyncio.wait_for(reader.read(), 2) == b""
            await asyncio.wait_for(state.done.wait(), 2)
        assert isinstance(state.error, asyncio.CancelledError)
        assert state.stream.is_closing() and state.raw.close_calls == 1
