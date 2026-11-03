"""Bounded inbound HTTP/2 streams on a Proxy-owned TLS connection."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.errors import ErrorCodes
from h2.events import (
    ConnectionTerminated,
    DataReceived,
    RemoteSettingsChanged,
    RequestReceived,
    StreamEnded,
    StreamReset,
    TrailersReceived,
    WindowUpdated,
)
from h2.exceptions import H2Error, StreamClosedError
from h2.settings import SettingCodes, Settings

from koder_agent.utils.async_tasks import await_owned_task


class Http2StreamError(Exception):
    def __init__(self, status: int, reason: str, *, headers=()):
        self.status, self.reason = status, reason
        self.headers = headers
        super().__init__(reason)


@dataclass(frozen=True)
class Http2TunnelHandler:
    callback: Callable[..., Awaitable[None]]
    max_buffer_bytes: int

    def __post_init__(self):
        if type(self.max_buffer_bytes) is not int or self.max_buffer_bytes <= 0:
            raise ValueError("HTTP/2 tunnel buffer limit must be a positive integer")


@dataclass
class _Stream:
    identifier: int
    handler: Callable | Http2TunnelHandler
    release: Callable[[], None]
    body_deadline: float
    body: bytearray = field(default_factory=bytearray)
    trailers: tuple[tuple[str, str], ...] = ()
    header_bytes: int = 0
    header_count: int = 0
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    window: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    error: Http2StreamError | None = None
    reset: bool = False
    channel: Http2TunnelChannel | None = None
    responder: Http2Responder | None = None


class Http2Responder:
    """Send one response; all write/window waits use the handler's deadline."""

    def __init__(self, connection, stream, check, flush):
        self._connection, self._stream = connection, stream
        self._check, self._flush = check, flush
        self.headers_sent = False
        self.ended = False

    def _recheck(self, deadline=None):
        self._check()
        if self._stream.reset:
            raise asyncio.CancelledError
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("HTTP/2 response deadline exceeded")

    async def send_headers(self, status, headers, *, deadline, end_stream=False):
        self._recheck(deadline)
        values = [(b":status", str(status).encode("ascii"))]
        values.extend(
            (name.lower().encode("ascii"), value.encode("latin-1")) for name, value in headers
        )
        self._connection.send_headers(self._stream.identifier, values, end_stream=end_stream)
        self.headers_sent = True
        self.ended = end_stream
        await self._flush(deadline)
        self._recheck(deadline)

    async def send_data(self, data: bytes, *, deadline):
        offset = 0
        while offset < len(data):
            self._recheck(deadline)
            available = self._connection.local_flow_control_window(self._stream.identifier)
            if available <= 0:
                self._stream.window.clear()
                async with asyncio.timeout_at(deadline):
                    await self._stream.window.wait()
                self._recheck(deadline)
                continue
            size = min(available, self._connection.max_outbound_frame_size, len(data) - offset)
            self._connection.send_data(self._stream.identifier, data[offset : offset + size])
            offset += size
            await self._flush(deadline)
            self._recheck(deadline)

    async def end_stream(self, *, deadline, trailers=()):
        self._recheck(deadline)
        if trailers:
            self._connection.send_headers(
                self._stream.identifier,
                [
                    (name.lower().encode("ascii"), value.encode("latin-1"))
                    for name, value in trailers
                ],
                end_stream=True,
            )
        else:
            self._connection.end_stream(self._stream.identifier)
        self.ended = True
        await self._flush(deadline)
        self._recheck(deadline)


class Http2TunnelChannel:
    """A bounded byte channel owned by one CONNECT stream, never its socket."""

    def __init__(self, connection, stream, responder, check, flush, maximum):
        self._connection, self._stream, self._responder = connection, stream, responder
        self._check, self._flush, self._maximum = check, flush, maximum
        self._incoming = bytearray()
        self._outgoing = bytearray()
        self._readable = asyncio.Event()
        self._closed = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._eof = False
        self._closing = False
        self._close_task: asyncio.Task | None = None

    def _checked(self):
        self._check()
        if self._stream.reset:
            raise asyncio.CancelledError

    def _feed(self, data):
        if self._closing:
            self._connection.acknowledge_received_data(len(data), self._stream.identifier)
            return
        if len(self._incoming) + len(data) > self._maximum:
            raise BufferError("HTTP/2 tunnel receive buffer exceeded")
        self._incoming.extend(data)
        self._readable.set()

    def _discard(self):
        if self._incoming:
            self._connection.acknowledge_received_data(len(self._incoming), self._stream.identifier)
            self._incoming.clear()
        self._eof = True
        self._readable.set()

    async def read(self, n=-1):
        self._checked()
        if n == 0:
            return b""
        while not self._incoming and not self._eof and not self._closing:
            self._readable.clear()
            await self._readable.wait()
            self._checked()
        size = len(self._incoming) if n < 0 else min(n, len(self._incoming))
        result = bytes(self._incoming[:size])
        del self._incoming[:size]
        if size:
            self._connection.acknowledge_received_data(size, self._stream.identifier)
            await self._flush(None)
            self._checked()
        return result

    async def readexactly(self, n):
        if n < 0:
            raise ValueError("readexactly size must not be negative")
        if n > self._maximum:
            raise ValueError("readexactly exceeds HTTP/2 tunnel buffer limit")
        result = bytearray()
        self._checked()
        while len(result) < n:
            chunk = await self.read(n - len(result))
            if not chunk:
                raise asyncio.IncompleteReadError(bytes(result), n)
            result.extend(chunk)
        return bytes(result)

    def write(self, data):
        self._checked()
        if self._closing:
            raise ConnectionError("HTTP/2 tunnel is closing")
        if len(self._outgoing) + len(data) > self._maximum:
            raise BufferError("HTTP/2 tunnel write buffer exceeded")
        self._outgoing.extend(data)

    async def drain(self):
        self._checked()
        async with self._write_lock:
            self._checked()
            while self._outgoing:
                chunk = bytes(self._outgoing[: self._connection.max_outbound_frame_size])
                await self._responder.send_data(chunk, deadline=None)
                del self._outgoing[: len(chunk)]
                self._checked()

    def close(self):
        if self._closing:
            return
        self._closing = True
        self._readable.set()
        self._close_task = asyncio.create_task(
            self._finish(), name=f"sandbox-http2-tunnel-close-{self._stream.identifier}"
        )

    async def _finish(self):
        try:
            if self._responder.headers_sent:
                await self.drain()
                if not self._responder.ended:
                    await self._responder.end_stream(deadline=None)
            else:
                # CONNECT policy may fail before 200; its handler owns that reply.
                self._outgoing.clear()
        finally:
            self._closed.set()

    async def wait_closed(self):
        self._checked()
        if self._close_task is not None:
            await asyncio.shield(self._close_task)
        else:
            await self._closed.wait()
        self._checked()

    def is_closing(self):
        return self._closing or self._stream.reset

    async def _shutdown(self):
        self._closing = True
        self._discard()
        if self._close_task is not None:
            if not self._close_task.done():
                self._close_task.cancel()
            await await_owned_task(asyncio.gather(self._close_task, return_exceptions=True))
        self._outgoing.clear()
        self._closed.set()


async def serve_http2(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    on_headers: Callable[
        [int, tuple[tuple[str, str], ...]],
        tuple[Callable[..., Awaitable[None]] | Http2TunnelHandler, Callable[[], None]],
    ],
    check: Callable[[], None],
    max_streams: int,
    header_bytes: int,
    header_count: int,
    body_bytes: int,
    body_timeout: float,
    enable_connect_protocol: bool = False,
) -> None:
    """Admit at headers, release only after the stream handler has unwound.

    on_headers owns policy and returns (async handler(body, trailers, responder), release).
    Http2TunnelHandler instead starts immediately with (channel, responder).
    The body deadline ends when the request completes; handler writes use the
    separate deadlines supplied by that handler. This function never closes the
    socket and never emits HTTP/1 text on the HTTP/2 connection.
    """
    loop = asyncio.get_running_loop()
    connection = H2Connection(config=H2Configuration(client_side=False, header_encoding=None))
    connection.local_settings = Settings(
        client=False,
        initial_values={
            SettingCodes.MAX_CONCURRENT_STREAMS: max_streams,
            SettingCodes.MAX_HEADER_LIST_SIZE: header_bytes,
            SettingCodes.ENABLE_CONNECT_PROTOCOL: int(enable_connect_protocol),
        },
    )
    streams: dict[int, _Stream] = {}
    owned: set[asyncio.Task] = set()
    failure: asyncio.Future[Exception] = loop.create_future()
    closing = False

    def checked():
        if failure.done():
            raise failure.result()
        try:
            check()
        except Exception as exc:
            failure.set_result(exc)
            raise

    async def flush(deadline):
        checked()
        pending = connection.data_to_send()
        if pending:
            writer.write(pending)
            async with asyncio.timeout_at(deadline):
                await writer.drain()
            checked()

    def reset(stream, code):
        stream.reset = True
        try:
            connection.reset_stream(stream.identifier, error_code=code)
        except StreamClosedError:
            pass

    def reject(identifier, status, headers=()):
        connection.send_headers(
            identifier,
            [
                (b":status", str(status).encode("ascii")),
                (b"content-length", b"0"),
                *(
                    (name.lower().encode("ascii"), value.encode("latin-1"))
                    for name, value in headers
                ),
            ],
            end_stream=True,
        )
        # Stop any still-open request body without discarding the HTTP error.
        try:
            connection.reset_stream(identifier, error_code=ErrorCodes.NO_ERROR)
        except StreamClosedError:
            pass

    async def run(stream):
        responder = stream.responder
        try:
            if stream.channel is not None:
                await stream.handler.callback(stream.channel, responder)
                stream.channel.close()
                await stream.channel.wait_closed()
                return
            try:
                async with asyncio.timeout_at(stream.body_deadline):
                    await stream.ready.wait()
            except TimeoutError:
                raise Http2StreamError(408, "request body deadline exceeded") from None
            checked()
            if stream.error is not None:
                raise stream.error
            body = bytes(stream.body)
            stream.body.clear()
            await stream.handler(body, stream.trailers, responder)
            if not responder.ended:
                reset(stream, ErrorCodes.INTERNAL_ERROR)
                await flush(loop.time() + body_timeout)
        except asyncio.CancelledError:
            raise
        except Http2StreamError as exc:
            if responder.headers_sent:
                reset(stream, ErrorCodes.INTERNAL_ERROR)
            else:
                reject(stream.identifier, exc.status, exc.headers)
            await flush(loop.time() + body_timeout)
        except Exception:
            if not failure.done():
                reset(stream, ErrorCodes.INTERNAL_ERROR)
                await flush(loop.time() + body_timeout)
        finally:
            if stream.channel is not None:
                await stream.channel._shutdown()
                if not closing and not failure.done():
                    await flush(loop.time() + body_timeout)

    def completed(stream, task):
        owned.discard(task)
        streams.pop(stream.identifier, None)
        if stream.channel is not None:
            stream.channel._discard()
        # A done callback also covers cancellation before the coroutine starts.
        # The handler has fully unwound before its global resource slot is freed.
        try:
            stream.release()
            if not task.cancelled() and task.exception() is not None and not failure.done():
                failure.set_result(task.exception())
        except Exception as exc:
            if not failure.done():
                failure.set_result(exc)

    async def receive():
        connection.initiate_connection()
        await flush(loop.time() + body_timeout)
        try:
            while True:
                checked()
                payload = await reader.read(16384)
                checked()
                if not payload:
                    return
                acknowledgements: dict[int, int] = {}
                events = connection.receive_data(payload)
                if any(isinstance(event, ConnectionTerminated) for event in events):
                    return
                for event in events:
                    checked()
                    if isinstance(event, RequestReceived):
                        values = event.headers
                        if (
                            len(values) > header_count
                            or sum(len(name) + len(value) + 32 for name, value in values)
                            > header_bytes
                        ):
                            reject(event.stream_id, 431)
                            continue
                        if len(streams) >= max_streams:
                            connection.reset_stream(
                                event.stream_id, error_code=ErrorCodes.REFUSED_STREAM
                            )
                            continue
                        headers = tuple(
                            (name.decode("ascii"), value.decode("latin-1"))
                            for name, value in values
                        )
                        if not enable_connect_protocol and any(
                            name == ":protocol" for name, _ in headers
                        ):
                            reject(event.stream_id, 400)
                            continue
                        try:
                            handler, release = on_headers(event.stream_id, headers)
                        except Http2StreamError as exc:
                            reject(event.stream_id, exc.status, exc.headers)
                            continue
                        stream = _Stream(
                            event.stream_id,
                            handler,
                            release,
                            loop.time() + body_timeout,
                            header_bytes=sum(len(name) + len(value) + 32 for name, value in values),
                            header_count=len(values),
                        )
                        stream.responder = Http2Responder(connection, stream, checked, flush)
                        if isinstance(handler, Http2TunnelHandler):
                            stream.channel = Http2TunnelChannel(
                                connection,
                                stream,
                                stream.responder,
                                checked,
                                flush,
                                handler.max_buffer_bytes,
                            )
                        streams[event.stream_id] = stream
                        task = asyncio.create_task(
                            run(stream), name=f"sandbox-http2-stream-{event.stream_id}"
                        )
                        stream.task = task
                        owned.add(task)
                        task.add_done_callback(lambda task, stream=stream: completed(stream, task))
                        if [value.lower() for name, value in headers if name == "expect"] == [
                            "100-continue"
                        ]:
                            connection.send_headers(event.stream_id, [(b":status", b"100")])
                    elif isinstance(event, DataReceived):
                        stream = streams.get(event.stream_id)
                        if stream is not None and stream.channel is not None and not stream.reset:
                            padding = event.flow_controlled_length - len(event.data)
                            if padding:
                                connection.acknowledge_received_data(padding, event.stream_id)
                            if event.data:
                                try:
                                    stream.channel._feed(event.data)
                                except BufferError:
                                    reset(stream, ErrorCodes.ENHANCE_YOUR_CALM)
                                    stream.channel._discard()
                                    connection.acknowledge_received_data(
                                        len(event.data), event.stream_id
                                    )
                                    stream.task.cancel()
                            continue
                        if stream is not None and stream.error is None and not stream.reset:
                            if len(stream.body) + len(event.data) > body_bytes:
                                stream.error = Http2StreamError(413, "request body too large")
                                stream.ready.set()
                            else:
                                stream.body.extend(event.data)
                        acknowledgements[event.stream_id] = (
                            acknowledgements.get(event.stream_id, 0) + event.flow_controlled_length
                        )
                    elif isinstance(event, TrailersReceived):
                        if stream := streams.get(event.stream_id):
                            if stream.channel is not None:
                                reset(stream, ErrorCodes.PROTOCOL_ERROR)
                                stream.channel._discard()
                                stream.task.cancel()
                                continue
                            stream.header_bytes += sum(
                                len(name) + len(value) + 32 for name, value in event.headers
                            )
                            stream.header_count += len(event.headers)
                            if (
                                stream.header_bytes > header_bytes
                                or stream.header_count > header_count
                            ):
                                stream.error = Http2StreamError(
                                    431, "request trailers exceed header limits"
                                )
                                stream.ready.set()
                            else:
                                stream.trailers = tuple(
                                    (name.decode("ascii"), value.decode("latin-1"))
                                    for name, value in event.headers
                                )
                    elif isinstance(event, StreamEnded):
                        if stream := streams.get(event.stream_id):
                            if stream.channel is not None:
                                stream.channel._eof = True
                                stream.channel._readable.set()
                            stream.ready.set()
                    elif isinstance(event, StreamReset):
                        if stream := streams.get(event.stream_id):
                            stream.reset = True
                            if stream.channel is not None:
                                stream.channel._discard()
                            stream.task.cancel()
                    elif isinstance(event, (WindowUpdated, RemoteSettingsChanged)):
                        for stream in streams.values():
                            if not isinstance(event, WindowUpdated) or event.stream_id in (
                                0,
                                stream.identifier,
                            ):
                                stream.window.set()
                for identifier, size in acknowledgements.items():
                    connection.acknowledge_received_data(size, identifier)
                await flush(loop.time() + body_timeout)
        except H2Error:
            # h2 queues its GOAWAY on protocol errors. Do not send an h11 error.
            await flush(loop.time() + body_timeout)

    reader_task = asyncio.create_task(receive(), name="sandbox-http2-server-read")
    try:
        done, _ = await asyncio.wait((reader_task, failure), return_when=asyncio.FIRST_COMPLETED)
        if failure in done:
            raise failure.result()
        await reader_task
    finally:
        closing = True
        reader_task.cancel()
        for task in tuple(owned):
            task.cancel()
        await await_owned_task(asyncio.gather(reader_task, *tuple(owned), return_exceptions=True))
        if not failure.done():
            failure.cancel()
