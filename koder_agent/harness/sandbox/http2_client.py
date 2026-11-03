"""One HTTP/2 request on a Gate-owned TLS connection, with no retry or pooling."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import (
    ConnectionTerminated,
    DataReceived,
    InformationalResponseReceived,
    PushedStreamReceived,
    RemoteSettingsChanged,
    ResponseReceived,
    StreamEnded,
    StreamReset,
    TrailersReceived,
    WindowUpdated,
)
from h2.exceptions import DenialOfServiceError, H2Error
from h2.settings import SettingCodes, Settings

from koder_agent.utils.async_tasks import await_owned_task


class Http2ExchangeError(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass
class Http2Response:
    status: int
    headers: tuple[tuple[str, str], ...]
    body: AsyncIterator[bytes]
    trailers: tuple[tuple[str, str], ...] = ()
    headers_end_stream: bool = False


@asynccontextmanager
async def exchange_http2(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    method: str,
    authority: str,
    target: str,
    headers: tuple[tuple[str, str], ...],
    body: bytes,
    deadline: float,
    read_timeout: float,
    check: Callable[[], Awaitable[None]],
    on_write: Callable[[], None],
    max_response_bytes: int,
    max_header_bytes: int,
    trailers: tuple[tuple[str, str], ...] = (),
) -> AsyncIterator[Http2Response]:
    """Exchange one request; the caller supplies filtered regular headers.

    The reader continues while upload waits for either flow-control window,
    allowing early responses. Received DATA is acknowledged only after the
    consumer advances, bounding retained body data by the receive window.
    The caller owns sockets and policy, including the meaning of completion.
    """
    connection = H2Connection(config=H2Configuration(client_side=True, header_encoding=None))
    connection.local_settings = Settings(
        client=True,
        initial_values={
            SettingCodes.ENABLE_PUSH: 0,
            SettingCodes.MAX_HEADER_LIST_SIZE: max_header_bytes,
        },
    )
    stream_id = 1
    response_headers = None
    response_status = None
    received_trailers = ()
    headers_end_stream = False
    response_ended = False
    connection_ended = False
    error: Exception | None = None
    received_bytes = 0
    decoded_header_bytes = 0
    buffered: deque[tuple[bytes, int]] = deque()
    headers_ready, data_ready, window_ready = asyncio.Event(), asyncio.Event(), asyncio.Event()
    tasks: list[asyncio.Task] = []

    async def checked():
        async with asyncio.timeout_at(deadline):
            await check()

    async def wait(awaitable, *, idle=True):
        remaining = deadline - asyncio.get_running_loop().time()
        async with asyncio.timeout(min(read_timeout, remaining) if idle else remaining):
            value = await awaitable
        await checked()
        return value

    async def flush():
        pending = connection.data_to_send()
        if pending:
            writer.write(pending)
            await wait(writer.drain())

    def fail(exc: Exception):
        nonlocal error
        if error is None:
            error = exc
        headers_ready.set()
        data_ready.set()
        window_ready.set()

    def charge_headers(values):
        nonlocal decoded_header_bytes
        # RFC 9113's decoded header-list accounting includes field overhead.
        decoded_header_bytes += sum(len(name) + len(value) + 32 for name, value in values)
        if decoded_header_bytes > max_header_bytes:
            raise Http2ExchangeError("response_headers_too_large")

    async def receive():
        nonlocal response_headers, response_status, response_ended, connection_ended, received_bytes
        nonlocal received_trailers, headers_end_stream
        try:
            while not response_ended and error is None:
                await checked()
                # After headers, chunks() owns the idle wait for demanded data.
                # A consumer may hold the last popped chunk while the queue is
                # empty, so its processing time must not start a read timeout.
                payload = await wait(reader.read(16384), idle=response_headers is None)
                if not payload:
                    raise Http2ExchangeError("incomplete_response")
                events = connection.receive_data(payload)
                empty_flow_length = 0
                for event in events:
                    if isinstance(
                        event, (ResponseReceived, InformationalResponseReceived, TrailersReceived)
                    ):
                        charge_headers(event.headers)
                        if isinstance(event, ResponseReceived):
                            response_status = int(dict(event.headers)[b":status"])
                            headers_end_stream = event.stream_ended is not None
                            response_headers = tuple(
                                (name.decode("ascii"), value.decode("latin-1"))
                                for name, value in event.headers
                                if not name.startswith(b":")
                            )
                            headers_ready.set()
                        elif isinstance(event, TrailersReceived):
                            received_trailers = tuple(
                                (name.decode("ascii"), value.decode("latin-1"))
                                for name, value in event.headers
                            )
                    elif isinstance(event, DataReceived):
                        received_bytes += len(event.data)
                        if received_bytes > max_response_bytes:
                            raise Http2ExchangeError("response_too_large")
                        if event.data:
                            buffered.append((bytes(event.data), event.flow_controlled_length))
                            data_ready.set()
                        else:
                            empty_flow_length += event.flow_controlled_length
                    elif isinstance(event, StreamEnded):
                        response_ended = True
                        data_ready.set()
                        window_ready.set()
                    elif isinstance(event, StreamReset):
                        if not (
                            response_ended
                            and event.stream_id == stream_id
                            and event.error_code == 0
                        ):
                            raise Http2ExchangeError("upstream_reset")
                    elif isinstance(event, ConnectionTerminated):
                        if not (
                            response_ended
                            and event.error_code == 0
                            and event.last_stream_id >= stream_id
                        ):
                            raise Http2ExchangeError("upstream_goaway")
                        connection_ended = True
                    elif isinstance(event, PushedStreamReceived):
                        raise Http2ExchangeError("unsupported_push")
                    elif isinstance(event, (WindowUpdated, RemoteSettingsChanged)):
                        window_ready.set()
                # h2 automatically queues SETTINGS/PING acknowledgements. Drain
                # its otherwise unbounded send buffer after every received batch.
                if empty_flow_length and not response_ended:
                    connection.acknowledge_received_data(empty_flow_length, stream_id)
                if not connection_ended:
                    await flush()
        except asyncio.CancelledError:
            raise
        except DenialOfServiceError:
            fail(Http2ExchangeError("response_headers_too_large"))
        except H2Error:
            fail(Http2ExchangeError("http2_protocol_error"))
        except Exception as exc:
            fail(exc)

    async def upload():
        offset = 0
        try:
            while offset < len(body):
                await checked()
                if response_ended or error is not None:
                    return
                available = connection.local_flow_control_window(stream_id)
                if available <= 0:
                    window_ready.clear()
                    await wait(window_ready.wait())
                    continue
                size = min(available, connection.max_outbound_frame_size, len(body) - offset)
                end = offset + size
                connection.send_data(
                    stream_id,
                    body[offset:end],
                    end_stream=end == len(body) and not outgoing_trailers,
                )
                offset = end
                await flush()
            if outgoing_trailers:
                await checked()
                if response_ended or error is not None:
                    return
                connection.send_headers(stream_id, outgoing_trailers, end_stream=True)
                await flush()
        except asyncio.CancelledError:
            raise
        except H2Error:
            fail(Http2ExchangeError("http2_protocol_error"))
        except Exception as exc:
            fail(exc)

    async def chunks():
        while True:
            await checked()
            if error is not None:
                raise error
            if buffered:
                payload, flow_length = buffered.popleft()
                yield payload
                await checked()
                if error is not None:
                    raise error
                if not response_ended:
                    connection.acknowledge_received_data(flow_length, stream_id)
                    await flush()
            elif response_ended:
                response.trailers = received_trailers
                return
            else:
                data_ready.clear()
                await wait(data_ready.wait())

    response_body = chunks()
    try:
        await checked()
        connection.initiate_connection()
        await flush()
        await checked()
        outgoing = [
            (b":method", method.encode("ascii")),
            (b":scheme", b"https"),
            (b":authority", authority.encode("ascii")),
            (b":path", target.encode("ascii")),
            (b"content-length", str(len(body)).encode("ascii")),
            *((name.lower().encode("ascii"), value.encode("latin-1")) for name, value in headers),
        ]
        outgoing_trailers = tuple(
            (name.lower().encode("ascii"), value.encode("latin-1")) for name, value in trailers
        )
        if (
            sum(len(name) + len(value) + 32 for name, value in (*outgoing, *outgoing_trailers))
            > max_header_bytes
        ):
            raise Http2ExchangeError("request_headers_too_large")
        on_write()
        connection.send_headers(stream_id, outgoing, end_stream=not body and not outgoing_trailers)
        await flush()
        tasks.append(asyncio.create_task(receive(), name="sandbox-http2-read"))
        if body or outgoing_trailers:
            tasks.append(asyncio.create_task(upload(), name="sandbox-http2-upload"))
        await wait(headers_ready.wait(), idle=False)
        if error is not None:
            raise error
        assert response_headers is not None and response_status is not None
        response = Http2Response(
            response_status, response_headers, response_body, headers_end_stream=headers_end_stream
        )
        yield response
    except H2Error as exc:
        raise Http2ExchangeError("http2_protocol_error") from exc
    finally:
        for task in tasks:
            task.cancel()
        try:
            await response_body.aclose()
        finally:
            await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
