"""Real TLS/native h2 peers exercise upload, response flow control and ownership."""

from __future__ import annotations

import asyncio
import random
import ssl
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import DataReceived, RequestReceived, StreamEnded, TrailersReceived

from koder_agent.harness.sandbox.http2_client import Http2ExchangeError, exchange_http2
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


@asynccontextmanager
async def native_peer(
    tls, *, mode="normal", response=b"accepted", extra_headers=(), response_trailers=()
):
    state = SimpleNamespace(
        body=bytearray(),
        headers=None,
        trailers=(),
        response_trailer_wire_bytes=0,
        push_enabled=None,
        response_sent=0,
        ready=asyncio.Event(),
        stalled=asyncio.Event(),
        release=asyncio.Event(),
        errors=[],
    )
    tasks, writers = set(), set()

    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        writers.add(writer)
        protocol = H2Connection(config=H2Configuration(client_side=False, header_encoding=None))
        sending = False
        sent_headers = False
        ended = False
        try:
            assert writer.get_extra_info("ssl_object").selected_alpn_protocol() == "h2"
            protocol.initiate_connection()
            writer.write(protocol.data_to_send())
            await writer.drain()
            while payload := await reader.read(16384):
                stop = False
                for event in protocol.receive_data(payload):
                    if isinstance(event, RequestReceived):
                        state.headers = dict(event.headers)
                        state.push_enabled = protocol.remote_settings.enable_push
                        state.ready.set()
                        if mode == "reset":
                            protocol.reset_stream(1, error_code=8)
                            stop = True
                        elif mode == "goaway":
                            protocol.close_connection(error_code=0, last_stream_id=1)
                            stop = True
                        elif mode in ("early", "eof"):
                            sending = True
                    elif isinstance(event, DataReceived):
                        state.body.extend(event.data)
                        if mode != "early" and mode != "stall":
                            protocol.acknowledge_received_data(event.flow_controlled_length, 1)
                    elif isinstance(event, TrailersReceived):
                        state.trailers = tuple(event.headers)
                    elif isinstance(event, StreamEnded) and mode in (
                        "normal",
                        "trailers",
                        "truncated-trailers",
                    ):
                        sending = True
                if mode == "pause" and state.headers is not None:
                    protocol.send_headers(1, [(b":status", b"200")])
                    protocol.send_data(1, b"first")
                    writer.write(protocol.data_to_send())
                    await writer.drain()
                    await state.release.wait()
                    protocol.send_data(1, b"last", end_stream=True)
                    writer.write(protocol.data_to_send())
                    await writer.drain()
                    break
                if sending:
                    if not sent_headers:
                        protocol.send_headers(
                            1,
                            [(b":status", b"413" if mode == "early" else b"200"), *extra_headers],
                            end_stream=not response and not response_trailers,
                        )
                        sent_headers = True
                        ended = not response and not response_trailers
                    while state.response_sent < len(response):
                        available = protocol.local_flow_control_window(1)
                        if available <= 0:
                            state.stalled.set()
                            break
                        start = state.response_sent
                        size = min(
                            available, protocol.max_outbound_frame_size, len(response) - start
                        )
                        state.response_sent += size
                        ended = (
                            state.response_sent == len(response)
                            and mode != "eof"
                            and not response_trailers
                        )
                        protocol.send_data(1, response[start : start + size], end_stream=ended)
                    if state.response_sent == len(response) and response_trailers:
                        writer.write(protocol.data_to_send())
                        await writer.drain()
                        await state.release.wait()
                        protocol.send_headers(1, response_trailers, end_stream=True)
                        tail_wire = protocol.data_to_send()
                        state.response_trailer_wire_bytes = len(tail_wire)
                        writer.write(tail_wire[:-1] if mode == "truncated-trailers" else tail_wire)
                        await writer.drain()
                        break
                    if ended:
                        sending = False
                        if mode == "early":
                            protocol.reset_stream(1, error_code=0)
                            stop = True
                        elif mode == "normal":
                            protocol.close_connection(error_code=0, last_stream_id=1)
                            stop = True
                writer.write(protocol.data_to_send())
                await writer.drain()
                if stop or mode == "eof" and sent_headers:
                    break
        except (ConnectionError, asyncio.CancelledError):
            pass
        except Exception as exc:
            state.errors.append(exc)
        finally:
            writer.close()
            try:
                async with asyncio.timeout(1):
                    await writer.wait_closed()
            except (TimeoutError, ConnectionError, ssl.SSLError):
                pass
            writers.discard(writer)
            tasks.discard(task)

    tls[0].set_alpn_protocols(["h2"])
    tls[1].set_alpn_protocols(["h2"])
    server = await asyncio.start_server(handle, "127.0.0.1", 0, ssl=tls[0])
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", server.sockets[0].getsockname()[1], ssl=tls[1], server_hostname="api.test"
    )
    try:
        yield reader, writer, state
    finally:
        writer.close()
        try:
            async with asyncio.timeout(1):
                await writer.wait_closed()
        except (TimeoutError, ConnectionError, ssl.SSLError):
            pass
        server.close()
        await server.wait_closed()
        for transport in writers:
            transport.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tuple(tasks), return_exceptions=True)
    assert not state.errors, state.errors


def exchange(
    reader,
    writer,
    *,
    body=b"",
    headers=(("x-request", "one"),),
    check=None,
    on_write=None,
    **options,
):
    async def allowed():
        pass

    return exchange_http2(
        reader,
        writer,
        method="POST",
        authority="api.test",
        target="/upload?case=h2",
        headers=headers,
        body=body,
        check=check or allowed,
        on_write=on_write or (lambda: None),
        **{
            "deadline": asyncio.get_running_loop().time() + 5,
            "read_timeout": 2,
            "max_response_bytes": 300000,
            "max_header_bytes": 16384,
            **options,
        },
    )


def owned_tasks():
    return [task for task in asyncio.all_tasks() if task.get_name().startswith("sandbox-http2-")]


@pytest.mark.asyncio
async def test_large_post_respects_both_windows_and_response_backpressure(tls_contexts):
    upload = b"request-" * 25000
    response = b"reply-" * 25000
    writes = []
    async with native_peer(tls_contexts, response=response) as (reader, writer, peer):
        async with exchange(
            reader, writer, body=upload, on_write=lambda: writes.append("headers"), read_timeout=0.1
        ) as received:
            assert received.status == 200
            await asyncio.wait_for(peer.stalled.wait(), 1)
            assert peer.response_sent <= 65535  # No DATA acknowledgment before consumption.
            await asyncio.sleep(0.15)  # Consumer backpressure is not upstream inactivity.
            assert b"".join([part async for part in received.body]) == response
        assert bytes(peer.body) == upload
        assert peer.headers[b":method"] == b"POST"
        assert peer.headers[b":path"] == b"/upload?case=h2"
        assert peer.headers[b"content-length"] == str(len(upload)).encode()
        assert b"te" not in peer.headers
        assert peer.push_enabled == 0 and writes == ["headers"]
        assert not owned_tasks()  # This peer closes TLS after the final GOAWAY.


@pytest.mark.asyncio
async def test_early_response_does_not_wait_for_stalled_large_upload(tls_contexts):
    response = b"early rejection" * 9000
    async with native_peer(tls_contexts, mode="early", response=response) as (reader, writer, peer):
        async with exchange(
            reader, writer, body=b"x" * 200000, trailers=(("x-not-sent", "tail"),)
        ) as received:
            assert received.status == 413
            assert b"".join([part async for part in received.body]) == response
        assert len(peer.body) <= 65535
        assert peer.trailers == ()
        assert not owned_tasks()  # This peer closes TLS after the NO_ERROR reset.


@pytest.mark.asyncio
async def test_consumer_holding_last_buffered_chunk_does_not_trigger_read_timeout(tls_contexts):
    consumer = asyncio.current_task()

    async def yielding_check():
        # Model a guard whose background check finishes after the consumer has
        # taken the queued chunk. No private protocol state is involved.
        await asyncio.sleep(0 if asyncio.current_task() is consumer else 0.02)

    async with native_peer(tls_contexts, mode="pause") as (reader, writer, peer):
        async with exchange(reader, writer, check=yielding_check, read_timeout=0.05) as received:
            assert await anext(received.body) == b"first"
            await asyncio.sleep(0.15)
            peer.release.set()
            assert b"".join([part async for part in received.body]) == b"last"
        assert not owned_tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,reason",
    [("reset", "upstream_reset"), ("goaway", "upstream_goaway"), ("eof", "incomplete_response")],
)
async def test_reset_goaway_and_missing_end_stream_are_not_completion(tls_contexts, mode, reason):
    async with native_peer(tls_contexts, mode=mode) as (reader, writer, _):
        with pytest.raises(Http2ExchangeError, match=reason):
            async with exchange(reader, writer) as response:
                _ = [part async for part in response.body]
        assert not owned_tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["body", "headers"])
async def test_response_body_and_decoded_header_limits(tls_contexts, limit):
    async with native_peer(
        tls_contexts, response=b"x" * 500, extra_headers=((b"x-wide", b"y" * 600),)
    ) as (reader, writer, _):
        options = {"max_response_bytes": 100} if limit == "body" else {"max_header_bytes": 512}
        with pytest.raises(
            Http2ExchangeError, match="response_too_large|response_headers_too_large"
        ):
            async with exchange(reader, writer, **options) as response:
                _ = [part async for part in response.body]
        assert not owned_tasks()


@pytest.mark.asyncio
async def test_flow_control_stall_times_out_without_retry(tls_contexts):
    async with native_peer(tls_contexts, mode="stall") as (reader, writer, peer):
        with pytest.raises(TimeoutError):
            async with exchange(reader, writer, body=b"x" * 200000, read_timeout=0.1):
                pytest.fail("stall peer must not send response headers")
        assert len(peer.body) == 65535
        assert not writer.is_closing() and not owned_tasks()


@pytest.mark.asyncio
async def test_cancellation_joins_upload_and_reader_without_closing_gate_socket(tls_contexts):
    async with native_peer(tls_contexts, mode="stall") as (reader, writer, peer):

        async def request():
            async with exchange(reader, writer, body=b"x" * 200000):
                pytest.fail("stall peer must not send response headers")

        task = asyncio.create_task(request())
        await asyncio.wait_for(peer.ready.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not writer.is_closing() and not owned_tasks()


@pytest.mark.asyncio
async def test_failed_admission_never_marks_or_sends_request_headers(tls_contexts):
    writes = []

    async def denied():
        raise PermissionError("synthetic owner revoked")

    async with native_peer(tls_contexts) as (reader, writer, peer):
        with pytest.raises(PermissionError, match="revoked"):
            async with exchange(reader, writer, check=denied, on_write=lambda: writes.append(1)):
                pytest.fail("revoked admission must not yield a response")
        assert not writes and peer.headers is None
        assert not writer.is_closing() and not owned_tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"", b"request body"], ids=["empty-body", "with-body"])
async def test_request_and_response_trailers_span_frames_and_remain_separate(tls_contexts, body):
    value = random.Random(7).randbytes(20000).hex()
    request_tail = (("x-request-tail", value),)
    response_tail = ((b"grpc-status", b"0"), (b"x-response-tail", value.encode()))
    writes = []
    async with native_peer(
        tls_contexts, mode="trailers", response=b"reply", response_trailers=response_tail
    ) as (reader, writer, peer):

        def record(data):
            writes.append(len(data))
            writer.write(data)

        observed_writer = SimpleNamespace(write=record, drain=writer.drain)
        async with exchange(
            reader,
            observed_writer,
            body=body,
            trailers=request_tail,
            headers=(("x-request", "one"), ("te", "trailers")),
            max_header_bytes=65536,
        ) as received:
            assert not received.headers_end_stream
            assert received.trailers == ()
            assert await anext(received.body) == b"reply"
            assert received.trailers == ()
            peer.release.set()
            assert b"".join([part async for part in received.body]) == b""
            assert received.trailers == tuple(
                (name.decode(), value.decode()) for name, value in response_tail
            )
            assert not any(
                name in {"grpc-status", "x-response-tail"} for name, _ in received.headers
            )
        assert peer.headers[b"te"] == b"trailers"
        assert bytes(peer.body) == body
        assert peer.trailers == ((b"x-request-tail", value.encode()),)
        assert max(writes) > 16384 + 9 and peer.response_trailer_wire_bytes > 16384 + 9
        assert not owned_tasks()


@pytest.mark.asyncio
async def test_headers_end_stream_preserves_grpc_trailers_only_shape(tls_contexts):
    async with native_peer(tls_contexts, response=b"", extra_headers=((b"grpc-status", b"0"),)) as (
        reader,
        writer,
        _,
    ):
        async with exchange(reader, writer) as received:
            assert received.headers_end_stream
            assert ("grpc-status", "0") in received.headers
            assert [part async for part in received.body] == []
            assert received.trailers == ()


@pytest.mark.asyncio
async def test_trailer_header_budget_accumulates_with_initial_headers(tls_contexts):
    # The trailer block is 494 decoded bytes on its own; initial :status adds 42.
    trailers = ((b"x-one", b"x" * 210), (b"x-two", b"y" * 210))
    async with native_peer(
        tls_contexts, mode="trailers", response=b"first", response_trailers=trailers
    ) as (reader, writer, peer):
        async with exchange(reader, writer, max_header_bytes=512) as received:
            assert await anext(received.body) == b"first"
            peer.release.set()
            with pytest.raises(Http2ExchangeError, match="response_headers_too_large"):
                _ = [part async for part in received.body]
            assert received.trailers == ()


@pytest.mark.asyncio
async def test_truncated_trailer_frame_is_not_published_as_complete(tls_contexts):
    async with native_peer(
        tls_contexts,
        mode="truncated-trailers",
        response=b"first",
        response_trailers=((b"grpc-status", b"0"),),
    ) as (reader, writer, peer):
        async with exchange(reader, writer) as received:
            assert await anext(received.body) == b"first"
            peer.release.set()
            with pytest.raises(Http2ExchangeError, match="incomplete_response"):
                _ = [part async for part in received.body]
            assert received.trailers == () and not received.headers_end_stream


@pytest.mark.asyncio
async def test_request_wire_header_budget_includes_pseudo_headers_and_trailers(tls_contexts):
    writes = []
    async with native_peer(tls_contexts) as (reader, writer, peer):
        with pytest.raises(Http2ExchangeError, match="request_headers_too_large"):
            async with exchange(
                reader,
                writer,
                trailers=(("x-request-tail", "x" * 400),),
                max_header_bytes=512,
                on_write=lambda: writes.append(1),
            ):
                pytest.fail("oversized request must not send HEADERS")
        assert peer.headers is None and not writes
        assert not owned_tasks()
