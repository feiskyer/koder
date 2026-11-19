"""Bounded WebSocket protocol relay over Gate-owned, already connected streams."""

from __future__ import annotations

import asyncio
import codecs
import logging
from urllib.parse import urlsplit, urlunsplit

from websockets.client import ClientProtocol
from websockets.datastructures import Headers
from websockets.exceptions import PayloadTooBig
from websockets.frames import OP_BINARY, OP_CLOSE, OP_CONT, OP_TEXT, CloseCode
from websockets.headers import parse_subprotocol
from websockets.http11 import Request, Response
from websockets.protocol import OPEN
from websockets.server import ServerProtocol
from websockets.uri import parse_uri

from koder_agent.utils.async_tasks import await_owned_task

_LOGGER = logging.Logger(__name__)
_LOGGER.disabled = True  # Codec debug records would contain authentication headers.
_NORMAL_CLOSES = {1000, 1001, 1005}


class WebSocketError(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _protocol_header(name):
    return name.lower() == "upgrade" or name.lower().startswith("sec-websocket-")


class WebSocketRelay:
    """Terminate two WS endpoints without owning DNS, TLS, or reconnect policy.

    Counters charge the actual upstream handshake, then each received WS wire
    byte on its original direction. Re-encoding a forwarded frame isn't charged
    twice. Locally generated control replies are charged in their send direction.
    """

    status = 101
    http_version = "HTTP/1.1"
    is_sse = False
    upstream_method = "GET"

    def __init__(self, method, url, headers, *, extended_connect=False):
        self.extended_connect = extended_connect
        self.complete = False
        self.request_bytes = 0
        self.received_bytes = 0
        self.headers = ()
        self.redactor = None
        self.credential_redacted = False
        self._request = None
        self._pending = []
        self._decoders = [None, None]
        self._locks = [asyncio.Lock(), asyncio.Lock()]
        try:
            if method != ("CONNECT" if extended_connect else "GET"):
                raise ValueError
            parts = urlsplit(url)
            scheme = {"https": "wss", "http": "ws", "wss": "wss", "ws": "ws"}[parts.scheme]
            uri = parse_uri(
                urlunsplit((scheme, parts.netloc, parts.path, parts.query, parts.fragment))
            )
            if uri.user_info is not None:
                raise ValueError
            values = Headers(headers)
            if values.get_all("Transfer-Encoding") or any(
                value != "0" for value in values.get_all("Content-Length")
            ):
                raise ValueError
            subprotocols = [
                item
                for value in values.get_all("Sec-WebSocket-Protocol")
                for item in parse_subprotocol(value)
            ]
            if extended_connect:
                if values.get_all("Connection") or values.get_all("Upgrade"):
                    raise ValueError
                if values["Sec-WebSocket-Version"] != "13":
                    raise ValueError
                # RFC 8441 has no key/accept handshake. The H2 response callback
                # opens the stream; this endpoint only receives masked WS frames.
                self._downstream = ServerProtocol(state=OPEN, extensions=None, logger=_LOGGER)
            else:
                self._downstream = ServerProtocol(extensions=None, logger=_LOGGER)
                # Feed the ordinary opening request so its parser is positioned at
                # WS frames. accept() alone doesn't advance the HTTP parsing state.
                self._downstream.receive_data(Request(uri.resource_name, values).serialize())
                events = self._downstream.events_received()
                if len(events) != 1 or not isinstance(events[0], Request):
                    raise ValueError
                self._down_request = events[0]
                accepted = self._downstream.accept(self._down_request)
                if accepted.status_code != 101 or self._downstream.handshake_exc is not None:
                    raise ValueError
            self._upstream = ClientProtocol(
                uri, extensions=None, subprotocols=subprotocols or None, logger=_LOGGER
            )
            self.application_headers = tuple(
                (name, value) for name, value in headers if not _protocol_header(name)
            )
        except Exception:
            raise WebSocketError("invalid_websocket_handshake") from None

    def prepare_request(self, prepared_headers):
        if self._request is not None:
            raise WebSocketError("websocket_request_already_prepared")
        request = self._upstream.connect()
        for name, value in prepared_headers:
            if _protocol_header(name) or name.lower() in {
                "host",
                "connection",
                "proxy-authorization",
                "transfer-encoding",
                "content-length",
            }:
                raise WebSocketError("websocket_protected_header")
            request.headers[name] = value
        self._request = request
        return tuple(request.headers.raw_items())

    def _remaining(self):
        remaining = self.deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise WebSocketError("websocket_deadline_exceeded")
        return remaining

    async def _check(self):
        self._remaining()
        try:
            async with asyncio.timeout_at(self.deadline):
                await self._check_callback()
        except TimeoutError:
            raise WebSocketError("websocket_deadline_exceeded") from None
        except PermissionError:
            raise WebSocketError("websocket_authority_changed") from None
        self._remaining()

    def _charge(self, direction, amount):
        if direction == 0:
            self.request_bytes += amount
            if self.request_bytes > self._limits[0]:
                raise WebSocketError("websocket_request_too_large")
        else:
            self.received_bytes += amount
            if self.received_bytes > self._limits[1]:
                raise WebSocketError("websocket_response_too_large")

    async def _wait(self, operation):
        while True:
            await self._check()
            remaining = min(
                self._remaining(),
                self._last_activity + self._read_timeout - asyncio.get_running_loop().time(),
            )
            if remaining <= 0:
                raise WebSocketError("websocket_idle_timeout")
            try:
                result = await asyncio.wait_for(operation(), remaining)
            except TimeoutError:
                self._remaining()
                if asyncio.get_running_loop().time() >= self._last_activity + self._read_timeout:
                    raise WebSocketError("websocket_idle_timeout") from None
                continue
            await self._check()
            return result

    async def _write(self, side, chunks, *, charge, closing=False):
        await self._check()
        payloads = [data for data in chunks if data]
        if charge:
            self._charge(1 - side, sum(map(len, payloads)))
        if payloads:
            if side == 1 and not self._written:
                self._written = True
                self._on_write()
            for data in payloads:
                self._writers[side].write(data)

            async def drain():
                try:
                    await self._writers[side].drain()
                except ConnectionError:
                    if not closing:
                        raise
                    # A TLS peer may flush its Close reply and close the socket
                    # before drain resumes. Keep the read pumps alive to confirm
                    # both normal WS closing handshakes. EOF without that reply,
                    # a deadline, or an abnormal close still fails the session.

            await self._wait(drain)
            self._last_activity = asyncio.get_running_loop().time()
        # SEND_EOF is handled by relay's bounded close coordination rather than
        # TCP write_eof(), which isn't available on TLS streams.

    @staticmethod
    def _parser_error(protocol):
        if protocol.parser_exc is not None:
            if isinstance(protocol.parser_exc, PayloadTooBig):
                raise WebSocketError("websocket_frame_or_message_too_large")
            raise WebSocketError("websocket_protocol_error")

    async def open(
        self,
        upstream_reader,
        upstream_writer,
        *,
        deadline,
        read_timeout,
        check,
        on_write,
        max_request_bytes,
        max_response_bytes,
        max_header_bytes,
    ):
        if self._request is None:
            raise WebSocketError("websocket_request_not_prepared")
        self.deadline, self._read_timeout = deadline, read_timeout
        self._check_callback, self._on_write = check, on_write
        self._limits = (max_request_bytes, max_response_bytes)
        self._readers, self._writers = [None, upstream_reader], [None, upstream_writer]
        self._last_activity = asyncio.get_running_loop().time()
        self._written = False
        self._upstream.max_message_size = self._upstream.max_fragment_size = max_response_bytes
        self._downstream.max_message_size = self._downstream.max_fragment_size = max_request_bytes
        try:
            self._upstream.send_request(self._request)
            outgoing = self._upstream.data_to_send()
            if sum(map(len, outgoing)) > max_header_bytes:
                raise WebSocketError("websocket_headers_too_large")
            await self._write(1, outgoing, charge=True)
            head = bytearray()
            while True:
                data = await self._wait(
                    lambda: upstream_reader.read(min(16384, max_header_bytes + 1 - len(head)))
                )
                if not data:
                    raise WebSocketError("websocket_handshake_incomplete")
                self._last_activity = asyncio.get_running_loop().time()
                self._charge(1, len(data))
                head.extend(data)
                boundary = head.find(b"\r\n\r\n")
                if (
                    boundary < 0 and len(head) > max_header_bytes
                ) or boundary + 4 > max_header_bytes:
                    raise WebSocketError("websocket_headers_too_large")
                self._upstream.receive_data(data)
                pending = self._upstream.data_to_send()
                events = self._upstream.events_received()
                await self._write(1, pending, charge=True)
                if self._upstream.handshake_exc is not None:
                    raise WebSocketError("websocket_handshake_rejected")
                self._parser_error(self._upstream)
                responses = [event for event in events if isinstance(event, Response)]
                if responses:
                    if responses[0].status_code != 101:
                        raise WebSocketError("websocket_handshake_rejected")
                    self.headers = tuple(responses[0].headers.raw_items())
                    self._pending = [event for event in events if not isinstance(event, Response)]
                    return self
        except WebSocketError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception:
            raise WebSocketError("websocket_handshake_failed") from None

    async def _receive(self, side, data):
        async with self._locks[side]:
            await self._check()
            self._charge(side, len(data))
            protocol = (self._downstream, self._upstream)[side]
            protocol.receive_data(data)
            pending = protocol.data_to_send()
            events = protocol.events_received()
            await self._write(
                side,
                pending,
                charge=True,
                closing=(
                    protocol.parser_exc is None
                    and protocol.close_sent is not None
                    and protocol.close_sent.code in _NORMAL_CLOSES
                    and any(event.opcode == OP_CLOSE for event in events)
                ),
            )
            self._parser_error(protocol)
            return events

    async def _frames(self, side, events):
        protocol, destination = (
            (self._downstream, self._upstream) if side == 0 else (self._upstream, self._downstream)
        )
        for event in events:
            await self._check()
            if event.opcode in (OP_TEXT, OP_BINARY, OP_CONT):
                try:
                    if event.opcode == OP_TEXT:
                        self._decoders[side] = codecs.getincrementaldecoder("utf-8")("strict")
                    if self._decoders[side] is not None:
                        self._decoders[side].decode(event.data, final=event.fin)
                        if event.fin:
                            self._decoders[side] = None
                except UnicodeDecodeError:
                    async with self._locks[side]:
                        protocol.fail(CloseCode.INVALID_DATA, "")
                        await self._write(side, protocol.data_to_send(), charge=True)
                    raise WebSocketError("websocket_invalid_utf8") from None
                async with self._locks[1 - side]:
                    await self._check()
                    if destination.state is not OPEN:
                        raise WebSocketError("websocket_data_after_close")
                    send = {
                        OP_TEXT: destination.send_text,
                        OP_BINARY: destination.send_binary,
                        OP_CONT: destination.send_continuation,
                    }[event.opcode]
                    data = event.data
                    if side == 1 and self.redactor is not None:
                        # Equal-length masks keep message sizes; FIN releases the tail.
                        data, _ = self.redactor.feed(data, final=event.fin)
                        self.credential_redacted = self.redactor.redacted
                    send(data, fin=event.fin)
                    await self._write(1 - side, destination.data_to_send(), charge=False)
            elif event.opcode == OP_CLOSE:
                async with self._locks[1 - side]:
                    await self._check()
                    if destination.state is OPEN:
                        close = protocol.close_rcvd
                        reason = close.reason
                        if side == 1 and self.redactor is not None and reason:
                            masked, _ = self.redactor.redact(reason.encode())
                            reason = masked.decode()
                            self.credential_redacted = self.redactor.redacted
                        destination.send_close(None if close.code == 1005 else close.code, reason)
                        await self._write(
                            1 - side,
                            destination.data_to_send(),
                            charge=False,
                            closing=close.code in _NORMAL_CLOSES,
                        )
                return True
        return False

    async def _pump(self, side, initial):
        events = (
            await self._receive(side, initial) if initial else (self._pending if side == 1 else [])
        )
        if await self._frames(side, events):
            return
        while True:
            data = await self._wait(lambda: self._readers[side].read(16384))
            if not data:
                raise WebSocketError("websocket_incomplete_close")
            self._last_activity = asyncio.get_running_loop().time()
            if await self._frames(side, await self._receive(side, data)):
                return

    async def relay(
        self, downstream_reader, downstream_writer, initial_bytes=b"", *, send_headers=None
    ):
        self._readers[0], self._writers[0] = downstream_reader, downstream_writer
        tasks = []
        try:
            await self._check()
            selected = self._upstream.subprotocol
            application = tuple(
                (name, value)
                for name, value in self.headers
                if not _protocol_header(name)
                and name.lower()
                not in {"connection", "content-length", "transfer-encoding", "date"}
            )
            if self.extended_connect:
                if send_headers is None:
                    raise WebSocketError("websocket_response_callback_required")
                response_headers = application + (
                    (("sec-websocket-protocol", selected),) if selected is not None else ()
                )
                async with asyncio.timeout_at(self.deadline):
                    await send_headers(200, response_headers, deadline=self.deadline)
                await self._check()
                self._last_activity = asyncio.get_running_loop().time()
            else:
                self._downstream.available_subprotocols = (
                    [selected] if selected is not None else None
                )
                response = self._downstream.accept(self._down_request)
                if response.status_code != 101:
                    raise WebSocketError("websocket_handshake_rejected")
                for name, value in application:
                    response.headers[name] = value
                self._downstream.send_response(response)
                await self._write(0, self._downstream.data_to_send(), charge=False)
            tasks = [
                asyncio.create_task(
                    self._pump(side, initial_bytes if side == 0 else b""),
                    name=f"sandbox-websocket-{side}",
                )
                for side in (0, 1)
            ]
            await asyncio.gather(*tasks)
            await self._check()
            self.complete = all(
                protocol.parser_exc is None
                and protocol.close_rcvd is not None
                and protocol.close_sent is not None
                and protocol.close_rcvd.code in _NORMAL_CLOSES
                and protocol.close_sent.code in _NORMAL_CLOSES
                for protocol in (self._downstream, self._upstream)
            )
            if not self.complete:
                raise WebSocketError("websocket_abnormal_close")
        except WebSocketError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception:
            raise WebSocketError("websocket_transport_failed") from None
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
