"""MemoryBIO TLS server over one owned asynchronous byte stream."""

from __future__ import annotations

import asyncio
import ssl
from contextlib import asynccontextmanager

from koder_agent.utils.async_tasks import await_owned_task

_RECORD_CHUNK = 16384


class TLSStream:
    """Reader/writer facade; TLS I/O pumps never close another underlying stream."""

    def __init__(self, reader, writer, context, *, check, max_buffer_bytes, close_timeout):
        if max_buffer_bytes < 2 * _RECORD_CHUNK:
            raise ValueError("TLS buffer budget must be at least 32768 bytes")
        self._reader, self._writer = reader, writer
        self._check = check
        self._maximum = max_buffer_bytes
        self._close_timeout = close_timeout
        self._incoming, self._outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        self._ssl = context.wrap_bio(self._incoming, self._outgoing, server_side=True)
        self._plain = bytearray()
        self._input_changed, self._input_space = asyncio.Event(), asyncio.Event()
        self._output_ready, self._output_changed = asyncio.Event(), asyncio.Event()
        self._closed = asyncio.Event()
        self._read_lock, self._drain_lock = asyncio.Lock(), asyncio.Lock()
        self._error: BaseException | None = None
        self._closing = False
        self._handshaken = False
        self._peer_closed = False
        self._cipher_in_flight = 0
        self._close_task = None
        self._tasks = [
            asyncio.create_task(self._receive(), name="sandbox-tls-stream-read"),
            asyncio.create_task(self._send(), name="sandbox-tls-stream-write"),
        ]

    def _ensure_open(self):
        self._check()
        if self._error is not None:
            raise self._error
        if self._closing:
            raise ConnectionError("TLS stream is closing")

    def _updated(self):
        if self._incoming.pending + self._ssl.pending() > self._maximum:
            raise BufferError("TLS input buffer exceeded its byte budget")
        if self._outgoing.pending + self._cipher_in_flight > self._maximum:
            raise BufferError("TLS ciphertext output exceeded its byte budget")
        self._input_space.set()
        if self._outgoing.pending:
            self._output_ready.set()

    def _fail(self, error):
        if self._error is None:
            self._error = error
        self.close()

    async def _receive(self):
        try:
            while not self._closing:
                self._check()
                self._input_space.clear()
                room = self._maximum - self._incoming.pending - self._ssl.pending()
                if room <= 0:
                    await self._input_space.wait()
                    self._check()
                    continue
                data = await self._reader.read(min(_RECORD_CHUNK, room))
                self._check()
                if not data:
                    self._incoming.write_eof()
                    self._input_changed.set()
                    return
                self._incoming.write(data)
                self._input_changed.set()
        except asyncio.CancelledError as exc:
            if not self._closing:
                self._fail(exc)
            raise
        except Exception as exc:
            self._fail(exc)

    async def _send(self):
        try:
            while self._error is None:
                await self._output_ready.wait()
                self._check()
                self._output_ready.clear()
                while self._outgoing.pending:
                    self._check()
                    data = self._outgoing.read(min(_RECORD_CHUNK, self._outgoing.pending))
                    self._cipher_in_flight = len(data)
                    self._writer.write(data)
                    await self._writer.drain()
                    self._check()
                    self._cipher_in_flight = 0
                    self._output_changed.set()
        except asyncio.CancelledError as exc:
            if not self._closing:
                self._fail(exc)
            raise
        except Exception as exc:
            self._fail(exc)
        finally:
            self._cipher_in_flight = 0
            self._output_changed.set()

    async def _wait_input(self):
        self._updated()
        await self._input_changed.wait()
        self._ensure_open()

    async def _wait_output(self, *, closing=False):
        self._updated()
        while self._outgoing.pending or self._cipher_in_flight:
            self._output_changed.clear()
            if self._error is not None:
                raise self._error
            if not closing:
                self._ensure_open()
            await self._output_changed.wait()
            self._check()
        if not closing:
            self._ensure_open()

    async def handshake(self):
        while True:
            self._ensure_open()
            self._input_changed.clear()
            try:
                self._ssl.do_handshake()
                self._handshaken = True
                self._updated()
                await self._wait_output()
                return
            except ssl.SSLWantReadError:
                await self._wait_input()
            except ssl.SSLWantWriteError:
                await self._wait_output()

    async def _read(self, size):
        while True:
            self._ensure_open()
            if self._peer_closed:
                return b""
            self._input_changed.clear()
            try:
                data = self._ssl.read(size)
                self._peer_closed = not data
                self._updated()
                return data
            except ssl.SSLZeroReturnError:
                self._peer_closed = True
                self._updated()
                return b""
            except ssl.SSLWantReadError:
                await self._wait_input()
            except ssl.SSLWantWriteError:
                await self._wait_output()

    async def read(self, n=-1):
        if n == 0:
            return b""
        async with self._read_lock:
            if n > 0:
                return await self._read(min(n, self._maximum))
            result = bytearray()
            while chunk := await self._read(min(_RECORD_CHUNK, self._maximum - len(result) + 1)):
                if len(result) + len(chunk) > self._maximum:
                    raise BufferError("TLS read-to-EOF exceeded its byte budget")
                result.extend(chunk)
            return bytes(result)

    async def readexactly(self, n):
        if n < 0 or n > self._maximum:
            raise ValueError("TLS exact read exceeds its byte budget")
        async with self._read_lock:
            result = bytearray()
            while len(result) < n:
                chunk = await self._read(min(_RECORD_CHUNK, n - len(result)))
                if not chunk:
                    raise asyncio.IncompleteReadError(bytes(result), n)
                result.extend(chunk)
            return bytes(result)

    def write(self, data):
        self._ensure_open()
        if len(self._plain) + len(data) > self._maximum:
            raise BufferError("TLS plaintext output exceeded its byte budget")
        self._plain.extend(data)

    async def drain(self):
        async with self._drain_lock:
            self._ensure_open()
            while self._plain:
                self._ensure_open()
                self._input_changed.clear()
                try:
                    count = self._ssl.write(bytes(self._plain[:_RECORD_CHUNK]))
                    del self._plain[:count]
                    self._updated()
                    await self._wait_output()
                except ssl.SSLWantReadError:
                    await self._wait_input()
                except ssl.SSLWantWriteError:
                    await self._wait_output()
            await self._wait_output()

    def get_extra_info(self, name, default=None):
        return self._ssl if name == "ssl_object" else default

    def is_closing(self):
        return self._closing

    def close(self):
        if self._close_task is None:
            self._closing = True
            self._plain.clear()
            self._input_changed.set()
            self._input_space.set()
            self._output_changed.set()
            self._close_task = asyncio.create_task(
                self._shutdown(), name="sandbox-tls-stream-close"
            )

    async def _shutdown(self):
        try:
            if self._handshaken and self._error is None:
                try:
                    self._check()
                    try:
                        self._ssl.unwrap()
                    except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
                        pass
                    async with asyncio.timeout(self._close_timeout):
                        await self._wait_output(closing=True)
                except (Exception, asyncio.CancelledError):
                    pass
        finally:
            self._writer.close()
            for task in self._tasks:
                task.cancel()
            await await_owned_task(asyncio.gather(*self._tasks, return_exceptions=True))
            try:
                async with asyncio.timeout(self._close_timeout):
                    await self._writer.wait_closed()
            except (Exception, asyncio.CancelledError):
                pass
            self._closed.set()

    async def wait_closed(self):
        if self._close_task is None:
            await self._closed.wait()
        else:
            await await_owned_task(self._close_task)


@asynccontextmanager
async def open_tls_stream(reader, writer, context, *, handshake_timeout, check, max_buffer_bytes):
    stream = TLSStream(
        reader,
        writer,
        context,
        check=check,
        max_buffer_bytes=max_buffer_bytes,
        close_timeout=min(handshake_timeout, 1.0),
    )
    try:
        async with asyncio.timeout(handshake_timeout):
            await stream.handshake()
        yield stream
    finally:
        stream.close()
        await stream.wait_closed()
