"""Zero-interface forced proxy: a byte relay over a workspace stdio process.

The guest has no external network interface. A pinned, stdlib-only guest
relay listens on guest loopback; each accepted connection becomes one framed
stream over the stdio pipe, and the host connects every stream to one fixed
local forward proxy. ``OPEN`` carries no address, so the guest cannot choose
a host destination, and every request still needs the phase's proxy
credentials. The relay holds no CA key and no Vault secret.

Frames use a 10-byte big-endian header ``!BBHIH`` (magic 0x4B, type, flags,
stream id, length) and at most 32 KiB of payload. Each direction of a stream
has a 64 KiB credit window that is returned only after the receiver's socket
write has drained. Any protocol violation stops the relay; it never falls
back to direct networking.
"""

from __future__ import annotations

import asyncio
import hashlib
import struct
from collections.abc import Callable
from contextlib import suppress
from urllib.parse import urlsplit

from koder_agent.utils.async_tasks import await_owned_task

MAGIC = 0x4B
HEADER = struct.Struct("!BBHIH")
READY, OPEN, OPENED, DATA, ACK, EOF, RST, PING, PONG = range(1, 10)
MAX_PAYLOAD = 32768
WINDOW = 2 * MAX_PAYLOAD
MAX_STREAMS = 32
RST_BUSY, RST_CONNECT, RST_ABORT = 1, 2, 3

# Runs inside compute as ``python3 -I -c GUEST_RELAY``: stdlib only, Python 3.8+.
GUEST_RELAY = r"""
import asyncio,os,struct,sys
H=struct.Struct("!BBHIH");M=0x4B;P=32768;W=65536;S=32
READY,OPEN,OPENED,DATA,ACK,EOF,RST,PING,PONG=range(1,10)
def die():os._exit(3)
class Stream:
 def __init__(s,r,sid,reader,writer):
  s.r,s.sid,s.reader,s.writer=r,sid,reader,writer;s.credit=W;s.inbound=bytearray();s.unacked=0
  s.opened=asyncio.Event();s.wake=asyncio.Event();s.more=asyncio.Event();s.eof=s.reset=s.ok=False
 def frame(s,kind,data):
  if kind==OPENED:
   if s.ok or data:die()
   s.ok=True;s.opened.set()
  elif kind==DATA:
   if not s.ok or s.eof or not data or s.unacked+len(data)>W:die()
   s.inbound+=data;s.unacked+=len(data);s.wake.set()
  elif kind==ACK:
   if len(data)!=4:die()
   n=struct.unpack("!I",data)[0]
   if not n or s.credit+n>W:die()
   s.credit+=n;s.more.set()
  elif kind==EOF:
   if not s.ok or data or s.eof:die()
   s.eof=True;s.wake.set()
  elif kind==RST:
   s.reset=True
   for e in(s.opened,s.wake,s.more):e.set()
  else:die()
 async def up(s):
  while True:
   while not s.credit and not s.reset:
    s.more.clear();await s.more.wait()
   if s.reset:return
   data=await s.reader.read(min(P,s.credit))
   if s.reset:return
   if not data:
    await s.r.send(EOF,s.sid);return
   s.credit-=len(data);await s.r.send(DATA,s.sid,data)
 async def down(s):
  while True:
   while not s.inbound and not s.eof and not s.reset:
    s.wake.clear();await s.wake.wait()
   if s.reset:return
   if s.inbound:
    data=bytes(s.inbound);del s.inbound[:]
    s.writer.write(data);await s.writer.drain();s.unacked-=len(data)
    await s.r.send(ACK,s.sid,struct.pack("!I",len(data)));continue
   if s.writer.can_write_eof():s.writer.write_eof()
   return
 async def run(s):
  try:
   await s.r.send(OPEN,s.sid);await s.opened.wait()
   if not s.reset:await asyncio.gather(s.up(),s.down())
  except Exception:
   if not s.reset:
    s.reset=True
    try:await s.r.send(RST,s.sid,b"\x03")
    except Exception:pass
  finally:
   s.r.streams.pop(s.sid,None);s.writer.close()
class Relay:
 def __init__(r,reader,writer):r.reader,r.writer=reader,writer;r.streams={};r.next=1;r.lock=asyncio.Lock()
 async def send(r,kind,sid,data=b""):
  async with r.lock:
   r.writer.write(H.pack(M,kind,0,sid,len(data))+data);await r.writer.drain()
 async def accept(r,reader,writer):
  if len(r.streams)>=S:
   writer.close();return
  sid=r.next;r.next+=1;r.streams[sid]=st=Stream(r,sid,reader,writer);await st.run()
 async def control(r):
  while True:
   m,kind,flags,sid,n=H.unpack(await r.reader.readexactly(H.size))
   if m!=M or flags or n>P:die()
   data=await r.reader.readexactly(n) if n else b""
   if kind==PING:
    if sid or n!=8:die()
    await r.send(PONG,0,data);continue
   if not 0<sid<r.next:die()
   st=r.streams.get(sid)
   if st is not None:st.frame(kind,data)
async def main():
 loop=asyncio.get_running_loop();reader=asyncio.StreamReader(limit=1<<17)
 await loop.connect_read_pipe(lambda:asyncio.StreamReaderProtocol(reader),sys.stdin.buffer)
 t,p=await loop.connect_write_pipe(asyncio.streams.FlowControlMixin,sys.stdout.buffer)
 relay=Relay(reader,asyncio.StreamWriter(t,p,None,loop))
 server=await asyncio.start_server(relay.accept,"127.0.0.1",0)
 await relay.send(READY,0,struct.pack("!H",server.sockets[0].getsockname()[1]))
 try:await relay.control()
 except asyncio.IncompleteReadError:pass
 os._exit(0)
asyncio.run(main())
"""
GUEST_RELAY_SHA256 = "96b565c8a50ba4f37c8dba6f8451f50869c57a9550103e2616480b0e10aa50ff"


def guest_relay_argv(python: str = "python3") -> list[str]:
    """The pinned relay command; a modified script never reaches compute."""
    if hashlib.sha256(GUEST_RELAY.encode()).hexdigest() != GUEST_RELAY_SHA256:
        raise RelayError("guest relay source does not match its pinned digest")
    return [python, "-I", "-c", GUEST_RELAY]


def frame(kind: int, stream_id: int = 0, payload: bytes = b"") -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("relay frame payload exceeds 32 KiB")
    return HEADER.pack(MAGIC, kind, 0, stream_id, len(payload)) + payload


class RelayError(RuntimeError):
    """The relay failed closed; its streams are gone and nothing is replayed."""


class _Stream:
    def __init__(self, relay: ControlPipeProxyRelay, stream_id: int):
        self.relay, self.id = relay, stream_id
        self.credit = relay.window
        self.inbound = bytearray()
        self.unacked = 0
        self.remote_eof = self.reset = False
        self.wake, self.more = asyncio.Event(), asyncio.Event()
        self.writer = None
        self.task: asyncio.Task | None = None

    def frame(self, kind: int, payload: bytes) -> None:
        if kind == DATA:
            if (
                self.writer is None
                or self.remote_eof
                or not payload
                or self.unacked + len(payload) > self.relay.window
            ):
                raise RelayError("relay data exceeded its stream credit")
            self.inbound += payload
            self.unacked += len(payload)
            self.wake.set()
        elif kind == ACK:
            if len(payload) != 4:
                raise RelayError("malformed relay acknowledgement")
            (count,) = struct.unpack("!I", payload)
            if not count or self.credit + count > self.relay.window:
                raise RelayError("relay acknowledgement exceeds data sent")
            self.credit += count
            self.more.set()
        elif kind == EOF:
            if payload or self.remote_eof or self.writer is None:
                raise RelayError("unexpected relay end of stream")
            self.remote_eof = True
            self.wake.set()
        elif kind == RST:
            self.abort()
        else:
            raise RelayError("unexpected relay frame for an open stream")

    def abort(self) -> None:
        self.reset = True
        self.wake.set()
        self.more.set()
        if self.writer is not None:
            self.writer.transport.abort()

    async def run(self) -> None:
        relay = self.relay
        try:
            try:
                async with asyncio.timeout(relay.connect_timeout):
                    reader, self.writer = await relay.connect()
            except (OSError, TimeoutError):
                await relay.send(RST, self.id, bytes([RST_CONNECT]))
                return
            await relay.send(OPENED, self.id)
            await asyncio.gather(self._upstream(reader), self._downstream())
        except RelayError:
            raise
        except (OSError, ConnectionError, asyncio.IncompleteReadError):
            if not self.reset and not relay.closed:
                self.reset = True
                with suppress(Exception):
                    await relay.send(RST, self.id, bytes([RST_ABORT]))
        finally:
            relay.streams.pop(self.id, None)
            if self.writer is not None:
                self.writer.close()

    async def _upstream(self, reader) -> None:
        """Proxy to guest: read only while credit remains, so TCP applies backpressure."""
        while True:
            while not self.credit and not self.reset:
                self.more.clear()
                await self.more.wait()
            if self.reset:
                return
            data = await reader.read(min(MAX_PAYLOAD, self.credit))
            if self.reset:
                return
            if not data:
                await self.relay.send(EOF, self.id)
                return
            self.credit -= len(data)
            await self.relay.send(DATA, self.id, data)

    async def _downstream(self) -> None:
        """Guest to proxy: acknowledge bytes only after the socket write drained."""
        while True:
            while not self.inbound and not self.remote_eof and not self.reset:
                self.wake.clear()
                await self.wake.wait()
            if self.reset:
                return
            if self.inbound:
                data = bytes(self.inbound)
                del self.inbound[:]
                self.writer.write(data)
                await self.writer.drain()
                self.unacked -= len(data)
                await self.relay.send(ACK, self.id, struct.pack("!I", len(data)))
                continue
            if self.writer.can_write_eof():
                self.writer.write_eof()
            return


class ControlPipeProxyRelay:
    """Host end of one guest relay process, bound to one fixed proxy endpoint."""

    def __init__(
        self,
        process,
        *,
        proxy_port: int,
        proxy_host: str = "127.0.0.1",
        python: str = "python3",
        max_streams: int = MAX_STREAMS,
        window: int = WINDOW,
        ready_timeout: float = 30,
        connect_timeout: float = 10,
        on_failure: Callable[[str], None] | None = None,
    ):
        if proxy_host not in {"127.0.0.1", "::1"} or not 0 < proxy_port < 65536:
            raise ValueError("the relay connects only to a host loopback proxy port")
        self.process, self.python = process, python
        self.proxy_host, self.proxy_port = proxy_host, proxy_port
        self.max_streams, self.window = max_streams, window
        self.ready_timeout, self.connect_timeout = ready_timeout, connect_timeout
        self.on_failure = on_failure
        self.streams: dict[int, _Stream] = {}
        self.guest_port: int | None = None
        self.failure: str | None = None
        self.closed = False
        self.stderr = bytearray()
        self._last_stream = 0
        self._ready = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._pump: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()

    async def connect(self):
        """The only destination: OPEN frames carry no address to choose another."""
        return await asyncio.open_connection(self.proxy_host, self.proxy_port)

    async def start(self) -> int:
        await self.process.start(guest_relay_argv(self.python))
        self._pump = asyncio.create_task(self._read(), name="proxy-relay-pipe")
        try:
            async with asyncio.timeout(self.ready_timeout):
                await self._ready.wait()
        except TimeoutError:
            self._fail("relay_not_ready")
        if self.failure is not None or self.guest_port is None:
            await self.aclose()
            raise RelayError(f"guest relay failed: {self.failure or 'relay_not_ready'}")
        return self.guest_port

    async def send(self, kind: int, stream_id: int = 0, payload: bytes = b"") -> None:
        if self.closed:
            raise RelayError("relay is closed")
        async with self._write_lock:
            await self.process.write(frame(kind, stream_id, payload))

    def _spawn(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(self._settled)

    def _settled(self, task: asyncio.Task) -> None:
        if not task.cancelled() and isinstance(task.exception(), RelayError):
            self._fail("relay_failed")

    async def _read(self) -> None:
        buffer = bytearray()
        try:
            while True:
                item = await self.process.read(MAX_PAYLOAD + HEADER.size)
                if item is None:
                    self._fail("relay_exited")
                    return
                channel, data = item
                if channel == "stderr":
                    self.stderr = (self.stderr + data)[-4096:]
                    continue
                buffer += data
                while len(buffer) >= HEADER.size:
                    magic, kind, flags, stream_id, length = HEADER.unpack_from(buffer)
                    if magic != MAGIC or flags or length > MAX_PAYLOAD:
                        raise RelayError("malformed relay frame header")
                    if len(buffer) < HEADER.size + length:
                        break
                    payload = bytes(buffer[HEADER.size : HEADER.size + length])
                    del buffer[: HEADER.size + length]
                    self._dispatch(kind, stream_id, payload)
        except RelayError:
            self._fail("relay_failed")
        except (OSError, ConnectionError, ValueError):
            self._fail("relay_exited")

    def _dispatch(self, kind: int, stream_id: int, payload: bytes) -> None:
        if kind == READY:
            if self.guest_port is not None or stream_id or len(payload) != 2:
                raise RelayError("unexpected relay readiness")
            (self.guest_port,) = struct.unpack("!H", payload)
            if not self.guest_port:
                raise RelayError("invalid guest relay port")
            self._ready.set()
        elif self.guest_port is None:
            raise RelayError("relay frame before readiness")
        elif kind == PING:
            if stream_id or len(payload) != 8:
                raise RelayError("malformed relay ping")
            self._spawn(self.send(PONG, 0, payload))
        elif kind == PONG:
            if stream_id or len(payload) != 8:
                raise RelayError("malformed relay pong")
        elif kind == OPEN:
            if stream_id <= self._last_stream or payload:
                raise RelayError("relay stream ids must increase and never be reused")
            self._last_stream = stream_id
            if len(self.streams) >= self.max_streams:
                self._spawn(self.send(RST, stream_id, bytes([RST_BUSY])))
                return
            stream = _Stream(self, stream_id)
            self.streams[stream_id] = stream
            stream.task = asyncio.create_task(stream.run(), name="proxy-relay-stream")
            self._tasks.add(stream.task)
            stream.task.add_done_callback(self._tasks.discard)
            stream.task.add_done_callback(self._settled)
        elif kind in {DATA, ACK, EOF, RST}:
            if not 0 < stream_id <= self._last_stream:
                raise RelayError("relay frame for a stream that was never opened")
            stream = self.streams.get(stream_id)
            if stream is not None:
                stream.frame(kind, payload)
        else:
            raise RelayError("unknown relay frame type")

    def _fail(self, reason: str) -> None:
        if self.closed:
            return
        self.failure = self.failure or reason
        self.revoke()
        if self.on_failure is not None and reason == "relay_failed":
            with suppress(Exception):
                self.on_failure(reason)
        self._ready.set()

    def revoke(self) -> None:
        """Cut every relayed connection and the guest relay now (no replay)."""
        if self.closed:
            return
        self.closed = True
        for stream in tuple(self.streams.values()):
            stream.abort()
        self.streams.clear()
        with suppress(Exception):
            self.process.revoke()
        self._ready.set()

    async def aclose(self) -> None:
        self.revoke()
        tasks = [task for task in (self._pump, *self._tasks) if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
        with suppress(Exception):
            await self.process.aclose()


class ProxyRelayService:
    """One guest relay per admission epoch of a workspace, revoked with it.

    A phase change, lock or Vault revocation bumps the epoch and runs the
    control's revokers, which cut every relayed stream at once; the next phase
    starts a fresh relay. A protocol violation revokes workspace access.
    """

    def __init__(self, runtime):
        self.runtime = runtime
        self.relay: ControlPipeProxyRelay | None = None
        self.epoch: int | None = None
        self._remove = None
        self._lock = asyncio.Lock()

    async def url(self) -> str:
        control = self.runtime.control
        async with self._lock:
            if self.relay is not None and (self.relay.closed or self.epoch != control.epoch):
                await self._retire()
            if self.relay is None:
                epoch = control.epoch
                session = await self.runtime.workspace.start()
                # A backend may offer a dedicated control bus instead of workload stdio.
                channel = getattr(self.runtime.backend_control, "prepare_relay_channel", None)
                process = await channel(self.runtime.workspace) if channel else None
                if process is None:
                    process = await self.runtime.backend_control.prepare_stdio(
                        self.runtime.workspace, cwd=str(session.state.manifest.root), env={}
                    )
                relay = ControlPipeProxyRelay(
                    process,
                    proxy_port=urlsplit(await self.runtime.proxy.start()).port,
                    on_failure=control.revoke_access,
                )
                remove = control.add_revoker(relay.revoke)
                try:
                    await relay.start()
                except BaseException:
                    remove()
                    await relay.aclose()
                    raise
                if control.epoch != epoch:
                    remove()
                    await relay.aclose()
                    raise RelayError("workspace authority changed while the relay started")
                self.relay, self.epoch, self._remove = relay, epoch, remove
            return f"http://127.0.0.1:{self.relay.guest_port}"

    async def _retire(self) -> None:
        relay, remove = self.relay, self._remove
        self.relay = self._remove = self.epoch = None
        if remove is not None:
            remove()
        if relay is not None:
            await relay.aclose()

    async def aclose(self) -> None:
        async with self._lock:
            await self._retire()
