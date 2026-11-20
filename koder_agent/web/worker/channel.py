"""The worker's private line channel to the gateway.

The gateway talks to the worker over the process's stdin and stdout. Tools,
hooks and libraries also write to those descriptors, so the channel takes
private duplicates and points the public ones elsewhere: stdin at the null
device, stdout at stderr (the gateway keeps that as the worker log). Reading
and writing happen on two daemon threads, which also works on Windows where
pipes cannot be registered with the event loop.
"""

from __future__ import annotations

import asyncio
import os
import queue
import sys
import threading
from typing import Any

from ..protocol import MAX_LINE_BYTES, decode, encode


class Channel:
    """What the host needs from a transport; tests supply an in-memory one."""

    def send(self, message: dict[str, Any]) -> None:
        raise NotImplementedError

    async def receive(self) -> dict[str, Any] | None:
        """The next message, or ``None`` once the peer is gone."""
        raise NotImplementedError

    def close(self) -> None:
        """Deliver what was sent, then stop."""


class StdioChannel(Channel):
    def __init__(self, read_fd: int, write_fd: int) -> None:
        self._read_fd = read_fd
        self._write_fd = write_fd
        self._outbox: queue.Queue[bytes | None] = queue.Queue()
        self._inbox: asyncio.Queue[dict[str, Any] | None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: list[dict[str, Any] | None] = []
        self._lock = threading.Lock()
        self._writer = threading.Thread(target=self._write, name="koder-web-out", daemon=True)
        self._reader = threading.Thread(target=self._read, name="koder-web-in", daemon=True)
        self._writer.start()
        self._reader.start()

    @classmethod
    def claim(cls) -> StdioChannel:
        """Take stdin/stdout for the protocol and hide them from everything else."""
        sys.stdout.flush()
        read_fd = os.dup(0)
        write_fd = os.dup(1)
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
        os.dup2(2, 1)
        sys.stdin = open(0, "r", closefd=False)  # noqa: SIM115 - process lifetime
        sys.stdout = sys.stderr
        for descriptor in (read_fd, write_fd):
            os.set_inheritable(descriptor, False)
        return cls(read_fd, write_fd)

    def send(self, message: dict[str, Any]) -> None:
        self._outbox.put(encode(message))

    def _write(self) -> None:
        while True:
            data = self._outbox.get()
            if data is None:
                return
            view = memoryview(data)
            try:
                while view:
                    view = view[os.write(self._write_fd, view) :]
            except OSError:
                return  # The gateway is gone; nothing left to report to.

    def _read(self) -> None:
        buffer = bytearray()
        while True:
            try:
                chunk = os.read(self._read_fd, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                self._deliver(None)
                return
            buffer += chunk
            while (end := buffer.find(b"\n")) >= 0:
                line, buffer = bytes(buffer[:end]), buffer[end + 1 :]
                message = decode(line) if line.strip() else None
                if message is not None:
                    self._deliver(message)
            if len(buffer) > MAX_LINE_BYTES:
                buffer.clear()  # An unterminated oversized line is not a message.

    def _deliver(self, message: dict[str, Any] | None) -> None:
        with self._lock:
            loop, inbox = self._loop, self._inbox
            if loop is None or inbox is None:
                self._pending.append(message)
                return
        try:
            loop.call_soon_threadsafe(inbox.put_nowait, message)
        except RuntimeError:
            pass  # The loop closed while a late line arrived.

    async def receive(self) -> dict[str, Any] | None:
        if self._inbox is None:
            inbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            with self._lock:
                self._loop = asyncio.get_running_loop()
                self._inbox = inbox
                pending, self._pending = self._pending, []
            for message in pending:
                inbox.put_nowait(message)
        return await self._inbox.get()

    def close(self) -> None:
        self._outbox.put(None)
        self._writer.join(timeout=5)


class MemoryChannel(Channel):
    """Both ends in one process: ``sent`` collects, ``feed`` injects."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._inbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._waiters: list[asyncio.Event] = []

    def send(self, message: dict[str, Any]) -> None:
        # Round-trip through the wire form so tests see what a peer would.
        self.sent.append(decode(encode(message)))
        for waiter in self._waiters:
            waiter.set()

    def feed(self, message: dict[str, Any] | None) -> None:
        self._inbox.put_nowait(message)

    async def receive(self) -> dict[str, Any] | None:
        return await self._inbox.get()

    async def wait_for(self, predicate, *, timeout: float = 5.0) -> dict[str, Any]:
        """The first sent message matching ``predicate`` (already sent or future)."""
        seen = 0
        waiter = asyncio.Event()
        self._waiters.append(waiter)
        try:
            deadline = asyncio.get_running_loop().time() + timeout
            while True:
                for message in self.sent[seen:]:
                    if predicate(message):
                        return message
                seen = len(self.sent)
                waiter.clear()
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError("no matching message was sent")
                try:
                    await asyncio.wait_for(waiter.wait(), remaining)
                except asyncio.TimeoutError:
                    raise TimeoutError("no matching message was sent") from None
        finally:
            self._waiters.remove(waiter)
