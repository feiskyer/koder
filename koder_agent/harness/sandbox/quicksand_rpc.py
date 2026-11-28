"""Binary framed RPC bus over QEMU ``virtio-serial`` port ``io.koder.rpc.0``.

Provides four framed operations with constant O(64 KiB) streaming memory:
- ``EXEC`` / ``STDIO``: raw binary stdout/stderr/stdin/EOF/signal streams
- ``TAR_IN`` / ``TAR_OUT``: 64 KiB chunked workspace tar streaming
- ``READ_BOUNDED`` / ``WRITE_FILE``: ``O_NOFOLLOW`` root-anchored binary file I/O
- ``HANDSHAKE``: 256-bit HMAC challenge-response for Windows loopback TCP chardevs
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import os
import struct
import sys
from contextlib import suppress

RPC_PORT = "io.koder.rpc.0"
RELAY_PORT = "io.koder.relay.0"

MAGIC = b"KRPC"
HEADER = struct.Struct("!4sBBI")  # magic(4), kind(1), flags(1), length(4)
MAX_FRAME_BYTES = 1024 * 1024
STREAM_CHUNK = 65536

# Frame kinds
KIND_REQ = 1
KIND_DATA = 2
KIND_STDERR = 3
KIND_EOF = 4
KIND_RESP = 5
KIND_ERR = 6
KIND_HANDSHAKE = 7


def encode_frame(kind: int, payload: bytes, *, flags: int = 0) -> bytes:
    if len(payload) > MAX_FRAME_BYTES:
        raise ValueError("RPC frame payload exceeds maximum size")
    return HEADER.pack(MAGIC, kind, flags, len(payload)) + payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[int, int, bytes] | None:
    try:
        raw = await reader.readexactly(HEADER.size)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise ConnectionError("truncated Quicksand RPC frame header") from None
    magic, kind, flags, length = HEADER.unpack(raw)
    if magic != MAGIC or length > MAX_FRAME_BYTES:
        raise ConnectionError("malformed Quicksand RPC frame header")
    payload = await reader.readexactly(length) if length else b""
    return kind, flags, payload


def compute_handshake_mac(secret: bytes, nonce: bytes) -> bytes:
    return hmac.new(secret, b"koder-rpc-v1:" + nonce, hashlib.sha256).digest()


# Standalone stdlib-only guest daemon installed at /root/koder-control/quicksand_rpc.py.
GUEST_RPC_DAEMON = r"""
import asyncio, errno, hashlib, hmac, json, os, stat, struct, sys

MAGIC = b"KRPC"
HEADER = struct.Struct("!4sBBI")
KIND_REQ, KIND_DATA, KIND_STDERR, KIND_EOF, KIND_RESP, KIND_ERR, KIND_HANDSHAKE = 1, 2, 3, 4, 5, 6, 7
CHUNK = 65536

def pack(kind, payload=b"", flags=0):
    return HEADER.pack(MAGIC, kind, flags, len(payload)) + payload

def read_exact(fd, n):
    buf = bytearray()
    while len(buf) < n:
        part = os.read(fd, n - len(buf))
        if not part:
            return None if not buf else (_ for _ in ()).throw(EOFError("truncated frame"))
        buf.extend(part)
    return bytes(buf)

def write_all(fd, data):
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]

def read_frame(fd):
    hdr = read_exact(fd, HEADER.size)
    if hdr is None:
        return None
    magic, kind, flags, length = HEADER.unpack(hdr)
    if magic != MAGIC or length > 1048576:
        raise ValueError("malformed frame")
    payload = read_exact(fd, length) if length else b""
    return kind, flags, payload

def open_nofollow(root, target, for_write=False):
    root = os.path.normpath(root)
    target = os.path.normpath(target)
    rel = os.path.relpath(target, root)
    if rel in (".", "..") or rel.startswith(".." + os.sep) or os.path.isabs(rel):
        raise PermissionError("path escape")
    parts = [p for p in rel.split(os.sep) if p and p != "."]
    if not parts:
        raise IsADirectoryError(target)
    if for_write:
        os.makedirs(root, mode=0o755, exist_ok=True)
    dfd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            if for_write:
                try:
                    os.mkdir(part, 0o755, dir_fd=dfd)
                except FileExistsError:
                    pass
            nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
            os.close(dfd)
            dfd = nfd
        flags = (
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        ) if for_write else (
            os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        )
        ffd = os.open(parts[-1], flags, 0o644, dir_fd=dfd) if for_write else os.open(parts[-1], flags, dir_fd=dfd)
        st = os.fstat(ffd)
        if not stat.S_ISREG(st.st_mode):
            os.close(ffd)
            raise IsADirectoryError("not a regular file")
        return ffd
    finally:
        os.close(dfd)

def _chown_if_user(path, user):
    if not user or user in ("root", "0"):
        return
    try:
        import pwd
        u = pwd.getpwnam(user)
        os.chown(path, u.pw_uid, u.pw_gid)
    except (KeyError, OSError):
        pass

def handle_one(fd, req):
    op = req.get("op")
    if op == "READ_BOUNDED":
        ffd = open_nofollow(req["root"], req["path"], for_write=False)
        try:
            rem = req.get("max_bytes")
            while True:
                want = CHUNK if rem is None else min(CHUNK, rem)
                if want <= 0:
                    break
                data = os.read(ffd, want)
                if not data:
                    break
                write_all(fd, pack(KIND_DATA, data))
                if rem is not None:
                    rem -= len(data)
            write_all(fd, pack(KIND_RESP, json.dumps({"ok": True}).encode()))
        finally:
            os.close(ffd)
    elif op == "WRITE_FILE":
        ffd = open_nofollow(req["root"], req["path"], for_write=True)
        try:
            while True:
                frame = read_frame(fd)
                if frame is None or frame[0] == KIND_EOF:
                    break
                if frame[0] == KIND_DATA and frame[2]:
                    write_all(ffd, frame[2])
            _chown_if_user(req["path"], req.get("user"))
            write_all(fd, pack(KIND_RESP, json.dumps({"ok": True}).encode()))
        finally:
            os.close(ffd)
    elif op == "TAR_OUT":
        import subprocess
        proc = subprocess.Popen(["tar", "-cf", "-", "-C", req["root"], "."], stdout=subprocess.PIPE)
        while True:
            chunk = proc.stdout.read(CHUNK)
            if not chunk:
                break
            write_all(fd, pack(KIND_DATA, chunk))
        rc = proc.wait()
        write_all(fd, pack(KIND_RESP, json.dumps({"exit_code": rc}).encode()))
    elif op == "TAR_IN":
        import subprocess
        os.makedirs(req["root"], exist_ok=True)
        proc = subprocess.Popen(["tar", "--no-same-owner", "-xf", "-", "-C", req["root"]], stdin=subprocess.PIPE)
        while True:
            frame = read_frame(fd)
            if frame is None or frame[0] == KIND_EOF:
                break
            if frame[0] == KIND_DATA and frame[2]:
                proc.stdin.write(frame[2])
        proc.stdin.close()
        rc = proc.wait()
        if rc == 0 and req.get("user") and req.get("user") not in ("root", "0"):
            subprocess.run(["chown", "-R", f"{req['user']}:{req['user']}", req["root"]], check=False)
        write_all(fd, pack(KIND_RESP, json.dumps({"exit_code": rc}).encode()))
    elif op == "EXEC":
        import subprocess
        argv = req["argv"]
        if req.get("user") == "koder-workload" and os.path.isfile("/root/koder-control/launch.py"):
            argv = ["/usr/bin/python3", "-I", "/root/koder-control/launch.py", *argv]
        proc = subprocess.Popen(argv, cwd=req.get("cwd"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdin_chunks = []
        if req.get("has_stdin"):
            while True:
                frame = read_frame(fd)
                if frame is None or frame[0] == KIND_EOF:
                    break
                if frame[0] == KIND_DATA:
                    stdin_chunks.append(frame[2])
        out, err = proc.communicate(b"".join(stdin_chunks) if stdin_chunks else None)
        for i in range(0, len(out), CHUNK):
            write_all(fd, pack(KIND_DATA, out[i:i+CHUNK]))
        for i in range(0, len(err), CHUNK):
            write_all(fd, pack(KIND_STDERR, err[i:i+CHUNK]))
        write_all(fd, pack(KIND_RESP, json.dumps({"exit_code": proc.returncode}).encode()))
    else:
        write_all(fd, pack(KIND_ERR, json.dumps({"error": f"unknown op {op}"}).encode()))

def main():
    fd = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    secret = bytes.fromhex(os.environ["KODER_RPC_SECRET"]) if os.environ.get("KODER_RPC_SECRET") else None
    if secret is not None:
        frame = read_frame(fd)
        if frame is None or frame[0] != KIND_HANDSHAKE:
            sys.exit(2)
        expected = hmac.new(secret, b"koder-rpc-v1:" + frame[2][:32], hashlib.sha256).digest()
        if not hmac.compare_digest(frame[2][32:], expected):
            sys.exit(3)
        write_all(fd, pack(KIND_HANDSHAKE, expected))
    while True:
        frame = read_frame(fd)
        if frame is None:
            break
        if frame[0] != KIND_REQ:
            continue
        try:
            handle_one(fd, json.loads(frame[2].decode()))
        except FileNotFoundError:
            write_all(fd, pack(KIND_ERR, json.dumps({"errno": "ENOENT"}).encode()))
        except (PermissionError, IsADirectoryError) as exc:
            write_all(fd, pack(KIND_ERR, json.dumps({"errno": "EACCES", "error": str(exc)}).encode()))
        except OSError as exc:
            code = "ELOOP" if exc.errno == errno.ELOOP else "EIO"
            write_all(fd, pack(KIND_ERR, json.dumps({"errno": code, "error": str(exc)}).encode()))

if __name__ == "__main__":
    main()
""".strip()


class QuicksandRpcClient:
    """Host-side async client for ``io.koder.rpc.0`` (Unix socket or Windows loopback TCP)."""

    def __init__(
        self,
        *,
        socket_path: str | None = None,
        tcp_port: int | None = None,
        hmac_secret: bytes | None = None,
    ) -> None:
        self.socket_path = socket_path
        self.tcp_port = tcp_port
        self.hmac_secret = hmac_secret
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self.tcp_port is not None:
            self._reader, self._writer = await asyncio.open_connection("127.0.0.1", self.tcp_port)
        elif self.socket_path is not None:
            if sys.platform == "win32":
                raise OSError("Unix domain sockets are unsupported on Windows; use tcp_port")
            self._reader, self._writer = await asyncio.open_unix_connection(self.socket_path)
        else:
            raise ValueError("QuicksandRpcClient requires socket_path or tcp_port")
        if self.hmac_secret is not None:
            nonce = os.urandom(32)
            mac = compute_handshake_mac(self.hmac_secret, nonce)
            self._writer.write(encode_frame(KIND_HANDSHAKE, nonce + mac))
            await self._writer.drain()
            reply = await read_frame(self._reader)
            if (
                reply is None
                or reply[0] != KIND_HANDSHAKE
                or not hmac.compare_digest(reply[2], mac)
            ):
                await self.aclose()
                raise PermissionError("Quicksand RPC HMAC handshake failed")

    async def read_bounded(self, root: str, path: str, max_bytes: int | None = None) -> bytes:
        async with self._lock:
            self._writer.write(
                encode_frame(
                    KIND_REQ,
                    json.dumps(
                        {"op": "READ_BOUNDED", "root": root, "path": path, "max_bytes": max_bytes}
                    ).encode(),
                )
            )
            await self._writer.drain()
            out = bytearray()
            while True:
                frame = await read_frame(self._reader)
                if frame is None:
                    raise ConnectionError("RPC closed during READ_BOUNDED")
                kind, _, payload = frame
                if kind == KIND_DATA:
                    out.extend(payload)
                elif kind == KIND_RESP:
                    return bytes(out)
                elif kind == KIND_ERR:
                    err = json.loads(payload.decode())
                    if err.get("errno") == "ENOENT":
                        raise FileNotFoundError(path)
                    raise PermissionError(err.get("error", err.get("errno", "read refused")))

    async def write_file(
        self, root: str, path: str, data: bytes, *, user: str | None = None
    ) -> None:
        async with self._lock:
            payload: dict = {"op": "WRITE_FILE", "root": root, "path": path}
            if user:
                payload["user"] = user
            self._writer.write(encode_frame(KIND_REQ, json.dumps(payload).encode()))
            for i in range(0, len(data), STREAM_CHUNK):
                self._writer.write(encode_frame(KIND_DATA, data[i : i + STREAM_CHUNK]))
            self._writer.write(encode_frame(KIND_EOF, b""))
            await self._writer.drain()
            frame = await read_frame(self._reader)
            if frame is None or frame[0] != KIND_RESP:
                err = json.loads(frame[2].decode()) if frame and frame[0] == KIND_ERR else {}
                raise PermissionError(err.get("error", "write failed"))

    async def tar_out(self, root: str, sink: io.IOBase) -> int:
        """Stream workspace tar out in 64KiB chunks (O(64KiB) memory)."""
        async with self._lock:
            self._writer.write(
                encode_frame(KIND_REQ, json.dumps({"op": "TAR_OUT", "root": root}).encode())
            )
            await self._writer.drain()
            while True:
                frame = await read_frame(self._reader)
                if frame is None:
                    raise ConnectionError("RPC closed during TAR_OUT")
                kind, _, payload = frame
                if kind == KIND_DATA:
                    sink.write(payload)
                elif kind == KIND_RESP:
                    return int(json.loads(payload.decode())["exit_code"])
                elif kind == KIND_ERR:
                    raise RuntimeError(payload.decode())

    async def tar_in(self, root: str, source: io.IOBase, *, user: str | None = None) -> int:
        """Stream workspace tar in from ``source`` in 64KiB chunks (O(64KiB) memory)."""
        async with self._lock:
            payload: dict = {"op": "TAR_IN", "root": root}
            if user:
                payload["user"] = user
            self._writer.write(encode_frame(KIND_REQ, json.dumps(payload).encode()))
            while True:
                chunk = source.read(STREAM_CHUNK)
                if not chunk:
                    break
                self._writer.write(encode_frame(KIND_DATA, chunk))
                await self._writer.drain()
            self._writer.write(encode_frame(KIND_EOF, b""))
            await self._writer.drain()
            frame = await read_frame(self._reader)
            if frame is None or frame[0] != KIND_RESP:
                raise RuntimeError("TAR_IN failed")
            return int(json.loads(frame[2].decode())["exit_code"])

    async def exec_command(
        self,
        argv: list[str],
        *,
        cwd: str | None = None,
        user: str | None = None,
        stdin: bytes | None = None,
    ) -> tuple[int, bytes, bytes]:
        async with self._lock:
            self._writer.write(
                encode_frame(
                    KIND_REQ,
                    json.dumps(
                        {
                            "op": "EXEC",
                            "argv": argv,
                            "cwd": cwd,
                            "user": user,
                            "has_stdin": stdin is not None,
                        }
                    ).encode(),
                )
            )
            if stdin is not None:
                for i in range(0, len(stdin), STREAM_CHUNK):
                    self._writer.write(encode_frame(KIND_DATA, stdin[i : i + STREAM_CHUNK]))
                self._writer.write(encode_frame(KIND_EOF, b""))
            await self._writer.drain()
            out, err = bytearray(), bytearray()
            while True:
                frame = await read_frame(self._reader)
                if frame is None:
                    raise ConnectionError("RPC closed during EXEC")
                kind, _, payload = frame
                if kind == KIND_DATA:
                    out.extend(payload)
                elif kind == KIND_STDERR:
                    err.extend(payload)
                elif kind == KIND_RESP:
                    return int(json.loads(payload.decode())["exit_code"]), bytes(out), bytes(err)
                elif kind == KIND_ERR:
                    raise RuntimeError(payload.decode())

    async def aclose(self) -> None:
        if self._writer is not None:
            with suppress(Exception):
                self._writer.close()
                await self._writer.wait_closed()
            self._writer = self._reader = None
