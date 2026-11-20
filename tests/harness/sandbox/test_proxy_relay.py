"""EVO-03 control-pipe relay: real guest script, real sockets, hostile frames.

The pinned guest relay runs as a local child process over pipes, standing in
for a workspace stdio process; host peers are real loopback TCP services.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import struct
import sys
from contextlib import asynccontextmanager, suppress
from urllib.parse import quote

import pytest

from koder_agent.harness.sandbox import proxy_relay
from koder_agent.harness.sandbox.proxy_relay import (
    ACK,
    DATA,
    GUEST_RELAY,
    GUEST_RELAY_SHA256,
    HEADER,
    MAGIC,
    OPEN,
    OPENED,
    READY,
    ControlPipeProxyRelay,
    RelayError,
    frame,
    guest_relay_argv,
)
from tests.harness.sandbox.conformance.targets import _HostProcess

pytestmark = pytest.mark.asyncio


@asynccontextmanager
async def tcp_peer(handler):
    tasks = set()

    async def accept(reader, writer):
        tasks.add(asyncio.current_task())
        try:
            await handler(reader, writer)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            tasks.discard(asyncio.current_task())

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1]
    finally:
        server.close()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await server.wait_closed()


async def echo(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


@asynccontextmanager
async def relay_to(port, tmp_path, **options):
    process = _HostProcess(tmp_path, {"PATH": os.environ.get("PATH", "")}, truncate=False)
    failures = []
    relay = ControlPipeProxyRelay(
        process, proxy_port=port, python=sys.executable, on_failure=failures.append, **options
    )
    try:
        await relay.start()
        relay.failures = failures
        yield relay
    finally:
        await relay.aclose()


def test_guest_relay_is_pinned_stdlib_source():
    assert hashlib.sha256(GUEST_RELAY.encode()).hexdigest() == GUEST_RELAY_SHA256
    assert guest_relay_argv("python3")[:3] == ["python3", "-I", "-c"]
    imported = {
        name.strip()
        for line in GUEST_RELAY.splitlines()
        if line.startswith("import ")
        for name in line.removeprefix("import ").split(",")
    }
    assert imported <= {"asyncio", "os", "struct", "sys"}


def test_tampered_guest_relay_never_runs(monkeypatch):
    monkeypatch.setattr(proxy_relay, "GUEST_RELAY", GUEST_RELAY + "\n#")
    with pytest.raises(RelayError, match="pinned digest"):
        guest_relay_argv()


def test_streams_can_only_reach_a_loopback_proxy():
    with pytest.raises(ValueError, match="loopback"):
        ControlPipeProxyRelay(object(), proxy_port=3128, proxy_host="10.0.0.1")


async def test_32_concurrent_binary_streams_round_trip(tmp_path):
    async with tcp_peer(echo) as port, relay_to(port, tmp_path) as relay:

        async def client(index):
            payload = os.urandom(150_000 + index)
            reader, writer = await asyncio.open_connection("127.0.0.1", relay.guest_port)

            async def feed():
                for offset in range(0, len(payload), 9_973):
                    writer.write(payload[offset : offset + 9_973])
                    await writer.drain()
                writer.write_eof()

            sender = asyncio.create_task(feed())
            received = await reader.read(-1)
            await sender
            writer.close()
            return received == payload

        async with asyncio.timeout(60):
            assert all(await asyncio.gather(*(client(index) for index in range(32))))
        assert relay.failure is None and not relay.streams


async def test_half_close_keeps_the_reverse_direction(tmp_path):
    async def reply_after_eof(reader, writer):
        request = await reader.read(-1)
        await asyncio.sleep(0.2)
        writer.write(b"reply:" + request)
        await writer.drain()
        writer.write_eof()

    async with tcp_peer(reply_after_eof) as port, relay_to(port, tmp_path) as relay:
        reader, writer = await asyncio.open_connection("127.0.0.1", relay.guest_port)
        writer.write(b"request")
        await writer.drain()
        writer.write_eof()
        async with asyncio.timeout(10):
            assert await reader.read(-1) == b"reply:request"
        writer.close()


async def test_slow_receiver_applies_backpressure_within_the_window(tmp_path):
    release, digest, received = asyncio.Event(), hashlib.sha256(), [0]

    async def slow(reader, writer):
        await release.wait()
        while data := await reader.read(65536):
            digest.update(data)
            received[0] += len(data)

    # Far beyond kernel loopback buffering, so only end-to-end backpressure can
    # keep the sender waiting while the receiver does not read.
    chunk, total = os.urandom(65536), 32 * 1024 * 1024
    async with tcp_peer(slow) as port, relay_to(port, tmp_path) as relay:
        reader, writer = await asyncio.open_connection("127.0.0.1", relay.guest_port)

        async def flood():
            for _ in range(total // len(chunk)):
                writer.write(chunk)
                await writer.drain()
            writer.write_eof()

        sender = asyncio.create_task(flood())
        peak = 0
        for _ in range(40):
            await asyncio.sleep(0.05)
            for stream in relay.streams.values():
                peak = max(peak, len(stream.inbound), stream.unacked)
        assert not sender.done(), "the sender was never throttled"
        assert peak <= relay.window, peak
        release.set()
        async with asyncio.timeout(60):
            await sender
            while received[0] < total:
                await asyncio.sleep(0.05)
        expected = hashlib.sha256(chunk * (total // len(chunk))).hexdigest()
        assert received[0] == total and digest.hexdigest() == expected
        writer.close()


async def test_excess_streams_are_refused_without_breaking_the_pipe(tmp_path):
    hold = asyncio.Event()

    async def hold_open(reader, writer):
        await hold.wait()
        await echo(reader, writer)

    async with tcp_peer(hold_open) as port, relay_to(port, tmp_path, max_streams=2) as relay:
        held = [await asyncio.open_connection("127.0.0.1", relay.guest_port) for _ in range(2)]
        await asyncio.sleep(0.3)
        reader, writer = await asyncio.open_connection("127.0.0.1", relay.guest_port)
        async with asyncio.timeout(5):
            assert await reader.read(-1) == b""
        hold.set()
        for stream_reader, stream_writer in held:
            stream_writer.write(b"still-open")
            stream_writer.write_eof()
            assert await stream_reader.read(-1) == b"still-open"
        assert relay.failure is None


class ScriptedGuest:
    """A hostile guest emitting exact bytes; ``None`` waits for the host's OPENED."""

    def __init__(self, script):
        self.script, self.written = list(script), bytearray()
        self.revoked = asyncio.Event()

    async def start(self, argv):
        self.argv = argv

    async def read(self, max_bytes):
        while self.script:
            item = self.script.pop(0)
            if item is None:
                while bytes([MAGIC, OPENED]) not in self.written:
                    await asyncio.sleep(0.01)
                continue
            return "stdout", item
        await self.revoked.wait()
        return None

    async def write(self, value):
        self.written += value

    def revoke(self):
        self.revoked.set()

    async def aclose(self):
        self.revoked.set()


READY_FRAME = frame(READY, 0, struct.pack("!H", 4567))


@pytest.mark.parametrize(
    "script",
    [
        [READY_FRAME, b"\x00" + frame(OPEN, 1)[1:]],
        [READY_FRAME, HEADER.pack(MAGIC, DATA, 0, 1, 40_000)],
        [READY_FRAME, HEADER.pack(MAGIC, OPEN, 1, 1, 0)],
        [READY_FRAME, frame(DATA, 7, b"x")],
        [READY_FRAME, frame(OPEN, 2), frame(OPEN, 1)],
        [READY_FRAME, frame(OPEN, 1), None, frame(ACK, 1, struct.pack("!I", 1))],
        [READY_FRAME, frame(OPEN, 1), frame(DATA, 1, b"before-opened")],
        [
            READY_FRAME,
            frame(OPEN, 1),
            None,
            frame(DATA, 1, b"x" * 32768),
            frame(DATA, 1, b"x" * 32768),
            frame(DATA, 1, b"x"),
        ],
        [frame(OPEN, 1)],
    ],
    ids=[
        "bad-magic",
        "oversized",
        "flags",
        "never-opened",
        "reused-id",
        "excess-ack",
        "data-before-opened",
        "beyond-credit",
        "before-ready",
    ],
)
async def test_protocol_violations_fail_closed(script, tmp_path):
    async def sink(reader, writer):
        await asyncio.sleep(30)

    async with tcp_peer(sink) as port:
        failures = []
        guest = ScriptedGuest(script)
        relay = ControlPipeProxyRelay(guest, proxy_port=port, on_failure=failures.append)
        with suppress(RelayError):
            await relay.start()
        async with asyncio.timeout(5):
            while relay.failure is None:
                await asyncio.sleep(0.01)
        assert relay.failure == "relay_failed" and failures == ["relay_failed"]
        assert relay.closed and guest.revoked.is_set() and not relay.streams
        await relay.aclose()


async def test_revocation_cuts_active_streams_at_once(tmp_path):
    async def trickle(reader, writer):
        while True:
            writer.write(b"tick\n")
            await writer.drain()
            await asyncio.sleep(0.05)

    async with tcp_peer(trickle) as port, relay_to(port, tmp_path) as relay:
        reader, writer = await asyncio.open_connection("127.0.0.1", relay.guest_port)
        assert await reader.readline() == b"tick\n"
        started = asyncio.get_running_loop().time()
        relay.revoke()
        async with asyncio.timeout(2):
            while await reader.read(65536):
                pass
        assert asyncio.get_running_loop().time() - started < 1
        assert relay.failure is None and relay.closed
        writer.close()


async def test_gate_revocation_ends_relayed_proxy_streams(tmp_path):
    from koder_agent.harness.sandbox.command_environment import build_forced_proxy_environment
    from koder_agent.harness.sandbox.conformance.tls_fixture import SyntheticUpstreamFixture
    from koder_agent.harness.sandbox.egress import EgressGate
    from koder_agent.harness.sandbox.proxy import ProxyServer
    from tests.harness.sandbox.conformance.targets import network_settings
    from tests.harness.sandbox.test_egress import MemoryVault, owner_for

    async with SyntheticUpstreamFixture(tmp_path / "upstream") as upstream:
        network = network_settings(upstream)
        network.pop("transport")
        async with owner_for(tmp_path, network=network) as owner:
            gate = EgressGate(MemoryVault(), upstream_ca_bundle=upstream.ca_bundle)
            proxy = ProxyServer(gate)
            try:
                port = int((await proxy.start()).rsplit(":", 1)[1])
                async with relay_to(port, tmp_path) as relay:
                    access = await gate.prepare_phase_access(owner)
                    credentials = quote(access.username, safe="") + ":" + quote(access.password)
                    environment = {
                        "PATH": os.environ.get("PATH", ""),
                        **build_forced_proxy_environment(
                            f"http://{credentials}@127.0.0.1:{relay.guest_port}",
                            str(proxy.ca_certificate),
                        ),
                    }
                    client = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-I",
                        "-c",
                        "import sys,urllib.request\n"
                        "r=urllib.request.urlopen(sys.argv[1],timeout=30)\n"
                        "print(r.read(10).decode(),flush=True)\n"
                        "while r.read(5):pass\n",
                        upstream.url("/slow-stream"),
                        env=environment,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    async with asyncio.timeout(20):
                        assert (await client.stdout.readline()).strip() == b"data: tick"
                    owner.revoke_access("credential_revoked")
                    async with asyncio.timeout(5):
                        await upstream.streams[0].closed.wait()
                        await client.wait()
                    assert relay.failure is None
            finally:
                await proxy.aclose()
                await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", ["seal", "vault-lock"])
async def test_phase_seal_and_vault_lock_end_relayed_streams(cut, tmp_path):
    from koder_agent.harness.sandbox.audit import EventLog
    from koder_agent.harness.sandbox.command_environment import build_forced_proxy_environment
    from koder_agent.harness.sandbox.config import parse_sandbox_config
    from koder_agent.harness.sandbox.conformance.tls_fixture import SyntheticUpstreamFixture
    from koder_agent.harness.sandbox.control import (
        ExecutionPlan,
        StopResult,
        WorkspaceControl,
        WorkspaceIdentity,
    )
    from koder_agent.harness.sandbox.egress import EgressGate
    from koder_agent.harness.sandbox.proxy import ProxyServer
    from tests.harness.sandbox.conformance.targets import network_settings
    from tests.harness.sandbox.test_egress import MemoryVault, noop

    async with SyntheticUpstreamFixture(tmp_path / "upstream") as upstream:
        network = network_settings(upstream)
        network.pop("transport")
        network["setup"] = {key: value for key, value in network.items() if key != "setup"}
        bindings = []
        if cut == "vault-lock":
            bindings.append(
                {
                    "id": "api-work",
                    "kind": "host_auth",
                    "source": {"secretRef": "vault://api/work"},
                    "allowedHosts": [upstream.host],
                    "phases": ["run"],
                }
            )
        config = parse_sandbox_config(
            {
                "version": 1,
                "enabled": True,
                "network": network,
                "credentials": {"bindings": bindings},
            }
        )
        audit = EventLog(tmp_path / "audit.sqlite")
        owner = WorkspaceControl(
            WorkspaceIdentity("runtime", "session", "main", "generation"),
            ExecutionPlan("test", "policy", config, "ForcedProxy"),
            audit=audit,
            persist=noop,
            terminate=lambda: asyncio.sleep(0, result=StopResult("confirmed-deleted", "test")),
        )
        await owner.begin_start()
        await owner.enter_setup()
        if cut == "vault-lock":
            await owner.seal_setup(cleanup_processes=noop, apply_run_policy=noop)
        vault = MemoryVault()
        gate = EgressGate(vault, upstream_ca_bundle=upstream.ca_bundle)
        proxy = ProxyServer(gate)
        try:
            port = int((await proxy.start()).rsplit(":", 1)[1])
            async with relay_to(port, tmp_path) as relay:
                access = await gate.prepare_phase_access(owner)
                credentials = quote(access.username, safe="") + ":" + quote(access.password)
                environment = {
                    "PATH": os.environ.get("PATH", ""),
                    **build_forced_proxy_environment(
                        f"http://{credentials}@127.0.0.1:{relay.guest_port}",
                        str(proxy.ca_certificate),
                    ),
                }
                client = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    "-c",
                    "import sys,urllib.request\n"
                    "r=urllib.request.urlopen(sys.argv[1],timeout=30)\n"
                    "print(r.read(10).decode(),flush=True)\n"
                    "while r.read(5):pass\n",
                    upstream.url("/slow-stream"),
                    env=environment,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                async with asyncio.timeout(20):
                    assert (await client.stdout.readline()).strip() == b"data: tick"
                if cut == "seal":
                    await owner.seal_setup(cleanup_processes=noop, apply_run_policy=noop)
                else:
                    vault.revoke()
                async with asyncio.timeout(5):
                    await upstream.streams[0].closed.wait()
                    await client.wait()
                assert relay.failure is None
        finally:
            await proxy.aclose()
            await gate.aclose()
            await owner.emergency_stop()
            await audit.aclose()
