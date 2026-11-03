"""Gate contracts with a raw loopback peer; TLS admission is tested at the proxy."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.audit import AuditUnavailableError
from koder_agent.harness.sandbox.authority import AuthorityBound
from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.control import ControlDeniedError
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate
from tests.harness.sandbox.test_egress import MemoryVault, binding, loopback, network, owner_for


class WireSink:
    def __init__(self):
        self.data = bytearray()
        self.closed = False

    def write(self, data):
        assert not self.closed
        self.data.extend(data)

    async def drain(self):
        pass

    def close(self):
        self.closed = True

    def is_closing(self):
        return self.closed


def selective_network(port, **limits):
    return {**network(port, **limits), "tlsInspection": "selective", "transport": "proxy"}


def authority(network_policy, *, bindings=()):
    config = parse_sandbox_config(
        {
            "version": 1,
            "enabled": True,
            "network": network_policy,
            "credentials": {"bindings": list(bindings)},
        }
    )
    return AuthorityBound("ancestor", config)


@asynccontextmanager
async def runtime(tmp_path, port, *, policy=None, bound=None, resolver=loopback):
    async with owner_for(tmp_path, network=policy or selective_network(port)) as owner:
        if bound is not None:
            owner.plan = replace(owner.plan, authority_bounds=(bound,))
        gate = EgressGate(MemoryVault(), resolver=resolver)
        try:
            yield owner, gate
        finally:
            await gate.aclose()


@asynccontextmanager
async def raw_peer(*, response=b""):
    seen, tasks, received = [], set(), asyncio.Event()

    async def connection(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        data = bytearray()
        seen.append(data)
        try:
            while chunk := await reader.read(65536):
                data.extend(chunk)
                received.set()
                if response:
                    writer.write(response)
                    await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()
            tasks.discard(task)

    server = await asyncio.start_server(connection, "127.0.0.1", 0)
    try:
        yield SimpleNamespace(port=server.sockets[0].getsockname()[1], seen=seen, received=received)
    finally:
        server.close()
        await server.wait_closed()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def relay(owner, gate, port, reader, sink, *, initial=b"hello", **limits):
    return gate.relay_tunnel(
        owner,
        f"api.test:{port}",
        reader,
        sink,
        initial,
        admission=owner.capture(),
        max_request_bytes=limits.get("max_request_bytes", 1024 * 1024),
        max_response_bytes=limits.get("max_response_bytes", 1024 * 1024),
    )


async def tunnel_events(owner):
    events = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
    return [event for event in events if event["scope"] == "host-tunnel"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "restriction",
    [
        "ancestor-all",
        "own-other-port",
        "ancestor-other-port",
        "empty-query",
        "host_auth",
        "sandbox_env",
    ],
)
async def test_every_authority_layer_can_require_inspection(tmp_path, restriction):
    own, parent = selective_network(443), selective_network(443)
    bindings = ()
    if restriction == "ancestor-all":
        parent["tlsInspection"] = "all"
    elif restriction.endswith("other-port"):
        selected = own if restriction.startswith("own") else parent
        selected["rules"].append(
            {"id": "other", "host": "api.test", "port": 444, "methods": ["GET"]}
        )
    elif restriction == "empty-query":
        parent["rules"][0]["queryKeys"] = []
    else:
        bindings = [binding(kind=restriction)]
    async with runtime(tmp_path, 443, policy=own, bound=authority(parent, bindings=bindings)) as (
        owner,
        gate,
    ):
        assert not gate.can_tunnel(owner, "api.test:443", owner.capture())
        sink = WireSink()
        with pytest.raises(EgressDeniedError, match="connect_requires_inspection"):
            await relay(owner, gate, 443, asyncio.StreamReader(), sink)
        assert sink.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("layer", ["owner", "ancestor"])
async def test_denied_host_is_never_just_an_inspection_fallback(tmp_path, layer):
    own, parent = selective_network(443), selective_network(443)
    selected = own if layer == "owner" else parent
    selected["deniedHosts"] = ["api.test"]
    async with runtime(tmp_path, 443, policy=own, bound=authority(parent)) as (owner, gate):
        with pytest.raises(EgressDeniedError, match="host_denied"):
            gate.can_tunnel(owner, "api.test:443", owner.capture())


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["request", "response"])
@pytest.mark.parametrize("limit_source", ["ancestor", "proxy"])
async def test_wire_limits_include_initial_bytes_and_reject_before_forwarding(
    tmp_path, direction, limit_source
):
    response = b"oversized" if direction == "response" else b""
    async with raw_peer(response=response) as peer:
        parent = selective_network(peer.port)
        proxy_limits = {}
        if limit_source == "ancestor":
            parent["rules"][0][f"max{direction.title()}Bytes"] = 5
        else:
            proxy_limits[f"max_{direction}_bytes"] = 5
        async with runtime(tmp_path, peer.port, bound=authority(parent)) as (owner, gate):
            reader, sink = asyncio.StreamReader(), WireSink()
            if direction == "request":
                reader.feed_data(b"extra")
            with pytest.raises(EgressDeniedError, match=f"{direction}_too_large"):
                await relay(owner, gate, peer.port, reader, sink, **proxy_limits)
            assert sink.closed and not sink.data
            assert len(peer.seen) == 1 and bytes(peer.seen[0]) == b"hello"
            events = await tunnel_events(owner)
            end = next(event for event in events if event["result"] == "unknown")
            assert end["reason"] == f"{direction}_too_large"
            assert end["request_bytes"] == 5 and end["response_bytes"] == 0
            assert end["path_digest"] is None and end["credential_id"] is None


@pytest.mark.asyncio
async def test_initial_wire_limit_rejects_before_dns(tmp_path):
    async def unexpected_dns(host, port):
        pytest.fail("oversized ClientHello must not reach DNS")

    async with runtime(tmp_path, 443, resolver=unexpected_dns) as (owner, gate):
        sink = WireSink()
        with pytest.raises(EgressDeniedError, match="request_too_large"):
            await relay(owner, gate, 443, asyncio.StreamReader(), sink, max_request_bytes=4)
        assert sink.closed


@pytest.mark.asyncio
async def test_ancestor_concurrency_limit_keeps_active_slot_until_cleanup(tmp_path):
    async with raw_peer() as peer:
        bound = authority(selective_network(peer.port, maxConcurrentRequests=1))
        async with runtime(tmp_path, peer.port, bound=bound) as (owner, gate):
            first = asyncio.create_task(
                relay(owner, gate, peer.port, asyncio.StreamReader(), WireSink())
            )
            try:
                async with asyncio.timeout(2):
                    await peer.received.wait()
                for _ in range(2):
                    with pytest.raises(EgressDeniedError, match="request_concurrency_limit"):
                        await relay(owner, gate, peer.port, asyncio.StreamReader(), WireSink())
                assert len(peer.seen) == 1
            finally:
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
            state = gate._states[owner]
            assert not state.writers and all(value == 0 for value in state.requests.values())
            assert any(event["result"] == "unknown" for event in await tunnel_events(owner))


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_key", ["requestTimeoutSeconds", "readTimeoutSeconds"])
async def test_ancestor_deadline_and_read_timeout_bound_idle_tunnel(tmp_path, timeout_key):
    async with raw_peer() as peer:
        bound = authority(selective_network(peer.port, **{timeout_key: 0.1}))
        async with runtime(tmp_path, peer.port, bound=bound) as (owner, gate):
            sink = WireSink()
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(2):
                    await relay(owner, gate, peer.port, asyncio.StreamReader(), sink)
            assert sink.closed and len(peer.seen) == 1 and bytes(peer.seen[0]) == b"hello"
            events = await tunnel_events(owner)
            assert any(
                event["result"] == "unknown" and event["reason"] == "deadline_exceeded"
                for event in events
            )


@pytest.mark.asyncio
async def test_client_eof_before_upstream_result_is_unknown(tmp_path):
    async with raw_peer() as peer:
        async with runtime(tmp_path, peer.port) as (owner, gate):
            reader, sink = asyncio.StreamReader(), WireSink()
            task = asyncio.create_task(relay(owner, gate, peer.port, reader, sink))
            async with asyncio.timeout(2):
                await peer.received.wait()
                reader.feed_eof()
                await task
            assert sink.closed and bytes(peer.seen[0]) == b"hello"
            events = await tunnel_events(owner)
            assert any(
                event["result"] == "unknown" and event["reason"] == "client_closed_early"
                for event in events
            )
            assert not any(event["result"] == "success" for event in events)


@pytest.mark.asyncio
async def test_revocation_after_dns_cannot_connect_or_send(tmp_path):
    async with raw_peer() as peer:

        async def revoke_at_dns(host, port):
            owner.revoke_access("synthetic_dns_revoke")
            return ("127.0.0.1",)

        async with runtime(tmp_path, peer.port, resolver=revoke_at_dns) as (owner, gate):
            sink = WireSink()
            with pytest.raises(ControlDeniedError):
                await relay(owner, gate, peer.port, asyncio.StreamReader(), sink)
            assert sink.closed and not peer.seen
            assert any(
                event["reason"] == "authority_changed" for event in await tunnel_events(owner)
            )


@pytest.mark.asyncio
async def test_failed_begin_audit_locks_owner_before_any_wire_bytes(tmp_path, monkeypatch):
    async with raw_peer() as peer:
        async with runtime(tmp_path, peer.port) as (owner, gate):
            emit = owner.audit.emit

            async def unavailable(event, *, durable=True):
                if event.scope == "host-tunnel":
                    raise AuditUnavailableError("synthetic audit failure")
                return await emit(event, durable=durable)

            monkeypatch.setattr(owner.audit, "emit", unavailable)
            sink = WireSink()
            with pytest.raises(AuditUnavailableError):
                await relay(owner, gate, peer.port, asyncio.StreamReader(), sink)
            assert "audit_unavailable" in owner.lock_reasons
            assert sink.closed and not any(peer.seen)
            with pytest.raises(ControlDeniedError):
                owner.capture()
