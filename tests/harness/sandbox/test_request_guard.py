"""Trusted request guards are enforced at real TLS writes and stream reads."""

import asyncio

import pytest

from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, RequestIntent
from tests.harness.sandbox.test_egress import MemoryVault, loopback, network, owner_for, upstream
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


class Guard:
    credential_id = "oauth/test-record"

    def __init__(self, owner, cookies=None):
        self.owner, self.admission = owner, owner.capture()
        self.live = True
        self.sent = False
        self.cookie_jars = {} if cookies is None else cookies
        self.connections = set()
        self.checks = []

    async def check(self, owner, admission, *, method, url, headers, body, trailers=()):
        self.checks.append((method, url, body, trailers))
        if owner is not self.owner or admission != self.admission:
            raise EgressDeniedError("guard_owner_changed")
        assert (
            dict((name.lower(), value) for name, value in headers)["authorization"]
            == "Bearer guarded-secret"
        )
        if not self.live:
            raise EgressDeniedError("guard_revoked")

    def bind_connection(self, close):
        self.connections.add(close)
        return lambda: self.connections.discard(close)

    def mark_sent(self):
        self.sent = True

    def revoke(self):
        self.live = False
        self.cookie_jars.clear()
        for close in tuple(self.connections):
            close()


def request(port, guard, *, method="GET", body=b""):
    return RequestIntent(
        method,
        f"https://api.test:{port}/mcp",
        (("Authorization", "Bearer guarded-secret"),),
        body,
        guard=guard,
    )


@pytest.mark.asyncio
async def test_guarded_request_has_durable_identity_audit_without_credential_values(
    tmp_path, tls_contexts
):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            guard = Guard(owner)
            intent = request(port, guard, method="POST", body=b"synthetic-request")
            assert "guarded-secret" not in repr(intent)
            try:
                response = await gate.send(owner, intent)
                assert response.body == b"ok" and guard.sent and not guard.connections
                assert len(guard.checks) >= 2
                assert seen[0][1] == b"synthetic-request"
                events = await owner.audit.recent(
                    owner.identity.owner_id, owner.identity.generation
                )
                assert all(
                    e["credential_id"] == guard.credential_id
                    for e in events
                    if e["kind"] == "network_request"
                )
                assert b"guarded-secret" not in owner.audit.path.read_bytes()
            finally:
                await gate.aclose()


@pytest.mark.asyncio
async def test_guard_rechecks_after_actual_tls_before_any_application_write(
    tmp_path, tls_contexts, monkeypatch
):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            guard = Guard(owner)
            opened = asyncio.open_connection

            async def revoke_after_handshake(*args, **kwargs):
                reader, writer = await opened(*args, **kwargs)
                assert writer.get_extra_info("ssl_object") is not None
                guard.revoke()
                return reader, writer

            monkeypatch.setattr(asyncio, "open_connection", revoke_after_handshake)
            try:
                with pytest.raises(EgressDeniedError, match="guard_revoked"):
                    await gate.send(
                        owner, request(port, guard, method="POST", body=b"never-written")
                    )
                assert not seen and not guard.sent and not guard.connections
                events = await owner.audit.recent(
                    owner.identity.owner_id, owner.identity.generation
                )
                assert any(
                    e["result"] == "failure" and e["reason"] == "guard_revoked" for e in events
                )
            finally:
                await gate.aclose()


@pytest.mark.asyncio
async def test_network_denial_cannot_be_overridden_by_guard(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port, methods=["GET"])) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            guard = Guard(owner)
            try:
                with pytest.raises(EgressDeniedError):
                    await gate.send(owner, request(port, guard, method="POST"))
                assert not seen and not guard.sent and not guard.checks
            finally:
                await gate.aclose()


@pytest.mark.asyncio
async def test_workspace_revocation_during_guard_check_stops_before_dns(tmp_path, tls_contexts):
    async with owner_for(tmp_path, network=network(443)) as owner:
        resolved = []

        async def resolver(*args):
            resolved.append(args)
            return ("127.0.0.1",)

        gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=resolver)
        guard = Guard(owner)
        original = guard.check

        async def close_owner(*args, **kwargs):
            await original(*args, **kwargs)
            owner.revoke_access("manual")

        guard.check = close_owner
        try:
            with pytest.raises(PermissionError):
                await gate.send(owner, request(443, guard))
            assert not resolved and not guard.sent
        finally:
            await gate.aclose()


@pytest.mark.asyncio
async def test_another_owner_cannot_borrow_a_request_guard(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with (
            owner_for(tmp_path, network=network(port), node="first") as first,
            owner_for(tmp_path, network=network(port), node="second") as second,
        ):
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            guard = Guard(first)
            try:
                with pytest.raises(EgressDeniedError, match="guard_owner_changed"):
                    await gate.send(second, request(port, guard))
                assert not seen and not guard.sent and not guard.connections
            finally:
                await gate.aclose()


@pytest.mark.asyncio
async def test_guard_cookie_realm_never_leaks_into_other_consumers(tmp_path, tls_contexts):
    async with upstream(
        tls_contexts[0], response_headers=[(b"Set-Cookie", b"session=private-cookie; Path=/")]
    ) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            first, second = Guard(owner), Guard(owner)
            try:
                response = await gate.send(owner, request(port, first))
                assert not any(name.lower() == "set-cookie" for name, _ in response.headers)
                assert not gate._states[owner].cookies
                await gate.send(owner, RequestIntent("GET", f"https://api.test:{port}/mcp"))
                await gate.send(owner, request(port, second))
                await gate.send(owner, request(port, Guard(owner, first.cookie_jars)))
                assert b"cookie" not in dict(seen[1][0].headers)
                assert b"cookie" not in dict(seen[2][0].headers)
                assert dict(seen[3][0].headers)[b"cookie"] == b"session=private-cookie"
                first.revoke()
                assert not first.cookie_jars
            finally:
                await gate.aclose()


@pytest.mark.asyncio
async def test_guard_revocation_ends_idle_response_and_releases_connection(tmp_path, tls_contexts):
    release = asyncio.Event()
    async with upstream(tls_contexts[0], wait=release, streaming=True) as (port, _seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            guard = Guard(owner)
            try:
                with pytest.raises(EgressDeniedError, match="guard_revoked"):
                    async with gate.stream(owner, request(port, guard)) as response:
                        assert await anext(response.body) == b"ok"
                        assert guard.sent and guard.connections
                        guard.revoke()
                        await asyncio.wait_for(anext(response.body), 1)
                assert not guard.connections and owner.model_allowed
                events = await owner.audit.recent(
                    owner.identity.owner_id, owner.identity.generation
                )
                assert any(
                    e["result"] == "unknown" and e["reason"] == "guard_revoked" for e in events
                )
            finally:
                release.set()
                await gate.aclose()
