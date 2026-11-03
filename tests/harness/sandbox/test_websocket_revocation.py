"""Live WS failure sources revoke access without replaying an upstream effect."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
from websockets.exceptions import ConnectionClosed, InvalidProxyStatus

from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
from koder_agent.harness.sandbox.audit import AuditEvent, AuditUnavailableError
from koder_agent.harness.sandbox.control import Phase
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate
from koder_agent.harness.sandbox.gateway import GatewayServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, loopback, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_proxy import audited, await_audit
from tests.harness.sandbox.test_request_guard import Guard
from tests.harness.sandbox.test_websocket_proxy import (
    request_events,
    websocket_client,
    websocket_peer,
)


@asynccontextmanager
async def session(tmp_path, peer, tls, *, vault=None, held_auth=True):
    async with owner_for(
        tmp_path,
        network=network(peer.port),
        bindings=[binding(kind="host_auth")] if held_auth else [],
    ) as owner:
        gate = EgressGate(vault or MemoryVault(), websocket_ssl_context=tls, resolver=loopback)
        proxy = GatewayServer(gate, forward_proxy=True)
        try:
            access = await gate.prepare_phase_access(owner)
            yield SimpleNamespace(
                owner=owner,
                gate=gate,
                proxy=proxy,
                endpoint=await proxy.start(),
                access=access,
                port=peer.port,
            )
        finally:
            await proxy.aclose()
            await gate.aclose()


async def closed_without_replay(client, peer):
    with pytest.raises(ConnectionClosed):
        await asyncio.wait_for(client.recv(), 5)
    await asyncio.wait_for(client.wait_closed(), 2)
    entry = await asyncio.wait_for(peer.closed.get(), 2)
    assert client.close_code != 1000 and entry.connection.close_code != 1000
    assert len(peer.requests) == 1 and entry.messages == ["one effect"]


@pytest.mark.asyncio
async def test_persisted_vault_revision_closes_live_websocket_and_rejects_old_access(
    tmp_path, tls_contexts
):
    path = tmp_path / "vault.enc"
    phrase = b"synthetic websocket revision phrase"
    vault, updater = SecretStore(path), SecretStore(path)
    ref = SecretRef("api/work")
    await vault.unlock(UnlockSource.passphrase(phrase))
    await vault.put(CredentialRecord(ref, "synthetic-original"))
    try:
        async with websocket_peer(tls_contexts[0]) as peer:
            async with session(tmp_path, peer, tls_contexts[1], vault=vault) as runtime:
                async with websocket_client(runtime, "/vault") as client:
                    await client.send("one effect")
                    assert await client.recv() == "one effect"
                    assert (
                        peer.requests[0].request.headers["Authorization"]
                        == "Bearer synthetic-original"
                    )
                    # A separate store commits to the encrypted file. It has no
                    # access to Gate's in-process revocation listeners.
                    await updater.unlock(UnlockSource.passphrase(phrase))
                    await updater.put(
                        CredentialRecord(ref, "synthetic-replacement"), expected_revision=1
                    )
                    assert (await updater.get(ref)).revision == 2
                    await closed_without_replay(client, peer)
                assert runtime.owner.phase == Phase.LOCKED
                assert "credential_revoked" in runtime.owner.lock_reasons
                with pytest.raises(EgressDeniedError):
                    runtime.gate.authorize_proxy(runtime.access.proxy_authorization)
                with pytest.raises(InvalidProxyStatus) as error:
                    async with websocket_client(runtime, "/vault"):
                        pytest.fail("old phase access survived persistent credential rotation")
                assert error.value.response.status_code == 407 and len(peer.requests) == 1
                events = await await_audit(runtime.owner, {audited("/vault", "unknown")})
                receipt = request_events(events, "/vault")
                assert [item["result"] for item in reversed(receipt)] == ["begin", "unknown"]
                assert len({item["operation_id"] for item in receipt}) == 1
    finally:
        await updater.lock()
        await vault.lock()


@pytest.mark.asyncio
async def test_guard_revocation_closes_only_guarded_live_websocket(tmp_path, tls_contexts):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with session(tmp_path, peer, tls_contexts[1], held_auth=False) as runtime:
            guard = Guard(runtime.owner)
            websocket = runtime.gate.websocket

            @asynccontextmanager
            async def guarded(owner, request, writer, **kwargs):
                request = replace(
                    request,
                    guard=guard,
                    headers=(*request.headers, ("Authorization", "Bearer guarded-secret")),
                )
                async with websocket(owner, request, writer, **kwargs) as relay:
                    yield relay

            runtime.gate.websocket = guarded
            async with websocket_client(runtime, "/guard") as client:
                await client.send("one effect")
                assert await client.recv() == "one effect"
                assert guard.sent and len(guard.connections) == 1
                assert peer.requests[0].request.headers["Authorization"] == "Bearer guarded-secret"
                before = len(guard.checks)
                guard.revoke()  # Changes check() and invokes actual bound connection callbacks.
                await closed_without_replay(client, peer)
            assert not guard.live and not guard.connections and not guard.cookie_jars
            assert len(guard.checks) > before
            assert runtime.owner.phase == Phase.RUN and not runtime.owner.lock_reasons
            assert (
                runtime.gate.authorize_proxy(runtime.access.proxy_authorization)[0] is runtime.owner
            )
            events = await await_audit(runtime.owner, {audited("/guard", "unknown")})
            receipt = request_events(events, "/guard")
            assert [item["result"] for item in reversed(receipt)] == ["begin", "unknown"]
            assert len({item["operation_id"] for item in receipt}) == 1


@pytest.mark.asyncio
async def test_actual_audit_insert_failure_locks_owner_and_closes_live_websocket(
    tmp_path, tls_contexts
):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with session(tmp_path, peer, tls_contexts[1]) as runtime:
            owner = runtime.owner
            async with websocket_client(runtime, "/audit") as client:
                await client.send("one effect")
                assert await client.recv() == "one effect"
                # Fail the real SQLite writer's next insert while retaining the
                # already durable begin event. Only this test's audit DB changes.
                with sqlite3.connect(owner.audit.path) as db:
                    db.execute(
                        "CREATE TRIGGER fail_next_event BEFORE INSERT ON events BEGIN SELECT RAISE(FAIL, 'synthetic audit failure'); END"
                    )
                with pytest.raises(AuditUnavailableError):
                    await owner.audit.emit(
                        AuditEvent(
                            kind="audit_probe",
                            owner_id=owner.identity.owner_id,
                            generation=owner.identity.generation,
                            phase=owner.phase,
                            epoch=owner.epoch,
                            result="begin",
                        )
                    )
                await closed_without_replay(client, peer)
            assert not owner.audit.available
            assert owner.phase == Phase.LOCKED and "audit_unavailable" in owner.lock_reasons
            with pytest.raises(PermissionError):
                owner.capture()
            with pytest.raises(EgressDeniedError):
                runtime.gate.authorize_proxy(runtime.access.proxy_authorization)
            events = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
            receipt = request_events(events, "/audit")
            # Audit failure cannot fabricate a durable terminal event; the
            # unmatched begin retains an unknown effect, never a replay license.
            assert len(receipt) == 1 and receipt[0]["result"] == "begin"
            assert len(peer.requests) == 1
