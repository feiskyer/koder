"""Persistent credential changes revoke existing host and compute access."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager

import pytest

from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
from koder_agent.harness.sandbox.control import ControlDeniedError
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, RequestIntent
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    binding,
    loopback,
    network,
    owner_for,
    upstream,
)
from tests.harness.sandbox.test_egress import (
    tls_contexts as tls_contexts,
)

PASSPHRASE = b"synthetic-revocation-test-passphrase"
REF = SecretRef("api/work")


@asynccontextmanager
async def stores(path):
    live, external = SecretStore(path), SecretStore(path)
    await live.unlock(UnlockSource.passphrase(PASSPHRASE))
    await live.put(CredentialRecord(REF, "synthetic-original-value"))
    await external.unlock(UnlockSource.passphrase(PASSPHRASE))
    try:
        yield live, external
    finally:
        await external.lock()
        await live.lock()


async def mutate(store, operation):
    revision = (await store.get(REF)).revision
    if operation == "remove":
        await store.remove(REF, revision)
    else:
        await store.put(
            CredentialRecord(REF, "synthetic-replacement-value"), expected_revision=revision
        )


def request_for(access, port, location):
    if location == "host_auth":
        return RequestIntent("GET", f"https://api.test:{port}/items")
    marker = access.env["API_KEY"]
    if location == "header":
        return RequestIntent("GET", f"https://api.test:{port}/items", (("Authorization", marker),))
    return RequestIntent(
        "POST",
        f"https://api.test:{port}/items",
        (("Content-Type", "application/json"),),
        json.dumps({"token": marker}).encode(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["remove", "replace"])
@pytest.mark.parametrize("location", ["host_auth", "header", "body"])
async def test_independent_store_mutation_revokes_bound_access(
    tmp_path, tls_contexts, operation, location
):
    declared = binding(
        kind="host_auth" if location == "host_auth" else "sandbox_env", body=location == "body"
    )
    async with stores(tmp_path / "vault/vault.enc") as (live, external):
        async with upstream(tls_contexts[0]) as (port, seen):
            async with owner_for(tmp_path, network=network(port), bindings=[declared]) as owner:
                gate = EgressGate(live, ssl_context=tls_contexts[1], resolver=loopback)
                try:
                    access = await gate.prepare_phase_access(owner)
                    request = request_for(access, port, location)
                    assert (await gate.send(owner, request)).status == 200
                    assert len(seen) == 1
                    await mutate(external, operation)
                    with pytest.raises((EgressDeniedError, ControlDeniedError)):
                        await gate.send(owner, request)
                    assert "credential_revoked" in owner.lock_reasons
                    with pytest.raises(EgressDeniedError, match="invalid_proxy_credential"):
                        gate.authorize_proxy(access.proxy_authorization)
                    with pytest.raises(ControlDeniedError):
                        await gate.prepare_phase_access(owner)
                    assert len(seen) == 1
                finally:
                    await gate.aclose()


@pytest.mark.asyncio
async def test_unrelated_update_preserves_phase_and_cookie(tmp_path, tls_contexts):
    async with stores(tmp_path / "vault/vault.enc") as (live, external):
        async with upstream(
            tls_contexts[0], response_headers=[(b"Set-Cookie", b"session=synthetic; Path=/")]
        ) as (port, seen):
            async with owner_for(
                tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
            ) as owner:
                gate = EgressGate(live, ssl_context=tls_contexts[1], resolver=loopback)
                try:
                    access = await gate.prepare_phase_access(owner)
                    request = request_for(access, port, "host_auth")
                    assert (await gate.send(owner, request)).status == 200
                    await external.put(CredentialRecord(SecretRef("unrelated"), "different"))
                    assert await gate.prepare_phase_access(owner) is access
                    assert (await gate.send(owner, request)).status == 200
                    assert dict(seen[1][0].headers)[b"cookie"] == b"session=synthetic"
                    assert not owner.lock_reasons
                finally:
                    await gate.aclose()


@pytest.mark.asyncio
async def test_explicit_rebind_uses_new_revision_without_old_cookie(tmp_path, tls_contexts):
    async with stores(tmp_path / "vault/vault.enc") as (live, external):
        async with upstream(
            tls_contexts[0], response_headers=[(b"Set-Cookie", b"session=old; Path=/")]
        ) as (port, seen):
            async with owner_for(
                tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
            ) as owner:
                gate = EgressGate(live, ssl_context=tls_contexts[1], resolver=loopback)
                try:
                    previous = await gate.prepare_phase_access(owner)
                    request = request_for(previous, port, "host_auth")
                    assert (await gate.send(owner, request)).status == 200
                    await mutate(external, "replace")
                    with pytest.raises((EgressDeniedError, ControlDeniedError)):
                        await gate.send(owner, request)
                    await owner.clear_lock("credential_revoked")
                    current = await gate.prepare_phase_access(owner)
                    assert current.credential_revisions != previous.credential_revisions
                    with pytest.raises(EgressDeniedError, match="invalid_proxy_credential"):
                        gate.authorize_proxy(previous.proxy_authorization)
                    assert (
                        await gate.send(owner, request_for(current, port, "host_auth"))
                    ).status == 200
                    outgoing = dict(seen[1][0].headers)
                    assert outgoing[b"authorization"] == b"Bearer synthetic-replacement-value"
                    assert b"cookie" not in outgoing
                    assert len(seen) == 2
                finally:
                    await gate.aclose()


@pytest.mark.asyncio
async def test_unreadable_vault_revokes_bound_access(tmp_path, tls_contexts):
    path = tmp_path / "vault/vault.enc"
    async with stores(path) as (live, _):
        async with upstream(tls_contexts[0]) as (port, seen):
            async with owner_for(
                tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
            ) as owner:
                gate = EgressGate(live, ssl_context=tls_contexts[1], resolver=loopback)
                try:
                    access = await gate.prepare_phase_access(owner)
                    path.write_bytes(b"corrupt synthetic Vault")
                    with pytest.raises((EgressDeniedError, ControlDeniedError)):
                        await gate.send(owner, request_for(access, port, "host_auth"))
                    assert "credential_revoked" in owner.lock_reasons
                    assert seen == []
                    assert path.read_bytes() == b"corrupt synthetic Vault"
                finally:
                    await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["remove", "replace"])
async def test_mutation_during_connection_does_not_send_prepared_auth(
    tmp_path, tls_contexts, monkeypatch, operation
):
    async with stores(tmp_path / "vault/vault.enc") as (live, external):
        async with upstream(tls_contexts[0]) as (port, seen):
            async with owner_for(
                tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
            ) as owner:
                gate = EgressGate(live, ssl_context=tls_contexts[1], resolver=loopback)
                original = asyncio.open_connection

                async def connect_then_mutate(*args, **kwargs):
                    connection = await original(*args, **kwargs)
                    await mutate(external, operation)
                    return connection

                monkeypatch.setattr(asyncio, "open_connection", connect_then_mutate)
                try:
                    with pytest.raises((EgressDeniedError, ControlDeniedError)):
                        await gate.send(owner, RequestIntent("POST", f"https://api.test:{port}/"))
                    assert seen == []
                finally:
                    await gate.aclose()


@pytest.mark.asyncio
async def test_external_remove_closes_idle_stream_without_consumer_activity(tmp_path, tls_contexts):
    disconnected = asyncio.Event()
    handlers = set()

    async def serve(reader, writer):
        handlers.add(asyncio.current_task())
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
                b"Content-Type: text/event-stream\r\n\r\n5\r\nhello\r\n"
            )
            await writer.drain()
            assert await reader.read() == b""
            disconnected.set()
        finally:
            writer.close()
            await writer.wait_closed()
            handlers.discard(asyncio.current_task())

    server = await asyncio.start_server(serve, "127.0.0.1", 0, ssl=tls_contexts[0])
    port = server.sockets[0].getsockname()[1]
    try:
        async with stores(tmp_path / "vault/vault.enc") as (live, external):
            async with owner_for(
                tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
            ) as owner:
                gate = EgressGate(live, ssl_context=tls_contexts[1], resolver=loopback)
                try:
                    with pytest.raises(ControlDeniedError):
                        async with gate.stream(
                            owner, RequestIntent("GET", f"https://api.test:{port}/sse")
                        ) as response:
                            assert await anext(response.body) == b"hello"
                            await mutate(external, "remove")
                            # No new request or body iteration wakes the gate here.
                            await asyncio.wait_for(disconnected.wait(), timeout=3)
                            assert "credential_revoked" in owner.lock_reasons
                            await anext(response.body)
                finally:
                    await gate.aclose()
    finally:
        server.close()
        await server.wait_closed()
        for task in tuple(handlers):
            task.cancel()
        await asyncio.gather(*handlers, return_exceptions=True)


@pytest.mark.asyncio
async def test_real_cli_remove_revokes_running_gate(tmp_path, tls_contexts, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    async with stores(tmp_path / ".koder/vault/v1/vault.enc") as (live, _):
        async with upstream(tls_contexts[0]) as (port, seen):
            async with owner_for(
                tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
            ) as owner:
                gate = EgressGate(live, ssl_context=tls_contexts[1], resolver=loopback)
                reader, writer = os.pipe()
                process = None
                try:
                    access = await gate.prepare_phase_access(owner)
                    request = request_for(access, port, "host_auth")
                    assert (await gate.send(owner, request)).status == 200
                    os.write(writer, PASSPHRASE)
                    os.close(writer)
                    writer = None
                    process = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "koder_agent.cli",
                        "vault",
                        "remove",
                        REF.uri,
                        "--unlock-fd",
                        str(reader),
                        "--expected-revision",
                        "1",
                        pass_fds=(reader,),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=20)
                    assert process.returncode == 0, stderr.decode()
                    assert b"Removed vault://api/work" in stdout
                    with pytest.raises((EgressDeniedError, ControlDeniedError)):
                        await gate.send(owner, request)
                    assert len(seen) == 1
                finally:
                    if process is not None and process.returncode is None:
                        process.kill()
                        await process.communicate()
                    os.close(reader)
                    if writer is not None:
                        os.close(writer)
                    await gate.aclose()


@pytest.mark.asyncio
async def test_stale_credential_validation_cannot_revoke_replacement_state(tmp_path):
    from koder_agent.auth.vault import VaultRevisionError

    async with owner_for(tmp_path, network=network(443), bindings=[binding()]) as owner:
        vault = MemoryVault()
        gate = EgressGate(vault)
        try:
            previous = await gate.prepare_phase_access(owner)
            old_state = gate._states[owner]
            started, finish = asyncio.Event(), asyncio.Event()

            async def delayed_failure(expected):
                started.set()
                await finish.wait()
                raise VaultRevisionError("old check failed")

            original = vault.check_revisions
            vault.check_revisions = delayed_failure
            pending = asyncio.create_task(gate._check_credentials(old_state))
            await started.wait()
            vault.check_revisions = original
            await owner.lock_network("user")
            await owner.clear_lock("user")
            replacement = await gate.prepare_phase_access(owner)
            finish.set()
            with pytest.raises(EgressDeniedError):
                await pending
            assert replacement.proxy_authorization != previous.proxy_authorization
            assert gate.authorize_proxy(replacement.proxy_authorization)[0] is owner
            assert not owner.lock_reasons
        finally:
            await gate.aclose()
