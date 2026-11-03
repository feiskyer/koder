from __future__ import annotations

import asyncio
import datetime
import json
import sqlite3
import ssl
from contextlib import asynccontextmanager
from urllib.parse import parse_qs

import h11
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from koder_agent.auth.vault import CredentialRecord, SecretRef
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.egress import (
    EgressDeniedError,
    EgressGate,
    EgressRequestError,
    HostHttpClient,
    RequestIntent,
)


class MemoryVault:
    def __init__(self, secret="private-sentinel"):
        self.record = CredentialRecord(SecretRef("api/work"), secret, revision=1)
        self.listeners = []

    def add_revocation_listener(self, callback):
        self.listeners.append(callback)
        return lambda: self.listeners.remove(callback)

    async def get(self, ref):
        assert ref == self.record.ref
        return self.record

    async def check_revisions(self, expected):
        from koder_agent.auth.vault import VaultRevisionError

        if any(
            ref != self.record.ref or revision != self.record.revision for ref, revision in expected
        ):
            raise VaultRevisionError("Credential revision changed")

    def revoke(self):
        for callback in self.listeners:
            callback(self.record.ref)


async def noop(*args):
    pass


@asynccontextmanager
async def owner_for(tmp_path, *, network, bindings=(), node="main"):
    config = parse_sandbox_config(
        {
            "version": 1,
            "enabled": True,
            "network": network,
            "credentials": {"bindings": list(bindings)},
        }
    )
    audit = EventLog(tmp_path / (node + ".sqlite"))
    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", node, "generation"),
        ExecutionPlan("test", "policy", config, "ForcedProxy"),
        audit=audit,
        persist=noop,
        terminate=lambda: asyncio.sleep(0, result=StopResult("confirmed-deleted", "test")),
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=noop, apply_run_policy=noop)
    try:
        yield owner
    finally:
        await owner.emergency_stop()
        await audit.aclose()


def binding(*, kind="sandbox_env", body=False):
    result = {
        "id": "api-work",
        "kind": kind,
        "source": {"secretRef": "vault://api/work"},
        "allowedHosts": ["api.test"],
        "phases": ["run"],
    }
    if kind == "sandbox_env":
        result.update(env="API_KEY", inject={"header": True, "body": body})
    return result


def network(port, **rule_values):
    return {
        "mode": "restricted",
        "allowedHosts": ["api.test"],
        "rules": [
            {
                "id": "api",
                "host": "api.test",
                "port": port,
                "allowedNetworks": ["127.0.0.1/32"],
                **rule_values,
            }
        ],
    }


@pytest.fixture
def tls_contexts(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "api.test")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("api.test")]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(cert_path, key_path)
    server.set_alpn_protocols(["http/1.1"])
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.load_verify_locations(cafile=cert_path)
    return server, client


@asynccontextmanager
async def upstream(
    context, *, response_headers=(), response_body=b"ok", status=200, wait=None, streaming=False
):
    seen, tasks = [], set()

    async def connection(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            protocol = h11.Connection(h11.SERVER)
            request, chunks = None, []
            while True:
                event = protocol.next_event()
                if event is h11.NEED_DATA:
                    data = await reader.read(65536)
                    if not data:
                        return
                    protocol.receive_data(data)
                elif isinstance(event, h11.Request):
                    request = event
                elif isinstance(event, h11.Data):
                    chunks.append(bytes(event.data))
                elif isinstance(event, h11.EndOfMessage):
                    break
            seen.append((request, b"".join(chunks)))
            if wait is not None and not streaming:
                await wait.wait()
            writer.write(
                protocol.send(
                    h11.Response(
                        status_code=status,
                        headers=[
                            *response_headers,
                            (b"Transfer-Encoding", b"chunked")
                            if streaming
                            else (b"Content-Length", str(len(response_body)).encode()),
                            (b"Connection", b"close"),
                        ],
                    )
                )
            )
            writer.write(protocol.send(h11.Data(data=response_body)))
            if streaming and wait is not None:
                await writer.drain()
                await wait.wait()
            writer.write(protocol.send(h11.EndOfMessage()))
            await writer.drain()
        except (ConnectionError, asyncio.CancelledError, ssl.SSLError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, ssl.SSLError):
                pass
            tasks.discard(task)

    server = await asyncio.start_server(connection, "127.0.0.1", 0, ssl=context)
    port = server.sockets[0].getsockname()[1]
    try:
        yield port, seen
    finally:
        server.close()
        await server.wait_closed()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def loopback(host, port):
    assert host == "api.test"
    return ("127.0.0.1",)


@pytest.mark.asyncio
async def test_real_tls_replaces_marker_and_keeps_auth_cookie_host_side(tmp_path, tls_contexts):
    vault = MemoryVault()
    async with upstream(
        tls_contexts[0],
        response_headers=[
            (b"Set-Cookie", b"login=private-cookie; Path=/"),
            (b"Authorization", b"private-response-auth"),
        ],
    ) as (port, seen):
        async with owner_for(tmp_path, network=network(port), bindings=[binding()]) as owner:
            gate = EgressGate(vault, ssl_context=tls_contexts[1], resolver=loopback)
            access = await gate.prepare_phase_access(owner)
            assert "private-sentinel" not in repr(access)
            assert access.env["API_KEY"] != "private-sentinel"
            assert await gate.prepare_phase_access(owner) is access
            proxy_owner, admission = gate.authorize_proxy(access.proxy_authorization)
            assert proxy_owner is owner
            headers = (
                ("Authorization", "Bearer " + access.env["API_KEY"]),
                ("Proxy-Authorization", access.proxy_authorization),
            )
            response = await gate.send(
                owner,
                RequestIntent(
                    "GET",
                    f"https://api.test:{port}/items",
                    headers,
                    admission=admission,
                    via_proxy=True,
                ),
            )
            assert response.body == b"ok"
            assert not any(
                name.lower() in {"authorization", "set-cookie"} for name, _ in response.headers
            )
            await HostHttpClient(gate, owner).get(
                f"https://api.test:{port}/items", headers=headers[:1]
            )
            first = dict(seen[0][0].headers)
            second = dict(seen[1][0].headers)
            assert first[b"authorization"] == b"Bearer private-sentinel"
            assert b"proxy-authorization" not in first
            assert second[b"cookie"] == b"login=private-cookie"
            await gate.aclose()
    audit = (tmp_path / "main.sqlite").read_bytes()
    assert b"private-sentinel" not in audit and b"private-cookie" not in audit
    assert access.password.encode() not in audit and access.env["API_KEY"].encode() not in audit
    assert b"127.0.0.1" in audit


@pytest.mark.asyncio
async def test_body_marker_json_and_form_are_parsed_and_escaped(tmp_path, tls_contexts):
    secret = 'a"\\\n snowman \u2603'
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(
            tmp_path, network=network(port), bindings=[binding(body=True)]
        ) as owner:
            gate = EgressGate(MemoryVault(secret), ssl_context=tls_contexts[1], resolver=loopback)
            access = await gate.prepare_phase_access(owner)
            marker = access.env["API_KEY"]
            await gate.send(
                owner,
                RequestIntent(
                    "POST",
                    f"https://api.test:{port}/",
                    (("Content-Type", "application/json"),),
                    json.dumps({"token": marker}).encode(),
                ),
            )
            assert json.loads(seen[0][1]) == {"token": secret}
            await gate.send(
                owner,
                RequestIntent(
                    "POST",
                    f"https://api.test:{port}/",
                    (("Content-Type", "application/x-www-form-urlencoded"),),
                    ("token=" + marker).encode(),
                ),
            )
            assert parse_qs(seen[1][1].decode()) == {"token": [secret]}
            assert int(dict(seen[1][0].headers)[b"content-length"]) == len(seen[1][1])
            await gate.aclose()


@pytest.mark.asyncio
async def test_marker_wrong_position_owner_and_revocation_never_send(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port), bindings=[binding()]) as owner:
            vault = MemoryVault()
            gate = EgressGate(vault, ssl_context=tls_contexts[1], resolver=loopback)
            access = await gate.prepare_phase_access(owner)
            marker = access.env["API_KEY"]
            with pytest.raises(EgressDeniedError, match="credential_in_url"):
                await gate.send(
                    owner, RequestIntent("GET", f"https://api.test:{port}/?token={marker}")
                )
            with pytest.raises(EgressDeniedError, match="credential_scope_mismatch"):
                await gate.send(
                    owner,
                    RequestIntent(
                        "POST",
                        f"https://api.test:{port}/",
                        (("Content-Type", "application/json"),),
                        json.dumps({"token": marker}).encode(),
                    ),
                )
            async with owner_for(
                tmp_path, network=network(port), bindings=[binding()], node="other"
            ) as other:
                with pytest.raises(EgressDeniedError, match="unrecognized_credential_marker"):
                    await gate.send(
                        other,
                        RequestIntent(
                            "GET", f"https://api.test:{port}/", (("Authorization", marker),)
                        ),
                    )
            vault.revoke()
            with pytest.raises(EgressDeniedError, match="invalid_proxy_credential"):
                gate.authorize_proxy(access.proxy_authorization)
            with pytest.raises(ControlDeniedError):
                await gate.send(owner, RequestIntent("GET", f"https://api.test:{port}/"))
            assert seen == []
            await gate.aclose()


@pytest.mark.asyncio
async def test_dns_await_cannot_reauthorize_under_a_new_epoch(tmp_path, tls_contexts):
    started, resume = asyncio.Event(), asyncio.Event()

    async def delayed(host, port):
        started.set()
        await resume.wait()
        return ("127.0.0.1",)

    async with owner_for(tmp_path, network=network(443)) as owner:
        gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=delayed)
        task = asyncio.create_task(gate.send(owner, RequestIntent("GET", "https://api.test/")))
        await started.wait()
        await owner.lock_network("user")
        await owner.clear_lock("user")
        resume.set()
        with pytest.raises((ControlDeniedError, EgressDeniedError)):
            await task
        await gate.aclose()


@pytest.mark.asyncio
async def test_private_dns_requires_exact_trusted_network_and_all_answers_are_checked(
    tmp_path, tls_contexts
):
    async def mixed(host, port):
        return ("1.1.1.1", "169.254.169.254")

    async with owner_for(
        tmp_path, network={"mode": "restricted", "allowedHosts": ["api.test"]}
    ) as owner:
        gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=mixed)
        with pytest.raises(EgressDeniedError, match="address_not_allowed"):
            await gate.send(owner, RequestIntent("GET", "https://api.test/"))
        await gate.aclose()


@pytest.mark.asyncio
async def test_fixed_auth_cannot_be_overridden_and_redirect_is_not_replayed(tmp_path, tls_contexts):
    async with upstream(
        tls_contexts[0], status=302, response_headers=[(b"Location", b"https://other.test/")]
    ) as (port, seen):
        async with owner_for(
            tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
        ) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            with pytest.raises(EgressDeniedError, match="protected_auth_override"):
                await gate.send(
                    owner,
                    RequestIntent(
                        "GET", f"https://api.test:{port}/", (("Authorization", "override"),)
                    ),
                )
            response = await gate.send(owner, RequestIntent("POST", f"https://api.test:{port}/"))
            assert response.status == 302
            assert len(seen) == 1
            assert dict(seen[0][0].headers)[b"authorization"] == b"Bearer private-sentinel"
            await gate.aclose()


@pytest.mark.asyncio
async def test_response_limit_and_tls_verification_are_enforced(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0], response_body=b"x" * 1024) as (port, seen):
        async with owner_for(tmp_path, network=network(port, maxResponseBytes=10)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            with pytest.raises(EgressDeniedError, match="response_too_large"):
                await gate.send(owner, RequestIntent("GET", f"https://api.test:{port}/"))
            await gate.aclose()
        untrusted = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        async with owner_for(tmp_path, network=network(port), node="untrusted") as owner:
            gate = EgressGate(MemoryVault(), ssl_context=untrusted, resolver=loopback)
            with pytest.raises(EgressRequestError):
                await gate.send(owner, RequestIntent("GET", f"https://api.test:{port}/"))
            await gate.aclose()
        assert len(seen) == 1


@pytest.mark.asyncio
async def test_exact_method_path_query_and_connect_preflight(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(
            tmp_path,
            network=network(port, methods=["GET"], pathPrefixes=["/items"], queryKeys=["page"]),
        ) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            await gate.validate_connect(owner, f"api.test:{port}")
            for method, path in (
                ("POST", "/items"),
                ("GET", "/items-secret"),
                ("GET", "/items?secret=x"),
                ("GET", "/items/%2e%2e/private"),
            ):
                with pytest.raises(EgressDeniedError):
                    await gate.send(owner, RequestIntent(method, f"https://api.test:{port}{path}"))
            response = await gate.send(
                owner, RequestIntent("GET", f"https://api.test:{port}/items/sub?page=1")
            )
            assert response.status == 200 and len(seen) == 1
            await gate.aclose()


@pytest.mark.asyncio
async def test_phase_credentials_survive_120_seconds_but_not_epoch_change(tmp_path, tls_contexts):
    async with owner_for(tmp_path, network=network(443), bindings=[binding()]) as owner:
        gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
        access = await gate.prepare_phase_access(owner)
        original_clock = owner._clock
        owner._clock = lambda: original_clock() + 121
        assert gate.authorize_proxy(access.proxy_authorization)[1] == access.admission
        await owner.lock_network("user")
        await owner.clear_lock("user")
        fresh = await gate.prepare_phase_access(owner)
        assert fresh.password != access.password and fresh.env != access.env
        with pytest.raises(EgressDeniedError):
            gate.authorize_proxy(access.proxy_authorization)
        await gate.aclose()


@pytest.mark.asyncio
async def test_service_stream_exposes_endpoint_before_eof_and_revokes_midstream(
    tmp_path, tls_contexts
):
    finish = asyncio.Event()
    async with upstream(
        tls_contexts[0],
        response_headers=[(b"Content-Type", b"text/event-stream")],
        response_body=b"event: endpoint\ndata: /messages\n\n",
        wait=finish,
        streaming=True,
    ) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            with pytest.raises((ControlDeniedError, EgressRequestError)):
                async with gate.stream(
                    owner, RequestIntent("GET", f"https://api.test:{port}/sse")
                ) as response:
                    assert response.status == 200 and not finish.is_set()
                    chunk = await asyncio.wait_for(anext(response.body), timeout=1)
                    assert b"/messages" in chunk
                    await owner.lock_network("user")
                    await anext(response.body)
            assert len(seen) == 1
            await gate.aclose()


@pytest.mark.asyncio
async def test_stream_can_close_in_another_task_and_early_close_is_not_success(
    tmp_path, tls_contexts
):
    finish = asyncio.Event()
    async with upstream(
        tls_contexts[0], response_body=b"first-event", wait=finish, streaming=True
    ) as (port, _):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            context = gate.stream(owner, RequestIntent("POST", f"https://api.test:{port}/sse"))
            response = await context.__aenter__()
            assert await anext(response.body) == b"first-event"
            await asyncio.create_task(context.__aexit__(None, None, None))
            await gate.aclose()
    with sqlite3.connect(tmp_path / "main.sqlite") as db:
        events = [
            json.loads(row[0])
            for row in db.execute("SELECT payload FROM events WHERE operation_id IS NOT NULL")
        ]
    assert [item["result"] for item in events] == ["begin", "unknown"]
    assert events[-1]["reason"] == "stream_closed_early"


@pytest.mark.asyncio
async def test_stream_deadline_closes_connection_without_cancelling_header_requester(
    tmp_path, tls_contexts
):
    finish = asyncio.Event()
    async with upstream(
        tls_contexts[0], response_body=b"first-event", wait=finish, streaming=True
    ) as (port, _):
        async with owner_for(tmp_path, network=network(port, requestTimeoutSeconds=0.1)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            context = gate.stream(owner, RequestIntent("GET", f"https://api.test:{port}/sse"))
            response = await context.__aenter__()
            assert await anext(response.body) == b"first-event"
            await asyncio.sleep(0.15)
            with pytest.raises(TimeoutError) as error:
                await anext(response.body)
            with pytest.raises(EgressRequestError):
                await context.__aexit__(type(error.value), error.value, error.value.__traceback__)
            assert asyncio.current_task().cancelling() == 0
            await gate.aclose()


@pytest.mark.asyncio
async def test_denied_concurrent_calls_cannot_release_another_requests_slot(tmp_path, tls_contexts):
    finish = asyncio.Event()
    async with upstream(tls_contexts[0], wait=finish) as (port, seen):
        async with owner_for(tmp_path, network=network(port, maxConcurrentRequests=1)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            request = RequestIntent("GET", f"https://api.test:{port}/")
            first = asyncio.create_task(gate.send(owner, request))
            async with asyncio.timeout(1):
                while not seen:
                    await asyncio.sleep(0.001)
            for _ in range(3):
                with pytest.raises(EgressDeniedError, match="request_concurrency_limit"):
                    await gate.send(owner, request)
            finish.set()
            assert (await first).body == b"ok"
            assert (await gate.send(owner, request)).body == b"ok"
            assert len(seen) == 2
            await gate.aclose()


@pytest.mark.asyncio
async def test_cancelled_post_has_one_upstream_call_and_unknown_receipt(tmp_path, tls_contexts):
    finish = asyncio.Event()
    async with upstream(tls_contexts[0], wait=finish) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            task = asyncio.create_task(
                gate.send(
                    owner, RequestIntent("POST", f"https://api.test:{port}/", body=b"mutation")
                )
            )
            async with asyncio.timeout(1):
                while not seen:
                    await asyncio.sleep(0.001)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(seen) == 1
            await gate.aclose()
    with sqlite3.connect(tmp_path / "main.sqlite") as db:
        rows = db.execute(
            "SELECT result,durable FROM events WHERE operation_id IS NOT NULL"
        ).fetchall()
    assert rows == [("begin", 1), ("unknown", 1)]


@pytest.mark.asyncio
async def test_existing_host_oauth_header_still_gets_durable_audit(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            await gate.send(
                owner,
                RequestIntent(
                    "GET",
                    f"https://api.test:{port}/mcp",
                    (("Authorization", "Bearer host-oauth-secret"),),
                ),
            )
            assert dict(seen[0][0].headers)[b"authorization"] == b"Bearer host-oauth-secret"
            await gate.aclose()
    with sqlite3.connect(tmp_path / "main.sqlite") as db:
        rows = db.execute(
            "SELECT durable,payload FROM events WHERE operation_id IS NOT NULL"
        ).fetchall()
    assert len(rows) == 2 and all(row[0] == 1 for row in rows)
    assert all("host-oauth-secret" not in row[1] for row in rows)
