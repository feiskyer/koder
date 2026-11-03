"""SigV4 acceptance against independent HMAC verification and real TLS peers."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import sqlite3
from dataclasses import replace
from urllib.parse import parse_qsl, quote, urlsplit

import h11
import pytest

from koder_agent.auth.vault import CredentialRecord
from koder_agent.harness.sandbox.authority import constrain_plan
from koder_agent.harness.sandbox.control import ControlDeniedError
from koder_agent.harness.sandbox.egress import (
    EgressDeniedError,
    EgressGate,
    EgressRequestError,
    HostHttpClient,
    RequestIntent,
)
from koder_agent.harness.sandbox.proxy import ProxyServer
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    binding,
    loopback,
    network,
    owner_for,
    upstream,
)
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_gateway import forward_client
from tests.harness.sandbox.test_vault_revocation import REF, stores

ACCESS_KEY = "AKIDEXAMPLESIGV4"
SECRET_KEY = "synthetic-sigv4-secret/with+symbols"
SESSION_TOKEN = "synthetic-sigv4-session/token+value="
TARGET = (
    "/bucket/a//object%20name+part?q=space%20value&repeat=z&repeat=a&literal=%2B&blank=&plus=a+b"
)


def credential_value(token=SESSION_TOKEN):
    value = {"access_key_id": ACCESS_KEY, "secret_access_key": SECRET_KEY}
    if token is not None:
        value["session_token"] = token
    return json.dumps(value)


def sigv4_binding(service="s3"):
    return {
        **binding(kind="host_auth"),
        "auth": {"type": "sigv4", "service": service, "region": "us-east-1"},
    }


def verify_signature(request, body, port, *, token=SESSION_TOKEN, service="s3"):
    """Reconstruct AWS's canonical request from received bytes, without botocore."""
    headers = {}
    for name, value in request.headers:
        headers.setdefault(name.decode().lower(), []).append(value.decode("latin-1"))
    assert headers["host"] == [f"api.test:{port}"]
    assert len(headers["authorization"]) == 1
    match = re.fullmatch(
        r"AWS4-HMAC-SHA256 Credential=([^/]+)/([^,]+), "
        r"SignedHeaders=([^,]+), Signature=([a-f0-9]{64})",
        headers["authorization"][0],
    )
    assert match is not None
    access_key, scope, signed, signature = match.groups()
    assert access_key == ACCESS_KEY
    timestamp = headers["x-amz-date"][0]
    assert re.fullmatch(r"\d{8}T\d{6}Z", timestamp)
    date = timestamp[:8]
    assert scope == f"{date}/us-east-1/{service}/aws4_request"
    names = signed.split(";")
    assert names == sorted(set(names))
    assert {"host", "x-amz-date"} <= set(names)
    if token is None:
        assert "x-amz-security-token" not in headers
    else:
        assert headers["x-amz-security-token"] == [token]
        assert "x-amz-security-token" in names
    payload_hash = hashlib.sha256(body).hexdigest()
    if service == "s3":
        assert headers["x-amz-content-sha256"] == [payload_hash]
        assert "x-amz-content-sha256" in names
    else:
        assert "x-amz-content-sha256" not in headers
    target = urlsplit(request.target.decode("ascii"))
    canonical_query = "&".join(
        f"{key}={value}"
        for key, value in sorted(
            (quote(key, safe="-_.~"), quote(value, safe="-_.~"))
            for key, value in parse_qsl(target.query, keep_blank_values=True)
        )
    )
    canonical_headers = "".join(
        name + ":" + ",".join(" ".join(value.split()) for value in headers[name]) + "\n"
        for name in names
    )
    canonical_request = "\n".join(
        [
            request.method.decode(),
            target.path if service == "s3" else "/bucket/a/object%2520name%2Bpart",
            canonical_query,
            canonical_headers,
            signed,
            payload_hash,
        ]
    )
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            timestamp,
            scope,
            hashlib.sha256(canonical_request.encode()).hexdigest(),
        ]
    )
    key = ("AWS4" + SECRET_KEY).encode()
    for value in (date, "us-east-1", service, "aws4_request"):
        key = hmac.new(key, value.encode(), hashlib.sha256).digest()
    expected = hmac.new(key, string_to_sign.encode(), hashlib.sha256).hexdigest()
    assert hmac.compare_digest(signature, expected)
    return headers, names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,token,service",
    [("GET", None, "s3"), ("PUT", SESSION_TOKEN, "s3"), ("PUT", SESSION_TOKEN, "execute-api")],
)
async def test_host_client_signs_actual_query_duplicate_headers_body_and_cookie(
    tmp_path, tls_contexts, caplog, method, token, service
):
    caplog.set_level(logging.DEBUG, logger="botocore.auth")
    logger = logging.getLogger("botocore.auth")
    logger.debug("before host SigV4 signing")
    body = b"object\x00payload\xff\n" if method == "PUT" else b""
    async with upstream(
        tls_contexts[0],
        response_headers=[
            (b"Authorization", b"synthetic-response-auth"),
            (b"X-Amz-Security-Token", b"synthetic-response-token"),
            (b"Set-Cookie", b"login=synthetic-s3-cookie; Path=/"),
        ],
    ) as (port, seen):
        async with owner_for(
            tmp_path, network=network(port), bindings=[sigv4_binding(service)]
        ) as owner:
            gate = EgressGate(
                MemoryVault(credential_value(token)), ssl_context=tls_contexts[1], resolver=loopback
            )
            try:
                access = await gate.prepare_phase_access(owner)
                assert access.env == {}
                http = HostHttpClient(gate, owner)
                for _ in range(2):
                    response = await http.request(
                        method,
                        f"https://api.test:{port}{TARGET}",
                        headers=(
                            ("Host", "discarded-caller-host.test"),
                            ("Content-Type", "application/octet-stream"),
                            ("X-Amz-Meta-Label", "first  value"),
                            ("X-Amz-Meta-Label", "second\tvalue"),
                        ),
                        body=body,
                    )
                    assert response.status == 200 and response.body == b"ok"
                    assert not {"authorization", "x-amz-security-token", "set-cookie"} & {
                        name.lower() for name, _ in response.headers
                    }
                assert len(seen) == 2
                for request, received_body in seen:
                    assert received_body == body
                    headers, names = verify_signature(
                        request, received_body, port, token=token, service=service
                    )
                    assert headers["x-amz-meta-label"] == ["first  value", "second\tvalue"]
                    assert "x-amz-meta-label" in names
                    assert request.target == TARGET.replace("space%20value", "space+value").encode()
                    assert b"proxy-authorization" not in dict(request.headers)
                headers, names = verify_signature(*seen[1], port, token=token, service=service)
                assert headers["cookie"] == ["login=synthetic-s3-cookie"]
                assert "cookie" in names
                assert not any(
                    value in repr(access) for value in (ACCESS_KEY, SECRET_KEY, SESSION_TOKEN)
                )
            finally:
                await gate.aclose()
    audit = (tmp_path / "main.sqlite").read_bytes()
    for value in (
        ACCESS_KEY,
        SECRET_KEY,
        SESSION_TOKEN,
        "synthetic-response-auth",
        "synthetic-response-token",
        "synthetic-s3-cookie",
    ):
        assert value.encode() not in audit
    logger.debug("after host SigV4 signing")
    assert SESSION_TOKEN not in caplog.text
    assert "synthetic-s3-cookie" not in caplog.text
    assert "before host SigV4 signing" in caplog.text
    assert "after host SigV4 signing" in caplog.text


@pytest.mark.asyncio
async def test_real_httpx_proxy_s3_signature_and_host_mismatch_denial(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port), bindings=[sigv4_binding()]) as owner:
            gate = EgressGate(
                MemoryVault(credential_value()), ssl_context=tls_contexts[1], resolver=loopback
            )
            proxy = ProxyServer(gate, tls=True)
            try:
                endpoint = await proxy.start()
                access = await gate.prepare_phase_access(owner)
                async with forward_client(proxy, endpoint, access) as http:
                    url = f"https://api.test:{port}{TARGET}"
                    response = await http.put(url, content=b"proxy object")
                    assert response.status_code == 200 and response.content == b"ok"
                    response = await http.get(url, headers={"Host": "other.test"})
                    assert response.status_code == 403
                assert len(seen) == 1
                request, body = seen[0]
                assert request.method == b"PUT" and body == b"proxy object"
                verify_signature(request, body, port)
                assert b"proxy-authorization" not in dict(request.headers)
            finally:
                await proxy.aclose()
                await gate.aclose()


@pytest.mark.asyncio
async def test_sigv4_protected_fields_presigning_and_request_trailers_never_send(
    tmp_path, tls_contexts
):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port), bindings=[sigv4_binding()]) as owner:
            gate = EgressGate(
                MemoryVault(credential_value()), ssl_context=tls_contexts[1], resolver=loopback
            )
            try:
                url = f"https://api.test:{port}/bucket/object"
                for name in (
                    "Authorization",
                    "Date",
                    "X-Amz-Date",
                    "X-Amz-Security-Token",
                    "X-Amz-Content-SHA256",
                ):
                    with pytest.raises(EgressDeniedError, match="auth_override"):
                        await gate.send(owner, RequestIntent("PUT", url, ((name, "override"),)))
                with pytest.raises(EgressDeniedError, match="presigned_query_unsupported"):
                    await gate.send(owner, RequestIntent("GET", url + "?X-AmZ-Signature=override"))
                with pytest.raises(EgressDeniedError, match="sigv4_request_trailers_unsupported"):
                    await gate.send(
                        owner,
                        RequestIntent("PUT", url, trailers=(("X-Object-Checksum", "checksum"),)),
                    )
                with pytest.raises(EgressDeniedError, match="host_not_allowed"):
                    await gate.send(owner, RequestIntent("GET", "https://other.test/object"))
                previous = owner.capture()
                await owner.lock_network("user")
                await owner.clear_lock("user")
                with pytest.raises(ControlDeniedError):
                    await gate.send(owner, RequestIntent("GET", url, admission=previous))
                assert seen == []
            finally:
                await gate.aclose()


@pytest.mark.asyncio
async def test_sigv4_ancestor_cannot_delegate_another_signing_region(tmp_path):
    async with owner_for(tmp_path, network=network(443), bindings=[sigv4_binding()]) as parent:
        binding_config = parent.plan.config.credentials[0]
        child = replace(
            parent.plan,
            policy_digest="child-policy",
            config=replace(
                parent.plan.config,
                credentials=(
                    replace(binding_config, auth=replace(binding_config.auth, region="eu-west-1")),
                ),
            ),
        )
        with pytest.raises(ValueError, match="not delegated"):
            constrain_plan(child, bounds=(parent.plan,))


@pytest.mark.asyncio
async def test_real_vault_revision_after_signing_before_tls_write_sends_no_application_bytes(
    tmp_path, tls_contexts, monkeypatch
):
    application_bytes, connections = [], []
    closed = asyncio.Event()

    async def serve(reader, writer):
        try:
            application_bytes.append(await reader.read(1))
        finally:
            writer.close()
            await writer.wait_closed()
            closed.set()

    class SignedGuard:
        credential_id = "signed-request-observer"
        cookie_jars = {}
        signed = False

        async def check(self, _owner, _admission, *, headers, **kwargs):
            assert dict(headers)["Authorization"].startswith("AWS4-HMAC-SHA256 ")
            self.signed = True

        def bind_connection(self, close):
            return lambda: None

        def mark_sent(self):
            pytest.fail("revoked SigV4 request reached the application write boundary")

    server = await asyncio.start_server(serve, "127.0.0.1", 0, ssl=tls_contexts[0])
    port = server.sockets[0].getsockname()[1]
    try:
        async with stores(tmp_path / "vault/vault.enc") as (live, external):
            await live.put(CredentialRecord(REF, credential_value()), expected_revision=1)
            async with owner_for(
                tmp_path, network=network(port), bindings=[sigv4_binding()]
            ) as owner:
                gate = EgressGate(live, ssl_context=tls_contexts[1], resolver=loopback)
                guard = SignedGuard()
                original = asyncio.open_connection

                async def connect_then_replace(*args, **kwargs):
                    assert guard.signed
                    connection = await original(*args, **kwargs)
                    assert connection[1].get_extra_info("ssl_object") is not None
                    connections.append(connection)
                    revision = (await external.get(REF)).revision
                    await external.put(
                        CredentialRecord(REF, credential_value("replacement-session-token")),
                        expected_revision=revision,
                    )
                    return connection

                monkeypatch.setattr(asyncio, "open_connection", connect_then_replace)
                try:
                    with pytest.raises((EgressDeniedError, ControlDeniedError)):
                        await gate.send(
                            owner,
                            RequestIntent(
                                "PUT",
                                f"https://api.test:{port}/object",
                                body=b"object",
                                guard=guard,
                            ),
                        )
                    await asyncio.wait_for(closed.wait(), timeout=2)
                    assert application_bytes == [b""] and len(connections) == 1
                    assert "credential_revoked" in owner.lock_reasons
                finally:
                    await gate.aclose()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_s3_put_disconnect_has_one_attempt_and_unknown_receipt(tmp_path, tls_contexts):
    body = b"object-data-" * 32768
    seen = []
    disconnected = asyncio.Event()

    async def disconnect_mid_body(reader, writer):
        protocol = h11.Connection(h11.SERVER)
        request = None
        try:
            while True:
                event = protocol.next_event()
                if event is h11.NEED_DATA:
                    data = await reader.read(4096)
                    if not data:
                        return
                    protocol.receive_data(data)
                elif isinstance(event, h11.Request):
                    request = event
                elif isinstance(event, h11.Data):
                    seen.append((request, bytes(event.data)))
                    writer.transport.abort()
                    return
        finally:
            writer.close()
            disconnected.set()

    server = await asyncio.start_server(disconnect_mid_body, "127.0.0.1", 0, ssl=tls_contexts[0])
    port = server.sockets[0].getsockname()[1]
    try:
        async with owner_for(tmp_path, network=network(port), bindings=[sigv4_binding()]) as owner:
            gate = EgressGate(
                MemoryVault(credential_value()), ssl_context=tls_contexts[1], resolver=loopback
            )
            try:
                with pytest.raises(EgressRequestError, match="no automatic replay"):
                    await HostHttpClient(gate, owner).request(
                        "PUT", f"https://api.test:{port}/bucket/object", body=body
                    )
                await asyncio.wait_for(disconnected.wait(), timeout=2)
                assert len(seen) == 1
                request, partial_body = seen[0]
                assert request.method == b"PUT"
                assert 0 < len(partial_body) < len(body) and body.startswith(partial_body)
                verify_signature(request, body, port)
            finally:
                await gate.aclose()
    finally:
        server.close()
        await server.wait_closed()
    with sqlite3.connect(tmp_path / "main.sqlite") as db:
        rows = db.execute(
            "SELECT result,durable,operation_id FROM events WHERE operation_id IS NOT NULL"
        ).fetchall()
    assert [(result, durable) for result, durable, _ in rows] == [("begin", 1), ("unknown", 1)]
    assert rows[0][2] == rows[1][2]
