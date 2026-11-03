"""MCP Vault consumers over actual loopback TLS and the installed MCP SDK."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio
from agents.mcp import MCPServerSse, MCPServerStreamableHttp

from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.harness.sandbox.control import WorkspaceControl, WorkspaceIdentity
from koder_agent.harness.sandbox.egress import EgressDeniedError, RequestIntent
from koder_agent.mcp import oauth
from koder_agent.mcp.managed_http import managed_http_client_factory
from koder_agent.mcp.oauth_session import (
    MCPOAuthConsumer,
    MCPOAuthConsumerDeniedError,
    MCPOAuthRefreshUncertainError,
)
from koder_agent.mcp.oauth_vault import MCPOAuthVault
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from tests.auth.test_vault import FakeKeychain
from tests.mcp.test_managed_http import fixture as fixture


@pytest_asyncio.fixture
async def environment(fixture, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    base = f"https://mcp.test:{fixture.port}"
    metadata = {
        "issuer": base + "/",
        "authorization_endpoint": base + "/authorize",
        "token_endpoint": base + "/token",
        "registration_endpoint": base + "/register",
    }
    secure = FakeKeychain()
    vault = SecretStore(tmp_path / "mcp-vault.enc", secure_storage=secure)
    await vault.unlock(UnlockSource.keychain())

    async def discover(request, body):
        assert request.method == b"GET" and not body
        return 200, metadata

    async def refresh(request, body):
        assert request.method == b"POST"
        assert b"refresh_token=synthetic-refresh-old" in body
        return 200, {
            "access_token": "synthetic-access-new",
            "refresh_token": "synthetic-refresh-new",
            "token_type": "Bearer",
            "expires_in": 3600,
        }

    fixture.routes["/.well-known/oauth-protected-resource"] = discover
    fixture.routes["/token"] = refresh
    consumers = []

    async def make(*, transport=MCPServerType.HTTP, expired=False, owner=None, selected_vault=None):
        config = MCPServerConfig(
            name="selected",
            transport_type=transport,
            url=base + ("/sse" if transport == MCPServerType.SSE else "/mcp"),
            oauth={"clientId": "synthetic-client", "scopes": ["read"]},
        )
        flow = oauth.MCPOAuthFlow(
            config.name, config.url, oauth.MCPOAuthConfig.from_dict(config.oauth)
        )
        adapter = MCPOAuthVault(flow.cache_identity, selected_vault or vault)
        try:
            await adapter.load()
        except Exception:
            oauth.save_tokens(
                flow.cache_identity,
                oauth._bound_tokens(
                    {
                        "access_token": "synthetic-access-old",
                        "refresh_token": "synthetic-refresh-old",
                        "client_id": "synthetic-client",
                        "resource": config.url,
                        "scope": "read",
                        "token_type": "Bearer",
                        "obtained_at": time.time(),
                        "expires_in": 1 if expired else 3600,
                    },
                    flow._server_binding(metadata),
                ),
            )
            await adapter.migrate()
        owner = owner or fixture.sandbox.control
        consumer = await MCPOAuthConsumer.bind(
            config, adapter, owner, owner.capture(), fixture.gate
        )
        consumers.append(consumer)
        return consumer, config, adapter

    try:
        yield SimpleNamespace(
            **vars(fixture),
            make=make,
            metadata=metadata,
            vault=vault,
            secure=secure,
            consumers=consumers,
            base=base,
        )
    finally:
        for consumer in consumers:
            await consumer.aclose()
        await vault.lock()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", [MCPServerType.HTTP, MCPServerType.SSE])
@pytest.mark.parametrize("expired", [False, True])
async def test_actual_sdk_cached_and_refresh(environment, transport, expired):
    env = environment
    consumer, config, adapter = await env.make(transport=transport, expired=expired)
    server_class = MCPServerSse if transport == MCPServerType.SSE else MCPServerStreamableHttp
    server = server_class(
        params={
            "url": config.url,
            "httpx_client_factory": managed_http_client_factory(
                env.gate,
                consumer.owner,
                consumer.admission,
                oauth_consumer=consumer,
            ),
        },
        client_session_timeout_seconds=4,
    )
    try:
        async with asyncio.timeout(10):
            await server.connect()
            assert [tool.name for tool in await server.list_tools()] == ["echo"]
            assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    finally:
        await server.cleanup()
    requests = [
        (request, body)
        for request, body in env.requests
        if request.target.startswith((b"/mcp", b"/sse", b"/messages"))
    ]
    expected = b"Bearer synthetic-access-new" if expired else b"Bearer synthetic-access-old"
    assert requests and all(
        dict(request.headers)[b"authorization"] == expected for request, _ in requests
    )
    assert sum(request.target == b"/token" for request, _ in env.requests) == int(expired)
    assert not (await adapter.load()).refresh_pending
    assert sum(
        request.target == b"/.well-known/oauth-protected-resource" for request, _ in env.requests
    ) >= len(requests)
    await consumer.aclose()
    assert not consumer._connections and all(task.done() for task in consumer._owned)
    with sqlite3.connect(env.audit.path) as database:
        events = [json.loads(row[0]) for row in database.execute("SELECT payload FROM events")]
    assert any(event.get("scope") == "oauth-control" for event in events)
    assert b"synthetic-access" not in env.audit.path.read_bytes()
    assert b"synthetic-refresh" not in env.audit.path.read_bytes()


@pytest.mark.asyncio
async def test_auth_overrides_origin_and_complete_endpoint_binding(environment):
    env = environment
    consumer, config, adapter = await env.make()
    with pytest.raises(MCPOAuthConsumerDeniedError, match="overrides"):
        await consumer.prepare_request("POST", config.url, (("Authorization", "other"),), b"{}")
    with pytest.raises(MCPOAuthConsumerDeniedError, match="origin"):
        await consumer.prepare_request("POST", "https://elsewhere.invalid/mcp", (), b"{}")
    with pytest.raises(MCPOAuthConsumerDeniedError, match="resource"):
        await consumer.prepare_request("POST", env.base + "/other", (), b"{}")
    with pytest.raises(MCPOAuthConsumerDeniedError, match="helper"):
        await MCPOAuthConsumer.bind(
            config.model_copy(update={"headers_helper": "never-run"}),
            adapter,
            consumer.owner,
            consumer.admission,
            env.gate,
        )
    for endpoint in ("issuer", "authorization_endpoint", "token_endpoint", "registration_endpoint"):
        alternate = await MCPOAuthConsumer.bind(
            config, adapter, consumer.owner, consumer.admission, env.gate
        )
        env.consumers.append(alternate)
        original = env.metadata[endpoint]
        env.metadata[endpoint] = env.base + "/changed"
        with pytest.raises(MCPOAuthConsumerDeniedError, match="binding"):
            await alternate.prepare_request("POST", config.url, (), b"{}")
        env.metadata[endpoint] = original


@pytest.mark.asyncio
async def test_uncertain_refresh_is_not_replayed_after_reopening(environment):
    env = environment

    async def disconnect(_request, _body):
        return None

    env.routes["/token"] = disconnect
    with pytest.raises(MCPOAuthRefreshUncertainError):
        await env.make(expired=True)
    assert sum(request.target == b"/token" for request, _ in env.requests) == 1
    reopened = SecretStore(env.vault.path, secure_storage=env.secure)
    await reopened.unlock(UnlockSource.keychain())
    try:
        with pytest.raises(MCPOAuthRefreshUncertainError):
            await env.make(expired=True, selected_vault=reopened)
        assert sum(request.target == b"/token" for request, _ in env.requests) == 1
    finally:
        await reopened.lock()


@pytest.mark.asyncio
async def test_request_guard_freezes_trailers_before_sending(environment):
    import base64
    import hashlib

    consumer, config, _ = await environment.make()
    digest = "sha-256=:" + base64.b64encode(hashlib.sha256(b"{}").digest()).decode() + ":"
    headers, guard = await consumer.prepare_request(
        "POST", config.url, (), b"{}", trailers=(("Content-Digest", digest),)
    )
    args = dict(method="POST", url=config.url, headers=headers, body=b"{}")
    await guard.check(
        consumer.owner, consumer.admission, **args, trailers=(("content-digest", digest),)
    )
    with pytest.raises(MCPOAuthConsumerDeniedError, match="changed after authorization"):
        await guard.check(
            consumer.owner,
            consumer.admission,
            **args,
            trailers=(("content-digest", digest + "changed"),),
        )


@pytest.mark.asyncio
async def test_external_same_value_replacement_invalidates_guard(environment):
    env = environment
    consumer, config, adapter = await env.make()
    headers, guard = await consumer.prepare_request("POST", config.url, (), b"{}")
    closed = []
    guard.bind_connection(lambda: closed.append(True))
    other = SecretStore(env.vault.path, secure_storage=env.secure)
    await other.unlock(UnlockSource.keychain())
    try:
        snapshot = await adapter.load()
        await other.put_record(replace(snapshot.record), expected_revision=snapshot.record.revision)
        await asyncio.sleep(0.35)
        assert closed and not consumer._cookies
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await guard.check(
                consumer.owner,
                consumer.admission,
                method="POST",
                url=config.url,
                headers=headers,
                body=b"{}",
            )
    finally:
        await other.lock()


async def second_owner(env):
    original = env.sandbox.control

    async def persist(_):
        pass

    async def terminate():
        from koder_agent.harness.sandbox.control import StopResult

        return StopResult("confirmed-deleted", "second-fixture")

    async def done():
        pass

    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "second", "node", "second-generation"),
        original.plan,
        audit=env.audit,
        persist=persist,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    return owner


@pytest.mark.asyncio
@pytest.mark.parametrize("retirement", ["revoke", "cancel"])
async def test_shared_rotation_survives_first_owner_retirement(environment, retirement):
    env = environment
    owner_b = await second_owner(env)
    received, release, discovery_b = asyncio.Event(), asyncio.Event(), asyncio.Event()
    refresh_response = env.routes["/token"]
    discover_response = env.routes["/.well-known/oauth-protected-resource"]

    async def refresh(request, body):
        received.set()
        await release.wait()
        return await refresh_response(request, body)

    async def discover(request, body):
        if received.is_set():
            discovery_b.set()
        return await discover_response(request, body)

    env.routes["/token"] = refresh
    env.routes["/.well-known/oauth-protected-resource"] = discover
    first = asyncio.create_task(env.make(expired=True))
    second = None
    try:
        await asyncio.wait_for(received.wait(), 3)
        second = asyncio.create_task(env.make(expired=True, owner=owner_b))
        await asyncio.wait_for(discovery_b.wait(), 3)
        if retirement == "revoke":
            env.sandbox.control.revoke_access("test_owner_revoke")
        else:
            first.cancel()
        release.set()
        consumer, config, adapter = await asyncio.wait_for(second, 4)
        with pytest.raises((MCPOAuthConsumerDeniedError, asyncio.CancelledError)):
            await first
        factory = managed_http_client_factory(
            env.gate, owner_b, consumer.admission, oauth_consumer=consumer
        )
        server = MCPServerStreamableHttp(
            params={"url": config.url, "httpx_client_factory": factory}
        )
        try:
            await server.connect()
            assert [tool.name for tool in await server.list_tools()] == ["echo"]
            assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
        finally:
            await server.cleanup()
        assert (await adapter.load()).tokens["refresh_token"] == "synthetic-refresh-new"
        assert sum(request.target == b"/token" for request, _ in env.requests) == 1
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (first, second) if task is not None), return_exceptions=True
        )
        await owner_b.emergency_stop()
        if owner_b._timer is not None:
            await owner_b._timer


@pytest.mark.asyncio
async def test_external_revoke_while_real_tls_connect_waits_writes_no_business_bytes(
    environment, monkeypatch
):
    env = environment
    consumer, config, adapter = await env.make()
    headers, guard = await consumer.prepare_request("POST", config.url, (), b"{}")
    connected, release = asyncio.Event(), asyncio.Event()
    original = asyncio.open_connection

    async def wait_after_tls(*args, **kwargs):
        connection = await original(*args, **kwargs)
        assert connection[1].get_extra_info("ssl_object") is not None
        connected.set()
        await release.wait()
        return connection

    monkeypatch.setattr(asyncio, "open_connection", wait_after_tls)
    pending = asyncio.create_task(
        env.gate.send(
            consumer.owner,
            RequestIntent(
                "POST",
                config.url,
                headers,
                b"{}",
                admission=consumer.admission,
                guard=guard,
            ),
        )
    )
    other = SecretStore(env.vault.path, secure_storage=env.secure)
    await other.unlock(UnlockSource.keychain())
    try:
        await asyncio.wait_for(connected.wait(), 3)
        snapshot = await adapter.load()
        await other.remove(snapshot.record.ref, snapshot.record.revision)
        release.set()
        with pytest.raises(EgressDeniedError):
            await pending
        assert not any(request.target == b"/mcp" for request, _ in env.requests)
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
        await other.lock()


@pytest.mark.asyncio
async def test_new_discovered_issuer_is_rejected_before_dns(environment):
    env = environment
    consumer, config, _ = await env.make()

    async def changed_issuer(_request, _body):
        return 200, {"authorization_servers": ["https://unapproved.invalid/"]}

    fallback = env.routes["/.well-known/oauth-protected-resource"]
    env.routes["/.well-known/oauth-protected-resource"] = changed_issuer
    env.routes["/.well-known/oauth-authorization-server"] = fallback
    with pytest.raises(MCPOAuthConsumerDeniedError, match="binding"):
        await consumer.prepare_request("POST", config.url, (), b"{}")
    assert not any(
        request.target == b"/.well-known/oauth-authorization-server" for request, _ in env.requests
    )
    assert all(
        dict(request.headers)[b"host"].startswith(b"mcp.test:") for request, _ in env.requests
    )


@pytest.mark.asyncio
async def test_setup_admission_can_prepare_mandatory_mcp_without_model_ready(environment):
    env = environment
    original = env.sandbox.control

    async def persist(_):
        pass

    async def terminate():
        from koder_agent.harness.sandbox.control import StopResult

        return StopResult("confirmed-deleted", "setup-fixture")

    plan = replace(
        original.plan,
        config=replace(
            original.plan.config,
            network=replace(original.plan.config.network, setup=original.plan.config.network.run),
        ),
    )
    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "setup", "node", "setup-generation"),
        plan,
        audit=env.audit,
        persist=persist,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()
    try:
        _, config, adapter = await env.make()
        consumer = await MCPOAuthConsumer.bind(
            config, adapter, owner, owner.capture(setup=True), env.gate
        )
        env.consumers.append(consumer)
        server = MCPServerStreamableHttp(
            params={
                "url": config.url,
                "httpx_client_factory": managed_http_client_factory(
                    env.gate, owner, consumer.admission, oauth_consumer=consumer
                ),
            }
        )
        try:
            await server.connect()
            assert [tool.name for tool in await server.list_tools()] == ["echo"]
            assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
        finally:
            await server.cleanup()
    finally:
        await owner.emergency_stop()
        if owner._timer is not None:
            await owner._timer


@pytest.mark.asyncio
async def test_401_does_not_open_browser_or_replay_business_post(environment, monkeypatch):
    env = environment
    consumer, config, _ = await env.make()
    calls = []

    async def unauthorized(request, body):
        calls.append(body)
        return 401, {"error": "expired"}

    env.routes["/mcp"] = unauthorized
    monkeypatch.setattr(
        oauth.webbrowser, "open", lambda *_args, **_kwargs: pytest.fail("browser opened")
    )
    factory = managed_http_client_factory(
        env.gate, consumer.owner, consumer.admission, oauth_consumer=consumer
    )
    async with factory() as client:
        response = await client.post(config.url, content=b"one business effect")
        assert response.status_code == 401
    assert calls == [b"one business effect"]
    assert not any(request.target == b"/token" for request, _ in env.requests)


@pytest.mark.asyncio
async def test_cookies_stay_with_consumer_revision_and_never_enter_sdk_jar(environment):
    env = environment
    consumer, config, adapter = await env.make()

    async def cookies(_request, _body):
        return 200, {}, [(b"set-cookie", b"session=synthetic-cookie; Secure; Path=/")]

    env.routes["/mcp"] = cookies
    factory = managed_http_client_factory(
        env.gate, consumer.owner, consumer.admission, oauth_consumer=consumer
    )
    async with factory() as client:
        await client.post(config.url, content=b"one")
        await client.post(config.url, content=b"two")
        assert not client.cookies
        requests = [request for request, _ in env.requests if request.target == b"/mcp"]
        assert b"cookie" not in dict(requests[0].headers)
        assert dict(requests[1].headers)[b"cookie"] == b"session=synthetic-cookie"
        snapshot = await adapter.load()
        await env.vault.remove(snapshot.record.ref, snapshot.record.revision)
        assert not consumer._cookies
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await client.post(config.url, content=b"never")
    assert sum(request.target == b"/mcp" for request, _ in env.requests) == 2
    assert b"synthetic-cookie" not in env.audit.path.read_bytes()


@pytest.mark.asyncio
async def test_unwritten_refresh_claim_is_cancelled_after_real_tls_owner_revoke(
    environment, monkeypatch
):
    env = environment
    connected, release = asyncio.Event(), asyncio.Event()
    original = asyncio.open_connection

    async def wait_for_refresh(*args, **kwargs):
        connection = await original(*args, **kwargs)
        if asyncio.current_task().get_name() == "mcp-vault-refresh":
            assert connection[1].get_extra_info("ssl_object") is not None
            connected.set()
            await release.wait()
        return connection

    monkeypatch.setattr(asyncio, "open_connection", wait_for_refresh)
    pending = asyncio.create_task(env.make(expired=True))
    owner_b = None
    try:
        await asyncio.wait_for(connected.wait(), 3)
        env.sandbox.control.revoke_access("test_before_write_revoke")
        release.set()
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await pending
        flow = oauth.MCPOAuthFlow(
            "selected",
            env.base + "/mcp",
            oauth.MCPOAuthConfig(client_id="synthetic-client", scopes=["read"]),
        )
        adapter = MCPOAuthVault(flow.cache_identity, env.vault)
        current = await adapter.load()
        assert not current.refresh_pending
        assert current.tokens["refresh_token"] == "synthetic-refresh-old"
        assert not any(request.target == b"/token" for request, _ in env.requests)
        owner_b = await second_owner(env)
        await env.make(expired=True, owner=owner_b)
        assert sum(request.target == b"/token" for request, _ in env.requests) == 1
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
        if owner_b is not None:
            await owner_b.emergency_stop()
            if owner_b._timer is not None:
                await owner_b._timer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "restriction",
    ["peer", "body", "allowed", "same_policy", "response", "deadline", "read", "connect"],
)
async def test_final_refresh_sponsor_must_authorize_actual_tls_peer_and_body(
    environment, monkeypatch, restriction
):
    env = environment
    owner_b = await second_owner(env)
    baseline = owner_b.plan.config.network.run
    rule = baseline.rules[0]
    metadata_rule = replace(rule, id="metadata", methods=("GET",), path_prefixes=("/.well-known",))
    token_rule = replace(
        rule,
        id="token",
        methods=("POST",),
        path_prefixes=("/token",),
        allowed_networks=()
        if restriction == "peer"
        else ("127.0.0.0/8",)
        if restriction == "allowed"
        else rule.allowed_networks,
        max_request_bytes=1 if restriction == "body" else rule.max_request_bytes,
        max_response_bytes=1 if restriction == "response" else rule.max_response_bytes,
        request_timeout_seconds=0.02 if restriction == "deadline" else rule.request_timeout_seconds,
        read_timeout_seconds=0.02 if restriction == "read" else rule.read_timeout_seconds,
        connect_timeout_seconds=0.02 if restriction == "connect" else rule.connect_timeout_seconds,
    )
    owner_b.plan = replace(
        owner_b.plan,
        config=replace(
            owner_b.plan.config,
            network=replace(
                owner_b.plan.config.network,
                run=replace(baseline, rules=(metadata_rule, token_rule)),
            ),
        ),
    )
    connected, release, joined = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = asyncio.open_connection
    discover = env.routes["/.well-known/oauth-protected-resource"]

    async def discovery(request, body):
        if connected.is_set():
            joined.set()
        return await discover(request, body)

    env.routes["/.well-known/oauth-protected-resource"] = discovery
    if restriction == "read":
        refresh = env.routes["/token"]

        async def slow_response(request, body):
            await asyncio.sleep(0.06)
            return await refresh(request, body)

        env.routes["/token"] = slow_response

    async def pause_refresh_tls(*args, **kwargs):
        result = await original(*args, **kwargs)
        if asyncio.current_task().get_name() == "mcp-vault-refresh":
            assert result[1].get_extra_info("ssl_object") is not None
            connected.set()
            await release.wait()
        return result

    monkeypatch.setattr(asyncio, "open_connection", pause_refresh_tls)
    first = asyncio.create_task(env.make(expired=True))
    second = None
    try:
        await asyncio.wait_for(connected.wait(), 3)
        second = asyncio.create_task(env.make(expired=True, owner=owner_b))
        await asyncio.wait_for(joined.wait(), 3)
        if restriction in {"deadline", "connect"}:
            await asyncio.sleep(0.04)
        env.sandbox.control.revoke_access("test_final_refresh_sponsor")
        release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)
        sent = [request for request, _ in env.requests if request.target == b"/token"]
        if restriction in {"allowed", "same_policy"}:
            assert not isinstance(results[1], BaseException)
            assert len(sent) == 1
            with sqlite3.connect(env.audit.path) as database:
                events = [
                    json.loads(row[0]) for row in database.execute("SELECT payload FROM events")
                ]
            refresh_events = [
                event
                for event in events
                if event.get("scope") == "oauth-control" and event.get("method") == "POST"
            ]
            assert refresh_events and all(
                event["owner_id"] == owner_b.identity.owner_id for event in refresh_events
            )
        elif restriction in {"response", "read"}:
            assert len(sent) == 1
            assert isinstance(results[1], MCPOAuthRefreshUncertainError)
            flow = oauth.MCPOAuthFlow(
                "selected",
                env.base + "/mcp",
                oauth.MCPOAuthConfig(client_id="synthetic-client", scopes=["read"]),
            )
            assert (await MCPOAuthVault(flow.cache_identity, env.vault).load()).refresh_pending
            with pytest.raises(MCPOAuthRefreshUncertainError):
                await env.make(expired=True, owner=owner_b)
            assert sum(request.target == b"/token" for request, _ in env.requests) == 1
        else:
            assert not sent, "B must not sponsor A's disallowed peer or oversized refresh body"
            assert isinstance(results[1], MCPOAuthConsumerDeniedError)
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (first, second) if task is not None), return_exceptions=True
        )
        await owner_b.emergency_stop()
        if owner_b._timer is not None:
            await owner_b._timer
