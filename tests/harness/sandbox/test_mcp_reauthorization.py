"""Explicit migrated MCP recovery through real TLS, PKCE, callback and SDK I/O."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlencode, urlsplit

import h11
import pytest
import pytest_asyncio

from koder_agent.auth.vault import CredentialRecord
from koder_agent.harness.sandbox.control import Phase
from koder_agent.mcp import oauth
from koder_agent.mcp.oauth_vault import MCPOAuthVault
from koder_agent.mcp.server_config import MCPServerType
from koder_agent.utils.async_tasks import run_sync_owned
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.harness.sandbox.test_mcp_runtime_auth import runtime_binding as runtime_binding
from tests.mcp.test_managed_http import fixture as fixture
from tests.mcp.test_managed_http import next_event


async def browser_get(url, env):
    """Visit only this fixture's TLS issuer or the flow's loopback callback."""
    parsed = urlsplit(url)
    assert (parsed.scheme, parsed.hostname) in {
        ("https", "mcp.test"),
        ("http", "127.0.0.1"),
    }
    tls = parsed.scheme == "https"
    if tls:
        assert parsed.port == env.port
    reader, writer = await asyncio.open_connection(
        "127.0.0.1",
        parsed.port,
        ssl=env.gate.ssl_context if tls else None,
        server_hostname="mcp.test" if tls else None,
    )
    protocol = h11.Connection(h11.CLIENT)
    try:
        target = parsed.path + ("?" + parsed.query if parsed.query else "")
        writer.write(
            protocol.send(
                h11.Request(
                    method="GET",
                    target=target,
                    headers=[("Host", parsed.netloc), ("Connection", "close")],
                )
            )
            + protocol.send(h11.EndOfMessage())
        )
        await writer.drain()
        response = await next_event(reader, protocol)
        assert isinstance(response, h11.Response)
        while not isinstance(await next_event(reader, protocol), h11.EndOfMessage):
            pass
        return response
    finally:
        writer.close()
        await writer.wait_closed()


@pytest_asyncio.fixture
async def authorization_browser(runtime_binding, monkeypatch):
    env = runtime_binding
    stages, parameters, tasks = [], {}, []
    authorization_paths = {"/authorize"}
    waiting, release = asyncio.Event(), asyncio.Event()
    release.set()
    original_discovery = env.routes["/.well-known/oauth-protected-resource"]

    def record(stage, request, body):
        stages.append(
            {
                "stage": stage,
                "method": request.method.decode(),
                "target": request.target.decode(),
                "body": body.decode(),
                "phase": env.runtime.control.phase.value,
                "epoch": env.runtime.control.epoch,
            }
        )

    async def discover(request, body):
        record("discovery", request, body)
        return await original_discovery(request, body)

    async def authorize(request, body):
        record("authorize", request, body)
        assert not body
        parameters.update(parse_qs(urlsplit(request.target.decode()).query))
        assert parameters["response_type"] == ["code"]
        assert parameters["code_challenge_method"] == ["S256"]
        assert parameters["scope"] == ["read"]
        callback = (
            parameters["redirect_uri"][0]
            + "?"
            + urlencode({"code": "synthetic-new-code", "state": parameters["state"][0]})
        )
        return 302, {}, [(b"location", callback.encode())]

    async def exchange(request, body):
        record("code_exchange", request, body)
        assert dict(request.headers)[b"content-type"] == b"application/x-www-form-urlencoded"
        payload = parse_qs(body.decode(), strict_parsing=True)
        assert payload["grant_type"] == ["authorization_code"]
        assert payload["code"] == ["synthetic-new-code"]
        assert payload["redirect_uri"] == parameters["redirect_uri"]
        assert payload["client_id"] == parameters["client_id"]
        challenge = base64.urlsafe_b64encode(
            hashlib.sha256(payload["code_verifier"][0].encode()).digest()
        ).rstrip(b"=")
        assert challenge.decode() == parameters["code_challenge"][0]
        return 200, {
            "access_token": "synthetic-reauthorized-access",
            "refresh_token": "synthetic-reauthorized-refresh",
            "token_type": "Bearer",
            "expires_in": 3600,
        }

    async def visit(url):
        response = await browser_get(url, env)
        assert response.status_code == 302
        callback = dict(response.headers)[b"location"].decode()
        waiting.set()
        await release.wait()
        response = await browser_get(callback, env)
        assert response.status_code == 200

    def open_browser(url):
        parsed = urlsplit(url)
        assert parsed.path in authorization_paths
        env.routes[parsed.path + "?" + parsed.query] = authorize
        tasks.append(asyncio.create_task(visit(url)))
        return True

    env.routes["/.well-known/oauth-protected-resource"] = discover
    env.routes["/token"] = exchange
    browser = Mock(side_effect=open_browser)
    monkeypatch.setattr(oauth.webbrowser, "open", browser)
    try:
        yield SimpleNamespace(
            env=env,
            stages=stages,
            parameters=parameters,
            tasks=tasks,
            waiting=waiting,
            release=release,
            browser=browser,
            record=record,
            authorization_paths=authorization_paths,
        )
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def expire_without_refresh(env):
    previous = await env.adapter.load()
    tokens = dict(previous.tokens)
    tokens.pop("refresh_token", None)
    tokens.update(obtained_at=0, expires_in=1)
    return await env.adapter.replace(previous, tokens)


def forbid_legacy_cache(monkeypatch):
    for name in (
        "load_tokens",
        "save_tokens",
        "clear_tokens",
        "_load_bound_tokens",
        "_update_tokens",
        "_commit_refreshed_tokens",
    ):
        monkeypatch.setattr(
            oauth, name, Mock(side_effect=AssertionError("migrated login used legacy cache"))
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", [MCPServerType.HTTP, MCPServerType.SSE])
async def test_explicit_rebind_recovers_expired_migrated_record_on_same_owner(
    authorization_browser, monkeypatch, record_property, transport
):
    auth = authorization_browser
    env = auth.env
    if transport == MCPServerType.SSE:
        config = env.selected_config.model_copy(
            update={"transport_type": transport, "url": f"https://mcp.test:{env.port}/sse"}
        )
        flow = oauth.MCPOAuthFlow(
            config.name, config.url, oauth.MCPOAuthConfig.from_dict(config.oauth)
        )
        assert flow.cache_identity != env.adapter.identity
        tokens = {**(await env.adapter.load()).tokens, "resource": config.url}
        oauth.save_tokens(flow.cache_identity, tokens)
        source = oauth._token_file(flow.cache_identity)
        assert source.is_file()
        env.adapter = MCPOAuthVault(flow.cache_identity, env.vault)
        await env.adapter.migrate()
        assert (await env.adapter.load()).tokens["resource"] == config.url
        assert not source.exists()
        env.selected_config = config
        env.config_manager.list_servers.return_value = [config]
    previous = await expire_without_refresh(env)
    forbid_legacy_cache(monkeypatch)
    owner = await env.load()
    control, compute = env.runtime.control, env.runtime.workspace
    epoch = control.epoch
    result = await env.command("bind-mcp", env.selected_config.name)
    assert result.startswith("MCP OAuth binding failed:")
    auth.browser.assert_not_called()
    assert not control.model_allowed and owner.pending_servers == (env.selected_config.name,)
    assert not oauth._token_file(env.adapter.identity).exists()

    result = await asyncio.wait_for(env.command("rebind-mcp", env.selected_config.name), 15)
    await asyncio.gather(*auth.tasks)
    assert result.startswith("MCP OAuth bound:"), result
    current = await env.adapter.load()
    assert current.record.revision > previous.record.revision
    assert current.tokens["access_token"] == "synthetic-reauthorized-access"
    assert env.runtime.control is control and env.runtime.workspace is compute
    assert env.runtime._mcp_owners == [owner] and control.epoch == epoch
    assert control.model_allowed and not owner.pending_servers
    assert (await owner[0].call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    token_posts = [entry for entry in auth.stages if entry["stage"] == "code_exchange"]
    assert len(token_posts) == 1
    assert all(
        entry["phase"] == Phase.RUN.value and entry["epoch"] == epoch for entry in auth.stages
    )
    stages = [entry["stage"] for entry in auth.stages]
    assert stages.index("discovery") < stages.index("authorize") < stages.index("code_exchange")
    mcp_requests = [
        (request, body)
        for request, body in env.requests
        if request.target == b"/mcp"
        or request.target == b"/sse"
        or request.target.startswith(b"/messages?")
    ]
    mcp_posts = [
        json.loads(body)["method"] for request, body in mcp_requests if request.method == b"POST"
    ]
    assert {"initialize", "tools/list", "tools/call"} <= set(mcp_posts)
    if transport == MCPServerType.SSE:
        assert any(
            request.method == b"GET" and request.target == b"/sse" for request, _ in mcp_requests
        )
        assert all(
            request.target == b"/messages?session_id=synthetic"
            for request, _ in mcp_requests
            if request.method == b"POST"
        )
    assert all(
        dict(request.headers)[b"authorization"] == b"Bearer synthetic-reauthorized-access"
        for request, _ in mcp_requests
    )
    assert not oauth._token_file(env.adapter.identity).exists()
    with pytest.raises(OSError):
        await browser_get(auth.parameters["redirect_uri"][0], env)
    consumer = env.runtime.mcp_oauth_consumer(env.selected_config)
    server = owner[0]._koder_current_transport()
    connection = server._koder_connection
    await env.runtime.aclose()
    assert owner.is_closed and server.session is None and connection._task.done()
    assert consumer._close_task.done() and consumer._watcher.done()
    assert not consumer._connections and not consumer._owned
    assert not env.runtime._mcp_owners and not env.runtime._mcp_close_tasks
    record_property("oauth_stages", json.dumps(auth.stages))
    record_property("token_post_count", len(token_posts))
    record_property("mcp_transport", transport.value)
    record_property(
        "mcp_requests",
        json.dumps(
            [
                {"method": request.method.decode(), "target": request.target.decode()}
                for request, _ in mcp_requests
            ]
        ),
    )
    record_property("mcp_post_methods", json.dumps(mcp_posts))
    record_property("sdk_consumer_and_callback_closed", True)


@pytest.mark.asyncio
async def test_rebind_registers_json_client_before_real_pkce_exchange(
    authorization_browser, monkeypatch, record_property
):
    auth = authorization_browser
    env = auth.env
    config = env.selected_config.model_copy(update={"oauth": {"scopes": ["read"]}})
    env.selected_config = config
    env.config_manager.list_servers.return_value = [config]
    flow = oauth.MCPOAuthFlow(config.name, config.url, oauth.MCPOAuthConfig.from_dict(config.oauth))
    tokens = dict((await env.adapter.load()).tokens)
    tokens.pop("refresh_token", None)
    tokens.update(
        obtained_at=0,
        expires_in=1,
        client_id="synthetic-old-registration",
        redirect_uri="http://127.0.0.1:9/callback",
    )
    oauth.save_tokens(flow.cache_identity, tokens)
    env.adapter = MCPOAuthVault(flow.cache_identity, env.vault)
    await env.adapter.migrate()
    previous = await env.adapter.load()
    forbid_legacy_cache(monkeypatch)

    async def register(request, body):
        auth.record("registration", request, body)
        assert request.method == b"POST"
        assert dict(request.headers)[b"content-type"] == b"application/json"
        payload = json.loads(body)
        assert payload["grant_types"] == ["authorization_code", "refresh_token"]
        assert payload["response_types"] == ["code"]
        assert payload["token_endpoint_auth_method"] == "none"
        assert payload["scope"] == "read"
        assert urlsplit(payload["redirect_uris"][0]).hostname == "127.0.0.1"
        return 201, {"client_id": "synthetic-dcr-client"}

    env.routes["/register"] = register
    owner = await env.load()
    control = env.runtime.control
    result = await asyncio.wait_for(env.command("rebind-mcp", config.name), 15)
    await asyncio.gather(*auth.tasks)
    assert result.startswith("MCP OAuth bound:"), result
    current = await env.adapter.load()
    assert current.record.revision > previous.record.revision
    assert current.tokens["client_id"] == "synthetic-dcr-client"
    assert auth.parameters["client_id"] == ["synthetic-dcr-client"]
    assert env.runtime._mcp_owners == [owner] and env.runtime.control is control
    assert (await owner[0].call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    stages = [entry["stage"] for entry in auth.stages]
    assert stages.count("registration") == stages.count("code_exchange") == 1
    assert (
        stages.index("discovery")
        < stages.index("registration")
        < stages.index("authorize")
        < stages.index("code_exchange")
    )
    registration = next(entry for entry in auth.stages if entry["stage"] == "registration")
    assert json.loads(registration["body"])["redirect_uris"] == auth.parameters["redirect_uri"]
    assert not oauth._token_file(env.adapter.identity).exists()
    record_property("oauth_stages", json.dumps(auth.stages))
    record_property("registration_post_count", stages.count("registration"))
    record_property("token_post_count", stages.count("code_exchange"))


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["external_replacement", "owner_revoke"])
async def test_callback_wait_revocation_prevents_late_post_and_cas(
    authorization_browser, monkeypatch, record_property, interruption
):
    auth = authorization_browser
    env = auth.env
    previous = await expire_without_refresh(env)
    forbid_legacy_cache(monkeypatch)
    owner = await env.load()
    original_put = env.vault.put_record
    put = AsyncMock(wraps=original_put)
    monkeypatch.setattr(env.vault, "put_record", put)
    auth.release.clear()
    command = asyncio.create_task(env.command("rebind-mcp", env.selected_config.name))
    try:
        await asyncio.wait_for(auth.waiting.wait(), 10)
        assert not any(entry["stage"] == "code_exchange" for entry in auth.stages)
        expected = previous.record
        if interruption == "external_replacement":
            replacement = {**previous.tokens, "access_token": "synthetic-external-replacement"}
            expected = await original_put(
                CredentialRecord(
                    previous.record.ref,
                    json.dumps(replacement),
                    metadata=previous.record.metadata,
                ),
                expected_revision=previous.record.revision,
            )
        else:
            env.runtime.control.revoke_access("synthetic callback-wait revocation")
        result = await asyncio.wait_for(command, 10)
        assert result.startswith("MCP OAuth binding failed:"), result
        # The cancelled flow owns and closes the real callback listener. A late
        # browser response cannot re-enter the already-finished transaction.
        auth.release.set()
        browser_results = await asyncio.gather(*auth.tasks, return_exceptions=True)
        assert len(browser_results) == 1 and isinstance(browser_results[0], OSError)
        assert not any(request.target == b"/token" for request, _ in env.requests)
        put.assert_not_awaited()
        assert await env.vault.get(expected.ref) == expected
        assert env.runtime._mcp_owners == [owner] and not env.runtime.control.model_allowed
        assert env.runtime.mcp_oauth_consumer(env.selected_config) is None
        assert not oauth._token_file(env.adapter.identity).exists()
        record_property("oauth_stages", json.dumps(auth.stages))
        record_property("token_post_count", 0)
        record_property("login_cas_count", put.await_count)
    finally:
        if not command.done():
            command.cancel()
        await asyncio.gather(command, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["deleted", "unknown_refresh", "invalid_refresh_http400"])
async def test_rebind_recovers_missing_or_unsettled_vault_record(
    authorization_browser, monkeypatch, record_property, recovery
):
    auth = authorization_browser
    env = auth.env
    previous = await env.adapter.load()
    if recovery == "deleted":
        await env.vault.remove(previous.record.ref, previous.record.revision)
    elif recovery == "unknown_refresh":
        previous = await env.adapter.claim_refresh(previous)
        assert previous.refresh_pending
    else:
        previous = await env.adapter.replace(
            previous, {**previous.tokens, "obtained_at": 0, "expires_in": 1}
        )
        code_exchange = env.routes["/token"]

        async def reject_refresh(request, body):
            payload = parse_qs(body.decode(), strict_parsing=True)
            if payload.get("grant_type") == ["refresh_token"]:
                auth.record("invalid_refresh", request, body)
                assert payload["refresh_token"] == ["synthetic-refresh-old"]
                return 400, {"error": "invalid_grant"}
            return await code_exchange(request, body)

        env.routes["/token"] = reject_refresh
    forbid_legacy_cache(monkeypatch)
    owner = await env.load()
    control = env.runtime.control
    result = await env.command("bind-mcp", env.selected_config.name)
    assert result.startswith("MCP OAuth binding failed:"), result
    auth.browser.assert_not_called()
    if recovery == "invalid_refresh_http400":
        assert (await env.adapter.load()).refresh_pending
    auth.release.clear()
    command = asyncio.create_task(env.command("rebind-mcp", env.selected_config.name))
    try:
        await asyncio.wait_for(auth.waiting.wait(), 10)
        if recovery == "deleted":
            placeholder = await env.vault.get(previous.record.ref)
            assert placeholder.value == "" and placeholder.revision > previous.record.revision
            assert placeholder.metadata["oauth_login_claim"]
            record_property("placeholder_revision", placeholder.revision)
        auth.release.set()
        result = await asyncio.wait_for(command, 15)
        await asyncio.gather(*auth.tasks)
        assert result.startswith("MCP OAuth bound:"), result
        current = await env.adapter.load()
        assert current.record.revision > previous.record.revision
        assert current.tokens["access_token"] == "synthetic-reauthorized-access"
        assert not current.refresh_pending and "oauth_login_claim" not in current.record.metadata
        assert env.runtime.control is control and env.runtime._mcp_owners == [owner]
        assert control.model_allowed
        assert (await owner[0].call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
        token_grants = [
            parse_qs(body.decode())["grant_type"][0]
            for request, body in env.requests
            if request.method == b"POST" and request.target == b"/token"
        ]
        assert token_grants == (
            ["refresh_token", "authorization_code"]
            if recovery == "invalid_refresh_http400"
            else ["authorization_code"]
        )
        assert not oauth._token_file(env.adapter.identity).exists()
        record_property("oauth_stages", json.dumps(auth.stages))
        record_property("token_grants", json.dumps(token_grants))
    finally:
        if not command.done():
            command.cancel()
        await asyncio.gather(command, return_exceptions=True)


@pytest.mark.asyncio
async def test_rebind_accepts_fresh_issuer_without_forwarding_old_credentials(
    authorization_browser, monkeypatch, record_property
):
    auth = authorization_browser
    env = auth.env
    previous = await env.adapter.load()
    # The prepared config is a public client. Even an old cached registration
    # secret must not travel with it when the issuer and grant endpoints change.
    previous = await env.adapter.replace(
        previous, {**previous.tokens, "client_secret": "synthetic-old-dcr-secret"}
    )
    base = f"https://mcp.test:{env.port}"
    issuer = base + "/new-issuer/"
    metadata = {
        "issuer": issuer,
        "authorization_endpoint": issuer + "authorize",
        "token_endpoint": issuer + "token",
        "registration_endpoint": issuer + "register",
    }

    async def resource(request, body):
        auth.record("discovery", request, body)
        return 200, {"authorization_servers": [issuer]}

    async def issuer_metadata(request, body):
        auth.record("issuer_discovery", request, body)
        return 200, metadata

    env.routes["/.well-known/oauth-protected-resource"] = resource
    env.routes["/new-issuer/.well-known/oauth-authorization-server"] = issuer_metadata
    env.routes["/new-issuer/token"] = env.routes["/token"]
    auth.authorization_paths.clear()
    auth.authorization_paths.add("/new-issuer/authorize")
    forbid_legacy_cache(monkeypatch)
    owner = await env.load()
    result = await env.command("bind-mcp", env.selected_config.name)
    assert result.startswith("MCP OAuth binding failed:"), result
    auth.browser.assert_not_called()
    result = await asyncio.wait_for(env.command("rebind-mcp", env.selected_config.name), 15)
    await asyncio.gather(*auth.tasks)
    assert result.startswith("MCP OAuth bound:"), result
    current = await env.adapter.load()
    flow = oauth.MCPOAuthFlow(
        env.selected_config.name,
        env.selected_config.url,
        oauth.MCPOAuthConfig.from_dict(env.selected_config.oauth),
    )
    assert current.tokens[oauth._SERVER_BINDING_KEY] == flow._server_binding(metadata).as_dict()
    assert current.tokens[oauth._SERVER_BINDING_KEY] != previous.tokens[oauth._SERVER_BINDING_KEY]
    assert current.record.revision > previous.record.revision
    assert "client_secret" not in current.tokens
    assert env.runtime._mcp_owners == [owner] and env.runtime.control.model_allowed
    assert (await owner[0].call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    for request, body in env.requests:
        wire = request.target + body + b"".join(name + value for name, value in request.headers)
        assert all(
            value.encode() not in wire
            for value in (
                "synthetic-access-old",
                "synthetic-refresh-old",
                "synthetic-old-dcr-secret",
            )
        )
    token_posts = [
        (request, body)
        for request, body in env.requests
        if request.method == b"POST" and request.target.endswith(b"/token")
    ]
    assert len(token_posts) == 1 and token_posts[0][0].target == b"/new-issuer/token"
    assert parse_qs(token_posts[0][1].decode())["grant_type"] == ["authorization_code"]
    assert not oauth._token_file(env.adapter.identity).exists()
    record_property("oauth_stages", json.dumps(auth.stages))
    record_property("new_issuer_token_post_count", len(token_posts))


@pytest.mark.asyncio
async def test_owner_revoke_while_publication_waits_for_refresh_lock(
    authorization_browser, monkeypatch, record_property
):
    auth = authorization_browser
    env = auth.env
    previous = await expire_without_refresh(env)
    forbid_legacy_cache(monkeypatch)
    owner = await env.load()
    token_received, release_response = asyncio.Event(), asyncio.Event()
    publication_entered, publication_cancelled = asyncio.Event(), asyncio.Event()
    exchange = env.routes["/token"]
    complete_login = MCPOAuthVault.complete_login
    put = AsyncMock(wraps=env.vault.put_record)
    monkeypatch.setattr(env.vault, "put_record", put)

    async def delayed_token_response(request, body):
        response = await exchange(request, body)
        token_received.set()
        await release_response.wait()
        return response

    async def observed_publication(adapter, attempt, tokens):
        publication_entered.set()
        try:
            return await complete_login(adapter, attempt, tokens)
        except asyncio.CancelledError:
            publication_cancelled.set()
            raise

    env.routes["/token"] = delayed_token_response
    monkeypatch.setattr(MCPOAuthVault, "complete_login", observed_publication)
    command = asyncio.create_task(env.command("rebind-mcp", env.selected_config.name))
    try:
        await asyncio.wait_for(token_received.wait(), 10)
        # Acquire the production file lock after begin_login and before the
        # successful token response, so complete_login must wait for this lock.
        async with oauth._locked_refresh_grant(env.adapter.identity):
            release_response.set()
            await asyncio.wait_for(publication_entered.wait(), 10)
            assert (await run_sync_owned(env.adapter._route)).login_nonce is not None
            assert not command.done()
            env.runtime.control.revoke_access("synthetic publication-wait revocation")
            await asyncio.wait_for(publication_cancelled.wait(), 5)
            # Cancellation has joined the actual blocked publication before
            # the lock is released for cancel_login's nonce cleanup.
            assert await env.vault.get(previous.record.ref) == previous.record
            put.assert_not_awaited()
        result = await asyncio.wait_for(command, 10)
        await asyncio.gather(*auth.tasks)
        assert result.startswith("MCP OAuth binding failed:"), result
        assert await env.vault.get(previous.record.ref) == previous.record
        assert (await run_sync_owned(env.adapter._route)).login_nonce is None
        put.assert_not_awaited()
        assert env.runtime._mcp_owners == [owner] and not env.runtime.control.model_allowed
        assert owner.pending_servers == (env.selected_config.name,)
        assert env.runtime.mcp_oauth_consumer(env.selected_config) is None
        assert env.runtime._mcp_auth.status() == []
        token_posts = [
            (request, body)
            for request, body in env.requests
            if request.method == b"POST" and request.target == b"/token"
        ]
        assert len(token_posts) == 1
        assert parse_qs(token_posts[0][1].decode())["grant_type"] == ["authorization_code"]
        assert not oauth._token_file(env.adapter.identity).exists()
        record_property("oauth_stages", json.dumps(auth.stages))
        record_property("token_post_count", len(token_posts))
        record_property("login_cas_count", put.await_count)
        record_property("publication_cancelled_under_refresh_lock", True)
    finally:
        release_response.set()
        if not command.done():
            command.cancel()
        await asyncio.gather(command, return_exceptions=True)
