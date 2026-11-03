"""Explicit MCP grants and controlled continuation with encrypted Vault and TLS."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from koder_agent.auth.vault import SecretStore, UnlockSource, VaultRevisionError
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.sandbox.control import StopResult, WorkspaceControl, WorkspaceIdentity
from koder_agent.harness.sandbox.mcp_auth import MCPWorkspaceAuth
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.mcp import oauth, oauth_session
from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError
from koder_agent.mcp.oauth_vault import MCPOAuthVault, _write_route
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.auth.test_vault import FakeKeychain
from tests.mcp.test_managed_http import fixture as fixture


async def done(*args):
    pass


@pytest_asyncio.fixture
async def binding(fixture, tmp_path, monkeypatch, request):
    monkeypatch.setenv("HOME", str(tmp_path))
    vault = SecretStore(tmp_path / "mcp-vault.enc", secure_storage=FakeKeychain())
    await vault.unlock(UnlockSource.keychain())
    base = f"https://mcp.test:{fixture.port}"
    metadata = {
        "issuer": base + "/",
        "authorization_endpoint": base + "/authorize",
        "token_endpoint": base + "/token",
        "registration_endpoint": base + "/register",
    }
    config = MCPServerConfig(
        name="selected",
        transport_type=MCPServerType.HTTP,
        url=base + "/mcp",
        oauth={"clientId": "synthetic-client", "scopes": ["read"]},
    )
    flow = oauth.MCPOAuthFlow(config.name, config.url, oauth.MCPOAuthConfig.from_dict(config.oauth))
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
                "expires_in": 3600,
            },
            flow._server_binding(metadata),
        ),
    )
    adapter = MCPOAuthVault(flow.cache_identity, vault)
    if getattr(request, "param", None) != "legacy":
        await adapter.migrate()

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
    sandbox = fixture.sandbox
    sandbox.policy = SandboxPolicy.from_config(
        {"enabled": True, "version": 1, "executionMode": "workspace"}
    )
    sandbox.control_runtime.vault = vault
    sandbox.workspace = object()
    sandbox.closed = False
    sandbox.check_policy = AsyncMock()
    sandbox.mcp_unready = lambda name: sandbox.control.ready_mcp.discard(name)
    sandbox._mcp_configs = (hashlib.sha256(config.model_dump_json().encode()).hexdigest(),)
    helper = MCPWorkspaceAuth(sandbox)
    approvals = []

    async def approve(tool, details, decision):
        approvals.append((tool, deepcopy(details)))
        return True

    permissions = PermissionService.default(workspace_root=tmp_path, mode=PermissionMode.BYPASS)
    scope = set_tool_permission_context(permissions, approver=approve)
    try:
        yield SimpleNamespace(
            **vars(fixture),
            helper=helper,
            config=config,
            adapter=adapter,
            vault=vault,
            approvals=approvals,
            permissions=permissions,
            refresh=refresh,
        )
    finally:
        reset_tool_permission_context(scope)
        await helper.aclose()
        await vault.lock()


async def content_update(env, token):
    await env.sandbox.control.update_content(
        preflight=lambda: None,
        quiesce=done,
        update=done,
        start_consumers=lambda: env.helper.finish_transition(token),
    )


@pytest.mark.asyncio
async def test_sync_capture_does_no_secret_or_http_work_and_waits_after_sealing(
    binding, monkeypatch
):
    from koder_agent.harness.sandbox.control import Phase

    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    checkpoint = AsyncMock(wraps=old.checkpoint_after_close)
    monkeypatch.setattr(old, "checkpoint_after_close", checkpoint)
    original_get = env.vault.get
    blocked_get = AsyncMock(side_effect=AssertionError("sync capture read secret"))
    token = None
    before = len(env.requests)

    def capture():
        nonlocal token
        monkeypatch.setattr(env.vault, "get", blocked_get)
        try:
            token = env.helper.begin_transition("content")
            assert old._revoked and old._close_task is None
            checkpoint.assert_not_awaited()
            blocked_get.assert_not_awaited()
            assert len(env.requests) == before
        finally:
            monkeypatch.setattr(env.vault, "get", original_get)

    async def settle():
        assert env.sandbox.control.phase == Phase.SEALING
        await env.helper.wait_transition(token)
        assert checkpoint.await_count == 1
        assert old._close_task.done() and old._watcher.done()
        await env.helper.wait_transition(token)
        assert checkpoint.await_count == 1

    await env.sandbox.control.update_content(
        preflight=lambda: None,
        capture_consumers=capture,
        quiesce=settle,
        update=done,
        start_consumers=lambda: env.helper.finish_transition(token),
    )
    assert env.helper.consumer(env.config) is not old


@pytest.mark.asyncio
async def test_busy_capture_does_not_revoke_current_grant(binding):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    async with env.helper._lock:
        with pytest.raises(MCPOAuthConsumerDeniedError, match="operation is in progress"):
            env.helper.begin_transition("content")
    assert env.helper.consumer(env.config) is old and not old._revoked


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", [False, True])
async def test_captured_consumers_remain_owned_after_grant_registry_changes(binding, abort):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    token = env.helper.begin_transition("content")
    env.helper._grants.clear()
    if abort:
        env.helper.revoke()
        await env.helper.abort_transition(token)
    else:
        await env.helper.wait_transition(token)
    assert old._revoked and old._close_task.done() and old._watcher.done()
    assert not old._connections and not old._owned


@pytest.mark.asyncio
async def test_sync_capture_cannot_finish_without_settling_consumers(binding, monkeypatch):
    env = binding
    await env.helper.bind(env.config)
    token = env.helper.begin_transition("content")
    blocked_get = AsyncMock(side_effect=AssertionError("unsettled transition read secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)
    with pytest.raises(MCPOAuthConsumerDeniedError, match="not settled"):
        await content_update(env, token)
    blocked_get.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_consent_precedes_secret_and_http(binding, monkeypatch):
    env = binding
    original = env.vault.get

    async def guarded_get(*args, **kwargs):
        assert env.approvals and not env.requests
        monkeypatch.setattr(env.vault, "get", original)
        return await original(*args, **kwargs)

    monkeypatch.setattr(env.vault, "get", guarded_get)
    scope = await env.helper.bind(env.config)
    assert env.approvals == [("sandbox_mcp_oauth", scope)]
    assert scope["server"] == "selected" and scope["source_url"] == env.config.url
    assert scope["credential_ref"].startswith("vault://")
    assert scope["identity"]["generation"] == env.sandbox.control.identity.generation
    assert "synthetic" not in json.dumps(scope)
    assert env.helper.consumer(env.config) is not None
    monkeypatch.setattr(env.vault, "get", AsyncMock(side_effect=AssertionError("status read")))
    assert env.helper.status()[0]["owner_admission"] == "current"


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["operator", "tool", "unprepared"])
async def test_denial_never_reads_secret_or_uses_network(binding, monkeypatch, denial):
    env = binding
    get = AsyncMock(side_effect=AssertionError("secret access before consent"))
    monkeypatch.setattr(env.vault, "get", get)

    async def refuse(*args):
        raise AssertionError("denied tool reached approval")

    async def decline(*args):
        return False

    if denial == "unprepared":
        env.sandbox._mcp_configs = ()
    scope = set_tool_permission_context(
        env.permissions,
        approver=refuse if denial == "tool" else decline,
        denied_tools={"sandbox_mcp_oauth": "blocked"} if denial == "tool" else {},
    )
    try:
        with pytest.raises((PermissionError, MCPOAuthConsumerDeniedError)):
            await env.helper.bind(env.config)
    finally:
        reset_tool_permission_context(scope)
    get.assert_not_awaited()
    assert env.requests == [] and env.helper.status() == []


@pytest.mark.asyncio
async def test_epoch_change_during_approval_never_reads_secret(binding, monkeypatch):
    env = binding
    get = AsyncMock(side_effect=AssertionError("stale consent read"))
    monkeypatch.setattr(env.vault, "get", get)

    async def lock(*args):
        await env.sandbox.control.lock_network("manual")
        return True

    scope = set_tool_permission_context(env.permissions, approver=lock)
    try:
        with pytest.raises(PermissionError):
            await env.helper.bind(env.config)
    finally:
        reset_tool_permission_context(scope)
    get.assert_not_awaited()
    assert env.requests == []


@pytest.mark.asyncio
async def test_route_changed_during_consent_never_reads_secret(binding, monkeypatch):
    env = binding
    get = AsyncMock(side_effect=AssertionError("changed route read a secret"))
    monkeypatch.setattr(env.vault, "get", get)

    async def change_route(*args):
        route = env.adapter._route()
        with oauth._locked_token_store(env.adapter.identity, create=False) as store:
            _write_route(store, replace(route, source_digest="f" * 64))
        return True

    scope = set_tool_permission_context(env.permissions, approver=change_route)
    try:
        with pytest.raises(MCPOAuthConsumerDeniedError, match="route changed"):
            await env.helper.bind(env.config)
    finally:
        reset_tool_permission_context(scope)
    get.assert_not_awaited()
    assert env.requests == []


@pytest.mark.asyncio
async def test_setup_can_bind_then_controlled_seal_continues(binding):
    env = binding
    original = env.sandbox.control

    async def terminate():
        return StopResult("confirmed-deleted", "setup-fixture")

    plan = replace(
        original.plan,
        required_mcp=(env.config.name,),
        config=replace(
            original.plan.config,
            network=replace(original.plan.config.network, setup=original.plan.config.network.run),
        ),
    )
    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "setup", "node", "setup-generation"),
        plan,
        audit=env.audit,
        persist=done,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()
    env.sandbox.control = owner
    try:
        await env.helper.bind(env.config)
        assert not owner.model_allowed
        old = env.helper.consumer(env.config)
        token = await env.helper.prepare_transition("seal")
        assert env.helper.consumer(env.config) is None
        await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
        await env.helper.finish_transition(token)
        assert env.helper.consumer(env.config) is not old
        assert len(env.approvals) == 1
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await old.prepare_request("POST", env.config.url, (), b"{}")
    finally:
        await env.helper.aclose()
        await owner.emergency_stop()
        await owner.aclose()
        env.sandbox.control = original


@pytest.mark.asyncio
async def test_controlled_content_preserves_verified_refresh_successor(binding, monkeypatch):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    monkeypatch.setattr(
        oauth_session,
        "_remaining_seconds",
        lambda tokens: 0 if tokens["access_token"].endswith("old") else 3600,
    )
    headers, _guard = await old.prepare_request("POST", env.config.url, (), b"{}")
    assert headers[-1] == ("Authorization", "Bearer synthetic-access-new")
    revision = (await env.adapter.load()).record.revision
    token = await env.helper.prepare_transition("content")
    await content_update(env, token)
    new = env.helper.consumer(env.config)
    assert new is not None and new is not old
    assert new._snapshot.record.revision == revision
    assert len(env.approvals) == 1
    assert sum(request.target == b"/token" for request, _ in env.requests) == 1
    with pytest.raises(MCPOAuthConsumerDeniedError):
        await old.prepare_request("POST", env.config.url, (), b"{}")


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replace", "delete-recreate", "unknown-pending"])
async def test_external_changes_cannot_be_inherited(binding, change):
    env = binding
    await env.helper.bind(env.config)
    token = await env.helper.prepare_transition("content")
    snapshot = await env.adapter.load()
    if change == "replace":
        await env.adapter.replace(snapshot, snapshot.tokens)
    elif change == "delete-recreate":
        await env.adapter.remove(snapshot)
        await env.vault.put_record(snapshot.record)
    else:
        await env.adapter.claim_refresh(snapshot)
    before = len(env.requests)
    with pytest.raises(VaultRevisionError):
        await content_update(env, token)
    assert len(env.requests) == before
    assert env.helper.consumer(env.config) is None


@pytest.mark.asyncio
async def test_vault_lock_unlock_during_transition_requires_new_bind(binding):
    env = binding
    await env.helper.bind(env.config)
    token = await env.helper.prepare_transition("content")
    before = await env.adapter.load()
    await env.vault.lock()
    await env.vault.unlock(UnlockSource.keychain())
    assert (await env.adapter.load()).record == before.record
    request_count = len(env.requests)
    with pytest.raises(MCPOAuthConsumerDeniedError):
        await content_update(env, token)
    assert len(env.requests) == request_count
    assert env.helper.consumer(env.config) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["wrong-token", "manual-lock", "config", "no-transition"])
async def test_uncontrolled_transition_does_not_continue(binding, change):
    env = binding
    await env.helper.bind(env.config)
    token = await env.helper.prepare_transition("content")
    if change == "manual-lock":
        await env.sandbox.control.lock_network("manual")
        await env.sandbox.control.clear_lock("manual")
    elif change == "config":
        env.sandbox._mcp_configs = ("different",)
    elif change == "wrong-token":
        token = object()
    with pytest.raises(MCPOAuthConsumerDeniedError):
        if change in {"wrong-token", "config"}:
            await content_update(env, token)
        else:
            await env.helper.finish_transition(token)
    assert env.helper.consumer(env.config) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("retire_writer", [True, False])
async def test_transition_waits_for_shared_sent_refresh_and_close_is_owned(
    binding, monkeypatch, retire_writer
):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    peer_sandbox = SimpleNamespace(**vars(env.sandbox))
    peer = MCPWorkspaceAuth(peer_sandbox)
    await peer.bind(env.config)
    retiring = env.helper if retire_writer else peer
    retired = retiring.consumer(env.config)
    received, release = asyncio.Event(), asyncio.Event()

    async def refresh(request, body):
        received.set()
        await release.wait()
        return await env.refresh(request, body)

    env.routes["/token"] = refresh
    monkeypatch.setattr(
        oauth_session,
        "_remaining_seconds",
        lambda tokens: 0 if tokens["access_token"].endswith("old") else 3600,
    )
    request = asyncio.create_task(old.prepare_request("POST", env.config.url, (), b"{}"))
    await asyncio.wait_for(received.wait(), 5)
    transition = asyncio.create_task(retiring.prepare_transition("content"))
    await asyncio.sleep(0)
    assert not transition.done()
    release.set()
    try:
        token = await transition
        await asyncio.gather(request, return_exceptions=True)
        await env.sandbox.control.update_content(
            preflight=lambda: None,
            quiesce=done,
            update=done,
            start_consumers=lambda: retiring.finish_transition(token),
        )
        current = retiring.consumer(env.config)
        assert current is not None
        assert current._snapshot.tokens["access_token"] == "synthetic-access-new"
        assert sum(request.target == b"/token" for request, _ in env.requests) == 1
        assert retired._close_task.done() and not retired._connections and not retired._owned
        assert retired._watcher.done()
    finally:
        release.set()
        await asyncio.gather(request, transition, return_exceptions=True)
        await peer.aclose()


@pytest.mark.asyncio
async def test_unwritten_refresh_cancel_receipt_can_continue(binding, monkeypatch):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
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
    monkeypatch.setattr(
        oauth_session,
        "_remaining_seconds",
        lambda tokens: 0 if tokens["access_token"].endswith("old") else 3600,
    )
    request = asyncio.create_task(old.prepare_request("POST", env.config.url, (), b"{}"))
    await asyncio.wait_for(connected.wait(), 5)
    transition = asyncio.create_task(env.helper.prepare_transition("content"))
    await asyncio.sleep(0)
    release.set()
    try:
        token = await transition
        await asyncio.gather(request, return_exceptions=True)
        assert not any(item.target == b"/token" for item, _ in env.requests)
        cancelled = await env.adapter.load()
        assert not cancelled.refresh_pending
        assert cancelled.record.revision == old._refresh.settled.record.revision
        await content_update(env, token)
        assert env.helper.consumer(env.config) is not None
        assert sum(item.target == b"/token" for item, _ in env.requests) == 1
        assert len(env.approvals) == 1
    finally:
        release.set()
        await asyncio.gather(request, transition, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelling_prepare_joins_sent_refresh_and_retires_all(binding, monkeypatch):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    received, release = asyncio.Event(), asyncio.Event()

    async def refresh(request, body):
        received.set()
        await release.wait()
        return await env.refresh(request, body)

    env.routes["/token"] = refresh
    monkeypatch.setattr(
        oauth_session,
        "_remaining_seconds",
        lambda tokens: 0 if tokens["access_token"].endswith("old") else 3600,
    )
    request = asyncio.create_task(old.prepare_request("POST", env.config.url, (), b"{}"))
    await asyncio.wait_for(received.wait(), 5)
    transition = asyncio.create_task(env.helper.prepare_transition("content"))
    await asyncio.sleep(0)
    transition.cancel()
    await asyncio.sleep(0)
    assert not transition.done()
    release.set()
    try:
        with pytest.raises(asyncio.CancelledError):
            await transition
        await asyncio.gather(request, return_exceptions=True)
        await env.helper.aclose()
        assert old._close_task.done() and old._watcher.done()
        assert not old._owned and not old._connections
        assert env.helper._transition is None and env.helper._remove_revoker is None
        assert not (await env.adapter.load()).refresh_pending
    finally:
        release.set()
        await asyncio.gather(request, transition, return_exceptions=True)


@pytest.mark.asyncio
async def test_before_replace_runs_after_approval_before_secret_or_old_consumer_close(
    binding, monkeypatch
):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    request_count = len(env.requests)
    get = env.vault.get
    before_replace = Mock()

    def before():
        assert len(env.approvals) == 2
        assert env.helper.consumer(env.config) is old
        assert not old._revoked and len(env.requests) == request_count

    before_replace.side_effect = before

    async def read(*args, **kwargs):
        before_replace.assert_called_once()
        assert old._revoked
        return await get(*args, **kwargs)

    monkeypatch.setattr(env.vault, "get", read)
    await env.helper.bind(env.config, before_replace=before_replace)
    before_replace.assert_called_once_with()
    assert env.helper.consumer(env.config) is not old


@pytest.mark.asyncio
async def test_before_replace_refusal_leaves_grant_and_readiness_untouched(binding, monkeypatch):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    env.sandbox.control.ready_mcp.add(env.config.name)
    before_replace = Mock(side_effect=PermissionError("new active operation"))
    get = AsyncMock(side_effect=AssertionError("secret read despite callback refusal"))
    monkeypatch.setattr(env.vault, "get", get)
    count = len(env.requests)
    with pytest.raises(PermissionError, match="active operation"):
        await env.helper.bind(env.config, before_replace=before_replace)
    before_replace.assert_called_once_with()
    get.assert_not_called()
    assert env.helper.consumer(env.config) is old and not old._revoked
    assert env.config.name in env.sandbox.control.ready_mcp
    assert len(env.requests) == count


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [False, asyncio.CancelledError()])
async def test_denied_or_cancelled_approval_never_runs_before_replace(binding, decision):
    env = binding
    callback = Mock(side_effect=AssertionError("callback before approval"))

    async def approve(*args):
        if isinstance(decision, BaseException):
            raise decision
        return decision

    scope = set_tool_permission_context(env.permissions, approver=approve)
    try:
        with pytest.raises((PermissionError, asyncio.CancelledError)):
            await env.helper.bind(env.config, before_replace=callback)
    finally:
        reset_tool_permission_context(scope)
    callback.assert_not_called()
    assert not env.requests


@pytest.mark.asyncio
async def test_external_vault_writer_revoke_clears_required_readiness(binding):
    env = binding
    owner = env.sandbox.control
    owner.plan = replace(owner.plan, required_mcp=(env.config.name,))
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    await owner.mark_mcp_ready(env.config.name)
    assert owner.model_allowed
    writer = SecretStore(env.vault.path, secure_storage=env.vault._storage)
    await writer.unlock(UnlockSource.keychain())
    adapter = MCPOAuthVault(env.adapter.identity, writer)
    try:
        snapshot = await adapter.load()
        await adapter.replace(snapshot, snapshot.tokens)
        async with asyncio.timeout(3):
            while not old._revoked:
                await asyncio.sleep(0.01)
        assert env.config.name not in owner.ready_mcp
        assert not owner.model_allowed
        assert not owner.lock_reasons
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await old.prepare_request("POST", env.config.url, (), b"{}")
    finally:
        await writer.lock()


@pytest.mark.asyncio
async def test_late_old_consumer_revoke_does_not_clear_new_generation_readiness(binding):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    previous = env.sandbox.control
    replacement = SimpleNamespace(ready_mcp={env.config.name})
    env.sandbox.control = replacement
    try:
        old.revoke()
        await old.aclose()
        assert replacement.ready_mcp == {env.config.name}
    finally:
        env.sandbox.control = previous


@pytest.mark.asyncio
async def test_retired_consumer_second_close_does_not_clear_new_same_generation_readiness(binding):
    env = binding
    await env.helper.bind(env.config)
    old = env.helper.consumer(env.config)
    token = await env.helper.prepare_transition("content")
    await content_update(env, token)
    current = env.helper.consumer(env.config)
    env.sandbox.control.ready_mcp.add(env.config.name)
    await old.aclose()
    old.revoke()
    assert env.config.name in env.sandbox.control.ready_mcp
    current.revoke()
    assert env.config.name not in env.sandbox.control.ready_mcp
