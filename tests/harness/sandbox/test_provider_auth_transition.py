"""Provider grants cross owned content transitions, using real Vault and TLS.

Controls and OAuth I/O are real. The workspace is a metadata placeholder;
these tests do not claim compute isolation or native Agent.as_tool coverage.
"""

from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.auth import client_integration
from koder_agent.auth.oauth_session import (
    OAuthConsumerDeniedError,
    OAuthRefreshUncertainError,
    ProviderOAuthConsumer,
    oauth_client_session,
)
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.auth.vault import CredentialRecord, UnlockSource, VaultError
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.sandbox import provider_auth
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.auth_transition import AuthTransitionDeniedError
from koder_agent.harness.sandbox.authority import constrain_plan
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    Phase,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.provider_auth import ProviderWorkspaceAuth
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import tokens

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("server", [True], indirect=True)]


async def done(*args):
    pass


@pytest_asyncio.fixture
async def transition(setup, server, tmp_path, monkeypatch):
    source, vault, secure = setup
    clock = SimpleNamespace(now=time.time())
    source.save(replace(tokens("google"), expires_at=int((clock.now + 120) * 1000)))
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate("google")
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    monkeypatch.setattr("koder_agent.auth.base.time.time", lambda: clock.now)
    audit = EventLog(tmp_path / "transition-audit.sqlite")
    approvals, records, nodes = [], [], []

    async def persist(record):
        records.append(record)

    async def add_node(name, parent=None):
        plan = ExecutionPlan("test", name, SandboxConfigV1(), "HostToolsOnly")
        control = WorkspaceControl(
            WorkspaceIdentity("runtime", "session", name, name + "-generation"),
            plan,
            parent=parent.control if parent is not None else None,
            audit=audit,
            persist=persist,
            terminate=AsyncMock(return_value=StopResult("confirmed-deleted", "test-no-compute")),
        )
        await control.begin_start()
        await control.enter_setup()
        await control.seal_setup(cleanup_processes=done, apply_run_policy=done)
        sandbox = SimpleNamespace(
            policy=SandboxPolicy.from_config(
                {"enabled": True, "version": 1, "executionMode": "workspace"}
            ),
            control=control,
            workspace=object(),
            closed=False,
            control_runtime=SimpleNamespace(vault=vault),
            check_policy=AsyncMock(),
            _closing_compute=ContextVar("provider-transition-preservation", default=False),
        )
        helper = ProviderWorkspaceAuth(sandbox, source=source)
        sandbox._provider_auth = helper
        node = SimpleNamespace(control=control, sandbox=sandbox, helper=helper)
        nodes.append(node)
        return node

    async def approve(tool, details, decision):
        approvals.append((tool, deepcopy(details)))
        return True

    permissions = PermissionService.default(workspace_root=tmp_path, mode=PermissionMode.BYPASS)
    permission_token = set_tool_permission_context(permissions, approver=approve)
    root = await add_node("root")
    try:
        yield SimpleNamespace(
            root=root,
            nodes=nodes,
            add_node=add_node,
            source=source,
            vault=vault,
            secure=secure,
            adapter=adapter,
            server=server,
            clock=clock,
            approvals=approvals,
            records=records,
        )
    finally:
        server.token_release.set()
        server.stream_release.set()
        for node in reversed(nodes):
            await node.helper.aclose()
            await node.control.emergency_stop()
            await node.control.aclose()
            assert not node.control._activities
            assert node.helper._consumer is None and node.helper._remove_revoker is None
        await audit.aclose()
        reset_tool_permission_context(permission_token)


async def call(node, server):
    with node.helper.scope():
        token = await client_integration.async_get_oauth_token("google")
        async with oauth_client_session("google", token.access_token) as client:
            async with client.get(
                server.base + "/userinfo", headers={"Authorization": f"Bearer {token.access_token}"}
            ) as response:
                assert response.status == 200
                assert (await response.json())["email"] == "synthetic@example.invalid"


async def bind(nodes):
    for node in nodes:
        await node.helper.bind("google")
    return [node.helper._consumer for node in nodes]


async def refresh(env, *, prepare_delay=0, before_begin=None, after_finish=None, update=None):
    proofs = {}

    def preflight():
        for node in env.nodes:
            node.helper.require_content_continuation()

    def capture():
        if before_begin is not None:
            before_begin()
        for node in env.nodes:
            proofs[node.control] = node.helper.begin_transition(
                "content", parent_transition=proofs.get(node.control.parent)
            )
        assert all(
            node.helper._consumer is None or node.helper._consumer._revoked for node in env.nodes
        )

    async def quiesce():
        assert env.root.control.phase == Phase.SEALING
        for node in env.nodes[1:]:
            assert node.control.phase == Phase.LOCKED
            assert node.control.lock_reasons == {"ancestor_revoked"}
        if prepare_delay:
            await asyncio.sleep(prepare_delay)
        for node in env.nodes:
            await node.helper.wait_transition(proofs[node.control])

    async def start():
        await env.root.helper.finish_transition(proofs[env.root.control])
        for node in env.nodes[1:]:
            parent = node.control.parent
            admission = parent.capture()
            await node.control.rebind_authority(
                constrain_plan(node.control.plan, parent=parent),
                quiesce=done,
                apply_limits=done,
                start_consumers=lambda node=node: node.helper.finish_transition(
                    proofs[node.control]
                ),
                validate_source=lambda parent=parent, admission=admission: parent.recheck(
                    admission
                ),
            )
        if after_finish is not None:
            await after_finish(proofs)

    try:
        await env.root.control.update_content(
            preflight=preflight,
            capture_consumers=capture,
            quiesce=quiesce,
            update=update or done,
            start_consumers=start,
        )
    finally:
        for node in env.nodes:
            token = proofs.get(node.control)
            if token is not None and (
                node.helper._transition is not None or node.control.phase != Phase.RUN
            ):
                await node.helper.abort_transition(token)
    return proofs


async def test_content_continuation_keeps_watcher_but_blocks_model_until_gate_opens(transition):
    env = transition
    (old,) = await bind(env.nodes)
    before = env.root.control.capture()

    async def during(proofs):
        assert not env.root.control.model_allowed
        current = env.root.helper._consumer
        assert current is not old and current.bound_providers == {"google"}
        await asyncio.sleep(0.35)
        assert current.bound_providers == {"google"} and not current._watcher.done()
        with current.scope(), pytest.raises(OAuthConsumerDeniedError, match="ready model"):
            access = (await current.tokens("google")).access_token
            async with oauth_client_session("google", access):
                raise AssertionError("model session was admitted during content update")
        with env.root.helper.scope(), pytest.raises(OAuthVaultRequiredError):
            await client_integration.async_get_oauth_token("google")

    await refresh(env, after_finish=during)
    assert len(env.approvals) == 1 and env.approvals[0][1]["content_updates"] is True
    assert env.root.control.capture().epoch == before.epoch + 1
    assert env.root.helper.status()[0]["owner_admission"] == "current"
    with pytest.raises(OAuthConsumerDeniedError):
        await old.tokens("google")
    await call(env.root, env.server)


async def test_old_grant_without_content_consent_is_not_expanded(transition):
    env = transition
    (old,) = await bind(env.nodes)
    env.root.helper._scopes["google"].pop("content_updates")
    before = env.root.control.capture()
    touched = AsyncMock()
    with pytest.raises(OAuthConsumerDeniedError, match="Rebind provider"):
        await refresh(env, update=touched)
    touched.assert_not_awaited()
    assert env.root.control.capture() == before and env.root.control.model_allowed
    assert env.root.helper._consumer is old and old.bound_providers == {"google"}
    assert len(env.approvals) == 1
    await call(env.root, env.server)


async def test_three_level_expired_grants_are_captured_before_wait_and_refresh_together(transition):
    env = transition
    child = await env.add_node("child", env.root)
    await env.add_node("grandchild", child)
    old = await bind(env.nodes)
    admissions = [node.control.capture() for node in env.nodes]
    plans = [node.control.plan for node in env.nodes]
    env.clock.now += 121
    await refresh(env, prepare_delay=0.35)
    assert env.server.requests == []  # Exact restoration defers expiry refresh.
    assert len(env.approvals) == 3
    for index, node in enumerate(env.nodes):
        now = node.control.capture()
        assert now.identity == admissions[index].identity
        assert now.epoch == admissions[index].epoch + (1 if index == 0 else 2)
        assert node.control.plan == plans[index]
        assert node.helper._consumer.bound_providers == {"google"}
        with pytest.raises(OAuthConsumerDeniedError):
            await old[index].tokens("google")
    env.server.token_release.clear()
    work = asyncio.create_task(call(env.root, env.server))
    try:
        await asyncio.wait_for(env.server.token_started.wait(), 3)
        flights = [node.helper._consumer._refreshing["google"] for node in env.nodes]
        assert all(flight is flights[0] for flight in flights)
        env.server.token_release.set()
        await work
        await asyncio.gather(*(call(node, env.server) for node in env.nodes[1:]))
        assert len([r for r in env.server.requests if r["path"].startswith("/token/")]) == 1
    finally:
        env.server.token_release.set()
        await asyncio.gather(work, return_exceptions=True)


async def test_parent_without_provider_grant_can_prove_child_content_continuation(transition):
    env = transition
    child = await env.add_node("child", env.root)
    await child.helper.bind("google")
    old = child.helper._consumer
    proofs = await refresh(env)
    assert env.root.helper._consumer is None
    assert env.root.helper.status() == []
    assert child.helper._consumer is not old
    assert child.helper._consumer.bound_providers == {"google"}
    assert child.control.capture().ancestors == (env.root.control.capture(),)
    assert proofs[env.root.control].proof.finished_admission == env.root.control.capture()
    assert len(env.approvals) == 1
    await call(child, env.server)


@pytest.mark.parametrize(
    "change", ["replace", "delete-recreate", "lock-unlock", "manual-lock", "scope-origins"]
)
async def test_revocation_before_finish_never_reauthorizes_grants(transition, change):
    env = transition
    (old,) = await bind(env.nodes)

    async def update(recheck):
        recheck()
        if change == "manual-lock":
            await env.root.control.lock_network("operator-lock")
        elif change == "scope-origins":
            env.root.helper._scopes["google"]["origins"].append("https://unapproved.invalid")
        elif change == "lock-unlock":
            await env.vault.lock()
            await env.vault.unlock(UnlockSource.keychain())
        else:
            current = await env.adapter.load("google")
            if change == "delete-recreate":
                await env.vault.remove(current.record.ref, current.record.revision)
            await env.vault.put_record(
                CredentialRecord(
                    current.record.ref, current.record.value, metadata=current.record.metadata
                ),
                expected_revision=current.record.revision if change == "replace" else None,
            )

    with pytest.raises((PermissionError, OAuthConsumerDeniedError, VaultError)):
        await refresh(env, update=update)
    assert not env.root.control.model_allowed
    with pytest.raises(OAuthConsumerDeniedError):
        await old.tokens("google")
    with env.root.helper.scope(), pytest.raises(OAuthVaultRequiredError):
        await client_integration.async_get_oauth_token("google")
    assert env.server.requests == []


async def test_normal_close_preservation_remains_bounded_after_content(transition):
    env = transition
    await bind(env.nodes)
    await refresh(env)
    await env.root.control.begin_close()
    with env.root.helper.scope(), pytest.raises(OAuthVaultRequiredError):
        await client_integration.async_get_oauth_token("google")
    token = env.root.sandbox._closing_compute.set(True)
    try:
        assert env.root.helper.status()[0]["owner_admission"] == "preservation-only"
        await call(env.root, env.server)
    finally:
        env.root.sandbox._closing_compute.reset(token)
    with env.root.helper.scope(), pytest.raises(OAuthVaultRequiredError):
        await client_integration.async_get_oauth_token("google")


async def test_old_completed_proof_does_not_allow_credentials_in_next_preparation(transition):
    env = transition
    await bind(env.nodes)
    first = (await refresh(env))[env.root.control]
    consumer = env.root.helper._consumer

    def before_begin():
        assert not env.root.control.model_allowed
        with pytest.raises(AuthTransitionDeniedError):
            env.root.helper._transitions.validate_completed(first.proof)
        with pytest.raises(OAuthConsumerDeniedError):
            consumer._check_owner()

    await refresh(env, before_begin=before_begin)
    assert len(env.approvals) == 1 and env.root.control.model_allowed
    await call(env.root, env.server)


async def test_cancelling_preparation_joins_sent_rotation_without_regranting(transition):
    env = transition
    (old,) = await bind(env.nodes)
    previous = old._bindings["google"]
    env.clock.now += 90
    env.server.token_release.clear()
    work = asyncio.create_task(call(env.root, env.server))
    operation = None
    changed = AsyncMock()
    try:
        await asyncio.wait_for(env.server.token_started.wait(), 3)
        operation = asyncio.create_task(refresh(env, update=changed))
        async with asyncio.timeout(3):
            while env.root.helper._transition is None:
                await asyncio.sleep(0)
        assert old._revoked
        operation.cancel()
        await asyncio.sleep(0)
        assert not operation.done()
        env.server.token_release.set()
        with pytest.raises(asyncio.CancelledError):
            await operation
        with pytest.raises(OAuthConsumerDeniedError):
            await work
        current = await env.adapter.load("google")
        assert current.record.revision > previous.record.revision and not current.refresh_pending
        assert len([r for r in env.server.requests if r["path"].startswith("/token/")]) == 1
        changed.assert_not_awaited()
        assert env.root.helper._transition is None and env.root.helper._revoked
        assert old._checkpoint_task.done() and old._watcher.done()
        assert not old._sessions and not old._close_tasks
        with env.root.helper.scope(), pytest.raises(OAuthVaultRequiredError):
            await client_integration.async_get_oauth_token("google")
    finally:
        env.server.token_release.set()
        await asyncio.gather(
            work, *([operation] if operation is not None else []), return_exceptions=True
        )


@pytest.mark.parametrize("change", ["remove", "replace"])
async def test_revoked_new_consumer_cannot_publish_successful_continuation(
    transition, monkeypatch, change
):
    env = transition
    await bind(env.nodes)
    original = ProviderOAuthConsumer.bind
    observed = []

    async def bind_then_revoke(consumer, provider, **kwargs):
        await original(consumer, provider, **kwargs)
        if kwargs.get("expected_snapshot") is not None:
            current = consumer._bindings[provider]
            if change == "remove":
                await env.vault.remove(current.record.ref, current.record.revision)
            else:
                await env.vault.put_record(
                    CredentialRecord(
                        current.record.ref, current.record.value, metadata=current.record.metadata
                    ),
                    expected_revision=current.record.revision,
                )
            observed.append(consumer.bound_providers)

    monkeypatch.setattr(ProviderOAuthConsumer, "bind", bind_then_revoke)
    with pytest.raises((OAuthConsumerDeniedError, VaultError)):
        await refresh(env)
    assert observed == [frozenset()]
    assert not env.root.control.model_allowed
    assert env.root.helper.status()[0]["owner_admission"] == "revoked"
    assert env.server.requests == []


@pytest.mark.parametrize("change", ["remove", "replace"])
async def test_later_provider_bind_cannot_hide_revocation_of_an_earlier_provider(
    transition, monkeypatch, change
):
    env = transition
    env.source.save(replace(tokens("claude"), expires_at=int((env.clock.now + 120) * 1000)))
    await env.adapter.migrate("claude")
    await env.root.helper.bind("google")
    await env.root.helper.bind("claude")
    original = ProviderOAuthConsumer.bind
    restored, observed = [], []

    async def bind_then_revoke_prior(consumer, provider, **kwargs):
        await original(consumer, provider, **kwargs)
        if kwargs.get("expected_snapshot") is not None:
            restored.append(provider)
            if len(restored) == 2:
                earlier = consumer._bindings[restored[0]]
                if change == "remove":
                    await env.vault.remove(earlier.record.ref, earlier.record.revision)
                else:
                    await env.vault.put_record(
                        CredentialRecord(
                            earlier.record.ref,
                            earlier.record.value,
                            metadata=earlier.record.metadata,
                        ),
                        expected_revision=earlier.record.revision,
                    )
                observed.append(consumer.bound_providers)

    monkeypatch.setattr(ProviderOAuthConsumer, "bind", bind_then_revoke_prior)
    with pytest.raises(OAuthConsumerDeniedError, match="revoked while completing"):
        await refresh(env)
    assert set(restored) == {"google", "claude"}
    assert observed == [frozenset({restored[1]})]
    assert not env.root.control.model_allowed
    assert {scope["owner_admission"] for scope in env.root.helper.status()} == {"revoked"}


async def test_unknown_rotation_aborts_transition_and_cannot_be_replayed_by_bind(transition):
    env = transition
    await bind(env.nodes)
    env.clock.now += 90
    env.server.drop_token = True
    env.server.token_release.clear()
    work = asyncio.create_task(call(env.root, env.server))
    operation = None
    try:
        await asyncio.wait_for(env.server.token_started.wait(), 3)
        operation = asyncio.create_task(refresh(env))
        async with asyncio.timeout(3):
            while env.root.helper._transition is None:
                await asyncio.sleep(0)
        env.server.token_release.set()
        with pytest.raises(OAuthRefreshUncertainError):
            await operation
        await asyncio.gather(work, return_exceptions=True)
        assert (await env.adapter.load("google")).refresh_pending
        assert env.root.helper._transition is None and env.root.helper._revoked
        assert env.root.control.phase == Phase.LOCKED
        with pytest.raises(PermissionError):
            await env.root.helper.bind("google")
        recovered = await env.add_node("fresh-recovery")
        with pytest.raises(OAuthRefreshUncertainError):
            await recovered.helper.bind("google")
        assert len([r for r in env.server.requests if r["path"].startswith("/token/")]) == 1
    finally:
        env.server.token_release.set()
        await asyncio.gather(
            work, *([operation] if operation is not None else []), return_exceptions=True
        )
