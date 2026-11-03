"""Maintenance grants use real controls, Vault and TLS; compute is not exercised."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
from koder_agent.auth.vault import CredentialRecord, VaultError
from koder_agent.harness.sandbox.authority import constrain_plan
from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError
from koder_agent.mcp.server_factory import MCPServerFactory
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import server as server
from tests.harness.sandbox.test_mcp_auth import binding
from tests.harness.sandbox.test_mcp_auth_tree import grants, rebind
from tests.harness.sandbox.test_mcp_auth_tree import tree as tree
from tests.harness.sandbox.test_provider_auth_transition import (
    bind,
    call,
    done,
    transition,
)
from tests.mcp.test_managed_http import fixture as fixture

mcp_env = binding
provider_env = transition


async def maintain_provider(
    env, *, operation_id="approved-maintenance", setup=None, after_finish=None
):
    tokens = {}

    def preflight():
        for node in env.nodes:
            node.helper.require_continuation("maintenance")

    def capture():
        for node in env.nodes:
            tokens[node.control] = node.helper.begin_transition(
                "maintenance", parent_transition=tokens.get(node.control.parent)
            )

    async def quiesce():
        if env.root.control.phase == Phase.SEALING:
            for node in env.nodes:
                await node.helper.wait_transition(tokens[node.control])

    async def install(recheck):
        recheck()
        assert env.root.control.phase == Phase.SETUP
        assert not env.root.control.model_allowed
        return await setup(recheck) if setup is not None else 0

    async def start():
        await env.root.helper.finish_transition(tokens[env.root.control])
        for node in env.nodes[1:]:
            parent = node.control.parent
            admission = parent.capture()
            await node.control.rebind_authority(
                constrain_plan(node.control.plan, parent=parent),
                quiesce=done,
                apply_limits=done,
                start_consumers=lambda node=node: node.helper.finish_transition(
                    tokens[node.control]
                ),
                validate_source=lambda parent=parent, admission=admission: parent.recheck(
                    admission
                ),
            )
        if after_finish is not None:
            await after_finish()

    try:
        return await env.root.control.maintain(
            operation_id=operation_id,
            preflight=preflight,
            capture_consumers=capture,
            quiesce=quiesce,
            setup=install,
            cleanup_processes=done,
            apply_run_policy=done,
            start_consumers=start,
        )
    finally:
        for node in env.nodes:
            if node.helper._transition is not None or node.control.phase != Phase.RUN:
                await node.helper.abort_transition(tokens.get(node.control))


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
class TestProviderMaintenance:
    async def test_scope_requires_new_consent_but_keeps_old_content_grant(self, provider_env):
        env = provider_env
        (old,) = await bind(env.nodes)
        assert env.approvals[-1][1]["maintenance"] is True
        env.root.helper._scopes["google"].pop("maintenance")
        with pytest.raises(OAuthConsumerDeniedError, match="Rebind provider"):
            env.root.helper.require_continuation("maintenance")
        env.root.helper.require_content_continuation()
        assert env.root.helper._consumer is old and not old._revoked
        await call(env.root, env.server)
        await env.root.helper.bind("google")
        env.root.helper.require_continuation("maintenance")
        assert len(env.approvals) == 2

    @pytest.mark.parametrize("child", [False, True])
    async def test_maintenance_restores_independent_grants_and_normal_close(
        self, provider_env, child
    ):
        env = provider_env
        if child:
            await env.add_node("child", env.root)
        old = await bind(env.nodes)
        before = [node.control.capture() for node in env.nodes]

        async def during_completion():
            await asyncio.sleep(0.3)
            for node in env.nodes:
                assert not node.control.model_allowed
                assert node.helper._consumer.bound_providers == {"google"}
                with pytest.raises(OAuthConsumerDeniedError):
                    await node.helper._consumer.tokens("google")

        record = await maintain_provider(env, after_finish=during_completion)
        assert record.stage == "complete" and record.exit_code == 0
        assert len(env.approvals) == len(env.nodes)
        for node, previous, retired in zip(env.nodes, before, old):
            assert node.control.identity == previous.identity
            assert node.control.epoch == previous.epoch + 2
            assert node.control.model_allowed
            assert node.helper._consumer is not retired
            with pytest.raises(OAuthConsumerDeniedError):
                await retired.tokens("google")
            await call(node, env.server)
        if not child:
            await env.root.control.begin_close()
            scope = env.root.sandbox._closing_compute.set(True)
            try:
                await call(env.root, env.server)
            finally:
                env.root.sandbox._closing_compute.reset(scope)

    @pytest.mark.parametrize("failure", ["replace", "cancel"])
    async def test_failed_maintenance_never_restores_grants(self, provider_env, failure):
        env = provider_env
        (old,) = await bind(env.nodes)
        calls = 0

        async def install(recheck):
            nonlocal calls
            calls += 1
            if failure == "cancel":
                raise asyncio.CancelledError
            snapshot = await env.adapter.load("google")
            await env.vault.put_record(
                CredentialRecord(
                    snapshot.record.ref, snapshot.record.value, metadata=snapshot.record.metadata
                ),
                expected_revision=snapshot.record.revision,
            )
            return 0

        with pytest.raises(asyncio.CancelledError if failure == "cancel" else VaultError):
            await maintain_provider(env, setup=install)
        assert calls == 1
        assert env.root.control.phase == Phase.LOCKED and not env.root.control.model_allowed
        with pytest.raises(OAuthConsumerDeniedError):
            await old.tokens("google")
        with pytest.raises(ControlDeniedError):
            await maintain_provider(env, setup=install)
        assert calls == 1


@pytest.mark.asyncio
class TestMCPMaintenance:
    async def test_maintenance_continues_each_existing_tree_grant(self, tree):
        old = await grants(tree)
        owners = [node.sandbox.control for node in tree.nodes]
        before = [owner.capture() for owner in owners]
        tokens = {}

        def preflight():
            for node in tree.nodes:
                node.helper.require_continuation("maintenance")

        def capture():
            for node in tree.nodes:
                owner = node.sandbox.control
                tokens[owner] = node.helper.begin_transition(
                    "maintenance", parent_transition=tokens.get(owner.parent)
                )

        async def quiesce():
            if owners[0].phase == Phase.SEALING:
                for node in tree.nodes:
                    await node.helper.wait_transition(tokens[node.sandbox.control])

        async def install(recheck):
            recheck()
            return 0

        async def start():
            await tree.nodes[0].helper.finish_transition(tokens[owners[0]])
            for node in tree.nodes[1:]:
                await rebind(node, tokens[node.sandbox.control])

        try:
            await owners[0].maintain(
                operation_id="tree-maintenance",
                preflight=preflight,
                capture_consumers=capture,
                quiesce=quiesce,
                setup=install,
                cleanup_processes=done,
                apply_run_policy=done,
                start_consumers=start,
            )
            assert len(tree.env.approvals) == 3
            for node, previous, retired in zip(tree.nodes, before, old):
                owner = node.sandbox.control
                assert owner.identity == previous.identity and owner.epoch == previous.epoch + 2
                assert owner.model_allowed
                current = node.helper.consumer(tree.env.config)
                assert current is not None and current is not retired
                await current.prepare_request("POST", tree.env.config.url, (), b"{}")
                with pytest.raises(MCPOAuthConsumerDeniedError):
                    await retired.prepare_request("POST", tree.env.config.url, (), b"{}")
        finally:
            for node in tree.nodes:
                if node.helper._transition is not None or node.sandbox.control.phase != Phase.RUN:
                    await node.helper.abort_transition(tokens.get(node.sandbox.control))

    async def test_legacy_scope_keeps_content_but_cannot_authorize_maintenance(self, mcp_env):
        env = mcp_env
        scope = await env.helper.bind(env.config)
        assert scope["maintenance"] is True
        old = env.helper.consumer(env.config)
        grant = next(iter(env.helper._grants.values()))
        grant.scope.pop("maintenance")
        requests = len(env.requests)
        with pytest.raises(MCPOAuthConsumerDeniedError, match="Rebind MCP"):
            env.helper.require_continuation("maintenance")
        env.helper.require_continuation("content")
        assert env.helper.consumer(env.config) is old and not old._revoked
        assert len(env.requests) == requests

    @pytest.mark.parametrize("remove", [False, True])
    async def test_mcp_maintenance_rebinds_only_after_second_seal(self, mcp_env, remove):
        env = mcp_env
        owner = env.sandbox.control
        owner.plan = replace(owner.plan, required_mcp=(env.config.name,))
        await env.helper.bind(env.config)
        await owner.mark_mcp_ready(env.config.name)
        old, before = env.helper.consumer(env.config), owner.capture()
        token = None
        server = None
        env.sandbox.mcp_oauth_consumer = env.helper.consumer

        async def required(config):
            return env.helper.consumer(config) is None

        env.sandbox.mcp_oauth_required = required

        def capture():
            nonlocal token
            token = env.helper.begin_transition("maintenance")

        async def quiesce():
            if owner.phase == Phase.SEALING:
                await env.helper.wait_transition(token)

        async def install(recheck):
            recheck()
            assert owner.phase == Phase.SETUP and env.helper.consumer(env.config) is None
            if remove:
                record = (await env.adapter.load()).record
                await env.vault.remove(record.ref, expected_revision=record.revision)
            return 0

        async def start():
            nonlocal server
            await env.helper.finish_transition(token)
            assert owner.epoch == before.epoch + 2
            server = await MCPServerFactory.create_server(env.config, sandbox=env.sandbox)
            await server.connect()
            assert [item.name for item in await server.list_tools()] == ["echo"]
            await owner.mark_mcp_ready(env.config.name)
            assert not owner.model_allowed

        try:
            operation = owner.maintain(
                operation_id="mcp-maintenance",
                preflight=lambda: env.helper.require_continuation("maintenance"),
                capture_consumers=capture,
                quiesce=quiesce,
                setup=install,
                cleanup_processes=done,
                apply_run_policy=done,
                start_consumers=start,
            )
            if remove:
                with pytest.raises(VaultError):
                    await operation
                assert owner.phase == Phase.LOCKED and not owner.model_allowed
            else:
                assert (await operation).stage == "complete"
                assert owner.model_allowed
                assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
                assert len(env.approvals) == 1
            assert old._revoked
            with pytest.raises(MCPOAuthConsumerDeniedError):
                await old.prepare_request("POST", env.config.url, (), b"{}")
        finally:
            if server is not None:
                await server.cleanup()
            if owner.phase != Phase.RUN or env.helper._transition is not None:
                await env.helper.abort_transition(token)
