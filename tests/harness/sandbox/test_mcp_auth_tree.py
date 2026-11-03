"""Same-plan content continuation across real root/child/grandchild controls."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.auth.vault import UnlockSource, VaultRevisionError
from koder_agent.harness.sandbox.authority import constrain_plan
from koder_agent.harness.sandbox.control import (
    Phase,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.mcp_auth import MCPWorkspaceAuth
from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.harness.sandbox.test_mcp_auth import done
from tests.mcp.test_managed_http import fixture as fixture


@pytest_asyncio.fixture
async def tree(binding):
    env = binding
    nodes = [SimpleNamespace(sandbox=env.sandbox, helper=env.helper)]

    async def child(parent, name):
        ancestor = parent.sandbox.control
        declared = ancestor.plan.declared_config or ancestor.plan.config
        plan = replace(
            ancestor.plan,
            policy_digest=name,
            config=replace(
                declared,
                limits=replace(
                    declared.limits,
                    max_concurrent_commands=declared.limits.max_concurrent_commands + 1,
                ),
            ),
            declared_config=None,
            authority_bounds=(),
        )
        control = WorkspaceControl(
            WorkspaceIdentity("runtime", "session", name, name + "-generation"),
            plan,
            parent=ancestor,
            audit=env.audit,
            persist=done,
            terminate=AsyncMock(return_value=StopResult("confirmed-deleted", "tree-fixture")),
        )
        await control.begin_start()
        await control.enter_setup()
        await control.seal_setup(cleanup_processes=done, apply_run_policy=done)
        sandbox = SimpleNamespace(**vars(env.sandbox))
        sandbox.control = control
        sandbox.check_policy = AsyncMock()
        sandbox.mcp_unready = lambda name: sandbox.control.ready_mcp.discard(name)
        node = SimpleNamespace(sandbox=sandbox, helper=MCPWorkspaceAuth(sandbox))
        nodes.append(node)
        return node

    # Construct descendants before registering parent grant listeners, matching
    # the ordering where revocation reaches grandchildren before root helper.
    await child(nodes[0], "child")
    await child(nodes[1], "grandchild")
    try:
        yield SimpleNamespace(env=env, nodes=nodes, child=child)
    finally:
        for node in reversed(nodes[1:]):
            await node.helper.aclose()
            await node.sandbox.control.emergency_stop()
            if node.sandbox.control._timer is not None:
                await node.sandbox.control._timer


async def grants(tree, *, root=True):
    for node in tree.nodes[0 if root else 1 :]:
        await node.helper.bind(tree.env.config)
    return [node.helper.consumer(tree.env.config) for node in tree.nodes]


def capture(tree, tokens, *, linked=True):
    for node in tree.nodes:
        parent = node.sandbox.control.parent
        tokens[node.sandbox.control] = node.helper.begin_transition(
            "content", parent_transition=tokens.get(parent) if linked else None
        )


async def rebind(node, token, *, callback=None, plan=None):
    control = node.sandbox.control
    parent_admission = control.parent.capture()
    plan = constrain_plan(control.plan, parent=control.parent) if plan is None else plan
    await control.rebind_authority(
        plan,
        quiesce=done,
        apply_limits=done,
        start_consumers=(lambda: node.helper.finish_transition(token))
        if callback is None
        else callback,
        validate_source=lambda: control.parent.recheck(parent_admission),
    )


async def refresh(tree, *, tokens=None, restart=None, update=done, linked=True):
    tokens = {} if tokens is None else tokens

    async def settle():
        for node in tree.nodes:
            await node.helper.wait_transition(tokens[node.sandbox.control])

    async def start():
        await tree.nodes[0].helper.finish_transition(tokens[tree.nodes[0].sandbox.control])
        for node in tree.nodes[1:]:
            await rebind(node, tokens[node.sandbox.control])

    await tree.nodes[0].sandbox.control.update_content(
        preflight=lambda: None,
        capture_consumers=lambda: capture(tree, tokens, linked=linked),
        quiesce=settle,
        update=update,
        start_consumers=start if restart is None else restart,
    )
    return tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("root_granted", [True, False])
async def test_real_three_level_content_transition_preserves_only_existing_grants(
    tree, root_granted
):
    old = await grants(tree, root=root_granted)
    plans = [node.sandbox.control.plan for node in tree.nodes]
    admissions = [node.sandbox.control.capture() for node in tree.nodes]
    for node, plan in zip(tree.nodes[1:], plans[1:]):
        rebuilt = constrain_plan(plan, parent=node.sandbox.control.parent)
        assert rebuilt is not plan and rebuilt == plan
    tokens = await refresh(tree)
    assert len(tree.env.approvals) == (3 if root_granted else 2)
    for index, node in enumerate(tree.nodes):
        owner = node.sandbox.control
        token = tokens[owner]
        assert owner.phase == Phase.RUN and owner.model_allowed
        assert owner.plan == plans[index]
        assert owner.capture().epoch == admissions[index].epoch + (1 if index == 0 else 2)
        assert token.finished_admission == owner.capture()
        assert node.helper._transition is None
        if index:
            assert owner.plan is not plans[index]
            assert token.ancestor_epoch == admissions[index].epoch + 1
            assert token.parent_transition is tokens[owner.parent]
        consumer = node.helper.consumer(tree.env.config)
        if old[index] is None:
            assert consumer is None
        else:
            assert consumer is not None and consumer is not old[index]
            headers, _ = await consumer.prepare_request("POST", tree.env.config.url, (), b"{}")
            assert headers[-1] == ("Authorization", "Bearer synthetic-access-old")
            with pytest.raises(MCPOAuthConsumerDeniedError):
                await old[index].prepare_request("POST", tree.env.config.url, (), b"{}")


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong", ["unrelated", "grandparent", "sibling", "stale"])
async def test_parent_proof_requires_current_direct_parent_before_retiring_grant(tree, wrong):
    sibling = await tree.child(tree.nodes[0], "sibling")
    await grants(tree)
    root, child, grandchild = tree.nodes[:3]
    root_token = await root.helper.prepare_transition("content")
    child_token = await child.helper.prepare_transition("content", parent_transition=root_token)
    sibling_token = await sibling.helper.prepare_transition("content", parent_transition=root_token)
    candidate = {
        "unrelated": object(),
        "grandparent": root_token,
        "sibling": sibling_token,
        "stale": replace(child_token),
    }[wrong]
    old = grandchild.helper.consumer(tree.env.config)
    before = len(tree.env.requests)
    with pytest.raises(MCPOAuthConsumerDeniedError, match="not linked"):
        await grandchild.helper.prepare_transition("content", parent_transition=candidate)
    assert grandchild.helper.consumer(tree.env.config) is old
    assert len(tree.env.requests) == before


@pytest.mark.asyncio
async def test_no_linked_token_cannot_infer_parent_continuation_from_epoch_delta(tree):
    await grants(tree)
    with pytest.raises(MCPOAuthConsumerDeniedError):
        await refresh(tree, linked=False)
    assert tree.nodes[1].helper.consumer(tree.env.config) is None
    assert tree.nodes[2].helper.consumer(tree.env.config) is None


@pytest.mark.asyncio
async def test_child_cannot_finish_before_parent_finishes(tree):
    await grants(tree)
    tokens = {}

    async def start():
        child = tree.nodes[1]
        await rebind(child, tokens[child.sandbox.control])

    with pytest.raises(MCPOAuthConsumerDeniedError):
        await refresh(tree, tokens=tokens, restart=start)
    assert tree.nodes[1].helper.consumer(tree.env.config) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "manual-lock",
        "stop",
        "deadline",
        "plan",
        "vault-epoch",
        "vault-object",
        "config",
        "parent-disabled",
    ],
)
async def test_tree_transition_rejects_unrelated_state_changes(tree, change):
    await grants(tree)
    tokens = {}
    root, child, grandchild = tree.nodes

    async def start():
        await root.helper.finish_transition(tokens[root.sandbox.control])
        if change == "manual-lock":
            await child.sandbox.control.lock_network("manual")
        elif change == "stop":
            await child.sandbox.control.emergency_stop()
        elif change == "deadline":
            child.sandbox.control._absolute_deadline = child.sandbox.control._clock() - 1
        elif change == "vault-epoch":
            await tree.env.vault.lock()
            await tree.env.vault.unlock(UnlockSource.keychain())
        elif change == "vault-object":
            child.sandbox.control_runtime = SimpleNamespace(
                vault=SimpleNamespace(_epoch=tree.env.vault._epoch), egress=tree.env.gate
            )
        elif change == "config":
            child.sandbox._mcp_configs = ("unapproved",)
        elif change == "parent-disabled":
            root.sandbox.policy = replace(root.sandbox.policy, mode="danger-full-access")
        candidate = (
            replace(child.sandbox.control.plan, required_mcp=("unapproved",))
            if change == "plan"
            else None
        )
        await rebind(child, tokens[child.sandbox.control], plan=candidate)
        await rebind(grandchild, tokens[grandchild.sandbox.control])

    with pytest.raises((PermissionError, MCPOAuthConsumerDeniedError)):
        await refresh(tree, tokens=tokens, restart=start)
    assert child.helper.consumer(tree.env.config) is None
    assert grandchild.helper.consumer(tree.env.config) is None
    assert "revocation_unconfirmed" not in child.sandbox.control.lock_reasons


@pytest.mark.asyncio
async def test_vault_replacement_is_not_adopted_by_descendant_continuation(tree):
    await grants(tree, root=False)
    before = len(tree.env.requests)

    async def update(recheck):
        snapshot = await tree.env.adapter.load()
        await tree.env.adapter.replace(snapshot, snapshot.tokens)
        recheck()

    with pytest.raises(VaultRevisionError):
        await refresh(tree, update=update)
    assert len(tree.env.requests) == before
    assert tree.nodes[1].helper.consumer(tree.env.config) is None


@pytest.mark.asyncio
async def test_second_ancestor_revocation_retires_new_and_old_consumers(tree):
    old = await grants(tree)
    tokens = {}
    current = []

    async def start():
        root = tree.nodes[0]
        await root.helper.finish_transition(tokens[root.sandbox.control])
        for node in tree.nodes[1:]:
            await rebind(node, tokens[node.sandbox.control])
        current.extend(node.helper.consumer(tree.env.config) for node in tree.nodes)
        await root.sandbox.control.lock_network("manual")

    with pytest.raises(PermissionError):
        await refresh(tree, tokens=tokens, restart=start)
    assert all(consumer is not None for consumer in current)
    for consumer in [*old, *current]:
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await consumer.prepare_request("POST", tree.env.config.url, (), b"{}")


@pytest.mark.asyncio
async def test_parent_token_cannot_finish_descendants_after_content_transaction_ends(tree):
    await grants(tree)
    tokens = {}
    root, child, _ = tree.nodes

    async def start():
        await root.helper.finish_transition(tokens[root.sandbox.control])

    await refresh(tree, tokens=tokens, restart=start)
    with pytest.raises(MCPOAuthConsumerDeniedError):
        await rebind(child, tokens[child.sandbox.control])
    assert child.helper.consumer(tree.env.config) is None


@pytest.mark.asyncio
async def test_aborted_finished_parent_is_not_a_continuation_proof(tree):
    await grants(tree)
    tokens = {}
    root, child, _ = tree.nodes

    async def start():
        token = tokens[root.sandbox.control]
        await root.helper.finish_transition(token)
        await root.helper.abort_transition(token)
        assert root.sandbox.control.capture() == token.finished_admission
        await rebind(child, tokens[child.sandbox.control])

    with pytest.raises(MCPOAuthConsumerDeniedError):
        await refresh(tree, tokens=tokens, restart=start)
    assert child.helper.consumer(tree.env.config) is None


@pytest.mark.asyncio
async def test_grandchild_rechecks_root_plan_after_parent_finished(tree):
    await grants(tree)
    tokens = {}
    root, child, grandchild = tree.nodes

    async def start():
        await root.helper.finish_transition(tokens[root.sandbox.control])
        await rebind(child, tokens[child.sandbox.control])
        original = root.sandbox.control.plan
        root.sandbox.control.plan = replace(original, required_mcp=("changed",))
        assert root.sandbox.control.capture() == tokens[root.sandbox.control].finished_admission
        await rebind(grandchild, tokens[grandchild.sandbox.control])

    with pytest.raises(MCPOAuthConsumerDeniedError):
        await refresh(tree, tokens=tokens, restart=start)
    assert grandchild.helper.consumer(tree.env.config) is None


@pytest.mark.asyncio
async def test_parent_config_change_during_child_policy_await_prevents_credential_read(
    tree, monkeypatch
):
    await grants(tree)
    tokens = {}
    root, child, _ = tree.nodes
    get = AsyncMock(side_effect=AssertionError("parent changed before continuation read"))

    async def start():
        await root.helper.finish_transition(tokens[root.sandbox.control])

        async def change_policy():
            root.sandbox._mcp_configs = ("changed",)
            monkeypatch.setattr(tree.env.vault, "get", get)

        child.sandbox.check_policy.side_effect = change_policy
        await rebind(child, tokens[child.sandbox.control])

    with pytest.raises(MCPOAuthConsumerDeniedError):
        await refresh(tree, tokens=tokens, restart=start)
    get.assert_not_called()
    assert child.helper.consumer(tree.env.config) is None
