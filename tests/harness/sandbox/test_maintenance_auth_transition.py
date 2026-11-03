"""Maintenance proofs observe both revocations and the same owned operation."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.auth_transition import (
    AuthTransitionDeniedError,
    WorkspaceAuthTransitions,
)
from koder_agent.harness.sandbox.control import Phase
from koder_agent.harness.sandbox.policy import SandboxPolicy
from tests.harness.sandbox.test_control import done
from tests.harness.sandbox.test_maintenance_control import callbacks
from tests.harness.sandbox.test_maintenance_control import controls as controls


def manager_for(control, vault):
    manager = WorkspaceAuthTransitions(
        SimpleNamespace(
            control=control,
            workspace=object(),
            closed=False,
            policy=SandboxPolicy.from_config({"enabled": True, "version": 1}),
            control_runtime=SimpleNamespace(vault=vault),
        )
    )

    def changed():
        if not manager.observe():
            manager.revoke()

    control.add_revoker(changed)
    return manager


@pytest.mark.asyncio
async def test_maintenance_proof_covers_root_child_and_grandchild(controls):
    root = await controls()
    child = await controls(parent=root)
    grandchild = await controls(parent=child)
    nodes = [root, child, grandchild]
    vault = SimpleNamespace(_epoch=0)
    managers = {node: manager_for(node, vault) for node in nodes}
    old = {node: node.capture() for node in nodes}
    old_plans = {node: node.plan for node in nodes}
    proofs = {}

    def capture():
        for node in nodes:
            proofs[node] = managers[node].begin(
                "maintenance", parent=proofs.get(node.parent), matches_context=lambda: True
            )

    async def quiesce():
        assert root.phase == Phase.SEALING and root.epoch == old[root].epoch + 1
        assert managers[root].observe()
        assert proofs[root].first_sealing_epoch == root.epoch
        for node in nodes[1:]:
            assert node.phase == Phase.LOCKED and node.lock_reasons == {"ancestor_revoked"}
            assert managers[node].observe()
        for node in nodes:
            with pytest.raises(PermissionError):
                node.recheck(old[node])

    async def setup(recheck):
        recheck()
        assert root.phase == Phase.SETUP and not root.model_allowed
        with pytest.raises(AuthTransitionDeniedError):
            managers[root].validate(proofs[root])
        return 0

    async def start():
        assert root.epoch == old[root].epoch + 2
        for node in nodes:
            if node is root:
                managers[node].complete(proofs[node])
            else:

                async def finish(node=node):
                    managers[node].complete(proofs[node])

                await node.rebind_authority(
                    node.plan,
                    quiesce=done,
                    apply_limits=lambda _plan: done(),
                    start_consumers=finish,
                    validate_source=lambda node=node: node.parent.recheck(
                        proofs[node.parent].finished_admission
                    ),
                )
            assert managers[node].validate_completed(proofs[node])[1] == node.capture()
            assert not node.model_allowed

    await root.maintain(
        **callbacks(capture_consumers=capture, quiesce=quiesce, setup=setup, start_consumers=start)
    )
    for node in nodes:
        assert node.identity == old[node].identity and node.plan == old_plans[node]
        assert node.epoch == old[node].epoch + 2 and node.model_allowed
        with pytest.raises(AuthTransitionDeniedError):
            managers[node].validate_completed(proofs[node])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["old-receipt", "missing-receipt", "failed-setup", "identity", "lock", "deadline"]
)
async def test_maintenance_completion_rechecks_receipt_outcome_and_authority(controls, change):
    owner = await controls()
    manager = manager_for(owner, SimpleNamespace(_epoch=0))
    original_setup = owner.setup_receipt
    proof = None

    def capture():
        nonlocal proof
        proof = manager.begin("maintenance", matches_context=lambda: True)

    async def start():
        if change == "old-receipt":
            owner.setup_receipt = original_setup
        elif change == "missing-receipt":
            owner.setup_receipt = None
        elif change == "failed-setup":
            owner.maintenance = replace(owner.maintenance, setup_outcome="failed", exit_code=7)
        elif change == "identity":
            owner._maintenance_identity = object()
        elif change == "lock":
            await owner.lock_network("manual")
        else:
            owner._absolute_deadline = owner._clock() - 1
        manager.complete(proof)

    with pytest.raises(PermissionError):
        await owner.maintain(**callbacks(capture_consumers=capture, start_consumers=start))
    assert proof.finished_admission is None and not owner.model_allowed


@pytest.mark.asyncio
async def test_completed_maintenance_proof_cannot_reopen_in_next_capture(controls):
    owner = await controls()
    manager = manager_for(owner, SimpleNamespace(_epoch=0))
    proof = None

    def capture():
        nonlocal proof
        proof = manager.begin("maintenance", matches_context=lambda: True)

    async def finish():
        manager.complete(proof)

    await owner.maintain(**callbacks(capture_consumers=capture, start_consumers=finish))

    def next_capture():
        assert owner.capture() == proof.finished_admission
        assert owner._maintenance_identity is not proof.maintenance_identity
        with pytest.raises(AuthTransitionDeniedError):
            manager.validate_completed(proof)

    await owner.maintain(**callbacks(operation_id="next-operation", capture_consumers=next_capture))


@pytest.mark.asyncio
async def test_maintenance_capture_requires_its_active_control_transaction(controls):
    owner = await controls()
    manager = manager_for(owner, SimpleNamespace(_epoch=0))
    with pytest.raises(AuthTransitionDeniedError, match="capture is not active"):
        manager.begin("maintenance", matches_context=lambda: True)


@pytest.mark.asyncio
async def test_final_seal_cannot_substitute_for_the_unobserved_first_revocation(controls):
    owner = await controls()
    manager = manager_for(owner, SimpleNamespace(_epoch=0))
    proof = None
    # This owner intentionally does not deliver its revocation callback.
    owner._revokers.clear()

    def capture():
        nonlocal proof
        proof = manager.begin("maintenance", matches_context=lambda: True)

    async def cleanup():
        assert owner.phase == Phase.SEALING
        assert owner.maintenance.setup_outcome == "success"
        assert owner.setup_receipt is not None
        assert not manager.observe()

    async def start():
        manager.complete(proof)

    with pytest.raises(AuthTransitionDeniedError):
        await owner.maintain(
            **callbacks(capture_consumers=capture, cleanup_processes=cleanup, start_consumers=start)
        )
    assert not owner.model_allowed and proof.finished_admission is None
