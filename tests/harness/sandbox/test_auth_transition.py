"""Credential-independent proofs use real workspace phase transitions."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.auth_transition import (
    AuthTransitionDeniedError,
    WorkspaceAuthTransitions,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from tests.harness.sandbox.test_control import done, prepare
from tests.harness.sandbox.test_control import owner as owner


@pytest_asyncio.fixture
async def transitions(owner):
    await prepare(owner)
    sandbox = SimpleNamespace(
        policy=SandboxPolicy.from_config({"enabled": True, "version": 1}),
        control=owner,
        workspace=object(),
        closed=False,
        control_runtime=SimpleNamespace(vault=SimpleNamespace(_epoch=0)),
    )
    manager = WorkspaceAuthTransitions(sandbox)

    def changed():
        if not manager.observe():
            manager.revoke()

    remove = owner.add_revoker(changed)
    try:
        yield sandbox, manager
    finally:
        manager.close()
        remove()


@pytest.mark.asyncio
async def test_non_mcp_context_can_complete_after_the_last_authority_check(transitions):
    sandbox, manager = transitions
    owner = sandbox.control
    original = owner.capture()
    binding = {"route": "authorized-provider-route"}
    proof = None

    def capture_consumers():
        nonlocal proof
        assert not owner.model_allowed
        proof = manager.begin(
            "content", matches_context=lambda: binding["route"] == "authorized-provider-route"
        )

    async def update(recheck):
        recheck()

    async def restart():
        current, admission = manager.validate(proof)
        assert current is owner and admission.epoch == original.epoch + 1
        assert manager.complete(proof) == admission
        assert proof.finished_admission == admission
        assert manager.validate_completed(proof) == (current, admission)

    await owner.update_content(
        preflight=lambda: None,
        capture_consumers=capture_consumers,
        quiesce=done,
        update=update,
        start_consumers=restart,
    )
    owner.require_model()
    with pytest.raises(PermissionError):
        owner.recheck(original)
    with pytest.raises(AuthTransitionDeniedError, match="not current"):
        manager.validate(proof)
    with pytest.raises(AuthTransitionDeniedError, match="did not complete"):
        manager.validate_completed(proof)


@pytest.mark.asyncio
async def test_declined_context_never_issues_or_replaces_a_proof(transitions):
    _, manager = transitions
    with pytest.raises(AuthTransitionDeniedError, match="context changed"):
        manager.begin("content", matches_context=lambda: False)
    original = manager.begin("content", matches_context=lambda: True)
    with pytest.raises(AuthTransitionDeniedError, match="already in progress"):
        manager.begin("content", matches_context=lambda: True)
    with pytest.raises(AuthTransitionDeniedError, match="not current"):
        manager.validate(replace(original))
    other = WorkspaceAuthTransitions(manager.sandbox)
    with pytest.raises(AuthTransitionDeniedError, match="not current"):
        other.validate(original)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["context", "vault", "vault-cycle", "same-value-plan"])
async def test_validation_rechecks_context_and_control_stamps_after_observation(
    transitions, change
):
    sandbox, manager = transitions
    owner = sandbox.control
    context = [True]
    proof = manager.begin("content", matches_context=lambda: context[0])

    async def update(recheck):
        recheck()
        if change == "context":
            context[0] = False
        elif change == "vault":
            sandbox.control_runtime.vault = SimpleNamespace(_epoch=0)
        elif change == "vault-cycle":
            sandbox.control_runtime.vault._epoch += 2
        else:
            owner.plan = replace(owner.plan)

    async def restart():
        manager.complete(proof)

    with pytest.raises(PermissionError):
        await owner.update_content(
            preflight=lambda: None,
            quiesce=done,
            update=update,
            start_consumers=restart,
        )
    assert proof.finished_admission is None
    assert not owner.model_allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["context", "vault", "revoke"])
async def test_completed_proof_rechecks_live_context_before_maintenance(transitions, change):
    sandbox, manager = transitions
    owner = sandbox.control
    context = [True]
    proof = manager.begin("content", matches_context=lambda: context[0])

    async def update(recheck):
        recheck()

    async def restart():
        admission = manager.complete(proof)
        assert manager.validate_completed(proof) == (owner, admission)
        if change == "context":
            context[0] = False
        elif change == "vault":
            sandbox.control_runtime.vault._epoch += 1
        else:
            manager.revoke()
        with pytest.raises(AuthTransitionDeniedError):
            manager.validate_completed(proof)

    await owner.update_content(
        preflight=lambda: None,
        quiesce=done,
        update=update,
        start_consumers=restart,
    )


@pytest.mark.asyncio
async def test_completed_proof_cannot_reopen_in_a_later_content_preparation(transitions):
    sandbox, manager = transitions
    owner = sandbox.control
    proof = manager.begin("content", matches_context=lambda: True)

    async def update(recheck):
        recheck()

    async def finish():
        manager.complete(proof)

    await owner.update_content(
        preflight=lambda: None,
        quiesce=done,
        update=update,
        start_consumers=finish,
    )

    def next_preparation():
        assert owner._content_update_active
        assert owner.capture() == proof.finished_admission
        with pytest.raises(AuthTransitionDeniedError):
            manager.validate_completed(proof)

    await owner.update_content(
        preflight=lambda: None,
        capture_consumers=next_preparation,
        quiesce=done,
        update=update,
        start_consumers=done,
    )
