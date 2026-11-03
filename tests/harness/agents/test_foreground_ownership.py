import asyncio
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.core.scheduler import AgentScheduler
from koder_agent.harness.agents.definitions import AgentDefinition
from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.sandbox.run_state import CONTINUE_SANDBOX_RUN, PausedSandboxRun
from tests.harness.sandbox.test_run_state import patch_provider
from tests.harness.sandbox.test_sdk_binding import binding as binding


def worker_definition():
    return AgentDefinition(
        agent_type="owned-worker",
        when_to_use="test",
        system_prompt="Finish the task.",
        source="built-in",
        sandbox=False,
    )


async def paused_record(binding, *, service=None, permission_mode=None):
    service = service or AgentService(
        output_root=binding.origin.parent / "agents", permission_service=binding.permissions
    )
    definition = worker_definition()

    async def pause(**kwargs):
        return PausedSandboxRun("waiting for operator", session_id=kwargs["session_id"])

    record = await service.launch_background(
        agent_definition=definition,
        prompt="finish",
        description="Finish task",
        cwd=binding.origin,
        executor=pause,
        permission_mode=permission_mode,
    )
    await service.wait(record.id)
    return service, record, definition


def foreground(binding, service, record, definition, **kwargs):
    return AgentScheduler(
        session_id=record.session_id,
        project_root=binding.origin,
        agent_definition=definition,
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
        agent_service=service,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["plain", "stream", "json"])
async def test_interactive_continuation_updates_the_original_background_record(
    binding, monkeypatch, mode
):
    definition = AgentDefinition(
        agent_type="owned-worker",
        when_to_use="test",
        system_prompt="Finish the task.",
        source="built-in",
        sandbox=False,
    )

    async def paused(**kwargs):
        return PausedSandboxRun("waiting for operator", session_id=kwargs["session_id"])

    patch_provider(
        monkeypatch, lambda **_: ScriptedModel([[assistant_message("finished interactively")]])
    )
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    service = AgentService(
        output_root=binding.origin.parent / "agents", permission_service=binding.permissions
    )
    record = await service.launch_background(
        agent_definition=definition,
        prompt="finish",
        description="Finish task",
        cwd=binding.origin,
        executor=paused,
    )
    await service.wait(record.id)
    assert service.get(record.id).state == "awaiting_approval"
    scheduler = AgentScheduler(
        session_id=record.session_id,
        project_root=binding.origin,
        agent_definition=definition,
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
        agent_service=service,
        streaming=mode == "stream",
    )
    try:
        if mode == "json":
            result = await scheduler.handle_stream_json("finish now", on_event=lambda _: None)
        else:
            result = await scheduler.handle("finish now", render_output=False)
        assert result == "finished interactively"
        updated = service.get(record.id)
        assert updated.state == "completed"
        assert "finished interactively" in service._read_output(updated)
    finally:
        await scheduler.cleanup()
        await service.aclose()


@pytest.mark.asyncio
async def test_session_switch_claims_before_commit_and_retains_the_current_owner(binding):
    from koder_agent.harness.session_flow import _SchedulerState

    service, record, definition = await paused_record(binding)

    class Builder:
        def build(self, session_id):
            if session_id == record.session_id:
                return foreground(binding, service, record, definition)
            return AgentScheduler(
                session_id=session_id, project_root=binding.origin, agent_service=service
            )

    state = _SchedulerState.create(Builder(), "parent-session")
    await state.scheduler.session.add_items([{"role": "user", "content": "parent history"}])
    blocker = foreground(binding, service, record, definition)
    blocker._claim_managed_session()
    parent = state.scheduler
    try:
        with pytest.raises(RuntimeError, match="still executing"):
            await state.switch(record.session_id)
        assert state.scheduler is parent
        assert await parent.session.get_items() == [{"role": "user", "content": "parent history"}]
        await blocker.cleanup()
        selected = await state.switch(record.session_id)
        assert selected._managed_session_owner is not None
        assert await state.switch(record.session_id) is selected
        await state.switch("parent-again")
    finally:
        await blocker.cleanup()
        await state.cleanup()
        await service.aclose()


@pytest.mark.asyncio
async def test_foreground_lease_excludes_other_runners_until_scheduler_cleanup(binding):
    service, record, definition = await paused_record(binding)
    scheduler = foreground(binding, service, record, definition)
    scheduler._claim_managed_session()
    execute = AsyncMock(return_value="background resumed")
    try:
        with pytest.raises(RuntimeError, match="still executing"):
            await service.resume_background(
                agent_id=record.id, agent_definition=definition, prompt="continue", executor=execute
            )
        with pytest.raises(RuntimeError, match="foreground session"):
            await service.cancel_background(record.id)
        with pytest.raises(RuntimeError, match="foreground agent sessions"):
            await service.aclose()
        assert not service.is_closed
        execute.assert_not_awaited()
    finally:
        await scheduler.cleanup()
    await service.resume_background(
        agent_id=record.id, agent_definition=definition, prompt="continue", executor=execute
    )
    assert (await service.wait(record.id)).state == "completed"
    assert execute.await_count == 1
    await service.aclose()


@pytest.mark.asyncio
async def test_foreground_discovers_new_records_and_updates_their_original_runtime(
    binding, monkeypatch
):
    root = binding.origin.parent / "agents"
    background_service = AgentService(output_root=root, permission_service=binding.permissions)
    foreground_service = AgentService(output_root=root, permission_service=binding.permissions)
    _, record, definition = await paused_record(binding, service=background_service)
    patch_provider(
        monkeypatch, lambda **_: ScriptedModel([[assistant_message("external continuation")]])
    )
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    scheduler = foreground(binding, foreground_service, record, definition)
    try:
        scheduler._claim_managed_session()
        with pytest.raises(RuntimeError, match="still executing"):
            await background_service.resume_background(
                agent_id=record.id, agent_definition=definition, prompt="race", executor=AsyncMock()
            )
        assert await scheduler.handle("finish", render_output=False) == "external continuation"
        latest = background_service.refresh_summary(record.id)
        assert latest.state == "completed"
        assert latest.runtime_owner == foreground_service._runtime_id
        assert latest.execution_id != record.execution_id
        assert "external continuation" in background_service._read_output(latest)
    finally:
        await scheduler.cleanup()
        await foreground_service.aclose()
        await background_service.aclose()


@pytest.mark.asyncio
async def test_foreground_retains_the_background_plan_override(binding, monkeypatch):
    service, record, definition = await paused_record(binding, permission_mode="plan")
    model = ScriptedModel(
        [
            [function_call("run_shell", {"command": "touch forbidden"}, call_id="write")],
            [assistant_message("plan retained")],
        ]
    )
    patch_provider(monkeypatch, lambda **_: model)
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    scheduler = foreground(binding, service, record, definition)
    try:
        assert await scheduler.handle("finish", render_output=False) == "plan retained"
        assert not (binding.origin / "forbidden").exists()
        assert "plan mode" in str(model.last_call.input)
        assert service.get(record.id).permission_mode == "plan"
    finally:
        await scheduler.cleanup()
        await service.aclose()


@pytest.mark.asyncio
async def test_foreground_preserves_undelivered_mailbox_messages_for_later_background_work(
    binding, monkeypatch
):
    service, record, definition = await paused_record(binding)
    service.send(record.id, "first queued instruction")
    service._claim_message_prompt(record.id)
    service.send(record.id, "second queued instruction")
    patch_provider(
        monkeypatch, lambda **_: ScriptedModel([[assistant_message("foreground answer")]])
    )
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    scheduler = foreground(binding, service, record, definition)
    try:
        await scheduler.handle("finish", render_output=False)
        updated = service.get(record.id)
        assert updated.state == "delayed"
        assert updated.inflight_messages == ()
        assert updated.pending_messages == ("first queued instruction", "second queued instruction")
    finally:
        await scheduler.cleanup()
    received = []

    async def accept(**kwargs):
        received.append(kwargs["prompt"])
        return "messages handled"

    await service.resume_background(
        agent_id=record.id, agent_definition=definition, prompt="continue", executor=accept
    )
    assert (await service.wait(record.id)).state == "completed"
    assert len(received) == 1
    assert "first queued instruction" in received[0] and "second queued instruction" in received[0]
    await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exception,state", [(RuntimeError, "failed"), (asyncio.CancelledError, "cancelled")]
)
async def test_foreground_records_failed_and_cancelled_turns(
    binding, monkeypatch, exception, state
):
    service, record, definition = await paused_record(binding)
    scheduler = foreground(binding, service, record, definition)

    async def fail(*args, **kwargs):
        raise exception("synthetic failure")

    monkeypatch.setattr(scheduler, "_run_turn_unlocked", fail)
    try:
        with pytest.raises(exception):
            await scheduler.handle("finish", render_output=False)
        assert service.get(record.id).state == state
    finally:
        await scheduler.cleanup()
        await service.aclose()


@pytest.mark.asyncio
async def test_foreground_rejects_changed_definition_without_changing_record(binding):
    service, record, definition = await paused_record(binding)
    scheduler = foreground(binding, service, record, replace(definition, system_prompt="changed"))
    try:
        with pytest.raises(ValueError, match="provenance"):
            scheduler._claim_managed_session()
        assert service.get(record.id).execution_id == record.execution_id
        assert service.get(record.id).state == "awaiting_approval"
        assert not service._run_claims
    finally:
        await scheduler.cleanup()
        await service.aclose()


@pytest.mark.asyncio
async def test_real_paused_sandbox_finishes_once_and_updates_its_background_record(
    binding, monkeypatch
):
    import json

    from koder_agent.harness.agents import service as service_module
    from koder_agent.harness.sandbox.profile import remembered_workspace

    definition = replace(
        worker_definition(),
        sandbox={
            "enabled": True,
            "backend": "unix-local",
            "networkAccess": True,
            "importProject": False,
            "deferredTools": ["exec_command"],
        },
    )
    models = iter(
        [
            ScriptedModel(
                [
                    [
                        function_call(
                            "exec_command", {"cmd": "printf once >> effect"}, call_id="effect"
                        )
                    ]
                ]
            ),
            ScriptedModel([[assistant_message("sandbox finished")]]),
        ]
    )
    patch_provider(monkeypatch, lambda **_: next(models))
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    service = AgentService(
        output_root=binding.origin.parent / "agents", permission_service=binding.permissions
    )
    record = await service.launch_background(
        agent_definition=definition, prompt="work", description="Paused sandbox", cwd=binding.origin
    )
    assert (await service.wait(record.id)).state == "awaiting_approval"
    workspace = remembered_workspace(binding.origin, record.session_id)
    saved = json.loads((workspace / "state.json").read_text())
    approval_id = saved["run_state"]["approvals"][0]["id"]
    scheduler = foreground(binding, service, record, definition)
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    try:
        await handler._execute_sandbox(scheduler, ["approve", approval_id])
        assert scheduler._managed_session_owner is not None
        assert (
            await scheduler.handle(CONTINUE_SANDBOX_RUN, render_output=False) == "sandbox finished"
        )
        assert await scheduler.sandbox.files._read_bytes("effect") == b"once"
        assert service.get(record.id).state == "completed"
        assert Path(record.output_path).read_text() == "sandbox finished"
    finally:
        await scheduler.cleanup()
        await service.aclose()
