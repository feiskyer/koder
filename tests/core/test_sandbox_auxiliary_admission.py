"""First-turn auxiliary requests obey the prepared workspace's model gate."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents import RunConfig

from tests.core.test_scheduler_context_preflight import _scheduler_with_history
from tests.harness.sandbox.test_control import owner as owner
from tests.harness.sandbox.test_control import prepare


def sandbox_for(control):
    async def run_config(**kwargs):
        control.require_model()
        return RunConfig(tracing_disabled=True)

    return SimpleNamespace(
        control=control,
        pending_run=None,
        compaction=None,
        run_config=run_config,
        capture_failure=AsyncMock(),
        aclose=AsyncMock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_json", [False, True])
async def test_required_mcp_blocks_first_turn_title_and_retrieval(owner, stream_json):
    owner.plan = replace(owner.plan, required_mcp=("needs-oauth",))
    await prepare(owner)
    async with _scheduler_with_history([]) as (scheduler, session):
        scheduler.sandbox = sandbox_for(owner)
        scheduler._load_memory_context = AsyncMock(return_value="")
        session.generate_title = AsyncMock(return_value="Synthetic title")
        events = []
        if stream_json:
            response = await scheduler.handle_stream_json("first request", on_event=events.append)
        else:
            response = await scheduler.handle("first request", render_output=False)
        title_task = scheduler._title_generation_task
        if title_task is not None:
            await title_task
        assert "required MCP is not ready" in response
        assert title_task is None  # The first successful request can still create its title.
        session.generate_title.assert_not_awaited()
        scheduler._load_memory_context.assert_not_awaited()
        if stream_json:
            assert any(event["type"] == "error" for event in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["host", "ready", "required", "locked", "native-required"])
async def test_title_task_rechecks_current_model_admission(owner, state):
    owner.plan = replace(owner.plan, required_mcp=("needs-oauth",))
    await prepare(owner)
    if state in {"ready", "locked"}:
        await owner.mark_mcp_ready("needs-oauth")
    if state == "locked":
        owner.revoke_access("explicit-lock")
    async with _scheduler_with_history([]) as (scheduler, session):
        session.generate_title = AsyncMock(return_value="Synthetic title")
        sandbox = sandbox_for(owner)
        if state == "native-required":
            scheduler.sandbox = None
            scheduler.composition = SimpleNamespace(
                active_node=SimpleNamespace(sandbox=sandbox),
                aclose=AsyncMock(),
            )
        else:
            scheduler.sandbox = None if state == "host" else sandbox
        await scheduler._generate_title_background("first request")
        if state in {"host", "ready"}:
            session.generate_title.assert_awaited_once_with("first request")
            session.set_title.assert_awaited_once_with("Synthetic title")
        else:
            session.generate_title.assert_not_awaited()
            session.set_title.assert_not_awaited()
