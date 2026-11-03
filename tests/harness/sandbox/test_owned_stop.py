import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.control import StopResult
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox


@pytest.mark.asyncio
async def test_emergency_compute_stop_does_not_wait_for_host_mcp_retirement():
    compute_stopped, release_mcp = asyncio.Event(), asyncio.Event()
    owner = SimpleNamespace(is_closed=False)

    async def close_mcp():
        await release_mcp.wait()
        owner.is_closed = True

    async def stop_compute():
        compute_stopped.set()
        return StopResult("confirmed-deleted", "synthetic-compute")

    owner.aclose = close_mcp
    runtime = object.__new__(ManagedSandbox)
    runtime.control = SimpleNamespace(consumers_closed=False)
    runtime._preparing = None
    runtime._mcp_owners = [owner]
    runtime._mcp_close_tasks = set()
    runtime.workspace = SimpleNamespace(emergency_stop=stop_compute)
    stopping = asyncio.create_task(runtime._terminate_compute())
    try:
        await asyncio.wait_for(compute_stopped.wait(), timeout=1)
        assert not owner.is_closed and not stopping.done()
        release_mcp.set()
        result = await stopping
        assert result.status == "confirmed-deleted"
        assert owner.is_closed
        assert runtime.control.consumers_closed
    finally:
        release_mcp.set()
        await stopping


@pytest.mark.asyncio
async def test_failed_host_mcp_cleanup_cannot_report_all_owned_resources_stopped():
    runtime = object.__new__(ManagedSandbox)
    runtime.control = SimpleNamespace(consumers_closed=False)
    runtime._preparing = None
    runtime._mcp_owners = [
        SimpleNamespace(is_closed=False, aclose=AsyncMock(side_effect=OSError("cleanup failed")))
    ]
    runtime._mcp_close_tasks = set()
    runtime.workspace = SimpleNamespace(
        emergency_stop=AsyncMock(return_value=StopResult("confirmed-deleted", "compute"))
    )
    result = await runtime._terminate_compute()
    assert not runtime.control.consumers_closed
    runtime.workspace.emergency_stop.assert_awaited_once()
    assert result.status == "unconfirmed" and result.reason == "mcp-retirement-unconfirmed"
