"""Workspace quiescence keeps stable MCP facades without auto-reconnecting."""

from unittest.mock import AsyncMock

import pytest

from koder_agent.mcp.reconnection import LiveMCPServer, ReconnectionConfig, ReconnectionManager
from tests.mcp.test_live_server import _Server


@pytest.mark.asyncio
async def test_suspension_drains_old_consumer_and_requires_explicit_resume():
    old, new = _Server("index", "old"), _Server("index", "new")
    live = LiveMCPServer("index", old)
    factory = AsyncMock(return_value=new)
    manager = ReconnectionManager(ReconnectionConfig(initial_delay=0, max_attempts=1))
    manager.bind(server=live, connect_fn=factory)
    await manager.suspend_for_workspace()
    assert old.cleanup_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        await live.call_tool("peek", {})
    assert not await manager.reconnect_if_needed()
    assert not await manager.reconnect_if_needed(force=True)
    factory.assert_not_called()
    assert await manager.reconnect_if_needed(resume_workspace=True)
    assert await live.call_tool("peek", {}) == "new"
    assert old.cleanup_count == 1
    await manager.cleanup()
    assert new.cleanup_count == 1
