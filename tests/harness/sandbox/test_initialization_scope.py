from types import SimpleNamespace

import pytest

from koder_agent.core.scheduler import AgentScheduler
from koder_agent.tools.permission_context import (
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
)


@pytest.mark.asyncio
async def test_initialization_can_use_the_scheduler_approval_channel():
    scheduler = AgentScheduler.__new__(AgentScheduler)
    scheduler.permission_service = SimpleNamespace()
    scheduler.approver = object()
    token = set_tool_permission_context(None)
    observed = []

    async def initialize():
        observed.append(get_tool_permission_context())

    scheduler._initialize_agent = initialize
    try:
        await scheduler._ensure_agent_initialized()
        assert observed[0].permission_service is scheduler.permission_service
        assert observed[0].approver is scheduler.approver
        assert get_tool_permission_context() is None
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_initialization_does_not_replace_existing_parent_denials():
    scheduler = AgentScheduler.__new__(AgentScheduler)
    scheduler.permission_service = SimpleNamespace()
    scheduler.approver = object()
    token = set_tool_permission_context(
        SimpleNamespace(), denied_tools={"run_shell": "parent forbids execution"}
    )
    parent = get_tool_permission_context()

    async def initialize():
        assert get_tool_permission_context() is parent
        assert get_tool_permission_context().denied_tools["run_shell"] == "parent forbids execution"

    scheduler._initialize_agent = initialize
    try:
        await scheduler._ensure_agent_initialized()
        assert get_tool_permission_context() is parent
    finally:
        reset_tool_permission_context(token)
