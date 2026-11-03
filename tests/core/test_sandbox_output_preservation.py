"""Closing keeps the owning session's current permission checks available."""

from types import SimpleNamespace

import pytest

from koder_agent.core.scheduler import AgentScheduler
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.tools.permission_context import (
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("already_scoped", [False, True])
async def test_close_preservation_uses_current_permission_scope(tmp_path, already_scoped):
    service = PermissionService.default(workspace_root=tmp_path, mode=PermissionMode.BYPASS)
    observed = []

    async def close():
        observed.append(get_tool_permission_context())

    scheduler = SimpleNamespace(
        _sandbox_workflow=lambda: SimpleNamespace(aclose=close),
        permission_service=service,
        approver=None,
    )
    outer = set_tool_permission_context(
        service if already_scoped else None,
        denied_tools={"sandbox_artifact_save": "current denial"} if already_scoped else None,
    )
    before = get_tool_permission_context()
    try:
        await AgentScheduler.close_sandbox(scheduler)
        assert observed[0].permission_service is service
        if already_scoped:
            assert observed[0] is before
            assert observed[0].denied_tools["sandbox_artifact_save"] == "current denial"
        assert get_tool_permission_context() is before
        assert scheduler.sandbox is None
    finally:
        reset_tool_permission_context(outer)
