"""The model-facing command contract uses the active workspace limits."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import PurePosixPath
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.authority import constrain_plan
from koder_agent.harness.sandbox.config import SandboxLimits
from tests.harness.sandbox.test_operation_admission import operation as operation


def command_tool(runtime):
    return next(tool for tool in runtime.tools if tool.name == "exec_command")


def allow_command(monkeypatch, runtime):
    runtime.files.root = PurePosixPath(runtime.prepared.manifest.root)
    launch = AsyncMock(return_value=json.dumps({"exit_code": 0, "session_id": None}))
    monkeypatch.setattr(runtime, "_authorize", AsyncMock())
    monkeypatch.setattr(runtime, "_launch_command", launch)
    return launch


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [None, 900, 1800])
async def test_v1_explicit_and_default_timeouts_use_effective_limits(
    operation, monkeypatch, timeout
):
    runtime, owner = operation.runtime, operation.owner
    owner.plan = replace(
        owner.plan,
        config=replace(
            owner.plan.config,
            limits=SandboxLimits(command_timeout_seconds=900, max_command_timeout_seconds=1800),
        ),
    )
    launch = allow_command(monkeypatch, runtime)
    payload = {"cmd": "true"}
    if timeout is not None:
        payload["timeout"] = timeout
    result = await command_tool(runtime).on_invoke_tool(None, json.dumps(payload))
    assert json.loads(result)["exit_code"] == 0
    assert launch.await_args.args[-1] == (900 if timeout is None else timeout)
    assert not owner._activities


@pytest.mark.asyncio
async def test_v1_inherited_timeout_limit_controls_default_and_explicit_values(
    operation, monkeypatch
):
    runtime, owner = operation.runtime, operation.owner
    child = replace(
        owner.plan,
        config=replace(
            owner.plan.config,
            limits=SandboxLimits(command_timeout_seconds=900, max_command_timeout_seconds=1800),
        ),
    )
    parent = replace(
        owner.plan,
        policy_digest="parent",
        config=replace(
            owner.plan.config,
            limits=SandboxLimits(command_timeout_seconds=30, max_command_timeout_seconds=60),
        ),
    )
    owner.plan = constrain_plan(child, bounds=(parent,))
    launch = allow_command(monkeypatch, runtime)
    tool = command_tool(runtime)
    assert json.loads(await tool.on_invoke_tool(None, '{"cmd":"true"}'))["exit_code"] == 0
    assert launch.await_args.args[-1] == 30
    launch.reset_mock()
    refused = await tool.on_invoke_tool(None, '{"cmd":"true","timeout":61}')
    assert "Error:" in refused
    launch.assert_not_awaited()
    with pytest.raises(ValueError, match="configured limit"):
        await runtime._command("true", None, False, 1000, 4000, 61)
    assert not owner._activities


@pytest.mark.asyncio
async def test_v1_command_description_explains_finite_default_and_stop_scope(operation):
    description = command_tool(operation.runtime).description
    assert "finite commandTimeoutSeconds" in description
    assert "effective maxCommandTimeoutSeconds" in description
    assert "entire workspace" in description
    assert "separate leases" in description
    assert "Omit it for a persistent service" not in description


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [None, 600, 601])
async def test_legacy_command_timeout_contract_is_unchanged(operation, monkeypatch, timeout):
    runtime = operation.runtime
    runtime.control = None
    monkeypatch.setattr(runtime, "check_policy", AsyncMock())
    launch = allow_command(monkeypatch, runtime)
    if timeout == 601:
        with pytest.raises(ValueError, match="between 1 and 600"):
            await runtime._command("true", None, False, 1000, 4000, timeout)
        launch.assert_not_awaited()
    else:
        result = await runtime._command("true", None, False, 1000, 4000, timeout)
        assert json.loads(result)["exit_code"] == 0
        assert launch.await_args.args[-1] == timeout
