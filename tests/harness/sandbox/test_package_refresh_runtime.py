"""Package placement uses the real runtime policy at the owned quiescent point."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.control import Phase, StopResult
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def runtime_package(package_refresh):
    test = package_refresh
    runtime = test.binding.runtime
    fields = (
        "control",
        "execution_plan",
        "backend_control",
        "capability_packages",
        "skills",
        "allowed",
    )
    previous = {name: getattr(runtime, name) for name in fields}
    runtime.control = test.owner
    runtime.execution_plan = test.owner.plan
    runtime.capability_packages = test.packages
    runtime.skills = test.packages.runtime.skills
    runtime.allowed = {*runtime.allowed, "get_skill"}
    runtime.skills.runtime = runtime
    test.packages.runtime = runtime
    await runtime.skills.bind(test.session)
    sealed = []

    async def seal(workspace):
        assert workspace is runtime.workspace
        assert runtime.control.phase == Phase.SEALING
        sealed.append(True)

    runtime.backend_control = SimpleNamespace(seal=seal)
    try:
        yield runtime, test, sealed
    finally:
        for name, value in previous.items():
            setattr(runtime, name, value)


@pytest.mark.asyncio
async def test_package_update_bypasses_only_reserved_container_protection(runtime_package):
    from koder_agent.harness.commands.sandbox_control import input_refresh_command

    runtime, test, sealed = runtime_package
    path = str(test.workspace_path / "value.bin")
    with pytest.raises(PermissionError, match="protected path"):
        await runtime._authorize_operation("write_file", {"path": path})
    with pytest.raises(PermissionError, match="controlled content update"):
        await runtime._authorize_operation("write_file", {"path": path}, package_id="tools")
    (test.entry.package / "value.bin").write_bytes(b"refreshed package")
    before = runtime.control.absolute_expires_at
    output = await input_refresh_command(runtime, ["--package", "tools"])
    assert "package tools: processed" in output
    batch = runtime.files.content.package_refreshes[-1]
    assert batch["skill_index"]["tools"]["indexed"] == ["package-skill"]
    assert "package tools: processed" in await input_refresh_command(
        runtime, ["--package", "--status"]
    )
    assert sealed == [True]
    assert any(
        item["relative"] == "value.bin" and item["status"] == "applied" for item in batch["items"]
    )
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"refreshed package"
    )
    assert runtime.control.absolute_expires_at == before
    assert runtime.control.model_allowed
    with pytest.raises(PermissionError, match="protected path"):
        await runtime._authorize_operation("write_file", {"path": path})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "protection", ["mode", "deny_write", "protected_paths", "protected_parent"]
)
async def test_controlled_package_write_keeps_declared_denials(runtime_package, protection):
    runtime, test, _ = runtime_package
    policy = runtime.policy
    runtime.policy = replace(
        policy,
        **(
            {"mode": "read-only"}
            if protection == "mode"
            else {"protected_paths": (".koder",)}
            if protection == "protected_parent"
            else {protection: (".koder/capabilities",)}
        ),
    )
    path = str(test.workspace_path / "value.bin")
    runtime.control.phase = Phase.SEALING
    runtime.control._content_update_active = True
    token = runtime._operation_check.set(lambda: None)
    try:
        with pytest.raises(PermissionError):
            await runtime._authorize_operation("write_file", {"path": path}, package_id="tools")
        with pytest.raises(PermissionError, match="controlled content update"):
            await runtime._authorize_operation(
                "write_file", {"path": ".koder/config.yaml"}, package_id="tools"
            )
    finally:
        runtime._operation_check.reset(token)
        runtime.control._content_update_active = False
        runtime.control.phase = Phase.RUN
        runtime.policy = policy


@pytest.mark.asyncio
async def test_project_reconcile_cannot_clear_pending_package_intent(runtime_package):
    runtime, test, _ = runtime_package
    (runtime.origin / "sample.txt").write_text("host update")
    batch = await runtime.refresh_inputs(["sample.txt"])
    test.package.record["refresh_intents"] = {"value.bin": {}}
    await runtime.control.lock_network("input_refresh_unconfirmed")
    try:
        with pytest.raises(RuntimeError, match="unconfirmed writes"):
            await runtime.refresh_inputs(batch_id=batch["id"], reconcile=True)
        assert runtime.control.phase == Phase.LOCKED
    finally:
        test.package.record.pop("refresh_intents")


@pytest.mark.asyncio
async def test_close_after_confirmed_compute_stop_never_seals_the_closed_workspace(runtime_package):
    runtime, _, _ = runtime_package
    session = await runtime.workspace.start()
    root = session.state.manifest.root
    await runtime.workspace.aclose()
    from pathlib import Path

    assert not Path(root).exists()
    # Model the backend's confirmed-deletion receipt after the actual SDK close.
    runtime.workspace.emergency_result = StopResult("confirmed-deleted", "verified-sdk-close")
    seal = AsyncMock(side_effect=AssertionError("closed workspace must not execute seal commands"))
    runtime.backend_control = SimpleNamespace(
        seal=seal,
        closed_result=AsyncMock(return_value=runtime.workspace.emergency_result),
        aclose=AsyncMock(),
    )
    await runtime.aclose()
    await runtime.aclose()
    seal.assert_not_awaited()
    assert runtime.control.stop_result.status == "confirmed-deleted"
