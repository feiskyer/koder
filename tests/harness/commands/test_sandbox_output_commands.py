"""Operator artifact commands preserve source and destination permission scopes."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.commands.sandbox_control import artifact_command, preservation_receipts
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.plan.mode import PlanModeService
from koder_agent.harness.sandbox.control import current_workspace_owner, workspace_authority_scope
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from koder_agent.tools.plan_mode import _get_plan_service, plan_service_scope
from koder_agent.tools.skill_context import skill_restriction_scope
from tests.harness.sandbox.test_output_artifacts import outputs as outputs
from tests.harness.sandbox.test_output_artifacts import receiving as receiving
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def operator(outputs):
    runtime = outputs.binding.runtime
    previous = runtime.control
    runtime.control = outputs.owner
    requests = []

    async def approve(tool, details, decision):
        requests.append((tool, deepcopy(details)))
        return True

    scheduler = SimpleNamespace(
        sandbox=runtime,
        composition=None,
        agent_definition=None,
        settings_origin=None,
        permission_service=PermissionService.default(
            workspace_root=runtime.origin, mode=PermissionMode.BYPASS
        ),
        approver=approve,
    )
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    try:
        yield SimpleNamespace(
            runtime=runtime, scheduler=scheduler, handler=handler, requests=requests
        )
    finally:
        runtime.control = previous


@pytest.mark.asyncio
async def test_operator_capture_and_save_uses_separate_content_consent(operator):
    result = await operator.handler._execute_sandbox(
        operator.scheduler, ["artifacts", "capture", "sample.txt", "--save"]
    )
    runtime = operator.runtime
    (record,) = runtime.files.content.outputs
    assert "independent save: saved" in result
    assert record["id"] in result and record["sha256"] in result
    assert str(runtime.data_root / "output-artifacts" / record["saved_location"]) in result
    assert (runtime.origin / "sample.txt").read_text() == "before\n"
    assert runtime.files.content.exports == []
    requests = {
        name: value for name, value in operator.requests if name.startswith("sandbox_artifact_")
    }
    assert set(requests) == {"sandbox_artifact_capture", "sandbox_artifact_save"}
    assert requests["sandbox_artifact_save"]["id"] == record["id"]
    assert requests["sandbox_artifact_save"]["destination"].endswith("/saved/" + record["id"])
    assert "before\\n" not in json.dumps(requests)
    listed = await operator.handler._execute_sandbox(operator.scheduler, ["artifacts", "list"])
    assert record["id"] in listed
    state = json.loads((runtime.data_root / "state.json").read_text())
    assert "artifact_saved: 1/1 independent save receipts" in preservation_receipts(state)
    assert "host_exported: none" in preservation_receipts(state)


@pytest.mark.asyncio
async def test_denied_source_does_not_request_output_transfer(operator):
    operator.runtime.allowed -= {"read_file"}
    with pytest.raises(PermissionError, match="not enabled"):
        await operator.handler._execute_sandbox(
            operator.scheduler, ["artifacts", "capture", "sample.txt", "--save"]
        )
    assert operator.requests == []
    assert operator.runtime.files.content.outputs == []


@pytest.mark.asyncio
async def test_rejected_save_preserves_captured_version_without_host_export(operator):
    async def deny_save(tool, details, decision):
        return tool != "sandbox_artifact_save"

    operator.scheduler.approver = deny_save
    with pytest.raises(PermissionError, match="save was not authorized"):
        await operator.handler._execute_sandbox(
            operator.scheduler, ["artifacts", "capture", "sample.txt", "--save"]
        )
    (record,) = operator.runtime.files.content.outputs
    assert record["status"] == "complete" and record["save_status"] == "unsaved"
    assert operator.runtime.files.content.exports == []


@pytest.mark.asyncio
async def test_closed_artifact_reconcile_preserves_workspace_status(operator):
    runtime = operator.runtime
    await operator.handler._execute_sandbox(
        operator.scheduler, ["artifacts", "capture", "sample.txt", "--save"]
    )
    (record,) = runtime.files.content.outputs
    await runtime.control.emergency_stop()
    runtime._closed = True
    path = runtime.data_root / "state.json"
    state = json.loads(path.read_text())
    state["status"] = "stopped"
    state["control"] = runtime.control.serialize()
    path.write_text(json.dumps(state))
    token = set_tool_permission_context(
        operator.scheduler.permission_service, approver=operator.scheduler.approver
    )
    try:
        assert await runtime.output_artifacts().read_saved(record["id"]) == b"before\n"
        await runtime.output_artifacts().reconcile(record["id"])
    finally:
        reset_tool_permission_context(token)
        runtime._closed = False
    after = json.loads(path.read_text())
    assert after["status"] == "stopped"
    assert after["sandbox_state"] == state["sandbox_state"]
    assert after["control"] == state["control"]


@pytest.mark.asyncio
async def test_unstarted_artifact_command_does_not_allocate_compute():
    assert "prepared version 1" in await artifact_command(None, ["capture", "a"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation,restriction",
    [("save", "path"), ("read_saved", "path"), ("save", "allowed"), ("save", "skill")],
)
async def test_active_artifact_rechecks_source_path_after_consent(operator, operation, restriction):
    runtime = operator.runtime
    capture = ["artifacts", "capture", "sample.txt"]
    if operation == "read_saved":
        capture.append("--save")
    await operator.handler._execute_sandbox(operator.scheduler, capture)
    (record,) = runtime.files.content.outputs
    before = deepcopy(record)

    with skill_restriction_scope() as skills:

        async def tighten_source(tool, *_):
            assert tool == "sandbox_artifact_" + operation
            if restriction == "path":
                runtime.policy = replace(runtime.policy, deny_read=("sample.txt",))
            elif restriction == "allowed":
                runtime.allowed = runtime.allowed - {"read_file"}
            else:
                skills.allowed_tools.add("glob_search")
            return True

        operator.scheduler.approver = tighten_source
        with pytest.raises(PermissionError):
            if operation == "save":
                await operator.handler._execute_sandbox(
                    operator.scheduler, ["artifacts", "save", record["id"]]
                )
            else:
                token = set_tool_permission_context(
                    operator.scheduler.permission_service, approver=tighten_source
                )
                try:
                    await runtime.output_artifacts().read_saved(record["id"])
                finally:
                    reset_tool_permission_context(token)
    assert record == before


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["capture", "save", "reconcile", "read_saved"])
async def test_active_artifact_rules_block_storage_even_with_an_approver(operator, operation):
    runtime = operator.runtime
    identifier = None
    if operation != "capture":
        await operator.handler._execute_sandbox(
            operator.scheduler, ["artifacts", "capture", "sample.txt", "--save"]
        )
        identifier = runtime.files.content.outputs[0]["id"]
    before = deepcopy(runtime.files.content.outputs)
    tool = "sandbox_artifact_" + operation
    permission = operator.scheduler.permission_service
    approvals = []

    async def approve(name, *_):
        approvals.append(name)
        permission.add_rule(tool, "deny", identifier)
        return True

    during = operation in {"save", "reconcile"}
    if not during:
        permission.add_rule(tool, "deny", "*")
    operator.scheduler.approver = approve
    with pytest.raises(PermissionError, match="Denied by rule"):
        if operation == "read_saved":
            token = set_tool_permission_context(permission, approver=approve)
            try:
                await runtime.output_artifacts().read_saved(identifier)
            finally:
                reset_tool_permission_context(token)
        else:
            await operator.handler._execute_sandbox(
                operator.scheduler, ["artifacts", operation, identifier or "sample.txt"]
            )
    assert approvals == ([tool] if during else [])
    assert runtime.files.content.outputs == before


@pytest_asyncio.fixture
async def transfer_operator(operator, receiving):
    source, target = operator.runtime, receiving.runtime
    previous = target.control
    target.control = receiving.owner
    source_plan, target_plan = PlanModeService(), PlanModeService()
    observations = []

    async def approve(tool, details, decision):
        observations.append(
            (tool, deepcopy(details), current_workspace_owner(), _get_plan_service())
        )
        return True

    @contextmanager
    def scope(runtime, plan, denied):
        token = set_tool_permission_context(
            operator.scheduler.permission_service, approver=approve, denied_tools=denied
        )
        try:
            with workspace_authority_scope(runtime), plan_service_scope(plan):
                yield
        finally:
            reset_tool_permission_context(token)

    source_node = SimpleNamespace(
        sandbox=source,
        scope=lambda: scope(source, source_plan, {"write_file": "source cannot receive files"}),
    )
    target_node = SimpleNamespace(
        sandbox=target,
        scope=lambda: scope(target, target_plan, {"read_file": "target cannot read source files"}),
    )
    operator.scheduler.composition = SimpleNamespace(
        nodes={"root/source": source_node, "root/target": target_node}, pending_run=None
    )
    await operator.handler._execute_sandbox(
        operator.scheduler, ["artifacts", "capture", "sample.txt", "--save"]
    )
    (record,) = source.files.content.outputs
    source_plan.enter_plan_mode()
    args = [
        "node",
        "root/source",
        "artifacts",
        "transfer",
        record["id"],
        "--to",
        "root/target",
        "--transfer-id",
        "c" * 32,
    ]
    try:
        yield SimpleNamespace(
            operator=operator,
            target=target,
            source=source,
            record=record,
            args=args,
            source_plan=source_plan,
            target_plan=target_plan,
            observations=observations,
        )
    finally:
        target.control = previous


@pytest.mark.asyncio
async def test_transfer_command_keeps_source_and_target_scopes_and_reuses_receipt(
    transfer_operator,
):
    case = transfer_operator
    before = case.target.prepared.input_budget.summary()
    result = await case.operator.handler._execute_sandbox(case.operator.scheduler, case.args)
    (receipt,) = case.target.files.content.output_imports
    assert receipt["status"] == "complete" and receipt["id"] in result and receipt["path"] in result
    assert receipt["source"]["id"] == case.record["id"]
    assert receipt["receiver"] == {
        "node": case.target.control.identity.node_id,
        "purpose": "workspace input",
    }
    session = await case.target.workspace.start()
    assert await session.read_bounded(Path(receipt["path"]), max_bytes=20) == b"before\n"
    assert (case.target.origin / "keep.txt").read_text() == "receiver original"
    charged = case.target.prepared.input_budget.summary()
    assert charged["bytes"] == before["bytes"] + len(b"before\n")
    assert case.observations and all(
        (runtime is case.target and plan is case.target_plan)
        if name == "sandbox_artifact_receive"
        else (runtime is case.source and plan is case.source_plan)
        for name, _, runtime, plan in case.observations
    )
    assert {name for name, *_ in case.observations} == {
        "sandbox_artifact_transfer",
        "sandbox_artifact_receive",
        "sandbox_artifact_read_saved",
    }
    await case.operator.handler._execute_sandbox(case.operator.scheduler, case.args)
    assert case.target.prepared.input_budget.summary() == charged
    persisted = json.loads((case.target.data_root / "state.json").read_text())
    assert persisted["content"]["output_imports"] == [receipt]


@pytest.mark.asyncio
async def test_transfer_command_target_plan_denies_before_receipt_or_input(transfer_operator):
    case = transfer_operator
    case.target_plan.enter_plan_mode()
    before = case.target.prepared.input_budget.summary()
    with pytest.raises(PermissionError, match="plan mode"):
        await case.operator.handler._execute_sandbox(case.operator.scheduler, case.args)
    assert case.target.files.content.output_imports == []
    assert case.target.prepared.input_budget.summary() == before
    assert [name for name, *_ in case.observations] == ["sandbox_artifact_transfer"]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["transfer", "receive"])
async def test_transfer_rule_denial_prevents_receiving_bytes(transfer_operator, operation):
    case = transfer_operator
    before = case.target.prepared.input_budget.summary()
    case.operator.scheduler.permission_service.add_rule(
        "sandbox_artifact_" + operation, "deny", "*"
    )
    with pytest.raises(PermissionError, match="Denied by rule"):
        await case.operator.handler._execute_sandbox(case.operator.scheduler, case.args)
    assert case.target.files.content.output_imports == []
    assert case.target.prepared.input_budget.summary() == before
    assert all(name != "sandbox_artifact_" + operation for name, *_ in case.observations)


@pytest.mark.asyncio
async def test_transfer_command_never_falls_back_for_unknown_target_or_pending_run(
    transfer_operator,
):
    case = transfer_operator
    unknown = list(case.args)
    unknown[6] = "unknown-node"
    result = await case.operator.handler._execute_sandbox(case.operator.scheduler, unknown)
    assert "unknown" in result.lower()
    case.operator.scheduler.composition.pending_run = object()
    result = await case.operator.handler._execute_sandbox(case.operator.scheduler, case.args)
    assert "pending" in result.lower() or "paused" in result.lower()
    assert not case.observations
    assert not case.source.files.content.output_imports
    assert not case.target.files.content.output_imports


@pytest.mark.asyncio
async def test_cancelled_transfer_joins_its_scoped_source_read(transfer_operator, monkeypatch):
    case = transfer_operator
    entered, settled = asyncio.Event(), asyncio.Event()
    before = case.target.prepared.input_budget.summary()

    async def read(identifier):
        assert current_workspace_owner() is case.source
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            settled.set()

    monkeypatch.setattr(case.source.output_artifacts(), "read_saved", read)
    task = asyncio.create_task(
        case.operator.handler._execute_sandbox(case.operator.scheduler, case.args)
    )
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert settled.is_set()
    assert case.target.prepared.input_budget.summary() == before
    assert case.target.files.content.output_imports == []


@pytest.mark.asyncio
@pytest.mark.parametrize("revocation", ["epoch", "transfer_rule", "source_path"])
async def test_source_revoked_during_staging_does_not_publish_or_lose_budget(
    transfer_operator, monkeypatch, revocation
):
    from koder_agent.harness.sandbox.output_artifacts import OutputArtifactError

    case = transfer_operator
    session = await case.target.workspace.start()
    write, execute = session.write, session.exec
    published = []
    before = case.target.prepared.input_budget.summary()

    async def revoke_after_write(*args, **kwargs):
        await write(*args, **kwargs)
        if revocation == "epoch":
            await case.source.control.lock_network("source revoked during staging")
        elif revocation == "transfer_rule":
            case.operator.scheduler.permission_service.add_rule(
                "sandbox_artifact_transfer", "deny", "c" * 32
            )
        else:
            case.source.policy = replace(case.source.policy, deny_read=("sample.txt",))

    async def observe_exec(*args, **kwargs):
        if "koder-output-input" in args:
            published.append(args)
        return await execute(*args, **kwargs)

    monkeypatch.setattr(session, "write", revoke_after_write)
    monkeypatch.setattr(session, "exec", observe_exec)
    with pytest.raises(OutputArtifactError):
        await case.operator.handler._execute_sandbox(case.operator.scheduler, case.args)
    assert not published
    assert case.target.prepared.input_budget.summary() == before
    assert case.target.files.content.output_imports[0]["status"] == "failed"
    for name in ("c" * 32, ".loading-" + "c" * 32):
        path = Path(session.state.manifest.root) / "inputs/artifacts" / name
        assert (await session.exec("test", "!", "-e", str(path), shell=False)).exit_code == 0
