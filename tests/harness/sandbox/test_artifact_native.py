"""Artifact CLI integration through production native scopes and Unix SDK I/O.

Unix has no production v1 control adapter. The test adapter below replaces only
physical backend controls; these tests do not establish OS or cloud isolation.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from contextvars import copy_context
from copy import deepcopy
from pathlib import Path

import pytest
from agents.testing import ScriptedModel

from koder_agent.core.queued_input import ApprovalBroker
from koder_agent.core.scheduler import AgentScheduler
from koder_agent.harness.agents.definitions import AgentDefinitionsResult, parse_agent_from_json
from koder_agent.harness.agents.runtime_context import get_runtime_agent_session
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.execution_context import get_execution_cwd
from koder_agent.harness.sandbox.backend_control import BackendControl, BackendExecutionIdentity
from koder_agent.harness.sandbox.cleanup import delete_sdk_session
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    Phase,
    StopResult,
    current_workspace_owner,
)
from koder_agent.harness.sandbox.enforcement import PolicyEnforcement, sandbox_policy_digest
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_run_state import patch_provider
from tests.harness.sandbox.test_sdk_binding import binding as binding

SOURCE = "root/source"
TARGET = "root/source/send_to_target/target"
PAYLOAD = b"native saved content\n"
TRANSFER_ID = "a" * 32
DENIED_ID = "b" * 32


class _UnixTestControl:
    """No process isolation: real Unix SDK creation, file I/O, and deletion only."""

    execution_identity = BackendExecutionIdentity()

    def __init__(self, plan):
        self.plan = plan
        self.owner = ""
        self.allocation_started = False
        self.workload_environment = {}

    @property
    def client_environment(self):
        return {}

    def bind_control(self, control):
        self.owner = control.identity.generation

    def check_required_capabilities(self, *, workspace_stdio=False):
        assert not workspace_stdio

    def configure(self, client, options, manifest):
        self.allocation_started = True
        return client, options

    async def prepare_recovery(self, record, *, data_root, allocations):
        raise AssertionError("these tests create fresh SDK workspaces")

    def allocation_identity(self):
        return {}

    def allocation_context_hint(self):
        return {}

    async def allocation_context(self):
        return {}

    async def control_updated(self, record):
        assert record["identity"]["generation"] == self.owner

    async def verify(self, workspace):
        await workspace.start()
        return (PolicyEnforcement("test Unix backend", "unenforced", "no OS isolation"),)

    async def seal(self, workspace):
        await workspace.start()

    async def apply_limits(self, new_plan):
        self.plan = new_plan

    async def command_running(self, workspace, process_id):
        raise AssertionError("these tests do not launch workload processes")

    async def closed_result(self, workspace):
        deletion = workspace._delete_task
        assert deletion is not None and deletion.done()
        deletion.result()
        return StopResult("confirmed-deleted", "test-unix-sdk-files-deleted")

    async def terminate(self, client, session):
        if session is not None:
            await delete_sdk_session(client, session, context_entered=False)
        return StopResult("confirmed-deleted", "test-unix-sdk-files-deleted")

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        return StopResult("unconfirmed", "test-unix-has-no-owner-process-control")

    async def aclose(self):
        pass


class _Approvals:
    def __init__(self):
        self.broker = ApprovalBroker()
        self.broker.activate()
        self.calls = []

    def subagent_channel(self):
        return self.broker

    async def __call__(self, tool, arguments, decision, *, requester=None):
        self.calls.append(
            {
                "tool": tool,
                "arguments": deepcopy(arguments),
                "owner": current_workspace_owner(),
                "session": get_runtime_agent_session(),
                "cwd": get_execution_cwd(),
                "requester": requester,
            }
        )
        return True


def _definitions(*, delegate_write):
    def sandbox(filename, content):
        return {
            "version": 1,
            "enabled": True,
            "backend": "unix-local",
            "network": {"mode": "disabled", "transport": "host_tools"},
            "importProject": False,
            "manifest": {"entries": {filename: {"type": "file", "content": content}}},
        }

    source = parse_agent_from_json(
        "source",
        {
            "description": "artifact source",
            "prompt": "Use the managed output artifact CLI.",
            "tools": ["Read", "Agent(target)", *(["Write"] if delegate_write else [])],
            "sandbox": sandbox("source.txt", PAYLOAD.decode()),
            "agentTools": {"send_to_target": "target"},
        },
    )
    target = parse_agent_from_json(
        "target",
        {
            "description": "artifact receiver",
            "prompt": "Keep received inputs in this workspace.",
            "tools": ["Read", "Write"],
            "sandbox": sandbox("keep.txt", "target original\n"),
        },
    )
    return AgentDefinitionsResult([source, target], [source, target])


@asynccontextmanager
async def _native_pair(binding, monkeypatch, *, delegate_write=True, approvals=None):
    def backend_plan(policy, state, *, prepared_plan=None):
        assert state.backend == "unix-local"
        plan = prepared_plan or ExecutionPlan(
            state.backend, sandbox_policy_digest(policy), policy.enhancement, "HostToolsOnly"
        )
        adapter = _UnixTestControl(plan)
        assert isinstance(adapter, BackendControl)
        return plan, adapter

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.backend_control.prepare_backend_plan", backend_plan
    )
    patch_provider(monkeypatch, lambda **_: ScriptedModel([]))
    available = _definitions(delegate_write=delegate_write)
    approvals = approvals or _Approvals()
    scheduler = AgentScheduler(
        session_id="native-artifact-transfer",
        project_root=binding.origin,
        agent_definition=available.active_agents[0],
        permission_service=binding.permissions,
        approver=approvals,
    )
    scheduler.agent_definitions = available
    token = set_tool_permission_context(binding.permissions, approver=approvals)
    try:
        await scheduler._ensure_agent_initialized()
        graph = scheduler.composition
        for key in (SOURCE, TARGET):
            node = graph.nodes[key]
            with node.scope():
                await node.sandbox.prepare()
                assert node.sandbox.control.phase == Phase.RUN
        approvals.calls.clear()
        yield scheduler, approvals
    finally:
        await scheduler.cleanup()
        reset_tool_permission_context(token)


def _host_files(origin):
    return {
        str(path.relative_to(origin)): path.read_bytes()
        for path in origin.rglob("*")
        if path.is_file()
    }


def _assert_scope(call, runtime, *, child):
    assert call["owner"] is runtime
    assert call["session"] is runtime.history
    assert call["cwd"] == runtime.origin
    requester = call["requester"]
    if child:
        assert requester.label == "target"
        assert requester.agent_id == runtime.history.session_id
        assert requester.owner
        assert requester.generation > 0
        assert not requester.background
    else:
        assert requester is None


@pytest.mark.asyncio
async def test_native_artifact_cli_transfers_saved_bytes_with_scoped_approvals_and_reuses_id(
    binding, monkeypatch
):
    async with _native_pair(binding, monkeypatch) as (scheduler, approvals):
        source = scheduler.composition.nodes[SOURCE].sandbox
        target = scheduler.composition.nodes[TARGET].sandbox
        handler = HarnessInteractiveCommandHandler(emit_console=False)
        before_host = _host_files(binding.origin)
        before_source_budget = deepcopy(source.prepared.input_budget.summary())
        before_target_budget = deepcopy(target.prepared.input_budget.summary())
        capture = await handler._execute_sandbox(
            scheduler, ["node", SOURCE, "artifacts", "capture", "source.txt", "--save"]
        )
        saved = source.files.content.outputs[0]
        assert saved["id"] in capture and saved["save_status"] == "saved"
        command = [
            "node",
            SOURCE,
            "artifacts",
            "transfer",
            saved["id"],
            "--to",
            TARGET,
            "--transfer-id",
            TRANSFER_ID,
        ]
        result = await handler._execute_sandbox(scheduler, command)
        assert "status: complete" in result
        receipt = deepcopy(target.files.content.output_imports[0])
        assert receipt["id"] == TRANSFER_ID
        assert receipt["source"] == {"id": saved["id"], "identity": saved["identity"]}
        assert receipt["identity"]["generation"] == target.control.identity.generation
        assert receipt["receiver"] == {"node": target.node_id, "purpose": "workspace input"}
        target_session = await target.workspace.start()
        assert (
            await target_session.read_bounded(Path(receipt["path"]), max_bytes=len(PAYLOAD) + 1)
            == PAYLOAD
        )
        assert await target.files._read_bytes("keep.txt") == b"target original\n"
        assert await target.files._read_bytes("source.txt") is None
        assert await source.files._read_bytes("keep.txt") is None
        assert source.prepared.input_budget.summary() == before_source_budget
        after_target_budget = target.prepared.input_budget.summary()
        assert after_target_budget == {
            **before_target_budget,
            "bytes": before_target_budget["bytes"] + len(PAYLOAD),
            "files": before_target_budget["files"] + 1,
            "entries": before_target_budget["entries"] + 2,
            "staging_bytes": before_target_budget["staging_bytes"] + len(PAYLOAD),
        }
        persisted = json.loads((target.data_root / "state.json").read_text())
        assert persisted["content"]["output_imports"] == [receipt]
        assert persisted["input_summary"] == after_target_budget
        first_calls = list(approvals.calls)
        assert await handler._execute_sandbox(scheduler, command) == result
        assert target.files.content.output_imports == [receipt]
        assert target.prepared.input_budget.summary() == after_target_budget
        assert _host_files(binding.origin) == before_host
        assert not source.files.content.exports and not target.files.content.exports
        operations = {call["tool"]: call for call in first_calls}
        for operation in ("capture", "save", "transfer", "read_saved"):
            _assert_scope(operations[f"sandbox_artifact_{operation}"], source, child=False)
        _assert_scope(operations["sandbox_artifact_receive"], target, child=True)


@pytest.mark.asyncio
async def test_native_artifact_cli_denies_write_not_delegated_by_source(binding, monkeypatch):
    async with _native_pair(binding, monkeypatch, delegate_write=False) as (scheduler, approvals):
        source = scheduler.composition.nodes[SOURCE].sandbox
        target = scheduler.composition.nodes[TARGET].sandbox
        handler = HarnessInteractiveCommandHandler(emit_console=False)
        assert "write_file" in target.allowed and "write_file" not in source.allowed
        before_host = _host_files(binding.origin)
        before_budget = deepcopy(target.prepared.input_budget.summary())
        await handler._execute_sandbox(
            scheduler, ["node", SOURCE, "artifacts", "capture", "source.txt", "--save"]
        )
        saved = source.files.content.outputs[0]
        with pytest.raises(PermissionError, match="write_file was not delegated"):
            await handler._execute_sandbox(
                scheduler,
                [
                    "node",
                    SOURCE,
                    "artifacts",
                    "transfer",
                    saved["id"],
                    "--to",
                    TARGET,
                    "--transfer-id",
                    DENIED_ID,
                ],
            )
        assert await target.files._read_bytes(f"inputs/artifacts/{DENIED_ID}/payload") is None
        assert target.files.content.output_imports == []
        assert target.prepared.input_budget.summary() == before_budget
        persisted = json.loads((target.data_root / "state.json").read_text())
        assert persisted["content"].get("output_imports", []) == []
        assert persisted["input_summary"] == before_budget
        assert _host_files(binding.origin) == before_host
        transfer = next(
            call for call in approvals.calls if call["tool"] == "sandbox_artifact_transfer"
        )
        _assert_scope(transfer, source, child=False)
        assert not any(call["tool"] == "sandbox_artifact_receive" for call in approvals.calls)


@pytest.mark.asyncio
async def test_cancelled_native_transfer_joins_source_read_and_retires_both_scopes(
    binding, monkeypatch
):
    class PausingApprovals(_Approvals):
        def __init__(self):
            super().__init__()
            self.read_started = asyncio.Event()
            self.read_finished = asyncio.Event()

        async def __call__(self, tool, arguments, decision, *, requester=None):
            result = await super().__call__(tool, arguments, decision, requester=requester)
            if tool in {"sandbox_artifact_receive", "sandbox_artifact_read_saved"}:
                self.calls[-1]["context"] = copy_context()
                self.calls[-1]["task"] = asyncio.current_task()
            if tool == "sandbox_artifact_read_saved":
                self.read_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    self.read_finished.set()
            return result

    approvals = PausingApprovals()
    async with _native_pair(binding, monkeypatch, approvals=approvals) as (scheduler, _):
        source = scheduler.composition.nodes[SOURCE].sandbox
        target = scheduler.composition.nodes[TARGET].sandbox
        handler = HarnessInteractiveCommandHandler(emit_console=False)
        await handler._execute_sandbox(
            scheduler, ["node", SOURCE, "artifacts", "capture", "source.txt", "--save"]
        )
        saved = source.files.content.outputs[0]
        before_budget = deepcopy(target.prepared.input_budget.summary())
        before_session = get_runtime_agent_session()
        before_owner = current_workspace_owner()
        pending = asyncio.create_task(
            handler._execute_sandbox(
                scheduler,
                [
                    "node",
                    SOURCE,
                    "artifacts",
                    "transfer",
                    saved["id"],
                    "--to",
                    TARGET,
                    "--transfer-id",
                    TRANSFER_ID,
                ],
            )
        )
        try:
            await asyncio.wait_for(approvals.read_started.wait(), timeout=5)
            calls = {call["tool"]: call for call in approvals.calls}
            reading = calls["sandbox_artifact_read_saved"]
            receiving = calls["sandbox_artifact_receive"]
            _assert_scope(reading, source, child=False)
            _assert_scope(receiving, target, child=True)
            assert reading["context"].run(get_runtime_agent_session) is source.history
            assert receiving["context"].run(get_runtime_agent_session) is target.history
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert approvals.read_finished.is_set()
            for call in (reading, receiving):
                assert call["task"].done() and call["task"].cancelled()
                assert call["context"].run(get_runtime_agent_session) is None
            assert get_runtime_agent_session() is before_session
            assert current_workspace_owner() is before_owner
            assert await target.files._read_bytes(f"inputs/artifacts/{TRANSFER_ID}/payload") is None
            assert target.files.content.output_imports == []
            assert target.prepared.input_budget.summary() == before_budget
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
