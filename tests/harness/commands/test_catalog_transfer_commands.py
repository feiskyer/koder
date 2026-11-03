"""Public archived transfers with actual Unix SDK files and explicit node scopes.

The receiver uses the existing synthetic RUN control fixture; scope fixtures bind
the production permission/session/plan contexts, not a production native graph.
"""

from __future__ import annotations

import asyncio
import gc
from contextlib import contextmanager
from contextvars import copy_context
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness.agents.runtime_context import (
    agent_session_scope,
    get_runtime_agent_session,
)
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.execution_context import execution_directory
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.plan.mode import PlanModeService
from koder_agent.harness.sandbox.control import WorkspaceControl, workspace_authority_scope
from koder_agent.harness.sandbox.output_artifacts import OutputArtifactError
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxWorkspace
from koder_agent.harness.sandbox_settings import resolve_sandbox_settings
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from koder_agent.tools.plan_mode import plan_service_scope
from tests.harness.sandbox.test_artifact_catalog import PAYLOAD
from tests.harness.sandbox.test_artifact_catalog import archived as archived
from tests.harness.sandbox.test_output_artifacts import outputs as outputs
from tests.harness.sandbox.test_output_artifacts import receiving as receiving
from tests.harness.sandbox.test_sdk_binding import binding as binding

TRANSFER_ID = "a" * 32


@pytest_asyncio.fixture
async def catalog_transfer(archived, receiving, tmp_path, monkeypatch):
    async with asyncio.timeout(3):
        while archived.runtime_ref() is not None or archived.owner_ref() is not None:
            gc.collect()
            await asyncio.sleep(0.01)
    history = EnhancedSQLiteSession(archived.session_id, db_path=tmp_path / "source-history.db")
    source = ManagedSandbox(
        origin=archived.origin,
        history=history,
        data_root=archived.data_root,
        allowed_tools=[SimpleNamespace(name="read_file")],
        state=resolve_sandbox_settings(
            archived.origin,
            overrides={"enabled": True, "version": 1, "backend": "unix-local"},
        ),
    )
    assert source.control is source.files is source.workspace is None
    target = receiving.runtime
    target.control = receiving.owner
    target._output_artifacts = receiving.store
    receiving.store.authorize = partial(target._authorize_output_artifact, receiving.owner)
    session = await target.workspace.start()
    before_source = (archived.data_root / "state.json").read_bytes()
    calls, scopes = [], {}
    source_plan, target_plan = PlanModeService(), PlanModeService()
    permission = PermissionService.default(
        workspace_root=source.origin,
        mode=PermissionMode.BYPASS,
        store=PermissionStore(tmp_path / "source-permissions.json"),
    )
    target_permission = PermissionService.default(
        workspace_root=target.origin,
        mode=PermissionMode.BYPASS,
        store=PermissionStore(tmp_path / "target-permissions.json"),
    )

    async def approve(tool, details, decision):
        selected = source if tool != "sandbox_artifact_receive" else target
        assert get_runtime_agent_session() is selected.history
        assert scopes["source"].run(get_runtime_agent_session) is source.history
        calls.append((tool, deepcopy(details)))
        return True

    case = SimpleNamespace(
        archived=archived,
        source=source,
        target=target,
        session=session,
        source_plan=source_plan,
        target_plan=target_plan,
        permission=permission,
        calls=calls,
        scopes=scopes,
        approve=approve,
        source_denied={"write_file": "source-only write denial"},
    )

    @contextmanager
    def scope(runtime, permissions, plan, key):
        token = set_tool_permission_context(
            permissions,
            approver=case.approve,
            denied_tools=case.source_denied if runtime is source else {},
        )
        try:
            with (
                agent_session_scope(runtime.history),
                workspace_authority_scope(runtime),
                execution_directory(runtime.origin),
                plan_service_scope(plan),
            ):
                scopes[key] = copy_context()
                yield
        finally:
            reset_tool_permission_context(token)

    case.scheduler = SimpleNamespace(
        sandbox=source,
        composition=SimpleNamespace(
            nodes={
                "source": SimpleNamespace(
                    sandbox=source,
                    scope=partial(scope, source, permission, source_plan, "source"),
                ),
                "target": SimpleNamespace(
                    sandbox=target,
                    scope=partial(scope, target, target_permission, target_plan, "target"),
                ),
            },
            pending_run=None,
        ),
        agent_definition=None,
        settings_origin=None,
        session=history,
        tools=[SimpleNamespace(name="read_file")],
        permission_service=permission,
        approver=approve,
    )
    case.handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    case.command = [
        "node",
        "source",
        "artifacts",
        "--generation",
        archived.record["identity"]["generation"],
        "transfer",
        archived.record["id"],
        "--to",
        "target",
        "--transfer-id",
        TRANSFER_ID,
    ]

    def forbidden(*args, **kwargs):
        raise AssertionError("archived transfer must not prepare or recreate source compute")

    monkeypatch.setattr(source, "prepare", AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(ManagedSandbox, "from_settings", AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(WorkspaceControl, "__init__", Mock(side_effect=forbidden))
    monkeypatch.setattr(SandboxWorkspace, "start", AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(target.workspace, "start", AsyncMock(return_value=session))
    try:
        yield case
    finally:
        source.prepare.assert_not_awaited()
        assert source.control is source.files is source.workspace is None
        assert (archived.data_root / "state.json").read_bytes() == before_source
        target.control = None
        await source.aclose()
        history.close()


@pytest.mark.asyncio
async def test_catalog_cli_transfers_and_reuses_real_bytes_with_source_plan(
    catalog_transfer, monkeypatch
):
    from koder_agent.harness.commands import sandbox_control

    case = catalog_transfer
    load = sandbox_control.load_archived_artifact_catalog

    async def load_in_source_scope(**options):
        assert get_runtime_agent_session() is case.source.history
        return await load(**options)

    monkeypatch.setattr(sandbox_control, "load_archived_artifact_catalog", load_in_source_scope)
    case.source_plan.enter_plan_mode()
    budget = case.target.prepared.input_budget
    before = budget.summary()
    response = await case.handler._execute_sandbox(case.scheduler, case.command)
    assert "status: complete" in response
    (record,) = case.target.files.content.output_imports
    assert record["source"] == {
        "id": case.archived.record["id"],
        "identity": case.archived.record["identity"],
    }
    assert record["receiver"] == {"node": case.target.node_id, "purpose": "workspace input"}
    assert (
        await case.session.read_bounded(Path(record["path"]), max_bytes=len(PAYLOAD) + 1) == PAYLOAD
    )
    assert budget.summary() == {
        **before,
        "bytes": before["bytes"] + len(PAYLOAD),
        "staging_bytes": before["staging_bytes"] + len(PAYLOAD),
        "files": before["files"] + 1,
        "entries": before["entries"] + 2,
    }
    charged = budget.summary()
    assert [tool for tool, _ in case.calls] == [
        "sandbox_artifact_transfer",
        "sandbox_artifact_receive",
        "sandbox_artifact_read_saved",
    ]
    transfer_details = case.calls[0][1]
    assert transfer_details["id"] == TRANSFER_ID
    assert transfer_details["source"] == record["source"]
    assert transfer_details["source_path"] == str(case.source.origin / "report.bin")
    assert case.calls[2][1]["id"] == case.archived.record["id"]
    assert await case.handler._execute_sandbox(case.scheduler, case.command) == response
    assert budget.summary() == charged
    assert case.target.files.content.output_imports == [record]
    for context in case.scopes.values():
        assert context.run(get_runtime_agent_session) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["main_target", "remembered_source"])
async def test_catalog_cli_main_workspace_selection(catalog_transfer, monkeypatch, selection):
    case = catalog_transfer
    if selection == "main_target":
        case.scheduler.sandbox = case.target
        command = ["main" if arg == "target" else arg for arg in case.command]
        result = await case.handler._execute_sandbox(case.scheduler, command)
    else:
        case.scheduler.sandbox = None
        monkeypatch.chdir(case.source.origin)
        monkeypatch.setattr(
            "koder_agent.harness.sandbox.profile.remembered_workspace",
            lambda origin, session_id: case.archived.data_root,
        )
        monkeypatch.setattr(
            "koder_agent.harness.commands.interactive.resolve_sandbox_settings",
            lambda *args, **kwargs: SimpleNamespace(policy=case.source.policy),
        )
        with case.scheduler.composition.nodes["source"].scope():
            result = await case.handler._execute_sandbox(case.scheduler, case.command[2:])
    assert "status: complete" in result
    (record,) = case.target.files.content.output_imports
    assert (
        await case.session.read_bounded(Path(record["path"]), max_bytes=len(PAYLOAD) + 1) == PAYLOAD
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke_at", ["saved_read", "staged_write"])
async def test_catalog_cli_rechecks_transfer_rule_before_writing_and_rename(
    catalog_transfer, monkeypatch, revoke_at
):
    case = catalog_transfer
    before = case.target.prepared.input_budget.summary()

    def revoke():
        case.permission.add_rule("sandbox_artifact_transfer", "deny", TRANSFER_ID)

    approve = case.approve

    async def approve_and_revoke(tool, details, decision):
        result = await approve(tool, details, decision)
        if tool == "sandbox_artifact_read_saved":
            revoke()
        return result

    write = case.session.write

    async def write_and_revoke(*args, **kwargs):
        await write(*args, **kwargs)
        revoke()

    if revoke_at == "saved_read":
        case.approve = approve_and_revoke
    else:
        monkeypatch.setattr(case.session, "write", write_and_revoke)
    with pytest.raises(OutputArtifactError):
        await case.handler._execute_sandbox(case.scheduler, case.command)
    assert [tool for tool, _ in case.calls] == [
        "sandbox_artifact_transfer",
        "sandbox_artifact_receive",
        "sandbox_artifact_read_saved",
    ]
    assert case.target.files.content.output_imports[0]["status"] == "failed"
    assert case.target.prepared.input_budget.summary() == before
    assert await case.target.files._read_bytes(f"inputs/artifacts/{TRANSFER_ID}/payload") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["transfer", "read_saved"])
@pytest.mark.parametrize("when", ["before", "during"])
async def test_catalog_cli_source_rule_denials_cannot_be_approved(
    catalog_transfer, operation, when
):
    case = catalog_transfer
    tool = f"sandbox_artifact_{operation}"
    identifier = TRANSFER_ID if operation == "transfer" else case.archived.record["id"]
    before = case.target.prepared.input_budget.summary()

    async def approve(name, details, decision):
        case.calls.append((name, deepcopy(details)))
        if name == tool:
            case.permission.add_rule(tool, "deny", identifier)
        return True

    case.approve = approve
    if when == "before":
        case.permission.add_rule(tool, "deny", identifier)
    with pytest.raises(PermissionError if operation == "transfer" else OutputArtifactError):
        await case.handler._execute_sandbox(case.scheduler, case.command)
    assert [name for name, _ in case.calls].count(tool) == (when == "during")
    assert case.target.files.content.output_imports == []
    assert case.target.prepared.input_budget.summary() == before
    assert await case.target.files._read_bytes(f"inputs/artifacts/{TRANSFER_ID}/payload") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["source_path", "source_tool", "permission_plan", "target"])
async def test_catalog_cli_current_authority_blocks_publication(catalog_transfer, boundary):
    case = catalog_transfer
    before = case.target.prepared.input_budget.summary()
    if boundary == "source_path":
        case.source.policy = replace(case.source.policy, deny_read=("report.bin",))
    elif boundary == "source_tool":
        case.source_denied["sandbox_artifact_transfer"] = "source transfer denied"
    elif boundary == "permission_plan":
        case.permission.mode = PermissionMode.PLAN
    else:
        case.target_plan.enter_plan_mode()
    with pytest.raises(PermissionError):
        await case.handler._execute_sandbox(case.scheduler, case.command)
    assert case.target.files.content.output_imports == []
    assert case.target.prepared.input_budget.summary() == before
    assert await case.target.files._read_bytes(f"inputs/artifacts/{TRANSFER_ID}/payload") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [{"enabled": False}, {"enabled": True}])
async def test_catalog_cli_requires_current_v1_source_policy(catalog_transfer, config):
    case = catalog_transfer
    case.source.policy = SandboxPolicy.from_config(config)
    result = await case.handler._execute_sandbox(case.scheduler, case.command)
    assert "prepared version 1 workspace" in result
    assert case.calls == []
    assert case.target.files.content.output_imports == []


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["unknown_source", "pending_run", "unprepared_target"])
async def test_catalog_cli_does_not_create_missing_or_paused_workspaces(catalog_transfer, blocked):
    case = catalog_transfer
    command = list(case.command)
    if blocked == "unknown_source":
        command[1] = "unknown"
        expected = "Unknown native agent node"
    elif blocked == "pending_run":
        case.scheduler.composition.pending_run = object()
        expected = "Finish the paused native SDK run"
    else:
        case.target.control = None
        expected = "prepared RUN version 1 target"
    assert expected in await case.handler._execute_sandbox(case.scheduler, command)
    assert case.calls == []
    assert case.target.files.content.output_imports == []
