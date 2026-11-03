import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.commands.sandbox_control import archived_artifact_command
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.plan.mode import PlanModeService
from koder_agent.harness.sandbox.control import SandboxControlRuntime, WorkspaceControl
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxWorkspace
from koder_agent.tools.permission_context import (
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
)
from koder_agent.tools.plan_mode import plan_service_scope
from koder_agent.tools.skill_context import skill_restriction_scope
from tests.harness.sandbox.test_artifact_catalog import PAYLOAD
from tests.harness.sandbox.test_artifact_catalog import archived as archived


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False}], indirect=True)
@pytest.mark.parametrize("operation", ["save", "reconcile"])
@pytest.mark.parametrize("when", ["before", "during"])
async def test_configured_archive_deny_cannot_be_overridden_by_consent(
    archive_operator, operation, when
):
    case = archive_operator
    tool = f"sandbox_artifact_{operation}"
    identifier = case.archived.record["id"]
    permission = case.scheduler.permission_service
    before = (case.archived.data_root / "state.json").read_bytes()
    approvals = []

    async def approve(*args):
        approvals.append(args[0])
        permission.add_rule(tool, "deny", identifier)
        return True

    if when == "before":
        permission.add_rule(tool, "deny", "*")
    case.scheduler.approver = approve
    with pytest.raises(PermissionError, match="Denied by rule"):
        await case.handler._execute_sandbox(case.scheduler, ["artifacts", operation, identifier])
    assert approvals == ([] if when == "before" else [tool])
    assert (case.archived.data_root / "state.json").read_bytes() == before
    assert (
        case.archived.data_root / "output-artifacts/candidates" / identifier
    ).read_bytes() == PAYLOAD


@pytest.mark.asyncio
async def test_archived_cli_shows_verified_location_without_compute(archived, monkeypatch):
    start = AsyncMock(side_effect=AssertionError("must not start compute"))
    monkeypatch.setattr(SandboxWorkspace, "start", start)
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.profile.remembered_workspace", lambda *args: archived.data_root
    )
    scheduler = SimpleNamespace(
        sandbox=None,
        composition=None,
        agent_definition=None,
        settings_origin=None,
        session=SimpleNamespace(session_id=archived.session_id),
        tools=[SimpleNamespace(name="read_file")],
        permission_service=PermissionService.default(
            workspace_root=archived.origin, mode=PermissionMode.BYPASS
        ),
        approver=None,
        get_agent_service=Mock(side_effect=AssertionError("read must not initialize services")),
    )
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    before = (archived.data_root / "state.json").read_bytes()
    listed = await handler._execute_sandbox(scheduler, ["artifacts", "list"])
    shown = await handler._execute_sandbox(scheduler, ["artifacts", "show", archived.record["id"]])
    assert "Saved output artifacts" in listed
    assert archived.record["id"] in listed and archived.record["sha256"] in shown
    assert str(archived.data_root / "output-artifacts/saved" / archived.record["id"]) in shown
    assert (archived.data_root / "state.json").read_bytes() == before
    start.assert_not_awaited()
    scheduler.get_agent_service.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["tool", "source"])
async def test_archived_cli_keeps_current_source_and_tool_restrictions(archived, denial):
    policy = SandboxPolicy.from_config(
        {"enabled": True, "denyRead": ["report.bin"] if denial == "source" else []}
    )
    service = PermissionService.default(workspace_root=archived.origin, mode=PermissionMode.BYPASS)
    token = set_tool_permission_context(service)
    try:
        with pytest.raises(PermissionError):
            await archived_artifact_command(
                data_root=archived.data_root,
                origin=archived.origin,
                session_id=archived.session_id,
                node_id="main",
                policy=policy,
                allowed_tools={"read_file"} if denial == "source" else set(),
                args=["show", archived.record["id"]],
            )
    finally:
        reset_tool_permission_context(token)


@pytest_asyncio.fixture
async def archive_operator(archived, tmp_path, monkeypatch):
    policy = SandboxPolicy.from_config({"enabled": True, "version": 1, "backend": "docker"})
    runtime = SandboxControlRuntime(audit_path=tmp_path / "current-audit.sqlite")
    permission = PermissionService.default(
        workspace_root=archived.origin, mode=PermissionMode.BYPASS
    )
    service = AgentService(
        output_root=tmp_path / "agents", permission_service=permission, sandbox_runtime=runtime
    )
    selected = getattr(archived, "closed_runtime", None)
    if selected is not None:
        # The capture/close used the real Unix SDK; v1 here is current operator policy.
        selected.policy = policy
        selected.control_runtime = runtime
    requests = []

    async def approve(tool, details, decision):
        requests.append((tool, deepcopy(details)))
        return True

    scheduler = SimpleNamespace(
        sandbox=selected,
        composition=None,
        agent_definition=None,
        settings_origin=None,
        session=SimpleNamespace(session_id=archived.session_id),
        tools=[SimpleNamespace(name="read_file")],
        permission_service=permission,
        approver=approve,
        get_agent_service=Mock(return_value=service),
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.profile.remembered_workspace", lambda *args: archived.data_root
    )
    monkeypatch.setattr(
        "koder_agent.harness.commands.interactive.resolve_sandbox_settings",
        lambda *args, **kwargs: SimpleNamespace(policy=policy),
    )
    try:
        yield SimpleNamespace(
            archived=archived,
            runtime=runtime,
            scheduler=scheduler,
            requests=requests,
            handler=HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler),
        )
    finally:
        await service.aclose()
        await runtime.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "archived", [{"save": False}, {"save": False, "retain_runtime": True}], indirect=True
)
async def test_archived_cli_saves_and_reconciles_closed_sdk_candidate_without_compute(
    archive_operator, monkeypatch
):
    case = archive_operator
    archived = case.archived
    factory = AsyncMock(side_effect=AssertionError("archive must not construct compute"))
    start = AsyncMock(side_effect=AssertionError("archive must not start compute"))
    owner = Mock(side_effect=AssertionError("archive must not reconstruct control"))
    monkeypatch.setattr(ManagedSandbox, "from_settings", factory)
    monkeypatch.setattr(SandboxWorkspace, "start", start)
    monkeypatch.setattr(WorkspaceControl, "__init__", owner)
    before = json.loads((archived.data_root / "state.json").read_text())
    prefix = ["artifacts", "--generation", archived.record["identity"]["generation"]]
    saved = await case.handler._execute_sandbox(
        case.scheduler, [*prefix, "save", archived.record["id"]]
    )
    shown = await case.handler._execute_sandbox(
        case.scheduler, [*prefix, "show", archived.record["id"]]
    )
    reconciled = await case.handler._execute_sandbox(
        case.scheduler, [*prefix, "reconcile", archived.record["id"]]
    )
    destination = archived.data_root / "output-artifacts/saved" / archived.record["id"]
    for text in (saved, shown, reconciled):
        assert "independent save: saved" in text
        assert str(destination) in text and archived.record["sha256"] in text
    assert destination.read_bytes() == PAYLOAD
    assert (archived.origin / "report.bin").read_bytes() == PAYLOAD
    after = json.loads((archived.data_root / "state.json").read_text())
    (record,) = after["content"].pop("outputs")
    before["content"].pop("outputs")
    assert after == before
    assert record["save_status"] == "saved"
    assert record["identity"] == archived.record["identity"]
    assert record["expires_at"] == archived.record["expires_at"]
    assert [name for name, _ in case.requests] == [
        "sandbox_artifact_save",
        "sandbox_artifact_reconcile",
    ]
    for _, details in case.requests:
        assert details["id"] == record["id"]
        assert details["sha256"] == record["sha256"]
        assert details["destination"] == str(destination)
    assert case.runtime._audit is not None
    if case.scheduler.sandbox is None:
        assert case.scheduler.get_agent_service.call_count == 2
    else:
        assert case.scheduler.sandbox.closed
        assert case.scheduler.sandbox.control is not None
        assert case.scheduler.sandbox.files is not None
        case.scheduler.get_agent_service.assert_not_called()
    factory.assert_not_awaited()
    start.assert_not_awaited()
    owner.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False}], indirect=True)
@pytest.mark.parametrize("operation", ["save", "reconcile"])
async def test_archived_cli_rejected_storage_consent_preserves_candidate_and_record(
    archive_operator, operation
):
    case = archive_operator
    case.scheduler.approver = AsyncMock(return_value=False)
    root = case.archived.data_root
    before = (root / "state.json").read_bytes()
    blobs = {
        path: path.read_bytes() for path in (root / "output-artifacts").rglob("*") if path.is_file()
    }
    with pytest.raises(PermissionError, match="was not authorized"):
        await case.handler._execute_sandbox(
            case.scheduler, ["artifacts", operation, case.archived.record["id"]]
        )
    assert (root / "state.json").read_bytes() == before
    assert {
        path: path.read_bytes() for path in (root / "output-artifacts").rglob("*") if path.is_file()
    } == blobs


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False}], indirect=True)
@pytest.mark.parametrize("config", [{"enabled": False}, {"enabled": True}])
async def test_archived_cli_storage_requires_current_v1_policy(
    archive_operator, config, monkeypatch
):
    case = archive_operator
    policy = SandboxPolicy.from_config(config)
    monkeypatch.setattr(
        "koder_agent.harness.commands.interactive.resolve_sandbox_settings",
        lambda *args, **kwargs: SimpleNamespace(policy=policy),
    )
    before = (case.archived.data_root / "state.json").read_bytes()
    result = await case.handler._execute_sandbox(
        case.scheduler, ["artifacts", "save", case.archived.record["id"]]
    )
    assert "mutation needs an active workspace" in result
    assert (case.archived.data_root / "state.json").read_bytes() == before
    assert case.runtime._audit is None
    case.scheduler.get_agent_service.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False, "retain_runtime": True}], indirect=True)
@pytest.mark.parametrize("restriction", ["source", "plan", "denied_tool", "permission", "skill"])
@pytest.mark.parametrize("during_approval", [False, True])
async def test_archived_cli_rechecks_current_restrictions_before_saving(
    archive_operator, restriction, during_approval
):
    case = archive_operator
    before = (case.archived.data_root / "state.json").read_bytes()
    plan = PlanModeService()
    with plan_service_scope(plan), skill_restriction_scope() as restrictions:

        def restrict():
            if restriction == "source":
                selected = case.scheduler.sandbox
                selected.policy = replace(selected.policy, deny_read=("report.bin",))
            elif restriction == "plan":
                plan.enter_plan_mode()
            elif restriction == "denied_tool":
                get_tool_permission_context().denied_tools["sandbox_artifact_save"] = "revoked"
            elif restriction == "permission":
                case.scheduler.permission_service.mode = PermissionMode.PLAN
            else:
                restrictions.allowed_tools.add("glob_search")

        async def approve(tool, details, decision):
            case.requests.append(tool)
            if during_approval:
                restrict()
            return True

        case.scheduler.approver = approve
        if not during_approval:
            if restriction == "denied_tool":
                # A selected node supplies the current denied tool scope.
                from contextlib import contextmanager

                @contextmanager
                def scope():
                    token = set_tool_permission_context(
                        case.scheduler.permission_service,
                        approver=approve,
                        denied_tools={"sandbox_artifact_save": "revoked"},
                    )
                    try:
                        yield
                    finally:
                        reset_tool_permission_context(token)

                case.scheduler.composition = SimpleNamespace(
                    nodes={"source": SimpleNamespace(sandbox=case.scheduler.sandbox, scope=scope)}
                )
            else:
                restrict()
        args = ["artifacts", "save", case.archived.record["id"]]
        if case.scheduler.composition is not None:
            args = ["node", "source", *args]
        with pytest.raises(PermissionError):
            await case.handler._execute_sandbox(case.scheduler, args)
    assert (case.archived.data_root / "state.json").read_bytes() == before
    assert not (
        case.archived.data_root / "output-artifacts/saved" / case.archived.record["id"]
    ).exists()
    assert case.requests == (["sandbox_artifact_save"] if during_approval else [])
