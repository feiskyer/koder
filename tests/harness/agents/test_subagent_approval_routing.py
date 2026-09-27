"""§13.3: agent_tool (sync + background), in-process teammates and
``task_delegate`` route child approvals to the main session only on a managed
channel; the lifecycle hook's name-level check routes too, offering only
"once" or "deny". Without a managed channel (D4) every path still denies.
"""

from __future__ import annotations

import sys
import types

if "litellm" not in sys.modules:
    litellm_stub = types.ModuleType("litellm")
    litellm_stub.model_cost = {}
    sys.modules["litellm"] = litellm_stub

import asyncio
from types import SimpleNamespace

import pytest

from koder_agent.core.queued_input import ApprovalBroker
from koder_agent.harness.agents import service as service_mod
from koder_agent.harness.agents.definitions import AgentDefinition
from koder_agent.harness.agents.hooks import SubagentLifecycleHooks
from koder_agent.harness.permissions.interactive_approver import build_interactive_approver
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.results import PermissionEvaluationResult
from koder_agent.tools.permission_context import (
    RoutingApprover,
    _tool_permission_ctx,
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
    subagent_permission_scope,
)
from koder_agent.tools.todo import TodoRuntimeIdentity, TodoStore


@pytest.fixture(autouse=True)
def _clean_context():
    token = _tool_permission_ctx.set(None)
    yield
    try:
        _tool_permission_ctx.reset(token)
    except (ValueError, LookupError):
        _tool_permission_ctx.set(None)


def _agent_def(agent_type="worker") -> AgentDefinition:
    return AgentDefinition(
        agent_type=agent_type,
        when_to_use="does work",
        system_prompt="You are a worker.",
        source="built-in",
    )


class _FakeSession:
    def __init__(self, session_id="s", *a, **k):
        self.session_id = session_id

    def close(self):
        pass

    async def get_items(self):
        return []

    async def add_items(self, items):
        return None


class NameLevelService:
    """Name-level evaluation fixture: ``verdict`` decides every call."""

    def __init__(self, verdict="approval"):
        self.verdict = verdict
        self.evaluated: list[str] = []

    def evaluate_tool_call(self, tool_name, arguments):
        self.evaluated.append(tool_name)
        if self.verdict == "deny":
            return PermissionEvaluationResult.deny(
                tool_name=tool_name, reason="denied by rule", mode=PermissionMode.DEFAULT
            )
        return PermissionEvaluationResult.approval_required(
            tool_name=tool_name, reason="needs approval"
        )

    def approval_rule_for(self, tool_name, arguments):  # a scope exists for full calls
        return "anything:*"


def managed_broker() -> ApprovalBroker:
    broker = ApprovalBroker()
    broker.activate()
    return broker


def _patch_run(monkeypatch, observed):
    async def fake_create_dev_agent(*args, **kwargs):
        return object()

    class _Result:
        final_output = "done"

    async def fake_run(*args, **kwargs):
        ctx = get_tool_permission_context()
        observed.append(ctx.approver if ctx is not None else None)
        return _Result()

    monkeypatch.setattr(service_mod, "create_dev_agent", fake_create_dev_agent)
    monkeypatch.setattr(service_mod, "get_all_tools", lambda: [])
    monkeypatch.setattr(service_mod.Runner, "run", staticmethod(fake_run))
    monkeypatch.setattr(service_mod, "EnhancedSQLiteSession", _FakeSession)


async def _run_sync_child(parent_approver, service=None, display_identity=None):
    token = set_tool_permission_context(service or object(), approver=parent_approver)
    try:
        await service_mod._execute_agent_run(
            agent_definition=_agent_def(),
            prompt="p",
            session_id="subagent-sync-1",
            seed_items=None,
            cwd=None,
            display_identity=display_identity,
            todo_store=TodoStore(TodoRuntimeIdentity("subagent-sync-1", "w", "r")),
        )
    finally:
        reset_tool_permission_context(token)


# -- agent_tool (sync) -------------------------------------------------------------


def test_sync_agent_routes_to_the_managed_channel_with_its_identity(monkeypatch):
    observed = []
    _patch_run(monkeypatch, observed)

    async def scenario():
        broker = managed_broker()
        await _run_sync_child(build_interactive_approver(approval_broker=broker))

    asyncio.run(scenario())
    (approver,) = observed
    assert isinstance(approver, RoutingApprover)
    assert approver.requester.label == "worker"
    assert approver.requester.agent_id == "subagent-sync-1"
    assert approver.requester.background is False


def test_sync_agent_uses_the_display_label_when_the_parent_shows_it(monkeypatch):
    from koder_agent.core.display_context import SubagentDisplayIdentity

    observed = []
    _patch_run(monkeypatch, observed)
    identity = SubagentDisplayIdentity(
        group_id="g", agent_id="agent-7", label="worker · audit docs", parent_call_id="c"
    )

    async def scenario():
        broker = managed_broker()
        await _run_sync_child(build_interactive_approver(approval_broker=broker), None, identity)

    asyncio.run(scenario())
    (approver,) = observed
    assert approver.requester.label == "worker · audit docs"
    assert approver.requester.agent_id == "agent-7"


@pytest.mark.parametrize("channel", ["inactive", "retired", "headless", "plain"])
def test_sync_agent_keeps_the_deny_approver_without_a_managed_channel(monkeypatch, channel):
    observed = []
    _patch_run(monkeypatch, observed)

    async def plain(*_a, **_k):
        return "allow"

    async def scenario():
        broker = ApprovalBroker()
        if channel == "retired":
            broker.activate()
            broker.deactivate()
        parent = {
            "inactive": build_interactive_approver(approval_broker=broker),
            "retired": build_interactive_approver(approval_broker=broker),
            "headless": None,
            "plain": plain,
        }[channel]
        await _run_sync_child(parent)

    asyncio.run(scenario())
    (approver,) = observed
    assert approver is service_mod._deny_approver
    assert asyncio.run(approver("run_shell", {"command": "rm -rf /"}, object())) == "deny"


# -- agent_tool (background) and in-process teammates --------------------------------


def test_background_agent_routes_marked_background(monkeypatch, tmp_path):
    observed = []
    _patch_run(monkeypatch, observed)

    async def scenario():
        broker = managed_broker()
        service = service_mod.AgentService.for_test(tmp_path)
        token = set_tool_permission_context(
            object(), approver=build_interactive_approver(approval_broker=broker)
        )
        try:
            record = await service.launch_background(
                agent_definition=_agent_def("researcher"),
                prompt="go",
                description="scan the docs",
            )
        finally:
            reset_tool_permission_context(token)
        await service.wait(record.id)
        await service.aclose()
        return record

    record = asyncio.run(scenario())
    (approver,) = observed
    assert isinstance(approver, RoutingApprover)
    assert approver.requester.background is True
    assert approver.requester.label == "researcher · scan the docs"
    assert approver.requester.agent_id == record.id
    assert approver.requester.display == "researcher · scan the docs · background"


def test_background_agent_without_a_managed_channel_still_denies(monkeypatch, tmp_path):
    observed = []
    _patch_run(monkeypatch, observed)

    async def scenario():
        broker = ApprovalBroker()  # never activated: no Host owns the channel
        service = service_mod.AgentService.for_test(tmp_path)
        token = set_tool_permission_context(
            object(), approver=build_interactive_approver(approval_broker=broker)
        )
        try:
            record = await service.launch_background(
                agent_definition=_agent_def(), prompt="go", description="d"
            )
        finally:
            reset_tool_permission_context(token)
        await service.wait(record.id)
        await service.aclose()

    asyncio.run(scenario())
    assert observed == [service_mod._deny_approver]


# -- task_delegate ------------------------------------------------------------------


def test_task_delegate_routes_with_the_task_description(monkeypatch):
    from koder_agent.tools.task import TaskModel, _task_delegate_impl

    captured = {}

    async def fake_create_dev_agent(*a, **k):
        return object()

    class _Result:
        final_output = "ok"

    async def fake_run(*a, **k):
        captured["approver"] = get_tool_permission_context().approver
        return _Result()

    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", fake_create_dev_agent)
    monkeypatch.setattr("agents.Runner.run", fake_run)

    async def scenario():
        broker = managed_broker()
        token = set_tool_permission_context(
            object(), approver=build_interactive_approver(approval_broker=broker)
        )
        try:
            await _task_delegate_impl(TaskModel(description="audit docs", prompt="p"))
        finally:
            reset_tool_permission_context(token)

    asyncio.run(scenario())
    approver = captured["approver"]
    assert isinstance(approver, RoutingApprover)
    assert approver.requester.label == "audit docs"
    assert approver.requester.background is False


# -- lifecycle hook: name-level approval ---------------------------------------------


async def _hook_tool_start(service, parent_approver, tool_name="custom_tool"):
    hooks = SubagentLifecycleHooks(
        agent_definition=_agent_def(), cwd=".", permission_service=service
    )
    token = set_tool_permission_context(service, approver=parent_approver)
    try:
        child = subagent_permission_scope(
            deny_approver=service_mod._deny_approver, requester_label="worker"
        )
        try:
            await hooks.on_tool_start(None, None, SimpleNamespace(name=tool_name))
        finally:
            reset_tool_permission_context(child)
    finally:
        reset_tool_permission_context(token)


async def _answer_when_shown(broker, answer, seen):
    for _ in range(400):
        if broker.has_pending_request:
            seen.append(broker.prompt)
            broker.submit(answer, request_id=broker.request_id)
            return
        await asyncio.sleep(0.005)
    raise AssertionError("no request shown")


@pytest.mark.asyncio
async def test_name_level_request_routes_and_allow_once_proceeds():
    broker = managed_broker()
    service = NameLevelService()
    seen = []
    answer = asyncio.create_task(_answer_when_shown(broker, "y", seen))
    await _hook_tool_start(
        service,
        build_interactive_approver(approval_broker=broker, rule_preview=service.approval_rule_for),
    )
    await answer
    (prompt,) = seen
    # Tool name only: "once" or "deny", never a session or persistent rule.
    assert [choice.value for choice in prompt.choices] == ["y", "n"]
    assert prompt.requester == "worker"
    assert broker.pending_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["n", "s", "a", "", "banana"])
async def test_name_level_request_denies_every_non_once_answer(answer):
    broker = managed_broker()
    service = NameLevelService()
    seen = []
    task = asyncio.create_task(_answer_when_shown(broker, answer, seen))
    with pytest.raises(PermissionError, match="Permission denied for custom_tool"):
        await _hook_tool_start(
            service,
            build_interactive_approver(
                approval_broker=broker, rule_preview=service.approval_rule_for
            ),
        )
    await task
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_name_level_deny_wins_without_asking():
    broker = managed_broker()
    shown = []
    broker.on_change(lambda: shown.append(broker.prompt))
    with pytest.raises(PermissionError, match="denied by rule"):
        await _hook_tool_start(
            NameLevelService("deny"), build_interactive_approver(approval_broker=broker)
        )
    assert [prompt for prompt in shown if prompt] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["inactive", "retired", "headless"])
async def test_name_level_request_without_a_managed_channel_raises_without_asking(channel):
    broker = ApprovalBroker()
    shown = []
    broker.on_change(lambda: shown.append(broker.prompt))
    if channel == "retired":
        broker.activate()
        broker.deactivate()
    parent = build_interactive_approver(approval_broker=broker) if channel != "headless" else None
    with pytest.raises(PermissionError, match="Permission denied for custom_tool"):
        await _hook_tool_start(NameLevelService(), parent)
    assert [prompt for prompt in shown if prompt] == []


@pytest.mark.asyncio
async def test_name_level_request_is_denied_when_the_child_is_cancelled():
    broker = managed_broker()
    task = asyncio.create_task(
        _hook_tool_start(NameLevelService(), build_interactive_approver(approval_broker=broker))
    )
    for _ in range(400):
        if broker.has_pending_request:
            break
        await asyncio.sleep(0.005)
    stale = broker.request_id
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert broker.pending_count == 0
    assert broker.submit("y", request_id=stale) is False
