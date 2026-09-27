"""§13.3: subagent approvals routed to the main session (D3, D4).

A child uses a routing approver only when the parent's approver has a managed
channel (the next renderer's host broker). Everything else — headless, legacy
renderer, retired host, a plain approver — keeps the always-deny approver.

Security invariants pinned here, each with a negative test: deny wins; cancel,
EOF, owner retirement and stale answers never become an allow; the requester
identity is bound from the child's context, never from tool arguments; a
session answer records exactly the displayed scope in the parent session and
is never persisted; plan mode is not overridden; late replies are discarded;
main and child requests share one serialized queue.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from koder_agent.core.queued_input import ApprovalBroker
from koder_agent.harness.permissions.interactive_approver import build_interactive_approver
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.rule_sources import permission_session_scope
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.tools.permission_context import (
    RoutingApprover,
    _tool_permission_ctx,
    enforce_tool_permission,
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
    subagent_permission_scope,
)

NPM = json.dumps({"command": "npm test"})
NPM_WATCH = json.dumps({"command": "npm test --watch"})


@pytest.fixture(autouse=True)
def _clean_context():
    token = _tool_permission_ctx.set(None)
    yield
    try:
        _tool_permission_ctx.reset(token)
    except (ValueError, LookupError):
        _tool_permission_ctx.set(None)


@pytest.fixture
def service(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return PermissionService.default(
        workspace_root=workspace,
        store=PermissionStore(tmp_path / "permissions.json"),
    )


@pytest.fixture
def broker():
    broker = ApprovalBroker()
    broker.activate()
    return broker


async def deny(*_args, **_kwargs):
    return "deny"


def main_approver(service, broker):
    return build_interactive_approver(
        approval_broker=broker, rule_preview=service.approval_rule_for
    )


async def until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


class Child:
    """A parent turn context with a child scope, as the agent services build it."""

    def __init__(self, service, approver, *, label="explorer", background=False):
        self.service = service
        self.approver = approver
        self.label = label
        self.background = background

    async def call(self, payload=NPM, *, tool="run_shell", session_id="s1", hold=None):
        parent = set_tool_permission_context(self.service, approver=self.approver)
        try:
            with permission_session_scope(session_id):
                child = subagent_permission_scope(
                    deny_approver=deny,
                    requester_label=self.label,
                    requester_id=f"{self.label}-id",
                    background=self.background,
                )
                try:
                    if hold is not None:
                        hold.set_result(get_tool_permission_context().approver)
                    return await enforce_tool_permission(tool, payload)
                finally:
                    reset_tool_permission_context(child)
        finally:
            reset_tool_permission_context(parent)


# -- when routing applies (D4) ---------------------------------------------------


@pytest.mark.asyncio
async def test_managed_channel_routes_the_child_request_with_its_requester(service, broker):
    child = Child(service, main_approver(service, broker))
    task = asyncio.create_task(child.call())
    await until(lambda: broker.has_pending_request)
    assert broker.requester.label == "explorer" and not broker.requester.background
    assert broker.prompt.requester == "explorer"
    assert "Requested by agent: explorer" in broker.prompt
    assert "Requested by agent: explorer" in broker.details
    assert broker.submit("y", request_id=broker.request_id)
    assert await task is None
    # Allow once records nothing.
    assert service.list_session_rules("s1") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["inactive", "retired", "plain", "none", "unnamed"])
async def test_without_a_managed_channel_children_are_denied_without_asking(service, channel):
    """D4: headless, never-activated broker, retired host and plain approvers deny."""
    broker = ApprovalBroker()
    shown = []
    broker.on_change(lambda: shown.append(broker.prompt))
    if channel == "inactive":
        approver = main_approver(service, broker)
    elif channel == "retired":
        broker.activate()
        broker.deactivate()
        approver = main_approver(service, broker)
    elif channel == "plain":
        approver = AsyncMock(return_value="allow")
    else:
        approver = None if channel == "none" else main_approver(service, broker)
        broker.activate()

    parent = set_tool_permission_context(service, approver=approver)
    try:
        with permission_session_scope("s1"):
            child = subagent_permission_scope(
                deny_approver=deny,
                requester_label=None if channel == "unnamed" else "explorer",
            )
            try:
                assert get_tool_permission_context().approver is deny
                result = await enforce_tool_permission("run_shell", NPM)
            finally:
                reset_tool_permission_context(child)
    finally:
        reset_tool_permission_context(parent)
    assert result is not None and "Permission denied" in result
    assert [prompt for prompt in shown if prompt] == []
    if channel == "plain":
        approver.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_child_request_never_falls_back_to_a_terminal_reader(service):
    """Even called directly, a requester without a managed broker is denied."""
    from koder_agent.core.queued_input import ApprovalRequester

    reads = []
    approver = build_interactive_approver(reader=lambda prompt: reads.append(prompt) or "y")
    verdict = await approver(
        "run_shell",
        {"command": "npm test"},
        object(),
        requester=ApprovalRequester(label="explorer", agent_id="x"),
    )
    assert verdict == "deny" and reads == []


@pytest.mark.asyncio
async def test_requester_comes_from_the_child_context_not_tool_arguments(service, broker):
    child = Child(service, main_approver(service, broker), label="worker")
    payload = json.dumps(
        {"command": "npm test", "requester": "main session", "agent": "main", "label": "you"}
    )
    task = asyncio.create_task(child.call(payload))
    await until(lambda: broker.has_pending_request)
    assert broker.requester.label == "worker"
    assert broker.prompt.requester == "worker"
    assert "Requested by agent: worker" in broker.prompt
    assert "main session" not in broker.prompt.requester
    broker.submit("n", request_id=broker.request_id)
    assert await task is not None


@pytest.mark.asyncio
async def test_background_children_are_marked_background(service, broker):
    child = Child(service, main_approver(service, broker), background=True)
    task = asyncio.create_task(child.call())
    await until(lambda: broker.has_pending_request)
    assert broker.requester.background
    assert "Requested by agent: explorer · background" in broker.prompt
    broker.submit("n", request_id=broker.request_id)
    assert await task is not None


# -- options match main; parent session rules apply (D3) --------------------------


@pytest.mark.asyncio
async def test_child_session_answer_records_the_displayed_scope_in_the_parent_session(
    service, broker, tmp_path
):
    child = Child(service, main_approver(service, broker))
    task = asyncio.create_task(child.call())
    await until(lambda: broker.has_pending_request)
    assert [choice.value for choice in broker.prompt.choices] == ["y", "s", "a", "n"]
    assert broker.prompt.rule == "npm test:*"
    broker.submit("s", request_id=broker.request_id)
    assert await task is None
    assert service.list_session_rules("s1") == [("run_shell", "npm test:*")]
    assert not (tmp_path / "permissions.json").exists()

    # The same scope later, from another child or the main session: no prompt.
    assert (
        await Child(service, main_approver(service, broker), label="other").call(NPM_WATCH) is None
    )
    assert not broker.has_pending_request


@pytest.mark.asyncio
async def test_parent_session_rules_apply_to_children_without_prompting(service, broker):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    shown = []
    broker.on_change(lambda: shown.append(broker.prompt))
    assert await Child(service, main_approver(service, broker)).call(NPM_WATCH) is None
    assert [prompt for prompt in shown if prompt] == []
    # Another session's children do not see them.
    task = asyncio.create_task(
        Child(service, main_approver(service, broker)).call(NPM, session_id="s2")
    )
    await until(lambda: broker.has_pending_request)
    broker.submit("n", request_id=broker.request_id)
    assert await task is not None


@pytest.mark.asyncio
async def test_child_always_answer_persists_the_displayed_rule(service, broker, tmp_path):
    task = asyncio.create_task(Child(service, main_approver(service, broker)).call())
    await until(lambda: broker.has_pending_request)
    broker.submit("a", request_id=broker.request_id)
    assert await task is None
    assert "npm test:*" in (tmp_path / "permissions.json").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["n", "", "banana", "S"])
async def test_child_non_allow_answers_deny_and_record_nothing(service, broker, answer, tmp_path):
    task = asyncio.create_task(Child(service, main_approver(service, broker)).call())
    await until(lambda: broker.has_pending_request)
    broker.submit(answer, request_id=broker.request_id)
    result = await task
    if answer == "S":
        # Case-insensitive "s" is a session answer, still exactly the scope.
        assert result is None
        assert service.list_session_rules("s1") == [("run_shell", "npm test:*")]
    else:
        assert result is not None and "Permission denied" in result
        assert service.list_session_rules("s1") == []
    assert not (tmp_path / "permissions.json").exists()


@pytest.mark.asyncio
async def test_deny_rule_wins_over_routing_without_asking(service, broker):
    service.rules = {"run_shell": {"deny": ["npm test"]}}
    service.add_session_rule("s1", "run_shell", "npm test:*")
    shown = []
    broker.on_change(lambda: shown.append(broker.prompt))
    result = await Child(service, main_approver(service, broker)).call()
    assert result is not None and "Denied by rule" in result
    assert [prompt for prompt in shown if prompt] == []


@pytest.mark.asyncio
async def test_plan_mode_is_not_overridden_by_routing_or_session_rules(service, broker):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    service.mode = PermissionMode.PLAN
    shown = []
    broker.on_change(lambda: shown.append(broker.prompt))
    result = await Child(service, main_approver(service, broker)).call()
    assert result is not None and "plan mode" in result
    assert [prompt for prompt in shown if prompt] == []


# -- ownership: cancel, retire, EOF, late replies ----------------------------------


@pytest.mark.asyncio
async def test_cancelled_child_task_drops_its_request_and_discards_a_late_reply(
    service, broker, tmp_path
):
    marker = tmp_path / "ran"

    async def child_tool():
        result = await Child(service, main_approver(service, broker)).call()
        if result is None:
            marker.write_text("side effect")
        return result

    task = asyncio.create_task(child_tool())
    await until(lambda: broker.has_pending_request)
    stale = broker.request_id
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert broker.prompt is None and broker.pending_count == 0
    assert broker.submit("y", request_id=stale) is False
    assert broker.submit("y") is False
    assert not marker.exists()
    assert service.list_session_rules("s1") == []


@pytest.mark.asyncio
async def test_ending_the_child_scope_denies_requests_it_still_has_pending(service, broker):
    """A request made by a tool task the child spawned dies with the child scope."""
    approver = main_approver(service, broker)
    parent = set_tool_permission_context(service, approver=approver)
    try:
        with permission_session_scope("s1"):
            child = subagent_permission_scope(deny_approver=deny, requester_label="explorer")
            routing = get_tool_permission_context().approver
            assert isinstance(routing, RoutingApprover)
            inner = asyncio.create_task(enforce_tool_permission("run_shell", NPM))
            await until(lambda: broker.has_pending_request)
            stale = broker.request_id
            reset_tool_permission_context(child)
            result = await asyncio.wait_for(inner, 2)
    finally:
        reset_tool_permission_context(parent)
    assert result is not None and "Permission denied" in result
    assert broker.pending_count == 0
    assert broker.submit("y", request_id=stale) is False


@pytest.mark.asyncio
async def test_host_retirement_denies_pending_child_requests_and_later_ones(service, broker):
    approver = main_approver(service, broker)
    loop = asyncio.get_running_loop()
    hold = loop.create_future()
    first = asyncio.create_task(Child(service, approver).call(hold=hold))
    await until(lambda: broker.has_pending_request)
    stale = broker.request_id
    broker.deactivate()  # host retires / EOF
    result = await asyncio.wait_for(first, 2)
    assert result is not None and "Permission denied" in result
    assert broker.submit("y", request_id=stale) is False

    # A child bound to the retired host is never shown by the next one.
    routing = hold.result()
    broker.activate()
    shown = []
    broker.on_change(lambda: shown.append(broker.prompt))
    verdict = await asyncio.wait_for(routing("run_shell", {"command": "npm test"}, object()), 2)
    assert verdict == "deny"
    assert [prompt for prompt in shown if prompt] == []


@pytest.mark.asyncio
async def test_interrupting_the_turn_drops_foreground_child_requests_only(service, broker):
    main = main_approver(service, broker)
    foreground = asyncio.create_task(Child(service, main, label="fg").call())
    await until(lambda: broker.has_pending_request)
    background = asyncio.create_task(Child(service, main, label="bg", background=True).call())
    other_foreground = asyncio.create_task(Child(service, main, label="fg2").call())
    await until(lambda: broker.pending_count == 3)
    stale = broker.request_id

    assert broker.deny_foreground_subagents() == 2
    assert (await asyncio.wait_for(foreground, 2)) is not None
    assert (await asyncio.wait_for(other_foreground, 2)) is not None
    assert broker.submit("y", request_id=stale) is False
    # The background child's request survives and is now the one shown.
    assert broker.pending_count == 1 and broker.requester.label == "bg"
    broker.submit("n", request_id=broker.request_id)
    assert (await background) is not None


# -- one serialized queue ----------------------------------------------------------


@pytest.mark.asyncio
async def test_main_and_child_requests_share_one_serialized_queue(service, broker):
    main = main_approver(service, broker)
    heads = []
    broker.on_change(
        lambda: heads.append(broker.requester.label if broker.requester else broker.prompt)
    )

    async def main_call():
        token = set_tool_permission_context(service, approver=main)
        try:
            with permission_session_scope("s1"):
                return await enforce_tool_permission(
                    "run_shell", json.dumps({"command": "cargo build"})
                )
        finally:
            reset_tool_permission_context(token)

    first = asyncio.create_task(main_call())
    await until(lambda: broker.has_pending_request)
    second = asyncio.create_task(Child(service, main).call())
    await until(lambda: broker.pending_count == 2)
    # Only one request is ever displayed: the main one, first come.
    assert broker.requester is None
    broker.submit("n", request_id=broker.request_id)
    assert await first is not None
    await until(lambda: broker.requester is not None)
    assert broker.requester.label == "explorer"
    broker.submit("y", request_id=broker.request_id)
    assert await second is None
    assert broker.pending_count == 0
