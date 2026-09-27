"""§13.2: the ``session`` approval verdict on the enforcement path.

A "session" answer allows the call AND records the displayed scope as an
in-memory rule for the session that was active when the request was shown.
Cancel, EOF, errors and unknown answers never create a session rule.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.core.display_context import detached_display_context
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.rule_sources import (
    current_permission_session_id,
    permission_session_scope,
    set_permission_session_id,
)
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.tools.permission_context import (
    _tool_permission_ctx,
    enforce_tool_permission,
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


def _approver(verdict, calls):
    async def approve(tool, args, decision):
        calls.append((tool, dict(args)))
        if isinstance(verdict, BaseException) or (
            isinstance(verdict, type) and issubclass(verdict, BaseException)
        ):
            raise verdict
        return verdict

    return approve


async def _enforce(service, approver, payload=NPM, session_id="s1"):
    token = set_tool_permission_context(service, approver=approver)
    try:
        with permission_session_scope(session_id):
            return await enforce_tool_permission("run_shell", payload)
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_session_verdict_allows_and_same_scope_stops_asking(service, tmp_path):
    calls = []
    assert await _enforce(service, _approver("session", calls)) is None
    assert service.list_session_rules("s1") == [("run_shell", "npm test:*")]
    assert len(calls) == 1

    # Same scope later in the same session: no prompt at all.
    assert await _enforce(service, _approver("deny", calls), payload=NPM_WATCH) is None
    assert len(calls) == 1

    # /clear -> new session id: asks again (and a deny now blocks).
    denied = await _enforce(service, _approver("deny", calls), session_id="s2")
    assert denied is not None and "Permission denied" in denied
    assert len(calls) == 2
    # Never written to disk.
    assert not (tmp_path / "permissions.json").exists()


@pytest.mark.asyncio
async def test_rule_is_exactly_the_previewed_scope(service):
    """No widening: a destructive command is stored exact, not as a prefix."""
    payload = json.dumps({"command": "rm -rf build"})
    assert await _enforce(service, _approver("session", []), payload=payload) is None
    assert service.list_session_rules("s1") == [("run_shell", "rm -rf build")]
    assert service.approval_rule_for("run_shell", {"command": "rm -rf build"}) == "rm -rf build"
    other = json.dumps({"command": "rm -rf src"})
    assert await _enforce(service, _approver("deny", []), payload=other) is not None


@pytest.mark.asyncio
async def test_session_rule_goes_to_the_session_shown_at_request_time(service):
    calls = []

    async def switching_approver(tool, args, decision):
        calls.append(tool)
        set_permission_session_id("other")  # a late switch must not retarget it
        return "session"

    assert await _enforce(service, switching_approver) is None
    assert service.list_session_rules("s1") == [("run_shell", "npm test:*")]
    assert service.list_session_rules("other") == []


@pytest.mark.asyncio
async def test_session_verdict_without_a_session_is_once_only(service):
    calls = []
    assert await _enforce(service, _approver("session", calls), session_id=None) is None
    assert service.session_rules.list("s1") == []
    assert await _enforce(service, _approver("deny", calls), session_id=None) is not None
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", ["deny", "", "banana", None, False, "s", "SESSION"])
async def test_non_session_answers_never_create_a_session_rule(service, verdict):
    result = await _enforce(service, _approver(verdict, []))
    assert result is not None and "Permission denied" in result
    assert service.list_session_rules("s1") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [EOFError, RuntimeError("stale"), ValueError])
async def test_approver_errors_deny_without_a_session_rule(service, error):
    result = await _enforce(service, _approver(error, []))
    assert result is not None and "Permission denied" in result
    assert service.list_session_rules("s1") == []


@pytest.mark.asyncio
async def test_cancel_while_waiting_never_creates_a_session_rule(service):
    with pytest.raises(asyncio.CancelledError):
        await _enforce(service, _approver(asyncio.CancelledError, []))
    assert service.list_session_rules("s1") == []


@pytest.mark.asyncio
async def test_session_rule_failure_does_not_turn_the_approved_call_into_a_denial(service):
    def boom(*_args):
        raise RuntimeError("store failure")

    service.add_session_rule = boom
    assert await _enforce(service, _approver("session", [])) is None


@pytest.mark.asyncio
async def test_session_answer_in_plan_mode_is_still_denied(service):
    """Plan mode denies before any approver runs; a session rule changes nothing."""
    service.add_session_rule("s1", "run_shell", "npm test:*")
    service.mode = PermissionMode.PLAN
    calls = []
    result = await _enforce(service, _approver("session", calls))
    assert result is not None and "plan mode" in result
    assert calls == []


@pytest.mark.asyncio
async def test_deny_rule_still_blocks_after_a_session_approval(service):
    await _enforce(service, _approver("session", []))
    service.rules = {"run_shell": {"deny": ["npm test --watch"]}}
    result = await _enforce(service, _approver("session", []), payload=NPM_WATCH)
    assert result is not None and "Denied by rule" in result


@pytest.mark.asyncio
async def test_subagents_in_the_same_session_use_its_session_rules(service):
    """D3: a subagent's deny-only scope still honors the parent's session rules."""
    service.add_session_rule("s1", "run_shell", "npm test:*")
    deny = AsyncMock(return_value="deny")
    parent = set_tool_permission_context(service, approver=AsyncMock(return_value="deny"))
    try:
        with permission_session_scope("s1"):
            child = subagent_permission_scope(deny_approver=deny)
            try:
                assert await enforce_tool_permission("run_shell", NPM_WATCH) is None
                blocked = await enforce_tool_permission(
                    "run_shell", json.dumps({"command": "cargo publish"})
                )
                assert blocked is not None
            finally:
                reset_tool_permission_context(child)

            # Background agents run in a copied context: same session id.
            async def background():
                return current_permission_session_id(), await enforce_tool_permission(
                    "run_shell", NPM
                )

            context = detached_display_context()
            task = context.run(asyncio.create_task, background())
            assert await task == ("s1", None)
    finally:
        reset_tool_permission_context(parent)
    assert deny.await_count == 1


@pytest.mark.asyncio
async def test_subagent_in_another_session_does_not_see_the_rules(service):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    token = subagent_permission_scope(service, deny_approver=AsyncMock(return_value="deny"))
    try:
        with permission_session_scope("s2"):
            assert await enforce_tool_permission("run_shell", NPM) is not None
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_scheduler_turn_publishes_the_session_id(service):
    """The turn lifecycle binds the scheduler's session id for the whole turn."""
    from koder_agent.core.scheduler import _GoalTurnLifecycle

    scheduler = SimpleNamespace(
        plugin_root=None,
        permission_service=service,
        approver=None,
        goal_runtime=SimpleNamespace(on_turn_start=AsyncMock()),
        todo_store=None,
        session=SimpleNamespace(session_id="turn-session"),
        get_agent_service=lambda: None,
        _goal_cumulative_tokens=lambda: 0,
        _finish_goal_turn=AsyncMock(),
        _last_turn_cancelled=False,
        _last_turn_errored=False,
    )
    assert current_permission_session_id() is None
    async with _GoalTurnLifecycle(scheduler):
        assert current_permission_session_id() == "turn-session"
    assert current_permission_session_id() is None


# -- plain (unmanaged stdin) prompt: the session rule is exactly the displayed scope --


async def _plain_reader_session_answer(service, rule_preview):
    from koder_agent.core.queued_input import ApprovalBroker
    from koder_agent.harness.permissions.interactive_approver import (
        build_interactive_approver,
    )

    prompts = []
    # A never-activated broker (no Host) falls back to the stdin reader.
    approver = build_interactive_approver(
        reader=lambda prompt: prompts.append(prompt) or "s",
        approval_broker=ApprovalBroker(),
        rule_preview=rule_preview,
    )
    denial = await _enforce(service, approver, payload=json.dumps({"command": "npm run build"}))
    (prompt,) = prompts
    return prompt, denial


def _deploy_allowed(service):
    with permission_session_scope("s1"):
        return service.evaluate_tool_call("run_shell", {"command": "npm run deploy-prod"}).allowed


@pytest.mark.asyncio
async def test_plain_session_answer_without_displayed_scope_records_nothing(service):
    """Negative (§13.2): no scope shown -> "s" denies and widens nothing."""
    prompt, denial = await _plain_reader_session_answer(service, None)
    assert "[s]" not in prompt
    assert denial is not None
    assert service.list_session_rules("s1") == []
    assert _deploy_allowed(service) is False


@pytest.mark.asyncio
async def test_plain_session_rule_equals_the_scope_the_prompt_displayed(service):
    prompt, denial = await _plain_reader_session_answer(service, service.approval_rule_for)
    shown = service.approval_rule_for("run_shell", {"command": "npm run build"})
    assert denial is None
    assert shown and f"[s] scope: run_shell({shown})" in prompt
    assert service.list_session_rules("s1") == [("run_shell", shown)]
