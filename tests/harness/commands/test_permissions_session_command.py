"""§13.2: ``/permissions session`` lists and ``/permissions revoke <n>`` removes
the current session's in-memory approvals (never another session's)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.service import PermissionService


@pytest.fixture
def service(tmp_path):
    return PermissionService.default(
        workspace_root=tmp_path, store=PermissionStore(tmp_path / "permissions.json")
    )


@pytest.fixture
def handler(service):
    return HarnessInteractiveCommandHandler(emit_console=False, permission_service=service)


def _run(handler, command, session_id="s1"):
    scheduler = SimpleNamespace(session=SimpleNamespace(session_id=session_id))
    return asyncio.run(handler.handle_slash_input(command, scheduler=scheduler))


def test_session_lists_numbered_rules_for_the_current_session_only(handler, service):
    assert _run(handler, "/permissions session") == "No session rules for this session."
    service.add_session_rule("s1", "run_shell", "npm test:*")
    service.add_session_rule("s1", "write_file", "/proj/src/")
    service.add_session_rule("s2", "run_shell", "cargo:*")

    output = _run(handler, "/permissions session")
    assert output.splitlines() == [
        "Session rules (2):",
        "  1. run_shell(npm test:*)",
        "  2. write_file(/proj/src/)",
        "/permissions revoke <n> to remove",
    ]
    assert "cargo" not in output
    assert "cargo:*" in _run(handler, "/permissions session", session_id="s2")


def test_revoke_removes_one_numbered_rule(handler, service, tmp_path):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    service.add_session_rule("s1", "write_file", "/proj/src/")

    assert _run(handler, "/permissions revoke 1") == "Revoked session rule: run_shell(npm test:*)"
    assert service.list_session_rules("s1") == [("write_file", "/proj/src/")]
    assert not (tmp_path / "permissions.json").exists()


@pytest.mark.parametrize("arg", ["", "0", "3", "-1", "x", "1.5"])
def test_revoke_rejects_bad_numbers_without_changes(handler, service, arg):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    service.add_session_rule("s1", "write_file", "/proj/src/")
    output = _run(handler, f"/permissions revoke {arg}".rstrip())
    assert output.startswith("permissions: usage /permissions revoke <n>") or output.startswith(
        "No session rule #"
    )
    assert len(service.list_session_rules("s1")) == 2


def test_revoke_cannot_reach_another_sessions_rules(handler, service):
    service.add_session_rule("s2", "run_shell", "cargo:*")
    assert _run(handler, "/permissions revoke 1").startswith("No session rule #1")
    assert service.list_session_rules("s2") == [("run_shell", "cargo:*")]


def test_without_a_session_nothing_is_listed_or_revoked(handler, service):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    output = asyncio.run(handler.handle_slash_input("/permissions session", scheduler=None))
    assert output == "No session rules for this session."
    output = asyncio.run(handler.handle_slash_input("/permissions revoke 1", scheduler=None))
    assert output.startswith("No session rule #1")
    assert service.list_session_rules("s1") == [("run_shell", "npm test:*")]


def test_summary_counts_session_rules_and_check_sees_them(handler, service):
    service.add_session_rule("s1", "run_shell", "npm test:*")
    summary = _run(handler, "/permissions")
    assert "session_rules: 1" in summary
    assert "session_rules: 0" in _run(handler, "/permissions", session_id="s2")

    check = _run(handler, "/permissions check run_shell npm test")
    assert "allowed: true" in check and "requires_approval: false" in check
    other = _run(handler, "/permissions check run_shell npm test", session_id="s2")
    assert "requires_approval: true" in other
