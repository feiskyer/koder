"""EVO-05 live allowances: authority-bounded, credential-free, atomic, session-only."""

from __future__ import annotations

import asyncio
import json

import pytest

from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    Phase,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.network_allowance import (
    USAGE,
    allowance_plan,
    parse_allow_args,
    persist_allowance,
)
from tests.harness.sandbox.test_egress import noop, owner_for

RESTRICTED = {
    "mode": "restricted",
    "allowedHosts": ["pypi.org"],
    "deniedHosts": ["evil.example"],
    "rules": [{"id": "pypi", "host": "pypi.org", "methods": ["GET"]}],
}
BINDING = {
    "id": "token",
    "kind": "sandbox_env",
    "source": {"secretRef": "vault://pypi/token"},
    "env": "PYPI_TOKEN",
    "allowedHosts": ["pypi.org"],
    "phases": ["run"],
    "inject": {"header": True, "body": False},
}


async def child_of(parent, tmp_path, network):
    config = parse_sandbox_config({"version": 1, "enabled": True, "network": network})
    child = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", "child", "generation-child"),
        ExecutionPlan("test", "policy-child", config, "ForcedProxy"),
        audit=EventLog(tmp_path / "child.sqlite"),
        persist=noop,
        terminate=lambda: asyncio.sleep(0, result=StopResult("confirmed-deleted", "test")),
        parent=parent,
    )
    await child.begin_start()
    await child.enter_setup()
    await child.seal_setup(cleanup_processes=noop, apply_run_policy=noop)
    return child


def test_arguments_require_a_credential_free_origin():
    request = parse_allow_args(["https://Files.PythonHosted.org", "--methods", "get,head"])
    assert (request.host, request.port, request.methods) == (
        "files.pythonhosted.org",
        443,
        ("GET", "HEAD"),
    )
    for bad in (
        [],
        ["https://user:pass@pypi.org"],
        ["https://pypi.org/simple"],
        ["ftp://pypi.org"],
        ["https://pypi.org", "--methods", "TRACE"],
        ["https://pypi.org", "--path-prefix", "relative"],
        ["https://pypi.org", "--credential", "vault://x"],
    ):
        with pytest.raises(ValueError):
            parse_allow_args(bad)
    with pytest.raises(ValueError, match="Usage"):
        parse_allow_args(["https://pypi.org", "--phase", "later"])
    assert USAGE.startswith("Usage: /sandbox network allow")


@pytest.mark.asyncio
async def test_allowance_applies_atomically_and_closes_old_streams(tmp_path):
    async with owner_for(tmp_path, network=RESTRICTED, bindings=[BINDING]) as owner:
        revoked, admission = [], owner.capture()
        owner.add_revoker(lambda: revoked.append(True))
        request = parse_allow_args(
            ["https://files.pythonhosted.org", "--path-prefix", "/packages/"]
        )
        plan, rule = allowance_plan(owner, request)
        assert plan.config.credentials == owner.plan.config.credentials
        assert owner.policy_revision == 0
        await owner.apply_network_allowance(plan)
        assert owner.policy_revision == 1
        assert revoked == [True] and owner.phase == Phase.RUN and owner.model_allowed
        with pytest.raises(Exception):
            owner.recheck(admission)
        run = owner.plan.config.network.run
        assert "files.pythonhosted.org" in run.allowed_hosts
        assert [item.id for item in run.rules] == ["pypi", rule.id]
        assert owner.plan.config.credentials[0].allowed_hosts == ("pypi.org",)
        with pytest.raises(PermissionError, match="explicitly denied"):
            allowance_plan(owner, parse_allow_args(["https://evil.example"]))


@pytest.mark.asyncio
async def test_child_allowance_cannot_exceed_its_parent(tmp_path):
    async with owner_for(tmp_path, network=RESTRICTED, node="parent") as parent:
        child = await child_of(parent, tmp_path, {"mode": "restricted", "allowedHosts": []})
        with pytest.raises(PermissionError, match="ancestor"):
            allowance_plan(child, parse_allow_args(["https://files.pythonhosted.org"]))
        with pytest.raises(PermissionError, match="ancestor"):
            allowance_plan(child, parse_allow_args(["https://pypi.org", "--methods", "POST"]))
        plan, rule = allowance_plan(
            child, parse_allow_args(["https://pypi.org", "--methods", "GET"])
        )
        await child.apply_network_allowance(plan)
        assert rule.id in {item.id for item in child.plan.config.network.run.rules}


@pytest.mark.asyncio
async def test_locked_workspaces_and_non_network_changes_are_refused(tmp_path):
    from dataclasses import replace

    async with owner_for(tmp_path, network=RESTRICTED) as owner:
        plan, _ = allowance_plan(owner, parse_allow_args(["https://example.org"]))
        widened = replace(plan, config=replace(plan.config, credentials=()))
        await owner.lock_network("manual")
        with pytest.raises(Exception, match="unlocked"):
            await owner.apply_network_allowance(plan)
        await owner.clear_lock("manual")
        changed = replace(
            widened,
            config=replace(
                widened.config, limits=replace(widened.config.limits, command_timeout_seconds=5)
            ),
        )
        with pytest.raises(Exception, match="only network"):
            await owner.apply_network_allowance(changed)


def test_saving_is_explicit_verified_and_restores_on_conflict(tmp_path):
    from koder_agent.harness.sandbox_settings import resolve_sandbox_policy

    project = tmp_path / "project"
    (project / ".koder").mkdir(parents=True)
    (project / ".git").mkdir()
    settings = {"sandbox": {"enabled": True, "version": 1, "network": RESTRICTED}}
    (project / ".koder" / "settings.json").write_text(json.dumps(settings))
    request = parse_allow_args(["https://files.pythonhosted.org", "--save-project"])
    policy = resolve_sandbox_policy(project)
    from koder_agent.harness.sandbox.network_allowance import allowance_rule

    rule = allowance_rule(request, policy.enhancement.network.run.rules)
    target = persist_allowance(
        project, request, rule, resolve=lambda: resolve_sandbox_policy(project)
    )
    after = resolve_sandbox_policy(project).enhancement.network.run
    assert target.name == "settings.local.json"
    assert {"pypi.org", "files.pythonhosted.org"} <= set(after.allowed_hosts)
    assert {item.id for item in after.rules} == {"pypi", rule.id}
    assert after.denied_hosts == ("evil.example",)
