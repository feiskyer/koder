"""network.onDenied "ask": interactive once/session grants bounded by ancestors."""

from __future__ import annotations

import pytest

from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, _url
from tests.harness.sandbox.test_egress import MemoryVault, owner_for
from tests.harness.sandbox.test_network_allowance import RESTRICTED, child_of

ASK = {**RESTRICTED, "onDenied": "ask"}


class Approver:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    async def __call__(self, **prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else None


async def decide(gate, owner, url, method="GET"):
    return await gate._rules_or_ask(owner, owner.capture(), _url(url), method, None)


def test_on_denied_defaults_to_deny_and_rejects_other_values():
    assert (
        parse_sandbox_config({"version": 1, "enabled": True, "network": {}}).network.on_denied
        == "deny"
    )
    assert (
        parse_sandbox_config({"version": 1, "enabled": True, "network": ASK}).network.on_denied
        == "ask"
    )
    with pytest.raises(ValueError, match="onDenied"):
        parse_sandbox_config({"version": 1, "enabled": True, "network": {"onDenied": "allow"}})


@pytest.mark.asyncio
async def test_once_and_session_grants_with_audit_and_revision(tmp_path):
    async with owner_for(tmp_path, network=ASK) as owner:
        gate = EgressGate(MemoryVault())
        approver = Approver("once", None, "session")
        remove = gate.set_denial_approver(owner, approver)
        rule, _ = await decide(gate, owner, "https://files.example/simple/pkg")
        assert rule.host == "files.example" and rule.path_prefixes == ("/simple",)
        assert approver.prompts[0]["url"] == "https://files.example:443"
        assert approver.prompts[0]["reason"] == "host_not_allowed"
        with pytest.raises(EgressDeniedError, match="host_not_allowed"):
            await decide(gate, owner, "https://files.example/simple/pkg")
        await decide(gate, owner, "https://files.example/simple/other")
        await decide(gate, owner, "https://files.example/simple/again")
        assert len(approver.prompts) == 3, "a session grant answers later requests"
        assert [item.host for item in gate.session_grants(owner)] == ["files.example"]
        with pytest.raises(EgressDeniedError):
            await decide(gate, owner, "https://files.example/other-prefix/x")
        assert owner.policy_revision == 2
        remove()
        with pytest.raises(EgressDeniedError):
            await decide(gate, owner, "https://files.example/simple/after-removal")
        await gate.aclose()


@pytest.mark.asyncio
async def test_deny_default_deny_lists_and_ancestors_are_never_asked(tmp_path):
    async with owner_for(tmp_path, network=RESTRICTED, node="plain") as plain:
        gate = EgressGate(MemoryVault())
        approver = Approver("session")
        gate.set_denial_approver(plain, approver)
        with pytest.raises(EgressDeniedError, match="host_not_allowed"):
            await decide(gate, plain, "https://files.example/simple/x")
        assert approver.prompts == []
        await gate.aclose()
    async with owner_for(tmp_path, network=ASK, node="parent") as parent:
        gate = EgressGate(MemoryVault())
        approver = Approver("session", "session")
        gate.set_denial_approver(parent, approver)
        with pytest.raises(EgressDeniedError, match="host_denied"):
            await decide(gate, parent, "https://evil.example/")
        child = await child_of(parent, tmp_path, {**ASK, "allowedHosts": [], "rules": []})
        gate.set_denial_approver(child, approver)
        with pytest.raises(EgressDeniedError, match="host_not_allowed"):
            await decide(gate, child, "https://files.example/simple/x")
        assert approver.prompts == [], "an ancestor's policy is checked before asking"
        rule, _ = await decide(gate, child, "https://pypi.org/simple/x")
        assert rule.host == "pypi.org" and len(approver.prompts) == 1
        await child.emergency_stop()
        await gate.aclose()
