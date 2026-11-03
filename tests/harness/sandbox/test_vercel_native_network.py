"""Native subnet grants retain Vercel's OR semantics without widening ancestry."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from vercel.sandbox import NetworkPolicyInjectionRuleSummary, NetworkPolicyReadback

from koder_agent.harness.sandbox.authority import AuthorityBound, constrain_plan, plan_bounds
from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.config import NetworkRule, config_digest_data
from koder_agent.harness.sandbox.control import (
    Phase,
    SandboxControlRuntime,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.credential_approval import (
    authorize_credential_scope,
    provider_credential_consent_key,
)
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, _url
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.vercel_control import (
    credential_provider_context,
    native_network_policy,
)
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_egress import MemoryVault, noop
from tests.harness.sandbox.test_vercel_control import attach, configured


def plan_for(network):
    policy = SandboxPolicy.from_config(
        {"enabled": True, "version": 1, "backend": "vercel", "network": network}
    )
    return prepare_backend_plan(policy, SimpleNamespace(backend="vercel"))[0]


def network(*hosts, allow=(), deny=(), **values):
    return {
        "transport": "native",
        "mode": "restricted",
        "allowedHosts": list(hosts),
        "subnets": {"allow": list(allow), "deny": list(deny)},
        **values,
    }


def test_native_subnets_are_independent_ip_grants_with_global_denies():
    plan = plan_for(
        network("api.test", allow=["10.0.0.0/8", "2001:db8::/32"], deny=["10.1.0.0/16"])
    )
    native = native_network_policy(plan, plan.config.network.run)
    assert set(native.allow) == {"api.test"}
    assert native.subnets.allow == ("10.0.0.0/8", "2001:db8::/32")
    assert native.subnets.deny == ("10.1.0.0/16",)
    assert native_network_policy(plan, plan.config.network.setup).mode == "deny-all"
    assert config_digest_data(plan.config)["network"]["run"]["subnets"]["allow"]


def test_native_subnet_scope_is_not_silently_ignored_or_mapped_from_l7_rules():
    with pytest.raises(ValueError, match="exact CIDR"):
        plan_for(network(allow=["10.1.0.1/16"]))
    with pytest.raises(ValueError, match="explicit transport"):
        plan_for(network(allow=["10.0.0.0/8"], transport="host_tools"))
    with pytest.raises(BackendControlError, match="host deny"):
        plan_for(network("api.test", allow=["10.0.0.0/8"], deniedHosts=["blocked.test"]))
    with pytest.raises(BackendControlError, match="fine-grained"):
        plan_for(
            network(
                "api.test",
                rules=[{"id": "x", "host": "api.test", "allowedNetworks": ["10.0.0.0/8"]}],
            )
        )
    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "version": 1,
            "backend": "docker",
            "network": network(allow=["10.0.0.0/8"]),
        }
    )
    with pytest.raises(BackendControlError, match="require Vercel"):
        prepare_backend_plan(policy, SimpleNamespace(backend="docker"))


def test_delegated_native_policy_intersects_hosts_and_cidrs_and_keeps_denies():
    parent = plan_for(network("api.test", allow=["10.0.0.0/8"], deny=["10.1.0.0/16"]))
    child = plan_for(network("api.test", allow=["10.2.0.0/16", "2001:db8::/32"]))
    child = constrain_plan(child, bounds=(parent,))
    native = native_network_policy(child, child.config.network.run)
    assert set(native.allow) == {"api.test"}
    assert native.subnets.allow == ("10.2.0.0/16",)
    assert native.subnets.deny == ("10.1.0.0/16",)


def test_delegated_mixed_domain_and_ip_restrictions_cannot_become_an_or():
    parent = plan_for(network("api.test"))
    child = plan_for(network(allow=["10.0.0.0/8"]))
    child = constrain_plan(child, bounds=(parent,))
    with pytest.raises(BackendControlError, match="domain/subnet authority intersection"):
        native_network_policy(child, child.config.network.run)
    # The cross term vanishes when the ancestor forbids its entire address range.
    parent = plan_for(network("api.test", deny=["10.0.0.0/8"]))
    child = replace(child, authority_bounds=plan_bounds(parent))
    native = native_network_policy(child, child.config.network.run)
    assert not native.allow and not native.subnets.allow


def test_native_domains_also_obey_inherited_host_and_phase_bounds():
    parent = plan_for(network("api.test", "blocked.test", deniedHosts=["blocked.test"]))
    child = plan_for(network("api.test", "blocked.test", "other.test"))
    child = constrain_plan(child, bounds=(parent,))
    assert set(native_network_policy(child, child.config.network.run).allow) == {"api.test"}
    parent = plan_for(network(mode="disabled"))
    child = replace(child, authority_bounds=plan_bounds(parent))
    assert native_network_policy(child, child.config.network.run).mode == "deny-all"


@pytest.mark.parametrize("parent_kind", ["broker", "unknown", "other-provider"])
def test_native_any_port_scope_cannot_replace_broker_or_unknown_ancestry(parent_kind):
    child = plan_for(network("api.test"))
    if parent_kind == "broker":
        bound = plan_bounds(replace(child, network_path="HostToolsOnly"))[0]
    elif parent_kind == "unknown":
        bound = AuthorityBound(child.policy_digest, child.config)
    else:
        bound = plan_bounds(replace(child, backend="modal"))[0]
    # Equal network declarations do not erase the parent's effective transport.
    child = constrain_plan(replace(child, authority_bounds=(bound,)))
    assert child.authority_bounds
    with pytest.raises(ValueError, match="same-backend native authority"):
        native_network_policy(child, child.config.network.run)
    disabled = replace(bound.config.network.run, mode="disabled")
    bound = replace(
        bound, config=replace(bound.config, network=replace(bound.config.network, run=disabled))
    )
    child = replace(child, authority_bounds=(bound,))
    assert native_network_policy(child, child.config.network.run).mode == "deny-all"


def test_native_authority_metadata_is_optional_and_preserves_broker_identity():
    native = plan_for(network("api.test"))
    legacy = AuthorityBound(native.policy_digest, native.config)
    assert plan_bounds(replace(native, network_path="HostToolsOnly"))[0].digest == legacy.digest
    assert plan_bounds(replace(native, network_path="ForcedProxy"))[0].digest == legacy.digest
    assert plan_bounds(native)[0].native_backend == "vercel"
    assert plan_bounds(native)[0].digest != legacy.digest
    # An otherwise identical native parent may be deduplicated, but a broker
    # or unknown parent must remain visible for the compiler's boundary check.
    assert not constrain_plan(native, bounds=(native,)).authority_bounds


def test_saved_native_authority_recompiles_the_effective_backend_without_allocation(
    tmp_path, monkeypatch
):
    from koder_agent.harness.agents.definitions import AgentDefinition
    from koder_agent.harness.agents.native_graph import _authority_plan
    from koder_agent.harness.sandbox.vercel_control import VercelBackendControl
    from koder_agent.harness.sandbox_settings import resolve_sandbox_policy

    origin = tmp_path / "project"
    origin.mkdir()
    definition = AgentDefinition(
        agent_type="native",
        when_to_use="fixture",
        system_prompt="fixture",
        source="user",
        tools=["Read"],
        sandbox={
            "enabled": True,
            "version": 1,
            "backend": "vercel",
            "mode": "read-only",
            "denyRead": ["private.txt"],
            "network": network("api.test"),
        },
    )
    allocation = AsyncMock(side_effect=AssertionError("saved-source planning cannot allocate"))
    monkeypatch.setattr(VercelBackendControl, "allocate", allocation)
    restored = _authority_plan(
        "root/native",
        root="native",
        selected={"native": definition},
        data_root=tmp_path / "graph",
        origin=origin,
        settings_origin=origin,
    )
    policy = resolve_sandbox_policy(origin, settings_origin=origin, overrides=definition.sandbox)
    live, _ = prepare_backend_plan(policy, SimpleNamespace(backend="vercel"))
    live = replace(live, base_policy=restored.base_policy)
    assert restored.network_path == "NativeRestricted"
    assert plan_bounds(restored)[0].digest == plan_bounds(live)[0].digest
    assert restored.base_policy.origin == str(origin)
    assert restored.base_policy.settings_origin == str(origin)
    assert restored.base_policy.mode == "read-only"
    assert restored.base_policy.deny_read == ("private.txt",)
    assert "read_file" in restored.base_policy.allowed_tools
    assert "run_shell" not in restored.base_policy.allowed_tools
    child = constrain_plan(plan_for(network("api.test", "extra.test")), bounds=(restored,))
    assert set(native_network_policy(child, child.config.network.run).allow) == {"api.test"}
    allocation.assert_not_awaited()


@pytest.mark.asyncio
async def test_managed_host_requests_cannot_bypass_native_subnet_denies():
    plan = plan_for(network("api.test", deny=["8.8.8.0/24"]))
    gate = object.__new__(EgressGate)

    async def resolve(host, port):
        return ("8.8.8.8",)

    gate._resolver = resolve
    with pytest.raises(EgressDeniedError, match="address_denied"):
        await gate._addresses(
            _url("https://api.test"), ((NetworkRule("r", "api.test"),),), (plan.config.network.run,)
        )


def native_binding(**values):
    return {
        "id": "api",
        "kind": "host_auth",
        "delivery": "provider_native",
        "source": {"secretRef": "vault://api/work"},
        "allowedHosts": ["api.test"],
        "phases": ["setup", "run"],
        **values,
    }


@asynccontextmanager
async def native_runtime(tmp_path, monkeypatch, *, approve=True, secret="native-secret-sentinel"):
    raw = {
        "network": network("api.test", setup={"mode": "restricted", "allowedHosts": ["api.test"]}),
        "credentials": {"bindings": [native_binding()]},
    }
    plan, adapter = configured(**raw)
    vault = MemoryVault(secret)
    vault.lock = AsyncMock()
    original_get = vault.get
    vault.get = AsyncMock(side_effect=original_get)
    runtime = SandboxControlRuntime(audit_path=tmp_path / "native-audit.sqlite", vault=vault)
    saved, submitted, decisions = [], [], []

    async def persist(record):
        saved.append(json.dumps(record))
        await adapter.control_updated(record)

    owner = WorkspaceControl(
        WorkspaceIdentity(runtime.runtime_id, "session", "main", "native-generation"),
        plan,
        audit=runtime.audit_for(plan.config.audit),
        persist=persist,
        terminate=lambda: adapter.terminate(None, None),
    )
    adapter.bind_control(owner)
    runtime.register(owner)
    monkeypatch.setattr(adapter, "seal", AsyncMock())
    native, _, options = await attach(adapter, monkeypatch)

    async def update(policy):
        submitted.append(policy)
        native.execution.network_policy = NetworkPolicyReadback(
            mode=policy.mode,
            allowed_domains=tuple(policy.allow),
            subnets=policy.subnets,
            injection_rules=tuple(
                NetworkPolicyInjectionRuleSummary(
                    domain=host,
                    header_names=tuple(transform.headers),
                )
                for host, rules in policy.allow.items()
                for rule in rules
                for transform in rule.transform
            ),
        )

    native.execution.update_network_policy = update
    policy = SandboxPolicy.from_config({"enabled": True, "version": 1, "backend": "vercel", **raw})
    sandbox = SimpleNamespace(
        execution_plan=plan,
        policy=policy,
        control=owner,
        control_runtime=runtime,
        origin=tmp_path,
        settings_origin=tmp_path,
        settings_overrides=None,
        authority_parent=SimpleNamespace(
            _credential_scope_authorized=True, control=SimpleNamespace(capture=lambda: None)
        ),
        check_policy=noop,
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.credential_approval.project_scope_sources", lambda *args: ()
    )

    async def decision(tool, payload, result):
        assert vault.get.await_count == 0
        decisions.append((tool, payload, result.reason))
        return approve

    permission = set_tool_permission_context(SimpleNamespace(), approver=decision)
    await owner.begin_start()
    try:
        yield SimpleNamespace(
            adapter=adapter,
            owner=owner,
            runtime=runtime,
            vault=vault,
            native=native,
            options=options,
            sandbox=sandbox,
            saved=saved,
            submitted=submitted,
            decisions=decisions,
        )
    finally:
        reset_tool_permission_context(permission)
        await runtime.aclose()
        await adapter.aclose()


@pytest.mark.asyncio
async def test_native_secret_consent_phase_recompile_readback_and_revocation(tmp_path, monkeypatch):
    async with native_runtime(tmp_path, monkeypatch) as value:
        await authorize_credential_scope(value.sandbox)
        await authorize_credential_scope(value.sandbox)
        assert len(value.decisions) == 1
        _, payload, reason = value.decisions[0]
        exposure = payload["provider_native"]
        assert exposure["ports"] == "any" and exposure["scheme"] == "https"
        assert exposure["project_id"] == "project-test" and exposure["team_id"] == "team-test"
        assert "control plane" in reason and "any port" in reason
        assert "native-secret-sentinel" not in json.dumps(payload)
        await value.adapter.allocate(value.options)
        assert value.submitted[-1].mode == "deny-all"
        await value.owner.enter_setup()
        policy = value.submitted[-1]
        assert dict(policy.allow["api.test"][0].transform[0].headers) == {
            "Host": "api.test",
            "Authorization": "Bearer native-secret-sentinel",
        }
        from vercel.sandbox._internal.models import _serialize_network_policy

        assert _serialize_network_policy(policy)["allow"]["api.test"][0]["transform"][0][
            "headers"
        ] == {
            "Host": "api.test",
            "Authorization": "Bearer native-secret-sentinel",
        }
        await value.owner.seal_setup(cleanup_processes=noop, apply_run_policy=noop)
        assert value.submitted[-1].mode == "deny-all"
        access = await value.runtime.egress.prepare_phase_access(value.owner)
        assert not access.env
        value.owner.credential_revisions = access.credential_revisions
        await value.owner._save()
        assert value.submitted[-1].allow["api.test"][0].transform
        await value.adapter._verify_native()
        assert all("native-secret-sentinel" not in saved for saved in value.saved)
        assert value.options.network_policy == "deny-all"
        value.vault.revoke()
        await value.adapter._revoke_task
        assert value.owner.phase == Phase.LOCKED
        assert value.native.execution.network_policy.mode == "deny-all"
        assert not value.native.execution.network_policy.injection_rules


@pytest.mark.asyncio
async def test_native_consent_denial_and_changed_provider_prevent_vault_access(
    tmp_path, monkeypatch
):
    async with native_runtime(tmp_path, monkeypatch, approve=False) as value:
        with pytest.raises(PermissionError, match="not approved"):
            await authorize_credential_scope(value.sandbox)
        assert not value.vault.get.await_count and not value.submitted
    async with native_runtime(tmp_path, monkeypatch) as value:
        await authorize_credential_scope(value.sandbox)
        await value.adapter.allocate(value.options)
        value.adapter._context = {**value.adapter._context, "project_id": "other-project"}
        with pytest.raises(BackendControlError, match="not confirmed"):
            await value.owner.enter_setup()
        assert not value.vault.get.await_count
        assert value.owner.phase == Phase.LOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["crlf", "oauth", "redacted-mismatch", "revision"])
async def test_native_secret_failure_locks_and_stops_without_serializing_value(
    tmp_path, monkeypatch, failure
):
    async with native_runtime(tmp_path, monkeypatch) as value:
        await authorize_credential_scope(value.sandbox)
        await value.adapter.allocate(value.options)
        if failure == "crlf":
            value.vault.record = replace(value.vault.record, value="sentinel\r\nx-extra: injected")
        if failure == "oauth":
            value.vault.record = replace(
                value.vault.record,
                value='{"access_token":"sentinel"}',
                metadata={"oauth_kind": "provider"},
            )
        original_update = value.native.execution.update_network_policy

        async def broken_update(policy):
            await original_update(policy)
            if policy.mode == "custom" and failure == "redacted-mismatch":
                value.native.execution.network_policy = replace(
                    value.native.execution.network_policy, injection_rules=()
                )
            if policy.mode == "custom" and failure == "revision":
                value.vault.record = replace(value.vault.record, revision=2)

        value.native.execution.update_network_policy = broken_update
        with pytest.raises(BackendControlError, match="not confirmed"):
            await value.owner.enter_setup()
        assert value.owner.phase == Phase.LOCKED and value.native.destroyed
        assert not any("sentinel" in saved for saved in value.saved)


def test_host_delivery_does_not_delegate_provider_delivery_or_reuse_consent():
    plan, _ = configured(
        network=network("api.test"), credentials={"bindings": [native_binding(phases=["run"])]}
    )
    binding = plan.config.credentials[0]
    parent = replace(plan.config, credentials=(replace(binding, delivery="host"),))
    from koder_agent.harness.sandbox.authority import credential_grants

    assert not credential_grants(binding, (AuthorityBound("parent", parent),))
    context = {"project_id": "project-test", "team_id": "team-test"}
    assert provider_credential_consent_key(plan, context) != provider_credential_consent_key(
        replace(plan, config=parent), context
    )


def test_native_consent_resolves_the_same_environment_account_selectors(monkeypatch):
    monkeypatch.setenv("NATIVE_TEST_PROJECT", "project-from-env")
    monkeypatch.setenv("NATIVE_TEST_TEAM", "team-from-env")
    monkeypatch.setattr(
        "vercel.oidc.credentials.get_credentials", lambda **values: SimpleNamespace(**values)
    )
    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "version": 1,
            "backend": "vercel",
            "clientOptions": {
                "project_id": {"$env": "NATIVE_TEST_PROJECT"},
                "team_id": {"$env": "NATIVE_TEST_TEAM"},
            },
        }
    )
    assert credential_provider_context(policy) == {
        "project_id": "project-from-env",
        "team_id": "team-from-env",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["cancel", "revoke"])
async def test_native_secret_update_keeps_ownership_until_late_result_is_closed(
    tmp_path, monkeypatch, interrupt
):
    async with native_runtime(tmp_path, monkeypatch) as value:
        await authorize_credential_scope(value.sandbox)
        await value.adapter.allocate(value.options)
        entered, release = asyncio.Event(), asyncio.Event()
        original_update = value.native.execution.update_network_policy

        async def delayed_update(policy):
            if policy.mode == "custom":
                entered.set()
                await release.wait()
            await original_update(policy)

        value.native.execution.update_network_policy = delayed_update
        task = asyncio.create_task(value.owner.enter_setup())
        await entered.wait()
        if interrupt == "cancel":
            task.cancel()
        else:
            value.vault.revoke()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(
            asyncio.CancelledError if interrupt == "cancel" else BackendControlError
        ):
            await task
        if value.adapter._revoke_task is not None:
            await value.adapter._revoke_task
        assert value.native.destroyed and value.owner.phase == Phase.LOCKED
        assert not any("native-secret-sentinel" in saved for saved in value.saved)
