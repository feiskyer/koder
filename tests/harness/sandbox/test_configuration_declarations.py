"""Requested bootstrap, recipe and credential changes on the public reload path."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from unittest.mock import AsyncMock

import pytest

from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
from koder_agent.harness.commands.sandbox_control import maintenance_command
from koder_agent.harness.sandbox.authority import AuthorityBound
from koder_agent.harness.sandbox.capabilities import _digest
from koder_agent.harness.sandbox.control import SandboxControlRuntime
from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_capabilities import runtime_for
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_configuration_update import configure
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_maintenance_runtime import maintenance as maintenance
from tests.harness.sandbox.test_package_preparation import DECLARATION
from tests.harness.sandbox.test_package_refresh_runtime import runtime_package as runtime_package
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup


def step(name):
    return {
        "kind": "command",
        "network": "none",
        "argv": [
            "python3",
            "-c",
            f"from pathlib import Path; Path({name!r}).write_text('executed')",
        ],
        "timeoutSeconds": 5,
    }


def save(runtime, raw):
    (runtime.origin / ".koder/settings.local.json").write_text(json.dumps({"sandbox": raw}))


@pytest.mark.asyncio
async def test_reload_selects_requested_bootstrap_and_plain_reload_does_not_execute_it(
    maintenance, monkeypatch
):
    env = maintenance
    raw, _, _ = await configure(
        env.runtime, monkeypatch, bootstrap={"steps": [step("old-bootstrap")]}
    )
    raw["bootstrap"] = {"steps": [step("requested-bootstrap")]}
    save(env.runtime, raw)
    output = await maintenance_command(env.runtime, ["--reload", "--step", "1"])
    assert env.owner.maintenance.stage == "complete", output
    assert (env.root / "repo/requested-bootstrap").read_text() == "executed"
    assert not (env.root / "repo/old-bootstrap").exists()
    assert "Bootstrap step executed: 1" in output
    raw["bootstrap"] = {"steps": [step("pending-bootstrap")]}
    save(env.runtime, raw)
    output = await maintenance_command(env.runtime, ["--reload"])
    assert env.owner.maintenance.stage == "complete", output
    assert not (env.root / "repo/pending-bootstrap").exists()
    assert "Configured bootstrap steps executed: none" in output
    assert env.owner.plan.config.bootstrap[0].argv == tuple(raw["bootstrap"]["steps"][0]["argv"])


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
async def test_reload_changed_recipe_rebuilds_current_w_and_persists_new_binding(
    runtime_package, monkeypatch
):
    runtime, env, _ = runtime_package
    capabilities = {
        "tools": {"skillSource": "package-skill", **deepcopy(DECLARATION["declaration"])}
    }
    raw, _, _ = await configure(
        runtime, monkeypatch, backend="unix-local", capabilities=capabilities
    )
    runtime.backend_control.verify = AsyncMock()
    runtime.backend_control.workload_environment = {}
    runtime.backend_control.preparation_environment = AsyncMock(
        return_value={"test_adapter": "unix-sdk"}
    )
    package = env.package
    from pathlib import Path

    root = Path(env.session.state.manifest.root) / package.root
    (root / "value.bin").chmod(0o644)
    (root / "value.bin").write_bytes(b"workspace-input")
    (env.entry.package / "value.bin").write_bytes(b"host-input")
    old_binding, old_revision = package.binding_digest, package.record["revision"]
    budget = runtime.prepared.input_budget.summary()
    raw["capabilities"]["tools"]["setup"][0]["argv"][2] += (
        "; Path('recipe-tag').write_text('new recipe')"
    )
    save(runtime, raw)
    monkeypatch.setattr(
        runtime,
        "_read_source",
        AsyncMock(side_effect=AssertionError("recipe change must not refresh H")),
    )

    result = await runtime.reload_configuration()

    assert result.stage == "complete" and runtime.control.model_allowed
    assert (root / "deps/installed").read_bytes() == b"workspace-input"
    assert (root / "recipe-tag").read_text() == "new recipe"
    assert package.record["revision"] == old_revision and package.binding_digest != old_binding
    assert package.record["binding_digest"] == package.binding_digest
    assert package.record["preparation_context"]["recipe_digest"] == _digest(
        [asdict(item) for item in package.declaration.setup]
    )
    assert runtime.prepared.input_budget.summary() == budget
    restored = runtime_for(
        env.binding,
        capabilities=raw["capabilities"],
        local={"package-skill": env.entry},
        generation="reopened",
        recovery={
            "content": {"packages": env.packages.saved_state()},
            "control": {"identity": {"generation": runtime.control.identity.generation}},
        },
    )
    await restored.capability_packages.configure({}, restoring=True)
    assert (
        restored.capability_packages.packages["tools"].record["binding_digest"]
        == package.binding_digest
    )
    restored.capability_packages.cleanup()


@pytest.mark.asyncio
async def test_reload_credentials_need_separate_consent_and_keep_parent_scope(
    maintenance, monkeypatch, tmp_path
):
    env = maintenance
    runtime = env.runtime
    old_ref, new_ref = SecretRef("reload/old"), SecretRef("reload/new")
    old_binding = {
        "id": "api",
        "kind": "host_auth",
        "source": {"secretRef": old_ref.uri},
        "allowedHosts": ["api.test"],
        "phases": ["run"],
        "auth": {"type": "bearer"},
    }
    prepare_access = runtime._prepare_phase_access
    raw, _, _ = await configure(runtime, monkeypatch, credentials={"bindings": [old_binding]})
    vault = SecretStore(tmp_path / "reload-vault.enc")
    await vault.unlock(UnlockSource.passphrase(b"synthetic reload passphrase"))
    await vault.put(CredentialRecord(old_ref, "old synthetic token"))
    await vault.put(CredentialRecord(new_ref, "new synthetic token"))
    new_revision = (await vault.get(new_ref)).revision
    gate = EgressGate(vault)
    controls = SandboxControlRuntime(vault=vault)
    controls._egress = gate
    runtime.control_runtime = controls
    runtime._prepare_phase_access = prepare_access
    await runtime._prepare_phase_access()
    old_access = runtime.phase_access
    requested = deepcopy(raw)
    requested["credentials"]["bindings"][0]["source"]["secretRef"] = new_ref.uri
    requested["credentials"]["bindings"][0]["allowedHosts"] = ["api.test", "extra.test"]
    new_binding = SandboxPolicy.from_config(requested).enhancement.credentials[0]
    bound = AuthorityBound(
        "parent",
        replace(
            env.owner.plan.config,
            credentials=(
                *env.owner.plan.config.credentials,
                replace(new_binding, allowed_hosts=("api.test",)),
            ),
        ),
    )
    env.owner.plan = replace(env.owner.plan, authority_bounds=(bound,))
    runtime.execution_plan = env.owner.plan
    previous_plan = env.owner.plan
    save(runtime, requested)
    reads = AsyncMock(wraps=vault.get)
    monkeypatch.setattr(vault, "get", reads)

    async def decline_scope(tool, *_args):
        return tool != "sandbox_credentials"

    token = set_tool_permission_context(env.permissions, approver=decline_scope)
    try:
        with pytest.raises(PermissionError, match="scope was not approved"):
            await runtime.reload_configuration()
        assert env.owner.plan is previous_plan and env.owner.maintenance is None
        reads.assert_not_awaited()
    finally:
        reset_tool_permission_context(token)
    token = set_tool_permission_context(
        env.permissions,
        approver=AsyncMock(return_value=True),
        denied_tools={"sandbox_credentials": "credential use denied"},
    )
    try:
        with pytest.raises(PermissionError, match="credential use denied"):
            await runtime.reload_configuration()
        reads.assert_not_awaited()
        assert env.owner.plan is previous_plan
    finally:
        reset_tool_permission_context(token)
    try:
        await runtime.reload_configuration()
        assert env.owner.model_allowed
        assert env.owner.plan.config.credentials[0].secret_ref == new_ref.uri
        assert env.owner.plan.config.credentials[0].allowed_hosts == ("api.test",)
        assert runtime.phase_access.credential_revisions == ((new_ref.uri, new_revision),)
        with pytest.raises(PermissionError):
            env.owner.recheck(old_access.admission)
        scopes = [
            arguments for name, arguments, _ in env.approvals if name == "sandbox_credentials"
        ]
        assert scopes[-1]["credential_grants"]["api"] == [("run", "api.test", "auth")]
        assert "new synthetic token" not in repr(env.approvals)
        assert "old synthetic token" not in repr(env.approvals)
    finally:
        await controls.aclose()
        await vault.lock()
