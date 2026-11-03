import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.authority import AuthorityBound, credential_grants
from koder_agent.harness.sandbox.config import CredentialAuth, parse_sandbox_config
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    SandboxControlRuntime,
)
from koder_agent.harness.sandbox.credential_approval import authorize_credential_scope
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)


def sandbox(tmp_path, *, runtime=None):
    origin = tmp_path / "project"
    (origin / ".koder").mkdir(parents=True, exist_ok=True)
    raw = {
        "version": 1,
        "enabled": True,
        "network": {"mode": "restricted", "allowedHosts": ["api.example"]},
        "credentials": {
            "bindings": [
                {
                    "id": "api",
                    "kind": "sandbox_env",
                    "env": "API_TOKEN",
                    "source": {"secretRef": "vault://api/key"},
                    "allowedHosts": ["api.example"],
                    "phases": ["run"],
                }
            ]
        },
    }
    (origin / ".koder/settings.json").write_text(json.dumps({"sandbox": raw}))
    control = SimpleNamespace(revoked=False)

    def check():
        if control.revoked:
            raise ControlDeniedError("revoked")

    control.require_initializing = check

    async def check_policy():
        pass

    return SimpleNamespace(
        execution_plan=ExecutionPlan("test", "policy", parse_sandbox_config(raw), "HostToolsOnly"),
        origin=origin,
        settings_origin=origin,
        settings_overrides=None,
        authority_parent=None,
        control_runtime=runtime or SandboxControlRuntime(),
        control=control,
        check_policy=check_policy,
        _credential_scope_authorized=False,
    )


@pytest.mark.asyncio
async def test_project_reference_is_not_credential_use_authority(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    value = sandbox(tmp_path)
    token = set_tool_permission_context(None)
    try:
        with pytest.raises(PermissionError, match="explicit approval"):
            await authorize_credential_scope(value)
        assert not value._credential_scope_authorized
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_exact_scope_consent_is_cached_for_this_process_and_includes_bounds(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    value = sandbox(tmp_path)
    decisions = []

    async def approve(tool, arguments, decision):
        decisions.append((tool, arguments, decision.reason))
        return True

    token = set_tool_permission_context(SimpleNamespace(), approver=approve)
    try:
        await authorize_credential_scope(value)
        await authorize_credential_scope(value)
        assert len(decisions) == 1
        assert decisions[0][0] == "sandbox_credentials"
        assert decisions[0][1]["credential_grants"]["api"]
        bound = AuthorityBound("parent", value.execution_plan.config)
        value.execution_plan = replace(value.execution_plan, authority_bounds=(bound,))
        await authorize_credential_scope(value)
        assert len(decisions) == 2
        assert decisions[-1][1]["network_bounds"]
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_legacy_consent_identity_is_preserved_and_gateway_selection_requires_consent(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    value = sandbox(tmp_path)
    network = {
        "mode": "restricted",
        "allowedHosts": ["api.example"],
        "rules": [{"id": "api", "host": "api.example"}],
        "transport": "proxy",
    }
    config = replace(
        value.execution_plan.config,
        network=parse_sandbox_config({"version": 1, "enabled": True, "network": network}).network,
        credentials=(
            replace(
                value.execution_plan.config.credentials[0],
                kind="host_auth",
                env=None,
                auth=CredentialAuth(),
            ),
        ),
    )
    bound = AuthorityBound("parent", config)
    value.execution_plan = replace(value.execution_plan, config=config, authority_bounds=(bound,))
    # Network payload captured from the pre-gateway implementation at 786b50787a5d.
    legacy_network = {
        "run": {
            "mode": "restricted",
            "allowed_hosts": ["api.example"],
            "denied_hosts": [],
            "rules": [
                {
                    "id": "api",
                    "host": "api.example",
                    "scheme": "https",
                    "port": 443,
                    "methods": None,
                    "path_prefixes": None,
                    "query_keys": None,
                    "allowed_networks": [],
                    "connect_timeout_seconds": 10,
                    "read_timeout_seconds": 30,
                    "request_timeout_seconds": 30,
                    "max_request_bytes": 1048576,
                    "max_response_bytes": 10485760,
                    "max_concurrent_requests": 8,
                }
            ],
        },
        "setup": {"mode": "disabled", "allowed_hosts": [], "denied_hosts": [], "rules": []},
        "transport": "proxy",
        "tls_inspection": "all",
        "enforcement": "required",
        "tool_coverage": "managed",
    }
    payload = {
        "settings_origin": str(value.settings_origin),
        "credentials": [
            {
                "id": "api",
                "kind": "host_auth",
                "secret_ref": "vault://api/key",
                "allowed_hosts": ["api.example"],
                "phases": ["run"],
                "env": None,
                "inject_header": True,
                "inject_body": False,
                "auth": {"type": "bearer", "header": "Authorization", "username": None},
            }
        ],
        "network": legacy_network,
        "network_bounds": [legacy_network],
        "credential_grants": {
            binding.id: sorted(credential_grants(binding, (bound,)))
            for binding in config.credentials
        },
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    value.control_runtime._credential_scope_consents.add(digest)
    token = set_tool_permission_context(None)
    try:
        await authorize_credential_scope(value)
        assert value._credential_scope_authorized
        selected = replace(config, network=replace(config.network, gateway_rules=("api",)))
        value.execution_plan = replace(value.execution_plan, config=selected)
        value._credential_scope_authorized = False
        with pytest.raises(PermissionError, match="explicit approval"):
            await authorize_credential_scope(value)
        assert not value._credential_scope_authorized
        value.execution_plan = replace(
            value.execution_plan,
            config=config,
            authority_bounds=(AuthorityBound("parent", selected),),
        )
        with pytest.raises(PermissionError, match="explicit approval"):
            await authorize_credential_scope(value)
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("field,scope", [("service", "execute-api"), ("region", "eu-west-1")])
async def test_sigv4_signing_scope_change_requires_new_consent(tmp_path, monkeypatch, field, scope):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    value = sandbox(tmp_path)
    binding = replace(
        value.execution_plan.config.credentials[0],
        kind="host_auth",
        env=None,
        auth=CredentialAuth("sigv4", service="s3", region="us-east-1"),
    )
    value.execution_plan = replace(
        value.execution_plan, config=replace(value.execution_plan.config, credentials=(binding,))
    )
    decisions = []

    async def approve(tool, arguments, decision):
        decisions.append(arguments)
        return True

    token = set_tool_permission_context(SimpleNamespace(), approver=approve)
    try:
        await authorize_credential_scope(value)
        assert decisions[0]["credentials"][0]["auth"][field] == getattr(binding.auth, field)
        value.execution_plan = replace(
            value.execution_plan,
            config=replace(
                value.execution_plan.config,
                credentials=(replace(binding, auth=replace(binding.auth, **{field: scope})),),
            ),
        )
        await authorize_credential_scope(value)
        await authorize_credential_scope(value)
        assert len(decisions) == 2
        assert len(value.control_runtime._credential_scope_consents) == 2
        assert decisions[1]["credentials"][0]["auth"][field] == scope
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_revocation_while_approval_waits_never_opens_vault_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    value = sandbox(tmp_path)

    async def approve(*args):
        value.control.revoked = True
        return True

    token = set_tool_permission_context(SimpleNamespace(), approver=approve)
    try:
        with pytest.raises(ControlDeniedError):
            await authorize_credential_scope(value)
        assert not value._credential_scope_authorized
        assert not value.control_runtime._credential_scope_consents
    finally:
        reset_tool_permission_context(token)
