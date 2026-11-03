from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.authority import AuthorityBound, credential_grants
from koder_agent.harness.sandbox.config import (
    CredentialAuth,
    config_digest_data,
    parse_sandbox_config,
)
from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox_settings import resolve_sandbox_policy


def test_selective_connect_is_explicit_proxy_and_keeps_http_restrictions():
    network = {
        "transport": "proxy",
        "tlsInspection": "selective",
        "mode": "restricted",
        "allowedHosts": ["api.test"],
        "rules": [
            {
                "id": "api",
                "host": "api.test",
                "methods": ["GET"],
                "pathPrefixes": ["/read"],
                "queryKeys": [],
            }
        ],
    }
    value = parse_sandbox_config({"enabled": True, "version": 1, "network": network})
    assert value.network.tls_inspection == "selective"
    (rule,) = value.network.run.rules
    assert (rule.methods, rule.path_prefixes, rule.query_keys) == (("GET",), ("/read",), ())
    for transport in ("auto", "host_tools", "native"):
        with pytest.raises(ValueError, match="selective requires explicit transport"):
            parse_sandbox_config(
                {"enabled": True, "version": 1, "network": {**network, "transport": transport}}
            )


def config(**values):
    return SandboxPolicy.from_config({"version": 1, "enabled": True, **values}).enhancement


def test_explicit_proxy_route_preserves_default_identity_and_requires_literal_tls_route():
    baseline = config(network={"transport": "proxy"})
    # Captured from the preceding config schema before proxyRoute existed.
    assert (
        hashlib.sha256(
            json.dumps(config_digest_data(baseline), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == "90872dcc9fa1dbb776e8904c38e3eb38647312654c4130c121c47998b56e773f"
    )
    route = {"bindAddress": "0.0.0.0", "advertisedAddress": "192.0.2.1"}
    requested = config(network={"transport": "proxy", "proxyRoute": route})
    assert requested.network.proxy_route.bind_address == "0.0.0.0"
    assert requested.network.proxy_route.advertised_address == "192.0.2.1"
    assert config_digest_data(requested) != config_digest_data(baseline)
    with pytest.raises(ValueError, match="explicit transport"):
        config(network={"proxyRoute": route})
    for invalid in (
        {**route, "bindAddress": "localhost"},
        {**route, "advertisedAddress": "0.0.0.0"},
    ):
        with pytest.raises(ValueError, match="literal usable IPv4"):
            config(network={"transport": "proxy", "proxyRoute": invalid})


def test_defaults_are_separate_phase_policies_with_active_task_idle_contract():
    value = config()
    assert value.version == 1
    assert value.network.run.mode == value.network.setup.mode == "disabled"
    assert value.network.transport == "auto"
    assert value.network.gateway_rules == ()
    assert value.network.tls_inspection == "all"
    assert value.limits.command_timeout_seconds == 120
    assert value.limits.max_command_timeout_seconds == 600
    assert value.limits.setup_timeout_seconds == 600
    assert value.limits.workspace_idle_timeout_seconds == 3600
    assert value.limits.workspace_ttl_seconds is None
    assert value.limits.idle_network_lock_seconds is None
    assert value.limits.max_concurrent_commands == 4
    assert value.audit.queue_size == 4096
    assert value.audit.max_event_bytes == 8192
    assert value.audit.max_bytes == 104857600
    with pytest.raises(FrozenInstanceError):
        value.network.run.mode = "enabled"


@pytest.mark.parametrize("phase", ["setup", "run"])
def test_gateway_selects_existing_rules_without_adding_stage_authority(phase):
    stage = {
        "mode": "restricted",
        "allowedHosts": ["api.example"],
        "rules": [{"id": "models/read β", "host": "api.example", "methods": ["GET"]}],
    }
    network = {"transport": "proxy", **({"setup": stage} if phase == "setup" else stage)}
    baseline = config(network=network)
    selected = config(network={**network, "gatewayRules": ["models/read β"]})
    assert selected.network.gateway_rules == ("models/read β",)
    assert selected.network.run == baseline.network.run
    assert selected.network.setup == baseline.network.setup
    absent_stage = selected.network.run if phase == "setup" else selected.network.setup
    assert absent_stage.mode == "disabled" and absent_stage.rules == ()


@pytest.mark.parametrize("transport", [None, "auto", "host_tools", "native"])
def test_gateway_requires_explicit_proxy_transport(transport):
    network = {
        "mode": "enabled",
        "rules": [{"id": "api", "host": "api.example"}],
    }
    if transport is not None:
        network["transport"] = transport
    assert config(network={**network, "gatewayRules": []}) == config(network=network)
    with pytest.raises(ValueError, match="gatewayRules requires explicit transport: proxy"):
        config(network={**network, "gatewayRules": ["api"]})


@pytest.mark.parametrize(
    "selection,message",
    [
        (["missing"], "existing setup or run rules"),
        (["api", "api"], "duplicate"),
        ("api", "must be an array"),
        ([None], "nonempty string"),
        ([""], "nonempty string"),
        (["api\n"], "control characters"),
    ],
)
def test_gateway_rule_selection_is_validated(selection, message):
    with pytest.raises(ValueError, match=message):
        config(
            network={
                "mode": "enabled",
                "transport": "proxy",
                "rules": [{"id": "api", "host": "api.example"}],
                "gatewayRules": selection,
            }
        )


def test_gateway_rule_selection_is_bounded():
    rules = [{"id": str(index), "host": f"h{index}.example"} for index in range(129)]
    network = {"mode": "enabled", "transport": "proxy", "rules": rules}
    assert (
        len(
            config(
                network={**network, "gatewayRules": [str(i) for i in range(128)]}
            ).network.gateway_rules
        )
        == 128
    )
    with pytest.raises(ValueError, match="exceeds 128 routes"):
        config(network={**network, "gatewayRules": [str(i) for i in range(129)]})


def test_gateway_keeps_existing_policy_identities_until_selected():
    raw = {
        "version": 1,
        "enabled": True,
        "network": {
            "mode": "restricted",
            "allowedHosts": ["api.example"],
            "rules": [{"id": "api", "host": "api.example"}],
            "transport": "proxy",
        },
    }
    policy = SandboxPolicy.from_config(raw)
    # Captured from the unchanged config/digest implementation at 786b50787a5d.
    old_policy_digest = "64de39805a5d8384573232f03f2b6612a4bc7a92b16ca2fa7747fc086fdb7a2e"
    old_authority_digest = "1006d9c5e1b6bc0c0ff7e269c73f067af193e37f03178185d74ace605a1fd8cb"
    assert policy.raw == raw
    assert sandbox_policy_digest(policy) == old_policy_digest
    assert AuthorityBound("policy", policy.enhancement).digest == old_authority_digest
    selected = SandboxPolicy.from_config(
        {**raw, "network": {**raw["network"], "gatewayRules": ["api"]}}
    )
    assert sandbox_policy_digest(selected) != old_policy_digest
    assert AuthorityBound("policy", selected.enhancement).digest != old_authority_digest
    exact = SandboxPolicy.from_config(
        {
            **raw,
            "network": {
                **raw["network"],
                "rules": [{"id": "api", "host": "api.example", "exactPaths": ["/read"]}],
            },
        }
    )
    assert sandbox_policy_digest(exact) != old_policy_digest
    assert AuthorityBound("policy", exact.enhancement).digest != old_authority_digest


def test_gateway_environment_cannot_shadow_managed_route_delivery():
    environment = {"environment": {"value": {"KODER_GATEWAY_ROUTES": "untrusted"}}}
    network = {
        "transport": "proxy",
        "mode": "enabled",
        "rules": [{"id": "api", "host": "api.example"}],
    }
    assert config(network=network, manifest=environment).network.gateway_rules == ()
    with pytest.raises(ValueError, match="KODER_GATEWAY_ROUTES conflicts with managed gateway"):
        config(network={**network, "gatewayRules": ["api"]}, manifest=environment)


def test_input_limit_configuration_is_explicit_and_validated():
    inputs = config(
        limits={
            "inputs": {
                "maxBytes": 1024,
                "maxFileBytes": 128,
                "maxEntries": 10,
                "stagingBytes": 512,
                "timeoutSeconds": 2.5,
            }
        }
    ).limits.inputs
    assert (inputs.max_bytes, inputs.max_file_bytes, inputs.max_entries) == (1024, 128, 10)
    assert (inputs.staging_bytes, inputs.timeout_seconds) == (512, 2.5)
    for invalid in ({"maxBytes": 0}, {"maxEntries": True}, {"unknownBudget": 2}):
        with pytest.raises(ValueError, match="sandbox.limits.inputs"):
            config(limits={"inputs": invalid})


def test_disabling_top_level_v1_preserves_configuration_for_reenable(tmp_path, monkeypatch):
    from koder_agent.harness.sandbox_settings import update_local_sandbox_settings

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    root = tmp_path / "project"
    (root / ".koder").mkdir(parents=True)
    path = root / ".koder/settings.local.json"
    path.write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "version": 1,
                    "backend": "docker",
                    "network": {"mode": "disabled"},
                }
            }
        )
    )
    update_local_sandbox_settings(root, enabled=False)
    disabled = resolve_sandbox_policy(root)
    assert not disabled.enabled and disabled.enhancement is None
    assert json.loads(path.read_text())["sandbox"]["version"] == 1
    update_local_sandbox_settings(root, enabled=True)
    assert resolve_sandbox_policy(root).enhancement is not None


def test_rule_and_credential_contracts_are_normalized_and_frozen():
    value = config(
        network={
            "mode": "restricted",
            "allowedHosts": ["BÜCHER.example.", "api.example"],
            "deniedHosts": ["blocked.example"],
            "rules": [
                {
                    "id": "api-read",
                    "host": "API.EXAMPLE",
                    "methods": ["GET"],
                    "pathPrefixes": ["/v1/items/"],
                    "queryKeys": ["page"],
                    "allowedNetworks": ["10.2.0.0/16"],
                    "requestTimeoutSeconds": 10,
                }
            ],
        },
        credentials={
            "bindings": [
                {
                    "id": "api-key",
                    "kind": "sandbox_env",
                    "source": {"secretRef": "vault://api/work"},
                    "env": "API_KEY",
                    "allowedHosts": ["api.example"],
                    "phases": ["run"],
                    "inject": {"header": True, "body": True},
                }
            ]
        },
    )
    assert value.network.run.allowed_hosts == ("xn--bcher-kva.example", "api.example")
    assert value.network.setup.allowed_hosts == ()
    rule = value.network.run.rules[0]
    assert (rule.scheme, rule.port, rule.methods, rule.query_keys) == (
        "https",
        443,
        ("GET",),
        ("page",),
    )
    assert rule.allowed_networks == ("10.2.0.0/16",)
    binding = value.credentials[0]
    assert binding.secret_ref == "vault://api/work"
    assert binding.env == "API_KEY" and binding.inject_body


@pytest.mark.parametrize(
    "values,message",
    [
        ({"version": 2}, "sandbox.version"),
        ({"version": True}, "sandbox.version"),
        ({"mode": "workspace-wriet"}, "valid sandbox.mode"),
        ({"executionMode": "shell"}, "executionMode"),
        ({"network": {"transport": "gateway"}}, "transport"),
        ({"network": {"tlsInspection": "selective"}}, "selective"),
        ({"network": {"allowPackageManagers": True}}, "unsupported sandbox.network"),
        ({"limits": {"workspaceTtlSeconds": 0}}, "positive"),
        ({"limits": {"commandTimeoutSeconds": 601}}, "exceeds"),
        ({"limits": {"resources": {"memoryMiB": True}}}, "positive integer"),
        ({"limits": {"workspaceIdleTimeoutSeconds": float("nan")}}, "positive"),
        ({"audit": {"queueSize": -1}}, "positive integer"),
        ({"bootstrap": {"maintenance": True}}, "unsupported"),
        (
            {"capabilities": {"test": {"manifestTarget": "input", "skillSource": "test"}}},
            "exactly one",
        ),
        ({"capabilities": {"test": {"manifestTarget": "../secret"}}}, "relative root"),
    ],
)
def test_invalid_or_later_configuration_never_silently_falls_back(values, message):
    with pytest.raises(ValueError, match=message):
        config(**values)


def test_enhancement_fields_without_version_are_rejected_but_legacy_stays_legacy():
    assert parse_sandbox_config({"enabled": True, "networkAccess": True}) is None
    with pytest.raises(ValueError, match="require sandbox.version"):
        SandboxPolicy.from_config({"enabled": True, "network": {"mode": "restricted"}})
    with pytest.raises(ValueError, match="sandbox.security/files"):
        SandboxPolicy.from_config({"enabled": True, "security": {"version": 1}})
    legacy = SandboxPolicy.from_config({"enabled": True, "allowedDomains": ["*.example"]})
    assert legacy.version is None
    assert legacy.allowed_domains == ("*.example",)


def test_equivalent_legacy_fields_normalize_without_expanding_scope():
    policy = SandboxPolicy.from_config(
        {
            "version": 1,
            "enabled": True,
            "networkAccess": True,
            "allowedDomains": ["API.EXAMPLE"],
            "deniedDomains": ["bad.example"],
            "network": {"mode": "restricted", "allowedHosts": ["api.example"]},
        }
    )
    assert policy.network_access is True
    assert policy.allowed_domains == ("api.example",)
    assert policy.enhancement.network.run.denied_hosts == ("bad.example",)
    assert "networkAccess" not in policy.raw
    assert "allowedDomains" not in policy.raw
    with pytest.raises(ValueError, match="conflicts"):
        config(networkAccess=False, network={"mode": "enabled"})
    with pytest.raises(ValueError, match="conflicts"):
        config(allowedDomains=["api.example"], network={"allowedHosts": ["other.example"]})
    with pytest.raises(ValueError, match="exact host"):
        config(networkAccess=True, allowedDomains=["*.example"])


def test_rules_cannot_open_hosts_or_overlap_but_disjoint_methods_and_segments_work():
    base = {"mode": "restricted", "allowedHosts": ["api.example"]}
    with pytest.raises(ValueError, match="unapproved host"):
        config(network={**base, "rules": [{"id": "x", "host": "other.example"}]})
    with pytest.raises(ValueError, match="overlapping"):
        config(
            network={
                **base,
                "rules": [
                    {"id": "x", "host": "api.example", "pathPrefixes": ["/repos"]},
                    {"id": "y", "host": "api.example", "pathPrefixes": ["/repos/private"]},
                ],
            }
        )
    value = config(
        network={
            **base,
            "rules": [
                {"id": "x", "host": "api.example", "methods": ["GET"], "pathPrefixes": ["/repos"]},
                {"id": "y", "host": "api.example", "methods": ["POST"], "pathPrefixes": ["/repos"]},
                {"id": "z", "host": "api.example", "pathPrefixes": ["/repository"]},
            ],
        }
    )
    assert len(value.network.run.rules) == 3


@pytest.mark.parametrize(
    "path",
    ["/../secret", "/x/%2e%2e/secret", "/x%2fsecret", "/x%252fsecret", "/x\\secret", "//host/path"],
)
def test_ambiguous_path_prefixes_are_rejected(path):
    with pytest.raises(ValueError, match="ambiguous"):
        config(
            network={
                "mode": "enabled",
                "rules": [{"id": "x", "host": "api.example", "pathPrefixes": [path]}],
            }
        )


@pytest.mark.parametrize("phase", ["setup", "run"])
def test_exact_paths_preserve_wire_spelling_and_only_selected_stage_digest(phase):
    paths = ["/@koder-test%2fprobe", "/@koder-test%2Fprobe", "/read", "/name%20with%20space"]
    stage = {
        "mode": "restricted",
        "allowedHosts": ["api.example"],
        "rules": [{"id": "api", "host": "api.example"}],
    }
    legacy = config(network={**stage, "setup": stage})
    for name in ("setup", "run"):
        assert "exact_paths" not in config_digest_data(legacy)["network"][name]["rules"][0]
    selected = {**stage, "rules": [{**stage["rules"][0], "exactPaths": paths}]}
    network = {**stage, "setup": selected} if phase == "setup" else {**selected, "setup": stage}
    value = config(network=network)
    (rule,) = getattr(value.network, phase).rules
    assert rule.exact_paths == tuple(paths)
    assert rule.path_prefixes is None
    assert config_digest_data(value)["network"][phase]["rules"][0]["exact_paths"] == tuple(paths)
    other = "run" if phase == "setup" else "setup"
    assert (
        config_digest_data(value)["network"][other] == config_digest_data(legacy)["network"][other]
    )


@pytest.mark.parametrize(
    "path",
    [
        "relative",
        "//host/path",
        "/%2fhost/path",
        "/x%2f../secret",
        "/x/./secret",
        "/x%2ejson",
        "/x%5csecret",
        "/x%252fsecret",
        "/x\\secret",
        "/x%",
        "/x%2",
        "/x%GG",
        "/x%FF",
        "/x%00",
        "/x%7F",
        "/x\x7f",
        "/x?query",
        "/x#fragment",
        "/a b",
        "/中文",
        "/%61",
        "/%3a",
        "/%c3%a9",
    ],
)
def test_exact_paths_reject_ambiguous_or_noncanonical_wire_paths(path):
    with pytest.raises(ValueError, match="exactPaths"):
        config(
            network={
                "mode": "enabled",
                "rules": [{"id": "api", "host": "api.example", "exactPaths": [path]}],
            }
        )


@pytest.mark.parametrize(
    "scope",
    [{"exactPaths": []}, {"exactPaths": ["/read"], "pathPrefixes": ["/read"]}],
)
def test_exact_paths_must_be_nonempty_and_exclusive_with_prefixes(scope):
    with pytest.raises(ValueError, match="exactPaths"):
        config(
            network={"mode": "enabled", "rules": [{"id": "api", "host": "api.example", **scope}]}
        )


@pytest.mark.parametrize(
    ("left", "right", "overlaps"),
    [
        ({"exactPaths": ["/read"]}, {"exactPaths": ["/read", "/other"]}, True),
        ({"exactPaths": ["/read"]}, {"exactPaths": ["/read/child"]}, False),
        ({"exactPaths": ["/read/child"]}, {"pathPrefixes": ["/read"]}, True),
        ({"pathPrefixes": ["/read"]}, {"exactPaths": ["/reader"]}, False),
        ({"exactPaths": ["/name%20with%20space"]}, {"pathPrefixes": ["/name with space"]}, True),
        ({"exactPaths": ["/read"]}, {}, True),
        ({"exactPaths": ["/@koder-test%2fprobe"]}, {}, False),
        ({"pathPrefixes": ["/"]}, {"exactPaths": ["/@koder-test%2fprobe"]}, False),
        ({"exactPaths": ["/@koder-test%2fprobe"]}, {"exactPaths": ["/@koder-test%2fprobe"]}, True),
        ({"exactPaths": ["/@koder-test%2fprobe"]}, {"exactPaths": ["/@koder-test%2Fprobe"]}, False),
        (
            {"exactPaths": ["/read"], "methods": ["GET"]},
            {"exactPaths": ["/read"], "methods": ["POST"]},
            False,
        ),
    ],
)
def test_exact_rule_overlap_follows_wire_paths_and_legacy_prefix_matching(left, right, overlaps):
    network = {
        "mode": "enabled",
        "rules": [
            {"id": "left", "host": "api.example", **left},
            {"id": "right", "host": "api.example", **right},
        ],
    }
    if overlaps:
        with pytest.raises(ValueError, match="overlapping"):
            config(network=network)
    else:
        assert len(config(network=network).network.run.rules) == 2


@pytest.fixture
def host_auth_binding():
    return {
        "id": "key",
        "kind": "host_auth",
        "source": {"secretRef": "vault://api/work"},
        "allowedHosts": ["api.example"],
    }


def test_credentials_do_not_accept_direct_secrets_or_conflicting_auth(host_auth_binding):
    binding = host_auth_binding
    with pytest.raises(ValueError, match="Vault record"):
        config(credentials={"bindings": [{**binding, "source": {"secretRef": "plaintext"}}]})
    for ref in ("vault://api//work", "vault://api/../work", "vault://api/./work", "vault://api/"):
        with pytest.raises(ValueError, match="Vault record"):
            config(credentials={"bindings": [{**binding, "source": {"secretRef": ref}}]})
    for header in (
        "Host",
        "Proxy-Authorization",
        "Connection",
        "Content-Length",
        "Transfer-Encoding",
    ):
        with pytest.raises(ValueError, match="authentication header"):
            config(
                credentials={
                    "bindings": [{**binding, "auth": {"type": "header", "header": header}}]
                }
            )
    value = config(
        credentials={"bindings": [{**binding, "auth": {"type": "basic", "username": "koder"}}]}
    )
    assert value.credentials[0].auth.username == "koder"
    env = {**binding, "kind": "sandbox_env", "env": "API_KEY"}
    with pytest.raises(ValueError, match="managed proxy/TLS"):
        config(credentials={"bindings": [{**env, "env": "https_proxy"}]})
    with pytest.raises(ValueError, match="managed proxy/TLS"):
        config(credentials={"bindings": [{**env, "env": "KODER_GATEWAY_ROUTES"}]})
    with pytest.raises(ValueError, match="managed proxy/TLS"):
        config(credentials={"bindings": [{**env, "env": "NODE_EXTRA_CA_CERTS"}]})
    with pytest.raises(ValueError, match="conflicting credential"):
        config(credentials={"bindings": [binding, {**env, "id": "other"}]})
    with pytest.raises(ValueError, match="conflicts with sandbox.manifest"):
        config(
            credentials={"bindings": [env]},
            manifest={"environment": {"value": {"API_KEY": "direct"}}},
        )


def test_sigv4_auth_binds_service_and_region_to_parent_authority(host_auth_binding):
    value = config(
        credentials={
            "bindings": [
                {
                    **host_auth_binding,
                    "auth": {"type": "sigv4", "service": "execute-api", "region": "us-east-1"},
                }
            ]
        }
    )
    (binding,) = value.credentials
    assert binding.auth == CredentialAuth(
        "sigv4", "Authorization", None, "execute-api", "us-east-1"
    )
    parent = AuthorityBound("parent", value)
    assert credential_grants(binding, (parent,)) == frozenset({("run", "api.example", "auth")})
    for field, scope in (("service", "s3"), ("region", "eu-west-1")):
        changed = replace(binding, auth=replace(binding.auth, **{field: scope}))
        child_config = replace(value, credentials=(changed,))
        assert config_digest_data(child_config)["credentials"][0]["auth"][field] == scope
        assert AuthorityBound("child", child_config).digest != parent.digest
        assert not credential_grants(changed, (parent,))


@pytest.mark.parametrize(
    "auth,field",
    [
        ({"type": "sigv4", "region": "us-east-1"}, "service"),
        ({"type": "sigv4", "service": "s3"}, "region"),
        ({"type": "sigv4", "service": "S3", "region": "us-east-1"}, "service"),
        ({"type": "sigv4", "service": "s3", "region": "us-éast-1"}, "region"),
        ({"type": "sigv4", "service": "s3", "region": "a" * 64}, "region"),
        (
            {"type": "sigv4", "service": "s3", "region": "us-east-1", "header": "X-Key"},
            "header",
        ),
        (
            {"type": "sigv4", "service": "s3", "region": "us-east-1", "username": None},
            "username",
        ),
        ({"type": "bearer", "service": "s3"}, "service"),
        ({"type": "basic", "username": "koder", "region": "us-east-1"}, "region"),
        ({"type": "header", "header": "X-Key", "service": None}, "service"),
    ],
)
def test_sigv4_auth_rejects_missing_invalid_or_unrelated_scope(host_auth_binding, auth, field):
    with pytest.raises(ValueError, match=field):
        config(credentials={"bindings": [{**host_auth_binding, "auth": auth}]})


def test_legacy_host_auth_keeps_positional_fields_and_policy_identities(host_auth_binding):
    positional = CredentialAuth("basic", "Authorization", "koder")
    assert (positional.username, positional.service, positional.region) == ("koder", None, None)
    policy = SandboxPolicy.from_config(
        {"version": 1, "enabled": True, "credentials": {"bindings": [host_auth_binding]}}
    )
    assert config_digest_data(policy.enhancement)["credentials"][0]["auth"] == {
        "type": "bearer",
        "header": "Authorization",
        "username": None,
    }
    # Captured from the unchanged host-auth digest implementation before SigV4 fields.
    assert (
        sandbox_policy_digest(policy)
        == "897b003c7b544a885eb74d0f82916d7116d16a055e8be70cf91c40dae42cc912"
    )
    assert (
        AuthorityBound("policy", policy.enhancement).digest
        == "9e2876bc7ca4e7fb09dfbc7e1e87e70f292343ff48f0d2b1724683292f88b897"
    )


def test_bootstrap_fetch_and_packages_are_explicitly_bound_to_setup():
    fetch = {
        "kind": "fetch_artifact",
        "ruleId": "wheels",
        "path": "locked.whl",
        "sha256": "a" * 64,
        "destination": "inputs/locked.whl",
    }
    with pytest.raises(ValueError, match="SETUP rule"):
        config(bootstrap={"steps": [fetch]})
    value = config(
        network={
            "setup": {
                "mode": "restricted",
                "allowedHosts": ["wheels.example"],
                "rules": [{"id": "wheels", "host": "wheels.example"}],
            }
        },
        bootstrap={"steps": [fetch]},
        capabilities={
            "tools": {
                "manifestTarget": "inputs/tools",
                "platform": ["linux"],
                "resources": ["SKILL.md", "scripts/run.py"],
                "setup": [
                    {"kind": "command", "argv": ["cmd", "--flag", "--flag"]},
                    {**fetch, "destination": "${PACKAGE}/locked.whl"},
                ],
            }
        },
    )
    assert value.bootstrap[0].network == "host_tools"
    assert value.capabilities[0].setup[0].argv == ("cmd", "--flag", "--flag")
    assert value.capabilities[0].setup[1].destination == "${PACKAGE}/locked.whl"
    assert value.network.run.mode == "disabled"
    with pytest.raises(ValueError, match="relative root"):
        config(bootstrap={"steps": [{**fetch, "destination": "${PACKAGE}/locked.whl"}]})


@pytest.mark.parametrize(
    "destination", ["${PACKAGE}/../escape", "${PACKAGE}/${HOST}/file", "${PACKAGE}/"]
)
def test_package_fetch_target_stays_in_its_declared_root(destination):
    with pytest.raises(ValueError, match="destination"):
        config(
            capabilities={
                "tools": {
                    "manifestTarget": "tools",
                    "setup": [
                        {
                            "kind": "fetch_artifact",
                            "ruleId": "files",
                            "path": "file",
                            "destination": destination,
                            "sha256": "a" * 64,
                        }
                    ],
                }
            }
        )


def test_new_config_and_legacy_sources_keep_worktree_agent_and_managed_precedence(
    tmp_path, monkeypatch
):
    from koder_agent.harness import sandbox_settings as settings

    parent, child = tmp_path / "parent", tmp_path / "child"
    for directory in (parent, child):
        (directory / ".koder").mkdir(parents=True)
        (directory / ".git").mkdir()
    (parent / ".koder/settings.json").write_text(
        json.dumps(
            {
                "sandbox": {
                    "version": 1,
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "clientOptions": {"test": True},
                    "network": {"transport": "host_tools"},
                }
            }
        )
    )
    (child / ".koder/settings.local.json").write_text(
        json.dumps(
            {
                "sandbox": {
                    "allowedDomains": ["api.example"],
                    "network": {"deniedHosts": ["denied.example"]},
                }
            }
        )
    )
    policy = resolve_sandbox_policy(child, settings_origin=parent)
    assert policy.enhancement.network.run.mode == "restricted"
    assert policy.allowed_domains == ("api.example",)
    assert policy.denied_domains == ("denied.example",)
    assert policy.enhancement.network.transport == "host_tools"
    changed = resolve_sandbox_policy(child, settings_origin=parent, overrides={"backend": "docker"})
    assert "clientOptions" not in changed.raw
    monkeypatch.setattr(
        settings,
        "load_managed_settings",
        lambda: SimpleNamespace(valid=True, data={"sandbox": {"networkAccess": False}}),
    )
    managed = resolve_sandbox_policy(
        child, settings_origin=parent, overrides={"network": {"mode": "enabled"}}
    )
    assert managed.enhancement.network.run.mode == "disabled"
    assert managed.allowed_domains == ("api.example",)
    monkeypatch.setattr(
        settings,
        "load_managed_settings",
        lambda: SimpleNamespace(valid=True, data={"sandbox": {"enabled": False}}),
    )
    with pytest.raises(ValueError, match="managed settings disable"):
        resolve_sandbox_policy(child, settings_origin=parent, overrides=True)


def test_source_conflicts_are_reported_even_when_shadowed_by_higher_source(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".koder").mkdir()
    (tmp_path / ".koder/settings.json").write_text(
        json.dumps(
            {
                "sandbox": {
                    "version": 1,
                    "enabled": True,
                    "networkAccess": False,
                    "network": {"mode": "enabled"},
                }
            }
        )
    )
    with pytest.raises(ValueError, match="conflicts"):
        resolve_sandbox_policy(tmp_path, overrides={"network": {"mode": "disabled"}})
