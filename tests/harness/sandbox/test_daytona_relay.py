"""Daytona stdio-relay route: closed native policy, loopback-only proxy, CA material."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.policy import SandboxPolicy

CA = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"


def plan_for(network, **extra):
    raw = {
        "enabled": True,
        "executionMode": "workspace",
        "version": 1,
        "backend": "daytona",
        "limits": {"workspaceTtlSeconds": 600},
        "network": network,
        **extra,
    }
    return prepare_backend_plan(SandboxPolicy.from_config(raw), SimpleNamespace(backend="daytona"))


@pytest.mark.asyncio
async def test_relay_route_keeps_daytona_egress_closed(tmp_path):
    pytest.importorskip("daytona", reason="the optional Daytona SDK is not installed")
    network = {"transport": "proxy_relay", "mode": "restricted", "allowedHosts": ["pypi.org"]}
    plan, adapter = plan_for(network)
    assert plan.network_path == "ForcedProxy" and adapter.proxy_relay
    from koder_agent.harness.sandbox.daytona_control import native_network_policy

    for stage in (plan.config.network.setup, plan.config.network.run):
        assert native_network_policy(plan, stage)["network_block_all"] is True
    assert await adapter.proxy_host() == "127.0.0.1"
    certificate = tmp_path / "ca.pem"
    certificate.write_text(CA)
    with pytest.raises(BackendControlError, match="loopback"):
        adapter.configure_proxy("10.0.0.1", 3128, certificate)
    adapter.configure_proxy("127.0.0.1", 3128, certificate)
    assert adapter.client_environment["SSL_CERT_FILE"] == adapter.proxy_ca_path
    commands = []

    async def root_command(code):
        commands.append(code)

    adapter._root_command = root_command
    await adapter._install_proxy_ca()
    assert adapter.proxy_ca_path in commands[0] and "O_EXCL" in commands[0]
    plan, adapter = plan_for({"transport": "proxy"})
    assert plan.network_path == "ForcedProxy" and adapter.proxy_relay
    implied = {
        "credentials": {
            "bindings": [
                {
                    "id": "token",
                    "kind": "sandbox_env",
                    "source": {"secretRef": "vault://api/token"},
                    "env": "API_TOKEN",
                    "allowedHosts": ["pypi.org"],
                    "phases": ["run"],
                }
            ]
        }
    }
    plan, adapter = plan_for(network, **implied)
    assert plan.network_path == "ForcedProxy" and adapter.proxy_relay
