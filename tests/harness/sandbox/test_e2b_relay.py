"""E2B stdio-relay route: no native allowance, loopback-only proxy, CA without probe."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.policy import SandboxPolicy

CA = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"


def plan_for(transport):
    raw = {"enabled": True, "executionMode": "workspace", "version": 1, "backend": "e2b"}
    raw["network"] = {"transport": transport}
    return prepare_backend_plan(SandboxPolicy.from_config(raw), SimpleNamespace(backend="e2b"))


@pytest.mark.asyncio
async def test_relay_route_needs_no_proxy_route_and_opens_no_native_ip(tmp_path):
    plan, adapter = plan_for("proxy_relay")
    assert plan.network_path == "ForcedProxy" and adapter.proxy_relay
    assert await adapter.select_proxy_relay(None, None) is True
    assert await adapter.proxy_host() == "127.0.0.1"
    certificate = tmp_path / "ca.pem"
    certificate.write_text(CA)
    with pytest.raises(BackendControlError, match="loopback"):
        adapter.configure_proxy("203.0.113.5", 3128, certificate)
    adapter.configure_proxy("127.0.0.1", 3128, certificate)
    assert adapter.native_network == {"deny_out": ["0.0.0.0/0"], "dns_servers": []}
    # Without a proxyRoute, an explicit or implied forced proxy is relayed.
    for transport in ("proxy", "proxy_relay"):
        plan, adapter = plan_for(transport)
        assert plan.network_path == "ForcedProxy" and adapter.proxy_relay
