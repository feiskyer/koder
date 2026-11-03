from __future__ import annotations

import contextlib
import io
import ipaddress
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from agents.extensions.sandbox.e2b import E2BSandboxClient, E2BSandboxClientOptions
from agents.sandbox import Manifest
from e2b.sandbox.sandbox_api import build_network_config

from koder_agent.harness.sandbox import e2b_control
from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.policy import SandboxPolicy


def configured(tmp_path, *, address="192.0.2.7"):
    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "executionMode": "workspace",
            "version": 1,
            "backend": "e2b",
            "network": {
                "transport": "proxy",
                "proxyRoute": {"bindAddress": "0.0.0.0", "advertisedAddress": address},
            },
        }
    )
    plan, adapter = prepare_backend_plan(policy, SimpleNamespace(backend="e2b"))
    certificate = tmp_path / "public.pem"
    certificate.write_bytes(b"-----BEGIN CERTIFICATE-----\nsynthetic\n-----END CERTIFICATE-----")
    return plan, adapter, certificate


@pytest.mark.asyncio
async def test_explicit_e2b_route_uses_official_native_network_serializer(tmp_path):
    plan, adapter, certificate = configured(tmp_path)
    assert plan.network_path == "ForcedProxy"
    assert await adapter.proxy_host() == "192.0.2.7"
    adapter.configure_proxy("192.0.2.7", 31415, certificate)
    assert build_network_config(adapter.native_network) == {
        "deny_out": ["0.0.0.0/0"],
        "allow_out": ["192.0.2.7/32"],
        "dns_servers": [],
    }
    assert adapter.client_environment["CURL_HOME"] == "/usr/local/share/koder-proxy"
    assert adapter.client_environment["SSL_CERT_FILE"] == adapter.proxy_ca_path
    route = replace(plan.config.network.proxy_route, advertised_address="192.0.2.8")
    changed = replace(plan.config, network=replace(plan.config.network, proxy_route=route))
    with pytest.raises(BackendControlError, match="requires a new generation"):
        await adapter.apply_limits(replace(plan, config=changed))
    assert adapter.plan is plan


@pytest.mark.parametrize("address", ["127.0.0.1", "192.0.2.8"])
def test_e2b_proxy_cannot_select_guest_loopback_or_another_route(tmp_path, address):
    _, adapter, certificate = configured(
        tmp_path, address=address if address.startswith("127") else "192.0.2.7"
    )
    with pytest.raises(BackendControlError, match="explicit remote IPv4"):
        adapter.configure_proxy(address, 31415, certificate)


def test_e2b_proxy_requires_only_bounded_public_trust_material_before_allocation(tmp_path):
    _, adapter, certificate = configured(tmp_path)
    with pytest.raises(BackendControlError, match="TLS proxy endpoint"):
        adapter.configure(
            E2BSandboxClient(), E2BSandboxClientOptions(sandbox_type="e2b"), Manifest()
        )
    certificate.write_bytes(b"-----BEGIN CERTIFICATE-----\nPRIVATE KEY")
    with pytest.raises(BackendControlError, match="bounded public"):
        adapter.configure_proxy("192.0.2.7", 31415, certificate)
    assert not adapter.allocation_started


class GuestFirewall:
    """Execute emitted netfilter commands without touching the host firewall."""

    def __init__(self):
        self.tables = {
            name: {"OUTPUT": [["-A", "OUTPUT", "-j", "ACCEPT"]]}
            for name in ("iptables", "ip6tables")
        }
        self.calls = []

    def run(self, argv, **kwargs):
        self.calls.append(argv)
        program = Path(argv[0]).name
        table = self.tables[program]
        args = argv[3:]
        operation, chain = args[:2]
        output = ""
        if operation == "-N":
            assert chain not in table
            table[chain] = []
        elif operation == "-A":
            table[chain].append(args)
        elif operation == "-I":
            assert args[2] == "1"
            table[chain].insert(0, ["-A", chain, *args[3:]])
        elif operation == "-S":
            first = "-P OUTPUT ACCEPT" if chain == "OUTPUT" else "-N " + chain
            output = "\n".join([first, *(" ".join(rule) for rule in table[chain])])
        else:
            raise AssertionError(argv)
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    def verdict(self, *, uid, ip, port, protocol):
        address = ipaddress.ip_address(ip)
        table = self.tables["iptables" if address.version == 4 else "ip6tables"]

        def evaluate(chain):
            for rule in table[chain]:
                fields = dict(zip(rule[2::2], rule[3::2]))
                if "--uid-owner" in fields and fields["--uid-owner"] != str(uid):
                    continue
                if "-d" in fields and address not in ipaddress.ip_network(fields["-d"]):
                    continue
                if "-p" in fields and fields["-p"] != protocol:
                    continue
                if "--dport" in fields and fields["--dport"] != str(port):
                    continue
                target = fields["-j"]
                return target if target in {"ACCEPT", "DROP"} else evaluate(target)
            return "ACCEPT"

        return evaluate("OUTPUT")


def run_firewall(monkeypatch, firewall, *, action="install", available=True):
    import pwd

    monkeypatch.setattr(pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=1001))
    monkeypatch.setattr(Path, "is_file", lambda _: available)
    monkeypatch.setattr(subprocess, "run", firewall.run)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(
            compile(e2b_control._PROXY_FIREWALL, "e2b-guest-firewall", "exec"),
            {
                "action": action,
                "proxy_ip": "192.0.2.7",
                "proxy_port": 31415,
                "workload_user": "koder-workload",
            },
        )
    return json.loads(output.getvalue())


def test_emitted_guest_firewall_blocks_bypasses_and_keeps_control_uid(monkeypatch):
    firewall = GuestFirewall()
    assert run_firewall(monkeypatch, firewall) == {"proxy": "192.0.2.7:31415"}
    assert firewall.verdict(uid=1001, ip="192.0.2.7", port=31415, protocol="tcp") == "ACCEPT"
    for ip, port, protocol in (
        ("192.0.2.7", 443, "tcp"),
        ("192.0.2.7", 31415, "udp"),
        ("198.51.100.1", 443, "tcp"),
        ("127.0.0.1", 49983, "tcp"),
        ("169.254.169.254", 80, "tcp"),
        ("8.8.8.8", 53, "udp"),
        ("8.8.8.8", 53, "tcp"),
        ("::1", 49983, "tcp"),
        ("2001:db8::1", 443, "tcp"),
    ):
        assert firewall.verdict(uid=1001, ip=ip, port=port, protocol=protocol) == "DROP"
        assert firewall.verdict(uid=0, ip=ip, port=port, protocol=protocol) == "ACCEPT"
    firewall.tables["iptables"]["OUTPUT"].insert(0, ["-A", "OUTPUT", "-j", "ACCEPT"])
    assert "not first" in run_firewall(monkeypatch, firewall, action="verify")["error"]


def test_missing_guest_netfilter_reports_capability_without_host_changes(monkeypatch):
    firewall = GuestFirewall()
    result = run_firewall(monkeypatch, firewall, available=False)
    assert result == {"error": "guest template lacks /usr/sbin/iptables"}
    assert firewall.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status,exit_code", [("407", 0), ("200", 0), ("000", 60)])
async def test_tls_challenge_executes_through_workload_launcher_without_credentials(
    tmp_path, monkeypatch, status, exit_code
):
    _, adapter, certificate = configured(tmp_path)
    adapter.configure_proxy("192.0.2.7", 31415, certificate)
    adapter._proxy_firewall = AsyncMock()
    adapter._proxy_material = AsyncMock()
    sent = []

    def command(argv, **kwargs):
        sent.append((argv, kwargs))
        return SimpleNamespace(returncode=exit_code, stdout=status)

    async def root(code):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(code, "e2b-guest-probe", "exec"), {})
        return SimpleNamespace(stdout=output.getvalue())

    monkeypatch.setattr(subprocess, "run", command)
    adapter._root_command = root
    if status == "407":
        await adapter.prepare_proxy()
    else:
        with pytest.raises(BackendControlError, match="TLS proxy authentication challenge"):
            await adapter.prepare_proxy()
    argv, kwargs = sent[0]
    assert argv[:4] == ["/usr/bin/python3", "-I", adapter.launcher_path, "/usr/bin/curl"]
    assert "--proxy-cacert" in argv and "--proxy-user" not in argv
    assert kwargs["env"] == e2b_control._CONTROL_ENV
    assert adapter._transport_verified is (status == "407")


@pytest.mark.asyncio
async def test_emitted_public_ca_staging_checks_owned_paths_and_content(tmp_path, monkeypatch):
    _, adapter, certificate = configured(tmp_path)
    adapter.configure_proxy("192.0.2.7", 31415, certificate)
    adapter.proxy_curl_home = str(tmp_path / "guest-trust")
    adapter.proxy_ca_path = str(Path(adapter.proxy_curl_home) / "ca.pem")
    launcher = tmp_path / "launch.py"
    launcher.write_text("# synthetic root launcher")
    adapter.launcher_path = str(launcher)
    original_lstat = Path.lstat
    bad_owner = False

    def guest_stat(path, *args, **kwargs):
        fields = list(original_lstat(path, *args, **kwargs))
        fields[0] &= ~0o022
        fields[4] = 1001 if bad_owner and path == launcher else 0
        return os.stat_result(fields)

    async def root(code):
        output = io.StringIO()
        with monkeypatch.context() as patch, contextlib.redirect_stdout(output):
            patch.setattr(Path, "lstat", guest_stat)
            exec(compile(code, "e2b-public-trust", "exec"), {})
        return SimpleNamespace(stdout=output.getvalue())

    adapter._root_command = root
    await adapter._proxy_material("install")
    assert Path(adapter.proxy_ca_path).read_bytes() == certificate.read_bytes()
    assert Path(adapter.proxy_ca_path).stat().st_mode & 0o777 == 0o444
    await adapter._proxy_material("verify")
    bad_owner = True
    with pytest.raises(BackendControlError, match="not root-owned"):
        await adapter._proxy_material("verify")
    bad_owner = False
    Path(adapter.proxy_ca_path).chmod(0o600)
    Path(adapter.proxy_ca_path).write_bytes(b"different")
    with pytest.raises(BackendControlError, match="trust material differs"):
        await adapter._proxy_material("verify")


@pytest.mark.asyncio
async def test_guest_proxy_capability_failure_precedes_sdk_initialization(tmp_path, monkeypatch):
    _, adapter, certificate = configured(tmp_path)
    adapter.configure_proxy("192.0.2.7", 31415, certificate)
    adapter.allocation_context = AsyncMock(return_value={})
    adapter.prepare_process_domain = AsyncMock()
    adapter.prepare_proxy = AsyncMock(side_effect=BackendControlError("guest lacks owner filter"))
    adapter.terminate = AsyncMock()
    native = SimpleNamespace(sandbox_id="synthetic")
    create = AsyncMock(return_value=native)
    monkeypatch.setattr(
        e2b_control, "_import_sandbox_class", lambda _: SimpleNamespace(create=create)
    )
    initialize = Mock()
    monkeypatch.setattr(e2b_control.E2BSandboxSession, "from_state", initialize)
    client, options = adapter.configure(
        E2BSandboxClient(), E2BSandboxClientOptions(sandbox_type="e2b"), Manifest()
    )
    with pytest.raises(BackendControlError, match="owner filter"):
        await client.create(manifest=Manifest(), options=options)
    assert create.call_args.kwargs["network"] == adapter.native_network
    assert create.call_args.kwargs["allow_internet_access"] is False
    adapter.terminate.assert_awaited_once_with(client, None)
    initialize.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"allow_out": ["0.0.0.0/0"]},
        {"dns_servers": ["8.8.8.8"]},
        {"egress_proxy": {"address": "other:1080"}},
    ],
)
async def test_native_route_readback_rejects_widening(tmp_path, change):
    _, adapter, certificate = configured(tmp_path)
    adapter.configure_proxy("192.0.2.7", 31415, certificate)
    info = SimpleNamespace(
        sandbox_id="synthetic",
        metadata={"koder_workspace_generation": adapter.owner},
        allow_internet_access=False,
        network={**adapter.native_network, **change},
        lifecycle={"on_timeout": "kill", "auto_resume": False},
        state="running",
        template_id=adapter.template,
    )
    adapter.sandbox = SimpleNamespace(get_info=AsyncMock(return_value=info))
    with pytest.raises(BackendControlError, match="network/lifecycle/ownership"):
        await adapter._verified_info(SimpleNamespace(state=SimpleNamespace(sandbox_id="synthetic")))
