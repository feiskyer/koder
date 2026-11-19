"""Quicksand control boundaries and stdio framing, without booting a VM."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox import quicksand_platform
from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.quicksand_control import QuicksandStdioProcess
from koder_agent.harness.sandbox.quicksand_sdk import QuicksandSandboxClientOptions


def plan_for(network=None, **settings):
    raw = {"enabled": True, "executionMode": "workspace", "version": 1, "backend": "quicksand"}
    raw.update(settings)
    if network is not None:
        raw["network"] = network
    return prepare_backend_plan(
        SandboxPolicy.from_config(raw), SimpleNamespace(backend="quicksand")
    )


def test_forced_proxy_is_relay_only_and_unenforceable_settings_fail():
    plan, adapter = plan_for({"transport": "proxy"})
    assert plan.network_path == "ForcedProxy" and adapter.proxy_relay
    assert plan_for()[0].network_path == "HostToolsOnly"
    route = {
        "transport": "proxy",
        "proxyRoute": {"bindAddress": "0.0.0.0", "advertisedAddress": "192.0.2.1"},
    }
    for network in ({"transport": "native"}, route):
        with pytest.raises(BackendControlError, match="no network"):
            plan_for(network)
    with pytest.raises(BackendControlError, match="quotas are unsupported"):
        plan_for(limits={"resources": {"memoryMiB": 512}})
    with pytest.raises(BackendControlError, match="publish ports"):
        plan_for(exposedPorts=[8080])
    with pytest.raises(BackendControlError, match="loopback"):
        adapter.configure_proxy("10.0.0.2", 3128, "/dev/null")


def test_configure_fails_closed_without_acceleration(monkeypatch):
    _, adapter = plan_for()
    monkeypatch.setattr(
        quicksand_platform, "check_quicksand", lambda **_: (False, "no hardware accelerator")
    )
    with pytest.raises(BackendControlError, match="no hardware accelerator"):
        adapter.configure(
            object(), QuicksandSandboxClientOptions(), SimpleNamespace(root="/workspace")
        )


@pytest.mark.asyncio
async def test_framed_output_survives_arbitrary_text_chunking():
    process = QuicksandStdioProcess(SimpleNamespace(), cwd="/workspace")
    payload, error = bytes(range(256)) * 3, b"\x00warn"
    text = f"P41\nO{base64.b64encode(payload).decode()}\nE{base64.b64encode(error).decode()}\nX3\n"
    for index in range(0, len(text), 7):
        process._on_stdout(text[index : index + 7])
    assert process.pid == 41 and process.exit_code == 3
    assert await process.read(1 << 20) == ("stdout", payload)
    assert await process.read(1 << 20) == ("stderr", error)
    process.revoke()
    assert await asyncio.wait_for(process.read(10), 0.5) is None


def test_orphan_identity_requires_qemu_and_the_exact_owner_marker():
    from koder_agent.harness.sandbox.quicksand_control import owner_processes

    owner, other = "a" * 32, "b" * 32
    listing = "\n".join(
        [
            f" 101 /opt/q/bin/qemu-system-aarch64 -machine virt -name koder-{owner} -m 512",
            f" 102 /opt/q/bin/qemu-system-aarch64 -name koder-{other}",
            f" 103 /usr/bin/grep -name koder-{owner}",
            f" 104 /opt/q/bin/qemu-system-x86_64 -name koder-{owner}x",
            "garbage line",
        ]
    )
    assert owner_processes(owner, listing) == [101]


@pytest.mark.asyncio
async def test_saved_generation_cleanup_rejects_wildcards(monkeypatch):
    _, adapter = plan_for()
    with pytest.raises(BackendControlError, match="exact opaque owner"):
        await adapter.terminate_by_owner("*")
