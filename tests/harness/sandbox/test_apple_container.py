"""Apple container backend: argv, mount and plan boundaries, plus a fake CLI.

The fake ``container`` executable records calls, keeps owned containers in a
JSON file and runs ``exec --interactive`` payloads as local processes. It is a
protocol stand-in, not evidence of real Apple container isolation.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import textwrap
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.apple_container_control import (
    AppleContainerStdioProcess,
    validate_read_only_mounts,
)
from koder_agent.harness.sandbox.apple_container_sdk import (
    OWNER_LABEL,
    AppleContainerSandboxClientOptions,
    container_status,
    run_arguments,
)
from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.registry import _check_apple_container, normalize_backend_id

FAKE = textwrap.dedent(
    """\
    #!{python}
    import json, os, sys
    state = os.environ["FAKE_CONTAINER_STATE"]
    args = sys.argv[1:]
    with open(state + ".log", "a") as log:
        log.write(json.dumps(args) + "\\n")
    items = json.load(open(state)) if os.path.exists(state) else []
    if args[0] == "ls":
        print(json.dumps([{{"status": "running", "configuration": item}} for item in items]))
    elif args[0] == "rm":
        json.dump([item for item in items if item["id"] != args[-1]], open(state, "w"))
    elif args[0] == "inspect":
        found = [item for item in items if item["id"] == args[-1]]
        print(json.dumps([{{"status": "running", "configuration": found[0]}}] if found else []))
        sys.exit(0 if found else 1)
    elif args[0] == "exec":
        rest = args[1:]
        while rest[0].startswith("--"):
            rest = rest[1:] if rest[0] == "--interactive" else rest[2:]
        # Like the real CLI, the stream pipes belong to this process alone.
        os.execvp(rest[1], rest[1:])
    """
)


@pytest.fixture
def fake_container(tmp_path, monkeypatch):
    binary = tmp_path / "container"
    binary.write_text(FAKE.format(python=sys.executable))
    binary.chmod(0o755)
    state = tmp_path / "containers.json"
    monkeypatch.setenv("FAKE_CONTAINER_STATE", str(state))
    return SimpleNamespace(binary=str(binary), state=state, log=tmp_path / "containers.json.log")


def test_run_vector_has_no_network_capabilities_or_host_shell():
    options = AppleContainerSandboxClientOptions(read_only_mounts={"/src": "/ref"}, cpus=1.5)
    argv = run_arguments(options, "koder-abc", "owner")
    assert argv[:6] == ["run", "--detach", "--name", "koder-abc", "--network", "none"]
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert argv[argv.index("--cpus") + 1] == "1.5"
    assert "type=bind,source=/src,target=/ref,readonly" in argv
    assert f"{OWNER_LABEL}=owner" in argv and "KODER_WORKSPACE_OWNER=owner" in argv
    assert argv[argv.index("--entrypoint") + 1] == "/bin/sh"


def test_read_only_mounts_reject_secrets_overlaps_and_hard_links(tmp_path):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    reference = tmp_path / "reference"
    (reference / "nested").mkdir(parents=True)
    accepted = validate_read_only_mounts({str(reference): "/ref"}, home=home)
    assert accepted == {str(reference.resolve()): "/ref"}
    for mounts in (
        {str(home / ".ssh"): "/keys"},
        {str(home): "/home"},
        {str(reference): "/ref", str(reference / "nested"): "/nested"},
        {str(reference): "/ref", str(reference / "nested") + "/..": "/other"},
        {str(reference): "relative"},
        {str(reference): "/a", str(tmp_path): "/a/b"},
    ):
        with pytest.raises(BackendControlError):
            validate_read_only_mounts(mounts, home=home)
    original = tmp_path / "file.txt"
    original.write_text("x")
    os.link(original, tmp_path / "alias.txt")
    with pytest.raises(BackendControlError, match="hard-link"):
        validate_read_only_mounts({str(original): "/file"}, home=home)


def plan_for(network=None, **settings):
    raw = {
        "enabled": True,
        "executionMode": "workspace",
        "version": 1,
        "backend": "apple-container",
    }
    raw.update(settings)
    if network is not None:
        raw["network"] = network
    policy = SandboxPolicy.from_config(raw)
    return prepare_backend_plan(policy, SimpleNamespace(backend="apple-container"))


def test_plan_routes_forced_proxy_through_the_relay_only():
    plan, adapter = plan_for({"transport": "proxy"})
    assert plan.network_path == "ForcedProxy" and adapter.proxy_relay
    assert "SSL_CERT_FILE" in adapter.client_environment
    plan, adapter = plan_for()
    assert plan.network_path == "HostToolsOnly" and not adapter.proxy_relay
    route = {
        "transport": "proxy",
        "proxyRoute": {"bindAddress": "0.0.0.0", "advertisedAddress": "192.0.2.1"},
    }
    for network, match in (({"transport": "native"}, "native"), (route, "proxyRoute")):
        with pytest.raises(BackendControlError, match=match):
            plan_for(network)
    with pytest.raises(BackendControlError, match="publish ports"):
        plan_for(exposedPorts=[8080])
    # Quotas size the VM and an exact guest cgroup; non-positive values are refused.
    plan, adapter = plan_for(limits={"resources": {"cpu": 0.5, "memoryMiB": 256, "pids": 64}})
    assert plan.config.limits.resources.pids == 64
    with pytest.raises(ValueError, match="positive"):
        plan_for(limits={"resources": {"pids": 0}})
    with pytest.raises(BackendControlError, match="loopback"):
        adapter.configure_proxy("10.0.0.1", 3128, "/dev/null")


def test_registry_aliases_and_fail_closed_probe(monkeypatch):
    assert normalize_backend_id("apple_container") == "apple-container"
    assert normalize_backend_id("sdk-apple-container") == "apple-container"
    from koder_agent.harness.sandbox import registry

    monkeypatch.setattr(registry.shutil, "which", lambda _: None)
    monkeypatch.setattr(registry.sys, "platform", "darwin")
    monkeypatch.setattr(registry.platform, "machine", lambda: "arm64")
    available, reason = _check_apple_container()
    assert not available and "container system start" in reason
    monkeypatch.setattr(registry.platform, "machine", lambda: "x86_64")
    assert "Apple silicon" in _check_apple_container()[1]


def test_inspect_status_parsing():
    assert container_status(b'[{"status": "running"}]') == "running"
    assert container_status(b'[{"status": {"state": "Stopped"}}]') == "stopped"
    assert container_status(b"not json") is None


@pytest.mark.asyncio
async def test_orphans_are_reclaimed_only_for_the_exact_owner(fake_container):
    plan, adapter = plan_for()
    adapter.binary = fake_container.binary
    other = "f" * 32
    fake_container.state.write_text(
        json.dumps(
            [
                {"id": "mine", "labels": {OWNER_LABEL: adapter.owner}, "networks": []},
                {"id": "theirs", "labels": {OWNER_LABEL: other}, "networks": []},
            ]
        )
    )
    with pytest.raises(BackendControlError, match="exact opaque"):
        await adapter.terminate_by_owner("*")
    unsettled = await adapter.terminate_by_owner(adapter.owner)
    assert unsettled.status == "unconfirmed"
    result = await adapter.terminate_by_owner(adapter.owner, creation_settled=True)
    assert result.status == "confirmed-deleted"
    remaining = json.loads(fake_container.state.read_text())
    assert [item["id"] for item in remaining] == ["theirs"]


@pytest.mark.asyncio
async def test_stdio_has_real_eof_and_revocation_reclaims(fake_container, tmp_path):
    process = AppleContainerStdioProcess(
        fake_container.binary, "koder-x", cwd=str(tmp_path), env={"PHASE": "run"}
    )
    await process.start(["sh", "-c", "cat; echo after-eof"])
    await process.write(b"payload\n")
    process.close_stdin()
    seen = bytearray()
    async with asyncio.timeout(10):
        while (item := await process.read(65536)) is not None:
            seen += item[1]
    assert bytes(seen) == b"payload\nafter-eof\n" and await process.wait() == 0
    calls = [json.loads(line) for line in fake_container.log.read_text().splitlines()]
    assert calls[0][:2] == ["exec", "--interactive"] and "PHASE=run" in calls[0]
    blocked = AppleContainerStdioProcess(fake_container.binary, "koder-x", cwd=str(tmp_path))
    await blocked.start(["sleep", "60"])
    reader = asyncio.create_task(blocked.read(65536))
    await asyncio.sleep(0.2)
    blocked.revoke()
    assert await asyncio.wait_for(reader, 0.5) is None
    await blocked.aclose()
    assert blocked.process.returncode is not None
    assert stat.S_ISREG(os.stat(fake_container.binary).st_mode)


def test_quotas_size_the_vm_and_wrap_every_workload_command():
    from koder_agent.harness.sandbox.apple_container_sdk import (
        AppleContainerSandboxClientOptions,
        cgroup_values,
        joined,
    )

    _plan, adapter = plan_for(limits={"resources": {"cpu": 0.5, "memoryMiB": 256, "pids": 64}})
    manifest = SimpleNamespace(root="/workspace")
    _client, options = adapter.configure(object(), AppleContainerSandboxClientOptions(), manifest)
    assert options.cpus == 1.0 and options.memory_mib == 1024
    assert options.workload_quotas == {"cpu": 0.5, "memory_mib": 256, "pids": 64}
    assert cgroup_values(options.workload_quotas) == [str(256 * 1024 * 1024), "64", "50000"]
    wrapped = joined(["python3", "-c", "print(1)"], options.workload_quotas)
    assert wrapped[:2] == ["/bin/sh", "-c"] and "koder-workload/cgroup.procs" in wrapped[2]
    assert wrapped[-3:] == ["python3", "-c", "print(1)"]
    assert joined(["true"], {}) == ["true"]
