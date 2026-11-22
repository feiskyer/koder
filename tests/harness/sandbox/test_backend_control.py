from __future__ import annotations

import asyncio
import os
import subprocess
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import docker
import pytest
from agents.sandbox import Manifest
from agents.sandbox.entries import GitRepo
from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.policy import SandboxPolicy


def configured(**kwargs):
    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "executionMode": "workspace",
            "version": 1,
            "backend": "docker",
            **kwargs,
        }
    )
    return prepare_backend_plan(policy, SimpleNamespace(backend=policy.backend))


@pytest.mark.asyncio
async def test_explicit_proxy_route_supports_non_orbstack_daemon():
    client = SimpleNamespace(
        docker_client=SimpleNamespace(
            info=lambda: {"OSType": "linux", "OperatingSystem": "Docker Engine"}
        )
    )
    _, default = configured(network={"transport": "proxy"})
    with pytest.raises(BackendControlError, match="proxyRoute"):
        await default.proxy_host(client)
    _, explicit = configured(
        network={
            "transport": "proxy",
            "proxyRoute": {
                "bindAddress": "172.17.0.1",
                "advertisedAddress": "172.17.0.1",
            },
        }
    )
    assert await explicit.proxy_host(client) == "172.17.0.1"
    assert not explicit._transport_verified
    with pytest.raises(BackendControlError, match="new workspace generation"):
        await default.apply_limits(explicit.plan)


class Container:
    def __init__(self, collection, kwargs):
        self.id = "owned-container"
        self.collection = collection
        self.client = collection.client
        self.attrs = {
            "Config": {
                "Labels": kwargs.get("labels", {}),
                "Entrypoint": kwargs.get("entrypoint"),
                "Cmd": kwargs.get("command"),
                "Env": [f"{name}={value}" for name, value in kwargs.get("environment", {}).items()],
            },
            "HostConfig": {
                "NetworkMode": kwargs.get("network_mode"),
                "NanoCpus": kwargs.get("nano_cpus", 0),
                "Memory": kwargs.get("mem_limit", 0),
                "MemorySwap": kwargs.get("memswap_limit", 0),
                "PidsLimit": kwargs.get("pids_limit"),
                "ReadonlyRootfs": kwargs.get("read_only"),
                "CapDrop": kwargs.get("cap_drop"),
                "SecurityOpt": kwargs.get("security_opt"),
            },
            "State": {"Running": False},
            "Mounts": [
                {
                    "Type": "volume",
                    "Name": item["Source"],
                    "Destination": item["Target"],
                    "RW": True,
                }
                for item in kwargs.get("mounts", [])
            ],
        }

    def exec_run(self, command, **kwargs):
        output = b"0\n" if command[0] == "/usr/bin/id" else b""
        return SimpleNamespace(exit_code=0, output=output)

    def start(self):
        self.collection.calls.append("start")
        self.attrs["State"]["Running"] = True

    def kill(self):
        self.collection.calls.append("kill")
        self.attrs["State"]["Running"] = False

    def wait(self, **kwargs):
        self.collection.calls.append("wait")

    def reload(self):
        self.collection.calls.append("reload")

    def remove(self, **kwargs):
        self.collection.calls.append(("remove", kwargs))
        self.collection.container = None


class Containers:
    def __init__(self):
        self.calls = []
        self.kwargs = None
        self.container = None
        self.client = None

    def create(self, **kwargs):
        self.calls.append("create")
        self.kwargs = kwargs
        self.container = Container(self, kwargs)
        return self.container

    def get(self, container_id):
        if self.container is None:
            raise docker.errors.NotFound("container missing")
        assert container_id == self.container.id
        return self.container

    def list(self, *, all=True, filters=None):
        if self.container is None:
            return []
        label = self.container.attrs["Config"]["Labels"].get("io.koder.workspace-control")
        return (
            [self.container] if filters == {"label": f"io.koder.workspace-control={label}"} else []
        )


class Volumes:
    def __init__(self):
        self.values = {}

    def get(self, name):
        if name not in self.values:
            raise docker.errors.NotFound("volume missing")
        return self.values[name]

    def create(self, *, name, driver, labels):
        value = SimpleNamespace(
            name=name, attrs={"Labels": labels}, remove=lambda: self.values.pop(name, None)
        )
        self.values[name] = value
        return value

    def list(self, *, filters=None):
        return [
            item
            for item in self.values.values()
            if filters is None
            or filters
            == {
                "label": "io.koder.workspace-control="
                + item.attrs["Labels"]["io.koder.workspace-control"]
            }
        ]


def client_and_adapter(**kwargs):
    plan, adapter = configured(**kwargs)
    containers = Containers()
    api = SimpleNamespace(
        containers=containers,
        images=SimpleNamespace(
            get=lambda image: SimpleNamespace(id="local-image", attrs={"Config": {"Env": []}})
        ),
        volumes=Volumes(),
        api=SimpleNamespace(),
        info=lambda: {
            "ID": "test-daemon",
            **dict.fromkeys(
                ("CpuCfsPeriod", "CpuCfsQuota", "MemoryLimit", "SwapLimit", "PidsLimit"), True
            ),
        },
    )
    containers.client = api
    sdk = DockerSandboxClient(api)
    client, options = adapter.configure(
        sdk, DockerSandboxClientOptions(image="local-image"), Manifest(), control_client=api
    )
    return adapter, client, options, containers


@pytest.mark.asyncio
async def test_real_sdk_create_sets_all_controls_before_entrypoint_start():
    adapter, client, options, containers = client_and_adapter(
        limits={"resources": {"cpu": 0.5, "memoryMiB": 64, "pids": 32}}
    )
    session = await client.create(manifest=Manifest(), options=options)
    assert containers.calls == ["create", "start"]
    assert containers.kwargs["network_mode"] == "none"
    assert containers.kwargs["nano_cpus"] == 500_000_000
    assert containers.kwargs["mem_limit"] == 64 * 1024 * 1024
    assert containers.kwargs["memswap_limit"] == 64 * 1024 * 1024
    assert containers.kwargs["pids_limit"] == 32
    records = await adapter.verify_session(session)
    assert all(record.enforced for record in records)
    assert records[0].effective == "none"
    assert records[1].requested == 500_000_000


@pytest.mark.asyncio
@pytest.mark.parametrize("prune", [False, True])
async def test_docker_snapshot_copy_preserves_directory_metadata(tmp_path, prune):
    _, client, options, _ = client_and_adapter()
    session = await client.create(manifest=Manifest(), options=options)
    inner = session._inner
    source, staging = tmp_path / "source", tmp_path / "archive"
    child = source / "package"
    (child / "__pycache__").mkdir(parents=True)
    (child / "program.py").write_text("source")
    child.chmod(0o750)
    source.chmod(0o755)
    repo = source / "repo"
    repo.mkdir(mode=0o775)
    (repo / "work.txt").write_text("workspace edit")
    (repo / "work.txt").chmod(0o640)
    (repo / "link").symlink_to("work.txt")
    gid = next((group for group in os.getgroups() if group != os.getgid()), os.getgid())
    os.chown(repo, -1, gid)
    os.chown(repo / "work.txt", -1, gid)

    async def listing(path):
        return [
            SimpleNamespace(path=str(child), is_dir=child.is_dir) for child in Path(path).iterdir()
        ]

    async def checked(command, *args, **kwargs):
        if command == "mkdir":
            Path(args[-1]).mkdir(parents=True, exist_ok=True)
            Path(args[-1]).chmod(0o777)
        elif command == "cp":
            subprocess.run(["cp", *map(str, args)], check=True)
        elif command in {"chown", "chmod"}:
            src, dst = Path(args[0].removeprefix("--reference=")), Path(args[-1])
            metadata = src.stat()
            if command == "chmod":
                dst.chmod(metadata.st_mode & 0o7777)
            else:
                os.chown(dst, metadata.st_uid, metadata.st_gid)
        else:
            raise AssertionError(command)

    inner.ls, inner._exec_checked = listing, checked
    inner._workspace_root_path = lambda: source
    inner._archive_stage_path = lambda **kwargs: staging
    _, target = await inner._stage_workspace_copy(
        skip_rel_paths={Path("package/__pycache__")} if prune else set()
    )
    assert (target / "package/program.py").read_text() == "source"
    assert (target / "package/__pycache__").exists() is not prune
    assert target.stat().st_mode & 0o777 == 0o755
    assert (target / "package").stat().st_mode & 0o777 == 0o750
    assert (target / "repo/work.txt").read_text() == "workspace edit"
    assert os.readlink(target / "repo/link") == "work.txt"
    for path in (repo, repo / "work.txt"):
        saved = (target / path.relative_to(source)).stat()
        original = path.stat()
        assert (saved.st_uid, saved.st_gid, saved.st_mode) == (
            original.st_uid,
            original.st_gid,
            original.st_mode,
        )


@pytest.mark.asyncio
async def test_host_tools_only_also_keeps_pid1_and_loader_environment_immutable():
    adapter, client, options, containers = client_and_adapter()
    adapter.docker_client.images.get = lambda image: SimpleNamespace(
        id="local-image",
        attrs={"Config": {"Env": ["LD_PRELOAD=/workspace/untrusted.so", "IMAGE_SETTING=kept"]}},
    )
    session = await client.create(manifest=Manifest(), options=options)
    assert containers.kwargs["read_only"] is True
    assert containers.kwargs["entrypoint"] == ["/usr/bin/tail"]
    assert containers.kwargs["environment"]["LD_PRELOAD"] == ""
    assert containers.kwargs["environment"]["IMAGE_SETTING"] == ""
    assert adapter.workload_environment["LD_PRELOAD"] == "/workspace/untrusted.so"
    assert adapter.workload_environment["IMAGE_SETTING"] == "kept"
    assert {item["Source"] for item in containers.kwargs["mounts"]} == {
        adapter.volume_name,
        adapter.scratch_volume_name,
    }
    containers.container.attrs["Config"]["Entrypoint"] = ["/workspace/attacker"]
    with pytest.raises(BackendControlError, match="fixed entrypoint"):
        await adapter.verify_session(session)


@pytest.mark.asyncio
async def test_sdk_exec_helpers_do_not_inherit_workload_loader_environment():
    from koder_agent.harness.sandbox.docker_control import _GuestAPI, _GuestContainer

    adapter, client, options, containers = client_and_adapter()
    adapter.docker_client.images.get = lambda image: SimpleNamespace(
        id="local-image",
        attrs={"Config": {"Env": ["LD_PRELOAD=/workspace/payload.so", "PYTHONPATH=/workspace"]}},
    )
    manifest = Manifest.model_validate(
        {"environment": {"value": {"PATH": "/workspace/bin", "HOME": "/workspace/home"}}}
    )
    await client.create(manifest=manifest, options=options)
    observed = []
    containers.container.exec_run = lambda *args, **kwargs: observed.append(kwargs)
    adapter.docker_client.api.exec_create = lambda *args, **kwargs: observed.append(kwargs)
    _GuestContainer(containers.container, adapter).exec_run(["stat", "file"], user="worker")
    _GuestAPI(adapter.docker_client.api, adapter).exec_create(
        "container", ["sh", "-c", "cat > file"], user="worker", stdin=True
    )
    for entry in observed:
        assert entry["environment"]["LD_PRELOAD"] == ""
        assert entry["environment"]["PYTHONPATH"] == ""
        assert "/workspace" not in entry["environment"]["PATH"]
        assert entry["environment"]["HOME"] == "/"
        assert entry["environment"]["PYTHONSAFEPATH"] == "1"
        assert entry["environment"]["PYTHONNOUSERSITE"] == "1"
        assert entry["user"] == "worker"
    assert adapter.workload_environment["PATH"] == "/workspace/bin"
    assert adapter.workload_environment["HOME"] == "/workspace/home"
    assert adapter.workload_environment["PYTHONSAFEPATH"] == ""
    assert adapter.workload_environment["PYTHONNOUSERSITE"] == ""


@pytest.mark.asyncio
async def test_verification_rejects_a_changed_limit_or_network():
    adapter, client, options, containers = client_and_adapter(limits={"resources": {"pids": 32}})
    session = await client.create(manifest=Manifest(), options=options)
    containers.container.attrs["HostConfig"]["PidsLimit"] = 0
    with pytest.raises(BackendControlError, match="PidsLimit"):
        await adapter.verify_session(session)
    containers.container.attrs["HostConfig"]["PidsLimit"] = 32
    containers.container.attrs["HostConfig"]["NetworkMode"] = "bridge"
    with pytest.raises(BackendControlError, match="deny-all"):
        await adapter.verify_session(session)


@pytest.mark.asyncio
async def test_seal_restarts_entire_container_domain_and_checks_run_policy():
    adapter, client, options, containers = client_and_adapter()
    session = await client.create(manifest=Manifest(), options=options)

    async def start():
        return session

    records = await adapter.seal(SimpleNamespace(start=start))
    assert containers.calls == ["create", "start", "kill", "wait", "reload", "start", "reload"]
    assert records[0].effective == "none"


@pytest.mark.asyncio
async def test_emergency_does_not_wait_for_sdk_shutdown_and_requires_matching_owner():
    adapter, client, options, containers = client_and_adapter()
    session = await client.create(manifest=Manifest(), options=options)
    containers.container.attrs["Config"]["Labels"]["io.koder.workspace-control"] = "another-owner"
    with pytest.raises(BackendControlError, match="owner"):
        await adapter.terminate(client, session)
    assert containers.container is not None
    containers.container.attrs["Config"]["Labels"]["io.koder.workspace-control"] = adapter.owner
    result = await adapter.terminate(client, session)
    assert result.status == "confirmed-deleted"
    assert containers.calls[-1] == ("remove", {"force": True, "v": True})
    assert (await adapter.terminate(client, session)).status == "confirmed-deleted"


@pytest.mark.asyncio
async def test_command_liveness_observation_does_not_consume_output():
    adapter, client, options, containers = client_and_adapter()
    session = await client.create(manifest=Manifest(), options=options)
    session._inner._pty_processes[7] = SimpleNamespace(exec_id="owned-exec")
    status = {"Running": True}
    inspected = []

    def inspect(exec_id):
        inspected.append(exec_id)
        return status

    adapter.docker_client.api = SimpleNamespace(exec_inspect=inspect)

    async def start():
        return session

    workspace = SimpleNamespace(start=start)
    assert await adapter.command_running(workspace, 7) is True
    status["Running"] = False
    assert await adapter.command_running(workspace, 7) is False
    assert await adapter.command_running(workspace, 8) is None
    assert inspected == ["owned-exec", "owned-exec"]


@pytest.mark.asyncio
async def test_closed_result_reports_retention_without_removing_the_container():
    adapter, client, options, containers = client_and_adapter()
    session = await client.create(manifest=Manifest(), options=options)
    workspace = SimpleNamespace(
        serialize_state=lambda: {"container_id": session.state.container_id}
    )
    assert (await adapter.closed_result(workspace)).status == "retained"
    assert containers.calls == ["create", "start"]
    await adapter.terminate(client, session)
    assert (await adapter.closed_result(workspace)).status == "confirmed-deleted"


def test_active_manifest_entries_are_rejected_before_creation():
    _, adapter = configured()
    containers = Containers()
    sdk = DockerSandboxClient(SimpleNamespace(containers=containers))
    with pytest.raises(BackendControlError, match="active manifest"):
        adapter.configure(
            sdk,
            DockerSandboxClientOptions(image="local"),
            Manifest(entries={"code": GitRepo(repo="https://example.com/repo.git", ref="main")}),
        )
    assert containers.calls == []


@pytest.mark.parametrize(
    "settings, reason",
    [
        ({"backend": "unverified"}, "no verified"),
        ({"network": {"transport": "native"}}, "native L7"),
        ({"limits": {"requireNativeExpiry": True}}, "native expiry"),
        ({"exposedPorts": [8080]}, "expose ports"),
    ],
)
def test_unsupported_requirements_fail_before_provider_creation(settings, reason):
    with pytest.raises(BackendControlError, match=reason):
        configured(**settings)


def test_host_tools_policy_does_not_claim_a_compute_domain_allowlist():
    plan, adapter = configured(network={"mode": "restricted", "allowedHosts": ["example.com"]})
    assert plan.network_path == "HostToolsOnly"
    assert plan.config.network.run.allowed_hosts == ("example.com",)
    assert adapter.resource_options == {}


def test_auto_selects_forced_proxy_for_an_online_bootstrap():
    plan, adapter = configured(
        bootstrap={
            "steps": [{"kind": "command", "argv": ["pip", "install", "a"], "network": "proxy"}]
        }
    )
    assert plan.network_path == "ForcedProxy"
    assert adapter.forced_proxy


def test_constrained_factory_keeps_authority_bounds_and_declared_config():
    from koder_agent.harness.sandbox.authority import AuthorityBound
    from koder_agent.harness.sandbox.config import SandboxConfigV1

    plan, _ = configured()
    declared = SandboxConfigV1()
    constrained = replace(
        plan,
        authority_bounds=(AuthorityBound("parent", declared),),
        declared_config=declared,
        required_mcp=("required",),
    )
    policy = SandboxPolicy.from_config(
        {"enabled": True, "version": 1, "backend": "docker", "executionMode": "workspace"}
    )
    rebuilt, adapter = prepare_backend_plan(
        policy, SimpleNamespace(backend="docker"), prepared_plan=constrained
    )
    assert rebuilt.authority_digest == constrained.authority_digest != ""
    assert rebuilt.authority_bounds == constrained.authority_bounds
    assert rebuilt.declared_config is declared
    assert rebuilt.required_mcp == ("required",)
    assert adapter.plan is rebuilt


def test_forced_proxy_requires_public_ca_before_any_provider_create():
    plan, adapter = configured(network={"transport": "proxy"})
    with pytest.raises(BackendControlError, match="public CA"):
        adapter.configure_proxy("0.250.250.254", 1234)


@pytest.mark.asyncio
async def test_synchronous_create_rpc_keeps_the_event_loop_responsive(monkeypatch):
    adapter, client, options, containers = client_and_adapter()
    entered, release = threading.Event(), threading.Event()
    original = containers.create

    def blocked_create(**kwargs):
        entered.set()
        assert release.wait(2)
        return original(**kwargs)

    monkeypatch.setattr(containers, "create", blocked_create)
    task = asyncio.create_task(client.create(manifest=Manifest(), options=options))
    try:
        assert await asyncio.wait_for(asyncio.to_thread(entered.wait), 1)
        assert not task.done()
    finally:
        release.set()
    session = await task
    assert (await adapter.terminate(client, session)).status == "confirmed-deleted"


@pytest.mark.asyncio
async def test_synchronous_normal_delete_rpc_keeps_the_event_loop_responsive(monkeypatch):
    adapter, client, options, containers = client_and_adapter()
    session = await client.create(manifest=Manifest(), options=options)
    session._inner.shutdown = AsyncMock()
    entered, release = threading.Event(), threading.Event()
    original = containers.container.remove

    def blocked_remove(**kwargs):
        entered.set()
        assert release.wait(2)
        return original(**kwargs)

    monkeypatch.setattr(containers.container, "remove", blocked_remove)
    task = asyncio.create_task(client.delete(session))
    try:
        assert await asyncio.wait_for(asyncio.to_thread(entered.wait), 1)
        assert not task.done()
    finally:
        release.set()
    await task
    assert containers.container is None


@pytest.mark.asyncio
async def test_stdio_process_preserves_owner_path_and_privilege_boundaries():
    adapter, client, options, containers = client_and_adapter()
    session = await client.create(manifest=Manifest(), options=options)
    seen = []
    adapter.docker_client.api = SimpleNamespace(exec_create=lambda **kwargs: seen.append(kwargs))

    async def start():
        return session

    workspace = SimpleNamespace(start=start)
    with pytest.raises(BackendControlError, match="cwd"):
        await adapter.prepare_stdio(workspace, cwd="../outside")
    process = await adapter.prepare_stdio(
        workspace, cwd="repo", user="worker", env={"PHASE": "run"}
    )
    process.api.exec_create(cmd=["python", "server.py"], **process.options)
    assert seen[0]["container"] == session.state.container_id
    assert seen[0]["user"] == "worker"
    assert seen[0]["environment"] == {**adapter._control_environment, "PHASE": "run"}
    assert seen[0]["tty"] is False and seen[0]["stdin"] is True
    with pytest.raises(BackendControlError, match="privileged"):
        process.api.exec_create(cmd=["arbitrary"], **{**process.options, "privileged": True})


@pytest.mark.asyncio
async def test_owner_cleanup_never_treats_an_unsettled_absence_as_finished():
    adapter, client, options, containers = client_and_adapter()
    before = await adapter.reconcile_owner(adapter.owner)
    assert before["containers"] == [] and before["status"] == "unconfirmed"
    assert (await adapter.terminate_by_owner(adapter.owner)).status == "unconfirmed"
    session = await client.create(manifest=Manifest(), options=options)
    observed = await adapter.reconcile_owner(adapter.owner)
    assert observed["containers"] == [session.state.container_id]
    assert (await adapter.terminate_by_owner(adapter.owner)).status == "unconfirmed"
    assert containers.container is None
    assert (
        await adapter.terminate_by_owner(adapter.owner, creation_settled=True)
    ).status == "confirmed-deleted"


@pytest.mark.asyncio
async def test_owner_cleanup_does_not_scan_or_remove_other_generations():
    adapter, client, options, containers = client_and_adapter()
    await client.create(manifest=Manifest(), options=options)
    different = "a" * 32 if adapter.owner != "a" * 32 else "b" * 32
    assert (await adapter.terminate_by_owner(different)).status == "unconfirmed"
    assert containers.container is not None
    with pytest.raises(BackendControlError, match="exact opaque"):
        await adapter.terminate_by_owner("*")


@pytest.mark.asyncio
async def test_absence_on_another_docker_daemon_is_not_deletion_proof():
    adapter, client, options, containers = client_and_adapter()
    result = await adapter.terminate_by_owner(
        adapter.owner, creation_settled=True, expected_context={"daemon_id": "previous-daemon"}
    )
    assert result.status == "unconfirmed" and result.reason == "docker-daemon-context-mismatch"
    await client.create(manifest=Manifest(), options=options)
    result = await adapter.terminate_by_owner(
        adapter.owner, creation_settled=True, expected_context={"daemon_id": "previous-daemon"}
    )
    assert result.status == "unconfirmed"
    assert containers.container is not None


@pytest.mark.asyncio
async def test_resource_narrowing_checks_plan_and_current_limits():
    from koder_agent.harness.sandbox.config import ResourceLimits

    adapter, client, options, containers = client_and_adapter(
        limits={"resources": {"cpu": 1, "memoryMiB": 128, "pids": 64}}
    )
    await client.create(manifest=Manifest(), options=options)
    updates = []

    def post(url, *, data):
        updates.append(data)
        containers.container.attrs["HostConfig"].update(data)
        return None

    adapter.docker_client.api = SimpleNamespace(
        _url=lambda path, container: path.format(container),
        _post_json=post,
        _raise_for_status=lambda response: None,
    )

    def plan(memory):
        config = replace(
            adapter.plan.config,
            limits=replace(
                adapter.plan.config.limits,
                resources=ResourceLimits(cpu=0.5, memory_mib=memory, pids=32),
            ),
        )
        return replace(adapter.plan, config=config)

    await adapter.apply_limits(plan(64))
    assert updates == [
        {
            "NanoCpus": 500_000_000,
            "Memory": 64 * 1024 * 1024,
            "MemorySwap": 64 * 1024 * 1024,
            "PidsLimit": 32,
        }
    ]
    with pytest.raises(BackendControlError, match="widen"):
        await adapter.apply_limits(plan(96))
    # A previous unconfirmed update may have tightened the actual cgroup beyond
    # the committed plan; a retry must not widen that effective limit either.
    containers.container.attrs["HostConfig"]["Memory"] = 16 * 1024 * 1024
    with pytest.raises(BackendControlError, match="effective Memory"):
        await adapter.apply_limits(plan(32))
    assert len(updates) == 1


@pytest.mark.asyncio
async def test_host_tools_verification_checks_actual_network_attachments():
    adapter, client, options, containers = client_and_adapter()
    session = await client.create(manifest=Manifest(), options=options)
    containers.container.attrs["NetworkSettings"] = {"Networks": {"bridge": {}}}
    with pytest.raises(BackendControlError, match="network attachments"):
        await adapter.verify_session(session)
    assert containers.kwargs["use_config_proxy"] is False
