"""Real Docker preparation of a frozen local package and snapshot recovery."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import sys
import tarfile
import tempfile
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from docker_capability_refresh_checks import PEER, definition

BUILD = """
import json, os, stat, sys
from pathlib import Path
root = Path.cwd()
counter = Path(sys.argv[1])
count = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(count))
version = (root / 'resource.txt').read_text()
deps = root / 'deps'
deps.mkdir(exist_ok=True)
(deps / 'installed').write_text(version)
(deps / 'count').write_text(str(count))
obsolete = deps / 'obsolete'
if version == 'v1':
    obsolete.write_text('old dependency')
else:
    obsolete.unlink(missing_ok=True)
    (deps / 'new').write_text('new dependency ' + version)
receipt = {'uid': os.getuid(), 'gid': os.getgid(), 'count': count,
           'root_mode': stat.S_IMODE(root.stat().st_mode), 'version': version}
with counter.with_suffix('.jsonl').open('a') as stream:
    stream.write(json.dumps(receipt) + '\\n')
"""


def write_source(package, version):
    (package / "resource.txt").write_text(version)
    (package / "server.py").write_text(
        PEER.replace("VERSION", version).replace(
            '(root / "resource.txt").read_text()', '(root / "deps/installed").read_text()'
        )
    )
    (package / "SKILL.md").write_text(definition("package-live", "SKILL_BODY_" + version.upper()))


async def verify_package_preparation(*, fetch=False, **kwargs):
    directory = None
    try:
        async with AsyncExitStack() as stack:
            peer = None
            if fetch:
                from docker_maintenance_checks import proxy_upstream

                peer = await stack.enter_async_context(
                    proxy_upstream(kwargs["base"], kwargs["report"])
                )
            with tempfile.TemporaryDirectory(
                prefix="koder-package-preparation-source-"
            ) as directory:
                await _verify(source_root=Path(directory), peer=peer, **kwargs)
    finally:
        kwargs["report"]["host_source_removed"] = (
            directory is not None and not Path(directory).exists()
        )


async def _verify(
    *,
    source_root,
    base,
    origin,
    history,
    allowed,
    runtimes,
    image,
    label,
    run_id,
    report,
    command,
    invoke,
    finish,
    client,
    persist,
    run_as=None,
    peer=None,
):
    from agents.sandbox.errors import WorkspaceReadNotFoundError

    from koder_agent.agentic.agent import create_dev_agent, refresh_dev_agent_mcp_tools
    from koder_agent.harness.agents.runtime_context import agent_session_scope
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType

    report["runtime"] = {
        "python": sys.executable,
        "argv": sys.argv,
        "versions": {
            name: importlib.metadata.version(name) for name in ("openai-agents", "mcp", "docker")
        },
    }
    report["daemon"] = {"id": client.info()["ID"], "endpoint": client.api.base_url}
    report["status"] = "preparing_fixture"
    persist()
    project = Path(__file__).resolve().parents[1]
    report["source_sha256"] = {
        name: hashlib.sha256((project / name).read_bytes()).hexdigest()
        for name in (
            "scripts/docker_package_preparation_checks.py",
            "scripts/docker_workspace_acceptance.py",
            "koder_agent/harness/sandbox/package_preparation.py",
            "koder_agent/harness/sandbox/capability_refresh.py",
            "koder_agent/harness/sandbox/capabilities.py",
            "koder_agent/harness/sandbox/sdk_binding.py",
            "koder_agent/harness/sandbox/maintenance.py",
            "koder_agent/harness/sandbox/docker_control.py",
            *(
                (
                    "scripts/docker_maintenance_checks.py",
                    "scripts/docker_egress_acceptance.py",
                    "koder_agent/harness/sandbox/setup_fetch.py",
                    "koder_agent/harness/sandbox/config.py",
                    "koder_agent/harness/sandbox/egress.py",
                    "koder_agent/harness/sandbox/control.py",
                )
                if peer is not None
                else ()
            ),
        )
    }
    assert not source_root.is_relative_to(base) and not source_root.is_relative_to(origin)
    report["host_source"] = str(source_root)
    package = source_root / "tools"
    package.mkdir()
    write_source(package, "v1")
    (package / "build.py").write_text(BUILD)
    if peer is not None:
        from docker_maintenance_checks import PACKAGE

        (package / "build.py").write_text(
            BUILD + "\nimport hashlib\n"
            "artifact=Path('fetched.whl')\n"
            "sys.path.insert(0,str(artifact.resolve()))\n"
            f"from {PACKAGE} import value\n"
            "assert value() == 'installed-offline'\n"
            "Path('deps/fetched-value').write_text(value())\n"
            "Path('deps/fetched-sha256').write_text(hashlib.sha256(artifact.read_bytes()).hexdigest())\n"
        )
    (package / "workspace-note").write_text("baseline note")
    package.chmod(0o555)
    config = MCPServerConfig(
        name="package-live",
        transport_type=MCPServerType.STDIO,
        execution={
            "location": "workspace",
            "package": "tools",
            "required": True,
            "launch": {
                "command": "python3",
                "args": ["${PACKAGE}/server.py"],
                "cwd": "${WORKSPACE}/repo",
            },
        },
    )
    settings = {
        "enabled": True,
        "version": 1,
        "backend": "docker",
        **({"runAs": run_as} if run_as else {}),
        "skills": {"inherit": False},
        "limits": {"workspaceTtlSeconds": 300},
        "network": {"mode": "disabled", "transport": "host_tools"},
        "clientOptions": {"image": image, "labels": {label: run_id}},
        "capabilities": {
            "tools": {
                "manifestTarget": "tools-source",
                "setup": [
                    {
                        "kind": "command",
                        "argv": ["python3", "build.py", "${WORKSPACE}/repo/setup-runs"],
                    }
                ],
            }
        },
        "manifest": {"entries": {"tools-source": {"type": "local_dir", "src": str(package)}}},
    }
    if peer is not None:
        payload = peer.wheel.read_bytes()
        fetch_step = {
            "kind": "fetch_artifact",
            "network": "host_tools",
            "ruleId": "wheel",
            "path": peer.path.lstrip("/"),
            "query": {},
            "sha256": hashlib.sha256(payload).hexdigest(),
            "maxBytes": len(payload),
            "destination": "${PACKAGE}/fetched.whl",
            "timeoutSeconds": 10,
        }
        settings["network"] = {**peer.network, "transport": "host_tools"}
        settings["credentials"] = {
            "bindings": [
                {
                    "id": "wheel-auth",
                    "kind": "host_auth",
                    "source": {"secretRef": "vault://fixture/wheel"},
                    "allowedHosts": ["api.test"],
                    "phases": ["setup"],
                }
            ]
        }
        settings["capabilities"]["tools"]["setup"].insert(0, fetch_step)
        report["package_fetch_plan"] = {
            "step": fetch_step,
            "network": settings["network"],
            "execution": "Host EgressGate fetch; Docker compute network none; declared command imports the fetched wheel",
        }

    def capture_fetch(stage, target):
        receipt = {
            "budget": deepcopy(target.prepared.input_budget.summary()),
            "fetches": deepcopy(target.files.content.fetches),
            "request_count": len(peer.requests),
            "phase": target.control.phase.value,
            "epoch": target.control.epoch,
        }
        report.setdefault("package_fetch_stages", {})[stage] = receipt
        return receipt

    async def new_runtime(*, restoring=False):
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            allowed_tools=[*allowed, SimpleNamespace(name="get_skill")],
            data_root=base / "package-preparation",
            overrides=settings,
            **({"control_runtime": peer.controls} if peer is not None else {}),
        )
        runtimes.append(runtime)
        if peer is not None:
            peer.runtime = runtime
        original_bootstrap = runtime._run_bootstrap

        async def bootstrap():
            session = await runtime.workspace.start()
            report["bootstrap_container"] = session.state.container_id
            report.setdefault("allocations", []).append(
                {
                    "container": session.state.container_id,
                    "generation": runtime.control.identity.generation,
                    "restoring": restoring,
                }
            )
            persist()
            if restoring:
                raise AssertionError("snapshot recovery repeated setup")
            if peer is not None:
                capture_fetch("before_bootstrap", runtime)
            await original_bootstrap()

        runtime._run_bootstrap = bootstrap
        with agent_session_scope(history):
            agent = await create_dev_agent(
                runtime.tools, sandbox=runtime, extra_mcp_server_configs=[config]
            )
        session = await runtime.workspace.start()
        container = client.containers.get(session.state.container_id)
        report["containers"].append(container.id)
        report.setdefault("container_owners", []).append(
            {
                "id": container.id,
                "labels": container.attrs["Config"]["Labels"],
                "image_id": container.attrs["Image"],
                "restoring": restoring,
            }
        )
        persist()
        assert container.attrs["Config"]["Labels"][label] == run_id
        if peer is not None:
            assert set(container.attrs["NetworkSettings"]["Networks"]) == {"none"}
        return runtime, agent, session

    runtime, agent, session = await new_runtime()
    server = agent._koder_mcp_servers[0]
    report["agent_schema_before"] = {
        tool.name: deepcopy(tool.params_json_schema)
        for tool in agent.tools
        if tool.name.startswith("mcp__")
    }
    packages = runtime.capability_packages
    root = packages.packages["tools"].root
    absolute_root = str(Path(session.state.manifest.root) / root)

    async def read(path, target=None):
        target = target or runtime
        return await target.backend_control.read_bounded(
            target.workspace,
            Path(path),
            user=target.run_as,
            max_bytes=1024 * 1024,
            timeout=10,
        )

    async def peek(server, version):
        return json.loads((await server.call_tool("peek", {version: "probe"})).content[0].text)

    async def directory_mode(target):
        current = await target.workspace.start()
        result = await current.exec(
            "python3",
            "-c",
            "import json,os,stat,sys; print(json.dumps({'uid':os.getuid(),'mode':stat.S_IMODE(os.stat(sys.argv[1]).st_mode)}))",
            str(Path(current.state.manifest.root) / root),
            shell=False,
            user=target.run_as,
        )
        assert result.ok(), result.stderr
        return json.loads(result.stdout)

    initial = await peek(server, "v1")
    assert initial["resource"] == "v1" and initial["version"] == "v1", initial
    assert run_as is None or initial["uid"] == 1000, initial
    assert await read(root + "/deps/installed") == b"v1"
    assert await read("repo/setup-runs") == b"1"
    assert "SKILL_BODY_V1" in await invoke(runtime, "get_skill", skill_name="package-live")
    old = deepcopy(packages.packages["tools"].record)
    identity = deepcopy(runtime.control.identity.__dict__)
    expiry = runtime.control.absolute_expires_at
    assert expiry is not None
    report["initial"] = {
        "mcp": initial,
        "record": old,
        "identity": identity,
        "absolute_expires_at": expiry,
        "directory": await directory_mode(runtime),
    }
    if peer is not None:
        initial_fetch = capture_fetch("initial", runtime)
        before_fetch = report["package_fetch_stages"]["before_bootstrap"]
        assert initial_fetch["request_count"] == 1
        assert len(initial_fetch["fetches"]) == 1
        receipt = initial_fetch["fetches"][0]
        assert receipt["status"] == "applied" and receipt["charged"] is True
        assert receipt["path"] == root + "/fetched.whl"
        assert receipt["sha256"] == fetch_step["sha256"] and receipt["size"] == len(payload)
        assert await read(root + "/fetched.whl") == payload
        assert await read(root + "/deps/fetched-value") == b"installed-offline"
        assert await read(root + "/deps/fetched-sha256") == fetch_step["sha256"].encode()
        for key in ("bytes", "staging_bytes"):
            assert initial_fetch["budget"][key] == before_fetch["budget"][key] + len(payload)
        for key in ("files", "entries"):
            assert initial_fetch["budget"][key] == before_fetch["budget"][key] + 1
    # Owned fixture mutation models an existing W edit, preserving readonly input mode.
    edited = await session.exec(
        "python3",
        "-c",
        "import os,stat,sys; from pathlib import Path; p=Path(sys.argv[1]); m=stat.S_IMODE(p.stat().st_mode); p.chmod(m|0o200); p.write_text('keep local work'); p.chmod(m)",
        str(Path(absolute_root) / "workspace-note"),
        shell=False,
    )
    assert edited.ok(), edited.stderr
    write_source(package, "v2")
    batch = await runtime.refresh_packages(["tools"])
    report["candidate"] = deepcopy(batch)
    report["status"] = "candidate_frozen"
    persist()
    assert batch["packages"]["tools"]["status"] == "requires_setup", batch
    budget = deepcopy(runtime.prepared.input_budget.summary())
    if peer is not None:
        assert capture_fetch("candidate_frozen", runtime)["request_count"] == 1
    assert await read(root + "/deps/installed") == b"v1"
    write_source(package, "v3")
    (package / "build.py").write_text("raise SystemExit('host v3 setup must never run')\n")
    result = await runtime.prepare_packages(batch["id"], ["tools"], timeout=10)
    report["preparation"] = asdict(result)
    report["status"] = "prepared"
    persist()
    assert result.stage == "complete" and result.exit_code == 0, result
    await refresh_dev_agent_mcp_tools(agent)
    report["agent_schema_after"] = {
        tool.name: deepcopy(tool.params_json_schema)
        for tool in agent.tools
        if tool.name.startswith("mcp__")
    }
    assert any("v2" in item["properties"] for item in report["agent_schema_after"].values())
    assert not any("v1" in item["properties"] for item in report["agent_schema_after"].values())
    refreshed = await peek(server, "v2")
    schema = [tool.model_dump(by_alias=True) for tool in await server.list_tools()]
    assert refreshed["version"] == "v2" and refreshed["resource"] == "v2", refreshed
    assert "v2" in schema[0]["inputSchema"]["properties"]
    assert "v1" not in schema[0]["inputSchema"]["properties"]
    assert "SKILL_BODY_V2" in await invoke(runtime, "get_skill", skill_name="package-live")
    assert await read(root + "/deps/installed") == b"v2"
    assert await read(root + "/deps/new") == b"new dependency v2"
    try:
        await read(root + "/deps/obsolete")
    except WorkspaceReadNotFoundError:
        pass
    else:
        raise AssertionError("obsolete v1 dependency survived v2 preparation")
    assert await read(root + "/workspace-note") == b"keep local work"
    assert await read("repo/setup-runs") == b"2"
    assert runtime.prepared.input_budget.summary() == budget
    if peer is not None:
        from koder_agent.harness.sandbox.control import ControlDeniedError
        from koder_agent.harness.sandbox.setup_fetch import run_setup_fetch

        prepared_fetch = capture_fetch("prepared", runtime)
        assert prepared_fetch["request_count"] == 1
        assert len(prepared_fetch["fetches"]) == 2
        receipt = prepared_fetch["fetches"][-1]
        assert receipt["status"] == "reused" and receipt["charged"] is False
        assert receipt["maintenance_operation_id"] == result.operation_id
        assert await read(root + "/fetched.whl") == payload
        assert await read(root + "/deps/fetched-value") == b"installed-offline"
        assert await read(root + "/deps/fetched-sha256") == fetch_step["sha256"].encode()
        try:
            await run_setup_fetch(
                runtime, packages.packages["tools"].declaration.setup[0], package_id="tools"
            )
        except ControlDeniedError as error:
            report["package_fetch_run_denial"] = str(error)
        else:
            raise AssertionError("package fetch was accepted during RUN")
        assert capture_fetch("run_denied", runtime) == prepared_fetch
        assert all(
            item["phase"] == "SETUP"
            and item["authenticated"]
            and not item["proxy_auth_forwarded"]
            and item["tls_version"]
            and item["response_bytes"] == len(payload)
            for item in peer.requests
        )
    assert runtime.control.absolute_expires_at == expiry
    assert runtime.control.identity.__dict__ == identity
    assert runtime.control.model_allowed
    record = deepcopy(packages.packages["tools"].record)
    assert record["revision"] != old["revision"]
    assert record["preparation_revision"] != old["preparation_revision"]
    assert "workspace-note" not in record["prepared_files"]
    assert record["preparation_context"]["input_files"]["workspace-note"]
    environment = record["preparation_context"]["environment"]
    execution = environment["execution"]
    actual_image = client.images.get(
        client.containers.get(session.state.container_id).attrs["Image"]
    )
    assert execution["image_id"] == actual_image.id
    assert execution["os"] == actual_image.attrs["Os"] == "linux"
    assert execution["architecture"] == actual_image.attrs["Architecture"]
    assert environment["host_platform"] == runtime.state.platform
    report["prepared"] = {
        "mcp": refreshed,
        "schema": schema,
        "record": record,
        "budget": budget,
        "environment": environment,
        "directory": await directory_mode(runtime),
    }
    assert report["prepared"]["directory"]["mode"] == report["initial"]["directory"]["mode"]
    old_heartbeat = "repo/package-heartbeat-" + initial["nonce"] + ".txt"
    new_heartbeat = "repo/package-heartbeat-" + refreshed["nonce"] + ".txt"
    ticks = [int(await read(old_heartbeat)), int(await read(new_heartbeat))]
    await asyncio.sleep(0.3)
    after_ticks = [int(await read(old_heartbeat)), int(await read(new_heartbeat))]
    report["process_domain"] = {"before": ticks, "after": after_ticks}
    assert ticks[0] == after_ticks[0] and ticks[1] < after_ticks[1]
    ledger = deepcopy(runtime.files.content.package_preparations[-1])
    index = (
        runtime.data_root
        / "package-preparations/preimages"
        / ledger["packages"]["tools"]["preimage"]
    )
    preimage = json.loads(index.read_text())
    preimage_bodies = {
        name: (index.parent / blob).read_bytes() for name, blob in preimage["blobs"].items()
    }
    assert preimage_bodies["deps/installed"] == b"v1"
    assert preimage_bodies["workspace-note"] == b"keep local work"
    report["preimage"] = {
        "index": str(index),
        "verified_bytes": {
            name: data.decode()
            for name, data in preimage_bodies.items()
            if name in {"deps/installed", "workspace-note"}
        },
    }
    report["setup_runs"] = [
        json.loads(line) for line in (await read("repo/setup-runs.jsonl")).splitlines()
    ]
    assert [item["count"] for item in report["setup_runs"]] == [1, 2]
    initial_mode = report["initial"]["directory"]["mode"]
    assert initial_mode == old["directories"]["."]["materialized_mode"]
    assert not initial_mode & 0o020
    assert all(
        item["root_mode"] == initial_mode | (0o020 if run_as is not None else 0)
        for item in report["setup_runs"]
    )
    report["checks"].append(
        "v1 real setup then frozen v2 candidate rebuild despite host v3; dependency, Skill and MCP schema agree"
    )
    report["checks"].append(
        "W edit and real W preimage survive; selected candidate is not charged twice; finite TTL is unchanged; old MCP domain stops"
    )

    async def repository_metadata(target):
        current = await target.workspace.start()
        probe = await current.exec(
            "python3",
            "-c",
            "import json,os,stat,sys; s=os.stat(sys.argv[1]); "
            "print(json.dumps({'uid':s.st_uid,'gid':s.st_gid,'mode':stat.S_IMODE(s.st_mode)}))",
            str(Path(current.state.manifest.root) / "repo"),
            shell=False,
            user=target.run_as,
        )
        assert probe.ok(), probe.stderr
        return json.loads(probe.stdout)

    original_repository = await repository_metadata(runtime)
    report["snapshot"] = await runtime.snapshot()
    descriptor = report["snapshot"]
    with tarfile.open(Path(descriptor["base_path"]) / (descriptor["id"] + ".tar")) as archive:
        member = next(
            item for item in archive.getmembers() if item.name.removeprefix("./") == "repo"
        )
        archived_repository = {"uid": member.uid, "gid": member.gid, "mode": member.mode}
    report["snapshot_repository_metadata"] = {
        "workspace": original_repository,
        "tar": archived_repository,
    }
    assert archived_repository == original_repository
    persist()
    old_generation = runtime.control.identity.generation
    await runtime.aclose()
    report["status"] = "closed_before_recovery"
    persist()
    restored, restored_agent, restored_session = await new_runtime(restoring=True)
    recovered = await peek(restored_agent._koder_mcp_servers[0], "v2")
    assert recovered["resource"] == "v2" and recovered["version"] == "v2"
    assert await read("repo/setup-runs", restored) == b"2"
    assert await read(root + "/deps/installed", restored) == b"v2"
    assert await read(root + "/workspace-note", restored) == b"keep local work"
    assert "SKILL_BODY_V2" in await invoke(restored, "get_skill", skill_name="package-live")
    recovered_record = restored.capability_packages.packages["tools"].record
    assert recovered_record["preparation_revision"] == record["preparation_revision"]
    assert restored.control.identity.generation != old_generation
    assert restored_session.state.container_id != session.state.container_id
    assert restored.control.absolute_expires_at == expiry
    if peer is not None:
        recovered_fetch = capture_fetch("restored", restored)
        assert recovered_fetch["request_count"] == prepared_fetch["request_count"]
        assert recovered_fetch["fetches"] == prepared_fetch["fetches"]
        assert recovered_fetch["budget"] == prepared_fetch["budget"]
        assert await read(root + "/fetched.whl", restored) == payload
        assert await read(root + "/deps/fetched-value", restored) == b"installed-offline"
    restored_repository = await repository_metadata(restored)
    assert restored_repository == original_repository
    write_probe = await finish(
        restored,
        await command(
            restored,
            "python3 -c 'import json,os; from pathlib import Path; "
            'p=Path("package-recovery-write-probe"); p.write_text("recovery write"); '
            'print(json.dumps({"uid":os.getuid(),"gid":os.getgid(),"body":p.read_text()})); '
            "p.unlink()'",
            workdir=str(Path(restored_session.state.manifest.root) / "repo"),
            timeout=10,
        ),
    )
    assert write_probe["exit_code"] == 0, write_probe
    written = json.loads(write_probe["output"])
    assert written["body"] == "recovery write"
    assert written["uid"] == (1000 if run_as is not None else 0)
    report["recovery"] = {
        "mcp": recovered,
        "generation": restored.control.identity.generation,
        "previous_generation": old_generation,
        "preparation_revision": recovered_record["preparation_revision"],
        "setup_count": 2,
        "directory": await directory_mode(restored),
        "repository_metadata": restored_repository,
        "repository_write": written,
    }
    report["checks"].append(
        "normal snapshot/close and same-record new-generation recovery retain prepared revision, dependencies and Skill/MCP without setup replay"
    )
    report["checks"].append(
        "snapshot tar and restored project retain the actual uid/gid/mode; the workload user creates, reads and removes a new file after recovery"
    )
    if peer is not None:
        report["checks"].append(
            "declared package fetch performs one authenticated SETUP-only HTTPS download; maintenance reuses the verified wheel without new requests or input charges; command consumes it and recovery repeats neither fetch nor setup"
        )
    report["status"] = "complete"
    persist()
