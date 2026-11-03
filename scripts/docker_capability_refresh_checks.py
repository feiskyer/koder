"""Live Docker acceptance for explicit in-session capability package refresh."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

PEER = r"""
import json, os, subprocess, sys, time, uuid
from pathlib import Path
root = Path(__file__).parent
version = "VERSION"
cached = (root / "resource.txt").read_text()
identity = {"nonce": uuid.uuid4().hex, "pid": os.getpid(), "uid": os.getuid(), "version": version}
heartbeat = "package-heartbeat-" + identity["nonce"] + ".txt"
child = subprocess.Popen([sys.executable, "-c", "import sys,time\nfrom pathlib import Path\np=Path(sys.argv[1])\nt=p.with_suffix('.next')\ni=0\nwhile True:\n i+=1\n t.write_text(str(i))\n t.replace(p)\n time.sleep(.1)", heartbeat], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
identity["child_pid"] = child.pid
while not Path(heartbeat).exists():
    time.sleep(.01)
with Path("package-startups.jsonl").open("a") as stream:
    stream.write(json.dumps(identity) + "\n")
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        result = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}, "serverInfo": {"name": "package-refresh", "version": version}}
    elif method == "tools/list":
        result = {"tools": [{"name": "peek", "description": "Read package " + version, "inputSchema": {"type": "object", "properties": {version: {"type": "string"}}, "required": [version], "additionalProperties": False}}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": json.dumps({**identity, "resource": cached, "arguments": request["params"].get("arguments", {})})}]}
    elif "id" not in request:
        continue
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


def definition(name, body):
    return f"---\nname: {name}\ndescription: Synthetic package skill\n---\n{body}\nRead resource.txt in this skill directory.\n"


def bootstrap_exec_receipt(args, user, result):
    return {
        "argv": [str(item) for item in args],
        "user": str(getattr(user, "name", user)) if user is not None else None,
        "exit_code": result.exit_code,
        "stdout": result.stdout.decode("utf-8", errors="replace"),
        "stderr": result.stderr.decode("utf-8", errors="replace"),
    }


async def verify_package_refresh(**kwargs):
    # Package inputs are synthetic host data outside both project and runtime state.
    directory = None
    try:
        with tempfile.TemporaryDirectory(prefix="koder-package-source-") as directory:
            await _verify(source_root=Path(directory), **kwargs)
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
    run_as=None,
):
    from agents import Runner
    from agents.sandbox.entries import File
    from agents.sandbox.types import Permissions
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.agentic.agent import create_dev_agent
    from koder_agent.core.scheduler import AgentScheduler
    from koder_agent.harness.agents.runtime_context import agent_session_scope
    from koder_agent.harness.commands.sandbox_control import input_refresh_command
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
    from koder_agent.tools.permission_context import get_tool_permission_context

    report["runtime"] = {
        "python": sys.executable,
        "versions": {
            name: importlib.metadata.version(name) for name in ("openai-agents", "mcp", "docker")
        },
        "argv": sys.argv,
    }
    project = Path(__file__).resolve().parents[1]
    report["source_sha256"] = {
        name: hashlib.sha256((project / name).read_bytes()).hexdigest()
        for name in (
            "scripts/docker_capability_refresh_checks.py",
            "scripts/docker_workspace_acceptance.py",
            "koder_agent/agentic/agent.py",
            "koder_agent/core/scheduler.py",
            "koder_agent/harness/sandbox/capabilities.py",
            "koder_agent/harness/sandbox/capability_refresh.py",
            "koder_agent/harness/sandbox/package_refresh_runtime.py",
            "koder_agent/harness/sandbox/sdk_binding.py",
            "koder_agent/harness/sandbox/skills.py",
        )
    }
    report["host_source"] = str(source_root)
    assert not source_root.is_relative_to(base) and not source_root.is_relative_to(origin)
    sources = {}
    for name in ("tools", "new-skill", "prepared"):
        sources[name] = source_root / name
        sources[name].mkdir()
        (sources[name] / "resource.txt").write_text(name + " resource v1")
    package = sources["tools"]
    (package / "server.py").write_text(PEER.replace("VERSION", "v1"))
    (package / "SKILL.md").write_text(definition("package-live", "SKILL_BODY_V1"))
    (package / "conflict.txt").write_text("baseline conflict")
    (package / "workspace-only.txt").write_text("baseline workspace")
    (sources["prepared"] / "build.py").write_text(
        "from pathlib import Path\nPath('built.txt').write_text('initial preparation')\n"
    )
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
    runtime = await ManagedSandbox.from_settings(
        origin=origin,
        history=history,
        allowed_tools=[*allowed, SimpleNamespace(name="get_skill")],
        data_root=base / "package-refresh",
        overrides={
            "enabled": True,
            "version": 1,
            "backend": "docker",
            **({"runAs": run_as} if run_as else {}),
            "skills": {"inherit": False},
            "limits": {"workspaceTtlSeconds": 300},
            "network": {"mode": "disabled", "transport": "host_tools"},
            "clientOptions": {"image": image, "labels": {label: run_id}},
            "capabilities": {
                **{name: {"manifestTarget": name + "-source"} for name in sources},
                "prepared": {
                    "manifestTarget": "prepared-source",
                    "setup": [
                        {
                            "kind": "command",
                            "argv": ["python3", "build.py"],
                        }
                    ],
                },
            },
            "manifest": {
                "entries": {
                    name + "-source": {"type": "local_dir", "src": str(path)}
                    for name, path in sources.items()
                }
            },
        },
    )
    runtimes.append(runtime)
    original_bootstrap = runtime._run_bootstrap

    async def observe_bootstrap():
        bootstrap_session = await runtime.workspace.start()
        report["bootstrap_container"] = bootstrap_session.state.container_id
        original_exec = bootstrap_session.exec
        prepared_package = runtime.capability_packages.packages["prepared"]
        workspace_root = Path(bootstrap_session.state.manifest.root)
        inspected_paths = [
            str(workspace_root / prepared_package.root),
            str(workspace_root / prepared_package.root / "build.py"),
            str(workspace_root / "prepared-source"),
        ]
        metadata_code = "import json,os,stat,sys; from pathlib import Path; print(json.dumps({'uid':os.getuid(),'gid':os.getgid(),'paths':{p:{'uid':(s:=Path(p).stat()).st_uid,'gid':s.st_gid,'mode':oct(stat.S_IMODE(s.st_mode))} for p in sys.argv[1:]}}))"
        probe = await original_exec(
            "python3",
            "-c",
            metadata_code,
            *inspected_paths,
            shell=False,
            user=runtime.run_as,
        )
        assert probe.ok(), probe.stderr
        report["bootstrap_identity"] = json.loads(probe.stdout)
        host_stat = sources["prepared"].stat()
        report["bootstrap_host_source"] = {
            "path": str(sources["prepared"]),
            "uid": host_stat.st_uid,
            "gid": host_stat.st_gid,
            "mode": oct(host_stat.st_mode & 0o777),
        }

        async def observed_exec(*args, **kwargs):
            if "build.py" in str(args):
                setup_probe = await original_exec(
                    "python3",
                    "-c",
                    metadata_code,
                    *inspected_paths,
                    shell=False,
                    user=runtime.run_as,
                )
                assert setup_probe.ok(), setup_probe.stderr
                report["bootstrap_setup_identity"] = json.loads(setup_probe.stdout)
            result = await original_exec(*args, **kwargs)
            if "build.py" in str(args):
                report.setdefault("bootstrap_commands", []).append(
                    bootstrap_exec_receipt(args, kwargs.get("user"), result)
                )
            return result

        bootstrap_session.exec = observed_exec
        try:
            await original_bootstrap()
        finally:
            bootstrap_session.exec = original_exec

    runtime._run_bootstrap = observe_bootstrap
    with agent_session_scope(history):
        agent = await create_dev_agent(
            runtime.tools, sandbox=runtime, extra_mcp_server_configs=[config]
        )
    owner = agent._koder_mcp_servers
    server = owner[0]
    session = await runtime.workspace.start()
    container_id = session.state.container_id
    report["containers"].append(container_id)
    before_container = client.containers.get(container_id).attrs
    report["container_owner"] = {"id": container_id, "labels": before_container["Config"]["Labels"]}
    assert before_container["Config"]["Labels"][label] == run_id
    control_id = deepcopy(runtime.control.identity.__dict__)
    epoch = runtime.control.epoch
    expiry = runtime.control.absolute_expires_at
    assert expiry is not None, "the fixture must exercise an actual absolute deadline"
    packages = runtime.capability_packages
    report["package_bindings"] = {
        name: {
            "source": item.source.model_dump(mode="json"),
            "binding_digest": item.binding_digest,
            "root": item.root,
        }
        for name, item in packages.packages.items()
    }
    root = packages.packages["tools"].root
    absolute_root = str(Path(session.state.manifest.root) / root)

    async def run_directory_receipt():
        prepared_path = str(Path(session.state.manifest.root) / packages.packages["prepared"].root)
        probe = await session.exec(
            "python3",
            "-c",
            "import json,os,stat,sys; from pathlib import Path\np=Path(sys.argv[1]); s=p.stat(); result={'uid':os.getuid(),'gid':os.getgid(),'owner_uid':s.st_uid,'owner_gid':s.st_gid,'mode':stat.S_IMODE(s.st_mode)}\nif os.getuid()!=0:\n try:\n  q=p/'.run-write-probe'; q.write_text('synthetic'); q.unlink(); result['write_denied']=False\n except PermissionError as error:\n  result['write_denied']=True; result['error']=str(error)\nprint(json.dumps(result))",
            prepared_path,
            shell=False,
            user=runtime.run_as,
        )
        assert probe.ok(), probe.stderr
        receipt = json.loads(probe.stdout)
        assert (
            receipt["mode"]
            == packages.packages["prepared"].record["directories"]["."]["materialized_mode"]
        ), receipt
        if run_as is not None:
            assert receipt["uid"] != 0 and receipt["write_denied"], receipt
        return receipt

    report["run_directory_after_setup"] = await run_directory_receipt()

    async def read(path):
        return await runtime.backend_control.read_bounded(
            runtime.workspace, Path(path), user=runtime.run_as, max_bytes=1024 * 1024, timeout=10
        )

    async def peek(version):
        return json.loads((await server.call_tool("peek", {version: "probe"})).content[0].text)

    async def checked_command(cmd):
        report.setdefault("commands", []).append(cmd)
        result = await finish(runtime, await command(runtime, cmd, timeout=10))
        assert result["exit_code"] == 0, result
        return result

    initial = await peek("v1")
    old_heartbeat = "repo/package-heartbeat-" + initial["nonce"] + ".txt"
    first_tick = int(await read(old_heartbeat))
    await asyncio.sleep(0.3)
    active_tick = int(await read(old_heartbeat))
    assert active_tick > first_tick, "initial MCP child did not make progress"
    schema_before = [tool.model_dump(by_alias=True) for tool in await server.list_tools()]
    report["schema_before"] = schema_before
    assert initial["resource"] == "tools resource v1" and initial["version"] == "v1"
    assert "v1" in schema_before[0]["inputSchema"]["properties"]
    assert run_as is None or initial["uid"] != 0, initial
    assert "SKILL_BODY_V1" in await invoke(runtime, "get_skill", skill_name="package-live")
    report["initial"] = {
        "mcp": initial,
        "schema": schema_before,
        "control_identity": control_id,
        "epoch": epoch,
        "absolute_expires_at": expiry,
    }
    mcp_name = next(tool.name for tool in agent.tools if tool.name.startswith("mcp__"))
    agent.model = ScriptedModel(
        [
            [function_call(mcp_name, {"v1": "initial model turn"}, call_id="initial-mcp")],
            [assistant_message("initial package observed")],
        ]
    )
    with agent_session_scope(history):
        initial_turn = await Runner.run(
            agent,
            "Inspect the synthetic package before refresh",
            session=history,
            run_config=await runtime.run_config(),
        )
        await runtime.capture_result(initial_turn, agent=agent)
    assert "tools resource v1" in json.dumps(initial_turn.to_input_list())
    agent.model.assert_complete()
    report["model_mcp_schema_before"] = {
        tool.name: deepcopy(tool.params_json_schema)
        for tool in agent.model.first_call.tools
        if tool.name.startswith("mcp__")
    }
    permission_context = get_tool_permission_context()
    scheduler = AgentScheduler(
        session_id=history.session_id,
        project_root=origin,
        permission_service=permission_context.permission_service,
        approver=permission_context.approver,
    )
    scheduler.session.close()
    scheduler.session = history
    scheduler.dev_agent = agent
    scheduler.sandbox = runtime
    scheduler.tools = runtime.tools
    scheduler._agent_initialized = True
    scheduler._sandbox_checked = True
    scheduler._migration_done = True
    scheduler._mcp_servers = owner
    runtime._acceptance_scheduler = scheduler

    await checked_command("printf workspace-independent > sample.txt")
    (origin / "sample.txt").write_text("host independent")
    before_budget = runtime.prepared.input_budget.summary()
    (package / "server.py").write_text(PEER.replace("VERSION", "v2"))
    (package / "resource.txt").write_text("tools resource v2")
    (package / "SKILL.md").write_text(definition("package-live", "SKILL_BODY_V2"))
    result = await input_refresh_command(runtime, ["--package", "tools"])
    report["first_refresh"] = result
    assert "package tools: processed" in result, result
    assert "Input refresh failed" not in result, result
    refreshed = await peek("v2")
    old_tick = int(await read(old_heartbeat))
    new_heartbeat = "repo/package-heartbeat-" + refreshed["nonce"] + ".txt"
    new_tick = int(await read(new_heartbeat))
    await asyncio.sleep(0.3)
    stopped_tick = int(await read(old_heartbeat))
    fresh_tick = int(await read(new_heartbeat))
    report["process_domain"] = {
        "old_initial_ticks": [first_tick, active_tick],
        "old_after_refresh_ticks": [old_tick, stopped_tick],
        "new_after_refresh_ticks": [new_tick, fresh_tick],
        "container_started_before": before_container["State"]["StartedAt"],
        "container_started_after": client.containers.get(container_id).attrs["State"]["StartedAt"],
    }
    assert old_tick == stopped_tick and fresh_tick > new_tick, report["process_domain"]
    schema_after = [tool.model_dump(by_alias=True) for tool in await server.list_tools()]
    report["schema_after"] = schema_after
    assert refreshed["version"] == "v2" and refreshed["resource"] == "tools resource v2", refreshed
    assert refreshed["nonce"] != initial["nonce"]
    assert (
        "v2" in schema_after[0]["inputSchema"]["properties"]
        and "v1" not in schema_after[0]["inputSchema"]["properties"]
    )
    assert session.state.container_id == container_id
    assert runtime.control.identity.__dict__ == control_id
    assert runtime.control.epoch == epoch + 1
    assert runtime.control.absolute_expires_at == expiry and runtime.control.model_allowed
    after_budget = runtime.prepared.input_budget.summary()
    assert packages.budget is runtime.prepared.input_budget
    refreshed_bytes = sum(
        (package / name).stat().st_size for name in ("server.py", "resource.txt", "SKILL.md")
    )
    assert after_budget["bytes"] == before_budget["bytes"] + refreshed_bytes
    assert after_budget["files"] == before_budget["files"] + 3
    assert after_budget["entries"] == before_budget["entries"] + 3
    assert (origin / "sample.txt").read_text() == "host independent"
    assert await read("repo/sample.txt") == b"workspace-independent"
    report["refreshed"] = {
        "mcp": refreshed,
        "schema": schema_after,
        "budget_before": before_budget,
        "budget_after": after_budget,
        "epoch": runtime.control.epoch,
        "absolute_expires_at": runtime.control.absolute_expires_at,
    }
    report["checks"].append(
        "real Docker package refresh replaces MCP startup resource and tools/list schema inside the same owned container and control generation"
    )
    report["checks"].append(
        "the old MCP child makes no further heartbeat progress while the refreshed process domain does; exact changed input bytes are cumulatively charged against the original deadline"
    )

    agent.model = ScriptedModel(
        [
            [function_call(mcp_name, {"v2": "next scheduler turn"}, call_id="fresh-mcp")],
            [function_call("get_skill", {"skill_name": "package-live"}, call_id="fresh-skill")],
            [
                function_call(
                    "read_file", {"path": absolute_root + "/resource.txt"}, call_id="fresh-resource"
                )
            ],
            [assistant_message("package skill refreshed")],
        ]
    )
    # Human approval/typing leaves the long-lived MCP idle beyond the Docker
    # control client's 3-second HTTP timeout before the next model turn.
    await asyncio.sleep(3.5)
    runtime.control.require_model()
    report["mcp_idle_seconds_before_next_turn"] = 3.5
    scheduler.streaming = True
    output = await scheduler.handle(
        "Read refreshed synthetic skill and its resource", render_output=False
    )
    assert output == "package skill refreshed", output
    assert scheduler.dev_agent is agent and scheduler.sandbox is runtime
    serialized = json.dumps(await history.get_items())
    assert "SKILL_BODY_V2" in serialized and "tools resource v2" in serialized, serialized
    agent.model.assert_complete()
    report["checks"].append(
        "after idle beyond the control HTTP timeout, the existing agent uses the real SDK streaming turn to call the refreshed MCP, load the skill and read its resource"
    )
    agent_mcp = [tool for tool in agent.model.first_call.tools if tool.name.startswith("mcp__")]
    report["model_mcp_schema"] = {tool.name: tool.params_json_schema for tool in agent_mcp}
    report["model_mcp_schema_verified"] = bool(agent_mcp) and all(
        "v2" in tool.params_json_schema.get("properties", {}) for tool in agent_mcp
    )
    assert report["model_mcp_schema_verified"], report["model_mcp_schema"]
    assert "next scheduler turn" in serialized and "tools resource v2" in serialized

    # Seed an already-existing W version through the SDK control identity. This
    # is fixture setup, not evidence that runAs can alter readonly package input.
    mutation_paths = [Path(absolute_root) / name for name in ("conflict.txt", "workspace-only.txt")]
    metadata_code = "import json,stat,sys; from pathlib import Path; print(json.dumps({p:{'uid':(s:=Path(p).stat()).st_uid,'gid':s.st_gid,'mode':stat.S_IMODE(s.st_mode)} for p in sys.argv[1:]}))"
    before = await session.exec(
        "python3", "-c", metadata_code, *mutation_paths, shell=False, user=runtime.run_as
    )
    assert before.ok(), before.stderr
    metadata = json.loads(before.stdout)
    if run_as is not None:
        denied_args = (
            "python3",
            "-c",
            "import os,stat,sys; p=sys.argv[1]; os.chmod(p,stat.S_IMODE(os.stat(p).st_mode))",
            mutation_paths[0],
        )
        denied = await session.exec(*denied_args, shell=False, user=runtime.run_as)
        report["readonly_workload_chmod"] = bootstrap_exec_receipt(
            denied_args, runtime.run_as, denied
        )
        assert not denied.ok() and b"PermissionError" in denied.stderr, report[
            "readonly_workload_chmod"
        ]
    for path, body in zip(mutation_paths, (b"workspace conflict", b"workspace edit")):
        await File(
            content=body,
            group=runtime.run_as,
            permissions=Permissions.from_mode(metadata[str(path)]["mode"]),
        ).apply(session, path, base_dir=runtime.data_root)
    after = await session.exec(
        "python3", "-c", metadata_code, *mutation_paths, shell=False, user=runtime.run_as
    )
    assert after.ok() and json.loads(after.stdout) == metadata, after.stderr
    report["workspace_fixture_seeding"] = {
        "method": "SDK File.apply using control identity",
        "workload_write_capability": False,
        "metadata_before_and_after": metadata,
    }
    (package / "conflict.txt").write_text("host conflict")
    result = await input_refresh_command(runtime, ["--package", "tools"])
    report["conflict_refresh"] = result
    assert f"conflict: {root}/conflict.txt" in result, result
    assert f"kept: {root}/workspace-only.txt" in result, result
    assert await read(root + "/conflict.txt") == b"workspace conflict"
    assert await read(root + "/workspace-only.txt") == b"workspace edit"
    assert (package / "conflict.txt").read_text() == "host conflict"
    assert (package / "workspace-only.txt").read_text() == "baseline workspace"
    try:
        await runtime.export([absolute_root + "/conflict.txt"])
    except (PermissionError, ValueError) as error:
        report["package_export_rejected"] = str(error)
    else:
        raise AssertionError("capability package unexpectedly entered host export mappings")
    assert (package / "conflict.txt").read_text() == "host conflict"
    assert (package / "workspace-only.txt").read_text() == "baseline workspace"
    assert not any(path.startswith(".koder/capabilities") for path in runtime.prepared.source_roots)
    report["checks"].append(
        "three-way package refresh preserves independent workspace edits and divergent host/workspace bytes; package roots have no host export mapping"
    )

    (sources["new-skill"] / "SKILL.md").write_text(
        definition("new-package-live", "NEW_AUTHORIZED_SKILL")
    )
    result = await input_refresh_command(runtime, ["--package", "new-skill"])
    report["new_skill_refresh"] = result
    assert "package new-skill: processed" in result, result
    assert "NEW_AUTHORIZED_SKILL" in await invoke(
        runtime, "get_skill", skill_name="new-package-live"
    )
    assert any(
        item["tool"] == "sandbox_skill_refresh"
        and item["arguments"].get("package_id") == "new-skill"
        for item in report.get("approval_calls", [])
    ), report.get("approval_calls")
    report["checks"].append(
        "new definition from the refreshed declared host package is explicitly authorized and callable as a skill"
    )

    prepared = packages.packages["prepared"]
    old_prepared = deepcopy(prepared.record)
    (sources["prepared"] / "resource.txt").write_text("prepared resource v2")
    result = await input_refresh_command(runtime, ["--package", "prepared"])
    report["maintenance_refresh"] = result
    assert "package prepared: requires maintenance" in result, result
    batch = runtime.files.content.package_refreshes[-1]
    candidate = next(item for item in batch["items"] if item["relative"] == "resource.txt")
    assert (
        runtime.data_root / "capability-refresh" / "candidates" / candidate["candidate"]
    ).read_bytes() == b"prepared resource v2"
    assert await read(prepared.root + "/resource.txt") == b"prepared resource v1"
    assert await read(prepared.root + "/built.txt") == b"initial preparation"
    assert prepared.record["preparation_revision"] == old_prepared["preparation_revision"]
    report["checks"].append(
        "prepared package changes retain a durable maintenance candidate without changing the published source or rerunning preparation; NEXT03 remains unaccepted"
    )
    assert runtime.control.absolute_expires_at == expiry and runtime.control.model_allowed
    report["run_directory_after_refreshes"] = await run_directory_receipt()
    report["refreshes"] = deepcopy(runtime.files.content.package_refreshes)
    report["owned_volumes"] = list(runtime.backend_control.volume_mounts)
    report["startups"] = [
        json.loads(line)
        for line in (await read("repo/package-startups.jsonl")).decode().splitlines()
    ]
    report["final_container"] = {
        "id": session.state.container_id,
        "labels": client.containers.get(container_id).attrs["Config"]["Labels"],
    }
    await runtime.aclose()
    saved = json.loads((runtime.data_root / "state.json").read_text())
    assert saved["content"]["package_refreshes"] == report["refreshes"]
    assert saved["status"] == "closed", saved["status"]
    assert saved["sandbox_state"]["snapshot"]["id"] in saved["snapshots"]
    report["saved"] = {
        "status": saved["status"],
        "snapshot": saved["sandbox_state"].get("snapshot"),
        "snapshots": saved.get("snapshots", {}),
        "skill_policies": saved.get("skill_policies", {}),
    }
    for volume in report["owned_volumes"]:
        assert not client.volumes.list(filters={"name": volume}), volume
    report["checks"].append(
        "close persists package refresh and snapshot receipts and deletes owned package volumes"
    )
