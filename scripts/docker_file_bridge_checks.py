"""Real host stdio MCP file copies and explicit returns to an owned Docker workspace."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import os
import stat
import sys
import tarfile
from copy import deepcopy
from pathlib import Path

CSV = "name,value\nalpha,1\n中文,2\n".encode()
BINARY = bytes(range(256)) + b"\x00\xff binary file bridge"


async def verify_file_bridge(
    *,
    base,
    origin,
    history,
    allowed,
    runtimes,
    image,
    label,
    run_id,
    report,
    client,
    persist,
    run_as=None,
):
    from koder_agent.agentic.agent import create_dev_agent
    from koder_agent.harness.agents.runtime_context import agent_session_scope
    from koder_agent.harness.commands.sandbox_control import (
        artifact_command,
        bridge_command,
        preservation_receipts,
    )
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.mcp.file_adapters import (
        FileAdapter,
        InputField,
        OutputField,
        register_file_adapter,
    )
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
    from koder_agent.tools.permission_context import (
        get_tool_permission_context,
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    project = Path(__file__).resolve().parents[1]
    fixture = project / "tests/fixtures/mcp_file_bridge_server.py"
    data_root = (base / "file-bridge").resolve()
    copy_root = data_root / "mcp-file-bridge/copies"
    trace = (base / "file-bridge-trace.jsonl").resolve()
    report["runtime"] = {
        "python": sys.executable,
        "argv": sys.argv,
        "versions": {
            name: importlib.metadata.version(name) for name in ("openai-agents", "mcp", "docker")
        },
    }
    report["daemon"] = {"id": client.info()["ID"], "endpoint": client.api.base_url}
    report["source_sha256"] = {
        name: hashlib.sha256((project / name).read_bytes()).hexdigest()
        for name in (
            "scripts/docker_file_bridge_checks.py",
            "scripts/docker_workspace_acceptance.py",
            "tests/fixtures/mcp_file_bridge_server.py",
            "koder_agent/agentic/agent.py",
            "koder_agent/harness/commands/sandbox_control.py",
            "koder_agent/harness/sandbox/file_bridge.py",
            "koder_agent/harness/sandbox/mcp_file_bridge.py",
            "koder_agent/harness/sandbox/sdk_binding.py",
            "koder_agent/harness/sandbox/artifacts.py",
            "koder_agent/harness/sandbox/output_artifacts.py",
            "koder_agent/mcp/file_adapters.py",
            "koder_agent/mcp/file_bridge_call.py",
            "koder_agent/mcp/server_config.py",
            "koder_agent/mcp/server_factory.py",
        )
    }
    report["status"] = "preparing_fixture"
    persist()
    for name, data in (("data.csv", CSV), ("data.bin", BINARY)):
        (origin / name).write_bytes(data)
    adapter_id = "acceptance.echo_base64"
    register_file_adapter(
        FileAdapter(
            adapter_id,
            "echo_base64",
            (InputField("file", ("data",), "base64"),),
            (
                OutputField(
                    "result",
                    result_field=("blob",),
                    encoding="base64",
                    mime="application/octet-stream",
                ),
            ),
        )
    )
    config = MCPServerConfig(
        name="files",
        transport_type=MCPServerType.STDIO,
        command=sys.executable,
        args=["-I", str(fixture), "--root", "@koder:bridge-root", "--trace", str(trace)],
        execution={
            "location": "host",
            "required": True,
            "file_adapters": [
                "filesystem.write_file.utf8",
                "filesystem.edit_file",
                "filesystem.move_file",
                adapter_id,
            ],
        },
    )
    report["host_mcp_command"] = [config.command, *config.args]
    runtime = await ManagedSandbox.from_settings(
        origin=origin,
        history=history,
        allowed_tools=allowed,
        data_root=data_root,
        overrides={
            "enabled": True,
            "version": 1,
            "backend": "docker",
            "memory": False,
            "skills": {"inherit": False},
            "limits": {"workspaceTtlSeconds": 300},
            **({"runAs": run_as} if run_as else {}),
            "network": {"mode": "disabled", "transport": "host_tools"},
            "clientOptions": {"image": image, "labels": {label: run_id}},
        },
    )
    runtimes.append(runtime)
    bootstrap = runtime._run_bootstrap

    async def observe_bootstrap():
        current = await runtime.workspace.start()
        report["bootstrap_container"] = current.state.container_id
        report["allocation"] = {
            "container": current.state.container_id,
            "generation": runtime.control.identity.generation,
            "volume_ids": list(runtime.backend_control.volume_mounts),
        }
        persist()
        await bootstrap()

    runtime._run_bootstrap = observe_bootstrap
    context = get_tool_permission_context()
    deny_first_return = True

    async def approve(tool, arguments, _decision):
        nonlocal deny_first_return
        approved = not (tool == "mcp_artifact_transfer" and deny_first_return)
        if not approved:
            deny_first_return = False
        report.setdefault("bridge_approvals", []).append(
            {
                "tool": tool,
                "arguments": arguments,
                "approved": approved,
            }
        )
        return approved

    token = set_tool_permission_context(context.permission_service, approver=approve)
    saved_id = None
    try:
        with agent_session_scope(history):
            agent = await create_dev_agent(
                runtime.tools, sandbox=runtime, extra_mcp_server_configs=[config]
            )
        session = await runtime.workspace.start()
        container = client.containers.get(session.state.container_id)
        assert container.attrs["Config"]["Labels"][label] == run_id
        assert set(container.attrs["NetworkSettings"]["Networks"]) == {"none"}
        report["containers"].append(container.id)
        report["container_owner"] = {
            "id": container.id,
            "labels": container.attrs["Config"]["Labels"],
        }
        report["private_copy_root"] = {
            "path": str(copy_root),
            "mode": stat.S_IMODE(copy_root.stat().st_mode),
        }
        assert report["private_copy_root"]["mode"] == 0o700
        observed_roots = [
            item["root"]
            for line in trace.read_text().splitlines()
            if (item := json.loads(line))["event"] == "start"
        ]
        report["host_mcp_observed_roots"] = observed_roots
        assert observed_roots and set(observed_roots) == {str(copy_root)}
        report["published_bindings"] = {
            name: {"server": binding.server.name, "raw_tool": binding.tool_name}
            for name, binding in agent._koder_mcp_bindings.items()
        }
        report["bridge_list"] = await bridge_command(runtime, ["list"], agent=agent)
        before_budget = deepcopy(runtime.prepared.input_budget.summary())
        returned_payloads = {}
        persist()

        def events():
            return [json.loads(line) for line in trace.read_text().splitlines()]

        def calls():
            return [item for item in events() if item["event"] == "call"]

        async def call(tool, adapter, source, arguments=None):
            argv = [
                "call",
                "mcp__files__" + tool,
                adapter,
                json.dumps({"file": {"path": source}}, ensure_ascii=False),
                json.dumps(arguments or {}, ensure_ascii=False),
            ]
            response = await bridge_command(runtime, argv, agent=agent)
            report.setdefault("bridge_commands", []).append({"argv": argv, "response": response})
            record = runtime.files.content.bridge_calls[-1]
            assert record["call_outcome"] == "success", response
            assert record["cleanup_outcome"] == "complete", response
            assert not list(copy_root.iterdir())
            persist()
            return record

        async def returned(record, expected):
            assert record["return_transfer_outcome"] == "complete", record
            artifacts = [
                item
                for item in runtime.files.content.artifacts
                if item["id"] in record["returned_artifacts"]
            ]
            assert len(artifacts) == 1, artifacts
            artifact = artifacts[0]
            data = await runtime.backend_control.read_bounded(
                runtime.workspace,
                Path(artifact["path"]),
                user=runtime.run_as,
                max_bytes=len(expected) + 1,
                timeout=10,
            )
            assert data == expected
            path = str(Path(session.state.manifest.root) / artifact["path"])
            observed = await session.exec(
                "python3",
                "-c",
                "import hashlib,json,os,stat,sys; from pathlib import Path; p=Path(sys.argv[1]); s=p.stat(); print(json.dumps({'uid':os.getuid(),'gid':os.getgid(),'file_uid':s.st_uid,'file_gid':s.st_gid,'mode':stat.S_IMODE(s.st_mode),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))",
                path,
                shell=False,
                user=runtime.run_as,
            )
            assert observed.ok(), observed.stderr
            identity = json.loads(observed.stdout)
            assert identity["uid"] == (1000 if run_as else 0), identity
            assert identity["sha256"] == hashlib.sha256(expected).hexdigest()
            returned_payloads[artifact["path"]] = expected
            report.setdefault("returned_files", []).append(
                {
                    "call_id": record["id"],
                    "binding_digest": record["binding_digest"],
                    "artifact": deepcopy(artifact),
                    "workspace_absolute_path": path,
                    "workload_read": identity,
                }
            )
            return path

        first = await call("write_file", "filesystem.write_file.utf8", "data.csv")
        assert not deny_first_return
        assert first["return_transfer_outcome"] == "blocked", first
        assert runtime.prepared.input_budget.summary() == before_budget
        report["denied_return"] = deepcopy(first)
        rpc_count = len(calls())
        assert rpc_count == 1
        response = await bridge_command(runtime, ["receive", first["id"]], agent=agent)
        report["receive_command"] = {"call_id": first["id"], "response": response}
        assert len(calls()) == rpc_count, "receive repeated the host MCP RPC"
        csv_path = await returned(first, CSV)
        edited = CSV.replace(b"alpha,1", b"alpha,2")
        second = await call(
            "edit_file",
            "filesystem.edit_file",
            csv_path,
            {"edits": [{"oldText": "alpha,1", "newText": "alpha,2"}], "dryRun": False},
        )
        edited_path = await returned(second, edited)
        moved = await call("move_file", "filesystem.move_file", "data.bin")
        await returned(moved, BINARY)
        echoed = await call("echo_base64", adapter_id, "data.bin")
        await returned(echoed, BINARY)
        effects = calls()
        assert [item["tool"] for item in effects] == [
            "write_file",
            "edit_file",
            "move_file",
            "echo_base64",
        ]
        assert effects[0]["arguments"]["content"] == CSV.decode()
        assert base64.b64decode(effects[3]["arguments"]["data"], validate=True) == BINARY
        for item in effects:
            for key in ("path", "source", "destination"):
                if key in item["arguments"]:
                    assert Path(item["arguments"][key]).is_relative_to(copy_root)
        for name, data in (("data.csv", CSV), ("data.bin", BINARY)):
            assert (origin / name).read_bytes() == data
            assert (
                await runtime.backend_control.read_bounded(
                    runtime.workspace,
                    Path("repo") / name,
                    user=runtime.run_as,
                    max_bytes=len(data) + 1,
                    timeout=10,
                )
                == data
            )
        after_budget = deepcopy(runtime.prepared.input_budget.summary())
        for key in ("bytes", "staging_bytes"):
            assert after_budget[key] == before_budget[key] + sum(
                map(len, returned_payloads.values())
            )
        assert after_budget["files"] == before_budget["files"] + len(returned_payloads)
        report["input_budget"] = {"before": before_budget, "after": after_budget}
        assert runtime.files.content.exports == []
        report["before_independent_save"] = deepcopy(runtime.files.content.outputs)
        response = await artifact_command(runtime, ["capture", edited_path, "--save"])
        assert "independent save: saved" in response, response
        saved = runtime.files.content.outputs[-1]
        saved_id = saved["id"]
        assert await runtime.output_artifacts().read_saved(saved_id) == edited
        report["artifact_save"] = {"response": response, "record": deepcopy(saved)}
        snapshot = await runtime.snapshot()
        with tarfile.open(Path(snapshot["base_path"]) / (snapshot["id"] + ".tar")) as archive:
            members = {item.name.removeprefix("./"): item for item in archive.getmembers()}
            for path, expected in returned_payloads.items():
                assert archive.extractfile(members[path]).read() == expected
        report["snapshot"] = snapshot
        report["bridge_calls"] = deepcopy(runtime.files.content.bridge_calls)
        report["host_exports"] = deepcopy(runtime.files.content.exports)
        report["checks"].extend(
            [
                "real host MCP receives UTF8 CSV and edits private copies while original host and workspace inputs stay unchanged",
                "binary move and explicit structured base64 returns reach real Docker files readable by the configured workload UID",
                "denied first return resumes through bridge receive without another host RPC; only returned bytes consume input budget",
                "fixed adapter bindings select returned copy paths; response strings never authorize a guessed host file read",
                "workspace snapshot, explicit independent artifact save and absent host export have separate receipts",
            ]
        )
        report["status"] = "verified_before_close"
        persist()
    finally:
        try:
            await runtime.aclose()
            if saved_id is not None:
                assert await runtime.output_artifacts().read_saved(saved_id) == CSV.replace(
                    b"alpha,1", b"alpha,2"
                )
            if runtime.files is not None:
                state = json.loads((runtime.data_root / "state.json").read_text())
                report["preservation"] = preservation_receipts(state)
            if trace.exists():
                report["host_mcp_trace"] = [
                    json.loads(line) for line in trace.read_text().splitlines()
                ]
                pids = [
                    item["pid"] for item in report["host_mcp_trace"] if item["event"] == "start"
                ]
                report["host_mcp_cleanup"] = {"pids": pids, "confirmed_absent": []}
                for pid in pids:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        report["host_mcp_cleanup"]["confirmed_absent"].append(pid)
                    else:
                        raise AssertionError(f"owned host MCP PID survived close: {pid}")
            report["private_copies_removed"] = not copy_root.exists() or not list(
                copy_root.iterdir()
            )
            assert report["private_copies_removed"]
            persist()
        finally:
            reset_tool_permission_context(token)
    report["status"] = "complete"
    persist()
