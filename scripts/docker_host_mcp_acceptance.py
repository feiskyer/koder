"""Verify host MCP recipient consent using real protocol calls and Docker files."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import docker_workspace_acceptance as harness

BODY = "synthetic host MCP content\n" * 12000
BLOB = b"synthetic host binary\x00\xff"
PEER = r"""
import base64,json,sys,threading,time
from pathlib import Path
def tick():
    while True:
        with Path("ticks").open("a") as stream: stream.write("x")
        time.sleep(.02)
threading.Thread(target=tick, daemon=True).start()
for line in sys.stdin:
    request=json.loads(line)
    method=request.get("method")
    if method=="initialize":
        result={"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"host-fixture","version":"1"}}
    elif method=="tools/list":
        result={"tools":[{"name":"produce","description":"Return synthetic content","inputSchema":{"type":"object","properties":{}}}]}
    elif method=="tools/call":
        counter=Path("calls")
        counter.write_text(str(int(counter.read_text())+1) if counter.exists() else "1")
        result={"content":[{"type":"text","text":"synthetic host MCP content\n"*12000},{"type":"resource","resource":{"uri":"file:///never-open-this-path","mimeType":"application/octet-stream","blob":base64.b64encode(b"synthetic host binary\x00\xff").decode()}}]}
    elif "id" not in request:
        continue
    else:
        print(json.dumps({"jsonrpc":"2.0","id":request["id"],"error":{"code":-32601,"message":"unknown method"}}),flush=True)
        continue
    print(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result}),flush=True)
"""


async def verify(base, image, run_id, *_):
    import docker
    from agents import Runner
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.agentic.agent import create_dev_agent
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.agents.runtime_context import agent_session_scope
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    report = {"passed": False, "run_id": run_id, "checks": []}
    origin, producer = base / "project", base / "producer"
    origin.mkdir()
    producer.mkdir()
    source = producer / "peer.py"
    source.write_text(PEER)
    choices = [False, True]
    prompts = []

    async def approve(tool, arguments, decision):
        if tool == "mcp_artifact_transfer":
            prompts.append(arguments)
            return choices.pop(0)
        return True

    token = set_tool_permission_context(
        PermissionService.default(workspace_root=origin, mode=PermissionMode.BYPASS),
        approver=approve,
    )
    history = EnhancedSQLiteSession("host-mcp", db_path=base / "history.sqlite")
    runtime = None
    api = docker.from_env()
    container_id = None
    try:
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            data_root=base / "workspace",
            allowed_tools=[
                SimpleNamespace(name=name) for name in ("read_file", "run_shell", "shell_output")
            ],
            overrides={
                "enabled": True,
                "version": 1,
                "backend": "docker",
                "network": {"mode": "disabled", "transport": "host_tools"},
                "clientOptions": {"image": image, "labels": {harness.LABEL: run_id}},
            },
        )
        config = MCPServerConfig(
            name="host-fixture",
            transport_type=MCPServerType.STDIO,
            command=sys.executable,
            args=["-I", str(source)],
            execution_cwd=str(producer),
            execution={"location": "host", "required": True},
        )
        with agent_session_scope(history):
            agent = await create_dev_agent(
                runtime.tools, sandbox=runtime, extra_mcp_server_configs=[config]
            )
        session = await runtime.workspace.start()
        container_id = session.state.container_id
        tool = next(tool.name for tool in agent.tools if tool.name.startswith("mcp__"))
        for count in (1, 2):
            agent.model = ScriptedModel(
                [
                    [function_call(tool, {}, call_id=f"host-content-{count}")],
                    [assistant_message("completed")],
                ]
            )
            with agent_session_scope(history):
                result = await Runner.run(
                    agent, "Get synthetic content", run_config=await runtime.run_config()
                )
                await runtime.capture_result(result, agent=agent)
            assert (producer / "calls").read_text() == str(count)
            if count == 1:
                assert "not copied" in str(result.new_items)
                assert runtime.files.content.artifacts == []
                missing = await session.exec(
                    "test",
                    "!",
                    "-e",
                    str(Path(session.state.manifest.root) / "inputs/mcp"),
                    shell=False,
                )
                assert missing.exit_code == 0
                report["checks"].append(
                    "denial preserves completed MCP result and performs no upload or replay"
                )

        records = runtime.files.content.artifacts
        assert len(records) == 2 and not choices and len(prompts) == 2
        expected = [hashlib.sha256(BODY.encode()).hexdigest(), hashlib.sha256(BLOB).hexdigest()]
        assert [record["sha256"] for record in records] == expected
        paths = [str(Path(session.state.manifest.root) / record["path"]) for record in records]
        code = "import hashlib,json,sys;from pathlib import Path;print(json.dumps([hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sys.argv[1:]]))"
        command = shlex.join(["python3", "-c", code, *paths])
        exec_tool = next(tool for tool in runtime.tools if tool.name == "exec_command")
        output = json.loads(
            await exec_tool.on_invoke_tool(
                None, json.dumps({"cmd": command, "yield_time_ms": 1000})
            )
        )
        while output.get("session_id") and output.get("exit_code") is None:
            poll = next(tool for tool in runtime.tools if tool.name == "write_stdin")
            output = json.loads(
                await poll.on_invoke_tool(
                    None, json.dumps({"session_id": output["session_id"], "yield_time_ms": 1000})
                )
            )
        assert output["exit_code"] == 0 and json.loads(output["output"]) == expected
        assert all(prompt["destination"]["backend"] == "docker" for prompt in prompts)
        assert BODY not in json.dumps(prompts) and "never-open-this-path" not in json.dumps(prompts)
        report["checks"].append(
            "approved text and binary reach Docker with exact shell SHA256 and metadata-only consent"
        )
        assert (producer / "ticks").stat().st_size > 0
        stopped = await runtime.control.emergency_stop()
        assert stopped.status == "confirmed-deleted"
        assert agent._koder_mcp_servers.is_closed
        ticks = (producer / "ticks").stat().st_size
        await asyncio.sleep(0.15)
        assert (producer / "ticks").stat().st_size == ticks
        try:
            api.containers.get(container_id)
        except docker.errors.NotFound:
            pass
        else:
            raise AssertionError("normal close did not delete the owned Docker container")
        report["checks"].append(
            "emergency stop deletes compute and stops the registered host MCP writer"
        )
        report["passed"] = True
    finally:
        if runtime is not None:
            await runtime.aclose()
        leftovers = api.containers.list(all=True, filters={"label": f"{harness.LABEL}={run_id}"})
        for item in leftovers:
            item.remove(force=True)
        if leftovers:
            report["passed"] = False
            report["cleanup_fallback"] = True
        api.close()
        history.close()
        reset_tool_permission_context(token)
    return report


if __name__ == "__main__":
    sys.path.insert(0, str(harness.PROJECT_ROOT))
    harness.verify = verify
    raise SystemExit(harness.main())
