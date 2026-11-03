"""Live Docker MCP, capability-package and returned-artifact acceptance."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import shlex
from pathlib import Path

LONG_TEXT = "MCP 全文 UTF8\n" * 12000
BLOB = b"owned-mcp-blob\x00\n"
PEER = r"""
import base64, json, os, sys, threading
from pathlib import Path
trace = Path("mcp-startups.jsonl")
with trace.open("a") as out:
    out.write(json.dumps({"pid":os.getpid(),"uid":os.getuid(),"cwd":os.getcwd()})+"\n")
print("MCP_STDERR_SEPARATE", file=sys.stderr, flush=True)
def send(request, result):
    print(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result}, ensure_ascii=False),flush=True)
pending = {}
def effect(value):
    with Path('mcp-protocol.jsonl').open('a') as out: out.write(json.dumps(value)+'\n')
def notify(value):
    print(json.dumps({'jsonrpc':'2.0','method':'notifications/message','params':{'level':'info','logger':'fixture','data':value}}),flush=True)
def delayed(request, cancelled):
    if not cancelled.wait(5):
        effect({'event':'late-effect','id':request['id']})
        send(request,{'content':[{'type':'text','text':'finished'}]})
for line in sys.stdin:
    request=json.loads(line)
    method=request.get("method")
    if method=='notifications/cancelled':
        request_id=request['params']['requestId']
        effect({'event':'cancel-received','id':request_id})
        if request_id in pending: pending[request_id].set()
    elif method=="initialize":
        send(request,{"protocolVersion":"2025-11-25","capabilities":{"tools":{},"logging":{}},"serverInfo":{"name":"docker-mcp-fixture","version":"1"}})
    elif method=='logging/setLevel':
        send(request,{})
    elif method=="tools/list":
        send(request,{"tools":[{"name":"operate","description":"Synthetic workspace read/write and returned content","inputSchema":{"type":"object","properties":{"operation":{"type":"string"},"value":{"type":"string"}}}}]})
    elif method=="tools/call":
        args=request["params"].get("arguments",{})
        operation=args.get("operation","read")
        if operation=='notify':
            effect({'event':'notification-sent','id':request['id']})
            notify({'event':'notification','value':args.get('value')})
            send(request,{'content':[{'type':'text','text':'notification sent'}]})
            continue
        if operation=='cancel':
            effect({'event':'started','id':request['id']})
            cancelled=pending[request['id']]=threading.Event()
            threading.Thread(target=delayed,args=(request,cancelled),daemon=True).start()
            notify({'event':'started','id':request['id']})
            continue
        if operation=='eof':
            effect({'event':'eof-effect','id':request['id']})
            os._exit(23)
        path=Path("mcp-shared.txt")
        if operation=="write":
            path.write_text(args["value"])
            content=[{"type":"text","text":"MCP wrote shared workspace file"}]
        elif operation=="artifacts":
            content=[{"type":"text","text":"MCP 全文 UTF8\n"*12000},
                     {"type":"image","data":base64.b64encode(Path("sample.png").read_bytes()).decode(),"mimeType":"image/png"},
                     {"type":"resource","resource":{"uri":"file:///never-read-this-host-path","mimeType":"application/octet-stream","blob":base64.b64encode(b"owned-mcp-blob\x00\n").decode()}}]
        else:
            content=[{"type":"text","text":path.read_text()}]
        send(request,{"content":content})
    elif "id" in request:
        print(json.dumps({"jsonrpc":"2.0","id":request["id"],"error":{"code":-32601,"message":"Method not found"}}),flush=True)
for cancelled in pending.values(): cancelled.set()
"""


async def verify_mcp(
    *,
    base,
    client,
    report,
    origin,
    history,
    allowed,
    runtimes,
    image,
    label,
    run_id,
    invoke,
    command,
    finish,
):
    import docker
    from agents import Runner
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.agentic.agent import create_dev_agent
    from koder_agent.harness.agents.runtime_context import agent_session_scope
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.mcp import close_mcp_servers
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
    from koder_agent.mcp.server_factory import MCPServerFactory

    # Runtime rootfs is immutable. Provision the synthetic runAs account at
    # trusted image-build time, with no package install or workload setup escape.
    base_image = client.images.get(image)
    dockerfile = f"FROM {base_image.id}\nRUN id -u mcp-acceptance >/dev/null 2>&1 || useradd -U -M -s /usr/sbin/nologin mcp-acceptance\n"
    built, _ = await asyncio.to_thread(
        client.images.build,
        fileobj=io.BytesIO(dockerfile.encode()),
        tag="koder-mcp-acceptance:local",
        pull=False,
        rm=True,
        forcerm=True,
    )
    image = built.id
    report["mcp_image_id"] = image
    package = base / "mcp-tools"
    package.mkdir()
    source = package / "server.py"
    source.write_text(PEER)
    (origin / "mcp-shared.txt").write_text("before\n")
    config = MCPServerConfig(
        name="workspace-fixture",
        transport_type=MCPServerType.STDIO,
        execution={
            "location": "workspace",
            "package": "fixture",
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
        "backend": "docker",
        "version": 1,
        "runAs": "mcp-acceptance",
        "network": {"mode": "disabled", "transport": "host_tools"},
        "limits": {
            "workspaceIdleTimeoutSeconds": 120,
            "resources": {"cpu": 1, "memoryMiB": 256, "pids": 96},
        },
        "clientOptions": {"image": image, "labels": {label: run_id}},
        "capabilities": {"fixture": {"manifestTarget": "fixture-source"}},
        "manifest": {"entries": {"fixture-source": {"type": "local_dir", "src": str(package)}}},
    }
    owners = []
    observed = []
    pending_calls = []
    original_factory = MCPServerFactory._build_concrete_server

    async def observe(*args, **kwargs):
        server = await original_factory(*args, **kwargs)
        server._protocol_notifications = []
        server._protocol_notified = asyncio.Event()

        async def message_handler(message):
            if getattr(message, "method", None) == "notifications/message":
                server._protocol_notifications.append(message.params.data)
                server._protocol_notified.set()

        server.message_handler = message_handler
        original_call = server.call_tool

        async def observed_call(*call_args, **call_kwargs):
            try:
                return await original_call(*call_args, **call_kwargs)
            except Exception as error:
                report.setdefault("mcp_call_errors", []).append(f"{type(error).__name__}: {error}")
                raise

        server.call_tool = observed_call
        observed.append(server)
        return server

    MCPServerFactory._build_concrete_server = staticmethod(observe)

    async def create():
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            allowed_tools=allowed,
            data_root=base / "workspace-mcp",
            overrides=settings,
        )
        runtimes.append(runtime)
        # MCP declarations must enter the plan before any active preparation.
        with agent_session_scope(history):
            agent = await create_dev_agent(
                runtime.tools,
                name="MCP acceptance",
                sandbox=runtime,
                extra_mcp_server_configs=[config],
            )
        owners.append(agent._koder_mcp_servers)
        session = await runtime.workspace.start()
        report["containers"].append(session.state.container_id)
        return runtime, agent, session

    try:
        runtime, agent, session = await create()
        assert runtime.control.model_allowed
        assert runtime.control.plan.required_mcp == (config.name,)
        mcp_tools = [tool for tool in agent.tools if tool.name.startswith("mcp__")]
        assert len(mcp_tools) == 1, [tool.name for tool in agent.tools]
        mcp_name = mcp_tools[0].name
        stale = "*** Begin Patch\n*** Update File: mcp-shared.txt\n@@\n-from-mcp\n+stale-write\n*** End Patch\n"
        final = "*** Begin Patch\n*** Update File: mcp-shared.txt\n@@\n-from-mcp\n+after-reread\n*** End Patch\n"
        agent.model = ScriptedModel(
            [
                [function_call("read_file", {"path": "mcp-shared.txt"}, call_id="mcp-old-read")],
                [
                    function_call(
                        mcp_name, {"operation": "write", "value": "from-mcp\n"}, call_id="mcp-write"
                    )
                ],
                [function_call("apply_patch", {"patch": stale}, call_id="mcp-stale-patch")],
                [
                    function_call(
                        "read_file", {"path": "mcp-shared.txt"}, call_id="mcp-current-read"
                    )
                ],
                [function_call("apply_patch", {"patch": final}, call_id="mcp-current-patch")],
                [function_call(mcp_name, {"operation": "read"}, call_id="mcp-read")],
                [function_call(mcp_name, {"operation": "artifacts"}, call_id="mcp-artifacts")],
                [assistant_message("MCP workspace and artifact task complete")],
            ]
        )
        with agent_session_scope(history):
            result = await Runner.run(
                agent,
                "Exercise only synthetic workspace MCP files",
                run_config=await runtime.run_config(),
            )
            await runtime.capture_result(result, agent=agent)
        assert result.final_output == "MCP workspace and artifact task complete"
        outputs = {
            getattr(item.raw_item, "call_id", None): getattr(item, "output", None)
            for item in result.new_items
            if getattr(item, "type", None) == "tool_call_output_item"
        }
        if not outputs or None in outputs:
            outputs = {
                (
                    item.raw_item.get("call_id")
                    if isinstance(item.raw_item, dict)
                    else getattr(item.raw_item, "call_id", None)
                ): item.output
                for item in result.new_items
                if getattr(item, "type", None) == "tool_call_output_item"
            }
        assert "read the complete current file" in str(outputs["mcp-stale-patch"]), outputs
        assert "after-reread" in str(outputs["mcp-read"]), outputs
        assert (origin / "mcp-shared.txt").read_text() == "before\n"
        checked = await finish(runtime, await command(runtime, "cat mcp-shared.txt", timeout=10))
        assert checked["exit_code"] == 0 and checked["output"] == "after-reread\n", checked
        report["checks"].append(
            "real FunctionTool MCP and shell share workspace bytes; stale read evidence rejects edit"
        )

        records = list(runtime.files.content.artifacts)
        assert len(records) == 3, {
            "records": records,
            "artifact_output": str(outputs.get("mcp-artifacts"))[:2000],
        }
        expected = (LONG_TEXT.encode(), (origin / "sample.png").read_bytes(), BLOB)
        paths = [str(Path(session.state.manifest.root) / record["path"]) for record in records]
        code = "import hashlib,json,sys; from pathlib import Path; print(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in json.loads(sys.argv[1])}))"
        checked = await finish(
            runtime,
            await command(
                runtime,
                "python3 -c " + shlex.quote(code) + " " + shlex.quote(json.dumps(paths)),
                timeout=10,
            ),
        )
        digests = json.loads(checked["output"])
        assert digests == {
            path: hashlib.sha256(data).hexdigest() for path, data in zip(paths, expected)
        }, digests
        assert [record["sha256"] for record in records] == [
            hashlib.sha256(data).hexdigest() for data in expected
        ]
        assert "MCP content saved in workspace" in str(outputs["mcp-artifacts"])
        assert not (origin / "inputs").exists()
        trace = [
            json.loads(line)
            for line in (await runtime.files._read_bytes("repo/mcp-startups.jsonl"))
            .decode()
            .splitlines()
        ]
        assert len(trace) == 1 and trace[0]["uid"] != 0, trace
        concrete = agent._koder_mcp_servers[0]._current
        assert b"MCP_STDERR_SEPARATE" in concrete._workspace_transport.stderr
        await concrete.call_tool("operate", {"operation": "notify", "value": "owned-notification"})
        await asyncio.wait_for(concrete._protocol_notified.wait(), timeout=3)
        assert {
            "event": "notification",
            "value": "owned-notification",
        } in concrete._protocol_notifications
        report["checks"].append(
            "real server notification reaches the SDK message handler without becoming a tool response"
        )
        report["checks"].append(
            "non-root Docker stdio initialization; stderr separated; UTF8/PNG/blob artifacts match shell SHA256"
        )

        await runtime.export(["mcp-shared.txt"])
        assert (origin / "mcp-shared.txt").read_text() == "after-reread\n"
        report["checks"].append("host project changes only after authorized durable export")
        old_generation = runtime.control.identity.generation
        old_container = session.state.container_id
        old_exec = concrete._workspace_transport.process.exec_id
        sdk_close = runtime.workspace.aclose

        async def checked_close():
            assert agent._koder_mcp_servers.is_closed
            try:
                assert client.api.exec_inspect(old_exec)["Running"] is False
            except docker.errors.NotFound:
                pass
            await sdk_close()

        runtime.workspace.aclose = checked_close
        await runtime.aclose()
        report["checks"].append("registered MCP retired before normal-close SDK snapshot")
        assert not client.containers.list(all=True, filters={"id": old_container})
        # Reopening must use the frozen snapshot package, not new local bytes.
        source.write_text("raise SystemExit('unexpected host package refresh')\n")
        restored, next_agent, next_session = await create()
        assert restored.control.identity.generation != old_generation
        assert next_session.state.container_id != old_container
        next_agent.model = ScriptedModel(
            [
                [function_call(mcp_name, {"operation": "read"}, call_id="mcp-recovered-read")],
                [assistant_message("MCP recovered")],
            ]
        )
        with agent_session_scope(history):
            next_result = await Runner.run(
                next_agent, "Read the recovered workspace", run_config=await restored.run_config()
            )
            await restored.capture_result(next_result, agent=next_agent)
        assert next_result.final_output == "MCP recovered"
        assert "after-reread" in str(next_result.new_items)
        trace = [
            json.loads(line)
            for line in (await restored.files._read_bytes("repo/mcp-startups.jsonl"))
            .decode()
            .splitlines()
        ]
        assert len(trace) == 2, trace
        assert all(item["uid"] != 0 for item in trace)
        try:
            restored._mcp_artifacts.reference(records[0]["id"])
        except PermissionError:
            pass
        else:
            raise AssertionError("old generation artifact reference was accepted")
        report["checks"].append(
            "snapshot recovery starts a new MCP process/generation and keeps the frozen package version"
        )
        current = next_agent._koder_mcp_servers[0]._current
        captured = current.session
        current._protocol_notified.clear()
        pending_call = asyncio.create_task(current.call_tool("operate", {"operation": "cancel"}))
        pending_calls.append(pending_call)
        await asyncio.wait_for(current._protocol_notified.wait(), timeout=3)
        assert current._protocol_notifications[-1]["event"] == "started"
        pending_call.cancel()
        try:
            await asyncio.wait_for(pending_call, timeout=5)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("in-flight MCP call ignored cancellation")
        assert current._workspace_transport.exit_code == 0
        assert not restored.control.model_allowed
        from koder_agent.harness.sandbox.control import ControlDeniedError

        try:
            await captured.list_tools()
        except ControlDeniedError:
            pass
        else:
            raise AssertionError("cancelled MCP session handle was reactivated")
        protocol = [
            json.loads(line)
            for line in (await restored.files._read_bytes("repo/mcp-protocol.jsonl"))
            .decode()
            .splitlines()
        ]
        assert sum(item["event"] == "started" for item in protocol) == 1
        assert not any(item["event"] == "late-effect" for item in protocol)
        report["mcp_cancel_trace"] = protocol
        report["checks"].append(
            "in-flight MCP cancellation closes the owned process, locks required capability and never replays its effect"
        )
        await restored.control.begin_close()
        await close_mcp_servers(next_agent._koder_mcp_servers)
        await restored.aclose()
        final_runtime, final_agent, _ = await create()
        try:
            await captured.list_tools()
        except ControlDeniedError:
            pass
        else:
            raise AssertionError("new owner revived a captured cancelled session")
        crashed = final_agent._koder_mcp_servers[0]._current
        old_handle = crashed.session
        try:
            await asyncio.wait_for(crashed.call_tool("operate", {"operation": "eof"}), timeout=5)
        except Exception as error:
            assert getattr(error, "unsafe_to_replay", False), type(error).__name__
            report["mcp_eof_error"] = {
                "type": type(error).__name__,
                "message": str(error),
                "unsafe_to_replay": True,
            }
        else:
            raise AssertionError("unexpected EOF was reported as a successful MCP call")
        await crashed.cleanup()
        assert crashed._workspace_transport.exit_code == 23
        assert not final_runtime.control.model_allowed
        for operation in (lambda: old_handle.list_tools(), crashed.connect):
            try:
                await operation()
            except ControlDeniedError:
                pass
            else:
                raise AssertionError("EOF revived an old MCP handle or owner")
        protocol = [
            json.loads(line)
            for line in (await final_runtime.files._read_bytes("repo/mcp-protocol.jsonl"))
            .decode()
            .splitlines()
        ]
        assert sum(item["event"] == "started" for item in protocol) == 1
        assert sum(item["event"] == "eof-effect" for item in protocol) == 1
        assert not any(item["event"] == "late-effect" for item in protocol)
        report["mcp_eof_exit_code"] = crashed._workspace_transport.exit_code
        report["checks"].append(
            "unexpected EOF fails the in-flight call as unsafe to replay, preserves exit code 23 and rejects stale owner handles"
        )
        await final_runtime.aclose()

        # The command exists only on the host. A workspace launch must fail in
        # Docker, never rescue a missing guest tool by executing this host file.
        missing_command = "koder-required-missing-" + run_id
        host_bin = base / "missing-mcp-host-bin"
        host_bin.mkdir()
        host_marker = base / "missing-mcp-host-executed"
        host_executable = host_bin / missing_command
        host_executable.write_text(
            "#!/bin/sh\nprintf host-fallback > " + shlex.quote(str(host_marker)) + "\n"
        )
        host_executable.chmod(0o700)
        missing_config = config.model_copy(
            update={
                "name": "required-missing-tool",
                "execution": config.execution.model_copy(
                    update={
                        "launch": config.execution.launch.model_copy(
                            update={
                                "command": missing_command,
                                "args": [],
                            }
                        ),
                    }
                ),
            }
        )
        missing_runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            allowed_tools=allowed,
            data_root=base / "workspace-missing-mcp",
            overrides=settings,
        )
        runtimes.append(missing_runtime)
        previous_path = os.environ.get("PATH", "")
        attempted_servers = len(observed)
        os.environ["PATH"] = str(host_bin) + os.pathsep + previous_path
        try:
            try:
                with agent_session_scope(history):
                    await asyncio.wait_for(
                        create_dev_agent(
                            missing_runtime.tools,
                            name="Missing MCP acceptance",
                            sandbox=missing_runtime,
                            extra_mcp_server_configs=[missing_config],
                        ),
                        timeout=30,
                    )
            except Exception as error:
                message = str(error)
                report["mcp_missing_executable"] = {
                    "type": type(error).__name__,
                    "message": message,
                    "server": missing_config.name,
                    "command": missing_command,
                    "model_allowed": missing_runtime.control.model_allowed,
                    "host_executable_present": host_executable.is_file(),
                    "host_executed": host_marker.exists(),
                    "workspace_attempts": [
                        {
                            "exec_id": getattr(item._workspace_transport, "exec_id", None),
                            "exit_code": item._workspace_transport.exit_code,
                            "stderr": bytes(item._workspace_transport.stderr[-2048:]).decode(
                                errors="replace"
                            ),
                        }
                        for item in observed[attempted_servers:]
                        if hasattr(item, "_workspace_transport")
                    ],
                }
                assert missing_config.name in message, message
                assert missing_command in message, message
                assert any(
                    term in message.lower() for term in ("not found", "no such file", "executable")
                ), message
            else:
                raise AssertionError(
                    "required missing workspace MCP unexpectedly admitted an agent"
                )
            assert not missing_runtime.control.model_allowed
            try:
                missing_runtime.control.require_model()
            except ControlDeniedError:
                pass
            else:
                raise AssertionError("required missing MCP left model admission open")
            attempts = observed[attempted_servers:]
            assert attempts and all(hasattr(item, "_workspace_transport") for item in attempts)
            assert any(
                item._workspace_transport.process is not None
                and item._workspace_transport.process.exec_id is not None
                for item in attempts
            )
            assert not host_marker.exists()
            report["containers"].append(missing_runtime.workspace.serialize_state()["container_id"])
            report["checks"].append(
                "required workspace MCP missing executable reports the actual Docker launch error, keeps model admission closed and never executes the available host fallback"
            )
        finally:
            os.environ["PATH"] = previous_path
            await missing_runtime.aclose()
    except BaseException:
        report["mcp_diagnostics"] = [
            {
                "exit_code": item._workspace_transport.exit_code,
                "stderr": bytes(item._workspace_transport.stderr[-2048:]).decode(errors="replace"),
            }
            for item in observed
            if hasattr(item, "_workspace_transport")
        ]
        raise
    finally:
        for pending in pending_calls:
            if not pending.done():
                pending.cancel()
        await asyncio.gather(*pending_calls, return_exceptions=True)
        MCPServerFactory._build_concrete_server = staticmethod(original_factory)
        for owner in owners:
            await close_mcp_servers(owner, propagate_cancellation=False)
