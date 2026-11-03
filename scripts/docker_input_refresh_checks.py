"""Real workspace refresh also restarts a file-indexing MCP consumer."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path

PEER = r"""
import json,sys
from pathlib import Path
cached=Path(sys.argv[1]).read_text()
for line in sys.stdin:
    request=json.loads(line)
    method=request.get("method")
    if method=="initialize":
        result={"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"refresh-index","version":"1"}}
    elif method=="tools/list":
        result={"tools":[{"name":"peek","description":"Return the startup file index","inputSchema":{"type":"object","properties":{}}}]}
    elif method=="tools/call":
        result={"content":[{"type":"text","text":cached}]}
    elif "id" not in request:
        continue
    else:
        result={}
    print(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result}),flush=True)
"""


async def verify_refresh(
    *, base, origin, history, allowed, runtimes, image, label, run_id, report, command, run_as=None
):
    from koder_agent.agentic.agent import create_dev_agent
    from koder_agent.harness.agents.runtime_context import agent_session_scope
    from koder_agent.harness.commands.sandbox_control import input_refresh_command
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType

    package = base / "refresh-server"
    package.mkdir()
    (package / "index.py").write_text(PEER)
    tree = origin / "refresh-tree"
    (tree / "empty").mkdir(parents=True)
    (tree / "host.txt").write_bytes(b"before host")
    (tree / "work.txt").write_bytes(b"before workspace")
    removed = origin / "remove-tree"
    (removed / "empty").mkdir(parents=True)
    (removed / "value").write_bytes(b"unchanged value")
    deleted_by_workspace = origin / "workspace-deleted"
    deleted_by_workspace.mkdir()
    (deleted_by_workspace / "value").write_bytes(b"original")
    config = MCPServerConfig(
        name="refresh-index",
        transport_type=MCPServerType.STDIO,
        execution={
            "location": "workspace",
            "package": "index",
            "required": True,
            "launch": {
                "command": "python3",
                "args": ["${PACKAGE}/index.py", "${WORKSPACE}/repo/sample.txt"],
            },
        },
    )
    runtime = await ManagedSandbox.from_settings(
        origin=origin,
        history=history,
        allowed_tools=allowed,
        data_root=base / "input-refresh",
        overrides={
            "enabled": True,
            "version": 1,
            "backend": "docker",
            **({"runAs": run_as} if run_as else {}),
            "network": {"mode": "disabled", "transport": "host_tools"},
            "clientOptions": {"image": image, "labels": {label: run_id}},
            "capabilities": {"index": {"manifestTarget": "index-source"}},
            "manifest": {"entries": {"index-source": {"type": "local_dir", "src": str(package)}}},
        },
    )
    runtimes.append(runtime)
    with agent_session_scope(history):
        agent = await create_dev_agent(
            runtime.tools, sandbox=runtime, extra_mcp_server_configs=[config]
        )
    owner = agent._koder_mcp_servers
    server = owner[0]
    session = await runtime.workspace.start()
    report["containers"].append(session.state.container_id)
    initial = (await server.call_tool("peek", {})).content[0].text
    assert initial == "before\n", f"initial index: {initial!r}"
    epoch = runtime.control.epoch
    expiry = runtime.control.absolute_expires_at
    (origin / "sample.txt").write_text("fresh host\n")
    result = await input_refresh_command(runtime, ["sample.txt"])
    report["first_refresh"] = result
    assert "applied: repo/sample.txt" in result, result
    assert runtime.control.model_allowed, (
        f"admission: {runtime.control.phase} {runtime.control.lock_reasons}"
    )
    assert runtime.control.epoch == epoch + 1, f"epoch: {epoch} -> {runtime.control.epoch}"
    assert runtime.control.absolute_expires_at == expiry
    refreshed = (await server.call_tool("peek", {})).content[0].text
    assert refreshed == "fresh host\n", f"refreshed index: {refreshed!r}"
    assert await session.read_bounded(Path("repo/sample.txt"), max_bytes=30) == b"fresh host\n"
    report["checks"].append(
        "real Docker refresh changes only authorized bytes and replaces the live MCP startup index under a new epoch"
    )

    await command(runtime, "printf workspace-edit > sample.txt")
    (origin / "sample.txt").write_text("different host")
    result = await input_refresh_command(runtime, ["sample.txt"])
    assert "conflict: repo/sample.txt" in result, result
    assert await session.read_bounded(Path("repo/sample.txt"), max_bytes=30) == b"workspace-edit"
    assert (origin / "sample.txt").read_text() == "different host"
    assert (await server.call_tool("peek", {})).content[0].text == "workspace-edit"
    report["checks"].append(
        "conflict preserves both host and workspace versions while the restarted index sees the retained workspace bytes"
    )

    original_exec = session.exec
    helper_calls = []

    async def record_helper(*args, **kwargs):
        if len(args) > 5 and args[3] == "koder-directory-refresh":
            helper_calls.append(
                {
                    "path": str(args[5]),
                    "user": getattr(kwargs.get("user"), "name", kwargs.get("user")),
                    "limit": int(args[6]),
                }
            )
        return await original_exec(*args, **kwargs)

    session.exec = record_helper

    async def read(path):
        return await runtime.backend_control.read_bounded(
            runtime.workspace, Path(path), user=runtime.run_as, max_bytes=4096, timeout=10
        )

    async def exists(path, flag="-e"):
        result = await session.exec("test", flag, Path(path), shell=False, user=runtime.run_as)
        assert result.exit_code in (0, 1), f"test {flag} failed for {path}"
        return result.exit_code == 0

    uid = await session.exec("id", "-u", shell=False, user=runtime.run_as)
    assert uid.ok(), "workload identity probe failed"
    observed_uid = int(uid.stdout)
    if run_as is not None:
        assert observed_uid != 0, "non-root refresh ran as root"
    report["directory_identity"] = {
        "configured_user": run_as,
        "observed_uid": observed_uid,
        "workspace_root": str(session.state.manifest.root),
    }

    new_tree = origin / "new-tree"
    (new_tree / "empty").mkdir(parents=True)
    (new_tree / "nested").mkdir()
    payload = b"directory data\x00\xff"
    (new_tree / "nested/value.bin").write_bytes(payload)
    before = runtime.prepared.input_budget.summary()
    result = await input_refresh_command(runtime, ["new-tree"])
    assert "applied: repo/new-tree/empty" in result, result
    assert await exists("repo/new-tree/empty", "-d")
    assert await read("repo/new-tree/nested/value.bin") == payload
    assert runtime.prepared.input_budget.entries == before["entries"] + 4
    assert runtime.prepared.input_budget.bytes == before["bytes"] + len(payload)
    report["checks"].append(
        "directory refresh creates an actual empty directory and nested binary file with exact shared input accounting"
    )

    (tree / "host.txt").write_bytes(b"host changed")
    await command(runtime, "printf workspace-changed > refresh-tree/work.txt")
    await command(runtime, "printf workspace-added > refresh-tree/added.txt")
    result = await input_refresh_command(runtime, ["refresh-tree"])
    assert "applied: repo/refresh-tree/host.txt" in result, result
    assert "kept: repo/refresh-tree/work.txt" in result, result
    assert await read("repo/refresh-tree/host.txt") == b"host changed"
    assert await read("repo/refresh-tree/work.txt") == b"workspace-changed"
    assert await read("repo/refresh-tree/added.txt") == b"workspace-added"
    assert (tree / "work.txt").read_bytes() == b"before workspace"
    report["checks"].append(
        "a bounded real Docker directory listing merges host-only file updates while retaining workspace edits and additions"
    )

    shutil.rmtree(tree)
    result = await input_refresh_command(runtime, ["refresh-tree"])
    assert "conflict: repo/refresh-tree" in result, result
    assert not await exists("repo/refresh-tree/host.txt")
    assert not await exists("repo/refresh-tree/empty")
    assert await read("repo/refresh-tree/work.txt") == b"workspace-changed"
    assert await read("repo/refresh-tree/added.txt") == b"workspace-added"
    shutil.rmtree(removed)
    result = await input_refresh_command(runtime, ["remove-tree"])
    assert "applied: repo/remove-tree" in result, result
    assert not await exists("repo/remove-tree")
    report["checks"].append(
        "directory deletion removes only unchanged files and empty directories; actual workspace additions and edits survive"
    )

    await command(runtime, "rm -r -- workspace-deleted")
    (deleted_by_workspace / "new.txt").write_bytes(b"new host content")
    result = await input_refresh_command(runtime, ["workspace-deleted"])
    assert "conflict: repo/workspace-deleted" in result, result
    assert not await exists("repo/workspace-deleted")
    assert (await server.call_tool("peek", {})).content[0].text == "workspace-edit"
    assert runtime.control.model_allowed
    assert runtime.control.absolute_expires_at == expiry
    expected_user = getattr(runtime.run_as, "name", runtime.run_as)
    assert helper_calls and all(call["user"] == expected_user for call in helper_calls)
    assert any(
        call["path"] == str(Path(session.state.manifest.root) / "repo/refresh-tree")
        for call in helper_calls
    )
    report["directory_helper_calls"] = helper_calls
    report["checks"].append(
        "the fixed Python directory helper uses the configured SDK identity and namespace; a workspace-deleted tree is not resurrected and MCP remains usable"
    )
    report["refreshes"] = runtime.files.content.refreshes
    report["directory_versions"] = {
        name: importlib.metadata.version(name) for name in ("openai-agents", "mcp", "docker")
    }
    source_root = Path(__file__).resolve().parents[1]
    report["directory_source_sha256"] = {
        name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
        for name in (
            "scripts/docker_input_refresh_checks.py",
            "koder_agent/harness/sandbox/input_refresh.py",
            "koder_agent/harness/sandbox/directory_refresh.py",
        )
    }
    volumes = tuple(runtime.backend_control.volume_mounts)
    report["refresh_owned_volumes"] = volumes
    await runtime.aclose()
    saved = json.loads((runtime.data_root / "state.json").read_text())
    assert saved["content"]["refreshes"] == report["refreshes"]
    assert owner.is_closed
    import docker

    client = docker.from_env()
    try:
        for resource in (session.state.container_id, *volumes):
            try:
                if resource == session.state.container_id:
                    client.containers.get(resource)
                else:
                    client.volumes.get(resource)
            except docker.errors.NotFound:
                continue
            raise AssertionError(f"owned refresh resource survived close: {resource}")
        report["refresh_cleanup_confirmed"] = True
    finally:
        client.close()
