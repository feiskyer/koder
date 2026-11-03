"""Interactive operations on a parent-owned native agent graph."""

from __future__ import annotations

import uuid

from koder_agent.core.usage_collector import MEMORY_EXTRACTION, scheduler_usage_scope
from koder_agent.utils.async_tasks import run_sync_owned

from .profile import forget_workspace, native_graph_directory, write_json
from .run_state import CONTINUE_SANDBOX_RUN

COMMANDS = frozenset(
    {
        "nodes",
        "node",
        "workspace",
        "export",
        "close",
        "preview",
        "snapshot",
        "snapshots",
        "recover",
        "approvals",
        "approve",
        "reject",
        "continue",
        "discard-run",
        "fresh",
        "memory",
    }
)


async def fresh_native_graph(scheduler):
    """Replace the owned reference without having to restore an obsolete graph."""
    graph = getattr(scheduler, "composition", None)
    sandboxes = (
        [node.sandbox for node in graph.nodes.values() if node.sandbox is not None] if graph else []
    )
    await scheduler.close_sandbox()
    for sandbox in sandboxes:
        if getattr(getattr(sandbox, "policy", None), "enhancement", None) is not None:
            await sandbox.request_saved_allocation_cleanup(supersede=True)
    if not sandboxes:
        from .recovery import request_allocation_cleanup

        scope = {
            "settings_origin": scheduler.settings_origin or scheduler.project_root,
            "root_session_id": scheduler.session.session_id,
        }
        records = await run_sync_owned(request_allocation_cleanup, supersede=True, **scope)
        if records:
            scheduler.get_agent_service().sandbox_runtime.watch_allocations(scope)
    await scheduler.reset_agent()
    origin = scheduler.project_root
    session_id = scheduler.session.session_id
    source_path = native_graph_directory(origin, session_id) / "source.json"
    await run_sync_owned(
        write_json,
        source_path,
        {
            "version": 1,
            "session_id": session_id,
            "origin": str(origin),
            "settings_origin": str(scheduler.settings_origin or origin),
            "graph_id": uuid.uuid4().hex,
        },
    )
    await run_sync_owned(forget_workspace, origin, session_id)
    scheduler._last_turn_paused = False
    scheduler._last_sandbox_approvals = []
    return "The next native run will use fresh workspaces. Previous snapshots and worktrees are retained."


async def execute_native_command(scheduler, dispatcher, args, *, render_output):
    graph = scheduler.composition
    command = args[0]
    if command == "nodes":
        return "Native agent workspaces:\n" + "\n".join(
            f"{key}: {node.sandbox.state.backend if node.sandbox else 'host'}"
            + (" (active)" if node is graph.active_node else "")
            for key, node in graph.nodes.items()
        )
    if command in {"approvals", "approve", "reject", "continue", "discard-run"}:
        if command == "approvals":
            return graph.pending_run.summary() if graph.pending_run else "No paused native run."
        if command in {"approve", "reject"}:
            if len(args) != 2:
                return f"Usage: /sandbox {command} <approval id>"
            await graph.save_run_decision(args[1], command == "approve")
            return f"Decision saved for {args[1]}. Use /sandbox continue after deciding every pending call."
        if command == "discard-run":
            await graph.discard_run()
            scheduler._last_turn_paused = False
            scheduler._last_sandbox_approvals = []
            return "Pending native workflow discarded. Existing tool effects are retained."
        if not graph.pending_run:
            return "No paused native run."
        if not graph.pending_run.ready:
            scheduler._last_turn_paused = graph.pending_run.resumable
            scheduler._last_turn_errored = not graph.pending_run.resumable
            scheduler._last_sandbox_approvals = graph.pending_run.data["approvals"]
            return graph.pending_run.summary()
        return await dispatcher.handle(CONTINUE_SANDBOX_RUN, render_output=render_output)
    if command in {"close", "fresh"}:
        if len(args) != 1:
            return f"Usage: /sandbox {command}"
        if command == "fresh":
            return await fresh_native_graph(scheduler)
        state_path = graph.data_root / "state.json"
        sandboxes = {
            key: node.sandbox for key, node in graph.nodes.items() if node.sandbox is not None
        }
        await scheduler.close_sandbox()
        await scheduler.reset_agent()
        from koder_agent.harness.commands.sandbox_control import preservation_summary

        lines = [f"Native workspaces closed; recovery state: {state_path}"]
        for key, sandbox in sandboxes.items():
            lines.extend((f"node: {key}", await preservation_summary(sandbox)))
        return "\n".join(lines)

    node = graph.active_node
    node_key = next(key for key, value in graph.nodes.items() if value is node)
    if command == "node":
        if len(args) < 3 or args[1] not in graph.nodes:
            return "Usage: /sandbox node <node from /sandbox nodes> <workspace|export|snapshot|snapshots|recover|preview|memory>"
        node_key, command, args = args[1], args[2], args[2:]
        node = graph.nodes[node_key]
    sandbox = node.sandbox
    if sandbox is None:
        return "This node uses the host. Use /sandbox nodes to select a sandbox workspace."
    if command == "workspace":
        from koder_agent.harness.commands.sandbox_control import workspace_summary

        return await workspace_summary(sandbox, node=node_key)
    if command == "snapshots":
        return "Saved snapshots:\n" + ("\n".join(sandbox.snapshots) or "none")
    if command == "recover":
        if len(args) > 2:
            return "Usage: /sandbox node <node> recover [snapshot id]"
        snapshot = args[1] if len(args) == 2 else None
        if snapshot is not None and snapshot not in sandbox.snapshots:
            return "Unknown snapshot id; inspect this node's snapshots."
        await graph.discard_run()
        await scheduler.reset_agent()
        await scheduler._ensure_agent_initialized()
        node = scheduler.composition.nodes[node_key]
        with node.scope():
            await node.sandbox.recover(snapshot)
        scheduler._last_turn_paused = False
        scheduler._last_sandbox_approvals = []
        return "Node workspace recovered; host files are unchanged."
    with node.scope():
        if command == "export" and len(args) > 1:
            paths = await sandbox.export(args[1:])
            return "Exported: " + ", ".join(str(path) for path in paths)
        if command == "snapshot" and len(args) == 1:
            snapshot = await sandbox.snapshot()
            return f"Snapshot saved: {snapshot['id']}"
        if command == "preview" and len(args) == 2 and args[1].isdecimal():
            return await sandbox.preview(int(args[1]))
        if command == "memory":
            action = args[1] if len(args) > 1 else "status"
            await sandbox.check_policy()
            memory = sandbox.inspect_memory()
            if action == "approvals":
                return memory.approvals()
            if action in {"approve", "reject"} and len(args) == 3:
                await memory.decide(args[2], action == "approve")
                return f"Memory decision saved for {args[2]}."
            if action == "discard-run":
                await memory.discard_run()
                return "Memory phase discarded; completed work retained."
            if action in {"generate", "continue"}:
                await sandbox.prepare()
                try:
                    with scheduler_usage_scope(scheduler, MEMORY_EXTRACTION):
                        memory.bind_run_context()
                        await memory.generate(
                            retry=action == "generate", resume=action == "continue"
                        )
                finally:
                    await sandbox.snapshot()
            elif action != "status":
                return "Usage: /sandbox node <node> memory [status|generate|approvals|approve <id>|reject <id>|continue|discard-run]"
            return memory.summary()
    return "Usage: /sandbox node <node> <workspace|export <paths>|snapshot|snapshots|recover [id]|preview <port>|memory>"
