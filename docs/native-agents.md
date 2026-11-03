# Configure native agent workflows

Koder agent definitions support native OpenAI SDK handoffs and `Agent.as_tool()`
calls. A handoff transfers the conversation to another agent. A tool call gives
a child its own conversation and returns its result to the caller.

## Connect a coordinator, worker and writer

Create `.koder/agents/coordinator.md`:

```yaml
---
name: coordinator
description: Coordinate a workspace task and its report
tools: [Agent]
sandbox: false
agentTools:
  ask_worker: worker
handoffs: [writer]
---
Ask the worker to inspect the project. Then hand off to the writer with the result.
```

Create `.koder/agents/worker.md`:

```yaml
---
name: worker
description: Inspect the project in an independent workspace
tools: [Read, Bash]
isolation: worktree
sandbox:
  backend: docker
  networkAccess: false
  deferredTools: [exec_command]
---
Read the project files and report your findings. Keep artifacts in the sandbox.
```

Create `.koder/agents/writer.md`:

```yaml
---
name: writer
description: Explain the worker's findings
tools: [Read]
sandbox: false
---
Write a report from the worker's result. Handle the user's follow-up questions.
```

Select a [configured backend](sandbox.md#backends) in the worker definition.
Then start the coordinator:

```bash
koder --agent coordinator --session project-review
```

The coordinator receives `ask_worker` and `transfer_to_writer` tools. The worker
has its own compute workspace. After the handoff, the writer receives the shared
conversation and handles later user turns. Resuming `project-review` restores
that active agent and the saved workspaces.

## Continue an approval and export a result

When the worker pauses for approval, use the parent conversation's commands:

```text
/sandbox approvals
/sandbox approve <approval id>
/sandbox continue
```

Use `/sandbox reject <approval id>` to reject a pending call. Saved decisions
apply to the exact invocation. Current permission denials still apply when the
call resumes. The parent checkpoint also retains nested child approvals.

List the graph's nodes, then select the workspace that owns an artifact:

```text
/sandbox nodes
/sandbox node root/coordinator/ask_worker/worker workspace
/sandbox node root/coordinator/ask_worker/worker export report.md
```

For a worker with `isolation: worktree`, export writes to that worker's worktree.
The command prints the destination. It does not copy the artifact into the
coordinator's checkout.

The same node prefix supports `snapshot`, `snapshots`, `recover [snapshot id]`,
`preview <port>`, and the [memory commands](sandbox.md#memory-in-the-workspace).
Recovering a snapshot discards pending graph approvals because file rollback can
change which tool effects exist. `/sandbox close` saves and closes all workspaces.
`/sandbox fresh` starts a new graph generation and retains the previous snapshots
and worktrees.

## Definition and recovery rules

Both Markdown frontmatter and JSON agent definitions accept `handoffs` and
`agentTools`. Targets must exist and pass the current agent deny rules. An
`Agent(name, ...)` tool allowlist also limits native targets. Plugin definitions
cannot add these delegation fields.

Named `task_delegate` requests use these workflows too. The delegated conversation
owns its graph, sandbox resources, and pending approvals. After a handoff, later
scheduler turns use the selected model's context window and response reserve.

Each node uses its own model, tools and [sandbox settings](sandbox.md#agent-specific-sandboxes).
Permission scopes retain inherited denials and plan restrictions. A native tool
branch has independent todo state and tool-search results. Handoff groups share
their conversation and plan.

Calls to the same native tool branch serialize. If one call pauses, another call
to that branch receives a busy result. Different branches can run concurrently.
Handoff cycles are allowed. Cycles that contain an `agentTools` edge are rejected.

Graph recovery checks the saved definition and configuration hashes, conversation
history, nested histories and MCP connection authority. Changed authority requires
a fresh graph. CLI-defined agents must be supplied again in a new process.

SDK compaction applies to the shared handoff history, including ordinary agents
that take over after a sandbox agent. Every model in that group must support the
Responses transport. Each private native tool conversation has its own compaction
settings. Memory records for a paused child contain that child's conversation and
the pending invocation.
