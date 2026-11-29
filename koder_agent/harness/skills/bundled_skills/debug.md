---
name: debug
description: Diagnose failures in Koder's sessions, tools, configuration, providers, or MCP connections.
argument_hint: "[issue description]"
disable_model_invocation: true
---

Debug the current Koder session. The user describes the issue as: $ARGUMENTS
If that is empty, ask what went wrong before investigating.

The goal is a root cause backed by output you actually observed, and a concrete next step.
The report opens with the root cause (or the single most likely cause), then the evidence
(exact error lines, stack traces, config values), then the fix or the minimal reproduction to
file at https://github.com/feiskyer/koder.

## Scope

This skill covers Koder: its session, tools, configuration, providers, and MCP servers. If the
problem turns out to be in the user's own application, say so and debug it the normal way,
from that app's logs and tests.

## Gather available evidence before requesting a restart

Start with the reported error, recent `/debug-tool-call` records, and relevant
read-only diagnostics below. These may establish the cause without a restart.

Verbose logs cover only events after `koder --debug` is enabled. If those logs
are needed, ask the user to restart with `koder --debug --resume` and reproduce;
if debug is already enabled, inspect fresh output. Do not invent a missing trace.
Keep hypotheses distinct from confirmed causes. Redact secrets; for API keys,
inspect presence and configuration source, not the value.

## Where to look

| What | Where |
|---|---|
| Conversation history & session metadata | SQLite DB `~/.koder/koder.db` |
| Config & MCP servers | `~/.koder/config.yaml` (`mcp_servers`, `mcp_local_projects`), project `.mcp.json` |
| Settings, hooks, permissions & policy | `~/.koder/settings.json`, `~/.koder/permissions.json`, `~/.koder/hook-project-approvals.json`, `~/.koder/managed-settings.json`, project `.koder/settings.json` and `.koder/settings.local.json` |
| Memory files | `.koder/memory/` (project), `~/.koder/memory/` (user) |
| Skills | `.koder/skills/` (project), `~/.koder/skills/` (user) |
| Project context | `AGENTS.md` in the working directory |

Useful probes:

- `koder doctor` (or `koder doctor --json`) for environment diagnostics.
- `koder mcp list` / `koder mcp get <name>` when MCP servers are involved.
- `/debug-tool-call list` and `/debug-tool-call show <n>` (user-typed) to inspect recent tool
  calls recorded in this session.
- Environment variables: `KODER_MODEL`, `KODER_API_KEY`, `KODER_BASE_URL`, and provider keys.
  Precedence is CLI args > environment variables > `~/.koder/config.yaml` > defaults, so a
  stray env var often explains a setting that "won't take effect".
- The session DB, read-only: `sqlite3 ~/.koder/koder.db ".tables"`, then targeted `SELECT`
  queries.

## Judgment calls

- Separate Koder failures (tool errors, provider/API errors, MCP connection errors) from
  application errors that merely surfaced through a Koder tool.
- Don't write to `~/.koder/koder.db` or delete session data as a fix; that destroys the user's
  history and rarely addresses the cause.
- The issue is resolved only once the user has re-run the original failing path and it works.
