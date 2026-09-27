---
name: debug
description: Diagnose Koder itself (session, tools, config, providers, MCP servers) from real debug output. Use when Koder misbehaves, a tool call fails unexpectedly, or a provider or MCP error appears.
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

## Debug logging only covers what happens after it is enabled

Koder logs at FATAL level unless it was started with `koder --debug`, and nothing from before
that point is recoverable. So:

- Session not started with `--debug`: there is no trace of the failure. Tell the user, ask them
  to restart with `koder --debug` (plus `--resume` to keep this session's history), reproduce
  the issue, and come back. Don't reconstruct a trace from memory.
- Session started with `--debug`: diagnostics stream to the terminal. Ask the user to reproduce
  now and read the fresh output rather than whatever was on screen before.

Evidence from a real reproduction comes before any proposed fix. Guessing from "what usually
breaks" tends to send the user down the wrong path.

## Where to look

| What | Where |
|---|---|
| Conversation history, session metadata, MCP server configs | SQLite DB `~/.koder/koder.db` |
| Settings | `~/.koder/config.yaml`, `~/.koder/settings.json`, project `.koder/settings.json` and `.koder/settings.local.json` |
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
