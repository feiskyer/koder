# Koder Command Reference

Updated: `2026-09-27`

Use `/help <command>` for help. The slash menu lists canonical commands and
user-invocable skills; compatibility spellings resolve to the same handlers
without adding duplicate menu rows. Some diagnostic commands are hidden from
the menu but remain callable.

Runtime slash commands: `58`. CLI subcommands are separate entrypoints.

## Runtime Commands

| Command | Example | Purpose |
|---|---|---|
| `/add-dir` | `/add-dir` | Add a workspace directory to the active session |
| `/advisor` | `/advisor` | Run an advisor review over session and git context |
| `/agents` | `/agents show Explore` | List, inspect, create, and manage local agents |
| `/backfill-sessions` | `/backfill-sessions` | Backfill legacy session metadata |
| `/branch` | `/branch` | Inspect or create working branches |
| `/brief` | `/brief` | Toggle brief-only assistant responses |
| `/btw` | `/btw` | Ask a quick side question using session context |
| `/channels` | `/channels` | Inspect configured MCP/plugin channels |
| `/clear` | `/clear` | Clear current workflow state |
| `/color` | `/color` | Set the current session color |
| `/compact` | `/compact` | Compact the active conversation state |
| `/config` | `/config` | Inspect and update runtime configuration |
| `/context` | `/context details` | Inspect injected context; details includes the recent transcript |
| `/debug-tool-call` | `/debug-tool-call` | Inspect recorded tool-call context |
| `/diff` | `/diff` | Show pending diffs |
| `/doctor` | `/doctor` | Run environment diagnostics |
| `/effort` | `/effort` | Show or change reasoning effort |
| `/env` | `/env` | Inspect selected environment state |
| `/exit` | `/exit` | Exit the active workflow |
| `/export` | `/export` | Export session artifacts |
| `/feedback` | `/feedback` | Capture feedback with repository context |
| `/files` | `/files` | Inspect workspace files |
| `/fork` | `/fork` | Launch or resume a background subagent |
| `/goal` | `/goal` | Set or view the goal for a long-running task |
| `/help` | `/help` | Show help for commands |
| `/hooks` | `/hooks` | List configured runtime hooks |
| `/init` | `/init` | Create or update AGENTS.md from verified repository instructions |
| `/keybindings` | `/keybindings` | Inspect and update interactive keybindings |
| `/loop` | `/loop 5m check the build` | Create, list, and delete scheduled loop jobs |
| `/magic-docs` | `/magic-docs` | Inspect or refresh tracked Magic Docs |
| `/mcp` | `/mcp` | Inspect MCP integration settings |
| `/memory` | `/memory` | Inspect memories and review AutoDream candidates |
| `/model` | `/model` | Show or change the active model |
| `/onboarding` | `/onboarding` | Show local setup checklist status |
| `/output-style` | `/output-style` | Inspect and update terminal output styling |
| `/peers` | `/peers` | Create and manage local agent teams |
| `/permissions` | `/permissions` | Inspect permissions · session: list session approvals · revoke <n> |
| `/plan` | `/plan` | Enter read-only plan mode |
| `/plugin` | `/plugin` | Inspect and manage installed plugins |
| `/pr-comments` | `/pr-comments` | Render GitHub PR comments for the current branch |
| `/reasoning` | `/reasoning` | Show or change reasoning display |
| `/release-notes` | `/release-notes` | Show recent Koder release notes or commits |
| `/reload-plugins` | `/reload-plugins` | Reload installed plugins |
| `/rename` | `/rename` | Rename the active session |
| `/resume` | `/resume` | Resume a previous session |
| `/review` | `/review --mode security` | Review a diff with a read-only agent; modes: code, security, spec |
| `/rewind` | `/rewind` | Rewind recent workflow state |
| `/sandbox` | `/sandbox` | Inspect and configure sandbox settings |
| `/session` | `/session history 5` | Inspect the current session; summary, history, or transcript shows details |
| `/skills` | `/skills` | Inspect available skills |
| `/status` | `/status` | Show runtime status |
| `/statusline` | `/statusline` | Configure or clear the terminal status line |
| `/tasks` | `/tasks` | Inspect active runtime tasks |
| `/theme` | `/theme` | Change terminal theme settings |
| `/usage` | `/usage details` | Show token and cost totals; details includes tool and per-model activity |
| `/version` | `/version` | Show detailed runtime version info |
| `/vim` | `/vim` | Toggle vim input mode |
| `/voice` | `/voice` | Configure or toggle provider-backed voice mode |

## Usage And Cost

`/usage` (alias `/cost`) reports one record per model request. Besides token
totals it shows `input_uncached_tokens`, `cache_read_tokens` and
`cache_write_tokens` (with TTL buckets when known), and
`cache_hit_rate`: the share of input read from cache, with its coverage, for
example `41% (cache details known for 2 of 3 requests)`. Requests without cache
details never count as misses, and input with no reported split shows as
unclassified.

`cost_completeness` is `complete`, `partial` or `unknown`, with the reason
(no price for a model, requests that reported no or incomplete usage, cache
writes with an unknown TTL). A partial cost is shown as a known subtotal, never
as the full bill; an unknown cost is `unavailable`, never `$0`. Subscription and
OAuth usage is not priced. Per-model and per-operation rows (main, subagent,
compaction, memory extraction, and so on) follow. The exit summary shows the same
cache share as `N% cached` and marks a partial cost with `+`.

## Compatibility Aliases

Arguments follow the mapped prefix. For example, `/thinkback 3` is
`/session history 3`, and `/security-review --base main` is
`/review --mode security --base main`.

| Alias | Canonical command |
|---|---|
| `/assistant` | `/agents` |
| `/new` | `/clear` |
| `/reset` | `/clear` |
| `/settings` | `/config` |
| `/ctx_viz` | `/context details` |
| `/quit` | `/exit` |
| `/bug` | `/feedback` |
| `/?` | `/help` |
| `/init-explore` | `/init` |
| `/schedule` | `/loop list` |
| `/magic_docs` | `/magic-docs` |
| `/allowed-tools` | `/permissions` |
| `/pr_comments` | `/pr-comments` |
| `/continue` | `/resume` |
| `/code-review` | `/review` |
| `/security-review` | `/review --mode security` |
| `/review-spec` | `/review --mode spec` |
| `/checkpoint` | `/rewind` |
| `/summary` | `/session summary` |
| `/thinkback` | `/session history` |
| `/thinkback-play` | `/session transcript` |
| `/cost` | `/usage` |
| `/insights` | `/usage details` |

The former `commit`, `commit-push-pr`, `autofix-pr`, `subscribe-pr`,
`issue`, `oauth-refresh`, `bughunter`, `torch`, and `ultraplan` native
commands have been removed. Use a normal request with Git/`gh`,
`koder auth status/login`, or `/plan` as appropriate. Projects may define
their own skills with these names.

## Bundled Skills

Skill bodies are loaded on demand. Manual-only skills run when explicitly
invoked; they are not offered for automatic model selection.

| Skill | Invocation | Purpose |
|---|---|---|
| `batch` | Manual only | Coordinate a large code change across independent workers, then integrate and verify their results. |
| `code-review` | Manual or model | Review a diff, branch, PR, or working tree for correctness bugs. Use for bug review, not style cleanup. |
| `debug` | Manual only | Diagnose failures in Koder's sessions, tools, configuration, providers, or MCP connections. |
| `init` | Manual only | Create or refresh AGENTS.md from verified repository commands, architecture, and constraints. |
| `remember` | Manual or model | Save durable facts, preferences, or corrections to Koder memory when the user asks to remember or establishes lasting guidance. |
| `review-spec` | Manual or model | Review a diff against its originating requirements and the repository's documented conventions. |
| `run` | Manual or model | Launch and exercise the project's app when asked to run, demo, or check its runtime behavior. |
| `security-review` | Manual or model | Review changed code for newly introduced, high-confidence exploitable vulnerabilities. |
| `simplify` | Manual or model | Simplify changed code without changing behavior. Use for requested cleanup, not bug review. |
| `update-config` | Manual or model | Change or diagnose settings, status line, permissions, or event hooks. |
| `verify` | Manual or model | Verify a change through the running app when runtime or manual acceptance is requested. |

`init` runs through `/init`; `init-explore` remains an alias. The review
skills supply the instructions for `/review` modes. `/loop` is a runtime
command only. Verifier scaffolding is available as an
[optional project skill](../examples/skills/init-verifiers/SKILL.md), not
as an automatically installed native command.

The [optional stuck skill](../examples/skills/stuck/SKILL.md) can be installed
by copying its entire folder to `.koder/skills/stuck/`. Permission-prompt
reduction is part of `update-config`, which proposes narrow rules and requires
confirmation before editing permissions. `/statusline <description>` also uses
`update-config`; no-argument shell-prompt import and `clear` remain local operations.

Legacy `.koder/commands/*.md` files are loaded as explicit-only skills.
Primary skills win on name collisions; shared `.agents/skills` remain fallback-only.
No user files are migrated or deleted.

## Built-in agents

The default profiles are `general-purpose`, `Explore`, and `verification`.
`Explore` handles both code exploration and implementation planning using
read/search tools only, without shell execution, writes, delegation, or mode
switches. `verification` keeps shell access for authorized tests but excludes
Koder's native file-editing tools.

The old `Plan` name resolves to built-in `Explore` without appearing as a
separate profile. Exact custom definitions take precedence. A denied `Plan`
name stays denied, and the alias cannot bypass a denied or overridden `Explore`.
Known old built-in Plan/Explore records can resume with the tighter definition;
custom or unrecognized provenance changes still fail closed. `/plan` remains
the interactive permission mode.

The built-in `statusline-setup` agent and `/buddy` feature have been removed.
User-defined agents/skills are unchanged. Existing companion config fields are
ignored at runtime and preserved during unrelated runtime-config updates.

## CLI Subcommands

`auth`, `mcp`, `config`, `agents`, `plugin` (alias `plugins`), `doctor`,
`review`, `completion`, `upgrade`, and `web` remain available outside the TUI.

`koder review` accepts `--base`, `--uncommitted`, `--mode code|security|spec`,
`--effort`, `--focus`, and a PR reference. It exits with `0` for a complete
clean review or no changes, `1` for findings, and `2` for an incomplete or
failed review.

For task-oriented guidance, see [Workflows](workflows.md),
[Sessions and Memory](sessions-and-memory.md), and
[Skills, Plugins, and MCP](extensions.md).
