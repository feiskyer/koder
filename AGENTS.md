# AGENTS.md

This file provides guidance to Koder and other AI agents when working with code in this repository.

## Commands

### Development Setup

```bash
uv sync                                    # Install dependencies
uv run koder                               # Run in interactive mode
uv run koder "Your prompt"                 # Single prompt
uv run koder -s my-session "Your prompt"   # Named session
uv run koder --resume                      # Resume previous session
uv run koder -c                            # Continue most recent session in cwd
uv run koder -p "Your prompt"              # Print mode (respond and exit)
```

### Code Quality

```bash
uv run ruff format                                      # Format code
uv run ruff check --fix                                 # Lint with auto-fix
uv run pylint koder_agent/ --disable=C,R,W --errors-only # Error-only check
```

### Testing

Use the installed-runtime entrypoint for primary unit/non-E2E integration
validation. It discovers the Python behind `koder` on PATH and reads its current
dependencies on every invocation, adds test tools without changing that install,
and rejects dependency mismatches before collection. Do not substitute an old
`uv.lock` environment for the user's actual runtime. An alternate install can be
selected with `--runtime-python /path/to/bin/python`.

The underlying isolated runner (`scripts/run_isolated_tests.py`) gives pytest a
temporary HOME/XDG state and blocks accidental Python access to real profiles and
remote services. It is not an OS sandbox. Dependency alignment does not mean using
the user's real configuration.

```bash
bash scripts/test.sh -q
bash scripts/test.sh --test tests/core -q
bash scripts/test.sh --runtime-report /tmp/koder-runtime.json --junitxml /tmp/koder-tests.xml -q
```

Direct pytest commands do not provide those collection-time isolation guards:

```bash
uv run pytest tests/test_file_tools.py          # Single file
uv run pytest -v -k "test_name"                 # Single test by name
uv run pytest tests/integration/                # Integration tests
uv run pytest tests/e2e/                        # E2E tmux tests (requires tmux)
```

TUI scenarios (see Requirements for when they are needed):

```bash
uv run scripts/tmux_feature_scenarios.py --check        # Validate scenario definitions
uv run scripts/tmux_feature_scenarios.py --run <name>   # Run one scenario
uv run scripts/tmux_feature_scenarios.py --run-all      # Full suite
```

Validate a built wheel without importing the application:

```bash
uv run --no-project --no-env-file python scripts/verify_wheel.py dist/koder-<version>-py3-none-any.whl --source . --json
```

### Pre-authorized Workflows

Local tests use temporary state and do not need production access:
`scripts/test.sh` runs pytest under a temporary HOME/XDG state with accidental
remote connections blocked, and the tmux scenario runner launches each scenario
in a temporary workspace with its own HOME, pointing model calls at a local fake
provider when the scenario defines one. Run them, the pytest commands above, and
ruff, fix failures caused by your change, and rerun the affected tests without
asking for approval at each step. Direct `uv run pytest` lacks the runner-level
guards, so prefer `scripts/test.sh` for broad runs.

### CLI Subcommands

Top-level subcommands: `mcp`, `config`, `auth`, `plugin` (alias `plugins`),
`agents`, `doctor`, `review`, `completion`, `upgrade`. Run
`uv run koder <subcommand> --help` for its actions. Nested `--help` (for example
`koder auth login --help`) falls through to the main parser, so read
`koder_agent/cli.py` for nested flags. Frequently used forms:

```bash
uv run koder mcp add myserver "python -m server"   # also: add-json, list, get, remove, approve, serve, reset-project-choices
uv run koder config show --effective               # also: list, path, set, edit, init, validate, export, import
uv run koder auth login google                     # providers: google, claude, chatgpt, antigravity, copilot
uv run koder auth login --token - claude           # token ingest without a browser (stdin or KODER_AUTH_TOKEN)
uv run koder auth status --json                    # also: list, revoke
uv run koder plugin marketplace add <url>          # also: list, install, uninstall, enable, disable, validate
uv run koder doctor --json                         # Environment diagnostics
uv run koder review --uncommitted                  # Headless review; or --base main, or a PR ref like #123
uv run koder upgrade --dry-run                     # Show upgrade command without running it
uv run koder completion zsh                        # bash, zsh, or fish
```

## Architecture

Koder is a terminal-based AI coding assistant built on the `openai-agents` library with multi-provider support via LiteLLM.

### Package Structure

```
koder_agent/
├── agentic/           # Agent creation, retry model, OAuth model, guardrails (plan, skill, hook), approval hooks
├── auth/              # OAuth routing, Copilot device login, keychain/token storage, callback server,
│   └── providers/     #   LiteLLM OAuth integration; providers/ holds Google, Claude, ChatGPT, Antigravity
├── cli.py             # Main CLI entry point, argument parsing, subcommand wiring
├── config/            # Configuration management (YAML schema, Pydantic models, manager)
├── core/              # Scheduler, session storage, streaming display, security, interactive mode,
│                      #   goals, queued input, status line, usage tracking, @ autocomplete,
│                      #   keyboard listener, vim mode, notifications, file index
├── data/              # Vendored LiteLLM model cost map (model_prices_and_context_window.json)
├── harness/           # Runtime orchestration layer:
│   ├── agents/        #   Agent definitions, team service, teammate execution (in-process & tmux)
│   ├── auth/          #   CLI auth command handlers
│   ├── channels/      #   Push events from MCP servers into running sessions
│   ├── cli/           #   Entrypoint routing, headless mode, shell completion
│   ├── commands/      #   Interactive slash commands, builtins, prompt commands; internal/ debug + diagnostics
│   ├── config/        #   Runtime config service, settings bundle import/export, schema, backup, migration
│   ├── cron/          #   Scheduled task execution (cron expressions, loop, storage)
│   ├── hooks/         #   Command hooks runtime (HOOK_EVENTS), hook processes, project approval
│   ├── mcp/           #   MCP CLI command handlers
│   ├── memory/        #   Compaction (auto, micro, dream), recovery, retrieval, budget, pruning,
│   │                  #     extraction, transcript store, session memory, writer lock
│   ├── permissions/   #   Permission service, shell classifier/runners/segments, path policy, rule hierarchy
│   ├── plan/          #   Plan mode state management
│   ├── plugins/       #   Plugin lifecycle, manifest, marketplace, discovery
│   ├── sandbox/       #   Sandboxed execution backends (local, Docker, Modal, E2B, Vercel)
│   ├── skills/        #   Bundled skill loading and discovery
│   ├── tasks/         #   Task service, storage, output
│   ├── tools/         #   Harness-level tool implementations (file ops, shell executor, search, web)
│   ├── voice/         #   Voice dictation service (OpenAI, Google)
│   ├── worktree/      #   Git worktree management for parallel development
│   └── *.py           #   runtime, session_flow, bootstrap, checkpoint (/rewind), diagnostics (doctor),
│                      #     review_flow, upgrade, pr_status, managed_settings, onboarding, paths,
│                      #     magic_docs, code_intelligence, buddy, prompt_suggestion, version_info
├── litellm_cost_map.py # Local cost-map mode and explicit model-boundary SDK initialization
├── mcp/               # MCP server integration: stdio/SSE/HTTP transports, OAuth, reconnection,
│                      #   server factory/manager, elicitation, prompts, serve mode
├── providers/         # Provider model definitions and compatibility shims
├── tools/             # Tool implementations (file, search, shell, web, task, todo, skill, goal,
│                      #   cron, plan mode, worktree, agent spawn, code intelligence, etc.)
│                      #   Also: orchestration.py (concurrent read batching), fork_agent.py,
│                      #   file_state.py, permission_context.py, engine.py
├── ui/                # Presentation-only state, renderer provenance, and safe Rich-to-PTK spans
├── utils/             # Client setup, system prompts, session helpers, model info/deprecation,
│                      #   image input, terminal theme
└── version.py         # Shared lightweight version resolver
```

`koder_agent/version.py` supplies the shared lightweight version resolver for the
package and CLI. Importing the root package keeps local cost-map mode enabled but
does not import LiteLLM; model consumers use `litellm_cost_map.get_litellm()` to
initialize the SDK and publish the vendored map before model/pricing use.

### Core Flow

1. **CLI Entry** (`cli.py`) parses args and builds a `RuntimeRequest` via `harness/cli/entrypoint.py`.
2. **HarnessRuntime** (`harness/runtime.py`) loads the permission hierarchy (project → local → user settings), creates the `PermissionService` and `AiShellClassifier`, builds command and tool registries, and dispatches to the appropriate mode (interactive, prompt, subcommand, help, version).
3. **Session Flow** (`harness/session_flow.py`) wires context, hooks, plugins, agents, slash commands, memory retrieval, and scheduler execution. Handles session switching, resume, headless/print modes, and agent mentions.
4. **AgentScheduler** (`core/scheduler.py`) orchestrates agent execution with streaming, usage tracking, token-aware compaction (via `harness/memory/`), goal management, and cancellation support.
5. **Agent Creation** (`agentic/agent.py`) builds the agent with tools, MCP servers, model settings, provider routing, guardrails (plan mode, skill restriction, hook pre-tool), and the `RetryingLitellmModel` wrapper.
6. **Tool Registration** (`tools/__init__.py` → `get_all_tools()`) collects all `FunctionTool` instances, attaches guardrails, and returns the full tool list. Tool wrappers in `tools/compat.py` handle output truncation.
7. **Harness Tool Execution** (`harness/tools/`) provides the actual implementations for file, shell, search, web, code intelligence, and MCP operations. `harness/tools/shell_executor.py` runs shell commands with security checks and permission prompts.
8. **Session Storage** (`core/session.py`) persists conversations in SQLite with token-aware compression helpers.

### Key Design Patterns

- **Provider Abstraction**: `utils/client.py` resolves providers from environment/config and selects native OpenAI clients or LiteLLM wrappers. API keys flow through explicit client/request arguments, not newly exported child-process environment variables; base URLs and non-secret provider settings keep their documented precedence.
- **OAuth Providers**: `auth/providers/` implements OAuth for Google, Claude, ChatGPT, and Antigravity. GitHub Copilot subscription access uses device login in `auth/github_copilot.py`, built on the installed LiteLLM SDK's Copilot endpoints and cache contract rather than an `auth/providers/` class. Tokens stored under `~/.koder/tokens/`.
- **RetryingLitellmModel**: `agentic/agent.py` wraps LiteLLM with exponential backoff retry (3-5 attempts) for rate limits and transient errors.
- **Progressive Disclosure Skills**: `tools/skill.py` loads skill metadata at startup (Level 1) and full content on demand (Level 2), saving 90%+ tokens.
- **Bundled Skills**: `harness/skills/bundled_skills/` ships 14 built-in skills: `batch`, `code-review`, `debug`, `fewer-permission-prompts`, `init-explore`, `loop`, `remember`, `review-spec`, `run`, `security-review`, `simplify`, `stuck`, `update-config`, `verify`.
- **Skill Restrictions**: `tools/skill_context.py` and `agentic/skill_guardrail.py` limit tool access when restricted skills are active.
- **Goals System**: `core/goals.py` provides persistent session objectives with optional token budgets. Tools (`tools/goal.py`) create/update/query goals; `core/goal_runtime.py` manages lifecycle.
- **Hooks System**: `harness/hooks/runtime.py` dispatches command hooks for the 27 events in `HOOK_EVENTS`: `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `Notification`, `UserPromptSubmit`, `SessionStart`, `SessionEnd`, `Stop`, `StopFailure`, `SubagentStart`, `SubagentStop`, `PreCompact`, `PostCompact`, `PermissionRequest`, `PermissionDenied`, `Setup`, `ConfigChange`, `TaskCreated`, `TaskCompleted`, `TeammateIdle`, `WorktreeCreate`, `WorktreeRemove`, `CwdChanged`, `InstructionsLoaded`, `FileChanged`, `Elicitation`, `ElicitationResult`. Hooks are configured in `.koder/settings.json`.
- **Memory & Compaction**: `harness/memory/` handles token-aware compaction (auto, micro, dream), retrieval, budget tracking, pruning, extraction and session memory. Its standalone `TranscriptStore` and SQLite recovery helpers are not wired to the main SDK-backed Session; no automatic `.bak` fallback is implied.
- **Streaming Display**: `core/streaming_display.py` manages Rich Live displays for real-time output with reasoning display support.
- **Approval Hooks**: `agentic/approval_hooks.py` and `harness/permissions/` wrap tool execution with permission checks. Shell commands are classified by `permissions/shell_classifier.py` and `permissions/ai_classifier.py`.
- **Plan Mode**: `agentic/plan_guardrail.py` restricts write operations during exploration/planning.
- **Security Guard**: `core/security.py` and `core/bash_security.py` validate shell commands before execution.
- **Sandbox**: `harness/sandbox/` supports sandboxed execution via multiple backends (unix-local, Docker, Modal, E2B, Vercel) with filesystem policies.
- **Background Shells**: `tools/shell.py` `BackgroundShellManager` tracks async shell commands.
- **Agent Teams**: `harness/agents/teams/` supports in-process and tmux-backed teammate execution with memory sync and permission bridging.
- **Channels**: `harness/channels/` enables MCP servers and plugins to push real-time events into running sessions.
- **Plugin System**: `harness/plugins/` manages plugin lifecycle, discovery, marketplace integration, and manifest validation.
- **Code Intelligence**: `harness/code_intelligence.py` provides LSP-style operations (document symbols, workspace symbols, definition, references, diagnostics).
- **Buddy Companion**: `harness/buddy.py` implements an interactive companion personality with rarities and speech bubbles.
- **Status Line**: `core/status_line.py` renders a rich interactive status bar showing model, session, tokens, cost, and PR status.

### Subsystem Invariants

These are ownership and safety contracts established by past fixes. When you change code in one of these areas, apply the matching bullets; they do not need to be consulted otherwise.

Auth and providers:

- **OAuth Request Routing**: `auth/oauth_routing.py` maps public OAuth model names to private SDK wire routes, restores model identity, and keeps provider credentials/endpoints with Koder handlers. `agentic/oauth_model.py` preserves SDK chat conversion and per-request stream ownership. Do not steer OAuth by deleting SDK-native model catalog entries.
- **Keychain Boundary**: `auth/keychain_backend.py` is a standalone, lazy native helper for existing file-based Keychain items. Values travel through bounded pipes, not argv; checked operations use full OSStatus values. Never infer absence from a process exit code. Native references/buffers and the helper's interaction policy are restored/released. TokenStorage propagates uncertain mutation results instead of publishing a fallback as if the write certainly failed. Native tests use adapters and must not access real Keychains or profiles.
- **Manual OAuth Input**: `harness/auth/commands.py` owns an asynchronous authorization-code prompt. Timeout and cancellation stop and join the prompt before returning; do not use an executor-backed `input()` that can keep consuming stdin after its waiter exits. Empty/closed input never reaches token exchange or storage.
- **Copilot Device Login**: `auth/github_copilot.py` owns asynchronous device polling using the installed SDK's endpoints, headers and cache paths. Validate finite positive deadlines, honor provider expiry/slow-down responses, close HTTP resources through cancellation, and publish only after both credentials are obtained. Cache writes are owned and atomic per file, not a two-file/power-loss transaction.
- **Retry Semantics**: In `RetryingLitellmModel`, streaming retries stop after the first yielded event to avoid replaying partial output. Error classification describes failures and retry eligibility, not scheduled attempts; only the retry owner reports an actual retry.

MCP:

- **MCP OAuth Callbacks**: `mcp/oauth.py` owns the loopback listener and accepted connections for each authorization flow. Shutdown interrupts active reads, closes the listener and joins its server thread off the event loop; cleanup preserves the original authorization error or cancellation. Idle callback reads have a finite timeout, and failed thread startup closes the allocated listener.
- **MCP SDK Connections**: `mcp/connection.py` owns each transport/session on one lifetime task. Connect, reconnection retirement, and cleanup callers signal/join it; never unwind AnyIO scopes from a different task. MCP 2 uses the public `Client` with numeric seconds; MCP 1 uses its duration-based `ClientSession` contract. Channel admission uses Koder's explicit stream/session binding, not SDK-private read-stream fields. Test actual SDK negotiation over subprocess stdio, not just mocked configuration lists.
- **MCP Elicitation**: `mcp/elicitation.py` runs hooks and owned form prompts asynchronously. Serialize terminal readers per event loop; cancellation joins prompt cleanup. Complete request context, choices and validation feedback travel through the owned input lease and remain inspectable before consent; Console output alone is not a presentation guarantee while a modal pauses history. Preserve arrays, validate responses with an offline schema registry, omit content on decline/cancel, and never read stdin without an interactive terminal. URL mode is explicitly declined, not opened automatically.

Hooks, memory and sessions:

- **Hook Results**: Matching another hook retains accumulated results unless its output explicitly replaces a field. HTTP hook failures close their response bodies before returning diagnostics.
- **Compaction Safety**: Empty, analysis-only or malformed summary output must fail before history replacement. Preserve instruction items, recent multimodal messages and complete trailing tool pairs; unfinished tool items stay in summary source. Recognize both Responses and Chat content blocks. An already-compacted no-op keeps original item shapes and does not count pinned system/developer instructions against the recent-conversation budget.
- **File Read Ownership**: Managed file tools use the actual `EnhancedSQLiteSession.file_read_state`, never another session's or the legacy unscoped cache. Capture this state before file side effects; detached, retired or closed managed bindings cannot borrow unscoped read evidence. Session replacement, clear/pop, micro-truncation and close invalidate only their owner's state. Exact replacement invalidates after commit wins; failed atomic replacement retains the original evidence.
- **SQLite Ownership**: Session metadata and legacy MCP migration use `utils/sqlite_connections.py` to retain connection ownership through failed opening and repeated cancellation. Close and join the SQLite worker before returning; raw `async with aiosqlite.connect(...)` does not cover failed-opening cleanup. GoalStore reuses the same close helper for its cached connection.
- **Metadata Schema**: Session metadata reads/writes and listing share `core/session.py`'s schema helper. Already-current schemas use a read-only fast path; migration rechecks columns after `BEGIN IMMEDIATE` and commits the upgrade atomically. Do not reintroduce separate check-then-ALTER paths that race concurrent openers.

Terminal UI and output:

- **Presentation State**: `ui/contracts.py` and `ui/state.py` separate semantic sections, draft/interaction state, and history commits. Revisions and UI epochs reject stale ownership; an omitted source ID cannot erase an established identity. A display commit is not tool execution or provider delivery acknowledgement.
- **Persistent Terminal Host**: `ui/host.py` owns interactive input, history writes, response buffers and retirement. It is the only interactive renderer; non-TTY, headless and `TERM=dumb` runs stay plain and never mount it. Source sections enter `ui/adapters.py` before formatting, and only the ordered Host frontier acknowledges native-history writes. Recheck modal state and the current frontier inside the actual scheduled writer. Detail cursor and viewport positions stay within current content bounds; repeated edge scrolling cannot accumulate overshoot across reversal, resize or content shrink. Projection errors degrade presentation without changing successful execution accounting. Never add a second final printer for a `PresentationOwnedText` command result.
- **Owned Questionnaires**: The registered `ask_user_question` tool is asynchronous and captures a task-local `InputPort` for the whole questionnaire. It never falls back to `input()`, an executor-backed reader, or a test-injected reader. Headless and detached work mask inherited input capability without retiring the live parent's port. Cancelled or exhausted questions return no partial or fabricated default answers.
- **Early Terminal Startup**: `ui/startup.py` mounts the real editor for eligible fresh interactive sessions before heavy imports. Adoption is not runtime readiness: preserve the same Buffer/queue, keep backend setup on its owning task, and cancel/join preparation if terminal ownership ends. Pre-ready validation failures retain the editor but cannot dispatch input. Startup notices use the owned output port; compatibility text is bounded and literal through `ui/output.py`, never another ANSI writer. Optional update checks must not block the input event loop.
- **Queued Input Ownership**: Each scheduler copies its FunctionTools before attaching an immutable queue binding. Claims and editor takes compete in `core/queued_input.py`; local tool-result attachment is not provider delivery. Immutable operation batches deliver terminal transitions to the Host; the bounded recent-event ring is diagnostic history, never a lossless transport. Next cancellation retains unclaimed entries for explicit retrieval, and session rotation transfers only unclaimed drafts, never uncertain/claimed delivery.
- **Prompt Suggestions**: Preserve the actual result type through the prompt layer and suggestion engine. Shell output uses a conservative, bounded explicit-error heuristic, not assistant prose or user-intent heuristics; ordinary metadata and successful output must not suggest unrelated build/test/read actions. A suggested fix is not execution-status classification.
- **UI Hot Paths**: `ui/completion.py` owns one completion worker and latest-pending query; `ui/chrome.py` provides event-driven off-loop snapshots. Paint callbacks read snapshots, not files or subprocesses. Close joins workers; UI owner/focus/draft generations reject late publication. Tool/detail previews and `ui/render_cache.py` have explicit limits; omitted content is labelled.
- **Structured Print Output**: JSON/JSONL stdout belongs to the protocol writer. Human startup/compaction diagnostics use stderr, and task-local `core/display_context.py` console policy suppresses display hooks without removing permission or lifecycle hooks. Quiet output preserves SDK streaming, cancellation ownership, usage and failed-turn status. A broken protocol writer must not trigger another attempt to write an error event.
- **Terminal Text Safety**: `ui/segments.py` converts Rich segments directly to inert prompt-toolkit fragments. Keep strings literal, preserve symbolic ANSI colors, and exclude control segments, raw control sequences, hyperlink metadata, and `ZeroWidthEscape`; do not serialize untrusted content to ANSI and parse it back.
- **Paint-frame Ownership**: `ui/window.py` adapts only matching upstream copy methods on next-owned Window instances, releasing the recursive closure that retains old Screens. Preserve the upstream source guard, BSD notice, cell/cursor parity tests and safe fallback. Do not globally patch prompt-toolkit or disable/freeze garbage collection to meet a UI timing budget.
- **Renderer Provenance**: TUI scenario launches require an actual first-frame receipt from `ui/selection.py`, with a fresh run nonce and matching requested/effective renderer and interpreter. A visible prompt alone is not proof of a new host; the receipt must report `effective_renderer` `next`.

Shell permissions:

- **Shell Executable Identity**: Positive readonly/allow decisions preserve explicit executable paths; `./ls` is not trusted merely because its basename is `ls`. Path-qualified runners are not transparently unwrapped for allow matching. Deny and hazard checks retain a separate conservative basename projection. Never reuse that deny projection to grant execution, or infer an allow from failed parsing/unresolved normalization.
- **Shell Runner Projection**: `harness/permissions/shell_runners.py` recognizes only known argument-preserving wrapper forms for automatic read/allow decisions. Unknown flags, environment edits, `xargs`, `nohup`, and session-detaching wrappers do not inherit inner-command trust. Rule serialization preserves word boundaries; deny-only projections may conservatively recognize paths and assignments but never grant an allow.
- **Shell Segment Identity**: `harness/permissions/shell_segments.py` supplies the shared literal segment parser for classification, matching and saved-prefix derivation. Keep original quote spelling separate from decoded argv, consume only actual redirection operands, and treat `#` inside a word as literal. Saved rules retain the approved executable path; unsupported syntax stays approval-gated.

Agents, tasks and channels:

- **Team Tool Ownership**: `harness/agents/teams/tool_runtime.py` retains leader selections per actual main Session on the owning AgentService. Public team tools and interactive commands share the in-process runner; an idle teammate is still live work. Close its consumer before releasing the service. Generation-scoped TeamService handles prevent stale leader tools from acting on a deleted-and-recreated team.
- **Fork Context**: `harness/agents/runtime_context.py` binds the actual Session during a managed turn. `agent_tool(context="fork")` reads that parent instead of guessing a session ID/database, filters incomplete tool pairs, and rejects unavailable/retired parents. Detached agent tasks do not retain a live parent Session binding; each agent execution owns and closes its own Session.
- **Delegated Task Context**: `tools/task.py` gives every fresh `task_delegate` child its own in-memory `EnhancedSQLiteSession`, binds that same object for Koder tools and the SDK, and closes it through owned cleanup. Siblings and the parent must not share file-read evidence or read-before-edit prerequisites. Do not replace this boundary by clearing the parent's cache, binding `None`, or passing an SDK Session without the matching runtime scope.
- **Channel Ownership**: Each managed `HarnessRuntime.run()` owns its channel policy and MCP notification handler. Admission retains that owner's policy across reader tasks, and runtime exit revokes it. A downstream turn cancellation does not retire the session's consumer; session shutdown cancels and joins it. Direct unscoped helper calls retain the legacy default context; this is not a guarantee that all other process-global runtime state is isolated.
- **Channel Inbox**: `harness/channels/inbox.py` stages bounded payloads in a private per-runtime directory and retains only entry descriptors in memory. Admission must not wait for model consumption on the MCP receive path. Reject overload explicitly; preserve unfinished files without automatic replay. Stop admission and join the consumer before finalizing the inbox. A scheduler-reported failure or cancellation is not successful delivery.

### Tool Categories

| Category | Tools |
|----------|-------|
| File | `read_file`, `write_file`, `append_file`, `edit_file`, `list_directory`, `notebook_edit` |
| Search | `glob_search`, `grep_search`, `code_intelligence` |
| Shell | `run_shell`, `shell_output`, `shell_kill`, `git_command`, `run_powershell` (Windows) |
| Web | `web_search`, `web_fetch` |
| Task | `task_delegate`, `task_create`, `task_update`, `task_get`, `task_list`, `task_output`, `task_stop` |
| Todo | `todo_read`, `todo_write` |
| Skills | `get_skill` (loads bundled, project, and user skills) |
| Goals | `get_goal`, `create_goal`, `update_goal` |
| Agent | `agent_tool` (spawn sub-agents), `send_message`, `team_create`, `team_delete` |
| Cron | `cron_create`, `cron_delete`, `cron_list` |
| Plan | `enter_plan_mode`, `exit_plan_mode` |
| Worktree | `enter_worktree`, `exit_worktree` |
| Runtime | `config_tool`, `tool_search`, `ask_user_question`, `structured_output`, `sleep_tool`, `list_mcp_resources`, `read_mcp_resource` |

### Configuration Priority

CLI Arguments > Environment Variables > Config File (`~/.koder/config.yaml`) > Defaults

Key environment variables:

- `KODER_API_KEY` — Universal API key, overrides provider-specific keys.
- `KODER_BASE_URL` — Custom API endpoint, overrides provider-specific base URLs.
- `KODER_MODEL` — Model name, e.g. `gpt-4.1`, `claude-opus-4-20250514`, `github_copilot/gpt-5.1-codex`.
- `KODER_REASONING_EFFORT` — Reasoning effort for reasoning models (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
- `KODER_SMALL_MODEL` — Small/cheap model for auxiliary LLM calls (title generation, compaction).
- `KODER_PERMISSION_MODE` — Permission mode override (`default`, `plan`, etc.).
- `KODER_AUTH_TOKEN` — Alternative to `--token` for `koder auth login`.
- Provider API keys: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `GEMINI_API_KEY`, `GITHUB_TOKEN`, `AZURE_API_KEY`, `AZURE_API_BASE`, `AZURE_API_VERSION`, `GROQ_API_KEY`, `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_BASE_URL`, and other LiteLLM-supported provider variables.

### Settings Hierarchy

Permission rules, hooks, and other harness settings are loaded from a three-tier hierarchy (later tiers override earlier):

1. **Project** — `.koder/settings.json` (committed, shared with team)
2. **Local** — `.koder/settings.local.json` (gitignored, machine-specific overrides)
3. **User** — `~/.koder/settings.json` (global user preferences)

### Database

SQLite at `~/.koder/koder.db` stores:

- Conversation history with token-aware compression (tiktoken-based compaction)
- Session metadata with auto-generated titles
- MCP server configurations
- Goal state (one active goal per session)

### Project Context

The CLI loads `AGENTS.md` from the working directory as project-specific context for the agent. The `@` mention system supports referencing files and directories for inline context.

### Skills System

Skills are loaded from three sources:

1. **Bundled** — `koder_agent/harness/skills/bundled_skills/` (14 built-in skills)
2. **Project** — `.koder/skills/` (project-specific skills)
3. **User** — `~/.koder/skills/` (user-level skills)

Each skill has a `SKILL.md` (or `<name>.md` for bundled) with YAML frontmatter defining `name`, `description`, and optional `allowed_tools`.

### Test Structure

Tests mirror the source package structure:

```
tests/
├── agentic/           # Agent, guardrail, and hook tests
├── auth/              # OAuth provider tests
├── core/              # Scheduler, session, streaming tests
├── e2e/               # End-to-end tmux-based TUI tests
├── fixtures/          # Shared test fixtures
├── harness/           # Harness subsystem tests (agents, channels, cli, commands, config,
│                      #   cron, hooks, memory, mcp, permissions, plan, plugins, sandbox,
│                      #   skills, tasks, tools, voice, worktree)
├── integration/       # Integration tests (wiring, OAuth flows, agent teams)
├── mcp/               # MCP server tests
├── providers/         # Provider compatibility tests
├── scripts/           # Script tests (tmux scenarios, branding, docs)
├── tools/             # Tool-level tests (file ops, grep, notebook, goals, etc.)
├── ui/                # Presentation contracts, safe segments, and actual-renderer identity
├── utils/             # Utility tests (prompts, model info)
└── test_*.py          # Top-level tests (file tools, security, shell, skills, streaming, etc.)
```

## Requirements

- After code changes, run `uv run ruff format && uv run ruff check --fix` and fix any remaining warnings/errors (ruff is the only formatter; black is not used).
- Use `uv run` to run, evaluate, or test Python scripts.
- After completing and verifying a bounded implementation or fix batch, make a concise local conventional commit. Do not push, publish, or bump versions unless explicitly requested.
- Before claiming TUI behavior, validate the real terminal flow with scenario-based tmux checks from `tests/e2e/tui_feature_scenarios.json` (commands under Testing).
- TUI acceptance must also use the actual installed runtime's interpreter/dependencies, with isolated HOME, a private tmux socket, and synthetic providers. Pin the selected `UV_PYTHON`/`UV_PROJECT_ENVIRONMENT` for that invocation to prevent child CLI drift; this is not permission to reuse a historical dependency lock.
- When adding a new tool, register it in `tools/__init__.py` → `get_all_tools()` and update the Tool Categories table above.
- When adding new CLI subcommands or flags, update the `cli.py` parser and the `harness/cli/entrypoint.py` SUBCOMMANDS set (and the CLI Subcommands overview above for new subcommands).
- When adding new hook events, update the `harness/hooks/runtime.py` HOOK_EVENTS set and the event list under Hooks System above.
- Test files mirror the source directory structure (e.g., `koder_agent/harness/memory/` → `tests/harness/memory/`).
