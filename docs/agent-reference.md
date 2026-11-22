# Koder development reference

Use the sections relevant to the current change. Repository-wide instructions
are in [AGENTS.md](../AGENTS.md); paths below are relative to the repository root.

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

TUI scenarios (see AGENTS.md for when they are needed):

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
`agents`, `doctor`, `review`, `completion`, `upgrade`, `vault`, `sandbox`, `web`. Run
`uv run koder <subcommand> --help` for its actions. Nested `--help` (for example
`koder auth login --help`) falls through to the main parser, so read
`koder_agent/cli.py` for nested flags. Frequently used forms:

```bash
uv run koder mcp add myserver "python -m server"   # also: add-json, list, get, remove, approve, serve, reset-project-choices
uv run koder config show --effective               # also: list, path, set, edit, init, validate, export, import
uv run koder sandbox serve --backend docker        # External Sandbox protocol server over one workspace copy
uv run koder sandbox status                         # also: changes, export, conformance, prepare-quicksand
uv run koder auth login google                     # providers: google, claude, chatgpt, antigravity, copilot
uv run koder auth login --token - claude           # token ingest without a browser (stdin or KODER_AUTH_TOKEN)
uv run koder auth status --json                    # also: list, revoke
uv run koder vault init                            # also: import, list, remove; values use protected FDs or masked input
uv run koder vault migrate-provider claude          # migrate only the selected legacy provider record
uv run koder vault migrate-provider github_copilot  # migrate the selected native cache pair
uv run koder auth login github_copilot --passphrase # reauthorize the routed Vault after migration
uv run koder vault migrate-mcp myserver              # select one configured OAuth server; no network or workspace binding
uv run koder plugin marketplace add <url>          # also: list, install, uninstall, enable, disable, validate
uv run koder doctor --json                         # Environment diagnostics
uv run koder review --uncommitted                  # Headless review; or --base main, or a PR ref like #123
uv run koder upgrade --dry-run                     # Show upgrade command without running it
uv run koder completion zsh                        # bash, zsh, or fish
uv run koder web --no-open                         # Browser client; also --host, --port, --allowed-host, --idle-minutes
```

## Architecture

Koder is a terminal-based AI coding assistant built on the `openai-agents` library with multi-provider support via LiteLLM.

### Package Structure

```
koder_agent/
├── agentic/           # Agent creation, retry model, OAuth model, guardrails (plan, skill, hook), approval hooks,
│                      #   prompt cache: prompt_cache (capabilities, keys), prompt_render (markers, snapshots),
│                      #   request_context (per-run wiring), prefix_diagnostics
├── auth/              # OAuth routing, Copilot device login, keychain/token storage, callback server,
│   └── providers/     #   LiteLLM OAuth integration; providers/ holds Google, Claude, ChatGPT, Antigravity
├── cli.py             # Main CLI entry point, argument parsing, subcommand wiring
├── config/            # Configuration management (YAML schema, Pydantic models, manager)
├── core/              # Scheduler, session storage, streaming display, security, interactive mode,
│                      #   goals, queued input, status line, usage tracking (usage_collector,
│                      #   usage_accounting, usage_tracker), @ autocomplete,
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
│   │                  #     extraction, transcript store, session memory, writer lock,
│   │                  #     storage_policy (where tool outputs take their final form)
│   ├── permissions/   #   Permission service, shell classifier/runners/segments, path policy, rule hierarchy
│   ├── plan/          #   Plan mode state management
│   ├── plugins/       #   Plugin lifecycle, manifest, marketplace, discovery
│   ├── sandbox/       #   Persistent workspaces, recovery, snapshots and eight SDK backends
│   ├── skills/        #   Bundled skill loading and discovery
│   ├── tasks/         #   Task service, storage, output
│   ├── tools/         #   Harness-level tool implementations (file ops, shell executor, search, web)
│   ├── voice/         #   Voice dictation service (OpenAI, Google)
│   ├── worktree/      #   Git worktree management for parallel development
│   └── *.py           #   runtime, session_flow, prompt_context (structured first turn), bootstrap,
│                      #     checkpoint (/rewind), diagnostics (doctor),
│                      #     review_flow, upgrade, pr_status, managed_settings, onboarding, paths,
│                      #     magic_docs, code_intelligence, prompt_suggestion, version_info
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
├── web/               # `koder web`: gateway (server, supervisor, store), wire protocol, history
│   ├── worker/        #   projection, and the per-session worker (host, prompt, stream, channel)
│   └── static/        #   Built browser client (source in webui/)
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
- **Bundled Skills**: `harness/skills/bundled_skills/` ships 11 built-in skills: `batch`, `code-review`, `debug`, `init`, `remember`, `review-spec`, `run`, `security-review`, `simplify`, `update-config`, `verify`. `/loop` is a runtime command, not a skill. Legacy `.koder/commands/*.md` files use the skill loader and policy as explicit-only skills. Status-line setup and permission-prompt reduction are on-demand `update-config` references; `stuck` is an optional example under `examples/skills/`.
- **Skill Restrictions**: `tools/skill_context.py` and `agentic/skill_guardrail.py` limit tool access when restricted skills are active.
- **Goals System**: `core/goals.py` provides persistent session objectives with optional token budgets. Tools (`tools/goal.py`) create/update/query goals; `core/goal_runtime.py` manages lifecycle.
- **Hooks System**: `harness/hooks/runtime.py` dispatches command hooks for the 27 events in `HOOK_EVENTS`: `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `Notification`, `UserPromptSubmit`, `SessionStart`, `SessionEnd`, `Stop`, `StopFailure`, `SubagentStart`, `SubagentStop`, `PreCompact`, `PostCompact`, `PermissionRequest`, `PermissionDenied`, `Setup`, `ConfigChange`, `TaskCreated`, `TaskCompleted`, `TeammateIdle`, `WorktreeCreate`, `WorktreeRemove`, `CwdChanged`, `InstructionsLoaded`, `FileChanged`, `Elicitation`, `ElicitationResult`. Hooks are configured in `.koder/settings.json`.
- **Memory & Compaction**: `harness/memory/` handles token-aware compaction (auto, micro, dream), retrieval, budget tracking, pruning, extraction and session memory. Its standalone `TranscriptStore` and SQLite recovery helpers are not wired to the main SDK-backed Session; no automatic `.bak` fallback is implied.
- **Streaming Display**: `core/streaming_display.py` manages Rich Live displays for real-time output with reasoning display support.
- **Approval Hooks**: `agentic/approval_hooks.py` and `harness/permissions/` wrap tool execution with permission checks. Shell commands are classified by `permissions/shell_classifier.py` and `permissions/ai_classifier.py`.
- **Plan Mode**: `agentic/plan_guardrail.py` restricts write operations during exploration/planning.
- **Security Guard**: `core/security.py` and `core/bash_security.py` validate shell commands before execution.
- **Sandbox**: `harness/sandbox/` supports unix-local, Docker, Cloudflare, E2B, Modal, Vercel, Blaxel and Daytona, with explicit provider capability and policy reporting.
- **Background Shells**: `tools/shell.py` `BackgroundShellManager` tracks async shell commands.
- **Agent Teams**: `harness/agents/teams/` supports in-process and tmux-backed teammate execution with memory sync and permission bridging.
- **Channels**: `harness/channels/` enables MCP servers and plugins to push real-time events into running sessions.
- **Plugin System**: `harness/plugins/` manages plugin lifecycle, discovery, marketplace integration, and manifest validation.
- **Code Intelligence**: `harness/code_intelligence.py` provides LSP-style operations (document symbols, workspace symbols, definition, references, diagnostics).
- **Prompt Cache**: `agentic/prompt_cache.py` decides, before any I/O, which cache fields an endpoint may get (`model.prompt_cache`); `agentic/prompt_render.py` renders them onto a copy of each request and keeps request snapshots; `agentic/request_context.py` binds both to an owner's runs; `agentic/prefix_diagnostics.py` reports where a request stopped continuing its predecessor. `core/usage_collector.py` and `core/usage_accounting.py` record and price each request's cache usage.
- **Status Line**: `core/status_line.py` renders a rich interactive status bar showing model, session, tokens, cost, and PR status.

### Subsystem Invariants

These are ownership and safety contracts established by past fixes. When you change code in one of these areas, apply the matching bullets; they do not need to be consulted otherwise.

#### Auth and providers

- **OAuth Request Routing**: `auth/oauth_routing.py` maps public OAuth model names to private SDK wire routes, restores model identity, and keeps provider credentials/endpoints with Koder handlers. `agentic/oauth_model.py` preserves SDK chat conversion and per-request stream ownership. Do not steer OAuth by deleting SDK-native model catalog entries.
- **Workspace OAuth Vault**: Migration does not grant workspace access. `/vault bind-provider <provider>` and `rebind-provider` require consent for the route, destinations and owner; new grants explicitly include same-plan content updates. Capture all consumers synchronously, revoke the epoch, then wait for cleanup and proven CAS results. Old grants without that scope require rebind. Restored consumers use exact records and defer refresh until actual use. Model preparation resolves durable OAuth route metadata without requiring a consumer. Settings contain no migrated token or auth headers; every send still requires a bound consumer and checks authority and revision. Normal-close preservation stays bounded. Status reads no tokens, and unbound children clear inherited consumers. Copilot uses the same grants, with explicit approval again if refresh changes its API origin. Remaining host/native combinations are tracked in the local design ledger.
- **Legacy Provider Cutover**: Enabled workspaces acquire four-provider OAuth credentials inside an owned async request. A source/provider file lease spans request or stream cleanup; pending migration blocks admission and waits for retirement before clearing the source. Check workspace ancestry and authority before each send. Failed cleanup retains the lease for retry, and an already-sent refresh settles under its existing refresh lock. Migration requires a separate workspace bind; ordinary host requests keep their existing path.
- **Keychain Boundary**: `auth/keychain_backend.py` is a standalone, lazy native helper for existing file-based Keychain items. Values travel through bounded pipes, not argv; checked operations use full OSStatus values. Never infer absence from a process exit code. Native references/buffers and the helper's interaction policy are restored/released. TokenStorage propagates uncertain mutation results instead of publishing a fallback as if the write certainly failed. Native tests use adapters and must not access real Keychains or profiles.
- **Manual OAuth Input**: `harness/auth/commands.py` owns an asynchronous authorization-code prompt. Timeout and cancellation stop and join the prompt before returning; do not use an executor-backed `input()` that can keep consuming stdin after its waiter exits. Empty/closed input never reaches token exchange or storage.
- **Copilot Device Login**: `auth/github_copilot.py` owns asynchronous device polling using the installed SDK's endpoints, headers and cache paths. Validate finite positive deadlines, honor provider expiry/slow-down responses, close HTTP resources through cancellation, and publish only after both credentials are obtained. Cache writes are owned and atomic per file, not a two-file/power-loss transaction.
- **Migrated Login and Revoke**: Resolve the persistent route before selecting or unlocking a Vault. Login uses a one-shot route nonce and positive-revision CAS; only an absent credential receives an empty typed pending record. Existing tokens stay usable until successful publication. Revoke cancels the nonce even if no credential remains. Status never infers token validity from route metadata or opens a native cache after migration.
- **Retry Semantics**: In `RetryingLitellmModel`, streaming retries stop after the first yielded event to avoid replaying partial output. A request whose error, or an error it wraps (LiteLLM's `original_exception`, cause or context), is marked `unsafe_to_replay` is never resent by the stream, non-stream or `llm_completion` loops (`utils/client.replay_vetoed`); `llm_completion` turns LiteLLM's own retries off on OAuth routes so the veto is seen first. Error classification describes failures and retry eligibility, not scheduled attempts; only the retry owner reports an actual retry.
- **Prompt Cache Rendering**: `agentic/request_context.py` binds one owner context per agent run next to its usage scope (scheduler main runs, `task_delegate` children, prefix-sharing forks); a wrapper applies it only when it was bound for that wrapper, so unbound managed children, hook and background agents render nothing. Cache fields and markers are added at the request boundary, after the SDK conversion, and never enter session history. Request snapshots and prefix diagnostics are recorded only after a successful send, stay in memory and are dropped when the session is cleared, switched away from or retired; each usage record carries its request's cache decision and content-free prefix diagnostic, and JSON usage and status payloads report `prefix_unexpected`. A 400/422 for a request carrying the fields of a user's `endpoint_protocol` declaration is not resent and names the setting to reset. `llm_completion` follows the one-shot policy (no cache write of its own); `endpoint_protocol` applies only to calls to the main model's configured base URL. Gemini and non-Claude Vertex AI, Bedrock and OpenRouter models never get `cache_control`, whatever is declared; subscription routes get no Koder fields.
- **Prefix Invariance**: Adjacent requests of one owner and lane (main, side job, auxiliary) must continue each other byte for byte after stripping cache markers: tools, instructions, cache-relevant wire settings and input. Only declared prefix events (compaction, agent rebuild, model switch, clear, rewind) may break it; any other divergence counts as `prefix_unexpected`. A break Koder causes (a second truncation on save, in-place schema rewriting, per-request volatile fields) is a bug, not a new event. Diagnostics hold digests and indices, never content, and say nothing about provider cache hits. Known adapter breaks (design 7.5, X12 in `tests/auth/providers/test_system_message_merge.py`): Google OAuth and Antigravity add `thoughtSignature` to functionCall parts from in-memory caches (per call, TTL 300 s; Antigravity also per session, TTL 2 h, keyed by the singleton handler's `_session_id` that main, child and auxiliary calls share), so a signature appears, changes or disappears as time passes; Antigravity's Claude thinking toggle follows those caches and switches `thinkingConfig`, the raised `maxOutputTokens`, the interleaved thinking hint on the last system part and thinking-part order; its envelope `requestId` is new per request but sits outside `request`. Prefix diagnostics fingerprint the request before adapter conversion, so they do not see these bytes and do not count them. Persisting signatures and deciding the toggle from session state is deferred to M6.
- **Request Snapshots**: A snapshot is the request as sent, recorded after a successful send and kept in memory per owner and lane. Side jobs and forks continue it instead of rebuilding a request; a side job whose main request's cache went cold takes the one-shot form.
- **Session Cache Keys**: `prompt_cache_key` is session-level and written explicitly (`session_prompt_cache_key`, byte-identical to the Agents SDK's default), so side jobs reuse the main request's key across SDK upgrades. A fork inherits its parent's key; `task_delegate` and other managed children use their own session's key. Sibling `task_delegate` children share fixed instructions, with each task's description in its first user message. A key a caller set in `extra_args`/`extra_body` makes the request caller-managed and Koder adds nothing.
- **OAuth Usage Reports**: Koder OAuth handlers report each response's final provider usage once, in native field names, to the per-request observer that `agentic/oauth_model.py` and `llm_completion` create. `auth/oauth_routing.py` hands the observer to the handler call only; it never joins SDK request options, provider bodies or headers. Streams reduce cumulative usage per physical response and also publish it on the final chunk in canonical form. A terminal error event, or a ChatGPT or Claude stream that ends before its terminal event, reports the usage reduced so far once and raises an `unsafe_to_replay` error without a final chunk. A request without a report is recorded as missing, even when LiteLLM filled in a local estimate.

#### MCP

- **MCP OAuth Migration Sources**: `/vault migrate-mcp <server>` in a version 1 sandbox uses its prepared configuration; `/vault node <key> migrate-mcp <server>` selects the child. Standalone `--plugin NAME` or `--agent-file PATH` reads one explicit declaration without lifecycle recovery, global discovery, execution approval or connection. Empty/ambiguous selections do not fall back. Preserve normalized cache identity and require a separate bind. Without a selector, standalone and legacy sessions keep their user/local/project lookup.
- **Active MCP Migration**: A prepared workspace seals the selected server's admission before draining connections or publishing its Vault route. Initial and replacement candidates belong to the MCP owner from construction; failed cleanup retains that owner and its plugin snapshots. Credential retirement closes transports without cancelling business calls, preserves unknown-result/no-replay semantics, and leaves the server pending until an explicit bind. Other servers keep their own connections and epoch.
- **Cross-process MCP Cutover**: Enabled workspaces hold a cache lease through legacy header construction, reconnect and transport cleanup. A migrator publishes pending under the existing token lock, then waits for those leases before writing Vault credentials or deleting the source. Route watchers and send guards retire consumers in other workspaces/processes. Cleanup may acknowledge an exited SDK task group containing only its revoked request guard's denial; mixed or unrelated errors retain cleanup responsibility. No daemon or automatic bind is involved.
- **MCP Reauthorization**: Explicit `rebind-mcp` may request a new login when the migrated record cannot recover through refresh. Approve the concrete issuer/endpoints before DCR or code exchange. Use the existing discovery/PKCE/callback flow without legacy cache I/O, then a one-shot route nonce and positive-revision CAS; an absent record gets only a typed pending placeholder. Keep owner revocation connected through publication and recheck before readiness. Ordinary bind never starts a new login, and unknown requests are not replayed.
- **Managed HTTP Trailers**: `managed_http.py` maps the public `koder_trailers` request/response extension to separate field tuples. Freeze request trailers before OAuth authorization and recheck that snapshot at every send boundary. Publish response trailers only after complete body/authorization checks; never merge them into initial headers or cookie/session state.

- **Workspace MCP OAuth**: `/vault bind-mcp <server>` and `rebind-mcp` require explicit consent for one prepared HTTP/SSE config and Vault route. `/vault mcp-status [server]` reads authorization metadata; `/vault node <key> <action>` targets an existing native node. Missing authorization retains the original MCP owner and plugin resources without connecting; required MCP readiness keeps the model gate closed. A successful bind restores the selected connection and schemas on the same Agent. Check the bound consumer after the final await before publishing readiness or reporting success; a late Vault revocation cannot restore either. Controlled content updates may continue the approved grant only through the observed phase chain, unchanged plan/config, exact parent completion and proven CAS successors. Unknown refresh results and external replacement require a new bind; no legacy-header fallback or automatic login is allowed after migration.
- **MCP OAuth Callbacks**: `mcp/oauth.py` owns the loopback listener and accepted connections for each authorization flow. Shutdown interrupts active reads, closes the listener and joins its server thread off the event loop; cleanup preserves the original authorization error or cancellation. Idle callback reads have a finite timeout, and failed thread startup closes the allocated listener.
- **MCP SDK Connections**: `mcp/connection.py` owns each transport/session on one lifetime task. Connect, reconnection retirement, and cleanup callers signal/join it; never unwind AnyIO scopes from a different task. MCP 2 uses the public `Client` with numeric seconds; MCP 1 uses its duration-based `ClientSession` contract. Channel admission uses Koder's explicit stream/session binding, not SDK-private read-stream fields. Test actual SDK negotiation over subprocess stdio, not just mocked configuration lists.
- **MCP Elicitation**: `mcp/elicitation.py` runs hooks and owned form prompts asynchronously. Serialize terminal readers per event loop; cancellation joins prompt cleanup. Complete request context, choices and validation feedback travel through the owned input lease and remain inspectable before consent; Console output alone is not a presentation guarantee while a modal pauses history. Preserve arrays, validate responses with an offline schema registry, omit content on decline/cancel, and never read stdin without an interactive terminal. URL mode is explicitly declined, not opened automatically.

#### Hooks, memory and sessions

- **Workspace Model Hooks**: Async dispatch runs model hooks on the workspace's event loop, with the captured admission and consumer. Cancellation and revocation stop the model task; recursive hook dispatch remains suppressed. Command and HTTP hooks keep their worker execution and are not disabled by a closed model gate.
- **Team Model Hooks**: Async task and member transitions await workspace hooks outside storage locks. Reserve IDs before approval, then recheck task claims, shutdown requests and membership generations before committing. Standalone synchronous APIs keep their original behavior. Long-lived runners retain their original workspace/control/generation and adopt its explicitly rebound consumer only when a new model callback starts.
- **Workspace Worktree Hooks**: Async agent creation, cleanup and native worktree setup keep model hooks on the owning loop. Retain a successful Git creation through cancellation; remove only unchanged, matching checkouts. Keep execution claims until cleanup and terminal records settle.
- **Background Session Memory**: Capture the workspace, consumer and admission when scheduling extraction. Keep it separate from turn cancellation, but cancel it on workspace revocation; a later native-node switch or new epoch cannot lend it fresh authority.
- **Workspace Token Estimates**: Reuse an already initialized `cl100k_base` encoder; otherwise use the existing conservative UTF-8 byte estimate. Do not initialize or download tokenizers on the workspace control loop. Disk-cached but unloaded vocabulary still uses the fallback. Host loading and provider-reported usage retain their existing behavior.
- **Hook Results**: Matching another hook retains accumulated results unless its output explicitly replaces a field. HTTP hook failures close their response bodies before returning diagnostics.
- **Usage Accounting**: `core/usage_collector.py` binds an owner (a session's `UsageTracker`; `session_usage_tracker` keeps one live tracker per saved session per process) and an operation kind. Model wrappers and `llm_completion` resolve it when a call starts and commit one `RequestUsageRecord` per call, so a late completion never lands in another session; calls without an owner record nothing. Scheduler turns bind `usage_scope(MAIN, agent_run=True)`; managed children and hook agents bind their own run (`subagent`, `hook`) for the same owner, so the parent's flush never adds them again, and the SDK aggregate is normalized only when a run observed nothing. Slash commands and shutdown jobs bind through `scheduler_usage_scope`, as do `@agent-` mentions (`subagent`) and the session flow's hook dispatches for the live session (`hook`: SessionStart, UserPromptSubmit, FileChanged, InstructionsLoaded, StopFailure, SessionEnd). A due session memory extraction runs in the background after the turn's flush, at most one per session and outside the turn's cancellation; retiring the session waits a bounded time for it, then cancels it. Accounting is v2: exactly one record per model request, with non-overlapping uncached input, cache read, cache write (by TTL) and output, priced with that request's model; the SDK run aggregate is only a marked fallback. Each record's cost is complete, partial or unavailable, and the session's `cost_completeness` (complete, partial, unknown) keeps a partial total a labelled known subtotal. Missing usage is recorded as missing and never billed from estimates, including LiteLLM's local stand-in counts; OAuth/subscription usage is never priced. Snapshots are schema v2, saved atomically, and an unreadable or unknown version is never overwritten; totals do not shrink when request diagnostics rotate.
- **Compaction Safety**: Empty, analysis-only or malformed summary output must fail before history replacement. Preserve instruction items, recent multimodal messages and complete trailing tool pairs; unfinished tool items stay in summary source. Recognize both Responses and Chat content blocks. An already-compacted no-op keeps original item shapes and does not count pinned system/developer instructions against the recent-conversation budget. With a confirmed first-turn layout, the project Context block is pinned: kept verbatim as the new first user item, never summarized or re-read from disk, ahead of the summary. If the kept instructions and that block exceed the pinned budget, compaction is refused and history stays unchanged; they are never dropped. When compaction uses the main model and history caching is effective, the summary is a same-prefix side job that appends one instruction to the last main request's snapshot and must return a complete, strict `<summary>` without tool calls; if the side job does not apply it falls back to the flattened request, and an invalid side-job summary gets exactly one flat retry.
- **Hybrid Truncation (D1)**: A tool output is shaped once. Where the route reads history at the cached price (`storage_policy.history_caching_effective`), later turns replay the bytes the model saw, so `add_items` stores outputs as sent and a smaller explicit `KODER_MICRO_COMPACT_MAX_CHARS` applies at creation. Elsewhere, save-time micro-truncation stays. `KODER_MICRO_COMPACT=0/false/no/off` disables both. See File Read Ownership for read-state consequences.
- **File Read Ownership**: Managed file tools use the actual `EnhancedSQLiteSession.file_read_state`, never another session's or the legacy unscoped cache. Capture this state before file side effects; detached, retired or closed managed bindings cannot borrow unscoped read evidence. A read truncated at creation, by `read_file`'s token cap or the tool-output character cap, is recorded as partial; never rely on later micro-truncation to invalidate it. Session replacement, clear/pop, micro-truncation and close invalidate only their owner's state; micro-truncation is idempotent, so re-writing already truncated output changes nothing. Save-time micro-truncation, with the invalidation it causes, runs only where history caching is not effective (`harness/memory/storage_policy.py`); where it is, `add_items` stores tool outputs as sent, and an explicit smaller `KODER_MICRO_COMPACT_MAX_CHARS` applies at creation instead: compat head/tail for text (JSON keeps the tool-output cap), a character cut after the MCP token cap. `read_file`'s partial check follows that effective cap. Exact replacement invalidates after commit wins; failed atomic replacement retains the original evidence.
- **SQLite Ownership**: Session metadata and legacy MCP migration use `utils/sqlite_connections.py` to retain connection ownership through failed opening and repeated cancellation. Close and join the SQLite worker before returning; raw `async with aiosqlite.connect(...)` does not cover failed-opening cleanup. GoalStore reuses the same close helper for its cached connection.
- **First-turn Layout**: The first user message is one standard SDK message with no custom fields. `koder_prompt_layouts` records its block kinds by digest and applies only while it describes the session's first stored user item exactly; missing, corrupt or mismatched rows read as legacy with a local diagnostic, never as guessed blocks. Display, titles and memory extraction use the entry's prepared task or `task_view()`; only a first turn that arrives without one keeps the legacy `User request:` split for its title and recall query. Replacements that change the first turn update the row in the same transaction (compaction rewrites it to describe the pinned Context item); clear deletes it; forks copy it only with the matching first input. Reads never create the table.
- **Metadata Schema**: Session metadata reads/writes and listing share `core/session.py`'s schema helper. Already-current schemas use a read-only fast path; migration rechecks columns after `BEGIN IMMEDIATE` and commits the upgrade atomically. Do not reintroduce separate check-then-ALTER paths that race concurrent openers.

#### Terminal UI and output

- **Presentation State**: `ui/contracts.py` and `ui/state.py` separate semantic sections, draft/interaction state, and history commits. Revisions and UI epochs reject stale ownership; an omitted source ID cannot erase an established identity. A display commit is not tool execution or provider delivery acknowledgement.
- **Persistent Terminal Host**: `ui/host.py` owns interactive input, history writes, response buffers and retirement. It is the only interactive renderer; non-TTY, headless and `TERM=dumb` runs stay plain and never mount it. Source sections enter `ui/adapters.py` before formatting, and only the ordered Host frontier acknowledges native-history writes. Recheck modal state and the current frontier inside the actual scheduled writer. Detail cursor and viewport positions stay within current content bounds; repeated edge scrolling cannot accumulate overshoot across reversal, resize or content shrink. Projection errors degrade presentation without changing successful execution accounting. Never add a second final printer for a `PresentationOwnedText` command result.
- **Owned Questionnaires**: The registered `ask_user_question` tool is asynchronous and captures a task-local `InputPort` for the whole questionnaire. It never falls back to `input()`, an executor-backed reader, or a test-injected reader. Headless and detached work mask inherited input capability without retiring the live parent's port. Cancelled or exhausted questions return no partial or fabricated default answers.
- **Early Terminal Startup**: `ui/startup.py` mounts the real editor for eligible fresh interactive sessions before heavy imports. Adoption is not runtime readiness: preserve the same Buffer/queue, keep backend setup on its owning task, and cancel/join preparation if terminal ownership ends. Pre-ready validation failures retain the editor but cannot dispatch input. Startup notices use the owned output port; compatibility text is bounded and literal through `ui/output.py`, never another ANSI writer. Optional update checks must not block the input event loop.
- **Queued Input Ownership**: Each scheduler copies its FunctionTools before attaching an immutable queue binding. Claims and editor takes compete in `core/queued_input.py`; local tool-result attachment is not provider delivery. Immutable operation batches deliver terminal transitions to the Host; the bounded recent-event ring is diagnostic history, never a lossless transport. Next cancellation retains unclaimed entries for explicit retrieval, and session rotation transfers only unclaimed drafts, never uncertain/claimed delivery.
- **Prompt Suggestions**: Preserve the actual result type through the prompt layer and suggestion engine. Shell output uses a conservative, bounded explicit-error heuristic, not assistant prose or user-intent heuristics; ordinary metadata and successful output must not suggest unrelated build/test/read actions. A suggested fix is not execution-status classification.
- **UI Hot Paths**: `ui/completion.py` owns one completion worker and latest-pending query; `ui/chrome.py` provides event-driven off-loop snapshots. Paint callbacks read snapshots, not files or subprocesses. Close joins workers; UI owner/focus/draft generations reject late publication. Tool/detail previews and `ui/render_cache.py` have explicit limits; omitted content is labelled.
- **Usage Display**: The status line, `/usage` (`/cost`), exit summary, status-command JSON and print/stream-json usage render `UsageTracker.summary()` through the display helpers in `core/usage_tracker.py`. The cache hit rate is `Σ cache_read / Σ input_total` over requests with known cache details, shown with its request coverage and hidden (JSON `null`) until known; requests without details lower coverage but are never misses. Input with no reported split shows as unclassified, and cache writes outside TTL buckets as legacy, never as zero in a split. A partial cost is a labelled known subtotal (`~$0.14+`); an unknown cost is never shown as `$0`. Usage JSON fields stay additive; the status-command `current_usage` input fields sum to the request's total input, a basis marked by `usage_schema_version`, and print/stream-json usage marks its request-level `input_tokens`/`cost_usd` basis with `usage_schema_version: 2`.
- **Structured Print Output**: JSON/JSONL stdout belongs to the protocol writer. Human startup/compaction diagnostics use stderr, and task-local `core/display_context.py` console policy suppresses display hooks without removing permission or lifecycle hooks. Quiet output preserves SDK streaming, cancellation ownership, usage and failed-turn status. A broken protocol writer must not trigger another attempt to write an error event.
- **Terminal Text Safety**: `ui/segments.py` converts Rich segments directly to inert prompt-toolkit fragments. Keep strings literal, preserve symbolic ANSI colors, and exclude control segments, raw control sequences, hyperlink metadata, and `ZeroWidthEscape`; do not serialize untrusted content to ANSI and parse it back.
- **Paint-frame Ownership**: `ui/window.py` adapts only matching upstream copy methods on next-owned Window instances, releasing the recursive closure that retains old Screens. Preserve the upstream source guard, BSD notice, cell/cursor parity tests and safe fallback. Do not globally patch prompt-toolkit or disable/freeze garbage collection to meet a UI timing budget.
- **Renderer Provenance**: TUI scenario launches require an actual first-frame receipt from `ui/selection.py`, with a fresh run nonce and matching requested/effective renderer and interpreter. A visible prompt alone is not proof of a new host; the receipt must report `effective_renderer` `next`.

#### Web

- **One Runtime, Another Frontend**: `koder web` adds no second agent or tool path. A session worker (`web/worker/`) runs `run_harness_session_flow` with a frontend bound through `ui/frontend.py`; `WebPrompt`/`WebHost` implement the surface the flow uses on `InteractivePrompt` and `ui/host.py`. Scheduling, tools, permissions, hooks and persistence stay with their owners. A frontend change must not add a capability the terminal lacks (for example a way to set the permission mode); controls send the same slash commands.
- **Host Contract Parity**: `WebHost` mirrors the terminal host's input contract: idle submit, steer while running, queue settlement (send after a normal end, hold after an interrupt unless it asked to send), `run_operation` cancellation raising `TerminalOperationCancelledError`, the interrupt ladder (dismiss an open request first; deny a foreground child's request and interrupt its parent), and one decision record per answered approval. Human input arrives only through the task-local `InputPort`; an unanswerable or faulty request is a denial.
- **Process Per Session**: The runtime keeps process-wide state (`os.chdir`, model environment, the active checkpoint session), so the gateway (`web/supervisor.py`) starts one worker process per live session and never hosts two sessions in one process. The worker's protocol uses private duplicates of stdin/stdout (`web/worker/channel.py`); the public descriptors point at the null device and the worker log. A process that presents through a frontend calls `ui.frontend.claim_process()`, which also sends MCP stdio children's stderr to their log files.
- **Wire Protocol**: `web/protocol.py` documents the line-delimited JSON messages. The worker does not number events; the supervisor reduces them into a snapshot and assigns `seq`, so a browser joins or resumes with a snapshot plus the events after it. Block order follows `after` within a turn, and records made while a turn ran (a decision, a steer message) precede what the turn shows next. Change the reducer in `web/supervisor.py` and `webui/src/core/store.ts` together.
- **Gateway Trust**: Everything under `/api` requires the launch token (cookie or bearer). A loopback server answers only to loopback host names; unsafe methods and the event socket must come from the server's own origin. The token link may redirect only to a known client route. `/api/cli` runs `koder` subcommands only and refuses forms that need a terminal. Management APIs live as auto-discovered modules under `koder_agent/web/api/` (`register(routes)` and optional `setup(app)`), masking secrets at the gateway boundary and reusing CLI service layers.
- **Session Presence Lock**: `harness/session_presence.py` ensures at most one live Koder process (terminal, headless, or web worker) drives a session at a time via PID-verified claims under `~/.koder/presence/` (override with `KODER_SESSION_TAKEOVER=1`). `web/server.py` surfaces held sessions read-only with HTTP 409 on write/spawn attempts.
- **Built Client**: `webui/` builds into `koder_agent/web/static/`, which is tracked and shipped in the wheel; `tests/web/test_static.py` fails when `index.html` references a missing asset. Avoid directory names the wheel verifier forbids (`dist`, `build`, `tests`, `tokens`, `profile`).

#### Shell permissions

- **Persistent Sandbox Ownership**: `harness/sandbox/sessions.py` owns SDK context entry/exit and provider deletion in one task. Runner calls borrow that session; they do not close it after a turn. A failed context exit retains the resource for recovery. Main, streaming and child run bindings inject that session through `sdk_binding.py`. Explicit manual shell commands and `executionMode: shell` retain the command-scoped adapter. Remote permission rules and host export authority must remain separate.
- **Sandbox Model Admission**: Main and stream-json turns check the active workspace's model gate before first-turn memory retrieval or title generation. A deferred first turn must not reserve a title task; title generation checks readiness again when its task starts. Host mode and ready workspaces retain their existing behavior.
- **Workspace Input Refresh**: `/sandbox import <paths>` accepts explicitly selected files or directory trees at a controlled quiescent point. Compare the saved baseline, current host input and workspace copy; preserve workspace edits and record conflicts. Directory discovery is bounded and does not follow symlinks; remove only empty directories with `rmdir`. Saved manifests and applied receipts establish directory history. Missing history cannot justify deletion. Unknown writes require reconciliation, never automatic replay.
- **Capability Package Refresh**: `/sandbox import --package <ids>` refreshes selected materialized local packages through the same quiescent lifecycle. `--package --status`, `--package --continue <batch>` and `--package --reconcile <batch>` inspect or continue saved receipts. Preserve workspace edits, source bindings, cumulative input usage and the original deadline. Refresh Skill content and MCP schemas on the existing Agent; existing Skill invocation policies remain fixed, and new definitions require approval from the applied host candidate. Custom protected paths and tool denials still apply to control writes. Packages requiring preparation retain candidates for explicit `/sandbox setup --package <ids> --batch <id>`. Missing or non-directory roots retain their manifest and pending MCP state; explicit refresh can repair them while required MCP still blocks models. Root recovery matches recorded intent versions, and package recovery never clears OAuth pending.
- **Workspace Maintenance**: `/sandbox setup [--timeout <seconds>] -- <command> [args...]` requires explicit approval and an existing workspace. Stop the old process domain, execute under the same plan's SETUP rules, then reseal before restoring consumers. Preserve workspace edits and the absolute deadline; failures stay locked and never replay automatically. `--status` reports the latest operation and pending OAuth binds. Replacement seals package outputs before checkpointing, then restores only current workspace bytes; installer steps never replay. Retained children keep their identity and bounded leases while switching parent control. Explicit stop and cancellation block replacement publication. Settings changes use `--reload`; a transport or proxy-route change rebuilds under the new constraints before fetch/setup, rebinding only unstarted preparation.
- **Managed SETUP Fetch**: `/sandbox setup --list` and `--step N` select an existing bootstrap step. Initial preparation and maintenance use the same bounded download, input budget and `ContentLedger.fetches` receipts. Preserve conflicting workspace files, persist accounting before publication, and lock uncertain writes without replay. A fetch receipt is not an OS process exit code or a host export.
- **Package Preparation**: `/sandbox setup --package <ids> --batch <id>` selects frozen local candidates under the existing plan. `prepare_inputs` runs after confirmed quiescence; `complete_setup` runs after the installation domain stops. Keep W preimages and distinct source/input/output revisions; pending preparation cannot grant model access. Native environment descriptors are recorded and checked again on recovery. Skill/MCP readiness remains a separate final gate.
- **Git Candidates**: The same maintenance entry can fetch declared Git revisions into detached candidates under SETUP. Charge the canonical source once, record all affected views, and preserve active packages, indexes and workspace edits. Candidate acquisition and workspace application are separate outcomes; unresolved fetch accounting cannot restore as zero usage.
- **Git Application**: `--package --continue <batch>` compares the frozen candidate with every declared package view and writable manifest target. Conflicts preserve both versions; confirmed writes share the candidate budget and publish one source revision before restarting Skill/MCP consumers. Interrupted writes require reconciliation. For setup recipes, `/sandbox setup --package <id> --batch <batch>` approves all affected views and runs their declared recipes; preparation stays incomplete until outputs are sealed.
- **Workspace Reload**: `/sandbox setup --reload` approves network, credential scopes, bootstrap definitions, existing package recipes, source changes and same-backend transport changes. Only an explicit `--step N` runs a bootstrap step, using the new list. Changed package recipes prepare current W. Git sources fetch in SETUP, then stop before B/H/W application; local export bindings stay pinned. Preserve work/budget/deadlines, raw versus MCP-bound plan digests, separate credential approval and explicit Vault rebinds. Capability additions and rebinding use frozen inputs; removal retains workspace files and retires consumers. Active descendants quiesce and retire credentials. Unchanged child settings regain the parent intersection; changed child settings remain locked for an explicit node reload. Backend changes remain separate operations; transport/proxy-route changes use a pre-SETUP rebuild. Explicit proxy routes bind only the configured interface, require TLS, and must pass the guest challenge.
- **Host MCP File Bridge**: `/sandbox bridge` uses host-code adapters selected by `execution.file_adapters`. Bind the current published facade and exact source/receiver/parameters; run target permissions and hooks on transformed arguments once. Freeze results before return transfer, keep call/transfer/cleanup receipts separate, and never replay unknown effects. Operator calls retain hooks without creating SDK pending-call journal entries. Private host copies are cooperative; server roots are not expanded.
- **Backend Control Contract**: `sandbox/backend_control.py` defines the existing v1 control interface and optional proxy, SETUP replacement, and workspace stdio capabilities. Provider recovery metadata and replacement options belong in their adapters. `SandboxWorkspace` remains the compute owner; a protocol match does not prove backend enforcement or native expiry.
- **Closed Generation Ownership**: `SandboxControlRuntime` retains active controls and pending cleanup separately from closed value summaries. Retire live references only after resource deletion, consumer shutdown, and control persistence are confirmed. Saved allocation cleanup must notify the matching runtime/session/node/generation. A retired generation cannot register again, and cleanup must not replay its workload.
- **Agent Sandbox Configuration**: `AgentDefinition.sandbox` supplies trusted per-agent settings; plugin definitions cannot supply this authority. Keep execution origin separate from settings origin. Worktree settings precede the original project's fallback, agent overrides precede project defaults, and managed settings remain authoritative. Persist the source directory and policy digest, not raw override credentials. Session restore reloads definitions from that source while keeping file execution in the recorded worktree. Lightweight profile lookup must not initialize compute or load the SDK recovery machinery in ordinary host mode.
- **Workspace File Authority**: `harness/sandbox/manifest.py` freezes authorized local inputs into private staging, preserving binary content and executable modes. `workspace_io.py` uses remote bytes for read evidence and checkpoints. Host export has a separate authorization callback and rejects a changed host preimage. Remote checkpoints must never use the host `restore_to` path; shared read-state invalidation clears both host and workspace evidence.
- **Workspace Recovery**: `recovery.py` binds saved compute state to the conversation, origin and policy. Resuming keeps original host export baselines and rebuilds temporary inputs from current authority. Copy a selected snapshot before resuming so later close cannot overwrite that source. `snapshots.py` owns local/S3 snapshot inputs and storage clients; cancellation must close a late-acquired stream or client. Unsettled records require explicit recovery, and unavailable snapshots cannot silently become fresh workspaces.
- **Paused Sandbox Runs**: `run_state.py` persists the SDK's public RunState representation, scoped approval IDs, conversation/MCP configuration digests and file-read evidence. SDK state and injected compute state remain separate; do not forge SDK private sandbox fields. Claim a continuation before executing it and never replay an unsettled claim. Current denials and saved plan/tool limits remain effective. Resume bypasses ordinary dangling-tool repair and history compaction; provider-request preflight still runs. Paused turns and children must not be reported as completed work.
- **Native Agent Graphs**: `agents/native_graph.py` resolves trusted `handoffs` and `agentTools` definitions into `sandbox/composition.py`. A handoff group shares conversation history. Each native tool branch owns separate agent instances, history, todo state and compute. The scheduler keeps the graph's parent checkpoint and adopts its final agent for later turns. Keep model calls, tools, guardrails and lifecycle hooks inside their node's execution and permission scopes. Preserve the SDK's `Agent.as_tool()` object and metadata, and inject task-owned sessions through public `SandboxRunConfig.session`. Configuration digests bind definitions and source authority. `sandbox/native_commands.py` routes approvals to the parent and artifact operations to a selected node. Graph generations retain old snapshots and worktrees after `/sandbox fresh`.
- **Sandbox Skills**: `sandbox/skills.py` owns SDK source materialization, workspace resource paths and the immutable invocation-policy catalog. Preserve Koder tool restrictions and activation barriers across RunState recovery. Inherited hooks use their trusted host source; sandbox definitions cannot supply host hooks. Lazy package publication and Git scratch cleanup must finish before resources are exposed or the workspace is closed.
- **Sandbox Memory**: `sandbox/memory.py` reuses SDK memory schemas, prompts, rollout formats and storage with Koder-owned phase agents. Keep model/tool calls behind the same provider and permission routing, preserve execution identity, and charge memory usage to its session. Settle generation or checkpoint its paused stage before releasing compute. Failed generation retains pending records and requires explicit retry. Capture paused RunState before leaving the skill run scope; capture cancelled streams only after their SDK persistence task settles.
- **Memory Phase Ownership**: Each generation workflow checkpoints its stage and uses a separate SDK SQLite history and PendingSandboxRun. The runtime's approval scope selects the active workflow; never replace the main `pending_run` to resume memory. Claim exact tool approvals before execution, retain completed extraction/consolidation, and prevent replay of unsettled continuations. Snapshot recovery discards both kinds of workflow. A paused generation can receive newer main-turn records; acknowledge only the rollout content version it actually processed.
- **SDK Compaction Ownership**: `sandbox/compaction.py` supplies the SDK sampling policy and a public final-model-input filter. The filter sees same-run generated compaction items, preserves project/plan pins and retains raw session history. Disable the local automatic summarizer in this mode; explicit `/compact` uses the source archive and refuses held main RunState. Observe new markers before tool execution to invalidate old reads without invalidating reads made later in that response. Persist observed marker identities for approval recovery, and preserve compaction items during session repair.
- **Shell Executable Identity**: Positive readonly/allow decisions preserve explicit executable paths; `./ls` is not trusted merely because its basename is `ls`. Path-qualified runners are not transparently unwrapped for allow matching. Deny and hazard checks retain a separate conservative basename projection. Never reuse that deny projection to grant execution, or infer an allow from failed parsing/unresolved normalization.
- **Shell Runner Projection**: `harness/permissions/shell_runners.py` recognizes only known argument-preserving wrapper forms for automatic read/allow decisions. Unknown flags, environment edits, `xargs`, `nohup`, and session-detaching wrappers do not inherit inner-command trust. Rule serialization preserves word boundaries; deny-only projections may conservatively recognize paths and assignments but never grant an allow.
- **Shell Segment Identity**: `harness/permissions/shell_segments.py` supplies the shared literal segment parser for classification, matching and saved-prefix derivation. Keep original quote spelling separate from decoded argv, consume only actual redirection operands, and treat `#` inside a word as literal. Saved rules retain the approved executable path; unsupported syntax stays approval-gated.

#### Agents, tasks and channels

- **Team Tool Ownership**: `harness/agents/teams/tool_runtime.py` retains leader selections per actual main Session on the owning AgentService. Public team tools and interactive commands share the in-process runner; an idle teammate is still live work. Close its consumer before releasing the service. Generation-scoped TeamService handles prevent stale leader tools from acting on a deleted-and-recreated team.
- **Fork Context**: `harness/agents/runtime_context.py` binds the actual Session during a managed turn. `agent_tool(context="fork")` reads that parent instead of guessing a session ID/database, filters incomplete tool pairs, and rejects unavailable/retired parents. Detached agent tasks do not retain a live parent Session binding; each agent execution owns and closes its own Session. `tools/fork_agent.py` shares the parent's request prefix only for the unchanged built-in general-purpose profile, with no model, isolation, mode or team override, in the parent's cwd, where history caching is effective and the parent's latest snapshot still continues its history. It freezes that snapshot's instructions, tool schemas and order, wire settings and cache key at spawn; the child's first request sends the snapshot's input as sent, then one fork directive. The child binds its own tool implementations and MCP connections and must reproduce the exact schemas, or it falls back. `agent_tool` and `task_delegate` stay in the shared schema but are denied when called. Every other fork, and every resumed fork, keeps the existing construction: its definition's prompt and tools without the spawning tools, and a copy of the parent's items in their original order (system items are not moved). Why a fork does not share is logged at debug level.
- **Delegated Task Context**: `tools/task.py` gives every fresh `task_delegate` child its own in-memory `EnhancedSQLiteSession`, binds that same object for Koder tools and the SDK, and closes it through owned cleanup. Siblings and the parent must not share file-read evidence or read-before-edit prerequisites. Do not replace this boundary by clearing the parent's cache, binding `None`, or passing an SDK Session without the matching runtime scope.
- **Managed Session Takeover**: Foreground schedulers reuse `AgentService._reserve_run` when opening a managed child session. The lease lasts through workspace cleanup and session retirement. Claim the replacement before committing a session switch, preserve definition/source/worktree identity and plan restrictions, and publish each foreground outcome through the original record's execution identity. Keep undelivered mailbox messages queued. The agent service closes after foreground leases are released; it must not cancel an untracked foreground turn as though it were a background task.
- **Channel Ownership**: Each managed `HarnessRuntime.run()` owns its channel policy and MCP notification handler. Admission retains that owner's policy across reader tasks, and runtime exit revokes it. A downstream turn cancellation does not retire the session's consumer; session shutdown cancels and joins it. Direct unscoped helper calls retain the legacy default context; this is not a guarantee that all other process-global runtime state is isolated.
- **Channel Inbox**: `harness/channels/inbox.py` stages bounded payloads in a private per-runtime directory and retains only entry descriptors in memory. Admission must not wait for model consumption on the MCP receive path. Reject overload explicitly; preserve unfinished files without automatic replay. Stop admission and join the consumer before finalizing the inbox. A scheduler-reported failure or cancellation is not successful delivery.

### Tool Categories

| Category | Tools |
|----------|-------|
| File | `read_file`, `write_file`, `append_file`, `edit_file`, `list_directory`, `notebook_edit` |
| Search | `glob_search`, `grep_search`, `code_intelligence` |
| Shell | `run_shell`, `shell_output`, `shell_kill`, `git_command`, `run_powershell` (Windows) |
| Sandbox workspace | `exec_command`, `write_stdin`, `apply_patch`, `view_image`, optional `preview_url`, plus workspace-bound `read_file` and `list_directory` (registered by `get_all_tools` for the owning runtime) |
| Web | `web_search`, `web_fetch` |
| Task | `task_delegate`, `task_create`, `task_update`, `task_get`, `task_list`, `task_output`, `task_stop` |
| Todo | `todo_read`, `todo_write` |
| Skills | `get_skill` (loads bundled, project, and user skills; workspace mode also supports explicit SDK, local and Git packages) |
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
- `KODER_SMALL_MODEL` — Small/cheap model for auxiliary LLM calls (title generation, compaction, session memory and AutoDream extraction).
- `KODER_PROMPT_CACHE_MODE` — Overrides `model.prompt_cache.mode` (`auto`, `passthrough`, `prefix_only`); set-but-empty still wins, invalid values fail before I/O.
- `KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL` — Overrides `model.prompt_cache.endpoint_protocol` (`unknown`, `anthropic_blocks`, `openai_key_only`, `openai_breakpoints`, `implicit_prefix`) for the configured base URL.
- `KODER_MICRO_COMPACT` — Tool-output micro-truncation, on unless `0`/`false`/`no`/`off`.
- `KODER_MICRO_COMPACT_MAX_CHARS` — Positive per-output character limit for micro-truncation (default 20000).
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
- First-turn prompt layouts (`koder_prompt_layouts`: block kinds and digests, no content)
- MCP server configurations
- Goal state (one active goal per session)

### Project Context

`harness/instructions.py` loads the working-directory `AGENTS.md`, then
`~/.koder/AGENTS.md`, `~/.agents/AGENTS.md`, `.koder/AGENTS.md`, and
`.agents/AGENTS.md`. Missing paths are skipped, symlinks are followed, and
duplicate real files are read once. `InstructionsLoaded` can block each source.
The shared session dispatcher gives an empty session's first user message this
context as its own leading block (`harness/prompt_context.py`), not the system
prompt: the Context block, then any recalled memories, then the task's own
blocks. Resumed history and bare mode get no Context block. The `@` mention
system supports referencing files and directories inside the user's request.

### Skills System

Primary skills are loaded from these sources:

1. **Bundled** — `koder_agent/harness/skills/bundled_skills/` (11 built-in skills)
2. **Project** — `.koder/skills/` (project-specific skills)
3. **User** — `~/.koder/skills/` (user-level skills)

Configured directories, additional workspaces and plugins keep their existing
precedence. Shared `~/.agents/skills/` and project `.agents/skills/` are fallback
sources only; existing names win, and shared project names beat shared global
names. `utils/definition_files.py` provides cycle-safe linked-directory
traversal for skills and agent definitions. Skill discovery and cache signatures
use the same paths, including resolved link targets.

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
