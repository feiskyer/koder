# AGENTS.md

Koder is a terminal AI coding assistant built on `openai-agents` and LiteLLM.
`CLAUDE.md` includes this file; keep shared project guidance here.

## Development and validation

```bash
uv sync
uv run koder                              # Interactive mode
uv run koder -p "Your prompt"             # Print mode
uv run ruff format
uv run ruff check --fix
bash scripts/test.sh -q                   # Unit and non-E2E integration tests
bash scripts/test.sh --test tests/core -q  # Focused tests; --test is repeatable
npm --prefix webui install                # Install web client dependencies
npm --prefix webui run build              # Type-check and rebuild koder_agent/web/static/
```

Use `uv run` for Python commands and Ruff for formatting/linting, not Black.
After code changes, run the Ruff commands above and fix remaining errors.
Tests mirror source directories: `koder_agent/harness/memory/` maps to
`tests/harness/memory/`.

The primary test entrypoint is `bash scripts/test.sh`, without a preceding
`uv run`. It resolves the installed `koder` interpreter and checks dependency
parity before collection. Do not substitute the checkout's historical
`uv.lock` environment. Select another install with `--runtime-python`.
`--runtime-report` and `--junitxml` preserve evidence outside disposable state.

The runner uses temporary HOME/XDG state and blocks accidental Python access
to real profiles and remote services; it is not an OS sandbox. Direct pytest
lacks those guards. Local isolated tests and Ruff are pre-authorized: run them,
fix failures caused by the change, and rerun affected checks without asking.
See [test isolation details](CONTRIBUTING.md#isolated-test-validation) when
changing the runner or diagnosing isolation failures.

For TUI behavior, use the real scenario flow in
`tests/e2e/tui_feature_scenarios.json`; manifest checks alone do not prove it.
Use the installed runtime, isolated HOME, a private tmux socket, and synthetic
providers. Pin `UV_PYTHON`/`UV_PROJECT_ENVIRONMENT` to prevent child CLI drift.
These isolated scenarios are also pre-authorized. Commands and evidence rules
are in [TUI validation](CONTRIBUTING.md#tui-validation-evidence).

After completing and verifying a bounded implementation or fix batch, make a
concise local conventional commit. Do not push, publish, or bump versions
unless explicitly requested.

## Code ownership

- `cli.py` parses requests; `harness/runtime.py` and `harness/session_flow.py`
  wire services and sessions; `core/scheduler.py` drives agent turns.
- `agentic/agent.py` creates agents and routes providers. `auth/` owns OAuth;
  `mcp/` owns transports, authorization, and connections.
- `tools/` exposes SDK-facing tools; execution belongs in the owning
  `harness/` or `core/` service. `ui/host.py` owns interactive rendering;
  non-TTY/headless output stays plain.
- `web/` serves `koder web`: a gateway plus one session worker per live
  session that runs the same session flow behind `ui/frontend.py`. The
  client's source is `webui/`; its build in `web/static/` is tracked. See
  [web client validation](CONTRIBUTING.md#web-client).
- `version.py` resolves versions without importing LiteLLM. Model consumers
  initialize the SDK through `litellm_cost_map.get_litellm()`.

## Read the matching reference when needed

[Development reference](docs/agent-reference.md) holds the detailed architecture,
CLI, configuration, and tool maps. Read only the relevant sections. Its subsystem
invariants are required when changing their owning code:

- [Auth and providers](docs/agent-reference.md#auth-and-providers)
- [MCP](docs/agent-reference.md#mcp)
- [Hooks, memory, and sessions](docs/agent-reference.md#hooks-memory-and-sessions)
- [Terminal UI and output](docs/agent-reference.md#terminal-ui-and-output)
- [Web](docs/agent-reference.md#web)
- [Shell permissions](docs/agent-reference.md#shell-permissions)
- [Agents, tasks, and channels](docs/agent-reference.md#agents-tasks-and-channels)

For packaging, use [wheel validation](CONTRIBUTING.md#wheel-validation), including
`scripts/verify_wheel.py`; a static wheel check is not a runtime test.

## Extending interfaces

- New tools: register in `koder_agent/tools/__init__.py:get_all_tools()` and update
  the [tool table](docs/agent-reference.md#tool-categories).
- CLI changes: update `koder_agent/cli.py`; add new subcommands to
  `koder_agent/harness/cli/entrypoint.py:SUBCOMMANDS` and the
  [CLI overview](docs/agent-reference.md#cli-subcommands).
- Hook events: update `koder_agent/harness/hooks/runtime.py:HOOK_EVENTS` and the
  Hooks System entry in the [design patterns](docs/agent-reference.md#key-design-patterns).
- Bundled skills live in `koder_agent/harness/skills/bundled_skills/`. Keep
  descriptions specific, place conditional details in linked references, and
  preserve invocation policy. Use Koder's loader tests for its flat Markdown
  format; Codex's folder-based `SKILL.md` layout is a different contract.
