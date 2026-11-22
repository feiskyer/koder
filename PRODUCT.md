# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React + TypeScript + Vite for the browser client (user's choice). Source lives in `webui/`; the built assets are committed under `koder_agent/web/static/` and ship inside the Python wheel, so running `koder web` needs no Node toolchain. The server side is Python (`aiohttp`, already a runtime dependency) inside the existing `koder_agent` package.

## Users

Developers who already run Koder as a terminal coding agent. They sit at their own machine with an editor, a terminal, and a browser side by side; the Koder tab stays open for hours while agents work. Attention is intermittent: glance to see progress, approve or deny an action, steer a running turn, then read a long diff or command output closely.

Primary scene (confirmed): local use on the developer's own machine, bound to loopback. Secondary scene (confirmed): optional remote access to a dev box from a laptop or phone, with an explicit `--host` and a token; narrow screens must work but are not the first priority.

## Product Purpose

Koder Web is the browser surface of the Koder runtime. It lets a developer start, resume, and supervise coding-agent sessions across projects: read what the agent did (commands, file edits, reasoning, sub-agents, plans), approve or deny risky actions, answer its questions, queue or steer input while it works, and manage models, permissions, MCP servers, plugins, skills, agents, hooks, memory, and schedules.

Success means everything the CLI can do is available in the browser, on the same configuration and sessions, with nothing to migrate: a session started in the terminal appears in the browser and the other way round.

## Positioning

The browser client is not a separate product or a hosted service. Each live session is a real Koder runtime process (the same session flow the terminal UI drives), so hooks, channels, scheduled loops, MCP, skills, sub-agents, teams, compaction, and permissions behave identically. State stays local under `~/.koder` and the project's `.koder/`; model requests go only to the provider the user configured.

## Operating Context

- Launched with `koder web` from a project directory; that directory is the default project for new sessions.
- Sessions are grouped by project (working directory). Several sessions can run at once, in different projects.
- The same slash commands, `@` mentions, and `!` shell mode as the terminal.
- Approvals use the same four answers as the terminal (once, this session, always, deny) and write the same permission rules.
- Settings pages read and write the same files as `koder config`, `koder mcp`, `koder plugin`, `koder auth`, and the `.koder/settings*.json` hierarchy.

## Capabilities and Constraints

- Interface copy ships in English and Simplified Chinese (confirmed), following the browser language with a manual switch. Text produced by the runtime (slash-command output, tool output, model output) is shown as produced.
- Light and dark themes, sharing the CLI's `adaptive | dark | light` theme setting.
- Loopback by default; launch token exchanged for an HttpOnly cookie; Host and Origin checks on every request.
- Terminal-only features (vim input mode, tmux teammate panes, shell completion scripts) keep their commands and shared settings but have no browser equivalent.
- Undecided: voice dictation in the browser; an embedded terminal panel.

## Brand Commitments

- Name: Koder. The mark is a cinnabar seal with a K cut out of it; the logotype is the mark followed by `oder` in Commit Mono Bold. The files are in `docs/assets/`; the construction and the palette are in `DESIGN.md`.
- The owner's bar, in their words: the interface must avoid looking AI-generated ("避免AI味") and should be the most beautiful and elegant agent web client, one people like on sight.

## Evidence on Hand

- Real runtime output: tool names, command output, diffs, usage and cost figures, session history from `~/.koder/koder.db`.
- A deterministic fake model provider (`scripts/fake_openai_chat_server.py`) for demonstrations and tests.
- No screenshots, testimonials, benchmarks, or customer names exist; none may be invented.

## Product Principles

1. One runtime, two surfaces: the browser never forks behavior from the terminal.
2. The developer stays in charge: every risky action is visible before it runs, and every answer is one keystroke away.
3. Evidence over summary: show the actual command, diff, and output; summaries are a way in, never a replacement.
4. Local and inspectable: nothing leaves the machine except the model request the user configured.
5. Quiet while idle, precise while working: the interface recedes until there is something to read or decide.

## Accessibility & Inclusion

Keyboard-complete operation (the audience lives on the keyboard), WCAG AA contrast in both themes, visible focus, `prefers-reduced-motion` respected, and correct mixed Latin and CJK typography.
