# Web

`koder web` serves a browser client for the Koder on this machine. It is the
same runtime as the terminal: the same configuration, sessions, permissions,
hooks, skills, plugins and MCP servers, read from the same `~/.koder` and
project `.koder` files. A session started in the terminal can be continued in
the browser and the other way round.

```bash
koder web                 # start, print the sign-in link and open the browser
koder web --no-open       # print the link only
koder web --port 8080     # listen on a chosen port (default 7654, or a free one)
```

Run it from a project directory; that directory is the default project for new
sessions. Stop it with `Ctrl+C`, which also stops the sessions it is running.

## What it does

| In the terminal | In the browser |
|---|---|
| Streaming answers, reasoning, tool calls, diffs, plans, sub-agents | Turn-grouped transcript with Compact / Normal / Thinking / Verbose detail levels, turn rail, in-session find (`⌘F`), KaTeX math, Mermaid diagrams, and per-turn time, tool count, tokens and cost. |
| Approvals (`y` `s` `a` `n`), questions, MCP forms, Vault passphrases | A card above the composer with the command or diff and the same answers. Keys and pointer both work; each decision stays sealed in the transcript. |
| `Enter` while a turn runs steers it; `Esc` interrupts and sends; `Ctrl+C` interrupts and keeps | Queue or Steer (configurable in **Settings › General**), editable queue strip with immediate steer, `Esc` interrupt-and-send, **Stop** to interrupt-and-keep, `Enter` on an empty composer to send kept messages. |
| Slash commands, skills, MCP prompts | Type `/`. Every command runs through the same handler as in the terminal; message actions also expose edit-and-resend, retry, rewind (conversation/code/both) and fork. |
| `@file`, `@agent`, `@server:resource`, `!shell` | Type `@` or `!`; prompt templates menu in the composer. |
| `-i image` and file inputs | Paste, drop or attach images, PDFs and arbitrary files. |
| Vim editing mode & voice dictation | Optional Vim keys in the composer (**Settings › General**) and browser microphone dictation backed by the configured voice provider (**Settings › Voice**). |
| `--session`, `--resume`, `/rename`, `/clear`, `/resume`, `/export` | Sidebar grouped by project or flat, sortable and filterable (Active / Needs attention / All / Archived), with pin, archive, fork, Markdown/JSON export and full-text conversation search. |
| Status line, `/effort`, `/plan`, `/model` | Composer pickers for model, reasoning effort, permission mode and context ring (click to `/compact`); status bar shows tokens, cache hit rate, cost and PR status. |
| Side workspace tools | Resizable, full-screenable and 2-pane splittable side panel: **Plan** (todos + Goal pause/resume/clear), **Review** (multi-scope unified/split Git diff, hunk stage/discard, inline line comments, commit/push/PR), **Files** (lazy tree, filename search & grep, code/Markdown/image/PDF preview, in-app edit & save), **Terminal** (multi-tab xterm.js PTY), **Agents** (expandable sub-agent transcripts & background tasks), **Browser** (local dev-server preview). |
| `koder config`, `auth`, `mcp`, `plugin`, `agents`, `doctor`, `vault`, `sandbox`, `loop`, `upgrade` | Full **Settings** forms over `config.yaml` and `settings.json` (General, Models, Accounts & Vault, Permissions, Sandbox, Personalization, Memory & Auto-dream, Voice, Git & Worktrees, MCP servers, Plugins & Marketplaces, Skills, Agents, Hooks, Appearance, Notifications, Shortcuts, Archived sessions, Usage, Environment, Diagnostics, Raw files & export/import, plus **Console** fallback) and a dedicated **Automations** page (`/automations`). |
| `--agent`, `--bare`, permission mode, worktree | Inline agent, mode and **New worktree** controls plus **Options** on the start page. |

The interface is in English and Simplified Chinese with System / Paper (light) /
Lacquer (dark) themes, browser notifications and sound cues, rebindable
shortcuts and a command palette (`⌘K` / `Ctrl+K`).

### What stays in the terminal

- Commands that need an interactive TTY or run indefinitely: `koder config edit`,
  `koder mcp serve`, `koder sandbox serve`, and manual passphrase/code-paste
  flows flagged as terminal-only (the UI shows the exact CLI command to copy).
- tmux teammate panes. Teams run in the browser with in-process teammates.

## Sessions & Concurrency Guard

Each active session has its own Koder worker process, started when you first
interact with the session and stopped when you stop it, delete it, or it has
been idle for 30 minutes with no browser tab watching it (`--idle-minutes`, `0`
keeps it). Opening a stored session only to read it starts nothing.

A browser tab can be closed or reloaded while a turn runs. The turn continues,
and reconnecting replays the snapshot and missed events.

Only one Koder process drives a session at a time (`~/.koder/presence/`). If a
session is already open in a terminal, `koder web` opens it read-only with a
banner showing the holding process and offers **Check again** or **Continue in a
copy**; likewise, the terminal refuses to attach to a session driven by the web
client. Stale claims from exited processes are reclaimed automatically; set
`KODER_SESSION_TAKEOVER=1` to force-take a stuck session.

## Access

By default the server listens on `127.0.0.1` only.

- The printed link carries a token. Opening it sets an `HttpOnly` cookie for the
  browser; after that the address works without the token. Requests without the
  token are refused.
- A page on another website cannot reach the server even while that cookie
  exists: requests must name this server as their host and come from its own
  pages.
- The token changes every start. Set `KODER_WEB_TOKEN` to keep one.

To use it from another machine, prefer forwarding the port over SSH
(`ssh -L 7654:127.0.0.1:7654 host`), which keeps the server local.

`--host 0.0.0.0` makes it reachable from the network. Anyone who has the link
can then run commands as you, and the connection is not encrypted. Only do
this behind something that adds TLS and its own sign-in, and name the public
host with `--allowed-host` if requests arrive under another name.

## Options

| Option | Meaning |
|---|---|
| `--host <address>` | Address to listen on. Default `127.0.0.1`. |
| `--port <n>` | Port. Default `7654`, or a free port when that is taken. |
| `--no-open` | Do not open a browser window. |
| `--allowed-host <name>` | An extra host name the server answers to. Repeatable. |
| `--idle-minutes <n>` | Stop an idle, unwatched session's process after this long. Default `30`; `0` never. |

| Variable | Meaning |
|---|---|
| `KODER_WEB_TOKEN` | Use this token instead of a new one each start. |
| `KODER_WEB_NO_OPEN` | Same as `--no-open`. |
| `KODER_SESSION_TAKEOVER` | Set to `1` to take over a session claim held by another process. |

Files the server adds under `~/.koder/`: `web.json` (shared client preferences),
`web-sessions.json` (pins, archive, read marks), `presence/` (active session
locks), and `web/logs/<session>.log` + `web/uploads/<session>/`.

## Troubleshooting

- **"Open the link printed by `koder web` to sign in."** The browser has no
  cookie for this server, or the server was restarted with a new token. Use
  the newly printed link.
- **"The Koder web client is not built."** A source checkout without the built
  client. Run `npm --prefix webui install && npm --prefix webui run build`.
- **A session stops with an error.** Its log is
  `~/.koder/web/logs/<session>.log`; **Settings › Diagnostics** runs `koder doctor`
  and tests the configured model connection.
