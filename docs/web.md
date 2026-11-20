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
| Streaming answers, reasoning, tool calls, diffs, plans, sub-agents | The transcript. Look-ups fold into one "Explored" step; edits show their diff; every turn ends with its time, tool count, tokens and cost. |
| Approvals (`y` `s` `a` `n`), questions, MCP forms, Vault passphrases | A card above the composer with the command or diff and the same answers. The keys work; so does the pointer. Each decision stays in the transcript. |
| `Enter` while a turn runs steers it; `Esc` interrupts and sends; `Ctrl+C` interrupts and keeps | The same: queued messages are listed above the composer, `Esc` interrupts and sends them, **Stop** interrupts and keeps them, `Enter` on an empty composer sends kept messages. A queued message can be edited or removed. |
| Slash commands, skills, MCP prompts | Type `/`. Every command runs through the same handler as in the terminal. |
| `@file`, `@agent`, `@server:resource`, `!shell` | Type `@` or `!`. |
| `-i image` | Paste, drop or attach images. |
| `--session`, `--resume`, `/rename`, `/clear`, `/resume` | The session list, grouped by project, with search. `/clear` and `/resume` move the page to the new session. |
| Status line | The header shows model, effort and permission mode; the footer shows context, tokens, cache and cost; the side panel shows the plan and the goal. |
| `/effort`, `/plan`, `/model` | Also in the header menus, which send the same commands. |
| `koder config`, `auth`, `mcp`, `plugin`, `agents`, `doctor`, `vault`, `review`, `upgrade`, `completion` | **Settings → Koder commands** runs them on this machine and shows their output. |
| `--agent`, `--bare`, permission mode, any other session option | **Options** on the start page. |

The interface is in English and Simplified Chinese and has a light and a dark
theme; both follow the browser by default and can be changed in **Settings**.

### What stays in the terminal

- Commands that need a terminal or never finish: `koder config edit`,
  `koder mcp serve`, `koder sandbox serve`. The settings page refuses them and
  says why.
- tmux teammate panes. Teams work in the browser with in-process teammates.
- Vim editing mode and the `Ctrl+O` details pager. Details are expanded in
  place instead.
- Voice dictation into the composer.

## Sessions

Each session that is doing something has its own Koder process, started when
you first type in the session and stopped when you stop it, delete it, or it
has been idle for 30 minutes with no browser tab showing it
(`--idle-minutes`, `0` keeps it). Opening a session only to read it starts
nothing; the history comes from the session store.

A browser tab can be closed or reloaded while a turn runs. The turn continues,
and the tab shows it again from where it is.

Use a session in one place at a time. The terminal and the browser share the
store, not a running process, so two runtimes on one session would both append
to it.

## Access

By default the server listens on `127.0.0.1` only.

- The printed link carries a token. Opening it sets a cookie for the browser;
  after that the address works without the token. Requests without the token
  are refused.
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

Files the server adds under `~/.koder/web/`: `logs/<session>.log` (each
session process's log) and `uploads/<session>/` (attached images).

## Troubleshooting

- **"Open the link printed by `koder web` to sign in."** The browser has no
  cookie for this server, or the server was restarted with a new token. Use
  the newly printed link.
- **"The Koder web client is not built."** A source checkout without the built
  client. Run `npm --prefix webui install && npm --prefix webui run build`.
- **A session stops with an error.** Its log is
  `~/.koder/web/logs/<session>.log`; `koder doctor` (also under **Settings**)
  checks the installation.
