# Interactive TUI

Interactive mode is the main Koder experience. Start it with:

```bash
koder
```

The TUI combines a prompt, live model output, command completion, shell mode, file mentions, session state, and local status information.

## Terminal UI

Every interactive `koder` session uses the session-owned terminal UI; there is no alternative interactive renderer. Print/JSON modes do not mount the interactive host. Empty piped input exits without a composer; an interactive `TERM=dumb` terminal is directed to prompt/print mode.

The TUI keeps one composer alive across commands and model turns. Completed semantic content goes into native scrollback once; the composer, working indicator and queue remain live UI. Streaming and final answers share the Markdown formatter. Code blocks keep their language indentation without adding decorative margins to copied lines. Code, tables and lists retain their structure; reference-style links and definitions are intentionally displayed literally so a later definition cannot rewrite already committed terminal history.

For a fresh interactive session, the real composer appears while runtime dependencies and integrations initialize. Text, cursor position and an explicitly submitted prompt remain with that same editor and queue; no model or tool work is dispatched before normal runtime setup succeeds. Existing-session/resume, worktree and noninteractive routing retain their usual initialization path. If initialization fails, the editor retains the draft and refuses execution; `Ctrl+C` exits. Closing the terminal during preparation cancels and joins the owning setup work.

Startup notices and compatibility stdout/stderr share the Host's history writer. Third-party text is literal, not executable ANSI or a second renderer; deferred batches are bounded and overflow is explicitly marked. Direct binary/file-descriptor writes are outside this compatibility adapter. The optional startup update reminder is checked by an owned background worker and does not block typing or command dispatch.

Tools and child agents use compact status summaries. `Ctrl+O` opens the retained transcript and details in the same application, without an alternate screen or a second input reader. Use arrows or Page Up/Page Down to browse; Escape or `Ctrl+O` returns to the draft. Details distinguish local display clipping from producer-reported truncation or unknown completeness. They do not reconstruct discarded output or infer a saved-output file from text.

TUI controls:

| Control | Behavior |
|---|---|
| `Enter` while idle | Submit the composer. |
| `Enter` while running | Steer: the composer reads `Steer (N) · delivered after the next tool call, or sent when this turn ends`. The message rides on the next tool result (built-in or MCP); slash and `!` items only run after the turn. |
| `Alt+Up` | Retrieve an unclaimed queue entry for editing, preserving a separate existing draft. |
| `Enter` in the queue editor | Submit explicitly if idle, or update the queue entry if work is still running. |
| `Escape` in the queue editor | Restore the original queue entry and original draft. |
| `Alt+U` | Retrieve a parked recovery/voice draft. |
| `y` / `s` / `a` / `n` during an approval | Allow once / allow for this session / always allow / deny, with a single key. `s` and `a` appear only with the exact rule they would record. Sub-agent requests show `Requested by agent: <label>`. See [Approval choices](permissions-and-privacy.md#approval-choices). |
| `Ctrl+O` during an approval | Inspect the full request, cwd, requester information and any persistent-rule scope. Enter in that view closes details; it does not approve. |
| `Escape` | Close a focused menu/details/editor first, deny/cancel a human-input request, or cancel the active turn/foreground command. With steer messages pending it interrupts **and sends** them as the next turn once the interrupt has settled (`esc to interrupt and send`). In Vim insert mode, the first Escape keeps its editing meaning. |
| `Ctrl+C` | Cancel the focused interaction or active work, keeping pending steer messages queued; exit when idle. |
| `Ctrl+D` | Clear the current input; cancel an empty approval/form response. |

`Ctrl+C`, failures and exit leave unconsumed input queued (`Queued (N) · enter send · alt+↑ edit`) and do not start another turn automatically; only `Escape` with steer pending sends it, exactly once. While a turn is being interrupted, finishing tools no longer take steer messages, so they are settled by the interrupt instead of a result the model may never see. A local “attached to tool result” record is not a provider-delivery acknowledgement. Queue retrieval competes atomically with consumption; already claimed input cannot be retrieved or silently replayed. Session switching preserves in-process drafts and unclaimed queue entries separately. Drafts are not promised to survive process exit.

Transient provider failures may be retried before the model stream has yielded an event. A failure after streaming has begun ends the turn instead of automatically replaying partial output; the displayed partial response and unsent draft remain available. Continue by explicitly submitting another instruction. Error summaries do not promise a retry after the turn has stopped, and completed tool side effects are not undone.

Resume details are rebuilt read-only from bounded stored Session items. Missing intermediate progress remains missing, and a stored call without a matching result is shown as interrupted rather than rerun. Shrinking the UI cache does not remove Session rows or clear native shell scrollback.

Completion queries and status/configuration refreshes use owned background work with stale-result rejection. Identical shell-completion candidates appear once. The TUI does not rotate generic feature tips after each answer; actual notices and long-task notifications remain available. Stable idle does not use a periodic UI redraw timer. `NO_COLOR` disables colors. Native IME, copy behavior and performance still depend on the terminal; the TUI is not a blanket cross-platform or performance guarantee.

## Prompt Controls

Common controls:

| Control | Action |
|---|---|
| `Enter` | Send the current prompt. |
| `Shift+Enter` (`Ctrl+J` or `Alt+Enter` fallback) | Insert a newline for multi-line prompts. |
| `/` | Open slash-command completion. |
| `@` | Mention files, agents, or MCP resources when available. |
| `Ctrl+R` | Search prompt history. |
| `Up` / `Down` | Navigate recent prompt history. |
| `Right` or `Tab` | Accept a visible ghost suggestion. |

Use `/clear` when you want a fresh session state without carrying the previous prompt history forward.

## Slash Commands

Slash commands are the fastest way to inspect or control the runtime. Type `/` to complete commands or run `/help` for the full list.

Useful first commands:

```bash
/help
/status
/model
/config
/files
/diff
/usage
/permissions
```

Command families:

| Family | Examples |
|---|---|
| Session | `/session`, `/resume`, `/rename`, `/clear`, `/export` |
| Model and UI | `/model`, `/effort`, `/theme`, `/color`, `/vim`, `/statusline`, `/output-style` |
| Context | `/files`, `/context`, `/context details`, `/usage details`, `/doctor` |
| Workflows | `/init`, `/review`, `/review --mode security`, `/advisor`, `/brief`, `/branch` |
| Memory and goals | `/memory`, `/remember`, `/session history`, `/session transcript`, `/compact`, `/rewind`, `/goal` |
| Agents and loops | `/agents`, `/fork`, `/peers`, `/tasks`, `/loop`, `/loop list` |
| Extensions | `/skills`, `/plugin`, `/reload-plugins`, `/mcp`, `/channels`, `/magic-docs` |
| Permissions | `/permissions`, `/sandbox`, `/add-dir` |
| GitHub | `/pr-comments`, `/release-notes`; ask Koder to use `gh` for other operations |

See [Command Reference](commands.md) for the complete catalog.

## Shell Mode

Prefix a line with `!` to run a shell command from the TUI:

```bash
!git status --short
!uv run pytest tests/test_file_tools.py
```

Use `&` for a background command:

```bash
!uv run python -m http.server 8000 &
```

Background commands can be inspected or stopped with shell tools in the agent runtime. Mutating commands may trigger permission checks depending on your policy.

Captured-output shell commands have disconnected stdin so they cannot steal composer keystrokes. Use your normal shell for interactive programs that need their own terminal, password prompt or editor. Escape in the TUI cancels and joins an owned foreground command; it does not undo completed side effects or automatically terminate detached background work.

## Mentions And Context

Use `@` to mention available workspace files, agents, and MCP resources. Mentions make the intended context explicit and help avoid asking the model to rediscover a path.

Helpful context commands:

```bash
/files
/context
/context details
/magic-docs
```

`/files` shows tracked session files. `/context` shows context usage;
`/context details` also shows project context, per-role estimates, and recent transcript lines.

## Status And Usage

The status line can show model, session, usage, and workspace details. These commands are useful when you suspect a stale model, session, or cost display:

```bash
/status
/usage
/usage details
```

Changing the model updates the status label without clearing accumulated usage.
Each request is attributed and priced using its request model; selecting another
model does not reprice earlier tokens. Unknown pricing is shown as unavailable
(`$?`), including sessions that mix known and unknown prices. Known amounts remain
a subtotal, not a complete vendor bill.

The `cache N%` field is the session's cached share of prompt input: tokens the
provider reported as cache reads, divided by the total input of the requests that
reported cache details. It stays hidden until some request reports them, and it
is the first field dropped after cost when the line is too narrow. Requests
without cache details (some gateways, failed or cancelled requests) are not
counted as misses; they lower the cache coverage instead, which `/usage` shows as
"cache details known for N of M requests". Custom status commands receive the
same values as `cache_hit_rate` and `cache_coverage` (fractions, `null` while
unknown) in the `context_window` payload, marked with `usage_schema_version: 2`.

An explicit context-window override is used by both the default status line and
custom status commands, including for custom model names.

During streaming, `Escape` cancels the active turn. Partial
output and the cancellation notice remain in the transcript, and the next prompt
can continue the same session. A later turn waits for pending streamed-session
persistence before starting. Cancellation does not mean that already-completed
external side effects have been undone.

You can customize terminal style with:

```bash
/theme dark
/color blue
/vim on
/statusline clear
/output-style
```

## Voice Input

When voice mode is enabled, double-tap `Space` to start recording. Press `Space` or `Enter` to stop. Koder transcribes the audio and sends the transcript as the user message.

Configure it with:

```bash
/voice
/voice status
/voice provider openai
```

See [Voice Mode](voice-mode.md) for provider setup and troubleshooting.
