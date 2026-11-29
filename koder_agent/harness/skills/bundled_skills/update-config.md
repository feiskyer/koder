---
name: update-config
description: Change or diagnose Koder settings, status line, permissions, or event hooks when requested.
argument_hint: "<setting to change>"
---

Update Koder configuration for: $ARGUMENTS

For diagnosis-only requests, inspect and report without editing.

Done means the right file at the right scope contains the change, merged into
what was already there, the file still parses, and the user knows what changed
and whether a restart or new session is needed.

## Task-specific references

- Status line requests, including `/statusline <description>`: read
  `${KODER_SKILL_DIR}/update-config/statusline.md` for the stdin payload,
  settings shape, and single-line output contract.
- Reducing approval prompts: read
  `${KODER_SKILL_DIR}/update-config/permission-prompts.md` before proposing
  rules. Keep rules narrow and get the user's confirmation before changing
  permissions. Read history only for this requested workflow.

Load only the reference needed for the current request.

## Events need hooks, not memory

A request for something to happen automatically in response to an event
("whenever X", "every time X", "before/after X") needs a hook in a settings.json
file. The harness runs hooks; a memory note such as "always run prettier after
edits" does nothing at runtime. Only standing preferences with no trigger ("I
prefer tabs") belong in memory. Typical mappings:

- "After every file edit, run the formatter" → `PostToolUse`, matcher `edit_file|write_file`
- "Before compaction, remind me to save state" → `PreCompact`
- "Log every shell command" → `PreToolUse`, matcher `run_shell`

For hook changes, verify event names against `HOOK_EVENTS` in
`koder_agent/harness/hooks/runtime.py`. Matchers use Koder tool names
(`run_shell`, `edit_file`); `*` or an empty matcher matches everything.
Project-scoped hooks in `.koder/settings.json` or `.koder/settings.local.json`
stay inactive until the user approves their digest interactively with
`/hooks review` and `/hooks approve <digest>` — always remind the user to run
that step after editing project hooks.

## Where things live

- `~/.koder/config.yaml` (YAML): model, provider, API keys, cli defaults,
  mcp_servers, skills dirs, voice, `harness:` settings.
- `~/.koder/settings.json` (user), `.koder/settings.json` (project, committed),
  `.koder/settings.local.json` (project, gitignored): hooks, permissions,
  statusLine, sandbox, disableAllHooks.
- `/env`: session-scoped environment variables.
- `~/.koder/managed-settings.json`: local policy; inspect it, do not edit it.

Hooks never go in config.yaml, and model settings, API keys, and session env
vars never go in settings.json. For the full file table, config precedence and
env var overrides, permission rule syntax, the hook JSON shape, schema source
files, and what reloads when, read
`${KODER_SKILL_DIR}/update-config/settings-reference.md` before editing. Check
key names against the schema files it lists rather than borrowing names from
another tool's config format: unknown keys are silently ignored, so a guessed
key looks like it worked but does nothing.

## Judgment calls

- **Merge, don't replace.** Read the target file first. Writing a file that
  holds only the new key erases the user's existing hooks and permissions; when
  adding to an array (`permissions.allow`, an event's hook list), append. Use
  edit_file for existing files and write_file only for new ones. If the target
  file does not exist, create only the keys needed for the authorized change.
- **Scope.** Personal and cross-project → user files. Team convention →
  `.koder/settings.json`. Personal override for this repo →
  `.koder/settings.local.json`. If the user did not say and the choice changes
  who is affected (a permission the whole team would inherit), ask one short
  question.
- **"It doesn't take effect."** Check for an env var or CLI flag shadowing a
  config.yaml value, a deny rule beating an allow, or a managed policy, before
  editing anything. `/hooks` and `/sandbox status` show what is actually loaded.

After editing, confirm the file parses (valid JSON with no comments or trailing
commas; valid YAML), then tell the user which file changed, the exact keys, and
whether a restart, new session, or reload is needed.
