# Configuring the terminal status line

Set `statusLine` in `~/.koder/settings.json` for personal preferences, or use
the project scope when the user explicitly requests it. Read and merge the
existing file; if it is a symlink, update its target without replacing the link.
Do not change unrelated permissions or hooks.

```json
{
  "statusLine": {
    "type": "command",
    "command": "python3 -c 'import json,sys; d=json.load(sys.stdin); print(d[\"model\"][\"display_name\"])'"
  }
}
```

The command receives JSON on stdin with these runtime fields:

- `session_id`, `session_name`, `cwd`, `version`, `permission_mode`
- `model.id`, `model.display_name`
- `workspace.current_dir`, `workspace.project_dir`, `workspace.added_dirs`
- `cost.total_cost_usd`, `cost.cost_unavailable`, `cost.cost_completeness`
- `context_window.total_input_tokens`, `context_window.total_output_tokens`,
  `context_window.total_cache_read_tokens`, `context_window.total_cache_write_tokens`,
  `context_window.cache_hit_rate`, `context_window.cache_coverage`,
  `context_window.context_window_size`, `context_window.current_usage`,
  `context_window.used_percentage`, `context_window.remaining_percentage`

Keep output concise: the terminal renders a single-line bar. Use `printf` for
ANSI colors. For a longer implementation, an authorized helper script can live
in `~/.koder/`; quote paths and handle missing or null payload values. The
command runs repeatedly while the UI is open, so it must not write files,
perform network requests, or launch expensive work.

For shell prompt imports, `/statusline` with no arguments already performs
deterministic PS1 conversion from `~/.zshrc`, `~/.bashrc`, `~/.bash_profile`,
then `~/.profile`. Prefer that path for a plain import. If a custom conversion
is needed, preserve colors, translate PS1 escapes such as `\u`, `\h`, `\w`,
`\W` and time/date fields to shell output, and remove trailing `$` or `>`.
If no PS1 exists and no desired content was supplied, ask what to display.

Validate the JSON and test the command with a small synthetic stdin payload
before reporting success. Report the actual settings/helper paths and what
was verified; do not report completion merely because a model turn ended.
`/statusline status` shows the resolved command; `/statusline clear` removes the
user-level customization.
