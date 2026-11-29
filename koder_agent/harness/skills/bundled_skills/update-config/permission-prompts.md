# Reducing permission prompts

Reduce approval prompts by allowlisting the read-only commands the user runs
most often. Use this workflow only when the user asks to reduce prompts.

Done means the user has approved a ranked list of safe rules, those rules are
merged into `.koder/settings.json` (or `.koder/settings.local.json` if they
prefer not to commit them), the file is valid JSON, and you have reported what
was added, what was already present, and what you skipped and why.

## Rule format

`tool_name(content)`, e.g. `run_shell(git status *)` or an exact
`run_shell(git diff --stat)`. A trailing ` *` (with the space)
matches both the bare command and any arguments.

## Finding candidates

Count `run_shell` commands in the session database at `~/.koder/koder.db`,
opened read-only; the database is the user's history and is not yours to
modify. Read [history-query.md](history-query.md) for
the table layout, a ready-made counting script, and how to normalize compound
and wrapped commands.

Skip commands that Koder's built-in read-only shell classifier already allows
without prompting (plain `git status`, `git log`, `git diff`, `git show`,
`git branch`, `ls`, `rg`, `grep`, `find`, `wc`, `which`, `file`, `head`,
`tail`, `cat`, `stat` without write/exec flags) — adding allowlist rules for
those creates redundant noise. Focus on safe inspection commands that actually
prompt in default mode (for example `tree`, `du`, `df`, `ps`, `npm ls`,
read-only project CLI/status commands, or safe subcommands not in the built-in
classifier). Check the original command and flags, not just the normalized
frequency count: `git branch -D`, `find -exec`, and `rg --pre` are not pure
inspection. Anything that writes, deletes,
moves, installs, deploys, or sends network traffic is out (`rm`, `mv`, `curl`,
`git push`, `npm install`, `pip install`, `docker run`). Test runs, including
`pytest --collect-only`, execute project code and are not read-only. When unsure,
leave it out: a missing rule costs one prompt, a wrong one silently removes a
safety check.

A safe observed command does not make all its argument variants safe. Use an
exact rule when extra flags can introduce writes or execution.

## Never allowlist arbitrary code execution

A rule that lets arbitrary code run unattended defeats the permission system,
so these are never proposed, regardless of frequency:

- Interpreters: `python`, `python3`, `node`, `ruby`, `perl`, `sh`, `bash -c`,
  `zsh -c`, `eval`, `exec`.
- Unpinned wildcards: `run_shell(*)`, `run_shell(git *)`, or any pattern whose
  wildcard spans the subcommand.
- Package runners with wildcards: `npx *`, `uvx *`, `uv run *`.
- Commands that evaluate their arguments: `xargs sh -c`, `find -exec`, `awk`
  with `system()`, `ssh <host> <cmd>`.

Every entry is at least as narrow as `run_shell(git status *)` (command and
subcommand pinned) or an exact full command with no wildcard.

## What rules can match

Permission rules only match tools whose call carries a matchable target:
`run_shell`/`run_powershell` commands, file tools (`file_path`/`path`
argument), skill invocations, and tools with a `uri`/`url` argument. MCP and
extension tools carry no matchable target, so `some_mcp_tool(*)` (or a bare
tool name, which the parser silently drops) would sit inert and never suppress
a prompt. If the user asks about MCP prompts, explain this instead of writing
a rule.

## Proposing and writing

For diagnosis-only requests, stop after the proposal; do not edit settings.

Rank by count, drop anything seen fewer than about 3 times, cap near 20, and
show the user a table (rule, count, why it is safe) before touching any file.
Wait for their confirmation, because this changes their security posture;
they may trim the list or pick the local file instead.

Then read the target file, merge into `permissions.allow` (keep every existing
key and entry, de-duplicate, leave unrelated fields untouched), or create the
file with only `permissions.allow` if it does not exist. Verify it with
`python3 -c "import json; json.load(open('.koder/settings.json'))"`. Change
nothing else: no `permissions.deny` entries, no other settings keys.

In the report, remind the user that `permissions.deny` rules at any scope
(user `~/.koder/settings.json`, project, or local) beat allow rules, and that a
restart or new session may be needed for the new rules to apply.
