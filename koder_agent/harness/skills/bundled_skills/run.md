---
name: run
description: Launch and drive this project's app (CLI, server, TUI, web frontend, or library) to see it working. Use when asked to run the app, start the server, demo a change live, or check that the app launches.
argument_hint: "[what to run or check]"
---

Run this project's app. Target: $ARGUMENTS (if empty, run the primary app of
this repository).

Running means launching the actual app and interacting with it where a user
would: the CLI at its command line, the server at its socket, the UI at its
page. The test suite and importing an internal function with a print statement
do not count. When the goal is to confirm a specific change works, this skill
is the how-to-launch layer; the `verify` skill's evidence rules apply to what
you observe (runtime output only, "tests pass" is not proof).

Done means you launched the app with an exact command, drove it until it
produced output a user would see, quoted that output, and stopped every
background process you started.

## Check for a project skill first

A project-specific run or dev skill is the repo's tested path: its author
already hit the obstacles and recorded what worked. `glob_search` for
`SKILL.md` under `.koder/skills/` and `~/.koder/skills/`, and `grep_search`
their `description:` lines for launching, running, serving, or driving this
app. If one matches, `read_file` it and follow it as written, including the
exact commands, env vars, and workarounds; steps that look optional are often
the workarounds. If several match and the target does not pick one out, ask the
user which to run. If none covers running, continue below.

## Otherwise, work from the manifests

Detect the project type from real files: `package.json` (`scripts`, `bin`),
`pyproject.toml` (`[project.scripts]`, entry points), `Makefile` targets,
`docker-compose.yml`, `Procfile`, `Cargo.toml`, `go.mod`. Treat the README as a
hypothesis: if it says `npm run dev`, confirm `dev` exists in `package.json`
scripts. When docs and manifest disagree, the manifest wins and the divergence
is a finding.

Per-type playbooks (CLI, server/API, TUI, web frontend, library/SDK,
docker-compose/Procfile) are in `${KODER_SKILL_DIR}/run/project-types.md`. Read
the section for the type you detected before launching; it covers backgrounding
with `run_shell` `run_in_background=true`, readiness polling with
`shell_output`, pty wrapping for TUIs, and what you can and cannot claim
without a browser.

## Judgment calls

- Drive it, don't just launch it. A process that starts and idles proves only
  that the entry point resolves; `--help` alone proves the same. Interact with
  a small realistic input until you see real output.
- State limits plainly. If the environment cannot do what the target needs (no
  pty driving for real TUI interaction, no browser for visual checks), say so
  and report what you did observe instead of implying more.
- Obstacles are content. Every error you hit (missing dependency, port in use,
  unset env var, wrong runtime version) goes in the report with the fix that
  worked; that trail is often more useful than the happy path.
- Clean up. Kill every background process you started with `shell_kill`
  before finishing, so no servers or watchers are left running.

## Report

State what you launched (exact command), what you drove (invocations,
requests, inputs), and what you observed (quoted output, status codes, exit
codes), plus every obstacle and its fix.
