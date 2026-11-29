---
name: run
description: Launch and exercise the project's app when asked to run, demo, or check its runtime behavior.
argument_hint: "[what to run or check]"
---

Run this project's app. Target: $ARGUMENTS (if empty or unexpanded, follow the
user's request or run the primary app of this repository).

Running means launching the actual app and interacting with it where a user
would: the CLI at its command line, the server at its socket, the UI at its
page. The test suite and importing an internal function with a print statement
do not count. When the goal is to confirm a specific change works, this skill
is the how-to-launch layer; the `verify` skill's evidence rules apply to what
you observe (runtime output only, "tests pass" is not proof).

Done means you launched the app with an exact command, drove it until it
produced output a user would see, quoted that output, and stopped every
background process you started.

## Use the project's launch instructions

Use the launch path or project-specific run skill already identified for this
app. If none is known, look for relevant project instructions or skill
descriptions, then inspect the manifests below. Preserve documented runtime
and isolation constraints; load only instructions needed for the requested
surface. Ask only when competing launch targets would materially change the work.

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
