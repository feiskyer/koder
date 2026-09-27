---
name: verify
description: Verify that a code change does what it claims by running the app and observing real behavior. Use when asked to verify a change, confirm a fix works, or manually test local changes before pushing.
argument_hint: "[what to verify]"
---

Verify the change described by: $ARGUMENTS (if empty, verify the pending changes in this repository).

Verification here means runtime observation: run the application, drive it to the point where
the changed code executes, and capture what it outputs. That captured output is the evidence.

Two things look like verification but are not, so skip them:

- Test suites and typecheckers. They show that CI can run, not that the change works, and they
  are not a warm-up or a follow-up regression sweep for this task either. Spend the time
  running the app.
- Importing an internal function and printing its return value. That is a unit test written
  on the spot; the app never ran. Whatever calls that code ends at a CLI, a server endpoint, or
  a UI, and that is where to observe.

## Establish the change

The diff is ground truth. A commit message, PR body, or $ARGUMENTS is a claim about the diff;
read both and treat a mismatch as a finding. Find the full range with `git_command`, since a
branch may hold several commits and the change may be uncommitted:

- `git log --oneline @{u}..` then `git diff @{u}.. --stat` if an upstream is set
- `git diff main...HEAD --stat` with no upstream, committed against the default branch
- `git diff HEAD --stat` for uncommitted working-tree changes

State how many commits are in scope and read the full diff, not just the stat. If nothing shows
up and there is no named target, say so and stop.

## Find the surface

The surface is where a user, human or programmatic, meets the change. An internal function is
never a surface; trace outward from it to whatever invokes it.

| Change reaches | Surface | Observe by |
|---|---|---|
| CLI / TUI | terminal | running the command via `run_shell`, capturing stdout/stderr |
| Server / API | socket | starting the server, sending a real request, capturing the response |
| Library | package boundary | a sample script importing the installed package's public export, not `./src/...` internals |
| Config / prompt | the consuming program | running that program and observing the changed behavior |

Locate the entry point from the repo: README, pyproject.toml / package.json / Makefile scripts,
run instructions in AGENTS.md. Use `glob_search` and `grep_search` to trace from the changed
code to its caller. For launch mechanics per project type (backgrounding servers, pty wrapping for TUIs,
library consumer scripts), see `${KODER_SKILL_DIR}/run/project-types.md`.

Tests in the diff are the author's evidence, not a surface. A tests-only diff has nothing to run:
report SKIP in one line. For a mixed src+tests diff, verify the src. Reading a test to learn the
expected behavior is fine, since it works as a spec.

## Run it and drive the changed path

Run the app with `run_shell`. For servers, watchers, or anything long-running, use
`run_in_background=true`, poll readiness with `shell_output`, and stop it with `shell_kill`
when done. Isolate shared state where you can: unused ports, temp dirs from `mktemp -d`.

Take the smallest path that makes the changed code execute: run the command with the changed
flag, hit the changed route with curl, trigger the changed error on purpose, or find the
command or request that reaches the changed internal function. If your plan consists only of
build, typecheck, and test steps, it is a CI rerun; find a step that reaches the surface or
report that you could not.

Once the happy path works, probe one or two nearby cases at the same surface, chosen by what the
diff points at: an empty or malformed value for a new flag, a wrong method or missing field for
a new route, the adjacent error path the refactor did not touch.

If the change deletes, publishes, sends, or writes outside the workspace and there is no dry run
or safe target, do not drive it live. Verify around it and state which path you did not exercise
and why.

Evidence is the app's own output: stdout, response bodies, exit codes, log lines, pane dumps.
When output is unexpected, capture it before deciding whether the cause is the change or the
environment. Unrelated breakage you run into is a finding to report, not something to fix here.

## Report

Report inline in the final message:

- **Verdict: VERIFIED | NOT VERIFIED | BLOCKED | SKIP** — first, on one line.
- **Claim:** what the change is supposed to do, from your read of the diff, noting any mismatch
  with the stated description.
- **Steps:** each step is one thing you did to the running app and the output you observed,
  quoted or referenced. Build and install are setup, not steps; test runs and typechecks do not
  belong here.
- **Findings:** anything that made you pause while running it (friction, odd defaults,
  unhelpful errors, pre-existing breakage), even when the verdict is VERIFIED.

Verdict meanings:

- VERIFIED: you ran the app and observed the change working at its surface. "Tests pass" or
  "code looks right" does not qualify.
- NOT VERIFIED: you ran it and it does not do what is claimed. Partial success counts here:
  "3 of 4 worked" stays NOT VERIFIED until the fourth works or is explained. Ambiguous output
  also lands here, with the raw capture attached, because a false VERIFIED ships broken code
  while a false NOT VERIFIED costs one more look.
- BLOCKED: you could not reach a state where the change is observable (broken build, missing
  dependency, no network, no credentials, no display). Name the missing piece and where it
  stopped. A test run is not a substitute for the runtime check.
- SKIP: no runtime surface exists (docs-only, types-only, tests-only); one line on why.
