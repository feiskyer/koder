---
name: batch
description: Split a large, parallelizable codebase change into 5-30 independent units, run one worker agent per unit with a self-contained brief and verification recipe, then integrate and verify.
argument_hint: "<instruction>"
disable_model_invocation: true
---

# Batch: parallel work orchestration

Orchestrate this change across the codebase with parallel workers:

$ARGUMENTS

Done means every unit has landed or has a stated reason it did not, the
combined result passes the verification recipe and the project's standard
gates, and the user has a one-line summary ("14/15 units landed; unit 7
skipped: reason") plus the list of changed files. Leave changes uncommitted
unless the user asked otherwise.

## Map the surface before spawning anything

Find every file, pattern, and call site the instruction touches, and the
conventions the change must follow so the results are consistent. Delegate
this via task_delegate, or search directly with glob_search/grep_search when
the scope is small. Workers only know what you tell them, so gaps here become
inconsistent edits later.

## Decompose into independent units

Aim for 5-30 units, scaled to the work (a handful of files, closer to 5;
hundreds, closer to 30). Each unit should be implementable in an isolated git
worktree with no shared state or ordering dependency on siblings, mergeable on
its own (builds and tests pass with only that change), and roughly uniform in
size. Per-directory or per-module slicing usually beats arbitrary file lists.
If the units cannot be made independent because every change funnels through
one shared file, batch is the wrong tool: say so and do the work sequentially.

## Settle verification first

Before spawning, decide how a worker proves its unit works end to end, not
just that unit tests pass: an existing test suite scoped to the area, a CLI
invocation that exercises the changed behavior, a dev-server + curl check for
API changes, or a build/lint gate that catches the failure class this change
risks. Write it as short concrete steps: setup command, exact verification
command, expected outcome.

If you cannot find a concrete verification path, ask the user before spawning,
offering 2-3 specific options from what you found (e.g. "run
`uv run pytest tests/x/` per unit", "run the CLI against a sample input and
compare output", "no e2e, compile/lint check only"). Workers cannot ask the
user themselves, and twenty workers guessing at verification produce twenty
unverified changes.

Record the plan with todo_write: one todo per unit, plus the shared recipe and
worker brief. If the decomposition involved real judgment calls, show the unit
list to the user before executing.

## Run, track, integrate

Spawn one worker per unit via task_delegate, putting independent units in a
single call (a list of tasks) so they run in parallel, in waves of 5-10 when
there are many. Read `${KODER_SKILL_DIR}/batch/worker-brief.md` before writing
the first brief: it covers what each self-contained brief includes, the
`UNIT:` status line workers must end with, and how to track and handle
failures.

Workers verify units in isolation; only your final integration check proves
the units compose. Run the full recipe across the combined result, plus the
project's standard gates discovered from AGENTS.md, README, CI, or manifest
scripts.
