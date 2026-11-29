---
name: batch
description: Coordinate a large code change across independent workers, then integrate and verify their results.
argument_hint: "<instruction>"
disable_model_invocation: true
---

# Batch: parallel work orchestration

Orchestrate this change across the codebase with parallel workers:

$ARGUMENTS

Done means every requested unit is integrated and the combined result passes
the relevant checks. Report changed files and any unfinished units with their
blockers; partial success is not completion. Leave changes uncommitted unless
authorized otherwise.

## Map the surface before spawning anything

Find every file, pattern, and call site the instruction touches, and the
conventions the change must follow so the results are consistent. Delegate
this via task_delegate, or search directly with glob_search/grep_search when
the scope is small. Workers only know what you tell them, so gaps here become
inconsistent edits later.

## Decompose into independent units

Choose units by independent write boundaries, not a target count. Each unit
should be mergeable and verifiable on its own, with no shared state or ordering
dependency on siblings. Per-directory or per-module slicing usually beats
arbitrary file lists.
If the units cannot be made independent because every change funnels through
one shared file, batch is the wrong tool: say so and do the work sequentially.

## Settle verification first

Before spawning, decide how a worker proves its unit works end to end, not
just that unit tests pass: an existing test suite scoped to the area, a CLI
invocation that exercises the changed behavior, a dev-server + curl check for
API changes, or a build/lint gate that catches the failure class this change
risks. Write it as short concrete steps: setup command, exact verification
command, expected outcome.

If verification needs unavailable access or a material user decision, report
that gap and ask for what is needed. Continue independent work without
substituting a weaker check for the required evidence.

Record the plan with todo_write: one todo per unit, plus the shared recipe and
worker brief. Explain material assumptions; routine decomposition does not
need another approval.

## Run, track, integrate

Use task_delegate for units whose results you need together, within its
current batch limit. When you have independent work to do, use agent_tool with
`run_in_background=true` and `isolation="worktree"` when separate checkouts are
needed. Read `${KODER_SKILL_DIR}/batch/worker-brief.md` before writing
the first brief: it covers what each self-contained brief includes, the
`UNIT:` status line workers must end with, and how to track and handle
failures.

Workers verify units in isolation; only your final integration check proves
the units compose. Run the full recipe across the combined result, plus the
project's standard gates discovered from AGENTS.md, README, CI, or manifest
scripts.
