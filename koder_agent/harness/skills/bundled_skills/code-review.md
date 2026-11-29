---
name: code-review
description: Review a diff, branch, PR, or working tree for correctness bugs. Use for bug review, not style cleanup.
argument_hint: "[low|medium|high]"
---

Review the current changes for bugs. Effort level: `$ARGUMENTS` — one of `low`,
`medium`, or `high`. If no level was given, or the argument is not one of those,
run at medium. Any extra argument (a branch, ref range, PR number, or path) is
the review target and replaces the default diff below.

## Scope

This is a correctness review, not a style review. A finding is code that
produces wrong output, crashes, loses data, or breaks a caller. Naming,
formatting, missing tests, and structural taste are out of scope. The one
exception is a violation of a rule the repository itself documents (AGENTS.md
or an equivalent written standard); report it only with the rule quoted and its
source file named. Test and fixture hunks (`tests/`, `test/`, `__tests__/`,
`*_test.*`, `*.test.*`, `fixtures/`, `testdata/`) are skipped at low effort; at
medium and high, look at them only for changes that weaken real coverage
(deleted assertions, tautological checks).

## Gather the diff first

Build the scope with `git_command` before reviewing anything, falling back down
this chain until a non-empty diff appears:

1. `git diff @{upstream}...HEAD` (the branch's own commits, merge-base form).
2. No upstream: `git diff origin/main...HEAD`, or `git diff main...HEAD` if
   `origin/main` does not exist.
3. Empty or refs missing: `git diff HEAD~1`.

Then add `git diff HEAD` so uncommitted working-tree changes are in scope, since
reviews often run before the commit. If the combined diff is still empty, say so
and stop rather than inventing a review. The unified diff is the source of truth
for what changed.

## Effort levels

| Level | Shape | Stance | Cap |
|---|---|---|---|
| low | one pass by you, no subagents, no separate verification | precision | 4 |
| medium | relevant finder angles, dedup, verify each candidate | balanced | 8 |
| high | deeper tracing, including relevant security/concurrency angles; CONFIRMED/PLAUSIBLE verdicts | recall | 10 |

**Low.** Read the diff yourself hunk by hunk, without `task_delegate` and
without full-file reads beyond what a hunk's context needs. Report only bugs
visible from the hunk that a maintainer would immediately agree are bugs:
inverted or wrong condition, off-by-one, None deref where nearby lines show the
value can be absent, removed guard, falsy-zero check, missing `await`,
wrong-variable copy-paste, an error swallowed that should propagate, dead code
the diff leaves behind.

**Medium and high.** Read `${KODER_SKILL_DIR}/code-review/finders.md` for the
relevant angles and verdict rules. Work locally or, when delegation is
authorized and useful, dispatch independent angles together via task_delegate.
Verify every surviving candidate yourself. At medium, every reported finding
should be one a maintainer would act on, and correctness bugs outrank conventions findings
when the cap forces a cut. At high, catching real bugs matters more than
avoiding false positives, so a real mechanism with an uncertain trigger is
reported as PLAUSIBLE rather than dropped.

## What counts as verified

A finding survives only with a complete failure story: these inputs or this
state lead to this wrong behavior. Verify by reading the current code, not the
candidate text. Quote the lines that prove the defect, and check the lines that
would disprove it: callers, guards, and defaults elsewhere in the file or at its
call sites (`grep_search` the symbol). "The code looks wrong" is not evidence; a
quoted line plus a named trigger is. Dedup candidates that point at the same
line or mechanism, keeping the one with the most concrete failure scenario.

## Output format

List surviving findings as markdown, most severe first, within the level's cap:

- **[severity: critical|major|minor] `path/to/file.ext:123`** — one-sentence
  statement of the defect.
  - Failure scenario: concrete inputs/state → wrong output/crash.
  - Suggested fix: one concrete change (a line edit, a guard to add, a helper
    to call).
  - Verdict: CONFIRMED or PLAUSIBLE (high effort only).

If nothing survives, report `(none)` as the findings body (followed by any
required runner verdict line if appended below). An empty review is a valid
result; padding it with style commentary makes the real findings harder to
trust.
