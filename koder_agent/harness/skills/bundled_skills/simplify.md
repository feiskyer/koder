---
name: simplify
description: Simplify changed code without changing behavior. Use for requested cleanup, not bug review.
argument_hint: "[branch, ref range, or path]"
---

Target scope (optional): $ARGUMENTS

You are improving the **quality** of the changed code, not hunting for bugs.
Correctness review belongs to the code-review skill. Every fix here preserves
behavior; a cleanup that would change what the code does is out of scope, so
note it and move on.

Done means the worthwhile cleanups are applied, lint and relevant tests pass on
what you touched, and the user has a short summary: one before/after line per
applied cleanup (what it was, what it is now, why that is better) and the
skipped findings with reasons. If the code was already clean, say exactly that
rather than inventing findings.

## Scope: the diff

If a branch, ref range, or path was passed as an argument, review that.
Otherwise use git_command and take the first non-empty result from:

1. `git diff @{upstream}...HEAD` (the branch's commits vs its upstream, merge-base form).
2. No upstream: `git diff origin/main...HEAD`, or `git diff main...HEAD` if `origin/main` does not exist.
3. Still empty or refs missing: `git diff HEAD~1`.

Always add `git diff HEAD` for uncommitted changes, since this often runs
before the commit. If the combined diff is empty, say so and stop. Only code
the diff touches is fair game.

## Review angles

- **Reuse**: new code that re-implements an existing helper; name the helper.
- **Simplification**: needless indirection, derivable state, copy-paste, dead
  code, single-caller abstractions; name the simpler form.
- **Efficiency**: wasted work on hot paths only; name the cheaper alternative.
- **Altitude**: changes at the wrong abstraction level; special cases bolted
  onto shared infrastructure, single-use helpers, logic copied a second time.

Use the angles relevant to the diff; `${KODER_SKILL_DIR}/simplify/angles.md`
has detailed criteria and a finding format when needed. Review locally unless
authorized parallel reviewers would help cover independent areas. Give each
reviewer the diff, its focus, and the expected evidence; don't duplicate its work.

## Applying and verifying

Dedup findings that point at the same line or mechanism, then apply the rest
with edit_file. Skip a finding, with a one-line reason, when its fix would
change intended behavior, needs edits well outside the diff, or looks like a
false positive.

Run the project's lint and tests on what you touched, using commands from
AGENTS.md, README, CI, or manifest scripts, scoped to changed files and
relevant tests when the tooling allows. A cleanup that breaks a test was not
behavior-preserving: revert or repair it before reporting.
