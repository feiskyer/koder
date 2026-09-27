---
name: review-spec
description: Review a diff against its originating requirements and the repository's documented conventions.
argument_hint: "[base-ref or PR]"
---

Two-axis review of the changes since a fixed point: `$ARGUMENTS`.

- **Standards**: does the code conform to this repo's documented conventions?
- **Spec**: does the code implement what the originating issue, PRD, or plan
  asked for?

A change can pass one axis and fail the other: code that follows every
convention but implements the wrong thing, or code that does exactly what the
issue asked while breaking the project's conventions. Keep the evidence and
verdict for each axis separate so one cannot mask the other.

## 1. Pin the fixed point and gather the diff

If `$ARGUMENTS` names a ref, range, or PR (a branch, commit SHA, tag, `HEAD~3`,
`#123`, a PR URL), use it as given for the fixed point. For a PR, resolve its
base branch (for example `gh pr view <n> --json baseRefName` via `run_shell`)
and use that.

With no fixed point, use `git_command` and fall back down this chain until a
non-empty diff appears:

1. `git diff @{upstream}...HEAD` (the branch's own commits, merge-base form).
2. No upstream: `git diff origin/main...HEAD`, or `git diff main...HEAD` if
   `origin/main` does not exist.
3. Empty or refs missing: `git diff HEAD~1`.

Then add `git diff HEAD` so uncommitted working-tree changes are in scope.
Capture the diff once, in three-dot form (`git diff <fixed-point>...HEAD`) so it
compares against the merge-base, and record the commits with
`git log <fixed-point>..HEAD --oneline`. If the combined diff is empty, say so
and stop. The unified diff is the source of truth for what changed.

## 2. Find the spec

Use the user-provided spec first. Otherwise find it from:

1. Issue or ticket references in the branch's full commit messages
   (`git log <fixed-point>..HEAD`): `#123`, `Closes/Fixes #N`, tracker URLs,
   ticket IDs. Fetch them with `web_fetch`, or `gh issue view <n>` /
   `gh pr view <n>` via `run_shell` for GitHub.
2. Spec or plan files in the repo: `grep_search` `docs/`, `specs/`, `plans/`,
   `tasks/`, and the repo root for the feature or branch name.
3. Nothing found: complete the Standards axis and report the Spec axis as
   unverified, asking for the missing source. Do not invent requirements from
   the diff; that would only check the implementation against itself.

## 3. Review both axes

Read `${KODER_SKILL_DIR}/review-spec/reviewers.md` for relevant standards sources
and each reviewer's brief. Review locally or, when delegation is authorized
and useful, dispatch the axes together via task_delegate. Each brief needs the
diff, changed files, commits, and relevant standards or spec sources.

## 4. Report side by side

Keep the axes in separate sections and do not merge or rerank findings across
them:

- `## Standards`: each finding as `file:line` plus the violated rule and its
  source, most severe first.
- `## Spec`: the requirements checklist with statuses and evidence, followed by
  a `Scope creep` subsection.

End with a short combined verdict: findings per axis, whether the change is
mergeable on each axis, and the single worst issue if any. Every finding needs a
`file:line` reference so it is actionable. No findings on an axis is a valid
outcome; write "no standards violations found" or "all spec requirements met"
rather than padding.
