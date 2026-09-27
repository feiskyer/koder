# Workflows

Koder includes workflow commands for common engineering tasks. These commands are meant to keep the model grounded in the current repository state and make the next action explicit.

## Review Workflows

Use review commands before committing or opening a PR:

```bash
/diff
/review
/review --mode security
/review --mode spec
/pr-comments
```

`/diff` summarizes pending Git and conversation edits. `/review` uses a read-only
agent with file/search tools and the complete selected diff. The `code`,
`security`, and `spec` modes share execution while retaining their respective
skill instructions. `/code-review`, `/security-review`, and `/review-spec`
remain aliases. `/pr-comments` renders GitHub PR comments through `gh`.

The default target is tracked uncommitted changes. Use `/review --base main`
for a branch range, `/review #123` for a PR, or `--focus <text>` to narrow the
review question. The reviewer cannot edit files, execute shell commands, or
spawn workers. Missing context is reported as incomplete, not as a clean review.
Interactive reviews also receive the current session's text for requirements
and constraints; prior assistant claims still need verification. A bare
`low`, `medium`, or `high` selects code-review depth; use `--base` for a branch
with one of those names.

For automation, use `koder review` with the same arguments. Exit codes are
`0` for a completed clean review or no changes, `1` for actionable findings,
and `2` for an incomplete review, invalid request, or execution failure.

Good prompts after a review command:

```text
Fix the high-severity issues first and run the focused tests.
```

```text
Do not edit yet. Explain which review findings are real and which are false positives.
```

## Planning And Advice

Use planning commands when you want structure before implementation:

```bash
/advisor local fixture
/brief
/plan
```

`/advisor` reviews session and Git context with an advisor model route. `/brief`
toggles concise responses. `/plan` enters read-only planning mode; describe
what to explore or plan so the agent can inspect the repository with its tools.

Use `/goal` for long-running implementation objectives that should keep status, token budget, and continuation state across turns.

## Git Readiness

Use these commands around commits and branches:

```bash
/branch
/diff
/release-notes
```

Ask Koder to inspect, stage, and commit the intended changes when ready.
Pushing or creating a PR requires an explicit request; a readiness check is
not permission to publish.

## Issue And PR Helpers

Useful commands:

```bash
/pr-comments
```

For issues, PR fixes, or notification settings, describe the desired operation
and let Koder use `gh` under normal permissions. There are no built-in
`/issue`, `/autofix-pr`, or `/subscribe-pr` placeholders.

## Verification

For normal code changes in this repository, the project instructions require:

```bash
uv run ruff format && uv run ruff check --fix
bash scripts/test.sh -q
```

For focused work, run the narrowest meaningful test first, then broaden when the affected surface is shared.

Use `/status` and `/session summary` to inspect the active session and branch state.

## Useful Workflow Combos

Small bug fix:

```bash
/diff
/review
!bash scripts/test.sh --test tests/test_target.py
```

Security-sensitive change:

```bash
/review --mode security
/permissions
!uv run pytest tests/security
```

Large refactor:

```bash
/plan
/fork "inspect the test impact of this refactor"
/diff
/review
```
