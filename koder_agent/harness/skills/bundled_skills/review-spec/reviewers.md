# Review-spec: standards sources and reviewer briefs

## Standards sources to collect

List everything in the repo that documents how code should be written, and pass
the relevant files to the Standards reviewer:

- `AGENTS.md` at the repo root, plus any `AGENTS.md` in an ancestor directory
  of a changed file (`glob_search`).
- `CONTRIBUTING.md`, `STYLE.md`, `STANDARDS.md`, and style guides under
  `docs/`.
- Lint and formatter configs (`.editorconfig`, ruff/eslint/prettier configs,
  `pyproject.toml` tool sections). These encode enforced standards; note them,
  but do not re-check what the tooling already enforces.
- Conventions evident in code neighboring the changed files. A pattern counts
  as a standard only when it is near-universal.

## Standards reviewer brief

Read the standards sources listed for you, then walk the diff. For each
violation, cite the standard's source (file plus section or rule) and the
offending `file:line` in the diff. A finding without a documented rule or a
dominant codebase convention behind it is taste, not a standards violation, so
leave it out. Distinguish hard violations from judgment calls, and skip
anything the lint/format tooling already enforces.

## Spec reviewer brief

Read the spec, extract its concrete requirements as a checklist, then walk the
diff against it. Mark each requirement **met / partially met / not met /
cannot determine**, with `file:line` evidence for met items and a statement of
exactly what is missing for the others. Separately flag implemented behavior
the spec did not ask for (scope creep), quoting the diff hunk; keep scope creep
out of the requirements checklist.
