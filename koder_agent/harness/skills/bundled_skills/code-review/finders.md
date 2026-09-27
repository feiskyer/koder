# Code review: finder angles and verdict rules

Used at medium and high effort. Give each finder the full diff text, the repo
root, its angle brief, and the finder instructions below. Each finder returns up
to 6 candidates, each with `file`, `line`, a one-line `summary`, and a concrete
`failure_scenario`.

## Angles

Choose the relevant angles from A-D for medium effort. At high effort, also
consider E-F where the diff reaches security or concurrent/stateful behavior.

- **A — line-by-line diff scan.** Read every hunk line by line, then
  `read_file` the enclosing function for each hunk; bugs on unchanged lines of
  a touched function are in scope. For every line ask what input, state,
  timing, or platform makes it wrong.
- **B — removed-behavior audit.** For every line the diff deletes or replaces,
  name the invariant or behavior it enforced, then search the new code
  (`grep_search`) for where that behavior is re-established. If it is not
  found, that is a candidate: a removed guard, a dropped error path, a narrowed
  validation, a deleted test covering a real case.
- **C — edge and error paths.** Walk each changed function through its unhappy
  paths: empty/None/zero inputs, boundary indices, error returns and
  exceptions, timeouts, partial failures, cleanup on early exit. Flag paths the
  change breaks or forgets.
- **D — conventions vs repo standards.** Locate the standards that govern the
  changed files: the repo-root AGENTS.md plus any AGENTS.md in an ancestor
  directory of a changed file (`glob_search`). Flag a violation only with the
  exact rule quoted, its source file cited, and the breaking diff line quoted.
  No "spirit of the doc" inferences; if no standard applies, return nothing.
- **E — security (high only).** Injection (SQL/shell/path/template), missing or
  weakened authn/authz checks, secrets or tokens written to logs or disk,
  unsafe deserialization, SSRF, path traversal, crypto misuse. Only issues this
  diff introduces or re-exposes.
- **F — concurrency and state (high only).** Shared mutable state without
  synchronization, check-then-act races, missing or shrunk lock scope, async
  tasks whose results or exceptions are never awaited, caches or singletons
  mutated per request, ordering assumptions between callbacks, reentrancy.

If two angles flag the same line for different reasons, keep both; one angle's
conclusion should not suppress another's.

## Finder instructions (embed in every finder prompt)

Report anything that might be a real bug. Deduplication and judgment happen in
the verify phase, not inside the finder. Do not pre-filter for politeness, drop
a candidate because you are only 60% sure, or soften a summary to hedge: finders
that silently drop half-believed candidates bypass verification and are the main
cause of missed bugs. Every candidate still needs a concrete failure scenario;
"this looks suspicious" with no failing input is not a candidate.

## Verifying at medium

Read the actual code for each candidate rather than trusting the finder's
summary. Keep it only if you can state the failing input or state and point at
`file:line` evidence in the current code. Drop it if the code does not say what
the finder claims, or a guard elsewhere handles it (note the guard's
`file:line` to yourself before dropping).

## Verdicts at high

- **CONFIRMED** — you can name the triggering inputs/state and the wrong output
  or crash, and you quoted evidence both ways: the line(s) that prove the bug
  and the place a disproving guard would live, showing it is absent.
- **PLAUSIBLE** — the mechanism is real but the trigger is uncertain (timing,
  environment, config). Prefer PLAUSIBLE to dropping for races, None on a
  rare-but-reachable path, falsy-zero treated as missing, a boundary off-by-one
  the code does not exclude, retry/partial-failure behavior. State what would
  confirm it.
- **Drop** only when refutation can be built from the code: the code does not
  say that (quote the actual line), it is provably impossible
  (type/constant/invariant), or a guard in this same diff handles it (cite the
  guard's `file:line`).
