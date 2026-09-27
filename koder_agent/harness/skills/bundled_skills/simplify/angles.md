# Simplify review angles

Each finding reports `file`, `line`, a one-line summary, and the concrete cost
(what is duplicated, wasted, or harder to maintain). Stay on quality; do not
report correctness bugs.

## Reuse

Flag new code that re-implements something the codebase already has. Use
grep_search over shared/utility modules and files adjacent to the change to
find existing helpers, and name the existing helper to call instead. A reuse
finding without a named replacement is not a finding.

## Simplification

Flag unnecessary complexity the diff adds: needless indirection, redundant or
derivable state, copy-paste with slight variation, deep nesting, dead branches
or dead code left behind, over-general abstractions with exactly one caller.
Name the simpler form that does the same job.

## Efficiency

Flag obvious wasted work the diff introduces on hot paths only: redundant
computation or repeated I/O in loops, independent operations run sequentially
that could batch, blocking work added to startup. Name the cheaper
alternative. Do not micro-optimize cold paths; that is churn, not cleanup.

## Altitude

Check each change sits at the right level of abstraction. Special cases
layered onto shared infrastructure signal the fix is not deep enough; prefer
generalizing the underlying mechanism. Inline single-use helpers that only add
a name to three lines; extract genuinely repeated logic that the diff copies a
second or third time.
