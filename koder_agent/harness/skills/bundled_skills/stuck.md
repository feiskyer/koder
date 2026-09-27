---
name: stuck
description: Get unstuck by diagnosing why the current approach keeps failing, then switching to a genuinely different one. Use after repeated failures on the same task, when retrying the same fix, or when progress has stalled.
---

You appear to be stuck. Stop pushing on the current approach. The goal is to
find the wrong assumption behind the failures and attack it from a different
direction, in this turn.

## Diagnose before switching

Switching approaches without a diagnosis usually reproduces the same failure in
a new form, so this comes first. A failing approach almost always encodes a
wrong assumption: the API works this way, the file is where you think it is,
the test failure means what you think it means, this library version supports
that flag. Get the precise failure (rerun the command via run_shell if you no
longer have the real output), list the assumptions the approach depends on, and
separate the ones you verified from the ones inherited from your own earlier
reasoning. Check the unverified ones first: read_file the real code,
grep_search for real usage, run the real command.

State it in a sentence or two: "The approach failed because I assumed X, and X
is false/unverified because Y." If you cannot name the broken assumption yet,
your next move is gathering the evidence that would reveal it, not another try.

## Pick a genuinely different approach

Consider about three alternatives that each rest on a different assumption. If
the broken assumption would sink an alternative too, it is a variation (same
plan, tweaked flag, one more log line), not an alternative. Useful axes:

- Different layer: fix the caller instead of the callee; change config instead of code.
- Different information source: read the library source or docs (web_fetch)
  instead of inferring behavior; add instrumentation instead of reasoning about state.
- Different decomposition: reduce to a minimal reproduction; do the change by
  hand once to learn its shape before automating it.
- Fresh eyes: delegate a focused investigation via task_delegate with a
  self-contained prompt, so the subagent is not anchored on your failed attempts.

Choose the one that best attacks the diagnosed assumption, say in a sentence
why, and execute it now. Ending your message with a plan or "I will try X next"
is the stalling pattern this skill exists to break.

## When to escalate

Only if the chosen alternative also genuinely fails, stop and give the user a
blocker report: the goal, each approach tried with its exact failure output,
the assumption you now believe is broken, and the specific decision or
information you need from them. "It doesn't work" is not a blocker report.

If you notice yourself reasoning "one more retry", "probably a flake", "just
one more small edit", or "the tool must be wrong", read
`${KODER_SKILL_DIR}/stuck/rationalizations.md`; those thoughts usually mean
you are still stuck.
