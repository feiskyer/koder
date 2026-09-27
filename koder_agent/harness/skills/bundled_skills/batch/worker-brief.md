# Worker briefs and result tracking

## What each brief contains

The worker sees none of your context, so each prompt is fully self-contained:

- The overall goal: the user's instruction, verbatim.
- This unit's task: title, exact file paths, and the precise change to make.
- The codebase conventions you discovered that the worker must follow.
- The verification recipe, copied verbatim, with the instruction to actually
  run it and report the observed output.
- The required report shape, ending with a single status line:
  `UNIT: <title> — DONE | FAILED — <one-line evidence or reason>`

Tell workers not to commit, since you integrate at the end, and not to touch
files outside their unit's list; overlapping edits are how parallel work
corrupts itself.

## Tracking results

Update each unit's todo with todo_write as results return, and keep a status
table for the user:

| # | Unit | Status | Evidence |
|---|------|--------|----------|

Use the `UNIT:` line to track results, then inspect the actual changes and
verification evidence. A status label alone proves nothing; recover missing
evidence before accepting the unit. For a failed unit, read the output and
either retry once with a corrected brief or fix it yourself. Do not silently
drop a unit.
