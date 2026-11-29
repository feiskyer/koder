---
name: remember
description: Save durable facts, preferences, or corrections to Koder memory when the user asks to remember or establishes lasting guidance.
argument_hint: "<what to remember>"
---

Save the following to persistent memory: $ARGUMENTS
If no explicit argument was passed (or `$ARGUMENTS` is empty/unexpanded), use
the durable fact, preference, or correction from the user's current request;
only ask the user to clarify if it is genuinely unclear what should be saved.

Done means: the fact lives in exactly one memory file, `MEMORY.md` points to it, and no
existing memory contradicts or duplicates it.

## Format

Memories live in `.koder/memory/` for the project, or `~/.koder/memory/` for facts about the
user that apply across projects. Each memory is one markdown file holding one fact, with YAML
frontmatter that Koder's retrieval parses:

```markdown
---
type: user | feedback | project | reference
description: one-line summary, used to decide relevance during recall
---

The fact, plus the context needed to apply it.
```

- `user`: who the user is (role, expertise, lasting preferences).
- `feedback`: guidance on how you should work, both corrections and confirmed approaches.
- `project`: ongoing work, goals, or constraints not derivable from the code or git history.
- `reference`: pointers to external resources (URLs, dashboards, tickets).

For `feedback` and `project`, include the reason (a `Why:` line) and how to act on it next time
(an `Apply:` line). A rule without its rationale tends to get misapplied in edge cases.

Use a kebab-case filename that names the fact, e.g. `.koder/memory/prefers-uv-over-pip.md`.
Split compound requests into separate files.

`MEMORY.md` in the same directory is an index, not a memory: one line per memory, in the form
`- <description>: <relative path>`, with no memory content. Create it if missing, and whenever
you add, update, or delete a memory file, change its index line to match so the two never drift.

## Judgment calls

- Check first. Read `MEMORY.md` and search the memory directory for the topic. If a memory
  already covers it, update that file instead of adding a second one. If an existing memory is
  now wrong, delete the file and its index line; a wrong memory is worse than none.
- Skip what the repo already records: code structure, past fixes, git history, anything in
  AGENTS.md, and transient session state ("tests are failing right now"). If the fact is a team
  convention, suggest adding it to AGENTS.md instead.
- The description is the retrieval key, so make it specific: "run integration tests with
  `make itest`, not pytest directly" rather than "notes about testing".

Finish by reporting the file path, type, and description, and one line on when this memory
will change future behavior.
