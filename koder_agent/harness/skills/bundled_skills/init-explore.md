---
name: init-explore
description: Create or refresh AGENTS.md from the actual codebase (build/test commands and cross-file architecture). Use when asked to initialize, generate, or update AGENTS.md for a repository.
argument_hint: "[extra focus]"
disable_model_invocation: true
---

Analyze this codebase and write an AGENTS.md that future Koder instances will read at the start
of every session in this repository. Extra focus from the user: $ARGUMENTS (ignore if empty).

Because AGENTS.md is loaded every session, every line costs context. A good one is short and
contains only what an agent can't cheaply work out on its own.

## What belongs in it

- **Commands**: build, lint, test, and especially how to run a single test. Take each one from
  real files (package.json, pyproject.toml, Makefile, CI workflows, README) and ship only
  commands you found evidence for.
- **Big-picture architecture**: how the major pieces connect, where control flows, which modules
  own which responsibilities; the things that take several files to understand. Skip anything
  visible from one file or the directory listing.
- **Contextual pointers**, not blanket rules. "Use `docs/database.md` for schema changes" helps
  an agent when it matters; "read `docs/database.md` before every edit" costs context on every
  unrelated task.
- **Pre-authorized safe workflows**, where the repo supports them. If local tests run against
  disposable fixtures, say so ("local tests use disposable fixtures; run them and fix failures
  without asking") so the agent doesn't stop to ask permission for safe work. Only state this
  when the evidence supports it; don't pre-authorize anything touching shared or production
  resources.
- **Project-specific gotchas** you found evidence for: a required env var, a generated file not
  to edit by hand, a non-obvious setup step.

## What to leave out

- Generic advice ("write tests", "handle errors gracefully", "never commit secrets") and
  reminders to run tests or verify work; a capable agent already does that, and the nagging
  crowds out project-specific content.
- File-by-file listings or anything obvious from the tree.
- Invented sections ("Tips for Development", "Common Tasks") not backed by files you read.

## Existing material

- If AGENTS.md exists, improve it against the current codebase rather than regenerating it: fix
  stale commands, prune dead sections, add what's missing.
- If other agent config files exist (.cursorrules, .cursor/rules/,
  .github/copilot-instructions.md, CLAUDE.md), or a README, carry over the project facts that
  matter.

Start the file with:

```
# AGENTS.md

This file provides guidance to Koder and other AI agents when working with this repository.
```

When done, give the user a brief summary of what you wrote or changed and why, naming the source
file each command came from.
