---
name: init-verifiers
description: Create a project-specific runtime verification skill from a verified launch and acceptance workflow.
argument-hint: "[surface or feature]"
disable-model-invocation: true
---

Create a verifier skill for $ARGUMENTS. If no surface is specified, identify
the project's main public interface from its instructions and manifests.

First inspect the repository's launch, test, isolation, and cleanup instructions.
Identify a small safe interaction that exercises the requested behavior. Run
that interaction only within the user's authorization; do not contact real
services, install dependencies, or broaden permissions just to complete this skill.

Save the verified workflow in `.koder/skills/verifier-<surface>/SKILL.md`:

- A specific description saying when the verifier applies.
- Exact launch and readiness commands supported by the repository.
- The user-facing inputs, observable outputs, and acceptance criteria.
- Required isolated state, credentials or tools, and cleanup.
- A report separating verified, failed, and unverified claims.

Preserve existing verifier files. Update one only when requested, keeping
unrelated project-specific instructions. Never substitute generic “start the
server” steps for a recipe you could not establish. If access prevents runtime
verification, report the missing prerequisite and leave any draft explicitly
unverified.

Do not add broad `allowed-tools` rules. Existing runtime permissions continue
to apply; a saved verifier is not authorization for future mutations.
