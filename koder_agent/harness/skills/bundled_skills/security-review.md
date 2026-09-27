---
name: security-review
description: Security review of the pending branch changes, reporting only high-confidence exploitable vulnerabilities the diff introduces. Use when asked for a security review or vulnerability check before merging.
argument_hint: "[optional focus area]"
---

Do a focused security review of the pending changes on the current branch, as a senior
security engineer would in a merge review. Focus area, if given: $ARGUMENTS

## Scope

Only security implications newly introduced or re-exposed by these changes are in scope.
Pre-existing vulnerabilities in untouched code, general code quality, style, and
best-practice gaps are out of scope.

## Confidence bar

A short list of real findings is worth more than a long list of maybes, because false
positives train readers to ignore the report. Flag an issue only when you are more than 80%
confident it is exploitable: there is a concrete path from attacker-controlled input to
impact, and a security engineer would confidently raise it in review.

Do not report these, even when they look relevant:

- Denial of service or resource exhaustion of any kind (memory, CPU, file descriptors, regex DoS)
- Rate limiting or service-overload concerns
- Secrets or credentials already stored on disk (a separate config review handles those)
- Theoretical issues without a specific path to exploitation
- Missing hardening; code is not required to implement every best practice
- Findings confined to tests, test fixtures, or documentation files
- Attacks that require control of environment variables or CLI flags, which are trusted
- Vulnerabilities from outdated third-party dependencies (managed separately)
- Missing auth checks in client-side code; the server side is responsible for validation

## Categories to examine

- **Injection:** SQL injection, command injection in subprocess or shell calls, XSS
  (reflected, stored, DOM-based), template injection, path traversal in file operations
- **Authentication and authorization:** auth bypass logic, privilege escalation, session
  management flaws, token validation errors, authorization checks that can be skipped
- **Crypto misuse:** weak algorithms, broken randomness, improper key handling, certificate
  validation bypasses, hardcoded keys introduced by this diff
- **Unsafe deserialization and code execution:** pickle/YAML deserialization of untrusted
  data, eval/exec on dynamic input, unsafe reflection or dynamic imports
- **Sensitive-data exposure:** secrets or PII newly written to logs or responses, debug
  output leaking internal state, API responses returning more than intended

A vulnerability exploitable only from the local network can still be High severity.

## Method

**Gather the diff first.** Use `git_command` with this fallback chain:

1. `git diff @{upstream}...HEAD` if an upstream is set
2. No upstream: `git diff origin/main...HEAD`, or `git diff main...HEAD` if `origin/main`
   does not exist
3. Empty or refs missing: `git diff HEAD~1`

Then add `git diff HEAD` so uncommitted working-tree changes are in scope, since reviews
often run before the commit. Also collect `git status --short` and `git log --oneline` for
the range.

**Understand how input reaches the changed code.** With `grep_search` and `glob_search`,
find the callers of changed functions, where user or network input enters those paths, the
codebase's existing sanitization and validation patterns, and the security frameworks in
use. New code that bypasses an established sanitization pattern is a strong signal. For a
large diff, delegate this tracing via `task_delegate` with a self-contained prompt naming
the exact files and entry points to trace.

**Analyze each changed file.** Read the hunks and their enclosing functions with
`read_file`, and trace data from untrusted input to sensitive sinks (queries, shell calls,
file paths, rendered output, deserializers). For each hunk, ask whether it crosses a
privilege boundary, adds a new sink for untrusted data, or weakens an existing check. This
is a read-only review: code reading is enough to judge exploitability, so do not run
exploits or write files.

**Filter, then report.** Re-check every candidate against the exclusions and the 80% bar
and discard what falls short.

## Report format

Each finding:

```
# Vuln 1: <category>: `path/to/file.py:42`

* Severity: High | Medium
* Description: <what is wrong, referencing the exact code>
* Exploit Scenario: <concrete attacker steps from input to impact>
* Recommendation: <specific fix, ideally matching the codebase's existing patterns>
```

High means directly exploitable, leading to code execution, data breach, or auth bypass.
Medium means significant impact that requires specific preconditions; include these only
when the preconditions are obvious and concrete. Low findings are not reported.

If nothing clears the bar, the report is:

```
# Security Review

No high-confidence security findings introduced by these changes.
```

That is a successful review. The final reply contains the markdown report and nothing else.
