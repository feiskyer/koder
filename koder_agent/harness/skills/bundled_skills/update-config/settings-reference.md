# Koder configuration reference

## Configuration surface

| File/command | Format | Holds | Scope |
|---|---|---|---|
| `~/.koder/config.yaml` | YAML | model (name, provider, api_key, base_url, reasoning_effort, small_model, prompt_cache), cli defaults, mcp_servers, skills dirs, voice, harness settings | user |
| `~/.koder/settings.json` | JSON | hooks, permissions, statusLine, sandbox, disableAllHooks | user, all projects |
| `.koder/settings.json` | JSON | same keys, committed to git | project, team-wide |
| `.koder/settings.local.json` | JSON | same keys, gitignored | project, this machine only |
| `~/.koder/permissions.json` | JSON | persisted interactive "always allow" rules (`PermissionStore`) | user |
| `~/.koder/hook-project-approvals.json` | JSON | SHA-256 trust approvals for project/local hooks (managed via `/hooks approve`) | user |
| `/env` / `~/.koder/session-env/<session-id>.sh` | shell exports | session-scoped environment variables for the active session and child commands | session |
| `~/.koder/managed-settings.json` | JSON | managed hooks and sandbox/disableAllHooks policy | local policy, inspect only |

## config.yaml precedence and env vars

For `config.yaml`-backed values, precedence is CLI arguments > environment
variables > config file > defaults. Key environment variables:

- `KODER_API_KEY`: universal key, overrides provider-specific keys.
- `KODER_BASE_URL`: custom endpoint.
- `KODER_MODEL`
- `KODER_REASONING_EFFORT`: `none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`.
- `KODER_SMALL_MODEL`
- `KODER_PROMPT_CACHE_MODE`, `KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL`: see below.

## Prompt cache

`model.prompt_cache.mode` is `auto` (default: confirmed provider strategies,
other endpoints pass through), `passthrough` (no Koder cache fields; provider
caching may still apply) or `prefix_only` (cache only the stable prefix; fails
before sending on routes without explicit breakpoints).
`model.prompt_cache.endpoint_protocol` declares what a configured `base_url`
accepts: `unknown` (default, built-in table), `anthropic_blocks`,
`openai_key_only`, `openai_breakpoints` or `implicit_prefix`. It never applies
to default provider endpoints or subscription routes. The env vars win over the
file even when empty; invalid values fail before any request.

If an endpoint rejects the declared fields with 400/422, Koder does not resend
the request and the error names the setting: reset `endpoint_protocol` to
`unknown` or set `mode` to `passthrough`. Gemini and non-Claude Vertex AI models
never get `cache_control`, whatever is declared.

If a config.yaml change does not take effect, check whether an env var or CLI
flag is shadowing it before editing anything.

## settings.json semantics

Settings files are not one global precedence chain. Permission rules live under
`permissions.allow` / `permissions.deny` as `"tool_name(content)"` strings, e.g.
`"run_shell(npm *)"`; matching deny rules are evaluated before matching allow
rules. Hooks, sandbox, and statusLine each have their own runtime loader, and
managed settings can disable or lock parts of the policy. Inspect `/hooks` or
`/sandbox status` when troubleshooting.

Hook config shape:

```json
{
  "hooks": {
    "PostToolUse": [
      { "matcher": "edit_file|write_file",
        "hooks": [ { "type": "command", "command": "npx prettier --write ." } ] }
    ]
  }
}
```

## Schema sources

- `config.yaml`: `koder_agent/config/models.py` (`KoderConfig`), extended by
  `koder_agent/harness/config/schema.py` (`RuntimeConfig`, including the
  `harness:` section).
- Hook events and payloads: `koder_agent/harness/hooks/runtime.py`.

If those paths are not in the working directory (Koder installed as a
package), locate the installed sources with run_shell:
`python3 -c "import koder_agent.config.models as m; print(m.__file__)"` and read
from the printed path. Unknown `config.yaml` and settings keys are ignored by
the current loaders unless runtime code explicitly reads them; invalid values
for known schema keys can raise validation errors.

## Validating and reloading

- JSON check: `python3 -c "import json; json.load(open('<file>'))"` via run_shell.
- YAML must load cleanly.
- Hook config changes in `.koder/settings.json` or `.koder/settings.local.json`
  are skipped until the user approves their current digest via `/hooks review`
  and `/hooks approve <digest>`.
- Model/provider config and the permission hierarchy are generally resolved at
  session/runtime setup, so they need a new session. Hooks, sandbox, and
  statusLine are read by their runtime helpers when invoked. `/env` applies to
  the active session.

## Anti-patterns

Writing a whole new settings.json around one key; putting hooks in
config.yaml; putting model/API keys or session env vars in settings.json;
"configuring" an automated behavior by writing it into memory; editing managed
policy files.
