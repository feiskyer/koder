"""Runtime command descriptors implemented by the interactive harness."""

RUNTIME_COMMAND_SPECS = {
    "add-dir": {"help_text": "Add a workspace directory to the active session"},
    "agents": {
        "help_text": "List, inspect, create, and manage local agents",
    },
    "brief": {"help_text": "Toggle brief-only assistant responses"},
    "btw": {"help_text": "Ask a quick side question using session context"},
    "fork": {"help_text": "Launch or resume a background subagent"},
    "goal": {"help_text": "Set or view the goal for a long-running task"},
    "hooks": {"help_text": "List and manage trust approvals for runtime hooks"},
    "init": {
        "help_text": "Create or update AGENTS.md from verified repository instructions",
    },
    "loop": {
        "help_text": "Create, list, and delete scheduled loop jobs",
        "aliases": ("schedule",),
    },
    "peers": {"help_text": "Create and manage local agent teams"},
    "plan": {"help_text": "Toggle read-only plan mode"},
    "pr-comments": {
        "help_text": "Render GitHub PR comments for the current branch",
        "aliases": ("pr_comments",),
    },
    "sandbox": {"help_text": "Inspect and configure sandbox settings"},
    "vault": {"help_text": "Manage process credential Vault and OAuth bindings"},
    "statusline": {"help_text": "Configure or clear the terminal status line"},
    "vim": {"help_text": "Toggle vim input mode"},
    "voice": {"help_text": "Configure or toggle provider-backed voice mode"},
}
