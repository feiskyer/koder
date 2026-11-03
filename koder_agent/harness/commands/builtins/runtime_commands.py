"""Runtime command descriptors implemented by the interactive harness."""

RUNTIME_COMMAND_SPECS = {
    "add-dir": {"help_text": "Add a workspace directory to the active session"},
    "advisor": {"help_text": "Run an advisor review over session and git context"},
    "agents": {
        "help_text": "List, inspect, create, and manage local agents",
        "aliases": ("assistant",),
    },
    "brief": {"help_text": "Toggle brief-only assistant responses"},
    "btw": {"help_text": "Ask a quick side question using session context"},
    "color": {"help_text": "Set the current session color"},
    "feedback": {"help_text": "Capture feedback with repository context", "aliases": ("bug",)},
    "fork": {"help_text": "Launch or resume a background subagent"},
    "goal": {"help_text": "Set or view the goal for a long-running task"},
    "hooks": {"help_text": "List configured runtime hooks"},
    "init": {
        "help_text": "Create or update AGENTS.md from verified repository instructions",
        "aliases": ("init-explore",),
    },
    "magic-docs": {
        "help_text": "Inspect or refresh tracked Magic Docs",
        "aliases": ("magic_docs",),
    },
    "loop": {
        "help_text": "Create, list, and delete scheduled loop jobs",
        "aliases": ("schedule",),
        "alias_arguments": {"schedule": ("list",)},
    },
    "onboarding": {"help_text": "Show local setup checklist status"},
    "peers": {"help_text": "Create and manage local agent teams"},
    "plan": {"help_text": "Enter read-only plan mode"},
    "pr-comments": {
        "help_text": "Render GitHub PR comments for the current branch",
        "aliases": ("pr_comments",),
    },
    "release-notes": {"help_text": "Show recent Koder release notes or commits"},
    "sandbox": {"help_text": "Inspect and configure sandbox settings"},
    "vault": {"help_text": "Unlock or lock this process's credential Vault"},
    "statusline": {"help_text": "Configure or clear the terminal status line"},
    "vim": {"help_text": "Toggle vim input mode"},
    "voice": {"help_text": "Configure or toggle provider-backed voice mode"},
}
