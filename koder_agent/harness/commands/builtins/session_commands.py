"""Session-related command descriptors."""

SESSION_COMMAND_SPECS = {
    "session": {
        "help_text": "Inspect the current session; summary, history, or transcript shows details",
        "aliases": ("summary", "thinkback", "thinkback-play"),
        "alias_arguments": {
            "summary": ("summary",),
            "thinkback": ("history",),
            "thinkback-play": ("transcript",),
        },
    },
    "resume": {"help_text": "Resume a previous session", "aliases": ("continue",)},
    "rename": {"help_text": "Rename the active session"},
    "status": {"help_text": "Show runtime status"},
    "usage": {
        "help_text": "Show token and cost totals; details includes tool and per-model activity",
        "aliases": ("cost", "insights"),
        "alias_arguments": {"insights": ("details",)},
    },
    "effort": {"help_text": "Show or change reasoning effort"},
    "reasoning": {"help_text": "Show or change reasoning display"},
}
