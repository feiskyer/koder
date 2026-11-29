"""Inspection and support command descriptors."""

INSPECTION_COMMAND_SPECS = {
    "diff": {"help_text": "Show pending diffs"},
    "context": {
        "help_text": "Inspect injected context; details includes the recent transcript",
    },
    "doctor": {"help_text": "Run environment diagnostics"},
    "help": {"help_text": "Show help for commands", "aliases": ("?",)},
    "export": {"help_text": "Export session artifacts"},
}
