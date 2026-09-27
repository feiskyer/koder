"""Workflow review command descriptors."""

WORKFLOW_REVIEW_COMMAND_SPECS = {
    "review": {
        "help_text": "Review a diff with a read-only agent; modes: code, security, spec",
        "aliases": ("code-review", "security-review", "review-spec"),
        "alias_arguments": {
            "security-review": ("--mode", "security"),
            "review-spec": ("--mode", "spec"),
        },
    },
    "compact": {"help_text": "Compact the active conversation state"},
    "branch": {"help_text": "Inspect or create working branches"},
    "rewind": {"help_text": "Rewind recent workflow state", "aliases": ("checkpoint",)},
}
