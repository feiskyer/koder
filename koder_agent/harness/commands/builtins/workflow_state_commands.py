"""Workflow state command descriptors."""

WORKFLOW_STATE_COMMAND_SPECS = {
    "memory": {"help_text": "Inspect memories and review AutoDream candidates"},
    "tasks": {"help_text": "Inspect active runtime tasks"},
    "clear": {"help_text": "Clear current workflow state", "aliases": ("new", "reset")},
    "exit": {"help_text": "Exit the active workflow", "aliases": ("quit",)},
}
