"""Config-related command descriptors."""

CONFIG_COMMAND_SPECS = {
    "config": {"help_text": "Inspect and update runtime configuration", "aliases": ("settings",)},
    "model": {"help_text": "Show or change the active model"},
    "theme": {"help_text": "Change terminal theme settings"},
    "keybindings": {"help_text": "Inspect and update interactive keybindings"},
    "output-style": {"help_text": "Inspect and update terminal output styling"},
    "permissions": {
        "help_text": "Inspect permissions · session: list session approvals · revoke <n>",
        "aliases": ("allowed-tools",),
    },
}
