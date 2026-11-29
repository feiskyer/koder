"""Config-related command descriptors."""

CONFIG_COMMAND_SPECS = {
    "config": {"help_text": "Inspect active runtime configuration", "aliases": ("settings",)},
    "model": {"help_text": "Show or change the active model"},
    "theme": {"help_text": "Change terminal theme settings"},
    "keybindings": {"help_text": "Inspect and update interactive keybindings"},
    "env": {"help_text": "Inspect or set session environment variables"},
    "permissions": {
        "help_text": "Inspect permissions · session: list session approvals · revoke <n>",
    },
}
