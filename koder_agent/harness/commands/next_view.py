"""Slash-command presentation for the next renderer (§11.3–§11.5).

Pure builders: the ``/`` menu order and visibility, the ``/help`` view with
next keybindings, and the ``/status`` card. Command execution and the legacy
presentation stay in :mod:`koder_agent.harness.commands.interactive`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from rich.console import Group, RenderableType
from rich.text import Text

from koder_agent.ui.theme import rich_style

__all__ = [
    "HIDDEN_MENU_COMMANDS",
    "MENU_PRIORITY",
    "SHORTCUT_GROUPS",
    "menu_display",
    "order_menu_commands",
    "render_help",
    "render_status_card",
]

# Most-used commands first; everything else follows alphabetically.
MENU_PRIORITY: tuple[str, ...] = (
    "help",
    "clear",
    "resume",
    "model",
    "status",
    "compact",
    "init",
    "diff",
    "review",
    "code-review",
    "mcp",
    "permissions",
    "config",
    "context",
    "usage",
    "cost",
    "agents",
    "skills",
    "plan",
    "memory",
    "doctor",
    "vim",
    "exit",
)

# Internal, diagnostic or duplicate spellings. Still executable when typed;
# only left out of the ``/`` menu and the help overview.
HIDDEN_MENU_COMMANDS: frozenset[str] = frozenset(
    {
        "backfill-sessions",
        "ctx_viz",
        "debug-tool-call",
        "issue",
        "pr_comments",
        "summary",
    }
)

# Same source as the ``?`` overlay: (group, ((keys, action), ...)).
SHORTCUT_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Compose",
        (
            ("enter", "send · steers while Koder works"),
            ("ctrl+j", "newline (also shift+enter, alt+enter)"),
            ("↑ ↓", "history"),
            ("ctrl+r", "search history"),
            ("tab / →", "accept suggestion"),
            ("@", "mention a file"),
            ("!", "run a shell command"),
            ("/", "commands"),
        ),
    ),
    (
        "Session",
        (
            ("esc", "interrupt and send steer · close"),
            ("ctrl+c", "interrupt · clear draft · twice to exit"),
            ("ctrl+d", "exit on an empty draft"),
            ("alt+↑", "edit a queued message"),
        ),
    ),
    (
        "Details",
        (
            ("ctrl+o", "open details"),
            ("?", "shortcuts (empty draft)"),
        ),
    ),
)

_HELP_COMMAND_COUNT = 12


def order_menu_commands(commands: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Curated ``/`` menu order with internal commands hidden."""
    visible = {
        name: description for name, description in commands if name not in HIDDEN_MENU_COMMANDS
    }
    rank = {name: index for index, name in enumerate(MENU_PRIORITY)}
    return sorted(
        visible.items(),
        key=lambda item: (rank.get(item[0], len(rank)), item[0]),
    )


def menu_display(command: str, query: str) -> list[tuple[str, str]]:
    """Menu label fragments with the typed prefix in bold."""
    if query and command.startswith(query):
        return [("bold", "/" + query), ("", command[len(query) :])]
    return [("", "/" + command)]


def _key_rows(
    rows: Sequence[tuple[str, str]], *, key_width: int, key_style: str = "accent"
) -> Text:
    """Aligned ``key  value`` lines without trailing padding (§11.2 spacing)."""
    text = Text()
    for index, (key, value) in enumerate(rows):
        if index:
            text.append("\n")
        text.append("  ")
        text.append(key.ljust(key_width), style=rich_style(key_style))
        text.append("  ")
        text.append(value, style=rich_style("text"))
    return text


def _summary(description: str, limit: int = 60) -> str:
    """One short line: the first sentence, clipped with an ellipsis."""
    line = " ".join(description.split())
    sentence = line.split(". ", 1)[0].rstrip(".")
    if len(sentence) > limit:
        sentence = sentence[: limit - 1].rstrip() + "…"
    return sentence


def render_help(commands: Iterable[tuple[str, str]]) -> RenderableType:
    """``/help`` for next: shortcuts by group, then the common commands."""
    heading = "bold"
    parts: list[RenderableType] = [Text("Koder · shortcuts and commands", style="bold")]
    key_width = max(len(key) for _group, rows in SHORTCUT_GROUPS for key, _ in rows)
    for group, rows in SHORTCUT_GROUPS:
        parts.append(Text(""))
        parts.append(Text(group, style=heading))
        parts.append(_key_rows(rows, key_width=key_width))

    common = order_menu_commands(commands)[:_HELP_COMMAND_COUNT]
    if common:
        parts.append(Text(""))
        parts.append(Text("Commands", style=heading))
        width = max(key_width, max(len(name) + 1 for name, _ in common))
        rows = [(f"/{name}", _summary(desc)) for name, desc in common]
        parts.append(_key_rows(rows, key_width=width))
    parts.append(Text(""))
    parts.append(
        Text("Type / for all commands · /help <command> for details", style=rich_style("muted"))
    )
    return Group(*parts)


def render_status_card(rows: Sequence[tuple[str, str]]) -> RenderableType:
    """``/status`` as an aligned key/value card."""
    key_width = max((len(key) for key, _ in rows), default=0)
    return Group(
        Text("Status", style="bold"),
        _key_rows(rows, key_width=key_width, key_style="muted"),
    )
