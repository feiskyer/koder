"""Shared fixtures for next-renderer UI tests."""

from __future__ import annotations

import pytest

_XDG_DIRS = {
    "XDG_CONFIG_HOME": ".config",
    "XDG_DATA_HOME": ".local/share",
    "XDG_STATE_HOME": ".local/state",
    "XDG_CACHE_HOME": ".cache",
}

# Environment that changes UI presentation and must never leak in from the
# developer's shell. Tests that need one of these set it explicitly.
_PRESENTATION_ENV = (
    "KODER_UI_DEBUG",
    "KODER_UI_THEME",
    "COLORFGBG",
    "ITERM_PROFILE",
)


@pytest.fixture(autouse=True)
def _isolated_user_home(tmp_path_factory, monkeypatch):
    """Point HOME and XDG dirs at a fresh directory for every UI test.

    UI code reads ``~/.koder/vim_state.json``, ``keybindings.json`` and
    settings through ``Path.home()``; a developer's real state (for example
    vim mode enabled) must not change key handling under test.
    """
    home = tmp_path_factory.mktemp("ui-home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for name, relative in _XDG_DIRS.items():
        path = home / relative
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(name, str(path))
    for name in _PRESENTATION_ENV:
        monkeypatch.delenv(name, raising=False)

    from koder_agent.ui import theme

    theme.reset_theme()
    yield home
    theme.reset_theme()


@pytest.fixture
def color_terminal(monkeypatch):
    """Color assertions opt into a colored terminal regardless of the runner."""
    from koder_agent.ui import theme

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("KODER_UI_THEME", "dark")
    monkeypatch.delenv("NO_COLOR", raising=False)
    theme.reset_theme()
    yield
    theme.reset_theme()
