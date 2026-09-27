"""Prompt readiness and launch environment shared by the ad-hoc tmux tests."""

from __future__ import annotations

import functools
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

# The composer row of the terminal UI (koder_agent/ui/host.py).
_COMPOSER_ROW = re.compile(r"^[ \t]*›(?:[ \t]|$)")
# Live startup notices: early input is editable, but commands would race startup.
_INITIALIZING = ("Initializing runtime", "Loading tools")


def prompt_ready(text: str) -> bool:
    """True when the composer is visible and runtime initialization has finished."""
    lines = text.splitlines()
    if any(line.strip().startswith(_INITIALIZING) for line in lines):
        return False
    return any(_COMPOSER_ROW.match(line) for line in lines)


def composer_text(text: str) -> str | None:
    """Text of the last composer row, or None when no composer row is visible."""
    rows = [line for line in text.splitlines() if _COMPOSER_ROW.match(line)]
    if not rows:
        return None
    return rows[-1].strip()[1:].strip()


@functools.cache
def _uv_dir(kind: str) -> str | None:
    uv = shutil.which("uv")
    if uv is None:
        return None
    result = subprocess.run([uv, kind, "dir"], capture_output=True, text=True, check=False)
    return result.stdout.strip() or None


def uv_env(home: Path) -> dict[str, str]:
    """Environment for ``uv run koder`` under a disposable HOME.

    uv otherwise resolves its managed interpreters and cache below the fake
    HOME: it downloads a fresh Python and recreates the checkout's ``.venv``
    around an interpreter that pytest deletes with ``tmp_path``. Pin the
    running test interpreter and environment and never sync.
    """
    env = {"HOME": str(home), "UV_PYTHON": sys.executable, "UV_NO_SYNC": "1"}
    if sys.prefix != sys.base_prefix:
        env["UV_PROJECT_ENVIRONMENT"] = sys.prefix
    for key, kind in (("UV_PYTHON_INSTALL_DIR", "python"), ("UV_CACHE_DIR", "cache")):
        value = _uv_dir(kind)
        if value:
            env[key] = value
    return env


def uv_env_prefix(home: Path) -> str:
    """``uv_env`` as shell assignments for a tmux shell-command launch."""
    return " ".join(f"{key}={shlex.quote(value)}" for key, value in uv_env(home).items())
