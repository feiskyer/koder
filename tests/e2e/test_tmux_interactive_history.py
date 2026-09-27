from __future__ import annotations

import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from tests.e2e.tmux_prompt import composer_text, prompt_ready, uv_env_prefix

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _tmux(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["tmux", *args],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )


def _launch(session: str, *, home: Path) -> None:
    (home / ".koder").mkdir(parents=True, exist_ok=True)
    _tmux(
        "new-session",
        "-d",
        "-s",
        session,
        f"export {uv_env_prefix(home)} && cd {PROJECT_ROOT} && uv run koder",
    )


def _capture(session: str) -> str:
    return _tmux("capture-pane", "-pS", "-200", "-t", session).stdout


def _send(session: str, command: str) -> str:
    _tmux("send-keys", "-t", session, command, "C-m")
    time.sleep(1.0)
    return _capture(session)


def _send_keys(session: str, *keys: str, wait: float = 1.0) -> str:
    _tmux("send-keys", "-t", session, *keys)
    time.sleep(wait)
    return _capture(session)


def _wait_for_output(session: str, expected: str, *, timeout: float = 8.0) -> str:
    deadline = time.time() + timeout
    last_output = ""
    while time.time() < deadline:
        last_output = _capture(session)
        if expected in last_output:
            return last_output
        time.sleep(0.5)
    return last_output


def _wait_for(session: str, predicate, *, timeout: float = 8.0) -> str:
    deadline = time.time() + timeout
    last_output = ""
    while time.time() < deadline:
        last_output = _capture(session)
        if predicate(last_output):
            return last_output
        time.sleep(0.5)
    return last_output


def _wait_for_prompt(session: str, *, timeout: float = 10.0) -> str:
    deadline = time.time() + timeout
    last_output = ""
    while time.time() < deadline:
        last_output = _capture(session)
        trailing_lines = "\n".join(last_output.splitlines()[-8:])
        if prompt_ready(trailing_lines):
            return last_output
        time.sleep(0.5)
    return last_output


def _latest_prompt_text(output: str) -> str:
    return composer_text(output) or ""


def _output_lines(output: str, text: str) -> int:
    """Rows showing exactly ``text``: shell output, not the echoed command."""
    return len(re.findall(rf"(?m)^{re.escape(text)}[ \t]*$", output))


def test_tmux_interactive_history_up_arrow_resets_after_clear(tmp_path):
    if shutil.which("tmux") is None:
        import pytest

        pytest.skip("tmux is not available")

    session = f"koder-e2e-history-{uuid.uuid4().hex[:8]}"
    home = tmp_path / "home"
    home.mkdir()

    try:
        _launch(session, home=home)
        _wait_for_prompt(session)

        _send(session, "!printf up_history_seed")
        output = _wait_for(session, lambda text: _output_lines(text, "up_history_seed") == 1)
        assert _output_lines(output, "up_history_seed") == 1

        output = _send_keys(session, "Up")
        assert _latest_prompt_text(output) == "!printf up_history_seed"

        # Ctrl+U clears the recalled draft (Ctrl+D deletes forward).
        _send_keys(session, "C-u")
        _send(session, "/clear")
        output = _wait_for_output(session, "Cleared · new session")
        assert _latest_prompt_text(output) == ""

        output = _send_keys(session, "Up")
        assert _latest_prompt_text(output) == ""
    finally:
        subprocess.run(
            ["tmux", "kill-session", "-t", session],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
        )


def test_tmux_interactive_ctrl_r_replays_previous_command(tmp_path):
    if shutil.which("tmux") is None:
        import pytest

        pytest.skip("tmux is not available")

    session = f"koder-e2e-search-{uuid.uuid4().hex[:8]}"
    home = tmp_path / "home"
    home.mkdir()

    try:
        _launch(session, home=home)
        _wait_for_prompt(session)

        _send(session, "!printf ctrlr_seed")
        output = _wait_for(session, lambda text: _output_lines(text, "ctrlr_seed") == 1)
        assert _output_lines(output, "ctrlr_seed") == 1

        _send_keys(session, "C-r")
        output = _send_keys(session, "seed")
        assert "I-search backward: seed" in output
        assert _latest_prompt_text(output) == "!printf ctrlr_seed"

        # Enter accepts the match into the composer for review; it does not send.
        output = _send_keys(session, "Enter")
        assert "I-search backward" not in output
        assert _latest_prompt_text(output) == "!printf ctrlr_seed"
        assert _output_lines(output, "ctrlr_seed") == 1

        _send_keys(session, "Enter")
        output = _wait_for(session, lambda text: _output_lines(text, "ctrlr_seed") == 2)
        assert _output_lines(output, "ctrlr_seed") == 2
        assert _latest_prompt_text(output) == ""
    finally:
        subprocess.run(
            ["tmux", "kill-session", "-t", session],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
        )
