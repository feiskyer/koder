"""One process drives a session at a time; a second one is told who holds it."""

import json
import os
import subprocess
import sys

import pytest

from koder_agent.harness import session_presence
from koder_agent.harness.session_presence import SessionInUseError, claim, holder, holders, release


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("KODER_SESSION_TAKEOVER", raising=False)
    session_presence._claimed.clear()
    yield tmp_path
    session_presence._claimed.clear()


def _other_process():
    """A live process that is not this one."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def _write_claim(home, session_id, pid, kind="terminal"):
    path = session_presence._path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": pid, "kind": kind, "started_at": 1.0}))
    return path


def test_a_free_session_is_claimed_and_released(_home):
    assert claim("alpha", "terminal") is None
    assert holder("alpha") is None  # Our own claim is not somebody else's.
    stored = json.loads(session_presence._path("alpha").read_text())
    assert stored["pid"] == os.getpid() and stored["kind"] == "terminal"

    release("alpha")

    assert not session_presence._path("alpha").exists()


def test_a_session_held_by_a_live_process_is_refused_and_left_alone(_home):
    other = _other_process()
    try:
        path = _write_claim(_home, "alpha", other.pid, "web")

        found = claim("alpha", "terminal")

        assert found is not None and found.pid == other.pid and found.kind == "web"
        assert json.loads(path.read_text())["pid"] == other.pid
        assert holders(["alpha", "beta"]) == {"alpha": found}
        message = str(SessionInUseError("alpha", found))
        assert "the web client" in message and str(other.pid) in message
    finally:
        other.kill()
        other.wait()


def test_a_claim_left_by_a_dead_process_is_taken_over(_home):
    gone = _other_process()
    gone.kill()
    gone.wait()
    _write_claim(_home, "alpha", gone.pid)

    assert holder("alpha") is None
    assert claim("alpha", "web") is None
    assert json.loads(session_presence._path("alpha").read_text())["pid"] == os.getpid()


def test_takeover_can_be_forced_and_release_never_removes_another_claim(_home, monkeypatch):
    other = _other_process()
    try:
        path = _write_claim(_home, "alpha", other.pid)

        release("alpha")
        assert path.exists()

        monkeypatch.setenv("KODER_SESSION_TAKEOVER", "1")
        assert claim("alpha", "terminal") is None
        assert json.loads(path.read_text())["pid"] == os.getpid()
    finally:
        other.kill()
        other.wait()


def test_a_damaged_claim_and_an_unwritable_home_do_not_block_a_session(_home, monkeypatch):
    path = session_presence._path("alpha")
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    assert claim("alpha", "terminal") is None

    monkeypatch.setattr(session_presence, "_directory", lambda: _home / "file-not-dir" / "x")
    (_home / "file-not-dir").write_text("")
    assert claim("beta", "terminal") is None
