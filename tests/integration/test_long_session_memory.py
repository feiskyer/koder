"""J15 long-session memory gate (opt-in: ``--soak``, several minutes).

Real ``koder`` from this checkout, next renderer, on a private PTY against the
stdlib soak provider (tests/fixtures/tui_acceptance/soak_provider.py). Each
turn returns a 24 KiB Markdown body, so normal auto-compaction runs about every
six turns with the product's own 128k-window rules. After every settled turn
the physical footprint of the whole application process tree is sampled; the
run must satisfy ``scripts.tui_acceptance.memory_budget.Budget``: a 512 MiB
ceiling, no post-compaction value more than 24 MiB above the median of the
previous 8, and after 24 warm-up compactions a median of the last 8 no more
than 24 MiB above the median of compactions 25-32. Rationale and recorded
curves: J15-memory.md.

``--soak-turns`` (default 300, about 50 compactions and 9 minutes on an
M-series Mac) scales the run; fewer than 40 compactions is "insufficient".
Run: ``bash scripts/test.sh --test tests/integration/test_long_session_memory.py --soak``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pty
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path

import pytest

from scripts.tui_acceptance import memory_budget

if sys.platform not in ("darwin", "linux"):  # pragma: no cover - POSIX PTY only
    pytest.skip("POSIX PTY and footprint required", allow_module_level=True)

import fcntl  # noqa: E402

pytestmark = pytest.mark.soak

ROOT = Path(__file__).resolve().parents[2]
PROVIDER_PATH = ROOT / "tests/fixtures/tui_acceptance/soak_provider.py"
_spec = importlib.util.spec_from_file_location("_koder_j15_provider", PROVIDER_PATH)
provider = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provider)

BYTES_PER_TURN = 24576
TURN_SECONDS = 120.0
QUIET_SECONDS = 1.2


class Session:
    def __init__(self, tmp_path: Path, run_id: str, turns: int):
        self.root = tmp_path
        self.run_id = run_id
        for name in ("home", "tmp", "config", "data", "cache", "repo"):
            (tmp_path / name).mkdir()
        (tmp_path / "repo/AGENTS.md").write_text("Synthetic J15 workspace.\n", encoding="utf-8")
        ready = tmp_path / "provider.ready"
        self.provider = subprocess.Popen(
            [
                sys.executable,
                str(PROVIDER_PATH),
                "--directory",
                str(tmp_path / "provider"),
                "--ready-file",
                str(ready),
                "--run-id",
                run_id,
                "--turns",
                str(turns),
                "--output-bytes",
                str(BYTES_PER_TURN),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.app = None
        deadline = time.monotonic() + 10
        while not (ready.exists() and ready.read_text().strip()):
            assert time.monotonic() < deadline, "soak provider did not start"
            assert self.provider.poll() is None, "soak provider exited"
            time.sleep(0.05)
        url = ready.read_text().split()[1]
        env = {
            "HOME": str(tmp_path / "home"),
            "USERPROFILE": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "XDG_DATA_HOME": str(tmp_path / "data"),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "TMPDIR": str(tmp_path / "tmp"),
            "PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
            "TERM": "xterm-256color",
            "LANG": "en_US.UTF-8",
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": str(ROOT),
            "OPENAI_AGENTS_DISABLE_TRACING": "1",
            "OTEL_SDK_DISABLED": "true",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "KODER_MODEL": "openai/koder-fixture",
            "KODER_SMALL_MODEL": "openai/koder-fixture",
            "KODER_CONTEXT_WINDOW": "128000",
            "KODER_SMALL_MODEL_CONTEXT_WINDOW": "128000",
            "KODER_API_KEY": "synthetic-j15-memory-key",
            "KODER_BASE_URL": url,
            "KODER_NO_UPDATE_CHECK": "1",
        }
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 110, 0, 0))
        self.app = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import koder_agent.cli as c; c.run()",
                "--session",
                f"j15-{run_id[:8]}",
            ],
            cwd=tmp_path / "repo",
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
            close_fds=True,
        )
        os.close(slave)
        self.tail = bytearray()
        self.offset, self.ledger = 0, []
        self.last_output = time.monotonic()
        self.lock = threading.Lock()
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        while self.app.poll() is None:
            try:
                ready, _, _ = select.select([self.master], [], [], 0.1)
                if not ready:
                    continue
                data = os.read(self.master, 65536)
            except (OSError, ValueError):
                return
            if not data:
                return
            with self.lock:
                self.tail = (self.tail + data)[-65536:]
                self.last_output = time.monotonic()
            if b"\x1b[6n" in data:  # answer cursor-position reports like a terminal
                with suppress(OSError):
                    os.write(self.master, b"\x1b[40;1R")

    def text(self) -> str:
        with self.lock:
            return self.tail.decode("utf-8", "replace")

    def events(self) -> list[dict]:
        """Provider ledger, read incrementally (only complete lines)."""
        path = self.root / "provider/events.jsonl"
        if path.exists():
            with path.open("rb") as handle:
                handle.seek(self.offset)
                data = handle.read()
            complete = data[: data.rfind(b"\n") + 1]
            self.offset += len(complete)
            self.ledger.extend(json.loads(line) for line in complete.splitlines() if line)
        return self.ledger

    def wait(self, predicate, timeout: float, what: str):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            assert self.app.poll() is None, f"koder exited before {what}:\n{self.text()[-2000:]}"
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}:\n{self.text()[-2000:]}")

    def turn(self, index: int) -> int:
        os.write(self.master, provider.user_prompt(self.run_id, index).encode())
        time.sleep(0.15)  # type, then Enter separately, so it is not a paste
        os.write(self.master, b"\r")

        def served():
            events = self.events()
            errors = [event for event in events if event.get("event") == "error"]
            assert not errors, f"provider rejected a request: {errors}"
            ids = {
                event["request_id"]
                for event in events
                if event.get("kind") == "user_turn" and event.get("index") == index
            }
            return any(e.get("event") == "served" and e["request_id"] in ids for e in events)

        self.wait(served, TURN_SECONDS, f"turn {index} served")
        self.wait(
            lambda: time.monotonic() - self.last_output > QUIET_SECONDS,
            TURN_SECONDS,
            f"turn {index} settled",
        )
        return sum(1 for event in self.events() if event.get("kind") == "compaction")

    def close(self):
        for process in (self.app, self.provider):
            if process is not None:
                with suppress(OSError):
                    os.killpg(process.pid, signal.SIGKILL)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(5)
        with suppress(OSError):
            os.close(self.master)


def test_long_session_memory_plateaus_across_compactions(tmp_path, pytestconfig):
    turns = pytestconfig.getoption("--soak-turns")
    session = Session(tmp_path, uuid.uuid4().hex, turns)
    samples = []
    try:
        session.wait(lambda: "koder-fixture" in session.text(), 60, "first frame")
        session.wait(lambda: time.monotonic() - session.last_output > 2, 30, "idle")
        for index in range(1, turns + 1):
            compactions = session.turn(index)
            footprint, processes = memory_budget.tree_footprint_kib(session.app.pid)
            samples.append(
                {
                    "turn": index,
                    "compactions": compactions,
                    "footprint_kib": footprint,
                    "processes": processes,
                }
            )
    finally:
        session.close()
        (tmp_path / "samples.jsonl").write_text(
            "".join(json.dumps(sample) + "\n" for sample in samples), encoding="utf-8"
        )
    verdict = memory_budget.evaluate(samples)
    summary = {key: value for key, value in verdict.items() if key != "post_compaction_mib"}
    print(f"J15 memory verdict: {json.dumps(summary)}")
    print(f"J15 post-compaction MiB: {verdict.get('post_compaction_mib')}")
    assert verdict["passed"], json.dumps(summary, indent=2)
