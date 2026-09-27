"""J14: process killed mid-tool, then resumed twice.

Real koder processes run in a private tmux server against a strict local fake
Chat Completions provider. The first process is killed while its shell tool is
still running (SIGKILL, or SIGHUP from the terminal going away), then the same
Session is resumed by two later processes. Proven per journey:

* the unfinished call is stored as an explicit interrupted pair and shown as
  ``Status: interrupted`` exactly once in the details view;
* the tool's side-effect counter never increments again (no replay);
* every stored call has one result, so each later provider request is accepted
  by a provider that rejects orphaned tool calls.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import closing, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from koder_agent.core.tool_interruption import is_interrupted_tool_output
from koder_agent.harness.memory.compact import replayable_session_items
from koder_agent.ui.contracts import SectionKind
from koder_agent.ui.history_view import project_session_history

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALL_ID = "call_j14_tool"
TOOL_COMMAND = "sh j14-tool.sh"
STARTUP_SECONDS = 45.0
TURN_SECONDS = 30.0

pytestmark = pytest.mark.skipif(
    shutil.which("tmux") is None or sys.platform == "win32", reason="requires tmux (POSIX)"
)


def _user_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def _pairing_error(messages: list[dict]) -> str | None:
    """Reject what real providers reject: tool calls/results that do not pair."""
    open_calls: set[str] = set()
    for message in messages:
        role = message.get("role")
        if open_calls and role != "tool":
            return f"tool_calls {sorted(open_calls)} not followed by tool results"
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                open_calls.add(call["id"])
        elif role == "tool":
            if message.get("tool_call_id") not in open_calls:
                return f"orphaned tool result {message.get('tool_call_id')}"
            open_calls.discard(message["tool_call_id"])
    return f"unanswered tool_calls {sorted(open_calls)}" if open_calls else None


class _Provider:
    """Strict, scripted OpenAI-compatible Chat Completions endpoint."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.rejections: list[str] = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = body.get("messages", [])
                provider.requests.append(body)
                error = _pairing_error(messages)
                if error is not None:
                    provider.rejections.append(error)
                    payload = json.dumps({"error": {"message": error, "type": "invalid_request"}})
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload.encode())
                    return
                last_user = next(
                    (_user_text(m) for m in reversed(messages) if m.get("role") == "user"), ""
                )
                if last_user.startswith("J14_RUN") and messages[-1].get("role") == "user":
                    delta = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": CALL_ID,
                                "type": "function",
                                "function": {
                                    "name": "run_shell",
                                    "arguments": json.dumps({"command": TOOL_COMMAND}),
                                },
                            }
                        ],
                    }
                    finish = "tool_calls"
                else:
                    marker = last_user.split()[0] if last_user.startswith("J14_") else "TITLE"
                    delta = {"role": "assistant", "content": f"{marker}_ACK fixture reply"}
                    finish = "stop"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for choice in (
                    {"index": 0, "delta": delta, "finish_reason": None},
                    {"index": 0, "delta": {}, "finish_reason": finish},
                ):
                    chunk = {
                        "id": "chatcmpl-j14",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": body["model"],
                        "choices": [choice],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *_args) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class _Journey:
    def __init__(self, root: Path, provider: _Provider) -> None:
        self.root = root
        self.home = root / "home"
        self.workspace = root / "ws"
        self.socket = f"koder-j14-{uuid.uuid4().hex[:8]}"
        self.session_id = f"j14-{uuid.uuid4().hex[:8]}"
        self.provider = provider
        self.home.mkdir()
        (self.workspace / ".koder").mkdir(parents=True)
        # The tool records its process group, bumps a side-effect counter and
        # blocks, so the process can be killed while the call is in flight.
        (self.workspace / "j14-tool.sh").write_text(
            "echo $$ >> j14-pids.txt\necho run >> j14-count.txt\nexec sleep 120\n"
        )
        (self.workspace / ".koder" / "settings.json").write_text(
            json.dumps({"permissions": {"allow": [f"run_shell({TOOL_COMMAND})"]}})
        )

    # -- tmux -------------------------------------------------------------------

    def tmux(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["tmux", "-L", self.socket, "-f", os.devnull, *args],
            text=True,
            capture_output=True,
            check=check,
            timeout=15,
        )

    def launch(self, name: str) -> int:
        environment = {
            "HOME": str(self.home),
            "PATH": "/usr/bin:/bin",
            "TERM": "xterm-256color",
            "LANG": "en_US.UTF-8",
            "PYTHONPATH": str(PROJECT_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "KODER_MODEL": "openai/koder-fixture",
            "KODER_SMALL_MODEL": "openai/koder-fixture",
            "KODER_CONTEXT_WINDOW": "128000",
            "KODER_SMALL_MODEL_CONTEXT_WINDOW": "128000",
            "KODER_API_KEY": "synthetic-j14-key",
            "KODER_BASE_URL": self.provider.url,
            "KODER_NO_UPDATE_CHECK": "1",
            "OPENAI_AGENTS_DISABLE_TRACING": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        command = [
            "exec",
            "env",
            "-i",
            *(f"{key}={value}" for key, value in environment.items()),
            sys.executable,
            "-c",
            "import koder_agent.cli as c; c.run()",
            "--session",
            self.session_id,
        ]
        self.tmux(
            "new-session",
            "-d",
            "-s",
            name,
            "-x",
            "120",
            "-y",
            "50",
            "-c",
            str(self.workspace),
            " ".join(_quote(part) for part in command),
        )
        pid = int(self.tmux("display", "-p", "-t", name, "#{pane_pid}").stdout.strip())
        self.wait_screen(name, lambda s: "default mode" in s and _prompt_ready(s))
        return pid

    def screen(self, name: str) -> str:
        return self.tmux("capture-pane", "-p", "-J", "-t", name).stdout

    def wait_screen(self, name: str, ready, timeout: float = STARTUP_SECONDS) -> str:
        deadline = time.monotonic() + timeout
        text = ""
        while time.monotonic() < deadline:
            text = self.screen(name)
            if ready(text):
                return text
            time.sleep(0.25)
        raise AssertionError(f"timed out waiting on {name}; last screen:\n{text}")

    def send(self, name: str, *keys: str) -> None:
        self.tmux("send-keys", "-t", name, *keys)

    # -- state ------------------------------------------------------------------

    def count(self) -> int:
        path = self.workspace / "j14-count.txt"
        return len(path.read_text().splitlines()) if path.exists() else 0

    def items(self) -> list[dict]:
        with closing(sqlite3.connect(self.home / ".koder" / "koder.db")) as conn:
            rows = conn.execute(
                "SELECT message_data FROM agent_messages WHERE session_id = ? ORDER BY id",
                (self.session_id,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def pending(self) -> list[tuple]:
        with closing(sqlite3.connect(self.home / ".koder" / "koder.db")) as conn:
            return conn.execute(
                "SELECT call_id, name FROM koder_pending_tool_calls WHERE session_id = ?",
                (self.session_id,),
            ).fetchall()

    def cleanup(self) -> None:
        self.tmux("kill-server", check=False)
        pids = self.workspace / "j14-pids.txt"
        if pids.exists():
            for line in pids.read_text().split():
                with suppress(ProcessLookupError, PermissionError, ValueError):
                    os.killpg(int(line), signal.SIGKILL)


def _quote(part: str) -> str:
    import shlex

    return part if part == "exec" else shlex.quote(part)


def _prompt_ready(screen: str) -> bool:
    tail = screen.rstrip().splitlines()[-6:]
    return any(line.lstrip().startswith("›") for line in tail)


def _wait_gone(pid: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError(f"koder process {pid} survived the signal")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _assert_tool_processes_gone(journey: _Journey, timeout: float = 5.0) -> None:
    # The script records ``$$`` and then execs ``sleep``, so it is the tool pid.
    pids = [int(line) for line in (journey.workspace / "j14-pids.txt").read_text().split()]
    assert pids, "tool never recorded its pid"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and any(_pid_alive(p) for p in pids):
        time.sleep(0.1)
    survivors = [p for p in pids if _pid_alive(p)]
    assert survivors == [], f"tool processes survived the hangup: {survivors}"


def _prompt_and_expect(journey: _Journey, name: str, marker: str) -> None:
    journey.send(name, f"{marker} continue", "Enter")
    journey.wait_screen(name, lambda s: f"{marker}_ACK fixture reply" in s, TURN_SECONDS)


def _assert_next_details_show_interrupted_once(journey: _Journey, name: str) -> None:
    journey.wait_screen(name, lambda s: "unfinished tools are not replayed" in s)
    journey.send(name, "C-o")
    details = journey.wait_screen(name, lambda s: "Stored conversation" in s and "q close" in s)
    assert details.count("Status: interrupted") == 1, details
    assert details.count("[Interrupted tool call]") == 1, details
    assert details.count(f"Ran {TOOL_COMMAND}") == 1, details
    journey.send(name, "q")
    journey.wait_screen(name, lambda s: "q close" not in s and _prompt_ready(s))


@pytest.mark.parametrize("kill", ["SIGKILL", "SIGHUP"])
def test_killed_mid_tool_resumes_twice_without_replay(tmp_path, kill):
    provider = _Provider()
    journey = _Journey(tmp_path, provider)
    try:
        pid = journey.launch("first")
        journey.send("first", "J14_RUN run the tool once", "Enter")
        deadline = time.monotonic() + TURN_SECONDS
        while journey.count() < 1 and time.monotonic() < deadline:
            time.sleep(0.1)
        assert journey.count() == 1, journey.screen("first")
        # Mid-tool: only the prompt is in the Session; the call is journalled.
        assert journey.pending() == [(CALL_ID, "run_shell")]
        assert [item.get("role") for item in journey.items()] == ["user"]

        if kill == "SIGKILL":
            os.kill(pid, signal.SIGKILL)
        else:
            # Terminal hangup: tmux closes the pane's pty and sends SIGHUP.
            journey.tmux("kill-session", "-t", "first")
        _wait_gone(pid)
        if kill == "SIGHUP":
            # A hangup kills the running tool's own process group (J17): no
            # orphaned ``sh``/``sleep`` survives koder. SIGKILL cannot do this.
            _assert_tool_processes_gone(journey)

        for index in range(2):
            name = f"resume{index}"
            journey.launch(name)
            items = journey.items()
            calls = [item for item in items if item.get("type") == "function_call"]
            outputs = [item for item in items if item.get("type") == "function_call_output"]
            assert [c["call_id"] for c in calls] == [CALL_ID]
            assert [o["call_id"] for o in outputs] == [CALL_ID]
            assert is_interrupted_tool_output(outputs[0]["output"])
            assert journey.pending() == []
            tools = [
                e for e in project_session_history(items).entries if e.kind is SectionKind.TOOL
            ]
            assert [(t.source_id, t.status) for t in tools] == [(CALL_ID, "interrupted")]
            _assert_next_details_show_interrupted_once(journey, name)
            _prompt_and_expect(journey, name, f"J14_NEXT{index}")
            assert journey.count() == 1, "interrupted tool was re-executed"
            journey.tmux("kill-session", "-t", name)

        stored = journey.items()
        assert replayable_session_items(stored) == stored
        assert provider.rejections == []
        final_requests = [
            r for r in provider.requests if "J14_NEXT" in json.dumps(r.get("messages", []))
        ]
        assert len(final_requests) == 2
        for request in final_requests:
            tool_calls = [
                call["id"]
                for message in request["messages"]
                for call in message.get("tool_calls") or []
            ]
            assert tool_calls == [CALL_ID]
        # One tool-call response in total: the provider was never asked again.
        assert (
            sum(_user_text(r["messages"][-1]).startswith("J14_RUN") for r in provider.requests) == 1
        )
    finally:
        journey.cleanup()
        provider.close()
