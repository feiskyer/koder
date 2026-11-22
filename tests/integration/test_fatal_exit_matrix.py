"""J16/J17 fatal-path matrix: real CLI in a private PTY.

Each case launches ``koder`` from this checkout against an in-process fake
Chat Completions provider, drives one turn into a fatal path, and proves:

* the process recovers to an editable prompt or exits, never hangs;
* a concise error is printed (no traceback dump);
* after exit the PTY's termios are byte-identical to the pre-launch state and
  every terminal mode the renderer enabled (alt screen, bracketed paste,
  hidden cursor, application keypad/mouse) is switched back off.

No network, credentials, real profiles or shared state: HOME, XDG and the
workspace live in ``tmp_path``; the provider binds 127.0.0.1:0.
"""

from __future__ import annotations

import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import textwrap
import threading
import time
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.tui_acceptance import terminal_exit as exit_probe

if sys.platform == "win32":  # pragma: no cover - POSIX PTY only
    pytest.skip("POSIX PTY required", allow_module_level=True)

import fcntl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ROWS, COLUMNS = 40, 110
STARTUP_SECONDS = 45.0
STEP_SECONDS = 30.0
EXIT_SECONDS = 15.0
ANSI = re.compile(
    rb"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[()][0-9A-B]|\x1b[=>78]"
)
# DEC private modes a renderer may enable; each must end disabled.
PRIVATE_MODES = {
    "1049": "alternate screen",
    "47": "alternate screen (legacy)",
    "1047": "alternate screen (legacy)",
    "2004": "bracketed paste",
    "1000": "mouse tracking",
    "1002": "mouse drag tracking",
    "1003": "mouse any-event tracking",
    "1006": "SGR mouse",
    "1": "application cursor keys",
}
MODE_TOGGLE = re.compile(rb"\x1b\[\?([0-9;]+)([hl])")


# -- fake provider -----------------------------------------------------------


def _chunk(delta, finish=None):
    return {
        "id": "chatcmpl-fatal-matrix",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "koder-fixture",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


class Provider:
    """Scripted provider: ``plan(body) -> dict`` chooses each response."""

    def __init__(self, plan):
        self.plan = plan
        self.requests: list[dict] = []
        self.tool_request_times: list[float] = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                return

            def do_POST(self):  # noqa: N802 - http.server API
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                provider.requests.append(body)
                if body.get("tools"):
                    provider.tool_request_times.append(time.monotonic())
                step = provider.plan(body)
                if "status" in step:
                    payload = json.dumps(
                        {"error": {"message": step["message"], "type": step.get("type")}}
                    ).encode()
                    self.send_response(step["status"])
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                chunks = [_chunk({"role": "assistant"})]
                if "tool" in step:
                    name, arguments = step["tool"]
                    chunks.append(
                        _chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": f"call_{len(provider.requests)}",
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": json.dumps(arguments),
                                        },
                                    }
                                ]
                            }
                        )
                    )
                    chunks.append(_chunk({}, "tool_calls"))
                else:
                    chunks.append(_chunk({"content": step["text"]}))
                    chunks.append(_chunk({}, "stop"))
                chunks.append(
                    {
                        **_chunk({}),
                        "choices": [],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }
                )
                data = b"".join(
                    b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks
                )
                data += b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


def user_turns(body) -> int:
    return sum(1 for message in body.get("messages", []) if message.get("role") == "user")


def tool_results(body) -> list[str]:
    return [
        str(message.get("content"))
        for message in body.get("messages", [])
        if message.get("role") == "tool"
    ]


# -- PTY driver --------------------------------------------------------------


class Terminal:
    def __init__(self, process, master, slave, before):
        self.process = process
        self.master = master
        self.slave = slave
        self.before = before
        self.raw = bytearray()
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()

    def _drain(self):
        while True:
            try:
                ready, _, _ = select.select([self.master], [], [], 0.1)
            except (OSError, ValueError):
                return
            if not ready:
                if self.process.poll() is not None and not self._pending():
                    return
                continue
            try:
                data = os.read(self.master, 65536)
            except OSError:
                return
            if not data:
                return
            with self._lock:
                self.raw.extend(data)

    def _pending(self) -> bool:
        ready, _, _ = select.select([self.master], [], [], 0)
        return bool(ready)

    def text(self) -> str:
        with self._lock:
            data = bytes(self.raw)
        return ANSI.sub(b"", data).decode("utf-8", "replace").replace("\r", "")

    def input_ready(self) -> bool:
        with self._lock:
            data = bytes(self.raw)
        for toggle in reversed(list(MODE_TOGGLE.finditer(data))):
            if b"2004" in toggle.group(1).split(b";"):
                return toggle.group(2) == b"h"
        return False

    def wait_for(self, predicate, timeout, what):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            text = self.text()
            if predicate(text):
                return text
            if self.process.poll() is not None:
                time.sleep(0.3)
                text = self.text()
                if predicate(text):
                    return text
                raise AssertionError(
                    f"process exited ({self.process.returncode}) before {what}:\n{text[-3000:]}"
                )
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}:\n{self.text()[-3000:]}")

    def wait_text(self, needle, timeout=STEP_SECONDS, *, after=0):
        return self.wait_for(lambda text: needle in text[after:], timeout, repr(needle))

    def send(self, data: bytes | str):
        if isinstance(data, str):
            data = data.encode()
        os.write(self.master, data)

    def submit(self, text: str):
        # Type, wait for the composer to process the keystrokes, then Enter
        # separately so the composer never sees a paste even under CPU load.
        with self._lock:
            before = len(self.raw)
        self.send(text)
        deadline = time.monotonic() + STEP_SECONDS
        while time.monotonic() < deadline:
            with self._lock:
                if len(self.raw) > before:
                    break
            time.sleep(0.02)
        time.sleep(0.3)
        self.send(b"\r")

    def wait_idle(self, quiet=1.5, timeout=STEP_SECONDS):
        """Wait until no turn is running: the working spinner, which repaints
        at least once a second while a turn is live, stops being painted.
        (Legacy keeps repainting its idle prompt, so byte silence is no signal.)"""
        deadline = time.monotonic() + timeout
        last, since = -1, time.monotonic()
        while time.monotonic() < deadline:
            painted = self.text().count("esc to interrupt")
            if painted != last:
                last, since = painted, time.monotonic()
            elif time.monotonic() - since >= quiet:
                return
            time.sleep(0.05)
        raise AssertionError(f"turn never settled:\n{self.text()[-3000:]}")

    def wait_exit(self, timeout=EXIT_SECONDS) -> int:
        try:
            return self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                f"process did not exit within {timeout}s:\n{self.text()[-3000:]}"
            ) from None

    def assert_restored(self):
        """Termios identical to pre-launch; every enabled private mode reset."""
        self._reader.join(5)
        after = termios.tcgetattr(self.slave)
        # Prove canonical line discipline with a CJK line, as the shared
        # terminal-exit probe does, and reuse its exact-restoration verdict
        # (only macOS's transient added PENDIN bit is tolerated before read).
        os.write(self.master, exit_probe.RECOVERY)
        received = b""
        deadline = time.monotonic() + 3
        while not received.endswith(b"\n") and time.monotonic() < deadline:
            ready, _, _ = select.select([self.slave], [], [], 0.1)
            if ready:
                received += os.read(self.slave, 4096)
        evidence = exit_probe.restoration_evidence(
            self.before,
            after,
            termios.tcgetattr(self.slave),
            received,
            platform=sys.platform,
            pendin=getattr(termios, "PENDIN", 0),
        )
        assert evidence["passed"], f"terminal not restored: {evidence}"
        with self._lock:
            data = bytes(self.raw)
        final: dict[str, bytes] = {}
        for match in MODE_TOGGLE.finditer(data):
            for mode in match.group(1).split(b";"):
                final[mode.decode()] = match.group(2)
        leftover = {
            PRIVATE_MODES[mode]
            for mode, state in final.items()
            if state == b"h" and mode in PRIVATE_MODES
        }
        assert not leftover, f"terminal modes left enabled: {sorted(leftover)}"
        if final.get("25") == b"l":
            raise AssertionError("cursor left hidden")
        assert "Traceback (most recent call last)" not in self.text()


def environment(tmp_path: Path, provider: Provider, **overrides) -> dict:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    for path in (home, repo, tmp_path / "tmp", tmp_path / "xdg-config", tmp_path / "xdg-data"):
        path.mkdir(parents=True, exist_ok=True)
    (repo / "AGENTS.md").write_text("Synthetic fatal-matrix workspace.\n", encoding="utf-8")
    env = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
        "XDG_DATA_HOME": str(tmp_path / "xdg-data"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
        "TMPDIR": str(tmp_path / "tmp"),
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
        "TERM": "xterm-256color",
        "LANG": "en_US.UTF-8",
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT),
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        "OTEL_SDK_DISABLED": "true",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "KODER_MODEL": "openai/koder-fixture",
        "KODER_SMALL_MODEL": "openai/koder-fixture",
        "KODER_CONTEXT_WINDOW": "128000",
        "KODER_API_KEY": "synthetic-fatal-matrix-key",
        "KODER_BASE_URL": provider.url,
        "KODER_NO_UPDATE_CHECK": "1",
        "NO_PROXY": "*",
        "no_proxy": "*",
    }
    env.update(overrides)
    return env


@contextmanager
def launched(tmp_path: Path, provider: Provider, *, prelude="", **overrides):
    env = environment(tmp_path, provider, **overrides)
    repo = tmp_path / "repo"
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLUMNS, 0, 0))
    before = termios.tcgetattr(slave)
    # ``prelude`` is test-only fault injection executed before the CLI starts.
    launcher = f"{prelude}\nimport koder_agent.cli as c; c.run()"
    process = subprocess.Popen(
        [sys.executable, "-c", launcher],
        cwd=repo,
        env=env,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        start_new_session=True,
        close_fds=True,
    )
    terminal = Terminal(process, master, slave, before)
    try:
        yield terminal
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(5)
        else:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        for fd in (master, slave):
            with suppress(OSError):
                os.close(fd)


def ready(terminal: Terminal):
    # Wait past StartupTerminal.adopt() ("Loading tools…") until both the
    # startup header and the post-_ensure_agent_initialized startup-issue line
    # have flushed to the PTY and bracketed paste input is active.
    return terminal.wait_for(
        lambda text: (
            "/help for commands" in text and "startup issue" in text and terminal.input_ready()
        ),
        STARTUP_SECONDS,
        "ready interactive prompt after tool initialization",
    )


def exit_cleanly(terminal: Terminal):
    # /exit typed mid-turn is queued input, not an exit request; settle first.
    terminal.wait_idle()
    terminal.submit("/exit")
    assert terminal.wait_exit() == 0
    terminal.assert_restored()
    # Nothing the session started in its process group (hook shells, stdio
    # MCP servers) may outlive it.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.killpg(terminal.process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError("processes in the session's group outlived the exit")


# -- cases -------------------------------------------------------------------


def test_provider_fatal_error_prints_concise_error_and_recovers(tmp_path):
    def plan(body):
        if not body.get("tools"):
            return {"text": "Fatal matrix"}
        if user_turns(body) == 1:
            return {"status": 400, "message": "synthetic fatal provider rejection"}
        return {"text": "RECOVERED_AFTER_PROVIDER_FATAL"}

    with Provider(plan) as provider, launched(tmp_path, provider) as terminal:
        ready(terminal)
        terminal.submit("first turn hits a fatal provider error")
        terminal.wait_text("synthetic fatal provider rejection")
        terminal.wait_idle()
        mark = len(terminal.text())
        terminal.submit("the session continues after the failed turn")
        terminal.wait_text("RECOVERED_AFTER_PROVIDER_FATAL", after=mark)
        exit_cleanly(terminal)


def write_user_settings(tmp_path: Path, settings: dict) -> None:
    path = tmp_path / "home" / ".koder" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings), encoding="utf-8")


def read_tool_then_report(prefix: str, tool=("read_file", {"path": "AGENTS.md"})):
    """Turn 1 calls ``tool``; its outcome is echoed; turn 2 echoes the input."""

    def plan(body):
        if not body.get("tools"):
            return {"text": "Fatal matrix"}
        results = tool_results(body)
        if user_turns(body) >= 2:
            last = [m for m in body["messages"] if m.get("role") == "user"][-1]
            return {"text": f"{prefix}_NEXT_INPUT[{last.get('content')}]"}
        if results:
            return {"text": f"{prefix}_TOOL_RESULT[{results[-1][:300]}]"}
        return {"tool": tool}

    return plan


@pytest.mark.parametrize(
    "hook, expected",
    [
        (
            {"type": "command", "command": "touch hook-ran.marker; sleep 60", "timeout": 2},
            "HOOK_TOOL_RESULT[Hook timed out",
        ),
        (
            {
                "type": "command",
                "command": "touch hook-ran.marker; echo synthetic-hook-crash >&2; exit 1",
            },
            "Synthetic fatal-matrix workspace",
        ),
    ],
    ids=["hanging-hook-times-out", "failing-hook"],
)
def test_hook_failure_or_hang_is_bounded_and_keeps_the_draft(tmp_path, hook, expected):
    write_user_settings(
        tmp_path,
        {"hooks": {"PreToolUse": [{"matcher": "read_file", "hooks": [hook]}]}},
    )
    with (
        Provider(read_tool_then_report("HOOK")) as provider,
        launched(tmp_path, provider) as terminal,
    ):
        ready(terminal)
        terminal.submit("read the workspace notes")
        # Wait until turn 1 reaches the provider/tool step before typing the
        # draft so a slow start never mixes the draft into turn 1.
        terminal.wait_for(
            lambda _text: len(provider.tool_request_times) >= 1,
            STEP_SECONDS,
            "turn 1 provider request",
        )
        # A draft typed while the hook runs belongs to the user, not the turn.
        with terminal._lock:
            before_draft = len(terminal.raw)
        terminal.send("draft-kept-中文")
        terminal.wait_text("HOOK_TOOL_RESULT[")
        terminal.wait_text(expected)
        assert len(provider.tool_request_times) >= 2
        hook_elapsed = provider.tool_request_times[1] - provider.tool_request_times[0]
        assert hook_elapsed < 20, f"hook timeout did not bound the turn ({hook_elapsed:.2f}s)"
        # Settle turn 1 back to IDLE and confirm the composer processed the
        # draft before pressing Enter separately (never coalesced as a paste).
        terminal.wait_idle()
        deadline = time.monotonic() + STEP_SECONDS
        while time.monotonic() < deadline:
            with terminal._lock:
                if len(terminal.raw) > before_draft:
                    break
            time.sleep(0.02)
        time.sleep(0.3)
        mark = len(terminal.text())
        terminal.send(b"\r")
        terminal.wait_text("HOOK_NEXT_INPUT[draft-kept-中文]", after=mark)
        exit_cleanly(terminal)
    assert (tmp_path / "repo" / "hook-ran.marker").exists(), "hook never ran"


CRASHING_MCP_SERVER = textwrap.dedent("""
    import os
    from pathlib import Path

    try:  # mcp 2.x renamed FastMCP to MCPServer
        from mcp.server.mcpserver import MCPServer
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as MCPServer

    server = MCPServer("fatalmcp")


    @server.tool()
    def crash_now() -> str:
        \"\"\"Crash the server process in the middle of the call.\"\"\"
        Path("mcp-called.marker").write_text("called", encoding="utf-8")
        os._exit(3)


    server.run()
    """)


def mcp_crash_plan(body):
    if not body.get("tools"):
        return {"text": "Fatal matrix"}
    if user_turns(body) >= 2:
        return {"text": "MCP_SESSION_CONTINUES"}
    results = tool_results(body)
    if results:
        return {"text": f"MCP_TOOL_RESULT[{results[-1][:300]}]"}
    names = [tool.get("function", {}).get("name", "") for tool in body["tools"]]
    crash = next(name for name in names if name.endswith("crash_now"))
    return {"tool": (crash, {})}


def test_mcp_server_crash_mid_call_fails_the_call_not_the_session(tmp_path):
    server = tmp_path / "crashing_mcp.py"
    server.write_text(CRASHING_MCP_SERVER, encoding="utf-8")
    config = tmp_path / "home" / ".koder" / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "mcp_servers": [
                    {"name": "fatalmcp", "command": sys.executable, "args": [str(server)]}
                ]
            }
        ),
        encoding="utf-8",
    )
    with (
        Provider(mcp_crash_plan) as provider,
        launched(tmp_path, provider) as terminal,
    ):
        ready(terminal)
        terminal.submit("call the crashing MCP tool")
        terminal.wait_text("MCP_TOOL_RESULT[", timeout=60)
        # The SDK reports the failed call without exposing the transport exception.
        first = next(tool_results(body) for body in provider.requests if tool_results(body))
        assert first[-1] == "An error occurred while running the tool. Please try again."
        # Settle first: legacy's ESC listener discards keys typed while the
        # failed turn is still finishing, which is not what this test is about.
        terminal.wait_idle()
        mark = len(terminal.text())
        terminal.submit("the session still works")
        terminal.wait_text("MCP_SESSION_CONTINUES", after=mark)
        exit_cleanly(terminal)
    assert (tmp_path / "repo" / "mcp-called.marker").exists(), "MCP tool was never reached"


NEXT_RENDER_BOMB = textwrap.dedent("""
    from koder_agent.ui import host as _host

    _original = _host.TerminalHost.visible_fragments

    def _exploding(self):
        if self.active_stream is not None:
            raise RuntimeError("synthetic render bomb")
        return _original(self)

    _host.TerminalHost.visible_fragments = _exploding
    """)


def test_next_render_exception_restores_terminal_and_exits(tmp_path):
    """A repaint that raises on every frame ends the session with one concise
    error; before the fix prompt_toolkit's nested "Press ENTER" prompt kept raw
    mode and bracketed paste on after the process had exited."""

    def plan(body):
        if not body.get("tools"):
            return {"text": "Fatal matrix"}
        return {"text": "never painted"}

    with (
        Provider(plan) as provider,
        launched(tmp_path, provider, prelude=NEXT_RENDER_BOMB) as terminal,
    ):
        ready(terminal)
        terminal.submit("trigger the render bomb")
        assert terminal.wait_exit(30) == 1
        text = terminal.text()
        assert "Terminal rendering failed" in text
        assert "Press ENTER to continue" not in text
        assert "Unhandled exception in event loop" not in text
        terminal.assert_restored()


TEAMMATE_MARKER = "TEAMMATE_CRASH_MARKER"


def team_crash_plan(body):
    if not body.get("tools"):
        return {"text": "Fatal matrix"}
    users = [str(m.get("content")) for m in body["messages"] if m.get("role") == "user"]
    if any(TEAMMATE_MARKER in text for text in users):
        return {"status": 400, "message": "synthetic teammate crash"}
    if len(users) >= 2:
        return {"text": "TEAM_SESSION_CONTINUES"}
    results = tool_results(body)
    if not results:
        return {"tool": ("team_create", {"team_name": "fatalteam"})}
    if len(results) == 1:
        return {
            "tool": (
                "agent_tool",
                {
                    "description": "crashing teammate",
                    "prompt": f"{TEAMMATE_MARKER} do the work",
                    "name": "mate",
                    "team_name": "fatalteam",
                },
            )
        }
    return {"text": f"TEAM_TOOL_RESULT[{results[-1][:300]}]"}


def test_teammate_crash_does_not_take_down_the_lead_session(tmp_path):
    with (
        Provider(team_crash_plan) as provider,
        launched(tmp_path, provider) as terminal,
    ):
        ready(terminal)
        terminal.submit("start a team whose teammate crashes")
        # The teammate really ran and crashed; the lead got a failed result.
        terminal.wait_text('TEAM_TOOL_RESULT[{"status": "error"', timeout=60)
        assert any(
            TEAMMATE_MARKER in str(m.get("content"))
            for body in provider.requests
            for m in body.get("messages", [])
            if m.get("role") == "user"
        ), "teammate never issued its own request"
        terminal.wait_idle()
        mark = len(terminal.text())
        terminal.submit("the lead still works")
        terminal.wait_text("TEAM_SESSION_CONTINUES", after=mark)
        exit_cleanly(terminal)


# -- J16: plain modes (headless print, NO_COLOR, TERM=dumb) -------------------


def provider_fatal_plan(body):
    if not body.get("tools"):
        return {"text": "Fatal matrix"}
    return {"status": 400, "message": "synthetic fatal provider rejection"}


HANGING_HOOK = {"type": "command", "command": "touch hook-ran.marker; sleep 60", "timeout": 2}


def configure_mcp_crash(tmp_path: Path) -> None:
    server = tmp_path / "crashing_mcp.py"
    server.write_text(CRASHING_MCP_SERVER, encoding="utf-8")
    config = tmp_path / "home" / ".koder" / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "mcp_servers": [
                    {"name": "fatalmcp", "command": sys.executable, "args": [str(server)]}
                ]
            }
        ),
        encoding="utf-8",
    )


def run_headless(tmp_path: Path, provider: Provider, output_format: str, prompt: str, **env):
    """Run ``koder -p`` with plain pipes (no TTY at all) in its own group."""
    started = time.monotonic()
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import koder_agent.cli as c; c.run()",
            "--output-format",
            output_format,
            "-p",
            prompt,
        ],
        cwd=tmp_path / "repo",
        env=environment(tmp_path, provider, **env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=90)
    finally:
        with suppress(ProcessLookupError):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
    elapsed = time.monotonic() - started
    stdout_text, stderr_text = stdout.decode(), stderr.decode()
    for text in (stdout_text, stderr_text):
        assert "Traceback (most recent call last)" not in text, text
        # Plain modes: never a Host frame, cursor dance or colour.
        assert "\x1b[" not in text, repr(text[-500:])
    # Nothing the run started in its process group (hook shells, stdio MCP
    # servers) may outlive it.
    deadline = time.monotonic() + 5
    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        if time.monotonic() > deadline:
            os.killpg(process.pid, signal.SIGKILL)
            raise AssertionError("processes in the headless run's group outlived it")
        time.sleep(0.1)
    return process.returncode, stdout_text, stderr_text, elapsed


def headless_result(output_format: str, stdout: str) -> str:
    """Validate the stream shape and return the final result text."""
    if output_format == "text":
        return stdout
    if output_format == "json":
        payload = json.loads(stdout)
        return str(payload.get("result"))
    events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    assert events, "stream-json produced no events"
    assert events[-1]["type"] == "result", events[-1]
    return str(events[-1].get("result"))


HEADLESS_FORMATS = pytest.mark.parametrize("output_format", ["text", "json", "stream-json"])


@HEADLESS_FORMATS
def test_headless_provider_fatal_fails_concisely(tmp_path, output_format):
    with Provider(provider_fatal_plan) as provider:
        code, stdout, stderr, _ = run_headless(tmp_path, provider, output_format, "fatal turn")
    assert code == 1, (stdout, stderr)
    result = headless_result(output_format, stdout)
    combined = result + stderr
    # Plain text output is wrapped to 80 columns; compare whitespace-normalised.
    assert "synthetic fatal provider rejection" in " ".join(combined.split()), (stdout, stderr)
    assert len(stderr.splitlines()) <= 5, stderr
    if output_format != "text":
        payload = json.loads(stdout.splitlines()[-1])
        assert payload.get("is_error") is True


@HEADLESS_FORMATS
def test_headless_mcp_crash_fails_the_call_not_the_run(tmp_path, output_format):
    configure_mcp_crash(tmp_path)
    with Provider(mcp_crash_plan) as provider:
        code, stdout, stderr, _ = run_headless(tmp_path, provider, output_format, "call crash")
        first = next(tool_results(body) for body in provider.requests if tool_results(body))
    assert code == 0, (stdout, stderr)
    assert first[-1] == "An error occurred while running the tool. Please try again."
    assert "MCP_TOOL_RESULT[" in headless_result(output_format, stdout)
    assert (tmp_path / "repo" / "mcp-called.marker").exists()


@HEADLESS_FORMATS
def test_headless_hanging_hook_is_bounded(tmp_path, output_format):
    write_user_settings(
        tmp_path, {"hooks": {"PreToolUse": [{"matcher": "read_file", "hooks": [HANGING_HOOK]}]}}
    )
    with Provider(read_tool_then_report("HOOK")) as provider:
        code, stdout, stderr, _elapsed = run_headless(
            tmp_path, provider, output_format, "read the notes"
        )
    assert code == 0, (stdout, stderr)
    assert "HOOK_TOOL_RESULT[Hook timed out" in headless_result(output_format, stdout)
    assert len(provider.tool_request_times) >= 2
    hook_elapsed = provider.tool_request_times[1] - provider.tool_request_times[0]
    assert hook_elapsed < 20, f"hook timeout did not bound the headless run ({hook_elapsed:.2f}s)"
    assert (tmp_path / "repo" / "hook-ran.marker").exists()


def test_no_color_interactive_provider_fatal_recovers_and_eof_exits(tmp_path):
    def plan(body):
        if not body.get("tools"):
            return {"text": "Fatal matrix"}
        if user_turns(body) == 1:
            return {"status": 400, "message": "synthetic fatal provider rejection"}
        return {"text": "RECOVERED_AFTER_PROVIDER_FATAL"}

    with (
        Provider(plan) as provider,
        launched(tmp_path, provider, NO_COLOR="1") as terminal,
    ):
        ready(terminal)
        terminal.submit("first turn hits a fatal provider error")
        terminal.wait_text("synthetic fatal provider rejection")
        terminal.wait_idle()
        mark = len(terminal.text())
        terminal.submit("the session continues after the failed turn")
        terminal.wait_text("RECOVERED_AFTER_PROVIDER_FATAL", after=mark)
        terminal.wait_idle()
        # EOF (Ctrl+D on an empty composer) is a clean exit, not a crash.
        terminal.send(b"\x04")
        assert terminal.wait_exit() == 0
        terminal.assert_restored()
        with terminal._lock:
            raw = bytes(terminal.raw)
    # NO_COLOR: no foreground/background colour SGR was ever emitted.
    colour = re.compile(rb"\x1b\[(?:[0-9;]*;)?(?:3[0-9]|4[0-9]|9[0-7]|10[0-7])(?:;[0-9;]*)?m")
    assert not colour.search(raw), colour.search(raw)


def test_no_color_interactive_eof_mid_stream_cancels_the_turn(tmp_path):
    """Ctrl+D while a turn is streaming never leaves the terminal broken."""

    def plan(body):
        if not body.get("tools"):
            return {"text": "Fatal matrix"}
        return {"tool": ("run_shell", {"command": "sleep 3; echo slept"})}

    write_user_settings(tmp_path, {"permissions": {"allow": ["run_shell(sleep 3; echo slept)"]}})
    with (
        Provider(plan) as provider,
        launched(tmp_path, provider, NO_COLOR="1") as terminal,
    ):
        ready(terminal)
        terminal.submit("run the slow tool")
        terminal.wait_text("esc to interrupt")
        mark = len(terminal.text())
        # Ctrl+D while a turn runs cancels that turn; the session stays up.
        terminal.send(b"\x04")
        terminal.wait_text("Interrupted", after=mark)
        terminal.wait_idle(timeout=60)
        assert terminal.process.poll() is None, "EOF mid-stream ended the session"
        terminal.submit("/exit")
        assert terminal.wait_exit() == 0
        terminal.assert_restored()


def test_dumb_terminal_refuses_interactive_mode_concisely(tmp_path):
    with (
        Provider(provider_fatal_plan) as provider,
        launched(tmp_path, provider, TERM="dumb") as terminal,
    ):
        assert terminal.wait_exit() == 1
        text = terminal.text()
        assert "Interactive mode requires a capable terminal (TERM=dumb)" in text
        assert len([line for line in text.splitlines() if line.strip()]) <= 3, text
        terminal.assert_restored()
        assert provider.requests == []


def test_dumb_terminal_prompt_provider_fatal_fails_concisely(tmp_path):
    with Provider(provider_fatal_plan) as provider:
        code, stdout, stderr, _ = run_headless(
            tmp_path, provider, "text", "fatal turn", TERM="dumb"
        )
    assert code == 1
    assert "synthetic fatal provider rejection" in " ".join((stdout + stderr).split())


def approval_plan(prefix: str):
    return read_tool_then_report(prefix, tool=("run_shell", {"command": "touch approved.marker"}))


@HEADLESS_FORMATS
def test_headless_approval_with_stdin_at_eof_denies_without_hanging(tmp_path, output_format):
    """No terminal and stdin at EOF: an approval can only be refused, promptly."""
    with Provider(approval_plan("APPROVAL")) as provider:
        code, stdout, stderr, elapsed = run_headless(
            tmp_path, provider, output_format, "run the unapproved tool"
        )
    assert elapsed < 60, "headless approval hung on a closed stdin"
    assert not (tmp_path / "repo" / "approved.marker").exists(), "tool ran without approval"
    assert "APPROVAL_TOOL_RESULT[" in headless_result(output_format, stdout), (stdout, stderr)
    assert code == 0, (stdout, stderr)


def test_no_color_interactive_eof_at_approval_does_not_approve(tmp_path):
    with (
        Provider(approval_plan("APPROVAL")) as provider,
        launched(tmp_path, provider, NO_COLOR="1") as terminal,
    ):
        ready(terminal)
        submit_mark = len(terminal.text())
        terminal.submit("run the unapproved tool")
        terminal.wait_text("touch approved.marker", after=submit_mark)
        terminal.wait_for(
            lambda text: (
                "Allow this command?" in text[submit_mark:] and "Yes, once" in text[submit_mark:]
            ),
            STEP_SECONDS,
            "approval prompt",
        )
        # Wait past OPTION_ARM_SECONDS (0.4s) with margin.
        time.sleep(0.6)
        mark = len(terminal.text())
        # EOF on an open approval is a refusal, never an approval.
        terminal.send(b"\x04")
        terminal.wait_text("Denied: run_shell touch approved.marker", after=mark)
        terminal.wait_text("APPROVAL_TOOL_RESULT[", after=mark)
        exit_cleanly(terminal)
    assert not (tmp_path / "repo" / "approved.marker").exists(), "EOF approved the tool"


def plain_answer_plan(body):
    if not body.get("tools"):
        return {"text": "Plain answer"}
    return {"text": "HEADLESS_ANSWER_ONLY"}


def test_headless_text_stdout_carries_only_the_answer(tmp_path):
    # A fresh workspace triggers the setup recommendation; in print mode it
    # and the progress line are diagnostics, so they belong on stderr and a
    # pipe (`koder -p ... | tool`) receives the answer alone.
    with Provider(plain_answer_plan) as provider:
        code, stdout, stderr, _ = run_headless(tmp_path, provider, "text", "answer please")
    assert code == 0, (stdout, stderr)
    assert stdout.strip() == "HEADLESS_ANSWER_ONLY", repr(stdout)
    assert "Setup Recommended" not in stdout
    assert "thinking" not in stdout
    assert "Setup Recommended" in stderr, stderr
