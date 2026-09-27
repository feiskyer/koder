#!/usr/bin/env python3
"""Bounded macOS PTY observations, not pixel-paint, IME or reference-app benchmarks."""

from __future__ import annotations

import argparse
import errno
import hashlib
import importlib.metadata
import json
import math
import os
import re
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from wcwidth import wcwidth

if os.name == "posix":
    import fcntl
    import pty
    import termios

# Also support the documented absolute-script invocation, without package/init edits.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.tmux_feature_scenarios import (  # noqa: E402
    RENDERER,
    RendererProbe,
    _read_renderer_receipt,
    _same_runtime_python,
)

COLUMNS, ROWS = 160, 48
POLL_SECONDS = 0.005
STARTUP_SECONDS, INPUT_SECONDS = 15.0, 2.0
QUIET_SECONDS, IDLE_SECONDS = 0.5, 1.0
STREAM_LINES, STREAM_DELAY = 1600, 0.1
STREAM_TEXT = "streaming fixture long line"
STREAM_FINAL = "measurement-stream-complete"
BUDGETS = {"input_p95_ms": 50.0, "input_p99_ms": 100.0, "warm_first_frame_p95_ms": 1000.0}
INITIALIZING_NOTICES = ("Initializing runtime", "Loading tools")
UNAVAILABLE_NOTICES = ("Initialization failed", "Execution unavailable")
ESCAPED_SGR = re.compile(r"\?\[(?:\d{1,3};)*\d{0,3}m")


class MeasurementError(RuntimeError):
    """An observation failed; its elapsed wait is not a latency sample."""


@dataclass(frozen=True)
class Options:
    source_root: Path
    runtime_python: Path
    output_dir: Path
    samples: int = 40
    startup_runs: int = 5


def parse_args(argv: list[str] | None = None) -> Options:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("source-root", "runtime-python", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40, help="2..60; alternating ASCII/CJK")
    parser.add_argument("--startup-runs", type=int, default=5, help="1..10, after one warm-up")
    args = parser.parse_args(argv)
    options = Options(
        args.source_root.expanduser().resolve(),
        # Keep the selected virtualenv identity, not the resolved base binary.
        args.runtime_python.expanduser().absolute(),
        args.output_dir.expanduser().absolute(),
        args.samples,
        args.startup_runs,
    )
    try:
        validate_options(options)
    except ValueError as error:
        parser.error(str(error))
    return options


def validate_options(options: Options) -> None:
    for relative in ("pyproject.toml", "koder_agent/cli.py", "scripts/fake_openai_chat_server.py"):
        if not (options.source_root / relative).is_file():
            raise ValueError(f"source-root is missing {relative}")
    if not options.runtime_python.is_file() or not os.access(options.runtime_python, os.X_OK):
        raise ValueError("runtime-python must be an existing executable; nothing is installed")
    if options.output_dir.exists() and not options.output_dir.is_dir():
        raise ValueError("output-dir must be a directory")
    if type(options.samples) is not int or not 2 <= options.samples <= 60:
        raise ValueError("samples must be 2..60 (both scripts; draft fits the 160-column composer)")
    if type(options.startup_runs) is not int or not 1 <= options.startup_runs <= 10:
        raise ValueError("startup-runs must be 1..10")


def percentile(values: list[float], percentile_value: float) -> float | None:
    """Nearest rank: sorted(x)[ceil(p * n / 100) - 1], no interpolation."""
    if not 0 < percentile_value <= 100:
        raise ValueError("percentile must be in (0, 100]")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values
    ):
        raise ValueError("latency values must be finite non-negative numbers")
    if not values:
        return None
    return sorted(values)[math.ceil(percentile_value * len(values) / 100) - 1]


def distribution(samples: list[dict[str, Any]]) -> dict[str, Any]:
    values = [sample["latency_ms"] for sample in samples]
    return {
        "count": len(values),
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "max_ms": max(values) if values else None,
    }


def source_fingerprint(root: Path) -> dict[str, Any]:
    """Include untracked product Python, but never follow links to personal files."""
    product = root / "koder_agent"
    if product.is_symlink():
        raise MeasurementError("source fingerprint refuses a symlinked product root")
    paths = []
    for directory, dirs, files in os.walk(product, followlinks=False):
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise MeasurementError("source fingerprint refuses symlinked product directories")
        dirs[:] = [name for name in dirs if name != "__pycache__"]
        paths.extend(Path(directory) / name for name in files if name.endswith(".py"))
    paths.extend((root / "pyproject.toml", root / "scripts/fake_openai_chat_server.py"))
    hashes = {}
    for path in sorted(paths):
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise MeasurementError("source fingerprint requires regular source files")
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {
        "sha256": digest,
        "files": hashes,
        "scope": "all product .py, pyproject and fixture; includes untracked .py",
    }


def python_command(options: Options, uv: str, *arguments: str) -> list[str]:
    return [
        uv,
        "run",
        "--no-project",
        "--no-env-file",
        "--no-config",
        "--offline",
        "--python",
        str(options.runtime_python),
        "python",
        *arguments,
    ]


def child_environment(options: Options, root: Path, prefix: str, uv: str) -> dict[str, str]:
    # Construct an allowlist from scratch: no inherited API keys, proxies,
    # PYTHONPATH, shell startup hooks, profiles, model endpoints or uv settings.
    return {
        "HOME": str(root / "home"),
        "USERPROFILE": str(root / "home"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_DATA_HOME": str(root / "data"),
        "TMPDIR": str(root / "tmp"),
        "PATH": os.pathsep.join(
            dict.fromkeys(
                (
                    str(options.runtime_python.parent),
                    str(Path(uv).parent),
                    "/usr/bin",
                    "/bin",
                )
            )
        ),
        "TERM": "xterm-256color",
        "LANG": "en_US.UTF-8",
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONPATH": str(options.source_root),
        "UV_PYTHON": str(options.runtime_python),
        "UV_PROJECT_ENVIRONMENT": prefix,
        "UV_NO_CONFIG": "1",
        "UV_NO_ENV_FILE": "1",
        "UV_OFFLINE": "1",
        "UV_PYTHON_DOWNLOADS": "never",
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        "OTEL_SDK_DISABLED": "true",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "AWS_EC2_METADATA_DISABLED": "true",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "PIP_CONFIG_FILE": os.devnull,
        "KODER_MODEL": "openai/koder-fixture",
        "KODER_SMALL_MODEL": "openai/koder-fixture",
        "KODER_CONTEXT_WINDOW": "128000",
        "KODER_API_KEY": "synthetic-pty-measurement-key",
    }


def fresh_workspace() -> Path:
    root = Path(tempfile.mkdtemp(prefix="koder-pty-measure-")).resolve()
    try:
        for name in ("home", "config", "cache", "data", "tmp", "repo"):
            (root / name).mkdir()
        (root / "repo/sample.txt").write_text("synthetic local fixture\n", encoding="utf-8")
        (root / "repo/AGENTS.md").write_text(
            "Use only sample.txt and the synthetic fixture. Do not contact external services.\n",
            encoding="utf-8",
        )
    except BaseException:
        shutil.rmtree(root)
        raise
    return root


def group_exists(group_id: int) -> bool:
    try:
        os.killpg(group_id, 0)
    except ProcessLookupError:
        return False
    return True


def stop_owned(process: subprocess.Popen) -> None:
    """Every process passed here was spawned by this probe in its own session."""
    # uv can exit before a surviving child. Its dedicated group remains owned
    # until all members disappear, not merely until the wrapper is reaped.
    if process.poll() is None or group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)
    else:
        process.wait(timeout=2)
    if group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 2
        while group_exists(process.pid):
            if time.monotonic() >= deadline:
                raise MeasurementError("owned process group did not exit")
            time.sleep(POLL_SECONDS)
    for name in ("stdin", "stdout", "stderr"):
        handle = getattr(process, name, None)
        if handle is not None:
            handle.close()


def release_owned(children: list[subprocess.Popen], fds: list[int], root: Path) -> None:
    errors = []
    for process in reversed(children):
        try:
            stop_owned(process)
        except BaseException as error:
            errors.append(error)
        finally:
            for name in ("stdin", "stdout", "stderr"):
                handle = getattr(process, name, None)
                if handle is not None:
                    try:
                        handle.close()
                    except OSError as error:
                        errors.append(error)
    for fd in fds:
        try:
            os.close(fd)
        except OSError as error:
            errors.append(error)
    if errors:
        # No automatic TemporaryDirectory finalizer may erase a live child's HOME.
        raise MeasurementError(f"cleanup failed; owned workspace retained at {root}") from errors[0]
    shutil.rmtree(root)


def runtime_metadata(options: Options, uv: str) -> dict[str, Any]:
    root = fresh_workspace()
    children: list[subprocess.Popen] = []
    code = """\
import importlib.metadata as m
import json, re, sys
names = sorted({
    re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
    for dist in m.distributions() if dist.metadata["Name"]
})
packages = {name: m.version(name) for name in names}
print(json.dumps(dict(executable=sys.executable, prefix=sys.prefix,
                     python=sys.version, packages=packages)))
"""
    try:
        process = subprocess.Popen(
            python_command(options, uv, "-c", code),
            cwd=root / "repo",
            env=child_environment(options, root, str(options.runtime_python.parent.parent), uv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        children.append(process)
        output, _errors = process.communicate(timeout=10)
        if process.returncode:
            raise MeasurementError("selected runtime metadata process failed")
        metadata = json.loads(output)
        if not metadata["packages"].get("koder"):
            raise MeasurementError("selected runtime has no installed Koder; nothing is installed")
        if not _same_runtime_python(metadata["executable"], str(options.runtime_python)):
            raise MeasurementError("runtime metadata came from a different interpreter")
        if (
            not isinstance(metadata.get("prefix"), str)
            or not Path(metadata["prefix"]).is_absolute()
        ):
            raise MeasurementError("selected runtime did not report an absolute prefix")
        return metadata
    finally:
        release_owned(children, [], root)


def load_pyte():
    try:
        import pyte
    except ImportError as error:
        raise MeasurementError(
            "pyte is missing from the controller; nothing was installed. Use an already-provisioned "
            "observer: uv run --no-project --no-env-file --python /path/to/observer/bin/python "
            f"python {Path(__file__).resolve()} --source-root ROOT --runtime-python APP_PYTHON "
            "--output-dir OUT. APP_PYTHON must remain the installed Koder runtime."
        ) from error
    replies = []
    screen = pyte.Screen(10, 5)
    screen.write_process_input = replies.append
    pyte.ByteStream(screen).feed(b"\x1b[2;3H\x1b[6n\x1b[c")
    if replies != ["\x1b[2;3R", "\x1b[?6c"]:
        raise MeasurementError("observer CPR/primary-DA self-check failed; no latency sample")
    return pyte


def _cells(text: str) -> list[str]:
    """Map rendered text to VT columns, not Python string offsets."""
    result: list[str] = []
    for char in unicodedata.normalize("NFC", text):
        width = wcwidth(char)
        if width < 0:
            raise MeasurementError("non-displayable character in VT text evidence")
        if width == 0:
            if result:
                index = len(result) - 1
                while index and not result[index]:
                    index -= 1
                result[index] = unicodedata.normalize("NFC", result[index] + char)
        else:
            result.append(char)
            if width > 1:
                result.extend([""] * (width - 1))
    return result


@dataclass(frozen=True)
class ComposerEvidence:
    first_row: int
    last_row: int
    left: int
    text_column: int
    right: int
    cursor: tuple[int, int]
    footer_row: int | None
    notice: str

    def matches(self, lines: list[str], expected: str, *, at_end: bool) -> bool:
        """Compare the entire known draft and caret within this input footprint.

        PTK's BeforeInput prefix occupies only the first row. Subsequent rows
        start at the input window's left edge; CJK occupies two VT columns.
        No matching against unrelated history, footer text or a marker suffix.
        """
        row, column = self.first_row, self.text_column
        expected_cells: dict[tuple[int, int], str] = {}
        carets = {(column, row)}
        for logical_index, logical in enumerate(expected.split("\n")):
            if logical_index:
                # BufferControl appends a possible-caret space on every logical
                # line, so an exactly full line reserves an extra physical row.
                if column == self.right:
                    row += 1
                row, column = row + 1, self.left
                carets.add((column, row))
            cells = _cells(logical)
            index = 0
            while index < len(cells):
                width = 1
                while index + width < len(cells) and cells[index + width] == "":
                    width += 1
                if width > self.right - self.left:
                    return False
                if column + width > self.right:
                    row, column = row + 1, self.left
                if row > self.last_row:
                    return False
                for offset in range(width):
                    expected_cells[row, column + offset] = cells[index + offset]
                column += width
                index += width
                # PTK reserves a blank caret cell at an exact wrap boundary.
                caret = (self.left, row + 1) if column == self.right else (column, row)
                carets.add(caret)
        if column == self.right:
            row, column = row + 1, self.left
        if row > self.last_row or self.cursor not in carets:
            return False
        if at_end and self.cursor != (column, row):
            return False
        for y in range(self.first_row, self.last_row + 1):
            actual = _cells(lines[y])
            start = self.text_column if y == self.first_row else self.left
            for x in range(start, self.right):
                value = actual[x] if x < len(actual) else " "
                if value != expected_cells.get((y, x), " "):
                    return False
        return True


def _dot_status_footer(fields: list[str], path_like) -> bool:
    """``model · cwd (branch) · N% context · <perm> mode · ~$cost`` (core/status_line.py).

    Every field after the model is optional but must appear in this order; any
    unexplained field fails closed.
    """
    model, rest = fields[0], fields[1:]
    if not model.strip() or "·" in model or "|" in model or not rest:
        return False
    checks = (
        lambda field: path_like(re.sub(r" \([^()]+\)$", "", field)),
        lambda field: re.fullmatch(r"(?:<1|\d+)% context", field) is not None,
        lambda field: re.fullmatch(r"[a-z][a-z' ]* mode", field) is not None,
        lambda field: re.fullmatch(r"~\$\d+\.\d{2}", field) is not None,
    )
    position = 0
    for field in rest:
        while position < len(checks) and not checks[position](field):
            position += 1
        if position == len(checks):
            return False
        position += 1
    return True


def _builtin_footer(text: str) -> bool:
    """Recognize the default status line used by our isolated POSIX fixtures.

    The status line compacts itself by dropping optional fields, so the same
    grammar holds at every width (core/status_line.py).
    """
    text = text.strip()

    def path_like(cwd):
        return cwd.startswith(("/", "~/")) or cwd == "~" or (cwd.startswith("...") and "/" in cwd)

    return " · " in text and _dot_status_footer(text.split(" · "), path_like)


def composer_evidence(screen, expected: str | None = None, *, at_end=False, _lines=None):
    """Identify the focused editor from cursor, prompt marker and live chrome.

    This is a small observer for the known next layout, not a VT parser.
    Unknown focus/layouts return no evidence rather than searching all › lines.
    _lines may reuse text from the same synchronous screen observation; it must
    never be retained across a pump, resize or another predicate invocation.
    """
    cursor = getattr(screen, "cursor", None)
    if cursor is None or cursor.hidden:
        return None
    lines = screen.display if _lines is None else _lines
    x, y = cursor.x, cursor.y
    if not (0 <= y < len(lines) and 0 <= x < screen.columns):
        return None
    cursor_cells = _cells(lines[y])
    if x < len(cursor_cells) and cursor_cells[x] == "":
        return None  # Not a Buffer caret boundary: inside a wide character.
    nonblank = [row for row, line in enumerate(lines) if line.strip()]
    tail = nonblank[-1] if nonblank else -1
    footer = tail if tail > y and _builtin_footer(lines[tail]) else None
    prefix = "› "
    candidates = []
    for first in range(y + 1):
        # The prompt marker is not ASCII. Skip only printable ASCII history:
        # invalid control cells must still fail the evidence check.
        if lines[first].isascii() and lines[first].isprintable():
            continue
        cells = _cells(lines[first])
        left = next((index for index, cell in enumerate(cells) if cell != " "), len(cells))
        padded = cells + [" "] * max(0, screen.columns - len(cells))
        if "".join(padded[left : left + len(prefix)]) != prefix:
            continue
        notice_row = first - 1
        notice = lines[notice_row].strip() if notice_row >= 0 else ""
        last = footer - 1 if footer is not None else max(y, tail)
        if footer is None and not notice.startswith(INITIALIZING_NOTICES + UNAVAILABLE_NOTICES):
            continue
        right, text_column = screen.columns, left + 2
        if not (first <= y <= last and (text_column if y == first else left) <= x < right):
            continue
        # A later composer or response/search control makes an earlier › line
        # history, not the focused editor. Probes never open these controls.
        if any(
            lines[row].lstrip().startswith(("›", "answer ›", "Search:", "I-search"))
            for row in range(first + 1, last + 1)
        ):
            continue
        evidence = ComposerEvidence(first, last, left, text_column, right, (x, y), footer, notice)
        if expected is None or evidence.matches(lines, expected, at_end=at_end):
            candidates.append(evidence)
    return candidates[0] if len(candidates) == 1 else None


class TerminalObserver:
    """One private PTY + a real pyte screen; no raw-substring timing oracle."""

    def __init__(self, master, process, fixture, raw, pyte_module):
        self.master, self.process, self.fixture, self.raw = master, process, fixture, raw
        self.screen = pyte_module.Screen(COLUMNS, ROWS)
        self.screen.write_process_input = self.reply
        self.stream = pyte_module.ByteStream(self.screen)
        self.bytes = 0
        self.last_output = time.monotonic()
        self.overhead = {
            "select_max_wait_ms": POLL_SECONDS * 1000,
            "feed_total_ms": 0.0,
            "feed_max_ms": 0.0,
            "reads": 0,
            "predicate_max_ms": 0.0,
            "query_replies": 0,
            "capture_total_ms": 0.0,
            "capture_max_ms": 0.0,
        }

    def alive(self):
        if self.process.poll() is not None or self.fixture.poll() is not None:
            raise MeasurementError("application or loopback fixture exited; no latency sample")

    def write(self, data: bytes):
        deadline = time.monotonic() + 0.25
        offset = 0
        while offset < len(data):
            self.alive()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MeasurementError("PTY input write timed out")
            _, writable, _ = select.select([], [self.master], [], min(POLL_SECONDS, remaining))
            if writable:
                try:
                    count = os.write(self.master, data[offset:])
                except BlockingIOError:
                    continue
                if not count:
                    raise MeasurementError("PTY input closed")
                offset += count

    def reply(self, text: str):
        # pyte emits CPR/DSR/primary DA responses using its actual cursor state.
        self.overhead["query_replies"] += 1
        self.write(text.encode("ascii"))

    def pump(self, seconds=POLL_SECONDS):
        self.alive()
        readable, _, _ = select.select([self.master], [], [], max(0, min(seconds, POLL_SECONDS)))
        if not readable:
            return
        capture_started = time.monotonic()
        try:
            data = os.read(self.master, 65536)
        except BlockingIOError:
            return
        except OSError as error:
            if error.errno == errno.EIO:
                raise MeasurementError("PTY closed; no latency sample") from error
            raise
        if not data:
            raise MeasurementError("PTY EOF; no latency sample")
        self.raw.write(data)
        capture_ms = (time.monotonic() - capture_started) * 1000
        self.overhead["capture_total_ms"] += capture_ms
        self.overhead["capture_max_ms"] = max(self.overhead["capture_max_ms"], capture_ms)
        self.bytes += len(data)
        self.last_output = time.monotonic()
        started = time.monotonic()
        self.stream.feed(data)
        elapsed = (time.monotonic() - started) * 1000
        self.overhead["reads"] += 1
        self.overhead["feed_total_ms"] += elapsed
        self.overhead["feed_max_ms"] = max(self.overhead["feed_max_ms"], elapsed)
        self.alive()

    def wait_for(self, predicate, timeout, description):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.pump(min(POLL_SECONDS, deadline - time.monotonic()))
            before = time.monotonic()
            matched = predicate()
            observed = time.monotonic()
            self.overhead["predicate_max_ms"] = max(
                self.overhead["predicate_max_ms"], (observed - before) * 1000
            )
            if matched and observed <= deadline:
                self.alive()
                return observed
        raise MeasurementError(f"timed out waiting for {description}; no latency sample")

    def text(self):
        return "\n".join(self.screen.display)

    def composer(self, expected: str | None = None, *, at_end=False, _lines=None):
        return composer_evidence(self.screen, expected, at_end=at_end, _lines=_lines) is not None

    def ready(self):
        """Early editable input is genuine, but does not attest runtime readiness."""
        flags = termios.tcgetattr(self.master)[3]
        # Kernel echo would be a false input-to-visible sample, not a composer.
        return self.composer() and not flags & (termios.ECHO | termios.ICANON)

    def operational_ready(self, *, _lines=None):
        if getattr(self.screen.cursor, "hidden", True):
            return False
        # The fixture and injected probes contain no escaped SGR literals. Keep
        # startup output corruption detectable even outside the focused editor;
        # excluding historical › lines is not permission to ignore damaged UI.
        lines = self.screen.display if _lines is None else _lines
        if ESCAPED_SGR.search("\n".join(lines)):
            raise MeasurementError("visible escaped terminal controls in controlled probe output")
        flags = termios.tcgetattr(self.master)[3]
        evidence = composer_evidence(self.screen, _lines=lines)
        if evidence is None or flags & (termios.ECHO | termios.ICANON):
            return False
        if evidence.notice.startswith(UNAVAILABLE_NOTICES):
            raise MeasurementError(
                "runtime initialization failed; editable draft is not operational"
            )
        return evidence.footer_row is not None and not evidence.notice.startswith(
            INITIALIZING_NOTICES
        )


def checked_receipt(probe: RendererProbe, process=None) -> dict[str, Any] | None:
    try:
        receipt = _read_renderer_receipt(probe)
    except RuntimeError as error:
        raise MeasurementError(f"first-frame identity failure: {error}") from error
    if receipt is not None:
        if (receipt["columns"], receipt["rows"]) != (COLUMNS, ROWS):
            raise MeasurementError("first-frame dimensions do not match the private PTY")
        if process is not None:
            try:
                owned = os.getpgid(receipt["pid"]) == process.pid
            except ProcessLookupError:
                owned = False
            if not owned:
                raise MeasurementError("first-frame PID is not in the owned application group")
    return receipt


def retain_receipt(probe: RendererProbe, receipt: dict[str, Any], target: Path) -> None:
    """Retain actual producer bytes, never a hand-written first-frame substitute."""
    if probe.path.parent.resolve() != probe.home:
        raise MeasurementError("receipt HOME changed before retention")
    descriptor = os.open(probe.path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise MeasurementError("receipt is not a regular file")
        data = os.read(descriptor, 65537)
    finally:
        os.close(descriptor)
    if len(data) > 65536:
        raise MeasurementError("receipt exceeds bounded size")
    original = json.loads(data)
    if not isinstance(original, dict) or any(
        original.get(key) != value for key, value in receipt.items()
    ):
        raise MeasurementError("receipt changed after identity validation")
    with target.open("xb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(data)


def loopback_ready(path: Path) -> str | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").strip()
    parsed = urlsplit(text.removeprefix("ready "))
    if (
        not text.startswith("ready http://")
        or parsed.hostname != "127.0.0.1"
        or parsed.username
        or parsed.password
        or parsed.path != "/v1"
        or parsed.query
        or parsed.fragment
        or not parsed.port
    ):
        raise MeasurementError("fixture ready-file did not identify a loopback endpoint")
    return text.removeprefix("ready ")


@contextmanager
def session(options: Options, uv: str, metadata, pyte_module, artifacts: Path, label: str):
    root = fresh_workspace()
    children: list[subprocess.Popen] = []
    fds: list[int] = []
    raw = None
    observer = None
    try:
        env = child_environment(options, root, metadata["prefix"], uv)
        ready, log = root / "fixture.ready", root / "fixture.log"
        fixture = subprocess.Popen(
            python_command(
                options,
                uv,
                str(options.source_root / "scripts/fake_openai_chat_server.py"),
                "--port",
                "0",
                "--response",
                STREAM_FINAL,
                "--log-file",
                str(log),
                "--ready-file",
                str(ready),
                "--scenario",
                "streaming_tool_queue",
                "--stream-delay",
                str(STREAM_DELAY),
                "--stream-lines",
                str(STREAM_LINES),
            ),
            cwd=root / "repo",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        children.append(fixture)
        deadline = time.monotonic() + 5
        url = None
        while time.monotonic() < deadline:
            if fixture.poll() is not None:
                raise MeasurementError("loopback fixture exited during startup")
            url = loopback_ready(ready)
            if url:
                break
            time.sleep(POLL_SECONDS)
        if url is None:
            raise MeasurementError("loopback fixture startup timed out")
        nonce = uuid.uuid4().hex
        receipt_path = root / "home" / f"first-frame-{nonce}.json"
        if os.path.lexists(receipt_path):
            raise MeasurementError("first-frame receipt path must be fresh")
        probe = RendererProbe(
            root / "home", receipt_path, nonce, RENDERER, str(options.runtime_python)
        )
        env.update(
            KODER_BASE_URL=url, KODER_TUI_PROBE_PATH=str(receipt_path), KODER_TUI_RUN_ID=nonce
        )
        master, slave = pty.openpty()
        fds.extend((master, slave))
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLUMNS, 0, 0))
        os.set_blocking(master, False)
        raw = (artifacts / f"{label}.vt").open("xb", buffering=0)
        os.fchmod(raw.fileno(), 0o600)
        # Check the actual module origin before running the CLI. Never silently
        # measure the installed editable checkout instead of --source-root.
        launcher = (
            "import pathlib,sys,koder_agent.cli as c;"
            "root=pathlib.Path(sys.argv.pop(1)).resolve();"
            "assert pathlib.Path(c.__file__).resolve()==root/'koder_agent'/'cli.py',"
            "'source routing mismatch';c.run()"
        )
        started = time.monotonic()
        process = subprocess.Popen(
            python_command(
                options,
                uv,
                "-c",
                launcher,
                str(options.source_root),
                "--teammate-mode",
                "in-process",
            ),
            cwd=root / "repo",
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
        )
        children.append(process)
        os.close(slave)
        fds.remove(slave)
        observer = TerminalObserver(master, process, fixture, raw, pyte_module)
        receipt = None

        def first_frame():
            nonlocal receipt
            receipt = checked_receipt(probe, process)
            return receipt is not None

        observed = observer.wait_for(first_frame, STARTUP_SECONDS, "valid first-frame receipt")
        retain_receipt(probe, receipt, artifacts / f"{label}.first-frame.json")
        observer.receipt = receipt
        observer.startup_ms = (observed - started) * 1000
        observer.wait_for(observer.ready, 5, "real composer with kernel echo disabled")
        observer.overhead["editable_observed"] = True
        yield observer
        observer.alive()
    finally:
        try:
            release_owned(children, fds, root)
        finally:
            if raw is not None:
                raw.close()
            if observer is not None:
                with (artifacts / f"{label}.observer.json").open("x", encoding="utf-8") as handle:
                    json.dump(observer.overhead, handle, indent=2)


def cpu_time(pid: int) -> dict[str, Any]:
    """Quantized application-PID CPU only; never substitute zero for unavailable."""
    try:
        completed = subprocess.run(
            ["/bin/ps", "-p", str(pid), "-o", "time="],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=1,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        )
        text = completed.stdout.strip()
        if completed.returncode or not re.fullmatch(
            r"(?:\d+-)?\d+:\d{2}(?::\d{2})?(?:\.\d+)?", text
        ):
            raise ValueError("CPU counter unavailable")
        days = 0
        if "-" in text:
            day_text, text = text.split("-", 1)
            days = int(day_text)
        fields = [float(part) for part in text.split(":")]
        seconds = days * 86400 + sum(
            value * 60**index for index, value in enumerate(reversed(fields))
        )
        resolution = 10 ** -len(text.rsplit(".", 1)[1]) if "." in text else 1.0
        return {"seconds": seconds, "resolution_s": resolution}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"seconds": None, "reason": "application PID CPU counter unmeasured"}


def observe_idle(observer: TerminalObserver) -> dict[str, Any]:
    operational_at = observer.wait_for(
        lambda: observer.operational_ready() and observer.composer("", at_end=True),
        STARTUP_SECONDS,
        "operational empty composer (initialization finished and status populated)",
    )
    # Loading may be quiet for much longer than QUIET_SECONDS. It cannot donate
    # quiet time to an operational-idle observation.
    observer.wait_for(
        lambda: (
            observer.operational_ready()
            and time.monotonic() - max(observer.last_output, operational_at) >= QUIET_SECONDS
        ),
        5,
        "settled operational idle output",
    )
    first_cpu = cpu_time(observer.receipt["pid"])
    start_bytes, started = observer.bytes, time.monotonic()
    deadline = started + IDLE_SECONDS
    while time.monotonic() < deadline:
        observer.pump(min(POLL_SECONDS, deadline - time.monotonic()))
        if not observer.screen.cursor.hidden and not observer.operational_ready():
            raise MeasurementError("operational readiness lost during idle observation")
    observed = time.monotonic()
    if not observer.operational_ready():
        raise MeasurementError("operational idle ended without a focused ready editor")
    last_cpu = cpu_time(observer.receipt["pid"])
    observer.alive()
    delta = None
    if first_cpu["seconds"] is not None and last_cpu["seconds"] is not None:
        candidate = last_cpu["seconds"] - first_cpu["seconds"]
        if candidate >= 0:
            delta = candidate
    return {
        "settle_quiet_s": QUIET_SECONDS,
        "readiness": "operational before quiet window and CPU sampling",
        "window_s": observed - started,
        "output_bytes": observer.bytes - start_bytes,
        "cpu": {
            "status": "observed_quantized" if delta is not None else "unmeasured",
            "delta_s": delta,
            "before": first_cpu,
            "after": last_cpu,
            "scope": "attested application PID, excludes uv/fixture/controller/descendants",
            "interval": "counter reads surrounding the output window, including query overhead",
            "zero_definition": "unchanged quantized counters, not proof of zero CPU work",
        },
    }


def input_marker(index: int, streaming: bool) -> tuple[str, str]:
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    cjk = bool(index % 2)
    prefix = ("文" if cjk else "S") if streaming else ("中" if cjk else "Q")
    return prefix + alphabet[index // 2], "cjk" if cjk else "ascii"


def observe_input(observer: TerminalObserver, index: int, draft: str, streaming: bool):
    marker, kind = input_marker(index, streaming)
    expected = draft + marker

    def load_present(lines):
        text = "\n".join(lines)
        if streaming and (STREAM_TEXT not in text or STREAM_FINAL in text):
            raise MeasurementError("streaming load ended or is not visible; no latency sample")

    observer.alive()
    lines = tuple(observer.screen.display)
    load_present(lines)
    if not observer.operational_ready(_lines=lines):
        raise MeasurementError("runtime/editor is not operational or kernel echo is enabled")
    if not observer.composer(draft, at_end=True, _lines=lines):
        raise MeasurementError("editable composer text/caret differs from the known injected draft")
    if marker in draft:
        raise MeasurementError("probe marker was already in the injected draft")
    started = time.monotonic()
    observer.write(marker.encode("utf-8"))  # Deliberately no Enter/clear for any probe.

    def marker_visible():
        # Read the whole screen once after this pump. Reusing this immutable
        # text for load/readiness/draft checks avoids rebuilding every VT cell
        # five times without caching stale text between observations.
        current_lines = tuple(observer.screen.display)
        load_present(current_lines)
        return observer.operational_ready(_lines=current_lines) and observer.composer(
            expected, at_end=True, _lines=current_lines
        )

    observed = observer.wait_for(marker_visible, INPUT_SECONDS, "emulated-visible composer draft")
    return {
        "index": index,
        "kind": kind,
        "marker": marker,
        "latency_ms": (observed - started) * 1000,
        "draft_preserved": True,
    }, expected


def assess(samples: dict[str, list], options: Options, failed: bool) -> dict[str, Any]:
    summaries = {key: distribution(items) for key, items in samples.items()}
    for metric in ("idle_input", "streaming_input"):
        for kind in ("ascii", "cjk"):
            summaries[f"{metric}_{kind}"] = distribution(
                [sample for sample in samples[metric] if sample["kind"] == kind]
            )
    complete = (
        len(samples["warm_first_frame"]) == options.startup_runs
        and len(samples["idle_input"]) == len(samples["streaming_input"]) == options.samples
    )
    checks = {}
    for metric, summary in summaries.items():
        threshold = 1000.0 if metric == "warm_first_frame" else 50.0
        checks[f"{metric}_p95"] = (
            None if summary["p95_ms"] is None else summary["p95_ms"] <= threshold
        )
        if metric != "warm_first_frame":
            checks[f"{metric}_p99"] = (
                None if summary["p99_ms"] is None else summary["p99_ms"] <= 100.0
            )
    return {
        "distributions": summaries,
        "budget_checks": checks,
        "status": (
            "failed"
            if failed
            else (
                "incomplete"
                if not complete
                else ("pass" if all(checks.values()) else "budget_exceeded")
            )
        ),
        "percentiles": "nearest rank ceil(p*n/100), no interpolation; n=40 p99 is the maximum",
        "budget_acceptance": not failed and complete and all(checks.values()),
    }


def run_probe(options: Options) -> tuple[int, Path]:
    validate_options(options)
    options.output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = options.output_dir / f"tui-measure-{uuid.uuid4().hex}"
    artifacts.mkdir(mode=0o700)  # Fail on collision; never replace a previous run.
    result: dict[str, Any] = {
        "run_id": artifacts.name,
        "source_root": str(options.source_root),
        "runtime_python": str(options.runtime_python),
        "platform": sys.platform,
        "viewport": {"columns": COLUMNS, "rows": ROWS},
        "budgets": BUDGETS,
        "samples": {"warm_first_frame": [], "idle_input": [], "streaming_input": []},
        "failures": [],
        "warmup": None,
        "idle": None,
        "definitions": {
            "startup": "before uv Popen to observed validated first-frame receipt; fresh process/profile, warmed filesystem caches; setup/fixture excluded",
            "input": "before PTY write to exact accumulated draft at the focused VT caret; operational ASCII/CJK input, no Enter; observer overhead included",
            "readiness": "genuine first-frame/early editable input is separate from operational readiness: live initialization notice absent and status footer populated; no new budget",
            "traffic": "model requests use the loopback fixture; default application startup/update checks may contact PyPI or other configured services; not a loopback-only traffic guarantee",
            "not_measured": [
                "cold caches",
                "pixels/paint",
                "real IME",
                "native copy",
                "resize",
                "cancel",
                "reference-app parity",
            ],
            "raw_vt": "actual received PTY output from startup to measurement end, no timestamps/video/pixel claims",
            "observer": "5ms maximum select wait; per-session capture/feed/predicate overhead retained, never subtracted",
            "fixture": {
                "scenario": "streaming_tool_queue",
                "lines": STREAM_LINES,
                "delay_s": STREAM_DELAY,
            },
        },
    }
    phase = "preflight"
    interrupted = False
    try:
        if os.name != "posix" or sys.platform != "darwin":
            raise MeasurementError(
                "only macOS POSIX PTYs are supported; this platform is unmeasured"
            )
        uv = shutil.which("uv")
        if uv is None:
            raise MeasurementError("uv is required; nothing is installed")
        pyte_module = load_pyte()  # Only the controller imports this measurement dependency.
        result["observer"] = {
            "python": sys.executable,
            "pyte_version": importlib.metadata.version("pyte"),
        }
        phase = "runtime_metadata"
        metadata = runtime_metadata(options, uv)
        result["runtime"] = metadata
        phase = "source_fingerprint"
        result["source_fingerprint"] = source_fingerprint(options.source_root)
        phase = "warmup"
        with session(options, uv, metadata, pyte_module, artifacts, phase) as observer:
            result["warmup"] = {
                "latency_ms": observer.startup_ms,
                "excluded_from_percentiles": True,
            }
        for index in range(options.startup_runs):
            phase = f"startup-{index:02d}"
            with session(options, uv, metadata, pyte_module, artifacts, phase) as observer:
                # Append only after successful ownership cleanup as well as attestation.
                sample = {"index": index, "latency_ms": observer.startup_ms}
            result["samples"]["warm_first_frame"].append(sample)
        for streaming, metric in ((False, "idle_input"), (True, "streaming_input")):
            phase = metric
            with session(options, uv, metadata, pyte_module, artifacts, phase) as observer:
                if streaming:
                    observer.wait_for(
                        lambda: observer.operational_ready() and observer.composer("", at_end=True),
                        STARTUP_SECONDS,
                        "operational empty composer before stream activation",
                    )
                    observer.write(b"Use the sample file tool before answering.\r")
                    observer.wait_for(
                        lambda: STREAM_TEXT in observer.text() and observer.operational_ready(),
                        10,
                        "active fixture stream",
                    )
                else:
                    result["idle"] = observe_idle(observer)
                draft = ""
                for index in range(options.samples):
                    phase = f"{metric}-{index:02d}"
                    sample, draft = observe_input(observer, index, draft, streaming)
                    # Preserve valid observations even if a later sample fails.
                    # The failing operation is never appended or ranked.
                    result["samples"][metric].append(sample)
        phase = "source_verification"
        result["source_fingerprint_after"] = source_fingerprint(options.source_root)
        if result["source_fingerprint_after"] != result["source_fingerprint"]:
            raise MeasurementError("source changed during measurement; budget acceptance invalid")
    except (Exception, KeyboardInterrupt) as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        result["failures"].append(
            {"phase": phase, "type": type(error).__name__, "reason": str(error)}
        )
        print(f"{phase}: {error}", file=sys.stderr)
    result.update(assess(result["samples"], options, bool(result["failures"])))
    with (artifacts / "report.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return (130 if interrupted else (0 if result["budget_acceptance"] else 1)), artifacts


def main(argv: list[str] | None = None) -> int:
    options = parse_args(argv)
    code, artifacts = run_probe(options)
    print(f"PTY measurement report: {artifacts / 'report.json'}")
    if code:
        print(
            "Measurement failed, incomplete or exceeded the fixed budgets; see failures/budget_checks.",
            file=sys.stderr,
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
