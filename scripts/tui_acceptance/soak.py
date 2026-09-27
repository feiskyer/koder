#!/usr/bin/env python3
"""Bounded P4/J15 real-PTY long-session workload; --smoke is NOT acceptance.

Run with an already-provisioned pyte controller, using uv run --no-project
--no-env-file --no-config --offline --python CONTROLLER python /path/to/soak.py
--source-root ROOT --runtime-python APP_PYTHON --output-dir OUT.
APP_PYTHON is the currently installed Koder interpreter, not the controller.

Defaults: 3600 seconds of evenly paced work, 500 real SDK user turns, >=10 MiB
of semantic UTF-8 responses. No product patches, compaction overrides, model
budget changes, package installation, real credentials, or real providers.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import stat
import struct
import subprocess
import sys
import time
import uuid
from collections import Counter, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.tui_acceptance import measure, memory_budget  # noqa: E402

PROVIDER_PATH = "tests/fixtures/tui_acceptance/soak_provider.py"
_spec = importlib.util.spec_from_file_location(
    "_koder_soak_provider", Path(__file__).resolve().parents[2] / PROVIDER_PATH
)
provider = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provider)

ACCEPTANCE_SECONDS = 3600
ACCEPTANCE_TURNS = 500
ACCEPTANCE_BYTES = 10 * 1024 * 1024
MAX_VT_BYTES = 512 * 1024 * 1024
MAX_SESSION_BYTES = 32 * 1024 * 1024
MAX_SESSION_ITEM_BYTES = 256 * 1024
MAX_EVENT_BYTES = 16384
MAX_HISTORY_ROWS = 4096
SOURCE_EXTRAS = (
    "scripts/tui_acceptance/soak.py",
    "scripts/tui_acceptance/measure.py",
    "scripts/tmux_feature_scenarios.py",
    PROVIDER_PATH,
    "tests/e2e/tui_feature_scenarios.json",
    "koder_agent/data/model_prices_and_context_window.json",
)


@dataclass(frozen=True)
class SoakOptions:
    measurement: measure.Options
    duration_seconds: float = ACCEPTANCE_SECONDS
    turns: int = ACCEPTANCE_TURNS
    bytes_per_turn: int = 24576
    turn_timeout: float = 90
    completion_grace: float = 120
    sample_interval: float = 5
    smoke: bool = False


def validate_options(options: SoakOptions) -> None:
    measure.validate_options(options.measurement)
    for field, low, high in (
        ("duration_seconds", 1, 7200),
        ("turn_timeout", 1, 120),
        ("completion_grace", 1, 300),
        ("sample_interval", 0.1, 30),
    ):
        value = getattr(options, field)
        if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{field} must be finite and within {low}..{high}")
    if type(options.turns) is not int or not 1 <= options.turns <= provider.MAX_TURNS:
        raise ValueError("turns must be 1..2000")
    if type(options.bytes_per_turn) is not int or not 1024 <= options.bytes_per_turn <= 65536:
        raise ValueError("bytes-per-turn must be 1024..65536")
    if type(options.smoke) is not bool:
        raise ValueError("smoke must be an explicit boolean")
    if not options.smoke and (
        options.duration_seconds < ACCEPTANCE_SECONDS
        or options.turns < ACCEPTANCE_TURNS
        or options.turns * options.bytes_per_turn < ACCEPTANCE_BYTES
    ):
        raise ValueError("reduced workload requires --smoke (non-acceptance)")
    for relative in SOURCE_EXTRAS:
        path = options.measurement.source_root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"source-root lacks a regular {relative}")
    if (options.measurement.source_root / "scripts/tui_acceptance/soak.py").resolve() != Path(
        __file__
    ).resolve():
        raise ValueError(
            "invoke the soak.py belonging to source-root; controller provenance differs"
        )


def parse_args(argv=None) -> SoakOptions:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("source-root", "runtime-python", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--duration-seconds", type=float, default=ACCEPTANCE_SECONDS)
    parser.add_argument("--turns", type=int, default=ACCEPTANCE_TURNS)
    parser.add_argument("--bytes-per-turn", type=int, default=24576)
    parser.add_argument("--turn-timeout", type=float, default=90)
    parser.add_argument("--completion-grace", type=float, default=120)
    parser.add_argument("--sample-interval", type=float, default=5)
    parser.add_argument(
        "--probe-samples", type=int, default=40, help="2..60, per before/after probe"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="never produce acceptance, even if long"
    )
    args = parser.parse_args(argv)
    options = SoakOptions(
        measure.Options(
            args.source_root.expanduser().resolve(),
            args.runtime_python.expanduser().absolute(),
            args.output_dir.expanduser().absolute(),
            args.probe_samples,
            1,
        ),
        args.duration_seconds,
        args.turns,
        args.bytes_per_turn,
        args.turn_timeout,
        args.completion_grace,
        args.sample_interval,
        args.smoke,
    )
    try:
        validate_options(options)
    except ValueError as error:
        parser.error(str(error))
    return options


def fingerprint(root: Path) -> dict:
    result = measure.source_fingerprint(root)
    files = dict(result["files"])
    for relative in SOURCE_EXTRAS:
        path = root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise measure.MeasurementError("acceptance fingerprint requires regular local files")
        files[relative] = provider.digest(path.read_bytes())
    return {
        "files": files,
        "sha256": provider.digest(json.dumps(files, sort_keys=True).encode()),
        "scope": "measure source fingerprint plus driver, observer, provider, manifest, cost map",
    }


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def append_json(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def regular_file(path: Path, root: Path) -> None:
    if not path.absolute().is_relative_to(root) or not path.resolve().is_relative_to(root):
        raise measure.MeasurementError("evidence path escaped its private workspace")
    current = path
    while current != root:
        if current.is_symlink():
            raise measure.MeasurementError("symlink in private evidence path")
        current = current.parent
    if not stat.S_ISREG(path.stat().st_mode):
        raise measure.MeasurementError("evidence is not a regular file")


class CappedVT:
    """The raw VT is streamed to disk, never retained as an ever-growing string."""

    def __init__(self, handle, limit=MAX_VT_BYTES):
        self.handle, self.limit, self.bytes = handle, limit, 0

    def write(self, data: bytes):
        if self.bytes + len(data) > self.limit:
            raise measure.MeasurementError("raw VT byte cap exceeded; capture is incomplete")
        written = self.handle.write(data)
        self.bytes += written
        if written != len(data):
            raise measure.MeasurementError("incomplete raw VT write")
        return written


class RenderedHistory:
    """Actual full-screen VT scrollback plus the current screen, one turn at a time.

    Scrolled rows are immutable observations, not raw write/substring counts.
    Cursor-addressed repaint of the same cells does not append history. Global
    scroll row positions keep a previously sealed BEGIN/FINAL from reappearing
    at a new position in a later turn. No product commit event is manufactured.
    """

    def __init__(self):
        self.origin = 0
        self.rows: list[tuple[int, str]] = []
        self.expected: list[str] | None = None
        self.index: int | None = None
        self.begin_token = self.final_token = ""
        self.sealed: dict[str, int] = {}
        self.alternate = False
        self.last_check: dict = {}

    @staticmethod
    def line(screen, row: int) -> str:
        return "".join(screen.buffer[row][column].data for column in range(screen.columns))

    def check_sealed(self, position: int, text: str) -> None:
        for pattern in (provider.BEGIN_PATTERN, provider.FINAL_PATTERN):
            for match in pattern.finditer(text):
                previous = self.sealed.get(match[0])
                if previous is not None and previous != position:
                    raise measure.MeasurementError("duplicate sealed body in new VT history rows")

    def scrolled(self, text: str) -> None:
        self.check_sealed(self.origin, text)
        if self.expected is not None:
            if len(self.rows) >= MAX_HISTORY_ROWS:
                raise measure.MeasurementError(
                    "per-turn VT history bound exceeded; no rows discarded"
                )
            self.rows.append((self.origin, text))
        self.origin += 1

    def begin(self, run_id: str, index: int, payload: str, columns: int) -> None:
        if self.alternate:
            raise measure.MeasurementError("alternate-screen history is outside this observer")
        body = provider.visible_body(payload)
        expected = body.splitlines()
        if any(
            line != line.strip(" ") or len(measure._cells(line)) > columns - 2 for line in expected
        ):
            raise measure.MeasurementError("fixture body must fit literal non-wrapped VT rows")
        self.rows = []
        self.expected, self.index = expected, index
        self.begin_token = provider.begin_marker(run_id, index)
        self.final_token = provider.final_marker(run_id, index)
        self.last_check = {"status": "awaiting_body", "index": index}

    def snapshot(self, screen) -> list[tuple[int, str]]:
        viewport = [(self.origin + row, self.line(screen, row)) for row in range(screen.lines)]
        for position, text in viewport:
            self.check_sealed(position, text)
        return [*self.rows, *viewport]

    def inspect(self, screen) -> dict | None:
        if self.expected is None:
            raise measure.MeasurementError("VT body observation was not armed before submission")
        rows = self.snapshot(screen)
        lines = [text.strip(" ") for _, text in rows]
        starts = [i for i, line in enumerate(lines) if self.begin_token in line]
        ends = [i for i, line in enumerate(lines) if self.final_token in line]
        if len(starts) > 1 or len(ends) > 1:
            raise measure.MeasurementError("duplicated whole body/final in actual VT history")
        if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
            self.last_check = {
                "status": "missing_body_boundaries",
                "starts": len(starts),
                "ends": len(ends),
            }
            return None
        start, end = starts[0], ends[0]
        actual = lines[start : end + 1]
        if actual != self.expected:
            mismatch = next(
                (i for i, (left, right) in enumerate(zip(actual, self.expected)) if left != right),
                min(len(actual), len(self.expected)),
            )
            self.last_check = {
                "status": "body_mismatch",
                "actual_rows": len(actual),
                "expected_rows": len(self.expected),
                "first_mismatch": mismatch,
                "actual": actual[mismatch] if mismatch < len(actual) else None,
                "expected": self.expected[mismatch] if mismatch < len(self.expected) else None,
            }
            return None
        # Boundary markers alone are not a duplication oracle. A second copy
        # of the body with those markers removed still repeats turn-specific
        # heading/record rows outside the one valid block.
        identifying_rows = {
            line
            for line in self.expected
            if line.startswith(("## Synthetic workload", "Record "))
            or re.match(r"\| [0-9]{6}\.[0-9]{4} \|", line)
        }
        if any(line in identifying_rows for i, line in enumerate(lines) if not start <= i <= end):
            raise measure.MeasurementError("duplicate body rows outside its VT boundaries")
        # Only actual decoded row content earns bytes; Markdown fence delimiters
        # and terminal padding are explicitly excluded from the semantic floor.
        encoded = ("\n".join(actual) + "\n").encode("utf-8")
        self.last_check = {
            "status": "exact_body_once",
            "index": self.index,
            "body_utf8_bytes": len(encoded),
            "body_sha256": provider.digest(encoded),
            "body_rows": len(actual),
            "begin_position": rows[start][0],
            "final_position": rows[end][0],
            "begin_occurrences": len(starts),
            "final_occurrences": len(ends),
            "scrolled_rows_observed": len(self.rows),
            "history_row_limit": MAX_HISTORY_ROWS,
        }
        return self.last_check

    def seal(self, screen, path: Path) -> dict:
        evidence = self.inspect(screen)
        if evidence is None:
            raise measure.MeasurementError(f"VT body incomplete: {self.last_check}")
        self.sealed[self.begin_token] = evidence["begin_position"]
        self.sealed[self.final_token] = evidence["final_position"]
        write_json(
            path,
            {
                **evidence,
                "definition": "full-screen scrolled VT rows plus current viewport; not product events",
                "observed_rows": self.snapshot(screen),
            },
        )
        return evidence


def history_observer(pyte_module):
    """Compose the existing TerminalObserver with a narrowly extended real pyte Screen."""

    class HistoryScreen(pyte_module.Screen):
        def __init__(self, columns, lines):
            self.soak_history = RenderedHistory()
            super().__init__(columns, lines)

        def index(self):
            top, bottom = self.margins or (0, self.lines - 1)
            if self.cursor.y == bottom:
                if (top, bottom) != (0, self.lines - 1):
                    if self.soak_history.expected is not None:
                        raise measure.MeasurementError(
                            "partial-region scrolling is not native scrollback"
                        )
                else:
                    self.soak_history.scrolled(RenderedHistory.line(self, top))
            super().index()

        def reset(self):
            if self.soak_history.expected is not None:
                raise measure.MeasurementError("terminal reset invalidates VT history evidence")
            super().reset()

        def erase_in_display(self, how=0, *args, **kwargs):
            if how == 3 and self.soak_history.expected is not None:
                raise measure.MeasurementError("scrollback erase invalidates VT history evidence")
            super().erase_in_display(how, *args, **kwargs)

        def set_mode(self, *modes, **kwargs):
            if kwargs.get("private") and {47, 1047, 1049}.intersection(modes):
                self.soak_history.alternate = True
                if self.soak_history.expected is not None:
                    raise measure.MeasurementError(
                        "alternate screen invalidates VT history evidence"
                    )
            super().set_mode(*modes, **kwargs)

        def reset_mode(self, *modes, **kwargs):
            if kwargs.get("private") and {47, 1047, 1049}.intersection(modes):
                self.soak_history.alternate = False
            super().reset_mode(*modes, **kwargs)

    return SimpleNamespace(Screen=HistoryScreen, ByteStream=pyte_module.ByteStream)


class SoakInterrupted(KeyboardInterrupt):
    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"controller received {signal.Signals(signum).name}")


_cancellation: ContextVar[Any] = ContextVar("soak_cancellation", default=None)


class Cancellation:
    """Unwind once; defer subsequent signals and all owned-resource acquisition."""

    def __init__(self):
        self.first: int | None = None
        self.counts: Counter = Counter()
        self.depth = 0
        self.unwinding = False

    def handle(self, signum, _frame):
        self.counts[signal.Signals(signum).name] += 1
        self.first = self.first or signum
        self.check()

    def check(self):
        if self.first is not None and not self.depth and not self.unwinding:
            self.unwinding = True
            raise SoakInterrupted(self.first)

    @contextmanager
    def defer(self, *, raise_after=True):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if raise_after and sys.exc_info()[0] is None:
                self.check()


@contextmanager
def cancellation_scope():
    current = _cancellation.get()
    if current is not None:
        yield current
        return
    current = Cancellation()
    originals = {}
    token = _cancellation.set(current)
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            originals[signum] = signal.signal(signum, current.handle)
        yield current
    finally:
        for signum, original in originals.items():
            signal.signal(signum, original)
        _cancellation.reset(token)


@contextmanager
def deferred_cancellation(*, raise_after=True):
    current = _cancellation.get()
    if current is None:
        yield
    else:
        with current.defer(raise_after=raise_after):
            yield


@dataclass(frozen=True)
class Deadline:
    end: float

    def remaining(self, maximum: float) -> float:
        remaining = min(maximum, self.end - time.monotonic())
        if remaining <= 0:
            raise measure.MeasurementError("bounded workload deadline expired")
        return remaining


class ProviderLedger:
    """Incremental bounded metadata only; payloads remain in provider files."""

    def __init__(self, path: Path, maximum_requests: int):
        self.path, self.maximum_requests = path, maximum_requests
        self.offset = 0
        self.requests: dict[str, dict] = {}
        self.served: set[str] = set()
        self.turns: dict[int, str] = {}
        self.summaries_seen: set[str] = set()
        self.replayed_summaries: set[str] = set()
        self.replayed_by: dict[str, str] = {}
        self.served_summaries: set[str] = set()

    def refresh(self, *, final=False) -> None:
        if not self.path.exists():
            return
        regular_file(self.path, self.path.parent)
        with self.path.open("rb") as handle:
            if handle.seek(0, os.SEEK_END) < self.offset:
                raise measure.MeasurementError("provider ledger was truncated")
            handle.seek(self.offset)
            while True:
                raw = handle.readline(MAX_EVENT_BYTES + 1)
                if len(raw) > MAX_EVENT_BYTES:
                    raise measure.MeasurementError("provider event exceeds bounded size")
                if raw and not raw.endswith(b"\n") and final:
                    raise measure.MeasurementError("incomplete final provider event")
                if not raw or not raw.endswith(b"\n"):
                    break
                event = json.loads(raw)
                self.consume(event)
                self.offset = handle.tell()

    def consume(self, event: dict) -> None:
        request_id = event.get("request_id")
        if event.get("event") == "error":
            raise measure.MeasurementError(f"provider rejected/failed request: {event}")
        if event.get("event") == "request":
            if not isinstance(request_id, str) or not re.fullmatch(r"\d{6}", request_id):
                raise measure.MeasurementError("invalid provider request ID")
            if request_id in self.requests or len(self.requests) >= self.maximum_requests:
                raise measure.MeasurementError("duplicate or over-limit provider request")
            if event.get("wire_model") != provider.MODEL:
                raise measure.MeasurementError("provider model identity changed")
            if event["kind"] == "user_turn":
                index = event["index"]
                if index in self.turns:
                    raise measure.MeasurementError("duplicate provider user-turn ID")
                self.turns[index] = request_id
                for reference in event["summary_references"]:
                    if reference not in self.served_summaries:
                        raise measure.MeasurementError(
                            "summary replay precedes its served response"
                        )
                    self.replayed_by.setdefault(reference, request_id)
                self.replayed_summaries.update(event["summary_references"])
            elif event["kind"] not in ("title", "compaction"):
                raise measure.MeasurementError("unknown auxiliary kind")
            self.requests[request_id] = event
        elif event.get("event") == "served":
            if request_id not in self.requests or request_id in self.served:
                raise measure.MeasurementError("orphan or duplicate provider completion")
            self.served.add(request_id)
            if self.requests[request_id]["kind"] == "compaction":
                self.served_summaries.add(self.requests[request_id]["summary_id"])
        else:
            raise measure.MeasurementError("unknown provider event")

    def completed(self, index: int, expected: bytes) -> dict | None:
        request_id = self.turns.get(index)
        if request_id not in self.served:
            return None
        event = self.requests[request_id]
        if event["response_bytes"] != len(expected) or event["response_sha256"] != provider.digest(
            expected
        ):
            raise measure.MeasurementError("provider semantic byte/hash mismatch")
        return event

    def summary(self) -> dict:
        kinds = Counter(event["kind"] for event in self.requests.values())
        compactions = {
            event["summary_id"]
            for key, event in self.requests.items()
            if event["kind"] == "compaction" and key in self.served
        }
        applied = self.summaries_seen & self.replayed_summaries
        return {
            "requests": dict(kinds),
            "served": dict(Counter(self.requests[key]["kind"] for key in self.served)),
            "unserved_requests": sorted(set(self.requests) - self.served),
            "compaction": {
                "invocations": kinds["compaction"],
                "served_summary_ids": sorted(compactions),
                "session_observed_summary_ids": sorted(self.summaries_seen),
                "replayed_in_main_request_ids": sorted(self.replayed_summaries),
                "replayed_by_main_request": dict(self.replayed_by),
                "application_evidence_ids": sorted(compactions & applied),
                "missing_session_summary_ids": sorted(compactions - self.summaries_seen),
                "missing_replay_summary_ids": sorted(compactions - self.replayed_summaries),
                "unconfirmed_summary_ids": sorted(compactions - applied),
                "gap": (
                    "served summaries need both persisted Session evidence and subsequent main replay"
                    if compactions - applied
                    else None
                    if compactions
                    else "no normal compaction observed"
                ),
                "meaning": "served AND exact Session summary AND subsequent main request replay; not internal counters",
            },
        }


@contextmanager
def read_session(database: Path, root: Path):
    regular_file(database, root)
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=0.1)
    try:
        until = time.monotonic() + 1
        connection.set_progress_handler(lambda: int(time.monotonic() >= until), 1000)
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        yield connection
    finally:
        connection.close()


def session_evidence(
    database: Path, root: Path, session_id: str, run_id: str, index: int, expected: str
) -> dict | None:
    """Observe one consistent read-only snapshot, with bounded rows and item size.

    Per-turn extracts preserve actual assistant/user items before later compaction
    removes them. They are observations, not reconstructed end-of-run transcripts.
    """
    if not database.exists():
        return None
    prompt = provider.user_prompt(run_id, index)
    marker = provider.final_marker(run_id, index)
    with read_session(database, root) as connection:
        count, size, maximum = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(CAST(message_data AS BLOB))), 0), "
            "COALESCE(MAX(LENGTH(CAST(message_data AS BLOB))), 0) "
            "FROM agent_messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if count > provider.MAX_TURNS * 2 + 32 or size > MAX_SESSION_BYTES:
            raise measure.MeasurementError("Session observation row/byte bound exceeded")
        if maximum > MAX_SESSION_ITEM_BYTES:
            raise measure.MeasurementError("Session item exceeds observation byte bound")
        matches: list[dict] = []
        prompts: list[dict] = []
        finals: Counter = Counter()
        summaries = set()
        compacted_items = []
        for row_id, data in connection.execute(
            "SELECT id, message_data FROM agent_messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ):
            item = json.loads(data)
            text = provider.content_text(item.get("content"))
            if item.get("role") == "assistant":
                for occurrence in provider.FINAL_PATTERN.finditer(text):
                    if occurrence[1] != run_id or not 1 <= int(occurrence[2]) <= index:
                        raise measure.MeasurementError("foreign/future final ID in Session")
                    finals[occurrence[0]] += 1
                if marker in text:
                    if text != expected:
                        raise measure.MeasurementError(
                            "assistant content differs from exact payload"
                        )
                    matches.append({"row_id": row_id, "item": item})
            if item.get("role") == "user" and text == prompt:
                prompts.append({"row_id": row_id, "item": item})
            if item.get("role") == "user" and text.startswith("[Conversation compacted]"):
                contexts = provider.summary_contexts({"input": [item]})
                if contexts:
                    summaries.update(contexts)
                    compacted_items.append({"row_id": row_id, "item": item})
        if any(value != 1 for value in finals.values()) or len(prompts) > 1:
            raise measure.MeasurementError("duplicate final or current prompt in Session snapshot")
        if not matches or not prompts:
            return None
        if len(matches) != 1 or prompts[0]["row_id"] >= matches[0]["row_id"]:
            raise measure.MeasurementError(
                "user/assistant Session pair is not ordered exactly once"
            )
        return {
            "session_id": session_id,
            "index": index,
            "user": prompts[0],
            "assistant": matches[0],
            "snapshot_items": count,
            "snapshot_json_bytes": size,
            "current_final_occurrences": finals[marker],
            "summary_ids": sorted(summaries),
            "compacted_items": compacted_items,
        }


def parse_ps(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 5 or not all(re.fullmatch(r"\d+", value) for value in fields[:4]):
            raise ValueError("ps did not return numeric PID/PPID/PGID/RSS/time")
        if not re.fullmatch(r"(?:\d+-)?\d+:\d{2}(?::\d{2})?(?:\.\d+)?", fields[4]):
            raise ValueError("invalid quantized CPU time")
        days, clock = fields[4].split("-") if "-" in fields[4] else ("0", fields[4])
        cpu = int(days) * 86400 + sum(
            float(part) * 60**position for position, part in enumerate(reversed(clock.split(":")))
        )
        rows.append(
            dict(
                zip(("pid", "ppid", "pgid", "rss_kib"), map(int, fields[:4])),
                cpu_s=cpu,
                cpu_time_literal=fields[4],
            )
        )
    return rows


def resource_snapshot(group: int, app_pid: int) -> dict:
    """Only numeric ps fields. Never collect process command names or arguments."""
    try:
        process = subprocess.run(
            ["/bin/ps", "-A", "-o", "pid=,ppid=,pgid=,rss=,time="],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=1,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        )
        if process.returncode:
            raise ValueError("numeric ps exited unsuccessfully")
        rows = parse_ps(process.stdout)
        owned = [row for row in rows if row["pgid"] == group]
        if not any(row["pid"] == app_pid for row in owned):
            raise ValueError("attested application PID is absent from its owned group")
        descendants = {group, app_pid}
        while True:
            added = {row["pid"] for row in rows if row["ppid"] in descendants} - descendants
            if not added:
                break
            descendants.update(added)
        tree = [row for row in rows if row["pid"] in descendants]
        escaped = [row for row in tree if row["pgid"] != group]
        return {
            "status": "observed",
            "owned_group": owned,
            "owned_group_rss_kib": sum(row["rss_kib"] for row in owned),
            "current_ppid_tree": tree,
            "outside_group_descendants": escaped,
            "tree_rss_kib": sum(row["rss_kib"] for row in tree),
            # macOS RSS omits compressed pages; J15's budget uses phys_footprint.
            "tree_footprint_kib": sum(memory_budget.footprint_kib(row["pid"]) or 0 for row in tree),
            "controller": next((row for row in rows if row["pid"] == os.getpid()), None),
        }
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return {"status": "unmeasured", "reason": str(error)}


class Resources:
    def __init__(self, path: Path, interval: float):
        self.path, self.interval = path, interval
        self.next_at = 0.0
        self.count, self.missing = 0, 0
        self.peak = None
        self.first = None
        self.last = deque(maxlen=12)
        self.escaped = False

    def sample(self, observer, *, force=False) -> None:
        now = time.monotonic()
        if not force and now < self.next_at:
            return
        self.next_at = now + self.interval
        record = resource_snapshot(observer.process.pid, observer.receipt["pid"])
        record["at_monotonic_s"] = now
        append_json(self.path, record)
        self.count += 1
        if record["status"] != "observed":
            self.missing += 1
            return
        compact = {
            "at_monotonic_s": now,
            "owned_group_rss_kib": record["owned_group_rss_kib"],
        }
        self.first = self.first or compact
        self.last.append(compact)
        self.peak = max(self.peak or 0, compact["owned_group_rss_kib"])
        if record["outside_group_descendants"]:
            self.escaped = True
            raise measure.MeasurementError("observed descendants outside owned group; retain HOME")

    def summary(self) -> dict:
        return {
            "samples": self.count,
            "unmeasured_samples": self.missing,
            "peak_owned_group_rss_kib": self.peak,
            "first": self.first,
            "last_window": list(self.last),
            "outside_group_observed": self.escaped,
            "scope": "owned app process group; current PPID tree reported separately",
            "limitations": (
                "RSS sums double-count shared pages; sampling misses exited/reparented descendants; "
                "quantized CPU counters are not a whole-lifetime tree counter; the J15 plateau budget "
                "is the separate memory_budget verdict over tree phys_footprint"
            ),
        }


def wait_for(observer, predicate, timeout: float, description: str, resources: Resources, deadline):
    def check():
        resources.sample(observer)
        return predicate()

    return observer.wait_for(check, deadline.remaining(timeout), description)


def probe_draft(observer, count: int, artifacts: Path, label: str) -> dict:
    observer.wait_for(
        lambda: observer.operational_ready() and observer.composer("", at_end=True),
        measure.STARTUP_SECONDS,
        "operational empty composer before draft probe",
    )
    samples, draft = [], ""
    for index in range(count):
        sample, draft = measure.observe_input(observer, index, draft, streaming=False)
        samples.append(sample)
    end_cursor = (observer.screen.cursor.x, observer.screen.cursor.y)
    # Every measure.input_marker ends in one printable ASCII character, so this
    # caret move is exactly one VT column, not a guessed CJK string offset.
    observer.write(b"\x1b[D")
    observer.wait_for(
        lambda: (
            observer.composer(draft, at_end=False)
            and (observer.screen.cursor.x, observer.screen.cursor.y)
            == (end_cursor[0] - 1, end_cursor[1])
        ),
        measure.INPUT_SECONDS,
        "full draft preserved with caret moved left",
    )
    moved_cursor = (observer.screen.cursor.x, observer.screen.cursor.y)
    observer.write(b"\x1b[C")
    observer.wait_for(
        lambda: observer.composer(draft, at_end=True),
        measure.INPUT_SECONDS,
        "full draft preserved with caret restored",
    )
    evidence = {
        "passed": True,
        "draft": draft,
        "utf8_bytes": len(draft.encode("utf-8")),
        "end_cursor": end_cursor,
        "left_cursor": moved_cursor,
        "screen": observer.screen.display,
        "samples": samples,
        "distribution": measure.distribution(samples),
        "performance_acceptance": False,
        "meaning": "exact full draft and VT caret, not pixels, physical paint or a real IME",
    }
    write_json(artifacts / f"{label}-draft.json", evidence)
    observer.write(b"\x01\x0b")  # One logical line: Home, kill to end; never submits the probe.
    observer.wait_for(
        lambda: observer.composer("", at_end=True),
        measure.INPUT_SECONDS,
        "owned probe draft cleared without submission",
    )
    return {key: value for key, value in evidence.items() if key not in ("screen", "samples")}


def export_evidence(root: Path, artifacts: Path) -> dict:
    """Export known synthetic evidence after process stop, before temp removal."""
    exported = {}
    paths = []
    for subtree in ("provider", "home/.koder"):
        directory = root / subtree
        if not directory.exists():
            continue
        if directory.is_symlink():
            raise measure.MeasurementError("refuse symlinked synthetic export directory")
        for location, dirs, files in os.walk(directory, followlinks=False):
            if any((Path(location) / name).is_symlink() for name in dirs):
                raise measure.MeasurementError("refuse symlinked synthetic export subtree")
            paths.extend(Path(location) / name for name in files)
    paths.extend(
        path for path in (root / "fixture.stderr", root / "fixture.ready") if path.exists()
    )
    total = 0
    for source in sorted(paths):
        regular_file(source, root)
        size = source.stat().st_size
        total += size
        if total > provider.MAX_EVIDENCE_BYTES + MAX_SESSION_BYTES:
            raise measure.MeasurementError("synthetic export byte bound exceeded; retain HOME")
        relative = source.relative_to(root)
        target = artifacts / "export" / relative
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        digest = hashlib.sha256()
        with source.open("rb") as reader, target.open("xb") as writer:
            os.fchmod(writer.fileno(), 0o600)
            for block in iter(lambda: reader.read(65536), b""):
                digest.update(block)
                writer.write(block)
        exported[str(relative)] = {"bytes": size, "sha256": digest.hexdigest()}
    write_json(artifacts / "export.json", exported)
    return {"files": len(exported), "bytes": total, "manifest": "export.json"}


def cleanup(children, fds, root, artifacts, *, retain=False) -> dict:
    with deferred_cancellation(raise_after=False):
        return _cleanup(children, fds, root, artifacts, retain=retain)


def _cleanup(children, fds, root, artifacts, *, retain=False) -> dict:
    errors, stopped = [], []
    for child in reversed(children):
        try:
            measure.stop_owned(child)
            stopped.append({"pid": child.pid, "returncode": child.returncode, "group_gone": True})
        except BaseException as error:
            errors.append(f"{type(error).__name__}: {error}")
    exported = None
    # Never copy a live writer's SQLite/WAL or declare a partial copy complete.
    if not errors:
        try:
            exported = export_evidence(root, artifacts)
        except BaseException as error:
            errors.append(f"export: {type(error).__name__}: {error}")
    if errors or retain:
        for fd in fds:
            try:
                os.close(fd)
            except OSError as error:
                errors.append(f"fd: {error}")
        return {
            "status": "retained",
            "workspace": str(root),
            "processes": stopped,
            "export": exported,
            "errors": errors,
        }
    try:
        measure.release_owned([], fds, root)  # Shared cleanup owns final fd closure and removal.
    except BaseException as error:
        errors.append(f"{type(error).__name__}: {error}")
    return {
        "status": "failed" if errors else "removed",
        "workspace": str(root),
        "processes": stopped,
        "export": exported,
        "errors": errors,
    }


def verify_provider_export(options: SoakOptions, artifacts: Path, result: dict) -> None:
    """Reconcile the stopped provider, including late auxiliary calls and raw files."""
    directory = artifacts / "export/provider"
    ledger = ProviderLedger(directory / "events.jsonl", options.turns * 4 + 16)
    ledger.refresh(final=True)
    expected_summaries = {}
    replay_contexts = {}
    request_files = {path.name for path in directory.glob("*.request.json")}
    response_files = {path.name for path in directory.glob("*.response.txt")}
    if request_files != {f"{key}.request.json" for key in ledger.requests} or response_files != {
        f"{key}.response.txt" for key in ledger.requests
    }:
        raise measure.MeasurementError("orphan/missing provider payload files after stop")
    for key, event in ledger.requests.items():
        for suffix, prefix, cap in (
            ("request.json", "request", provider.MAX_REQUEST_BYTES),
            ("response.txt", "response", provider.MAX_OUTPUT_BYTES + 4096),
        ):
            path = directory / f"{key}.{suffix}"
            regular_file(path, directory)
            if path.stat().st_size > cap:
                raise measure.MeasurementError("exported provider payload exceeds bound")
            data = path.read_bytes()
            if (
                len(data) != event[f"{prefix}_bytes"]
                or provider.digest(data) != event[f"{prefix}_sha256"]
            ):
                raise measure.MeasurementError("exported provider bytes/hash differ from ledger")
            if prefix == "request":
                body = json.loads(data)
                kind, index = provider.classify(body, result["run_id"], options.turns)
                if (kind, index) != (event["kind"], event["index"]):
                    raise measure.MeasurementError(
                        "exported request kind/index differs from ledger"
                    )
                actual_references = provider.summary_references(body)
                if actual_references != event["summary_references"]:
                    raise measure.MeasurementError("summary replay ledger differs from raw request")
                if event["kind"] == "user_turn":
                    for identity, text in provider.summary_contexts(body).items():
                        replay_contexts.setdefault(identity, set()).add(
                            provider.digest(text.encode("utf-8"))
                        )
            elif event["kind"] == "user_turn":
                expected = provider.output_text(
                    result["run_id"], event["index"], options.bytes_per_turn
                ).encode("utf-8")
                if data != expected:
                    raise measure.MeasurementError(
                        "exported main payload is not the exact workload"
                    )
            elif event["kind"] == "compaction":
                context = provider.stored_summary(data.decode("utf-8"))
                expected_summaries[event["summary_id"]] = provider.digest(context.encode("utf-8"))
    for identity, hashes in replay_contexts.items():
        if hashes != {expected_summaries.get(identity)}:
            raise measure.MeasurementError("replayed summary body differs from served summary")
    for name in ("session-turns.jsonl", "session-final-observation.json"):
        path = artifacts / name
        if not path.exists():
            continue
        regular_file(path, artifacts)
        with path.open("rb") as handle:
            if name.endswith(".jsonl"):

                def observations():
                    while raw := handle.readline(MAX_SESSION_ITEM_BYTES * 4 + 1):
                        if len(raw) > MAX_SESSION_ITEM_BYTES * 4 or not raw.endswith(b"\n"):
                            raise measure.MeasurementError("unbounded/partial Session observation")
                        yield json.loads(raw)

                entries = observations()
            else:
                raw = handle.read(MAX_SESSION_ITEM_BYTES * 4 + 1)
                if len(raw) > MAX_SESSION_ITEM_BYTES * 4:
                    raise measure.MeasurementError("final Session observation exceeds bound")
                entries = iter([json.loads(raw)])
            for entry in entries:
                observed_ids = set()
                for item in entry.get("compacted_items", []):
                    for identity, text in provider.summary_contexts(
                        {"input": [item["item"]]}
                    ).items():
                        if provider.digest(text.encode("utf-8")) != expected_summaries.get(
                            identity
                        ):
                            raise measure.MeasurementError(
                                "persisted Session summary differs from served summary"
                            )
                        observed_ids.add(identity)
                if observed_ids != set(entry.get("summary_ids", [])):
                    raise measure.MeasurementError(
                        "Session summary IDs lack exact persisted item evidence"
                    )
                ledger.summaries_seen.update(observed_ids)
    result["provider"] = {
        **ledger.summary(),
        "export_verified": True,
        "persistence_export_verified": True,
        "replay_export_verified": True,
    }


@contextmanager
def soak_session(options: SoakOptions, uv, metadata, pyte_module, artifacts, result):
    with cancellation_scope() as cancellation:
        with _owned_soak_session(options, uv, metadata, pyte_module, artifacts, result) as session:
            yield session
        cancellation.check()


@contextmanager
def _owned_soak_session(options: SoakOptions, uv, metadata, pyte_module, artifacts, result):
    """Small workload-specific launch using the existing measurement primitives."""
    base = options.measurement
    root = None
    children, fds = [], []
    raw = stderr = observer = None
    resources = Resources(artifacts / "resources.jsonl", options.sample_interval)
    result["session_id"] = f"soak-{result['run_id']}"
    try:
        with deferred_cancellation():
            root = measure.fresh_workspace()
            result["owned_workspace"] = str(root)
        environment = measure.child_environment(base, root, metadata["prefix"], uv)
        # Unknown synthetic models fail closed without their own declared window.
        # The auxiliary model uses the SAME window, not a lowered compaction gate.
        environment["KODER_SMALL_MODEL_CONTEXT_WINDOW"] = environment["KODER_CONTEXT_WINDOW"]
        # Disable only the documented optional version check, not compaction.
        environment["KODER_NO_UPDATE_CHECK"] = "1"
        result["environment"] = environment  # Allowlist contains only synthetic credentials.
        ready = root / "fixture.ready"
        with deferred_cancellation():
            stderr = (root / "fixture.stderr").open("xb", buffering=0)
            fixture = subprocess.Popen(
                measure.python_command(
                    base,
                    uv,
                    str(base.source_root / PROVIDER_PATH),
                    "--directory",
                    str(root / "provider"),
                    "--ready-file",
                    str(ready),
                    "--run-id",
                    result["run_id"],
                    "--turns",
                    str(options.turns),
                    "--output-bytes",
                    str(options.bytes_per_turn),
                ),
                cwd=root / "repo",
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                start_new_session=True,
            )
            children.append(fixture)
        until = time.monotonic() + 5
        url = None
        while time.monotonic() < until:
            if fixture.poll() is not None:
                raise measure.MeasurementError("soak fixture exited during startup")
            url = measure.loopback_ready(ready)
            if url:
                break
            time.sleep(measure.POLL_SECONDS)
        if not url:
            raise measure.MeasurementError("soak fixture startup deadline expired")
        receipt_path = root / "home" / f"first-frame-{result['run_id']}.json"
        probe = measure.RendererProbe(
            root / "home",
            receipt_path,
            result["run_id"],
            measure.RENDERER,
            str(base.runtime_python),
        )
        environment.update(
            KODER_BASE_URL=url,
            KODER_TUI_PROBE_PATH=str(receipt_path),
            KODER_TUI_RUN_ID=result["run_id"],
        )
        with deferred_cancellation():
            master, slave = measure.pty.openpty()
            fds.extend((master, slave))
        measure.fcntl.ioctl(
            slave,
            measure.termios.TIOCSWINSZ,
            struct.pack("HHHH", measure.ROWS, measure.COLUMNS, 0, 0),
        )
        os.set_blocking(master, False)
        with deferred_cancellation():
            raw = (artifacts / "terminal.vt").open("xb", buffering=0)
        os.fchmod(raw.fileno(), 0o600)
        capture = CappedVT(raw)
        launcher = (
            "import pathlib,sys,koder_agent.cli as c;"
            "root=pathlib.Path(sys.argv.pop(1)).resolve();"
            "assert pathlib.Path(c.__file__).resolve()==root/'koder_agent'/'cli.py',"
            "'source routing mismatch';c.run()"
        )
        command = measure.python_command(
            base,
            uv,
            "-c",
            launcher,
            str(base.source_root),
            "--teammate-mode",
            "in-process",
            "--session",
            result["session_id"],
        )
        result["application_command"] = command
        with deferred_cancellation():
            process = subprocess.Popen(
                command,
                cwd=root / "repo",
                env=environment,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                start_new_session=True,
            )
            children.append(process)
            os.close(slave)
            fds.remove(slave)
        observer = measure.TerminalObserver(
            master, process, fixture, capture, history_observer(pyte_module)
        )

        def attested():
            receipt = measure.checked_receipt(probe, process)
            if receipt:
                observer.receipt = receipt
            return receipt is not None

        observer.wait_for(attested, measure.STARTUP_SECONDS, "owned actual-renderer first frame")
        measure.retain_receipt(probe, observer.receipt, artifacts / "first-frame.json")
        result["first_frame"] = observer.receipt
        observer.wait_for(
            lambda: observer.operational_ready() and observer.composer("", at_end=True),
            measure.STARTUP_SECONDS,
            "operational empty editor after initialization",
        )
        yield observer, root, resources
        observer.alive()
    finally:
        with deferred_cancellation(raise_after=False):
            if observer is not None:
                result["observer"] = observer.overhead
                result["raw_vt_bytes"] = observer.raw.bytes
                history = getattr(getattr(observer, "screen", None), "soak_history", None)
                if history is not None:
                    result["last_vt_body_check"] = history.last_check
            result["resources"] = resources.summary()
            try:
                if root is not None:
                    result["cleanup"] = cleanup(
                        children, fds, root, artifacts, retain=resources.escaped
                    )
            finally:
                if raw is not None:
                    raw.close()
                if stderr is not None:
                    stderr.close()
            if root is not None and result["cleanup"]["status"] != "removed":
                result["failures"].append(
                    {"phase": "cleanup", "reason": "owned workspace retained or cleanup failed"}
                )


def run_workload(observer, root, resources, options, artifacts, result):
    run_id = result["run_id"]
    database = root / "home/.koder/koder.db"
    ledger = ProviderLedger(root / "provider/events.jsonl", options.turns * 4 + 16)
    history = getattr(getattr(observer, "screen", None), "soak_history", None)
    if not isinstance(history, RenderedHistory):
        raise measure.MeasurementError(
            "real VT history observer is required; marker-only evidence rejected"
        )
    result["phase"] = "before_probe"
    result["before_probe"] = probe_draft(observer, options.measurement.samples, artifacts, "before")
    resources.sample(observer, force=True)
    started = time.monotonic()
    deadline = Deadline(started + options.duration_seconds + options.completion_grace)
    result["workload_started_monotonic_s"] = started
    semantic_digest = hashlib.sha256()
    try:
        for index in range(1, options.turns + 1):
            result["phase"] = f"user-turn-{index:06d}"
            scheduled = started + (index - 1) * options.duration_seconds / options.turns
            wait_for(
                observer,
                lambda: time.monotonic() >= scheduled,
                deadline.remaining(options.duration_seconds + options.completion_grace),
                "next paced turn",
                resources,
                deadline,
            )
            expected = provider.output_text(run_id, index, options.bytes_per_turn)
            encoded = expected.encode("utf-8")
            prompt = provider.user_prompt(run_id, index)
            marker = provider.final_marker(run_id, index)
            if not observer.operational_ready() or not observer.composer("", at_end=True):
                raise measure.MeasurementError("previous turn did not leave a ready empty editor")
            # Check exact injected input before Enter; echo/history cannot donate a turn ID.
            observer.write(prompt.encode("utf-8"))
            wait_for(
                observer,
                lambda: observer.composer(prompt, at_end=True),
                measure.INPUT_SECONDS,
                "complete user-turn draft and caret",
                resources,
                deadline,
            )
            submitted = time.monotonic()
            history.begin(run_id, index, expected, observer.screen.columns)
            observer.write(b"\r")
            last_check = 0.0
            current = None
            served = None

            def acknowledged():
                nonlocal last_check, current, served
                now = time.monotonic()
                if now - last_check < 0.1:
                    return False
                last_check = now
                ledger.refresh()
                served = ledger.completed(index, encoded)
                if served is None:
                    return False
                current = session_evidence(
                    database, root, result["session_id"], run_id, index, expected
                )
                if current is None:
                    return False
                ledger.summaries_seen.update(current["summary_ids"])
                return (
                    observer.operational_ready()
                    and observer.composer("", at_end=True)
                    and observer.text().count(marker) == 1
                    and now - observer.last_output >= measure.QUIET_SECONDS
                    and history.inspect(observer.screen) is not None
                )

            observed = wait_for(
                observer,
                acknowledged,
                options.turn_timeout,
                "provider/Session/VT final",
                resources,
                deadline,
            )
            vt_evidence = history.seal(
                observer.screen, artifacts / f"turn-{index:06d}.vt-history.json"
            )
            body = provider.visible_body(expected).encode("utf-8")
            if vt_evidence["body_sha256"] != provider.digest(body):
                raise measure.MeasurementError("observed VT body hash differs from semantic body")
            append_json(artifacts / "session-turns.jsonl", current)
            append_json(
                artifacts / "turns.jsonl",
                {
                    "index": index,
                    "turn_id": provider.turn_id(run_id, index),
                    "final_marker": marker,
                    "request_id": served["request_id"],
                    "provider_payload_bytes": len(encoded),
                    "provider_payload_sha256": provider.digest(encoded),
                    "semantic_bytes": vt_evidence["body_utf8_bytes"],
                    "semantic_sha256": vt_evidence["body_sha256"],
                    "vt_body": vt_evidence,
                    "scheduled_monotonic_s": scheduled,
                    "submitted_monotonic_s": submitted,
                    "observed_monotonic_s": observed,
                    "elapsed_s": observed - submitted,
                    "session_user_row": current["user"]["row_id"],
                    "session_assistant_row": current["assistant"]["row_id"],
                    "session_final_occurrences": current["current_final_occurrences"],
                    "stable_viewport_final_occurrences": 1,
                    "session_snapshot_items": current["snapshot_items"],
                    "session_snapshot_json_bytes": current["snapshot_json_bytes"],
                },
            )
            semantic_digest.update(body)
            result["completed_turns"] += 1
            result["semantic_bytes"] += vt_evidence["body_utf8_bytes"]
            result["vt_verified_turns"] = result.get("vt_verified_turns", 0) + 1
            result["semantic_sha256"] = semantic_digest.hexdigest()
        result["phase"] = "duration_floor"
        wait_for(
            observer,
            lambda: time.monotonic() - started >= options.duration_seconds,
            deadline.remaining(options.duration_seconds + options.completion_grace),
            "minimum paced workload duration",
            resources,
            deadline,
        )
        result["phase"] = "after_probe"
        result["after_probe"] = probe_draft(
            observer, options.measurement.samples, artifacts, "after"
        )
        resources.sample(observer, force=True)
        if history.inspect(observer.screen) is None:
            raise measure.MeasurementError("final VT body history changed after composer probes")
        # Re-scan after the probes; never rely solely on earlier successful observations.
        final = session_evidence(
            database,
            root,
            result["session_id"],
            run_id,
            options.turns,
            provider.output_text(run_id, options.turns, options.bytes_per_turn),
        )
        if final is None:
            raise measure.MeasurementError("last acknowledged Session pair disappeared")
        write_json(artifacts / "session-final-observation.json", final)
        ledger.summaries_seen.update(final["summary_ids"])
    finally:
        result["workload_elapsed_seconds"] = time.monotonic() - started
        try:
            ledger.refresh()
        except (Exception, KeyboardInterrupt) as error:
            result["failures"].append(
                {"phase": "provider_ledger", "type": type(error).__name__, "reason": str(error)}
            )
        result["provider"] = ledger.summary()


def assess(options: SoakOptions, result: dict) -> dict:
    provider_result = result.get("provider", {})
    compaction = provider_result.get("compaction", {})
    served = provider_result.get("served", {})
    served_summaries = set(compaction.get("served_summary_ids", []))
    persisted = set(compaction.get("session_observed_summary_ids", []))
    replayed = set(compaction.get("replayed_in_main_request_ids", []))
    checks = {
        "configured_duration_met": result.get("workload_elapsed_seconds", 0)
        >= options.duration_seconds,
        "exact_turns": result.get("completed_turns") == options.turns
        and served.get("user_turn", 0) == options.turns
        and provider_result.get("requests", {}).get("user_turn", 0) == options.turns,
        "semantic_workload": result.get("semantic_bytes", 0)
        >= options.turns * options.bytes_per_turn,
        "actual_vt_body_once": result.get("vt_verified_turns", 0) == options.turns,
        "before_draft_cjk_caret": result.get("before_probe", {}).get("passed") is True,
        "after_draft_cjk_caret": result.get("after_probe", {}).get("passed") is True,
        "all_requests_finished": provider_result.get("unserved_requests") == [],
        "provider_export_verified": provider_result.get("export_verified") is True,
        "compaction_persisted": provider_result.get("persistence_export_verified") is True
        and compaction.get("missing_session_summary_ids") == []
        and served_summaries <= persisted,
        "compaction_replayed_subsequently": provider_result.get("replay_export_verified") is True
        and compaction.get("missing_replay_summary_ids") == []
        and served_summaries <= replayed,
        "resources_observed": result.get("resources", {}).get("samples", 0) >= 2
        and result.get("resources", {}).get("unmeasured_samples") == 0,
        "owned_cleanup": result.get("cleanup", {}).get("status") == "removed",
        "unchanged_source": bool(result.get("source_fingerprint"))
        and result.get("source_fingerprint") == result.get("source_fingerprint_after"),
        "unchanged_runtime": bool(result.get("runtime"))
        and result.get("runtime") == result.get("runtime_after"),
        "no_failures": not result.get("failures"),
    }
    complete = all(checks.values())
    floor = (
        result.get("workload_elapsed_seconds", 0) >= ACCEPTANCE_SECONDS
        and result.get("completed_turns", 0) >= ACCEPTANCE_TURNS
        and result.get("semantic_bytes", 0) >= ACCEPTANCE_BYTES
    )
    compacted = bool(served_summaries) and served_summaries <= (persisted & replayed)
    acceptance = complete and floor and compacted and not options.smoke
    return {
        "checks": checks,
        "status": (
            "failed"
            if result.get("failures")
            else (
                "smoke_complete"
                if options.smoke and complete
                else "workload_pass"
                if acceptance
                else "incomplete"
            )
        ),
        "workload_complete": complete,
        "workload_acceptance": acceptance,
        "acceptance": False,
        "p4_acceptance": False,
        "performance_acceptance": False,
        "acceptance_floor_met": floor,
        "normal_compaction_observed": compacted,
        "mode": "smoke_non_acceptance" if options.smoke else "long_session_workload",
        "separate_gate_required": "main must run the separate latency/RSS budget acceptance; this is not whole P4",
    }


def memory_verdict(artifacts: Path) -> dict:
    """J15 plateau budget over phys_footprint; reported, never workload acceptance."""
    try:
        return memory_budget.evaluate(memory_budget.soak_samples(artifacts))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"passed": False, "status": "unmeasured", "failures": [str(error)]}


def run_soak(options: SoakOptions) -> tuple[int, Path]:
    with cancellation_scope() as cancellation:
        return _run_soak(options, cancellation)


def _run_soak(options: SoakOptions, cancellation: Cancellation) -> tuple[int, Path]:
    validate_options(options)
    base = options.measurement
    base.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    artifacts = base.output_dir / f"tui-soak-{run_id}"
    artifacts.mkdir(mode=0o700)
    result: dict[str, Any] = {
        "run_id": run_id,
        "phase": "preflight",
        "source_root": str(base.source_root),
        "runtime_python": str(base.runtime_python),
        "platform": sys.platform,
        "viewport": {"columns": measure.COLUMNS, "rows": measure.ROWS},
        "requested": {
            "duration_seconds": options.duration_seconds,
            "turns": options.turns,
            "bytes_per_turn_minimum": options.bytes_per_turn,
            "turn_timeout_seconds": options.turn_timeout,
            "completion_grace_seconds": options.completion_grace,
            "sample_interval_seconds": options.sample_interval,
            "draft_samples_per_probe": base.samples,
            "smoke": options.smoke,
        },
        "completed_turns": 0,
        "vt_verified_turns": 0,
        "semantic_bytes": 0,
        "failures": [],
        "definitions": {
            "semantic_bytes": "exact UTF-8 literal body decoded from actual VT history/viewport and matched to Session/provider; excludes Markdown fence delimiters, prompts, auxiliary responses, protocol copies, terminal padding and redraws",
            "once_only": "one complete ordered body between unique BEGIN/FINAL rows in bounded real VT scrollback/viewport; cursor-addressed redraw is not append; sealed markers cannot recur at new row positions; no product commit events fabricated",
            "duration": "monotonic paced workload including turn waits, not startup; all configured turns required; duration plus completion grace bounds the turn loop",
            "compaction": "normal product reserve/keep-recent rules; both unknown synthetic models explicitly declare the same 128k context window; explicit auxiliary summaries, invocation versus Session/replay application evidence separated",
            "memory": "fixed screen, 4096-row hard per-turn VT history cap without silent eviction, bounded metadata and 12-sample RSS tail; observations, not a leak-free or memory-budget claim",
            "isolation": "fresh HOME/cwd/cache/tmp; env allowlist, synthetic loopback models, tracing and optional update check off; not an OS/network sandbox; tokenizer data may be fetched by normal dependencies",
            "cleanup": "only newly owned process groups are signalled; export after stop before temp removal; retain workspace on stop/export failure or observed escaped descendants",
            "not_measured": [
                "real model correctness",
                "real IME",
                "pixels/paint",
                "native copy",
                "resize/cancel matrix",
                "reference-app parity",
                "complete lifetime process tree",
                "concurrency-free performance acceptance",
            ],
        },
    }
    interrupted = False
    try:
        if sys.platform != "darwin" or os.name != "posix":
            raise measure.MeasurementError("only the existing macOS POSIX observer is supported")
        uv = shutil.which("uv")
        if not uv:
            raise measure.MeasurementError("uv is required; nothing was installed")
        pyte_module = measure.load_pyte()
        result["controller"] = {
            "python": sys.executable,
            "pyte": importlib.metadata.version("pyte"),
        }
        result["phase"] = "runtime_metadata"
        with deferred_cancellation():
            result["runtime"] = measure.runtime_metadata(base, uv)
        result["source_fingerprint"] = fingerprint(base.source_root)
        result["phase"] = "session_startup"
        with soak_session(options, uv, result["runtime"], pyte_module, artifacts, result) as (
            observer,
            root,
            resources,
        ):
            run_workload(observer, root, resources, options, artifacts, result)
        result["phase"] = "verify_provider_export"
        verify_provider_export(options, artifacts, result)
        result["phase"] = "verify_source_and_runtime"
        result["source_fingerprint_after"] = fingerprint(base.source_root)
        with deferred_cancellation():
            result["runtime_after"] = measure.runtime_metadata(base, uv)
    except (Exception, KeyboardInterrupt) as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        result["failures"].append(
            {"phase": result["phase"], "type": type(error).__name__, "reason": str(error)}
        )
        print(f"{result['phase']}: {error}", file=sys.stderr)
    with deferred_cancellation(raise_after=False):
        if cancellation.first is not None and not interrupted:
            result["failures"].append(
                {
                    "phase": result["phase"],
                    "type": "SoakInterrupted",
                    "reason": f"controller received {signal.Signals(cancellation.first).name}",
                }
            )
        result["cancellation"] = {
            "first_signal": signal.Signals(cancellation.first).name if cancellation.first else None,
            "received": dict(cancellation.counts),
            "policy": "unwind once; defer signals during acquisition, cleanup and report retention",
        }
        result["memory_budget"] = memory_verdict(artifacts)
        result.update(assess(options, result))
        write_json(artifacts / "report.json", result)
    successful = result["workload_acceptance"] or (options.smoke and result["workload_complete"])
    return (
        128 + cancellation.first
        if cancellation.first
        else 130
        if interrupted
        else 0
        if successful
        else 1
    ), artifacts


def main(argv=None) -> int:
    code, artifacts = run_soak(parse_args(argv))
    print(f"PTY soak report (smoke is never acceptance): {artifacts / 'report.json'}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
