"""Five recoverable-terminal cases and one hangup observation, not genuine stdin EOF.

Run only after the owner's heavy-run hold is released, using an already provisioned
observer with pyte. --runtime-python is the installed application interpreter.
No native pixels, fatal-recovery proof, installs, scenario-manifest changes,
product instrumentation or profile reuse.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import importlib.metadata
import json
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import fake_openai_chat_server as fixture  # noqa: E402
from scripts import tmux_feature_scenarios as scenarios  # noqa: E402
from scripts.tui_acceptance import measure

CASES = {
    f"next-{journey}": journey
    for journey in (
        "idle-exit",
        "idle-ctrl-c",
        "stream-ctrl-c-exit",
        "approval-cancel-exit",
        "raw-ctrl-d-exit",
        "stream-hangup",
    )
}
REQUIRED_CASES = tuple(name for name in CASES if name != "next-stream-hangup")
HELPERS = (
    "scripts/tui_acceptance/terminal_exit.py",
    "scripts/tui_acceptance/measure.py",
    "scripts/tmux_feature_scenarios.py",
    "scripts/fake_openai_chat_server.py",
    "tests/scripts/test_tui_terminal_exit.py",
)
MAX_VT = 4 * 1024 * 1024
MAX_FILE = 512 * 1024
MAX_JSON = 2 * 1024 * 1024
EXIT_SECONDS = 10.0
RECOVERY = "terminal-exit-recovery-中文\n".encode("utf-8")
STREAM_PROMPT = "Stream the controlled exit fixture. KODER_TERMINAL_EXIT_MAIN"
APPROVAL_FINAL = "TERMINAL_EXIT_APPROVAL_DENIED_FINAL"
APPROVAL_MODE = "approval_cancel"
# koder_agent/ui/copy.py PRESS_CTRL_C_AGAIN; the helper never imports product code.
CTRL_C_AGAIN_HINT = "Press Ctrl+C again to exit"
# Stream cancellation notice: ui/copy.py INTERRUPTED.
CANCEL_NOTICE = "Interrupted · tell Koder what to do differently"
CTRL_C_HINT_SECONDS = 1.5  # Inside next's 2 s exit window (plan §11.4).
ACTION_BYTES = {
    "slash-exit": b"/exit\r",
    "ctrl-c": b"\x03",
    "master-close": None,
}


class ExitAcceptanceError(RuntimeError):
    """Required exit evidence is missing or contradictory."""


_controller_cancellation = ContextVar("terminal_exit_controller_cancellation", default=None)


def check_controller_cancellation():
    state = _controller_cancellation.get()
    if state is not None and state.error is not None:
        raise state.error


class CleanupCancellation:
    """Defer controller cancellation until owned stop/join and handle closure finish."""

    def __init__(self):
        self.error = None

    def remember(self, error):
        controller = _controller_cancellation.get()
        if controller is not None and controller is not self and controller.error is not None:
            error = controller.error
        if self.error is None:
            self.error = error

    @property
    def interrupted(self):
        controller = _controller_cancellation.get()
        return self.error is not None or (controller is not None and controller.error is not None)

    def finish(self, operation, *args):
        # Only cancellation is retried, and only for idempotent retirement/read
        # operations. Permission errors retain their original failure semantics.
        while True:
            try:
                return operation(*args)
            except KeyboardInterrupt as error:
                self.remember(error)

    @contextmanager
    def deferred(self):
        # The lifetime owner installs record-only handlers before acquiring
        # resources. Cleanup entry must not replace handlers or raise merely
        # because a signal arrived between two Python instructions.
        controller = _controller_cancellation.get()
        try:
            yield
        except KeyboardInterrupt as error:
            self.remember(error)
        finally:
            if controller is not None and controller.error is not None:
                self.remember(controller.error)
            if self.error is not None:
                raise self.error


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def write_new(path, data, limit=MAX_FILE):
    if len(data) > limit:
        raise ExitAcceptanceError(f"evidence exceeds byte limit: {path.name}")
    with path.open("xb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(data)


def snapshot_sources(source, target):
    """Keep exact captured bytes outside Python formatter discovery."""
    manifest = {}
    for relative in HELPERS:
        data = fixture._approval_read(source / relative, MAX_FILE)
        name = relative.replace("/", "-") + ".txt"
        write_new(target / name, data)
        manifest[relative] = {"file": name, "sha256": hashlib.sha256(data).hexdigest()}
    write_new(target / "manifest.json", encoded(manifest), MAX_JSON)
    return manifest


def attributes(value):
    """Preserve the exact termios values, including bytes versus integer cc entries."""
    if value is None:
        return None
    if len(value) != 7 or len(value[6]) == 0:
        raise ExitAcceptanceError("invalid termios observation")
    return [*value[:6], [item if type(item) is int else {"hex": item.hex()} for item in value[6]]]


def restoration_evidence(before, after, after_read, received, *, platform, pendin):
    changes = [index for index in range(7) if before[index] != after[index]]
    # The independently reproduced macOS exception is an ADDED PENDIN bit
    # before reading. Never mask both sides, other bits, or another platform.
    transient = (
        platform == "darwin"
        and bool(pendin)
        and changes == [3]
        and not before[3] & pendin
        and after[3] == before[3] | pendin
    )
    exact_after_read = after_read is not None and before == after_read
    canonical = received == RECOVERY
    return {
        "before": attributes(before),
        "after_exit": attributes(after),
        "after_read": attributes(after_read),
        "changes_before_read": changes,
        "darwin_pendin_transient": transient,
        "exact_after_read": exact_after_read,
        "canonical_cjk_newline": canonical,
        "expected_hex": RECOVERY.hex(),
        "received_hex": received.hex() if received is not None else None,
        "passed": (not changes or transient) and exact_after_read and canonical,
    }


def check_retirement(action, observation):
    kind = action.get("kind")
    expected = ACTION_BYTES.get(kind)
    allowed_codes = {
        "slash-exit": (0,),
        "ctrl-c": (0, 130),
    }
    times = [action.get("observed_ns"), action.get("submitted_ns"), observation.get("observed_ns")]
    if (
        kind not in allowed_codes
        or any(
            action.get(key) is not True
            for key in ("app_alive", "fixture_alive", "group_alive", "receipt_checked", "submitted")
        )
        or action.get("input_hex") != (expected.hex() if expected is not None else None)
        or any(type(value) is not int or value <= 0 for value in times)
        or not times[0] <= times[1] <= times[2]
        or type(observation.get("returncode")) is not int
        or observation["returncode"] not in allowed_codes[kind]
        or observation.get("group_alive") is not False
        or observation.get("before_cleanup") is not True
    ):
        raise ExitAcceptanceError("missing live action/cooperative exit/group-retirement evidence")


def stream_progress(first, second):
    positions = []
    for text in (first, second):
        numbers = re.findall(r"streaming fixture long line (\d+)", text)
        if not numbers or measure.STREAM_FINAL in text:
            raise ExitAcceptanceError("no incomplete synthetic stream on the rendered screen")
        positions.append(max(map(int, numbers)))
    if not 0 < positions[0] < positions[1] < measure.STREAM_LINES:
        raise ExitAcceptanceError("synthetic stream did not advance before the action")
    return positions


def input_boundary(kind):
    reasons = {
        "raw-ctrl-d": "Raw 04 is an application key binding, not an OS zero-byte stdin read.",
        "master-close": (
            "Closing the bidirectional PTY master hangs up that terminal. Exit/group evidence "
            "does not prove reusable terminal settings, canonical input, or genuine stdin EOF."
        ),
        "actual-eof": (
            "Unavailable with this openpty interface while preserving the same reusable TTY: "
            "there is no input-only half-close. Raw 04 is not EOF; master closure destroys the "
            "terminal. No pipe/noninteractive substitute or injected EOFError is used."
        ),
    }
    return {
        "kind": kind,
        "status": "unavailable" if kind == "actual-eof" else "observation-only",
        "genuine_input_eof": False,
        "reusable_tty_proven": False,
        "recovery_eligible": kind == "raw-ctrl-d",
        "reason": reasons[kind],
    }


def approval_block_matches(screen, selected="1"):
    """The sole bottom option block names exactly this fixture's command.

    The block is a focused option list (§11.3) with no text caret; the
    selected row, not a typed answer, is the pending state.
    """
    text = "\n".join(screen.display)
    if not scenarios._approval_fields_match(
        text, {"selected": selected, "target": "approval-interrupt.txt"}
    ):
        return False
    block = scenarios._approval_block(text)
    command = json.loads(fixture._approval_calls(APPROVAL_MODE)[0]["function"]["arguments"])[
        "command"
    ]
    return block is not None and block["command"] == command


def provider_events(root):
    path = root / "fixture.log"
    if not path.exists():
        return []
    data = fixture._approval_read(path, MAX_FILE)
    if data and not data.endswith(b"\n"):
        return []  # A partial last write is not a checkpoint.
    events = [json.loads(line) for line in data.splitlines()]
    if len(events) > 64 or any(not isinstance(event, dict) for event in events):
        raise ExitAcceptanceError("invalid or excessive provider ledger")
    return events


def approval_evidence(root, *, settled):
    events = provider_events(root)
    issued = [event for event in events if event.get("marker") == "approval-tool-issued"]
    if len(issued) != 1 or issued[0].get("calls") != fixture._approval_calls(APPROVAL_MODE):
        raise ExitAcceptanceError("missing exact approval issuance")
    if any(event.get("marker") == "approval-journey-error" for event in events):
        raise ExitAcceptanceError("provider rejected the approval journey")
    if fixture._APPROVAL_DRAFT in json.dumps(events, ensure_ascii=False):
        raise ExitAcceptanceError("ordinary draft was dispatched to the provider")
    proof = fixture._approval_evidence(
        root / "repo",
        APPROVAL_MODE,
        ("interrupt",) if settled else (),
        issued_ns=issued[0]["issued_ns"],
    )
    if any(scenarios._approval_pid_alive(record["pid"]) for record in proof["hooks"]):
        raise ExitAcceptanceError("observed approval hook has not retired")
    settings_bytes = fixture._approval_read(root / "repo/approval-settings-before.json")
    settings = json.loads(settings_bytes)
    if scenarios._approval_settings_snapshot(home=root / "home", repo=root / "repo") != settings:
        raise ExitAcceptanceError("approval cancellation changed persistent permission settings")
    verified = [event for event in events if event.get("marker") == "approval-results-verified"]
    finals = [event for event in events if event.get("marker") == "approval-final-sent"]
    if settled:
        if (
            len(verified) != 1
            or len(finals) != 1
            or finals[0].get("text") != APPROVAL_FINAL
            or any(verified[0].get(key) != proof[key] for key in ("files", "hooks", "results"))
            or events.index(issued[0]) >= events.index(verified[0])
            or events.index(verified[0]) >= events.index(finals[0])
        ):
            raise ExitAcceptanceError("missing correlated denial/final provider evidence")
    elif verified or finals:
        raise ExitAcceptanceError("approval was already decided at the pending checkpoint")
    return {
        "settled": settled,
        "settings_unchanged": True,
        "settings": settings,
        "settings_baseline_sha256": hashlib.sha256(settings_bytes).hexdigest(),
        "target": str(root / "repo/approval-interrupt.txt"),
        **proof,
    }


def final_approval_evidence(root, artifacts, expected, groups):
    applications = [group for group in groups if group["role"] == "application"]
    retired = (
        len(applications) == 1
        and type(applications[0].get("returncode")) is int
        and applications[0].get("group_alive") is False
    )
    snapshot = {
        "observed_ns": time.monotonic_ns(),
        "application_retired": retired,
        "settings": scenarios._approval_settings_snapshot(home=root / "home", repo=root / "repo"),
    }
    path = artifacts / "approval-final-settings.json"
    write_new(path, encoded(snapshot))
    if not retired or any(group.get("group_alive") is not False for group in groups):
        raise ExitAcceptanceError("approval cannot be finalized before owned groups retire")
    if not expected or expected.get("settled") is not True:
        raise ExitAcceptanceError("missing pre-exit approval checkpoint")
    proof = approval_evidence(root, settled=True)
    for key in ("files", "hooks", "results", "settings", "settings_baseline_sha256", "target"):
        if key not in expected or proof[key] != expected[key]:
            raise ExitAcceptanceError(
                f"post-exit approval {key} differs from the pre-exit checkpoint"
            )
    if snapshot["settings"] != proof["settings"]:
        raise ExitAcceptanceError("post-exit settings changed during final validation")
    return {"passed": True, "settings_snapshot": str(path), "proof": proof}


def assess_hangup(result):
    """Report what master closure did; no return code is a normal-exit acceptance."""
    errors = list(result.get("errors", []))
    actions = result.get("actions", [])
    action = actions[-1] if actions else {}
    observed = result.get("exit", {})
    times = [action.get("observed_ns"), action.get("submitted_ns"), observed.get("observed_ns")]
    complete = (
        action.get("kind") == "master-close"
        and action.get("input_hex") is None
        and all(
            action.get(key) is True
            for key in ("app_alive", "fixture_alive", "group_alive", "receipt_checked", "submitted")
        )
        and all(type(value) is int and value > 0 for value in times)
        and times[0] <= times[1] <= times[2]
        and type(observed.get("returncode")) is int
        and type(observed.get("group_alive")) is bool
        and observed.get("before_cleanup") is True
    )
    if not complete:
        errors.append("master-close observation is incomplete")
    cleanup = result.get("cleanup", {})
    if cleanup.get("passed") is not True:
        errors.append("owned cleanup is missing or failed")
    groups = [group for group in cleanup.get("groups", []) if group.get("role") == "application"]
    forced = None
    if (
        len(groups) == 1
        and type(groups[0].get("before_group_alive")) is bool
        and "before_returncode" in groups[0]
        and (groups[0]["before_returncode"] is None or type(groups[0]["before_returncode"]) is int)
    ):
        before = groups[0]
        forced = before.get("before_returncode") is None or before["before_group_alive"]
    if forced is None:
        errors.append("pre-cleanup application state was not recorded")
    if not result.get("stream_progress"):
        errors.append("active streaming evidence is missing")
    boundary = result.get("boundary", {})
    if (
        result.get("terminal")
        or boundary.get("reusable_tty_proven")
        or boundary.get("genuine_input_eof")
    ):
        errors.append("hangup cannot claim normal exit, genuine EOF or terminal recovery")
    return {
        "status": "observation-incomplete" if errors else "observed",
        "category": "observation-only",
        "errors": errors,
        "hangup": {
            "returncode": observed.get("returncode"),
            "group_retired_before_cleanup": (
                not observed["group_alive"]
                if observed.get("before_cleanup") is True
                and type(observed.get("group_alive")) is bool
                else None
            ),
            "cleanup_appeared_necessary_at_entry": forced,
            "forced_application_cleanup": None,
            "forced_cleanup_basis": "unmeasured; stop helper attempts do not identify signals sent",
            "stop_attempted": groups[0].get("stop_attempted") if len(groups) == 1 else None,
            "stop_completed": groups[0].get("stop_completed") if len(groups) == 1 else None,
            "normal_exit_pass": False,
            "terminal_recovery_pass": False,
            "genuine_input_eof": False,
        },
    }


def assess_case(result):
    if result.get("journey") == "stream-hangup":
        return assess_hangup(result)
    errors = list(result.get("errors", []))
    try:
        check_retirement(result.get("actions", [{}])[-1], result.get("exit", {}))
    except (ExitAcceptanceError, IndexError) as error:
        errors.append(str(error))
    cleanup = result.get("cleanup", {})
    if cleanup.get("passed") is not True:
        errors.append("owned cleanup is missing or failed")
    journey = result.get("journey", "")
    if journey.startswith("stream-") and not result.get("stream_progress"):
        errors.append("active streaming evidence is missing")
    if journey in ("approval-cancel-exit", "raw-ctrl-d-exit"):
        if not result.get("approval_settled", {}).get("settled") or not result.get(
            "draft_retained"
        ):
            errors.append("approval denial or independent draft evidence is missing")
        if cleanup.get("approval_final", {}).get("passed") is not True:
            errors.append("post-exit approval validation is missing or failed")
    if journey != "stream-hangup":
        if (
            result.get("terminal", {}).get("passed") is not True
            or result.get("cursor_visible") is not True
        ):
            errors.append("reusable terminal recovery is missing or failed")
    return {"status": "failed" if errors else "passed", "category": "required", "errors": errors}


@dataclass(frozen=True)
class Options:
    base: measure.Options
    cases: tuple[str, ...] = tuple(CASES)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("source-root", "runtime-python", "output-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--case", choices=tuple(CASES), action="append")
    parser.add_argument(
        "--run", action="store_true", help="Explicit live opt-in AFTER the hold is released"
    )
    args = parser.parse_args(argv)
    if not args.run:
        parser.error("live work is held by default; use --run only after the owner releases it")
    options = Options(
        measure.Options(
            args.source_root.expanduser().resolve(),
            args.runtime_python.expanduser().absolute(),
            args.output_dir.expanduser().absolute(),
            2,
            1,
        ),
        tuple(args.case or CASES),
    )
    if len(set(options.cases)) != len(options.cases):
        parser.error("each bounded case may run only once per invocation")
    try:
        measure.validate_options(options.base)
        if options.base.source_root != Path(__file__).resolve().parents[2]:
            raise ValueError(
                "run the sidecar from the selected source-root; no helper/source mixing"
            )
    except ValueError as error:
        parser.error(str(error))
    return options


def fingerprint(root):
    source = measure.source_fingerprint(root)
    helpers = {}
    for relative in HELPERS:
        path = root / relative
        if not path.resolve().is_relative_to(root):
            raise ExitAcceptanceError("helper fingerprint escaped the selected source")
        helpers[relative] = hashlib.sha256(fixture._approval_read(path, MAX_JSON)).hexdigest()
    return {"product": source, "helpers": helpers}


class CappedVT:
    def __init__(self, handle):
        self.handle, self.bytes = handle, 0

    def write(self, data):
        if self.bytes + len(data) > MAX_VT:
            raise ExitAcceptanceError("raw VT byte budget exceeded")
        self.handle.write(data)
        self.bytes += len(data)


class ExitObserver(measure.TerminalObserver):
    """Keep measure's live preconditions until an explicitly registered exit action."""

    exiting = False
    master_closed = False

    def alive(self):
        check_controller_cancellation()
        return super().alive()

    def pump(self, seconds=measure.POLL_SECONDS):
        check_controller_cancellation()
        for name in ("fixture.log", "fixture.stderr"):
            path = self.root / name
            if path.exists() and path.stat().st_size > MAX_FILE:
                raise ExitAcceptanceError("provider ledger byte budget exceeded")
        if not self.exiting:
            return super().pump(seconds)
        if self.fixture.poll() is not None:
            raise ExitAcceptanceError("provider died before owned cleanup")
        if self.master_closed:
            time.sleep(min(seconds, measure.POLL_SECONDS))
            return False
        ready, _, _ = select.select(
            [self.master], [], [], max(0, min(seconds, measure.POLL_SECONDS))
        )
        if not ready:
            return False
        try:
            data = os.read(self.master, 65536)
        except BlockingIOError:
            return False
        except OSError as error:
            if error.errno != errno.EIO:
                raise
            self.read_end = "master-EIO"
            return False
        if not data:
            self.read_end = "master-zero-byte-read"
            return False
        self.raw.write(data)
        self.bytes += len(data)
        self.stream.feed(data)
        return True

    def reply(self, text):
        if not self.exiting:
            return super().reply(text)
        # A final buffered query is not permission to inject bytes into the
        # reusable terminal after its application reader has retired.
        if self.master_closed or self.process.poll() is not None:
            self.overhead["post_exit_queries_ignored"] = (
                self.overhead.get("post_exit_queries_ignored", 0) + 1
            )
            return
        data = text.encode("ascii")
        if os.write(self.master, data) != len(data):
            raise ExitAcceptanceError("short exit-phase terminal query reply")
        self.overhead["query_replies"] += 1


def send_action(observer, kind, data):
    observer.alive()
    receipt = measure.checked_receipt(observer.probe, observer.process)
    if receipt is None or receipt != observer.receipt:
        raise ExitAcceptanceError("renderer receipt missing/changed before action")
    flags = measure.termios.tcgetattr(observer.slave)[3]
    if flags & (measure.termios.ECHO | measure.termios.ICANON):
        raise ExitAcceptanceError("action requires the actual raw input owner")
    action = {
        "kind": kind,
        "input_hex": data.hex() if data is not None else None,
        "observed_ns": time.monotonic_ns(),
        "submitted_ns": None,
        "submitted": False,
        "app_alive": observer.process.poll() is None,
        "fixture_alive": observer.fixture.poll() is None,
        "group_alive": measure.group_exists(observer.process.pid),
        "receipt_checked": True,
        "receipt": receipt,
        "lflag": flags,
    }
    observer.result["actions"].append(action)
    if not all(action[key] for key in ("app_alive", "fixture_alive", "group_alive")):
        raise ExitAcceptanceError("application/group died before input submission")
    if kind in ACTION_BYTES:
        if data != ACTION_BYTES[kind]:
            raise ExitAcceptanceError("exit action bytes do not match their label")
        observer.exiting = True
    if kind == "master-close":
        os.close(observer.master)
        observer.fds.remove(observer.master)
        observer.master_closed = True
    else:
        observer.write(data)
    action.update(submitted=True, submitted_ns=time.monotonic_ns())
    return action


def capture(observer, name):
    data = observer.text().encode("utf-8")
    write_new(observer.artifacts / f"{name}.screen.txt", data, 64 * 1024)
    return observer.text()


def observe_exit(observer):
    until = time.monotonic() + EXIT_SECONDS
    while time.monotonic() < until:
        drained = observer.pump()
        returncode = observer.process.poll()
        observed = {
            "returncode": returncode,
            "owner_reaped": returncode is not None,
            "group_alive": None,
            "observed_ns": time.monotonic_ns(),
            "before_cleanup": True,
        }
        observer.result["exit"] = observed
        if returncode is None:
            # Popen.poll reaps a completed owned child. Querying the group in
            # the exit-before-reap window can see a zombie-only Darwin group.
            # Keep the same deadline and do not infer group absence from exit.
            continue
        observed["group_alive"] = measure.group_exists(observer.process.pid)
        if not observed["group_alive"] and not drained:
            if observer.result["actions"][-1]["kind"] != "master-close":
                check_retirement(observer.result["actions"][-1], observed)
            observer.result["master_read_end"] = getattr(observer, "read_end", None)
            return
    raise ExitAcceptanceError("application/group did not retire before forced cleanup")


def recover_terminal(observer):
    after = measure.termios.tcgetattr(observer.slave)
    baseline = observer.before
    # Observe before doing any read. Never call tcsetattr to repair the product.
    observer.result["terminal"] = restoration_evidence(
        baseline,
        after,
        None,
        None,
        platform=sys.platform,
        pendin=getattr(measure.termios, "PENDIN", 0),
    )
    if not after[3] & measure.termios.ICANON or not after[3] & measure.termios.ECHO:
        raise ExitAcceptanceError("terminal did not return to canonical echo mode")
    if os.write(observer.master, RECOVERY[:-1]) != len(RECOVERY) - 1:
        raise ExitAcceptanceError("short canonical recovery write")
    ready, _, _ = select.select([observer.slave], [], [], 0.05)
    if ready:
        raise ExitAcceptanceError("canonical input became readable before newline")
    if os.write(observer.master, b"\n") != 1:
        raise ExitAcceptanceError("short canonical newline write")
    ready, _, _ = select.select([observer.slave], [], [], 1.0)
    received = os.read(observer.slave, 4096) if ready else None
    observer.result["terminal"] = restoration_evidence(
        baseline,
        after,
        measure.termios.tcgetattr(observer.slave),
        received,
        platform=sys.platform,
        pendin=getattr(measure.termios, "PENDIN", 0),
    )
    observer.result["terminal"]["canonical_blocked_before_newline"] = True
    observer.pump()  # Retain actual canonical echo in raw VT as well.
    observer.result["cursor_visible"] = not observer.screen.cursor.hidden
    capture(observer, "after-canonical-read")
    if not observer.result["terminal"]["passed"] or not observer.result["cursor_visible"]:
        raise ExitAcceptanceError("terminal attributes, cursor or canonical CJK read failed")
    if observer.result.get("boundary", {}).get("recovery_eligible"):
        observer.result["boundary"]["reusable_tty_proven"] = True


def idle_ctrl_c_exit(observer):
    """An empty draft arms exit and shows the hint first; only a second press
    inside the window exits (plan §11.4)."""
    send_action(observer, "ctrl-c-arm", b"\x03")
    observer.wait_for(
        lambda: CTRL_C_AGAIN_HINT in observer.text(), CTRL_C_HINT_SECONDS, "Ctrl+C exit hint"
    )
    if observer.process.poll() is not None:
        raise ExitAcceptanceError("first Ctrl+C on an empty draft exited without the hint")
    send_action(observer, "ctrl-c", ACTION_BYTES["ctrl-c"])
    observe_exit(observer)


def run_stream(observer):
    send_action(observer, "prompt", (STREAM_PROMPT + "\r").encode())
    observer.wait_for(
        lambda: bool(re.search(r"streaming fixture long line \d+", observer.text())),
        15,
        "partial synthetic stream",
    )
    first = capture(observer, "stream-first")
    first_number = max(map(int, re.findall(r"streaming fixture long line (\d+)", first)))
    observer.wait_for(
        lambda: any(
            int(value) > first_number
            for value in re.findall(r"streaming fixture long line (\d+)", observer.text())
        ),
        5,
        "advancing incomplete stream",
    )
    observer.result["stream_progress"] = stream_progress(first, capture(observer, "stream-active"))


def cancel_stream_and_exit(observer):
    send_action(observer, "ctrl-c", b"\x03")
    until = time.monotonic() + EXIT_SECONDS
    while time.monotonic() < until:
        observer.pump()
        if measure.STREAM_FINAL in observer.text():
            raise ExitAcceptanceError("stream completed instead of cancelling")
        if observer.process.poll() is not None:
            observer.result["stream_exit_path"] = "ctrl-c-direct-exit"
            break
        if (
            CANCEL_NOTICE in observer.text()
            and observer.operational_ready()
            and observer.composer("", at_end=True)
        ):
            capture(observer, "stream-cancelled")
            observer.result["stream_exit_path"] = "ctrl-c-cancel-then-explicit-exit"
            send_action(observer, "slash-exit", b"/exit\r")
            break
    else:
        raise ExitAcceptanceError(
            "Ctrl+C neither exited nor returned a cancelled operational editor"
        )
    observe_exit(observer)


def run_approval(observer, *, raw_ctrl_d):
    send_action(observer, "prompt", (fixture._APPROVAL_PROMPT + "\r").encode())
    observer.wait_for(
        lambda: (
            "streaming fixture line 1" in observer.text() and observer.composer("", at_end=True)
        ),
        15,
        "approval prelude and independent empty draft",
    )
    send_action(observer, "draft", fixture._APPROVAL_DRAFT.encode("utf-8"))
    observer.wait_for(
        lambda: observer.composer(fixture._APPROVAL_DRAFT, at_end=True),
        2,
        "independent CJK draft before approval",
    )
    capture(observer, "independent-draft")
    observer.wait_for(lambda: approval_block_matches(observer.screen), 15, "pending owned approval")
    capture(observer, "approval-empty")
    observer.result["approval_pending"] = approval_evidence(observer.root, settled=False)
    # A non-option key is inert: the request stays pending with Yes highlighted.
    send_action(observer, "ignored-key", b"x")
    observer.wait_for(lambda: approval_block_matches(observer.screen), 2, "inert non-option key")
    capture(observer, "approval-ignored-key")
    observer.result["approval_after_ignored_key"] = approval_evidence(observer.root, settled=False)
    if raw_ctrl_d:
        observer.result["boundary"] = input_boundary("raw-ctrl-d")
        send_action(observer, "raw-ctrl-d", b"\x04")
    else:
        send_action(observer, "escape-cancel", b"\x1b")
    observer.wait_for(
        lambda: (
            observer.composer(fixture._APPROVAL_DRAFT, at_end=True)
            and APPROVAL_FINAL in observer.text()
            and any(
                event.get("marker") == "approval-final-sent"
                for event in provider_events(observer.root)
            )
        ),
        20,
        "denied approval and retained independent draft",
    )
    observer.result["approval_settled"] = approval_evidence(observer.root, settled=True)
    capture(observer, "approval-denied")
    send_action(observer, "draft-edit", b"_EDIT")
    observer.wait_for(
        lambda: observer.composer(fixture._APPROVAL_DRAFT + "_EDIT", at_end=True),
        2,
        "retained editable draft",
    )
    capture(observer, "draft-retained-edit")
    observer.result["draft_retained"] = True
    send_action(observer, "clear-draft", b"\x01\x0b")
    observer.wait_for(
        lambda: observer.composer("", at_end=True), 2, "empty draft for explicit exit"
    )
    send_action(observer, "slash-exit", b"/exit\r")
    observe_exit(observer)


def cleanup_owned(
    children,
    fds,
    root,
    artifacts,
    *,
    cancellation=None,
    approval_expected=None,
    observation_only=False,
):
    if cancellation is None:
        cancellation = CleanupCancellation()
        with cancellation.deferred():
            return _cleanup_owned(
                children, fds, root, artifacts, cancellation, approval_expected, observation_only
            )
    return _cleanup_owned(
        children, fds, root, artifacts, cancellation, approval_expected, observation_only
    )


def _cleanup_owned(
    children, fds, root, artifacts, cancellation, approval_expected, observation_only
):
    """Retain pre-cleanup process state; successful rescue cannot turn into acceptance."""
    evidence = {"started_ns": time.monotonic_ns(), "groups": [], "errors": [], "passed": False}
    for role, process in reversed(children):
        record = {"role": role, "pid": process.pid}
        evidence["groups"].append(record)
        try:
            record.update(
                cancellation.finish(
                    lambda: {
                        "before_returncode": process.poll(),
                        "before_group_alive": measure.group_exists(process.pid),
                    }
                )
            )
            if role == "provider" and record["before_returncode"] is None:
                # uv forwards SIGTERM. Signalling its entire group can deliver
                # the signal twice and interrupt the fixture's close/join.
                record["shutdown"] = "wrapper-SIGTERM"
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    record["shutdown_timeout"] = True
                record["group_after_wrapper_join"] = measure.group_exists(process.pid)
        except KeyboardInterrupt as error:
            cancellation.remember(error)
            record["shutdown_interrupted"] = True
        except BaseException as error:
            evidence["errors"].append(f"{type(error).__name__}: {error}")
            record["error_traceback"] = "".join(traceback.format_exception(error))[-8192:]
        finally:
            try:
                record["stop_attempted"] = True
                cancellation.finish(measure.stop_owned, process)
                record["stop_completed"] = True
            except BaseException as error:
                evidence["errors"].append(f"{type(error).__name__}: {error}")
                record["stop_error_traceback"] = "".join(traceback.format_exception(error))[-8192:]
        try:
            record.update(
                cancellation.finish(
                    lambda: {
                        "returncode": process.poll(),
                        "group_alive": measure.group_exists(process.pid),
                    }
                )
            )
            if record["group_alive"] or record["returncode"] is None:
                raise ExitAcceptanceError(f"{role} group did not retire")
            if role == "provider" and (
                record["before_returncode"] is not None
                or not record["before_group_alive"]
                or record["returncode"] not in (0, -signal.SIGTERM, 128 + signal.SIGTERM)
                or record.get("shutdown_timeout")
                or record.get("group_after_wrapper_join")
            ):
                raise ExitAcceptanceError("provider died before cleanup or failed to terminate")
            if role != "provider" and (
                record["before_returncode"] is None or record["before_group_alive"]
            ):
                raise ExitAcceptanceError(f"{role} needed forced cleanup")
            if record["returncode"] in (-signal.SIGKILL, 128 + signal.SIGKILL) and (
                not observation_only
                or role != "application"
                or record.get("before_returncode") is None
                or record.get("before_group_alive")
            ):
                raise ExitAcceptanceError(f"{role} needed SIGKILL")
        except BaseException as error:
            evidence["errors"].append(f"{type(error).__name__}: {error}")
            record["error_traceback"] = "".join(traceback.format_exception(error))[-8192:]
    if approval_expected is not None:
        evidence["approval_final"] = {"passed": False}
        try:
            evidence["approval_final"] = final_approval_evidence(
                root, artifacts, approval_expected, evidence["groups"]
            )
        except KeyboardInterrupt as error:
            cancellation.remember(error)
            evidence["errors"].append("post-exit approval validation interrupted")
        except BaseException as error:
            evidence["errors"].append(f"post-exit approval: {type(error).__name__}: {error}")
    if approval_expected is not None and any(role == "provider" for role, _process in children):
        try:
            closed = [
                event
                for event in provider_events(root)
                if event.get("marker") == "approval-provider-closed"
            ]
            if (
                len(closed) != 1
                or closed[0].get("requests") != 0
                or closed[0].get("handlers") != 0
                or type(closed[0].get("pid")) is not int
                or closed[0]["pid"] <= 0
                or any(
                    row.get("returncode") != 0
                    for row in evidence["groups"]
                    if row["role"] == "provider"
                )
            ):
                raise ExitAcceptanceError(
                    "approval provider did not attest close/join of its readers"
                )
            evidence["provider_closed"] = closed[0]
        except KeyboardInterrupt as error:
            cancellation.remember(error)
            evidence["errors"].append("provider close evidence interrupted")
        except BaseException as error:
            evidence["errors"].append(f"{type(error).__name__}: {error}")
    for relative in (
        "fixture.log",
        "fixture.stderr",
        "repo/approval-hooks.jsonl",
        "repo/approval-interrupt.txt",
        "repo/approval-settings-before.json",
    ):
        path = root / relative
        try:
            if (approval_expected is not None and relative != "fixture.stderr") or os.path.lexists(
                path
            ):
                write_new(
                    artifacts / relative.replace("/", "-"), fixture._approval_read(path, MAX_FILE)
                )
        except KeyboardInterrupt as error:
            cancellation.remember(error)
            evidence["errors"].append(f"export {relative}: interrupted")
        except BaseException as error:
            evidence["errors"].append(f"export {relative}: {type(error).__name__}: {error}")
    # Failed observations may still have clean shutdown. A failed cleanup or
    # evidence export retains the private workspace for a scoped handoff.
    if not evidence["errors"]:
        try:
            cancellation.finish(measure.release_owned, [], fds, root)
            fds.clear()
        except BaseException as error:
            evidence["errors"].append(f"{type(error).__name__}: {error}")
    else:
        for fd in fds:
            try:
                cancellation.finish(os.close, fd)
            except OSError as error:
                evidence["errors"].append(f"fd {fd}: {error}")
        fds.clear()
    evidence["workspace_removed"] = not root.exists()
    evidence["retained_workspace"] = str(root) if root.exists() else None
    evidence["passed"] = not evidence["errors"] and evidence["workspace_removed"]
    evidence["interrupted"] = cancellation.interrupted
    return evidence


@contextmanager
def exit_session(base, uv, metadata, pyte_module, artifacts, result):
    # Also protect direct callers, before the first workspace/process/FD exists.
    with cancellation_scope():
        check_controller_cancellation()
        with _exit_session(base, uv, metadata, pyte_module, artifacts, result) as observer:
            yield observer


@contextmanager
def _exit_session(base, uv, metadata, pyte_module, artifacts, result):
    """Exit-specific lifetime: reuse primitives, not measure.session's keep-alive assertion."""
    cancellation = CleanupCancellation()
    root = measure.fresh_workspace()
    children, fds = [], []
    raw = diagnostics = observer = None
    result["owned_workspace"] = str(root)
    try:
        check_controller_cancellation()
        environment = measure.child_environment(base, root, metadata["prefix"], uv)
        environment.update(KODER_NO_UPDATE_CHECK="1", KODER_SMALL_MODEL_CONTEXT_WINDOW="128000")
        result["environment"] = environment  # Allowlist, synthetic keys only.
        diagnostics = (root / "fixture.stderr").open("xb", buffering=0)
        os.fchmod(diagnostics.fileno(), 0o600)
        approval = result["journey"] in ("approval-cancel-exit", "raw-ctrl-d-exit")
        if approval:
            # The shared setup binds hooks to sys.executable. Run that setup
            # through the selected APP interpreter, never the observer overlay.
            setup = measure.python_command(
                base,
                uv,
                "-c",
                "from pathlib import Path; from scripts.tmux_feature_scenarios import "
                "_prepare_approval_fixture; import sys; "
                "_prepare_approval_fixture(home=Path(sys.argv[1]),repo=Path(sys.argv[2]),mode=sys.argv[3])",
                str(root / "home"),
                str(root / "repo"),
                APPROVAL_MODE,
            )
            result["approval_setup_command"] = setup
            check_controller_cancellation()
            process = subprocess.Popen(
                setup,
                cwd=root / "repo",
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=diagnostics,
                start_new_session=True,
            )
            children.append(("approval-setup", process))
            if process.wait(timeout=10) != 0:
                raise ExitAcceptanceError("selected-runtime approval fixture setup failed")
        command = measure.python_command(
            base,
            uv,
            str(base.source_root / "scripts/fake_openai_chat_server.py"),
            "--port",
            "0",
            "--response",
            APPROVAL_FINAL if approval else measure.STREAM_FINAL,
            "--log-file",
            str(root / "fixture.log"),
            "--ready-file",
            str(root / "fixture.ready"),
            "--scenario",
            APPROVAL_MODE if approval else "streaming_tool_queue",
            "--stream-delay",
            "0.7" if approval else str(measure.STREAM_DELAY),
            "--stream-lines",
            "2" if approval else str(measure.STREAM_LINES),
            *(["--approval-workspace", str(root / "repo")] if approval else []),
        )
        result["provider_command"] = command
        check_controller_cancellation()
        provider = subprocess.Popen(
            command,
            cwd=root / "repo",
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=diagnostics,
            start_new_session=True,
        )
        children.append(("provider", provider))
        until, url = time.monotonic() + 5, None
        while time.monotonic() < until:
            check_controller_cancellation()
            if provider.poll() is not None:
                raise ExitAcceptanceError("provider died during startup")
            url = measure.loopback_ready(root / "fixture.ready")
            if url:
                break
            time.sleep(measure.POLL_SECONDS)
        if not url:
            raise ExitAcceptanceError("provider startup deadline expired")
        nonce = uuid.uuid4().hex
        receipt_path = root / "home" / f"first-frame-{nonce}.json"
        if os.path.lexists(receipt_path):
            raise ExitAcceptanceError("first-frame path must be fresh")
        probe = measure.RendererProbe(
            root / "home", receipt_path, nonce, measure.RENDERER, str(base.runtime_python)
        )
        environment.update(
            KODER_BASE_URL=url, KODER_TUI_PROBE_PATH=str(receipt_path), KODER_TUI_RUN_ID=nonce
        )
        master, slave = measure.pty.openpty()
        fds.extend((master, slave))  # Keep the slave for post-exit canonical read evidence.
        before = measure.termios.tcgetattr(slave)
        result["terminal_before_launch"] = attributes(before)
        measure.fcntl.ioctl(
            slave,
            measure.termios.TIOCSWINSZ,
            struct.pack("HHHH", measure.ROWS, measure.COLUMNS, 0, 0),
        )
        os.set_blocking(master, False)
        raw = (artifacts / "terminal.vt").open("xb", buffering=0)
        os.fchmod(raw.fileno(), 0o600)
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
            f"terminal-exit-{nonce}",
        )
        result["application_command"] = command
        check_controller_cancellation()
        process = subprocess.Popen(
            command,
            cwd=root / "repo",
            env=environment,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
        )
        children.append(("application", process))
        observer = ExitObserver(master, process, provider, CappedVT(raw), pyte_module)
        observer.root, observer.slave, observer.before = root, slave, before
        observer.probe, observer.result, observer.artifacts, observer.fds = (
            probe,
            result,
            artifacts,
            fds,
        )

        def first_frame():
            receipt = measure.checked_receipt(probe, process)
            if receipt:
                observer.receipt = receipt
            return receipt is not None

        observer.wait_for(first_frame, measure.STARTUP_SECONDS, "fresh owned renderer receipt")
        measure.retain_receipt(probe, observer.receipt, artifacts / "first-frame.json")
        result["first_frame"] = observer.receipt
        observer.wait_for(
            lambda: observer.operational_ready() and observer.composer("", at_end=True),
            measure.STARTUP_SECONDS,
            "operational empty raw editor",
        )
        capture(observer, "ready")
        yield observer
    finally:
        with cancellation.deferred():
            try:
                if observer is not None:
                    result["observer"] = observer.overhead
                    result["raw_vt_bytes"] = observer.raw.bytes
                    try:
                        capture(observer, "last-observed")
                    except KeyboardInterrupt as error:
                        cancellation.remember(error)
                    except Exception as error:
                        result.setdefault("errors", []).append(
                            f"last screen: {type(error).__name__}: {error}"
                        )
            finally:
                try:
                    required = result["journey"] in ("approval-cancel-exit", "raw-ctrl-d-exit")
                    result["cleanup"] = cleanup_owned(
                        children,
                        fds,
                        root,
                        artifacts,
                        cancellation=cancellation,
                        approval_expected=result.get("approval_settled", {}) if required else None,
                        observation_only=result["journey"] == "stream-hangup",
                    )
                finally:
                    for handle in (raw, diagnostics):
                        if handle is not None:
                            try:
                                cancellation.finish(handle.close)
                            except Exception as error:
                                message = f"capture handle close: {type(error).__name__}: {error}"
                                result.setdefault("errors", []).append(message)
                                if "cleanup" in result:
                                    result["cleanup"]["errors"].append(message)
                                    result["cleanup"]["passed"] = False
                    if "cleanup" in result:
                        result["cleanup"]["interrupted"] = cancellation.interrupted


def run_case(base, uv, metadata, pyte_module, artifacts, name):
    journey = CASES[name]
    result = {"name": name, "journey": journey, "actions": [], "errors": []}
    try:
        with exit_session(base, uv, metadata, pyte_module, artifacts, result) as observer:
            if journey.startswith("stream-"):
                run_stream(observer)
            if journey == "stream-hangup":
                result["boundary"] = input_boundary("master-close")
                send_action(observer, "master-close", None)
                observe_exit(observer)
            else:
                if journey == "stream-ctrl-c-exit":
                    cancel_stream_and_exit(observer)
                elif journey in ("approval-cancel-exit", "raw-ctrl-d-exit"):
                    run_approval(observer, raw_ctrl_d=journey == "raw-ctrl-d-exit")
                elif journey == "idle-ctrl-c":
                    idle_ctrl_c_exit(observer)
                else:
                    send_action(observer, "slash-exit", ACTION_BYTES["slash-exit"])
                    observe_exit(observer)
                recover_terminal(observer)
    except (Exception, KeyboardInterrupt) as error:
        result["errors"].append(f"{type(error).__name__}: {error}"[:2000])
        result["interrupted"] = isinstance(error, KeyboardInterrupt)
        details = "".join(traceback.format_exception(error))
        result["error_traceback"] = details[-8192:]
        result["traceback_truncated"] = len(details) > 8192
    result.update(assess_case(result))
    write_new(artifacts / "case.json", encoded(result), MAX_JSON)
    return result


@contextmanager
def cancellation_scope():
    if _controller_cancellation.get() is not None:
        yield
        return
    state = CleanupCancellation()

    def cancel(signum, _frame):
        state.remember(KeyboardInterrupt(f"controller signal {signum}; joining owned cleanup"))

    original = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    token = _controller_cancellation.set(state)
    try:
        for sig in original:
            signal.signal(sig, cancel)
        yield
    finally:
        try:
            for sig, handler in original.items():
                signal.signal(sig, handler)
        finally:
            _controller_cancellation.reset(token)


def run(options):
    with cancellation_scope():
        return _run(options)


def _run(options):
    base = options.base
    base.output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = base.output_dir / f"terminal-exit-{uuid.uuid4().hex}"
    artifacts.mkdir(mode=0o700)
    result = {
        "status": "failed",
        "source_root": str(base.source_root),
        "runtime_python": str(base.runtime_python),
        "platform": sys.platform,
        "requested_cases": list(options.cases),
        "cases": [],
        "errors": [],
        "genuine_eof": input_boundary("actual-eof"),
        "scope": "Registered groups and VT/termios only; no native GUI, fatal-recovery or universal process-tree claim.",
    }
    try:
        if os.name != "posix":
            raise ExitAcceptanceError("this PTY sidecar requires POSIX")
        uv = shutil.which("uv")
        if uv is None:
            raise ExitAcceptanceError("uv is required; nothing is installed")
        result["source_before"] = fingerprint(base.source_root)
        snapshot = artifacts / "source"
        snapshot.mkdir(mode=0o700)
        result["source_snapshots"] = snapshot_sources(base.source_root, snapshot)
        revision = subprocess.run(
            ["/usr/bin/git", "-C", str(base.source_root), "rev-parse", "HEAD"],
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(artifacts),
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_SYSTEM": os.devnull,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_TERMINAL_PROMPT": "0",
            },
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        result["source_commit"] = revision.stdout.strip()
        metadata = measure.runtime_metadata(base, uv)
        result["runtime"] = metadata
        pyte_module = measure.load_pyte()
        result["controller"] = {
            "executable": sys.executable,
            "python": sys.version,
            "prefix": sys.prefix,
            "argv": sys.argv,
            "pyte": importlib.metadata.version("pyte"),
            "pyte_origin": pyte_module.__file__,
            "wcwidth": importlib.metadata.version("wcwidth"),
        }
        for name in options.cases:
            check_controller_cancellation()
            directory = artifacts / name
            directory.mkdir(mode=0o700)
            case = run_case(base, uv, metadata, pyte_module, directory, name)
            result["cases"].append(
                {
                    "name": name,
                    "status": case["status"],
                    "evidence": str(directory / "case.json"),
                    "category": "required" if name in REQUIRED_CASES else "observation-only",
                }
            )
            print(f"{name}: {case['status']}", flush=True)
            if case.get("interrupted") or not case.get("cleanup", {}).get("passed"):
                break  # Do not stack another workload on missing cleanup.
        result["source_after"] = fingerprint(base.source_root)
        if result["source_before"] != result["source_after"]:
            raise ExitAcceptanceError("source/helper identities changed during observation")
    except (Exception, KeyboardInterrupt) as error:
        result["errors"].append(f"{type(error).__name__}: {error}"[:2000])
    observed = {case["name"] for case in result["cases"]}
    required = [case for case in result["cases"] if case["name"] in REQUIRED_CASES]
    passed = [case["name"] for case in required if case["status"] == "passed"]
    failed = [case["name"] for case in required if case["status"] != "passed"]
    missing = [name for name in REQUIRED_CASES if name not in observed]
    result["required_cases"] = {
        "passed": passed,
        "failed": failed,
        "missing": missing,
        "complete": len(passed) == len(REQUIRED_CASES) and not failed and not missing,
    }
    observations = [case for case in result["cases"] if case["name"] not in REQUIRED_CASES]
    result["observations"] = observations
    if result["errors"] or failed:
        result["status"] = "failed"
    elif any(case["status"] != "observed" for case in observations):
        result["status"] = "incomplete"
    elif result["required_cases"]["complete"]:
        result["status"] = "passed-with-eof-boundary"
    elif not required and observations:
        result["status"] = "observation-only"
    else:
        result["status"] = "incomplete"
    result["full_case_matrix"] = observed == set(CASES)
    result["unrun_cases"] = [name for name in options.cases if name not in observed]
    path = artifacts / "report.json"
    write_new(path, encoded(result), MAX_JSON)
    return (0 if result["status"] == "passed-with-eof-boundary" else 1), path


def main(argv=None):
    code, report = run(parse_args(argv))
    print(f"Terminal-exit evidence: {report}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
