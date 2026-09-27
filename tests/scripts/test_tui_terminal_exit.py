"""Pure exit-evidence tests: no real CLI, PTY, provider, profiles or process signals."""

from __future__ import annotations

import copy
import io
import json
import os
import signal
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import fake_openai_chat_server as fixture
from scripts import tmux_feature_scenarios as scenarios
from scripts.tui_acceptance import terminal_exit as exit_probe


@pytest.fixture(autouse=True)
def pure_only(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("pure exit tests must not launch, open a PTY, connect or signal")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(exit_probe.measure.pty, "openpty", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "bind", forbidden)
    monkeypatch.setattr(os, "kill", forbidden)
    monkeypatch.setattr(os, "killpg", forbidden)


def modes():
    return [1, 2, 3, 15, 9600, 9600, [b"\x03", b"\x04", 1, 0]]


def restoration(before=None, after=None, after_read=None, **kwargs):
    before = modes() if before is None else before
    return exit_probe.restoration_evidence(
        before,
        copy.deepcopy(before) if after is None else after,
        copy.deepcopy(before) if after_read is None else after_read,
        kwargs.pop("received", exit_probe.RECOVERY),
        platform=kwargs.pop("platform", "darwin"),
        pendin=kwargs.pop("pendin", 0x100),
        **kwargs,
    )


def test_exact_terminal_modes_and_canonical_cjk_bytes_are_required():
    result = restoration()
    assert result["passed"]
    assert result["exact_after_read"]
    assert result["canonical_cjk_newline"]
    assert not result["darwin_pendin_transient"]
    assert result["changes_before_read"] == []
    json.dumps(result)  # Actual termios bytes must remain JSON-safe.


def test_only_added_darwin_pendin_before_the_canonical_read_is_tolerated():
    before = modes()
    after = copy.deepcopy(before)
    after[3] |= 0x100
    snapshot = copy.deepcopy((before, after))
    result = restoration(before, after)
    assert result["passed"] and result["darwin_pendin_transient"]
    assert result["changes_before_read"] == [3]
    assert (before, after) == snapshot


@pytest.mark.parametrize("platform", ["linux", "freebsd", "win32"])
def test_pendin_is_not_a_cross_platform_mismatch_exception(platform):
    after = modes()
    after[3] |= 0x100
    assert not restoration(after=after, platform=platform)["passed"]


@pytest.mark.parametrize("index", range(7))
def test_pendin_cannot_hide_any_other_terminal_field_change(index):
    after = modes()
    after[3] |= 0x100
    if index == 6:
        after[6][0] = b"\x00"
    else:
        after[index] ^= 0x800
    assert not restoration(after=after)["passed"]


def test_missing_or_still_pending_post_read_state_is_not_recovery():
    after = modes()
    after[3] |= 0x100
    assert not restoration(after=after, after_read=after)["passed"]
    result = exit_probe.restoration_evidence(
        modes(), modes(), None, None, platform="darwin", pendin=0x100
    )
    assert not result["passed"] and not result["exact_after_read"]


def test_pendin_removal_is_not_the_known_added_bit_transient():
    before = modes()
    before[3] |= 0x100
    assert not restoration(before, modes(), before)["passed"]


@pytest.mark.parametrize(
    "received",
    [b"", b"terminal-exit-recovery-\n", exit_probe.RECOVERY[:-1], exit_probe.RECOVERY + b"x"],
)
def test_canonical_read_must_match_complete_cjk_newline_bytes(received):
    assert not restoration(received=received)["passed"]


def action():
    return {
        "kind": "slash-exit",
        "app_alive": True,
        "fixture_alive": True,
        "group_alive": True,
        "receipt_checked": True,
        "observed_ns": 10,
        "submitted_ns": 20,
        "submitted": True,
        "input_hex": b"/exit\r".hex(),
    }


def retirement():
    return {
        "returncode": 0,
        "group_alive": False,
        "observed_ns": 30,
        "before_cleanup": True,
    }


def test_complete_live_to_cooperative_exit_transition_passes():
    exit_probe.check_retirement(action(), retirement())


@pytest.mark.parametrize(
    "change",
    [
        {"app_alive": False},
        {"fixture_alive": False},
        {"group_alive": False},
        {"receipt_checked": False},
        {"submitted": False},
        {"submitted_ns": None},
        {"observed_ns": 25},
        {"input_hex": ""},
    ],
)
def test_already_dead_stale_or_unsent_action_cannot_claim_normal_exit(change):
    with pytest.raises(exit_probe.ExitAcceptanceError):
        exit_probe.check_retirement({**action(), **change}, retirement())


@pytest.mark.parametrize(
    "change",
    [
        {"returncode": None},
        {"returncode": True},
        {"returncode": 1},
        {"returncode": -9},
        {"group_alive": True},
        {"observed_ns": 15},
        {"before_cleanup": False},
    ],
)
def test_wrapper_exit_forced_cleanup_or_missing_retirement_is_not_a_pass(change):
    with pytest.raises(exit_probe.ExitAcceptanceError):
        exit_probe.check_retirement(action(), {**retirement(), **change})


def test_ctrl_c_contract_is_unchanged_and_hangup_cannot_claim_cooperative_exit():
    interrupt = {**action(), "kind": "ctrl-c", "input_hex": "03"}
    exit_probe.check_retirement(interrupt, {**retirement(), "returncode": 130})
    with pytest.raises(exit_probe.ExitAcceptanceError):
        exit_probe.check_retirement(action(), {**retirement(), "returncode": 130})
    hangup = {**action(), "kind": "master-close", "input_hex": None}
    for code in (-1, -9):
        with pytest.raises(exit_probe.ExitAcceptanceError):
            exit_probe.check_retirement(hangup, {**retirement(), "returncode": code})


def test_stream_progress_requires_two_advancing_incomplete_rendered_frames():
    first = "streaming fixture long line 001\n› "
    second = "streaming fixture long line 001\nstreaming fixture long line 002\n› "
    assert exit_probe.stream_progress(first, second) == [1, 2]
    for earlier, later in (
        ("", second),
        (first, first),
        (second, first),
        (first, second + exit_probe.measure.STREAM_FINAL),
    ):
        with pytest.raises(exit_probe.ExitAcceptanceError):
            exit_probe.stream_progress(earlier, later)


@pytest.mark.parametrize("kind", ["raw-ctrl-d", "master-close", "actual-eof"])
def test_raw_ctrl_d_hangup_and_unavailable_eof_never_claim_genuine_eof(kind):
    result = exit_probe.input_boundary(kind)
    assert result["genuine_input_eof"] is False
    assert result["reusable_tty_proven"] is False
    assert result["status"] == ("unavailable" if kind == "actual-eof" else "observation-only")
    assert result["recovery_eligible"] == (kind == "raw-ctrl-d")


APPROVAL_NO = "No, and tell Koder what to do instead (n / esc)"


def approval_block(command, selected=1):
    rows = ["Yes, once (y)", f"Yes, always for `run_shell({command})` (a)", APPROVAL_NO]
    return [
        "─" * 60,
        " Run shell command",
        f" $ {command}",
        " Reason: command may mutate filesystem or execute code",
        " Allow this command?",
        *(
            f" {'›' if index == selected else ' '} {index}. {label}"
            for index, label in enumerate(rows, 1)
        ),
        f" {scenarios._APPROVAL_HINT}",
    ]


def approval_screen(selected=1):
    call = fixture._approval_calls("approval_cancel")[0]
    command = json.loads(call["function"]["arguments"])["command"]
    lines = ["", *approval_block(command, selected), " koder-fixture · repo · default mode", ""]
    return SimpleNamespace(display=lines, cursor=SimpleNamespace(x=0, y=0, hidden=True))


def test_pending_approval_is_the_exact_owned_option_block_not_the_ordinary_draft():
    screen = approval_screen()
    assert exit_probe.approval_block_matches(screen)
    assert not exit_probe.approval_block_matches(approval_screen(selected=3))
    draft = SimpleNamespace(
        display=["", f"› {fixture._APPROVAL_DRAFT}", " koder-fixture · repo", ""],
        cursor=SimpleNamespace(x=2, y=1, hidden=False),
    )
    assert not exit_probe.approval_block_matches(draft)
    changed = approval_screen()
    changed.display.insert(-2, f"› {fixture._APPROVAL_DRAFT}")
    assert not exit_probe.approval_block_matches(changed)


@pytest.mark.parametrize("failure", ["target-substring", "extra-owner", "stale-block", "later"])
def test_approval_frame_cannot_borrow_target_or_historical_owner(failure):
    screen = approval_screen()
    if failure == "target-substring":
        screen.display[3] = " $ echo approval-interrupt.txt"
    elif failure == "extra-owner":
        screen.display.insert(4, " $ printf 'x' >> approval-interrupt.txt")
    elif failure == "stale-block":
        screen.display = screen.display[:-2] + approval_block("echo other") + screen.display[-2:]
    else:
        screen.display[-1:] = ["› later", "more later"]
    assert not exit_probe.approval_block_matches(screen)


@pytest.fixture
def approval_root(tmp_path, monkeypatch):
    root = tmp_path / "approval"
    (root / "repo").mkdir(parents=True)
    (root / "home").mkdir()
    (root / "repo/approval-interrupt.txt").write_bytes(fixture._approval_seed("interrupt"))
    settings = scenarios._approval_settings_snapshot(home=root / "home", repo=root / "repo")
    (root / "repo/approval-settings-before.json").write_text(json.dumps(settings))
    monkeypatch.setattr(scenarios, "_approval_pid_alive", lambda _pid: False)
    return root


def seed_approval(root, *, settled):
    calls = fixture._approval_calls(exit_probe.APPROVAL_MODE)
    arguments = json.loads(calls[0]["function"]["arguments"])
    reason = "controlled synthetic approval"
    result = f"Permission denied for run_shell: {reason}"
    hooks = [
        {
            "event": "PermissionRequest",
            "tool_name": "run_shell",
            "tool_input": arguments,
            "reason": reason,
            "result": None,
            "observed_ns": 200,
            "pid": 100,
        }
    ]
    if settled:
        hooks.extend(
            [
                {**hooks[0], "event": "PermissionDenied", "observed_ns": 300, "pid": 101},
                {
                    **hooks[0],
                    "event": "PostToolUse",
                    "reason": None,
                    "result": result,
                    "observed_ns": 400,
                    "pid": 102,
                },
            ]
        )
    (root / "repo/approval-hooks.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in hooks)
    )
    events = [{"marker": "approval-tool-issued", "calls": calls, "issued_ns": 100}]
    if settled:
        proof = fixture._approval_evidence(
            root / "repo",
            exit_probe.APPROVAL_MODE,
            ("interrupt",),
            issued_ns=100,
        )
        events.extend(
            [
                {"marker": "approval-results-verified", **proof},
                {"marker": "approval-final-sent", "text": exit_probe.APPROVAL_FINAL},
            ]
        )
    (root / "fixture.log").write_text("".join(json.dumps(row) + "\n" for row in events))
    return hooks, events


@pytest.mark.parametrize("settled", [False, True])
def test_approval_reuses_exact_issuance_hooks_effect_bytes_and_correlated_denial(
    approval_root, settled
):
    seed_approval(approval_root, settled=settled)
    proof = exit_probe.approval_evidence(approval_root, settled=settled)
    assert proof["settled"] is settled and proof["settings_unchanged"]
    assert proof["target"] == str(approval_root / "repo/approval-interrupt.txt")
    assert (
        proof["files"]["approval-interrupt.txt"]["hex"] == fixture._approval_seed("interrupt").hex()
    )
    assert proof["files"]["approval-interrupt.txt"]["append_count"] == 0


@pytest.mark.parametrize(
    "failure",
    [
        "mutation",
        "wrong-command",
        "wrong-result",
        "duplicate-hook",
        "wrong-issue",
        "missing-final",
        "draft-dispatched",
        "changed-settings",
        "live-hook",
        "denied-too-early",
    ],
)
def test_approval_denial_cannot_be_inferred_from_no_mutation_alone(
    approval_root,
    monkeypatch,
    failure,
):
    hooks, events = seed_approval(approval_root, settled=True)
    if failure == "mutation":
        (approval_root / "repo/approval-interrupt.txt").write_bytes(b"mutated\n")
    elif failure == "wrong-command":
        hooks[0]["tool_input"] = {"command": "echo approval-interrupt.txt"}
    elif failure == "wrong-result":
        hooks[-1]["result"] = "allowed"
    elif failure == "duplicate-hook":
        hooks.append(hooks[-1])
    elif failure == "wrong-issue":
        events[0]["calls"] = []
    elif failure == "missing-final":
        events.pop()
    elif failure == "draft-dispatched":
        events.append({"messages": [{"role": "user", "content": fixture._APPROVAL_DRAFT}]})
    elif failure == "changed-settings":
        (approval_root / "home/.koder").mkdir()
        (approval_root / "home/.koder/permissions.json").write_text('{"allow":["*"]}')
    elif failure == "live-hook":
        monkeypatch.setattr(scenarios, "_approval_pid_alive", lambda _pid: True)
    (approval_root / "repo/approval-hooks.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in hooks)
    )
    (approval_root / "fixture.log").write_text("".join(json.dumps(row) + "\n" for row in events))
    with pytest.raises((exit_probe.ExitAcceptanceError, ValueError)):
        exit_probe.approval_evidence(approval_root, settled=failure != "denied-too-early")


def test_vt_cap_and_exclusive_evidence_writes_preserve_existing_data(tmp_path, monkeypatch):
    raw = io.BytesIO()
    capped = exit_probe.CappedVT(raw)
    monkeypatch.setattr(exit_probe, "MAX_VT", 3)
    capped.write(b"abc")
    with pytest.raises(exit_probe.ExitAcceptanceError, match="budget"):
        capped.write(b"d")
    assert raw.getvalue() == b"abc" and capped.bytes == 3
    path = tmp_path / "immutable.json"
    exit_probe.write_new(path, b"original")
    with pytest.raises(FileExistsError):
        exit_probe.write_new(path, b"changed")
    assert path.read_bytes() == b"original"
    with pytest.raises(exit_probe.ExitAcceptanceError, match="limit"):
        exit_probe.write_new(tmp_path / "too-large", b"abc", 2)
    assert not (tmp_path / "too-large").exists()


@pytest.fixture
def action_observer(tmp_path, monkeypatch):
    receipt_path = tmp_path / "first-frame.json"
    receipt = {
        "protocol_version": 1,
        "stage": "first_frame",
        "run_id": "a" * 32,
        "requested_renderer": "next",
        "effective_renderer": "next",
        "ui_epoch": "owned",
        "runtime_python": sys.executable,
        "pid": 103,
        "columns": 160,
        "rows": 48,
    }
    receipt_path.write_text(json.dumps(receipt))
    probe = scenarios.RendererProbe(tmp_path, receipt_path, "a" * 32, "next", sys.executable)
    process = SimpleNamespace(pid=101, poll=Mock(return_value=None))
    observer = SimpleNamespace(
        process=process,
        fixture=SimpleNamespace(poll=Mock(return_value=None)),
        probe=probe,
        receipt=receipt,
        slave=50002,
        master=50001,
        fds=[50001, 50002],
        result={"actions": []},
        exiting=False,
        master_closed=False,
        alive=Mock(),
        write=Mock(),
    )
    monkeypatch.setattr(exit_probe.measure.os, "getpgid", lambda _pid: process.pid)
    monkeypatch.setattr(exit_probe.measure, "group_exists", lambda _pid: True)
    monkeypatch.setattr(exit_probe.measure.termios, "tcgetattr", lambda _fd: [0] * 6 + [[b"\x00"]])
    return observer


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", "stale"),
        ("effective_renderer", "legacy"),
        ("runtime_python", "/different/environment/bin/python"),
        ("ui_epoch", "replacement"),
    ],
)
def test_action_rechecks_actual_producer_receipt_before_writing(action_observer, field, value):
    observer = action_observer
    changed = {**observer.receipt, field: value}
    observer.probe.path.write_text(json.dumps(changed))
    with pytest.raises((exit_probe.ExitAcceptanceError, exit_probe.measure.MeasurementError)):
        exit_probe.send_action(observer, "slash-exit", b"/exit\r")
    observer.write.assert_not_called()


def test_dead_app_or_failed_transport_is_never_a_submitted_exit(action_observer):
    observer = action_observer
    observer.process.poll.return_value = 0
    with pytest.raises(exit_probe.ExitAcceptanceError, match="died"):
        exit_probe.send_action(observer, "slash-exit", b"/exit\r")
    observer.write.assert_not_called()
    assert observer.result["actions"][-1]["submitted"] is False
    observer.process.poll.return_value = None
    observer.write.side_effect = OSError("controlled failed write")
    with pytest.raises(OSError, match="controlled failed write"):
        exit_probe.send_action(observer, "slash-exit", b"/exit\r")
    assert observer.result["actions"][-1]["submitted"] is False
    assert observer.result["actions"][-1]["submitted_ns"] is None


def test_hangup_is_a_real_owned_master_close_not_an_eof_label(action_observer, monkeypatch):
    closed = []
    monkeypatch.setattr(exit_probe.os, "close", closed.append)
    observer = action_observer
    result = exit_probe.send_action(observer, "master-close", None)
    assert result["submitted"] is True and result["input_hex"] is None
    assert closed == [observer.master] and observer.fds == [observer.slave]
    assert observer.master_closed
    observer.write.assert_not_called()


@pytest.fixture
def cleanup_lab(tmp_path, monkeypatch):
    root, artifacts = tmp_path / "owned", tmp_path / "evidence"
    root.mkdir()
    artifacts.mkdir()
    app = SimpleNamespace(pid=101, returncode=0)
    provider = SimpleNamespace(pid=201, returncode=None)
    groups = {provider.pid}
    for process in (app, provider):
        process.poll = lambda proc=process: proc.returncode
    provider.terminate = Mock()

    def provider_wait(timeout):
        assert timeout == 2
        provider.returncode = -15
        groups.discard(provider.pid)
        return provider.returncode

    provider.wait = Mock(side_effect=provider_wait)

    def stop(process):
        assert root.exists()
        if process.returncode is None:
            process.returncode = -15
        groups.discard(process.pid)

    monkeypatch.setattr(exit_probe.measure, "group_exists", lambda pid: pid in groups)
    monkeypatch.setattr(exit_probe.measure, "stop_owned", stop)
    return root, artifacts, app, provider, groups


def test_cleanup_records_natural_app_retirement_before_stopping_fixture(cleanup_lab):
    root, artifacts, app, provider, _groups = cleanup_lab
    result = exit_probe.cleanup_owned(
        [("provider", provider), ("application", app)], [], root, artifacts
    )
    assert result["passed"] and result["workspace_removed"]
    application = next(row for row in result["groups"] if row["role"] == "application")
    assert application["before_returncode"] == 0 and not application["before_group_alive"]
    assert application["returncode"] == 0 and not application["group_alive"]


@pytest.mark.parametrize(
    "failure", ["app-running", "wrapper-only", "provider-dead", "sigkill", "survivor", "export"]
)
def test_cleanup_rescue_failed_provider_or_missing_export_cannot_pass(
    cleanup_lab, monkeypatch, failure
):
    root, artifacts, app, provider, groups = cleanup_lab
    if failure == "app-running":
        app.returncode = None
        groups.add(app.pid)
    elif failure == "wrapper-only":
        groups.add(app.pid)
    elif failure == "provider-dead":
        provider.returncode = 1
        groups.clear()
    elif failure == "sigkill":

        def killed(process):
            if process is provider:
                process.returncode = -9
                groups.discard(provider.pid)

        monkeypatch.setattr(exit_probe.measure, "stop_owned", killed)
    elif failure == "survivor":
        provider.wait.side_effect = subprocess.TimeoutExpired("owned provider", 2)
        monkeypatch.setattr(exit_probe.measure, "stop_owned", lambda _proc: None)
    else:
        (root / "fixture.log").symlink_to(artifacts / "absent")
    result = exit_probe.cleanup_owned(
        [("provider", provider), ("application", app)], [], root, artifacts
    )
    assert not result["passed"] and result["errors"]
    assert root.exists() and result["retained_workspace"] == str(root)


def complete_case():
    return {
        "journey": "idle-exit",
        "actions": [action()],
        "exit": retirement(),
        "errors": [],
        "terminal": restoration(),
        "cursor_visible": True,
        "cleanup": {"passed": True},
    }


@pytest.mark.parametrize("missing", ["actions", "exit", "terminal", "cursor_visible", "cleanup"])
def test_assessment_rejects_partial_evidence_even_without_an_exception(missing):
    result = complete_case()
    del result[missing]
    assert exit_probe.assess_case(result)["status"] == "failed"


def test_hangup_observation_does_not_claim_a_reusable_terminal():
    result = complete_case()
    result.update(
        journey="stream-hangup",
        stream_progress=[1, 2],
        actions=[{**action(), "kind": "master-close", "input_hex": None}],
        boundary=exit_probe.input_boundary("master-close"),
        cleanup={
            "passed": True,
            "groups": [
                {"role": "application", "before_returncode": 0, "before_group_alive": False},
            ],
        },
    )
    assert exit_probe.assess_case(result)["status"] == "observation-incomplete"
    del result["terminal"]
    assert exit_probe.assess_case(result)["status"] == "observed"
    result["boundary"]["reusable_tty_proven"] = True
    assert exit_probe.assess_case(result)["status"] == "observation-incomplete"


def test_fixed_six_cases_and_live_opt_in_do_not_expand_into_a_scenario_framework(tmp_path):
    assert set(exit_probe.CASES) == {
        "next-idle-exit",
        "next-idle-ctrl-c",
        "next-stream-ctrl-c-exit",
        "next-approval-cancel-exit",
        "next-raw-ctrl-d-exit",
        "next-stream-hangup",
    }
    runtime = tmp_path / "bin/python"
    runtime.parent.mkdir()
    runtime.write_text("synthetic; never executed")
    runtime.chmod(0o700)
    argv = [
        "--source-root",
        str(Path(exit_probe.__file__).resolve().parents[2]),
        "--runtime-python",
        str(runtime),
        "--output-dir",
        str(tmp_path / "output"),
    ]
    with pytest.raises(SystemExit) as error:
        exit_probe.main(argv)
    assert error.value.code == 2 and not (tmp_path / "output").exists()
    parsed = exit_probe.parse_args([*argv, "--run", "--case", "next-idle-exit"])
    assert parsed.cases == ("next-idle-exit",) and parsed.base.runtime_python == runtime
    with pytest.raises(SystemExit):
        exit_probe.parse_args([*argv, "--run", "--case", "unbounded-custom-case"])
    with pytest.raises(SystemExit):
        exit_probe.parse_args([*argv, "--run", "--case", "legacy-idle-exit"])


def test_recovery_waits_for_canonical_newline_and_never_repairs_terminal_modes(
    tmp_path, monkeypatch
):
    before = modes()
    before[3] = exit_probe.measure.termios.ICANON | exit_probe.measure.termios.ECHO
    observed = []
    writes = []
    observer = SimpleNamespace(
        slave=50002,
        master=50001,
        before=before,
        result={},
        pump=Mock(),
        screen=SimpleNamespace(cursor=SimpleNamespace(hidden=False)),
        artifacts=tmp_path,
        text=lambda: "canonical echo 中文",
    )

    def terminal_read(_fd):
        observed.append("tcgetattr")
        return copy.deepcopy(before)

    def select_read(readers, _writers, _errors, _timeout):
        if writes == [exit_probe.RECOVERY[:-1]]:
            return [], [], []
        assert writes == [exit_probe.RECOVERY[:-1], b"\n"]
        return readers, [], []

    monkeypatch.setattr(exit_probe.measure.termios, "tcgetattr", terminal_read)
    monkeypatch.setattr(
        exit_probe.measure.termios, "tcsetattr", lambda *_: pytest.fail("must not repair modes")
    )
    monkeypatch.setattr(
        exit_probe.os, "write", lambda _fd, data: (writes.append(data), len(data))[1]
    )
    monkeypatch.setattr(exit_probe.select, "select", select_read)
    monkeypatch.setattr(exit_probe.os, "read", lambda _fd, _size: exit_probe.RECOVERY)
    exit_probe.recover_terminal(observer)
    assert writes == [exit_probe.RECOVERY[:-1], b"\n"]
    assert observed == ["tcgetattr", "tcgetattr"]
    assert observer.result["terminal"]["canonical_blocked_before_newline"]
    assert observer.result["terminal"]["passed"]


@pytest.fixture
def fake_lifetime(tmp_path, monkeypatch):
    """Drive the real sidecar context with only fake PIDs, descriptors and frames."""
    failure = [None]
    children, groups, commands, closed = [], set(), [], []
    root = tmp_path / "workspace"
    for name in ("home", "repo", "cache", "config", "data", "tmp"):
        (root / name).mkdir(parents=True)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    base = exit_probe.measure.Options(
        Path(exit_probe.__file__).resolve().parents[2],
        Path("/selected/runtime/bin/python"),
        artifacts,
        2,
        1,
    )

    def spawn(command, **kwargs):
        role = (
            "setup"
            if "_prepare_approval_fixture" in " ".join(command)
            else "app"
            if "source routing mismatch" in " ".join(command)
            else "provider"
        )
        if failure[0] == f"{role}-spawn":
            raise RuntimeError(f"specific {role}-spawn failure")
        process = SimpleNamespace(pid=100 + len(children), returncode=None, role=role)
        process.poll = lambda: process.returncode
        process.terminate = Mock()

        def wait(timeout):
            assert timeout == (2 if role == "provider" else 10)
            process.returncode = -15 if role == "provider" else 0
            groups.discard(process.pid)
            return 0

        process.wait = wait
        children.append(process)
        groups.add(process.pid)
        commands.append((command, kwargs))
        return process

    def openpty():
        if failure[0] == "pty":
            raise RuntimeError("specific pty failure")
        return 50001, 50002

    def stop(process):
        if process.returncode is None:
            process.returncode = -15
        groups.discard(process.pid)

    real_close = os.close

    def close(fd):
        if fd in (50001, 50002):
            closed.append(fd)
        else:
            real_close(fd)

    class Observer:
        def __init__(self, master, process, provider, raw, _pyte):
            self.master, self.process, self.fixture, self.raw = master, process, provider, raw
            self.overhead = {}

        def wait_for(self, predicate, _timeout, _description):
            if failure[0] == "receipt":
                raise RuntimeError("specific receipt failure")
            assert predicate()

        def operational_ready(self):
            return True

        def composer(self, *_args, **_kwargs):
            return True

        def text(self):
            return "synthetic ready frame"

        def alive(self):
            pytest.fail("exit_session must not reapply the benchmark keep-alive postcondition")

    monkeypatch.setattr(exit_probe.measure, "fresh_workspace", lambda: root)
    monkeypatch.setattr(exit_probe.subprocess, "Popen", spawn)
    monkeypatch.setattr(exit_probe.measure.pty, "openpty", openpty)
    monkeypatch.setattr(exit_probe.measure, "stop_owned", stop)
    monkeypatch.setattr(exit_probe.measure, "group_exists", lambda pid: pid in groups)
    monkeypatch.setattr(
        exit_probe.measure, "loopback_ready", lambda _path: "http://127.0.0.1:10001/v1"
    )
    monkeypatch.setattr(
        exit_probe.measure, "checked_receipt", lambda *_args: {"pid": 999, "run_id": "fresh"}
    )
    monkeypatch.setattr(
        exit_probe.measure, "retain_receipt", lambda _p, r, path: path.write_text(json.dumps(r))
    )
    monkeypatch.setattr(exit_probe.measure.fcntl, "ioctl", lambda *_args: None)
    monkeypatch.setattr(exit_probe.measure.termios, "tcgetattr", lambda _fd: modes())
    monkeypatch.setattr(exit_probe.os, "set_blocking", lambda *_args: None)
    monkeypatch.setattr(exit_probe.os, "close", close)
    monkeypatch.setattr(exit_probe, "ExitObserver", Observer)
    return SimpleNamespace(
        failure=failure,
        children=children,
        groups=groups,
        commands=commands,
        closed=closed,
        root=root,
        artifacts=artifacts,
        base=base,
    )


@pytest.mark.parametrize("approval", [False, True])
def test_exit_lifetime_preserves_selected_runtime_and_deliberately_allows_app_exit(
    fake_lifetime, approval, monkeypatch
):
    lab = fake_lifetime
    result = {"journey": "approval-cancel-exit" if approval else "idle-exit", "actions": []}
    with exit_probe.exit_session(
        lab.base,
        "/existing/uv",
        {"prefix": "/selected/runtime"},
        None,
        lab.artifacts,
        result,
    ) as observer:
        assert observer.slave == 50002
        assert observer.before == modes()
        if approval:
            prepare_retiring_approval(lab, observer, result, monkeypatch)
        else:
            observer.process.returncode = 0
            lab.groups.discard(observer.process.pid)
    assert result["cleanup"]["passed"] and not lab.groups and not lab.root.exists()
    assert lab.closed == [50001, 50002]
    for command, launch in lab.commands:
        assert command[0:2] == ["/existing/uv", "run"]
        assert command[command.index("--python") + 1] == "/selected/runtime/bin/python"
        assert "--offline" in command and "--no-env-file" in command
        assert launch["start_new_session"] is True
        assert launch["env"]["HOME"] == str(lab.root / "home")
        assert launch["env"]["UV_PROJECT_ENVIRONMENT"] == "/selected/runtime"
        assert launch["env"]["PYTHONPATH"] == str(lab.base.source_root)
        assert launch["env"]["KODER_NO_UPDATE_CHECK"] == "1"
    if approval:
        assert "_prepare_approval_fixture" in " ".join(lab.commands[0][0])
    assert "first_frame" in result


@pytest.mark.parametrize("failure", ["provider-spawn", "pty", "app-spawn", "receipt", "body"])
def test_partial_startup_and_body_errors_still_join_every_registered_owner(fake_lifetime, failure):
    lab = fake_lifetime
    lab.failure[0] = failure
    result = {"journey": "idle-exit", "actions": []}
    with pytest.raises(RuntimeError, match=f"specific {failure} failure"):
        with exit_probe.exit_session(
            lab.base,
            "/existing/uv",
            {"prefix": "/selected/runtime"},
            None,
            lab.artifacts,
            result,
        ):
            raise RuntimeError("specific body failure")
    assert not lab.groups and all(proc.poll() is not None for proc in lab.children)
    assert result["cleanup"]["passed"] is (failure not in ("receipt", "body"))
    if failure in ("app-spawn", "receipt", "body"):
        assert lab.closed == [50001, 50002]


@pytest.mark.parametrize("condition", ["eio", "zero-read", "bad-fd"])
def test_exit_drain_distinguishes_master_closure_without_swallowing_other_errors(
    tmp_path,
    monkeypatch,
    condition,
):
    observer = exit_probe.ExitObserver.__new__(exit_probe.ExitObserver)
    observer.root, observer.master = tmp_path, 50001
    observer.exiting, observer.master_closed = True, False
    observer.fixture = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(exit_probe.select, "select", lambda *_args: ([50001], [], []))

    def read(*_args):
        if condition == "zero-read":
            return b""
        raise OSError(
            exit_probe.errno.EIO if condition == "eio" else exit_probe.errno.EBADF, condition
        )

    monkeypatch.setattr(exit_probe.os, "read", read)
    if condition == "bad-fd":
        with pytest.raises(OSError) as error:
            observer.pump()
        assert error.value.errno == exit_probe.errno.EBADF
    else:
        assert observer.pump() is False
        assert observer.read_end == (
            "master-EIO" if condition == "eio" else "master-zero-byte-read"
        )


def test_exit_drain_does_not_relax_premature_death_before_the_registered_action(tmp_path):
    observer = exit_probe.ExitObserver.__new__(exit_probe.ExitObserver)
    observer.root = tmp_path
    observer.process = SimpleNamespace(poll=lambda: 0)
    observer.fixture = SimpleNamespace(poll=lambda: None)
    with pytest.raises(exit_probe.measure.MeasurementError, match="exited"):
        observer.pump()


def test_exited_wrapper_with_a_surviving_group_times_out_before_cleanup(monkeypatch):
    clock = [0.0]
    observer = SimpleNamespace(
        process=SimpleNamespace(pid=101, poll=lambda: 0),
        result={"actions": [action()]},
        pump=lambda: clock.__setitem__(0, clock[0] + 1),
    )
    monkeypatch.setattr(exit_probe.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(exit_probe.time, "monotonic_ns", lambda: int(clock[0] * 1_000_000_000))
    monkeypatch.setattr(exit_probe.measure, "group_exists", lambda _pid: True)
    with pytest.raises(exit_probe.ExitAcceptanceError, match="before forced cleanup"):
        exit_probe.observe_exit(observer)
    assert observer.result["exit"]["group_alive"] is True
    assert observer.result["exit"]["before_cleanup"] is True


def test_provider_receives_one_wrapper_shutdown_before_group_verification(cleanup_lab, monkeypatch):
    root, artifacts, app, provider, groups = cleanup_lab

    def verify_group(process):
        if process is provider:
            assert process.poll() is not None, "do not signal uv and its child together"
            assert process.pid not in groups

    monkeypatch.setattr(exit_probe.measure, "stop_owned", verify_group)
    result = exit_probe.cleanup_owned(
        [("provider", provider), ("application", app)], [], root, artifacts
    )
    assert result["passed"]
    provider.terminate.assert_called_once_with()
    provider.wait.assert_called_once_with(timeout=2)
    record = next(row for row in result["groups"] if row["role"] == "provider")
    assert record["shutdown"] == "wrapper-SIGTERM"


def test_failed_case_retains_exact_permission_error_trace_without_reclassifying_it(
    tmp_path,
    monkeypatch,
):
    @contextmanager
    def denied(*_args):
        raise PermissionError("controlled observation denial")
        yield  # pragma: no cover

    monkeypatch.setattr(exit_probe, "exit_session", denied)
    base = exit_probe.measure.Options(tmp_path, tmp_path / "runtime/bin/python", tmp_path)
    result = exit_probe.run_case(base, None, None, None, tmp_path, "next-idle-ctrl-c")
    assert any("controlled observation denial" in error for error in result["errors"])
    assert result["status"] == "failed"
    assert "PermissionError: controlled observation denial" in result["error_traceback"]
    assert "denied" in result["error_traceback"]


def test_provider_wrapper_exit_cannot_hide_a_group_that_needed_rescue(cleanup_lab):
    root, artifacts, app, provider, _groups = cleanup_lab

    def wait(timeout):
        assert timeout == 2
        provider.returncode = 0  # Its child group deliberately remains present.
        return 0

    provider.wait.side_effect = wait
    result = exit_probe.cleanup_owned(
        [("provider", provider), ("application", app)], [], root, artifacts
    )
    assert not result["passed"] and root.exists()
    record = next(row for row in result["groups"] if row["role"] == "provider")
    assert record["group_after_wrapper_join"] is True
    assert record["group_alive"] is False  # Rescue is cleanup, not acceptance.


def test_requesting_full_matrix_is_not_evidence_all_cases_ran(tmp_path, monkeypatch):
    base = exit_probe.measure.Options(tmp_path, tmp_path / "python", tmp_path / "output")
    monkeypatch.setattr(exit_probe, "HELPERS", ())
    monkeypatch.setattr(exit_probe, "fingerprint", lambda _root: {"unchanged": True})
    monkeypatch.setattr(exit_probe.shutil, "which", lambda _name: "/existing/uv")
    monkeypatch.setattr(
        exit_probe.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout="a965b78\n")
    )
    monkeypatch.setattr(exit_probe.measure, "runtime_metadata", lambda *_a: {"prefix": "/selected"})
    monkeypatch.setattr(
        exit_probe.measure, "load_pyte", lambda: SimpleNamespace(__file__="/cached/pyte.py")
    )
    monkeypatch.setattr(exit_probe.importlib.metadata, "version", lambda _name: "synthetic")
    monkeypatch.setattr(
        exit_probe,
        "run_case",
        lambda *_a: {"status": "failed", "cleanup": {"passed": False}},
    )
    code, path = exit_probe._run(exit_probe.Options(base))
    report = json.loads(path.read_text())
    assert code == 1 and len(report["cases"]) == 1
    assert report["full_case_matrix"] is False
    assert report["unrun_cases"] == list(exit_probe.CASES)[1:]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_round1_first_signal_in_last_capture_cannot_skip_owned_cleanup(
    fake_lifetime, monkeypatch, signum
):
    lab = fake_lifetime
    result = {"journey": "idle-exit", "actions": []}
    original_capture = exit_probe.capture

    def capture(observer, name):
        if name == "last-observed":
            signal.getsignal(signum)(signum, None)  # Call the handler; never send an OS signal.
        return original_capture(observer, name)

    monkeypatch.setattr(exit_probe, "capture", capture)
    with exit_probe.cancellation_scope(), pytest.raises(KeyboardInterrupt):
        with exit_probe.exit_session(
            lab.base, "/existing/uv", {"prefix": "/selected/runtime"}, None, lab.artifacts, result
        ) as observer:
            observer.process.returncode = 0
            lab.groups.discard(observer.process.pid)
    assert not lab.groups
    assert all(process.poll() is not None for process in lab.children)
    assert lab.closed == [50001, 50002]
    assert observer.raw.handle.closed
    assert all(
        launch["stderr"].closed
        for _command, launch in lab.commands
        if hasattr(launch["stderr"], "closed")
    )
    assert "cleanup" in result


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_round1_first_signal_in_provider_wait_still_stops_and_joins_it(
    cleanup_lab, monkeypatch, signum
):
    root, artifacts, app, provider, groups = cleanup_lab
    old_wait, old_stop = provider.wait.side_effect, exit_probe.measure.stop_owned
    stopped = []

    def wait(timeout):
        signal.getsignal(signum)(signum, None)
        return old_wait(timeout)

    def stop(process):
        stopped.append(process.pid)
        old_stop(process)

    provider.wait.side_effect = wait
    monkeypatch.setattr(exit_probe.measure, "stop_owned", stop)
    with exit_probe.cancellation_scope(), pytest.raises(KeyboardInterrupt):
        exit_probe.cleanup_owned(
            [("provider", provider), ("application", app)], [], root, artifacts
        )
    assert stopped == [app.pid, provider.pid]
    assert not groups and provider.poll() is not None


def test_round1_injected_provider_wait_interrupt_propagates_only_after_join(
    cleanup_lab, monkeypatch
):
    root, artifacts, app, provider, groups = cleanup_lab
    interruption = KeyboardInterrupt("provider wait interrupted")
    provider.wait.side_effect = interruption
    stopped = []
    old_stop = exit_probe.measure.stop_owned

    def stop(process):
        stopped.append(process.pid)
        old_stop(process)

    monkeypatch.setattr(exit_probe.measure, "stop_owned", stop)
    with pytest.raises(KeyboardInterrupt) as raised:
        exit_probe.cleanup_owned(
            [("provider", provider), ("application", app)], [], root, artifacts
        )
    assert raised.value is interruption
    assert stopped == [app.pid, provider.pid]
    assert not groups and provider.poll() is not None


def test_round1_interrupted_stop_is_finished_before_cancel_propagates(cleanup_lab, monkeypatch):
    root, artifacts, app, provider, groups = cleanup_lab
    old_stop = exit_probe.measure.stop_owned
    attempts = []
    interruption = KeyboardInterrupt("owned join interrupted")

    def stop(process):
        attempts.append(process.pid)
        if process is provider and attempts.count(provider.pid) == 1:
            raise interruption
        old_stop(process)

    monkeypatch.setattr(exit_probe.measure, "stop_owned", stop)
    with pytest.raises(KeyboardInterrupt) as raised:
        exit_probe.cleanup_owned(
            [("provider", provider), ("application", app)], [], root, artifacts
        )
    assert raised.value is interruption
    assert attempts == [app.pid, provider.pid, provider.pid]
    assert not groups


def prepare_retiring_approval(lab, observer, result, monkeypatch, mutate=lambda _root: None):
    """Seed private file evidence, then mutate it only after the fake app retires."""
    (lab.root / "home/.koder").mkdir()
    (lab.root / "home/.koder/settings.json").write_text('{"hooks": {}}\n')
    (lab.root / "repo/approval-interrupt.txt").write_bytes(fixture._approval_seed("interrupt"))
    settings = scenarios._approval_settings_snapshot(home=lab.root / "home", repo=lab.root / "repo")
    (lab.root / "repo/approval-settings-before.json").write_text(json.dumps(settings))
    monkeypatch.setattr(scenarios, "_approval_pid_alive", lambda _pid: False)
    seed_approval(lab.root, settled=True)
    result["approval_settled"] = exit_probe.approval_evidence(lab.root, settled=True)
    original_wait = observer.fixture.wait

    def wait(timeout):
        assert observer.process.poll() == 0 and observer.process.pid not in lab.groups
        original_wait(timeout)
        observer.fixture.returncode = 0
        with (lab.root / "fixture.log").open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "marker": "approval-provider-closed",
                        "pid": observer.fixture.pid,
                        "requests": 0,
                        "handlers": 0,
                    }
                )
                + "\n"
            )
        mutate(lab.root)
        return 0

    observer.fixture.wait = wait
    observer.process.returncode = 0
    lab.groups.discard(observer.process.pid)


def test_round1_approval_is_revalidated_after_retirement_with_final_settings_snapshot(
    fake_lifetime, monkeypatch
):
    lab = fake_lifetime
    result = {"journey": "approval-cancel-exit", "actions": []}
    with exit_probe.exit_session(
        lab.base, "/existing/uv", {"prefix": "/selected/runtime"}, None, lab.artifacts, result
    ) as observer:
        prepare_retiring_approval(lab, observer, result, monkeypatch)
    assert result["cleanup"]["passed"]
    assert result["cleanup"]["approval_final"]["passed"]
    snapshot = json.loads((lab.artifacts / "approval-final-settings.json").read_text())
    assert snapshot["settings"] == result["approval_settled"]["settings"]
    assert snapshot["application_retired"] is True
    assert not lab.root.exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "append-target",
        "delete-target",
        "append-hook",
        "delete-hook",
        "delete-baseline",
        "delete-provider-log",
        "delete-user-settings",
        "saved-rule",
        "project-settings",
        "local-settings",
        "rewrite-baseline-and-settings",
    ],
)
def test_round1_post_exit_approval_changes_fail_and_retain_workspace(
    fake_lifetime, monkeypatch, mutation
):
    lab = fake_lifetime
    result = {"journey": "approval-cancel-exit", "actions": []}

    def mutate(root):
        if mutation == "append-target":
            with (root / "repo/approval-interrupt.txt").open("ab") as handle:
                handle.write(b"APPROVAL_INTERRUPT\n")
        elif mutation == "append-hook":
            path = root / "repo/approval-hooks.jsonl"
            with path.open("a") as handle:
                handle.write(path.read_text().splitlines()[-1] + "\n")
        elif mutation.startswith("delete-"):
            target = {
                "delete-target": "repo/approval-interrupt.txt",
                "delete-hook": "repo/approval-hooks.jsonl",
                "delete-baseline": "repo/approval-settings-before.json",
                "delete-provider-log": "fixture.log",
                "delete-user-settings": "home/.koder/settings.json",
            }[mutation]
            (root / target).unlink()
        else:
            target = {
                "saved-rule": "home/.koder/permissions.json",
                "project-settings": "repo/.koder/settings.json",
                "local-settings": "repo/.koder/settings.local.json",
                "rewrite-baseline-and-settings": "home/.koder/settings.json",
            }[mutation]
            path = root / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"allow": ["run_shell"]}\n')
            if mutation == "rewrite-baseline-and-settings":
                changed = scenarios._approval_settings_snapshot(
                    home=root / "home", repo=root / "repo"
                )
                (root / "repo/approval-settings-before.json").write_text(json.dumps(changed))

    with exit_probe.exit_session(
        lab.base, "/existing/uv", {"prefix": "/selected/runtime"}, None, lab.artifacts, result
    ) as observer:
        prepare_retiring_approval(lab, observer, result, monkeypatch, mutate)
    assert not result["cleanup"]["passed"]
    assert result["cleanup"]["errors"]
    assert lab.root.exists() and not lab.groups
    assert (lab.artifacts / "approval-final-settings.json").exists()


@pytest.mark.parametrize("code", [0, 1, -1, 129, 137, -9, 255])
def test_round1_hangup_exit_codes_are_observations_never_cooperative_passes(code):
    hangup = {**action(), "kind": "master-close", "input_hex": None}
    observed = {**retirement(), "returncode": code}
    with pytest.raises(exit_probe.ExitAcceptanceError):
        exit_probe.check_retirement(hangup, observed)
    result = {
        "journey": "stream-hangup",
        "actions": [hangup],
        "exit": observed,
        "errors": [],
        "stream_progress": [1, 2],
        "boundary": exit_probe.input_boundary("master-close"),
        "cleanup": {
            "passed": True,
            "groups": [
                {"role": "application", "before_returncode": code, "before_group_alive": False}
            ],
        },
    }
    assessment = exit_probe.assess_case(result)
    assert assessment["status"] == "observed"
    assert assessment["category"] == "observation-only"
    assert assessment["hangup"]["returncode"] == code
    assert assessment["hangup"]["group_retired_before_cleanup"] is True
    assert assessment["hangup"]["forced_application_cleanup"] is None
    assert assessment["hangup"]["cleanup_appeared_necessary_at_entry"] is False
    assert assessment["hangup"]["normal_exit_pass"] is False
    assert assessment["hangup"]["terminal_recovery_pass"] is False
    assert assessment["hangup"]["genuine_input_eof"] is False


def test_round1_hangup_observer_keeps_exit_one_without_a_whitelist(monkeypatch):
    observer = SimpleNamespace(
        process=SimpleNamespace(pid=101, poll=lambda: 1),
        result={"actions": [{**action(), "kind": "master-close", "input_hex": None}]},
        pump=lambda: False,
    )
    monkeypatch.setattr(exit_probe.measure, "group_exists", lambda _pid: False)
    exit_probe.observe_exit(observer)
    assert observer.result["exit"]["returncode"] == 1
    assert observer.result["exit"]["group_alive"] is False


def test_round1_group_permission_error_remains_an_unresolved_failure(monkeypatch):
    error = PermissionError(exit_probe.errno.EPERM, "group permission denied")
    calls = []
    observer = SimpleNamespace(
        process=SimpleNamespace(pid=101, poll=lambda: 0),
        result={"actions": [action()]},
        pump=lambda: False,
    )

    def denied(pid):
        calls.append(pid)
        raise error

    monkeypatch.setattr(exit_probe.measure, "group_exists", denied)
    with pytest.raises(PermissionError) as raised:
        exit_probe.observe_exit(observer)
    assert raised.value is error
    assert calls == [101]
    assert observer.result["exit"]["returncode"] == 0
    assert observer.result["exit"]["owner_reaped"] is True
    assert observer.result["exit"]["group_alive"] is None  # Refusal is not absence.


@pytest.fixture
def summary_run(tmp_path, monkeypatch):
    base = exit_probe.measure.Options(tmp_path, tmp_path / "python", tmp_path / "output")
    monkeypatch.setattr(exit_probe, "HELPERS", ())
    monkeypatch.setattr(exit_probe, "fingerprint", lambda _root: {"unchanged": True})
    monkeypatch.setattr(exit_probe.shutil, "which", lambda _name: "/existing/uv")
    monkeypatch.setattr(
        exit_probe.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout="d680daf\n")
    )
    monkeypatch.setattr(exit_probe.measure, "runtime_metadata", lambda *_a: {"prefix": "/selected"})
    monkeypatch.setattr(
        exit_probe.measure, "load_pyte", lambda: SimpleNamespace(__file__="/cached/pyte.py")
    )
    monkeypatch.setattr(exit_probe.importlib.metadata, "version", lambda _name: "synthetic")

    def run(cases=tuple(exit_probe.CASES), failed=()):
        def run_case(*arguments):
            name = arguments[-1]
            status = (
                "observed"
                if name == "next-stream-hangup"
                else "failed"
                if name in failed
                else "passed"
            )
            return {"status": status, "cleanup": {"passed": True}}

        monkeypatch.setattr(exit_probe, "run_case", run_case)
        code, path = exit_probe._run(exit_probe.Options(base, cases))
        return code, json.loads(path.read_text())

    return run


def test_round1_hangup_only_cannot_satisfy_missing_required_cases(summary_run):
    code, report = summary_run(("next-stream-hangup",))
    assert code != 0
    assert report["status"] == "observation-only"
    assert report["required_cases"]["passed"] == []
    assert report["required_cases"]["failed"] == []
    assert set(report["required_cases"]["missing"]) == set(exit_probe.REQUIRED_CASES)
    assert not report["required_cases"]["complete"]
    assert report["observations"][0]["status"] == "observed"


def test_round1_all_required_cases_can_pass_without_counting_hangup_as_a_pass(summary_run):
    code, report = summary_run()
    assert code == 0 and report["status"] == "passed-with-eof-boundary"
    assert set(report["required_cases"]["passed"]) == set(exit_probe.REQUIRED_CASES)
    assert len(report["required_cases"]["passed"]) == 5
    assert report["required_cases"]["complete"]
    assert report["observations"][0]["name"] == "next-stream-hangup"
    assert report["observations"][0]["status"] == "observed"
    assert report["genuine_eof"]["genuine_input_eof"] is False


@pytest.mark.parametrize(
    "selection", [("next-idle-exit", "next-stream-hangup"), tuple(exit_probe.CASES)]
)
def test_round1_observation_does_not_override_missing_or_failed_required_case(
    summary_run, selection
):
    failed = ("next-idle-ctrl-c",) if len(selection) > 2 else ()
    code, report = summary_run(selection, failed)
    assert code == 1
    assert not report["required_cases"]["complete"]
    assert report["required_cases"]["failed"] == list(failed)
    if not failed:
        assert len(report["required_cases"]["missing"]) == 4
        assert report["status"] == "incomplete"
    else:
        assert report["status"] == "failed"
    assert report["observations"][0]["status"] == "observed"


def test_round1_forced_hangup_cleanup_is_preserved_without_a_normal_pass():
    result = {
        "journey": "stream-hangup",
        "errors": ["application did not retire"],
        "actions": [{**action(), "kind": "master-close", "input_hex": None}],
        "exit": {**retirement(), "returncode": None, "group_alive": True},
        "stream_progress": [1, 2],
        "boundary": exit_probe.input_boundary("master-close"),
        "cleanup": {
            "passed": False,
            "groups": [
                {
                    "role": "application",
                    "before_returncode": None,
                    "before_group_alive": True,
                    "returncode": -9,
                    "group_alive": False,
                }
            ],
        },
    }
    assessment = exit_probe.assess_case(result)
    assert assessment["status"] == "observation-incomplete"
    assert assessment["hangup"]["returncode"] is None  # Never substitute cleanup's -9.
    assert assessment["hangup"]["forced_application_cleanup"] is None
    assert assessment["hangup"]["cleanup_appeared_necessary_at_entry"] is True
    assert assessment["hangup"]["normal_exit_pass"] is False


def test_round1_partial_hangup_keeps_known_group_state_without_inventing_an_exit():
    result = {
        "journey": "stream-hangup",
        "errors": ["exit not observed"],
        "actions": [{**action(), "kind": "master-close", "input_hex": None}],
        "exit": {**retirement(), "returncode": None, "group_alive": True},
        "stream_progress": [1, 2],
        "cleanup": {"passed": False, "groups": []},
    }
    assessment = exit_probe.assess_case(result)
    assert assessment["status"] == "observation-incomplete"
    assert assessment["hangup"]["returncode"] is None
    assert assessment["hangup"]["group_retired_before_cleanup"] is False
    assert assessment["hangup"]["forced_application_cleanup"] is None


def test_round1_deferred_cleanup_restores_handlers_and_preserves_first_signal():
    original = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    cancellation = exit_probe.CleanupCancellation()
    with pytest.raises(KeyboardInterrupt) as raised:
        with exit_probe.cancellation_scope(), cancellation.deferred():
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert raised.value is cancellation.error
    assert f"signal {signal.SIGINT}" in str(raised.value)
    assert {sig: signal.getsignal(sig) for sig in original} == original


def test_round1_secondary_cleanup_error_does_not_lose_pending_cancellation():
    cancellation = exit_probe.CleanupCancellation()
    interrupted = KeyboardInterrupt("first cancellation")
    secondary = RuntimeError("secondary cleanup diagnostic")
    finished = []
    with pytest.raises(KeyboardInterrupt) as raised:
        with cancellation.deferred():
            cancellation.remember(interrupted)
            try:
                raise secondary
            finally:
                finished.append("owned join completed")
    assert raised.value is interrupted
    assert raised.value.__context__ is secondary
    assert finished == ["owned join completed"]


def test_round1_cleanup_finish_never_retries_a_permission_failure():
    cancellation = exit_probe.CleanupCancellation()
    failure = PermissionError(exit_probe.errno.EPERM, "still denied")
    operation = Mock(side_effect=failure)
    with pytest.raises(PermissionError) as raised:
        cancellation.finish(operation)
    assert raised.value is failure
    operation.assert_called_once_with()
    assert cancellation.error is None


def test_round2_first_signal_before_cleanup_context_entry_cannot_skip_join(
    fake_lifetime, monkeypatch
):
    lab = fake_lifetime
    result = {"journey": "idle-exit", "actions": []}
    original = exit_probe.CleanupCancellation.deferred
    fired = False

    @contextmanager
    def entry(self):
        nonlocal fired
        if not fired:
            fired = True
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        with original(self):
            yield

    monkeypatch.setattr(exit_probe.CleanupCancellation, "deferred", entry)
    with exit_probe.cancellation_scope(), pytest.raises(KeyboardInterrupt):
        with exit_probe.exit_session(
            lab.base, "/existing/uv", {"prefix": "/selected/runtime"}, None, lab.artifacts, result
        ) as observer:
            observer.process.returncode = 0
            lab.groups.discard(observer.process.pid)
    assert fired and not lab.groups
    assert lab.closed == [50001, 50002]
    assert observer.raw.handle.closed
    assert result["cleanup"]["interrupted"] is True


def test_round2_handler_install_interrupt_never_abandons_owned_resources(
    fake_lifetime, monkeypatch
):
    lab = fake_lifetime
    result = {"journey": "idle-exit", "actions": []}
    original = signal.signal
    fired = False

    def install(signum, handler):
        nonlocal fired
        previous = original(signum, handler)
        if signum == signal.SIGINT and lab.groups and not fired:
            fired = True
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return previous

    with exit_probe.cancellation_scope():
        monkeypatch.setattr(signal, "signal", install)
        try:
            with exit_probe.exit_session(
                lab.base,
                "/existing/uv",
                {"prefix": "/selected/runtime"},
                None,
                lab.artifacts,
                result,
            ) as observer:
                observer.process.returncode = 0
                lab.groups.discard(observer.process.pid)
        except KeyboardInterrupt:
            pass
        assert not lab.groups
        assert lab.closed == [50001, 50002]
        assert observer.raw.handle.closed


def test_round2_hangup_does_not_infer_force_when_app_retires_between_checks(
    cleanup_lab, monkeypatch
):
    root, artifacts, app, provider, groups = cleanup_lab
    app.returncode = None
    groups.add(app.pid)
    original_stop = exit_probe.measure.stop_owned

    def stop(process):
        if process is app:
            # The child finishes before the helper's own fresh state check.
            app.returncode = 0
            groups.discard(app.pid)
        original_stop(process)

    monkeypatch.setattr(exit_probe.measure, "stop_owned", stop)
    cleanup = exit_probe.cleanup_owned(
        [("provider", provider), ("application", app)],
        [],
        root,
        artifacts,
        observation_only=True,
    )
    result = {
        "journey": "stream-hangup",
        "errors": [],
        "actions": [{**action(), "kind": "master-close", "input_hex": None}],
        "exit": {**retirement(), "returncode": 0},
        "stream_progress": [1, 2],
        "boundary": exit_probe.input_boundary("master-close"),
        "cleanup": cleanup,
    }
    observation = exit_probe.assess_case(result)["hangup"]
    assert observation["forced_application_cleanup"] is None
    assert observation["cleanup_appeared_necessary_at_entry"] is True
    application = next(row for row in cleanup["groups"] if row["role"] == "application")
    assert application["stop_attempted"] is True
    assert application["stop_completed"] is True


def test_round2_source_snapshots_are_text_files_with_exact_manifest(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "snapshot"
    source.mkdir()
    target.mkdir()
    body = b"# immutable source\nanswer = 42\n"
    (source / "probe.py").write_bytes(body)
    monkeypatch.setattr(exit_probe, "HELPERS", ("probe.py",))
    manifest = exit_probe.snapshot_sources(source, target)
    assert manifest["probe.py"]["file"] == "probe.py.txt"
    assert (target / manifest["probe.py"]["file"]).read_bytes() == body
    assert manifest["probe.py"]["sha256"] == exit_probe.hashlib.sha256(body).hexdigest()
    assert not list(target.rglob("*.py"))
    assert json.loads((target / "manifest.json").read_text()) == manifest


def test_round2_signals_are_recorded_and_raised_at_owned_checkpoints():
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with exit_probe.cancellation_scope():
        handler = signal.getsignal(signal.SIGTERM)
        with exit_probe.cancellation_scope():
            assert signal.getsignal(signal.SIGTERM) is handler
            handler(signal.SIGTERM, None)
            with pytest.raises(KeyboardInterrupt, match="joining owned cleanup"):
                exit_probe.check_controller_cancellation()
    assert {sig: signal.getsignal(sig) for sig in previous} == previous
    exit_probe.check_controller_cancellation()  # Retired scope leaves no pending cancellation.


def test_round2_signal_during_workspace_creation_starts_no_child(fake_lifetime, monkeypatch):
    lab = fake_lifetime
    original = exit_probe.measure.fresh_workspace
    result = {"journey": "idle-exit", "actions": []}

    def workspace():
        root = original()
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return root

    monkeypatch.setattr(exit_probe.measure, "fresh_workspace", workspace)
    with pytest.raises(KeyboardInterrupt):
        with exit_probe.exit_session(
            lab.base, "/existing/uv", {"prefix": "/selected/runtime"}, None, lab.artifacts, result
        ):
            pytest.fail("cancelled preparation must not yield an application")
    assert not lab.children and not lab.groups and not lab.root.exists()
    assert result["cleanup"]["interrupted"] is True


def _retirement_observer(monkeypatch, returns):
    clock = [0.0]
    state = {"reaped": False}
    values = iter(returns)

    def poll():
        value = next(values)
        state["reaped"] = value is not None
        return value

    observer = SimpleNamespace(
        process=SimpleNamespace(pid=101, poll=poll),
        result={"actions": [action()]},
        pump=lambda: clock.__setitem__(0, clock[0] + 0.01),
    )
    monkeypatch.setattr(exit_probe.time, "monotonic", lambda: clock[0])
    return observer, state, clock


def test_reaping_precedes_first_group_extinction_query(monkeypatch):
    observer, state, _clock = _retirement_observer(monkeypatch, [None, None, 0])

    def group_exists(_pid):
        if not state["reaped"]:
            raise PermissionError("unreaped zombie group")
        return False

    query = Mock(side_effect=group_exists)
    monkeypatch.setattr(exit_probe.measure, "group_exists", query)
    exit_probe.observe_exit(observer)
    query.assert_called_once_with(101)
    assert observer.result["exit"]["owner_reaped"] is True
    assert observer.result["exit"]["group_alive"] is False


def test_stalled_owner_keeps_original_deadline_without_group_queries(monkeypatch):
    observer, _state, clock = _retirement_observer(monkeypatch, [None] * 2000)
    query = Mock(side_effect=AssertionError("must reap before probing group"))
    monkeypatch.setattr(exit_probe.measure, "group_exists", query)
    with pytest.raises(exit_probe.ExitAcceptanceError, match="did not retire"):
        exit_probe.observe_exit(observer)
    query.assert_not_called()
    assert clock[0] == pytest.approx(exit_probe.EXIT_SECONDS, abs=0.011)
    assert observer.result["exit"]["owner_reaped"] is False
    assert observer.result["exit"]["group_alive"] is None


@pytest.mark.parametrize("error_number", [exit_probe.errno.EPERM, exit_probe.errno.EIO])
def test_post_reap_group_errors_still_fail_once_with_current_owner_state(monkeypatch, error_number):
    observer, _state, _clock = _retirement_observer(monkeypatch, [0])
    error = OSError(error_number, "group query rejected")
    query = Mock(side_effect=error)
    monkeypatch.setattr(exit_probe.measure, "group_exists", query)
    with pytest.raises(OSError) as caught:
        exit_probe.observe_exit(observer)
    assert caught.value is error
    query.assert_called_once_with(101)
    assert observer.result["exit"]["returncode"] == 0
    assert observer.result["exit"]["owner_reaped"] is True
    assert observer.result["exit"]["group_alive"] is None


def test_reaped_owner_does_not_imply_remaining_group_is_gone(monkeypatch):
    observer, _state, _clock = _retirement_observer(monkeypatch, [0, 0])
    query = Mock(side_effect=[True, False])
    monkeypatch.setattr(exit_probe.measure, "group_exists", query)
    exit_probe.observe_exit(observer)
    assert query.call_count == 2
    assert observer.result["exit"]["group_alive"] is False


def test_round1_missing_pre_exit_approval_checkpoint_cannot_disable_final_validation(
    fake_lifetime, monkeypatch
):
    lab = fake_lifetime
    result = {"journey": "approval-cancel-exit", "actions": []}
    with exit_probe.exit_session(
        lab.base, "/existing/uv", {"prefix": "/selected/runtime"}, None, lab.artifacts, result
    ) as observer:
        prepare_retiring_approval(lab, observer, result, monkeypatch)
        del result["approval_settled"]
    assert result["cleanup"]["passed"] is False
    assert any("missing pre-exit approval" in error for error in result["cleanup"]["errors"])
    assert lab.root.exists() and not lab.groups


def test_round1_normal_cleanup_keeps_its_existing_sigkill_failure(cleanup_lab):
    root, artifacts, app, provider, _groups = cleanup_lab
    app.returncode = -signal.SIGKILL
    result = exit_probe.cleanup_owned(
        [("provider", provider), ("application", app)], [], root, artifacts
    )
    assert result["passed"] is False
    assert any("SIGKILL" in error for error in result["errors"])


def test_round1_hangup_cleanup_does_not_infer_our_force_from_a_prior_exit_code(cleanup_lab):
    root, artifacts, app, provider, _groups = cleanup_lab
    app.returncode = -signal.SIGKILL
    result = exit_probe.cleanup_owned(
        [("provider", provider), ("application", app)],
        [],
        root,
        artifacts,
        observation_only=True,
    )
    assert result["passed"] is True  # Resource cleanup only, not normal-exit acceptance.
    application = next(group for group in result["groups"] if group["role"] == "application")
    assert application["before_returncode"] == -signal.SIGKILL
    assert application["before_group_alive"] is False


def _ladder_observer(text, poll=lambda: None):
    def wait_for(predicate, timeout, description):
        assert timeout < 2.0, "the hint must be observed inside the 2 s exit window"
        if not predicate():
            raise exit_probe.measure.MeasurementError(f"timed out waiting for {description}")

    return SimpleNamespace(text=lambda: text, wait_for=wait_for, process=SimpleNamespace(poll=poll))


def test_idle_ctrl_c_follows_the_two_press_exit_ladder(monkeypatch):
    sent, exits = [], []
    monkeypatch.setattr(exit_probe, "send_action", lambda _o, kind, data: sent.append((kind, data)))
    monkeypatch.setattr(exit_probe, "observe_exit", lambda observer: exits.append(observer))
    observer = _ladder_observer(f"› \n {exit_probe.CTRL_C_AGAIN_HINT}")
    exit_probe.idle_ctrl_c_exit(observer)
    assert sent == [("ctrl-c-arm", b"\x03"), ("ctrl-c", b"\x03")]
    assert exits == [observer]


def test_next_idle_ctrl_c_requires_the_exit_hint_before_the_second_press(monkeypatch):
    sent = []
    monkeypatch.setattr(exit_probe, "send_action", lambda _o, kind, data: sent.append(kind))
    monkeypatch.setattr(exit_probe, "observe_exit", lambda _observer: None)
    with pytest.raises(exit_probe.measure.MeasurementError, match="exit hint"):
        exit_probe.idle_ctrl_c_exit(_ladder_observer("› "))
    assert sent == ["ctrl-c-arm"]


def test_next_idle_ctrl_c_first_press_must_not_exit(monkeypatch):
    monkeypatch.setattr(exit_probe, "send_action", lambda *_args: None)
    observer = _ladder_observer(exit_probe.CTRL_C_AGAIN_HINT, poll=lambda: 0)
    with pytest.raises(exit_probe.ExitAcceptanceError, match="first Ctrl"):
        exit_probe.idle_ctrl_c_exit(observer)


def test_stream_ctrl_c_accepts_the_interrupted_notice(monkeypatch):
    notice = "■ Interrupted · tell Koder what to do differently"
    sent, exits = [], []
    monkeypatch.setattr(exit_probe, "send_action", lambda _o, kind, data: sent.append(kind))
    monkeypatch.setattr(exit_probe, "capture", lambda *_args: None)
    monkeypatch.setattr(exit_probe, "observe_exit", lambda observer: exits.append(observer))
    observer = SimpleNamespace(
        result={},
        pump=lambda: None,
        text=lambda: f"streaming fixture long line 002\n{notice}\n› ",
        process=SimpleNamespace(poll=lambda: None),
        operational_ready=lambda: True,
        composer=lambda *_args, **_kwargs: True,
    )
    exit_probe.cancel_stream_and_exit(observer)
    assert sent == ["ctrl-c", "slash-exit"]
    assert observer.result["stream_exit_path"] == "ctrl-c-cancel-then-explicit-exit"
    assert exits == [observer]


def test_stream_ctrl_c_rejects_the_plain_scheduler_cancel_notice(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(exit_probe, "send_action", lambda *_args: None)
    monkeypatch.setattr(exit_probe.time, "monotonic", lambda: clock[0])
    observer = SimpleNamespace(
        result={},
        pump=lambda: clock.__setitem__(0, clock[0] + 1),
        text=lambda: "Operation cancelled by user\n› ",
        process=SimpleNamespace(poll=lambda: None),
        operational_ready=lambda: True,
        composer=lambda *_args, **_kwargs: True,
    )
    with pytest.raises(exit_probe.ExitAcceptanceError, match="neither exited"):
        exit_probe.cancel_stream_and_exit(observer)
