"""Synthetic P4 probe contracts; never launch the product or install pyte."""

from __future__ import annotations

import builtins
import io
import json
import os
import signal
import subprocess
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.tui_acceptance import measure


@pytest.fixture(autouse=True)
def synthetic_groups_only(monkeypatch):
    # Child PIDs in this file are synthetic; never inspect or signal real groups.
    monkeypatch.setattr(measure, "group_exists", lambda _group: False)


@pytest.fixture
def options(tmp_path):
    source = tmp_path / "source"
    for relative in ("koder_agent/cli.py", "scripts/fake_openai_chat_server.py", "pyproject.toml"):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic source\n", encoding="utf-8")
    runtime = tmp_path / "runtime/bin/python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("# synthetic executable, never run\n", encoding="utf-8")
    runtime.chmod(0o700)
    return measure.Options(source, runtime, tmp_path / "output", 2, 2)


def argv(options):
    return [
        "--source-root",
        str(options.source_root),
        "--runtime-python",
        str(options.runtime_python),
        "--output-dir",
        str(options.output_dir),
    ]


def test_required_explicit_flags_and_small_defaults(options):
    parsed = measure.parse_args(argv(options))
    assert parsed.samples == 40 and parsed.startup_runs == 5
    assert parsed.runtime_python == options.runtime_python


def test_renderer_selection_is_not_an_option(options):
    # next is the only interactive renderer; there is nothing to choose.
    with pytest.raises(SystemExit) as error:
        measure.parse_args([*argv(options), "--renderer", "next"])
    assert error.value.code == 2


@pytest.mark.parametrize("flag", ["--source-root", "--runtime-python", "--output-dir"])
def test_each_identity_and_output_flag_is_required(options, flag):
    arguments = argv(options)
    index = arguments.index(flag)
    del arguments[index : index + 2]
    with pytest.raises(SystemExit) as error:
        measure.parse_args(arguments)
    assert error.value.code == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"samples": 0},
        {"samples": 1},
        {"samples": 61},
        {"samples": True},
        {"startup_runs": 0},
        {"startup_runs": 11},
        {"startup_runs": False},
    ],
)
def test_arguments_are_bounded_without_boolean_counts(options, changes):
    with pytest.raises(ValueError):
        measure.validate_options(replace(options, **changes))


def test_missing_source_runtime_and_nondirectory_output_fail_before_any_launch(options, tmp_path):
    with pytest.raises(ValueError, match="source-root"):
        measure.validate_options(replace(options, source_root=tmp_path / "missing"))
    with pytest.raises(ValueError, match="runtime-python"):
        measure.validate_options(replace(options, runtime_python=tmp_path / "absent"))
    options.output_dir.write_text("do not replace", encoding="utf-8")
    with pytest.raises(ValueError, match="output-dir"):
        measure.validate_options(options)
    assert options.output_dir.read_text() == "do not replace"


def test_runtime_symlink_is_not_resolved_out_of_its_selected_environment(options):
    alias = options.runtime_python.with_name("python3")
    alias.symlink_to(options.runtime_python)
    changed = replace(options, runtime_python=alias)
    parsed = measure.parse_args(argv(changed))
    assert parsed.runtime_python == alias


def test_nearest_rank_percentiles_do_not_interpolate_or_fake_an_empty_distribution():
    values = list(range(1, 41))
    assert measure.percentile(values, 50) == 20
    assert measure.percentile(values, 95) == 38
    assert measure.percentile(values, 99) == 40
    assert measure.percentile([], 99) is None
    assert measure.percentile([0.0], 99) == 0


@pytest.mark.parametrize("values", [[True], [-1], [float("nan")], [float("inf")], ["1"]])
def test_invalid_observations_cannot_be_ranked_as_latencies(values):
    with pytest.raises(ValueError):
        measure.percentile(values, 95)


def test_fixed_budgets_and_separate_script_distributions(options):
    samples = {
        "warm_first_frame": [{"latency_ms": 20}, {"latency_ms": 30}],
        "idle_input": [{"kind": "ascii", "latency_ms": 5}, {"kind": "cjk", "latency_ms": 51}],
        "streaming_input": [{"kind": "ascii", "latency_ms": 10}, {"kind": "cjk", "latency_ms": 20}],
    }
    result = measure.assess(samples, options, False)
    assert result["status"] == "budget_exceeded"
    assert result["budget_checks"]["idle_input_cjk_p95"] is False
    assert result["distributions"]["idle_input_cjk"]["count"] == 1
    assert measure.BUDGETS == {
        "input_p95_ms": 50.0,
        "input_p99_ms": 100.0,
        "warm_first_frame_p95_ms": 1000.0,
    }
    samples["idle_input"][1]["latency_ms"] = 50
    assert measure.assess(samples, options, False)["budget_acceptance"]
    assert not measure.assess(samples, options, True)["budget_acceptance"]
    samples["warm_first_frame"][-1]["latency_ms"] = 1001
    assert not measure.assess(samples, options, False)["budget_checks"]["warm_first_frame_p95"]


def test_empty_failed_run_is_not_a_zero_latency_pass(options):
    result = measure.assess(
        {"warm_first_frame": [], "idle_input": [], "streaming_input": []}, options, True
    )
    assert result["status"] == "failed" and not result["budget_acceptance"]
    assert all(item["p99_ms"] is None for item in result["distributions"].values())


def test_fingerprint_includes_untracked_product_code_but_not_personal_files(options):
    first = measure.source_fingerprint(options.source_root)
    private = options.source_root / ".env"
    private.write_text("synthetic private text", encoding="utf-8")
    assert measure.source_fingerprint(options.source_root) == first
    added = options.source_root / "koder_agent/ui/new_host.py"
    added.parent.mkdir()
    added.write_text("# untracked product code\n", encoding="utf-8")
    changed = measure.source_fingerprint(options.source_root)
    assert changed["sha256"] != first["sha256"]
    assert "koder_agent/ui/new_host.py" in changed["files"]
    assert not any(".env" in path for path in changed["files"])
    assert "synthetic private text" not in json.dumps(changed)


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_fingerprint_does_not_follow_links_into_personal_files(options, tmp_path, kind):
    outside = tmp_path / "personal"
    outside.mkdir()
    secret = outside / "private.py"
    secret.write_text("synthetic private data", encoding="utf-8")
    target = options.source_root / "koder_agent/link"
    if kind == "file":
        target.with_suffix(".py").symlink_to(secret)
    else:
        target.symlink_to(outside, target_is_directory=True)
    with pytest.raises(measure.MeasurementError, match="source fingerprint"):
        measure.source_fingerprint(options.source_root)


def test_child_environment_never_borrows_controller_credentials_or_overlay(
    options, tmp_path, monkeypatch
):
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HTTPS_PROXY",
        "BASH_ENV",
        "ZDOTDIR",
        "SSL_CERT_FILE",
    ):
        monkeypatch.setenv(key, "synthetic-inherited-secret")
    monkeypatch.setenv("KODER_API_KEY", "synthetic-inherited-secret")
    monkeypatch.setenv("UV_PYTHON", "/controller/overlay/bin/python")
    monkeypatch.setenv("PYTHONPATH", "/untrusted")
    environment = measure.child_environment(options, tmp_path, "/selected/prefix", "/existing/uv")

    assert "synthetic-inherited-secret" not in json.dumps(environment)
    assert (
        not {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HTTPS_PROXY", "BASH_ENV", "ZDOTDIR"}
        & environment.keys()
    )
    assert environment["HOME"] == str(tmp_path / "home")
    assert environment["PYTHONPATH"] == str(options.source_root)
    assert environment["UV_PYTHON"] == str(options.runtime_python)
    assert environment["UV_PROJECT_ENVIRONMENT"] == "/selected/prefix"
    assert environment["PYTHON_DOTENV_DISABLED"] == "1"
    assert environment["OPENAI_AGENTS_DISABLE_TRACING"] == "1"
    assert environment["OTEL_SDK_DISABLED"] == "true"
    assert environment["UV_OFFLINE"] == "1"
    command = measure.python_command(options, "/existing/uv", "-m", "synthetic")
    assert command[:4] == ["/existing/uv", "run", "--no-project", "--no-env-file"]
    assert command[command.index("--python") + 1] == str(options.runtime_python)
    assert "--with" not in command and "install" not in command and "sync" not in command


def _receipt(probe, **overrides):
    return {
        "protocol_version": 1,
        "stage": "first_frame",
        "run_id": probe.run_id,
        "requested_renderer": probe.requested_renderer,
        "effective_renderer": probe.requested_renderer,
        "ui_epoch": "synthetic",
        "pid": 1234,
        "runtime_python": probe.runtime_python,
        "columns": measure.COLUMNS,
        "rows": measure.ROWS,
        **overrides,
    }


@pytest.fixture
def probe(options, tmp_path):
    home = tmp_path / "receipt-home"
    home.mkdir()
    return measure.RendererProbe(
        home, home / "fresh.json", "fresh-nonce", "next", str(options.runtime_python)
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_id": "stale"},
        {"effective_renderer": "legacy"},
        {"requested_renderer": "legacy"},
        {"runtime_python": "/controller/overlay/bin/python"},
        {"columns": 80},
        {"rows": 24},
        {"stage": "startup"},
        {"pid": True},
    ],
)
def test_invalid_identity_or_dimensions_are_failures_not_first_frame_samples(probe, overrides):
    probe.path.write_text(json.dumps(_receipt(probe, **overrides)), encoding="utf-8")
    with pytest.raises(measure.MeasurementError, match="first-frame"):
        measure.checked_receipt(probe)


def test_missing_partial_and_owned_receipts(probe, monkeypatch):
    assert measure.checked_receipt(probe) is None
    probe.path.write_text('{"stage":', encoding="utf-8")
    assert measure.checked_receipt(probe) is None
    receipt = _receipt(probe)
    probe.path.write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(measure.os, "getpgid", lambda _pid: 99)
    assert measure.checked_receipt(probe, SimpleNamespace(pid=99)) == receipt
    with pytest.raises(measure.MeasurementError, match="owned"):
        measure.checked_receipt(probe, SimpleNamespace(pid=100))


def test_actual_producer_receipt_bytes_are_retained_without_overwriting(probe, tmp_path):
    data = json.dumps(_receipt(probe), indent="\t").encode() + b"\n"
    probe.path.write_bytes(data)
    checked = measure.checked_receipt(probe)
    artifact = tmp_path / "attestation.json"
    measure.retain_receipt(probe, checked, artifact)
    assert artifact.read_bytes() == data
    with pytest.raises(FileExistsError):
        measure.retain_receipt(probe, checked, artifact)
    assert artifact.read_bytes() == data
    probe.path.write_text(json.dumps(_receipt(probe, run_id="changed")), encoding="utf-8")
    with pytest.raises(measure.MeasurementError, match="changed"):
        measure.retain_receipt(probe, checked, tmp_path / "changed.json")
    assert not (tmp_path / "changed.json").exists()


@pytest.mark.parametrize(
    "url",
    [
        "ready https://127.0.0.1:123/v1",
        "ready http://example.invalid:123/v1",
        "ready http://token@127.0.0.1:123/v1",
        "ready http://127.0.0.1:123/v1?token=x",
    ],
)
def test_fixture_ready_file_cannot_route_to_external_or_credentialed_urls(tmp_path, url):
    path = tmp_path / "ready"
    path.write_text(url, encoding="utf-8")
    with pytest.raises(measure.MeasurementError, match="loopback"):
        measure.loopback_ready(path)


class Child:
    def __init__(self, pid=100, stubborn=False, payload=b""):
        self.pid, self.stubborn, self.payload = pid, stubborn, payload
        self.returncode = None
        self.waits = []
        self.stdout, self.stderr = io.BytesIO(), io.BytesIO()

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        self.waits.append(timeout)
        if self.stubborn and self.returncode is None:
            raise subprocess.TimeoutExpired(["owned"], timeout)
        self.returncode = self.returncode or 0
        return self.returncode

    def communicate(self, timeout):
        self.returncode = 0
        return self.payload, b""


def test_cleanup_signals_only_owned_groups_joins_and_then_removes_workspace(tmp_path, monkeypatch):
    root = tmp_path / "owned-workspace"
    root.mkdir()
    child = Child(stubborn=True)
    events = []
    read_fd, write_fd = os.pipe()

    def killpg(pid, sig):
        assert root.exists()
        events.append((pid, sig))
        if sig == signal.SIGKILL:
            child.returncode = -9

    monkeypatch.setattr(measure.os, "killpg", killpg)
    measure.release_owned([child], [read_fd, write_fd], root)

    assert events == [(child.pid, signal.SIGTERM), (child.pid, signal.SIGKILL)]
    assert child.waits == [2, 2] and child.stdout.closed and child.stderr.closed
    assert not root.exists()
    with pytest.raises(OSError):
        os.fstat(read_fd)


def test_cleanup_failure_retains_workspace_instead_of_erasing_a_live_child_home(
    tmp_path, monkeypatch
):
    root = tmp_path / "retained"
    root.mkdir()
    children = [Child(100), Child(200)]
    calls = []

    def stop(child):
        calls.append(child.pid)
        if child.pid == 200:
            raise RuntimeError("cannot join owned child")

    monkeypatch.setattr(measure, "stop_owned", stop)
    with pytest.raises(measure.MeasurementError, match="retained"):
        measure.release_owned(children, [], root)
    assert root.exists() and calls == [200, 100]


def test_exited_uv_wrapper_does_not_hide_a_surviving_owned_child_group(monkeypatch):
    child = Child(301)
    child.returncode = 0
    checks = iter([True, True, True, False])
    monkeypatch.setattr(measure, "group_exists", lambda _group: next(checks))
    signals = []
    monkeypatch.setattr(measure.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(measure.time, "sleep", lambda _seconds: None)

    measure.stop_owned(child)

    assert signals == [(301, signal.SIGTERM), (301, signal.SIGKILL)]
    assert child.waits == [2]
    assert child.stdout.closed and child.stderr.closed


def test_surviving_owned_group_is_a_bounded_cleanup_failure(tmp_path, monkeypatch):
    child = Child(302)
    child.returncode = 0
    root = tmp_path / "retained-owned-root"
    root.mkdir()
    clock = [0.0]
    monkeypatch.setattr(measure, "group_exists", lambda _group: True)
    monkeypatch.setattr(measure.os, "killpg", lambda _pid, _sig: None)
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        measure.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )

    with pytest.raises(measure.MeasurementError, match="retained"):
        measure.release_owned([child], [], root)
    assert root.is_dir()
    assert 2 <= clock[0] < 2.01
    assert child.stdout.closed and child.stderr.closed


@pytest.mark.parametrize("installed", [True, False])
def test_runtime_metadata_uses_selected_python_and_cleans_without_importing_product(
    options, monkeypatch, installed
):
    calls = []
    payload = {
        "executable": str(options.runtime_python),
        "prefix": "/selected/prefix",
        "packages": {"koder": "synthetic" if installed else None},
    }

    def spawn(command, **kwargs):
        calls.append((command, kwargs))
        return Child(payload=json.dumps(payload).encode())

    monkeypatch.setattr(measure.subprocess, "Popen", spawn)
    if installed:
        assert measure.runtime_metadata(options, "/existing/uv") == payload
    else:
        with pytest.raises(measure.MeasurementError, match="no installed Koder"):
            measure.runtime_metadata(options, "/existing/uv")
    command, launch = calls[0]
    assert command[command.index("--python") + 1] == str(options.runtime_python)
    assert launch["stdin"] == subprocess.DEVNULL and launch["start_new_session"]
    assert not launch["cwd"].exists()


class Screen:
    def __init__(self, columns, rows):
        self.display = [""] * rows
        self.columns, self.rows = columns, rows
        self.cursor = SimpleNamespace(x=2, y=0, hidden=False)


class Stream:
    def __init__(self, screen):
        self.screen = screen
        self.feed = Mock()  # Synthetic frames are assigned by tests, not a VT parser.


@pytest.fixture
def observer(monkeypatch):
    controller = measure.TerminalObserver(
        99,
        Child(),
        Child(200),
        io.BytesIO(),
        SimpleNamespace(Screen=Screen, ByteStream=Stream),
    )
    monkeypatch.setattr(measure.termios, "tcgetattr", lambda _fd: [0, 0, 0, 0, 0, 0])
    controller.screen.display[0] = "›"
    controller.screen.display[1] = " koder-fixture · ~/repo"
    return controller


def test_raw_bytes_are_retained_before_screen_interpretation(observer, monkeypatch):
    data = b"\x1b[31mreceived\r\n\xff\x00"
    monkeypatch.setattr(measure.select, "select", lambda *_a: ([99], [], []))
    monkeypatch.setattr(measure.os, "read", lambda *_a: data)
    observer.pump()
    assert observer.raw.getvalue() == data
    assert observer.bytes == len(data)
    observer.stream.feed.assert_called_once_with(data)
    assert observer.overhead["capture_total_ms"] >= 0


def test_broken_child_or_eof_is_not_a_latency_observation(observer, monkeypatch):
    observer.process.returncode = 1
    with pytest.raises(measure.MeasurementError, match="exited"):
        observer.wait_for(lambda: True, 1, "marker")
    observer.process.returncode = None
    monkeypatch.setattr(measure.select, "select", lambda *_a: ([99], [], []))
    monkeypatch.setattr(measure.os, "read", lambda *_a: b"")
    with pytest.raises(measure.MeasurementError, match="EOF"):
        observer.wait_for(lambda: True, 1, "marker")


def test_input_observer_requires_real_composer_not_echo_or_other_visible_text(
    observer, monkeypatch
):
    observer.screen.display[0] = "model text Q0"
    assert not observer.composer("Q0")
    observer.screen.display[1] = "›"
    observer.screen.display[2] = " koder-fixture · ~/repo"
    observer.screen.cursor.y = 1
    observer.write = Mock()
    monkeypatch.setattr(
        measure.termios, "tcgetattr", lambda _fd: [0, 0, 0, measure.termios.ECHO, 0, 0]
    )
    with pytest.raises(measure.MeasurementError, match="echo"):
        measure.observe_input(observer, 0, "", False)
    observer.write.assert_not_called()


def test_marker_timeout_has_no_elapsed_latency_return_and_no_enter(observer, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    observer.pump = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    observer.write = Mock()

    with pytest.raises(measure.MeasurementError, match="no latency sample"):
        measure.observe_input(observer, 0, "", False)

    assert clock[0] == pytest.approx(measure.INPUT_SECONDS)
    observer.write.assert_called_once_with(b"Q0")


def test_input_observation_keeps_full_draft_and_reports_script_kind(observer, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    observer.screen.display[0] = "› Q0"
    observer.screen.cursor.x = 4
    observer.write = Mock()

    def pump(seconds):
        clock[0] += seconds
        observer.screen.display[0] = "› Q0中0"
        observer.screen.cursor.x = 7

    observer.pump = pump
    sample, draft = measure.observe_input(observer, 1, "Q0", False)
    observer.write.assert_called_once_with("中0".encode())
    assert draft == "Q0中0" and sample["kind"] == "cjk"
    assert sample["latency_ms"] == pytest.approx(measure.POLL_SECONDS * 1000)
    assert sample["draft_preserved"]


def test_streaming_sample_fails_if_the_load_has_finished(observer):
    observer.screen.display[:2] = ["›", measure.STREAM_FINAL]
    with pytest.raises(measure.MeasurementError, match="streaming load"):
        measure.observe_input(observer, 0, "", True)


def test_marker_sets_are_distinct_and_fit_the_fixed_composer():
    idle = [measure.input_marker(index, False)[0] for index in range(60)]
    stream = [measure.input_marker(index, True)[0] for index in range(60)]
    assert len(set(idle + stream)) == 120
    assert not any("\r" in marker or "\n" in marker for marker in idle + stream)
    assert sum(3 if index % 2 else 2 for index in range(60)) + 4 < measure.COLUMNS


@pytest.mark.parametrize(
    ("output", "seconds", "resolution"),
    [("0:01.23", 1.23, 0.01), ("01:02:03", 3723.0, 1.0), ("1-00:00:02.5", 86402.5, 0.1)],
)
def test_cpu_counter_math_labels_its_resolution(monkeypatch, output, seconds, resolution):
    monkeypatch.setattr(
        measure.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=output)
    )
    sample = measure.cpu_time(123)
    assert sample["seconds"] == seconds and sample["resolution_s"] == resolution


def test_unavailable_cpu_is_unmeasured_not_zero(monkeypatch):
    monkeypatch.setattr(measure.subprocess, "run", Mock(side_effect=FileNotFoundError))
    sample = measure.cpu_time(123)
    assert sample["seconds"] is None and "unmeasured" in sample["reason"]


@pytest.fixture
def fake_run(options, monkeypatch):
    state = SimpleNamespace(labels=[], input_failure=None, latency_ms=5)
    monkeypatch.setattr(measure.sys, "platform", "darwin")
    monkeypatch.setattr(measure.shutil, "which", lambda _name: "/existing/uv")
    monkeypatch.setattr(measure, "load_pyte", lambda: object())
    monkeypatch.setattr(measure.importlib.metadata, "version", lambda _name: "synthetic-observer")
    monkeypatch.setattr(measure, "runtime_metadata", lambda *_a: {"prefix": "/selected/prefix"})

    @contextmanager
    def fake_session(_options, _uv, _metadata, _model, _artifacts, label):
        state.labels.append(label)
        yield SimpleNamespace(
            startup_ms=20,
            write=Mock(),
            text=lambda: measure.STREAM_TEXT,
            ready=lambda: True,
            operational_ready=lambda: True,
            composer=lambda *_a, **_kw: True,
            wait_for=lambda predicate, *_a: predicate(),
        )

    def input_observation(_observer, index, draft, streaming):
        if state.input_failure == (streaming, index):
            raise measure.MeasurementError("missing marker; no latency sample")
        marker, kind = measure.input_marker(index, streaming)
        return {"latency_ms": state.latency_ms, "marker": marker, "kind": kind}, draft + marker

    monkeypatch.setattr(measure, "session", fake_session)
    monkeypatch.setattr(
        measure,
        "observe_idle",
        lambda _observer: {"output_bytes": 0, "cpu": {"status": "unmeasured", "delta_s": None}},
    )
    monkeypatch.setattr(measure, "observe_input", input_observation)
    return state


def read_report(path):
    return json.loads((path / "report.json").read_text())


def test_fake_controller_success_keeps_warmup_separate_and_fixed_budgets(options, fake_run):
    code, path = measure.run_probe(options)
    report = read_report(path)
    assert code == 0 and report["status"] == "pass"
    assert fake_run.labels == [
        "warmup",
        "startup-00",
        "startup-01",
        "idle_input",
        "streaming_input",
    ]
    assert report["warmup"]["excluded_from_percentiles"]
    assert report["distributions"]["warm_first_frame"]["count"] == 2
    assert report["budgets"] == measure.BUDGETS
    assert "pixels/paint" in report["definitions"]["not_measured"]


def test_a_failed_operation_is_not_appended_but_prior_raw_samples_are_kept(options, fake_run):
    fake_run.input_failure = (True, 1)
    code, path = measure.run_probe(options)
    report = read_report(path)
    assert code == 1 and report["status"] == "failed" and not report["budget_acceptance"]
    assert len(report["samples"]["idle_input"]) == 2
    assert len(report["samples"]["streaming_input"]) == 1
    assert report["failures"][0]["phase"] == "streaming_input-01"
    assert "latency_ms" not in report["failures"][0]


def test_a_slow_valid_observation_exceeds_budget_instead_of_relaxing_it(options, fake_run):
    fake_run.latency_ms = 101
    code, path = measure.run_probe(options)
    report = read_report(path)
    assert code == 1 and report["status"] == "budget_exceeded"
    assert report["samples"]["idle_input"][0]["latency_ms"] == 101
    assert report["budgets"]["input_p99_ms"] == 100


def test_a_source_change_invalidates_budget_acceptance(options, fake_run, monkeypatch):
    monkeypatch.setattr(
        measure, "source_fingerprint", Mock(side_effect=[{"sha256": "before"}, {"sha256": "after"}])
    )
    code, path = measure.run_probe(options)
    report = read_report(path)
    assert code == 1 and not report["budget_acceptance"]
    assert report["failures"][0]["phase"] == "source_verification"


def test_missing_controller_dependency_fails_without_any_runtime_launch(
    options, fake_run, monkeypatch
):
    monkeypatch.setattr(
        measure,
        "load_pyte",
        Mock(side_effect=measure.MeasurementError("pyte missing; nothing installed")),
    )
    runtime = Mock(side_effect=AssertionError("must not launch runtime"))
    monkeypatch.setattr(measure, "runtime_metadata", runtime)
    code, path = measure.run_probe(options)
    assert code == 1
    assert read_report(path)["samples"]["warm_first_frame"] == []
    runtime.assert_not_called()
    assert not fake_run.labels


def test_other_platforms_fail_clearly_instead_of_claiming_mac_measurements(
    options, fake_run, monkeypatch
):
    monkeypatch.setattr(measure.sys, "platform", "linux")
    code, path = measure.run_probe(options)
    assert code == 1
    assert "platform is unmeasured" in read_report(path)["failures"][0]["reason"]
    assert not fake_run.labels


def test_fresh_output_ids_never_overwrite_an_earlier_success(options, fake_run, monkeypatch):
    monkeypatch.setattr(measure.uuid, "uuid4", lambda: SimpleNamespace(hex="fixed-run"))
    code, path = measure.run_probe(options)
    before = (path / "report.json").read_bytes()
    assert code == 0
    with pytest.raises(FileExistsError):
        measure.run_probe(options)
    assert (path / "report.json").read_bytes() == before


def test_real_pyte_models_suffix_repaints_when_the_dependency_is_available(monkeypatch):
    pyte = pytest.importorskip("pyte", reason="optional observer dependency is absent; no installs")
    observer = measure.TerminalObserver(99, Child(), Child(200), io.BytesIO(), pyte)
    observer.stream.feed("› Q0\r\n koder-fixture · ~/repo".encode())
    observer.stream.feed(b"\x1b[1;5H" + "中0".encode())
    assert observer.composer("Q0中0")
    observer.stream.feed(b"\x1b[1;3H" + b"X")
    assert not observer.composer("Q0中0")


def test_real_pyte_answers_cursor_and_primary_device_queries_when_available():
    pyte = pytest.importorskip("pyte", reason="optional observer dependency is absent; no installs")
    observer = measure.TerminalObserver(99, Child(), Child(200), io.BytesIO(), pyte)
    observer.write = Mock()
    observer.stream.feed(b"\x1b[5;7H\x1b[6n\x1b[c")
    assert [call.args[0] for call in observer.write.call_args_list] == [b"\x1b[5;7R", b"\x1b[?6c"]
    assert observer.overhead["query_replies"] == 2


def test_missing_pyte_hint_uses_an_existing_observer_without_installing(monkeypatch):
    original = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name == "pyte":
            raise ImportError("synthetic absent observer dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_module)
    with pytest.raises(measure.MeasurementError) as error:
        measure.load_pyte()
    assert "nothing was installed" in str(error.value)
    assert "--runtime-python APP_PYTHON" in str(error.value)
    assert "uv run --no-project --no-env-file --python /path/to/observer/bin/python" in str(
        error.value
    )


@pytest.mark.parametrize("failure", [None, "fixture", "spawn", "receipt", "body"])
def test_private_pty_session_binds_selected_runtime_and_cleans_every_exit(
    options, tmp_path, monkeypatch, failure
):
    """Real private PTY descriptors, synthetic Popen/frames; no product executes."""
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    children, launches, descriptors, roots, signals = {}, [], [], [], []
    original_openpty = measure.pty.openpty

    def openpty():
        pair = original_openpty()
        descriptors.extend(pair)
        return pair

    def spawn(command, **kwargs):
        launches.append((command, kwargs))
        root = kwargs["cwd"].parent
        roots.append(root)
        if "--ready-file" in command:
            child = Child(701)
            if failure == "fixture":
                child.returncode = 1
            ready_path = command[command.index("--ready-file") + 1]
            with open(ready_path, "w", encoding="utf-8") as handle:
                handle.write("ready http://127.0.0.1:18181/v1\n")
        else:
            if failure == "spawn":
                raise OSError("synthetic application spawn failure")
            child = Child(702)
            env = kwargs["env"]
            assert "KODER_UI" not in env
            probe = measure.RendererProbe(
                root / "home",
                root / "home" / "unused",
                env["KODER_TUI_RUN_ID"],
                measure.RENDERER,
                env["UV_PYTHON"],
            )
            receipt = _receipt(
                probe,
                pid=child.pid,
                run_id="stale" if failure == "receipt" else probe.run_id,
            )
            with open(env["KODER_TUI_PROBE_PATH"], "x", encoding="utf-8") as handle:
                json.dump(receipt, handle)
        children[child.pid] = child
        return child

    def killpg(pid, sig):
        assert all(root.exists() for root in roots)
        assert pid in children
        signals.append((pid, sig))
        children[pid].returncode = -15

    class FakeObserver:
        def __init__(self, _master, process, fixture, raw, _model):
            self.process, self.fixture = process, fixture
            self.overhead = {"synthetic": True}
            raw.write(b"\x1b[31msynthetic startup\r\n")

        def ready(self):
            return True

        def alive(self):
            assert self.process.poll() is None and self.fixture.poll() is None

        def wait_for(self, predicate, _timeout, _description):
            assert predicate()
            return measure.time.monotonic()

    monkeypatch.setattr(measure.pty, "openpty", openpty)
    monkeypatch.setattr(measure.subprocess, "Popen", spawn)
    monkeypatch.setattr(measure.os, "killpg", killpg)
    monkeypatch.setattr(measure.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(measure, "TerminalObserver", FakeObserver)

    def run():
        with measure.session(
            options, "/existing/uv", {"prefix": "/selected/prefix"}, object(), artifacts, "test"
        ) as controller:
            assert controller.receipt["effective_renderer"] == "next"
            if failure == "body":
                raise KeyboardInterrupt()

    if failure == "body":
        with pytest.raises(KeyboardInterrupt):
            run()
    elif failure is not None:
        with pytest.raises((measure.MeasurementError, OSError)):
            run()
    else:
        run()

    assert all(not root.exists() for root in roots)
    assert all(child.poll() is not None and child.stdout.closed for child in children.values())
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    for command, launch in launches:
        assert command[command.index("--python") + 1] == str(options.runtime_python)
        assert launch["env"]["UV_PYTHON"] == str(options.runtime_python)
        assert launch["env"]["UV_PROJECT_ENVIRONMENT"] == "/selected/prefix"
        assert launch["start_new_session"]
    if failure in (None, "body"):
        assert (artifacts / "test.vt").read_bytes() == b"\x1b[31msynthetic startup\r\n"
        assert (artifacts / "test.first-frame.json").is_file()
        assert signals == [(702, signal.SIGTERM), (701, signal.SIGTERM)]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [(None, None, None), (2.0, 2.0, 0.0), (2.0, 1.0, None)],
)
def test_settled_idle_bytes_and_cpu_unavailability_are_observed_separately(
    monkeypatch, before, after, expected
):
    clock = [0.0]
    observer = SimpleNamespace(
        bytes=10,
        last_output=0.0,
        receipt={"pid": 123},
        alive=Mock(),
        operational_ready=lambda: True,
        composer=lambda *_a, **_kw: True,
        screen=SimpleNamespace(cursor=SimpleNamespace(hidden=False)),
    )

    def wait(predicate, _timeout, description):
        if "settled" in description:
            clock[0] += measure.QUIET_SECONDS
        assert predicate()
        return clock[0]

    def pump(seconds):
        clock[0] += seconds
        observer.bytes += 2

    observer.wait_for, observer.pump = wait, pump
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        measure,
        "cpu_time",
        Mock(side_effect=[{"seconds": before}, {"seconds": after}]),
    )
    result = measure.observe_idle(observer)
    assert result["window_s"] == pytest.approx(1.0)
    assert result["output_bytes"] == observer.bytes - 10
    assert result["cpu"]["delta_s"] == expected
    assert result["cpu"]["status"] == ("unmeasured" if expected is None else "observed_quantized")
    observer.alive.assert_called_once()


FOOTER = " koder-fixture · ~/repo (main) · default mode"


def frame(observer, lines, cursor, *, columns=160, hidden=False):
    """Assign a synthetic screen snapshot; no VT parser or product is replaced."""
    observer.screen.columns = columns
    observer.screen.display[:] = [*lines, *([""] * (48 - len(lines)))]
    observer.screen.cursor.x, observer.screen.cursor.y = cursor
    observer.screen.cursor.hidden = hidden


def test_historical_setup_prompt_is_not_the_editable_composer(observer):
    frame(observer, ["› Setup Recommended", "old output", "› Q0", FOOTER], (4, 2))

    assert observer.composer("Q0", at_end=True)
    assert not observer.composer("Se")
    assert not observer.composer("Setup Recommended")
    assert observer.operational_ready()


def test_ascii_history_does_not_need_cell_geometry_for_composer_identification(
    observer, monkeypatch
):
    history = [("ordinary model history " * 10)[:160] for _ in range(30)]
    frame(observer, [*history, "› Q0", FOOTER], (4, len(history)))
    real_width = measure.wcwidth
    calls = []

    def width(char):
        calls.append(char)
        return real_width(char)

    monkeypatch.setattr(measure, "wcwidth", width)
    assert observer.composer("Q0", at_end=True)
    # The cursor/editor still needs exact cells. Printable ASCII history cannot
    # contain either non-ASCII prompt marker, independent of its line length.
    assert len(calls) < 50


def test_operational_readiness_uses_one_focused_editor_snapshot(observer, monkeypatch):
    evidence = Mock(wraps=measure.composer_evidence)
    monkeypatch.setattr(measure, "composer_evidence", evidence)
    assert observer.operational_ready()
    assert evidence.call_count == 1


class _CountedDisplay:
    def __init__(self, screen):
        self.screen = screen
        self.reads = 0

    @property
    def display(self):
        self.reads += 1
        return self.screen.display

    def __getattr__(self, name):
        return getattr(self.screen, name)


def test_readiness_uses_one_screen_text_materialization(observer):
    counted = _CountedDisplay(observer.screen)
    observer.screen = counted
    assert observer.operational_ready()
    assert counted.reads == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_input_poll_uses_one_screen_text_materialization(observer, monkeypatch, streaming):
    clock = [0.0]
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    frame(observer, [measure.STREAM_TEXT, "› Q0", FOOTER], (4, 1))
    screen = observer.screen
    counted = _CountedDisplay(screen)
    observer.screen = counted
    observer.write = Mock()
    marker, _ = measure.input_marker(1, streaming)

    def pump(seconds):
        clock[0] += seconds
        screen.display[1] = "› Q0" + marker
        screen.cursor.x = 7

    observer.pump = pump
    sample, draft = measure.observe_input(observer, 1, "Q0", streaming)
    assert draft == "Q0" + marker
    assert sample["latency_ms"] == pytest.approx(measure.POLL_SECONDS * 1000)
    observer.write.assert_called_once_with(marker.encode())
    # One pre-input observation, then one post-read predicate observation.
    assert counted.reads == 2
    screen.display[1] = "› wrong"
    assert not observer.composer(draft, at_end=True)


@pytest.mark.parametrize(
    ("columns", "footer"),
    [
        (100, " koder-fixture · .../repo · <1% context · default mode · ~$0.00"),
        (72, " koder-fixture · .../repo · default mode"),
        (60, " koder-fixture · .../repo"),
        (60, " model · /"),
        (60, " model · ~ · 100% context"),
    ],
)
def test_compact_builtin_status_retains_exact_draft_evidence(observer, columns, footer):
    frame(observer, ["› Q0中0", footer], (7, 0), columns=columns)
    assert observer.operational_ready()
    assert observer.composer("Q0中0", at_end=True)
    assert not observer.composer("Q0中")
    observer.screen.cursor.x = 6
    assert not observer.composer("Q0中0", at_end=True)


@pytest.mark.parametrize(
    ("columns", "footer"),
    [
        # The retired pipe-separated status bar is not the terminal UI's footer.
        (60, " koder-fixture | .../repo | 0.0%"),
        (72, " M: model | Dir: ~/repo | Tok: 12/128k"),
        (100, " M: model | Dir: /repo | Tok: 1.2k/1.0M (0.1%) | ▽ 3.4k tok (1k cached) · ~$1.23"),
        (160, " Model: fixture | Dir: repo | Session: test"),
        (160, " M: model | Dir: .../repo | Tok: –/128k"),
        (100, " M: model | arbitrary metadata"),
        (72, " M: model | Dir: .../repo"),
        (60, " model | value | 0.0%"),
        (60, " | .../repo | 0.0%"),
        (60, " model | .../repo | unknown"),
        (60, " model | .../repo | 0.0% | unexplained"),
        (60, " model | .../repo | 0.0%\\x1b[2J"),
        (100, " M: model | Tok: junk | Dir: not-a-path"),
        (100, " M:  | Dir: /repo | Tok: –/128k (0.0%) | ▽ 0 tok · $?"),
        (100, " M: model | Dir: not-a-path | Tok: –/128k (0.0%) | ▽ 0 tok · $?"),
        (100, " M: model | Dir: /repo | Tok: junk | ▽ 0 tok · $?"),
        (100, " M: model | Dir: /repo | Tok: –/128k (0.0%) | arbitrary metadata"),
        (72, " M: model | Dir: /repo | Tok: –/128k | unexplained"),
    ],
)
def test_unknown_compact_status_never_proves_readiness(observer, columns, footer):
    frame(observer, ["› Q0中0", footer], (7, 0), columns=columns)
    assert not observer.operational_ready()


@pytest.mark.parametrize(
    "footer",
    [
        " koder-fixture · .../koder-pty-measure-abc/repo · default mode",
        " koder-fixture · ~/repo (main) · 12% context · plan mode · ~$0.14",
        " koder-fixture · /repo · <1% context · don't ask mode",
        " koder-fixture · .../repo",
        " koder-fixture · 3% context",
    ],
)
def test_dot_separated_status_line_proves_readiness(observer, footer):
    frame(observer, ["› Q0中0", footer], (7, 0), columns=160)
    assert observer.operational_ready()
    assert observer.composer("Q0中0", at_end=True)


@pytest.mark.parametrize(
    "footer",
    [
        " koder-fixture",
        " · .../repo · default mode",
        " koder-fixture · not-a-path · default mode",
        " koder-fixture · .../repo · default mode · .../other",
        " koder-fixture · default mode · .../repo",
        " koder-fixture · .../repo · 12 context",
        " koder-fixture · .../repo · default mode · arbitrary metadata",
        " koder-fixture · .../repo · default mode\\x1b[2J",
    ],
)
def test_unknown_dot_separated_status_never_proves_readiness(observer, footer):
    frame(observer, ["› Q0中0", footer], (7, 0), columns=160)
    assert not observer.operational_ready()


@pytest.mark.parametrize(
    "source", ["ascii text", "中a文", "cafe\u0301", "\u0301x", "👩🏽‍💻", "\x00a"]
)
def test_cell_conversion_keeps_existing_width_and_combining_semantics(source):
    expected = []
    for char in measure.unicodedata.normalize("NFC", source):
        width = measure.wcwidth(char)
        if width == 0:
            if expected:
                index = len(expected) - 1
                while index and not expected[index]:
                    index -= 1
                expected[index] = measure.unicodedata.normalize("NFC", expected[index] + char)
        else:
            expected.extend((char, *("" for _ in range(width - 1))))
    assert measure._cells(source) == expected


def test_history_prefilter_does_not_hide_invalid_control_cells(observer):
    frame(observer, ["bad\tcell", "› Q0", FOOTER], (4, 1))
    with pytest.raises(measure.MeasurementError, match="non-displayable"):
        observer.composer("Q0", at_end=True)


@pytest.mark.parametrize("flags", [measure.termios.ECHO, measure.termios.ICANON])
def test_operational_readiness_checks_corruption_even_before_raw_mode(observer, monkeypatch, flags):
    frame(observer, ["bad\tcell", "› Q0", FOOTER], (4, 1))
    monkeypatch.setattr(measure.termios, "tcgetattr", lambda _fd: [0, 0, 0, flags, 0, 0])
    with pytest.raises(measure.MeasurementError, match="non-displayable"):
        observer.operational_ready()


@pytest.mark.parametrize("cursor", [(5, 0), (8, 1), (7, 3), (0, 2), (1, 2)])
def test_cursor_on_history_footer_or_prompt_prefix_is_not_editor_evidence(observer, cursor):
    frame(observer, ["› Setup Recommended", "old output", "› Q0", FOOTER], cursor)

    assert not observer.composer("Q0")
    assert not observer.ready()


def test_hidden_cursor_cannot_acknowledge_a_partial_redraw(observer):
    frame(observer, ["› Q0", FOOTER], (4, 0), hidden=True)

    assert not observer.composer("Q0")
    assert not observer.operational_ready()
    observer.screen.cursor.hidden = False
    assert observer.composer("Q0", at_end=True)


def test_current_caret_uses_cells_and_cannot_land_inside_a_wide_glyph(observer):
    frame(observer, ["› Q0中0", FOOTER], (7, 0))
    assert observer.composer("Q0中0", at_end=True)
    observer.screen.cursor.x = 6  # Before the final ASCII digit, after 中.
    assert observer.composer("Q0中0")
    assert not observer.composer("Q0中0", at_end=True)
    observer.screen.cursor.x = 5  # The second cell of 中 is not a text caret.
    assert not observer.composer("Q0中0")
    assert not observer.ready()


@pytest.mark.parametrize(
    ("expected", "rows", "cursor"),
    [
        ("abcdefghijk", ["› abcdefghij", "k"], (1, 1)),
        ("abcdefgh文", ["› abcdefgh文", ""], (0, 1)),
        ("abcdefghi文", ["› abcdefghi ", "文"], (2, 1)),
        ("first\n中文", ["› first", "中文"], (4, 1)),
        ("abcdefghij\nz", ["› abcdefghij", "", "z"], (1, 2)),
        ("cafe\u0301\n中", ["› café", "中"], (2, 1)),
    ],
)
def test_wrapped_multiline_and_cjk_drafts_match_the_current_vt_footprint(
    observer, expected, rows, cursor
):
    frame(observer, [*rows, "x · ~"], cursor, columns=12)

    assert observer.composer(expected, at_end=True)
    assert not observer.composer(expected + "extra")
    assert not observer.composer("old history")


def test_multiline_content_cannot_be_flattened_into_a_false_match(observer):
    frame(observer, ["› first", "中文", "x · ~"], (4, 1), columns=12)

    assert observer.composer("first\n中文", at_end=True)
    assert not observer.composer("first中文")
    observer.screen.cursor.x, observer.screen.cursor.y = 4, 0
    assert observer.composer("first\n中文")
    assert not observer.composer("first\n中文", at_end=True)


def test_exact_wrap_boundary_reserves_the_ptk_caret_row_before_a_new_logical_line(observer):
    frame(observer, ["› abcdefghij", "z", "x · ~"], (1, 1), columns=12)

    assert not observer.composer("abcdefghij\nz")
    frame(observer, ["› abcdefghij", "", "z", "x · ~"], (1, 2), columns=12)
    assert observer.composer("abcdefghij\nz", at_end=True)


def test_response_or_transcript_focus_cannot_borrow_a_historical_prompt(observer):
    frame(observer, ["› Setup Recommended", "answer › y", FOOTER], (10, 1))
    assert not observer.ready()
    frame(
        observer,
        ["Transcript · details", "› Setup Recommended", "history", "› actual draft", FOOTER],
        (5, 1),
    )
    assert not observer.ready()


def test_caret_movement_or_unexpected_draft_fails_before_injection(observer):
    observer.write = Mock()
    frame(observer, ["› Q0", FOOTER], (3, 0))
    with pytest.raises(measure.MeasurementError, match="text/caret"):
        measure.observe_input(observer, 1, "Q0", False)
    observer.write.assert_not_called()
    frame(observer, ["› Q0 unexpected", FOOTER], (15, 0))
    with pytest.raises(measure.MeasurementError, match="text/caret"):
        measure.observe_input(observer, 1, "Q0", False)
    observer.write.assert_not_called()


def test_historical_se_does_not_fake_a_preinjection_collision(observer, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    frame(observer, ["› Setup Recommended", measure.STREAM_TEXT, "› prior", FOOTER], (7, 2))
    observer.write = Mock()

    def pump(seconds):
        clock[0] += seconds
        frame(observer, ["› Setup Recommended", measure.STREAM_TEXT, "› priorSe", FOOTER], (9, 2))

    observer.pump = pump
    sample, draft = measure.observe_input(observer, 28, "prior", True)

    observer.write.assert_called_once_with(b"Se")
    assert draft == "priorSe" and sample["marker"] == "Se"
    assert sample["latency_ms"] == pytest.approx(measure.POLL_SECONDS * 1000)


def test_provided_escaped_setup_shape_remains_corruption_even_outside_current_editor(observer):
    frame(
        observer,
        [
            "› ?[33mSetup Recommended?[0m",
            "old damaged panel",
            "› Sd文d",
            FOOTER,
        ],
        (7, 2),
    )
    assert observer.composer("Sd文d", at_end=True)
    assert not observer.composer("Se")
    observer.write = Mock()
    with pytest.raises(measure.MeasurementError, match="escaped terminal controls"):
        measure.observe_input(observer, 28, "Sd文d", False)
    observer.write.assert_not_called()


@pytest.mark.parametrize("notice", ["Initializing runtime · compose a draft", "Loading tools…"])
@pytest.mark.parametrize("with_footer", [False, True])
def test_early_editable_initialization_is_not_operational(observer, notice, with_footer):
    lines = [notice, "›"] + ([FOOTER] if with_footer else [])
    frame(observer, lines, (2, 1))

    assert observer.ready()
    assert observer.composer("", at_end=True)
    assert not observer.operational_ready()
    observer.write = Mock()
    with pytest.raises(measure.MeasurementError, match="not operational"):
        measure.observe_input(observer, 0, "", False)
    observer.write.assert_not_called()


@pytest.mark.parametrize(
    "notice", ["Initialization failed · draft not sent", "Execution unavailable · draft retained"]
)
def test_initialization_failure_never_becomes_ready_idle(observer, notice):
    frame(observer, [notice, "›", FOOTER], (2, 1))

    assert observer.ready()
    with pytest.raises(measure.MeasurementError, match="initialization failed"):
        observer.operational_ready()


def test_readiness_uses_live_notice_and_status_not_historical_loading_text(observer):
    frame(observer, ["Initializing runtime · historical", "semantic output", "›", FOOTER], (2, 2))

    assert observer.operational_ready()
    frame(observer, ["›"], (2, 0))
    assert not observer.operational_ready()  # No positive operational evidence.


def test_loading_quiet_time_cannot_be_reused_for_idle_cpu_measurement(observer, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    observer.last_output = 0.0
    observer.receipt = {"pid": 123}
    frame(observer, ["Initializing runtime", "›"], (2, 1))

    def pump(seconds):
        clock[0] += seconds
        if clock[0] >= 2:
            frame(observer, ["›", FOOTER], (2, 0))
        # Deliberately keep last_output=0 to expose quiet-period donation.

    cpu_times = []
    observer.pump = pump

    def cpu(_pid):
        cpu_times.append(clock[0])
        return {"seconds": None, "reason": "synthetic unavailable"}

    monkeypatch.setattr(measure, "cpu_time", cpu)
    result = measure.observe_idle(observer)

    assert cpu_times[0] >= 2.5
    assert cpu_times[1] == pytest.approx(cpu_times[0] + 1)
    assert result["cpu"]["status"] == "unmeasured"
    assert result["readiness"].startswith("operational")


def test_initialization_timeout_never_reads_or_reports_idle_cpu(observer, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    observer.last_output = 0.0
    observer.receipt = {"pid": 123}
    frame(observer, ["Initializing runtime", "›"], (2, 1))
    observer.pump = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    cpu = Mock()
    monkeypatch.setattr(measure, "cpu_time", cpu)

    with pytest.raises(measure.MeasurementError, match="operational empty composer"):
        measure.observe_idle(observer)

    cpu.assert_not_called()
    assert clock[0] == pytest.approx(measure.STARTUP_SECONDS)


def test_reentering_loading_during_idle_invalidates_that_observation(observer, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    observer.last_output = 0.0
    observer.receipt = {"pid": 123}
    frame(observer, ["›", FOOTER], (2, 0))

    def pump(seconds):
        clock[0] += seconds
        if clock[0] >= 0.75:
            frame(observer, ["Loading tools…", "›", FOOTER], (2, 1))

    observer.pump = pump
    cpu = Mock(return_value={"seconds": 1.0})
    monkeypatch.setattr(measure, "cpu_time", cpu)

    with pytest.raises(measure.MeasurementError, match="readiness lost"):
        measure.observe_idle(observer)
    assert cpu.call_count == 1


def test_real_vt_colored_history_is_not_a_cursor_anchored_composer(monkeypatch):
    pyte = pytest.importorskip("pyte")
    observer = measure.TerminalObserver(99, Child(), Child(200), io.BytesIO(), pyte)
    monkeypatch.setattr(measure.termios, "tcgetattr", lambda _fd: [0, 0, 0, 0, 0, 0])
    observer.stream.feed(
        (f"\x1b[33m› Setup Recommended\x1b[0m\r\n› Sd文d\r\n{FOOTER}\x1b[2;8H").encode()
    )

    assert observer.composer("Sd文d", at_end=True)
    assert not observer.composer("Se")
    assert observer.operational_ready()
