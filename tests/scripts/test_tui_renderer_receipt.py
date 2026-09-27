"""First-frame attestation contracts, using only private files and mocked tmux."""

import json
import os
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import tmux_feature_scenarios as scenarios

# The retired renderer's input box: never a next prompt, whatever the receipt says.
LEGACY_FRAME = "┌──| ⚡ Koder |──┐\n│>                    │\n└─────────────────────┘\n"
NEXT_FRAME = "Koder next\n› \n"


def _receipt(probe, **overrides):
    return {
        "protocol_version": 1,
        "stage": "first_frame",
        "run_id": probe.run_id,
        "requested_renderer": probe.requested_renderer,
        "effective_renderer": probe.requested_renderer,
        "ui_epoch": "fixture-epoch",
        "pid": 4321,
        "runtime_python": probe.runtime_python,
        "columns": 160,
        "rows": 48,
        **overrides,
    }


@pytest.fixture
def probe(tmp_path):
    return scenarios._prepare_renderer_probe(tmp_path / "home")


@pytest.fixture
def terminal(monkeypatch):
    """Exercise the real driver readiness path without starting an application."""
    state = SimpleNamespace(
        calls=[],
        environments=[],
        clock=0.0,
        frame=NEXT_FRAME,
        publish=True,
        overrides={},
        exists=True,
    )

    def tmux(*args, **kwargs):
        state.calls.append(args)
        if args[0] == "new-session":
            environment = kwargs["env"]
            state.environments.append(environment)
            path = Path(environment["KODER_TUI_PROBE_PATH"])
            home = Path(environment["HOME"])
            assert path.parent == home
            assert home.is_dir()
            assert not scenarios.os.path.lexists(path)
            if state.publish:
                expected = scenarios.RendererProbe(
                    home,
                    path,
                    environment["KODER_TUI_RUN_ID"],
                    scenarios.RENDERER,
                    environment["UV_PYTHON"],
                )
                path.write_text(json.dumps(_receipt(expected, **state.overrides)), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def sleep(seconds):
        state.clock += seconds

    monkeypatch.setattr(scenarios, "_tmux", tmux)
    monkeypatch.setattr(scenarios, "_session_exists", lambda _s: state.exists)
    monkeypatch.setattr(scenarios, "_capture", lambda _s: state.frame)
    monkeypatch.setattr(scenarios, "_capture_visible", lambda _s: state.frame)
    monkeypatch.setattr(scenarios.shutil, "which", lambda _name: "/fixture/uv")
    monkeypatch.setattr(scenarios.time, "monotonic", lambda: state.clock)
    monkeypatch.setattr(scenarios.time, "time", lambda: state.clock)
    monkeypatch.setattr(scenarios.time, "sleep", sleep)
    return state


def test_probe_uses_a_new_nonce_and_absent_private_path_for_each_run(tmp_path):
    first = scenarios._prepare_renderer_probe(tmp_path / "home")
    second = scenarios._prepare_renderer_probe(tmp_path / "home")

    assert first.run_id != second.run_id
    assert first.path != second.path
    assert first.path.parent == second.path.parent == first.home
    assert not first.path.exists() and not second.path.exists()
    assert first.runtime_python == scenarios.sys.executable


@pytest.mark.parametrize("existing", ["file", "symlink", "directory"])
def test_probe_refuses_to_reuse_an_existing_path(tmp_path, monkeypatch, existing):
    home = tmp_path / "home"
    home.mkdir()
    path = home / ".koder-tui-first-frame-fixed-nonce.json"
    if existing == "file":
        path.write_text("stale", encoding="utf-8")
    elif existing == "symlink":
        path.symlink_to(home / "absent-target")
    else:
        path.mkdir()
    monkeypatch.setattr(scenarios.uuid, "uuid4", lambda: SimpleNamespace(hex="fixed-nonce"))

    with pytest.raises(RuntimeError, match="must be fresh"):
        scenarios._prepare_renderer_probe(home)
    assert scenarios.os.path.lexists(path)
    if existing == "file":
        assert path.read_text() == "stale"


def test_valid_first_frame_receipt_is_read_for_the_next_renderer(tmp_path):
    probe = scenarios._prepare_renderer_probe(tmp_path / "home")
    assert probe.requested_renderer == "next"
    receipt = _receipt(probe)
    probe.path.write_text(json.dumps(receipt), encoding="utf-8")

    assert scenarios._read_renderer_receipt(probe, required=True) == receipt


@pytest.mark.parametrize(
    "field",
    [
        "protocol_version",
        "stage",
        "run_id",
        "requested_renderer",
        "effective_renderer",
        "ui_epoch",
        "pid",
        "runtime_python",
        "columns",
        "rows",
    ],
)
def test_every_protocol_field_is_required(probe, field):
    receipt = _receipt(probe)
    del receipt[field]
    probe.path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(RuntimeError, match=field):
        scenarios._read_renderer_receipt(probe, required=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("protocol_version", True),
        ("protocol_version", 1.0),
        ("protocol_version", 2),
        ("stage", "startup"),
        ("run_id", "previous-run"),
        ("run_id", ""),
        ("run_id", 123),
        ("requested_renderer", "legacy"),
        ("requested_renderer", "auto"),
        ("effective_renderer", "legacy"),
        ("effective_renderer", "auto"),
        ("ui_epoch", ""),
        ("ui_epoch", "  "),
        ("ui_epoch", 1),
        ("pid", 0),
        ("pid", -1),
        ("pid", True),
        ("pid", 4321.0),
        ("columns", 0),
        ("columns", "160"),
        ("columns", True),
        ("rows", -1),
        ("rows", 48.0),
        ("rows", False),
        ("runtime_python", "/other-environment/bin/python"),
        ("runtime_python", "python"),
        ("runtime_python", ""),
        ("runtime_python", "/invalid\0/bin/python"),
    ],
)
def test_invalid_receipts_fail_closed_without_dumping_the_payload(probe, field, value):
    probe.path.write_text(
        json.dumps(_receipt(probe, **{field: value, "extra": "synthetic-private-data"})),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match=field) as error:
        scenarios._read_renderer_receipt(probe, required=True)
    assert "synthetic-private-data" not in str(error.value)


@pytest.mark.parametrize("value", [None, [], "first_frame", 1])
def test_non_object_json_is_not_a_receipt(probe, value):
    probe.path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(RuntimeError, match="JSON object"):
        scenarios._read_renderer_receipt(probe, required=True)


def test_missing_or_partial_receipt_is_not_readiness(probe):
    assert scenarios._read_renderer_receipt(probe) is None
    with pytest.raises(RuntimeError, match="receipt did not appear"):
        scenarios._read_renderer_receipt(probe, required=True)
    probe.path.write_text('{"protocol_version": 1,', encoding="utf-8")
    assert scenarios._read_renderer_receipt(probe) is None
    with pytest.raises(RuntimeError, match="not complete JSON"):
        scenarios._read_renderer_receipt(probe, required=True)
    receipt = _receipt(probe)
    probe.path.write_text(json.dumps(receipt), encoding="utf-8")
    assert scenarios._read_renderer_receipt(probe) == receipt


def test_receipt_size_is_bounded(probe):
    probe.path.write_bytes(b" " * (scenarios.MAX_RENDERER_RECEIPT_BYTES + 1))

    with pytest.raises(RuntimeError, match="too large"):
        scenarios._read_renderer_receipt(probe)


def test_fdopen_failure_does_not_leak_the_open_receipt_descriptor(probe, monkeypatch):
    probe.path.write_text(json.dumps(_receipt(probe)), encoding="utf-8")
    original_open = os.open
    opened = []

    def track_open(*args, **kwargs):
        descriptor = original_open(*args, **kwargs)
        opened.append(descriptor)
        return descriptor

    def fail_fdopen(*_args, **_kwargs):
        raise OSError("synthetic wrapper failure")

    monkeypatch.setattr(scenarios.os, "open", track_open)
    monkeypatch.setattr(scenarios.os, "fdopen", fail_fdopen)
    try:
        with pytest.raises(RuntimeError, match="could not be read safely"):
            scenarios._read_renderer_receipt(probe)
        assert len(opened) == 1
        with pytest.raises(OSError):
            os.fstat(opened[0])
    finally:
        for descriptor in opened:
            with suppress(OSError):
                os.close(descriptor)


@pytest.mark.parametrize("kind", ["symlink", "directory", "fifo"])
def test_receipt_must_be_a_regular_file(probe, kind):
    if kind == "symlink":
        target = probe.home / "other.json"
        target.write_text(json.dumps(_receipt(probe)), encoding="utf-8")
        probe.path.symlink_to(target)
    elif kind == "directory":
        probe.path.mkdir()
    else:
        scenarios.os.mkfifo(probe.path)

    with pytest.raises(RuntimeError, match="regular file"):
        scenarios._read_renderer_receipt(probe)


def test_receipt_cannot_be_read_outside_its_scenario_home(probe, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_receipt(probe)), encoding="utf-8")

    with pytest.raises(RuntimeError, match="escaped scenario HOME"):
        scenarios._read_renderer_receipt(replace(probe, path=outside))


def test_replacing_the_private_home_with_a_symlink_does_not_retarget_the_probe(probe, tmp_path):
    moved = tmp_path / "moved-home"
    probe.home.rename(moved)
    probe.home.symlink_to(moved, target_is_directory=True)
    probe.path.write_text(json.dumps(_receipt(probe)), encoding="utf-8")

    with pytest.raises(RuntimeError, match="escaped scenario HOME"):
        scenarios._read_renderer_receipt(probe)


def test_same_base_python_does_not_attest_a_different_virtual_environment(probe, tmp_path):
    base = tmp_path / "base-python"
    base.write_text("synthetic interpreter", encoding="utf-8")
    selected = tmp_path / "selected/bin/python"
    other = tmp_path / "other/bin/python"
    selected.parent.mkdir(parents=True)
    other.parent.mkdir(parents=True)
    selected.symlink_to(base)
    other.symlink_to(base)
    probe = replace(probe, runtime_python=str(selected))
    probe.path.write_text(json.dumps(_receipt(probe, runtime_python=str(other))), encoding="utf-8")

    assert selected.resolve() == other.resolve()
    with pytest.raises(RuntimeError, match="runtime_python"):
        scenarios._read_renderer_receipt(probe, required=True)


def test_python_alias_in_the_same_selected_environment_is_valid(probe, tmp_path):
    executable = tmp_path / "selected/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_text("synthetic interpreter", encoding="utf-8")
    alias = executable.with_name("python3")
    alias.symlink_to(executable)
    probe = replace(probe, runtime_python=str(executable))
    receipt = _receipt(probe, runtime_python=str(alias))
    probe.path.write_text(json.dumps(receipt), encoding="utf-8")

    assert scenarios._read_renderer_receipt(probe, required=True) == receipt


def test_unknown_fields_are_not_copied_into_attestation_artifacts(probe):
    probe.path.write_text(
        json.dumps(_receipt(probe, unrelated="synthetic-private-data")), encoding="utf-8"
    )

    assert scenarios._read_renderer_receipt(probe, required=True) == _receipt(probe)


def test_actual_launch_path_requires_a_receipt_even_when_a_prompt_is_visible(terminal, tmp_path):
    terminal.publish = False
    terminal.frame = NEXT_FRAME
    ref = scenarios.ScenarioRef("features", "receipt-required", {})

    with pytest.raises(RuntimeError, match="receipt did not appear"):
        scenarios._launch_session(tmp_path / "home", tmp_path / "repo", ref, fake_openai_url=None)

    assert terminal.clock == scenarios.CLI_STARTUP_TIMEOUT_SECONDS
    assert terminal.calls[-1][0] == "kill-session"


def test_an_exited_session_cannot_return_unattested_readiness(terminal, probe):
    terminal.exists = False

    with pytest.raises(RuntimeError, match="exited before renderer readiness"):
        scenarios._wait_for_prompt("fixture", 2, probe=probe)


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"effective_renderer": "legacy"}, "effective_renderer"),
        ({"requested_renderer": "legacy"}, "requested_renderer"),
        ({"run_id": "old-run"}, "run_id"),
        ({"runtime_python": "/other/bin/python"}, "runtime_python"),
    ],
)
def test_wrong_renderer_or_run_fails_even_with_the_old_prompt_visible(
    terminal, tmp_path, overrides, field
):
    terminal.frame = LEGACY_FRAME
    terminal.overrides = overrides
    ref = scenarios.ScenarioRef("features", "fallback", {})

    with pytest.raises(RuntimeError, match=field):
        scenarios._launch_session(tmp_path / "home", tmp_path / "repo", ref, fake_openai_url=None)

    assert terminal.clock == 0
    assert terminal.calls[-1][0] == "kill-session"


def test_attested_renderer_uses_the_next_prompt_contract(terminal, tmp_path):
    terminal.frame = NEXT_FRAME
    ref = scenarios.ScenarioRef("features", "valid-frame", {})
    artifact = tmp_path / "renderer.json"

    session = scenarios._launch_session(
        tmp_path / "home",
        tmp_path / "repo",
        ref,
        fake_openai_url=None,
        receipt_output=artifact,
    )

    assert session.startswith("koder-scenario-")
    assert terminal.clock == 0
    assert not any(call[0] == "kill-session" for call in terminal.calls)
    receipt = json.loads(artifact.read_text())
    assert receipt["run_id"] == terminal.environments[0]["KODER_TUI_RUN_ID"]
    assert receipt["effective_renderer"] == "next"


@pytest.mark.parametrize("frame", [LEGACY_FRAME, "plain output\n"])
def test_valid_receipt_does_not_replace_prompt_readiness(terminal, tmp_path, frame):
    terminal.frame = frame
    ref = scenarios.ScenarioRef("features", "no-input-frame", {})

    with pytest.raises(RuntimeError, match="prompt did not appear"):
        scenarios._launch_session(tmp_path / "home", tmp_path / "repo", ref, fake_openai_url=None)
    assert terminal.clock == scenarios.CLI_STARTUP_TIMEOUT_SECONDS
    assert terminal.calls[-1][0] == "kill-session"


def test_driver_owns_renderer_nonce_home_and_runtime_environment(terminal, tmp_path, monkeypatch):
    monkeypatch.setenv("KODER_TUI_PROBE_PATH", str(tmp_path / "inherited.json"))
    monkeypatch.setenv("KODER_TUI_RUN_ID", "inherited-nonce")
    monkeypatch.setattr(scenarios.sys, "prefix", "/fixture/runtime")
    monkeypatch.setattr(scenarios.sys, "base_prefix", "/fixture/base")
    ref = scenarios.ScenarioRef(
        "features",
        "driver-owned",
        {
            "env": {
                "HOME": str(tmp_path / "wrong-home"),
                "KODER_TUI_PROBE_PATH": str(tmp_path / "stale.json"),
                "KODER_TUI_RUN_ID": "stale-nonce",
                "UV_PYTHON": "/other/bin/python",
                "UV_PROJECT_ENVIRONMENT": "/other",
            },
        },
    )

    scenarios._launch_session(tmp_path / "home", tmp_path / "repo", ref, fake_openai_url=None)

    environment = terminal.environments[0]
    assert environment["HOME"] == str((tmp_path / "home").resolve())
    assert environment["KODER_TUI_RUN_ID"] not in {"stale-nonce", "inherited-nonce"}
    assert environment["UV_PYTHON"] == scenarios.sys.executable
    assert environment["UV_PROJECT_ENVIRONMENT"] == "/fixture/runtime"
    for key in ("HOME", "KODER_TUI_PROBE_PATH", "KODER_TUI_RUN_ID", "UV_PYTHON"):
        assert f"{key}={environment[key]}" in terminal.calls[0]


def test_wait_does_not_accept_a_frame_while_the_receipt_is_still_being_written(
    probe, terminal, monkeypatch
):
    probe.path.write_text('{"protocol_version":', encoding="utf-8")

    def finish_receipt(seconds):
        terminal.clock += seconds
        probe.path.write_text(json.dumps(_receipt(probe)), encoding="utf-8")

    monkeypatch.setattr(scenarios.time, "sleep", finish_receipt)

    assert scenarios._wait_for_prompt("fixture", 2, probe=probe) == NEXT_FRAME
    assert terminal.clock == 0.5


@pytest.mark.parametrize("mode", ["output-and-side-effect", "echo-only", "missing-side-effect"])
def test_attestation_does_not_replace_behavior_or_side_effect_assertions(
    terminal, tmp_path, monkeypatch, mode
):
    def prepare(root):
        home, repo = root / "home", root / "repo"
        home.mkdir()
        repo.mkdir()
        if mode != "missing-side-effect":
            (repo / "result.txt").write_text("durable-output", encoding="utf-8")
        return home, repo

    monkeypatch.setattr(scenarios, "_prepare_workspace", prepare)
    monkeypatch.setattr(scenarios, "_dispatch_turn_input_actions", lambda *_a: None)
    terminal.frame = "› !echo model-output\n"
    if mode != "echo-only":
        terminal.frame += "model-output\n› \n"
    ref = scenarios.ScenarioRef(
        "features",
        "behavior",
        {
            "turns": [{"send": "!echo model-output", "expect_all": ["model-output"], "timeout": 1}],
            "post_assertions": [{"file_contains": ["$REPO/result.txt", "durable-output"]}],
        },
    )
    output_dir = tmp_path / "captures"

    assert scenarios.run_scenario(ref, output_dir=output_dir) == (mode == "output-and-side-effect")
    assert (output_dir / "features-behavior-turn-1.txt").read_text() == terminal.frame
    receipt = json.loads((output_dir / "features-behavior-renderer.json").read_text())
    assert receipt["effective_renderer"] == "next"
    assert terminal.calls[-1][0] == "kill-session"


def test_failed_rerun_does_not_retain_a_previous_attestation(tmp_path, monkeypatch):
    output_dir = tmp_path / "captures"
    output_dir.mkdir()
    artifact = output_dir / "features-rerun-renderer.json"
    artifact.write_text('{"run_id":"old-run"}', encoding="utf-8")

    def fail(_root):
        raise RuntimeError("synthetic workspace failure")

    monkeypatch.setattr(scenarios, "_prepare_workspace", fail)
    ref = scenarios.ScenarioRef("features", "rerun", {"turns": []})

    assert not scenarios.run_scenario(ref, output_dir=output_dir)
    assert not artifact.exists()
    assert "workspace_setup" in (output_dir / "features-rerun-error.txt").read_text()
