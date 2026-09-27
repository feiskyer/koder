"""Acceptance oracles against synthetic captures, never a live product TUI."""

from __future__ import annotations

import copy
import json
import os
import shlex
import stat
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import tmux_feature_scenarios as scenarios


@pytest.fixture
def manifest(monkeypatch):
    monkeypatch.setattr(scenarios, "_harness_command_names", lambda: set())
    payload = {
        "purpose": "Exercise precision assertions",
        "turns": [
            {"wait": 0, "expect_all": ["ready"]},
            {"wait": 0, "expect_all": ["done"]},
        ],
    }
    return {
        "slash_commands": {},
        **{
            suite: {"precision": copy.deepcopy(payload)}
            for suite in ("features", "agents", "teams", "skills")
        },
    }


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        [],
        {},
        {"": 1},
        {" \t": 1},
        {1: 1},
        {"ready": -1},
        {"ready": True},
        {"ready": False},
        {"ready": 1.0},
        {"ready": "1"},
        {"ready": None},
        {"ready": float("nan")},
    ],
)
def test_manifest_rejects_malformed_exact_counts(manifest, value):
    manifest["features"]["precision"]["turns"][0]["expect_occurrences"] = value

    errors = scenarios.validate_manifest(manifest)

    assert len(errors) == 1
    assert "expect_occurrences" in errors[0]


@pytest.mark.parametrize("value", [None, "", [], ["", "done"], ["  "], [1], [True], {}])
def test_manifest_rejects_malformed_order(manifest, value):
    manifest["features"]["precision"]["turns"][0]["expect_order"] = value

    errors = scenarios.validate_manifest(manifest)

    assert len(errors) == 1
    assert "expect_order" in errors[0]


@pytest.mark.parametrize(
    "value",
    [
        None,
        "1",
        True,
        False,
        -0.1,
        10.1,
        float("inf"),
        -float("inf"),
        float("nan"),
        [],
        {},
        10**500,
    ],
)
def test_manifest_rejects_nonfinite_out_of_range_or_boolean_stability(manifest, value):
    manifest["features"]["precision"]["turns"][0]["assert_stable_for"] = value

    errors = scenarios.validate_manifest(manifest)

    assert len(errors) == 1
    assert "assert_stable_for" in errors[0]


@pytest.mark.parametrize("seconds", [0, 0.0, 0.25, 10, 10.0])
@pytest.mark.parametrize(
    "assertions",
    [
        {"expect_occurrences": {"output": 1, "private-token": 0}},
        {"expect_order": ["first", "second", "first"]},
    ],
)
def test_precision_assertions_count_as_acceptance_evidence(manifest, seconds, assertions):
    payload = manifest["features"]["precision"]
    payload.update(
        validation_level="acceptance",
        acceptance_criteria=["Results are exact and ordered"],
        acceptance_artifacts=["Retained terminal history"],
    )
    payload["turns"][0] = {
        "wait": 0,
        "capture": "history",
        "assert_stable_for": seconds,
        **assertions,
    }
    payload["turns"][1] = {"wait": 0, "expect_not": ["private-token"]}

    assert scenarios.validate_manifest(manifest, strict_acceptance=True) == []


@pytest.mark.parametrize("value", [None, "", "all", True, [], {}])
def test_unknown_capture_modes_are_not_silently_treated_as_the_default(manifest, value):
    manifest["features"]["precision"]["turns"][0]["capture"] = value

    assert any("capture must be" in error for error in scenarios.validate_manifest(manifest))


@pytest.mark.parametrize(
    ("mode", "arguments"),
    [
        (None, ("capture-pane", "-p", "-S", "-500", "-t", "owned")),
        ("visible", ("capture-pane", "-p", "-t", "owned")),
        ("history", ("capture-pane", "-p", "-S", "-", "-t", "owned")),
    ],
)
def test_history_uses_all_retained_lines_without_changing_default_or_visible(
    monkeypatch, mode, arguments
):
    calls = []
    history = "\n".join(f"line-{index}" for index in range(700))

    def tmux(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout=history)

    monkeypatch.setattr(scenarios, "_tmux", tmux)

    assert (
        scenarios._capture_for_turn("owned", {} if mode is None else {"capture": mode}) == history
    )
    assert calls == [(arguments, {"timeout": 10})]


def test_history_evidence_reports_the_actual_finite_buffer_not_unbounded_history(monkeypatch):
    calls = []

    def tmux(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout="4096 612\n")

    monkeypatch.setattr(scenarios, "_tmux", tmux)
    evidence = scenarios._history_capture_metadata("owned")

    assert evidence["history_limit_lines"] == 4096
    assert evidence["retained_scrollback_lines"] == 612
    assert "evicted or cleared" in evidence["boundary"]
    assert calls[0][0] == (
        "display-message",
        "-p",
        "-t",
        "owned",
        "#{history_limit} #{history_size}",
    )


@pytest.mark.parametrize("output", ["", "unlimited 5", "4096", "4096 -1", "4096 5 extra"])
def test_missing_history_metadata_is_not_fabricated(monkeypatch, output):
    monkeypatch.setattr(scenarios, "_tmux", lambda *_a, **_kw: SimpleNamespace(stdout=output))

    with pytest.raises(RuntimeError, match="retained history limit"):
        scenarios._history_capture_metadata("owned")


@pytest.fixture
def terminal(monkeypatch, tmp_path):
    state = SimpleNamespace(clock=0.0, frame="ready\n› \n", samples=[], exists=lambda: True)

    def capture(*_args):
        state.samples.append(state.clock)
        return state.frame(state.clock) if callable(state.frame) else state.frame

    def sleep(seconds):
        assert 0 < seconds <= 0.5
        state.clock += seconds

    def forbidden_wall_clock():
        raise AssertionError("Acceptance windows must not use the wall clock")

    monkeypatch.setattr(scenarios.time, "monotonic", lambda: state.clock)
    monkeypatch.setattr(scenarios.time, "time", forbidden_wall_clock)
    monkeypatch.setattr(scenarios.time, "sleep", sleep)
    monkeypatch.setattr(scenarios, "_capture_for_turn", capture)
    monkeypatch.setattr(scenarios, "_session_exists", lambda _s: state.exists())

    def wait(turn, *, timeout=1.0, submitted_inputs=()):
        return scenarios._wait_for_assertions(
            "owned",
            turn,
            home=tmp_path / "home",
            repo=tmp_path / "repo",
            timeout=timeout,
            submitted_inputs=submitted_inputs,
        )

    state.wait = wait
    return state


@pytest.mark.parametrize(
    ("frame", "passed"),
    [
        ("› !echo result\n", False),
        ("› !echo result\nresult\n› \n", True),
        ("› !echo result\nresult\nresult\n› \n", False),
    ],
)
def test_exact_counts_reject_repeated_output_and_cannot_pass_on_echo(terminal, frame, passed):
    terminal.frame = frame

    actual, capture = terminal.wait({"send": "!echo result", "expect_occurrences": {"result": 1}})

    assert actual is passed
    assert capture == frame


def test_history_counts_remove_prior_wrapped_commands_even_without_a_current_send(terminal):
    command = "!printf 'prefix first-result\\n'\necho second-result"
    terminal.frame = (
        "› !printf 'prefix\n"
        "  first-result\\n'\n"
        "  echo second-result\n"
        "first-result\nsecond-result\n"
        "› /version\nversion: 1.0.0\n› \n"
    )
    passed, _ = terminal.wait(
        {
            "wait": 0,
            "capture": "history",
            "expect_occurrences": {"first-result": 1, "second-result": 1},
            "expect_order": ["first-result", "second-result", "version: 1.0.0"],
        },
        submitted_inputs=(command, "/version"),
    )

    assert passed


def test_wrapped_echoes_with_shared_prefixes_do_not_hide_real_following_output():
    commands = ("!echo shared prefix one", "!echo shared prefix two")
    output = scenarios._without_prompt_input(
        "› !echo shared\n  prefix two\none\ntwo\n",
        submitted_inputs=commands,
    )

    assert "prefix two" not in output
    assert output.count("one") == output.count("two") == 1


def test_explicit_draft_assertions_still_use_raw_text_but_counts_do_not(terminal):
    terminal.frame = "› unsent-draft\n"

    assert terminal.wait({"type": "unsent-draft", "expect_all": ["unsent-draft"]})[0]
    assert not terminal.wait({"type": "unsent-draft", "expect_occurrences": {"unsent-draft": 1}})[0]


@pytest.mark.parametrize(
    "negative",
    [{"expect_not": ["private-token"]}, {"expect_occurrences": {"private-token": 0}}],
)
def test_zero_and_privacy_checks_cannot_hide_a_token_in_the_echo(terminal, negative):
    terminal.frame = "› !echo private-token\nready\n› \n"

    passed, capture = terminal.wait(
        {
            "send": "!echo private-token",
            "expect_all": ["ready"],
            "assert_stable_for": 0.5,
            **negative,
        }
    )

    assert not passed
    assert capture == terminal.frame
    assert terminal.clock == 1.0  # No fully matching frame ever starts stability.


@pytest.mark.parametrize(
    ("text", "order", "passed"),
    [
        ("first\nsecond", ["first", "second"], True),
        ("second\nfirst", ["first", "second"], False),
        ("first", ["first", "second"], False),
        ("first", ["first", "first"], False),
        ("first first", ["first", "first"], True),
        ("[x.*]\na+b", ["[x.*]", "a+b"], True),
        ("xxx\naab", ["[x.*]", "a+b"], False),
        ("aaa", ["aa", "aa"], False),
    ],
)
def test_order_is_literal_sequential_and_nonoverlapping(terminal, text, order, passed):
    terminal.frame = text

    assert terminal.wait({"wait": 0, "expect_order": order})[0] is passed


def test_order_cannot_be_satisfied_by_an_echo_before_reversed_output(terminal):
    terminal.frame = "› !echo first second\nsecond\nfirst\n"

    assert not terminal.wait({"send": "!echo first second", "expect_order": ["first", "second"]})[0]


def test_counts_and_order_expand_literals_without_regex_interpretation(terminal, tmp_path):
    terminal.frame = f"{tmp_path / 'repo'}\n{tmp_path / 'home'}\nliteral.*\n"

    assert terminal.wait(
        {
            "wait": 0,
            "expect_occurrences": {"$REPO": 1, "$HOME": 1, "literal.*": 1},
            "expect_order": ["$REPO", "$HOME", "literal.*"],
        }
    )[0]


def test_fake_provider_expansion_includes_occurrence_keys():
    ref = scenarios.ScenarioRef(
        "features", "url", {"turns": [{"expect_occurrences": {"$FAKE_OPENAI_URL": 1}}]}
    )

    bound = scenarios._bind_fake_provider_url(ref, "http://127.0.0.1:12345/v1")

    assert bound.payload["turns"][0]["expect_occurrences"] == {"http://127.0.0.1:12345/v1": 1}
    assert ref.payload["turns"][0]["expect_occurrences"] == {"$FAKE_OPENAI_URL": 1}


@pytest.mark.parametrize("stable_for", [0.0, 0.25, 1.0])
def test_stability_observes_the_whole_interval_with_monotonic_time(terminal, stable_for):
    passed, _ = terminal.wait({"expect_occurrences": {"ready": 1}, "assert_stable_for": stable_for})

    assert passed
    assert terminal.clock == pytest.approx(stable_for)
    assert terminal.samples[-1] == pytest.approx(stable_for)
    if stable_for:
        assert len(terminal.samples) >= 4


def test_stability_restarts_after_a_positive_disappears(terminal):
    terminal.frame = lambda now: "missing" if 0.2 <= now < 0.5 else "ready"

    passed, _ = terminal.wait({"expect_all": ["ready"], "assert_stable_for": 1.0}, timeout=2.0)

    assert passed
    assert terminal.clock == pytest.approx(1.5)


def test_stability_restarts_after_an_exact_count_changes(terminal):
    terminal.frame = lambda now: "ready ready" if 0.2 <= now < 0.5 else "ready"

    passed, _ = terminal.wait(
        {"expect_occurrences": {"ready": 1}, "assert_stable_for": 1.0}, timeout=2.0
    )

    assert passed
    assert terminal.clock == pytest.approx(1.5)


@pytest.mark.parametrize(
    "negative",
    [{"expect_not": ["late-delivery"]}, {"expect_occurrences": {"late-delivery": 0}}],
)
def test_stability_fails_on_late_forbidden_output_even_if_it_would_disappear(terminal, negative):
    terminal.frame = lambda now: "ready\nlate-delivery" if 0.6 <= now < 0.8 else "ready"

    passed, capture = terminal.wait({"expect_all": ["ready"], "assert_stable_for": 1.0, **negative})

    assert not passed
    assert "late-delivery" in capture
    assert terminal.clock == pytest.approx(0.6)


def test_a_single_good_poll_or_shorter_timeout_cannot_satisfy_stability(terminal):
    assert not terminal.wait({"expect_all": ["ready"], "assert_stable_for": 1.0}, timeout=0.4)[0]
    assert terminal.clock == pytest.approx(0.4)


def test_a_vanished_session_cannot_complete_a_pending_stable_output_window(terminal):
    terminal.exists = lambda: terminal.clock < 0.5

    assert not terminal.wait({"expect_all": ["ready"], "assert_stable_for": 1.0})[0]


def test_stable_session_dead_assertions_require_continuous_absence(terminal):
    terminal.exists = lambda: 0.2 <= terminal.clock < 0.5

    assert terminal.wait({"expect_session_dead": True, "assert_stable_for": 0.5}, timeout=2.0)[0]
    assert terminal.clock == pytest.approx(1.0)


def test_non_opt_in_legacy_negatives_can_still_wait_for_transient_content_to_clear(terminal):
    terminal.frame = lambda now: "ready\ntransient" if now < 0.5 else "ready"

    assert terminal.wait({"expect_all": ["ready"], "expect_not": ["transient"]})[0]
    assert terminal.clock == 0.5


def test_compact_command_journey_has_exact_final_commits_not_just_a_proof_file():
    payload = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)["features"][
        "next-host-command-layout"
    ]
    final = payload["turns"][-1]

    assert final["wait"] == 0
    assert final["capture"] == "history"
    assert final["expect_occurrences"] == {
        "version: $RUNTIME_VERSION": 1,
        "package: koder": 1,
        "next-layout-ok": 1,
        "Command Response": 0,
        "Shell Mode": 0,
        "| ⚡ Koder |": 0,
        "│>": 0,
        "Build the project": 0,
        "[('": 0,
    }
    assert final["expect_order"] == [
        "version: $RUNTIME_VERSION",
        "package: koder",
        "next-layout-ok",
    ]
    assert "中文 draft before resize" in final["expect_all"]
    assert payload["post_assertions"] == [
        {"file_occurrences": ["$REPO/next-layout-proof.txt", {"next-layout-ok": 1}]}
    ]


@pytest.mark.parametrize(
    ("name", "turn_index", "forbidden"),
    [
        ("next-host-manual-cancel", 1, "next-raw-should-not"),
        ("next-host-cancel-recovery", 1, "next-cancel-must-not-complete"),
        ("next-host-stream-draft", -1, "↳ UNSENT_DRAFT_next_host"),
    ],
)
def test_next_cancellation_and_nondelivery_have_nonzero_observation_windows(
    name, turn_index, forbidden
):
    payload = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)["features"][name]
    turn = payload["turns"][turn_index]

    assert 0 < turn["assert_stable_for"] <= 10
    assert forbidden in turn["expect_not"]
    assert payload["post_assertions"]


def test_stdin_eof_regression_waits_for_result_without_rescue_keys_and_preserves_next_draft():
    payload = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)["features"][
        "next-host-stdin-eof"
    ]
    eof, draft, submitted = payload["turns"]

    assert eof["send"] == "!cat; printf 'stdin-closed\\n'"
    assert not {"type", "keys", "raw_hex", "wait"} & eof.keys()
    assert 0 < eof["timeout"] <= 6
    assert eof["expect_regex"] == ["(?m)^stdin-closed$"]
    assert eof["expect_occurrences"]["stdin-closed"] == 1
    assert eof["expect_tail_all"] == ["›"]
    assert draft["expect_all"] == [f"› {draft['type']}"]
    assert not {"send", "keys", "raw_hex"} & draft.keys()
    assert submitted["keys"] == ["Enter"]
    assert submitted["expect_regex"] == ["(?m)^stdin-followup-draft$"]
    assert submitted["expect_occurrences"]["stdin-followup-draft"] == 1
    assert submitted["expect_occurrences"]["stdin-closed"] == 1
    assert submitted["expect_order"] == ["stdin-closed", "stdin-followup-draft"]
    assert submitted["expect_tail_all"] == ["›"]
    assert submitted["capture"] == "history"
    assert 0 < submitted["timeout"] <= 6
    assert payload["post_assertions"] == [
        {"file_occurrences": ["$REPO/stdin-followup.txt", {"stdin-followup-draft": 1}]}
    ]


@pytest.mark.parametrize("newline", ["1b 5b 31 33 3b 32 75", "1b 5b 32 37 3b 32 3b 31 33 7e"])
def test_split_literal_and_shift_enter_submissions_are_retained_for_echo_filtering(newline):
    draft, sent = scenarios._track_submitted_inputs({"type": "first line"}, "")
    assert sent == ()
    draft, sent = scenarios._track_submitted_inputs({"raw_hex": newline}, draft)
    assert sent == ()
    draft, sent = scenarios._track_submitted_inputs(
        {"type": "second line", "keys": ["Enter"]}, draft
    )
    assert draft == ""
    assert sent == ("first line\nsecond line",)
    filtered = scenarios._without_prompt_input(
        "› first line\n  second line\nfirst line\nsecond line\n",
        submitted_inputs=sent,
    )
    assert filtered.count("first line") == filtered.count("second line") == 1


def test_literal_raw_keys_and_draft_browsing_preserve_submission_evidence():
    draft, _ = scenarios._track_submitted_inputs({"raw_hex": "21 70 77 64"}, "")
    draft, _ = scenarios._track_submitted_inputs({"keys": ["C-o", "Escape"]}, draft)

    assert scenarios._track_submitted_inputs({"keys": ["Enter"]}, draft) == ("", ("!pwd",))


def test_unknown_editing_does_not_guess_a_submission_and_explicit_send_reestablishes_it():
    draft, sent = scenarios._track_submitted_inputs({"type": "candidate", "keys": ["Up"]}, "")
    assert draft is None and sent == ()
    assert scenarios._track_submitted_inputs({"keys": ["Enter"]}, draft) == ("", ())
    assert scenarios._track_submitted_inputs({"send": "!echo explicit"}, draft) == (
        "",
        ("!echo explicit",),
    )


def _synthetic_receipt():
    return {
        "protocol_version": 1,
        "stage": "first_frame",
        "run_id": "synthetic-run",
        "requested_renderer": "next",
        "effective_renderer": "next",
        "ui_epoch": "synthetic-epoch",
        "pid": 1234,
        "runtime_python": scenarios.sys.executable,
        "columns": 160,
        "rows": 48,
    }


class _Reader:
    def __init__(self, *, hung=False, ignore_terminate=False):
        self.hung = hung
        self.ignore_terminate = ignore_terminate
        self.returncode = None
        self.calls = []

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        self.calls.append("wait")
        assert timeout == 5
        if self.hung and self.returncode is None:
            raise subprocess.TimeoutExpired(["owned-reader"], timeout)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def terminate(self):
        self.calls.append("terminate")
        if not self.ignore_terminate:
            self.returncode = -15

    def kill(self):
        self.calls.append("kill")
        self.returncode = -9


def test_raw_vt_retains_actual_bytes_and_joins_the_reader_without_launching_tmux(
    tmp_path, monkeypatch
):
    """Real owned cat/FIFO; a fake tmux writer sends synthetic bytes, no TUI."""
    home = tmp_path / "home"
    home.mkdir()
    receipt = tmp_path / "renderer.json"
    receipt.write_text(json.dumps(_synthetic_receipt()), encoding="utf-8")
    raw = b"\x1b[?25l\x1b[31mred\r\n\xff\x00\x1b[0m"
    writes = []
    calls = []

    def tmux(*args, **_kwargs):
        calls.append(args)
        if args[0] == "display-message":
            return SimpleNamespace(returncode=0, stdout="0\n")
        if args[:2] == ("pipe-pane", "-O"):
            command = shlex.split(args[-1])
            assert command[:3] == ["exec", "/bin/cat", ">"]
            writer = open(command[3], "wb", buffering=0)
            writes.append(writer)
            writer.write(raw)
        else:
            for writer in writes:
                writer.close()
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(scenarios, "_tmux", tmux)
    recording = scenarios._start_raw_vt("owned", home=home, receipt_output=receipt)
    try:
        assert stat.S_IMODE(recording.path.parent.stat().st_mode) == 0o700
        assert recording.path.parent.joinpath("output.fifo").is_fifo()
        scenarios._stop_raw_vt(recording)
        assert recording.process.poll() == 0
        output = tmp_path / "capture.vt"
        scenarios._copy_raw_vt(recording, output=output)
        assert output.read_bytes() == raw
        assert stat.S_IMODE(output.stat().st_mode) == 0o600
        metadata = json.loads(output.with_suffix(".vt.json").read_text())
        assert metadata["complete"] is True
        assert metadata["bytes"] == len(raw)
        assert metadata["renderer_receipt"] == _synthetic_receipt()
        assert "no startup coverage" in metadata["boundary"]
        assert "timestamps, video" in metadata["boundary"]
        assert calls[-1] == ("pipe-pane", "-t", "owned")
        assert all("-I" not in call for call in calls)
    finally:
        for writer in writes:
            writer.close()
        scenarios._stop_owned_process(recording.process)


def test_recording_never_replaces_someone_elses_existing_pipe(tmp_path, monkeypatch):
    receipt = tmp_path / "renderer.json"
    receipt.write_text(json.dumps(_synthetic_receipt()), encoding="utf-8")
    spawn = Mock()
    monkeypatch.setattr(scenarios.subprocess, "Popen", spawn)
    monkeypatch.setattr(scenarios, "_tmux", lambda *_a, **_kw: SimpleNamespace(stdout="1\n"))

    with pytest.raises(RuntimeError, match="existing pipe"):
        scenarios._start_raw_vt("owned", home=tmp_path, receipt_output=receipt)
    spawn.assert_not_called()


@pytest.mark.parametrize("error", [RuntimeError("attach failed"), KeyboardInterrupt()])
def test_failed_raw_capture_startup_closes_its_pipe_and_joins_the_unpublished_reader(
    tmp_path, monkeypatch, error
):
    receipt = tmp_path / "renderer.json"
    receipt.write_text(json.dumps(_synthetic_receipt()), encoding="utf-8")
    reader = _Reader(hung=True)
    calls, descriptors = [], []

    def spawn(_command, **kwargs):
        assert kwargs["stdin"] == subprocess.DEVNULL
        descriptors.append(kwargs["stdout"])
        return reader

    def tmux(*args, **_kwargs):
        calls.append(args)
        if args[:2] == ("pipe-pane", "-O"):
            raise error
        return SimpleNamespace(returncode=0, stdout="0\n")

    monkeypatch.setattr(scenarios.subprocess, "Popen", spawn)
    monkeypatch.setattr(scenarios, "_tmux", tmux)

    with pytest.raises(type(error)):
        scenarios._start_raw_vt("owned", home=tmp_path, receipt_output=receipt)

    assert calls[-1] == ("pipe-pane", "-t", "owned")
    assert reader.calls == ["terminate", "wait"]
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


@pytest.mark.parametrize("ignore_terminate", [False, True])
def test_raw_reader_timeout_joins_the_exact_owned_process_and_marks_bytes_partial(
    tmp_path, monkeypatch, ignore_terminate
):
    path = tmp_path / "raw.vt"
    path.write_bytes(b"\x1b[31mpartial")
    reader = _Reader(hung=True, ignore_terminate=ignore_terminate)
    recording = scenarios.RawVTCapture("owned", path, reader, _synthetic_receipt())
    calls = []
    monkeypatch.setattr(
        scenarios,
        "_tmux",
        lambda *args, **_kw: calls.append(args) or SimpleNamespace(returncode=0),
    )

    with pytest.raises(RuntimeError, match="partial bytes retained"):
        scenarios._stop_raw_vt(recording)

    expected = ["wait", "terminate", "wait"]
    if ignore_terminate:
        expected += ["kill", "wait"]
    assert reader.calls == expected
    assert reader.poll() is not None
    assert calls == [("pipe-pane", "-t", "owned")]
    output = tmp_path / "partial.vt"
    scenarios._copy_raw_vt(recording, output=output)
    assert output.read_bytes() == path.read_bytes()
    assert json.loads(output.with_suffix(".vt.json").read_text())["complete"] is False


def test_live_reader_cannot_publish_a_complete_or_partial_artifact(tmp_path):
    recording = scenarios.RawVTCapture(
        "owned", tmp_path / "raw.vt", _Reader(), _synthetic_receipt()
    )

    with pytest.raises(RuntimeError, match="live reader"):
        scenarios._copy_raw_vt(recording, output=tmp_path / "output.vt")
    assert not (tmp_path / "output.vt").exists()


@pytest.fixture
def isolated_run(tmp_path, monkeypatch):
    state = SimpleNamespace(calls=[], reader=_Reader(), home=None, waits=[])

    def prepare(root):
        home, repo = root / "home", root / "repo"
        home.mkdir()
        repo.mkdir()
        state.home = home
        return home, repo

    def launch(_home, _repo, _ref, *, receipt_output, **_kwargs):
        receipt_output.write_text(json.dumps(_synthetic_receipt()), encoding="utf-8")
        state.calls.append("launch")
        return "owned-session"

    def spawn(_command, **kwargs):
        state.calls.append("reader_start")
        os.write(kwargs["stdout"], b"\x1b[32msynthetic bytes\r\n")
        return state.reader

    def tmux(*args, **_kwargs):
        state.calls.append(args[0] + ("_start" if "-O" in args else ""))
        output = "8192 600\n" if args[-1] == "#{history_limit} #{history_size}" else "0\n"
        return SimpleNamespace(returncode=0, stdout=output)

    def wait(_session, turn, **kwargs):
        state.waits.append((copy.deepcopy(turn), kwargs["submitted_inputs"]))
        return True, "synthetic output\n"

    monkeypatch.setattr(scenarios, "_prepare_workspace", prepare)
    monkeypatch.setattr(scenarios, "_launch_session", launch)
    monkeypatch.setattr(scenarios, "_tmux", tmux)
    monkeypatch.setattr(scenarios, "_start_fake_openai", lambda *_a, **_kw: (object(), None))
    monkeypatch.setattr(
        scenarios, "_stop_fake_openai", lambda *_a: state.calls.append("provider_stop")
    )
    monkeypatch.setattr(
        scenarios, "_copy_fake_openai_log", lambda *_a, **_kw: state.calls.append("provider_log")
    )
    monkeypatch.setattr(scenarios, "_dispatch_turn_input_actions", lambda *_a: None)
    monkeypatch.setattr(scenarios, "_wait_for_assertions", wait)
    monkeypatch.setattr(scenarios.subprocess, "Popen", spawn)
    monkeypatch.setattr(scenarios.time, "sleep", lambda _s: None)
    state.ref = scenarios.ScenarioRef(
        "features",
        "precision-run",
        {"turns": [{"send": "!echo ready", "expect_occurrences": {"ready": 1}}]},
    )
    state.output = tmp_path / "captures"
    return state


@pytest.mark.parametrize("failure", [None, "turn", "post", "interrupt"])
def test_raw_artifact_is_copied_only_after_reader_join_and_before_workspace_cleanup(
    isolated_run, monkeypatch, failure
):
    state = isolated_run
    original_copy = scenarios._copy_raw_vt

    def copy_after_join(recording, **kwargs):
        assert recording.process.poll() == 0
        assert state.home.is_dir()
        state.calls.append("raw_copy")
        original_copy(recording, **kwargs)

    monkeypatch.setattr(scenarios, "_copy_raw_vt", copy_after_join)
    if failure in ("turn", "interrupt"):
        error = KeyboardInterrupt() if failure == "interrupt" else RuntimeError("turn failed")
        monkeypatch.setattr(scenarios, "_wait_for_assertions", Mock(side_effect=error))
    if failure == "post":
        monkeypatch.setattr(
            scenarios, "_run_post_assertions", Mock(side_effect=RuntimeError("post failed"))
        )

    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            scenarios.run_scenario(state.ref, output_dir=state.output, record_vt=True)
    else:
        assert scenarios.run_scenario(state.ref, output_dir=state.output, record_vt=True) is (
            failure is None
        )

    assert state.calls.index("pipe-pane") < state.calls.index("kill-session")
    assert state.calls.index("kill-session") < state.calls.index("raw_copy")
    assert "provider_stop" in state.calls and "provider_log" in state.calls
    assert not state.home.exists()
    assert (
        state.output / "features-precision-run.vt"
    ).read_bytes() == b"\x1b[32msynthetic bytes\r\n"
    assert (
        json.loads((state.output / "features-precision-run.vt.json").read_text())["complete"]
        is True
    )


def test_raw_cleanup_failure_does_not_skip_session_provider_or_partial_evidence(isolated_run):
    state = isolated_run
    state.reader.hung = True
    state.reader.ignore_terminate = True

    assert not scenarios.run_scenario(state.ref, output_dir=state.output, record_vt=True)

    assert state.reader.poll() == -9
    assert "kill-session" in state.calls and "provider_stop" in state.calls
    assert "raw_vt_cleanup" in (state.output / "features-precision-run-error.txt").read_text()
    assert (
        json.loads((state.output / "features-precision-run.vt.json").read_text())["complete"]
        is False
    )
    assert not state.home.exists()


def test_raw_copy_failure_still_leaves_all_owned_processes_closed(isolated_run, monkeypatch):
    state = isolated_run
    monkeypatch.setattr(scenarios, "_copy_raw_vt", Mock(side_effect=OSError("copy failed")))

    assert not scenarios.run_scenario(state.ref, output_dir=state.output, record_vt=True)
    assert state.reader.poll() == 0
    assert "kill-session" in state.calls and "provider_stop" in state.calls
    assert not state.home.exists()
    assert "raw_vt_artifact" in (state.output / "features-precision-run-error.txt").read_text()


def test_capture_is_opt_in_and_a_nonrecording_rerun_cannot_leave_stale_vt_evidence(isolated_run):
    state = isolated_run
    state.output.mkdir()
    for name in ("features-precision-run.vt", "features-precision-run.vt.json"):
        (state.output / name).write_bytes(b"old run")

    assert scenarios.run_scenario(state.ref, output_dir=state.output)
    assert "reader_start" not in state.calls
    assert not list(state.output.glob("*.vt*"))


def test_history_turn_persists_limit_metadata_and_receives_all_prior_literal_submissions(
    isolated_run,
):
    state = isolated_run
    state.ref.payload["turns"] += [
        {"type": "!printf 'next\\n'", "expect_all": ["next"]},
        {"keys": ["Enter"], "expect_occurrences": {"next": 1}},
        {"wait": 0, "capture": "history", "expect_occurrences": {"ready": 1, "next": 1}},
    ]

    assert scenarios.run_scenario(state.ref, output_dir=state.output)
    assert state.waits[-1][1] == ("!echo ready", "!printf 'next\\n'")
    evidence = json.loads((state.output / "features-precision-run-turn-4.history.json").read_text())
    assert evidence["history_limit_lines"] == 8192
    assert evidence["retained_scrollback_lines"] == 600


def test_record_vt_flag_is_forwarded_without_forcing_recording_on_default_runs(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        scenarios.sys,
        "argv",
        [
            "tmux_feature_scenarios.py",
            "--run",
            "fixture",
            "--record-vt",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert scenarios.parse_args().record_vt is True
    ref = scenarios.ScenarioRef("features", "fixture", {})
    run = Mock(return_value=True)
    monkeypatch.setattr(scenarios, "_load_manifest", lambda _p: {})
    monkeypatch.setattr(scenarios, "validate_manifest", lambda *_a, **_kw: [])
    monkeypatch.setattr(scenarios, "select_scenarios", lambda *_a: [ref])
    monkeypatch.setattr(scenarios.shutil, "which", lambda _n: "/synthetic/tmux")
    monkeypatch.setattr(scenarios, "run_scenario", run)

    assert scenarios.main() == 0
    run.assert_called_once_with(ref, output_dir=tmp_path, record_vt=True)


@pytest.mark.parametrize("strict", [False, True])
def test_check_entrypoint_validates_the_real_manifest_without_launching_a_terminal(
    monkeypatch, capsys, strict
):
    arguments = ["tmux_feature_scenarios.py", "--check"]
    if strict:
        arguments.append("--strict-acceptance")
    monkeypatch.setattr(scenarios.sys, "argv", arguments)
    tmux = Mock(side_effect=AssertionError("Manifest checks must not start tmux"))
    monkeypatch.setattr(scenarios, "_tmux", tmux)

    assert scenarios.main() == 0
    assert "manifest covers all runtime slash commands" in capsys.readouterr().out
    tmux.assert_not_called()


def test_raw_spawn_failure_closes_the_output_descriptor(tmp_path, monkeypatch):
    receipt = tmp_path / "renderer.json"
    receipt.write_text(json.dumps(_synthetic_receipt()), encoding="utf-8")
    descriptors = []

    def spawn(_command, **kwargs):
        descriptors.append(kwargs["stdout"])
        raise OSError("synthetic spawn failure")

    monkeypatch.setattr(scenarios.subprocess, "Popen", spawn)
    monkeypatch.setattr(scenarios, "_tmux", lambda *_a, **_kw: SimpleNamespace(stdout="0\n"))

    with pytest.raises(OSError, match="spawn failure"):
        scenarios._start_raw_vt("owned", home=tmp_path, receipt_output=receipt)
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


def test_raw_publication_wrapper_failure_closes_its_descriptor(tmp_path, monkeypatch):
    source = tmp_path / "source.vt"
    source.write_bytes(b"\x1b[31mbytes")
    reader = _Reader()
    reader.returncode = 0
    recording = scenarios.RawVTCapture("owned", source, reader, _synthetic_receipt())
    descriptors = []

    def fdopen(descriptor, _mode):
        descriptors.append(descriptor)
        raise OSError("synthetic file wrapper failure")

    monkeypatch.setattr(scenarios.os, "fdopen", fdopen)

    with pytest.raises(OSError, match="wrapper failure"):
        scenarios._copy_raw_vt(recording, output=tmp_path / "target.vt")
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


def test_raw_pipe_shutdown_failure_still_joins_the_reader(tmp_path, monkeypatch):
    reader = _Reader()
    recording = scenarios.RawVTCapture(
        "owned", tmp_path / "source.vt", reader, _synthetic_receipt()
    )
    monkeypatch.setattr(scenarios, "_tmux", Mock(side_effect=RuntimeError("close pipe failed")))

    with pytest.raises(RuntimeError, match="close pipe failed"):
        scenarios._stop_raw_vt(recording)

    assert reader.calls == ["wait"]
    assert reader.poll() == 0
    assert not recording.complete


def test_stability_restarts_after_order_stops_matching(terminal):
    terminal.frame = lambda now: "second first" if 0.2 <= now < 0.5 else "first second"

    passed, _ = terminal.wait(
        {"expect_order": ["first", "second"], "assert_stable_for": 1.0}, timeout=2.0
    )

    assert passed
    assert terminal.clock == pytest.approx(1.5)


@pytest.mark.parametrize("value", [None, "", {}, [], [" "], ["ready", ""], ["ready", 1], [True]])
def test_manifest_rejects_malformed_content_tail_assertions(manifest, value):
    manifest["features"]["precision"]["turns"][0]["expect_tail_all"] = value

    errors = scenarios.validate_manifest(manifest)

    assert len(errors) == 1
    assert "expect_tail_all" in errors[0]


@pytest.mark.parametrize("value", [None, 0, -1, True, False, 1.5, "3", [], {}])
def test_manifest_rejects_invalid_content_tail_windows(manifest, value):
    manifest["features"]["precision"]["turns"][0].update(
        expect_tail_all=["›"], expect_tail_window=value
    )

    errors = scenarios.validate_manifest(manifest)

    assert len(errors) == 1
    assert "expect_tail_window must be a positive integer" in errors[0]


def test_content_tail_window_requires_its_own_assertion(manifest):
    manifest["features"]["precision"]["turns"][0]["expect_tail_window"] = 3

    assert any(
        "expect_tail_window requires expect_tail_all" in error
        for error in scenarios.validate_manifest(manifest)
    )


@pytest.mark.parametrize("window", [None, 1, 6, 12])
def test_content_tail_alone_is_a_valid_explicit_acceptance_assertion(manifest, window):
    payload = manifest["features"]["precision"]
    payload.update(
        validation_level="acceptance",
        acceptance_criteria=["Inline composer is at the content tail"],
        acceptance_artifacts=["Visible capture"],
    )
    payload["turns"] = [
        {"wait": 0, "capture": "visible", "expect_tail_all": ["›"]},
        {"wait": 0, "expect_not": ["private-token"]},
    ]
    if window is not None:
        payload["turns"][0]["expect_tail_window"] = window

    assert "expect_tail_all" in scenarios.TURN_ASSERTION_KEYS
    assert scenarios.validate_manifest(manifest, strict_acceptance=True) == []


def test_content_tail_ignores_only_unused_trailing_rows_not_physical_bottom_contract():
    capture = "result\n›\nfooter\n" + "\n" * 40

    assert scenarios._tail_assertions_pass(capture, ["›", "footer"], window=2)
    assert not scenarios._bottom_assertions_pass(capture, ["›", "footer"], window=2)
    assert not scenarios._tail_assertions_pass(capture, ["result"], window=2)


def test_content_tail_retains_interior_blank_rows_and_literal_content_spacing():
    capture = "\nold-marker\n\n\n  ›\n footer  \n \n\t\n"

    assert scenarios._tail_assertions_pass(capture, ["  ›", " footer  "], window=2)
    # Filtering all empty rows would incorrectly bring old-marker into window=3.
    assert not scenarios._tail_assertions_pass(capture, ["old-marker"], window=3)
    assert scenarios._tail_assertions_pass("alpha  \n \n\t\n", ["alpha  "], window=1)


@pytest.mark.parametrize("capture", ["", "\n" * 48, " \n\t\n"])
def test_blank_panes_cannot_satisfy_content_tail_assertions(capture):
    assert not scenarios._tail_assertions_pass(capture, ["›"], window=6)


def test_content_tail_evaluation_expands_literals_and_preserves_raw_input(terminal, tmp_path):
    terminal.frame = f"› !echo draft\n{tmp_path / 'repo'}\n" + "\n" * 40

    assert terminal.wait(
        {
            "send": "!echo draft",
            "expect_tail_all": ["› !echo draft", "$REPO"],
            "expect_tail_window": 2,
        }
    )[0]


def test_stdin_eof_oracle_accepts_the_observed_inline_shape_without_rescue_input(terminal):
    # Minimal reproduction of the parent's saved capture, not a new live run.
    terminal.frame = (
        "Setup Recommended\n"
        "› !cat; printf 'stdin-closed\\n'\n"
        "stdin-closed\n"
        "›\n"
        " Model: gpt-4.1 | Dir: fixture/repo\n" + "\n" * 40
    )
    turn = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)["features"]["next-host-stdin-eof"][
        "turns"
    ][0]

    passed, capture = terminal.wait(turn)

    assert passed and capture == terminal.frame
    assert terminal.clock == 0.5
    physical = {**turn, "expect_bottom_all": turn["expect_tail_all"]}
    physical.pop("expect_tail_all")
    assert not terminal.wait(physical)[0]


@pytest.mark.parametrize("prompt", ["›", "  ›", "› "])
def test_next_readiness_accepts_the_empty_composer_after_tmux_trims_spaces(prompt):
    assert scenarios._prompt_is_visible(f"result\n{prompt}\nfooter\n")


@pytest.mark.parametrize("value", [False, 1, "true", None])
def test_manifest_rejects_a_non_true_await_ready(manifest, value):
    manifest["features"]["precision"]["turns"][0]["await_ready"] = value

    errors = scenarios.validate_manifest(manifest)

    assert len(errors) == 1 and "await_ready may only be true" in errors[0]


@pytest.mark.parametrize(
    ("turn", "waits"),
    [
        ({"resize": {"width": 60, "height": 16}}, False),
        ({"wait": 1}, False),
        ({"await_ready": True, "resize": {"width": 60, "height": 16}}, True),
        ({"type": "draft"}, True),
    ],
)
def test_only_input_or_await_ready_turns_wait_for_initialization(monkeypatch, turn, waits):
    waited = []
    monkeypatch.setattr(scenarios, "_wait_for_initialized_runtime", waited.append)
    monkeypatch.setattr(scenarios, "_type_text", lambda *_a: None)

    scenarios._dispatch_turn_input_actions("fixture", turn)

    assert waited == (["fixture"] if waits else [])


def test_late_resize_journey_resizes_only_after_the_ui_is_ready():
    turns = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)["features"][
        "next-eight-subagent-progress-late-resize"
    ]["turns"]
    resizes = [turn for turn in turns if "resize" in turn]
    # Every resize before the final history check happens after startup.
    assert all(turn.get("await_ready") is True for turn in resizes[:-1])
    assert {turn["resize"]["height"] for turn in resizes} == {16}
    for turn in turns:
        if turn.get("capture") == "history":
            counts = turn["expect_occurrences"]
            assert counts[" · Working · "] == 0 and counts["Initializing runtime"] == 0
            assert all(
                counts[f"Inspect sample {name} ·"] == 1
                for name in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
            )


@pytest.mark.parametrize("notice", ["Initializing runtime · compose a draft", "Loading tools…"])
def test_turn_input_waits_for_the_live_initialization_notice_to_clear(monkeypatch, notice):
    # The composer is editable early, but input sent now would race startup.
    clock = [0.0]
    frames = [f"header\n{notice}\n› \nfooter\n"] * 3 + ["header\n› \nfooter\n"]
    monkeypatch.setattr(scenarios.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(scenarios.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(scenarios, "_session_exists", lambda _s: True)
    monkeypatch.setattr(scenarios, "_capture_visible", lambda _s: frames.pop(0))

    assert scenarios._prompt_is_visible(f"header\n{notice}\n› \nfooter\n")
    scenarios._wait_for_initialized_runtime("fixture")
    assert frames == [] and clock[0] == pytest.approx(0.75)
    assert not scenarios._runtime_initializing("header\nInitialization failed\n› \n")


def test_journeys_use_content_tail_and_no_bare_empty_prompt_literals():
    refs = scenarios._scenario_refs(scenarios._load_manifest(scenarios.DEFAULT_MANIFEST))
    migrated = {}
    for ref in refs:
        for turn in ref.payload["turns"]:
            assert "expect_bottom_all" not in turn and "expect_bottom_window" not in turn
            assert "› " not in turn.get("expect_all", []) + turn.get("expect_tail_all", [])
            if "expect_tail_all" in turn:
                migrated[ref.name] = migrated.get(ref.name, 0) + 1
    assert migrated == {
        "next-host-stdin-eof": 2,
        "next-fixed-bottom-error-history": 3,
        "next-fixed-bottom-subagent-progress": 4,
        "next-eight-subagent-progress": 7,
        "next-eight-subagent-progress-late-resize": 7,
        "next-retry-http429": 3,
        "next-retry-http503": 3,
        "next-retry-disconnect": 5,
        "next-responses-retry-http429": 3,
        "next-responses-retry-http503": 3,
        "next-responses-disconnect": 5,
        "next-responses-failed": 5,
        "next-approval-allow-once": 1,
        "next-approval-concurrent": 1,
        "next-approval-cancel": 1,
        "next-approval-ctrl-d": 1,
        # P6 UX acceptance (WP10): composer/status tails, not physical rows.
        "next-ux-history-recall": 5,
        "next-ux-approval-singlekey": 1,
        "next-ux-ctrl-c-ladder": 2,
        "next-ux-help-markup": 1,
        "next-ux-stderr-contained": 2,
        "next-ux-pager": 2,
        # Former fixed-bottom journeys: the prompt returning at the content tail.
        "clear": 3,
        "config": 2,
        "rewind": 1,
        "in-process-discussion": 3,
        "onboarding-session-env-startup": 1,
        "sandbox-backends": 1,
        "sandbox-hosted-backend-status": 1,
        # Composer liveness anchored to the last rows, not a bare echo-matching `›`.
        "terminal-resize-reflow": 4,
        "slash-completion": 1,
        "onboarding-missing-credential-startup": 1,
        "next-ux-resize-clean": 4,
    }


_DONE_CHILD = "  ● Inspect sample {} · Done · 1 tool use · 3.1s"


@pytest.mark.parametrize(
    ("rows", "passed"),
    [
        ([_DONE_CHILD.format("alpha"), _DONE_CHILD.format("beta")], True),
        ([_DONE_CHILD.format("alpha")], False),
        ([_DONE_CHILD.format("alpha"), "  ● Inspect sample beta · Done · 3.1s"], False),
        ([_DONE_CHILD.format("alpha"), "  ● Inspect sample beta · Read · 1 tool use · 3s"], False),
        ([_DONE_CHILD.format("alpha"), "  ● Inspect sample beta · Failed · 1 tool use"], False),
        ([_DONE_CHILD.format(name) for name in ("alpha", "beta", "alpha", "beta")], False),
    ],
)
def test_next_agent_history_oracle_requires_truthful_exact_status_counts(terminal, rows, passed):
    block = "\n".join(["● Agent 2 tasks · 3.1s", *rows])
    terminal.frame = f"{block}\nparent response after delegated work\n›\n sonnet-4-6\n" + "\n" * 30
    payload = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)["features"][
        "next-fixed-bottom-subagent-progress"
    ]
    final = payload["turns"][-1]

    assert final["expect_occurrences"]["● Agent 2 tasks"] == 1
    assert final["expect_occurrences"][" · Done · 1 tool use"] == 2
    assert terminal.wait(final)[0] is passed


def _next_stream_draft_final_turn():
    turn = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)["features"][
        "next-host-stream-draft"
    ]["turns"][-1]
    assert turn["keys"] == ["Escape"]
    return turn


def test_stability_waits_for_async_modal_closure_before_starting_its_interval(terminal):
    desired = "next-host-final\n› UNSENT_DRAFT_next_host 中文\n"
    terminal.frame = lambda now: desired + ("Transcript · history\n" if now < 0.2 else "")

    assert terminal.wait(_next_stream_draft_final_turn(), timeout=2.0)[0]
    assert terminal.clock == pytest.approx(1.2)


def test_a_modal_reappearing_after_the_desired_mode_is_reached_fails_immediately(terminal):
    desired = "next-host-final\n› UNSENT_DRAFT_next_host 中文\n"
    terminal.frame = lambda now: desired + ("Transcript · history\n" if now >= 0.2 else "")

    passed, capture = terminal.wait(_next_stream_draft_final_turn(), timeout=2.0)

    assert not passed and "Transcript ·" in capture
    assert terminal.clock == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("assertions", "unready"),
    [
        ({"expect_all": ["ready"]}, "pending"),
        ({"expect_occurrences": {"ready": 1}}, "ready ready"),
        ({"expect_order": ["first", "second"]}, "second first"),
        ({"expect_tail_all": ["›"], "expect_tail_window": 2}, "first\nready\nsecond\nfooter"),
    ],
)
def test_stability_does_not_begin_until_all_assertion_kinds_match(terminal, assertions, unready):
    desired = "first\nready\nsecond\n›\nfooter\n"
    # First the positive/count/order/tail gate is incomplete without a negative
    # token. Only later does the old modal appear: an incorrectly early latch
    # would reject it before the first fully matching frame.
    terminal.frame = lambda now: (
        unready + ("\nTranscript · old" if now >= 0.2 else "") if now < 0.5 else desired
    )

    passed, _ = terminal.wait(
        {**assertions, "expect_not": ["Transcript ·"], "assert_stable_for": 1.0}, timeout=2.0
    )

    assert passed
    assert terminal.clock == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("assertions", "unready"),
    [
        ({"expect_all": ["ready"]}, "pending"),
        ({"expect_occurrences": {"ready": 1}}, "ready ready"),
        ({"expect_order": ["first", "second"]}, "second first"),
        ({"expect_tail_all": ["›"], "expect_tail_window": 2}, "first\nready\nsecond\nfooter"),
    ],
)
@pytest.mark.parametrize(
    "negative",
    [{"expect_not": ["late-delivery"]}, {"expect_occurrences": {"late-delivery": 0}}],
)
def test_resetting_stability_cannot_erase_a_later_forbidden_frame(
    terminal, assertions, unready, negative
):
    desired = "first\nready\nsecond\n›\nfooter\n"

    def frame(now):
        if now < 0.2 or now >= 0.6:
            return desired
        return unready + ("\nlate-delivery" if now >= 0.5 else "")

    terminal.frame = frame
    turn = {**assertions, "assert_stable_for": 1.0}
    for key, value in negative.items():
        turn[key] = {**turn.get(key, {}), **value} if key == "expect_occurrences" else value

    passed, capture = terminal.wait(turn, timeout=2.0)

    assert not passed and "late-delivery" in capture
    assert terminal.clock == pytest.approx(0.5)


def test_content_tail_mismatch_resets_the_continuous_stability_timer(terminal):
    desired = "ready\n›\nfooter\n"
    terminal.frame = lambda now: desired + ("extra\nextra\n" if 0.2 <= now < 0.5 else "\n" * 20)

    assert terminal.wait(
        {
            "expect_all": ["ready"],
            "expect_tail_all": ["›", "footer"],
            "expect_tail_window": 2,
            "assert_stable_for": 1.0,
        },
        timeout=2.0,
    )[0]
    assert terminal.clock == pytest.approx(1.5)
