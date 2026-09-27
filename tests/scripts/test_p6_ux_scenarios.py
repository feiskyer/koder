"""P6 UX acceptance scenarios assert structure and counts, not pixels."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from scripts import tmux_feature_scenarios as scenarios
from scripts.fake_openai_chat_server import _UX_SCENARIO
from scripts.tmux_feature_scenarios import DEFAULT_MANIFEST, _load_manifest, validate_manifest

# next-ux-resize-clean is the next port of the retired legacy-ux-resize-clean.
P6_SCENARIOS = (
    "next-ux-queue-autosend",
    "next-ux-history-recall",
    "next-ux-markdown-fidelity",
    "next-ux-resize-clean",
    "next-ux-tool-grammar",
    "next-ux-logic-failure",
    "next-ux-approval-singlekey",
    "next-ux-ctrl-c-ladder",
    "next-ux-retry-visible",
    "next-ux-help-markup",
    "next-ux-stderr-contained",
    "next-ux-pager",
)


@pytest.fixture(scope="module")
def manifest():
    return _load_manifest(DEFAULT_MANIFEST)


def _turn_values(payload, key):
    for turn in payload["turns"]:
        value = turn.get(key)
        if isinstance(value, list):
            yield from value
        elif isinstance(value, dict):
            yield from value


def test_all_p6_scenarios_exist_as_acceptance_journeys(manifest):
    features = manifest["features"]
    assert "legacy-ux-resize-clean" not in features
    for name in P6_SCENARIOS:
        payload = features[name]
        assert "renderer" not in payload
        assert payload["validation_level"] == "acceptance"
        assert payload["fake_openai"]["scenario"] == _UX_SCENARIO
        assert payload["fake_openai"]["port"] == 0
    assert validate_manifest(manifest, strict_acceptance=True) == []


def test_p6_scenarios_include_negative_or_count_oracles(manifest):
    for name in P6_SCENARIOS:
        payload = manifest["features"][name]
        negatives = list(_turn_values(payload, "expect_not"))
        counts = [
            count
            for turn in payload["turns"]
            for count in (turn.get("expect_occurrences") or {}).values()
        ]
        post = payload.get("post_assertions", [])
        assert negatives or counts or post, name


def test_queue_autosend_proves_exactly_once_delivery_and_held_cancel(manifest):
    payload = manifest["features"]["next-ux-queue-autosend"]
    (occurrences,) = [a["file_occurrences"][1] for a in payload["post_assertions"]]
    assert occurrences['"user": "QUEUED_AUTOSEND_P6"'] == 1
    assert occurrences['"user": "QUEUED_HELD_P6"'] == 0
    held = payload["turns"][-2]
    # Ctrl+C keeps (§13.1 D1); Esc with a pending steer would send it.
    assert held["keys"] == ["C-c"]
    assert "Queued (1) · enter send · alt+↑ edit" in held["expect_all"]
    # Exiting with a held message warns instead of dropping it silently.
    exit_turn = payload["turns"][-1]
    assert payload["remain_on_exit"] is True
    assert exit_turn["keys"] == ["C-d"]
    assert "1 queued message not sent" in exit_turn["expect_all"]


def test_colour_oracles_pin_a_theme_and_use_ansi_captures(manifest):
    features = manifest["features"]
    md = features["next-ux-markdown-fidelity"]
    assert md["env"]["KODER_UI_THEME"] == "dark"
    ansi_turn = next(turn for turn in md["turns"] if turn.get("capture_ansi"))
    assert {"\x1b[40m", "48;2;39;40;34"} <= set(ansi_turn["expect_not"])
    logic = features["next-ux-logic-failure"]
    assert logic["env"]["KODER_UI_THEME"] == "ansi"
    assert any(turn.get("capture_ansi") for turn in logic["turns"])


def test_ctrl_c_ladder_retains_the_dead_pane_for_the_exit_summary(manifest):
    payload = manifest["features"]["next-ux-ctrl-c-ladder"]
    assert payload["remain_on_exit"] is True
    assert "Resume: koder --resume " in payload["turns"][-1]["expect_all"]


def test_capture_ansi_uses_escape_capture_only_when_requested(monkeypatch):
    calls = []

    def tmux(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(stdout="frame")

    monkeypatch.setattr(scenarios, "_tmux", tmux)
    scenarios._capture_for_turn("s", {"capture": "visible", "capture_ansi": True})
    scenarios._capture_for_turn("s", {"capture": "history", "capture_ansi": True})
    scenarios._capture_for_turn("s", {"capture": "visible"})
    assert calls == [
        ("capture-pane", "-p", "-e", "-t", "s"),
        ("capture-pane", "-p", "-e", "-S", "-", "-t", "s"),
        ("capture-pane", "-p", "-t", "s"),
    ]


@pytest.mark.parametrize(
    ("turn_patch", "message"),
    [
        ({"capture_ansi": False}, "capture_ansi must be true"),
        ({"capture_ansi": True, "capture": None}, "capture_ansi must be true"),
    ],
)
def test_manifest_rejects_malformed_capture_ansi(manifest, turn_patch, message):
    broken = copy.deepcopy(manifest)
    turn = broken["features"]["next-ux-help-markup"]["turns"][0]
    for key, value in turn_patch.items():
        if value is None:
            turn.pop(key, None)
        else:
            turn[key] = value
    assert any(message in error for error in validate_manifest(broken))


def test_manifest_rejects_non_true_remain_on_exit(manifest):
    broken = copy.deepcopy(manifest)
    broken["features"]["next-ux-help-markup"]["remain_on_exit"] = "yes"
    assert any("remain_on_exit must be true" in error for error in validate_manifest(broken))
