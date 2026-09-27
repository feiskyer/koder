"""Pure approval evidence checks; no application, tmux, or SDK is launched."""

import copy
import json
import sqlite3
import subprocess
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import fake_openai_chat_server as fixture
from scripts import tmux_feature_scenarios as scenarios

_SETTLED_APPROVAL_TARGETS = [
    ("next-approval-allow-once", "allow"),
    ("next-approval-concurrent", "deny"),
    ("next-approval-concurrent", "allow"),
    ("next-approval-cancel", "interrupt"),
    ("next-approval-ctrl-d", "interrupt"),
]


def _settled_approval_capture(name):
    payload = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)["features"][name]
    turn = next(turn for turn in payload["turns"] if turn.get("approval_checkpoint") == "settled")
    mode = payload["fake_openai"]["scenario"]
    headers = {}
    lines = [
        f"› {fixture._APPROVAL_PROMPT}",
        "streaming fixture line 1 streaming fixture line 2",
    ]
    for target, call in zip(
        fixture._APPROVAL_SCENARIOS[mode], fixture._approval_calls(mode), strict=True
    ):
        command = json.loads(call["function"]["arguments"])["command"]
        result = (
            "ALLOW_OK"
            if target == "allow"
            else "Permission denied for run_shell: command may mutate filesystem or execute code"
        )
        headers[target] = f"● Ran {command} · 1.2s\n  └ {result}"
        lines.append(headers[target])
        verdict = "✔ Allowed once" if target == "allow" else "✗ Denied"
        lines.append(f"{verdict}: run_shell {command}")
    lines.extend(
        [
            payload["fake_openai"]["response"],
            "",
            f"› {fixture._APPROVAL_DRAFT}",
            " Model: koder-fixture",
        ]
    )
    return turn, headers, "\n".join(lines)


@pytest.fixture
def approval_capture_oracle(monkeypatch, tmp_path):
    """Exercise the real manifest/count/stability oracle without a terminal."""
    clock = [0.0]
    frame = [""]
    monkeypatch.setattr(scenarios.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        scenarios.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(scenarios, "_session_exists", lambda _session: True)
    monkeypatch.setattr(scenarios, "_capture_for_turn", lambda *_args: frame[0])
    monkeypatch.setattr(scenarios, "_expand_scenario_text", lambda text, **_kw: text)

    def check(turn, capture):
        clock[0], frame[0] = 0.0, capture
        return scenarios._wait_for_assertions(
            "owned",
            turn,
            home=tmp_path / "home",
            repo=tmp_path / "repo",
            timeout=2,
            submitted_inputs=(fixture._APPROVAL_PROMPT,),
        )[0]

    return check


@pytest.mark.parametrize("name", sorted({name for name, _target in _SETTLED_APPROVAL_TARGETS}))
def test_round1_valid_final_tool_rows_still_pass(name, approval_capture_oracle):
    turn, _headers, capture = _settled_approval_capture(name)
    assert approval_capture_oracle(turn, capture)


@pytest.mark.parametrize("name,target", _SETTLED_APPROVAL_TARGETS)
@pytest.mark.parametrize("status", ["", "Waiting for approval", "Interrupted", "Blocked"])
def test_round1_settled_capture_rejects_extra_nonterminal_tool_row(
    name, target, status, approval_capture_oracle
):
    turn, headers, capture = _settled_approval_capture(name)
    prefix = headers[target].split(" · ", 1)[0]
    # A running row has no result line; other non-terminal rows carry a status note.
    stale = f"{prefix}\n  └ {status}" if status else prefix
    mutated = capture.replace(headers[target], stale + "\n" + headers[target], 1)
    assert not approval_capture_oracle(turn, mutated)


@pytest.mark.parametrize("name", sorted({name for name, _target in _SETTLED_APPROVAL_TARGETS}))
def test_round1_settled_capture_rejects_an_extra_unissued_tool_row(name, approval_capture_oracle):
    turn, _headers, capture = _settled_approval_capture(name)
    mutated = "● Ran printf 'unexpected' > other-target.txt\n" + capture
    assert not approval_capture_oracle(turn, mutated)


@pytest.mark.parametrize("name,target", _SETTLED_APPROVAL_TARGETS)
def test_round1_duplicate_terminal_or_missing_final_row_remains_rejected(
    name, target, approval_capture_oracle
):
    turn, headers, capture = _settled_approval_capture(name)
    assert not approval_capture_oracle(
        turn, capture.replace(headers[target], headers[target] + "\n" + headers[target], 1)
    )
    assert not approval_capture_oracle(
        turn,
        capture.replace(headers[target], headers[target].split(" · ", 1)[0], 1),
    )


def test_round1_already_dead_application_cannot_claim_normal_exit(tmp_path, monkeypatch):
    clear, submit = Mock(), Mock()
    monkeypatch.setattr(scenarios, "_session_exists", lambda _session: False)
    monkeypatch.setattr(scenarios, "_approval_pid_alive", lambda _pid: False)
    monkeypatch.setattr(scenarios, "_send_raw_hex", clear)
    monkeypatch.setattr(scenarios, "_send", submit)
    with pytest.raises(RuntimeError):
        scenarios._retire_approval_application(
            "owned",
            repo=tmp_path,
            owned={101, 102},
            graceful=True,
            hangup=False,
            application_pid=101,
        )
    clear.assert_not_called()
    submit.assert_not_called()
    evidence = json.loads((tmp_path / "approval-application-cleanup.json").read_text())
    assert evidence["closure"] != "normal-exit"
    assert evidence["initial_session_live"] is False
    assert evidence["exit_submitted"] is False
    assert evidence["normal_exit_observed"] is False


def test_round1_failed_exit_submission_cannot_claim_normal_exit(tmp_path, monkeypatch):
    alive = [True]
    monkeypatch.setattr(scenarios, "_session_exists", lambda _session: alive[0])
    monkeypatch.setattr(scenarios, "_approval_pid_alive", lambda pid: pid == 101 and alive[0])
    monkeypatch.setattr(scenarios, "_send_raw_hex", Mock())

    def fail_submission(*_args, **_kwargs):
        alive[0] = False
        raise RuntimeError("exit submission failed")

    monkeypatch.setattr(scenarios, "_send", fail_submission)
    with pytest.raises(RuntimeError, match="exit submission failed"):
        scenarios._retire_approval_application(
            "owned",
            repo=tmp_path,
            owned={101, 102},
            graceful=True,
            hangup=False,
            application_pid=101,
        )
    evidence = json.loads((tmp_path / "approval-application-cleanup.json").read_text())
    assert evidence["closure"] != "normal-exit"
    assert evidence["exit_submitted"] is False
    assert evidence["normal_exit_observed"] is False


@pytest.mark.parametrize("failure", ["dead-application", "closed-after-clear", "no-retirement"])
def test_round1_normal_exit_requires_the_complete_live_transition(tmp_path, monkeypatch, failure):
    alive = [True]
    clock = [0.0]
    clear, submit = Mock(), Mock()
    monkeypatch.setattr(scenarios.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        scenarios.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(scenarios, "_session_exists", lambda _session: alive[0])
    monkeypatch.setattr(
        scenarios,
        "_approval_pid_alive",
        lambda pid: pid == 101 and alive[0] and failure != "dead-application",
    )

    def kill_session(*args, **_kwargs):
        assert args[:3] == ("kill-session", "-t", "owned")
        alive[0] = False
        return subprocess.CompletedProcess(args, 0, "", "")

    if failure == "closed-after-clear":
        clear.side_effect = lambda *_a, **_kw: alive.__setitem__(0, False)
    monkeypatch.setattr(scenarios, "_send_raw_hex", clear)
    monkeypatch.setattr(scenarios, "_send", submit)
    monkeypatch.setattr(scenarios, "_tmux", kill_session)
    with pytest.raises(RuntimeError):
        scenarios._retire_approval_application(
            "owned",
            repo=tmp_path,
            owned={101, 102},
            graceful=True,
            hangup=False,
            application_pid=101,
        )
    evidence = json.loads((tmp_path / "approval-application-cleanup.json").read_text())
    assert evidence["initial_session_live"] is True
    assert evidence["initial_application_live"] == (failure != "dead-application")
    assert evidence["exit_submitted"] == (failure == "no-retirement")
    assert evidence["normal_exit_observed"] is False
    assert evidence["closure"] == "failure-cleanup"
    assert evidence["session_absent"] and not evidence["surviving_pids"]
    if failure != "no-retirement":
        submit.assert_not_called()


@pytest.mark.parametrize("failed_key", ["15", "Enter"])
def test_round1_normal_exit_checks_actual_input_transport(tmp_path, monkeypatch, failed_key):
    alive = [True]
    key_calls = []
    monkeypatch.setattr(scenarios.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(scenarios, "_session_exists", lambda _session: alive[0])
    monkeypatch.setattr(scenarios, "_approval_pid_alive", lambda pid: pid == 101 and alive[0])

    def tmux(*args, **kwargs):
        if args[0] == "send-keys":
            key_calls.append((args[-1], kwargs.get("check", False)))
            if args[-1] == failed_key:
                alive[0] = False
                if kwargs.get("check"):
                    raise subprocess.CalledProcessError(1, ["tmux", *args])
                return subprocess.CompletedProcess(args, 1, "", "failed submission")
        return subprocess.CompletedProcess(args, 0, "1" if args[0] == "display-message" else "", "")

    monkeypatch.setattr(scenarios, "_tmux", tmux)
    with pytest.raises(subprocess.CalledProcessError):
        scenarios._retire_approval_application(
            "owned",
            repo=tmp_path,
            owned={101, 102},
            graceful=True,
            hangup=False,
            application_pid=101,
        )
    assert key_calls[-1] == (failed_key, True)
    evidence = json.loads((tmp_path / "approval-application-cleanup.json").read_text())
    assert evidence["initial_session_live"] and evidence["initial_application_live"]
    assert not evidence["exit_submitted"] and not evidence["normal_exit_observed"]
    assert evidence["closure"] == "failure-cleanup"


def test_approval_manifest_adds_only_explicit_next_journeys(monkeypatch):
    manifest = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)
    names = {
        "next-approval-allow-once",
        "next-approval-concurrent",
        "next-approval-cancel",
        "next-approval-ctrl-d",
        "next-approval-hangup",
    }
    assert names <= manifest["features"].keys()
    monkeypatch.setattr(
        scenarios, "_harness_command_names", lambda: set(manifest["slash_commands"])
    )
    assert scenarios.validate_manifest(manifest, strict_acceptance=True) == []
    for name in names:
        payload = manifest["features"][name]
        assert "renderer" not in payload
        assert payload["cli_args"] == ["--session", name]
        assert payload["fake_openai"]["scenario"] in fixture._APPROVAL_SCENARIOS
        assert payload["fake_openai"]["port"] == 0
        assert not payload.get("prelaunch_files")
        assert not any("PERMISSION" in key or "SANDBOX" in key for key in payload["env"])
        assert any(turn.get("approval_checkpoint") == "pending" for turn in payload["turns"])
        assert "EOF" not in payload["purpose"] or "not" in payload["purpose"]


def test_approval_hook_setup_does_not_grant_permissions(tmp_path):
    home, repo = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    repo.mkdir()
    scenarios._prepare_approval_fixture(home=home, repo=repo, mode="approval_concurrent")
    settings = json.loads((home / ".koder/settings.json").read_text())
    assert set(settings) == {"hooks"}
    assert set(settings["hooks"]) == {"PermissionRequest", "PermissionDenied", "PostToolUse"}
    for groups in settings["hooks"].values():
        assert len(groups) == 1 and groups[0]["matcher"] == "^run_shell$"
        hook = groups[0]["hooks"][0]
        assert set(hook) == {"type", "command", "timeout"}
        assert "--record-approval-hook" in hook["command"]
        assert "--offline" in hook["command"]
    assert not (home / ".koder/permissions.json").exists()
    with pytest.raises((ValueError, FileExistsError)):
        scenarios._prepare_approval_fixture(home=home, repo=repo, mode="approval_concurrent")


def test_approval_workspace_matches_the_resolved_execution_cwd(tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    observed = []

    def prepare(root):
        observed.append(root)
        raise ValueError("stop before any application or provider startup")

    monkeypatch.setattr(scenarios, "_prepare_workspace", prepare)
    monkeypatch.setattr(
        scenarios.tempfile,
        "TemporaryDirectory",
        lambda **_kw: SimpleNamespace(name=str(alias), cleanup=lambda: None),
    )
    ref = scenarios.ScenarioRef(
        "features",
        "approval-path",
        {
            "fake_openai": {"scenario": "approval_allow_once"},
            "turns": [],
        },
    )
    assert not scenarios.run_scenario(ref, output_dir=tmp_path / "output")
    assert observed == [real.resolve()]


APPROVAL_NO = "No, and tell Koder what to do instead (n / esc)"


def approval_block(command, selected=1):
    rows = ["Yes, once (y)", f"Yes, always for `run_shell({command})` (a)", APPROVAL_NO]
    return "\n".join(
        [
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
    )


ALLOW_COMMAND = "printf 'APPROVAL_ALLOW\\n' >> approval-allow.txt && printf 'ALLOW_OK\\n'"
STATUS = "\n koder-fixture · repo · default mode\n\n"


@pytest.mark.parametrize(
    "capture",
    [
        # A stale block above the current one cannot lend its target.
        approval_block("echo old.txt") + "\n" + approval_block("echo other") + STATUS,
        # Something other than Yes is highlighted.
        approval_block(ALLOW_COMMAND, selected=3) + STATUS,
        # A composer row inside or after the block means mixed owners.
        approval_block(ALLOW_COMMAND).replace(" Allow this command?", "› injected") + STATUS,
        approval_block(ALLOW_COMMAND) + "\n› injected" + STATUS,
        # Later output below the block means it is not the active bottom input.
        approval_block(ALLOW_COMMAND) + "\n" + "\n".join(f"later {i}" for i in range(20)),
        # Two previews or two selected rows are ambiguous.
        approval_block(ALLOW_COMMAND).replace(" Reason:", " $ echo x\n Reason:") + STATUS,
        approval_block(ALLOW_COMMAND).replace("   3. No", " › 3. No") + STATUS,
        # Missing hint: not an option block at all.
        approval_block(ALLOW_COMMAND).rsplit("\n", 1)[0] + STATUS,
    ],
)
def test_active_approval_oracle_rejects_stale_selected_and_mixed_owners(capture):
    assert not scenarios._approval_fields_match(
        capture, {"selected": "1", "target": "approval-allow.txt"}
    )


def test_active_approval_oracle_requires_the_current_selection_and_full_draft():
    prompt = "old output\n" + approval_block(ALLOW_COMMAND) + STATUS
    assert scenarios._approval_fields_match(
        prompt, {"selected": "1", "target": "approval-allow.txt"}
    )
    assert not scenarios._approval_fields_match(
        prompt, {"selected": "3", "target": "approval-allow.txt"}
    )
    assert not scenarios._approval_fields_match(
        prompt, {"selected": "1", "target": "approval-deny.txt"}
    )
    moved = "old output\n" + approval_block(ALLOW_COMMAND, selected=3) + STATUS
    assert scenarios._approval_fields_match(
        moved, {"selected": "3", "target": "approval-allow.txt"}
    )
    draft = fixture._APPROVAL_DRAFT
    assert scenarios._approval_fields_match(f"old output\n› {draft}\nstatus\n", {"draft": draft})
    assert not scenarios._approval_fields_match(
        f"old {draft}\n› unrelated\nstatus\n", {"draft": draft}
    )
    # While an approval block is active, no draft is the active input.
    assert not scenarios._approval_fields_match(prompt, {"draft": "1. Yes, once (y)"})


def test_active_draft_ignores_an_earlier_submitted_prompt_above_the_editor():
    draft = fixture._APPROVAL_DRAFT
    frame = (
        f"› {fixture._APPROVAL_PROMPT}\nstreaming fixture line 1\n\n"
        f"✻ Working…\n› {draft}\n Model: koder-fixture\n"
    )
    assert scenarios._approval_fields_match(frame, {"draft": draft})
    assert not scenarios._approval_fields_match(frame, {"draft": fixture._APPROVAL_PROMPT})


def test_active_approval_cannot_borrow_an_old_target_above_the_current_command():
    deny = "printf 'APPROVAL_DENY\\n' >> approval-deny.txt && printf 'DENY_OK\\n'"
    frame = f"✔ Allowed once: run_shell {ALLOW_COMMAND}\n" + approval_block(deny) + STATUS
    assert not scenarios._approval_fields_match(
        frame, {"selected": "1", "target": "approval-allow.txt"}
    )
    assert scenarios._approval_fields_match(frame, {"selected": "1", "target": "approval-deny.txt"})


def test_approval_detail_identity_binds_the_visible_request_to_its_exact_command():
    call = fixture._approval_calls("approval_concurrent")[0]
    command = json.loads(call["function"]["arguments"])["command"]
    frame = (
        "Request details · Esc/Ctrl+O to return (Enter does not approve)\n"
        f"Request: {'a' * 32}:{'b' * 32}\nPermission required: run_shell\n"
        + approval_block(command)
        + STATUS
    )
    assert scenarios._approval_prompt_identity(frame, "approval_concurrent") == {
        "request_id": "a" * 32,
        "lease_id": "b" * 32,
        "call_id": call["id"],
        "command": command,
    }
    for changed in (
        frame.replace(f" $ {command}", f" $ {command} extra"),
        frame.replace(" $ ", " # "),
        frame + "later output\n",
        frame.replace("a" * 32, "not-an-owned-request"),
        frame + frame,
    ):
        with pytest.raises(ValueError):
            scenarios._approval_prompt_identity(changed, "approval_concurrent")


@pytest.mark.parametrize("first", ["deny", "allow"])
def test_concurrent_answers_follow_exact_visible_identity_not_scheduler_order(first, monkeypatch):
    calls = fixture._approval_calls("approval_concurrent")
    call = next(call for call in calls if call["id"].endswith("_" + first))
    command = json.loads(call["function"]["arguments"])["command"]
    frame = approval_block(command) + STATUS
    monkeypatch.setattr(scenarios, "_capture_visible", lambda _session: frame)
    initial = {
        "wait": 0,
        "approval_slot": 0,
        "approval_checkpoint": "pending",
        "approval_fields": {"selected": "1", "target": "$APPROVAL_TARGET"},
    }
    bound, observed = scenarios._resolve_concurrent_approval_turn("owned", initial, None)
    assert observed == first
    assert bound["approval_fields"]["target"] == f"approval-{first}.txt"
    assert initial["approval_fields"]["target"] == "$APPROVAL_TARGET"
    for slot, name in enumerate((first, "allow" if first == "deny" else "deny")):
        bound, observed = scenarios._resolve_concurrent_approval_turn(
            "owned", {"approval_slot": slot, "type": "$APPROVAL_ANSWER"}, observed
        )
        assert bound["type"] == ("y" if name == "allow" else "n")
    assert scenarios._approval_current_target(frame) == first
    assert scenarios._approval_current_target(approval_block(command, selected=3) + STATUS) is None
    assert scenarios._approval_current_target(frame.replace(" $ ", " # ")) is None
    assert scenarios._approval_current_target(frame.replace("printf", "other", 1)) is None


def test_approval_normal_exit_waits_for_application_and_hook_pids_without_claiming_eof(
    tmp_path, monkeypatch
):
    alive = [True]
    actions = []
    monkeypatch.setattr(scenarios, "_session_exists", lambda _session: alive[0])
    monkeypatch.setattr(
        scenarios, "_send_raw_hex", lambda _session, value, **_kw: actions.append(value)
    )
    monkeypatch.setattr(
        scenarios,
        "_send",
        lambda _session, text, **_kw: (actions.append(text), alive.__setitem__(0, False)),
    )
    monkeypatch.setattr(scenarios, "_approval_pid_alive", lambda pid: pid == 101 and alive[0])
    (tmp_path / fixture._APPROVAL_HOOK_LOG).write_text(json.dumps({"pid": 103}) + "\n")
    scenarios._retire_approval_application(
        "owned", repo=tmp_path, owned={101, 102}, graceful=True, hangup=False, application_pid=101
    )
    assert actions == ["15", "/exit"]
    evidence = json.loads((tmp_path / "approval-application-cleanup.json").read_text())
    assert evidence["observed_pids"] == [101, 102, 103]
    assert evidence["surviving_pids"] == []
    assert evidence["genuine_stdin_eof"] is False
    assert evidence["tty_modes_restored"] is None
    assert evidence["closure"] == "normal-exit"
    assert evidence["application_pid"] == 101
    assert evidence["initial_session_live"] is True
    assert evidence["initial_application_live"] is True
    assert evidence["exit_submitted"] is True
    assert evidence["normal_exit_observed"] is True


def test_approval_hangup_cannot_pass_with_a_surviving_application(tmp_path, monkeypatch):
    monkeypatch.setattr(scenarios, "_session_exists", lambda _session: False)
    monkeypatch.setattr(scenarios, "_approval_pid_alive", lambda _pid: True)
    clock = iter([0, 11])
    monkeypatch.setattr(scenarios.time, "monotonic", lambda: next(clock))
    with pytest.raises(RuntimeError, match="left owned resources"):
        scenarios._retire_approval_application(
            "owned", repo=tmp_path, owned={101}, graceful=False, hangup=True
        )
    evidence = json.loads((tmp_path / "approval-application-cleanup.json").read_text())
    assert evidence["surviving_pids"] == [101]
    assert evidence["closure"] == "tmux-pane-hangup"
    assert evidence["tty_modes_restored"] is None


def test_approval_provider_forced_kill_is_not_graceful_cleanup(monkeypatch):
    process = SimpleNamespace(returncode=-9)
    stop = Mock()
    monkeypatch.setattr(scenarios, "_stop_owned_process", stop)
    with pytest.raises(RuntimeError, match="not gracefully joined"):
        scenarios._stop_approval_provider(process)
    stop.assert_called_once_with(process)


def _session_items(mode):
    calls = fixture._approval_calls(mode)
    items = [
        {"role": "user", "content": fixture._APPROVAL_PROMPT},
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": "streaming fixture line 1\nstreaming fixture line 2\n",
                }
            ],
        },
    ]
    items.extend(
        {
            "type": "function_call",
            "call_id": call["id"],
            "name": call["function"]["name"],
            "arguments": call["function"]["arguments"],
        }
        for call in calls
    )
    results = {
        call["id"]: (
            "ALLOW_OK"
            if "allow" in call["id"]
            else "Permission denied for run_shell: explicit fixture reason"
        )
        for call in calls
    }
    items.extend(
        {"type": "function_call_output", "call_id": call_id, "output": output}
        for call_id, output in results.items()
    )
    items.append(
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "APPROVAL_FINAL"}],
        }
    )
    return items, results


def test_session_approval_proof_requires_typed_exact_causal_rows():
    mode = "approval_concurrent"
    items, results = _session_items(mode)
    scenarios._verify_approval_session(
        items, mode=mode, results=results, final="APPROVAL_FINAL", workspace=None
    )
    mutations = []
    duplicate = copy.deepcopy(items)
    duplicate.insert(4, duplicate[3])
    mutations.append(duplicate)
    swapped = copy.deepcopy(items)
    swapped[4]["call_id"], swapped[5]["call_id"] = swapped[5]["call_id"], swapped[4]["call_id"]
    mutations.append(swapped)
    early = copy.deepcopy(items)
    early[2], early[4] = early[4], early[2]
    mutations.append(early)
    wrong_role = copy.deepcopy(items)
    wrong_role[-1]["role"] = "user"
    mutations.append(wrong_role)
    hidden = copy.deepcopy(items)
    hidden.append({"role": "user", "content": fixture._APPROVAL_DRAFT})
    mutations.append(hidden)
    wrong_output = copy.deepcopy(items)
    wrong_output[5]["output"] += "\nQueued user input: " + fixture._APPROVAL_DRAFT
    mutations.append(wrong_output)
    wrong_args = copy.deepcopy(items)
    wrong_args[2]["arguments"] = '{"command":"different target"}'
    mutations.append(wrong_args)
    substring_only = copy.deepcopy(items)
    substring_only[-1]["content"] = [{"type": "output_text", "text": "not APPROVAL_FINAL"}]
    mutations.append(substring_only)
    for changed in mutations:
        with pytest.raises(ValueError):
            scenarios._verify_approval_session(
                changed, mode=mode, results=results, final="APPROVAL_FINAL", workspace=None
            )


@pytest.mark.parametrize(
    "failure", ["no-prelude", "wrong-call-role", "wrong-result-role", "wrong-user-type"]
)
def test_approval_session_rejects_missing_or_contradictory_semantic_rows(failure):
    items, results = _session_items("approval_concurrent")
    if failure == "no-prelude":
        items.pop(1)
    elif failure == "wrong-call-role":
        items[2]["role"] = "assistant"
    elif failure == "wrong-result-role":
        items[4]["role"] = "assistant"
    else:
        items[0]["type"] = "function_call_output"
    with pytest.raises(ValueError):
        scenarios._verify_approval_session(
            items,
            mode="approval_concurrent",
            results=results,
            final="APPROVAL_FINAL",
            workspace=None,
        )


def test_approval_session_export_reuses_the_bounded_selected_session(tmp_path):
    home, output = tmp_path / "home", tmp_path / "output"
    (home / ".koder").mkdir(parents=True)
    output.mkdir()
    mode = "approval_allow_once"
    ref = scenarios.ScenarioRef("features", "next-approval-allow-once", {})
    items, _results = _session_items(mode)
    with closing(sqlite3.connect(home / ".koder/koder.db")) as connection:
        connection.execute("create table agent_messages(session_id text, message_data text)")
        connection.executemany(
            "insert into agent_messages values (?, ?)",
            [(ref.name, json.dumps(item)) for item in items] + [("unrelated", '"not exported"')],
        )
        connection.commit()
    scenarios._copy_retry_session_evidence(ref, home=home, output_dir=output)
    exported = json.loads((output / f"features-{ref.name}-session.json").read_text())
    assert len(exported["rows"]) == len(items)
    assert [json.loads(row["message_data"]) for row in exported["rows"]] == items
