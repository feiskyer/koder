"""Pure checks for the bounded J07 sidecar; no Koder/SDK or tmux launches."""

from __future__ import annotations

import itertools
import json
import shlex
import sqlite3
from contextlib import closing

import pytest

from scripts import fake_openai_chat_server as fixture
from scripts import tmux_feature_scenarios as driver

CASES = {
    "next-retry-http429": "streaming_tool_retry_429",
    "next-retry-http503": "streaming_tool_retry_503",
    "next-retry-disconnect": "streaming_tool_disconnect",
}


def _scenario(name="next-retry-http429"):
    return driver.ScenarioRef(
        "features", name, driver._load_manifest(driver.DEFAULT_MANIFEST)["features"][name]
    )


def _workspace(tmp_path):
    home, repo = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    repo.mkdir()
    (repo / "AGENTS.md").write_text("# Test project\n\nUse deterministic local outputs.\n")
    (repo / fixture._RETRY_SAMPLE).write_text(f"{fixture._RETRY_READ_PROOF}\n")
    return home, repo


@pytest.mark.parametrize("name,mode", CASES.items())
def test_retry_manifest_keeps_real_recovery_and_exact_history_requirements(name, mode):
    scenario = _scenario(name).payload
    assert "renderer" not in scenario
    assert scenario["validation_level"] == "acceptance"
    assert scenario["fake_openai"]["scenario"] == mode
    assert scenario["fake_openai"]["port"] == 0
    assert scenario["env"]["KODER_BASE_URL"] == "$FAKE_OPENAI_URL"
    assert scenario["env"]["KODER_MODEL"] == "openai/koder-fixture"
    assert not any("RETR" in key or "TIMEOUT" in key for key in scenario["env"])
    assert "--permission-mode" not in scenario.get("cli_args", [])
    turns = scenario["turns"]
    assert next(turn["send"] for turn in turns if "send" in turn) == fixture._RETRY_PROMPT
    draft_index = next(index for index, turn in enumerate(turns) if "type" in turn)
    draft = turns[draft_index]["type"]
    assert "完整保留" in draft
    disconnected = mode == "streaming_tool_disconnect"
    if disconnected:
        assert [turn["send"] for turn in turns[draft_index:] if "send" in turn] == [
            fixture._RETRY_CONTINUE_PROMPT
        ]
        assert [turn["keys"] for turn in turns if "keys" in turn] == [["C-a", "C-k"], ["C-y"]]
        assert sum("type" in turn for turn in turns) == 1, "restore with the editor, not retyping"
    else:
        assert all(
            "send" not in turn and "Enter" not in turn.get("keys", [])
            for turn in turns[draft_index:]
        )
        assert all(draft in turn["expect_all"] for turn in turns[draft_index:])
    history = [turn for turn in turns if turn.get("capture") == "history"]
    assert len(history) == (2 if disconnected else 1)
    if disconnected:
        interrupted = history[0]
        assert draft in interrupted["expect_all"]
        assert interrupted["expect_occurrences"]["■ "] == 1
        assert interrupted["expect_occurrences"][fixture._RETRY_RESUMED] == 0
        assert interrupted["expect_occurrences"][scenario["fake_openai"]["response"]] == 0
        assert interrupted["expect_occurrences"]["esc to interrupt"] == 0
        assert interrupted["assert_stable_for"] >= 1
    history = history[-1]
    final = scenario["fake_openai"]["response"]
    assert history["expect_occurrences"][final] == 1
    assert history["expect_occurrences"][fixture._RETRY_RESUMED] == 1
    assert history["expect_occurrences"]["■ "] == (1 if disconnected else 0)
    assert history["expect_occurrences"]["esc to interrupt"] == 0
    assert history["expect_order"][:4] == [
        "streaming fixture line 1",
        "streaming fixture line 2",
        "● Read retry-sample.txt",
        "  └ 1 line",
    ]
    assert history["expect_order"][-2:] == [fixture._RETRY_RESUMED, final]
    if mode == "streaming_tool_disconnect":
        assert fixture._RETRY_DISCONNECT_PARTIAL in history["expect_order"]
    assert history["assert_stable_for"] >= 1
    assert {"file_not_contains": [scenario["fake_openai"]["log_file"], draft]} in scenario[
        "post_assertions"
    ]
    assert any("sqlite_contains" in assertion for assertion in scenario["post_assertions"])


def test_retry_modes_validate_without_importing_the_product(monkeypatch):
    manifest = driver._load_manifest(driver.DEFAULT_MANIFEST)
    monkeypatch.setattr(driver, "_harness_command_names", lambda: set(manifest["slash_commands"]))
    assert driver.validate_manifest(manifest, strict_acceptance=True) == []
    for name in CASES:
        assert _scenario(name).payload["fake_openai"]["scenario"] in fixture._RETRY_SCENARIOS


@pytest.mark.parametrize(
    "field,value",
    [
        ("port", 12345),
        ("stream_lines", 1000),
        ("stream_delay", -1),
        ("stream_delay", float("inf")),
        ("stream_delay", float("nan")),
        ("stream_delay", True),
        ("response", "x" * 257),
    ],
)
def test_retry_manifest_rejects_unbounded_fixture_options(monkeypatch, field, value):
    manifest = driver._load_manifest(driver.DEFAULT_MANIFEST)
    monkeypatch.setattr(driver, "_harness_command_names", lambda: set(manifest["slash_commands"]))
    manifest["features"]["next-retry-http429"]["fake_openai"][field] = value
    assert any("retry fixture requires" in error for error in driver.validate_manifest(manifest))


def test_retry_hook_is_explicit_private_synchronous_and_runtime_pinned(tmp_path, monkeypatch):
    home, repo = _workspace(tmp_path)
    monkeypatch.setattr(driver.shutil, "which", lambda command: "/fixture/bin/uv")
    driver._prepare_retry_fixture(home=home, repo=repo)
    settings = json.loads((home / ".koder/settings.json").read_text())
    assert set(settings) == {"hooks"}, "do not change permissions or project trust"
    groups = settings["hooks"]["PostToolUse"]
    assert len(groups) == 1 and groups[0]["matcher"] == "^read_file$"
    hook = groups[0]["hooks"][0]
    assert hook["type"] == "command"
    assert 0 < hook["timeout"] <= 5
    assert "once" not in hook and "async" not in hook, "do not hide repeated executions"
    command = shlex.split(hook["command"])
    assert command[:2] == ["/fixture/bin/uv", "run"]
    assert all(
        flag in command for flag in ("--no-project", "--no-env-file", "--no-config", "--offline")
    )
    assert command[command.index("--python") + 1] == driver.sys.executable
    assert command[-2:] == ["--record-retry-read", str(repo.resolve())]
    assert not (repo / fixture._RETRY_TOOL_LOG).exists(), "only the actual hook creates proof"


def test_retry_hook_setup_preserves_existing_settings(tmp_path, monkeypatch):
    home, repo = _workspace(tmp_path)
    target = home / ".koder/settings.json"
    target.parent.mkdir()
    target.write_text('{"existing": true}')
    monkeypatch.setattr(driver.shutil, "which", lambda command: "/fixture/bin/uv")
    with pytest.raises(FileExistsError):
        driver._prepare_retry_fixture(home=home, repo=repo)
    assert target.read_text() == '{"existing": true}'


def test_retry_hook_setup_requires_the_owned_sample(tmp_path, monkeypatch):
    home, repo = _workspace(tmp_path)
    (repo / fixture._RETRY_SAMPLE).write_text("unrelated data\n")
    monkeypatch.setattr(driver.shutil, "which", lambda command: "/fixture/bin/uv")
    with pytest.raises(ValueError, match="controlled read"):
        driver._prepare_retry_fixture(home=home, repo=repo)
    assert not (home / ".koder/settings.json").exists()


def test_retry_provider_startup_passes_only_its_owned_workspace(tmp_path, monkeypatch):
    home, repo = _workspace(tmp_path)
    ref = _scenario()
    calls = []

    class Process:
        def poll(self):
            return None

    def start(command, **kwargs):
        calls.append((command, kwargs))
        driver._expand_scenario_path(
            ref.payload["fake_openai"]["ready_file"], home=home, repo=repo
        ).write_text("ready http://127.0.0.1:43210/v1\n")
        return Process()

    monkeypatch.setattr(driver.shutil, "which", lambda command: "/fixture/bin/uv")
    monkeypatch.setattr(driver.subprocess, "Popen", start)
    _process, url = driver._start_fake_openai(ref, home=home, repo=repo)
    assert url == "http://127.0.0.1:43210/v1"
    command = calls[0][0]
    assert command[command.index("--retry-workspace") + 1] == str(repo.resolve())
    assert (home / ".koder/settings.json").is_file()


def _seed_evidence(tmp_path, monkeypatch, name="next-retry-http429"):
    home, repo = _workspace(tmp_path)
    ref = _scenario(name)
    monkeypatch.setattr(
        driver,
        "_expand_scenario_text",
        lambda value, *, home, repo: value.replace("$HOME", str(home)).replace("$REPO", str(repo)),
    )
    log = driver._expand_scenario_path(ref.payload["fake_openai"]["log_file"], home=home, repo=repo)
    log.write_text(
        "".join(
            json.dumps({"marker": marker}) + "\n"
            for marker in (
                "retry-tool-issued",
                "retry-tool-verified",
                "retry-failure-injected",
                *(["retry-explicit-continuation"] if name == "next-retry-disconnect" else []),
                "retry-request-verified",
                "retry-final-sent",
            )
        )
    )
    proof = repo / fixture._RETRY_TOOL_LOG
    proof.write_text(json.dumps({"event": "PostToolUse", "tool_name": "read_file"}) + "\n")
    database = home / ".koder/koder.db"
    database.parent.mkdir()
    items = [
        {"role": "user", "content": fixture._RETRY_PROMPT},
        {
            "type": "function_call",
            "call_id": fixture._RETRY_CALL_ID,
            "name": "read_file",
            "arguments": json.dumps({"path": fixture._RETRY_SAMPLE}),
        },
        {
            "type": "function_call_output",
            "call_id": fixture._RETRY_CALL_ID,
            "output": fixture._RETRY_READ_RESULT,
        },
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": f"{fixture._RETRY_RESUMED}\n{ref.payload['fake_openai']['response']}",
                    "annotations": [],
                }
            ],
        },
    ]
    if name == "next-retry-disconnect":
        items.insert(-1, {"role": "user", "content": fixture._RETRY_CONTINUE_PROMPT})
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("create table agent_messages (session_id text, message_data text)")
        conn.executemany(
            "insert into agent_messages values (?, ?)",
            [(ref.name, json.dumps(item)) for item in items],
        )
    return ref, home, repo, log, proof, database


def test_retry_post_assertions_accept_exact_counts(tmp_path, monkeypatch):
    ref, home, repo, *_rest = _seed_evidence(tmp_path, monkeypatch)
    assert driver._run_post_assertions(ref, home=home, repo=repo) == []


@pytest.mark.parametrize(
    "failure",
    [
        "missing-failure",
        "repeated-failure",
        "missing-final",
        "repeated-final",
        "missing-side-effect",
        "repeated-side-effect",
        "duplicate-stored-final",
        "missing-stored-call",
        "duplicate-stored-result",
        "draft-sent",
        "draft-stored",
    ],
)
def test_retry_post_assertions_reject_wrong_final_and_execution_counts(
    tmp_path, monkeypatch, failure
):
    ref, home, repo, log, proof, database = _seed_evidence(tmp_path, monkeypatch)
    if failure in {"missing-failure", "missing-final"}:
        marker = "retry-failure-injected" if failure == "missing-failure" else "retry-final-sent"
        log.write_text(
            "\n".join(line for line in log.read_text().splitlines() if marker not in line) + "\n"
        )
    elif failure in {"repeated-failure", "repeated-final"}:
        marker = "retry-failure-injected" if failure == "repeated-failure" else "retry-final-sent"
        log.write_text(log.read_text() + json.dumps({"marker": marker}) + "\n")
    elif failure == "missing-side-effect":
        proof.write_text("")
    elif failure == "repeated-side-effect":
        proof.write_text(proof.read_text() * 2)
    elif failure == "draft-sent":
        draft = next(turn["type"] for turn in ref.payload["turns"] if "type" in turn)
        log.write_text(log.read_text() + json.dumps({"content": draft}, ensure_ascii=False))
    else:
        with closing(sqlite3.connect(database)) as conn, conn:
            if failure == "missing-stored-call":
                conn.execute(
                    "delete from agent_messages where json_extract(message_data, '$.type') = 'function_call'"
                )
            else:
                if failure == "duplicate-stored-final":
                    item = {"role": "assistant", "content": ref.payload["fake_openai"]["response"]}
                elif failure == "duplicate-stored-result":
                    item = {"type": "function_call_output", "call_id": fixture._RETRY_CALL_ID}
                else:
                    item = {"role": "user", "content": "RETRY_DRAFT_完整保留_END"}
                conn.execute(
                    "insert into agent_messages values (?, ?)", (ref.name, json.dumps(item))
                )
    assert driver._run_post_assertions(ref, home=home, repo=repo)


def test_retry_hook_evidence_is_exported_with_provider_log(tmp_path, monkeypatch):
    ref, home, repo, log, proof, _database = _seed_evidence(tmp_path, monkeypatch)
    output = tmp_path / "output"
    output.mkdir()
    driver._copy_fake_openai_log(ref, home=home, repo=repo, output_dir=output)
    assert (output / f"features-{ref.name}-fake-openai.log").read_bytes() == log.read_bytes()
    assert (output / f"features-{ref.name}-read-hook.jsonl").read_bytes() == proof.read_bytes()


def test_retry_extension_does_not_relabel_the_existing_400_case():
    original = driver._load_manifest(driver.DEFAULT_MANIFEST)["features"][
        "next-fixed-bottom-error-history"
    ]
    assert original["fake_openai"]["scenario"] == "streaming_tool_error"
    assert "■ Request failed" in original["turns"][-1]["expect_occurrences"]
    assert original["turns"][-1]["expect_occurrences"]["■ Request failed"] == 1
    assert original["turns"][-1]["expect_order"][-1] == "tui-still-usable-after-error"


def test_disconnect_post_assertions_accept_one_explicit_same_session_continuation(
    tmp_path, monkeypatch
):
    ref, home, repo, *_rest = _seed_evidence(tmp_path, monkeypatch, "next-retry-disconnect")
    assert driver._run_post_assertions(ref, home=home, repo=repo) == []
    counts = ref.payload["post_assertions"][0]["file_occurrences"][1]
    assert counts['"marker": "retry-explicit-continuation"'] == 1
    assert counts['"marker": "retry-unexpected-automatic-request"'] == 0


@pytest.mark.parametrize(
    "failure",
    [
        "automatic-request",
        "missing-explicit-event",
        "missing-explicit-user",
        "duplicate-explicit-user",
        "pair-in-another-session",
    ],
)
def test_disconnect_post_assertions_reject_automatic_or_unbound_continuation(
    tmp_path, monkeypatch, failure
):
    ref, home, repo, log, _proof, database = _seed_evidence(
        tmp_path, monkeypatch, "next-retry-disconnect"
    )
    if failure == "automatic-request":
        log.write_text(
            log.read_text() + json.dumps({"marker": "retry-unexpected-automatic-request"}) + "\n"
        )
    elif failure == "missing-explicit-event":
        log.write_text(
            "\n".join(
                line
                for line in log.read_text().splitlines()
                if "retry-explicit-continuation" not in line
            )
            + "\n"
        )
    else:
        with closing(sqlite3.connect(database)) as conn, conn:
            if failure == "missing-explicit-user":
                conn.execute(
                    "delete from agent_messages where message_data like '%KODER_RETRY_CONTINUE%'"
                )
            elif failure == "pair-in-another-session":
                conn.execute(
                    "update agent_messages set session_id = 'somewhere-else' where json_extract(message_data, '$.call_id') = 'call_koder_retry_read'"
                )
            else:
                conn.execute(
                    "insert into agent_messages values (?, ?)",
                    (
                        ref.name,
                        json.dumps({"role": "user", "content": fixture._RETRY_CONTINUE_PROMPT}),
                    ),
                )
    assert driver._run_post_assertions(ref, home=home, repo=repo)


_HISTORY_CASES = [
    ("next-retry-http429", 0),
    ("next-retry-http503", 0),
    ("next-retry-disconnect", 0),
    ("next-retry-disconnect", 1),
]
_READ_ROW = "● Read retry-sample.txt · 1.2s\n  └ 1 line"


def _history_frame(name, history_index):
    ref = _scenario(name)
    turns = [turn for turn in ref.payload["turns"] if turn.get("capture") == "history"]
    lines = [
        f"› {fixture._RETRY_PROMPT}",
        "streaming fixture line 1",
        "streaming fixture line 2",
        _READ_ROW,
    ]
    if name == "next-retry-disconnect":
        lines.extend(
            [
                fixture._RETRY_DISCONNECT_PARTIAL,
                "■ Request failed: fixture interrupted",
                "Send again, or tell Koder what to do differently",
            ]
        )
        if history_index:
            lines.append(f"› {fixture._RETRY_CONTINUE_PROMPT}")
    if name != "next-retry-disconnect" or history_index:
        lines.extend([fixture._RETRY_RESUMED, ref.payload["fake_openai"]["response"]])
    lines.extend(["› RETRY_DRAFT_完整保留_END", "M: koder-fixture"])
    return turns[history_index], "\n".join(lines)


def _check_history(monkeypatch, tmp_path, turn, capture):
    clock = itertools.count()
    monkeypatch.setattr(driver.time, "monotonic", lambda: next(clock) / 10)
    monkeypatch.setattr(driver.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(driver, "_session_exists", lambda _session: True)
    monkeypatch.setattr(driver, "_capture_for_turn", lambda *_args: capture)
    monkeypatch.setattr(driver, "_expand_scenario_text", lambda value, **_kwargs: value)
    return driver._wait_for_assertions(
        "synthetic",
        turn,
        home=tmp_path,
        repo=tmp_path,
        timeout=2,
        submitted_inputs=(fixture._RETRY_PROMPT, fixture._RETRY_CONTINUE_PROMPT),
    )[0]


@pytest.mark.parametrize("name,history_index", _HISTORY_CASES)
def test_retry_history_accepts_one_completed_controlled_read(
    monkeypatch, tmp_path, name, history_index
):
    turn, capture = _history_frame(name, history_index)
    assert _check_history(monkeypatch, tmp_path, turn, capture)


@pytest.mark.parametrize("name,history_index", _HISTORY_CASES)
@pytest.mark.parametrize("failure", ["duplicate", "wrong-status", "wrong-file", "split-status"])
def test_retry_history_rejects_duplicate_or_failed_controlled_read(
    monkeypatch, tmp_path, name, history_index, failure
):
    turn, capture = _history_frame(name, history_index)
    if failure == "duplicate":
        capture = capture.replace(_READ_ROW, f"{_READ_ROW}\n{_READ_ROW}")
    elif failure == "wrong-status":
        capture = capture.replace("  └ 1 line", "  └ File not found: retry-sample.txt")
    elif failure == "wrong-file":
        capture = capture.replace(_READ_ROW, _READ_ROW.replace("retry-sample.txt", "other.txt"))
    else:
        capture = capture.replace("\n  └ 1 line", "\n\n  └ 1 line")
    assert not _check_history(monkeypatch, tmp_path, turn, capture)


@pytest.mark.parametrize("history_index", [0, 1])
def test_disconnected_terminal_history_rejects_false_retry_promise(
    monkeypatch, tmp_path, history_index
):
    turn, capture = _history_frame("next-retry-disconnect", history_index)
    capture = capture.replace(
        "■ Request failed: fixture interrupted",
        "■ Request failed: Server error. Retrying...",
    )
    assert not _check_history(monkeypatch, tmp_path, turn, capture)


@pytest.mark.parametrize("name", CASES)
def test_retry_storage_accepts_complete_payloads_in_causal_order(tmp_path, monkeypatch, name):
    ref, home, repo, *_rest = _seed_evidence(tmp_path, monkeypatch, name)
    assert driver._run_post_assertions(ref, home=home, repo=repo) == []


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize(
    "failure",
    [
        "wrong-call-arguments",
        "error-result",
        "result-before-call",
        "user-final",
        "wrong-call-name",
        "extra-call-argument",
        "missing-call-argument",
        "duplicate-call-argument",
        "non-json-arguments",
        "wrong-call-id",
        "wrong-result-id",
        "result-object",
        "incomplete-final",
        "input-text-final",
        "marker-in-metadata",
        "final-before-result",
        "main-after-call",
    ],
)
def test_retry_storage_rejects_payload_provenance_and_order_mutants(
    tmp_path, monkeypatch, name, failure
):
    ref, home, repo, _log, _proof, database = _seed_evidence(tmp_path, monkeypatch, name)
    with closing(sqlite3.connect(database)) as conn, conn:
        rows = conn.execute(
            "select rowid, message_data from agent_messages order by rowid"
        ).fetchall()
        items = [json.loads(data) for _rowid, data in rows]
        call_index = next(
            index for index, item in enumerate(items) if item.get("type") == "function_call"
        )
        result_index = next(
            index for index, item in enumerate(items) if item.get("type") == "function_call_output"
        )
        if failure == "wrong-call-arguments":
            items[call_index]["arguments"] = json.dumps({"path": "unrelated.txt"})
        elif failure == "wrong-call-name":
            items[call_index]["name"] = "other_tool"
        elif failure == "extra-call-argument":
            items[call_index]["arguments"] = json.dumps({"path": fixture._RETRY_SAMPLE, "limit": 1})
        elif failure == "missing-call-argument":
            items[call_index].pop("arguments")
        elif failure == "duplicate-call-argument":
            items[call_index]["arguments"] = '{"path":"wrong","path":"retry-sample.txt"}'
        elif failure == "non-json-arguments":
            items[call_index]["arguments"] = "{invalid"
        elif failure == "wrong-call-id":
            items[call_index]["call_id"] = "not-the-issued-call"
        elif failure == "wrong-result-id":
            items[result_index]["call_id"] = "not-the-issued-call"
        elif failure == "error-result":
            items[result_index]["output"] = "Error: " + fixture._RETRY_READ_RESULT
        elif failure == "result-object":
            items[result_index]["output"] = {"text": fixture._RETRY_READ_RESULT}
        elif failure == "result-before-call":
            items[call_index], items[result_index] = items[result_index], items[call_index]
        elif failure == "final-before-result":
            items[-1], items[result_index] = items[result_index], items[-1]
        elif failure == "main-after-call":
            items[0], items[call_index] = items[call_index], items[0]
        elif failure == "incomplete-final":
            items[-1]["status"] = "in_progress"
        elif failure == "input-text-final":
            items[-1]["content"][0]["type"] = "input_text"
        elif failure == "marker-in-metadata":
            items[-1]["metadata"] = {"label": ref.payload["fake_openai"]["response"]}
            items[-1]["content"][0]["text"] = "not the final answer"
        else:
            items[-1]["role"] = "user"
        conn.executemany(
            "update agent_messages set message_data = ? where rowid = ?",
            [(json.dumps(item), row[0]) for row, item in zip(rows, items, strict=True)],
        )
    failures = driver._run_post_assertions(ref, home=home, repo=repo)
    assert failures and all("sqlite" in failure for failure in failures)


@pytest.mark.parametrize("failure", ["explicit-before-result", "final-before-explicit"])
def test_disconnect_storage_keeps_explicit_user_after_result_and_before_final(
    tmp_path, monkeypatch, failure
):
    ref, home, repo, _log, _proof, database = _seed_evidence(
        tmp_path, monkeypatch, "next-retry-disconnect"
    )
    with closing(sqlite3.connect(database)) as conn, conn:
        rows = conn.execute(
            "select rowid, message_data from agent_messages order by rowid"
        ).fetchall()
        items = [json.loads(data) for _rowid, data in rows]
        other = -3 if failure == "explicit-before-result" else -1
        items[-2], items[other] = items[other], items[-2]
        conn.executemany(
            "update agent_messages set message_data = ? where rowid = ?",
            [(json.dumps(item), row[0]) for row, item in zip(rows, items, strict=True)],
        )
    failures = driver._run_post_assertions(ref, home=home, repo=repo)
    assert failures and all("sqlite" in failure for failure in failures)


@pytest.mark.parametrize("name", CASES)
def test_retry_selected_session_export_preserves_raw_rows_and_replays_sql(
    tmp_path, monkeypatch, name
):
    ref, home, repo, _log, _proof, database = _seed_evidence(tmp_path, monkeypatch, name)
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute(
            "insert into agent_messages values (?, ?)",
            ("unrelated-session", '{"private":"excluded"}'),
        )
        expected = conn.execute(
            "select rowid, message_data from agent_messages where session_id = ? order by rowid",
            (name,),
        ).fetchall()
    before = database.read_bytes()
    output = tmp_path / "evidence"
    output.mkdir()
    driver._copy_fake_openai_log(ref, home=home, repo=repo, output_dir=output)
    data = json.loads((output / f"features-{name}-session.json").read_text())
    assert data == {
        "session_id": name,
        "complete": True,
        "rows": [{"rowid": rowid, "message_data": raw} for rowid, raw in expected],
    }
    assert database.read_bytes() == before
    query = next(
        item["sqlite_contains"][1]
        for item in ref.payload["post_assertions"]
        if "sqlite_contains" in item
    )
    with closing(sqlite3.connect(":memory:")) as replay:
        replay.execute("create table agent_messages (session_id text, message_data text)")
        replay.executemany(
            "insert into agent_messages (rowid, session_id, message_data) values (?, ?, ?)",
            [(item["rowid"], name, item["message_data"]) for item in data["rows"]],
        )
        assert replay.execute(query).fetchall() == [("retry-session-exactly-once",)]


@pytest.mark.parametrize("overflow", ["rows", "bytes", "utf8-bytes"])
def test_retry_session_export_refuses_oversized_snapshot_without_stale_evidence(
    tmp_path, monkeypatch, overflow
):
    ref, home, _repo, _log, _proof, database = _seed_evidence(tmp_path, monkeypatch)
    with closing(sqlite3.connect(database)) as conn, conn:
        if overflow == "rows":
            extra = ["{}"] * driver.MAX_RETRY_SESSION_ROWS
        else:
            text = (
                "x" * driver.MAX_RETRY_SESSION_BYTES
                if overflow == "bytes"
                else "中" * (driver.MAX_RETRY_SESSION_BYTES // 2)
            )
            extra = [json.dumps({"text": text}, ensure_ascii=False)]
        conn.executemany(
            "insert into agent_messages values (?, ?)", [(ref.name, data) for data in extra]
        )
    output = tmp_path / "evidence"
    output.mkdir()
    target = output / f"features-{ref.name}-session.json"
    target.write_text("stale previous export")
    with pytest.raises(ValueError, match="row/byte bound"):
        driver._copy_retry_session_evidence(ref, home=home, output_dir=output)
    assert not target.exists()


def test_retry_session_export_does_not_create_missing_database(tmp_path):
    output = tmp_path / "evidence"
    output.mkdir()
    driver._copy_retry_session_evidence(_scenario(), home=tmp_path, output_dir=output)
    assert list(output.iterdir()) == []
    assert not (tmp_path / ".koder").exists()


def test_retry_failed_startup_does_not_keep_an_older_session_export(tmp_path):
    output = tmp_path / "evidence"
    output.mkdir()
    ref = _scenario()
    target = output / f"features-{ref.name}-session.json"
    target.write_text("stale previous export")
    driver._copy_fake_openai_log(ref, home=tmp_path, repo=tmp_path, output_dir=output)
    assert not target.exists()
