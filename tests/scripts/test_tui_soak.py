"""Fast bounded-soak contracts: synthetic sockets/state, never the real TUI/profile."""

from __future__ import annotations

import hashlib
import io
import json
import os
import select
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai import AsyncOpenAI, BadRequestError

from scripts.tui_acceptance import measure, soak

provider = soak.provider
RUN_ID = "0123456789abcdef" * 2
ROOT = Path(soak.__file__).resolve().parents[2]


@pytest.fixture
def options(tmp_path):
    runtime = tmp_path / "runtime/bin/python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("# never executed\n", encoding="utf-8")
    runtime.chmod(0o700)
    return soak.SoakOptions(measure.Options(ROOT, runtime, tmp_path / "out", 2, 1))


def arguments(options):
    base = options.measurement
    return [
        "--source-root",
        str(base.source_root),
        "--runtime-python",
        str(base.runtime_python),
        "--output-dir",
        str(base.output_dir),
    ]


def request(index=1, *, api="chat", **overrides):
    body = {
        "model": provider.MODEL,
        "stream": True,
        "tools": [{"type": "function", "name": "unused_synthetic_tool"}],
        "messages" if api == "chat" else "input": [
            {"role": "user", "content": provider.user_prompt(RUN_ID, index)}
        ],
    }
    return {**body, **overrides}


def auxiliary(kind, *, api="chat"):
    items = (
        [
            {"role": "system", "content": provider.TITLE_SYSTEM},
            {
                "role": "user",
                "content": provider.TITLE_PREFIX
                + "\nUser message: "
                + provider.user_prompt(RUN_ID, 1),
            },
        ]
        if kind == "title"
        else [
            {
                "role": "user",
                "content": provider.COMPACT_PREFIX + "\n" + provider.user_prompt(RUN_ID, 1),
            }
        ]
    )
    return {
        "model": provider.MODEL,
        "messages" if api == "chat" else "input": items,
        "stream": False,
    }


def test_defaults_require_real_long_floor_and_explicit_runtime(options):
    parsed = soak.parse_args(arguments(options))
    assert parsed.duration_seconds == 3600
    assert parsed.turns == 500
    assert parsed.bytes_per_turn * parsed.turns >= 10 * 1024 * 1024
    assert parsed.measurement.samples == 40
    assert not parsed.smoke
    assert parsed.measurement.runtime_python == options.measurement.runtime_python


def test_renderer_selection_is_not_an_option(options):
    with pytest.raises(SystemExit) as failure:
        soak.parse_args([*arguments(options), "--renderer", "next"])
    assert failure.value.code == 2


@pytest.mark.parametrize("field", ("--source-root", "--runtime-python", "--output-dir"))
def test_identity_arguments_are_required(options, field):
    args = arguments(options)
    index = args.index(field)
    del args[index : index + 2]
    with pytest.raises(SystemExit) as failure:
        soak.parse_args(args)
    assert failure.value.code == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"duration_seconds": float("nan")},
        {"duration_seconds": float("inf")},
        {"duration_seconds": 0},
        {"duration_seconds": 7201},
        {"duration_seconds": True},
        {"turns": 0},
        {"turns": 2001},
        {"turns": True},
        {"bytes_per_turn": 1023},
        {"bytes_per_turn": 65537},
        {"bytes_per_turn": True},
        {"turn_timeout": 0},
        {"turn_timeout": 121},
        {"turn_timeout": float("nan")},
        {"completion_grace": -1},
        {"completion_grace": 301},
        {"sample_interval": 0},
        {"sample_interval": 31},
        {"sample_interval": float("inf")},
        {"smoke": 1},
    ],
)
def test_bounds_reject_bad_numbers_before_any_launch(options, changes):
    with pytest.raises(ValueError):
        soak.validate_options(replace(options, **changes))


@pytest.mark.parametrize(
    "changes", [{"duration_seconds": 2}, {"turns": 3}, {"bytes_per_turn": 1024}]
)
def test_lowering_any_acceptance_floor_requires_explicit_smoke(options, changes):
    with pytest.raises(ValueError, match="--smoke"):
        soak.validate_options(replace(options, **changes))
    soak.validate_options(replace(options, smoke=True, **changes))


def test_smoke_cli_is_explicit_and_controller_cannot_target_another_checkout(options, tmp_path):
    parsed = soak.parse_args(
        [*arguments(options), "--duration-seconds", "2", "--turns", "2", "--smoke"]
    )
    assert parsed.smoke and parsed.duration_seconds == 2
    source = tmp_path / "copy"
    for relative in (
        *soak.SOURCE_EXTRAS,
        "pyproject.toml",
        "koder_agent/cli.py",
        "scripts/fake_openai_chat_server.py",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic\n", encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        soak.validate_options(
            replace(options, measurement=replace(options.measurement, source_root=source))
        )


def test_runtime_alias_identity_is_kept(options):
    alias = options.measurement.runtime_python.with_name("python3")
    alias.symlink_to(options.measurement.runtime_python)
    options = replace(options, measurement=replace(options.measurement, runtime_python=alias))
    assert soak.parse_args(arguments(options)).measurement.runtime_python == alias


def test_default_payloads_are_unique_honest_utf8_markdown_and_at_least_ten_mib():
    total = 0
    hashes = set()
    for index in range(1, 501):
        text = provider.output_text(RUN_ID, index, 24576)
        data = text.encode("utf-8")
        assert data.decode("utf-8") == text
        assert len(data) > len(text)
        assert len(data) >= 24576 and len(data) < 24800
        assert "\x1b" not in text and "\r" not in text and "\x00" not in text
        assert all(char == "\n" or char.isprintable() for char in text)
        assert "## Synthetic workload" in text and "| record |" in text and "中文" in text
        assert text.count(provider.final_marker(RUN_ID, index)) == 1
        assert len(list(provider.FINAL_PATTERN.finditer(text))) == 1
        assert text == provider.output_text(RUN_ID, index, 24576)
        assert provider.final_marker(RUN_ID, index) not in provider.user_prompt(RUN_ID, index)
        total += len(data)
        hashes.add(provider.digest(data))
    assert len(hashes) == 500 and total >= soak.ACCEPTANCE_BYTES


@pytest.mark.parametrize("index", (0, 2001, True, -1))
def test_ids_are_bounded(index):
    with pytest.raises(ValueError):
        provider.turn_id(RUN_ID, index)


@pytest.mark.parametrize("run_id", ("not-a-nonce", "../unsafe", "a" * 31, "F" * 32))
def test_invalid_run_id_cannot_become_a_file_or_semantic_identity(run_id):
    with pytest.raises(ValueError):
        provider.turn_id(run_id, 1)


@pytest.mark.parametrize("api", ("chat", "responses"))
def test_main_title_and_compaction_are_disjoint_even_when_aux_contains_ids(api):
    assert provider.classify(request(api=api), RUN_ID, 500) == ("user_turn", 1)
    for kind in ("title", "compaction"):
        body = auxiliary(kind, api=api)
        assert RUN_ID in json.dumps(body)
        assert provider.classify(body, RUN_ID, 500) == (kind, None)


@pytest.mark.parametrize(
    "change",
    [
        {"model": "real-model"},
        {"stream": False},
        {"stream": 1},
        {"tools": []},
        {"tools": "not a list"},
        {"messages": [{"role": "assistant", "content": provider.user_prompt(RUN_ID, 1)}]},
        {"messages": [{"role": "user", "content": "Quoted " + provider.user_prompt(RUN_ID, 1)}]},
        {"messages": [{"role": "user", "content": provider.user_prompt(RUN_ID, 1) + "\nmore"}]},
        {"messages": [{"role": "user", "content": provider.user_prompt("a" * 32, 1)}]},
        {"messages": [{"role": "user", "content": provider.user_prompt(RUN_ID, 2)}]},
    ],
)
def test_auxiliary_quoted_stale_and_unplanned_ids_cannot_count(change):
    with pytest.raises(ValueError):
        provider.classify(request(**change), RUN_ID, 1)


def test_latest_user_only_and_native_text_blocks():
    body = request()
    body["messages"] += [{"role": "assistant", "content": "already answered"}]
    with pytest.raises(ValueError):
        provider.classify(body, RUN_ID, 500)
    body["messages"] += [
        {
            "role": "user",
            "type": "message",
            "content": [{"type": "input_text", "text": provider.user_prompt(RUN_ID, 2)}],
        }
    ]
    assert provider.classify(body, RUN_ID, 500) == ("user_turn", 2)


def test_summary_is_explicit_without_a_fake_turn_and_references_are_not_quoted():
    identifier = f"KODER_SOAK_SUMMARY_{RUN_ID}_000002"
    content = provider.compact_response(auxiliary("compaction"), identifier)
    assert content.startswith("<summary>") and content.endswith("</summary>")
    assert all(f"{number}. " in content for number in range(1, 10))
    assert "summarized rather than verbatim" in content
    assert not list(provider.FINAL_PATTERN.finditer(content))
    body = request()
    body["messages"].insert(0, {"role": "user", "content": "quoted " + content})
    assert provider.summary_references(body) == []
    body["messages"].insert(0, {"role": "user", "content": provider.stored_summary(content)})
    assert provider.summary_references(body) == [identifier]


def test_provider_records_actual_bytes_and_rejects_duplicates_and_skips(tmp_path):
    evidence = provider.Evidence(tmp_path / "provider", RUN_ID, 3, 1024)
    raw = json.dumps(request()).encode()
    body, text, identity, api = evidence.prepare(raw, "/v1/chat/completions")
    assert body == request() and api == "chat"
    assert (evidence.directory / f"{identity}.request.json").read_bytes() == raw
    assert (evidence.directory / f"{identity}.response.txt").read_bytes() == text.encode("utf-8")
    events = [
        json.loads(line) for line in (evidence.directory / "events.jsonl").read_text().splitlines()
    ]
    assert events[0]["request_bytes"] == len(raw)
    assert events[0]["response_bytes"] == len(text.encode("utf-8"))
    assert events[0]["response_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    with pytest.raises(ValueError, match="duplicate"):
        evidence.prepare(raw, "/v1/chat/completions")
    with pytest.raises(ValueError, match="sequential"):
        evidence.prepare(json.dumps(request(3)).encode(), "/v1/chat/completions")


def test_provider_title_does_not_increment_main_turns_and_disk_is_bounded(tmp_path, monkeypatch):
    evidence = provider.Evidence(tmp_path / "provider", RUN_ID, 3, 1024)
    for kind in ("title", "compaction"):
        evidence.prepare(json.dumps(auxiliary(kind)).encode(), "/v1/chat/completions")
    assert evidence.seen == set()
    evidence.prepare(json.dumps(request()).encode(), "/v1/responses")
    assert evidence.seen == {1}
    monkeypatch.setattr(provider, "MAX_EVIDENCE_BYTES", evidence.bytes)
    with pytest.raises(ValueError, match="byte cap"):
        evidence.store("overflow", b"1")
    assert not (evidence.directory / "overflow").exists()


@pytest.fixture
def server(tmp_path):
    evidence = provider.Evidence(tmp_path / "provider", RUN_ID, 3, 1024)
    http = provider.HTTPServer(("127.0.0.1", 0), provider.Handler)
    http.evidence = evidence
    thread = threading.Thread(target=lambda: http.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield http
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ("chat", "responses"))
async def test_real_sdk_consumes_stream_once_and_aux_never_counts(server, api):
    async with AsyncOpenAI(
        api_key="synthetic-only",
        base_url=f"http://127.0.0.1:{server.server_port}/v1",
        max_retries=0,
        timeout=3,
    ) as client:
        title = await client.chat.completions.create(**auxiliary("title"))
        assert title.choices[0].message.content == "Synthetic terminal acceptance workload"
        assert server.evidence.seen == set()
        if api == "chat":
            body = request()
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": "unused", "parameters": {"type": "object"}},
                }
            ]
            stream = await client.chat.completions.create(**body)
        else:
            stream = await client.responses.create(**request(api=api))
        async with stream:
            chunks = [chunk async for chunk in stream]
        if api == "chat":
            text = "".join(
                choice.delta.content or "" for chunk in chunks for choice in chunk.choices
            )
            assert chunks[-1].choices[0].finish_reason == "stop"
        else:
            text = "".join(
                chunk.delta for chunk in chunks if chunk.type == "response.output_text.delta"
            )
            assert chunks[-1].type == "response.completed"
            assert chunks[-1].response.output_text == text
        assert text == provider.output_text(RUN_ID, 1, 1024)
        assert text.count(provider.final_marker(RUN_ID, 1)) == 1
        assert server.evidence.seen == {1}
        with pytest.raises(BadRequestError):
            if api == "chat":
                await client.chat.completions.create(**body)
            else:
                await client.responses.create(**request(api=api))


def event(index=1, *, kind="user_turn", identity="000001"):
    encoded = provider.output_text(RUN_ID, index, 1024).encode()
    return {
        "event": "request",
        "request_id": identity,
        "kind": kind,
        "index": index,
        "wire_model": provider.MODEL,
        "response_bytes": len(encoded),
        "response_sha256": provider.digest(encoded),
        "summary_references": [],
        "summary_id": f"KODER_SOAK_SUMMARY_{RUN_ID}_{identity}" if kind == "compaction" else None,
    }


def test_ledger_requires_served_and_bytes_not_merely_requests(tmp_path):
    ledger = soak.ProviderLedger(tmp_path / "events.jsonl", 3)
    item = event()
    ledger.consume(item)
    expected = provider.output_text(RUN_ID, 1, 1024).encode()
    assert ledger.completed(1, expected) is None
    ledger.consume({"event": "served", "request_id": "000001"})
    assert ledger.completed(1, expected) == item
    with pytest.raises(measure.MeasurementError, match="byte/hash"):
        ledger.completed(1, expected + b"x")
    assert ledger.completed(2, expected) is None


@pytest.mark.parametrize(
    "events",
    [
        [event(), event()],
        [event(), event(identity="000002")],
        [{"event": "served", "request_id": "000001"}],
        [
            event(),
            {"event": "served", "request_id": "000001"},
            {"event": "served", "request_id": "000001"},
        ],
        [{"event": "error", "reason": "synthetic timeout"}],
        [{"event": "unknown"}],
        [{**event(), "wire_model": "different"}],
        [event(kind="unknown")],
    ],
)
def test_duplicate_or_orphan_ledger_entries_fail_not_fake_success(tmp_path, events):
    ledger = soak.ProviderLedger(tmp_path / "events.jsonl", 10)
    with pytest.raises(measure.MeasurementError):
        for item in events:
            ledger.consume(item)


def test_incremental_ledger_does_not_count_partial_lines_and_rejects_truncation(tmp_path):
    path = tmp_path / "events.jsonl"
    data = json.dumps(event()).encode()
    path.write_bytes(data[:20])
    ledger = soak.ProviderLedger(path, 3)
    ledger.refresh()
    assert ledger.requests == {} and ledger.offset == 0
    path.write_bytes(data + b"\n")
    ledger.refresh()
    ledger.refresh()
    assert len(ledger.requests) == 1
    path.write_bytes(b"")
    with pytest.raises(measure.MeasurementError, match="truncated"):
        ledger.refresh()


def test_ledger_rejects_oversize_events_and_keeps_aux_evidence_separate(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b"x" * (soak.MAX_EVENT_BYTES + 1))
    with pytest.raises(measure.MeasurementError, match="bounded"):
        soak.ProviderLedger(path, 2).refresh()
    ledger = soak.ProviderLedger(tmp_path / "unused", 3)
    auxiliary_event = event(kind="compaction")
    ledger.consume(auxiliary_event)
    ledger.consume({"event": "served", "request_id": "000001"})
    assert ledger.turns == {}
    summary = ledger.summary()["compaction"]
    assert summary["invocations"] == 1 and summary["application_evidence_ids"] == []
    ledger.summaries_seen.add(auxiliary_event["summary_id"])
    summary = ledger.summary()["compaction"]
    assert summary["missing_replay_summary_ids"] == [auxiliary_event["summary_id"]]
    assert summary["application_evidence_ids"] == []
    ledger.consume(
        {
            **event(identity="000002"),
            "summary_references": [auxiliary_event["summary_id"]],
        }
    )
    ledger.consume({"event": "served", "request_id": "000002"})
    assert ledger.summary()["compaction"]["application_evidence_ids"] == [
        auxiliary_event["summary_id"]
    ]


@pytest.fixture
def database(tmp_path):
    directory = tmp_path / "home/.koder"
    directory.mkdir(parents=True)
    path = directory / "koder.db"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE agent_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "session_id TEXT NOT NULL, message_data TEXT NOT NULL)"
    )
    connection.close()
    return path


def insert_items(database, items, session_id="synthetic-session"):
    connection = sqlite3.connect(database)
    try:
        connection.executemany(
            "INSERT INTO agent_messages(session_id, message_data) VALUES (?, ?)",
            [(session_id, json.dumps(item)) for item in items],
        )
        connection.commit()
    finally:
        connection.close()


def pair(index=1, text=None):
    return [
        {"role": "user", "content": provider.user_prompt(RUN_ID, index)},
        {
            "role": "assistant",
            "type": "message",
            "id": f"msg_real_sdk_{index}",
            "content": [
                {
                    "type": "output_text",
                    "text": (
                        text if text is not None else provider.output_text(RUN_ID, index, 1024)
                    ),
                }
            ],
        },
    ]


def observed(database, index=1):
    return soak.session_evidence(
        database,
        database.parents[2],
        "synthetic-session",
        RUN_ID,
        index,
        provider.output_text(RUN_ID, index, 1024),
    )


def test_actual_session_pair_retains_shapes_bytes_and_summary_without_modification(database):
    identifier = f"KODER_SOAK_SUMMARY_{RUN_ID}_000004"
    insert_items(
        database,
        [{"role": "user", "content": f"[Conversation compacted]\n\n{identifier}"}, *pair()],
    )
    before = database.read_bytes()
    result = observed(database)
    assert result["current_final_occurrences"] == 1
    assert result["user"]["row_id"] < result["assistant"]["row_id"]
    assert result["assistant"]["item"] == pair()[1]
    assert result["summary_ids"] == [identifier]
    assert result["snapshot_items"] == 3
    assert database.read_bytes() == before


def test_auxiliary_or_other_session_rows_do_not_acknowledge_a_turn(database):
    insert_items(database, pair(), session_id="another-session")
    insert_items(
        database, [{"role": "user", "content": "Quoted " + provider.final_marker(RUN_ID, 1)}]
    )
    assert observed(database) is None


@pytest.mark.parametrize(
    "items",
    [
        pair() + [pair()[1]],
        pair() + [pair()[0]],
        pair(text="wrong " + provider.final_marker(RUN_ID, 1)),
        list(reversed(pair())),
        pair() + pair(2),
        pair() + [{"role": "assistant", "content": provider.final_marker("f" * 32, 1)}],
    ],
)
def test_duplicates_wrong_bytes_order_and_foreign_or_future_finals_fail(database, items):
    insert_items(database, items)
    with pytest.raises(measure.MeasurementError):
        observed(database)


def test_session_only_the_new_pair_is_required_after_compaction(database):
    # Earlier receipts are exported per turn; compacted-away history is not invented.
    insert_items(database, pair(3))
    assert observed(database, 3)["index"] == 3
    with pytest.raises(measure.MeasurementError, match="future final"):
        observed(database)


def test_session_row_and_byte_observation_bounds(database, monkeypatch):
    insert_items(database, pair())
    monkeypatch.setattr(soak, "MAX_SESSION_BYTES", 5)
    with pytest.raises(measure.MeasurementError, match="bound"):
        observed(database)


def test_read_connection_always_closes_even_on_query_failure(tmp_path, monkeypatch):
    path = tmp_path / "db"
    path.write_bytes(b"synthetic")
    connection = Mock()
    connection.execute.side_effect = RuntimeError("query fails")
    monkeypatch.setattr(soak.sqlite3, "connect", Mock(return_value=connection))
    with pytest.raises(RuntimeError, match="query fails"):
        with soak.read_session(path, tmp_path):
            pass
    connection.close.assert_called_once()
    assert soak.sqlite3.connect.call_args.kwargs == {"uri": True, "timeout": 0.1}
    assert "mode=ro" in soak.sqlite3.connect.call_args.args[0]


def test_symlink_evidence_is_not_followed_even_inside_workspace(tmp_path):
    original = tmp_path / "real"
    original.write_bytes(b"synthetic")
    alias = tmp_path / "alias"
    alias.symlink_to(original)
    with pytest.raises(measure.MeasurementError, match="symlink"):
        soak.regular_file(alias, tmp_path)


def test_vt_capture_cap_keeps_previous_raw_bytes_and_never_fakes_a_write():
    raw = io.BytesIO()
    capture = soak.CappedVT(raw, limit=4)
    assert capture.write(b"\x1b[m") == 3
    with pytest.raises(measure.MeasurementError, match="byte cap"):
        capture.write(b"xx")
    assert raw.getvalue() == b"\x1b[m" and capture.bytes == 3
    broken = soak.CappedVT(SimpleNamespace(write=lambda _data: 0))
    with pytest.raises(measure.MeasurementError, match="incomplete"):
        broken.write(b"x")


def test_deadline_is_global_and_never_returns_infinite_or_negative_wait(monkeypatch):
    monkeypatch.setattr(soak.time, "monotonic", lambda: 10.0)
    assert soak.Deadline(11.0).remaining(90) == 1.0
    assert soak.Deadline(100.0).remaining(5) == 5.0
    with pytest.raises(measure.MeasurementError, match="deadline"):
        soak.Deadline(10.0).remaining(90)


def test_wait_clamps_to_global_deadline_and_samples_numeric_resources(monkeypatch):
    monkeypatch.setattr(soak.time, "monotonic", lambda: 10.0)
    observer = SimpleNamespace(
        wait_for=lambda predicate, timeout, description: (predicate(), timeout, description)
    )
    resources = SimpleNamespace(sample=Mock())
    assert soak.wait_for(observer, lambda: True, 90, "turn", resources, soak.Deadline(12)) == (
        True,
        2.0,
        "turn",
    )
    resources.sample.assert_called_once_with(observer)


def test_numeric_ps_tree_and_group_scopes_are_not_conflated(monkeypatch):
    result = SimpleNamespace(
        returncode=0,
        stdout=(
            "100 1 100 1000 00:01.20\n"
            "101 100 100 2000 00:00.30\n"
            "102 101 102 3000 00:00.10\n"  # Currently discoverable, not in owned group.
            "900 1 900 8000 00:04.00\n"  # Unrelated; never logged in the returned groups.
        ),
    )
    execute = Mock(return_value=result)
    monkeypatch.setattr(soak.subprocess, "run", execute)
    monkeypatch.setattr(soak.memory_budget, "footprint_kib", lambda pid: pid * 10)
    snapshot = soak.resource_snapshot(100, 101)
    assert snapshot["tree_footprint_kib"] == 3030
    assert snapshot["owned_group_rss_kib"] == 3000
    assert snapshot["tree_rss_kib"] == 6000
    assert [row["pid"] for row in snapshot["outside_group_descendants"]] == [102]
    assert "900" not in json.dumps(snapshot)
    assert execute.call_args.args[0] == ["/bin/ps", "-A", "-o", "pid=,ppid=,pgid=,rss=,time="]
    assert execute.call_args.kwargs["timeout"] == 1


@pytest.mark.parametrize(
    "text",
    [
        "100 x 100 1 00:01",
        "100 1 100 -1 00:01",
        "100 1 100 1 secret-args",
        "100 1 100 1 00:01 extra",
    ],
)
def test_ps_rejects_nonnumeric_or_unexpected_columns(text):
    with pytest.raises(ValueError):
        soak.parse_ps(text)


def test_ps_cpu_days_and_unavailable_are_not_zero(monkeypatch):
    assert soak.parse_ps("1 0 1 40 2-01:02:03.50")[0]["cpu_s"] == 176523.5
    monkeypatch.setattr(soak.subprocess, "run", Mock(side_effect=OSError("unavailable")))
    result = soak.resource_snapshot(100, 101)
    assert result["status"] == "unmeasured"
    assert "owned_group_rss_kib" not in result


def test_resources_bound_memory_and_retain_all_raw_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(
        soak,
        "resource_snapshot",
        lambda *_: {
            "status": "observed",
            "owned_group_rss_kib": 1000,
            "outside_group_descendants": [],
        },
    )
    resources = soak.Resources(tmp_path / "rss.jsonl", 1)
    observer = SimpleNamespace(process=SimpleNamespace(pid=100), receipt={"pid": 101})
    for _ in range(100):
        resources.sample(observer, force=True)
    assert len(resources.last) == 12 and resources.count == 100
    assert len(resources.path.read_text().splitlines()) == 100
    assert resources.summary()["peak_owned_group_rss_kib"] == 1000
    monkeypatch.setattr(
        soak,
        "resource_snapshot",
        lambda *_: {
            "status": "observed",
            "owned_group_rss_kib": 1000,
            "outside_group_descendants": [{"pid": 102}],
        },
    )
    with pytest.raises(measure.MeasurementError, match="outside owned"):
        resources.sample(observer, force=True)
    assert resources.escaped


def test_export_only_synthetic_owned_files_precedes_removal(tmp_path, monkeypatch):
    root = tmp_path / "owned"
    directory = root / "home/.koder"
    directory.mkdir(parents=True)
    (directory / "koder.db").write_bytes(b"synthetic closed sqlite")
    (root / "provider").mkdir()
    (root / "provider/000001.response.txt").write_text("中文", encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    process = SimpleNamespace(pid=123, returncode=-15)
    order = []
    monkeypatch.setattr(measure, "stop_owned", lambda child: order.append(("stop", child.pid)))

    def release(children, fds, directory):
        assert children == [] and fds == [4]
        assert (
            artifacts / "export/home/.koder/koder.db"
        ).read_bytes() == b"synthetic closed sqlite"
        order.append(("remove", str(directory)))

    monkeypatch.setattr(measure, "release_owned", release)
    result = soak.cleanup([process], [4], root, artifacts)
    assert result["status"] == "removed"
    assert order == [("stop", 123), ("remove", str(root))]
    assert result["export"]["files"] == 2
    manifest = json.loads((artifacts / "export.json").read_text())
    assert manifest["provider/000001.response.txt"]["bytes"] == 6


@pytest.mark.parametrize("failure", ("stop", "export", "escape"))
def test_cleanup_retains_home_on_failure_and_never_signals_unowned_process(
    tmp_path, monkeypatch, failure
):
    root = tmp_path / "owned"
    root.mkdir()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    children = [SimpleNamespace(pid=123, returncode=-15), SimpleNamespace(pid=124, returncode=-15)]
    stopped, closed = [], []

    def stop(child):
        stopped.append(child.pid)
        if failure == "stop" and child.pid == 124:
            raise RuntimeError("owned group still alive")

    monkeypatch.setattr(measure, "stop_owned", stop)
    monkeypatch.setattr(measure, "release_owned", Mock())
    monkeypatch.setattr(soak.os, "close", closed.append)
    if failure == "export":
        monkeypatch.setattr(soak, "export_evidence", Mock(side_effect=OSError("export failed")))
    result = soak.cleanup(children, [4, 5], root, artifacts, retain=failure == "escape")
    assert result["status"] == "retained" and root.exists()
    assert stopped == [124, 123] and closed == [4, 5]
    measure.release_owned.assert_not_called()


def test_export_refuses_symlink_to_real_or_other_private_data(tmp_path):
    root, artifacts = tmp_path / "owned", tmp_path / "artifacts"
    (root / "provider").mkdir(parents=True)
    artifacts.mkdir()
    outside = tmp_path / "unrelated"
    outside.write_text("do not read", encoding="utf-8")
    (root / "provider/link").symlink_to(outside)
    with pytest.raises(measure.MeasurementError):
        soak.export_evidence(root, artifacts)
    assert not (artifacts / "export/provider/link").exists()


def successful_result(options):
    return {
        "workload_elapsed_seconds": options.duration_seconds,
        "completed_turns": options.turns,
        "vt_verified_turns": options.turns,
        "semantic_bytes": options.turns * options.bytes_per_turn,
        "before_probe": {"passed": True},
        "after_probe": {"passed": True},
        "provider": {
            "export_verified": True,
            "persistence_export_verified": True,
            "replay_export_verified": True,
            "requests": {"user_turn": options.turns, "title": 1, "compaction": 1},
            "served": {"user_turn": options.turns, "title": 1, "compaction": 1},
            "unserved_requests": [],
            "compaction": {
                "unconfirmed_summary_ids": [],
                "missing_session_summary_ids": [],
                "missing_replay_summary_ids": [],
                "served_summary_ids": ["synthetic-summary"],
                "session_observed_summary_ids": ["synthetic-summary"],
                "replayed_in_main_request_ids": ["synthetic-summary"],
                "application_evidence_ids": ["synthetic-summary"],
            },
        },
        "resources": {"samples": 100, "unmeasured_samples": 0},
        "cleanup": {"status": "removed"},
        "source_fingerprint": {"sha256": "synthetic"},
        "source_fingerprint_after": {"sha256": "synthetic"},
        "runtime": {"packages": {"koder": "synthetic"}},
        "runtime_after": {"packages": {"koder": "synthetic"}},
        "failures": [],
    }


def test_pass_requires_floor_and_smoke_is_never_acceptance_even_if_long(options):
    result = successful_result(options)
    assert soak.assess(options, result)["status"] == "workload_pass"
    assert soak.assess(options, result)["workload_acceptance"]
    assert not soak.assess(options, result)["acceptance"]
    assert not soak.assess(options, result)["p4_acceptance"]
    assessed = soak.assess(replace(options, smoke=True), result)
    assert assessed["status"] == "smoke_complete"
    assert not assessed["acceptance"] and not assessed["performance_acceptance"]


def test_short_smoke_can_complete_with_honest_compaction_gap(options):
    options = replace(options, smoke=True, duration_seconds=2, turns=2)
    result = successful_result(options)
    result["provider"]["compaction"]["application_evidence_ids"] = []
    result["provider"]["compaction"]["served_summary_ids"] = []
    result["provider"]["compaction"]["session_observed_summary_ids"] = []
    result["provider"]["compaction"]["replayed_in_main_request_ids"] = []
    assessment = soak.assess(options, result)
    assert assessment["status"] == "smoke_complete"
    assert not assessment["normal_compaction_observed"]
    assert not assessment["acceptance"] and not assessment["acceptance_floor_met"]


@pytest.mark.parametrize(
    "change",
    [
        {"workload_elapsed_seconds": 3599},
        {"completed_turns": 499},
        {"semantic_bytes": 10},
        {"vt_verified_turns": 499},
        {"before_probe": {}},
        {"after_probe": {}},
        {"cleanup": {"status": "retained"}},
        {"provider": {}},
        {"resources": {"samples": 100, "unmeasured_samples": 1}},
        {"source_fingerprint_after": {"sha256": "changed"}},
        {"runtime_after": {"packages": {"koder": "changed"}}},
        {"failures": [{"phase": "synthetic timeout"}]},
    ],
)
def test_incomplete_timeout_resource_or_identity_drift_never_passes(options, change):
    result = {**successful_result(options), **change}
    assessment = soak.assess(options, result)
    assert not assessment["workload_acceptance"] and not assessment["workload_complete"]
    assert assessment["status"] in ("incomplete", "failed")


def test_long_gate_needs_observed_applied_normal_compaction(options):
    result = successful_result(options)
    result["provider"]["compaction"]["application_evidence_ids"] = []
    result["provider"]["compaction"]["replayed_in_main_request_ids"] = []
    result["provider"]["compaction"]["missing_replay_summary_ids"] = ["synthetic-summary"]
    assessment = soak.assess(options, result)
    assert assessment["status"] == "incomplete" and not assessment["acceptance"]


def test_failure_report_survives_preflight_and_does_not_launch_app(options, monkeypatch):
    monkeypatch.setattr(
        measure, "load_pyte", Mock(side_effect=measure.MeasurementError("observer missing"))
    )
    monkeypatch.setattr(soak.subprocess, "Popen", Mock(side_effect=AssertionError("never launch")))
    code, artifacts = soak.run_soak(replace(options, smoke=True))
    report = json.loads((artifacts / "report.json").read_text())
    assert code == 1 and report["status"] == "failed"
    assert report["failures"][0]["phase"] == "preflight"
    assert report["semantic_bytes"] == report["completed_turns"] == 0
    soak.subprocess.Popen.assert_not_called()


def test_failure_report_preserves_keyboard_interrupt(options, monkeypatch):
    monkeypatch.setattr(measure, "load_pyte", Mock(side_effect=KeyboardInterrupt))
    code, artifacts = soak.run_soak(replace(options, smoke=True))
    assert code == 130
    assert (
        json.loads((artifacts / "report.json").read_text())["failures"][0]["type"]
        == "KeyboardInterrupt"
    )


def test_artifact_writes_do_not_overwrite_existing_evidence(tmp_path):
    path = tmp_path / "report.json"
    soak.write_json(path, {"first": True})
    with pytest.raises(FileExistsError):
        soak.write_json(path, {"second": True})
    assert json.loads(path.read_text()) == {"first": True}
    assert path.stat().st_mode & 0o777 == 0o600


def test_partial_final_provider_event_is_a_failure_after_stop(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text('{"event":"error"', encoding="utf-8")
    ledger = soak.ProviderLedger(path, 3)
    ledger.refresh()
    with pytest.raises(measure.MeasurementError, match="incomplete final"):
        ledger.refresh(final=True)


@pytest.mark.parametrize("tamper", (None, "request", "response", "orphan", "late-error"))
def test_stopped_export_rechecks_actual_bytes_kinds_and_late_errors(tmp_path, options, tamper):
    artifacts = tmp_path / "artifacts"
    (artifacts / "export").mkdir(parents=True)
    evidence = provider.Evidence(artifacts / "export/provider", RUN_ID, 3, 1024)
    body, text, identity, _ = evidence.prepare(json.dumps(request()).encode(), "/v1/responses")
    evidence.event(event="served", request_id=identity)
    if tamper == "request":
        (evidence.directory / f"{identity}.request.json").write_text(
            json.dumps(auxiliary("title")), encoding="utf-8"
        )
    elif tamper == "response":
        (evidence.directory / f"{identity}.response.txt").write_text("wrong", encoding="utf-8")
    elif tamper == "orphan":
        (evidence.directory / "000004.request.json").write_text("{}", encoding="utf-8")
    elif tamper == "late-error":
        evidence.event(event="error", reason="late synthetic failure")
    result = {"run_id": RUN_ID}
    selected = replace(options, smoke=True, turns=3, bytes_per_turn=1024)
    if tamper is None:
        soak.verify_provider_export(selected, artifacts, result)
        assert result["provider"]["export_verified"]
        assert result["provider"]["served"]["user_turn"] == 1
        assert body["model"] == provider.MODEL and text
    else:
        with pytest.raises(measure.MeasurementError):
            soak.verify_provider_export(selected, artifacts, result)
        assert "provider" not in result


def test_request_cap_and_oversize_body_do_not_write_unbounded_input(tmp_path, monkeypatch):
    evidence = provider.Evidence(tmp_path / "provider", RUN_ID, 1, 1024)
    monkeypatch.setattr(provider, "MAX_REQUEST_BYTES", 2)
    with pytest.raises(ValueError, match="request exceeds"):
        evidence.prepare(b"xxx", "/v1/responses")
    assert evidence.requests == 0 and not list(evidence.directory.iterdir())
    monkeypatch.setattr(provider, "MAX_REQUEST_BYTES", 8 * 1024 * 1024)
    evidence.requests = 20
    with pytest.raises(ValueError, match="request cap"):
        evidence.prepare(json.dumps(auxiliary("title")).encode(), "/v1/responses")
    assert not list(evidence.directory.iterdir())


def test_missing_sample_is_recorded_not_converted_to_zero_rss(tmp_path, monkeypatch):
    monkeypatch.setattr(
        soak,
        "resource_snapshot",
        lambda *_: {
            "status": "unmeasured",
            "reason": "synthetic ps timeout",
        },
    )
    resources = soak.Resources(tmp_path / "resources.jsonl", 1)
    observer = SimpleNamespace(process=SimpleNamespace(pid=100), receipt={"pid": 101})
    resources.sample(observer, force=True)
    summary = resources.summary()
    assert summary["samples"] == summary["unmeasured_samples"] == 1
    assert summary["peak_owned_group_rss_kib"] is None
    assert summary["first"] is None


def test_probe_reuses_full_draft_and_checks_left_and_restored_caret(tmp_path, monkeypatch):
    calls = []

    class Observer:
        def __init__(self):
            self.draft = ""
            self.screen = SimpleNamespace(cursor=SimpleNamespace(x=2, y=5), display=["synthetic"])

        def operational_ready(self):
            return True

        def composer(self, draft, *, at_end=False):
            return self.draft == draft and (
                not at_end or self.screen.cursor.x == 2 + len(measure._cells(draft))
            )

        def write(self, data):
            calls.append(data)
            if data == b"\x1b[D":
                self.screen.cursor.x -= 1
            elif data == b"\x1b[C":
                self.screen.cursor.x += 1
            elif data == b"\x01\x0b":
                self.draft = ""
                self.screen.cursor.x = 2

        def wait_for(self, predicate, _timeout, _description):
            assert predicate()
            return 1.0

    observer = Observer()

    def existing_probe(target, index, draft, *, streaming):
        assert target is observer and not streaming and draft == observer.draft
        marker, kind = measure.input_marker(index, False)
        observer.draft += marker
        observer.screen.cursor.x += len(measure._cells(marker))
        return {"kind": kind, "latency_ms": 1.0}, observer.draft

    monkeypatch.setattr(measure, "observe_input", existing_probe)
    result = soak.probe_draft(observer, 4, tmp_path, "before")
    assert result["draft"] == "Q0中0Q1中1"
    assert result["left_cursor"][0] == result["end_cursor"][0] - 1
    assert calls == [b"\x1b[D", b"\x1b[C", b"\x01\x0b"]
    assert observer.draft == ""
    assert not result["performance_acceptance"]


def test_provider_or_session_timeout_does_not_acknowledge_attempted_turn(
    tmp_path, options, monkeypatch
):
    selected = replace(options, smoke=True, turns=2, duration_seconds=1)
    result = {
        "run_id": RUN_ID,
        "session_id": "synthetic-session",
        "completed_turns": 0,
        "semantic_bytes": 0,
        "failures": [],
    }
    root, artifacts = tmp_path / "owned", tmp_path / "artifacts"
    root.mkdir()
    artifacts.mkdir()
    observer = SimpleNamespace(
        operational_ready=lambda: True,
        composer=lambda *_a, **_k: True,
        write=Mock(),
        screen=SimpleNamespace(soak_history=soak.RenderedHistory(), columns=measure.COLUMNS),
    )
    resources = SimpleNamespace(sample=Mock())
    monkeypatch.setattr(soak, "probe_draft", lambda *_: {"passed": True})

    def wait(_observer, _predicate, _timeout, description, _resources, _deadline):
        if description == "provider/Session/VT final":
            raise measure.MeasurementError("synthetic bounded turn timeout")
        return 0

    monkeypatch.setattr(soak, "wait_for", wait)
    with pytest.raises(measure.MeasurementError, match="turn timeout"):
        soak.run_workload(observer, root, resources, selected, artifacts, result)
    assert result["completed_turns"] == result["semantic_bytes"] == 0
    assert not (artifacts / "turns.jsonl").exists()
    assert observer.write.call_args_list[-1].args == (b"\r",)
    assert result["provider"]["requests"] == {}


@pytest.mark.parametrize("failure", (None, "fixture_spawn", "application_spawn", "workload"))
def test_session_launch_has_selected_runtime_private_state_and_owned_cleanup_only(
    tmp_path, options, monkeypatch, failure
):
    root = tmp_path / "owned"
    for name in ("home", "config", "cache", "data", "tmp", "repo"):
        (root / name).mkdir(parents=True)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    monkeypatch.setattr(measure, "fresh_workspace", lambda: root)
    monkeypatch.setattr(soak, "history_observer", lambda module: module)
    monkeypatch.setattr(measure, "loopback_ready", lambda _p: "http://127.0.0.1:12345/v1")
    monkeypatch.setenv("KODER_API_KEY", "inherited-secret-not-for-child")
    monkeypatch.setenv("HTTPS_PROXY", "inherited-secret-not-for-child")
    calls, children, raw_handles = [], [], []

    def spawn(command, **kwargs):
        calls.append((command, kwargs))
        if (failure == "fixture_spawn" and len(calls) == 1) or (
            failure == "application_spawn" and len(calls) == 2
        ):
            raise OSError("synthetic spawn error")
        process = SimpleNamespace(pid=100 + len(calls), poll=lambda: None, returncode=-15)
        children.append(process)
        return process

    monkeypatch.setattr(soak.subprocess, "Popen", spawn)
    stop = Mock()
    monkeypatch.setattr(measure, "stop_owned", stop)
    monkeypatch.setattr(
        measure,
        "checked_receipt",
        lambda *_a: {"pid": 102, "runtime_python": str(options.measurement.runtime_python)},
    )
    monkeypatch.setattr(
        measure, "retain_receipt", lambda _p, receipt, target: soak.write_json(target, receipt)
    )

    class Observer:
        def __init__(self, master, process, fixture, raw, _pyte):
            self.master, self.process, self.fixture, self.raw = master, process, fixture, raw
            self.overhead = {"synthetic": True}
            raw_handles.append(raw.handle)

        def wait_for(self, predicate, _timeout, _description):
            assert predicate()
            return 0

        def operational_ready(self):
            return True

        def composer(self, *_a, **_k):
            return True

        def alive(self):
            pass

    monkeypatch.setattr(measure, "TerminalObserver", Observer)
    result = {"run_id": RUN_ID, "failures": []}
    context = soak.soak_session(
        options, "/private/uv", {"prefix": "/selected/runtime"}, None, artifacts, result
    )
    if failure:
        with pytest.raises((OSError, RuntimeError)):
            with context:
                raise RuntimeError("synthetic workload failure")
    else:
        with context as (observer, owned, resources):
            assert owned == root
            observer.raw.write(b"literal VT")
            assert resources.count == 0
    assert result["cleanup"]["status"] == "removed" and not root.exists()
    assert [call.args[0] for call in stop.call_args_list] == list(reversed(children))
    assert all(handle.closed for handle in raw_handles)
    for command, kwargs in calls:
        assert command[:4] == ["/private/uv", "run", "--no-project", "--no-env-file"]
        assert command[command.index("--python") + 1] == str(options.measurement.runtime_python)
        assert kwargs["start_new_session"] is True and kwargs["cwd"] == root / "repo"
        assert kwargs["env"]["UV_PYTHON"] == str(options.measurement.runtime_python)
        assert kwargs["env"]["UV_PROJECT_ENVIRONMENT"] == "/selected/runtime"
        assert kwargs["env"]["KODER_CONTEXT_WINDOW"] == "128000"
        assert kwargs["env"]["KODER_SMALL_MODEL_CONTEXT_WINDOW"] == "128000"
        assert not any("COMPACT" in key for key in kwargs["env"])
        assert kwargs["env"]["KODER_NO_UPDATE_CHECK"] == "1"
        assert kwargs["env"]["HOME"] == str(root / "home")
        assert "inherited-secret-not-for-child" not in json.dumps(kwargs["env"])
    if len(calls) == 2:
        command, kwargs = calls[1]
        assert str(options.measurement.source_root) in command
        assert "c.__file__" in command[command.index("-c") + 1]
        assert kwargs["env"]["KODER_BASE_URL"] == "http://127.0.0.1:12345/v1"


def test_run_soak_rechecks_runtime_and_returns_zero_only_for_complete_smoke(
    options, tmp_path, monkeypatch
):
    selected = replace(options, smoke=True, turns=2, duration_seconds=2)
    monkeypatch.setattr(measure, "load_pyte", lambda: object())
    monkeypatch.setattr(soak.importlib.metadata, "version", lambda _name: "synthetic")
    metadata = {"packages": {"koder": "synthetic"}, "prefix": "/selected/runtime"}
    snapshots = Mock(return_value=metadata)
    monkeypatch.setattr(measure, "runtime_metadata", snapshots)
    monkeypatch.setattr(soak, "fingerprint", lambda _root: {"sha256": "synthetic"})
    monkeypatch.setattr(soak, "verify_provider_export", lambda *_: None)

    @contextmanager
    def session(_options, _uv, _metadata, _pyte, _artifacts, result):
        try:
            yield None, None, None
        finally:
            result["cleanup"] = {"status": "removed"}
            result["resources"] = {"samples": 2, "unmeasured_samples": 0}

    monkeypatch.setattr(soak, "soak_session", session)

    def workload(_observer, _root, _resources, selected, _artifacts, result):
        for key, value in successful_result(selected).items():
            if key not in (
                "runtime",
                "runtime_after",
                "source_fingerprint",
                "source_fingerprint_after",
            ):
                result[key] = value

    monkeypatch.setattr(soak, "run_workload", workload)
    code, artifacts = soak.run_soak(selected)
    report = json.loads((artifacts / "report.json").read_text())
    assert code == 0 and report["status"] == "smoke_complete"
    assert report["performance_acceptance"] is False and report["acceptance"] is False
    assert snapshots.call_count == 2


def test_fingerprint_covers_the_workload_observer_fixture_and_cost_map(tmp_path):
    for relative in (
        *soak.SOURCE_EXTRAS,
        "pyproject.toml",
        "koder_agent/cli.py",
        "scripts/fake_openai_chat_server.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic source\n", encoding="utf-8")
    before = soak.fingerprint(tmp_path)
    assert set(soak.SOURCE_EXTRAS) <= before["files"].keys()
    (tmp_path / soak.PROVIDER_PATH).write_text("# changed fixture\n", encoding="utf-8")
    assert soak.fingerprint(tmp_path)["sha256"] != before["sha256"]


@pytest.mark.parametrize("allowance", (1, 100, True, -1, "25600"))
def test_provider_never_invents_usage_or_ignores_output_allowance(tmp_path, allowance):
    evidence = provider.Evidence(tmp_path / "provider", RUN_ID, 1, 1024)
    with pytest.raises(ValueError, match="allowance"):
        evidence.prepare(json.dumps(request(max_output_tokens=allowance)).encode(), "/v1/responses")
    assert not list(evidence.directory.glob("*.response.txt"))


def test_default_content_fits_unchanged_main_output_allowance(tmp_path):
    evidence = provider.Evidence(tmp_path / "provider", RUN_ID, 500, 24576)
    body, content, identity, api = evidence.prepare(
        json.dumps(request(max_output_tokens=25600)).encode(), "/v1/responses"
    )
    assert len(content.encode("utf-8")) <= 25600
    assert "usage" not in provider.completion(body, content, identity, api)


@pytest.fixture
def real_pyte():
    # Also run this file in the already-provisioned observer/test overlay.
    # The actual application interpreter is never changed to acquire pyte.
    return pytest.importorskip("pyte", reason="run real VT adversaries in observer overlay")


def make_vt_observer(pyte_module):
    alive = SimpleNamespace(poll=lambda: None, pid=123)
    return measure.TerminalObserver(
        -1,
        alive,
        alive,
        soak.CappedVT(io.BytesIO()),
        soak.history_observer(pyte_module),
    )


def feed_vt(observer, text: str, *, chunks=65536):
    data = text.encode("utf-8")
    for offset in range(0, len(data), chunks):
        block = data[offset : offset + chunks]
        observer.raw.write(block)
        observer.stream.feed(block)


def body_vt(text: str, draft="") -> str:
    # Leave all body rows above the composer; this is a real VT program, not
    # pre-populated Screen/display strings. Full-screen LF creates scrollback.
    return (
        "\x1b[2J\x1b[H"
        + text.replace("\n", "\r\n")
        + "\r\n" * 6
        + "".join(f"\x1b[{row};1H\x1b[2K" for row in range(44, 49))
        + "\x1b[46;1H› "
        + draft
        + "\x1b[47;1H koder-fixture · ~/repo"
        + f"\x1b[46;{3 + len(measure._cells(draft))}H\x1b[?25h"
    )


@pytest.mark.parametrize(
    "case", ("exact", "marker_only", "missing", "changed", "duplicated", "unframed_duplicate")
)
@pytest.mark.parametrize("chunks", (65536, 7))
def test_real_vt_complete_body_not_marker_and_scrolled_duplicate_is_rejected(
    real_pyte, tmp_path, case, chunks
):
    observer = make_vt_observer(real_pyte)
    payload = provider.output_text(RUN_ID, 1, 24576)
    body = provider.visible_body(payload)
    history = observer.screen.soak_history
    history.begin(RUN_ID, 1, payload, measure.COLUMNS)
    displayed = body
    if case == "marker_only":
        displayed = provider.final_marker(RUN_ID, 1) + "\n"
    elif case == "missing":
        lines = body.splitlines()
        del lines[8]  # Missing row is long gone from the final viewport.
        displayed = "\n".join(lines) + "\n"
    elif case == "changed":
        displayed = body.replace("中文校验", "中文错验", 1)
    elif case == "duplicated":
        displayed = body * 2
    elif case == "unframed_duplicate":
        displayed = "\n".join(body.splitlines()[1:-1]) + "\n" + body
    feed_vt(observer, body_vt(displayed), chunks=chunks)
    assert observer.text().count(provider.final_marker(RUN_ID, 1)) == 1
    if case == "exact":
        evidence = history.seal(observer.screen, tmp_path / "vt.json")
        assert evidence["body_utf8_bytes"] == len(body.encode("utf-8"))
        assert evidence["body_utf8_bytes"] < len(payload.encode("utf-8"))
        assert evidence["scrolled_rows_observed"] > measure.ROWS
        assert evidence["body_sha256"] == provider.digest(body.encode())
    elif case in ("duplicated", "unframed_duplicate"):
        with pytest.raises(measure.MeasurementError, match="duplicat"):
            history.inspect(observer.screen)
    else:
        assert history.inspect(observer.screen) is None
        with pytest.raises(measure.MeasurementError, match="body incomplete"):
            history.seal(observer.screen, tmp_path / "must-not-exist.json")
        assert not (tmp_path / "must-not-exist.json").exists()


def test_real_vt_same_cells_repaint_is_not_duplicate_history(real_pyte, tmp_path):
    observer = make_vt_observer(real_pyte)
    payload = provider.output_text(RUN_ID, 1, 1024)
    body = provider.visible_body(payload)
    history = observer.screen.soak_history
    history.begin(RUN_ID, 1, payload, measure.COLUMNS)
    for _ in range(10):
        feed_vt(observer, body_vt(body))
    evidence = history.seal(observer.screen, tmp_path / "vt.json")
    assert evidence["begin_occurrences"] == evidence["final_occurrences"] == 1
    assert evidence["scrolled_rows_observed"] == 0
    assert observer.raw.bytes > 10 * len(body.encode())  # Never use this as occurrence evidence.


def test_sealed_body_cannot_reappear_at_new_rows_during_a_later_turn(real_pyte, tmp_path):
    observer = make_vt_observer(real_pyte)
    first = provider.output_text(RUN_ID, 1, 24576)
    history = observer.screen.soak_history
    history.begin(RUN_ID, 1, first, measure.COLUMNS)
    feed_vt(observer, body_vt(provider.visible_body(first)))
    history.seal(observer.screen, tmp_path / "first.json")
    second = provider.output_text(RUN_ID, 2, 24576)
    history.begin(RUN_ID, 2, second, measure.COLUMNS)
    with pytest.raises(measure.MeasurementError, match="duplicate sealed"):
        feed_vt(observer, body_vt(provider.visible_body(first)))
        history.inspect(observer.screen)


@pytest.mark.parametrize("control", ("\x1bc", "\x1b[3J", "\x1b[?1049h"))
def test_terminal_history_destructive_modes_fail_closed(real_pyte, control):
    observer = make_vt_observer(real_pyte)
    observer.screen.soak_history.begin(
        RUN_ID, 1, provider.output_text(RUN_ID, 1, 1024), measure.COLUMNS
    )
    with pytest.raises(measure.MeasurementError, match="history evidence"):
        feed_vt(observer, control)


def test_history_bound_never_silently_discards_duplicate_evidence(real_pyte, monkeypatch):
    observer = make_vt_observer(real_pyte)
    observer.screen.soak_history.begin(
        RUN_ID, 1, provider.output_text(RUN_ID, 1, 1024), measure.COLUMNS
    )
    monkeypatch.setattr(soak, "MAX_HISTORY_ROWS", 4)
    with pytest.raises(measure.MeasurementError, match="no rows discarded"):
        feed_vt(observer, "body\r\n" * 100)
    assert len(observer.screen.soak_history.rows) == 4


@pytest.mark.parametrize(
    "case", ("exact", "marker_only", "missing", "changed", "duplicated", "unframed_duplicate")
)
def test_run_workload_real_pyte_adversary_cannot_credit_unseen_body(
    real_pyte, tmp_path, monkeypatch, options, case
):
    root = tmp_path / "owned"
    database = root / "home/.koder/koder.db"
    database.parent.mkdir(parents=True)
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE agent_messages(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, message_data TEXT)"
    )
    connection.close()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    evidence = provider.Evidence(root / "provider", RUN_ID, 1, 24576)
    clock = [100.0]

    def now():
        clock[0] += 0.01
        return clock[0]

    class Observer(measure.TerminalObserver):
        def __init__(self):
            alive = SimpleNamespace(poll=lambda: None, pid=123)
            super().__init__(
                -1,
                alive,
                alive,
                soak.CappedVT(io.BytesIO()),
                soak.history_observer(real_pyte),
                "next",
            )
            feed_vt(self, body_vt(""))

        def pump(self, seconds=0.005):
            self.alive()

        def write(self, data):
            if data != b"\r":
                feed_vt(self, body_vt("", data.decode()))
            else:
                body, text, identity, _ = evidence.prepare(
                    json.dumps(request()).encode(), "/v1/responses"
                )
                evidence.event(event="served", request_id=identity)
                insert_items(
                    database, [body["messages"][0], {"role": "assistant", "content": text}]
                )
                visible = provider.visible_body(text)
                if case == "marker_only":
                    visible = provider.final_marker(RUN_ID, 1) + "\n"
                elif case == "missing":
                    lines = visible.splitlines()
                    del lines[7]
                    visible = "\n".join(lines) + "\n"
                elif case == "changed":
                    visible = visible.replace("中文校验", "BAD BODY", 1)
                elif case == "duplicated":
                    visible *= 2
                elif case == "unframed_duplicate":
                    visible = "\n".join(visible.splitlines()[1:-1]) + "\n" + visible
                feed_vt(self, body_vt(visible))
            self.last_output = now()

    monkeypatch.setattr(soak.time, "monotonic", now)
    monkeypatch.setattr(measure.termios, "tcgetattr", lambda _fd: [0, 0, 0, 0])
    monkeypatch.setattr(soak, "probe_draft", lambda *_: {"passed": True})
    observer = Observer()
    result = {
        "run_id": RUN_ID,
        "session_id": "synthetic-session",
        "completed_turns": 0,
        "semantic_bytes": 0,
        "failures": [],
    }
    selected = replace(
        options, duration_seconds=2, turns=1, turn_timeout=3, completion_grace=4, smoke=True
    )
    resources = SimpleNamespace(sample=lambda *_a, **_k: None)
    if case == "exact":
        soak.run_workload(observer, root, resources, selected, artifacts, result)
        assert result["completed_turns"] == result["vt_verified_turns"] == 1
        assert result["semantic_bytes"] == len(
            provider.visible_body(provider.output_text(RUN_ID, 1, 24576)).encode()
        )
    else:
        with pytest.raises(measure.MeasurementError):
            soak.run_workload(observer, root, resources, selected, artifacts, result)
        assert result["completed_turns"] == result["semantic_bytes"] == 0
        assert not (artifacts / "turns.jsonl").exists()


@pytest.mark.parametrize("kind", ("persisted_only", "replayed_only", "both"))
def test_500_request_ledger_requires_both_persistence_and_subsequent_replay(
    options, tmp_path, kind
):
    ledger = soak.ProviderLedger(tmp_path / "unused", 2016)
    compact = event(kind="compaction")
    identity = compact["summary_id"]
    ledger.consume(compact)
    ledger.consume({"event": "served", "request_id": "000001"})
    if kind != "replayed_only":
        ledger.summaries_seen.add(identity)
    for index in range(1, 501):
        main = event(index, identity=f"{index + 1:06d}")
        if kind != "persisted_only":
            main["summary_references"] = [identity]
        ledger.consume(main)
        ledger.consume({"event": "served", "request_id": main["request_id"]})
    result = successful_result(options)
    result["provider"] = {
        **ledger.summary(),
        "export_verified": True,
        "persistence_export_verified": True,
        "replay_export_verified": True,
    }
    assessment = soak.assess(options, result)
    assert assessment["workload_acceptance"] is (kind == "both")
    assert assessment["checks"]["compaction_persisted"] is (kind != "replayed_only")
    assert assessment["checks"]["compaction_replayed_subsequently"] is (kind != "persisted_only")
    assert not assessment["acceptance"] and not assessment["p4_acceptance"]


def test_a_summary_cannot_replay_before_its_served_response(tmp_path):
    ledger = soak.ProviderLedger(tmp_path / "unused", 3)
    compact = event(kind="compaction")
    ledger.consume(compact)
    with pytest.raises(measure.MeasurementError, match="precedes"):
        ledger.consume({**event(identity="000002"), "summary_references": [compact["summary_id"]]})


@pytest.mark.parametrize(
    "tamper", (None, "invented_reference", "id_only_body", "missing_persisted_body")
)
def test_summary_replay_and_persistence_are_reconciled_with_exported_bodies(
    options, tmp_path, tamper
):
    artifacts = tmp_path / "artifacts"
    (artifacts / "export").mkdir(parents=True)
    evidence = provider.Evidence(artifacts / "export/provider", RUN_ID, 1, 1024)
    _, response, compact_key, _ = evidence.prepare(
        json.dumps(auxiliary("compaction")).encode(), "/v1/chat/completions"
    )
    evidence.event(event="served", request_id=compact_key)
    context = provider.stored_summary(response)
    identity = next(
        iter(provider.summary_contexts({"input": [{"role": "user", "content": context}]}))
    )
    main = request()
    if tamper != "invented_reference":
        main["messages"].insert(
            0,
            {
                "role": "user",
                "content": (
                    "[Conversation compacted]\n\n" + identity
                    if tamper == "id_only_body"
                    else context
                ),
            },
        )
    _, _, key, _ = evidence.prepare(json.dumps(main).encode(), "/v1/responses")
    evidence.event(event="served", request_id=key)
    if tamper == "invented_reference":
        lines = [
            json.loads(line)
            for line in (evidence.directory / "events.jsonl").read_text().splitlines()
        ]
        for item in lines:
            if item["event"] == "request" and item["request_id"] == key:
                item["summary_references"] = [identity]
        (evidence.directory / "events.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in lines), encoding="utf-8"
        )
    soak.append_json(
        artifacts / "session-turns.jsonl",
        {
            "summary_ids": [identity],
            "compacted_items": (
                []
                if tamper == "missing_persisted_body"
                else [{"row_id": 1, "item": {"role": "user", "content": context}}]
            ),
        },
    )
    result = {"run_id": RUN_ID}
    selected = replace(options, smoke=True, turns=1, bytes_per_turn=1024)
    if tamper:
        with pytest.raises(measure.MeasurementError, match="summary"):
            soak.verify_provider_export(selected, artifacts, result)
    else:
        soak.verify_provider_export(selected, artifacts, result)
        summary = result["provider"]["compaction"]
        assert summary["application_evidence_ids"] == [identity]
        assert summary["replayed_by_main_request"][identity] == key


def test_cancellation_defers_acquisition_and_repeated_signals_and_restores_handlers():
    before = {item: signal.getsignal(item) for item in (signal.SIGINT, signal.SIGTERM)}
    registered = []
    with soak.cancellation_scope() as cancellation:
        with pytest.raises(soak.SoakInterrupted):
            with soak.deferred_cancellation():
                cancellation.handle(signal.SIGTERM, None)
                registered.append("owned child recorded before unwinding")
        with soak.deferred_cancellation(raise_after=False):
            cancellation.handle(signal.SIGTERM, None)
            cancellation.handle(signal.SIGINT, None)
            registered.append("cleanup completed")
        assert cancellation.counts == {"SIGTERM": 2, "SIGINT": 1}
    assert registered == ["owned child recorded before unwinding", "cleanup completed"]
    assert before == {item: signal.getsignal(item) for item in before}


@pytest.mark.skipif(os.name != "posix", reason="POSIX owned groups and signals")
@pytest.mark.parametrize("when", ("post_launch", "spawn_registration", "during_cleanup"))
def test_sigterm_after_real_setsid_children_unwinds_and_retains_failure_report(tmp_path, when):
    # An actual controller and actual finite-lived setsid children, not a
    # preflight exception or a mocked signal handler. No Koder/provider runs.
    code = r"""
import json, os, signal, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from scripts.tui_acceptance import measure, soak
parent = Path(sys.argv[1])
when = sys.argv[2]
root = parent / "owned"
for name in ("home", "config", "cache", "data", "tmp", "repo"):
    (root / name).mkdir(parents=True)
measure.fresh_workspace = lambda: root
measure.runtime_metadata = lambda *args: {"prefix": sys.prefix, "packages": {"koder": "synthetic"}}
measure.load_pyte = lambda: None
soak.importlib.metadata.version = lambda name: "synthetic"
soak.history_observer = lambda module: module
soak.fingerprint = lambda root: {"sha256": "synthetic"}
measure.loopback_ready = lambda path: "http://127.0.0.1:12345/v1"
measure.checked_receipt = lambda probe, process: {"pid": process.pid}
measure.retain_receipt = lambda *args: None
real_popen = subprocess.Popen
children = []
def ready():
    print(json.dumps({"pid": os.getpid(), "groups": [child.pid for child in children]}), flush=True)
def spawn(command, **kwargs):
    child = real_popen(["/bin/sleep", "10"], **kwargs)
    children.append(child)
    if when == "spawn_registration":
        ready()
        os.kill(os.getpid(), signal.SIGTERM)
    return child
subprocess.Popen = spawn
real_stop = measure.stop_owned
def stop(child):
    os.kill(os.getpid(), signal.SIGTERM)
    os.kill(os.getpid(), signal.SIGINT)
    real_stop(child)
measure.stop_owned = stop
class Observer:
    def __init__(self, master, process, fixture, raw, *args):
        self.master, self.process, self.fixture, self.raw = master, process, fixture, raw
        self.overhead = {}
    def wait_for(self, predicate, timeout, description): assert predicate()
    def operational_ready(self): return True
    def composer(self, *args, **kwargs): return True
    def alive(self): pass
measure.TerminalObserver = Observer
def work(*args):
    ready()
    if when != "during_cleanup":
        signal.pause()
soak.run_workload = work
options = soak.SoakOptions(
    measure.Options(Path(soak.__file__).resolve().parents[2], Path(sys.executable),
                    parent / "artifacts", 2, 1),
    duration_seconds=1, turns=1, smoke=True
)
status, artifacts = soak.run_soak(options)
print(json.dumps({"status": status, "report": str(artifacts / "report.json")}), flush=True)
raise SystemExit(status)
"""
    launched = subprocess.Popen(
        [
            shutil.which("uv"),
            "run",
            "--no-project",
            "--no-env-file",
            "--no-config",
            "--offline",
            "--python",
            sys.executable,
            "python",
            "-c",
            code,
            str(tmp_path),
            when,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    groups = []
    try:
        assert select.select([launched.stdout], [], [], 8)[0], (
            "synthetic controller startup timed out"
        )
        first = launched.stdout.readline()
        assert first, launched.communicate(timeout=2)
        receipt = json.loads(first)
        groups = receipt["groups"]
        if when == "post_launch":
            assert len(groups) == 2
            os.kill(receipt["pid"], signal.SIGTERM)
        remaining, errors = launched.communicate(timeout=8)
        assert launched.returncode == 143, errors
        final = json.loads(remaining.strip().splitlines()[-1])
        report = json.loads(Path(final["report"]).read_text())
        assert report["status"] == "failed"
        assert report["cancellation"]["first_signal"] == "SIGTERM"
        assert report["cancellation"]["received"]["SIGTERM"] >= 2
        assert report["cancellation"]["received"]["SIGINT"] >= 1
        assert report["cleanup"]["status"] == "removed"
        assert report["cleanup"]["export"] is not None
        assert not (tmp_path / "owned").exists()
        assert all(not measure.group_exists(group) for group in groups)
        assert not report["workload_acceptance"] and not report["acceptance"]
    finally:
        # Only identities emitted by our own controller are eligible backstops.
        for group in groups:
            if measure.group_exists(group):
                try:
                    os.killpg(group, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        measure.stop_owned(launched)
