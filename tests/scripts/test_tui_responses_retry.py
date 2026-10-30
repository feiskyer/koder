"""J07 Responses oracles: stdlib-only mocks, no CLI, SDK, sockets or tmux.

The unittest entrypoint deliberately needs no pytest overlay during the heavy-run
hold. These tests are also collected by the installed-runtime test entrypoint.
"""

from __future__ import annotations

import ast
import copy
import http.client
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import fake_openai_chat_server as fixture
from scripts import tmux_feature_scenarios as driver

CASES = {
    "next-responses-retry-http429": "responses_tool_retry_429",
    "next-responses-retry-http503": "responses_tool_retry_503",
    "next-responses-disconnect": "responses_tool_disconnect",
    "next-responses-failed": "responses_tool_failed",
}
ARGUMENTS = {"path": "retry-sample.txt", "offset": None, "limit": None}
CALL_ID = "call_koder_responses_read"
ITEM_ID = "fc_koder_responses_read"
INTERRUPTION_TEXT = (
    "[Synthetic interruption marker] The previous assistant turn was interrupted after "
    "the completed tool call(s) above. No final assistant conclusion was produced."
)


def _request():
    return {
        "model": "gpt-4.1",
        "stream": True,
        "input": [{"role": "user", "content": fixture._RETRY_PROMPT}],
        "tools": [
            {
                "type": "function",
                "name": "read_file",
                "description": "Read the controlled sample.",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "offset": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    },
                    "required": ["path", "offset", "limit"],
                    "additionalProperties": False,
                },
            }
        ],
    }


class ResponsesMocks(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(prefix="j07-responses-mock-")
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.root.joinpath("AGENTS.md").write_text(
            "# Test project\n\nUse deterministic local outputs.\n", encoding="utf-8"
        )
        self.root.joinpath(fixture._RETRY_SAMPLE).write_text(
            fixture._RETRY_READ_PROOF + "\n", encoding="utf-8"
        )
        self.case_number = 0
        for target, name in (
            (fixture.socket, "socket"),
            (driver.subprocess, "Popen"),
            (driver.subprocess, "run"),
        ):
            guard = patch.object(target, name, side_effect=AssertionError(f"hold: no real {name}"))
            guard.start()
            self.addCleanup(guard.stop)

    def handler(self, mode="responses_tool_retry_429"):
        self.case_number += 1
        workspace = self.root / f"case-{self.case_number}"
        workspace.mkdir()
        workspace.joinpath("AGENTS.md").write_text(
            self.root.joinpath("AGENTS.md").read_text(), encoding="utf-8"
        )
        workspace.joinpath(fixture._RETRY_SAMPLE).write_text(
            fixture._RETRY_READ_PROOF + "\n", encoding="utf-8"
        )
        handler = object.__new__(fixture._Handler)
        handler.scenario = mode
        handler.path = "/v1/responses"
        handler.stream_delay = 0
        handler.retry_workspace = workspace
        handler.response_text = "RESPONSES_TEST_FINAL"
        handler.log_file = workspace / "provider.jsonl"
        journey = getattr(fixture, "_ResponsesRetryJourney", fixture._RetryJourney)
        handler.server = SimpleNamespace(responses_retry=journey(), _closing=False)
        handler.connection = SimpleNamespace(shutdown=Mock())
        return handler

    def post(self, handler, body, *, path="/v1/responses", raw=None, length=None):
        handler.path = path
        raw = json.dumps(body).encode() if raw is None else raw
        handler.headers = {"content-length": str(len(raw) if length is None else length)}
        handler.rfile = io.BytesIO(raw)
        handler.wfile = io.BytesIO()
        headers = {}
        status = []
        handler.send_response = status.append
        handler.send_header = headers.__setitem__
        handler.end_headers = lambda: None
        handler.do_POST()
        return status, headers, handler.wfile.getvalue()

    def frames(self, data):
        return [
            json.loads(line[6:])
            for line in data.decode().splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]

    def issue(self, handler):
        body = _request()
        status, _headers, data = self.post(handler, body)
        self.assertEqual(status, [200])
        response = self.frames(data)[-1]["response"]
        body["input"].extend(response["output"])
        body["input"].append(
            {
                "type": "function_call_output",
                "call_id": CALL_ID,
                "output": fixture._RETRY_READ_RESULT,
            }
        )
        fixture._record_retry_read(
            handler.retry_workspace,
            {
                "event": "PostToolUse",
                "tool_name": "read_file",
                "tool_input": copy.deepcopy(ARGUMENTS),
                "result": fixture._RETRY_READ_RESULT,
            },
        )
        return body

    def finish(self, handler, body):
        resumed = copy.deepcopy(body)
        if handler.scenario in fixture._RESPONSES_EXPLICIT_MODES:
            resumed["input"].append({"role": "user", "content": fixture._RETRY_CONTINUE_PROMPT})
        status, _headers, data = self.post(handler, resumed)
        self.assertEqual(status, [200])
        items = [*resumed["input"], *self.frames(data)[-1]["response"]["output"]]
        return resumed, items

    def records(self, handler):
        return [json.loads(line) for line in handler.log_file.read_text().splitlines()]

    def verify_records(self, handler, *, stage="final", records=None, closed=False):
        return fixture._verify_responses_records(
            self.records(handler) if records is None else records,
            workspace=handler.retry_workspace,
            mode=handler.scenario,
            final=handler.response_text,
            stage=stage,
            require_closed=closed,
        )

    def test_manifest_has_four_independent_native_responses_cases(self):
        features = driver._load_manifest(driver.DEFAULT_MANIFEST)["features"]
        for name, mode in CASES.items():
            with self.subTest(name=name):
                self.assertTrue(name in features, f"missing Responses scenario: {name}")
                scenario = features[name]
                self.assertNotIn("renderer", scenario)
                self.assertEqual(scenario["fake_openai"]["scenario"], mode)
                self.assertEqual(scenario["env"]["KODER_MODEL"], "openai/gpt-4.1")
                self.assertEqual(scenario["env"]["KODER_SMALL_MODEL"], "openai/gpt-4.1-mini")
                self.assertEqual(scenario["cli_args"], ["--session", name])

    def test_initial_read_uses_typed_responses_not_chat_chunks(self):
        status, headers, data = self.post(self.handler(), _request())
        self.assertEqual(status, [200])
        self.assertEqual(headers["content-type"], "text/event-stream")
        frames = self.frames(data)
        self.assertEqual(frames[0].get("type"), "response.created")
        self.assertEqual(frames[-1].get("type"), "response.completed")
        self.assertNotIn(b"data: [DONE]", data)
        self.assertTrue(all("choices" not in frame for frame in frames))
        self.assertEqual([frame["sequence_number"] for frame in frames], list(range(len(frames))))
        calls = [
            frame["item"]
            for frame in frames
            if frame["type"] == "response.output_item.done"
            and frame["item"]["type"] == "function_call"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["id"], ITEM_ID)
        self.assertEqual(calls[0]["call_id"], CALL_ID)
        self.assertEqual(json.loads(calls[0]["arguments"]), ARGUMENTS)
        self.assertNotIn(b"RESPONSES_TEST_FINAL", data)

    def test_main_responses_model_cannot_be_served_over_chat(self):
        status, _headers, data = self.post(self.handler(), _request(), path="/v1/chat/completions")
        self.assertEqual(status, [400])
        self.assertNotIn(b"chat.completion", data)
        self.assertNotIn(b"response.completed", data)

    def test_static_manifest_check_does_not_launch_product(self):
        manifest = driver._load_manifest(driver.DEFAULT_MANIFEST)
        with (
            patch.object(
                driver, "_harness_command_names", return_value=set(manifest["slash_commands"])
            ),
            patch.object(driver.subprocess, "Popen", side_effect=AssertionError("no launches")),
        ):
            self.assertEqual(driver.validate_manifest(manifest, strict_acceptance=True), [])

    def test_four_faults_use_exact_http_framing_and_terminal_events(self):
        for mode in CASES.values():
            with self.subTest(mode=mode):
                handler = self.handler(mode)
                body = self.issue(handler)
                status, headers, data = self.post(handler, body)
                fault = fixture._RESPONSES_RETRY_SCENARIOS[mode]
                if type(fault) is int:
                    self.assertEqual(status, [fault])
                    self.assertEqual(headers["content-type"], "application/json")
                    self.assertEqual(
                        json.loads(data)["error"]["message"], f"fixture transient HTTP {fault}"
                    )
                    self.assertNotIn(b"response.created", data)
                else:
                    self.assertEqual(status, [200])
                    frames = self.frames(data)
                    self.assertEqual(frames[0]["type"], "response.created")
                    self.assertIn("response.output_text.delta", [frame["type"] for frame in frames])
                    self.assertNotIn("response.completed", [frame["type"] for frame in frames])
                    wire = (
                        b"HTTP/1.1 200 OK\r\n"
                        + f"Content-Length: {headers['content-length']}\r\n\r\n".encode()
                        + data
                    )
                    response = http.client.HTTPResponse(
                        SimpleNamespace(makefile=lambda *_args: io.BytesIO(wire))
                    )
                    response.begin()
                    if fault is None:
                        with self.assertRaises(http.client.IncompleteRead) as error:
                            response.read()
                        self.assertEqual(error.exception.partial, data)
                        self.assertEqual(int(headers["content-length"]) - len(data), 64)
                        handler.connection.shutdown.assert_called_once_with(fixture.socket.SHUT_WR)
                        self.assertFalse(any(frame["type"].endswith(".done") for frame in frames))
                    else:
                        self.assertEqual(response.read(), data)
                        self.assertEqual(frames[-1]["type"], "response.failed")
                        failed = frames[-1]["response"]
                        self.assertEqual(failed["status"], "failed")
                        self.assertEqual(
                            failed["error"],
                            {
                                "code": "server_error",
                                "message": fixture._RESPONSES_FAILED_ERROR,
                            },
                        )
                        self.assertEqual(failed["output"][0]["status"], "incomplete")
                    response.close()
                self.assertNotIn(handler.response_text.encode(), data)
                self.assertEqual(handler.server.responses_retry.phase, "injected")
                self.verify_records(handler, stage="fault")
                self.finish(handler, body)
                evidence = self.verify_records(handler)
                self.assertEqual(evidence["main_requests"], 3)
                proof = handler.retry_workspace / fixture._RETRY_TOOL_LOG
                self.assertEqual(len(proof.read_text().splitlines()), 1)
                status, _headers, _data = self.post(handler, body)
                self.assertEqual(status, [400], "a completed journey cannot issue another final")

    def test_terminal_faults_reject_automatic_requests_before_explicit_continuation(self):
        for mode in fixture._RESPONSES_EXPLICIT_MODES:
            with self.subTest(mode=mode):
                handler = self.handler(mode)
                body = self.issue(handler)
                self.post(handler, body)
                status, _headers, data = self.post(handler, body)
                self.assertEqual(status, [400])
                self.assertIn(b"explicit continuation", data)
                self.assertEqual(handler.server.responses_retry.phase, "failed")
                markers = [record["marker"] for record in self.records(handler)]
                self.assertEqual(markers.count("responses-unexpected-automatic-request"), 1)
                self.assertNotIn("responses-final-sent", markers)
                with self.assertRaises(ValueError):
                    self.verify_records(handler)

    def test_auxiliary_models_cannot_consume_main_state_or_main_faults(self):
        for phase in ("fresh", "await_result", "injected", "complete"):
            for path in ("/v1/responses", "/v1/chat/completions"):
                with self.subTest(phase=phase, path=path):
                    handler = self.handler()
                    handler.server.responses_retry.phase = phase
                    body = _request()
                    body["model"] = "gpt-4.1-mini"
                    body["stream"] = False
                    if path.endswith("/completions"):
                        body["messages"] = body.pop("input")
                    status, _headers, data = self.post(handler, body, path=path)
                    self.assertEqual(status, [200])
                    self.assertEqual(handler.server.responses_retry.phase, phase)
                    self.assertEqual(handler.server.responses_retry.main_requests, 0)
                    self.assertNotIn(ITEM_ID.encode(), data)
                    self.assertEqual(
                        [record["marker"] for record in self.records(handler)],
                        ["responses-auxiliary"],
                    )

    def test_main_prompt_identity_is_exact_and_owned(self):
        for kind in (
            "quoted",
            "wrong-cwd",
            "mixed-content",
            "duplicate-user",
            "empty",
            "missing-tools",
            "wrong-model",
        ):
            with self.subTest(kind=kind):
                handler = self.handler()
                body = _request()
                if kind == "quoted":
                    body["input"][0]["content"] = "Title for: " + fixture._RETRY_PROMPT
                elif kind == "wrong-cwd":
                    body["input"][0]["content"] = (
                        f"Context:\nWorking directory: /wrong\n\nUser request: {fixture._RETRY_PROMPT}"
                    )
                elif kind == "mixed-content":
                    body["input"][0]["content"] = [
                        {"type": "input_text", "text": fixture._RETRY_PROMPT},
                        {"type": "input_image", "image_url": "synthetic"},
                    ]
                elif kind == "duplicate-user":
                    body["input"] *= 2
                elif kind == "empty":
                    body["input"][0]["content"] = ""
                elif kind == "missing-tools":
                    body.pop("tools")
                else:
                    body["model"] = "unknown"
                status, _headers, data = self.post(handler, body)
                self.assertEqual(status, [400])
                self.assertNotIn(b"response.completed", data)
                self.assertEqual(handler.server.responses_retry.issued_ns, 0)
        handler = self.handler()
        body = _request()
        body["input"][0]["content"] = [
            {
                "type": "input_text",
                "text": (
                    f"Context:\nWorking directory: {handler.retry_workspace}"
                    f"\n\nAGENTS.md content:\n{handler.retry_workspace.joinpath('AGENTS.md').read_text()}"
                    f"\n\nUser request: {fixture._RETRY_PROMPT}"
                ),
            }
        ]
        self.assertEqual(self.post(handler, body)[0], [200])
        # Koder's structured first turn: the exact Context block, then the task.
        handler = self.handler()
        body = _request()
        agents = handler.retry_workspace.joinpath("AGENTS.md").read_text()
        body["input"][0]["content"] = [
            {
                "type": "input_text",
                "text": (
                    f"Context:\nWorking directory: {handler.retry_workspace}"
                    f"\n\nAGENTS.md content:\n{agents}\n\n"
                ),
            },
            {"type": "input_text", "text": fixture._RETRY_PROMPT},
        ]
        self.assertEqual(self.post(handler, body)[0], [200])

    def test_read_schema_rejects_nonstrict_or_chat_or_unchecked_constraints(self):
        for kind in (
            "nonstrict",
            "open",
            "missing-required",
            "extra-property",
            "constraint",
            "chat",
            "duplicate",
            "wrong-null",
            "missing",
        ):
            with self.subTest(kind=kind):
                handler = self.handler()
                body = _request()
                tool = body["tools"][0]
                schema = tool["parameters"]
                if kind == "nonstrict":
                    tool["strict"] = False
                elif kind == "open":
                    schema["additionalProperties"] = True
                elif kind == "missing-required":
                    schema["required"] = ["path"]
                elif kind == "extra-property":
                    schema["properties"]["other"] = {"type": "string"}
                elif kind == "constraint":
                    schema["properties"]["path"]["pattern"] = "^other$"
                elif kind == "chat":
                    body["tools"] = [{"type": "function", "function": tool}]
                elif kind == "duplicate":
                    body["tools"].append(copy.deepcopy(tool))
                elif kind == "wrong-null":
                    schema["properties"]["offset"] = {"type": "integer"}
                else:
                    schema.pop("properties")
                self.assertEqual(self.post(handler, body)[0], [400])
                self.assertEqual(handler.server.responses_retry.issued_ns, 0)

    def test_wrong_call_arguments_results_or_order_never_inject_or_finish(self):
        kinds = (
            "item-id",
            "call-id",
            "result-id",
            "path",
            "missing-null",
            "duplicate-key",
            "wrong-result",
            "empty-result",
            "cached-result",
            "duplicate-call",
            "duplicate-result",
            "tool-name",
            "tool-status",
            "result-first",
            "prelude-status",
            "prelude-id",
            "extra-user",
            "early-final",
            "result-before-main",
            "draft",
        )
        for recovered in (False, True):
            for kind in kinds:
                with self.subTest(recovered=recovered, kind=kind):
                    handler = self.handler()
                    body = self.issue(handler)
                    if recovered:
                        self.post(handler, body)
                    call, result = body["input"][2:4]
                    if kind == "item-id":
                        call["id"] = "fc_wrong"
                    elif kind == "call-id":
                        call["call_id"] = "call_wrong"
                    elif kind == "result-id":
                        result["call_id"] = "call_wrong"
                    elif kind == "path":
                        call["arguments"] = json.dumps({**ARGUMENTS, "path": "wrong.txt"})
                    elif kind == "missing-null":
                        call["arguments"] = '{"path":"retry-sample.txt"}'
                    elif kind == "duplicate-key":
                        call["arguments"] = (
                            '{"path":"wrong","path":"retry-sample.txt","offset":null,"limit":null}'
                        )
                    elif kind in {"wrong-result", "empty-result", "cached-result"}:
                        result["output"] = {
                            "wrong-result": "     1|wrong",
                            "empty-result": "",
                            "cached-result": "File unchanged since last read",
                        }[kind]
                    elif kind == "duplicate-call":
                        body["input"].append(copy.deepcopy(call))
                    elif kind == "duplicate-result":
                        body["input"].append(copy.deepcopy(result))
                    elif kind == "tool-name":
                        call["name"] = "run_shell"
                    elif kind == "tool-status":
                        call["status"] = "in_progress"
                    elif kind == "result-first":
                        body["input"][2:4] = [result, call]
                    elif kind == "prelude-status":
                        body["input"][1]["status"] = "incomplete"
                    elif kind == "prelude-id":
                        body["input"][1]["id"] = "msg_old"
                    elif kind == "extra-user":
                        body["input"].append(copy.deepcopy(body["input"][0]))
                    elif kind == "early-final":
                        body["input"].insert(
                            1, fixture._responses_message("final", "RESPONSES_TEST_FINAL")
                        )
                    elif kind == "result-before-main":
                        body["input"].insert(0, body["input"].pop())
                    else:
                        body["input"].append({"role": "user", "content": fixture._RESPONSES_DRAFT})
                    status, _headers, _data = self.post(handler, body)
                    self.assertEqual(status, [400])
                    self.assertEqual(handler.server.responses_retry.phase, "failed")
                    markers = [record["marker"] for record in self.records(handler)]
                    self.assertNotIn("responses-final-sent", markers)
                    self.assertEqual(markers.count("responses-failure-injected"), int(recovered))

    def test_independent_hook_detects_duplicate_actual_read_and_stale_or_wrong_proof(self):
        for kind in (
            "duplicate",
            "old",
            "future",
            "wrong-args",
            "wrong-result",
            "bad-event",
            "missing",
            "symlink",
            "oversized",
        ):
            with self.subTest(kind=kind):
                handler = self.handler()
                body = self.issue(handler)
                path = handler.retry_workspace / fixture._RETRY_TOOL_LOG
                record = json.loads(path.read_text())
                if kind == "duplicate":
                    path.write_text(path.read_text() * 2)
                elif kind == "old":
                    record["completed_ns"] = handler.server.responses_retry.issued_ns
                elif kind == "future":
                    record["completed_ns"] = fixture.time.monotonic_ns() + 10**12
                elif kind == "wrong-args":
                    record["tool_input"]["limit"] = 1
                elif kind == "wrong-result":
                    record["result"] = "File unchanged since last read"
                elif kind == "bad-event":
                    record["event"] = "PreToolUse"
                elif kind == "missing":
                    path.unlink()
                elif kind == "symlink":
                    target = path.with_suffix(".other")
                    path.rename(target)
                    path.symlink_to(target)
                else:
                    path.write_text("x" * (fixture._RETRY_MAX_HOOK + 1))
                if kind in {"old", "future", "wrong-args", "wrong-result", "bad-event"}:
                    path.write_text(json.dumps(record) + "\n")
                self.post(handler, body)
                self.assertEqual(handler.server.responses_retry.phase, "failed")
                self.assertNotIn(
                    "responses-final-sent", [r["marker"] for r in self.records(handler)]
                )

    def test_proof_cannot_be_replaced_between_failure_and_recovery(self):
        handler = self.handler()
        body = self.issue(handler)
        self.post(handler, body)
        path = handler.retry_workspace / fixture._RETRY_TOOL_LOG
        record = json.loads(path.read_text())
        record["completed_ns"] += 1
        path.write_text(json.dumps(record) + "\n")
        self.assertEqual(self.post(handler, body)[0], [400])
        self.assertNotIn("responses-final-sent", [r["marker"] for r in self.records(handler)])

    def test_nonfinite_duplicate_truncated_and_oversized_requests_fail_closed(self):
        for raw, length in (
            (b'{"model":"gpt-4.1","model":"gpt-4.1-mini"}', None),
            (b'{"stream":NaN}', None),
            (b"{}", 100),
            (b"{}", fixture._RETRY_MAX_BODY + 1),
            (b"[]", None),
            (b"\xff", None),
        ):
            with self.subTest(raw=raw, length=length):
                handler = self.handler()
                self.assertEqual(self.post(handler, {}, raw=raw, length=length)[0], [400])
                self.assertEqual(handler.server.responses_retry.main_requests, 0)

    def test_draft_cannot_leak_in_main_or_auxiliary_requests(self):
        for model in ("gpt-4.1", "gpt-4.1-mini"):
            for key in ("input", "metadata", "instructions"):
                with self.subTest(model=model, key=key):
                    handler = self.handler()
                    body = _request()
                    body["model"] = model
                    body[key] = fixture._RESPONSES_DRAFT
                    self.assertEqual(self.post(handler, body)[0], [400])
                    self.assertNotIn(
                        "responses-final-sent", [r["marker"] for r in self.records(handler)]
                    )

    def test_journey_bounds_and_shutdown_admission_are_finite(self):
        handler = self.handler()
        handler.server.responses_retry.deadline = 0
        self.assertEqual(self.post(handler, _request())[0], [400])
        handler = self.handler()
        handler.server.responses_retry.requests = fixture._RETRY_MAX_REQUESTS
        self.assertEqual(self.post(handler, _request())[0], [400])
        self.assertEqual(handler.server.responses_retry.main_requests, 0)

    def test_replayed_evidence_rejects_bad_typed_frames_and_early_final(self):
        handler = self.handler()
        body = self.issue(handler)
        self.post(handler, body)
        self.finish(handler, body)
        for kind in (
            "duplicate-final",
            "early-final",
            "chat-frame",
            "wrong-item",
            "wrong-arguments",
            "wrong-result",
            "wrong-path",
            "bad-framing",
            "wrong-status",
            "draft",
            "fake-completed-call",
        ):
            with self.subTest(kind=kind):
                records = copy.deepcopy(self.records(handler))
                final_frames = [
                    r
                    for r in records
                    if r["marker"] == "responses-wire-event" and r["request"] == 3
                ]
                if kind == "duplicate-final":
                    records.insert(-1, copy.deepcopy(final_frames[-1]))
                elif kind == "early-final":
                    premature = [
                        r
                        for r in records
                        if r["marker"] in {"responses-wire-event", "responses-wire-end"}
                        and r["request"] == 3
                    ]
                    records = [r for r in records if r not in premature]
                    for record in premature:
                        record["observed_ns"] = records[0]["observed_ns"]
                    records[1:1] = premature
                elif kind == "chat-frame":
                    final_frames[0]["event"] = {"object": "chat.completion.chunk", "choices": []}
                elif kind in {"wrong-item", "wrong-arguments", "wrong-result", "wrong-path"}:
                    request = next(
                        r
                        for r in records
                        if r["marker"] == "responses-main-request" and r["request"] == 2
                    )
                    if kind == "wrong-path":
                        request["path"] = "/v1/chat/completions"
                    elif kind == "wrong-result":
                        request["body"]["input"][3]["output"] = ""
                    elif kind == "wrong-arguments":
                        request["body"]["input"][2]["arguments"] = "{}"
                    else:
                        request["body"]["input"][2]["id"] = "wrong"
                elif kind == "bad-framing":
                    next(r for r in records if r["marker"] == "responses-wire-end")[
                        "actual_bytes"
                    ] += 1
                elif kind == "wrong-status":
                    next(r for r in records if r["marker"] == "responses-failure-injected")[
                        "status"
                    ] = 503
                elif kind == "draft":
                    records[-1]["unexpected"] = fixture._RESPONSES_DRAFT
                else:
                    next(r for r in records if r["marker"] == "responses-tool-issued")["call"][
                        "id"
                    ] = "old-completed"
                with self.assertRaises(ValueError):
                    self.verify_records(handler, records=records)

    def test_session_raw_rows_enforce_roles_pairs_status_and_final_ownership(self):
        for mode in CASES.values():
            handler = self.handler(mode)
            body = self.issue(handler)
            self.post(handler, body)
            _resumed, items = self.finish(handler, body)
            rows = [
                {"rowid": (index + 1) * 10, "message_data": json.dumps(item)}
                for index, item in enumerate(items)
            ]
            selected = driver._verify_responses_session(
                rows, workspace=handler.retry_workspace, mode=mode, final=handler.response_text
            )
            self.assertEqual(selected["call"]["rowid"], 30)
            for kind in (
                "duplicate-final",
                "early-final",
                "wrong-role",
                "wrong-status",
                "wrong-call-id",
                "wrong-result",
                "old-rowid",
                "duplicate-rowid",
                "draft",
                "completed-partial",
            ):
                with self.subTest(mode=mode, kind=kind):
                    bad = copy.deepcopy(items)
                    if kind == "duplicate-final":
                        bad.append(copy.deepcopy(bad[-1]))
                    elif kind == "early-final":
                        bad.insert(1, bad.pop())
                    elif kind == "wrong-role":
                        bad[-1]["role"] = "user"
                    elif kind == "wrong-status":
                        bad[-1]["status"] = "incomplete"
                    elif kind == "wrong-call-id":
                        bad[2]["id"] = "old-call"
                    elif kind == "wrong-result":
                        bad[3]["output"] = ""
                    elif kind == "draft":
                        bad.append({"role": "user", "content": fixture._RESPONSES_DRAFT})
                    elif kind == "completed-partial":
                        bad.insert(
                            4, fixture._responses_message("fault", "RESPONSES_FAILED_PARTIAL\n")
                        )
                    bad_rows = [
                        {"rowid": (index + 1) * 10, "message_data": json.dumps(item)}
                        for index, item in enumerate(bad)
                    ]
                    if kind == "old-rowid":
                        bad_rows[2]["rowid"] = -1
                    elif kind == "duplicate-rowid":
                        bad_rows[2]["rowid"] = bad_rows[1]["rowid"]
                    with self.assertRaises(ValueError):
                        driver._verify_responses_session(
                            bad_rows,
                            workspace=handler.retry_workspace,
                            mode=mode,
                            final=handler.response_text,
                        )

    def test_failed_partial_may_be_absent_or_incomplete_but_never_successful(self):
        handler = self.handler("responses_tool_failed")
        body = self.issue(handler)
        self.post(handler, body)
        for status in ("incomplete", "completed", "in_progress"):
            items = copy.deepcopy(body["input"])
            items.append(
                fixture._responses_message(
                    "fault", fixture._RESPONSES_PARTIAL[handler.scenario], status=status
                )
            )
            if status == "incomplete":
                fixture._responses_history(
                    items,
                    workspace=handler.retry_workspace,
                    stage="post_fault",
                    mode=handler.scenario,
                )
            else:
                with self.assertRaises(ValueError):
                    fixture._responses_history(
                        items,
                        workspace=handler.retry_workspace,
                        stage="post_fault",
                        mode=handler.scenario,
                    )

    def test_exact_observed_interruption_marker_keeps_native_recovery_truthful(self):
        for mode in fixture._RESPONSES_EXPLICIT_MODES:
            with self.subTest(mode=mode):
                handler = self.handler(mode)
                body = self.issue(handler)
                self.post(handler, body)
                body["input"].extend(
                    [
                        {"role": "assistant", "content": INTERRUPTION_TEXT},
                        {"role": "user", "content": fixture._RETRY_CONTINUE_PROMPT},
                    ]
                )
                self.assertEqual(self.post(handler, body)[0], [200])
                self.verify_records(handler)

    def test_interruption_compatibility_does_not_admit_other_assistant_rows(self):
        for kind in ("changed", "role", "duplicate", "early", "late", "success", "http"):
            with self.subTest(kind=kind):
                mode = "responses_tool_retry_429" if kind == "http" else "responses_tool_disconnect"
                handler = self.handler(mode)
                body = self.issue(handler)
                self.post(handler, body)
                marker = {"role": "assistant", "content": INTERRUPTION_TEXT}
                if kind == "changed":
                    marker["content"] += " Completed successfully."
                elif kind == "role":
                    marker["role"] = "developer"
                elif kind == "success":
                    marker["status"] = "completed"
                body["input"].insert(1 if kind == "early" else 4, marker)
                if kind == "duplicate":
                    body["input"].append(copy.deepcopy(marker))
                if kind != "http":
                    body["input"].append(
                        {"role": "user", "content": fixture._RETRY_CONTINUE_PROMPT}
                    )
                if kind == "late":
                    body["input"][-2:] = body["input"][-2:][::-1]
                self.assertEqual(self.post(handler, body)[0], [400])

    def test_schema_annotations_do_not_hide_malformed_properties_or_numeric_false(self):
        for kind in ("numeric-false", "title-property"):
            with self.subTest(kind=kind):
                body = _request()
                schema = body["tools"][0]["parameters"]
                if kind == "numeric-false":
                    schema["additionalProperties"] = 0
                else:
                    schema["properties"]["title"] = "not a schema"
                with self.assertRaises(ValueError):
                    fixture._responses_read_schema(body)

    def test_failed_oracle_accepts_only_the_wrapped_full_error_without_rescue_keys(self):
        case = driver._load_manifest(driver.DEFAULT_MANIFEST)["features"]["next-responses-failed"]
        for turn in (case["turns"][3], case["turns"][-1]):
            error_pattern = next(
                pattern for pattern in turn["expect_regex"] if "J07_RESPONSES_FAILED" in pattern
            )
            self.assertIsNotNone(
                re.search(
                    error_pattern, "J07_RESPONSES_FAILED: controlled terminal response\nfailure"
                )
            )
            self.assertIsNone(
                re.search(
                    error_pattern, "J07_RESPONSES_FAILED: controlled terminal response\nsuccess"
                )
            )
            self.assertEqual(turn["expect_occurrences"]["Unhandled exception in event loop"], 0)
            self.assertEqual(turn["expect_occurrences"]["Press ENTER to continue..."], 0)
        self.assertFalse(any("Enter" in turn.get("keys", []) for turn in case["turns"]))

    def test_live_editor_checks_cjk_display_width_cursor_and_current_row(self):
        expected = {"text": fixture._RESPONSES_DRAFT, "caret": 20}
        visible = "history\n› " + fixture._RESPONSES_DRAFT + "\n"
        self.assertTrue(driver._responses_editor_matches(visible, {"x": 26, "y": 1}, expected))
        for capture, cursor in (
            (visible, {"x": 22, "y": 1}),
            (visible, {"x": 30, "y": 1}),
            (visible, {"x": 26, "y": 0}),
            (visible + "\n› other draft\n", {"x": 26, "y": 3}),
            (visible.replace("完整保留", "完整丢失"), {"x": 26, "y": 1}),
            ("history\n› \n", {"x": 2, "y": 1}),
        ):
            with self.subTest(capture=capture, cursor=cursor):
                self.assertFalse(driver._responses_editor_matches(capture, cursor, expected))

    def test_complete_tool_row_must_be_current_exact_and_ordered(self):
        scenario = driver._load_manifest(driver.DEFAULT_MANIFEST)["features"][
            "next-responses-retry-http429"
        ]
        turn = copy.deepcopy(scenario["turns"][-1])
        tool = "● Read retry-sample.txt · 1.0s\n  └ 1 line"
        frame = f"{fixture._RESPONSES_PRELUDE}{tool}\nRETRY_RESUMED\nRESPONSES_HTTP429_FINAL\n› {fixture._RESPONSES_DRAFT}\n"
        for kind in (
            "good",
            "empty",
            "stale",
            "wrong-path",
            "duplicated",
            "early-final",
            "running",
            "retrying",
        ):
            with self.subTest(kind=kind):
                capture = frame
                if kind == "empty":
                    capture = capture.replace(tool, "● Read retry-sample.txt · 1.0s")
                elif kind == "stale":
                    capture = capture.replace("└ 1 line", "└ File unchanged since last read")
                elif kind == "wrong-path":
                    capture = capture.replace("● Read retry-sample.txt", "● Read old.txt")
                elif kind == "duplicated":
                    capture = capture.replace(tool, tool + "\n" + tool)
                elif kind == "early-final":
                    capture = capture.replace("RESPONSES_HTTP429_FINAL\n", "")
                    capture = "RESPONSES_HTTP429_FINAL\n" + capture
                elif kind == "running":
                    # A tool header with no result line is still running.
                    capture += '● Search "retry"\n'
                elif kind == "retrying":
                    capture += "Retrying...\n"
                clock = SimpleNamespace(value=0.0)
                fake_time = SimpleNamespace(
                    monotonic=lambda: clock.value,
                    sleep=lambda value: setattr(clock, "value", clock.value + value),
                )
                with (
                    patch.object(driver, "time", fake_time),
                    patch.object(driver, "_session_exists", return_value=True),
                    patch.object(driver, "_capture_for_turn", return_value=capture),
                    patch.object(
                        driver, "_responses_editor_snapshot", return_value={"matches": True}
                    ),
                    patch.object(
                        driver, "_expand_scenario_text", side_effect=lambda value, **_kwargs: value
                    ),
                ):
                    passed, _output = driver._wait_for_assertions(
                        "mock",
                        turn,
                        home=self.root,
                        repo=self.root,
                        timeout=1.1,
                    )
                self.assertEqual(passed, kind == "good")

    def test_manifest_requires_real_editor_recovery_and_stable_strict_oracles(self):
        features = driver._load_manifest(driver.DEFAULT_MANIFEST)["features"]
        for name, mode in CASES.items():
            with self.subTest(name=name):
                turns = features[name]["turns"]
                self.assertEqual(sum("type" in turn for turn in turns), 1)
                self.assertEqual(
                    next(t["type"] for t in turns if "type" in t), fixture._RESPONSES_DRAFT
                )
                history = [t for t in turns if t.get("capture") == "history"]
                explicit = mode in fixture._RESPONSES_EXPLICIT_MODES
                self.assertEqual(len(history), 2 if explicit else 1)
                for turn in history:
                    self.assertGreaterEqual(turn["assert_stable_for"], 1)
                    self.assertEqual(turn["expect_occurrences"]["● Read retry-sample.txt"], 1)
                    self.assertEqual(turn["expect_occurrences"]["  └ "], 1)
                    self.assertEqual(turn["expect_occurrences"]["Retrying"], 0)
                    self.assertEqual(
                        turn["responses_editor"], {"text": fixture._RESPONSES_DRAFT, "caret": 20}
                    )
                submitted = [t["send"] for t in turns if "send" in t]
                self.assertEqual(
                    submitted,
                    [
                        fixture._RETRY_PROMPT,
                        *([fixture._RETRY_CONTINUE_PROMPT] if explicit else []),
                    ],
                )
                if explicit:
                    self.assertEqual(turns[-3]["keys"], ["C-a", "C-k"])
                    self.assertEqual(turns[-1]["keys"], ["C-y", "Left", "Left", "Left", "Left"])

    def test_manifest_rejects_changed_route_or_missing_or_malformed_checkpoint(self):
        for kind in (
            "model",
            "small-model",
            "key",
            "renderer",
            "session",
            "checkpoints",
            "caret",
            "draft",
            "retry-env",
        ):
            with self.subTest(kind=kind):
                manifest = driver._load_manifest(driver.DEFAULT_MANIFEST)
                scenario = manifest["features"]["next-responses-failed"]
                if kind == "model":
                    scenario["env"]["KODER_MODEL"] = "openai/koder-fixture"
                elif kind == "small-model":
                    scenario["env"]["KODER_SMALL_MODEL"] = "gpt-4.1"
                elif kind == "key":
                    scenario["env"]["KODER_API_KEY"] = "unowned"
                elif kind == "renderer":
                    scenario["renderer"] = "legacy"
                elif kind == "session":
                    scenario["cli_args"] = ["--session", "other"]
                elif kind == "checkpoints":
                    scenario["turns"][-1].pop("responses_checkpoint")
                elif kind == "caret":
                    scenario["turns"][-1]["responses_editor"]["caret"] = True
                elif kind == "draft":
                    scenario["turns"][-1]["responses_editor"]["text"] = "other"
                else:
                    scenario["env"]["OPENAI_MAX_RETRIES"] = "5"
                with patch.object(
                    driver, "_harness_command_names", return_value=set(manifest["slash_commands"])
                ):
                    self.assertTrue(driver.validate_manifest(manifest, strict_acceptance=True))

    def seed_session(self, handler, items, *, offset=0):
        home = handler.retry_workspace / "home"
        database = home / ".koder/koder.db"
        database.parent.mkdir(parents=True, exist_ok=True)
        name = next(name for name, mode in CASES.items() if mode == handler.scenario)
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                "create table if not exists agent_messages(session_id text, message_data text)"
            )
            connection.execute("delete from agent_messages")
            connection.executemany(
                "insert into agent_messages(rowid,session_id,message_data) values(?,?,?)",
                [(offset + i + 1, name, json.dumps(item)) for i, item in enumerate(items)],
            )
        scenario = driver.ScenarioRef(
            "features",
            name,
            {
                "fake_openai": {
                    "scenario": handler.scenario,
                    "log_file": str(handler.log_file),
                    "response": handler.response_text,
                },
            },
        )
        return scenario, home

    def editor(self):
        expected = {"text": fixture._RESPONSES_DRAFT, "caret": 20}
        return {
            "matches": True,
            "expected": expected,
            "cursor": {"x": 26, "y": 1},
            "visible": "history\n› " + fixture._RESPONSES_DRAFT + "\n",
        }

    def test_checkpoint_compares_original_rowids_and_payloads_across_recovery(self):
        for changed in (False, True):
            with self.subTest(changed=changed):
                handler = self.handler("responses_tool_failed")
                body = self.issue(handler)
                self.post(handler, body)
                scenario, home = self.seed_session(handler, body["input"])
                fault = driver._responses_checkpoint(
                    scenario,
                    "fault",
                    home=home,
                    repo=handler.retry_workspace,
                    editor=self.editor(),
                )
                self.assertEqual(fault["selected_rows"]["call"]["rowid"], 3)
                _resumed, items = self.finish(handler, body)
                self.seed_session(handler, items, offset=100 if changed else 0)
                if changed:
                    with self.assertRaisesRegex(ValueError, "original main row"):
                        driver._responses_checkpoint(
                            scenario,
                            "final",
                            home=home,
                            repo=handler.retry_workspace,
                            editor=self.editor(),
                        )
                else:
                    final = driver._responses_checkpoint(
                        scenario,
                        "final",
                        home=home,
                        repo=handler.retry_workspace,
                        editor=self.editor(),
                    )
                    self.assertEqual(fault["selected_rows"]["call"], final["selected_rows"]["call"])

    def test_checkpoint_rejects_false_editor_success(self):
        handler = self.handler("responses_tool_failed")
        body = self.issue(handler)
        self.post(handler, body)
        scenario, home = self.seed_session(handler, body["input"])
        editor = self.editor()
        editor["cursor"]["x"] += 1
        with self.assertRaisesRegex(ValueError, "draft/caret"):
            driver._responses_checkpoint(
                scenario, "fault", home=home, repo=handler.retry_workspace, editor=editor
            )

    def test_failure_evidence_is_copied_before_a_red_verdict(self):
        handler = self.handler("responses_tool_failed")
        body = self.issue(handler)
        self.post(handler, body)
        scenario, home = self.seed_session(handler, body["input"])
        output = self.root / "red-evidence"
        output.mkdir()
        with self.assertRaises(ValueError):
            driver._copy_responses_evidence(
                scenario, home=home, repo=handler.retry_workspace, output_dir=output
            )
        prefix = f"features-{scenario.name}"
        self.assertEqual(
            (output / f"{prefix}-fake-openai.log").read_bytes(), handler.log_file.read_bytes()
        )
        self.assertEqual(
            len(json.loads((output / f"{prefix}-session.json").read_text())["rows"]), 4
        )
        self.assertFalse(
            json.loads((output / f"{prefix}-responses.json").read_text())["evidence_valid"]
        )
        self.assertTrue((output / f"{prefix}-read-hook.jsonl").is_file())

    def test_closed_verdict_requires_small_model_routing_and_joined_workers(self):
        handler = self.handler()
        body = self.issue(handler)
        self.post(handler, body)
        self.finish(handler, body)
        handler._responses_record(
            "responses-provider-closed", pid=12345, requests=0, handlers=0, main_requests=3
        )
        with self.assertRaisesRegex(ValueError, "small-model"):
            self.verify_records(handler, closed=True)
        records = self.records(handler)
        aux = {
            "marker": "responses-auxiliary",
            "observed_ns": records[-2]["observed_ns"],
            "path": "/v1/chat/completions",
            "body": {"model": "gpt-4.1-mini", "messages": []},
        }
        records.insert(-1, aux)
        self.assertEqual(
            self.verify_records(handler, records=records, closed=True)["auxiliary_requests"], 1
        )
        for field in ("handlers", "requests"):
            bad = copy.deepcopy(records)
            bad[-1][field] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify_records(handler, records=bad, closed=True)

    def test_private_environment_removes_credentials_and_pins_runtime_and_socket(self):
        root = self.root / "isolation"
        root.mkdir()
        calls = []

        def tmux(*args, **_kwargs):
            calls.append(args)
            return subprocess.CompletedProcess(args, 1, "", "")

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "not-for-child", "GITHUB_TOKEN": "not-for-child", "TMUX": "unowned"},
        ):
            original = dict(os.environ)
            with patch.object(driver, "_tmux", side_effect=tmux):
                with driver._responses_environment(root):
                    self.assertNotIn("OPENAI_API_KEY", os.environ)
                    self.assertNotIn("GITHUB_TOKEN", os.environ)
                    self.assertNotIn("TMUX", os.environ)
                    self.assertEqual(os.environ["UV_PYTHON"], sys.executable)
                    self.assertEqual(os.environ["UV_PROJECT_ENVIRONMENT"], sys.prefix)
                    self.assertEqual(os.environ["UV_OFFLINE"], "1")
                    self.assertTrue(Path(os.environ["HOME"]).is_relative_to(root))
                    self.assertTrue(Path(os.environ["XDG_CONFIG_HOME"]).is_relative_to(root))
                    self.assertEqual(driver._RESPONSES_SOCKET, root / "tmux.sock")
            self.assertTrue(
                dict(os.environ) == original, "restore the caller environment without logging it"
            )
        self.assertIsNone(driver._RESPONSES_SOCKET)
        self.assertEqual(calls, [("kill-server",), ("list-sessions",)])

    def test_private_socket_is_in_every_actual_tmux_command(self):
        with (
            patch.object(driver, "_RESPONSES_SOCKET", self.root / "private.sock"),
            patch.object(driver.shutil, "which", return_value="/mock/tmux"),
            patch.object(
                driver.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")
            ) as run,
        ):
            driver._tmux("list-sessions")
        self.assertEqual(
            run.call_args.args[0],
            [
                "/mock/tmux",
                "-S",
                str(self.root / "private.sock"),
                "-f",
                os.devnull,
                "list-sessions",
            ],
        )

    def test_new_provider_launch_is_runtime_pinned_and_owns_its_process_group(self):
        handler = self.handler()
        home = handler.retry_workspace / "home"
        home.mkdir()
        name = "next-responses-retry-http429"
        scenario = driver.ScenarioRef(
            "features", name, driver._load_manifest(driver.DEFAULT_MANIFEST)["features"][name]
        )
        calls = []

        def launch(command, **kwargs):
            calls.append((command, kwargs))
            (home / "responses-http429.ready").write_text("ready http://127.0.0.1:43123/v1\n")
            return SimpleNamespace(poll=lambda: None)

        with (
            patch.object(driver.shutil, "which", return_value="/mock/uv"),
            patch.object(driver.subprocess, "Popen", side_effect=launch),
        ):
            _process, url = driver._start_fake_openai(
                scenario, home=home, repo=handler.retry_workspace
            )
        self.assertEqual(url, "http://127.0.0.1:43123/v1")
        command, options = calls[0]
        self.assertEqual(command[:2], ["/mock/uv", "run"])
        self.assertEqual(command[command.index("--python") + 1], sys.executable)
        self.assertTrue(options["start_new_session"])
        self.assertNotIn("UV_NO_SYNC", options["env"])
        settings = json.loads((home / ".koder/settings.json").read_text())
        self.assertEqual(set(settings), {"hooks"})
        hook = settings["hooks"]["PostToolUse"][0]["hooks"][0]
        self.assertNotIn("async", hook)
        self.assertNotIn("once", hook)
        self.assertIn("--record-retry-read", hook["command"])

    def test_provider_close_interrupts_sockets_before_joining_owned_handlers(self):
        server = object.__new__(fixture._ReusableHTTPServer)
        server._requests_lock = fixture.threading.Lock()
        server._closing = False
        server.eight_subagents = SimpleNamespace(fail=lambda _message: None)
        order = []
        request = Mock()
        request.shutdown.side_effect = lambda _how: order.append("socket-shutdown")
        request.close.side_effect = lambda: order.append("socket-close")
        worker = SimpleNamespace(join=lambda: order.append("worker-join"))
        server._requests, server._handlers = {request}, [worker]
        with patch.object(
            fixture.ThreadingHTTPServer,
            "server_close",
            side_effect=lambda: order.append("listener-close"),
        ):
            server.server_close()
        self.assertEqual(
            order, ["socket-shutdown", "socket-close", "listener-close", "worker-join"]
        )
        self.assertFalse(server._requests)
        self.assertFalse(server._handlers)
        self.assertTrue(server._closing)

    def test_new_modes_have_the_same_bounded_handler_admission(self):
        for mode in CASES.values():
            with self.subTest(mode=mode):
                server = object.__new__(fixture._ReusableHTTPServer)
                server._requests_lock = fixture.threading.Lock()
                server._closing = False
                server.RequestHandlerClass = SimpleNamespace(scenario=mode)
                server._requests, server._handlers = set(), [None] * fixture._RETRY_MAX_REQUESTS
                server.shutdown_request = Mock()
                request = Mock()
                with patch.object(
                    fixture.threading, "Thread", side_effect=AssertionError("no new handler")
                ):
                    server.process_request(request, ("127.0.0.1", 12345))
                server.shutdown_request.assert_called_once_with(request)
                self.assertFalse(server._requests)

    def test_cleanup_failure_still_stops_provider_and_copies_red_evidence(self):
        handler = self.handler()
        repo = handler.retry_workspace
        home = repo / "home"
        home.mkdir()
        output = repo / "out"
        scenario = driver.ScenarioRef(
            "features",
            "next-responses-retry-http429",
            {
                "fake_openai": {"scenario": handler.scenario},
                "turns": [{"wait": 0, "capture": "visible", "expect_all": ["unreachable"]}],
            },
        )
        order = []

        def launch(*_args, **kwargs):
            kwargs["receipt_output"].write_text('{"pid":11002}')
            return "owned-mock"

        def fail_cleanup(*_args, **_kwargs):
            order.append("application")
            raise RuntimeError("controlled cleanup RED")

        with (
            patch.object(driver, "_prepare_workspace", return_value=(home, repo)),
            patch.object(driver, "_write_prelaunch_files"),
            patch.object(driver, "_start_fake_openai", return_value=(Mock(), None)),
            patch.object(driver, "_launch_session", side_effect=launch),
            patch.object(driver, "_responses_pane_owner", return_value=(11001, 11001)),
            patch.object(driver, "_approval_processes", return_value={11001, 11002}),
            patch.object(driver, "_dispatch_turn_input_actions"),
            patch.object(
                driver, "_wait_for_assertions", return_value=(False, "controlled RED capture")
            ),
            patch.object(driver, "_retire_responses_application", side_effect=fail_cleanup),
            patch.object(
                driver,
                "_stop_approval_provider",
                side_effect=lambda _proc: order.append("provider"),
            ),
            patch.object(
                driver,
                "_copy_fake_openai_log",
                side_effect=lambda *_args, **_kwargs: order.append("evidence"),
            ),
        ):
            self.assertFalse(driver._run_scenario(scenario, output_dir=output))
        self.assertEqual(order, ["application", "provider", "evidence"])
        self.assertIn(
            "controlled cleanup RED",
            (output / "features-next-responses-retry-http429-error.txt").read_text(),
        )

    def test_fixture_and_driver_have_no_eager_product_or_sdk_imports(self):
        for module in (fixture, driver):
            tree = ast.parse(Path(module.__file__).read_text())
            for node in tree.body:
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                self.assertFalse(
                    {"koder_agent", "agents", "openai", "litellm"}
                    & {name.split(".")[0] for name in names}
                )

    def test_review_r1_prefault_admission_rejects_future_partial(self):
        for mode in fixture._RESPONSES_EXPLICIT_MODES:
            with self.subTest(mode=mode):
                handler = self.handler(mode)
                body = self.issue(handler)
                body["input"].append(
                    fixture._responses_message(
                        "fault", fixture._RESPONSES_PARTIAL[mode], status="incomplete"
                    )
                )
                status, _headers, _data = self.post(handler, body)
                self.assertEqual(status, [400], "request 2 must not know its future fault item")
                self.assertNotIn(
                    "responses-failure-injected", [r["marker"] for r in self.records(handler)]
                )

    def test_review_r1_prefault_replay_rejects_future_partial(self):
        for mode in fixture._RESPONSES_EXPLICIT_MODES:
            with self.subTest(mode=mode):
                handler = self.handler(mode)
                body = self.issue(handler)
                self.post(handler, body)
                records = copy.deepcopy(self.records(handler))
                request = next(
                    r
                    for r in records
                    if r["marker"] == "responses-main-request" and r["request"] == 2
                )
                request["body"]["input"].append(
                    fixture._responses_message(
                        "fault", fixture._RESPONSES_PARTIAL[mode], status="incomplete"
                    )
                )
                with self.assertRaises(ValueError):
                    self.verify_records(handler, stage="fault", records=records)

    def test_review_r1_observed_postfault_partial_still_recovers(self):
        for mode in fixture._RESPONSES_EXPLICIT_MODES:
            with self.subTest(mode=mode):
                handler = self.handler(mode)
                body = self.issue(handler)
                self.post(handler, body)
                body["input"].append(
                    fixture._responses_message(
                        "fault", fixture._RESPONSES_PARTIAL[mode], status="incomplete"
                    )
                )
                rows = [
                    {"rowid": i + 1, "message_data": json.dumps(item)}
                    for i, item in enumerate(body["input"])
                ]
                self.assertEqual(
                    driver._verify_responses_session(
                        rows, workspace=handler.retry_workspace, mode=mode
                    )["partial"]["rowid"],
                    5,
                )
                self.finish(handler, body)
                self.verify_records(handler)

    def test_review_r1_copy_failure_does_not_skip_later_artifacts_or_session(self):
        for fault in ("permission", "directory", "oversized"):
            with self.subTest(fault=fault):
                handler = self.handler("responses_tool_failed")
                body = self.issue(handler)
                self.post(handler, body)
                scenario, home = self.seed_session(handler, body["input"])
                repo = handler.retry_workspace
                output = repo / "exports"
                output.mkdir()
                blocked = repo / "responses-provider.stderr"
                if fault == "directory":
                    blocked.mkdir()
                else:
                    blocked.write_bytes(
                        b"x" * (driver.MAX_RESPONSES_CAPTURE_BYTES + 1)
                        if fault == "oversized"
                        else b"unreadable original"
                    )
                (repo / "responses-checkpoints.json").write_text("[]\n")
                (repo / "responses-application-cleanup.json").write_text('{"original":true}\n')
                denied = []
                original_open = os.open

                def opening(path, *args, **kwargs):
                    if fault == "permission" and Path(path) == blocked:
                        denied.append(path)
                        raise PermissionError("injected artifact permission denial")
                    return original_open(path, *args, **kwargs)

                with patch.object(driver.os, "open", side_effect=opening):
                    with self.assertRaises(Exception):
                        driver._copy_responses_evidence(
                            scenario, home=home, repo=repo, output_dir=output
                        )
                prefix = f"features-{scenario.name}"
                self.assertTrue(
                    (output / f"{prefix}-checkpoints.json").is_file(),
                    "a failed copy must not skip independent later evidence",
                )
                self.assertTrue((output / f"{prefix}-application-cleanup.json").is_file())
                self.assertTrue((output / f"{prefix}-session.json").is_file())
                verdict = json.loads((output / f"{prefix}-responses.json").read_text())
                self.assertFalse(verdict["evidence_valid"])
                self.assertTrue(blocked.exists(), "do not remove the unexported original")
                if fault == "permission":
                    self.assertEqual(len(denied), 1, "do not repeat a denied read via verification")
                item = next(i for i in verdict["artifacts"] if i["artifact"] == "provider.stderr")
                self.assertTrue(item["retain_original"])
                self.assertTrue(verdict["retain_workspace"])
                if fault == "oversized":
                    self.assertEqual(item["status"], "truncated")
                    self.assertEqual(item["copied_bytes"], driver.MAX_RESPONSES_CAPTURE_BYTES)
                    self.assertEqual(
                        (output / f"{prefix}-provider.stderr").stat().st_size,
                        driver.MAX_RESPONSES_CAPTURE_BYTES,
                    )

    def test_review_r1_session_export_failure_keeps_copied_raw_artifacts(self):
        handler = self.handler()
        body = self.issue(handler)
        scenario, home = self.seed_session(handler, body["input"])
        repo = handler.retry_workspace
        output = repo / "session-export-failure"
        output.mkdir()
        for name in (
            "responses-provider.stderr",
            "responses-checkpoints.json",
            "responses-application-cleanup.json",
        ):
            (repo / name).write_text("{}\n")
        self.pane_owner_record(repo)
        with patch.object(
            driver,
            "_copy_retry_session_evidence",
            side_effect=PermissionError("injected Session export denial"),
        ) as export:
            with self.assertRaises(driver.ResponsesEvidenceError) as error:
                driver._copy_responses_evidence(scenario, home=home, repo=repo, output_dir=output)
        export.assert_called_once()
        self.assertTrue(error.exception.retain_workspace)
        prefix = f"features-{scenario.name}"
        self.assertTrue((output / f"{prefix}-application-cleanup.json").is_file())
        verdict = json.loads((output / f"{prefix}-responses.json").read_text())
        self.assertEqual(verdict["verification"], "not-run: incomplete exports")
        self.assertTrue(any(e.get("artifact") == "session.json" for e in verdict["errors"]))

    def test_review_r1_controller_retains_unexported_workspace_without_auto_deletion(self):
        output = self.root / "controller-artifacts"
        locations = {}
        original_mkdtemp = tempfile.mkdtemp

        def allocate(*args, **kwargs):
            kwargs["dir"] = self.root
            return original_mkdtemp(*args, **kwargs)

        def prepare(root):
            home, repo = root / "home", root / "repo"
            home.mkdir()
            repo.mkdir()
            locations.update(root=root, home=home, repo=repo)
            (repo / "AGENTS.md").write_text("synthetic\n")
            (repo / fixture._RETRY_SAMPLE).write_text(fixture._RETRY_READ_PROOF + "\n")
            (repo / fixture._RETRY_TOOL_LOG).write_text('{"raw":"read-proof"}\n')
            (home / "provider.jsonl").write_text('{"raw":"provider-log"}\n')
            (repo / "responses-provider.stderr").mkdir()
            (repo / "responses-checkpoints.json").write_text("[]\n")
            (repo / "responses-application-cleanup.json").write_text('{"raw":"cleanup"}\n')
            self.pane_owner_record(repo)
            database = home / ".koder/koder.db"
            database.parent.mkdir()
            with closing(sqlite3.connect(database)) as conn, conn:
                conn.execute("create table agent_messages(session_id text, message_data text)")
                conn.execute(
                    "insert into agent_messages values(?, ?)",
                    (
                        "next-responses-retry-http429",
                        json.dumps({"role": "user", "content": fixture._RETRY_PROMPT}),
                    ),
                )
            return home, repo

        def launch(*_args, **kwargs):
            kwargs["receipt_output"].write_text('{"pid":11002,"run_id":"' + "1" * 32 + '"}')
            return "owned-test"

        scenario = driver.ScenarioRef(
            "features",
            "next-responses-retry-http429",
            {
                "fake_openai": {
                    "scenario": "responses_tool_retry_429",
                    "log_file": "$HOME/provider.jsonl",
                    "response": "CONTROLLED_FINAL",
                },
                "turns": [{"wait": 0, "capture": "visible", "expect_all": ["unreachable"]}],
            },
        )
        retained = {}
        with (
            patch.object(driver.tempfile, "mkdtemp", side_effect=allocate),
            patch.object(driver, "_prepare_workspace", side_effect=prepare),
            patch.object(driver, "_write_prelaunch_files"),
            patch.object(driver, "_start_fake_openai", return_value=(None, None)),
            patch.object(driver, "_launch_session", side_effect=launch),
            patch.object(driver, "_responses_pane_owner", return_value=(11001, 11001)),
            patch.object(driver, "_approval_processes", return_value={11001, 11002}),
            patch.object(driver, "_dispatch_turn_input_actions"),
            patch.object(driver, "_wait_for_assertions", return_value=(False, "original turn RED")),
            # P2 integration only. The P3 tests call the real retirement helper.
            patch.object(driver, "_retire_responses_application"),
        ):
            self.assertFalse(
                driver._run_scenario(
                    scenario,
                    output_dir=output,
                    _responses_retention=retained,
                )
            )
        self.assertTrue(locations["root"].is_dir())
        self.assertEqual(Path(retained["workspace"]), locations["root"])
        self.assertTrue((locations["repo"] / "responses-provider.stderr").is_dir())
        prefix = "features-next-responses-retry-http429"
        self.assertTrue((output / f"{prefix}-session.json").is_file())
        self.assertEqual((output / f"{prefix}-turn-1.txt").read_text(), "original turn RED")
        result = json.loads((output / f"{prefix}-result.json").read_text())
        self.assertFalse(result["passed"])
        self.assertEqual(Path(result["workspace_retained"]), locations["root"])

    def cleanup_clock(self):
        clock = SimpleNamespace(value=1000.0)
        return SimpleNamespace(
            monotonic=lambda: clock.value,
            monotonic_ns=lambda: int(clock.value * 10**9),
            sleep=lambda delay: setattr(clock, "value", clock.value + delay),
        )

    def test_review_r1_tmux_error_cannot_skip_owned_group_retirement_and_receipt(self):
        for fault in ("probe", "kill"):
            with self.subTest(fault=fault):
                repo = self.root / f"cleanup-{fault}"
                repo.mkdir()
                groups = []
                state = {"live": True}
                probes = []

                def group_signal(group, signum):
                    self.assertEqual(group, 11001, "only the previously owned group is authorized")
                    groups.append((group, signum))
                    if not state["live"]:
                        raise ProcessLookupError()
                    if signum:
                        state["live"] = False

                def exists(_session):
                    probes.append(True)
                    if fault == "probe":
                        raise PermissionError("injected tmux probe denial")
                    return len(probes) == 1

                with (
                    patch.object(driver, "time", self.cleanup_clock()),
                    patch.object(driver, "_session_exists", side_effect=exists),
                    patch.object(
                        driver,
                        "_tmux",
                        side_effect=subprocess.CalledProcessError(99, ["tmux"]),
                    ),
                    patch.object(driver.os, "getpgrp", return_value=99999),
                    patch.object(driver.os, "killpg", side_effect=group_signal),
                    patch.object(driver, "_approval_pid_alive", return_value=False),
                ):
                    with self.assertRaises(Exception):
                        driver._retire_responses_application(
                            "owned-test",
                            repo=repo,
                            owned={11001, 11002},
                            group=11001,
                            application_pid=11002,
                            graceful=False,
                        )
                self.assertIn((11001, driver.signal.SIGTERM), groups)
                receipt = repo / "responses-application-cleanup.json"
                self.assertTrue(receipt.is_file(), "tmux errors must not erase cleanup receipt")
                value = json.loads(receipt.read_text())
                self.assertFalse(value["normal_exit_observed"])
                self.assertTrue(value["group_absent"])
                self.assertTrue(
                    value["errors"], "a later cleanup success cannot erase tmux failure"
                )

    def test_review_r1_group_denial_is_not_retried_and_preserves_both_errors(self):
        repo = self.root / "dual-cleanup-failure"
        repo.mkdir()
        with (
            patch.object(driver, "time", self.cleanup_clock()),
            patch.object(driver, "_session_exists", return_value=True),
            patch.object(driver, "_tmux", side_effect=subprocess.CalledProcessError(99, ["tmux"])),
            patch.object(driver.os, "getpgrp", return_value=99999),
            patch.object(
                driver.os, "killpg", side_effect=PermissionError("injected group denial")
            ) as groups,
            patch.object(driver, "_approval_pid_alive") as pids,
        ):
            with self.assertRaises(RuntimeError) as error:
                driver._retire_responses_application(
                    "owned-test",
                    repo=repo,
                    owned={11001, 11002},
                    group=11001,
                    application_pid=11002,
                    graceful=False,
                )
        groups.assert_called_once_with(11001, 0)
        pids.assert_not_called()
        self.assertIn("99", str(error.exception))
        self.assertIn("injected group denial", str(error.exception))
        receipt = json.loads((repo / "responses-application-cleanup.json").read_text())
        self.assertIsNone(receipt["group_absent"])
        self.assertIsNone(receipt["surviving_pids"])
        self.assertEqual(len(receipt["errors"]), 2)
        self.assertFalse(receipt["normal_exit_observed"])

    def test_review_r1_unknown_group_is_never_signalled(self):
        with (
            patch.object(driver.os, "getpgrp", return_value=99999),
            patch.object(driver.os, "killpg") as groups,
            patch.object(driver, "_tmux") as tmux,
        ):
            with self.assertRaises(ValueError):
                driver._retire_responses_application(
                    "owned-test",
                    repo=self.root,
                    owned={11002},
                    group=11009,
                    application_pid=11002,
                    graceful=False,
                )
        groups.assert_not_called()
        tmux.assert_not_called()

    def pane_owner_record(self, repo):
        owner = {
            "session": "owned-test",
            "pane_id": "%7",
            "pane_pid": 11001,
            "group": 11001,
            "application_pid": 11002,
            "run_id": "1" * 32,
        }
        (repo / "responses-pane-owner.json").write_text(json.dumps(owner) + "\n")
        return owner

    def test_review_r1_disappearance_without_successful_owned_status_is_not_normal(self):
        for fault in ("missing", "nonzero", "signal", "wrong-pane", "wrong-pid", "missing-owner"):
            with self.subTest(fault=fault):
                repo = self.root / f"exit-{fault}"
                repo.mkdir()
                if fault != "missing-owner":
                    self.pane_owner_record(repo)
                seen = {"probe": 0, "alive": 0, "snapshot": 0}

                def exists(_session):
                    seen["probe"] += 1
                    return seen["probe"] == 1

                def alive(_pid):
                    seen["alive"] += 1
                    return seen["alive"] == 1

                def tmux(*args, **_kwargs):
                    if args[0] == "display-message":
                        seen["snapshot"] += 1
                        line = "%7\t11001\t0\t\t\n"
                        if seen["snapshot"] > 1:
                            line = {
                                "missing": "%7\t11001\t1\t\t\n",
                                "nonzero": "%7\t11001\t1\t3\t\n",
                                "signal": "%7\t11001\t1\t\tTERM\n",
                                "wrong-pane": "%8\t11001\t1\t0\t\n",
                                "wrong-pid": "%7\t11009\t1\t0\t\n",
                                "missing-owner": "%7\t11001\t1\t0\t\n",
                            }[fault]
                        return subprocess.CompletedProcess(args, 0, line, "")
                    return subprocess.CompletedProcess(args, 0, "", "")

                with (
                    patch.object(driver, "time", self.cleanup_clock()),
                    patch.object(driver, "_session_exists", side_effect=exists),
                    patch.object(driver, "_approval_pid_alive", side_effect=alive),
                    patch.object(driver, "_send_raw_hex"),
                    patch.object(driver, "_send"),
                    patch.object(driver, "_tmux", side_effect=tmux),
                    patch.object(driver.os, "getpgrp", return_value=99999),
                    patch.object(driver.os, "killpg", side_effect=ProcessLookupError) as groups,
                ):
                    with self.assertRaises(RuntimeError):
                        driver._retire_responses_application(
                            "owned-test",
                            repo=repo,
                            owned={11001, 11002},
                            group=11001,
                            application_pid=11002,
                            graceful=True,
                        )
                receipt = json.loads((repo / "responses-application-cleanup.json").read_text())
                self.assertFalse(receipt["normal_exit_observed"])
                self.assertTrue(all(call.args[0] == 11001 for call in groups.call_args_list))

    def test_review_r1_owned_native_zero_status_is_required_positive_evidence(self):
        self._assert_native_zero_status("11001")

    def test_native_zero_status_accepts_reaped_pane_with_empty_pid(self):
        self._assert_native_zero_status("")

    def _assert_native_zero_status(self, dead_pid):
        repo = self.root / f"normal-exit-{dead_pid}"
        repo.mkdir()
        self.pane_owner_record(repo)
        state = {"running": True, "session": True, "snapshots": 0}

        def tmux(*args, **_kwargs):
            if args[0] == "display-message":
                state["snapshots"] += 1
                if state["snapshots"] == 1:
                    text = "%7\t11001\t0\t\t\n"
                else:
                    state["running"] = False
                    text = f"%7\t{dead_pid}\t1\t0\t\n"
                return subprocess.CompletedProcess(args, 0, text, "")
            if args[0] == "kill-session":
                state["session"] = False
            return subprocess.CompletedProcess(args, 0, "", "")

        with (
            patch.object(driver, "time", self.cleanup_clock()),
            patch.object(driver, "_session_exists", side_effect=lambda _session: state["session"]),
            patch.object(driver, "_approval_pid_alive", side_effect=lambda _pid: state["running"]),
            patch.object(driver, "_send_raw_hex") as clear,
            patch.object(driver, "_send") as send,
            patch.object(driver, "_tmux", side_effect=tmux),
            patch.object(driver.os, "getpgrp", return_value=99999),
            patch.object(driver.os, "killpg", side_effect=ProcessLookupError),
        ):
            driver._retire_responses_application(
                "owned-test",
                repo=repo,
                owned={11001, 11002},
                group=11001,
                application_pid=11002,
                graceful=True,
            )
        clear.assert_called_once_with("owned-test", "01 0b", verify_submission=True)
        send.assert_called_once_with("owned-test", "/exit", verify_submission=True)
        receipt = json.loads((repo / "responses-application-cleanup.json").read_text())
        self.assertTrue(receipt["normal_exit_observed"])
        self.assertEqual(receipt["exit_observation"]["exit_status"], 0)
        self.assertEqual(receipt["exit_observation"]["pane_id"], "%7")
        self.assertEqual(receipt["errors"], [])
        self.assertIn("before /exit", receipt["raw_vt_boundary"])

    def test_review_r1_retain_exited_panes_is_opt_in_before_launch(self):
        for enabled in (False, True):
            root = self.root / f"tmux-config-{enabled}"
            root.mkdir()
            with patch.object(
                driver, "_tmux", return_value=subprocess.CompletedProcess([], 1, "", "")
            ):
                with driver._responses_environment(root, retain_exited_panes=enabled):
                    if enabled:
                        self.assertEqual(
                            driver._RESPONSES_TMUX_CONFIG.read_text(),
                            "set-option -g remain-on-exit on\n",
                        )
                    else:
                        self.assertIsNone(driver._RESPONSES_TMUX_CONFIG)
            self.assertIsNone(driver._RESPONSES_TMUX_CONFIG)

    def complete_export_fixture(self):
        handler = self.handler()
        body = self.issue(handler)
        self.post(handler, body)
        _resumed, items = self.finish(handler, body)
        scenario, home = self.seed_session(handler, items)
        self.post(handler, {"model": "gpt-4.1-mini", "input": "title", "stream": False})
        driver._responses_checkpoint(
            scenario,
            "final",
            home=home,
            repo=handler.retry_workspace,
            editor=self.editor(),
        )
        handler._responses_record(
            "responses-provider-closed",
            pid=12345,
            requests=0,
            handlers=0,
            main_requests=3,
        )
        repo = handler.retry_workspace
        owner = self.pane_owner_record(repo)
        cleanup = {
            "observed_pids": [11001, 11002],
            "application_pid": 11002,
            "group": 11001,
            "group_absent": True,
            "surviving_pids": [],
            "session_absent": True,
            "initial_application_live": True,
            "exit_submitted": True,
            "forced": False,
            "normal_exit_observed": True,
            "errors": [],
            "pane_owner": owner,
            "exit_observation": {
                "source": "tmux-pane-status",
                "pane_id": "%7",
                "pane_pid": 11001,
                "dead": True,
                "exit_status": 0,
                "raw_exit_status": "0",
                "exit_signal": "",
            },
        }
        (repo / "responses-application-cleanup.json").write_text(json.dumps(cleanup) + "\n")
        (repo / "responses-provider.stderr").write_text("")
        output = repo / "export"
        output.mkdir()
        (output / f"features-{scenario.name}-renderer.json").write_text(
            json.dumps({"pid": 11002, "run_id": owner["run_id"]}) + "\n"
        )
        return handler, scenario, home, output, cleanup

    def test_review_r1_export_verifier_does_not_trust_normal_exit_flag(self):
        for fault in ("none", "missing", "nonzero", "signal", "identity", "unsubmitted"):
            with self.subTest(fault=fault):
                handler, scenario, home, output, cleanup = self.complete_export_fixture()
                repo = handler.retry_workspace
                if fault == "missing":
                    cleanup.pop("exit_observation")
                elif fault == "nonzero":
                    cleanup["exit_observation"].update(exit_status=7, raw_exit_status="7")
                elif fault == "signal":
                    cleanup["exit_observation"]["exit_signal"] = "TERM"
                elif fault == "identity":
                    cleanup["exit_observation"]["pane_id"] = "%8"
                elif fault == "unsubmitted":
                    cleanup["exit_submitted"] = False
                (repo / "responses-application-cleanup.json").write_text(json.dumps(cleanup) + "\n")
                if fault == "none":
                    driver._copy_responses_evidence(
                        scenario,
                        home=home,
                        repo=repo,
                        output_dir=output,
                    )
                else:
                    with self.assertRaises(driver.ResponsesEvidenceError):
                        driver._copy_responses_evidence(
                            scenario,
                            home=home,
                            repo=repo,
                            output_dir=output,
                        )
                verdict = json.loads(
                    (output / f"features-{scenario.name}-responses.json").read_text()
                )
                self.assertTrue(all(item["status"] == "complete" for item in verdict["artifacts"]))
                self.assertEqual(verdict["evidence_valid"], fault == "none")

    def test_review_r1_prior_owner_read_denial_is_not_repeated_by_export(self):
        handler, scenario, home, output, _cleanup = self.complete_export_fixture()
        repo = handler.retry_workspace
        blocked = repo / "responses-pane-owner.json"
        attempts = []
        original_open = os.open

        def opening(path, *args, **kwargs):
            if Path(path) == blocked:
                attempts.append(path)
                raise PermissionError("injected original owner denial")
            return original_open(path, *args, **kwargs)

        with (
            patch.object(driver.os, "open", side_effect=opening),
            patch.object(driver, "time", self.cleanup_clock()),
            patch.object(driver, "_session_exists", return_value=False),
            patch.object(driver, "_approval_pid_alive", return_value=False),
            patch.object(driver.os, "getpgrp", return_value=99999),
            patch.object(driver.os, "killpg", side_effect=ProcessLookupError),
        ):
            with self.assertRaises(driver.ResponsesCleanupError) as retirement:
                driver._retire_responses_application(
                    "owned-test",
                    repo=repo,
                    owned={11001, 11002},
                    group=11001,
                    application_pid=11002,
                    graceful=True,
                )
            with self.assertRaises(driver.ResponsesEvidenceError) as export:
                driver._copy_responses_evidence(
                    scenario,
                    home=home,
                    repo=repo,
                    output_dir=output,
                    denied_sources=retirement.exception.denied_sources,
                )
        self.assertEqual(len(attempts), 1)
        self.assertTrue(export.exception.permission_denied)
        self.assertTrue(export.exception.retain_workspace)
        self.assertTrue((output / f"features-{scenario.name}-session.json").is_file())

    def test_review_r1_target_write_denial_does_not_skip_independent_exports(self):
        handler, scenario, home, output, _cleanup = self.complete_export_fixture()
        target = output / f"features-{scenario.name}-read-hook.jsonl"
        attempts = []
        original_open = os.open

        def opening(path, *args, **kwargs):
            if Path(path) == target:
                attempts.append(path)
                raise PermissionError("injected one target write denial")
            return original_open(path, *args, **kwargs)

        with patch.object(driver.os, "open", side_effect=opening):
            with self.assertRaises(driver.ResponsesEvidenceError) as error:
                driver._copy_responses_evidence(
                    scenario,
                    home=home,
                    repo=handler.retry_workspace,
                    output_dir=output,
                )
        self.assertEqual(len(attempts), 1)
        self.assertTrue(error.exception.retain_workspace)
        self.assertTrue(error.exception.permission_denied)
        self.assertTrue((output / f"features-{scenario.name}-checkpoints.json").is_file())
        self.assertTrue((output / f"features-{scenario.name}-session.json").is_file())


if __name__ == "__main__":
    unittest.main()
