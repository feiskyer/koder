"""Stdlib-only protocol peers; these tests do not establish actual CLI parity."""

import ast
import asyncio
import copy
import hashlib
import json
import shlex
import signal
import sys
import threading
from pathlib import Path

import pytest

from scripts.tui_acceptance import reference_provider as fixture

PROTOCOLS = ("chat", "responses", "messages")
PATHS = {
    "chat": "/v1/chat/completions",
    "responses": "/v1/responses",
    "messages": "/v1/messages?beta=true",
}
AUTH = {"Authorization": f"Bearer {fixture.SYNTHETIC_TOKEN}"}
SAMPLE = fixture.SAMPLE_TEXT
CLAUDE_READ_TAB_VIEW = "1\tREFERENCE_SAMPLE_V1\n2\talpha=2\n3\tbeta=3\n4\ttotal=5\n5\t"


def _tool(protocol, name=None):
    default_name, parameter = {
        "chat": ("read_file", "path"),
        "responses": ("exec_command", "cmd"),
        "messages": ("Read", "file_path"),
    }[protocol]
    name = name or default_name
    if name == "shell_command":
        parameter = "command"
    schema = {
        "type": "object",
        "properties": {parameter: {"type": "string"}},
        "required": [parameter],
        "additionalProperties": False,
    }
    if protocol == "chat":
        return {"type": "function", "function": {"name": name, "parameters": schema}}
    if protocol == "messages":
        return {"name": name, "input_schema": schema}
    return {"type": "function", "name": name, "parameters": schema}


def _body(protocol, *, prompt=fixture.MAIN_PROMPT, tools=True):
    return {
        "model": fixture.MODEL,
        "stream": True,
        "max_tokens": 256,
        "input" if protocol == "responses" else "messages": [{"role": "user", "content": prompt}],
        "tools": [_tool(protocol)] if tools else [],
    }


def _proof(protocol):
    if protocol == "responses":
        return (
            "Chunk ID: abc123\nWall time: 0.001 seconds\nProcess exited with code 0\nFinal output:\n"
            + SAMPLE
        )
    separator = "|" if protocol == "chat" else "→"
    return "\n".join(
        f"{index:6d}{separator}{text}" for index, text in enumerate(SAMPLE.splitlines(), 1)
    )


def _decode(protocol, payload):
    events = []
    for frame in payload.decode().split("\n\n"):
        if not frame:
            continue
        lines = frame.splitlines()
        data = next(line[6:] for line in lines if line.startswith("data: "))
        if data == "[DONE]":
            assert protocol == "chat"
            continue
        event = json.loads(data)
        if protocol != "chat":
            assert lines[0] == "event: " + event["type"]
        events.append(event)
    return events


def _chunks(protocol, events):
    if protocol == "chat":
        return [
            event["choices"][0]["delta"]["content"]
            for event in events
            if "content" in event["choices"][0]["delta"]
        ]
    if protocol == "responses":
        return [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
    return [
        event["delta"]["text"]
        for event in events
        if event["type"] == "content_block_delta" and event["delta"]["type"] == "text_delta"
    ]


def _issued(protocol, events):
    if protocol == "chat":
        return next(
            event["choices"][0]["delta"]["tool_calls"][0]
            for event in events
            if "tool_calls" in event["choices"][0]["delta"]
        )
    if protocol == "responses":
        return next(
            item for item in events[-1]["response"]["output"] if item["type"] == "function_call"
        )
    block = next(
        event["content_block"]
        for event in events
        if event["type"] == "content_block_start" and event["content_block"]["type"] == "tool_use"
    )
    argument = next(
        event["delta"]["partial_json"]
        for event in events
        if event["type"] == "content_block_delta" and event["delta"]["type"] == "input_json_delta"
    )
    return {**block, "input": json.loads(argument)}


def _follow(protocol, initial, call, content=None):
    body = copy.deepcopy(initial)
    messages = body["input" if protocol == "responses" else "messages"]
    content = _proof(protocol) if content is None else content
    if protocol == "chat":
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "".join(fixture.FIRST_CHUNKS),
                    "tool_calls": [copy.deepcopy(call)],
                },
                {"role": "tool", "tool_call_id": call["id"], "content": content},
            ]
        )
    elif protocol == "responses":
        messages.extend(
            [
                copy.deepcopy(call),
                {"type": "function_call_output", "call_id": call["call_id"], "output": content},
            ]
        )
    else:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "".join(fixture.FIRST_CHUNKS)},
                        copy.deepcopy(call),
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": call["id"], "content": content}
                    ],
                },
            ]
        )
    return body


def _request_bytes(method, path, payload=b"", headers=None):
    fields = {
        "Host": "127.0.0.1",
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
        **(AUTH if headers is None else headers),
    }
    return (
        f"{method} {path} HTTP/1.1\r\n"
        + "".join(f"{key}: {value}\r\n" for key, value in fields.items())
        + "\r\n"
    ).encode() + payload


async def _exchange(server, protocol="chat", body=None, *, raw=None, headers=None):
    port = server.server.sockets[0].getsockname()[1]
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        request = (
            raw
            if raw is not None
            else _request_bytes("POST", PATHS[protocol], json.dumps(body).encode(), headers)
        )
        writer.write(request)
        await writer.drain()
        response = await asyncio.wait_for(reader.read(), 3)
        head, payload = response.split(b"\r\n\r\n", 1)
        return int(head.split(b" ")[1]), payload
    finally:
        writer.close()
        await writer.wait_closed()


def _run(function):
    return asyncio.run(function())


async def _until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.001)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_exact_stream_tool_proof_and_final_trace(tmp_path, protocol):
    async def run():
        threads = {thread.ident for thread in threading.enumerate()}
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            sample_path = server.sample_path
            assert sample_path.is_absolute() and sample_path.read_text() == SAMPLE
            initial = _body(protocol)
            status, payload = await _exchange(server, protocol, initial)
            assert status == 200
            events = _decode(protocol, payload)
            assert _chunks(protocol, events) == list(fixture.FIRST_CHUNKS)
            call = _issued(protocol, events)
            assert server.counts["call_issued"] == 1
            assert server.counts["final_completed"] == 0
            status, payload = await _exchange(server, protocol, _follow(protocol, initial, call))
            assert status == 200
            assert _chunks(protocol, _decode(protocol, payload)) == list(fixture.FINAL_CHUNKS)
            assert server.counts["result_verified"] == server.counts["final_completed"] == 1
            assert (
                server.counts["semantic_deltas"]
                == len(fixture.FIRST_CHUNKS + fixture.FINAL_CHUNKS) + 1
            )
            assert server.journeys[protocol].phase == "complete"
            proof = next(
                record for record in server.records if record["event"] == "result_verified"
            )
            assert proof["sample_sha256"] == hashlib.sha256(SAMPLE.encode()).hexdigest()
            assert {thread.ident for thread in threading.enumerate()} == threads
        assert not server.tasks and not server.writers and not sample_path.exists()

    _run(run)


@pytest.mark.parametrize("structured", [False, True], ids=["string", "structured"])
def test_koder_controlled_context_keeps_exact_main_and_tool_proof(tmp_path, structured):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            context = f"Context:\nWorking directory: {server.sample_path.parent.parent}"
            framed = f"{context}\n\nUser request: {fixture.MAIN_PROMPT}"
            initial = _body("chat", prompt=framed)
            if structured:
                initial["messages"][0]["content"] = [
                    {"type": "text", "text": f"{context}\n\n"},
                    {"type": "text", "text": fixture.MAIN_PROMPT},
                ]
            status, payload = await _exchange(server, "chat", initial)
            assert status == 200
            assert server.counts["call_issued"] == 1
            assert server.counts["final_completed"] == 0
            call = _issued("chat", _decode("chat", payload))
            status, payload = await _exchange(server, "chat", _follow("chat", initial, call))
            assert status == 200
            assert _chunks("chat", _decode("chat", payload)) == list(fixture.FINAL_CHUNKS)
            assert server.counts["result_verified"] == server.counts["final_completed"] == 1

    _run(run)


@pytest.mark.parametrize("last_framed", [False, True])
def test_context_wrapped_main_cannot_hide_a_duplicate(tmp_path, last_framed):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            framed = (
                f"Context:\nWorking directory: {server.sample_path.parent.parent}"
                f"\n\nUser request: {fixture.MAIN_PROMPT}"
            )
            initial = _body("chat")
            prompts = (
                [fixture.MAIN_PROMPT, framed] if last_framed else [framed, fixture.MAIN_PROMPT]
            )
            initial["messages"] = [{"role": "user", "content": text} for text in prompts]
            status, _ = await _exchange(server, "chat", initial)
            assert status == 409
            assert not server.counts["call_issued"]
            assert not server.counts["result_verified"]
            assert not server.counts["final_completed"]

    _run(run)


@pytest.mark.parametrize("change", ["wrong-cwd", "extra-context", "suffix"])
def test_context_recognition_does_not_strip_arbitrary_user_content(tmp_path, change):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            cwd = server.sample_path.parent.parent
            if change == "wrong-cwd":
                cwd = cwd / "unrelated"
            prompt = f"Context:\nWorking directory: {cwd}\n\nUser request: {fixture.MAIN_PROMPT}"
            if change == "extra-context":
                prompt = prompt.replace(
                    "\n\nUser request:", "\nUnrecognized context\n\nUser request:"
                )
            if change == "suffix":
                prompt += "\nadditional user request"
            status, _ = await _exchange(server, "chat", _body("chat", prompt=prompt))
            assert status == 200  # Auxiliary, never main/task proof.
            assert not server.counts["call_issued"]
            assert not server.counts["result_verified"]
            assert not server.counts["final_completed"]

    _run(run)


def test_claude_read_accepts_observed_2020_schema_annotation(tmp_path):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body("messages")
            initial["tools"][0]["input_schema"] = {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0, "maximum": 9007199254740991},
                    "limit": {
                        "type": "integer",
                        "exclusiveMinimum": 0,
                        "maximum": 9007199254740991,
                    },
                    "pages": {"type": "string"},
                },
                "required": ["file_path"],
                "additionalProperties": False,
            }
            status, payload = await _exchange(server, "messages", initial)
            assert status == 200
            assert server.counts["call_issued"] == 1
            call = _issued("messages", _decode("messages", payload))
            status, _ = await _exchange(
                server, "messages", _follow("messages", initial, call, CLAUDE_READ_TAB_VIEW)
            )
            assert status == 200
            assert server.counts["result_verified"] == server.counts["final_completed"] == 1

    _run(run)


def test_claude_tab_numbered_view_is_exact_sample_proof():
    assert fixture._sample_proof("messages", CLAUDE_READ_TAB_VIEW)
    assert not fixture._sample_proof("chat", CLAUDE_READ_TAB_VIEW)


@pytest.mark.parametrize(
    "content",
    [
        CLAUDE_READ_TAB_VIEW.replace("total=5", "total=6"),
        CLAUDE_READ_TAB_VIEW.replace("2\talpha", "3\talpha"),
        CLAUDE_READ_TAB_VIEW.replace("\n5\t", ""),
        CLAUDE_READ_TAB_VIEW + "\n",
        CLAUDE_READ_TAB_VIEW + "\nextra output",
        "error\n" + CLAUDE_READ_TAB_VIEW,
        "1\tREFERENCE_SAMPLE_V1",
    ],
)
def test_claude_tab_view_rejects_altered_or_incomplete_output(content):
    assert not fixture._sample_proof("messages", content)


@pytest.mark.parametrize(
    "annotation",
    [None, {}, "https://example.invalid/schema", "http://json-schema.org/draft-04/schema#"],
)
def test_unsupported_schema_dialects_never_grant_required_tool_proof(tmp_path, annotation):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            body = _body("messages")
            body["tools"][0]["input_schema"]["$schema"] = annotation
            body["tool_choice"] = {"type": "any"}
            status, _ = await _exchange(server, "messages", body)
            assert status == 400
            assert not server.counts["call_issued"]

    _run(run)


def test_known_dialect_does_not_ignore_unsupported_constraints(tmp_path):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            body = _body("messages")
            schema = body["tools"][0]["input_schema"]
            schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
            schema["properties"]["file_path"]["pattern"] = "this constraint is not supported"
            body["tool_choice"] = {"type": "any"}
            status, _ = await _exchange(server, "messages", body)
            assert status == 400
            assert not server.counts["call_issued"]

    _run(run)


def test_all_protocols_have_identical_semantic_pacing_and_text(tmp_path, monkeypatch):
    async def run():
        pauses = []
        original_sleep = asyncio.sleep

        async def sleep(delay):
            pauses.append(delay)
            await original_sleep(0)

        monkeypatch.setattr(fixture.asyncio, "sleep", sleep)
        observed = []
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0.125) as server:
            for protocol in PROTOCOLS:
                pauses.clear()
                initial = _body(protocol)
                _, first = await _exchange(server, protocol, initial)
                events = _decode(protocol, first)
                _, last = await _exchange(
                    server, protocol, _follow(protocol, initial, _issued(protocol, events))
                )
                observed.append(
                    (
                        _chunks(protocol, events) + _chunks(protocol, _decode(protocol, last)),
                        pauses.copy(),
                    )
                )
            assert observed == [observed[0]] * 3
            assert observed[0] == (list(fixture.FIRST_CHUNKS + fixture.FINAL_CHUNKS), [0.125] * 16)
            sent = [record for record in server.records if record["event"] == "trace_sent"]
            assert len(sent) == 6
            assert [record["scheduled_delay_seconds"] for record in sent] == [0.5, 1.5] * 3

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_no_tool_is_explicit_text_only_not_claimed_read(tmp_path, protocol):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            status, data = await _exchange(server, protocol, _body(protocol, tools=False))
            assert status == 200
            assert _chunks(protocol, _decode(protocol, data)) == list(
                fixture.FIRST_CHUNKS + fixture.FINAL_CHUNKS
            )
            assert server.counts["call_issued"] == server.counts["result_verified"] == 0
            assert (
                next(record for record in server.records if record["event"] == "final_completed")[
                    "tool_used"
                ]
                is False
            )

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("availability", ["unsupported-pattern", "missing-tool"])
def test_required_tool_unavailable_rejects_without_text_trace(tmp_path, protocol, availability):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            body = _body(protocol, tools=availability != "missing-tool")
            body["tool_choice"] = {"type": "any"} if protocol == "messages" else "required"
            if body["tools"]:
                tool = body["tools"][0]
                definition = tool["function"] if protocol == "chat" else tool
                schema = definition["input_schema" if protocol == "messages" else "parameters"]
                next(iter(schema["properties"].values()))["pattern"] = ".*"

            status, data = await _exchange(server, protocol, body)
            assert (status, server.counts["final_completed"]) == (400, 0)
            assert b"required_tool_unavailable" in data
            assert b"# Reference result" not in data
            assert server.counts["call_issued"] == server.counts["result_verified"] == 0
            assert server.counts["semantic_deltas"] == server.counts["trace_sent"] == 0
            assert server.journeys[protocol].phase == "fresh"

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("availability", ["unsupported-pattern", "missing-tool"])
def test_optional_tool_unavailable_remains_explicit_text_only(tmp_path, protocol, availability):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            body = _body(protocol, tools=availability != "missing-tool")
            if body["tools"]:
                tool = body["tools"][0]
                definition = tool["function"] if protocol == "chat" else tool
                schema = definition["input_schema" if protocol == "messages" else "parameters"]
                next(iter(schema["properties"].values()))["pattern"] = ".*"
            status, data = await _exchange(server, protocol, body)
            assert status == 200
            assert _chunks(protocol, _decode(protocol, data)) == list(
                fixture.FIRST_CHUNKS + fixture.FINAL_CHUNKS
            )
            assert server.counts["call_issued"] == server.counts["result_verified"] == 0
            completed = [
                record for record in server.records if record["event"] == "final_completed"
            ]
            assert len(completed) == 1 and completed[0]["tool_used"] is False

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_required_tool_available_issues_one_verified_call(tmp_path, protocol):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body(protocol)
            initial["tool_choice"] = {"type": "any"} if protocol == "messages" else "required"
            status, data = await _exchange(server, protocol, initial)
            assert status == 200
            events = _decode(protocol, data)
            assert _chunks(protocol, events) == list(fixture.FIRST_CHUNKS)
            assert server.counts["call_issued"] == 1
            assert server.counts["final_completed"] == 0
            follow = _follow(protocol, initial, _issued(protocol, events))
            follow["tool_choice"] = {"type": "auto"} if protocol == "messages" else "auto"
            status, data = await _exchange(server, protocol, follow)
            assert status == 200
            assert _chunks(protocol, _decode(protocol, data)) == list(fixture.FINAL_CHUNKS)
            assert server.counts["call_issued"] == server.counts["result_verified"] == 1
            assert server.counts["final_completed"] == 1

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("phase", ["auxiliary", "final"])
def test_required_tool_cannot_silently_return_auxiliary_or_final_text(tmp_path, protocol, phase):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            if phase == "final":
                initial = _body(protocol)
                _, data = await _exchange(server, protocol, initial)
                body = _follow(protocol, initial, _issued(protocol, _decode(protocol, data)))
            else:
                body = _body(protocol, prompt="Generate a title for this session.")
            body["tool_choice"] = {"type": "any"} if protocol == "messages" else "required"
            status, data = await _exchange(server, protocol, body)
            assert status == 400
            assert b"required_tool_unavailable" in data
            assert b"# Reference result" not in data
            assert server.counts["result_verified"] == server.counts["final_completed"] == 0
            assert server.counts["call_issued"] == (1 if phase == "final" else 0)
            if phase == "final":
                body["tool_choice"] = "auto"
                assert (await _exchange(server, protocol, body))[0] == 200
                assert server.counts["call_issued"] == server.counts["result_verified"] == 1

    _run(run)


@pytest.mark.parametrize(
    "protocol,phase",
    [(protocol, phase) for protocol in PROTOCOLS for phase in ("initial", "auxiliary", "final")]
    + [("responses", "chained")],
)
@pytest.mark.parametrize(
    "choice_kind", ["forced-native", "unknown-string", "extra-key", "empty-map", "list", "boolean"]
)
def test_unsupported_tool_choice_is_rejected_before_every_phase(
    tmp_path, protocol, phase, choice_kind
):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            if phase in ("final", "chained"):
                initial = _body(protocol)
                _, data = await _exchange(server, protocol, initial)
                events = _decode(protocol, data)
                body = _follow(protocol, initial, _issued(protocol, events))
                if phase == "chained":
                    body["input"] = body["input"][-1:]
                    body["previous_response_id"] = events[-1]["response"]["id"]
            else:
                body = _body(
                    protocol,
                    prompt=(
                        "Generate a title for this session."
                        if phase == "auxiliary"
                        else fixture.MAIN_PROMPT
                    ),
                )
            forced = {
                "chat": {"type": "function", "function": {"name": "read_file"}},
                "responses": {"type": "function", "name": "exec_command"},
                "messages": {"type": "tool", "name": "Read"},
            }[protocol]
            body["tool_choice"] = {
                "forced-native": forced,
                "unknown-string": "unsupported",
                "extra-key": {"type": "auto", "unexpected": True},
                "empty-map": {},
                "list": [],
                "boolean": True,
            }[choice_kind]
            counters = (
                "request",
                "auxiliary",
                "call_issued",
                "result_verified",
                "final_completed",
                "trace_sent",
                "semantic_deltas",
            )
            before = {name: server.counts[name] for name in counters}
            phase_before = server.journeys[protocol].phase
            status, data = await _exchange(server, protocol, body)
            assert status == 400
            assert b"unsupported_tool_choice" in data
            assert {name: server.counts[name] for name in counters} == before
            assert server.journeys[protocol].phase == phase_before
            assert b"# Reference result" not in data

            # A bad choice cannot consume the pending proof or the fresh journey.
            body["tool_choice"] = "auto"
            assert (await _exchange(server, protocol, body))[0] == 200
            if phase in ("final", "chained"):
                assert server.counts["call_issued"] == server.counts["result_verified"] == 1
                assert server.counts["final_completed"] == 1

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize(
    "choice",
    [None, "auto", "required", "none", {"type": "auto"}, {"type": "any"}, {"type": "none"}],
    ids=["null", "auto", "required", "none", "auto-object", "any-object", "none-object"],
)
def test_supported_tool_choice_forms_preserve_the_existing_contract(tmp_path, protocol, choice):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            body = _body(protocol)
            body["tool_choice"] = choice
            status, data = await _exchange(server, protocol, body)
            assert status == 200
            events = _decode(protocol, data)
            if choice == "none" or choice == {"type": "none"}:
                assert _chunks(protocol, events) == list(
                    fixture.FIRST_CHUNKS + fixture.FINAL_CHUNKS
                )
                assert server.counts["call_issued"] == server.counts["result_verified"] == 0
                assert server.counts["final_completed"] == 1
                assert not any(record.get("tool_used") for record in server.records)
            else:
                assert _chunks(protocol, events) == list(fixture.FIRST_CHUNKS)
                follow = _follow(protocol, body, _issued(protocol, events))
                follow["tool_choice"] = "auto"
                status, data = await _exchange(server, protocol, follow)
                assert status == 200
                assert _chunks(protocol, _decode(protocol, data)) == list(fixture.FINAL_CHUNKS)
                assert server.counts["call_issued"] == server.counts["result_verified"] == 1
                assert server.counts["final_completed"] == 1

    _run(run)


def test_responses_function_item_and_call_ids_remain_distinct(tmp_path):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body("responses")
            _, data = await _exchange(server, "responses", initial)
            events = _decode("responses", data)
            assert [event["sequence_number"] for event in events] == list(range(len(events)))
            call = _issued("responses", events)
            assert call["id"].startswith("fc_") and call["call_id"].startswith("call_")
            assert call["id"] != call["call_id"]
            added = next(
                event
                for event in events
                if event["type"] == "response.output_item.added"
                and event["item"]["type"] == "function_call"
            )
            assert added["item"] == {**call, "status": "in_progress", "arguments": ""}
            for event in events:
                if event["type"].startswith("response.function_call_arguments."):
                    assert event["item_id"] == call["id"]
                    assert event["response_id"] == events[-1]["response"]["id"]
                    assert event["output_index"] == 1
            done = next(
                event
                for event in events
                if event["type"] == "response.output_item.done"
                and event["item"]["type"] == "function_call"
            )
            assert done["item"] == call
            follow = _follow("responses", initial, call)
            follow["input"][-1]["call_id"] = call["id"]
            status, data = await _exchange(server, "responses", follow)
            assert status == 409 and b"unverified_tool_result" in data
            assert not server.counts["final_completed"]

    _run(run)


@pytest.mark.parametrize("wrong", [False, True])
def test_responses_chaining_requires_issued_response_id(tmp_path, wrong):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body("responses")
            _, data = await _exchange(server, "responses", initial)
            events = _decode("responses", data)
            follow = _follow("responses", initial, _issued("responses", events))
            follow["input"] = follow["input"][-1:]
            follow["previous_response_id"] = (
                "resp_unissued" if wrong else events[-1]["response"]["id"]
            )
            status, _ = await _exchange(server, "responses", follow)
            assert status == (409 if wrong else 200)
            assert server.counts["final_completed"] == (0 if wrong else 1)

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize(
    "failure",
    [
        "wrong-call-id",
        "wrong-name",
        "wrong-args",
        "extra-args",
        "result-before-call",
        "call-before-prompt",
        "duplicate-call",
        "duplicate-result",
        "wrong-result-id",
        "marker-only",
        "error-prefix",
        "missing-line",
        "changed-line",
        "explicit-error",
        "error-object",
        "failed-status",
        "wrong-args-wire-type",
    ],
)
def test_result_gate_rejects_unissued_or_unsuccessful_evidence(tmp_path, protocol, failure):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body(protocol)
            _, data = await _exchange(server, protocol, initial)
            call = _issued(protocol, _decode(protocol, data))
            content = _proof(protocol)
            if failure == "marker-only":
                content = SAMPLE.splitlines()[0]
            elif failure == "error-prefix":
                content = "Error: tool failed\n" + content
            elif failure == "missing-line":
                content = content.replace("alpha=2", "")
            elif failure == "changed-line":
                content = content.replace("alpha=2", "alpha=200")
            follow = _follow(protocol, initial, call, content)
            messages = follow["input" if protocol == "responses" else "messages"]
            issued = (
                messages[-2]
                if protocol == "responses"
                else (
                    messages[-2]["tool_calls"][0]
                    if protocol == "chat"
                    else messages[-2]["content"][-1]
                )
            )
            result = messages[-1] if protocol != "messages" else messages[-1]["content"][0]
            if failure == "wrong-call-id":
                issued["call_id" if protocol == "responses" else "id"] = "unissued"
            elif failure == "wrong-name":
                (issued["function"] if protocol == "chat" else issued)["name"] = "other_tool"
            elif failure in ("wrong-args", "extra-args"):
                function = issued["function"] if protocol == "chat" else issued
                key = "input" if protocol == "messages" else "arguments"
                arguments = function[key] if protocol == "messages" else json.loads(function[key])
                if failure == "wrong-args":
                    arguments[next(iter(arguments))] = "/other/path"
                else:
                    arguments["dangerously_skip_permissions"] = True
                function[key] = arguments if protocol == "messages" else json.dumps(arguments)
            elif failure == "wrong-result-id":
                result[
                    {"chat": "tool_call_id", "messages": "tool_use_id", "responses": "call_id"}[
                        protocol
                    ]
                ] = "unissued"
            elif failure == "result-before-call":
                messages[-2:] = reversed(messages[-2:])
            elif failure == "call-before-prompt":
                messages[:2] = reversed(messages[:2])
            elif failure == "duplicate-call":
                messages.insert(-1, copy.deepcopy(messages[-2]))
            elif failure == "duplicate-result":
                messages.append(copy.deepcopy(messages[-1]))
            elif failure == "explicit-error":
                result["is_error"] = True
            elif failure == "error-object":
                result["error"] = {}
            elif failure == "failed-status":
                result["status"] = "failed"
            elif failure == "wrong-args-wire-type":
                function = issued["function"] if protocol == "chat" else issued
                key = "input" if protocol == "messages" else "arguments"
                function[key] = (
                    json.dumps(function[key])
                    if protocol == "messages"
                    else json.loads(function[key])
                )
            status, data = await _exchange(server, protocol, follow)
            assert status == 409, data
            assert server.counts["final_completed"] == server.counts["result_verified"] == 0
            assert b"# Reference result" not in data

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_retries_never_replay_main_trace(tmp_path, protocol):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body(protocol)
            _, data = await _exchange(server, protocol, initial)
            follow = _follow(protocol, initial, _issued(protocol, _decode(protocol, data)))
            assert (await _exchange(server, protocol, initial))[0] == 409
            assert (await _exchange(server, protocol, follow))[0] == 200
            for replay in (initial, follow):
                status, data = await _exchange(server, protocol, replay)
                assert status == 409 and b"# Reference result" not in data
            assert server.counts["call_issued"] == server.counts["final_completed"] == 1

    _run(run)


@pytest.mark.parametrize("text_first", [True, False], ids=["before-result", "after-result"])
@pytest.mark.parametrize(
    "text",
    [fixture.MAIN_PROMPT, "Generate a title for this session."],
    ids=["second-main-prompt", "auxiliary-text"],
)
def test_anthropic_mixed_user_content_cannot_hide_text(tmp_path, text_first, text):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body("messages")
            _, data = await _exchange(server, "messages", initial)
            call = _issued("messages", _decode("messages", data))
            valid = _follow("messages", initial, call)
            mixed = copy.deepcopy(valid)
            parts = mixed["messages"][-1]["content"]
            parts.insert(0 if text_first else len(parts), {"type": "text", "text": text})

            status, data = await _exchange(server, "messages", mixed)
            assert (status, server.counts["result_verified"], server.counts["final_completed"]) == (
                400,
                0,
                0,
            )
            assert b"unsupported_mixed_user_content" in data
            assert b"# Reference result" not in data
            assert not any(record.get("tool_used") for record in server.records)
            assert server.journeys["messages"].phase == "await_result"

            # Rejecting unsupported mixed input must not weaken the valid oracle.
            status, data = await _exchange(server, "messages", valid)
            assert status == 200
            assert _chunks("messages", _decode("messages", data)) == list(fixture.FINAL_CHUNKS)
            assert server.counts["result_verified"] == server.counts["final_completed"] == 1

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("text_first", [True, False], ids=["text-first", "text-last"])
@pytest.mark.parametrize(
    "kind",
    [
        "native-image",
        "unknown",
        "non-object",
        "missing-type",
        "missing-text",
        "null-text",
        "list-text",
    ],
)
def test_unsupported_user_content_after_result_cannot_hide_prompt(
    tmp_path, protocol, text_first, kind
):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body(protocol)
            _, data = await _exchange(server, protocol, initial)
            valid = _follow(protocol, initial, _issued(protocol, _decode(protocol, data)))
            text_type = "input_text" if protocol == "responses" else "text"
            image = {
                "chat": {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                "responses": {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
                "messages": {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "AA=="},
                },
            }[protocol]
            unsupported = {
                "native-image": image,
                "unknown": {"type": "unknown", "text": fixture.MAIN_PROMPT},
                "non-object": 17,
                "missing-type": {"text": fixture.MAIN_PROMPT},
                "missing-text": {"type": text_type},
                "null-text": {"type": text_type, "text": None},
                "list-text": {"type": text_type, "text": [fixture.MAIN_PROMPT]},
            }[kind]
            parts = [{"type": text_type, "text": fixture.MAIN_PROMPT}, unsupported]
            if not text_first:
                parts.reverse()
            body = copy.deepcopy(valid)
            body["input" if protocol == "responses" else "messages"].append(
                {"role": "user", "content": parts}
            )

            status, data = await _exchange(server, protocol, body)
            assert (status, server.counts["result_verified"], server.counts["final_completed"]) == (
                400,
                0,
                0,
            )
            assert b"# Reference result" not in data
            assert not any(record.get("tool_used") for record in server.records)
            assert server.journeys[protocol].phase == "await_result"
            assert (await _exchange(server, protocol, valid))[0] == 200
            assert server.counts["result_verified"] == server.counts["final_completed"] == 1

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("kind", ["missing", "null", "number", "object", "empty-list"])
def test_unsupported_user_content_container_is_not_dropped(tmp_path, protocol, kind):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body(protocol)
            _, data = await _exchange(server, protocol, initial)
            body = _follow(protocol, initial, _issued(protocol, _decode(protocol, data)))
            extra = {"role": "user"}
            if kind != "missing":
                extra["content"] = {
                    "null": None,
                    "number": 17,
                    "object": {"type": "text", "text": fixture.MAIN_PROMPT},
                    "empty-list": [],
                }[kind]
            body["input" if protocol == "responses" else "messages"].append(extra)
            status, data = await _exchange(server, protocol, body)
            assert (status, server.counts["result_verified"], server.counts["final_completed"]) == (
                400,
                0,
                0,
            )
            assert b"unsupported_user_content" in data
            assert not any(record.get("tool_used") for record in server.records)

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("shape", ["string", "text-block", "split-text-blocks"])
def test_supported_user_text_shapes_preserve_valid_journey(tmp_path, protocol, shape):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body(protocol)
            if shape != "string":
                texts = (
                    [fixture.MAIN_PROMPT]
                    if shape == "text-block"
                    else [fixture.MAIN_PROMPT[:30], fixture.MAIN_PROMPT[30:]]
                )
                initial["input" if protocol == "responses" else "messages"][0]["content"] = [
                    {"type": "input_text" if protocol == "responses" else "text", "text": text}
                    for text in texts
                ]
            status, data = await _exchange(server, protocol, initial)
            assert status == 200
            follow = _follow(protocol, initial, _issued(protocol, _decode(protocol, data)))
            status, data = await _exchange(server, protocol, follow)
            assert status == 200
            assert _chunks(protocol, _decode(protocol, data)) == list(fixture.FINAL_CHUNKS)
            assert server.counts["call_issued"] == server.counts["result_verified"] == 1
            assert server.counts["final_completed"] == 1

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_empty_user_text_is_retained_as_a_user_message(protocol):
    body = _body(protocol, prompt="")
    events, _instructions = fixture._history(protocol, body)
    assert events == [{"kind": "user", "text": ""}]


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("kind", ["title", "suggestion", "quoted", "near-match", "assistant-only"])
def test_auxiliary_is_not_main_even_with_prompt_or_tools(tmp_path, protocol, kind):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            body = _body(protocol)
            messages = body["input" if protocol == "responses" else "messages"]
            if kind in ("title", "suggestion"):
                instruction = (
                    "You are a concise title generator."
                    if kind == "title"
                    else "[SUGGESTION MODE: Suggest the next user input.]"
                )
                if protocol == "messages":
                    body["system"] = instruction
                else:
                    messages.insert(0, {"role": "developer", "content": instruction})
            elif kind == "quoted":
                messages[0]["content"] = "Create a title for: " + fixture.MAIN_PROMPT
            elif kind == "near-match":
                messages[0]["content"] += " "
            else:
                messages[0]["role"] = "assistant"
            status, data = await _exchange(server, protocol, body)
            assert status == 200
            assert _chunks(protocol, _decode(protocol, data)) == [fixture.AUXILIARY_TEXT]
            assert server.journeys[protocol].phase == "fresh"
            assert server.counts["semantic_deltas"] == server.counts["call_issued"] == 0
            assert (await _exchange(server, protocol, _body(protocol)))[0] == 200

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_auxiliary_nonstream_and_main_stream_requirement(tmp_path, protocol):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            body = _body(protocol)
            body["stream"] = False
            assert (await _exchange(server, protocol, body))[0] == 400
            body["input" if protocol == "responses" else "messages"][0]["content"] = (
                "Generate a title"
            )
            status, data = await _exchange(server, protocol, body)
            assert status == 200 and fixture.AUXILIARY_TEXT in data.decode()
            assert server.journeys[protocol].phase == "fresh"

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize(
    "headers,allowed",
    [
        (AUTH, True),
        ({"x-api-key": fixture.SYNTHETIC_TOKEN}, True),
        ({**AUTH, "x-api-key": fixture.SYNTHETIC_TOKEN}, True),
        ({}, False),
        ({"Authorization": "Bearer UNEXPECTED_SECRET"}, False),
        ({**AUTH, "x-api-key": "UNEXPECTED_SECRET"}, False),
        ({"x-api-key": fixture.SYNTHETIC_TOKEN, "Authorization": "Basic UNEXPECTED_SECRET"}, False),
        ({**AUTH, "Cookie": "UNEXPECTED_SECRET"}, False),
    ],
)
def test_strict_synthetic_auth_never_logs_values(tmp_path, protocol, headers, allowed, capsys):
    async def run():
        log = tmp_path / "requests.jsonl"
        async with fixture.ReferenceProvider(
            sample_parent=tmp_path, log_path=log, delay=0
        ) as server:
            status, data = await _exchange(server, protocol, _body(protocol), headers=headers)
            assert status == (200 if allowed else 401)
            assert server.counts["call_issued"] == int(allowed)
        evidence = (
            log.read_text()
            + json.dumps(list(server.records))
            + repr(capsys.readouterr())
            + data.decode()
        )
        assert "UNEXPECTED_SECRET" not in evidence
        assert fixture.SYNTHETIC_TOKEN not in evidence

    _run(run)


@pytest.mark.parametrize("name", ["exec_command", "shell_command"])
def test_shell_arguments_are_quoted_absolute_sample_only(tmp_path, name):
    parent = tmp_path / "space and ' quote;$(no)"
    parent.mkdir()

    async def run():
        async with fixture.ReferenceProvider(sample_parent=parent, delay=0) as server:
            body = _body("responses")
            body["tools"] = [_tool("responses", name)]
            call = fixture._select_tool("responses", body, server.sample_path)
            assert call.name == name
            parameter = "cmd" if name == "exec_command" else "command"
            assert call.arguments == {parameter: "cat " + shlex.quote(str(server.sample_path))}
            assert shlex.split(call.arguments[parameter]) == ["cat", str(server.sample_path)]

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize(
    "failure",
    [
        "missing-parameter",
        "wrong-type",
        "extra-required",
        "unknown-constraint",
        "contradicting-anyof",
        "wrong-enum",
        "wrong-const",
        "non-object",
        "too-long",
    ],
)
def test_schema_mapping_fails_closed(protocol, failure):
    body = _body(protocol)
    tool = body["tools"][0]
    definition = tool["function"] if protocol == "chat" else tool
    schema = definition["input_schema" if protocol == "messages" else "parameters"]
    parameter = next(iter(schema["properties"]))
    property_schema = schema["properties"][parameter]
    if failure == "missing-parameter":
        schema["properties"] = {}
    elif failure == "wrong-type":
        property_schema["type"] = "integer"
    elif failure == "extra-required":
        schema["properties"]["approval"] = {"type": "string"}
        schema["required"].append("approval")
    elif failure == "unknown-constraint":
        property_schema["pattern"] = "anything"
    elif failure == "contradicting-anyof":
        property_schema.update(type="integer", anyOf=[{"type": "string"}])
    elif failure == "wrong-enum":
        property_schema["enum"] = ["/other/path"]
    elif failure == "wrong-const":
        property_schema["const"] = "/other/path"
    elif failure == "non-object":
        schema["type"] = "array"
    else:
        property_schema["maxLength"] = 1
    assert fixture._select_tool(protocol, body, Path("/controlled/reference-sample.txt")) is None


def test_strict_koder_nullable_optional_arguments_and_codex_selection():
    body = _body("chat")
    schema = body["tools"][0]["function"]["parameters"]
    for name in ("offset", "limit"):
        schema["properties"][name] = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        schema["required"].append(name)
    sample = Path("/controlled/reference-sample.txt")
    assert fixture._select_tool("chat", body, sample).arguments == {
        "path": str(sample),
        "offset": None,
        "limit": None,
    }
    body = _body("responses")
    body["tools"].insert(0, _tool("responses", "shell_command"))
    assert fixture._select_tool("responses", body, sample).name == "exec_command"
    body["tool_choice"] = "none"
    assert fixture._select_tool("responses", body, sample) is None
    body["tool_choice"] = "auto"
    body["tools"].append(_tool("responses"))
    with pytest.raises(fixture.ProtocolError, match="ambiguous_tool"):
        fixture._select_tool("responses", body, sample)


@pytest.mark.parametrize(
    "content",
    [
        "REFERENCE_SAMPLE_V1",
        _proof("responses").replace("code 0", "code 1"),
        "Error:\n" + _proof("responses"),
        json.dumps({"output": SAMPLE, "metadata": {"exit_code": 1}}),
        json.dumps({"output": SAMPLE, "metadata": {"exit_code": False}}),
        json.dumps({"output": SAMPLE, "metadata": {"exit_code": 0}, "error": True}),
        json.dumps({"output": SAMPLE, "metadata": {"exit_code": 0, "stderr": "error"}}),
    ],
)
def test_shell_result_requires_zero_exit_and_full_exact_body(content):
    assert not fixture._sample_proof("responses", content)


_OBSERVED_CODEX_RESULT = (
    "Chunk ID: a34b95\n"
    "Wall time: 0.0001 seconds\n"
    "Process exited with code 0\n"
    "Original token count: 11\n"
    "Output:\n"
    "REFERENCE_SAMPLE_V1\nalpha=2\nbeta=3\ntotal=5\n"
)


def test_observed_codex_result_wrapper_proves_exact_sample():
    """Golden tool output recorded from synthetic codex-cli 0.155.1."""
    assert fixture._sample_proof("responses", _OBSERVED_CODEX_RESULT)


@pytest.mark.parametrize("chained", [False, True], ids=["full-history", "previous-response"])
def test_observed_codex_result_wrapper_completes_verified_journey(tmp_path, chained):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body("responses")
            _, data = await _exchange(server, "responses", initial)
            events = _decode("responses", data)
            follow = _follow(
                "responses", initial, _issued("responses", events), _OBSERVED_CODEX_RESULT
            )
            if chained:
                follow["input"] = follow["input"][-1:]
                follow["previous_response_id"] = events[-1]["response"]["id"]
            status, data = await _exchange(server, "responses", follow)
            assert status == 200
            assert _chunks("responses", _decode("responses", data)) == list(fixture.FINAL_CHUNKS)
            assert server.counts["call_issued"] == server.counts["result_verified"] == 1
            assert server.counts["final_completed"] == 1

    _run(run)


@pytest.mark.parametrize(
    "before,after",
    [
        ("code 0", "code 1"),
        ("code 0", "code -1"),
        ("code 0", "code 00"),
        ("alpha=2", "alpha=200"),
        ("alpha=2\n", ""),
        ("alpha=2\nbeta=3", "beta=3\nalpha=2"),
        ("REFERENCE_SAMPLE_V1", "Error: read failed\nREFERENCE_SAMPLE_V1"),
        ("total=5\n", "total=5\nunexpected trailer\n"),
        ("total=5\n", "total=5\n\n"),
        ("total=5\n", "total=5"),
        ("Chunk ID:", "Error: command failed\nChunk ID:"),
        ("a34b95", ""),
        ("0.0001 seconds", "NaN seconds"),
        ("Original token count: 11\n", ""),
        ("Original token count: 11", "Original token count: -1"),
        ("Original token count: 11", "Original token count: unknown"),
        ("Output:", "Final output:"),
        (
            "Process exited with code 0\nOriginal token count: 11",
            "Original token count: 11\nProcess exited with code 0",
        ),
        ("Original token count: 11\n", "Original token count: 11\nOriginal token count: 11\n"),
        ("Output:\n", "Unexpected header: value\nOutput:\n"),
    ],
)
def test_observed_codex_result_wrapper_rejects_bad_exit_body_trailer_and_headers(before, after):
    assert not fixture._sample_proof("responses", _OBSERVED_CODEX_RESULT.replace(before, after))


def test_observed_codex_result_wrapper_rejects_marker_only_body():
    marker_only = _OBSERVED_CODEX_RESULT.split("Output:\n")[0] + "Output:\nREFERENCE_SAMPLE_V1\n"
    assert not fixture._sample_proof("responses", marker_only)


@pytest.mark.parametrize("failure", ["wrong-call-id", "wrong-arguments", "reversed-order"])
def test_observed_codex_result_wrapper_cannot_bypass_issued_call_proof(tmp_path, failure):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body("responses")
            _, data = await _exchange(server, "responses", initial)
            follow = _follow(
                "responses",
                initial,
                _issued("responses", _decode("responses", data)),
                _OBSERVED_CODEX_RESULT,
            )
            if failure == "wrong-call-id":
                follow["input"][-1]["call_id"] = "call_unissued"
            elif failure == "wrong-arguments":
                follow["input"][-2]["arguments"] = json.dumps({"cmd": "cat /different/file"})
            else:
                follow["input"][-2:] = reversed(follow["input"][-2:])
            status, data = await _exchange(server, "responses", follow)
            assert status == 409
            assert b"# Reference result" not in data
            assert server.counts["result_verified"] == server.counts["final_completed"] == 0

    _run(run)


def test_known_result_wrappers_and_duplicate_json_key_rejection():
    assert fixture._sample_proof(
        "responses",
        json.dumps({"output": SAMPLE, "metadata": {"exit_code": 0, "duration_seconds": 0.01}}),
    )
    for protocol in ("chat", "messages"):
        assert fixture._sample_proof(protocol, [{"type": "text", "text": _proof(protocol)}])
    with pytest.raises(fixture.ProtocolError, match="invalid_json"):
        fixture._loads('{"cmd":"correct", "cmd":"wrong"}')
    with pytest.raises(fixture.ProtocolError, match="invalid_json"):
        fixture._loads('{"cmd":NaN}')


@pytest.mark.parametrize(
    "method,path,expected",
    [
        ("GET", "/models", 200),
        ("GET", "/v1/models", 200),
        ("HEAD", "/api/hello", 200),
        ("POST", "/v1/messages/count_tokens", 404),
        ("GET", "/auth", 404),
        ("POST", "/account", 404),
    ],
)
def test_only_small_readonly_discovery_routes(tmp_path, method, path, expected):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path) as server:
            status, data = await _exchange(server, raw=_request_bytes(method, path, headers={}))
            assert status == expected
            assert len(data) < 256
            assert server.counts["request"] == 0
            if method == "HEAD":
                assert data == b""

    _run(run)


def test_discovery_does_not_accept_an_unexpected_credential(tmp_path):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path) as server:
            raw = _request_bytes("GET", "/models", headers={"x-api-key": "UNEXPECTED_SECRET"})
            status, data = await _exchange(server, raw=raw)
            assert status == 401
            assert "UNEXPECTED_SECRET" not in data.decode() + json.dumps(list(server.records))
            assert not server.counts["models"]

    _run(run)


def test_anthropic_server_tool_and_responses_custom_tool_are_not_shell_functions():
    for protocol in ("messages", "responses"):
        body = _body(protocol)
        body["tools"][0]["type"] = "computer_20250124" if protocol == "messages" else "custom"
        assert fixture._select_tool(protocol, body, Path("/controlled/sample.txt")) is None


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_client_disconnect_does_not_make_retry_a_new_journey(tmp_path, protocol):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0.01) as server:
            port = server.server.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(
                _request_bytes("POST", PATHS[protocol], json.dumps(_body(protocol)).encode())
            )
            await writer.drain()
            await reader.readuntil(b"\r\n\r\n")
            writer.close()
            await writer.wait_closed()
            await _until(lambda: not server.tasks)
            status, data = await _exchange(server, protocol, _body(protocol))
            assert status == 409 and b"# Reference result" not in data
            assert server.counts["call_issued"] == server.counts["final_completed"] == 0
            assert server.journeys[protocol].phase == "aborted"

    _run(run)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (_request_bytes("POST", PATHS["chat"], b"{" * 101), 413),
        (_request_bytes("POST", PATHS["chat"], b"{"), 400),
        (_request_bytes("POST", PATHS["chat"], b"[]"), 400),
        (_request_bytes("POST", PATHS["chat"], b'{"stream":1}'), 400),
        (
            _request_bytes("POST", PATHS["chat"], b"{}", {**AUTH, "Transfer-Encoding": "chunked"}),
            400,
        ),
        (_request_bytes("POST", PATHS["chat"], b"{}", {**AUTH, "Content-Encoding": "gzip"}), 415),
        (
            _request_bytes("POST", PATHS["chat"], b"{}").replace(
                b"Content-Length: 2", b"Content-Length: -1"
            ),
            411,
        ),
        (
            _request_bytes("POST", PATHS["chat"], b"{}").replace(
                b"Content-Length: 2", b"Content-Length: 2\r\nContent-Length: 2"
            ),
            400,
        ),
        (b"GET /models HTTP/1.1\r\nX-Large: " + b"a" * fixture.MAX_HEADER_BYTES + b"\r\n\r\n", 431),
    ],
)
def test_bounded_requests_fail_without_main_trace(tmp_path, raw, expected):
    async def run():
        async with fixture.ReferenceProvider(
            sample_parent=tmp_path, max_request_bytes=100
        ) as server:
            status, _ = await _exchange(server, raw=raw)
            assert status == expected
            assert server.counts["request"] == 0

    _run(run)


def test_logging_is_bounded_and_existing_evidence_is_not_overwritten(tmp_path):
    async def run():
        log = tmp_path / "bounded.jsonl"
        async with fixture.ReferenceProvider(
            sample_parent=tmp_path, log_path=log, max_log_bytes=80
        ) as server:
            for _ in range(fixture.MAX_LOG_RECORDS + 5):
                server._record("test")
            assert len(server.records) == fixture.MAX_LOG_RECORDS
            assert server.counts["log_records_dropped"] > 0
            assert server.counts["log_bytes_dropped"] > 0
        assert log.stat().st_size <= 80
        original = log.read_bytes()
        other = fixture.ReferenceProvider(sample_parent=tmp_path, log_path=log)
        with pytest.raises(FileExistsError):
            await other.__aenter__()
        assert log.read_bytes() == original
        assert not other.sample_path.exists()

    _run(run)


def test_log_write_failure_fails_closed_but_still_releases_resources(tmp_path):
    class BrokenLog:
        closed = False

        def write(self, _value):
            raise OSError("do not publish this arbitrary exception text")

        def close(self):
            self.closed = True

    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            log = BrokenLog()
            server._log = log
            status, data = await _exchange(server, body=_body("chat"))
            assert status == 503 and b"evidence_log_failed" in data
            assert b"arbitrary exception" not in data
            assert log.closed and server.counts["log_write_failed"] == 1
            assert server.counts["call_issued"] == server.counts["final_completed"] == 0
        assert not server.tasks and not server.writers and not server.sample_path.exists()

    _run(run)


def test_failed_listener_start_releases_sample_and_log(tmp_path, monkeypatch):
    async def run():
        async def fail(*_args, **_kwargs):
            raise OSError("listener setup failed")

        monkeypatch.setattr(fixture.asyncio, "start_server", fail)
        server = fixture.ReferenceProvider(
            sample_parent=tmp_path, log_path=tmp_path / "failed.jsonl"
        )
        with pytest.raises(OSError, match="listener setup failed"):
            await server.__aenter__()
        assert not server.sample_path.exists() and server._log is None
        assert not server.tasks and not server.writers

    _run(run)


@pytest.mark.parametrize("cancel_again", [False, True], ids=["cancel-once", "cancel-again"])
def test_post_bind_cancellation_closes_unreturned_listener(tmp_path, monkeypatch, cancel_again):
    async def run():
        original_start = asyncio.start_server
        bound, release = asyncio.Event(), asyncio.Event()
        captured = []
        server = fixture.ReferenceProvider(
            sample_parent=tmp_path, log_path=tmp_path / "start.jsonl"
        )

        async def pause_after_binding(*args, **kwargs):
            listener = await original_start(*args, **kwargs)
            captured.append((listener, listener.sockets))
            bound.set()
            await release.wait()
            return listener

        monkeypatch.setattr(fixture.asyncio, "start_server", pause_after_binding)
        starting = asyncio.create_task(server.__aenter__())
        try:
            await asyncio.wait_for(bound.wait(), 2)
            listener, sockets = captured[0]
            address = sockets[0].getsockname()
            assert address[0] == "127.0.0.1" and address[1] > 0
            assert all(sock.fileno() >= 0 for sock in sockets), "the listener really bound"
            starting.cancel("first post-bind cancellation")
            await _until(lambda: server._closing)
            if cancel_again:
                starting.cancel("second post-bind cancellation")
                await asyncio.sleep(0)
            release.set()
            with pytest.raises(asyncio.CancelledError, match="first post-bind cancellation"):
                await asyncio.wait_for(starting, 2)

            assert not listener.is_serving(), "cancelled startup left a live listener"
            assert not listener.sockets and all(sock.fileno() == -1 for sock in sockets)
            with pytest.raises(OSError):
                await asyncio.wait_for(asyncio.open_connection(*address), 1)
            assert not server.tasks and not server.writers
            assert not server.sample_path.exists() and server._log is None
            assert server.counts["started"] == 0
        finally:
            release.set()
            if not starting.done():
                starting.cancel()
            await asyncio.gather(starting, return_exceptions=True)
            await server.close()
            # The RED case owns its leaked listener here; never abandon it.
            for listener, _sockets in captured:
                listener.close()
                await listener.wait_closed()

    _run(run)


def test_post_activation_cancellation_closes_listener(tmp_path, monkeypatch):
    async def run():
        # This is the real stdlib activation boundary, before its sleep(0).
        original_activate = asyncio.base_events.Server._start_serving
        captured = []
        server = fixture.ReferenceProvider(sample_parent=tmp_path)

        def cancel_after_activation(listener):
            original_activate(listener)
            captured.append((listener, listener.sockets))
            assert listener.is_serving()
            asyncio.current_task().cancel("post-activation cancellation")

        monkeypatch.setattr(asyncio.base_events.Server, "_start_serving", cancel_after_activation)
        try:
            with pytest.raises(asyncio.CancelledError, match="post-activation cancellation"):
                await asyncio.create_task(server.__aenter__())
            listener, sockets = captured[0]
            assert not listener.is_serving(), "activation cancellation lost the listener handle"
            assert not listener.sockets and all(sock.fileno() == -1 for sock in sockets)
            assert not server.tasks and not server.writers
            assert not server.sample_path.exists() and server.counts["started"] == 0
        finally:
            await server.close()
            for listener, _sockets in captured:
                listener.close()
                await listener.wait_closed()

    _run(run)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_fabricated_pair_before_any_issued_call_cannot_finish(tmp_path, protocol):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, delay=0) as server:
            initial = _body(protocol)
            call = fixture._select_tool(protocol, initial, server.sample_path)
            reply = fixture.Reply(protocol, "unissued", "start", fixture.FIRST_CHUNKS, call)
            frames = list(fixture._frames(reply))
            events = [event for event in frames if isinstance(event, dict)]
            follow = _follow(protocol, initial, _issued(protocol, events))
            assert (await _exchange(server, protocol, follow))[0] == 409
            assert server.counts["call_issued"] == server.counts["final_completed"] == 0

    _run(run)


def test_partial_headers_body_and_active_stream_all_close_without_threads(tmp_path):
    async def run():
        server = fixture.ReferenceProvider(sample_parent=tmp_path, delay=1)
        await server.__aenter__()
        port = server.server.sockets[0].getsockname()[1]
        clients = []
        try:
            for payload in (
                b"POST /v1/messages HTTP/1.1\r\n",
                _request_bytes("POST", PATHS["chat"], b"{}")[:-1],
                _request_bytes("POST", PATHS["responses"], json.dumps(_body("responses")).encode()),
            ):
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                clients.append((reader, writer))
                writer.write(payload)
                await writer.drain()
            await _until(lambda: server.counts["semantic_deltas"] == 1)
            await asyncio.wait_for(server.close(), 2)
            assert not server.tasks and not server.writers
            assert not server.sample_path.exists()
            assert server.journeys["responses"].phase == "aborted"
            assert server.counts["call_issued"] == server.counts["final_completed"] == 0
            for reader, _ in clients:
                await asyncio.wait_for(reader.read(), 1)
        finally:
            await server.close()
            for _, writer in clients:
                writer.close()
                await writer.wait_closed()

    _run(run)


def test_request_deadline_and_admission_bound(tmp_path):
    async def run():
        async with fixture.ReferenceProvider(
            sample_parent=tmp_path, max_clients=1, request_timeout=0.05
        ) as server:
            port = server.server.sockets[0].getsockname()[1]
            first_reader, first_writer = await asyncio.open_connection("127.0.0.1", port)
            second_reader, second_writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                assert await asyncio.wait_for(second_reader.read(), 1) == b""
                assert len(server.tasks) <= 1
                assert await asyncio.wait_for(first_reader.read(), 1) == b""
                await _until(lambda: not server.tasks)
                assert (
                    server.counts["overload_rejected"] == server.counts["connection_aborted"] == 1
                )
            finally:
                for writer in (first_writer, second_writer):
                    writer.close()
                    await writer.wait_closed()

    _run(run)


def test_connection_limit_stops_listener(tmp_path):
    async def run():
        async with fixture.ReferenceProvider(sample_parent=tmp_path, max_connections=1) as server:
            port = server.server.sockets[0].getsockname()[1]
            assert (await _exchange(server, raw=_request_bytes("GET", "/models")))[0] == 200
            with pytest.raises(OSError):
                await asyncio.open_connection("127.0.0.1", port)
            assert server.counts["connections"] == 1

    _run(run)


def test_repeated_cancellation_joins_owned_cleanup_and_preserves_first_cancel(
    tmp_path, monkeypatch
):
    async def run():
        server = fixture.ReferenceProvider(sample_parent=tmp_path)
        await server.__aenter__()
        entered, release = asyncio.Event(), asyncio.Event()
        original_close = server._close

        async def delayed_close():
            entered.set()
            await release.wait()
            await original_close()

        monkeypatch.setattr(server, "_close", delayed_close)
        closing = asyncio.create_task(server.close())
        await entered.wait()
        closing.cancel("first cancellation")
        await asyncio.sleep(0)
        closing.cancel("second cancellation")
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError, match="first cancellation"):
            await closing
        assert server._close_task.done() and not server._close_task.cancelled()
        assert not server.sample_path.exists()
        assert not server.tasks and not server.writers

    _run(run)


def test_sigterm_callback_and_serve_cancellation_cleanup(tmp_path, monkeypatch, capsys):
    async def run():
        callbacks, removed = {}, []
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(
            loop, "add_signal_handler", lambda sig, callback: callbacks.__setitem__(sig, callback)
        )
        monkeypatch.setattr(loop, "remove_signal_handler", removed.append)
        for cancel in (False, True):
            server = fixture.ReferenceProvider(sample_parent=tmp_path)
            serving = asyncio.create_task(fixture.serve(server))
            await _until(lambda: server.server is not None)
            if cancel:
                serving.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await serving
            else:
                callbacks[signal.SIGTERM]()
                await serving
            assert not server.sample_path.exists()
            assert not server.tasks and not server.writers
        assert removed == [signal.SIGTERM, signal.SIGINT] * 2
        output = capsys.readouterr().out
        assert fixture.SYNTHETIC_TOKEN not in output
        assert all(
            json.loads(line)["base_url"].startswith("http://127.0.0.1:")
            for line in output.splitlines()
        )

    _run(run)


@pytest.mark.parametrize(
    "option,value",
    [
        ("delay", float("nan")),
        ("delay", -1),
        ("delay", 1.1),
        ("request_timeout", float("inf")),
        ("request_timeout", 0),
        ("max_request_bytes", fixture.MAX_REQUEST_BYTES + 1),
        ("max_connections", 0),
        ("max_clients", True),
        ("max_log_bytes", -1),
        ("sample_parent", Path("relative")),
    ],
)
def test_configuration_cannot_disable_bounds(option, value):
    with pytest.raises(ValueError):
        fixture.ReferenceProvider(**{option: value})


def test_provider_and_tests_do_not_import_application_or_model_sdks():
    tree = ast.parse(Path(fixture.__file__).read_text())
    imports = {
        (node.module if isinstance(node, ast.ImportFrom) else alias.name).split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert imports <= sys.stdlib_module_names | {"__future__"}
