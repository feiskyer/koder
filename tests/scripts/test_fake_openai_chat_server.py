"""The terminal fixture must honor the real OpenAI client's wire protocol."""

import asyncio
import copy
import http.client
import json
import socket
import threading
from contextlib import asynccontextmanager, closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import fake_openai_chat_server as fixture
from scripts.fake_openai_chat_server import (
    _EIGHT_CHILD_MARKERS,
    _EIGHT_CHILD_PROOFS,
    _EIGHT_SUBAGENT_GROUPS,
    _EIGHT_SUBAGENT_MARKER,
    _EIGHT_SUBAGENT_ORDER,
    _EightSubagentJourney,
    _Handler,
    _ReusableHTTPServer,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_single_fixture_serves_real_client_stream_and_completion(stream, api):
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    class Handler(_Handler):
        response_text = "fixture protocol verified"
        log_file = None
        scenario = "single"

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        async with AsyncOpenAI(
            api_key="synthetic-fixture",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            timeout=5,
            http_client=DefaultAsyncHttpxClient(trust_env=False),
        ) as client:
            if api == "chat":
                result = await client.chat.completions.create(
                    model="fixture",
                    messages=[{"role": "user", "content": "hello"}],
                    stream=stream,
                )
            else:
                result = await client.responses.create(
                    model="fixture", input="hello", stream=stream
                )
            if stream:
                async with result:
                    chunks = [chunk async for chunk in result]
                if api == "chat":
                    assert (
                        "".join(
                            choice.delta.content or ""
                            for chunk in chunks
                            for choice in chunk.choices
                        )
                        == Handler.response_text
                    )
                    assert chunks[-1].choices[0].finish_reason == "stop"
                else:
                    assert chunks[-1].type == "response.completed"
                    assert chunks[-1].response.output_text == Handler.response_text
                    assert any(chunk.type == "response.output_text.delta" for chunk in chunks)
            else:
                text = result.choices[0].message.content if api == "chat" else result.output_text
                assert text == Handler.response_text
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert not worker.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_command_fixture_serves_native_responses_tool_roundtrip(stream):
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    class Handler(_Handler):
        response_text = "native command tool completed"
        log_file = None
        scenario = "streaming_tool_queue"

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        async with AsyncOpenAI(
            api_key="synthetic-fixture",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            timeout=5,
            http_client=DefaultAsyncHttpxClient(trust_env=False),
        ) as client:
            inputs = [{"role": "user", "content": "Read sample.txt"}]
            tools = [{"type": "function", "name": "read_file", "parameters": {"type": "object"}}]

            async def request():
                result = await client.responses.create(
                    model="fixture", input=inputs, tools=tools, stream=stream
                )
                if stream:
                    async with result:
                        events = [event async for event in result]
                    return events[-1].response
                return result

            first = await request()
            call = first.output[0]
            assert call.type == "function_call" and call.name == "read_file"
            assert first.usage.input_tokens == 11
            assert json.loads(call.arguments) == {
                "path": "sample.txt",
                "offset": None,
                "limit": None,
            }
            inputs.extend(
                [
                    call.model_dump(exclude_none=True),
                    {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": "     1|initial",
                    },
                ]
            )
            completed = await request()
            assert completed.output_text == Handler.response_text
            assert completed.usage.output_tokens == 1
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert not worker.is_alive()


def _handler():
    handler = object.__new__(_Handler)
    handler.scenario = "streaming_subagent_tool"
    handler.log_file = None
    return handler


def test_init_fixture_reads_manifests_before_writing_and_preserves_human_guide():
    handler = _handler()
    handler.scenario = "init_project_tool"
    body = {"messages": [{"role": "user", "content": "Create or refresh AGENTS.md"}]}
    reads = handler._tool_call_payloads(body)
    assert [call["function"]["name"] for call in reads] == ["read_file", "read_file"]
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": reads},
            {
                "role": "tool",
                "tool_call_id": "call_init_agents",
                "content": "     1|# Human guide\n     2|Keep this note.",
            },
            {
                "role": "tool",
                "tool_call_id": "call_init_makefile",
                "content": "     1|test:\n     2|\t@echo verified",
            },
        ]
    )
    writes = handler._tool_call_payloads(body)
    assert len(writes) == 1 and writes[0]["function"]["name"] == "write_file"
    payload = json.loads(writes[0]["function"]["arguments"])
    assert payload["path"] == "AGENTS.md"
    assert payload["content"].startswith("# Human guide\nKeep this note.\n")
    assert "make test" in payload["content"]
    body["messages"][-1]["content"] = "     1|no verified commands"
    with pytest.raises(ValueError, match="verified Makefile"):
        handler._tool_call_payloads(body)


def test_statusline_fixture_requires_reference_and_merges_observed_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    handler = _handler()
    handler.scenario = "statusline_config_tool"
    body = {
        "messages": [
            {
                "role": "user",
                "content": "Read `/installed/update-config/statusline.md` for this setup.",
            }
        ]
    }
    reads = handler._tool_call_payloads(body)
    assert [call["function"]["name"] for call in reads] == ["read_file", "read_file"]
    assert json.loads(reads[0]["function"]["arguments"])["path"] == "~/.koder/settings.json"
    settings = {"human": "keep", "permissions": {"deny": ["run_shell(rm *)"]}}
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": reads},
            {
                "role": "tool",
                "tool_call_id": "call_statusline_settings",
                "content": "     1|" + json.dumps(settings),
            },
            {
                "role": "tool",
                "tool_call_id": "call_statusline_reference",
                "content": "     1|Keep a single-line bar.",
            },
        ]
    )
    writes = handler._tool_call_payloads(body)
    assert len(writes) == 1
    assert writes[0]["function"]["name"] == "write_file"
    changed = json.loads(json.loads(writes[0]["function"]["arguments"])["content"])
    assert {k: changed[k] for k in settings} == settings
    assert changed["statusLine"]["command"] == "printf cleanup-statusline-ready"
    body["messages"][-1]["content"] = "not found"
    with pytest.raises(ValueError, match="successful reference read"):
        handler._tool_call_payloads(body)


def _request(prompt, tool):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {
                "type": "function",
                "function": {"name": tool, "parameters": {"type": "object", "properties": {}}},
            }
        ],
    }


def _parent_report(children, results=None):
    results = results or {child: f"subagent {child} fixture result" for child in children}
    return "# Delegated Tasks Results\n\n" + "".join(
        f"## Task {index}: Inspect sample {child}\n\n{results[child]}\n\n"
        for index, child in enumerate(children, 1)
    )


def _parent_result_request():
    body = _request(_EIGHT_SUBAGENT_MARKER, "task_delegate")
    calls = _handler()._tool_call_payloads(body)
    body["messages"].append({"role": "assistant", "tool_calls": calls})
    for call, children in zip(calls, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
        body["messages"].append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": _parent_report(children),
            }
        )
    return body


def _replay_parent(body):
    handler = _handler()
    journey = _EightSubagentJourney()
    for phase in ("read", "complete"):
        journey.arrived[phase] = set(_EIGHT_SUBAGENT_ORDER)
        journey.finished[phase] = list(_EIGHT_SUBAGENT_ORDER)
    handler.server = SimpleNamespace(eight_subagents=journey)
    output, errors, events = [], [], []
    handler._send_json = output.append
    handler._send_error = errors.append
    handler._write_eight_event = lambda marker, **data: events.append({"marker": marker, **data})
    handler._handle_eight_subagents(body)
    return output, errors, events


def test_parent_gate_accepts_exact_four_section_reports():
    output, errors, events = _replay_parent(_parent_result_request())

    assert len(output) == 1
    assert errors == []
    assert [event["marker"] for event in events] == ["eight-parent-completed"]
    assert events[0]["parent_results_verified"] is True


@pytest.mark.parametrize(
    "failure",
    [
        "swapped-child-results",
        "both-groups-all-eight",
        "eight-sections-per-group",
        "error-child-prefix",
        "error-report-prefix",
        "bare-result-substrings",
        "wrong-task-label",
        "duplicate-task-number",
        "cross-group-section",
        "extra-suffix",
    ],
)
def test_parent_gate_rejects_wrong_task_section_mapping(failure):
    body = _parent_result_request()
    results = [message for message in body["messages"] if message["role"] == "tool"]
    if failure == "swapped-child-results":
        for result, children in zip(results, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
            swapped = {child: f"subagent {child} fixture result" for child in children}
            first, second = children[:2]
            swapped[first], swapped[second] = swapped[second], swapped[first]
            result["content"] = _parent_report(children, swapped)
    elif failure == "both-groups-all-eight":
        combined = "".join(result["content"] for result in results)
        for result in results:
            result["content"] = combined
    elif failure == "eight-sections-per-group":
        for result in results:
            result["content"] = _parent_report(_EIGHT_SUBAGENT_ORDER)
    elif failure == "error-child-prefix":
        for result in results:
            result["content"] = result["content"].replace("\nsubagent ", "\nError: subagent ")
    elif failure == "error-report-prefix":
        results[0]["content"] = "Error: delegation failed\n" + results[0]["content"]
    elif failure == "bare-result-substrings":
        for result, children in zip(results, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
            result["content"] = "\n".join(f"subagent {child} fixture result" for child in children)
    elif failure == "wrong-task-label":
        results[0]["content"] = results[0]["content"].replace(
            "Inspect sample alpha", "Inspect sample somebody-else"
        )
    elif failure == "duplicate-task-number":
        results[0]["content"] = results[0]["content"].replace("## Task 2:", "## Task 1:")
    elif failure == "cross-group-section":
        results[0]["content"] += (
            "## Task 5: Inspect sample epsilon\n\nsubagent epsilon fixture result\n\n"
        )
    else:
        results[0]["content"] += "Unexpected extra result text"

    output, errors, events = _replay_parent(body)

    assert output == [], "malformed aggregation must not produce the parent answer"
    assert len(errors) == 1
    assert not any(event.get("parent_results_verified") for event in events)


def _result_pair(actor):
    if actor == "parent":
        body = _parent_result_request()
        return body, "call_koder_eight_left", "task_delegate"
    body = _request(f"{_EIGHT_SUBAGENT_MARKER} {_EIGHT_CHILD_MARKERS['alpha']}", "read_file")
    call = _handler()._tool_call_payloads(body)[0]
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": [call]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": f"1: {_EIGHT_CHILD_PROOFS['alpha']}\n",
            },
        ]
    )
    return body, call["id"], "read_file"


@pytest.mark.parametrize("actor", ["child", "parent"])
def test_tool_evidence_accepts_the_issued_payload_before_its_result(actor):
    body, call_id, name = _result_pair(actor)

    result = _handler()._verified_tool_result(body, call_id, name)

    assert result == next(
        message["content"] for message in body["messages"] if message.get("tool_call_id") == call_id
    )


@pytest.mark.parametrize("actor", ["child", "parent"])
@pytest.mark.parametrize(
    "failure",
    [
        "wrong-arguments",
        "extra-argument",
        "missing-arguments",
        "non-json-arguments",
        "duplicate-json-key",
        "wrong-call-type",
        "reversed-history",
        "duplicate-id-other-function",
    ],
)
def test_tool_evidence_rejects_changed_payload_or_result_before_call(actor, failure):
    body, call_id, name = _result_pair(actor)
    assistant = next(message for message in body["messages"] if message.get("tool_calls"))
    call = next(call for call in assistant["tool_calls"] if call["id"] == call_id)
    if failure == "wrong-arguments":
        arguments = json.loads(call["function"]["arguments"])
        if actor == "child":
            arguments["path"] = "eight-beta.txt"
        else:
            arguments["tasks"][0]["prompt"] = "Read the wrong file."
        call["function"]["arguments"] = json.dumps(arguments)
    elif failure == "extra-argument":
        arguments = json.loads(call["function"]["arguments"])
        arguments["unexpected"] = True
        call["function"]["arguments"] = json.dumps(arguments)
    elif failure == "missing-arguments":
        call["function"].pop("arguments")
    elif failure == "non-json-arguments":
        call["function"]["arguments"] = "{invalid"
    elif failure == "duplicate-json-key":
        arguments = call["function"]["arguments"]
        key = "path" if actor == "child" else "tasks"
        call["function"]["arguments"] = f'{{"{key}": null, ' + arguments[1:]
    elif failure == "wrong-call-type":
        call["type"] = "custom"
    elif failure == "reversed-history":
        body["messages"].remove(assistant)
        body["messages"].append(assistant)
    else:
        duplicate = copy.deepcopy(call)
        duplicate["function"]["name"] = "different-function"
        assistant["tool_calls"].append(duplicate)

    with pytest.raises(ValueError):
        _handler()._verified_tool_result(body, call_id, name)


def test_server_close_aborts_and_joins_a_partial_barrier(monkeypatch):
    server = _ReusableHTTPServer(("127.0.0.1", 0), _Handler)
    request, peer = socket.socketpair()
    handlers = []

    def wait_for_missing_children(_request, _address):
        handlers.append(threading.current_thread())
        try:
            server.eight_subagents.enter("alpha", "read", timeout=10)
        except ValueError:
            pass

    monkeypatch.setattr(server, "process_request_thread", wait_for_missing_children)
    try:
        server.process_request(request, ("synthetic", 0))
        with server.eight_subagents.condition:
            assert server.eight_subagents.condition.wait_for(
                lambda: "alpha" in server.eight_subagents.arrived["read"], timeout=2
            )

        server.server_close()

        assert server.eight_subagents.error is not None
        assert handlers and all(not handler.is_alive() for handler in handlers)
    finally:
        # Keep even the pre-fix RED run from leaving the worker behind.
        server.eight_subagents.fail("regression cleanup")
        for handler in handlers:
            handler.join(timeout=2)
        server.server_close()
        request.close()
        peer.close()
    assert all(not handler.is_alive() for handler in handlers)


def test_server_close_interrupts_and_joins_an_accepted_idle_connection():
    entered = threading.Event()

    class Handler(_Handler):
        def setup(self):
            super().setup()
            entered.set()

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    request, peer = socket.socketpair()
    closer = threading.Thread(target=server.server_close)
    try:
        server.process_request(request, ("synthetic", 0))
        assert entered.wait(timeout=2)
        closer.start()
        closer.join(timeout=1)
        assert not closer.is_alive(), "server_close left a handler blocked in a socket read"
        assert request.fileno() == -1
    finally:
        # Unblock even the pre-fix RED run without leaving a non-daemon worker.
        peer.close()
        request.close()
        if closer.ident is not None:
            closer.join(timeout=2)
        server.server_close()
    assert not closer.is_alive()


def test_request_thread_start_failure_closes_socket_without_a_phantom_owner(monkeypatch):
    server = _ReusableHTTPServer(("127.0.0.1", 0), _Handler)
    request, peer = socket.socketpair()

    def fail_start(_worker):
        raise RuntimeError("synthetic request startup failure")

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(threading.Thread, "start", fail_start)
            with pytest.raises(RuntimeError, match="synthetic request startup failure"):
                server.process_request(request, ("synthetic", 0))
        assert request.fileno() == -1
        assert not server._requests
        assert not server._handlers
    finally:
        peer.close()
        request.close()
        server.server_close()


def test_unmarked_subagent_fixture_keeps_the_original_two_children_and_ids():
    handler = _handler()
    parent = _request("Delegate two inspections of sample.txt before answering.", "task_delegate")
    calls = handler._tool_call_payloads(parent)

    assert calls == [
        {
            "id": "call_koder_subagent_fixture",
            "type": "function",
            "function": {
                "name": "task_delegate",
                "arguments": json.dumps(
                    {
                        "tasks": [
                            {
                                "description": "Inspect sample alpha",
                                "prompt": "Read sample.txt and report alpha. Marker: KODER_SUBAGENT_ALPHA.",
                            },
                            {
                                "description": "Inspect sample beta",
                                "prompt": "Read sample.txt and report beta. Marker: KODER_SUBAGENT_BETA.",
                            },
                        ]
                    }
                ),
            },
        }
    ]
    assert handler._subagent_log_marker(parent) is None
    for name in ("alpha", "beta"):
        body = _request(f"Read sample.txt. Marker: KODER_SUBAGENT_{name.upper()}.", "read_file")
        assert handler._tool_call_payloads(body)[0]["id"] == f"call_koder_subagent_{name}_read_file"
        assert handler._subagent_log_marker(body) == f"subagent-{name}-read_file-request"


def test_eight_child_opt_in_uses_two_default_limit_batches_and_distinct_identity():
    handler = _handler()
    parent = _request(_EIGHT_SUBAGENT_MARKER, "task_delegate")
    calls = handler._tool_call_payloads(parent)
    assert [call["id"] for call in calls] == ["call_koder_eight_left", "call_koder_eight_right"]
    assert all(call["function"]["name"] == "task_delegate" for call in calls)
    tasks = [json.loads(call["function"]["arguments"])["tasks"] for call in calls]
    assert [len(batch) for batch in tasks] == [4, 4]
    children = [_request(task["prompt"], "read_file") for batch in tasks for task in batch]
    assert {handler._subagent_child(body) for body in children} == set(_EIGHT_SUBAGENT_ORDER)
    child_calls = [handler._tool_call_payloads(body)[0] for body in children]
    assert len({call["id"] for call in [*calls, *child_calls]}) == 10
    assert all(call["function"]["name"] == "read_file" for call in child_calls)
    assert {json.loads(call["function"]["arguments"])["path"] for call in child_calls} == {
        f"eight-{child}.txt" for child in _EIGHT_SUBAGENT_ORDER
    }
    parent["messages"].append({"role": "assistant", "tool_calls": calls})
    assert handler._subagent_child(parent) is None


@asynccontextmanager
async def _eight_client_fixture(handler):
    """Own clients, the serving loop, and all request handlers on every exit."""
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    server = _ReusableHTTPServer(("127.0.0.1", 0), handler)
    worker = threading.Thread(target=server.serve_forever, name="eight-fixture-server")
    requests = []
    try:
        worker.start()
        async with AsyncOpenAI(
            api_key="synthetic-fixture",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            timeout=15,
            # HTTPX otherwise also discovers macOS system proxies after the
            # test runner has cleared proxy environment variables.
            http_client=DefaultAsyncHttpxClient(trust_env=False),
        ) as client:
            try:
                yield server, client, requests
            finally:
                # Abort barriers before cancelling clients; closing only the
                # listening socket cannot wake a handler's condition wait.
                server.eight_subagents.fail("fixture client teardown")
                for request in requests:
                    if not request.done():
                        request.cancel()
                await asyncio.gather(*requests, return_exceptions=True)
    finally:
        try:
            if worker.is_alive():
                await asyncio.to_thread(server.shutdown)
        finally:
            try:
                await asyncio.to_thread(server.server_close)
            finally:
                if worker.ident is not None:
                    await asyncio.to_thread(worker.join, 5)
    assert not worker.is_alive()


async def _client_message(client, body, *, stream):
    response = await client.chat.completions.create(model="fixture", stream=stream, **body)
    if not stream:
        return response.choices[0].message.model_dump(exclude_none=True)
    content = []
    calls = {}
    async with response:
        async for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                content.append(delta.content)
            for part in delta.tool_calls or []:
                call = calls.setdefault(
                    part.index,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if part.id:
                    call["id"] += part.id
                if part.function:
                    call["function"]["name"] += part.function.name or ""
                    call["function"]["arguments"] += part.function.arguments or ""
    message = {"role": "assistant", "content": "".join(content)}
    if calls:
        assert sorted(calls) == list(range(len(calls)))
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    return message


@pytest.mark.asyncio
async def test_fixture_client_uses_direct_loopback_despite_proxy_settings(monkeypatch):
    for variable in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(variable, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")

    class Handler(_Handler):
        scenario = "single"
        response_text = "direct-loopback-only"
        log_file = None

    async with _eight_client_fixture(Handler) as (_server, client, _requests):
        result = await _client_message(
            client, {"messages": [{"role": "user", "content": "local only"}]}, stream=False
        )
        assert result["content"] == Handler.response_text


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["read", "complete"])
@pytest.mark.parametrize("outcome", ["setup-error", "cancel"])
async def test_partial_client_setup_aborts_drains_and_joins_handlers(phase, outcome):
    handlers = []
    captured = {}

    class Handler(_Handler):
        scenario = "streaming_subagent_tool"
        log_file = None

        def handle(self):
            handlers.append(threading.current_thread())
            return super().handle()

    async def partial_setup():
        async with _eight_client_fixture(Handler) as (server, client, requests):
            captured.update(server=server, requests=requests)
            children = _EIGHT_SUBAGENT_ORDER[:3]
            bodies = {
                child: _request(
                    f"{_EIGHT_SUBAGENT_MARKER} {_EIGHT_CHILD_MARKERS[child]}", "read_file"
                )
                for child in _EIGHT_SUBAGENT_ORDER
            }
            if phase == "complete":
                requests.extend(
                    asyncio.create_task(_client_message(client, body, stream=False))
                    for body in bodies.values()
                )
                reads = await asyncio.gather(*requests)
                for body, read in zip(bodies.values(), reads, strict=True):
                    child = Handler._subagent_child(body)
                    body["messages"].extend(
                        [
                            read,
                            {
                                "role": "tool",
                                "tool_call_id": read["tool_calls"][0]["id"],
                                "content": _EIGHT_CHILD_PROOFS[child],
                            },
                        ]
                    )
            requests.extend(
                asyncio.create_task(_client_message(client, bodies[child], stream=False))
                for child in children
            )

            def partial_barrier_reached():
                with server.eight_subagents.condition:
                    return server.eight_subagents.condition.wait_for(
                        lambda: server.eight_subagents.arrived[phase] == set(children),
                        timeout=3,
                    )

            assert await asyncio.to_thread(partial_barrier_reached)
            if outcome == "setup-error":
                raise RuntimeError("synthetic partial setup")
            raise asyncio.CancelledError("synthetic fixture cancellation")

    expected_error = RuntimeError if outcome == "setup-error" else asyncio.CancelledError
    with pytest.raises(expected_error, match="synthetic"):
        # Teardown must not wait for the journey's ten-second barrier timeout.
        await asyncio.wait_for(partial_setup(), timeout=5)

    assert captured["requests"] and all(request.done() for request in captured["requests"])
    assert handlers and all(not handler.is_alive() for handler in handlers)
    assert captured["server"].eight_subagents.error == "fixture client teardown"
    assert captured["server"].eight_subagents.finished[phase] == []


def test_completion_pacing_is_interrupted_by_teardown():
    journey = _EightSubagentJourney()
    entered = threading.Event()
    errors = []

    def delayed():
        entered.set()
        try:
            journey.completion_delay(30)
        except ValueError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=delayed)
    worker.start()
    try:
        assert entered.wait(timeout=2)
    finally:
        journey.fail("stop pacing")
        worker.join(timeout=2)
    assert not worker.is_alive()
    assert errors == ["stop pacing"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_eight_children_interleave_real_wire_requests_and_verify_parent_results(
    tmp_path, stream
):
    class Handler(_Handler):
        scenario = "streaming_subagent_tool"
        response_text = "eight-parent-success"
        log_file = tmp_path / "provider.jsonl"

    async with _eight_client_fixture(Handler) as (_server, client, requests):
        parent = _request(_EIGHT_SUBAGENT_MARKER, "task_delegate")
        delegated = await _client_message(client, parent, stream=stream)
        calls = delegated["tool_calls"]
        assert len(calls) == 2
        tasks = [
            task for call in calls for task in json.loads(call["function"]["arguments"])["tasks"]
        ]

        async def run_child(task):
            body = _request(task["prompt"], "read_file")
            child = Handler._subagent_child(body)
            read = await _client_message(client, body, stream=stream)
            assert len(read["tool_calls"]) == 1
            read_call = read["tool_calls"][0]
            assert read_call["id"] == f"call_koder_eight_{child}_read_file"
            assert read_call["function"]["name"] == "read_file"
            assert json.loads(read_call["function"]["arguments"]) == {"path": f"eight-{child}.txt"}
            body["messages"].extend(
                [
                    read,
                    {
                        "role": "tool",
                        "tool_call_id": read_call["id"],
                        "content": f"1: {_EIGHT_CHILD_PROOFS[child]}\n",
                    },
                ]
            )
            final = await _client_message(client, body, stream=stream)
            assert final["content"] == f"subagent {child} fixture result"
            assert "tool_calls" not in final
            return child, final["content"]

        # Arrival order is deliberately not the release/completion order.
        requests.extend(asyncio.create_task(run_child(task)) for task in reversed(tasks))
        results = dict(await asyncio.gather(*requests))
        parent["messages"].append(delegated)
        for call, children in zip(calls, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
            parent["messages"].append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": _parent_report(children, results),
                }
            )
        final = await _client_message(client, parent, stream=stream)
        assert final["content"] == Handler.response_text
        assert "tool_calls" not in final
    records = [json.loads(line) for line in Handler.log_file.read_text().splitlines()]
    markers = [record.get("marker") for record in records]
    assert "eight-journey-error" not in markers
    assert [marker for marker in markers if marker and marker.endswith("-read_file-issued")] == [
        f"eight-child-{child}-read_file-issued" for child in _EIGHT_SUBAGENT_ORDER
    ]
    assert [
        marker
        for marker in markers
        if marker and marker.startswith("eight-child-") and marker.endswith("-completed")
    ] == [f"eight-child-{child}-completed" for child in _EIGHT_SUBAGENT_ORDER]
    for child in _EIGHT_SUBAGENT_ORDER:
        for suffix in ("request", "read_file-issued", "read_file-result", "completed"):
            assert markers.count(f"eight-child-{child}-{suffix}") == 1
    for suffix in ("request", "delegated", "result", "completed"):
        assert markers.count(f"eight-parent-{suffix}") == 1
    assert max(
        markers.index(f"eight-child-{child}-request") for child in _EIGHT_SUBAGENT_ORDER
    ) < markers.index("eight-child-alpha-read_file-issued")
    assert max(
        markers.index(f"eight-child-{child}-read_file-result") for child in _EIGHT_SUBAGENT_ORDER
    ) < markers.index("eight-child-alpha-completed")
    assert next(
        record for record in records if record.get("marker") == "eight-parent-completed"
    ) == {
        "marker": "eight-parent-completed",
        "overlap_children": 8,
        "issued_order": list(_EIGHT_SUBAGENT_ORDER),
        "completion_order": list(_EIGHT_SUBAGENT_ORDER),
        "parent_results_verified": True,
    }
    log = Handler.log_file.read_text()
    for call_id in (
        *(f"call_koder_eight_{group}" for group in _EIGHT_SUBAGENT_GROUPS),
        *(f"call_koder_eight_{child}_read_file" for child in _EIGHT_SUBAGENT_ORDER),
    ):
        assert log.count(call_id) == 3


@pytest.mark.parametrize(
    "failure",
    ["wrong-call", "duplicate-result", "missing-call", "read-error", "wrong-file", "deduplicated"],
)
def test_eight_child_invalid_read_result_cannot_turn_into_success(failure):
    handler = _handler()
    handler.server = SimpleNamespace(eight_subagents=_EightSubagentJourney())
    body = _request(f"{_EIGHT_SUBAGENT_MARKER} {_EIGHT_CHILD_MARKERS['alpha']}", "read_file")
    read_call = handler._tool_call_payloads(body)[0]
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": [read_call]},
            {
                "role": "tool",
                "tool_call_id": read_call["id"],
                "content": f"1: {_EIGHT_CHILD_PROOFS['alpha']}\n",
            },
        ]
    )
    if failure == "wrong-call":
        body["messages"][-1]["tool_call_id"] = "some-other-call"
    elif failure == "duplicate-result":
        body["messages"].append(body["messages"][-1].copy())
    elif failure == "missing-call":
        body["messages"].pop(1)
    elif failure == "read-error":
        body["messages"][-1]["content"] = f"Error: could not read {_EIGHT_CHILD_PROOFS['alpha']}"
    elif failure == "wrong-file":
        body["messages"][-1]["content"] = _EIGHT_CHILD_PROOFS["beta"]
    else:
        body["messages"][-1]["content"] = (
            "File unchanged since last read; prior content still in context"
        )
    errors = []
    handler._send_error = errors.append
    handler._send_json = lambda _payload: pytest.fail("invalid result produced success")

    handler._handle_eight_subagents(body)

    assert len(errors) == 1
    assert handler.server.eight_subagents.error == errors[0]
    assert handler.server.eight_subagents.arrived["complete"] == set()


def test_parent_cannot_succeed_with_only_one_group_or_missing_child_results():
    handler = _handler()
    for missing in ("group", "child"):
        handler.server = SimpleNamespace(eight_subagents=_EightSubagentJourney())
        body = _request(_EIGHT_SUBAGENT_MARKER, "task_delegate")
        calls = handler._tool_call_payloads(body)
        body["messages"].append({"role": "assistant", "tool_calls": calls})
        for call, children in zip(calls, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
            body["messages"].append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": _parent_report(children),
                }
            )
        if missing == "group":
            body["messages"].pop()
        else:
            body["messages"][-1]["content"] = "subagent epsilon fixture result"
        errors = []
        handler._send_error = errors.append
        handler._send_json = lambda _payload: pytest.fail("incomplete parent produced success")

        handler._handle_eight_subagents(body)

        assert len(errors) == 1
        assert handler.server.eight_subagents.error == errors[0]


def test_barrier_timeout_is_bounded_and_aborts_later_participants():
    journey = _EightSubagentJourney()
    with pytest.raises(ValueError, match="timed out waiting"):
        journey.enter("alpha", "read", timeout=0)
    with pytest.raises(ValueError, match="timed out waiting"):
        journey.enter("epsilon", "read", timeout=0)
    with pytest.raises(ValueError, match="timed out waiting"):
        journey.parent_evidence(timeout=0)
    assert journey.finished == {"read": [], "complete": []}


def test_duplicate_child_aborts_instead_of_counting_as_another_agent():
    journey = _EightSubagentJourney()
    journey.arrived["read"].add("alpha")
    with pytest.raises(ValueError, match="duplicate"):
        journey.enter("alpha", "read", timeout=0)
    assert journey.arrived["read"] == {"alpha"}


def test_parent_requires_observed_child_completions_not_just_claimed_results():
    journey = _EightSubagentJourney()
    with pytest.raises(ValueError, match="without all eight"):
        journey.parent_evidence(timeout=0)


def test_eight_subagent_manifest_requires_both_widths_full_draft_and_exact_history():
    path = Path(__file__).resolve().parents[1] / "e2e/tui_feature_scenarios.json"
    scenario = json.loads(path.read_text())["features"]["next-eight-subagent-progress"]
    assert "renderer" not in scenario
    assert scenario["validation_level"] == "acceptance"
    assert scenario["fake_openai"]["scenario"] == "streaming_subagent_tool"
    assert not any("TASK_DELEGATE" in key for key in scenario["env"])
    assert {item["path"]: item["content"] for item in scenario["prelaunch_files"]} == {
        f"$REPO/eight-{child}.txt": f"{_EIGHT_CHILD_PROOFS[child]}\n"
        for child in _EIGHT_SUBAGENT_ORDER
    }
    turns = scenario["turns"]
    assert {turn["resize"]["width"] for turn in turns if "resize" in turn} == {60, 120}
    assert _EIGHT_SUBAGENT_MARKER in next(turn["send"] for turn in turns if "send" in turn)
    draft_index = next(index for index, turn in enumerate(turns) if "type" in turn)
    draft = turns[draft_index]["type"]
    assert all(draft in turn["expect_all"] for turn in turns[draft_index:])
    assert all("Enter" not in turn.get("keys", []) for turn in turns[draft_index:])
    history = [turn for turn in turns if turn.get("capture") == "history"]
    assert len(history) == 2
    for turn in history:
        assert turn["expect_occurrences"]["● Agent 4 tasks"] == 2
        assert turn["expect_occurrences"][" · Done · 1 tool use"] == 8
        assert any("· Done · 1 tool use" in pattern for pattern in turn["expect_regex"])
        assert turn["expect_occurrences"][scenario["fake_openai"]["response"]] == 1
        assert turn["assert_stable_for"] >= 1
    assertions = scenario["post_assertions"]
    assert {"file_not_contains": [scenario["fake_openai"]["log_file"], draft]} in assertions
    counts = next(
        assertion["file_occurrences"][1]
        for assertion in assertions
        if "file_occurrences" in assertion
    )
    assert counts["eight-journey-error"] == 0
    for child in _EIGHT_SUBAGENT_ORDER:
        for suffix in ("request", "read_file-issued", "read_file-result", "completed"):
            assert counts[f"eight-child-{child}-{suffix}"] == 1
        assert counts[_EIGHT_CHILD_PROOFS[child]] == 1


def _retry_request(*, continuation=False, explicit=False):
    body = _request(fixture._RETRY_PROMPT, "read_file")
    body.update(model="koder-fixture", stream=True)
    if continuation:
        body["messages"].extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        _Handler._function_tool_call(
                            fixture._RETRY_CALL_ID, "read_file", {"path": fixture._RETRY_SAMPLE}
                        )
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": fixture._RETRY_CALL_ID,
                    "content": fixture._RETRY_READ_RESULT,
                },
            ]
        )
    if explicit:
        body["messages"].append({"role": "user", "content": fixture._RETRY_CONTINUE_PROMPT})
    return body


def _retry_hook_payload():
    return {
        "event": "PostToolUse",
        "tool_name": "read_file",
        "tool_input": {"path": fixture._RETRY_SAMPLE},
        "result": fixture._RETRY_READ_RESULT,
    }


def _retry_replay(tmp_path, mode="streaming_tool_retry_429"):
    handler = object.__new__(_Handler)
    handler.scenario = mode
    handler.path = "/v1/chat/completions"
    handler.retry_workspace = tmp_path
    handler.server = SimpleNamespace(retry=fixture._RetryJourney())
    handler.response_text = "RETRY_FINAL"
    handler.stream_delay = 0
    output, events = [], []
    handler._send_sse = lambda chunks, **options: output.append(("sse", chunks, options))
    handler._send_json = lambda value: output.append(("json", value, {}))
    handler._send_error = lambda text, **options: output.append(("error", text, options))
    handler._write_eight_event = lambda marker, **fields: events.append(
        {"marker": marker, **fields}
    )
    return handler, output, events


@pytest.mark.parametrize("mode", fixture._RETRY_SCENARIOS)
def test_retry_state_machine_issues_one_read_one_failure_and_one_final(tmp_path, mode):
    handler, output, events = _retry_replay(tmp_path, mode)
    handler._handle_retry_scenario(_retry_request())
    assert handler.server.retry.phase == "await_result"
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    continuation = _retry_request(continuation=True)
    handler._handle_retry_scenario(continuation)
    assert handler.server.retry.phase == "injected"
    if mode == "streaming_tool_disconnect":
        assert output[-1][2] == {"disconnect": True}
        assert fixture._RETRY_DISCONNECT_PARTIAL in json.dumps(output[-1])
    else:
        assert output[-1][0] == "error"
        assert output[-1][2]["status"] == fixture._RETRY_SCENARIOS[mode]
    resumed = _retry_request(continuation=True, explicit=mode == "streaming_tool_disconnect")
    handler._handle_retry_scenario(resumed)
    assert handler.server.retry.phase == "complete"
    assert fixture._RETRY_RESUMED in json.dumps(output[-1])
    assert "tool_calls" not in json.dumps(output[-1])
    handler._handle_retry_scenario(resumed)
    assert output[-1][0] == "error"
    assert [event["marker"] for event in events] == [
        "retry-tool-issued",
        "retry-tool-verified",
        "retry-failure-injected",
        *(["retry-explicit-continuation"] if mode == "streaming_tool_disconnect" else []),
        "retry-request-verified",
        "retry-final-sent",
        "retry-journey-error",
    ]


@pytest.mark.parametrize("phase", ["fresh", "await_result", "injected", "complete"])
@pytest.mark.parametrize(
    "auxiliary", ["no-tools", "aux-model", "quoted-prompt", "wrong-cwd", "mixed-content"]
)
def test_retry_auxiliary_requests_never_consume_main_state(tmp_path, phase, auxiliary):
    handler, output, events = _retry_replay(tmp_path)
    handler.server.retry.phase = phase
    body = _retry_request(continuation=True)
    if auxiliary == "no-tools":
        body.pop("tools")
    elif auxiliary == "aux-model":
        body["model"] = "koder-retry-auxiliary"
    elif auxiliary == "quoted-prompt":
        body["messages"][0]["content"] = f"Generate a title for: {fixture._RETRY_PROMPT}"
    elif auxiliary == "wrong-cwd":
        body["messages"][0]["content"] = (
            f"Context:\nWorking directory: /not-the-owned-repo\n\nUser request: {fixture._RETRY_PROMPT}"
        )
    else:
        body["messages"][0]["content"] = [
            {"type": "text", "text": fixture._RETRY_PROMPT},
            {"type": "image_url", "image_url": {"url": "synthetic"}},
        ]
    handler._handle_retry_scenario(body)
    assert handler.server.retry.phase == phase
    assert [event["marker"] for event in events] == ["retry-auxiliary"]
    assert "RETRY_FINAL" not in json.dumps(output)
    assert not (tmp_path / fixture._RETRY_TOOL_LOG).exists()


@pytest.mark.parametrize("instructions", [False, True])
@pytest.mark.parametrize("block", [False, True])
def test_retry_main_identity_accepts_only_its_exact_koder_context(tmp_path, instructions, block):
    handler, _output, events = _retry_replay(tmp_path)
    agents = "# Test project\n\nUse deterministic local outputs.\n"
    (tmp_path / "AGENTS.md").write_text(agents)
    prefix = f"Context:\nWorking directory: {tmp_path.resolve()}"
    if instructions:
        prefix += f"\n\nAGENTS.md content:\n{agents}"
    content = f"{prefix}\n\nUser request: {fixture._RETRY_PROMPT}"
    body = _retry_request()
    body["messages"][0]["content"] = [{"type": "text", "text": content}] if block else content
    handler._handle_retry_scenario(body)
    assert [event["marker"] for event in events] == ["retry-tool-issued"]


@pytest.mark.parametrize("instructions", [False, True])
def test_retry_main_identity_accepts_koders_structured_first_turn(tmp_path, instructions):
    handler, _output, events = _retry_replay(tmp_path)
    agents = "# Test project\n\nUse deterministic local outputs.\n"
    (tmp_path / "AGENTS.md").write_text(agents)
    context = f"Context:\nWorking directory: {tmp_path.resolve()}"
    if instructions:
        context += f"\n\nAGENTS.md content:\n{agents}"
    body = _retry_request()
    body["messages"][0]["content"] = [
        {"type": "text", "text": f"{context}\n\n"},
        {"type": "text", "text": fixture._RETRY_PROMPT},
    ]
    handler._handle_retry_scenario(body)
    assert [event["marker"] for event in events] == ["retry-tool-issued"]


@pytest.mark.parametrize("change", ["wrong-cwd", "suffix", "image"])
def test_structured_first_turn_identity_stays_exact(tmp_path, change):
    context = f"Context:\nWorking directory: {tmp_path.resolve()}\n\n"
    task = {"type": "text", "text": fixture._RETRY_PROMPT}
    if change == "wrong-cwd":
        context = "Context:\nWorking directory: /not-the-owned-repo\n\n"
    elif change == "suffix":
        task = {"type": "text", "text": fixture._RETRY_PROMPT + " and more"}
    else:
        task = {"type": "image_url", "image_url": {"url": "synthetic"}}
    content = [{"type": "text", "text": context}, task]
    handler = object.__new__(fixture._Handler)
    handler.retry_workspace = tmp_path
    assert handler._retry_user_intent(content) is None
    assert not fixture._approval_user_intent(content, tmp_path)


@pytest.mark.parametrize("mode", ["streaming_tool_retry_429", "streaming_tool_disconnect"])
@pytest.mark.parametrize("phase", ["await_result", "injected"])
@pytest.mark.parametrize(
    "failure",
    [
        "missing-call",
        "missing-result",
        "duplicate-call",
        "duplicate-result",
        "reordered",
        "wrong-id",
        "wrong-arguments",
        "duplicate-argument",
        "wrong-tool",
        "error-result",
        "extra-tool",
        "duplicate-main",
        "tool-before-main",
    ],
)
def test_retry_bad_history_cannot_inject_or_finish(tmp_path, phase, failure, mode):
    handler, output, events = _retry_replay(tmp_path, mode)
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    if phase == "injected":
        handler._handle_retry_scenario(_retry_request(continuation=True))
    body = _retry_request(
        continuation=True, explicit=mode == "streaming_tool_disconnect" and phase == "injected"
    )
    assistant, result = body["messages"][1:3]
    call = assistant["tool_calls"][0]
    if failure == "missing-call":
        body["messages"].remove(assistant)
    elif failure == "missing-result":
        body["messages"].remove(result)
    elif failure == "duplicate-call":
        assistant["tool_calls"].append(copy.deepcopy(call))
    elif failure == "duplicate-result":
        body["messages"].append(copy.deepcopy(result))
    elif failure == "reordered":
        body["messages"][1:] = [result, assistant]
    elif failure == "wrong-id":
        result["tool_call_id"] = "wrong-id"
    elif failure == "wrong-arguments":
        call["function"]["arguments"] = '{"path": "other.txt"}'
    elif failure == "duplicate-argument":
        call["function"]["arguments"] = '{"path": "wrong", "path": "retry-sample.txt"}'
    elif failure == "wrong-tool":
        call["function"]["name"] = "run_shell"
    elif failure == "error-result":
        result["content"] = "Error: " + fixture._RETRY_READ_RESULT
    elif failure == "extra-tool":
        assistant["tool_calls"].append(
            _Handler._function_tool_call("extra", "read_file", {"path": "other.txt"})
        )
    elif failure == "duplicate-main":
        body["messages"].append(copy.deepcopy(body["messages"][0]))
    else:
        body["messages"] = [assistant, result, body["messages"][0], *body["messages"][3:]]
    handler._handle_retry_scenario(body)
    assert handler.server.retry.phase == "failed"
    assert output[-1][0] == "error"
    markers = [event["marker"] for event in events]
    assert "retry-final-sent" not in markers
    assert markers.count("retry-failure-injected") == (1 if phase == "injected" else 0)


@pytest.mark.parametrize("phase", ["await_result", "injected"])
@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "duplicate",
        "early",
        "future",
        "wrong-result",
        "wrong-path",
        "wrong-event",
        "malformed",
        "oversized",
        "symlink",
    ],
)
def test_retry_requires_fresh_independent_read_execution_proof(tmp_path, phase, failure):
    handler, output, events = _retry_replay(tmp_path)
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    if phase == "injected":
        handler._handle_retry_scenario(_retry_request(continuation=True))
    path = tmp_path / fixture._RETRY_TOOL_LOG
    record = json.loads(path.read_text())
    if failure == "missing":
        path.unlink()
    elif failure == "duplicate":
        fixture._record_retry_read(tmp_path, _retry_hook_payload())
    elif failure == "malformed":
        path.write_text("{invalid")
    elif failure == "oversized":
        path.write_text(" " * (fixture._RETRY_MAX_HOOK + 1))
    elif failure == "symlink":
        target = tmp_path / "other-proof"
        path.rename(target)
        path.symlink_to(target)
    else:
        if failure == "early":
            record["completed_ns"] = handler.server.retry.issued_ns - 1
        elif failure == "future":
            record["completed_ns"] = fixture.time.monotonic_ns() + 10**12
        elif failure == "wrong-result":
            record["result"] = "File unchanged since last read"
        elif failure == "wrong-path":
            record["tool_input"]["path"] = "other.txt"
        else:
            record["event"] = "PreToolUse"
        path.write_text(json.dumps(record) + "\n")
    handler._handle_retry_scenario(_retry_request(continuation=True))
    assert handler.server.retry.phase == "failed"
    assert output[-1][0] == "error"
    assert "retry-final-sent" not in [event["marker"] for event in events]


def test_retry_initial_request_rejects_preexisting_hook_proof(tmp_path):
    handler, output, _events = _retry_replay(tmp_path)
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request())
    assert output[-1][0] == "error"
    assert handler.server.retry.issued_ns == 0


@pytest.mark.parametrize(
    "kind", ["different-tool", "different-path", "different-event", "missing-input"]
)
def test_retry_read_hook_ignores_unrelated_operations(tmp_path, kind):
    payload = _retry_hook_payload()
    if kind == "different-tool":
        payload["tool_name"] = "write_file"
    elif kind == "different-path":
        payload["tool_input"]["path"] = "unrelated.txt"
    elif kind == "different-event":
        payload["event"] = "PreToolUse"
    else:
        payload.pop("tool_input")
    assert not fixture._record_retry_read(tmp_path, payload)
    assert not (tmp_path / fixture._RETRY_TOOL_LOG).exists()


def test_retry_read_hook_retains_bad_results_and_duplicate_executions(tmp_path):
    payload = _retry_hook_payload()
    payload["result"] = "File unchanged since last read"
    assert fixture._record_retry_read(tmp_path, payload)
    assert fixture._record_retry_read(tmp_path, payload)
    records = [
        json.loads(line) for line in (tmp_path / fixture._RETRY_TOOL_LOG).read_text().splitlines()
    ]
    assert len(records) == 2
    assert all(record["result"] == payload["result"] for record in records)
    assert all("call_id" not in record for record in records)


@pytest.mark.parametrize("mode", fixture._RETRY_SCENARIOS)
def test_retry_responses_path_is_explicitly_unsupported_not_chat_disguised_as_responses(
    tmp_path, mode
):
    handler, output, events = _retry_replay(tmp_path, mode)
    handler.path = "/v1/responses"
    handler._handle_retry_scenario({"input": fixture._RETRY_PROMPT, "stream": True})
    assert output == [("error", "retry tool journeys support Chat Completions only", {})]
    assert handler.server.retry.phase == "fresh"
    assert events == []


def test_retry_fixture_has_a_bounded_request_budget_and_deadline():
    journey = fixture._RetryJourney()
    for _ in range(fixture._RETRY_MAX_REQUESTS):
        journey.admit()
    with pytest.raises(ValueError, match="budget"):
        journey.admit()
    journey = fixture._RetryJourney()
    journey.deadline = 0
    with pytest.raises(ValueError, match="budget"):
        journey.admit()


@pytest.mark.parametrize("mode", fixture._RETRY_SCENARIOS)
def test_retry_loopback_wire_injects_actual_status_or_incomplete_sse_and_closes(tmp_path, mode):
    """Stdlib wire test, not an SDK/TUI acceptance or real tool execution."""

    class Handler(_Handler):
        scenario = mode
        retry_workspace = tmp_path
        log_file = tmp_path / "provider.jsonl"
        response_text = "RETRY_FINAL"
        stream_delay = 0

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01))
    worker.start()

    def request(body, *, incomplete=False):
        with closing(
            http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        ) as client:
            client.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(body),
                {"Content-Type": "application/json"},
            )
            response = client.getresponse()
            if incomplete:
                assert response.status == 200
                assert response.getheader("content-type") == "text/event-stream"
                with pytest.raises(http.client.IncompleteRead) as error:
                    response.read()
                data = error.value.partial
                assert len(data) < int(response.getheader("content-length"))
                assert fixture._RETRY_DISCONNECT_PARTIAL.encode() in data
                assert b"[DONE]" not in data and b'"finish_reason": "stop"' not in data
            else:
                data = response.read()
            return response.status, data

    try:
        status, data = request(_retry_request())
        assert status == 200 and data.count(fixture._RETRY_CALL_ID.encode()) == 1
        fixture._record_retry_read(tmp_path, _retry_hook_payload())
        continuation = _retry_request(continuation=True)
        status, data = request(continuation, incomplete=mode == "streaming_tool_disconnect")
        if mode != "streaming_tool_disconnect":
            assert status == fixture._RETRY_SCENARIOS[mode]
            assert json.loads(data)["error"]["message"] == f"fixture transient HTTP {status}"
        resumed = _retry_request(continuation=True, explicit=mode == "streaming_tool_disconnect")
        status, data = request(resumed)
        assert status == 200 and data.count(b"RETRY_FINAL") == 1
        assert data.count(fixture._RETRY_RESUMED.encode()) == 1
        assert b"tool_calls" not in data
        assert request(resumed)[0] == 400
        markers = [
            json.loads(line).get("marker") for line in Handler.log_file.read_text().splitlines()
        ]
        assert markers.count("retry-tool-issued") == 1
        assert markers.count("retry-failure-injected") == 1
        assert markers.count("retry-request-verified") == 1
        assert markers.count("retry-final-sent") == 1
        injected = next(
            json.loads(line)
            for line in Handler.log_file.read_text().splitlines()
            if json.loads(line).get("marker") == "retry-failure-injected"
        )
        assert injected["status"] == (fixture._RETRY_SCENARIOS[mode] or 200)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
    assert not worker.is_alive()
    assert not server._requests and not server._handlers


def test_retry_proof_cannot_change_between_failure_and_resumption(tmp_path):
    handler, output, events = _retry_replay(tmp_path)
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request(continuation=True))
    path = tmp_path / fixture._RETRY_TOOL_LOG
    record = json.loads(path.read_text())
    record["completed_ns"] += 1
    path.write_text(json.dumps(record) + "\n")
    handler._handle_retry_scenario(_retry_request(continuation=True))
    assert output[-1] == ("error", "retry changed the completed read proof", {})
    assert "retry-final-sent" not in [event["marker"] for event in events]


def test_disconnect_requires_explicit_same_session_continuation(tmp_path):
    handler, output, events = _retry_replay(tmp_path, "streaming_tool_disconnect")
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request(continuation=True))
    assert handler.server.retry.phase == "injected"
    assert not any(event["marker"] == "retry-final-sent" for event in events)
    handler._handle_retry_scenario(_retry_request(continuation=True, explicit=True))
    assert handler.server.retry.phase == "complete"
    assert "RETRY_FINAL" in json.dumps(output[-1])
    assert [event["marker"] for event in events].count("retry-explicit-continuation") == 1


def test_disconnect_rejects_automatic_partial_replay(tmp_path):
    handler, output, events = _retry_replay(tmp_path, "streaming_tool_disconnect")
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request(continuation=True))
    handler._handle_retry_scenario(_retry_request(continuation=True))
    assert handler.server.retry.phase == "failed"
    assert output[-1] == (
        "error",
        "disconnect requires explicit user continuation, not automatic replay",
        {},
    )
    markers = [event["marker"] for event in events]
    assert markers.count("retry-unexpected-automatic-request") == 1
    assert "retry-final-sent" not in markers


def test_disconnect_rejects_reconstructed_pair_after_the_new_user_submission(tmp_path):
    handler, output, events = _retry_replay(tmp_path, "streaming_tool_disconnect")
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request(continuation=True))
    body = _retry_request(continuation=True, explicit=True)
    body["messages"] = [body["messages"][0], body["messages"][3], *body["messages"][1:3]]
    handler._handle_retry_scenario(body)
    assert output[-1] == ("error", "completed read must precede explicit continuation", {})
    assert "retry-final-sent" not in [event["marker"] for event in events]


@pytest.mark.parametrize("mode", fixture._RETRY_SCENARIOS)
def test_retry_server_close_joins_an_idle_accepted_connection(mode):
    entered = threading.Event()

    class Handler(_Handler):
        scenario = mode

        def setup(self):
            super().setup()
            entered.set()

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    request, peer = socket.socketpair()
    try:
        server.process_request(request, ("synthetic", 0))
        assert entered.wait(timeout=2)
        assert request.gettimeout() == 10
        server.server_close()
        assert request.fileno() == -1
        assert not server._requests and not server._handlers
    finally:
        peer.close()
        server.server_close()


def _approval_replay(tmp_path, mode="approval_concurrent"):
    handler = object.__new__(_Handler)
    handler.scenario = mode
    handler.path = "/v1/chat/completions"
    handler.approval_workspace = tmp_path
    handler.response_text = "APPROVAL_FINAL"
    handler.server = SimpleNamespace(approval=fixture._ApprovalJourney())
    output, events = [], []
    handler._send_tool_call_stream = lambda body: output.append(
        ("calls", handler._tool_call_payloads(body))
    )
    handler._send_text_stream = lambda body, **kw: output.append(
        ("text", kw.get("content", handler.response_text))
    )
    handler._send_json = lambda body: output.append(("json", body))
    handler._send_error = lambda message, **kw: output.append(("error", message))
    handler._write_eight_event = lambda marker, **kw: events.append({"marker": marker, **kw})
    for name in fixture._APPROVAL_SCENARIOS[mode]:
        (tmp_path / f"approval-{name}.txt").write_bytes(fixture._approval_seed(name))
    body = _request(fixture._APPROVAL_PROMPT, "run_shell")
    body.update(model="koder-fixture", stream=True)
    return handler, body, output, events


def _approval_observe(tmp_path, mode, *, completed=True):
    calls = fixture._approval_calls(mode)
    for call in calls:
        fixture._record_approval_hook(
            tmp_path,
            {
                "event": "PermissionRequest",
                "tool_name": "run_shell",
                "tool_input": json.loads(call["function"]["arguments"]),
                "reason": "controlled reason",
            },
        )
    results = []
    if completed:
        for name, call in zip(fixture._APPROVAL_SCENARIOS[mode], calls, strict=True):
            arguments = json.loads(call["function"]["arguments"])
            if name == "allow":
                with (tmp_path / "approval-allow.txt").open("ab") as handle:
                    handle.write(b"APPROVAL_ALLOW\n")
                result = "ALLOW_OK"
            else:
                fixture._record_approval_hook(
                    tmp_path,
                    {
                        "event": "PermissionDenied",
                        "tool_name": "run_shell",
                        "tool_input": arguments,
                        "reason": "controlled reason",
                    },
                )
                result = "Permission denied for run_shell: controlled reason"
            fixture._record_approval_hook(
                tmp_path,
                {
                    "event": "PostToolUse",
                    "tool_name": "run_shell",
                    "tool_input": arguments,
                    "result": result,
                },
            )
            results.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return [
        {
            "role": "assistant",
            "content": "streaming fixture line 1\nstreaming fixture line 2\n",
            "tool_calls": calls,
        },
        *results,
    ]


@pytest.mark.parametrize("structured", [False, True], ids=["plain", "structured"])
@pytest.mark.parametrize("mode", fixture._APPROVAL_SCENARIOS)
def test_approval_fixture_issues_exact_calls_with_independent_pending_proof(
    tmp_path, mode, structured
):
    handler, body, output, _events = _approval_replay(tmp_path, mode)
    if structured:
        body["messages"][0]["content"] = [
            {"type": "text", "text": f"Context:\nWorking directory: {tmp_path.resolve()}\n\n"},
            {"type": "text", "text": fixture._APPROVAL_PROMPT},
        ]
    handler._handle_approval_scenario(body)
    assert output == [("calls", fixture._approval_calls(mode))]
    _approval_observe(tmp_path, mode, completed=False)
    proof = fixture._approval_evidence(
        tmp_path, mode, (), issued_ns=handler.server.approval.issued_ns
    )
    assert all(item["append_count"] == 0 for item in proof["files"].values())
    assert len(proof["hooks"]) == len(fixture._APPROVAL_SCENARIOS[mode])


@pytest.mark.parametrize("mode", list(fixture._APPROVAL_SCENARIOS)[:-1])
def test_approval_fixture_only_finishes_after_correlated_results_and_exact_effects(tmp_path, mode):
    handler, body, output, events = _approval_replay(tmp_path, mode)
    handler._handle_approval_scenario(body)
    body["messages"] += _approval_observe(tmp_path, mode)
    handler._handle_approval_scenario(body)
    assert output[-1] == ("text", "APPROVAL_FINAL")
    assert [event["marker"] for event in events] == [
        "approval-tool-issued",
        "approval-results-verified",
        "approval-final-sent",
    ]
    handler._handle_approval_scenario(body)
    assert output[-1][0] == "error"
    assert sum(event["marker"] == "approval-final-sent" for event in events) == 1


@pytest.mark.parametrize(
    "failure",
    [
        "duplicate-call",
        "duplicate-result",
        "wrong-result-id",
        "wrong-role",
        "early-result",
        "wrong-argument",
        "extra-argument",
        "duplicate-argument",
        "swapped-results",
        "queued-draft",
        "wrong-result",
        "duplicate-append",
        "denied-mutated",
        "missing-hook",
        "duplicate-hook",
        "old-hook",
        "future-hook",
        "wrong-hook-reason",
        "split-call-group",
        "missing-prelude",
    ],
)
def test_approval_fixture_rejects_false_or_replayed_success(tmp_path, failure):
    handler, body, output, events = _approval_replay(tmp_path)
    handler._handle_approval_scenario(body)
    body["messages"] += _approval_observe(tmp_path, handler.scenario)
    calls = body["messages"][1]["tool_calls"]
    if failure == "duplicate-call":
        calls.append(copy.deepcopy(calls[0]))
    elif failure == "duplicate-result":
        body["messages"].append(copy.deepcopy(body["messages"][2]))
    elif failure == "wrong-result-id":
        body["messages"][2]["tool_call_id"] = "not-issued"
    elif failure == "wrong-role":
        body["messages"][1]["role"] = "system"
    elif failure == "early-result":
        body["messages"][1], body["messages"][2] = body["messages"][2], body["messages"][1]
    elif failure in {"wrong-argument", "extra-argument", "duplicate-argument"}:
        original = calls[0]["function"]["arguments"]
        calls[0]["function"]["arguments"] = (
            '{"command":"not-issued"}'
            if failure == "wrong-argument"
            else (
                original[:-1] + ',"timeout":1}'
                if failure == "extra-argument"
                else original[:-1] + ',"command":"not-issued"}'
            )
        )
    elif failure == "swapped-results":
        body["messages"][2], body["messages"][3] = body["messages"][3], body["messages"][2]
    elif failure == "queued-draft":
        body["messages"][2]["content"] += "\nQueued user input: " + fixture._APPROVAL_DRAFT
    elif failure == "wrong-result":
        body["messages"][3]["content"] = "not ALLOW_OK"
    elif failure == "split-call-group":
        second = body["messages"][1]["tool_calls"].pop()
        body["messages"].insert(3, {"role": "assistant", "tool_calls": [second]})
    elif failure == "missing-prelude":
        body["messages"][1]["content"] = ""
    elif failure in {"duplicate-append", "denied-mutated"}:
        name = "allow" if failure == "duplicate-append" else "deny"
        with (tmp_path / f"approval-{name}.txt").open("ab") as handle:
            handle.write(f"APPROVAL_{name.upper()}\n".encode())
    else:
        path = tmp_path / fixture._APPROVAL_HOOK_LOG
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if failure == "missing-hook":
            records.pop()
        elif failure == "duplicate-hook":
            records.append(copy.deepcopy(records[-1]))
        elif failure == "old-hook":
            records[0]["observed_ns"] = 1
        elif failure == "future-hook":
            records[0]["observed_ns"] = fixture.time.monotonic_ns() + 10**12
        elif failure == "wrong-hook-reason":
            records[2]["reason"] = "different denial"
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
    handler._handle_approval_scenario(body)
    assert output[-1][0] == "error"
    assert handler.server.approval.phase == "failed"
    assert not any(event["marker"] == "approval-final-sent" for event in events)


@pytest.mark.parametrize(
    "auxiliary", ["model", "no-tools", "quoted-intent", "wrong-cwd", "mixed-blocks"]
)
def test_approval_auxiliary_requests_cannot_consume_main_state(tmp_path, auxiliary):
    handler, body, output, _events = _approval_replay(tmp_path)
    if auxiliary == "model":
        body["model"] = "koder-approval-auxiliary"
    elif auxiliary == "no-tools":
        body.pop("tools")
    elif auxiliary == "quoted-intent":
        body["messages"][0]["content"] = "Generate a title for: " + fixture._APPROVAL_PROMPT
    elif auxiliary == "wrong-cwd":
        body["messages"][0]["content"] = (
            "Context:\nWorking directory: /other\n\nUser request: " + fixture._APPROVAL_PROMPT
        )
    else:
        body["messages"][0]["content"] = [
            {"type": "text", "text": fixture._APPROVAL_PROMPT},
            {"type": "image_url", "image_url": {}},
        ]
    handler._handle_approval_scenario(body)
    assert handler.server.approval.phase == "fresh"
    assert output == [("text", "fixture auxiliary")]
    assert not (tmp_path / fixture._APPROVAL_HOOK_LOG).exists()


@pytest.mark.parametrize("mode", fixture._APPROVAL_SCENARIOS)
def test_approval_server_close_joins_an_idle_accepted_connection(mode):
    entered = threading.Event()

    class Handler(_Handler):
        scenario = mode

        def setup(self):
            super().setup()
            entered.set()

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    request, peer = socket.socketpair()
    try:
        server.process_request(request, ("synthetic", 0))
        assert entered.wait(timeout=2)
        assert request.gettimeout() == 10
        server.server_close()
        assert request.fileno() == -1
        assert not server._requests and not server._handlers
    finally:
        peer.close()
        server.server_close()


def test_approval_hangup_never_accepts_a_tool_result_as_success(tmp_path):
    handler, body, output, events = _approval_replay(tmp_path, "approval_hangup")
    handler._handle_approval_scenario(body)
    body["messages"] += _approval_observe(tmp_path, handler.scenario)
    handler._handle_approval_scenario(body)
    assert output[-1][0] == "error"
    assert not any(event["marker"] == "approval-final-sent" for event in events)


def test_approval_hook_retains_duplicate_and_unsuccessful_observations(tmp_path):
    call = fixture._approval_calls("approval_allow_once")[0]
    payload = {
        "event": "PostToolUse",
        "tool_name": "run_shell",
        "tool_input": json.loads(call["function"]["arguments"]),
        "result": "Error: did not complete",
    }
    assert fixture._record_approval_hook(tmp_path, payload)
    assert fixture._record_approval_hook(tmp_path, payload)
    rows = [
        json.loads(line)
        for line in (tmp_path / fixture._APPROVAL_HOOK_LOG).read_text().splitlines()
    ]
    assert len(rows) == 2 and all(row["result"] == payload["result"] for row in rows)


def test_approval_request_and_file_bounds_fail_closed(tmp_path):
    journey = fixture._ApprovalJourney()
    for _ in range(fixture._RETRY_MAX_REQUESTS):
        journey.admit()
    with pytest.raises(ValueError, match="budget"):
        journey.admit()
    path = tmp_path / "large"
    path.write_bytes(b"x" * (fixture._APPROVAL_MAX_PROOF + 1))
    with pytest.raises(ValueError, match="bound"):
        fixture._approval_read(path)
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises(OSError):
        fixture._approval_read(alias)


def _serve_ux_script(tmp_path):
    class Handler(_Handler):
        response_text = "unused"
        log_file = tmp_path / "ux-cache.jsonl"
        scenario = fixture._UX_SCENARIO
        stream_delay = 0.0

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    return server, worker, Handler.log_file


def _stop_ux_script(server, worker):
    server.shutdown()
    server.server_close()
    worker.join(timeout=5)
    assert not worker.is_alive()


def test_ux_cache_script_reports_a_cold_then_a_warm_prompt_cache_over_the_wire(tmp_path):
    from openai import DefaultHttpxClient, OpenAI

    server, worker, log = _serve_ux_script(tmp_path)

    def stream(client, text):
        chunks = list(
            client.chat.completions.create(
                model="fixture",
                messages=[{"role": "user", "content": f"User request: {text}"}],
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        reply = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        return reply, chunks[-1].usage

    try:
        with OpenAI(
            api_key="synthetic",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            timeout=10,
            http_client=DefaultHttpxClient(trust_env=False),
        ) as client:
            cold_reply, cold = stream(client, "first UX_CACHE")
            # A non-stream auxiliary call (e.g. a title) never advances the cache state.
            title = client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "UX_CACHE"}]
            )
            warm_reply, warm = stream(client, "second UX_CACHE")
            _plain_reply, plain = stream(client, "no script")
    finally:
        _stop_ux_script(server, worker)

    assert cold_reply == warm_reply == "UX_CACHE_FINAL prompt cache usage reported."
    assert title.choices[0].message.content == "UX walkthrough session"
    assert title.usage.prompt_tokens_details is None
    for usage, cached in ((cold, 0), (warm, fixture._UX_CACHE_READ_TOKENS)):
        assert (usage.prompt_tokens, usage.completion_tokens) == (1234, 321)
        details = usage.prompt_tokens_details.model_dump()
        assert details["cached_tokens"] == cached
        # The explicit write counter is what keeps cache details known downstream.
        assert details["cache_write_tokens"] == 0
    # Other scripts keep their usage without cache details (unknown, not zero).
    assert plain.prompt_tokens == 1234 and plain.prompt_tokens_details is None
    events = [json.loads(line) for line in log.read_text().splitlines()]
    ux = [event for event in events if event.get("marker") == "ux-request"]
    assert [(event["script"], event.get("cached_tokens")) for event in ux] == [
        ("CACHE", 0),
        ("CACHE", fixture._UX_CACHE_READ_TOKENS),
        ("DEFAULT", None),
    ]


@pytest.mark.asyncio
# LiteLLM's stream chunk check reads Pydantic's deprecated instance attributes
# (litellm_core_utils/model_response_utils.py; third-party, can't fix).
@pytest.mark.filterwarnings(
    "ignore:Accessing the 'model_(computed_)?fields' attribute on the instance"
    ":DeprecationWarning:litellm"
)
async def test_ux_cache_usage_keeps_known_cache_details_through_litellm(tmp_path):
    from dataclasses import replace

    from koder_agent.core.usage_accounting import normalize_chat_usage
    from koder_agent.core.usage_tracker import UsageTracker, format_percent
    from koder_agent.litellm_cost_map import get_litellm

    litellm = get_litellm()
    server, worker, _log = _serve_ux_script(tmp_path)
    tracker = UsageTracker()
    try:
        for text in ("first UX_CACHE", "second UX_CACHE"):
            stream = await litellm.acompletion(
                model="openai/koder-fixture",
                api_base=f"http://127.0.0.1:{server.server_port}/v1",
                api_key="synthetic",
                messages=[{"role": "user", "content": text}],
                stream=True,
                stream_options={"include_usage": True},
            )
            usages = [chunk.usage async for chunk in stream if getattr(chunk, "usage", None)]
            record = normalize_chat_usage(usages[-1])
            assert record.cache_details_known and record.usage_quality == "reported"
            tracker.record_request(
                replace(record, public_model="openai/koder-fixture", operation_kind="main")
            )
    finally:
        _stop_ux_script(server, worker)

    summary = tracker.summary()
    assert (summary.input_total, summary.cache_read_tokens, summary.input_uncached) == (
        2468,
        1024,
        1444,
    )
    assert summary.cache_coverage == 1.0
    assert format_percent(summary.cache_hit_rate) == "41%"


def test_cache_scenario_expectations_follow_the_fixture_usage():
    import re

    from koder_agent.core.usage_tracker import format_percent

    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "e2e" / "tui_feature_scenarios.json").read_text(
            encoding="utf-8"
        )
    )
    scenario = manifest["features"]["usage-cache-hit-rate"]
    assert scenario["fake_openai"]["scenario"] == fixture._UX_SCENARIO
    prompt = fixture._UX_USAGE["prompt_tokens"]
    cold, warm = (
        fixture._ux_usage("CACHE", count)["prompt_tokens_details"]["cached_tokens"]
        for count in (1, 2)
    )
    after_one = format_percent(cold / prompt)
    after_two = format_percent((cold + warm) / (2 * prompt))
    assert (after_one, after_two) == ("0%", "41%")

    first, second, cost, exit_turn = scenario["turns"]
    assert "UX_CACHE" in first["send"] and "UX_CACHE" in second["send"]
    status = " koder-fixture · ~/repo (main) · 1% context · cache {} · default mode"
    for turn, label, other in ((first, after_one, after_two), (second, after_two, after_one)):
        # Each turn anchors the whole status line, with the rate right after context.
        (pattern,) = turn["expect_regex"]
        assert re.search(pattern, f"reply\n{status.format(label)}\n")
        assert not re.search(pattern, f"reply\n{status.format(other)}\n")
    assert second["expect_not"] == [f"cache {after_one}"]
    assert cost["send"] == "/cost"
    # The title request's non-streaming usage reports input without a cache split.
    title = fixture._Handler._chat_completion(SimpleNamespace(response_text=""), {}, "")
    unsplit = title["usage"]["prompt_tokens"]
    assert "prompt_tokens_details" not in title["usage"]
    reads, uncached = cold + warm, 2 * prompt - cold - warm
    for expected in (
        f"cache_hit_rate: {after_two} (cache details known for 2 of 3 requests)",
        f"cache_read_tokens: {reads}",
        "cost: unavailable",
        f"input_uncached_tokens: {uncached} (partial: {unsplit} input tokens unclassified)",
    ):
        assert expected in cost["expect_all"]
    # The per-model split adds up to its input total instead of dropping the title input.
    assert any(
        item.startswith(
            f"openai/koder-fixture: 3 requests · input {2 * prompt + unsplit} (uncached "
            f"{uncached}, cache read {reads}, cache write 0, unclassified {unsplit}) · "
        )
        for item in cost["expect_all"]
    )
    assert exit_turn["keys"] == ["C-d"]
    assert any(f"· {after_two} cached" in pattern for pattern in exit_turn["expect_regex"])
    assert scenario["post_assertions"][0]["file_occurrences"][1] == {
        '"script": "CACHE"': 2,
        f'"cached_tokens": {cold}': 1,
        f'"cached_tokens": {warm}': 1,
    }
