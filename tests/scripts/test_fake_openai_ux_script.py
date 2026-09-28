"""The streaming UX walkthrough scripts must be deterministic and wire-real."""

from __future__ import annotations

import json
import threading

import pytest

from scripts import fake_openai_chat_server as fixture
from scripts.fake_openai_chat_server import (
    _UX_MD,
    _UX_SCENARIO,
    _ux_plan,
    _ux_script,
    _ux_tool_rounds,
    _ux_user_text,
)


def test_ux_script_is_an_accepted_fixture_scenario():
    assert _UX_SCENARIO == "ux_script"
    assert _UX_SCENARIO in fixture._SCENARIOS


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Please run UX_EDIT2 now", "EDIT2"),
        ("Please run UX_EDIT now", "EDIT"),
        ("UX_MD", "MD"),
        ("UX_READ", "READ"),
        ("UX_FAIL", "FAIL"),
        ("UX_SHELL", "SHELL"),
        ("UX_SESSION", "SESSION"),
        ("UX_AGENT", "AGENT"),
        ("UX_SLOW", "SLOW"),
        ("UX_RETRY", "RETRY"),
        ("UX_ALWAYS429", "ALWAYS429"),
        ("UX_TODO", "TODO"),
        ("UX_STEER", "STEER"),
        ("UX_STEERMCP", "STEERMCP"),
        ("Read sample.txt. UX_CHILD_ALPHA", "CHILD:alpha"),
        ("Read sample.txt. UX_CHILD_BETA", "CHILD:beta"),
        # Bare research keywords never trigger a script: only explicit tokens do.
        ("MD READ FAIL please", None),
        ("QUEUED_FOLLOW_UP", None),
    ],
)
def test_ux_script_dispatches_only_on_explicit_tokens(text, expected):
    assert _ux_script(text) == expected


def test_ux_user_text_strips_context_framing_and_joins_blocks():
    framed = "Context:\nWorking directory: /x\n\nAGENTS.md content:\nUX_MD\n\nUser request: hi"
    messages = [
        {"role": "system", "content": "UX_SLOW"},
        {"role": "user", "content": "UX_READ"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": framed},
    ]
    assert _ux_user_text(messages) == "hi"
    blocks = [{"role": "user", "content": [{"type": "text", "text": "UX_FAIL"}]}]
    assert _ux_user_text(blocks) == "UX_FAIL"
    structured = [
        {
            "type": "text",
            "text": "Context:\nWorking directory: /x\n\nAGENTS.md content:\nUX_MD\n\n",
        },
        {"type": "text", "text": "[Relevant memories from previous sessions]\n\nUX_SLOW\n\n"},
        {"type": "text", "text": "hi"},
    ]
    assert _ux_user_text([{"role": "user", "content": structured}]) == "hi"
    assert _ux_user_text(None) == ""


def test_ux_tool_rounds_count_only_after_the_latest_user_request():
    call = {"id": "c", "type": "function", "function": {"name": "x", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": "r"},
        {"role": "user", "content": "b"},
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": "r"},
        {"role": "assistant", "tool_calls": [call]},
    ]
    assert _ux_tool_rounds(messages) == 2
    assert _ux_tool_rounds([]) == 0


def _tool_names(plan):
    return [call["function"]["name"] for call in plan["tools"]]


def test_read_script_walks_three_tool_rounds_then_finishes():
    assert _tool_names(_ux_plan("READ", 0, 0)) == ["read_file"]
    assert _tool_names(_ux_plan("READ", 1, 0)) == ["grep_search", "glob_search"]
    assert _tool_names(_ux_plan("READ", 2, 0)) == ["run_shell"]
    assert _ux_plan("READ", 3, 0)["text"].startswith("UX_READ_FINAL")


@pytest.mark.parametrize(
    ("script", "names"),
    [
        ("FAIL", ["read_file", "run_shell"]),
        ("SHELL", ["run_shell"]),
        ("SESSION", ["run_shell"]),
        ("EDIT", ["edit_file"]),
        ("AGENT", ["task_delegate"]),
        ("CHILD:alpha", ["read_file"]),
        ("STEER", ["sleep_tool"]),
        ("STEERMCP", ["mcp__steerfix__startup_echo"]),
    ],
)
def test_tool_scripts_issue_calls_once_then_answer(script, names):
    assert _tool_names(_ux_plan(script, 0, 0)) == names
    assert "text" in _ux_plan(script, 1, 0)


def test_edit_without_read_targets_sample_and_edit2_reads_first():
    edit = json.loads(_ux_plan("EDIT", 0, 0)["tools"][0]["function"]["arguments"])
    assert edit == {
        "path": "sample.txt",
        "old_string": "line 3",
        "new_string": "line THREE (edited)",
    }
    assert _tool_names(_ux_plan("EDIT2", 0, 0)) == ["read_file"]
    assert _tool_names(_ux_plan("EDIT2", 1, 0)) == ["edit_file"]
    assert "text" in _ux_plan("EDIT2", 2, 0)


def test_todo_script_creates_then_advances_the_plan_then_answers():
    first, second = _ux_plan("TODO", 0, 0), _ux_plan("TODO", 1, 0)
    for plan in (first, second):
        assert [call["function"]["name"] for call in plan["tools"]] == ["todo_write"]
    statuses = [
        [todo["status"] for todo in json.loads(plan["tools"][0]["function"]["arguments"])["todos"]]
        for plan in (first, second)
    ]
    assert statuses == [
        ["in_progress", "pending", "pending"],
        ["completed", "in_progress", "pending"],
    ]
    assert "UX_TODO_FINAL" in _ux_plan("TODO", 2, 0)["text"]


def test_agent_script_delegates_two_marked_children():
    arguments = json.loads(_ux_plan("AGENT", 0, 0)["tools"][0]["function"]["arguments"])
    prompts = [task["prompt"] for task in arguments["tasks"]]
    assert [_ux_script(prompt) for prompt in prompts] == ["CHILD:alpha", "CHILD:beta"]


def test_retry_script_fails_twice_then_succeeds_and_always429_never_does():
    assert [_ux_plan("RETRY", 0, count).get("error") for count in (1, 2, 3, 4)] == [
        429,
        503,
        None,
        429,
    ]
    assert _ux_plan("RETRY", 0, 3)["text"].startswith("UX_RETRY_FINAL")
    assert _ux_plan("ALWAYS429", 0, 0)["error"] == 429


def test_text_scripts_are_chunked_with_their_own_pacing():
    md = _ux_plan("MD", 0, 0)
    assert md["text"] == _UX_MD and md["piece"] == 5
    slow = _ux_plan("SLOW", 0, 0)
    assert slow["delay"] >= 0.1 and slow["text"].count("\n") > 40
    assert _ux_plan(None, 0, 0)["text"].startswith("UX_DEFAULT_REPLY")


def _serve(tmp_path):
    class Handler(fixture._Handler):
        response_text = "unused"
        log_file = tmp_path / "ux.jsonl"
        scenario = _UX_SCENARIO
        stream_delay = 0.0

    server = fixture._ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    return server, worker, Handler.log_file


def _stop(server, worker):
    server.shutdown()
    server.server_close()
    worker.join(timeout=5)
    assert not worker.is_alive()


def _client(server):
    from openai import DefaultHttpxClient, OpenAI

    return OpenAI(
        api_key="synthetic",
        base_url=f"http://127.0.0.1:{server.server_port}/v1",
        max_retries=0,
        timeout=10,
        http_client=DefaultHttpxClient(trust_env=False),
    )


def test_markdown_script_streams_in_many_chunks_with_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(fixture, "_UX_MD", "# Title\n\nshort UX_MD body\n")
    server, worker, log = _serve(tmp_path)
    try:
        with _client(server) as client:
            stream = client.chat.completions.create(
                model="fixture",
                messages=[{"role": "user", "content": "User request: UX_MD"}],
                stream=True,
                stream_options={"include_usage": True},
            )
            chunks = list(stream)
    finally:
        _stop(server, worker)
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "# Title\n\nshort UX_MD body\n"
    assert sum(1 for c in chunks if c.choices and c.choices[0].delta.content) > 3
    assert chunks[-1].usage.completion_tokens == 321
    events = [json.loads(line) for line in log.read_text().splitlines()]
    ux = [event for event in events if event.get("marker") == "ux-request"]
    assert ux == [
        {"marker": "ux-request", "outcome": "text", "rounds": 0, "script": "MD", "user": "UX_MD"}
    ]


def test_tool_script_streams_real_tool_call_deltas(tmp_path):
    server, worker, _log = _serve(tmp_path)
    try:
        with _client(server) as client:
            chunks = list(
                client.chat.completions.create(
                    model="fixture",
                    messages=[{"role": "user", "content": "UX_FAIL"}],
                    stream=True,
                )
            )
    finally:
        _stop(server, worker)
    names = [
        call.function.name
        for chunk in chunks
        if chunk.choices
        for call in chunk.choices[0].delta.tool_calls or []
        if call.function and call.function.name
    ]
    assert names == ["read_file", "run_shell"]
    assert chunks[-2].choices[0].finish_reason == "tool_calls"


def test_retry_errors_carry_status_and_retry_after_and_titles_do_not_consume(tmp_path):
    import openai

    server, worker, _log = _serve(tmp_path)
    try:
        with _client(server) as client:
            title = client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "UX_RETRY"}]
            )
            assert title.choices[0].message.content == "UX walkthrough session"
            statuses = []
            for _ in range(2):
                with pytest.raises(openai.APIStatusError) as caught:
                    list(
                        client.chat.completions.create(
                            model="fixture",
                            messages=[{"role": "user", "content": "UX_RETRY"}],
                            stream=True,
                        )
                    )
                statuses.append(
                    (caught.value.status_code, caught.value.response.headers.get("retry-after"))
                )
            final = list(
                client.chat.completions.create(
                    model="fixture",
                    messages=[{"role": "user", "content": "UX_RETRY"}],
                    stream=True,
                )
            )
    finally:
        _stop(server, worker)
    assert statuses == [(429, "2"), (503, "2")]
    text = "".join(c.choices[0].delta.content or "" for c in final if c.choices)
    assert text.startswith("UX_RETRY_FINAL")


def test_steer_scripts_call_one_slow_tool_long_enough_to_type_a_steer():
    for script in ("STEER", "STEERMCP"):
        [call] = _ux_plan(script, 0, 0)["tools"]
        arguments = json.loads(call["function"]["arguments"])
        assert max(arguments.values()) >= 5
        assert _ux_plan(script, 1, 0)["text"].startswith(f"UX_{script}_FINAL")


def test_ux_tool_tail_reads_only_tool_results_after_the_latest_request():
    messages = [
        {"role": "user", "content": "old"},
        {"role": "tool", "tool_call_id": "a", "content": "OLD_RESULT"},
        {"role": "user", "content": "new"},
        {"role": "assistant", "content": "calling"},
        {"role": "tool", "tool_call_id": "b", "content": "NEW_RESULT"},
    ]
    assert fixture._ux_tool_tail(messages) == "NEW_RESULT"
    assert fixture._ux_tool_tail(messages[:3]) == ""
    assert fixture._ux_tool_tail(None) == ""
    assert fixture._ux_tool_tail([{"role": "tool", "content": "x" * 900}], limit=10) == "x" * 10


@pytest.mark.parametrize(
    ("tool_output", "suffix"),
    [
        ("Slept.\n\n[Queued user input]\nThe user submitted...\n1. STEER_X", " steer seen"),
        ("Slept for 6 seconds.", " no steer"),
    ],
)
def test_steer_final_reports_whether_the_tool_result_carried_the_steer(
    tmp_path, tool_output, suffix
):
    call = {"id": "c_steer", "type": "function", "function": {"name": "sleep_tool"}}
    call["function"]["arguments"] = "{}"
    messages = [
        {"role": "user", "content": "Wait on a slow tool UX_STEER"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c_steer", "content": tool_output},
    ]
    server, worker, log = _serve(tmp_path)
    try:
        with _client(server) as client:
            chunks = list(
                client.chat.completions.create(model="fixture", messages=messages, stream=True)
            )
    finally:
        _stop(server, worker)
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "UX_STEER_FINAL tool finished." + suffix
    [event] = [
        json.loads(line)
        for line in log.read_text().splitlines()
        if json.loads(line).get("marker") == "ux-request"
    ]
    assert event["rounds"] == 1 and event["script"] == "STEER"
    assert event["tool_tail"] == tool_output


def test_session_script_runs_one_explainable_make_segment():
    call = _ux_plan("SESSION", 0, 0)["tools"][0]["function"]
    assert json.loads(call["arguments"]) == {"command": "make -s -f session.mk"}
    assert _ux_plan("SESSION", 1, 0)["text"].startswith("UX_SESSION_FINAL")


def test_subagent_approval_scripts_delegate_one_marked_child():
    """§13.3: SUBAPPROVE/SUBCANCEL delegate to a child whose shell calls need approval."""
    for script, child, label in (
        ("SUBAPPROVE", "CHILD:writer", "Write the child file"),
        ("SUBCANCEL", "CHILD:canceler", "Cancel-test child"),
    ):
        assert _ux_script(f"please UX_{script}") == script
        call = _ux_plan(script, 0, 0)["tools"][0]["function"]
        assert call["name"] == "task_delegate"
        (task,) = json.loads(call["arguments"])["tasks"]
        assert task["description"] == label
        assert _ux_script(task["prompt"]) == child
        assert _ux_plan(script, 1, 0)["text"].startswith(f"UX_{script}_FINAL")


def test_approval_children_issue_their_shell_calls_then_answer():
    commands = [
        json.loads(_ux_plan("CHILD:writer", rounds, 0)["tools"][0]["function"]["arguments"])
        for rounds in (0, 1)
    ]
    assert [c["command"] for c in commands] == [
        "printf 'CHILD_RUN_ONE\\n' >> child-approval.txt",
        "printf 'CHILD_RUN_TWO\\n' >> child-approval.txt",
    ]
    assert _ux_plan("CHILD:writer", 2, 0)["text"].startswith("UX_CHILD_WRITER_DONE")
    cancel = _ux_plan("CHILD:canceler", 0, 0)["tools"][0]["function"]
    assert json.loads(cancel["arguments"]) == {
        "command": "printf 'CANCEL_RUN\\n' >> child-cancel.txt"
    }


def test_approval_children_answer_non_streamed_requests_with_tool_calls(tmp_path):
    server, worker, log = _serve(tmp_path)
    try:
        with _client(server) as client:
            reply = client.chat.completions.create(
                model="fixture",
                messages=[{"role": "user", "content": "Run the shell steps. UX_CHILD_WRITER"}],
            )
            title = client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "UX_SUBAPPROVE"}]
            )
    finally:
        _stop(server, worker)
    (call,) = reply.choices[0].message.tool_calls
    assert call.function.name == "run_shell"
    assert reply.choices[0].finish_reason == "tool_calls"
    # Other non-streamed calls (titles) still never consume script state.
    assert title.choices[0].message.content == "UX walkthrough session"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["script"] for e in events if e.get("marker") == "ux-request"] == ["CHILD:writer"]
