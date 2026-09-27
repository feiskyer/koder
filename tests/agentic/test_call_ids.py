"""Tool call IDs stay unique across a session (openai-agents dedupes by call_id)."""

from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
)

from koder_agent.agentic.call_ids import CallIdDisambiguator, seen_call_ids


def _call(call_id: str, item_id: str = "fc_1") -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        type="function_call", id=item_id, call_id=call_id, name="run_shell", arguments="{}"
    )


def _history(*call_ids: str) -> list[dict]:
    items: list[dict] = [{"role": "user", "content": "hi"}]
    for call_id in call_ids:
        items.append(
            {"type": "function_call", "call_id": call_id, "name": "run_shell", "arguments": "{}"}
        )
        items.append({"type": "function_call_output", "call_id": call_id, "output": "ok"})
    return items


def _response(*items) -> Response:
    return Response(
        id="resp_1",
        created_at=0,
        model="m",
        object="response",
        output=list(items),
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )


def test_seen_call_ids_reads_history_calls_and_outputs():
    assert seen_call_ids(_history("c_1", "c_2")) == {"c_1", "c_2"}
    assert seen_call_ids("plain string input") == set()


def test_fresh_ids_are_left_alone():
    fixer = CallIdDisambiguator(seen_call_ids(_history("c_1")))
    call = _call("c_2")
    assert fixer.rewrite_item(call, key=0) is call


def test_reused_id_gets_a_unique_replacement():
    fixer = CallIdDisambiguator(seen_call_ids(_history("c_s1")))
    renamed = fixer.rewrite_item(_call("c_s1"), key=0)
    assert renamed.call_id != "c_s1"
    assert renamed.call_id.startswith("c_s1")
    # The same logical call keeps the same replacement.
    assert fixer.rewrite_item(_call("c_s1"), key=0).call_id == renamed.call_id


def test_duplicates_inside_one_response_are_split():
    fixer = CallIdDisambiguator(set())
    first = fixer.rewrite_item(_call("call_0", "fc_a"), key=0)
    second = fixer.rewrite_item(_call("call_0", "fc_b"), key=1)
    assert first.call_id == "call_0"
    assert second.call_id not in {"call_0"}


def test_stream_events_are_rewritten_consistently():
    fixer = CallIdDisambiguator(seen_call_ids(_history("c_s1")))
    added = ResponseOutputItemAddedEvent(
        type="response.output_item.added", item=_call("c_s1"), output_index=1, sequence_number=1
    )
    done = ResponseOutputItemDoneEvent(
        type="response.output_item.done", item=_call("c_s1"), output_index=1, sequence_number=2
    )
    message = ResponseOutputMessage(
        type="message",
        id="msg_1",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text="hi", annotations=[])],
    )
    completed = ResponseCompletedEvent(
        type="response.completed",
        response=_response(message, _call("c_s1")),
        sequence_number=3,
    )
    new_added = fixer.rewrite_event(added)
    new_done = fixer.rewrite_event(done)
    new_completed = fixer.rewrite_event(completed)
    replacement = new_added.item.call_id
    assert replacement != "c_s1"
    assert new_done.item.call_id == replacement
    assert new_completed.response.output[1].call_id == replacement
    assert new_completed.response.output[0] is message


def test_model_response_output_is_rewritten():
    fixer = CallIdDisambiguator(seen_call_ids(_history("c_s1")))
    output = fixer.rewrite_output([_call("c_s1"), _call("c_new", "fc_2")])
    assert output[0].call_id != "c_s1"
    assert output[1].call_id == "c_new"
