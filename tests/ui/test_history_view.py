from koder_agent.ui.contracts import SectionKind
from koder_agent.ui.history_view import project_session_history


def test_restore_excludes_instructions_binary_payloads_and_does_not_invent_progress():
    items = [
        {"role": "system", "content": "private system instructions"},
        {"role": "developer", "content": "private developer instructions"},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "question 中文"},
                {"type": "input_image", "image_url": "data:image/png;base64,PRIVATE"},
            ],
        },
        {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
    ]
    result = project_session_history(items)
    assert [entry.kind for entry in result.entries] == [SectionKind.USER, SectionKind.ASSISTANT]
    assert "question 中文" in result.entries[0].text
    assert "attachment" in result.entries[0].text
    assert "PRIVATE" not in repr(result)
    assert "private" not in repr(result)


def test_restore_correlates_by_call_id_and_labels_unfinished_calls_interrupted():
    result = project_session_history(
        [
            {
                "type": "function_call",
                "name": "run_shell",
                "call_id": "a",
                "arguments": '{"command":"true"}',
            },
            {
                "type": "function_call",
                "name": "read_file",
                "call_id": "b",
                "arguments": '{"path":"x"}',
            },
            {"type": "function_call_output", "call_id": "b", "output": "content"},
            {"type": "function_call_output", "call_id": "unknown", "output": "uncorrelated"},
        ]
    )
    first, second, unknown = result.entries
    assert first.status == "interrupted"
    assert first.text == ""
    assert second.source_id == "b" and second.text == "content"
    assert unknown.status == "unknown"


def test_history_projection_is_bounded_and_original_session_items_are_unchanged():
    items = [{"role": "user", "content": f"entry {index}"} for index in range(100)]
    result = project_session_history(items, max_entries=4, max_chars=30)
    assert 0 < len(result.entries) < 4
    assert result.omitted == 100 - len(result.entries)
    assert sum(len(entry.text) for entry in result.entries) <= 30
    assert result.entries[-1].text == "entry 99"
    assert len(items) == 100 and items[0]["content"] == "entry 0"


def test_restore_labels_recovered_interrupted_pair_interrupted_not_completed():
    from koder_agent.core.tool_interruption import INTERRUPTED_TOOL_OUTPUT

    result = project_session_history(
        [
            {"role": "user", "content": "run it"},
            {
                "type": "function_call",
                "name": "run_shell",
                "call_id": "k",
                "arguments": '{"command":"sh tool.sh"}',
            },
            {"type": "function_call_output", "call_id": "k", "output": INTERRUPTED_TOOL_OUTPUT},
        ]
    )
    user, tool = result.entries
    assert user.kind is SectionKind.USER
    assert tool.kind is SectionKind.TOOL and tool.source_id == "k"
    assert tool.status == "interrupted"
    assert tool.name == "run_shell" and tool.inputs == {"command": "sh tool.sh"}
    assert "not re-executed" in tool.text
