from koder_agent.core.tool_interruption import INTERRUPTED_TOOL_OUTPUT
from koder_agent.web.history import display_user_text, project_history, queued_inputs

_STEER = (
    "a\nb\nExit code: 0\n\n[Queued user input]\n"
    "The user submitted the following input while this tool was running. "
    "Treat it as additional user instruction now that the tool result is available.\n"
    "1. also check foo\nand bar\n2. then stop"
)


def _kinds(blocks):
    return [block["kind"] for block in blocks]


def test_messages_tools_and_reasoning_become_blocks_in_order():
    items = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look at this"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ],
        },
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "run_shell",
            "arguments": '{"command": "ls"}',
        },
        {"type": "function_call_output", "call_id": "c1", "output": "a\nb\nExit code: 0"},
        {"role": "assistant", "content": [{"type": "output_text", "text": "done"}]},
    ]

    blocks, omitted = project_history(items)

    assert omitted == 0
    assert _kinds(blocks) == ["user", "reasoning", "tool", "assistant"]
    assert blocks[0] == {
        "id": "h0",
        "kind": "user",
        "text": "look at this",
        "images": 1,
        "steer": False,
    }
    tool = blocks[2]
    assert (tool["name"], tool["status"], tool["call_id"]) == ("run_shell", "completed", "c1")
    assert tool["inputs"] == {"command": "ls"} and tool["output"] == "a\nb\nExit code: 0"
    assert blocks[3]["text"] == "done"


def test_a_call_without_a_result_is_shown_interrupted_never_completed():
    items = [
        {"type": "function_call", "call_id": "c1", "name": "edit_file", "arguments": "{}"},
        {"type": "function_call", "call_id": "c2", "name": "run_shell", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c2", "output": INTERRUPTED_TOOL_OUTPUT},
    ]

    blocks, _ = project_history(items)

    assert [block["status"] for block in blocks] == ["interrupted", "interrupted"]


def test_steer_messages_leave_the_tool_output_and_appear_as_user_input():
    assert queued_inputs(_STEER) == ["also check foo\nand bar", "then stop"]
    items = [
        {"type": "function_call", "call_id": "c1", "name": "run_shell", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": _STEER},
    ]

    blocks, _ = project_history(items)

    assert blocks[0]["output"] == "a\nb\nExit code: 0"
    assert [(block["text"], block["steer"]) for block in blocks[1:]] == [
        ("also check foo\nand bar", True),
        ("then stop", True),
    ]


def test_mention_bodies_and_runtime_markers_are_not_shown_as_typed_text():
    expanded = '<file path="a.txt">\nsecret body\n</file>\n\nUser request: explain @a.txt'
    assert display_user_text(expanded) == "explain @a.txt"
    assert display_user_text("User request: literally this") == "User request: literally this"
    items = [
        {"role": "user", "content": expanded},
        {"role": "user", "content": "[Goal continuation]\n\nkeep going"},
        {
            "role": "assistant",
            "content": "[Synthetic interruption marker] The previous assistant turn was interrupted",
        },
    ]

    blocks, _ = project_history(items)

    assert blocks[0]["text"] == "explain @a.txt"
    assert (blocks[1]["kind"], blocks[1]["text"]) == ("notice", "[Goal continuation]")
    assert (blocks[2]["kind"], blocks[2]["level"]) == ("notice", "warning")


def test_malformed_items_are_skipped_and_unparsable_arguments_are_kept_as_text():
    items = [
        "not an item",
        {"type": "function_call", "call_id": "c1", "name": "x", "arguments": "{broken"},
        {"type": "function_call_output", "call_id": "unknown", "output": "orphan"},
        {"role": "assistant", "content": []},
    ]

    blocks, _ = project_history(items)

    assert blocks[0]["inputs"] == {"arguments": "{broken"}
    assert (blocks[1]["status"], blocks[1]["output"]) == ("unknown", "orphan")
    assert len(blocks) == 2


def test_only_the_newest_blocks_within_the_budget_are_returned():
    items = [{"role": "user", "content": f"message {index}"} for index in range(10)]

    blocks, omitted = project_history(items, max_blocks=3)
    assert [block["text"] for block in blocks] == ["message 7", "message 8", "message 9"]
    assert omitted == 7

    blocks, omitted = project_history(items, max_chars=20)
    assert [block["text"] for block in blocks] == ["message 8", "message 9"]
    assert omitted == 8
