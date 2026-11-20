from koder_agent.web.protocol import clip, clip_inputs, decode, encode


def test_a_message_is_one_line_whatever_its_text_contains():
    line = encode({"type": "block", "text": "first\nsecond\u2028third", "n": 1})

    assert line.endswith(b"\n") and line.count(b"\n") == 1
    assert decode(line) == {"type": "block", "text": "first\nsecond\u2028third", "n": 1}


def test_lines_that_are_not_typed_objects_are_dropped():
    assert decode(b"not json") is None
    assert decode(b"[1, 2]") is None
    assert decode(b'{"text": "no type"}') is None
    assert decode(b'{"type": 3}') is None
    assert decode(b"\xff\xfe") is None


def test_unserializable_values_do_not_break_the_stream():
    assert decode(encode({"type": "status", "path": object}))["type"] == "status"


def test_clip_reports_whether_text_was_cut():
    assert clip("short", 10) == ("short", False)
    assert clip("x" * 12, 10) == ("x" * 10, True)


def test_oversized_tool_arguments_are_shortened_not_removed():
    clipped = clip_inputs({"path": "a.txt", "content": "y" * 50, "nested": [{"v": "z" * 50}]}, 20)

    assert clipped["path"] == "a.txt"
    assert clipped["content"].startswith("y" * 20) and "30 more characters" in clipped["content"]
    assert "30 more characters" in clipped["nested"][0]["v"]
