"""Micro-compaction is idempotent: truncated output keeps its bytes when re-written.

Fork and teammate seeds re-write already stored items through ``add_items``, so
truncating an output a second time would change the bytes (and the reported
original length) of history the provider has already cached.
"""

import pytest

from koder_agent.harness.memory.micro_compact import (
    DEFAULT_MAX_RESULT_CHARS,
    TRUNCATION_MARKER,
    MicroCompactConfig,
    micro_compact_messages,
)

ORIGINAL = "".join(chr(ord("a") + index % 26) for index in range(30_000))

SHAPES = [
    pytest.param(
        "output", {"type": "function_call_output", "call_id": "c1"}, id="function_call_output"
    ),
    pytest.param("content", {"role": "tool", "tool_call_id": "tc1"}, id="tool_role"),
]


def _marker(original, truncated):
    return TRUNCATION_MARKER.format(original=original, truncated=truncated)


@pytest.mark.parametrize(("field", "base"), SHAPES)
def test_reapplying_to_its_own_output_returns_identical_bytes(field, base):
    once = micro_compact_messages([{**base, field: ORIGINAL}])
    twice, saved = micro_compact_messages(once, return_savings=True)

    expected = ORIGINAL[:DEFAULT_MAX_RESULT_CHARS] + _marker(30_000, DEFAULT_MAX_RESULT_CHARS)
    assert once[0][field] == expected
    assert twice == once
    assert twice[0] is once[0]
    assert saved == 0


@pytest.mark.parametrize(("field", "base"), SHAPES)
def test_output_just_over_the_cap_is_stable_once_truncated(field, base):
    """The marker makes such output longer than before; that must not re-trigger."""
    once = micro_compact_messages([{**base, field: "q" * (DEFAULT_MAX_RESULT_CHARS + 1)}])

    assert len(once[0][field]) > DEFAULT_MAX_RESULT_CHARS + 1
    assert micro_compact_messages(once) == once


@pytest.mark.parametrize(("field", "base"), SHAPES)
def test_lower_cap_recuts_the_head_and_keeps_the_original_length(field, base):
    stored = micro_compact_messages([{**base, field: ORIGINAL}])
    smaller = MicroCompactConfig(max_result_chars=1_000)

    recut = micro_compact_messages(stored, config=smaller)

    assert recut == micro_compact_messages([{**base, field: ORIGINAL}], config=smaller)
    assert recut[0][field] == ORIGINAL[:1_000] + _marker(30_000, 1_000)


@pytest.mark.parametrize(
    "text",
    [
        "z" * 25_000 + _marker(99_999, 123),
        "m" * 100 + _marker(30_000, 100) + "n" * 25_000,
    ],
    ids=["count_does_not_match_head", "marker_not_at_end"],
)
def test_marker_text_that_does_not_describe_the_output_is_ordinary_content(text):
    [item] = micro_compact_messages([{"role": "tool", "content": text}])

    assert item["content"] == text[:DEFAULT_MAX_RESULT_CHARS] + _marker(
        len(text), DEFAULT_MAX_RESULT_CHARS
    )


def test_marker_with_an_overlong_count_does_not_abort_compaction():
    """Session persistence falls back to untruncated items if compaction raises."""
    head = "h" * 25_000
    marked = head + _marker("9" * 5_000, len(head))

    [item] = micro_compact_messages([{"role": "tool", "content": marked}])

    assert item["content"] == head[:DEFAULT_MAX_RESULT_CHARS] + _marker(
        "9" * 5_000, DEFAULT_MAX_RESULT_CHARS
    )
