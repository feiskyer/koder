"""Reject prefilled text masquerading as an unaccepted suggestion."""

import pytest
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document

from koder_agent.core.auto_suggest import KoderAutoSuggest
from scripts import tmux_feature_scenarios as scenarios
from tests.scripts.test_tui_precision import terminal  # noqa: F401 -- shared virtual terminal

GHOST = "Run the tests"


def input_frame(buffer, suggest):
    ghost = suggest.get_suggestion(buffer, buffer.document)
    text = buffer.text + (ghost.text if ghost is not None else "")
    return f"› {text}\n Model: synthetic\n"


@pytest.mark.parametrize("prefilled_cursor", [None, 0, 5, len(GHOST)])
def test_pre_right_probe_rejects_premature_buffer_insertion(request, prefilled_cursor):
    state = request.getfixturevalue("terminal")
    manifest = scenarios._load_manifest(scenarios.DEFAULT_MANIFEST)
    turns = manifest["features"]["next-prompt-suggestion"]["turns"]
    right = next(index for index, turn in enumerate(turns) if turn.get("keys") == ["Right"])
    probe = turns[right - 1]
    assert probe.get("raw_hex") == "01 1b 5b 33 7e", (
        "a visual ghost alone does not prove an empty buffer"
    )
    assert probe.get("assert_stable_for", 0) >= 0.5

    prefilled = prefilled_cursor is not None
    buffer = Buffer(
        document=Document(GHOST if prefilled else "", cursor_position=prefilled_cursor or 0)
    )
    suggest = KoderAutoSuggest()
    if not prefilled:
        suggest.set_speculative_suggestion(GHOST)
    # Both states pass the old plain-text observation. The erroneous state has
    # real text (at any cursor position), no ghost, and a no-op Right key.
    state.frame = input_frame(buffer, suggest)
    assert state.wait(turns[right - 2])[0]

    # Ctrl+A then forward Delete is a no-op on an empty real buffer, but
    # removes the first real character regardless of the starting cursor.
    buffer.cursor_position = 0
    removed = buffer.delete()
    state.frame = input_frame(buffer, suggest)
    passed, _capture = state.wait(probe)
    assert passed is (not prefilled)
    if not prefilled:
        assert removed == ""
        assert buffer.text == ""
        assert suggest.get_speculative_suggestion() == GHOST
    else:
        assert removed == "R"
        assert buffer.text == "un the tests"
