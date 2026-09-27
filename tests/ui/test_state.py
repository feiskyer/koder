"""Presentation state must not become a second execution or permission service."""

from dataclasses import replace

import pytest

from koder_agent.ui.contracts import (
    ApplyResult,
    InputMode,
    SectionAppend,
    SectionKey,
    SectionKind,
    SectionPhase,
    SectionSeal,
    SectionSnapshot,
    StateConflictError,
    UIOwner,
)
from koder_agent.ui.state import PresentationState


@pytest.fixture
def owner():
    return UIOwner(session_id="session-a", epoch="ui-a")


@pytest.fixture
def state(owner):
    return PresentationState(owner)


def snapshot(owner, text="Hello", revision=0, phase=SectionPhase.LIVE):
    return SectionSnapshot(
        owner=owner,
        key=SectionKey("turn-a", "answer"),
        revision=revision,
        kind=SectionKind.ASSISTANT,
        text=text,
        phase=phase,
    )


def test_snapshot_append_seal_and_commit_are_distinct(state, owner):
    initial = snapshot(owner)
    assert state.apply(initial) is ApplyResult.APPLIED
    assert state.pending_commits() == []
    event = SectionAppend(owner, initial.key, 0, 1, " world")
    assert state.apply(event) is ApplyResult.APPLIED
    assert state.apply(event) is ApplyResult.DUPLICATE
    assert state.section(initial.key).text == "Hello world"
    seal = SectionSeal(owner, initial.key, 2, SectionPhase.COMPLETE)
    assert state.apply(seal) is ApplyResult.APPLIED
    assert state.apply(seal) is ApplyResult.DUPLICATE
    pending = state.pending_commits()
    assert len(pending) == 1
    assert pending[0].text == "Hello world"
    assert state.mark_committed(initial.key, 2) is True
    assert state.mark_committed(initial.key, 2) is False
    assert state.pending_commits() == []


def test_late_owner_and_retired_state_cannot_change_sections(state, owner):
    foreign = snapshot(UIOwner("session-a", "old-epoch"))
    assert state.apply(foreign) is ApplyResult.FOREIGN_OWNER
    assert state.sections == ()
    state.retire()
    assert state.apply(snapshot(owner)) is ApplyResult.RETIRED
    assert state.sections == ()


def test_retired_state_does_not_acknowledge_a_late_terminal_write(state, owner):
    initial = snapshot(owner, phase=SectionPhase.COMPLETE)
    state.apply(initial)
    state.retire()
    assert not state.mark_committed(initial.key, 0)


@pytest.mark.parametrize("value", ["", " ", None, 123, True])
def test_owner_and_section_identities_require_nonempty_strings(value):
    with pytest.raises(ValueError):
        UIOwner("session", value)
    with pytest.raises(ValueError):
        SectionKey("turn", value)


def test_revision_mismatch_requires_snapshot_not_guessed_delta(state, owner):
    initial = snapshot(owner, revision=3)
    state.apply(initial)
    with pytest.raises(StateConflictError, match="revision"):
        state.apply(SectionAppend(owner, initial.key, 1, 4, " wrong"))
    assert state.section(initial.key).text == "Hello"
    assert state.apply(snapshot(owner, "new full source", revision=5)) is ApplyResult.APPLIED
    assert state.apply(initial) is ApplyResult.STALE


def test_source_identity_cannot_be_changed_via_an_omitted_field(state, owner):
    initial = replace(snapshot(owner), source_id="tool-a")
    state.apply(initial)
    state.apply(replace(initial, revision=1, source_id=None))
    assert state.section(initial.key).source_id == "tool-a"
    with pytest.raises(StateConflictError, match="source identity"):
        state.apply(replace(initial, revision=2, source_id="tool-b"))
    assert state.section(initial.key).source_id == "tool-a"


def test_source_identity_can_be_established_after_an_initial_unknown(state, owner):
    initial = snapshot(owner)
    state.apply(initial)
    assert state.apply(replace(initial, revision=1, source_id="tool-a")) is ApplyResult.APPLIED
    assert state.section(initial.key).source_id == "tool-a"


def test_conflicting_same_revision_and_mutating_seal_are_rejected(state, owner):
    initial = snapshot(owner, phase=SectionPhase.COMPLETE)
    state.apply(initial)
    with pytest.raises(StateConflictError):
        state.apply(snapshot(owner, "different", phase=SectionPhase.COMPLETE))
    with pytest.raises(StateConflictError, match="sealed"):
        state.apply(SectionAppend(owner, initial.key, 0, 1, " late"))
    assert state.section(initial.key) == initial


def test_live_or_wrong_revision_cannot_be_marked_committed(state, owner):
    initial = snapshot(owner)
    state.apply(initial)
    with pytest.raises(StateConflictError):
        state.mark_committed(initial.key, 0)
    state.apply(SectionSeal(owner, initial.key, 1, SectionPhase.CANCELLED))
    with pytest.raises(StateConflictError):
        state.mark_committed(initial.key, 99)
    assert state.pending_commits()[0].phase is SectionPhase.CANCELLED


def test_history_frontier_cannot_commit_a_later_result_ahead_of_live_content(state, owner):
    first = snapshot(owner, "partial response")
    later = replace(
        snapshot(owner, "completed tool", phase=SectionPhase.COMPLETE),
        key=SectionKey("turn-a", "tool"),
        kind=SectionKind.TOOL,
    )
    state.apply(first)
    state.apply(later)
    assert state.pending_commits() == []
    state.apply(SectionSeal(owner, first.key, 1, SectionPhase.COMPLETE))
    assert [item.key for item in state.pending_commits()] == [first.key, later.key]
    state.mark_committed(first.key, 1)
    assert state.pending_commits() == [later]


def test_details_defer_commits_but_not_state_updates(state, owner):
    state.replace_draft("正在写 👩‍💻", cursor_position=2)
    draft = state.draft
    state.open_details()
    initial = snapshot(owner, phase=SectionPhase.COMPLETE)
    state.apply(initial)
    assert state.pending_commits() == []
    assert state.section(initial.key).text == "Hello"
    state.close_details()
    assert state.draft.text == draft.text
    assert state.draft.cursor_position == draft.cursor_position
    assert len(state.pending_commits()) == 1


def test_mode_changes_preserve_draft_but_invalidate_late_voice(state):
    state.replace_draft("do not lose\n中文", cursor_position=4)
    generation = state.draft.generation
    state.set_mode(InputMode.RUNNING)
    assert state.draft.text == "do not lose\n中文"
    assert state.draft.cursor_position == 4
    assert state.replace_draft("late voice", expected_generation=generation) is False
    assert state.draft.text == "do not lose\n中文"


def test_interaction_response_never_overwrites_chat_draft(state):
    state.replace_draft("ordinary draft")
    state.begin_interaction("approval-a", "Allow this command?")
    assert state.replace_interaction("stale-request", "yes") is False
    assert state.replace_interaction("approval-a", "no") is True
    assert state.draft.text == "ordinary draft"
    assert state.finish_interaction("stale-request") is None
    assert state.finish_interaction("approval-a") == "no"
    assert state.interaction is None
    assert state.draft.text == "ordinary draft"


def test_second_interaction_cannot_steal_first_request(state):
    state.begin_interaction("form-a", "First field")
    with pytest.raises(StateConflictError):
        state.begin_interaction("approval-b", "Other request")
    assert state.interaction.request_id == "form-a"


def test_draft_validates_logical_positions_without_mutating_content(state):
    with pytest.raises(ValueError):
        state.replace_draft("abc", cursor_position=4)
    assert state.draft.text == ""
    state.replace_draft("e\u0301中文", cursor_position=2, selection_anchor=0)
    assert state.draft.text == "e\u0301中文"
    assert state.draft.selection_anchor == 0


def test_details_cache_eviction_retains_write_receipts_and_never_drops_live_content(state, owner):
    history = []
    for index in range(10):
        section = replace(
            snapshot(owner, "x" * 100, phase=SectionPhase.COMPLETE),
            key=SectionKey("turn", str(index)),
        )
        history.append(section)
        state.apply(section)
        state.mark_committed(section.key, 0)
    live = replace(snapshot(owner, "unfinished"), key=SectionKey("turn", "live"))
    state.apply(live)
    removed = state.prune_committed(max_sections=4, max_chars=400)
    assert len(removed) == 7
    assert state.sections[-1] == live
    assert state.apply(history[0]) is ApplyResult.DUPLICATE
    assert not state.mark_committed(history[0].key, 0)
    assert len(state.sections) == 4
    assert state.pruned_sections == 7


def test_only_live_uncommitted_tail_can_be_discarded(state, owner):
    live = snapshot(owner, "superseded draft")
    state.apply(live)
    assert state.discard_live(live.key)
    assert state.sections == ()
    sealed = replace(live, phase=SectionPhase.COMPLETE)
    state.apply(sealed)
    assert not state.discard_live(sealed.key)
    state.mark_committed(sealed.key, 0)
    assert not state.discard_live(sealed.key)
