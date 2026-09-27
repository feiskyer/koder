"""Tests for the Claude-style working indicator."""

import random

from koder_agent.core.working_indicator import _WORDS, WorkingIndicator


def test_inactive_by_default():
    indicator = WorkingIndicator()
    assert not indicator.is_active
    assert indicator.status_text() == ""
    assert indicator.status_parts() == ("", "")


def test_finish_is_idempotent():
    indicator = WorkingIndicator()
    indicator.finish()
    assert not indicator.is_active
    indicator.begin(now=1.0)
    indicator.finish()
    indicator.finish()
    assert not indicator.is_active
    assert indicator.status_text(now=5.0) == ""


def test_status_text_contains_word_elapsed_and_esc_hint():
    indicator = WorkingIndicator()
    indicator.begin(now=100.0)
    text = indicator.status_text(now=112.4)
    assert "12s" in text
    assert any(word in text for word in _WORDS)
    assert "esc to interrupt" in text
    assert text.endswith(")")


def test_esc_hint_can_be_omitted():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    text = indicator.status_text(now=3.0, esc_hint=False)
    assert "esc to interrupt" not in text
    assert "(3s)" in text


def test_activity_shown_only_while_set():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.set_activity("run_shell")
    head, detail = indicator.status_parts(now=5.0)
    assert head
    assert detail == "(5s · running run_shell · esc to interrupt)"

    indicator.set_activity(None)
    _, detail = indicator.status_parts(now=6.0)
    assert detail == "(6s · esc to interrupt)"


def test_frames_ping_pong():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    expected = ["·", "✢", "✳", "✶", "✻", "✽", "✻", "✶", "✳", "✢", "·"]
    frames = [
        indicator.status_parts(now=i * WorkingIndicator.FRAME_SECONDS)[0].split()[0]
        for i in range(len(expected))
    ]
    assert frames == expected


def test_word_selection_is_random_choice(monkeypatch):
    monkeypatch.setattr(random, "choice", lambda seq: seq[0])
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    head, _ = indicator.status_parts(now=0.0)
    assert _WORDS[0] in head


def test_begin_restarts_clock_and_clears_activity():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.set_activity("run_shell")
    indicator.begin(now=50.0)
    head, detail = indicator.status_parts(now=52.0)
    assert head
    assert detail == "(2s · esc to interrupt)"


# --- WP4: spinner format, substatus API, pause/resume, retry visibility ---


def _detail(indicator, now):
    return indicator.status_parts(now=now)[1]


def test_running_tool_activity_is_humanized_as_running():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.set_activity("run_shell")
    assert _detail(indicator, 5.0) == "(5s · running run_shell · esc to interrupt)"


def test_output_tokens_appear_after_ten_seconds():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.note_output("x" * 4800)  # ~1.2k tokens of ASCII
    assert _detail(indicator, 3.0) == "(3s · esc to interrupt)"
    assert _detail(indicator, 12.0) == "(12s · ↓ 1.2k tokens · esc to interrupt)"


def test_cjk_output_counts_roughly_one_token_per_character():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.note_output("重试" * 300)
    assert "↓ 600 tokens" in _detail(indicator, 15.0)


def test_begin_resets_output_tokens():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.note_output("x" * 4000)
    indicator.begin(now=100.0)
    assert "tokens" not in _detail(indicator, 120.0)


def test_reasoning_output_shows_thinking_until_text_arrives():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.note_output("considering", reasoning=True)
    assert _detail(indicator, 2.0) == "(2s · thinking · esc to interrupt)"
    indicator.note_output("answer")
    assert _detail(indicator, 3.0) == "(3s · esc to interrupt)"


def test_explicit_substatus_overrides_activity_and_can_be_cleared():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.set_activity("read_file")
    indicator.set_substatus("compacting")
    assert _detail(indicator, 1.0) == "(1s · compacting · esc to interrupt)"
    indicator.clear_substatus()
    assert _detail(indicator, 1.0) == "(1s · running read_file · esc to interrupt)"


def test_pause_freezes_timer_and_shows_waiting_for_approval():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.pause(now=5.0)
    assert _detail(indicator, 30.0) == "(5s · waiting for approval · esc to interrupt)"
    indicator.resume(now=30.0)
    # 25 paused seconds are excluded from the elapsed time.
    assert _detail(indicator, 32.0) == "(7s · esc to interrupt)"


def test_pause_is_reference_counted_for_concurrent_approvals():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.pause(now=1.0)
    indicator.pause(now=2.0)
    indicator.resume(now=3.0)
    assert "waiting for approval" in _detail(indicator, 10.0)
    assert _detail(indicator, 10.0).startswith("(1s")
    indicator.resume(now=10.0)
    assert _detail(indicator, 11.0) == "(2s · esc to interrupt)"
    # Unbalanced resume is harmless.
    indicator.resume(now=11.0)
    assert _detail(indicator, 12.0) == "(3s · esc to interrupt)"


def test_pause_accepts_custom_substatus():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.pause("waiting for your answer", now=1.0)
    assert "waiting for your answer" in _detail(indicator, 4.0)


def test_paused_frame_does_not_animate():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.pause(now=0.5)
    frames = {indicator.status_parts(now=0.5 + i * 0.25)[0].split()[0] for i in range(8)}
    assert len(frames) == 1


def test_finish_and_begin_clear_pause_and_substatus():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.pause(now=1.0)
    indicator.set_substatus("x")
    indicator.begin(now=10.0)
    assert _detail(indicator, 12.0) == "(2s · esc to interrupt)"


def test_retry_countdown_and_reason():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.set_activity("read_file")
    indicator.set_retry(attempt=2, max_attempts=5, wait_seconds=8.0, reason="rate limited", now=4.0)
    assert _detail(indicator, 4.0) == (
        "(4s · retrying 2/5 in 8s · rate limited · esc to interrupt)"
    )
    assert "retrying 2/5 in 3s" in _detail(indicator, 9.2)
    # Once the wait elapsed, the new attempt is in flight.
    assert "retrying 2/5 · rate limited" in _detail(indicator, 12.5)
    indicator.clear_retry()
    assert _detail(indicator, 13.0) == "(13s · running read_file · esc to interrupt)"


def test_retry_outranks_pause_and_substatus():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.set_substatus("thinking hard")
    indicator.set_retry(attempt=3, max_attempts=5, wait_seconds=2, reason="server error", now=1.0)
    assert "retrying 3/5 in 2s · server error" in _detail(indicator, 1.0)
    assert "thinking hard" not in _detail(indicator, 1.0)


def test_retry_clear_is_scoped_to_its_owner():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    owner, other = object(), object()
    indicator.set_retry(
        attempt=2, max_attempts=5, wait_seconds=5, reason="rate limited", key=owner, now=0.0
    )
    indicator.clear_retry(key=other)
    assert "retrying" in _detail(indicator, 1.0)
    indicator.clear_retry(key=owner)
    assert "retrying" not in _detail(indicator, 1.0)


def test_retry_state_is_cleared_by_finish():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.set_retry(attempt=2, max_attempts=5, wait_seconds=5, reason="rate limited", now=0.0)
    indicator.finish()
    indicator.begin(now=10.0)
    assert "retrying" not in _detail(indicator, 11.0)


def test_retry_snapshot_is_structured():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    assert indicator.retry_state() is None
    indicator.set_retry(attempt=2, max_attempts=5, wait_seconds=8, reason="rate limited", now=1.0)
    state = indicator.retry_state()
    assert (state.attempt, state.max_attempts, state.wait_seconds, state.reason) == (
        2,
        5,
        8.0,
        "rate limited",
    )


def test_substatus_methods_are_safe_while_inactive():
    indicator = WorkingIndicator()
    indicator.set_substatus("x")
    indicator.pause()
    indicator.resume()
    indicator.set_retry(attempt=2, max_attempts=5, wait_seconds=1, reason="rate limited")
    indicator.note_output("abc")
    assert indicator.status_text() == ""


def test_elapsed_uses_whole_seconds_then_minutes_and_padded_seconds():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    assert _detail(indicator, 0.4) == "(0s · esc to interrupt)"
    assert _detail(indicator, 59.9) == "(59s · esc to interrupt)"
    assert _detail(indicator, 60.0) == "(1m 00s · esc to interrupt)"
    assert _detail(indicator, 65.7) == "(1m 05s · esc to interrupt)"
    assert _detail(indicator, 3725.0) == "(1h 02m · esc to interrupt)"


def _head(indicator, now):
    return indicator.status_parts(now=now)[0]


def test_reasoning_summary_title_replaces_the_random_verb():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    random_verb = _head(indicator, 0.0).split(" ", 1)[1]
    # Streamed in pieces: no title until the bold span closes.
    indicator.note_reasoning_summary("**Inspecting the", key=("rs_1", 0))
    assert _head(indicator, 0.0).endswith(random_verb)
    indicator.note_reasoning_summary(" test suite**\n\nI will read", key=("rs_1", 0))
    assert _head(indicator, 0.0).endswith(" Inspecting the test suite…")
    # The latest summary part wins; a part without a title keeps the last one.
    indicator.note_reasoning_summary("Plain prose without a heading", key=("rs_1", 1))
    assert _head(indicator, 0.0).endswith(" Inspecting the test suite…")
    indicator.note_reasoning_summary("**Planning the fix**\n\nDone", key=("rs_2", 0), done=True)
    assert _head(indicator, 0.0).endswith(" Planning the fix…")
    # A new turn starts with a fresh random verb again.
    indicator.begin(now=10.0)
    assert "Planning the fix" not in _head(indicator, 10.0)


def test_reasoning_summary_title_is_one_short_line():
    indicator = WorkingIndicator()
    indicator.begin(now=0.0)
    indicator.note_reasoning_summary("**" + "Very long title " * 10 + "**", key=("rs", 0))
    head = _head(indicator, 0.0)
    assert "\n" not in head
    assert len(head) <= 2 + 48 + 1
    indicator.note_reasoning_summary("**Multi\nline**", key=("rs", 1))
    assert "\n" not in _head(indicator, 0.0)
