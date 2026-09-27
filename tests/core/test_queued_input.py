import asyncio

import pytest
from agents import FunctionTool

from koder_agent.core.queued_input import (
    ApprovalBroker,
    ApprovalBrokerUnavailableError,
    ApprovalRequester,
    QueuedInputManager,
    QueuePhase,
    append_queued_input_to_tool_output,
    plan_followup_turns,
    strip_queued_input_from_tool_output,
    wrap_function_tool_for_queued_input,
)
from tests.ui.test_host import claim_all_attached


def test_take_wins_before_claim_and_cancel_editor_restores_exactly_once():
    manager = QueuedInputManager()
    entry = manager.enqueue("!literal-shell-command")
    taken = manager.try_take(entry.id)
    assert taken.phase is QueuePhase.RETURNED
    assert manager.claim_pending().entries == ()
    assert manager.restore_taken(taken)
    assert not manager.restore_taken(taken)
    claim = manager.claim_pending()
    assert [item.text for item in claim.entries] == ["!literal-shell-command"]
    assert manager.finish_claim(claim, attached=True)
    assert not manager.finish_claim(claim, attached=True)
    assert manager.recent_events[-1].phase is QueuePhase.ATTACHED
    assert manager.claim_pending().entries == ()


def test_claim_wins_before_take_and_failed_attachment_is_never_automatically_replayed():
    manager = QueuedInputManager()
    entry = manager.enqueue("/status")
    claim = manager.claim_pending()
    assert manager.try_take(entry.id) is None
    assert manager.finish_claim(claim, attached=False)
    assert manager.recent_events[-1].phase is QueuePhase.FAILED
    assert not manager.has_pending()
    assert manager.try_take(entry.id) is None


def test_forged_claim_and_editor_receipts_cannot_consume_or_restore_input():
    from dataclasses import replace

    manager = QueuedInputManager()
    entry = manager.enqueue("real input")
    taken = manager.try_take(entry.id)
    assert not manager.restore_taken(replace(taken, text="forged"))
    assert manager.restore_taken(taken)
    claim = manager.claim_pending()
    assert not manager.finish_claim(replace(claim), attached=True)
    assert manager.finish_claim(claim, attached=True)


def test_queue_observer_failure_cannot_change_consumption_result():
    manager = QueuedInputManager()

    def failed_paint():
        raise RuntimeError("synthetic renderer failure")

    manager.on_change(failed_paint)
    entry = manager.enqueue("preserve me")
    assert manager.entries == (entry,)
    assert claim_all_attached(manager) == ["preserve me"]
    assert not manager.has_pending()


@pytest.mark.parametrize("attached", [False, True])
def test_transition_observers_receive_whole_immutable_batches_despite_cache_eviction(attached):
    from dataclasses import FrozenInstanceError

    manager = QueuedInputManager()
    received = []

    def observer_failure(_entries):
        raise RuntimeError("synthetic observer failure")

    manager.on_transition(observer_failure)
    remove = manager.on_transition(received.append)
    texts = [f"input {index}" for index in range(257)]
    for text in texts:
        manager.enqueue(text)
    claim = manager.claim_pending()
    assert manager.finish_claim(claim, attached=attached)
    transitions = received[-1]
    assert isinstance(transitions, tuple)
    assert [entry.text for entry in transitions] == texts
    assert all(
        entry.phase is (QueuePhase.ATTACHED if attached else QueuePhase.FAILED)
        for entry in transitions
    )
    with pytest.raises(FrozenInstanceError):
        transitions[0].text = "mutated"
    assert len(manager.recent_events) == 128
    assert not manager.has_pending()
    assert not manager._claims
    assert not manager.finish_claim(claim, attached=attached)
    count = len(received)
    remove()
    manager.enqueue("unsubscribed")
    assert len(received) == count


def test_reentrant_observer_cannot_replace_another_observers_transition_payload():
    manager = QueuedInputManager()
    received = []

    def evict_diagnostics(entries):
        if entries and entries[0].phase is QueuePhase.ATTACHED:
            for index in range(129):
                manager.enqueue(f"new {index}")

    manager.on_transition(evict_diagnostics)
    manager.on_transition(received.append)
    manager.enqueue("original")
    claim = manager.claim_pending()
    manager.finish_claim(claim, attached=True)
    assert all(entry.phase is QueuePhase.QUEUED for entry in manager.recent_events)
    assert received[-1][0].phase is QueuePhase.ATTACHED
    assert received[-1][0].text == "original"
    assert len(manager.entries) == 129


def test_append_queued_input_to_tool_output_marks_user_followups():
    output = append_queued_input_to_tool_output("tool result", ["new instruction"])

    assert "tool result" in output
    assert "Queued user input" in output
    assert "new instruction" in output


def test_strip_queued_input_from_tool_output_keeps_user_display_clean():
    output = append_queued_input_to_tool_output("tool result", ["new instruction"])

    display_output = strip_queued_input_from_tool_output(output)

    assert display_output == "tool result"


def test_wrapped_function_tool_appends_queued_input_to_model_visible_output():
    manager = QueuedInputManager()
    manager.enqueue("please also inspect tests")

    async def invoke(_ctx, _input):
        return "real tool output"

    tool = FunctionTool(
        name="fake_tool",
        description="Fake tool",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )

    wrap_function_tool_for_queued_input(tool, manager)
    result = asyncio.run(tool.on_invoke_tool(None, "{}"))

    assert "real tool output" in result
    assert "please also inspect tests" in result
    assert manager.visible_lines() == []


def test_tool_boundary_never_feeds_queued_commands_to_the_model():
    """Slash and ``!`` items keep their type: they run when the turn ends (§3.3 b)."""
    manager = QueuedInputManager()
    manager.enqueue("first note")
    manager.enqueue("/compact")
    manager.enqueue("!ls -la")
    manager.enqueue("second note")

    async def invoke(_ctx, _input):
        return "real tool output"

    tool = FunctionTool(
        name="fake_tool",
        description="Fake tool",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    wrap_function_tool_for_queued_input(tool, manager)
    result = asyncio.run(tool.on_invoke_tool(None, "{}"))

    assert "first note" in result and "second note" in result
    assert "/compact" not in result and "ls -la" not in result
    assert [item.text for item in manager.entries] == ["/compact", "!ls -la"]
    assert plan_followup_turns(manager.claim_next_turn()) == ["/compact", "!ls -la"]


@pytest.mark.asyncio
async def test_copied_tool_bindings_keep_each_schedulers_queue_owner():
    from copy import copy

    async def invoke(_ctx, _input):
        return "result"

    tool = FunctionTool(
        name="owned_tool",
        description="fixture",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    first, second = QueuedInputManager(), QueuedInputManager()
    first_tool = wrap_function_tool_for_queued_input(tool, first)
    second_tool = wrap_function_tool_for_queued_input(copy(first_tool), second)
    first.enqueue("first owner input")
    second.enqueue("second owner input")
    first_output = await first_tool.on_invoke_tool(None, "{}")
    assert "first owner input" in first_output
    assert "second owner input" not in first_output
    second_output = await second_tool.on_invoke_tool(None, "{}")
    assert "second owner input" in second_output
    assert "first owner input" not in second_output


@pytest.mark.asyncio
async def test_rebinding_a_tool_does_not_retarget_an_already_running_invocation():
    started, release = asyncio.Event(), asyncio.Event()

    async def invoke(_ctx, _input):
        started.set()
        await release.wait()
        return "result"

    tool = FunctionTool(
        name="owned_tool",
        description="fixture",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    first, second = QueuedInputManager(), QueuedInputManager()
    wrap_function_tool_for_queued_input(tool, first)
    first.enqueue("old owner")
    task = asyncio.create_task(tool.on_invoke_tool(None, "{}"))
    await started.wait()
    wrap_function_tool_for_queued_input(tool, second)
    second.enqueue("new owner")
    release.set()
    result = await task
    assert "old owner" in result and "new owner" not in result
    assert [entry.text for entry in second.entries] == ["new owner"]


@pytest.mark.asyncio
async def test_approval_broker_serializes_concurrent_requests():
    broker = ApprovalBroker()
    broker.activate()

    first = asyncio.create_task(broker.request("first approval"))
    second = asyncio.create_task(broker.request("second approval"))
    await asyncio.sleep(0)

    assert broker.prompt == "first approval"
    assert broker.submit("y") is True
    assert await first == "y"

    await asyncio.sleep(0)
    assert broker.prompt == "second approval"
    assert broker.submit("n") is True
    assert await second == "n"
    assert broker.prompt is None


@pytest.mark.asyncio
async def test_cancelled_approval_clears_modal_and_releases_next_request():
    broker = ApprovalBroker()
    broker.activate()

    cancelled = asyncio.create_task(broker.request("cancel me"))
    waiting = asyncio.create_task(broker.request("next request"))
    await asyncio.sleep(0)
    assert broker.prompt == "cancel me"

    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    await asyncio.sleep(0)
    assert broker.prompt == "next request"
    assert broker.submit("a") is True
    assert await waiting == "a"
    assert broker.prompt is None


@pytest.mark.asyncio
async def test_activation_generation_rejects_all_old_concurrent_requests():
    broker = ApprovalBroker()
    broker.activate()

    first = asyncio.create_task(broker.request("old first"))
    second = asyncio.create_task(broker.request("old second"))
    await asyncio.sleep(0)
    assert broker.prompt == "old first"

    broker.deactivate()
    broker.activate()

    assert await first == ""
    assert await second == ""
    assert broker.prompt is None
    assert broker.has_pending_request is False
    assert broker.submit("later user input") is False

    fresh = asyncio.create_task(broker.request("new request"))
    await asyncio.sleep(0)
    assert broker.prompt == "new request"
    assert broker.submit("n") is True
    assert await fresh == "n"
    assert broker.prompt is None


def _child(label="explorer", *, owner="child-1", background=False, generation=None):
    return ApprovalRequester(
        label=label,
        agent_id=f"{label}-id",
        background=background,
        owner=owner,
        generation=generation,
    )


@pytest.mark.asyncio
async def test_broker_exposes_the_displayed_requester_and_keeps_fifo_order():
    broker = ApprovalBroker()
    broker.activate()
    main = asyncio.create_task(broker.request("main"))
    child = asyncio.create_task(broker.request("child", requester=_child()))
    await asyncio.sleep(0)
    assert broker.pending_count == 2
    assert broker.prompt == "main" and broker.requester is None
    assert broker.submit("n") is True
    assert await main == "n"
    assert broker.prompt == "child" and broker.requester.label == "explorer"
    assert broker.submit("y", request_id=broker.request_id) is True
    assert await child == "y"
    assert broker.pending_count == 0 and broker.requester is None


@pytest.mark.asyncio
@pytest.mark.parametrize("position", ["head", "queued"])
async def test_deny_owned_drops_every_request_of_that_child_and_voids_late_replies(position):
    broker = ApprovalBroker()
    broker.activate()
    changes = []
    broker.on_change(lambda: changes.append(broker.prompt))
    tasks = []
    if position == "queued":
        tasks.append(asyncio.create_task(broker.request("main")))
    tasks.append(asyncio.create_task(broker.request("first", requester=_child())))
    tasks.append(asyncio.create_task(broker.request("second", requester=_child())))
    tasks.append(asyncio.create_task(broker.request("other", requester=_child(owner="child-2"))))
    await asyncio.sleep(0)
    shown_id = broker.request_id

    assert broker.deny_owned("child-1") == 2
    assert broker.deny_owned("") == 0
    owned_tasks = tasks[1:3] if position == "queued" else tasks[0:2]
    assert await asyncio.gather(*owned_tasks) == ["", ""]
    remaining = ["main", "other"] if position == "queued" else ["other"]
    assert broker.pending_count == len(remaining)
    assert broker.prompt == remaining[0]
    if position == "head":
        # The dropped head's id is stale: a late answer is discarded.
        assert broker.submit("y", request_id=shown_id) is False
    for _ in remaining:
        assert broker.submit("n", request_id=broker.request_id) is True
    assert broker.pending_count == 0
    await asyncio.wait_for(asyncio.gather(*tasks), 2)


@pytest.mark.asyncio
async def test_deny_foreground_subagents_keeps_main_and_background_requests():
    broker = ApprovalBroker()
    broker.activate()
    fg = asyncio.create_task(broker.request("fg", requester=_child()))
    main = asyncio.create_task(broker.request("main"))
    bg = asyncio.create_task(broker.request("bg", requester=_child("bg", background=True)))
    await asyncio.sleep(0)
    assert broker.deny_foreground_subagents() == 1
    assert await fg == ""
    assert broker.prompt == "main"
    broker.submit("n")
    assert await main == "n"
    assert broker.prompt == "bg"
    broker.submit("n")
    assert await bg == "n"


@pytest.mark.asyncio
async def test_requester_bound_to_an_old_activation_is_never_displayed():
    broker = ApprovalBroker()
    broker.activate()
    old = broker.activation_generation
    broker.deactivate()
    broker.activate()
    changes = []
    broker.on_change(lambda: changes.append(broker.prompt))
    assert await broker.request("stale child", requester=_child(generation=old)) == ""
    assert changes == [] and broker.pending_count == 0
    current = asyncio.create_task(
        broker.request("child", requester=_child(generation=broker.activation_generation))
    )
    await asyncio.sleep(0)
    assert broker.prompt == "child"
    broker.submit("n")
    assert await current == "n"


def test_requester_display_marks_background_and_bounds_the_label():
    assert _child().display == "explorer"
    assert _child("worker", background=True).display == "worker · background"
    assert _child("a\n  b").display == "a b"
    assert len(_child("x" * 200).display) == 80


# -- §3.3 (2026-09-24): normal completion sends leftovers as the next turn ----


def test_claim_next_turn_takes_everything_in_order_and_marks_it_submitted():
    from koder_agent.core.queued_input import QueuedInputManager as Manager

    manager = Manager()
    received = []
    manager.on_transition(received.append)
    for text in ("first", "second", "third"):
        manager.enqueue(text)
    texts = manager.claim_next_turn()
    assert texts == ("first", "second", "third")
    assert not manager.has_pending()
    assert all(entry.phase is QueuePhase.SUBMITTED for entry in received[-1])
    assert not manager._claims
    # A second claim (another trigger racing the first) gets nothing.
    assert manager.claim_next_turn() == ()


def test_claim_next_turn_excludes_an_item_being_edited():
    manager = QueuedInputManager()
    editing = manager.enqueue("being edited")
    manager.enqueue("still queued")
    taken = manager.try_take(editing.id)
    assert manager.claim_next_turn() == ("still queued",)
    # The editor lease stays valid and returns to the queue on cancel.
    assert manager.restore_taken(taken)
    assert [entry.text for entry in manager.entries] == ["being edited"]


def test_plan_followup_turns_merges_chat_and_keeps_commands_separate():
    from koder_agent.core.queued_input import plan_followup_turns

    assert plan_followup_turns(()) == []
    assert plan_followup_turns(("a", "b")) == ["a\n\nb"]
    assert plan_followup_turns(("a", "/status", "b", "c", "!ls", "!pwd", "d")) == [
        "a",
        "/status",
        "b\n\nc",
        "!ls",
        "!pwd",
        "d",
    ]
    # Leading whitespace does not hide a command's type.
    assert plan_followup_turns(("  /help", "x")) == ["  /help", "x"]


def test_take_and_claim_race_consumes_each_item_exactly_once():
    import threading

    for _round in range(50):
        manager = QueuedInputManager()
        entries = [manager.enqueue(f"item {index}") for index in range(40)]
        taken: list[str] = []
        claimed: list[str] = []
        start = threading.Barrier(3)

        def take_all():
            start.wait()
            for entry in entries:
                result = manager.try_take(entry.id)
                if result is not None:
                    taken.append(result.text)

        def claim_all():
            start.wait()
            for _ in range(5):
                claimed.extend(manager.claim_next_turn())

        workers = [threading.Thread(target=take_all), threading.Thread(target=claim_all)]
        for worker in workers:
            worker.start()
        start.wait()
        for worker in workers:
            worker.join()
        claimed.extend(manager.claim_next_turn())
        assert sorted(taken + claimed) == sorted(entry.text for entry in entries)
        assert not set(taken) & set(claimed)


def test_held_items_are_skipped_by_claims_until_released():
    manager = QueuedInputManager()
    manager.enqueue("kept")
    manager.hold_pending(["returned first", "  "])
    manager.enqueue("fresh")
    assert [entry.text for entry in manager.entries] == ["returned first", "kept", "fresh"]
    assert manager.has_held() and manager.has_unheld()
    assert manager.claim_next_turn() == ("fresh",)
    assert claim_all_attached(manager) == []
    assert manager.has_pending() and not manager.has_unheld()
    manager.release_held()
    assert not manager.has_held()
    assert manager.claim_next_turn() == ("returned first", "kept")


def test_return_claim_puts_items_back_held_in_order_exactly_once():
    manager = QueuedInputManager()
    manager.enqueue("first")
    manager.enqueue("second")
    claim = manager.claim_pending()
    manager.enqueue("third")
    assert manager.return_claim(claim)
    assert [entry.text for entry in manager.entries] == ["first", "second", "third"]
    assert [entry.held for entry in manager.entries] == [True, True, False]
    # A returned claim is spent: it can neither be returned nor finished again.
    assert not manager.return_claim(claim)
    assert not manager.finish_claim(claim, attached=True)
    assert [entry.text for entry in manager.claim_pending().entries] == ["third"]


# -- §13.1 steer: tool boundary closes once the turn is being interrupted --------


def _boundary_tool(manager, output="tool output"):
    async def invoke(_ctx, _input):
        return output

    tool = FunctionTool(
        name="boundary_tool",
        description="fixture",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    return wrap_function_tool_for_queued_input(tool, manager)


@pytest.mark.asyncio
async def test_closed_tool_boundary_attaches_nothing_and_keeps_items_pending():
    manager = QueuedInputManager()
    tool = _boundary_tool(manager)
    manager.enqueue("steer after interrupt")
    manager.close_tool_boundary()
    result = await tool.on_invoke_tool(None, "{}")
    # An interrupted turn may never show this result to the model: keep the
    # item for the interrupt's own settlement instead of attaching it.
    assert result == "tool output"
    assert [entry.text for entry in manager.entries] == ["steer after interrupt"]
    assert not any(event.phase is QueuePhase.ATTACHED for event in manager.recent_events)
    manager.open_tool_boundary()
    result = await tool.on_invoke_tool(None, "{}")
    assert "steer after interrupt" in result
    assert manager.entries == ()


def test_closed_tool_boundary_does_not_block_turn_end_or_explicit_claims():
    manager = QueuedInputManager()
    manager.enqueue("still claimable at turn end")
    manager.close_tool_boundary()
    assert manager.claim_next_turn() == ("still claimable at turn end",)
    assert manager.claim_next_turn() == ()


def test_steer_pending_counts_only_unheld_unclaimed_items():
    manager = QueuedInputManager()
    assert not manager.has_unheld()
    held = manager.enqueue("kept after an earlier interrupt")
    manager.hold_pending()
    assert not manager.has_unheld()
    leased = manager.enqueue("being edited")
    assert manager.try_take(leased.id) is not None
    assert not manager.has_unheld()
    manager.enqueue("fresh steer")
    assert manager.has_unheld()
    # Only the fresh item is claimed; the held one waits for Enter.
    assert manager.claim_next_turn() == ("fresh steer",)
    assert [entry.id for entry in manager.entries] == [held.id]


@pytest.mark.asyncio
async def test_broker_distinguishes_never_activated_from_retired():
    broker = ApprovalBroker()
    # Never activated: no Host owns the channel; callers may use stdin.
    assert broker.is_managed is False and broker.is_active is False
    with pytest.raises(ApprovalBrokerUnavailableError):
        await broker.request("nobody is listening")

    broker.activate()
    assert broker.is_managed is True and broker.is_active is True

    broker.deactivate()
    # Retired: still managed, so no other stdin reader may take over.
    assert broker.is_managed is True and broker.is_active is False
    with pytest.raises(ApprovalBrokerUnavailableError):
        await broker.request("retired host")
