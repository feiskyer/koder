import json
from types import SimpleNamespace

from rich.console import Console

from koder_agent.core.streaming_display import StreamingDisplayManager
from koder_agent.ui.contracts import SectionPhase
from koder_agent.web.worker.stream import INTERRUPTED_TEXT, StreamProjector


class Recorder:
    def __init__(self):
        self.events = []

    def __call__(self, message_type, /, **fields):
        self.events.append({"type": message_type, **fields})

    def take(self):
        events, self.events = self.events, []
        return events


def _manager():
    manager = StreamingDisplayManager(Console(quiet=True))
    manager.strict_identity = True
    return manager


def _call(manager, call_id, name, arguments):
    manager.handle_tool_called(
        SimpleNamespace(
            raw_item=SimpleNamespace(name=name, call_id=call_id, arguments=json.dumps(arguments))
        )
    )


def _result(manager, call_id, output):
    manager.handle_tool_output(SimpleNamespace(output=output, tool_call_id=call_id))


def test_streamed_prose_is_sent_once_then_only_as_appended_text():
    record = Recorder()
    projector = StreamProjector(record, "t1")
    manager = _manager()

    manager.handle_text_delta(0, "Hello")
    projector.sync(manager)
    first = record.take()
    manager.handle_text_delta(0, ", world")
    projector.sync(manager)
    second = record.take()
    projector.sync(manager)

    assert [event["op"] for event in first] == ["put"]
    block = first[0]["block"]
    assert (block["kind"], block["text"], block["phase"]) == ("assistant", "Hello", "live")
    assert block["id"].startswith("t1:") and first[0]["turn"] == "t1"
    assert second == [{"type": "block", "op": "append", "id": block["id"], "text": ", world"}]
    assert record.take() == []  # An unchanged display sends nothing.


def test_a_tool_call_runs_then_completes_in_the_same_block():
    record = Recorder()
    projector = StreamProjector(record, "t1")
    manager = _manager()

    _call(manager, "c1", "run_shell", {"command": "ls"})
    projector.sync(manager)
    running = record.take()[0]["block"]
    _result(manager, "c1", "a.txt\nExit code: 0")
    projector.sync(manager)
    done = record.take()[0]["block"]

    assert (running["kind"], running["name"], running["status"]) == ("tool", "run_shell", "running")
    assert running["inputs"] == {"command": "ls"} and "started" in running
    assert done["id"] == running["id"]
    assert (done["status"], done["output"]) == ("completed", "a.txt\nExit code: 0")
    assert "duration" in done and "started" not in done
    assert projector.tool_calls == 1


def test_blocks_keep_the_display_order_and_name_their_predecessor():
    record = Recorder()
    projector = StreamProjector(record, "t1")
    manager = _manager()

    manager.handle_text_delta(0, "Looking.")
    _call(manager, "c1", "read_file", {"path": "a.txt"})
    projector.sync(manager)
    events = record.take()

    assert [event["block"]["kind"] for event in events] == ["assistant", "tool"]
    assert events[0]["after"] is None
    assert events[1]["after"] == events[0]["block"]["id"]


def test_a_cancelled_turn_seals_unfinished_work_and_says_so_once():
    record = Recorder()
    projector = StreamProjector(record, "t1")
    manager = _manager()
    manager.handle_text_delta(0, "Partial answer")
    _call(manager, "c1", "run_shell", {"command": "sleep 60"})
    projector.sync(manager)
    before = {event["block"]["kind"]: event["block"] for event in record.take()}

    projector.finish(manager, SectionPhase.CANCELLED, notice="any producer wording")
    events = record.take()
    projector.finish(manager, SectionPhase.COMPLETE)
    projector.sync(manager)

    # Prose that a tool call followed is already settled; only the call changes.
    assert before["assistant"]["phase"] == "complete"
    assert before["tool"]["status"] == "running"
    blocks = {event["block"]["kind"]: event["block"] for event in events}
    assert set(blocks) == {"tool", "notice"}
    assert blocks["tool"]["status"] == "cancelled" and "started" not in blocks["tool"]
    assert blocks["notice"] == {
        "id": "t1:outcome",
        "kind": "notice",
        "text": INTERRUPTED_TEXT,
        "level": "warning",
    }
    assert record.take() == []  # A finished turn accepts no later change.


def test_live_prose_is_sealed_when_the_turn_finishes():
    record = Recorder()
    projector = StreamProjector(record, "t1")
    manager = _manager()
    manager.handle_text_delta(0, "Still writing")
    projector.sync(manager)
    live = record.take()[0]["block"]

    projector.finish(manager, SectionPhase.COMPLETE)

    sealed = record.take()
    assert live["phase"] == "live"
    assert [event["block"]["phase"] for event in sealed] == ["complete"]
    assert sealed[0]["block"]["id"] == live["id"]


def test_a_failed_turn_reports_its_notice_as_an_error():
    record = Recorder()
    projector = StreamProjector(record, "t1")

    projector.finish(_manager(), SectionPhase.FAILED, notice="The provider returned an error.")

    notice = record.take()[-1]["block"]
    assert (notice["level"], notice["text"]) == ("error", "The provider returned an error.")


def test_failed_tool_output_is_marked_failed():
    record = Recorder()
    projector = StreamProjector(record, "t1")
    manager = _manager()
    _call(manager, "c1", "run_shell", {"command": "ls nope"})
    _result(manager, "c1", "ls: nope: No such file or directory\n[exit code]: 1")

    projector.sync(manager)

    assert record.take()[0]["block"]["status"] == "failed"
