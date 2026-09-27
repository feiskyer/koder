import random
from types import SimpleNamespace

import pytest
from rich.console import Console

from koder_agent.core.streaming_display import StreamingDisplayManager
from koder_agent.ui.adapters import StreamingPresentationAdapter
from koder_agent.ui.contracts import SectionKind, SectionPhase, UIOwner
from koder_agent.ui.state import PresentationState


@pytest.mark.parametrize(
    "kind,clipped",
    [
        (SectionKind.SHELL, True),
        (SectionKind.COMMAND, True),
        (SectionKind.ASSISTANT, False),
        (SectionKind.TOOL, False),
        (SectionKind.USER, False),
    ],
)
def test_literal_retention_is_local_bounded_and_does_not_rewrite_other_sources(kind, clipped):
    from koder_agent.ui.adapters import LITERAL_RETAINED_CHARS, SectionContent
    from koder_agent.ui.contracts import Retention

    original = SectionContent(
        kind, "中文" * LITERAL_RETAINED_CHARS, retention=Retention.UNKNOWN, source_id="owned-call"
    )
    retained = original.retain_literal_prefix()
    assert original.local_truncated is False
    assert retained.local_truncated is clipped
    assert retained.source_id == "owned-call" and retained.retention is Retention.UNKNOWN
    assert len(original.text) == 2 * LITERAL_RETAINED_CHARS
    if clipped:
        assert len(retained.text) == LITERAL_RETAINED_CHARS
        assert retained.retain_literal_prefix() is retained
    else:
        assert retained is original


class ProjectionHost:
    def __init__(self):
        self.state = PresentationState(UIOwner("session", "epoch"))
        self.closed = False
        self._renderables = {}

    def apply_section(self, snapshot, content):
        self.state.apply(snapshot)
        self._renderables[snapshot.key] = content


def tool_call(identity, name="read_file"):
    return SimpleNamespace(
        raw_item=SimpleNamespace(name=name, arguments='{"path":"sample.txt"}', call_id=identity)
    )


@pytest.mark.parametrize("seed", range(12))
def test_semantic_stream_commits_exact_source_once_across_random_chunks(seed):
    text = "# Heading\n\nFirst **paragraph** 中文.\n\n```python\nprint('hi')\n```\n\nTail."
    manager = StreamingDisplayManager(Console())
    host = ProjectionHost()
    adapter = StreamingPresentationAdapter(host, "turn")
    output = []
    randomizer = random.Random(seed)
    offset = 0
    while offset < len(text):
        size = randomizer.randint(1, 11)
        manager.handle_text_delta(0, text[offset : offset + size])
        offset += size
        adapter.sync(manager)
        adapter.sync(manager)
        for section in host.state.pending_commits():
            output.append(section.text)
            host.state.mark_committed(section.key, section.revision)
    manager.finalize_text_sections()
    adapter.finish()
    adapter.finish()
    for section in host.state.pending_commits():
        output.append(section.text)
        host.state.mark_committed(section.key, section.revision)
    assert "".join(output) == text
    assert host.state.pending_commits() == []
    assert all(section.kind is SectionKind.ASSISTANT for section in host.state.sections)


def test_replaced_uncommitted_source_tail_cannot_strand_history_frontier():
    manager = StreamingDisplayManager(Console())
    host = ProjectionHost()
    adapter = StreamingPresentationAdapter(host, "turn")
    manager.handle_text_delta(0, "replace this draft")
    adapter.sync(manager)
    manager.current_text_section.content = "authoritative replacement"
    adapter.sync(manager)
    adapter.finish()
    assert [section.text for section in host.state.sections] == ["authoritative replacement"]
    assert len(host.state.pending_commits()) == 1


def test_tool_pair_has_one_identity_and_unknown_retention_without_raw_handle():
    manager = StreamingDisplayManager(Console())
    manager.strict_identity = True
    host = ProjectionHost()
    adapter = StreamingPresentationAdapter(host, "turn")
    manager.handle_tool_called(tool_call("tool-a"))
    adapter.sync(manager)
    manager.handle_tool_output(SimpleNamespace(tool_call_id="tool-a", output="file contents"))
    adapter.sync(manager)
    adapter.finish()
    assert len(host.state.sections) == 1
    section = host.state.sections[0]
    assert section.source_id == "tool-a"
    assert section.text == "file contents"
    assert section.retention.value == "unknown"
    assert section.full_output_ref is None


def test_unknown_tool_output_never_completes_an_arbitrary_parallel_call():
    manager = StreamingDisplayManager(Console())
    manager.strict_identity = True
    manager.handle_tool_called(tool_call("a"))
    manager.handle_tool_called(tool_call("b"))
    assert not manager.handle_tool_called(tool_call("a"))
    manager.handle_tool_output(SimpleNamespace(tool_call_id="unrelated", output="result"))
    assert not any(tracker.completed for tracker in manager.active_tool_calls.values())
    assert manager.pending_tool_calls == 2


def test_cancellation_seals_partial_source_then_outcome_without_rerendering_old_prefix():
    host = ProjectionHost()
    manager = StreamingDisplayManager(Console())
    adapter = StreamingPresentationAdapter(host, "turn")
    manager.handle_text_delta(0, "completed paragraph\n\npartial tail")
    adapter.sync(manager)
    prefix = host.state.pending_commits()[0]
    host.state.mark_committed(prefix.key, prefix.revision)
    adapter.finish(SectionPhase.CANCELLED, notice="Operation cancelled by user")
    pending = host.state.pending_commits()
    assert [section.text for section in pending] == ["partial tail", "Operation cancelled by user"]
    assert pending[-1].phase is SectionPhase.CANCELLED
    manager.handle_text_delta(0, "late")
    adapter.sync(manager)
    assert [section.text for section in host.state.pending_commits()] == [
        "partial tail",
        "Operation cancelled by user",
    ]


def test_late_parent_call_repairs_only_uncommitted_group_order():
    from koder_agent.core.display_context import SubagentDisplayEvent, SubagentDisplayIdentity

    host = ProjectionHost()
    manager = StreamingDisplayManager(Console())
    adapter = StreamingPresentationAdapter(host, "turn")
    identity = SubagentDisplayIdentity("group", "child", "Inspect sample", parent_call_id="parent")
    manager.handle_subagent_event(SubagentDisplayEvent(identity, "started"))
    adapter.sync(manager)
    manager.handle_tool_called(tool_call("parent", "task_delegate"))
    adapter.sync(manager)
    assert [section.source_id for section in host.state.sections] == ["parent", "group"]
    manager.handle_subagent_event(SubagentDisplayEvent(identity, "completed"))
    manager.handle_tool_output(SimpleNamespace(tool_call_id="parent", output="completed"))
    adapter.sync(manager)
    assert [section.source_id for section in host.state.pending_commits()] == ["parent", "group"]


@pytest.mark.parametrize("cancelled", [False, True])
def test_received_text_while_a_tool_is_pending_survives_completion_and_cancel(cancelled):
    host = ProjectionHost()
    manager = StreamingDisplayManager(Console())
    manager.strict_identity = True
    adapter = StreamingPresentationAdapter(host, "turn")
    manager.handle_tool_called(tool_call("pending"))
    manager.handle_text_delta(0, "exact partial 中文\n")
    adapter.sync(manager)
    if not cancelled:
        manager.handle_tool_output(SimpleNamespace(tool_call_id="pending", output="tool result"))
    adapter.finish(SectionPhase.CANCELLED if cancelled else SectionPhase.COMPLETE)
    assert (
        "".join(
            section.text for section in host.state.sections if section.kind is SectionKind.ASSISTANT
        )
        == "exact partial 中文\n"
    )


def test_anonymous_calls_are_not_deduplicated_by_tool_name():
    manager = StreamingDisplayManager(Console())
    manager.strict_identity = True
    item = SimpleNamespace(raw_item=SimpleNamespace(name="read_file", arguments="{}"))
    assert manager.handle_tool_called(item)
    assert manager.handle_tool_called(item)
    assert manager.pending_tool_calls == 2
    assert len(manager.active_tool_calls) == 2
    assert all(tracker.call_id is None for tracker in manager.active_tool_calls.values())


# --- WP2: tool presentation projection ------------------------------------------


def _call(identity, name, arguments):
    import json as _json

    return SimpleNamespace(
        raw_item=SimpleNamespace(name=name, arguments=_json.dumps(arguments), call_id=identity)
    )


def _output(identity, text):
    return SimpleNamespace(tool_call_id=identity, output=text)


def _tool_host():
    host = ProjectionHost()
    manager = StreamingDisplayManager(Console())
    manager.strict_identity = True
    adapter = StreamingPresentationAdapter(host, "turn")
    return host, manager, adapter


def _plain(content, width=100, detail=False):
    stream = __import__("io").StringIO()
    Console(file=stream, width=width, color_system=None).print(
        content.render_section(width, detail=detail)
    )
    return stream.getvalue()


def test_logic_failure_text_is_a_failed_tool_not_a_green_success():
    host, manager, adapter = _tool_host()
    manager.handle_tool_called(_call("e1", "edit_file", {"path": "sample.txt"}))
    manager.handle_tool_output(
        _output("e1", "File has not been read yet. Read it first before editing it.")
    )
    adapter.sync(manager)
    (section,) = host.state.sections
    assert section.phase is SectionPhase.FAILED
    content = host._renderables[section.key]
    assert content.status == "failed"
    assert _plain(content).splitlines() == [
        "● Edited sample.txt",
        "  └ File has not been read yet. Read it first before editing it.",
    ]


def test_tool_summary_is_computed_by_the_panel_not_legacy_text():
    host, manager, adapter = _tool_host()
    manager.handle_tool_called(_call("g1", "glob_search", {"pattern": "*.py"}))
    manager.handle_tool_output(_output("g1", "[FILE] b.py (20 bytes)\n[FILE] a.py (24 bytes)"))
    adapter.sync(manager)
    adapter.finish()
    content = host._renderables[host.state.sections[0].key]
    assert content.summary is None
    assert _plain(content).splitlines() == ["● Searched *.py", "  └ 2 files"]


def test_consecutive_read_only_tools_become_one_explored_block():
    host, manager, adapter = _tool_host()
    manager.handle_text_delta(0, "Looking around.\n")
    manager.handle_tool_called(_call("r1", "read_file", {"path": "sample.txt"}))
    manager.handle_tool_output(_output("r1", "\n".join(f"{i:6d}|x" for i in range(1, 13))))
    adapter.sync(manager)
    tools = [s for s in host.state.sections if s.kind is SectionKind.TOOL]
    assert len(tools) == 1 and tools[0].phase is SectionPhase.LIVE  # may still grow
    assert _plain(host._renderables[tools[0].key]).splitlines()[0] == "● Read sample.txt"

    manager.handle_tool_called(_call("r2", "grep_search", {"pattern": "def "}))
    manager.handle_tool_called(_call("r3", "glob_search", {"pattern": "**/*.py"}))
    manager.handle_tool_output(_output("r2", "a.py\nb.py"))
    manager.handle_tool_output(_output("r3", "[FILE] a.py (1 bytes)"))
    adapter.sync(manager)
    tools = [s for s in host.state.sections if s.kind is SectionKind.TOOL]
    assert len(tools) == 1
    assert _plain(host._renderables[tools[0].key]).splitlines() == [
        "● Explored",
        "  └ Read sample.txt (12 lines)",
        '    Searched "def " (2 files)',
        "    Searched **/*.py (1 file)",
    ]

    # A non-read tool ends (seals) the group and gets its own block.
    manager.handle_tool_called(_call("s1", "run_shell", {"command": "ls"}))
    adapter.sync(manager)
    tools = [s for s in host.state.sections if s.kind is SectionKind.TOOL]
    assert [s.phase for s in tools] == [SectionPhase.COMPLETE, SectionPhase.LIVE]
    manager.handle_tool_output(_output("s1", "a\nb"))
    manager.handle_tool_called(_call("r4", "read_file", {"path": "late.txt"}))
    manager.handle_tool_output(_output("r4", "     1|x"))
    adapter.finish()
    tools = [s for s in host.state.sections if s.kind is SectionKind.TOOL]
    assert len(tools) == 3
    assert all(s.phase.terminal for s in tools)
    assert _plain(host._renderables[tools[2].key]).splitlines()[0] == "● Read late.txt"


def test_text_between_reads_splits_explored_groups():
    host, manager, adapter = _tool_host()
    manager.handle_tool_called(_call("r1", "read_file", {"path": "a"}))
    manager.handle_tool_output(_output("r1", "     1|x"))
    manager.handle_text_delta(0, "Now the other one.\n")
    manager.handle_tool_called(_call("r2", "read_file", {"path": "b"}))
    manager.handle_tool_output(_output("r2", "     1|x"))
    adapter.sync(manager)
    adapter.finish()
    tools = [s for s in host.state.sections if s.kind is SectionKind.TOOL]
    assert len(tools) == 2
    assert [_plain(host._renderables[s.key]).splitlines()[0] for s in tools] == [
        "● Read a",
        "● Read b",
    ]


def test_consecutive_plan_updates_keep_only_the_latest_live_block():
    host, manager, adapter = _tool_host()
    first = [{"content": "Plan", "status": "in_progress"}]
    second = [{"content": "Plan", "status": "completed"}]
    manager.handle_tool_called(_call("t1", "todo_write", {"todos": first}))
    manager.handle_tool_output(_output("t1", "Updated Plan\n  └ □ Plan"))
    adapter.sync(manager)
    assert len(host.state.sections) == 1
    manager.handle_tool_called(_call("t2", "todo_write", {"todos": second}))
    manager.handle_tool_output(_output("t2", "Updated Plan\n  └ ✔ Plan"))
    adapter.sync(manager)
    adapter.finish()
    (section,) = host.state.sections
    assert section.source_id == "t2"
    assert _plain(host._renderables[section.key]).splitlines() == [
        "● Updated plan",
        "  └ ☑ Plan",
    ]


def test_running_tool_shows_live_elapsed_and_duration_excludes_approval_wait():
    host, manager, adapter = _tool_host()
    clock = [100.0]
    adapter._clock = lambda: clock[0]
    manager.handle_tool_called(_call("s1", "run_shell", {"command": "sleep 5"}))
    tracker = manager.active_tool_calls["s1"]
    tracker.started_at = 100.0
    adapter.sync(manager)
    key = host.state.sections[0].key
    assert _plain(host._renderables[key]).splitlines()[0] == "● Ran sleep 5"
    clock[0] = 102.4
    adapter.sync(manager)
    assert _plain(host._renderables[key]).splitlines()[0] == "● Ran sleep 5 · 2s"
    revision = host.state.section(key).revision
    clock[0] = 102.9  # same whole second: no new revision
    adapter.sync(manager)
    assert host.state.section(key).revision == revision

    host.state.begin_interaction("approval-1", "Allow?")
    clock[0] = 103.0
    adapter.sync(manager)
    clock[0] = 113.0
    host.state.finish_interaction("approval-1")
    adapter.sync(manager)
    manager.handle_tool_output(_output("s1", "done"))
    tracker.finished_at = 114.5
    clock[0] = 114.5
    adapter.finish()
    content = host._renderables[key]
    assert content.duration == pytest.approx(4.5)
    assert _plain(content).splitlines()[0] == "● Ran sleep 5 · 4.5s"


def test_live_timer_ticks_while_tools_run_and_stops_after_finish():
    import asyncio

    async def scenario():
        host, manager, adapter = _tool_host()
        manager.handle_tool_called(_call("s1", "run_shell", {"command": "sleep 5"}))
        adapter.sync(manager)
        assert adapter._tick_handle is not None
        manager.handle_tool_output(_output("s1", "done"))
        adapter.finish()
        assert adapter._tick_handle is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "phase,status,action",
    [
        (SectionPhase.CANCELLED, "cancelled", "Cancelled"),
        (SectionPhase.FAILED, "interrupted", "Interrupted"),
    ],
)
def test_sealed_subagent_group_never_freezes_running_rows(phase, status, action):
    """J11: a turn ended while children run seals rows with a terminal status.

    The children's own terminal events can arrive only after the parent turn
    settles (the sealed block is immutable), so the seal itself must not keep
    ``Working`` rows or a still-counting elapsed time.
    """
    from koder_agent.core.display_context import SubagentDisplayEvent, SubagentDisplayIdentity

    host, manager, adapter = _tool_host()
    clock = [10.0]
    adapter._clock = lambda: clock[0]
    manager.handle_tool_called(_call("parent", "task_delegate", {"tasks": []}))
    done = SubagentDisplayIdentity("g", "child-a", "Finished child", "parent", 0)
    busy = SubagentDisplayIdentity("g", "child-b", "Busy child", "parent", 1)
    manager.handle_subagent_event(SubagentDisplayEvent(done, "started"))
    manager.handle_subagent_event(SubagentDisplayEvent(busy, "started"))
    manager.handle_subagent_event(SubagentDisplayEvent(busy, "tool_started", "read_file"))
    manager.handle_subagent_event(SubagentDisplayEvent(done, "failed", detail="boom"))
    adapter.sync(manager)
    clock[0] = 14.0
    adapter.finish(phase)
    group = next(s for s in host.state.sections if s.source_id == "g")
    assert group.phase is phase
    content = host._renderables[group.key]
    assert [row["status"] for row in content.agents] == ["failed", status]
    rows = _plain(content).splitlines()
    assert rows == [
        "  ● Finished child · Failed",
        f"  ● Busy child · {action} · 4.0s",
    ]
    # A late terminal event cannot rewrite the sealed block.
    manager.handle_subagent_event(SubagentDisplayEvent(busy, "completed"))
    clock[0] = 20.0
    adapter.sync(manager)
    assert host._renderables[group.key] is content


def test_subagent_rows_have_elapsed_actions_and_details_with_final_answers():
    from koder_agent.core.display_context import SubagentDisplayEvent, SubagentDisplayIdentity

    host, manager, adapter = _tool_host()
    clock = [10.0]
    adapter._clock = lambda: clock[0]
    tasks = [
        {"description": "Inspect sample alpha", "prompt": "a"},
        {"description": "Inspect sample beta", "prompt": "b"},
    ]
    manager.handle_tool_called(_call("parent", "task_delegate", {"tasks": tasks}))
    alpha = SubagentDisplayIdentity("g", "child-a", "Inspect sample alpha", "parent", 0)
    beta = SubagentDisplayIdentity("g", "child-b", "Inspect sample beta", "parent", 1)
    manager.handle_subagent_event(SubagentDisplayEvent(alpha, "started"))
    manager.handle_subagent_event(SubagentDisplayEvent(beta, "started"))
    manager.handle_subagent_event(SubagentDisplayEvent(alpha, "tool_started", "read_file"))
    adapter.sync(manager)
    clock[0] = 13.2
    adapter.sync(manager)
    group = next(s for s in host.state.sections if s.source_id == "g")
    rows = _plain(host._renderables[group.key]).splitlines()
    assert rows == [
        "  ● Inspect sample alpha · Read · 3s",
        "  ● Inspect sample beta · Working · 3s",
    ]
    manager.handle_subagent_event(SubagentDisplayEvent(alpha, "tool_finished", "read_file"))
    manager.handle_subagent_event(SubagentDisplayEvent(alpha, "completed"))
    manager.handle_subagent_event(SubagentDisplayEvent(beta, "completed"))
    clock[0] = 15.0
    manager.handle_tool_output(
        _output(
            "parent",
            "## Task 1: Inspect sample alpha\n\nalpha says 12 lines\n\n"
            "## Task 2: Inspect sample beta\n\nbeta agrees\n\n",
        )
    )
    adapter.finish()
    content = host._renderables[group.key]
    rows = _plain(content).splitlines()
    assert rows[0] == "  ● Inspect sample alpha · Done · 1 tool use · 5.0s"
    details = _plain(content, detail=True)
    assert "Tools: read_file" in details
    assert "alpha says 12 lines" in details and "beta agrees" in details
    assert details.index("alpha says") < details.index("Inspect sample beta · Done")
    assert "child-a" not in details  # internal IDs are debug-only
    parent = next(s for s in host.state.sections if s.source_id == "parent")
    assert _plain(host._renderables[parent.key]).splitlines() == ["● Agent 2 tasks"]
