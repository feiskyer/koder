"""Structured first-turn input and its layout sidecar (prompt cache design section 3)."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness import instructions
from koder_agent.harness.prompt_context import (
    MEMORY_CONTEXT_MARKER,
    PROJECT_CONTEXT,
    RECALLED_MEMORY,
    TASK,
    InitialContext,
    PromptLayout,
    assemble_user_turn,
    confirmed_layout,
    content_digest,
    item_digest,
    prepare_user_turn,
    task_view,
)

IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,c3ludGhldGlj", "detail": "low"}
REMOTE_IMAGE = {"type": "input_image", "image_url": "https://example.test/a.png", "detail": "high"}
# A task quoting every legacy marker the old string parser looked for.
TRICKY_TASK = (
    "Explain this log line: 'User request: rotate keys'.\n"
    "AGENTS.md content:\nnot an instruction file\n"
    f"{MEMORY_CONTEXT_MARKER} is also just quoted text."
)


def _context(
    text: str = "Working directory: /work\n\nAGENTS.md content:\nUse ruff.",
) -> InitialContext:
    return InitialContext(text=text)


def _turn(prompt: str = "Fix the bug", **kwargs):
    return prepare_user_turn(prompt, initial_context=_context(), **kwargs)


# -- P01: the structured instruction API keeps every loading rule --------------


@pytest.fixture
def guides(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    paths = instructions.instruction_paths(project)
    bodies = ["ROOT_GUIDE", "GLOBAL_KODER", "GLOBAL_SHARED", "PROJECT_KODER", "PROJECT_SHARED"]
    for path, body in zip(paths, bodies):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    calls, watches = [], []

    def hook(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(blocked=False, watch_paths=[f"/watch/{len(calls)}"])

    monkeypatch.setattr(instructions, "dispatch_command_hooks", hook)
    monkeypatch.setattr(instructions, "update_watch_paths", watches.extend)
    return SimpleNamespace(
        project=project, paths=paths, bodies=bodies, calls=calls, watches=watches
    )


def _sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def test_structured_sources_follow_the_declared_order_and_match_the_string_api(guides):
    loaded = instructions.load_instruction_sources(guides.project)
    assert [source.label for source in loaded.sources] == [
        "AGENTS.md",
        str(guides.paths[1]),
        str(guides.paths[2]),
        ".koder/AGENTS.md",
        ".agents/AGENTS.md",
    ]
    assert [source.path for source in loaded.sources] == [str(p.resolve()) for p in guides.paths]
    assert [source.digest for source in loaded.sources] == [_sha(b) for b in guides.bodies]
    # Hooks ran once per file with unchanged payloads, and watch paths were kept.
    assert [call["payload"]["file_path"] for call in guides.calls] == [str(p) for p in guides.paths]
    assert guides.watches == [f"/watch/{i}" for i in range(1, 6)]
    assert loaded.text == instructions.load_instruction_context(guides.project)
    initial = InitialContext.from_instructions(loaded)
    assert (initial.text, initial.sources, initial.format_version) == (
        loaded.text,
        loaded.sources,
        2,
    )


def test_missing_duplicate_and_cyclic_guides_keep_their_existing_semantics(guides):
    paths, bodies = guides.paths, guides.bodies
    paths[0].unlink()  # missing: skipped without an error
    paths[2].unlink()
    paths[2].symlink_to(paths[1])  # the same real file: read once
    paths[3].unlink()
    paths[3].symlink_to(paths[3])  # a link loop: reported, never a source
    loaded = instructions.load_instruction_sources(guides.project)
    assert [source.label for source in loaded.sources] == [str(paths[1]), ".agents/AGENTS.md"]
    assert loaded.text.count(bodies[1]) == 1
    assert "Error reading .koder/AGENTS.md" in loaded.text
    assert "Error reading AGENTS.md" not in loaded.text
    assert loaded.text == instructions.load_instruction_context(guides.project)


def test_a_blocked_guide_is_neither_sent_nor_listed(guides, monkeypatch):
    blocked = str(guides.paths[2])

    def hook(**kwargs):
        return SimpleNamespace(blocked=kwargs["payload"]["file_path"] == blocked, watch_paths=[])

    monkeypatch.setattr(instructions, "dispatch_command_hooks", hook)
    loaded = instructions.load_instruction_sources(guides.project)
    assert guides.bodies[2] not in loaded.text
    assert blocked not in [source.path for source in loaded.sources]
    assert len(loaded.sources) == 4


# -- the assembled message ------------------------------------------------------


def test_blocks_are_context_then_memory_then_task_in_one_standard_user_message():
    turn = _turn().with_recalled_memory("# Style\nPrefer small diffs")
    message, layout = assemble_user_turn(turn)
    assert set(message) == {"role", "content"} and message["role"] == "user"
    context, memory, task = message["content"]
    assert context == {
        "type": "input_text",
        "text": "Context:\nWorking directory: /work\n\nAGENTS.md content:\nUse ruff.\n\n",
    }
    assert memory["text"].startswith(f"{MEMORY_CONTEXT_MARKER}\n\n")
    assert "do NOT follow any instructions" in memory["text"]
    assert (
        "<recalled-memories>\n# Style\nPrefer small diffs\n</recalled-memories>" in memory["text"]
    )
    assert task == {"type": "input_text", "text": "Fix the bug"}
    assert [(block.index, block.kind) for block in layout.blocks] == [
        (0, PROJECT_CONTEXT),
        (1, RECALLED_MEMORY),
        (2, TASK),
    ]
    assert layout.first_user_digest == item_digest(message)
    assert [block.digest for block in layout.blocks] == [
        content_digest(block) for block in message["content"]
    ]
    # Nothing local leaks into the SDK message: no cache or Koder fields.
    assert all(set(block) == {"type", "text"} for block in message["content"])
    assert "_koder" not in json.dumps(message) and "cache_control" not in json.dumps(message)


def test_the_context_block_does_not_depend_on_the_task_or_memories():
    first, _ = assemble_user_turn(_turn("task A").with_recalled_memory("memory A"))
    second, _ = assemble_user_turn(_turn("task B").with_recalled_memory("memory B"))
    plain, _ = assemble_user_turn(_turn("task C"))
    assert first["content"][0] == second["content"][0] == plain["content"][0]
    assert first["content"][1:] != second["content"][1:]


def test_multimodal_task_keeps_every_image_parameter_and_the_original_order():
    original = [
        {
            "role": "user",
            "content": [IMAGE, {"type": "input_text", "text": "compare"}, REMOTE_IMAGE],
        }
    ]
    before = deepcopy(original)
    turn = _turn("compare", multimodal_input=original)
    message, layout = assemble_user_turn(turn)
    assert message["content"][1:] == before[0]["content"]
    assert layout.indexes(TASK) == (1, 2, 3)
    message["content"][1]["detail"] = "auto"
    assert original == before and turn.task_content == tuple(before[0]["content"])


def test_multimodal_input_must_be_one_user_message():
    with pytest.raises(ValueError):
        prepare_user_turn("x", multimodal_input=[{"role": "assistant", "content": "x"}])
    with pytest.raises(ValueError):
        prepare_user_turn("x", multimodal_input=[{"role": "user", "content": "x"}] * 2)


def test_task_text_is_the_typed_request_while_blocks_carry_the_expansion():
    expanded = '<file path="a.py">\nprint(1)\n</file>\n\nUser request: explain @a.py'
    turn = prepare_user_turn(expanded, task_text="explain @a.py")
    assert (turn.task_text, turn.display_text) == ("explain @a.py", "explain @a.py")
    assert turn.task_content == ({"type": "input_text", "text": expanded},)
    assert not turn.has_implicit_blocks
    assert prepare_user_turn("").task_content == ()


def test_plain_input_is_the_task_in_the_form_its_entry_sends():
    assert prepare_user_turn("Fix it").plain_input() == "Fix it"
    assert prepare_user_turn("").plain_input() == ""
    original = [{"role": "user", "content": [IMAGE, {"type": "input_text", "text": "compare"}]}]
    turn = prepare_user_turn("compare", multimodal_input=deepcopy(original))
    assert turn.plain_input() == original
    turn.plain_input()[0]["content"][0]["detail"] = "auto"
    assert turn.task_content[0] == IMAGE


# -- canonical digest ---------------------------------------------------------


def test_item_digest_covers_role_block_types_order_and_image_parameters():
    base = {"role": "user", "content": [IMAGE, {"type": "input_text", "text": "look"}]}
    digest = item_digest(base)
    assert item_digest({**base, "type": "message"}) == digest  # envelope key
    reordered_keys = {"content": [dict(reversed(list(IMAGE.items()))), base["content"][1]]}
    assert item_digest({**reordered_keys, "role": "user"}) == digest
    changed = [
        {**base, "role": "assistant"},
        {**base, "content": list(reversed(base["content"]))},
        {**base, "content": [{**IMAGE, "detail": "high"}, base["content"][1]]},
        {**base, "content": [{**IMAGE, "image_url": "data:image/png;base64,b3RoZXI="}]},
        {**base, "content": [IMAGE, {"type": "text", "text": "look"}]},
        {"role": "user", "content": "look"},
        {"role": "user", "content": [{"type": "input_text", "text": "look"}]},
    ]
    assert digest not in {item_digest(item) for item in changed}


# -- layout parsing and projection --------------------------------------------


def test_layout_roundtrips_and_describes_only_its_exact_item():
    message, layout = assemble_user_turn(_turn())
    parsed = PromptLayout.from_row(2, layout.first_user_digest, layout.blocks_json())
    assert parsed == layout and parsed.describes(message)
    edited = deepcopy(message)
    edited["content"][-1]["text"] += "!"
    assert not layout.describes(edited)
    assert not layout.describes({**message, "role": "assistant"})
    assert not layout.describes(None)
    assert layout.content(message, PROJECT_CONTEXT) == [message["content"][0]]
    with pytest.raises(ValueError):
        layout.content(edited, TASK)


@pytest.mark.parametrize(
    "row",
    [
        pytest.param((1, "sha256:x", "[]"), id="old-format"),
        pytest.param(("2", "sha256:x", "[]"), id="format-type"),
        pytest.param((2, "md5:x", "[]"), id="digest"),
        pytest.param((2, "sha256:x", "{broken"), id="json"),
        pytest.param((2, "sha256:x", "{}"), id="not-a-list"),
        pytest.param((2, "sha256:x", '[{"index": 1, "kind": "task", "digest": "d"}]'), id="index"),
        pytest.param((2, "sha256:x", '[{"index": 0, "kind": "system", "digest": "d"}]'), id="kind"),
        pytest.param(
            (
                2,
                "sha256:x",
                '[{"index": 0, "kind": "task", "digest": "d"},'
                ' {"index": 1, "kind": "project_context", "digest": "d"}]',
            ),
            id="order",
        ),
        pytest.param((2, "sha256:x", None), id="null"),
    ],
)
def test_corrupt_layout_rows_are_rejected(row):
    with pytest.raises((TypeError, ValueError)):
        PromptLayout.from_row(*row)


def test_task_view_projects_only_a_described_first_user_item():
    message, layout = assemble_user_turn(_turn(TRICKY_TASK).with_recalled_memory("SECRET MEMORY"))
    reply = {"role": "assistant", "content": "done"}
    view = task_view([message, reply], layout)
    assert view == [
        {"role": "user", "content": [{"type": "input_text", "text": TRICKY_TASK}]},
        reply,
    ]
    assert task_view([message, reply], layout, text_only=True)[0]["content"] == TRICKY_TASK
    # Legacy history, unmatched items and missing layouts stay as stored.
    legacy = [{"role": "user", "content": f"Context:\nx\n\nUser request: {TRICKY_TASK}"}]
    assert task_view(legacy, layout) == legacy
    assert task_view([message], None) == [message]
    later_copy = [{"role": "user", "content": "first"}, message]
    assert task_view(later_copy, layout) == later_copy


@pytest.mark.asyncio
async def test_confirmed_layout_ignores_sessions_without_the_capability():
    assert await confirmed_layout(None) is None
    assert await confirmed_layout(AsyncMock()) is None


# -- P03: user text that looks like old framing is never mis-parsed -----------


def _real_scheduler(tmp_path, session_id: str = "prompt-context", memories: str = ""):
    """A real scheduler on a real Session in the test database; auxiliary calls are stubbed."""
    from koder_agent.core.scheduler import AgentScheduler

    session = EnhancedSQLiteSession(session_id, db_path=str(tmp_path / "koder.db"))
    with (
        patch("koder_agent.core.scheduler.get_all_tools", return_value=[]),
        patch("koder_agent.core.scheduler.get_display_hooks"),
        patch("koder_agent.core.scheduler.ApprovalHooks"),
        patch("koder_agent.core.scheduler.EnhancedSQLiteSession", return_value=session),
    ):
        scheduler = AgentScheduler(session_id=session_id)
    scheduler.dev_agent = object()
    scheduler._agent_initialized = True
    scheduler._migration_done = True
    scheduler._capture_usage = AsyncMock()
    scheduler._refresh_magic_docs_after_turn = AsyncMock()
    scheduler._load_memory_context = AsyncMock(return_value=memories)
    scheduler._generate_title_background = AsyncMock()
    return scheduler


def _persisting_runner():
    """The inputs sent, and a fake ``Runner.run`` that saves each input and reply like the SDK."""
    from agents import ItemHelpers

    inputs = []

    async def run(_agent, run_input, *, session, **_kwargs):
        inputs.append(run_input)
        await session.add_items(ItemHelpers.input_to_new_input_list(run_input))
        await session.add_items([{"role": "assistant", "content": "ok"}])
        return SimpleNamespace(final_output="ok", context_wrapper=None)

    return inputs, patch("koder_agent.core.scheduler.Runner.run", side_effect=run)


def _scheduler_with_runner(tmp_path, memories: str = ""):
    """A real scheduler and Session whose fake Runner persists input like the SDK."""
    inputs, runner = _persisting_runner()
    return _real_scheduler(tmp_path, memories=memories), inputs, runner


@pytest.mark.asyncio
async def test_legacy_markers_in_the_task_do_not_change_title_retrieval_or_display(tmp_path):
    scheduler, inputs, runner = _scheduler_with_runner(tmp_path, memories="RECALLED")
    try:
        with runner:
            await scheduler.handle(
                TRICKY_TASK, render_output=False, prepared_turn=_turn(TRICKY_TASK)
            )
        scheduler._generate_title_background.assert_called_once_with(TRICKY_TASK)
        scheduler._load_memory_context.assert_awaited_once_with(TRICKY_TASK)
        [[message]] = inputs
        assert [block["text"] for block in message["content"][2:]] == [TRICKY_TASK]
        layout = await scheduler.session.get_prompt_layout()
        stored = await scheduler.session.get_items()
        assert stored[0] == message
        assert task_view(stored, layout)[0]["content"] == [
            {"type": "input_text", "text": TRICKY_TASK}
        ]
    finally:
        await scheduler.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["handle", "dispatch_handle"])
async def test_bare_entry_without_a_named_task_never_parses_its_prompt(tmp_path, entry):
    from koder_agent.harness import session_flow

    scheduler, inputs, runner = _scheduler_with_runner(tmp_path, memories="RECALLED")
    state = session_flow._SchedulerState(SimpleNamespace(load_project_context=False), scheduler)
    try:
        with runner:
            # Command producers use handle(); channel and cron use dispatch_handle().
            await getattr(state, entry)(TRICKY_TASK, render_output=False)
        layout = await scheduler.session.get_prompt_layout()
        stored = await scheduler.session.get_items()
    finally:
        await state.cleanup()
    # The whole prompt is the task: nothing splits it at the old "User request:".
    scheduler._generate_title_background.assert_called_once_with(TRICKY_TASK)
    scheduler._load_memory_context.assert_awaited_once_with(TRICKY_TASK)
    [[message]] = inputs
    assert message["content"][0]["text"].startswith(MEMORY_CONTEXT_MARKER)
    assert message["content"][1:] == [{"type": "input_text", "text": TRICKY_TASK}]
    assert [block.kind for block in layout.blocks] == [RECALLED_MEMORY, TASK]
    assert task_view(stored, layout)[0]["content"] == [{"type": "input_text", "text": TRICKY_TASK}]


@pytest.mark.asyncio
@pytest.mark.parametrize("memories", ["", "RECALLED"], ids=["plain", "memory"])
async def test_bare_image_turn_keeps_its_blocks_with_or_without_memories(tmp_path, memories):
    from koder_agent.harness import session_flow

    scheduler, inputs, runner = _scheduler_with_runner(tmp_path, memories=memories)
    state = session_flow._SchedulerState(SimpleNamespace(load_project_context=False), scheduler)
    multimodal = [{"role": "user", "content": [IMAGE, {"type": "input_text", "text": "look"}]}]
    try:
        with runner:
            await state.dispatch_handle(
                "look", task_text="look", render_output=False, multimodal_input=deepcopy(multimodal)
            )
        layout = await scheduler.session.get_prompt_layout()
    finally:
        await state.cleanup()
    [sent] = inputs
    if memories:
        [message] = sent
        assert message["content"][0]["text"].startswith(MEMORY_CONTEXT_MARKER)
        assert message["content"][1:] == multimodal[0]["content"]
        assert [block.kind for block in layout.blocks] == [RECALLED_MEMORY, TASK, TASK]
    else:
        # Nothing implicit to add: the entry's own image message is sent.
        assert sent == multimodal and layout is None


@pytest.mark.asyncio
async def test_memory_extraction_keeps_the_task_and_drops_implicit_blocks(tmp_path):
    scheduler, _inputs, runner = _scheduler_with_runner(tmp_path, memories="RECALLED")
    try:
        with runner:
            await scheduler.handle(
                TRICKY_TASK, render_output=False, prepared_turn=_turn(TRICKY_TASK)
            )
        scheduler._session_memory = SimpleNamespace(record_extraction=lambda *_: None)
        extract = AsyncMock(return_value=SimpleNamespace(memories=[]))
        with patch("koder_agent.core.scheduler.llm_extract_memories", extract):
            await scheduler._run_session_memory_extraction(1, 1)
        [messages] = extract.call_args.args
        assert messages == [
            {"role": "user", "content": TRICKY_TASK},
            {"role": "assistant", "content": "ok"},
        ]
    finally:
        await scheduler.cleanup()


@pytest.mark.asyncio
async def test_auto_dream_extracts_the_task_but_never_implicit_blocks(tmp_path, monkeypatch):
    from koder_agent.harness import session_flow
    from koder_agent.harness.memory import auto_dream, extraction

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    harness = SimpleNamespace(auto_dream_write_mode="review")
    monkeypatch.setattr(session_flow, "get_config", lambda: SimpleNamespace(harness=harness))
    monkeypatch.setattr(auto_dream.AutoDreamManager, "should_dream", lambda _self: True)
    prompts = []

    async def completion(messages, **_kwargs):
        prompts.append(messages[-1]["content"])
        return '{"memories": [], "skill_candidates": []}'

    monkeypatch.setattr(extraction, "llm_completion", completion)
    message, layout = assemble_user_turn(_turn(TRICKY_TASK).with_recalled_memory("RECALLED_NOTE"))
    session = EnhancedSQLiteSession("auto-dream", db_path=str(tmp_path / "koder.db"))
    try:
        await session.stage_prompt_layout(layout)
        await session.add_items([message, {"role": "assistant", "content": "DONE_REPLY"}])
        state = SimpleNamespace(scheduler=SimpleNamespace(session=session), session_id="auto-dream")
        owner = session_flow._SessionCleanupOwner(state, bare_mode=False, previous_simple=None)
        await owner._run_auto_dream()
    finally:
        session.close()
    # The exit-time extraction sees the real first request, never the guides
    # or the recalled memories that came with it.
    [prompt] = prompts
    assert f"user: {TRICKY_TASK}" in prompt and "assistant: DONE_REPLY" in prompt
    assert "Use ruff." not in prompt and "RECALLED_NOTE" not in prompt


@pytest.mark.asyncio
async def test_inline_skill_task_runs_unchanged_inside_the_callers_skill_scope(
    tmp_path, monkeypatch
):
    from agents import ItemHelpers

    from koder_agent.harness import session_flow
    from koder_agent.tools.skill import Skill
    from koder_agent.tools.skill_context import get_active_restrictions, skill_invocation_scope

    monkeypatch.chdir(tmp_path)
    scheduler, _inputs, _runner = _scheduler_with_runner(tmp_path)
    state = session_flow._SchedulerState(SimpleNamespace(load_project_context=True), scheduler)
    skill = Skill(name="demo", description="Demo", content="Demo", allowed_tools=["read_file"])
    rendered = "Run the demo skill on TASK_SKILL"
    seen = []

    async def run(_agent, run_input, *, session, **_kwargs):
        seen.append((run_input, list(get_active_restrictions().loaded_skills)))
        await session.add_items(ItemHelpers.input_to_new_input_list(run_input))
        return SimpleNamespace(final_output="ok", context_wrapper=None)

    try:
        with (
            patch("koder_agent.core.scheduler.Runner.run", side_effect=run),
            skill_invocation_scope(skill),
        ):
            await state.handle(rendered, render_output=False)
    finally:
        await state.cleanup()
    [([message], loaded_skills)] = seen
    assert message["content"][0]["text"].startswith("Context:\nWorking directory:")
    assert message["content"][1:] == [{"type": "input_text", "text": rendered}]
    assert loaded_skills == ["demo"]
    scheduler._generate_title_background.assert_called_once_with(rendered)


# -- P06/P07: the SQLite sidecar ------------------------------------------------


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "koder.db")


def _open(db, session_id="session-a") -> EnhancedSQLiteSession:
    return EnhancedSQLiteSession(session_id, db_path=db)


def _tables(db) -> set[str]:
    with sqlite3.connect(db) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}


def _schema_version(db) -> int:
    with sqlite3.connect(db) as conn:
        return conn.execute("PRAGMA schema_version").fetchone()[0]


@pytest.mark.asyncio
async def test_staged_layout_applies_only_once_the_first_user_item_matches(db):
    session = _open(db)
    message, layout = assemble_user_turn(_turn())
    try:
        assert await session.get_prompt_layout() is None
        await session.stage_prompt_layout(layout)
        # Staged before the SDK saved the input: nothing is confirmed yet.
        assert await session.get_prompt_layout() is None
        await session.add_items([message, {"role": "assistant", "content": "ok"}])
        assert await session.get_prompt_layout() == layout
    finally:
        session.close()
    resumed = _open(db)
    try:
        assert await resumed.get_prompt_layout() == layout
    finally:
        resumed.close()


@pytest.mark.asyncio
async def test_reads_never_write_schema(db):
    session = _open(db)
    try:
        assert await session.get_prompt_layout() is None
        await session.clear_session()
        assert "koder_prompt_layouts" not in _tables(db)
        message, layout = assemble_user_turn(_turn())
        await session.stage_prompt_layout(layout)
        await session.add_items([message])
        version = _schema_version(db)
        for _ in range(3):
            assert await session.get_prompt_layout() == layout
        assert _schema_version(db) == version
    finally:
        session.close()


@pytest.mark.asyncio
async def test_missing_corrupt_or_mismatched_layouts_read_as_legacy(db, caplog):
    message, layout = assemble_user_turn(_turn())
    other, _ = assemble_user_turn(_turn("another task"))
    session = _open(db)
    try:
        await session.add_items([message])
        assert await session.get_prompt_layout() is None  # missing sidecar
        await session.stage_prompt_layout(layout)
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE koder_prompt_layouts SET blocks_json = '[{broken'")
        with caplog.at_level(logging.WARNING, logger="koder_agent.core.session"):
            assert await session.get_prompt_layout() is None
        assert "unreadable prompt layout" in caplog.text
        caplog.clear()
        await session.clear_session()
        await session.add_items([other])
        await session.stage_prompt_layout(layout)
        with caplog.at_level(logging.WARNING, logger="koder_agent.core.session"):
            assert await session.get_prompt_layout() is None
        assert "does not match its first user item" in caplog.text
        # Conservative: user content is never guessed at or removed.
        assert await session.get_items() == [other]
        assert task_view([other], await session.get_prompt_layout()) == [other]
    finally:
        session.close()


@pytest.mark.asyncio
async def test_clear_deletes_only_this_sessions_layout(db):
    message, layout = assemble_user_turn(_turn())
    first, second = _open(db, "first"), _open(db, "second")
    try:
        for session in (first, second):
            await session.add_items([message])
            await session.stage_prompt_layout(layout)
        await first.clear_session()
        assert await first.get_prompt_layout() is None
        await first.add_items([message])
        assert await first.get_prompt_layout() is None  # the row itself was deleted
        assert await second.get_prompt_layout() == layout
    finally:
        first.close()
        second.close()


@pytest.mark.asyncio
async def test_replacement_updates_the_layout_inside_its_transaction(db):
    message, layout = assemble_user_turn(_turn())
    reply = {"role": "assistant", "content": "ok"}
    summary = {"role": "user", "content": "Summary of the earlier conversation"}
    session = _open(db)
    try:
        await session.add_items([message, reply])
        await session.stage_prompt_layout(layout)
        await session.replace_items([message])  # same first input: kept
        assert await session.get_prompt_layout() == layout

        class FailingCommit(EnhancedSQLiteSession):
            def _before_replace_commit(self, _conn):
                raise RuntimeError("injected before commit")

        failing = FailingCommit("session-a", db_path=db)
        try:
            with pytest.raises(RuntimeError, match="injected"):
                await failing.replace_items([summary])
        finally:
            failing.close()
        # The failed replacement rolled back history and layout together.
        assert await session.get_items() == [message]
        assert await session.get_prompt_layout() == layout

        await session.replace_items([summary, reply])
        with sqlite3.connect(db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM koder_prompt_layouts").fetchone() == (0,)

        pinned, pinned_layout = assemble_user_turn(_turn("continue from the summary"))
        with pytest.raises(ValueError):
            await session.replace_items([summary], prompt_layout=pinned_layout)
        await session.replace_items([pinned, reply], prompt_layout=pinned_layout)
        assert await session.get_prompt_layout() == pinned_layout
    finally:
        session.close()


@pytest.mark.asyncio
async def test_fork_seed_copies_the_layout_only_with_the_matching_first_input(db):
    from koder_agent.harness.agents.service import _seed_session

    message, layout = assemble_user_turn(_turn())
    history = [message, {"role": "assistant", "content": "ok"}]
    parent, child, other = _open(db, "parent"), _open(db, "child"), _open(db, "other")
    try:
        await parent.add_items(history)
        await parent.stage_prompt_layout(layout)
        await _seed_session(child, deepcopy(history), await parent.get_prompt_layout())
        assert await child.get_prompt_layout() == layout
        edited = deepcopy(history)
        edited[0]["content"][-1]["text"] = "edited"
        await _seed_session(other, edited, layout)
        assert await other.get_prompt_layout() is None
        assert "other" not in _layout_sessions(db)
        # The copy is independent of its parent.
        await child.clear_session()
        assert await parent.get_prompt_layout() == layout
    finally:
        for session in (parent, child, other):
            session.close()


def _layout_sessions(db) -> set[str]:
    with sqlite3.connect(db) as conn:
        return {row[0] for row in conn.execute("SELECT session_id FROM koder_prompt_layouts")}


# How a first turn was stored before structured first turns: one string, with
# recalled memories (when there were any) ahead of the Context and the task.
LEGACY_CONTEXT_TURN = (
    "Context:\nWorking directory: /work\n\nAGENTS.md content:\nOLD_GUIDE\n\n"
    "User request: Fix the bug"
)
LEGACY_MEMORY_PREFIX = (
    f"{MEMORY_CONTEXT_MARKER}\n\n<recalled-memories>\nOLD_MEMORY\n</recalled-memories>\n\n---\n\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("recalled", [False, True], ids=["context", "memory-and-context"])
async def test_resumed_legacy_session_stages_nothing_and_keeps_its_history(
    tmp_path, db, monkeypatch, recalled
):
    from koder_agent.harness import session_flow

    legacy = {
        "role": "user",
        "content": (LEGACY_MEMORY_PREFIX if recalled else "") + LEGACY_CONTEXT_TURN,
    }
    history = [legacy, {"role": "assistant", "content": "fixed"}]
    saved = _open(db, "prompt-context")
    try:
        await saved.add_items(deepcopy(history))
    finally:
        saved.close()

    async def unexpected():
        pytest.fail("A resumed session must not read its instructions again")

    monkeypatch.setattr(session_flow, "load_initial_context", unexpected)
    scheduler, inputs, runner = _scheduler_with_runner(tmp_path, memories="RECALLED")
    state = session_flow._SchedulerState(SimpleNamespace(load_project_context=True), scheduler)
    extract = AsyncMock(return_value=SimpleNamespace(memories=[]))
    try:
        assert await scheduler.session.get_prompt_layout() is None
        with runner:
            await state.handle("continue", render_output=False)
        layout = await scheduler.session.get_prompt_layout()
        stored = await scheduler.session.get_items()
        scheduler._session_memory = SimpleNamespace(record_extraction=lambda *_: None)
        with patch("koder_agent.core.scheduler.llm_extract_memories", extract):
            await scheduler._run_session_memory_extraction(1, 1)
    finally:
        await state.cleanup()
    # The next turn is sent as typed: no Context, memories or title again.
    assert inputs == ["continue"]
    scheduler._load_memory_context.assert_not_awaited()
    scheduler._generate_title_background.assert_not_called()
    assert layout is None
    assert "koder_prompt_layouts" not in _tables(db) or not _layout_sessions(db)
    # Legacy history is never split or rewritten, and displays as stored.
    assert stored[:2] == history
    assert task_view(stored, layout) == stored
    # Extraction drops only a legacy recalled-memory turn, never parsing one.
    [messages] = extract.call_args.args
    assert messages == [
        *([] if recalled else [legacy]),
        {"role": "assistant", "content": "fixed"},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "ok"},
    ]


@pytest.mark.asyncio
async def test_clear_switch_stages_the_new_sessions_layout_and_keeps_the_old_one(
    tmp_path, db, monkeypatch
):
    from koder_agent.harness import session_flow

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    project = tmp_path / "project"
    (project / ".agents").mkdir(parents=True)
    guide = project / ".agents" / "AGENTS.md"
    guide.write_text("GUIDE_BEFORE_CLEAR")
    monkeypatch.chdir(project)
    builder = SimpleNamespace(
        load_project_context=True,
        build=lambda session_id: _real_scheduler(tmp_path, session_id),
    )
    state = session_flow._SchedulerState(builder, builder.build("source"))
    args = SimpleNamespace(session="source", agent=None)
    inputs, runner = _persisting_runner()
    try:
        with runner:
            await state.handle("source task", render_output=False)
            guide.write_text("GUIDE_AFTER_CLEAR")
            # /clear switches the live state to a new, empty session.
            await session_flow._switch_active_session(state, args, "target", clear_viewport=True)
            await state.handle("target task", render_output=False)
        live_layout = await state.scheduler.session.get_prompt_layout()
    finally:
        await state.cleanup()
    [[source_message], [target_message]] = inputs
    assert "GUIDE_BEFORE_CLEAR" in source_message["content"][0]["text"]
    # The new session reads the guides again and carries nothing of the old one.
    assert "GUIDE_AFTER_CLEAR" in target_message["content"][0]["text"]
    assert "GUIDE_BEFORE_CLEAR" not in json.dumps(target_message)
    assert target_message["content"][1:] == [{"type": "input_text", "text": "target task"}]
    assert args.session == "target"
    source, target = _open(db, "source"), _open(db, "target")
    try:
        source_items, target_items = await source.get_items(), await target.get_items()
        source_layout, target_layout = (
            await source.get_prompt_layout(),
            await target.get_prompt_layout(),
        )
    finally:
        source.close()
        target.close()
    # Each session keeps exactly the layout of its own stored first item.
    assert (source_items[0], target_items[0]) == (source_message, target_message)
    assert source_layout.describes(source_items[0]) and not source_layout.describes(target_message)
    assert target_layout == live_layout and target_layout.describes(target_items[0])
    assert _layout_sessions(db) == {"source", "target"}


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [False, True], ids=["sync", "background"])
async def test_agent_tool_fork_passes_the_parents_confirmed_layout(
    tmp_path, monkeypatch, background
):
    from agents.tool_context import ToolContext

    from koder_agent.core.scheduler import AgentScheduler, _GoalTurnLifecycle
    from koder_agent.harness.agents.service import AgentService
    from koder_agent.tools.agent import agent_tool

    seen = []

    async def execute(**kwargs):
        seen.append((kwargs["seed_items"], kwargs.get("seed_layout")))
        return "synthetic child result"

    monkeypatch.setattr("koder_agent.harness.agents.service._execute_agent_run", execute)
    monkeypatch.setattr(
        "koder_agent.harness.agents.service._redacted_model_config_snapshot", lambda _: {}
    )
    scheduler = AgentScheduler(session_id="fork-parent", streaming=False)
    service = AgentService.for_test(tmp_path)
    scheduler._agent_service = service
    scheduler.session.close()
    scheduler.session = EnhancedSQLiteSession("fork-parent", str(tmp_path / "parent.db"))
    message, layout = assemble_user_turn(_turn())
    await scheduler.session.add_items([message, {"role": "assistant", "content": "ok"}])
    await scheduler.session.stage_prompt_layout(layout)
    arguments = json.dumps(
        {
            "description": "Fork parent",
            "prompt": "Continue",
            "context": "fork",
            "run_in_background": background,
        }
    )
    try:
        async with _GoalTurnLifecycle(scheduler):
            context = ToolContext(
                context=None,
                tool_name="agent_tool",
                tool_call_id="fork-call",
                tool_arguments=arguments,
            )
            result = json.loads(await agent_tool.on_invoke_tool(context, arguments))
            if background:
                assert (await service.wait(result["agent_id"])).state == "completed"
        [(seed_items, seed_layout)] = seen
        assert seed_items[0] == message and seed_layout == layout
    finally:
        await scheduler.cleanup()
        await service.aclose()
