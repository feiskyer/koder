"""Compaction retains actual input shapes and never rewrites a valid no-op."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.memory import compact
from koder_agent.harness.prompt_context import (
    InitialContext,
    assemble_user_turn,
    prepare_user_turn,
)
from koder_agent.utils.image_input import build_multimodal_input


@pytest.fixture(params=["responses", "chat"])
def image_turn(tmp_path, request):
    path = tmp_path / "synthetic.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic-image")
    message = build_multimodal_input("Exact image-related user intent", [str(path)])[0]
    if request.param == "chat":
        message = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": message["content"][0]["image_url"]}},
                {"type": "text", "text": message["content"][1]["text"]},
            ],
        }
    return message


def _tool_pair():
    return [
        {"type": "function_call", "call_id": "complete", "name": "read_file", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "complete", "output": "synthetic"},
    ]


@pytest.mark.asyncio
async def test_recent_multimodal_turn_stays_verbatim(monkeypatch, image_turn):
    history = [
        *[{"role": "user", "content": f"old text {index}"} for index in range(8)],
        image_turn,
    ]
    original = deepcopy(history)
    completion = AsyncMock(return_value="<summary>Older messages.</summary>")
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=1)

    assert result.kept_messages == [image_turn]
    assert "Exact image-related user intent" not in completion.await_args.args[0][0]["content"]
    assert history == original


@pytest.mark.asyncio
async def test_old_multimodal_text_reaches_summary_without_image_payload(monkeypatch, image_turn):
    history = [image_turn, {"role": "user", "content": "latest text"}]
    original = deepcopy(history)
    completion = AsyncMock(return_value="<summary>Older image discussion.</summary>")
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=1)

    source = completion.await_args.args[0][0]["content"]
    assert "Exact image-related user intent" in source
    assert "[image]" in source
    assert "data:image" not in source
    assert result.kept_messages == history[-1:]
    assert history == original


@pytest.mark.parametrize("include_text", [False, True])
@pytest.mark.asyncio
async def test_minimal_multimodal_turn_is_a_verbatim_noop(monkeypatch, image_turn, include_text):
    message = deepcopy(image_turn)
    if not include_text:
        message["content"] = message["content"][:1]
    history = [message]
    completion = AsyncMock(side_effect=AssertionError("No summary is needed"))
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=1)

    assert result.summary is None
    assert compact.build_compacted_session_items(result) == history
    completion.assert_not_awaited()


@pytest.mark.parametrize(
    "instruction_roles",
    [[], ["system"], ["developer"], ["system", "developer"]],
    ids=["no_instructions", "system", "developer", "both"],
)
@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.asyncio
async def test_compacted_multimodal_context_is_a_verbatim_noop(
    monkeypatch, image_turn, instruction_roles, with_tools
):
    history = [
        *[{"role": role, "content": f"{role} invariant"} for role in instruction_roles],
        {"role": "user", "content": "[Conversation compacted]\n\nOlder messages."},
        image_turn,
        *(_tool_pair() if with_tools else []),
    ]
    original = deepcopy(history)
    completion = AsyncMock(side_effect=AssertionError("No summary is needed"))
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=1)

    assert result.summary is None
    assert compact.build_compacted_session_items(result) == original
    assert history == original
    completion.assert_not_awaited()


@pytest.mark.parametrize("instruction_role", ["system", "developer"])
@pytest.mark.asyncio
async def test_compacted_typed_message_keeps_its_original_fields(monkeypatch, instruction_role):
    history = [
        {"role": instruction_role, "content": []},
        {"role": "user", "content": "[Conversation compacted]\n\nOlder messages."},
        {
            "type": "message",
            "role": "assistant",
            "id": "synthetic-message",
            "status": "completed",
            "content": [{"type": "output_text", "text": "exact answer", "annotations": []}],
        },
    ]
    original = deepcopy(history)
    completion = AsyncMock(side_effect=AssertionError("No summary is needed"))
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=1)

    assert result.summary is None
    assert compact.build_compacted_session_items(result) == original
    assert history == original
    completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_conversation_beyond_retention_budget_is_not_a_false_noop(
    monkeypatch, image_turn
):
    history = [
        {"role": "system", "content": "invariant"},
        {"role": "user", "content": "[Conversation compacted]\n\nOlder messages."},
        image_turn,
        {"role": "user", "content": "genuinely new work"},
    ]
    completion = AsyncMock(return_value="<summary>Older image discussion and summary.</summary>")
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=1)

    assert result.summary == "Older image discussion and summary."
    assert result.kept_messages == [history[0], history[-1]]
    assert "Exact image-related user intent" in completion.await_args.args[0][0]["content"]
    completion.assert_awaited_once()


# -- L01: the pinned project Context of a v2 first turn (design 7.2) ------------

CONTEXT_TEXT = "Working directory: /work\n\nAGENTS.md content:\nExact project instruction."
FIRST, LAYOUT = assemble_user_turn(
    prepare_user_turn("Exact first task", initial_context=InitialContext(CONTEXT_TEXT))
)
CONTEXT_BLOCK, TASK_BLOCK = FIRST["content"]
PINNED = {"role": "user", "content": [CONTEXT_BLOCK]}


def _answer(text):
    return {"role": "assistant", "content": text}


@pytest.mark.asyncio
async def test_l01_pinned_user_context_stays_verbatim_and_unsummarized(monkeypatch):
    history = [FIRST, *_tool_pair(), _answer("first answer"), *_turn("second")]
    original = deepcopy(history)
    completion = AsyncMock(return_value="<summary>Older work.</summary>")
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=2, layout=LAYOUT)

    # Still a user message, never promoted to system or developer.
    assert result.pinned_context == PINNED
    source = completion.await_args.args[0][0]["content"]
    assert "Exact first task" in source
    assert "Exact project instruction." not in source
    compacted = compact.build_compacted_session_items(result)
    assert compacted[0] == PINNED
    assert compacted[1] == {"role": "user", "content": "[Conversation compacted]\n\nOlder work."}
    assert compacted[2:] == history[-2:]
    assert compact.compacted_head_count(result) == 2
    layout = compact.compacted_prompt_layout(result)
    assert layout.describes(compacted[0])
    assert [block.kind for block in layout.blocks] == ["project_context"]
    assert history == original


def _turn(name):
    return [{"role": "user", "content": f"{name} intent"}, _answer(f"{name} answer")]


@pytest.mark.asyncio
async def test_l01_complete_tool_pairs_and_images_survive_the_pinned_compaction(
    monkeypatch, image_turn
):
    first, layout = assemble_user_turn(
        prepare_user_turn(
            "",
            multimodal_input=[image_turn],
            initial_context=InitialContext(CONTEXT_TEXT),
        )
    )
    history = [first, _answer("saw it"), *_turn("older"), deepcopy(image_turn), *_tool_pair()]
    completion = AsyncMock(return_value="<summary>Older image work.</summary>")
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=1, layout=layout)

    assert result.pinned_context == {"role": "user", "content": first["content"][:1]}
    # The recent image turn and the trailing complete tool pair stay verbatim.
    assert result.kept_messages == [image_turn, *_tool_pair()]
    source = completion.await_args.args[0][0]["content"]
    assert "Exact image-related user intent" in source and "[image]" in source
    assert "data:image" not in source and "Exact project instruction." not in source


@pytest.mark.asyncio
async def test_l01_a_recent_first_turn_keeps_its_task_without_a_second_context(monkeypatch):
    history = [FIRST, *_tool_pair(), _answer("first answer")]
    completion = AsyncMock(return_value="<summary>The read.</summary>")
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=2, layout=LAYOUT)

    assert result.pinned_context == PINNED
    assert result.kept_messages == [{"role": "user", "content": [TASK_BLOCK]}, history[-1]]
    compacted = json.dumps(compact.build_compacted_session_items(result))
    assert compacted.count("Exact project instruction.") == 1


@pytest.mark.asyncio
async def test_l01_a_later_compaction_pins_the_same_bytes(monkeypatch):
    compacted = [
        PINNED,
        {"role": "user", "content": "[Conversation compacted]\n\nOlder work."},
        *_turn("third"),
        *_turn("fourth"),
    ]
    pinned_layout = compact.compacted_prompt_layout(
        compact.CompactionResult(None, [], 0, 0, pinned_context=PINNED)
    )
    completion = AsyncMock(return_value="<summary>Older work and the third turn.</summary>")
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(compacted, keep_recent=2, layout=pinned_layout)

    assert result.pinned_context == PINNED
    assert compact.compacted_prompt_layout(result) == pinned_layout
    assert "Older work." in completion.await_args.args[0][0]["content"]
    assert result.kept_messages == compacted[-2:]


@pytest.mark.asyncio
async def test_l01_pinned_content_over_budget_is_refused(monkeypatch):
    history = [FIRST, *_turn("second"), *_turn("third")]
    original = deepcopy(history)
    completion = AsyncMock(side_effect=AssertionError("A refusal must not call a model"))
    monkeypatch.setattr(compact, "llm_completion", completion)

    with pytest.raises(compact.CompactionRefusedError, match="never dropped"):
        await compact.llm_compact_messages(history, keep_recent=2, layout=LAYOUT, pinned_budget=5)

    completion.assert_not_awaited()
    assert history == original


@pytest.mark.asyncio
async def test_l01_nothing_to_summarize_keeps_the_first_turn_whole(monkeypatch):
    history = [FIRST, _answer("answer")]
    completion = AsyncMock(side_effect=AssertionError("No summary is needed"))
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=2, layout=LAYOUT)

    assert (result.summary, result.pinned_context) == (None, None)
    assert compact.build_compacted_session_items(result) == history


@pytest.mark.asyncio
async def test_l01_a_layout_that_does_not_describe_the_first_turn_compacts_as_legacy(monkeypatch):
    legacy = {"role": "user", "content": f"Context:\n{CONTEXT_TEXT}\n\nUser request: legacy task"}
    history = [legacy, *_turn("second"), *_turn("third")]
    completion = AsyncMock(return_value="<summary>Legacy work.</summary>")
    monkeypatch.setattr(compact, "llm_completion", completion)

    result = await compact.llm_compact_messages(history, keep_recent=2, layout=LAYOUT)

    assert result.pinned_context is None
    assert compact.compacted_prompt_layout(result) is None
    assert "Exact project instruction." in completion.await_args.args[0][0]["content"]


async def _pinned_scheduler(tmp_path, monkeypatch, auto_compact):
    """A real scheduler whose confirmed v2 session holds two turns."""
    from koder_agent.core import scheduler as scheduler_module
    from koder_agent.core.session import EnhancedSQLiteSession

    monkeypatch.chdir(tmp_path)
    session = EnhancedSQLiteSession("pinned-session", db_path=str(tmp_path / "history.db"))
    await session.stage_prompt_layout(LAYOUT)
    await session.add_items([FIRST, *_tool_pair(), _answer("first answer"), *_turn("second")])
    assert await session.get_prompt_layout() == LAYOUT
    monkeypatch.setattr(scheduler_module, "EnhancedSQLiteSession", lambda **_: session)
    monkeypatch.setattr(scheduler_module, "get_all_tools", lambda: [])
    monkeypatch.setattr(scheduler_module, "get_display_hooks", lambda **_: SimpleNamespace())
    monkeypatch.setattr(
        scheduler_module, "ApprovalHooks", lambda *_args, **_kwargs: SimpleNamespace()
    )
    scheduler = scheduler_module.AgentScheduler(session_id="pinned-session", project_root=tmp_path)
    scheduler._auto_compact = auto_compact
    monkeypatch.setattr(scheduler, "_compact_keep_recent", lambda: 2)
    scheduler._append_post_compact_file_restoration = AsyncMock(return_value=[])
    monkeypatch.setattr(scheduler, "_dispatch_compact_hooks", AsyncMock(return_value=None))
    return scheduler, session


@pytest.mark.asyncio
async def test_l01_auto_compaction_replaces_history_and_layout_together(tmp_path, monkeypatch):
    from koder_agent.harness.memory.auto_compact import AutoCompactManager

    scheduler, session = await _pinned_scheduler(
        tmp_path, monkeypatch, AutoCompactManager(200_000, 10_000)
    )
    monkeypatch.setattr(
        compact, "llm_completion", AsyncMock(return_value="<summary>Older work.</summary>")
    )
    try:
        await scheduler._run_auto_compact()
        items = await session.get_items()
        layout = await session.get_prompt_layout()
    finally:
        await scheduler.cleanup()

    assert scheduler._auto_compact._consecutive_failures == 0
    assert items[0] == PINNED
    assert layout is not None and layout.describes(items[0])


@pytest.mark.asyncio
async def test_l01_auto_compaction_refuses_what_the_window_cannot_keep(tmp_path, monkeypatch):
    from koder_agent.harness.memory.auto_compact import AutoCompactManager

    # A window that cannot hold even the pinned project context.
    scheduler, session = await _pinned_scheduler(
        tmp_path, monkeypatch, AutoCompactManager(context_window=10, max_output_tokens=0)
    )
    history = await session.get_items()
    completion = AsyncMock(side_effect=AssertionError("A refusal must not call a model"))
    monkeypatch.setattr(compact, "llm_completion", completion)
    try:
        await scheduler._run_auto_compact()
        items = await session.get_items()
        layout = await session.get_prompt_layout()
    finally:
        await scheduler.cleanup()

    assert scheduler._auto_compact._consecutive_failures == 1
    assert (items, layout) == (history, LAYOUT)
    completion.assert_not_awaited()
