from copy import deepcopy
from types import SimpleNamespace

import pytest

from koder_agent.harness import session_flow
from koder_agent.harness.prompt_context import PROJECT_CONTEXT, TASK, assemble_user_turn


class Session:
    def __init__(self):
        self.session_id = "instruction-session"
        self.items = []

    async def get_items(self):
        return self.items


class Scheduler:
    def __init__(self):
        self.session = Session()
        self.prompts = []
        self.fail_before_save = False

    async def handle(self, prompt, **kwargs):
        if self.fail_before_save:
            raise RuntimeError("before model call")
        self.prompts.append((prompt, kwargs))
        self.session.items.append({"role": "user", "content": prompt})
        return "ok"

    handle_stream_json = handle

    async def cleanup(self):
        pass


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / ".agents").mkdir()
    (tmp_path / ".agents/AGENTS.md").write_text("PROJECT_INSTRUCTION")
    builder = SimpleNamespace(load_project_context=True, build=lambda _: Scheduler())
    return session_flow._SchedulerState(builder, Scheduler())


def _context_text(kwargs) -> str:
    return kwargs["prepared_turn"].initial_context.text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["handle", "stream-json"])
async def test_context_is_part_of_first_user_input_not_repeated_history(state, mode):
    invoke = state.handle if mode == "handle" else state.handle_stream_json
    assert await invoke("first") == "ok"
    assert await invoke("second") == "ok"
    (first, first_kwargs), (second, second_kwargs) = state.scheduler.prompts
    # The task stays unprefixed; the context is its own block of the first turn.
    assert (first, second) == ("first", "second")
    message, layout = assemble_user_turn(first_kwargs["prepared_turn"])
    context, task = message["content"]
    assert context["text"].startswith("Context:\nWorking directory:")
    assert "PROJECT_INSTRUCTION" in context["text"]
    assert task == {"type": "input_text", "text": "first"}
    assert [block.kind for block in layout.blocks] == [PROJECT_CONTEXT, TASK]
    assert "prepared_turn" not in second_kwargs


@pytest.mark.asyncio
async def test_resume_with_history_does_not_reinject_instruction_files(state, monkeypatch):
    state.session.items.append({"role": "user", "content": "saved history"})

    async def unexpected():
        pytest.fail("Resumed history must not reload instructions")

    monkeypatch.setattr(session_flow, "load_initial_context", unexpected)
    await state.handle("continue")
    assert state.scheduler.prompts[0] == ("continue", {})


@pytest.mark.asyncio
async def test_bare_dispatch_never_reads_instruction_files(state, monkeypatch):
    state.builder.load_project_context = False

    async def unexpected():
        pytest.fail("Bare mode must not load instructions")

    monkeypatch.setattr(session_flow, "load_initial_context", unexpected)
    await state.handle("bare")
    prompt, kwargs = state.scheduler.prompts[0]
    # Nothing implicit is read or added; the turn only names its task.
    assert prompt == "bare" and not kwargs["prepared_turn"].has_implicit_blocks


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["handle", "unnamed-handle", "stream-json"])
async def test_bare_entries_still_name_their_task(state, monkeypatch, mode):
    state.builder.load_project_context = False

    async def unexpected():
        pytest.fail("Bare mode must not load instructions")

    monkeypatch.setattr(session_flow, "load_initial_context", unexpected)
    task = "Why does the log say 'User request: rotate keys'?"
    if mode == "handle":
        await state.dispatch_handle(task, task_text=task)
    elif mode == "unnamed-handle":
        # Command, channel and cron producers name no separate task.
        await state.handle(task)
    else:
        await state.handle_stream_json(task)
    prompt, kwargs = state.scheduler.prompts[0]
    turn = kwargs["prepared_turn"]
    # No Context block, yet the entry names the task, so nothing re-parses it.
    assert prompt == task and turn.task_text == task and not turn.has_implicit_blocks


@pytest.mark.asyncio
async def test_multimodal_input_keeps_images_and_gets_the_same_first_context(state):
    multimodal = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "inspect image"},
                {"type": "input_image", "image_url": "data:image/png;base64,synthetic"},
            ],
        }
    ]
    before = deepcopy(multimodal)
    await state.handle("inspect image", multimodal_input=multimodal)
    prompt, kwargs = state.scheduler.prompts[0]
    # The task exists once: the image list folds into the structured turn.
    assert prompt == "inspect image" and "multimodal_input" not in kwargs
    message, _layout = assemble_user_turn(kwargs["prepared_turn"])
    assert "PROJECT_INSTRUCTION" in message["content"][0]["text"]
    assert message["content"][1:] == before[0]["content"]
    assert multimodal == before


@pytest.mark.asyncio
async def test_expanded_prompt_keeps_the_typed_request_as_task_text(state):
    expanded = '<file path="a.py">\nprint(1)\n</file>\n\nUser request: explain @a.py'
    await state.dispatch_handle(expanded, task_text="explain @a.py")
    prompt, kwargs = state.scheduler.prompts[0]
    turn = kwargs["prepared_turn"]
    assert prompt == expanded and turn.task_text == "explain @a.py"
    assert turn.task_content == ({"type": "input_text", "text": expanded},)


@pytest.mark.asyncio
async def test_new_session_uses_its_own_project_not_previous_context(state, tmp_path, monkeypatch):
    await state.handle("original")
    target = tmp_path / "target"
    (target / ".agents").mkdir(parents=True)
    (target / ".agents/AGENTS.md").write_text("TARGET_INSTRUCTION")
    monkeypatch.chdir(target)
    try:
        await state.switch("target")
        await state.handle("target")
        context = _context_text(state.scheduler.prompts[0][1])
        assert "TARGET_INSTRUCTION" in context and "PROJECT_INSTRUCTION" not in context
    finally:
        await state.cleanup()


@pytest.mark.asyncio
async def test_failed_empty_turn_can_retry_with_current_link_target(state, tmp_path):
    state.scheduler.fail_before_save = True
    with pytest.raises(RuntimeError, match="before model"):
        await state.handle("attempt")
    (tmp_path / ".agents/AGENTS.md").write_text("UPDATED_INSTRUCTION")
    state.scheduler.fail_before_save = False
    await state.handle("retry")
    assert "UPDATED_INSTRUCTION" in _context_text(state.scheduler.prompts[0][1])
