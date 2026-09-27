from copy import deepcopy
from types import SimpleNamespace

import pytest

from koder_agent.harness import session_flow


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


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["handle", "stream-json"])
async def test_context_is_part_of_first_user_input_not_repeated_history(state, mode):
    invoke = state.handle if mode == "handle" else state.handle_stream_json
    assert await invoke("first") == "ok"
    assert await invoke("second") == "ok"
    first, second = state.scheduler.prompts
    assert first[0].startswith("Context:\nWorking directory:")
    assert "PROJECT_INSTRUCTION" in first[0]
    assert first[0].endswith("User request: first")
    assert second[0] == "second"


@pytest.mark.asyncio
async def test_resume_with_history_does_not_reinject_instruction_files(state, monkeypatch):
    state.session.items.append({"role": "user", "content": "saved history"})

    async def unexpected():
        pytest.fail("Resumed history must not reload instructions")

    monkeypatch.setattr(session_flow, "load_context", unexpected)
    await state.handle("continue")
    assert state.scheduler.prompts[0][0] == "continue"


@pytest.mark.asyncio
async def test_bare_dispatch_never_reads_instruction_files(state, monkeypatch):
    state.builder.load_project_context = False

    async def unexpected():
        pytest.fail("Bare mode must not load instructions")

    monkeypatch.setattr(session_flow, "load_context", unexpected)
    await state.handle("bare")
    assert state.scheduler.prompts[0][0] == "bare"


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
    assert "PROJECT_INSTRUCTION" in prompt
    content = kwargs["multimodal_input"][0]["content"]
    assert "PROJECT_INSTRUCTION" in content[0]["text"]
    assert content[1:] == before[0]["content"]
    assert multimodal == before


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
        prompt = state.scheduler.prompts[0][0]
        assert "TARGET_INSTRUCTION" in prompt and "PROJECT_INSTRUCTION" not in prompt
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
    assert "UPDATED_INSTRUCTION" in state.scheduler.prompts[0][0]
