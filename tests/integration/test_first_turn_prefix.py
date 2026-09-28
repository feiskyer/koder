"""The structured first turn on the wire (prompt cache design section 3).

The real scheduler sends each session's first request to a loopback provider
that records the body after SDK and LiteLLM conversion. P02: a new task or new
recalled memories never change the Context block or anything before it. P03:
bare sessions title and recall the typed task, never a parse of it. P04, P05
and L02: images, stream-json, typed-versus-expanded tasks, failures around
persistence and the preflight all use the one assembled message that is sent
and stored.
"""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from koder_agent.harness.prompt_context import task_view
from tests.fixtures.prefix_capture import (
    ROUTES,
    CaptureServer,
    Reply,
    SchedulerDriver,
    ScriptedModel,
    first_divergence,
    lanes,
    prepare_environment,
    request_view,
)

ROUTE_PARAMS = [pytest.param(route, id=name) for name, route in ROUTES.items()]

# LiteLLM's stream chunk check reads Pydantic's deprecated instance attributes
# (litellm_core_utils/model_response_utils.py; third-party, can't fix).
pytestmark = pytest.mark.filterwarnings(
    "ignore:Accessing the 'model_(computed_)?fields' attribute on the instance"
    ":DeprecationWarning:litellm"
)

WORKSPACE_GUIDE = "Synthetic prefix-invariance workspace"
MEMORY_MARKER = "[Relevant memories from previous sessions]"
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)


class RecallScript:
    """Answer memory retrieval with the file mapped to its query; defer the rest."""

    def __init__(self, files: dict[str, str] | None = None):
        self.files = files or {}
        self.model = ScriptedModel()

    def __call__(self, request):
        body = json.dumps(request.body)
        if not request.has_tools and "most relevant files" in body:
            chosen = [name for task, name in self.files.items() if f"Query: {task}" in body]
            return Reply(text="\n".join(chosen) or "NONE")
        return self.model(request)


@asynccontextmanager
async def serving(script=None):
    try:
        server = CaptureServer(script)
    except OSError as exc:
        pytest.skip(f"cannot bind a loopback port: {exc}")
    with server:
        yield server


def write_memory(workspace, name: str, body: str) -> None:
    memories = workspace / ".koder" / "memory"
    memories.mkdir(parents=True, exist_ok=True)
    (memories / name).write_text(f"---\ntype: reference\ndescription: {name}\n---\n{body}\n")


def open_state(workspace, session_id: str, *, bare: bool = False):
    """The CLI's scheduler-state dispatch around a real, non-streaming scheduler."""
    from koder_agent.core.scheduler import AgentScheduler
    from koder_agent.harness import session_flow

    scheduler = AgentScheduler(session_id=session_id, streaming=False, project_root=workspace)
    builder = SimpleNamespace(load_project_context=not bare)
    return session_flow._SchedulerState(builder, scheduler)


def first_message(request) -> dict:
    return request_view(request.wire, request.body).input[0]


def text_of(part) -> str:
    """The text of string content or of one plain text part, as captured.

    The harness keeps list content as sent, so each block of a structured first
    turn is a text part while string content stays a string.
    """
    if isinstance(part, str):
        return part
    assert isinstance(part, dict) and part.keys() == {"type", "text"}, part
    assert part["type"] in {"text", "input_text"}, part
    return part["text"]


def recall_requests(server) -> list:
    return [r for r in server.requests if "most relevant files" in json.dumps(r.body)]


def title_requests(server) -> list:
    return [r for r in server.requests if "descriptive title" in json.dumps(r.body)]


def main_requests(server) -> list:
    assert server.errors == []
    return lanes(server.requests).get("main", [])


def succeeded(state, response) -> None:
    scheduler = state.scheduler
    assert not (scheduler._last_turn_errored or scheduler._last_turn_cancelled), response


# -- P02 ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_new_tasks_and_memories_keep_the_context_block_prefix(tmp_path, monkeypatch, route):
    tasks = {"alpha": "Summarize TASK_ALPHA.", "beta": "Summarize TASK_BETA."}
    script = RecallScript({task: f"memory-{tag}.md" for tag, task in tasks.items()})
    async with serving(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        for tag in tasks:
            write_memory(workspace, f"memory-{tag}.md", f"{tag.upper()}_MEMORY_BODY")
        for tag, task in tasks.items():
            driver = SchedulerDriver(server, workspace, f"first-turn-{tag}-{route.name}")
            try:
                await driver.turn(task)
            finally:
                await driver.close()
        driver.skip_if_date_changed()
        requests = main_requests(server)
        assert len(recall_requests(server)) == 2

    views = [request_view(route.wire, request.body) for request in requests]
    through_context = [
        replace(view, input=({**view.input[0], "content": view.input[0]["content"][:1]},))
        for view in views
    ]
    # Tools, system, settings and the whole Context block are byte-identical; a
    # session-level cache key (design 4.4, D2) would differ per session by design.
    assert first_divergence(*through_context, ignore_settings={"prompt_cache_key"}) is None
    for view, (tag, task) in zip(views, tasks.items(), strict=True):
        context, memory, sent_task = map(text_of, view.input[0]["content"])
        assert context.startswith("Context:\nWorking directory:") and WORKSPACE_GUIDE in context
        assert memory.startswith(MEMORY_MARKER) and f"{tag.upper()}_MEMORY_BODY" in memory
        assert sent_task == task


# -- P03 ----------------------------------------------------------------------

# A typed task quoting the marker that the legacy first-turn parse split on.
QUOTING_TASK = "Why does the log say 'User request: rotate keys' twice?"


@pytest.mark.asyncio
@pytest.mark.parametrize("recalled", [True, False], ids=["memory", "no-memory"])
async def test_bare_first_turn_titles_and_recalls_the_whole_typed_task(
    tmp_path, monkeypatch, recalled
):
    route = ROUTES["chat"]
    script = RecallScript({QUOTING_TASK: "memory-bare.md"} if recalled else {})
    async with serving(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        write_memory(workspace, "memory-bare.md", "BARE_MEMORY_BODY")
        state = open_state(workspace, f"first-turn-bare-{recalled}", bare=True)
        try:
            response = await state.dispatch_handle(
                QUOTING_TASK, task_text=QUOTING_TASK, render_output=False
            )
            succeeded(state, response)
            await state.scheduler._title_generation_task
            layout = await state.scheduler.session.get_prompt_layout()
        finally:
            await state.cleanup()
        [request] = main_requests(server)
        [recall] = recall_requests(server)
        [title] = title_requests(server)

    assert f"Query: {QUOTING_TASK}" in json.dumps(recall.body)
    assert f"User message: {QUOTING_TASK}" in json.dumps(title.body)
    sent = first_message(request)["content"]
    if recalled:
        memory, task = map(text_of, sent)
        assert memory.startswith(MEMORY_MARKER) and "BARE_MEMORY_BODY" in memory
        assert task == QUOTING_TASK
        assert [block.kind for block in layout.blocks] == ["recalled_memory", "task"]
    else:
        # Nothing implicit: the task is sent and stored exactly as typed.
        assert sent == [QUOTING_TASK] and layout is None


@pytest.mark.asyncio
async def test_bare_stream_json_titles_the_whole_typed_task(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    async with serving(RecallScript()) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        state = open_state(workspace, "first-turn-bare-stream-json", bare=True)
        events = []
        try:
            await state.handle_stream_json(QUOTING_TASK, on_event=events.append)
            succeeded(state, events)
            await state.scheduler._title_generation_task
        finally:
            await state.cleanup()
        [request] = main_requests(server)
        [title] = title_requests(server)
        assert recall_requests(server) == []

    assert first_message(request)["content"] == [QUOTING_TASK]
    assert f"User message: {QUOTING_TASK}" in json.dumps(title.body)


# -- P04 ----------------------------------------------------------------------


def _image_parts(wire: str, part) -> bool:
    serialized = json.dumps(part)
    encoded = base64.b64encode(PNG_1X1).decode()
    kind = {"responses": "input_image", "chat": "image_url", "anthropic": "image"}[wire]
    return isinstance(part, dict) and part.get("type") == kind and encoded in serialized


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_images_keep_their_blocks_after_context_and_memory(tmp_path, monkeypatch, route):
    from koder_agent.utils.image_input import build_multimodal_input

    task = "Describe TASK_IMAGE."
    async with serving(RecallScript({task: "memory-image.md"})) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        write_memory(workspace, "memory-image.md", "IMAGE_MEMORY_BODY")
        (workspace / "pixel.png").write_bytes(PNG_1X1)
        multimodal = build_multimodal_input(task, [str(workspace / "pixel.png")])
        state = open_state(workspace, f"first-turn-image-{route.name}")
        try:
            succeeded(
                state, await state.handle(task, render_output=False, multimodal_input=multimodal)
            )
            stored = await state.scheduler.session.get_items()
            layout = await state.scheduler.session.get_prompt_layout()
        finally:
            await state.cleanup()
        [request] = main_requests(server)

    context, memory, image, text = first_message(request)["content"]
    assert text_of(context).startswith("Context:\n") and text_of(memory).startswith(MEMORY_MARKER)
    assert "IMAGE_MEMORY_BODY" in text_of(memory)
    assert _image_parts(route.wire, image) and text_of(text) == task
    # The stored first item is the sent one: original image block, detail and order.
    assert stored[0]["content"][2:] == multimodal[0]["content"]
    assert task_view(stored, layout)[0]["content"] == multimodal[0]["content"]


@pytest.mark.asyncio
async def test_stream_json_structures_the_first_turn_without_recalling_memories(
    tmp_path, monkeypatch
):
    route, task = ROUTES["chat"], "Summarize TASK_STREAM."
    async with serving(RecallScript({task: "memory-stream.md"})) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        write_memory(workspace, "memory-stream.md", "STREAM_MEMORY_BODY")
        state = open_state(workspace, "first-turn-stream-json")
        events = []
        try:
            await state.handle_stream_json(task, on_event=events.append)
            succeeded(state, events)
            layout = await state.scheduler.session.get_prompt_layout()
        finally:
            await state.cleanup()
        [request] = main_requests(server)
        assert recall_requests(server) == []

    context, sent_task = map(text_of, first_message(request)["content"])
    assert WORKSPACE_GUIDE in context and sent_task == task
    assert [block.kind for block in layout.blocks] == ["project_context", "task"]


@pytest.mark.asyncio
async def test_expanded_mentions_are_sent_while_title_and_recall_use_the_typed_request(
    tmp_path, monkeypatch
):
    route = ROUTES["chat"]
    typed = "Explain TASK_MENTION in @notes.txt"
    expanded = f'<file path="notes.txt">\nFILE_BODY_ONLY\n</file>\n\nUser request: {typed}'
    async with serving(RecallScript()) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        write_memory(workspace, "memory-mention.md", "MENTION_MEMORY_BODY")
        state = open_state(workspace, "first-turn-mentions")
        try:
            succeeded(state, await state.dispatch_handle(expanded, task_text=typed))
            await state.scheduler._title_generation_task
        finally:
            await state.cleanup()
        [request] = main_requests(server)
        [recall] = recall_requests(server)
        [title] = title_requests(server)

    assert text_of(first_message(request)["content"][-1]) == expanded
    assert f"Query: {typed}" in json.dumps(recall.body)
    assert "FILE_BODY_ONLY" not in json.dumps(recall.body)
    assert f"User message: {typed}" in json.dumps(title.body)
    assert "FILE_BODY_ONLY" not in json.dumps(title.body)


# -- P05 ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_before_persistence_rereads_a_changed_guide_link(tmp_path, monkeypatch):
    from agents import Runner

    route = ROUTES["chat"]
    async with serving() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        guide = workspace / "AGENTS.md"
        for name in ("first", "second"):
            (tmp_path / f"{name}-guide.md").write_text(f"{name.upper()}_LINKED_GUIDE\n")
        guide.unlink()
        guide.symlink_to(tmp_path / "first-guide.md")
        original_run, calls = Runner.run, []

        async def fail_before_saving(*args, **kwargs):
            calls.append(args)
            if len(calls) == 1:
                raise RuntimeError("synthetic failure before the SDK saved the input")
            return await original_run(*args, **kwargs)

        monkeypatch.setattr(Runner, "run", fail_before_saving)
        state = open_state(workspace, "first-turn-retry")
        try:
            response = await state.handle("Attempt TASK_RETRY.", render_output=False)
            assert "synthetic failure" in response
            session = state.scheduler.session
            assert await session.get_items() == []
            assert await session.get_prompt_layout() is None  # staged, never confirmed
            guide.unlink()
            guide.symlink_to(tmp_path / "second-guide.md")
            succeeded(state, await state.handle("Retry TASK_RETRY.", render_output=False))
            stored = await session.get_items()
            layout = await session.get_prompt_layout()
        finally:
            await state.cleanup()
        [request] = main_requests(server)

    context, task = map(text_of, first_message(request)["content"])
    assert "SECOND_LINKED_GUIDE" in context and "FIRST_LINKED_GUIDE" not in context
    assert task == "Retry TASK_RETRY."
    assert layout is not None and layout.describes(stored[0])


@pytest.mark.asyncio
async def test_saved_first_turn_is_confirmed_on_resume_and_never_reinjected(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    async with serving() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        guide = workspace / "AGENTS.md"
        for name in ("saved", "changed"):
            (tmp_path / f"{name}-guide.md").write_text(f"{name.upper()}_LINKED_GUIDE\n")
        guide.unlink()
        guide.symlink_to(tmp_path / "saved-guide.md")
        state = open_state(workspace, "first-turn-resume")
        try:
            succeeded(state, await state.handle("First TASK_SAVED.", render_output=False))
        finally:
            await state.cleanup()  # the process exits after the SDK saved the turn
        guide.unlink()
        guide.symlink_to(tmp_path / "changed-guide.md")
        resumed = open_state(workspace, "first-turn-resume")
        try:
            assert await resumed.scheduler.session.get_prompt_layout() is not None
            succeeded(resumed, await resumed.handle("Next TASK_SAVED.", render_output=False))
        finally:
            await resumed.cleanup()
        first, second = main_requests(server)

    views = [request_view(route.wire, request.body) for request in (first, second)]
    assert first_divergence(*views) is None
    assert "SAVED_LINKED_GUIDE" in text_of(views[1].input[0]["content"][0])
    assert "CHANGED_LINKED_GUIDE" not in json.dumps(second.body)
    assert views[1].input[-1] == {"role": "user", "content": ["Next TASK_SAVED."]}


class OutageScript(RecallScript):
    """Fail each main request while ``down``; the long retry hint stops retries."""

    def __init__(self):
        super().__init__()
        self.down = True

    def __call__(self, request):
        if self.down and request.has_tools:
            raise RuntimeError("synthetic outage, try again in 90 minutes")
        return super().__call__(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["handle", "stream-json"])
async def test_first_turn_saved_before_a_failure_is_confirmed_and_never_reinjected(
    tmp_path, monkeypatch, mode
):
    route, script = ROUTES["chat"], OutageScript()
    async with serving(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        state = open_state(workspace, f"first-turn-outage-{mode}")

        async def turn(prompt: str) -> str:
            if mode == "handle":
                return await state.handle(prompt, render_output=False)
            return await state.handle_stream_json(prompt, on_event=lambda _event: None)

        try:
            if mode == "handle":
                assert "synthetic outage" in await turn("First TASK_OUTAGE.")
            else:
                with pytest.raises(Exception, match="synthetic outage"):
                    await turn("First TASK_OUTAGE.")
            session = state.scheduler.session
            stored = await session.get_items()
            layout = await session.get_prompt_layout()
            (workspace / "AGENTS.md").write_text("CHANGED_GUIDE_AFTER_FAILURE\n")
            script.down = False
            succeeded(state, await turn("Next TASK_OUTAGE."))
        finally:
            await state.cleanup()
        failed, sent = lanes(server.requests)["main"]

    # The SDK saved the input before the provider failed; the layout staged
    # ahead of the call already describes it, so the session is not legacy.
    assert layout is not None and layout.describes(stored[0])
    before, after = (request_view(route.wire, r.body) for r in (failed, sent))
    assert after.input[0] == before.input[0]
    contexts = [
        part
        for item in after.input
        for part in item["content"]
        if text_of(part).startswith("Context:")
    ]
    assert len(contexts) == 1
    assert "CHANGED_GUIDE_AFTER_FAILURE" not in json.dumps(sent.body)
    assert after.input[-1] == {"role": "user", "content": ["Next TASK_OUTAGE."]}


# -- L02 ----------------------------------------------------------------------


def record_preflight(monkeypatch) -> list:
    from koder_agent.core.scheduler import AgentScheduler

    original, inputs = AgentScheduler._estimate_main_call_preflight, []

    async def recording(self, run_input, **kwargs):
        inputs.append(run_input)
        return await original(self, run_input, **kwargs)

    monkeypatch.setattr(AgentScheduler, "_estimate_main_call_preflight", recording)
    return inputs


def record_auxiliary_calls(monkeypatch) -> list:
    """Record the scheduler's first-turn recall and title calls in call order."""
    from koder_agent.core.scheduler import AgentScheduler

    calls = []
    recall, title = AgentScheduler._load_memory_context, AgentScheduler._generate_title_background

    async def recording_recall(self, query):
        calls.append("recall")
        return await recall(self, query)

    async def recording_title(self, text):
        calls.append("title")
        await title(self, text)

    monkeypatch.setattr(AgentScheduler, "_load_memory_context", recording_recall)
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", recording_title)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_final_preflight_estimates_exactly_the_sent_and_stored_input(
    tmp_path, monkeypatch, route
):
    task = "Summarize TASK_PARITY."
    async with serving(RecallScript({task: "memory-parity.md"})) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        write_memory(workspace, "memory-parity.md", "PARITY_MEMORY_BODY")
        estimated = record_preflight(monkeypatch)
        state = open_state(workspace, f"first-turn-parity-{route.name}")
        try:
            succeeded(state, await state.handle(task, render_output=False))
            stored = await state.scheduler.session.get_items()
        finally:
            await state.cleanup()
        [request] = main_requests(server)

    # The early check ran before recall (no memory block); the final one saw it all.
    [early] = estimated[0]
    assert [block["text"][:8] for block in early["content"]] == ["Context:", task[:8]]
    assert estimated[-1] == [stored[0]]
    sent = [text_of(part) for part in first_message(request)["content"]]
    assert sent == [block["text"] for block in stored[0]["content"]]
    assert "PARITY_MEMORY_BODY" in sent[1]


@pytest.mark.asyncio
async def test_oversized_first_turns_never_reach_the_main_model(tmp_path, monkeypatch):
    from koder_agent.core.scheduler import AgentScheduler

    route, task = ROUTES["chat"], "Summarize TASK_LIMIT."
    async with serving(RecallScript({task: "memory-limit.md"})) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        write_memory(workspace, "memory-limit.md", "LIMIT_MEMORY_BODY")
        calls = record_auxiliary_calls(monkeypatch)
        state = open_state(workspace, "first-turn-oversized")
        try:
            # Obviously oversized: rejected before any title or recall call.
            response = await state.handle("x" * 2_000_000, render_output=False)
            assert "Current input" in response
            assert calls == [] and server.requests == []
        finally:
            await state.cleanup()

        original = AgentScheduler._estimate_run_input_tokens

        def memory_overflows(self, run_input):
            if MEMORY_MARKER in json.dumps(run_input):
                return 10_000_000
            return original(self, run_input)

        monkeypatch.setattr(AgentScheduler, "_estimate_run_input_tokens", memory_overflows)
        state = open_state(workspace, "first-turn-memory-overflow")
        try:
            response = await state.handle(task, render_output=False)
            session_items = await state.scheduler.session.get_items()
        finally:
            await state.cleanup()
        assert len(recall_requests(server)) == 1
        assert main_requests(server) == [] and session_items == []
        assert "Current input" in response
        # The final check follows recall and precedes the title.
        assert calls == ["recall"]
