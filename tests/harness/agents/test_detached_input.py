"""Detached work must not acquire its still-live parent terminal's input."""

import asyncio
import json

import pytest
from prompt_toolkit.document import Document

from koder_agent.harness.agents.runtime_context import (
    agent_session_scope,
    get_runtime_agent_session,
)
from koder_agent.harness.agents.service import _create_detached_task
from koder_agent.tools import get_all_tools
from koder_agent.ui.interactions import get_input_port
from tests.ui.test_host import capture_stream, mounted_terminal, until


@pytest.mark.asyncio
async def test_delayed_detached_question_cannot_borrow_a_live_parent_host(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    questions = [
        {
            "question": "Which owned choice?",
            "options": [{"label": "FIRST"}, {"label": "SECOND"}],
        }
    ]
    tool = next(tool for tool in get_all_tools() if tool.name == "ask_user_question")
    arguments = json.dumps({"questions": json.dumps(questions)})
    started, release = asyncio.Event(), asyncio.Event()
    captured = []
    foreground = None

    class ParentSession:
        async def get_items(self):
            raise AssertionError("detached input must not inspect the parent session")

    parent_session = ParentSession()

    async def delayed():
        started.set()
        await release.wait()
        captured.append((get_runtime_agent_session(), get_input_port()))
        return await tool.on_invoke_tool(None, arguments)

    async with mounted_terminal() as (prompt, host, queue, pipe, _output):
        parent_port = host.input_port
        draft = Document("still live parent draft 中", cursor_position=7)
        host.buffer.set_document(draft)
        async with capture_stream(prompt, queue):
            with agent_session_scope(parent_session):
                assert get_runtime_agent_session() is parent_session
                assert get_input_port() is parent_port
                child = _create_detached_task(delayed())
                await asyncio.wait_for(started.wait(), 2)
        try:
            # The launching turn ended, but the terminal owner is deliberately
            # still alive: closing it would hide this capability leak.
            assert host.app.is_running and parent_port._active
            release.set()
            await until(lambda: child.done() or host.state.interaction is not None)
            assert child.done(), "detached questionnaire borrowed the parent's response buffer"
            result = json.loads(await child)
            assert "error" in result and "answers" not in result
            assert captured == [(None, None)]
            assert host.state.interaction is None
            assert host.buffer.document == draft
            assert parent_port._active and not parent_port._dispatch_tasks

            # Mask only the detached copy; the parent's next foreground
            # question must retain its working port and ordinary draft.
            async with capture_stream(prompt, queue):
                assert get_input_port() is parent_port
                foreground = asyncio.create_task(tool.on_invoke_tool(None, arguments))
                await until(lambda: host.state.interaction is not None)
                pipe.send_text("2\r")
                answer = json.loads(await asyncio.wait_for(foreground, 2))
                assert answer == {
                    "questions": questions,
                    "answers": {"Which owned choice?": "SECOND"},
                }
                assert host.buffer.document == draft
                assert parent_port._active
                assert not queue.has_pending()
        finally:
            release.set()
            child.cancel()
            if foreground is not None:
                foreground.cancel()
            await asyncio.gather(
                child, *([foreground] if foreground is not None else []), return_exceptions=True
            )
