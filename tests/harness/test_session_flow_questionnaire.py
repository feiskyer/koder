"""Exercise production session-flow binding with a real editor and SDK tool.

Only backend/session/network services are synthetic. No test-injected question
reader or input-port binding can make this path pass.
"""

import asyncio
import json

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input.defaults import create_pipe_input

from koder_agent.core.interactive import InteractivePrompt
from koder_agent.core.queued_input import QueuedInputManager
from koder_agent.harness import session_flow
from koder_agent.ui.interactions import get_input_port
from tests.harness.test_session_flow_stdin import (
    _FakeScheduler,
    _FakeSchedulerSession,
    _patch_session_flow,
)
from tests.ui.test_host import RecordingOutput, until
from tests.ui.test_integration_fix_wave import QUESTION, registered_question


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_real_session_flow_binds_registered_questionnaire(monkeypatch, tmp_path, streaming):
    monkeypatch.chdir(tmp_path)
    _patch_session_flow(monkeypatch, "", stdin_is_tty=True)
    session_flow.get_config().cli.stream = streaming
    monkeypatch.setenv("KODER_ENABLE_PROMPT_SUGGESTION", "0")
    prompts = []
    received = []
    owners = []
    before = get_input_port()

    def create_prompt(*args, **kwargs):
        kwargs["usage_tracker"] = None
        prompt = InteractivePrompt(*args, **kwargs)
        prompts.append(prompt)
        return prompt

    async def get_items(_self, limit=None):
        return []

    class Backend(_FakeScheduler):
        def __init__(self, **kwargs):
            for key in ("plugin_root", "agent_service", "queued_input"):
                kwargs.pop(key, None)
            super().__init__(**kwargs)
            self.queued_input = QueuedInputManager()
            self.usage_tracker = None

        async def handle(self, _text, **kwargs):
            owners.append(get_input_port())
            result = await registered_question().on_invoke_tool(
                None, json.dumps({"questions": json.dumps([QUESTION])})
            )
            received.append(json.loads(result))
            controller = kwargs.get("streaming_ui")
            if controller is not None:
                controller.set_final_text("Synthetic questionnaire complete")
            return "Synthetic questionnaire complete"

    monkeypatch.setattr(_FakeSchedulerSession, "get_items", get_items)
    monkeypatch.setattr("koder_agent.core.scheduler.AgentScheduler", Backend)
    monkeypatch.setattr("koder_agent.core.interactive.InteractivePrompt", create_prompt)

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=RecordingOutput()):
            task = asyncio.create_task(
                session_flow.run_harness_session_flow(first_arg=None, argv=["--bare"])
            )
            try:
                await until(lambda: bool(prompts) or task.done(), timeout=5)
                assert not task.done(), task.exception() if task.done() else ""
                prompt = prompts[0]
                await until(
                    lambda: (
                        prompt._terminal_host is not None
                        and prompt._terminal_host._input_waiter is not None
                    ),
                    timeout=5,
                )
                pipe.send_text("Ask the synthetic question\r")
                await until(lambda: bool(owners) or task.done(), timeout=5)
                assert owners and owners[0] is not None
                host = prompt._terminal_host
                assert owners[0] is host.input_port
                await until(lambda: host.state.interaction is not None)
                assert "Which framework?" in host.interaction_details
                pipe.send_text("2\r")
                await until(lambda: bool(received) or task.done(), timeout=5)
                assert received == [
                    {"questions": [QUESTION], "answers": {"Which framework?": "Vue"}}
                ]
                await until(lambda: host.active_stream is None and host._input_waiter is not None)
                pipe.send_text("exit\r")
                assert await asyncio.wait_for(task, 5) == 0
                assert get_input_port() is before
                assert owners[0]._active is False
                assert not owners[0]._dispatch_tasks
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                for prompt in prompts:
                    await prompt.aclose()


@pytest.mark.asyncio
async def test_headless_flow_does_not_borrow_an_inherited_interactive_port(monkeypatch, tmp_path):
    from koder_agent.ui.interactions import InputPort, input_port_scope

    monkeypatch.chdir(tmp_path)
    _patch_session_flow(monkeypatch, "", stdin_is_tty=False)
    requests = []
    results = []

    async def unexpected(request):
        requests.append(request)
        return "1"

    async def handle(_self, _text, **_kwargs):
        result = await registered_question().on_invoke_tool(
            None, json.dumps({"questions": json.dumps([QUESTION])})
        )
        results.append(json.loads(result))
        return result

    monkeypatch.setattr(_FakeScheduler, "handle", handle)
    port = InputPort("outer-interactive-session", "outer-epoch", unexpected)
    try:
        with input_port_scope(port):
            assert (
                await session_flow.run_harness_session_flow(
                    first_arg=None, argv=["--bare", "--print", "synthetic question"]
                )
                == 0
            )
            assert get_input_port() is port
        assert requests == []
        assert len(results) == 1 and "error" in results[0] and "answers" not in results[0]
    finally:
        await port.aclose()
