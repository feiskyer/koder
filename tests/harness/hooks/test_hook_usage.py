"""Prompt and agent hooks record their model requests as their own hook runs.

A hook dispatched during a turn runs its agent on a worker thread with a copy
of the turn's context. Its requests belong to the session in scope, labeled
``hook``, and never join the dispatching run, whose flush and context estimate
must see only its own requests. Provider I/O is synthetic.
"""

from __future__ import annotations

import asyncio

import pytest
from agents import Agent
from openai import AsyncOpenAI
from openai.types.responses import Response, ResponseOutputMessage, ResponseOutputText
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)

from koder_agent.agentic.agent import PreflightOpenAIResponsesModel
from koder_agent.core.usage_collector import HOOK, MAIN, UsageOwner, usage_scope
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.harness.hooks import runtime as hook_runtime

HOOK_OUTPUT = '{"ok": true}'


def _hook_response():
    return Response.model_construct(
        id="resp_hook",
        created_at=1,
        model="koder-test/hook",
        object="response",
        output=[
            ResponseOutputMessage.model_construct(
                id="msg_hook",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText.model_construct(
                        type="output_text", text=HOOK_OUTPUT, annotations=[]
                    )
                ],
            )
        ],
        status="completed",
        usage=ResponseUsage.model_construct(
            input_tokens=300,
            input_tokens_details=InputTokensDetails.model_construct(cached_tokens=200),
            output_tokens=12,
            output_tokens_details=OutputTokensDetails.model_construct(reasoning_tokens=0),
            total_tokens=312,
        ),
        error=None,
        incomplete_details=None,
    )


@pytest.fixture
def hook_model(monkeypatch):
    """Hook agents on a Koder model wrapper whose provider fetch is synthetic."""
    fetches = []

    async def create_agent(tools, *, name, model_override=None, **_kwargs):
        model = PreflightOpenAIResponsesModel(
            "koder-test/hook",
            AsyncOpenAI(api_key="sk-synthetic", base_url="https://gateway.invalid/v1"),
            context_window=128_000,
        )

        async def fetch(*_args, **_kwargs):
            fetches.append(name)
            return _hook_response()

        model._fetch_response = fetch
        return Agent(name=name, instructions="Answer with JSON.", model=model, tools=tools)

    monkeypatch.setattr("koder_agent.agentic.agent.create_dev_agent", create_agent)
    monkeypatch.setattr("koder_agent.tools.get_all_tools", lambda: [])
    return fetches


@pytest.mark.parametrize("hook_name", ["_run_prompt_hook", "_run_agent_hook"])
def test_hook_agent_requests_record_as_a_hook_run_of_the_session(hook_model, hook_name):
    owner = UsageOwner(tracker=UsageTracker(), session_id="hook-session")
    run_hook = getattr(hook_runtime, hook_name)

    async def dispatch_during_a_turn():
        # With a running loop the hook agent runs on a worker thread.
        with usage_scope(owner, MAIN, agent_run=True) as turn:
            output = run_hook(prompt_text="check", payload_text="{}", model=None)
        return output, turn

    output, turn = asyncio.run(dispatch_during_a_turn())

    assert output == HOOK_OUTPUT
    assert len(hook_model) == 1
    (record,) = owner.tracker.recent_requests()
    assert (record["operation_kind"], record["owner_session_id"]) == (HOOK, "hook-session")
    assert (record["input_total"], record["cache_read"], record["output_total"]) == (300, 200, 12)
    # Not a request of the turn that dispatched the hook.
    assert turn.run.records == []


def test_hook_outside_any_session_records_nothing(hook_model):
    output = hook_runtime._run_prompt_hook(prompt_text="check", payload_text="{}", model=None)

    assert output == HOOK_OUTPUT
    assert hook_model == ["HookPrompt"]
