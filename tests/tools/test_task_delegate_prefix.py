"""X06: sibling ``task_delegate`` children share one static request prefix.

Children run through the real ``create_dev_agent`` and ``Runner.run``; only the
model is swapped for a recorder of the instructions, input and tool payload
that each child's first request carries.
"""

import asyncio
import json

from agents.items import ModelResponse
from agents.models.chatcmpl_converter import Converter
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import ResponseOutputMessage, ResponseOutputText

from koder_agent.harness.agents.definitions import (
    AgentDefinition,
    AgentDefinitionsResult,
    build_agent_system_prompt,
    filter_tools_for_agent_definition,
)
from koder_agent.tools import get_all_tools
from koder_agent.tools.task import (
    TASK_DELEGATE_CHILD_INSTRUCTIONS,
    TaskModel,
    _task_delegate_impl,
)

REVIEWER = AgentDefinition(
    agent_type="reviewer",
    when_to_use="Reviews code",
    system_prompt="You are a reviewer.",
    source="built-in",
    tools=["Read", "Grep"],
)


class RecordingModel(Model):
    """Answer at once and record what the request would send."""

    def __init__(self, requests: list[dict]):
        self.requests = requests

    async def get_response(self, system_instructions, input, model_settings, tools, *_, **__):
        self.requests.append(
            {
                "instructions": system_instructions,
                "input": input,
                "tool_names": [tool.name for tool in tools],
                "tools": json.dumps([Converter.tool_to_openai(tool) for tool in tools]),
            }
        )
        message = ResponseOutputMessage(
            id="msg-child",
            content=[ResponseOutputText(annotations=[], text="child done", type="output_text")],
            role="assistant",
            status="completed",
            type="message",
        )
        return ModelResponse(output=[message], usage=Usage(), response_id=None)

    def stream_response(self, *_args, **_kwargs):
        raise NotImplementedError


def _snapshot(_model_override):
    return {
        "model_name": "gpt-4.1",
        "api_key": "sk-test",
        "base_url": None,
        "native_openai": True,
        "context_window": 128_000,
        "max_output_tokens": 4_096,
        "litellm_kwargs": {},
    }


def _child_requests(monkeypatch, tmp_path, tasks: list[TaskModel]) -> list[dict]:
    """Delegate ``tasks`` in one call; return each child's request in task order."""
    from koder_agent.agentic import agent as agent_module

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KODER_SIMPLE", "1")
    monkeypatch.delenv("KODER_BRIEF", raising=False)
    monkeypatch.delenv("KODER_SUBAGENT_MODEL", raising=False)
    monkeypatch.setattr(agent_module, "get_model_client_snapshot", _snapshot)
    monkeypatch.setattr(
        "koder_agent.harness.agents.definitions.get_agent_definitions",
        lambda cwd: AgentDefinitionsResult(active_agents=[REVIEWER], all_agents=[REVIEWER]),
    )
    requests: list[dict] = []

    async def create_recorded_agent(*args, **kwargs):
        agent = await agent_module.create_dev_agent(*args, **kwargs)
        agent.model = RecordingModel(requests)
        return agent

    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", create_recorded_agent)

    output = asyncio.run(_task_delegate_impl(tasks))

    assert "Error" not in output
    assert output.count("child done") == len(tasks)
    assert len(requests) == len(tasks)
    return [
        next(
            request for request in requests if request["input"][0]["content"].endswith(task.prompt)
        )
        for task in tasks
    ]


def test_default_sibling_delegates_share_instructions_and_tools(monkeypatch, tmp_path):
    tasks = [
        TaskModel(description="Audit parser", prompt="Read parser.py and list its risks."),
        TaskModel(description="Audit renderer", prompt="Read renderer.py and list its risks."),
    ]

    first, second = _child_requests(monkeypatch, tmp_path, tasks)

    assert first["instructions"] == second["instructions"] == TASK_DELEGATE_CHILD_INSTRUCTIONS
    assert first["tools"] == second["tools"]
    assert first["tool_names"] == [
        tool.name for tool in get_all_tools() if tool.name not in {"agent_tool", "task_delegate"}
    ]
    for task, request in zip(tasks, (first, second), strict=True):
        assert task.description not in request["instructions"]
        first_message = request["input"][0]
        assert first_message["role"] == "user"
        assert first_message["content"] == f"Task: {task.description}\n\n{task.prompt}"


def test_agent_type_delegate_keeps_definition_prompt_and_task_prompt(monkeypatch, tmp_path):
    tasks = [
        TaskModel(description="Audit parser", prompt="Read parser.py and list its risks."),
        TaskModel(description="Review parser", prompt="Review parser.py.", agent_type="reviewer"),
    ]

    default, reviewer = _child_requests(monkeypatch, tmp_path, tasks)

    assert default["instructions"] == TASK_DELEGATE_CHILD_INSTRUCTIONS
    assert reviewer["instructions"] == build_agent_system_prompt(REVIEWER, cwd=tmp_path)
    assert reviewer["input"][0]["content"] == "Review parser.py."
    assert reviewer["tool_names"] == [
        tool.name
        for tool in filter_tools_for_agent_definition(
            REVIEWER, [tool for tool in get_all_tools() if tool.name != "task_delegate"]
        )
    ]
