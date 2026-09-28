"""X03: tool schema cleaning for GitHub Copilot and Claude OAuth is pure and stable.

Built-in tools are process-wide singletons. Cleaning must never modify them,
must keep required fields and ``$ref`` targets, and must produce the same tools
JSON on every request so the provider's tools prefix can be cached.
"""

import asyncio
import copy
import json

import litellm.exceptions
import pytest
from agents import FunctionTool, ModelSettings
from agents.models.chatcmpl_converter import Converter as ChatCompletionsConverter
from agents.models.interface import ModelTracing
from agents.util._json import _to_dump_compatible

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth.providers.claude import ClaudeOAuthLLM
from koder_agent.auth.tool_utils import clean_json_schema
from koder_agent.tools import get_all_tools


class _RequestCaptured(Exception):
    """Ends a provider call once its payload has been recorded."""


async def _no_sleep(_seconds):
    return None


def _capture_request_tools(monkeypatch, *, retryable_failures=0):
    """Record the tools JSON of every provider call; fail the first N retryably."""
    payloads = []
    remaining = {"failures": retryable_failures}

    async def fake_acompletion(**kwargs):
        payloads.append(json.dumps(kwargs["tools"]))
        if remaining["failures"]:
            remaining["failures"] -= 1
            raise litellm.exceptions.InternalServerError(
                message="synthetic transient failure",
                model="test-model",
                llm_provider="test-provider",
            )
        raise _RequestCaptured()

    monkeypatch.setattr(
        "agents.extensions.models.litellm_model.litellm.acompletion", fake_acompletion
    )
    monkeypatch.setattr("koder_agent.agentic.agent.asyncio.sleep", _no_sleep)
    return payloads


def _model(name="github_copilot/gpt-4.1"):
    return RetryingLitellmModel(model=name, context_window=1_000_000)


def _send(model, tools, *, streaming=False):
    args = ("system", "hello", ModelSettings(max_tokens=20), tools, None, [], ModelTracing.DISABLED)

    async def run():
        with pytest.raises(_RequestCaptured):
            if streaming:
                async for _event in model.stream_response(*args):
                    pass
            else:
                await model.get_response(*args)

    asyncio.run(run())


def _snapshot(tools):
    return [
        (
            tool,
            tool.params_json_schema,
            copy.deepcopy(tool.params_json_schema),
            tool.strict_json_schema,
        )
        for tool in tools
    ]


def _assert_unchanged(snapshot):
    for tool, schema, schema_copy, strict in snapshot:
        assert tool.params_json_schema is schema, tool.name
        assert schema == schema_copy, tool.name
        assert tool.strict_json_schema is strict, tool.name


def _definition(root, ref):
    node = root
    for part in ref.removeprefix("#/").split("/"):
        node = node[part]
    return node


def _assert_ref_target_inlined(cleaned, original_root, original):
    definition = _definition(original_root, original["$ref"])
    assert cleaned["type"] == "object"
    assert list(cleaned["properties"]) == list(definition["properties"])
    assert cleaned["required"] == definition["required"]


def _assert_required_fields_and_ref_targets(cleaned_by_name, original_by_name):
    for name in ("grep_search", "glob_search"):
        assert "pattern" in cleaned_by_name[name]["properties"]
        assert "pattern" in cleaned_by_name[name]["required"]
        assert cleaned_by_name[name]["required"] == original_by_name[name]["required"]

    todo_write = original_by_name["todo_write"]
    _assert_ref_target_inlined(
        cleaned_by_name["todo_write"]["properties"]["todos"]["items"],
        todo_write,
        todo_write["properties"]["todos"]["items"],
    )

    task_delegate = original_by_name["task_delegate"]
    cleaned_branches = cleaned_by_name["task_delegate"]["properties"]["tasks"]["anyOf"]
    original_branches = task_delegate["properties"]["tasks"]["anyOf"]
    assert len(cleaned_branches) == len(original_branches)
    for cleaned_branch, original_branch in zip(cleaned_branches, original_branches):
        # The list branch refers to the task through "items"; the single-task
        # branch is the reference itself.
        _assert_ref_target_inlined(
            cleaned_branch.get("items", cleaned_branch),
            task_delegate,
            original_branch.get("items", original_branch),
        )

    serialized = json.dumps(cleaned_by_name)
    assert "$ref" not in serialized
    assert "$defs" not in serialized
    # No built-in reference is recursive or over budget, so none becomes a hint.
    assert "See: " not in serialized


def test_consecutive_copilot_requests_send_identical_tools_json(monkeypatch):
    tools = get_all_tools()
    snapshot = _snapshot(tools)
    payloads = _capture_request_tools(monkeypatch)
    model = _model()

    for _ in range(3):
        _send(model, tools)

    assert len(payloads) == 3
    assert len({len(payload) for payload in payloads}) == 1
    assert payloads[0] == payloads[1] == payloads[2]
    _assert_unchanged(snapshot)


@pytest.mark.parametrize("streaming", [False, True], ids=["get_response", "stream_response"])
def test_copilot_retries_resend_identical_tools_json(monkeypatch, streaming):
    tools = get_all_tools()
    snapshot = _snapshot(tools)
    payloads = _capture_request_tools(monkeypatch, retryable_failures=2)
    model = _model()

    _send(model, tools, streaming=streaming)
    _send(model, tools, streaming=streaming)

    # First request: two failed attempts and a final one; second request: one attempt.
    assert len(payloads) == 4
    assert len(set(payloads)) == 1
    _assert_unchanged(snapshot)


def test_copilot_request_keeps_required_fields_and_ref_targets(monkeypatch):
    tools = get_all_tools()
    original_by_name = {tool.name: copy.deepcopy(tool.params_json_schema) for tool in tools}
    payloads = _capture_request_tools(monkeypatch)

    _send(_model(), tools)

    sent = json.loads(payloads[0])
    assert [tool["function"]["name"] for tool in sent] == [tool.name for tool in tools]
    assert {tool["function"]["strict"] for tool in sent} == {False}
    cleaned_by_name = {tool["function"]["name"]: tool["function"]["parameters"] for tool in sent}
    _assert_required_fields_and_ref_targets(cleaned_by_name, original_by_name)


def test_copilot_cleaning_does_not_leak_into_other_agents(monkeypatch):
    tools = get_all_tools()
    payloads = _capture_request_tools(monkeypatch)
    other_model = _model("openai/gpt-4.1")

    _send(other_model, tools)
    _send(_model(), tools)
    _send(other_model, tools)

    before, _copilot, after = payloads
    assert before == after
    sent = {tool["function"]["name"]: tool["function"] for tool in json.loads(after)}
    assert sent["todo_write"]["strict"] is True
    assert "$defs" in sent["todo_write"]["parameters"]
    assert "pattern" in sent["grep_search"]["parameters"]["required"]


async def _not_invoked(_context, _arguments):
    raise AssertionError("tool must not run")


def _mcp_tool(schema, name="mcp__graph__query"):
    # MCP tools keep their raw schema (convert_schemas_to_strict=False).
    return FunctionTool(
        name=name,
        description="Query a graph.",
        params_json_schema=schema,
        on_invoke_tool=_not_invoked,
        strict_json_schema=False,
    )


def _mutually_recursive_mcp_tool():
    """An MCP tool whose raw schema has eight definitions that all refer to each other."""
    names = [f"T{i}" for i in range(8)]
    schema = {
        "type": "object",
        "$defs": {
            name: {
                "type": "object",
                "description": f"Node type {name}",
                "properties": {
                    other.lower(): {"$ref": f"#/$defs/{other}"} for other in names if other != name
                },
            }
            for name in names
        },
        "properties": {"root": {"$ref": "#/$defs/T0"}},
        "required": ["root"],
    }
    return _mcp_tool(schema)


def _ring_schema(size):
    """Definitions A0 → A1 → … → A{size - 1} → A0, linked through Optional[List] fields."""
    return {
        "type": "object",
        "$defs": {
            f"A{i}": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "next": {
                        "anyOf": [
                            {"type": "array", "items": {"$ref": f"#/$defs/A{(i + 1) % size}"}},
                            {"type": "null"},
                        ]
                    },
                },
                "required": ["name"],
            }
            for i in range(size)
        },
        "properties": {"root": {"$ref": "#/$defs/A0"}},
        "required": ["root"],
    }


# Prose, so that tokens grow with bytes as they do in real MCP schemas.
_PROSE = "Stores the related record, its owner and the audit trail used for replication. "


def _graph_schema(size, links, description="", spread=1):
    """Definitions N0 … N{size - 1}, each linked to ``links`` others through Optional fields.

    N{i} links to N{(i * spread + step) % size} for each step from 1 to ``links``.
    """
    targets = {i: [(i * spread + step) % size for step in range(1, links + 1)] for i in range(size)}
    return {
        "type": "object",
        "$defs": {
            f"N{i}": {
                "type": "object",
                "description": f"Node N{i}. {description}",
                "properties": {
                    "id": {"type": "integer"},
                    **{
                        f"n{target}": {"anyOf": [{"$ref": f"#/$defs/N{target}"}, {"type": "null"}]}
                        for target in targets[i]
                    },
                },
                "required": ["id"],
            }
            for i in range(size)
        },
        "properties": {"root": {"$ref": "#/$defs/N0"}},
        "required": ["root"],
    }


def test_copilot_request_with_mutually_recursive_schema_passes_preflight(monkeypatch):
    tool = _mutually_recursive_mcp_tool()
    payloads = _capture_request_tools(monkeypatch)
    model = RetryingLitellmModel(model="github_copilot/gpt-4.1", context_window=128_000)

    # Unrolling every path through the definitions made the tools JSON about
    # 5 MB, so preflight rejected the request before it was sent.
    for _ in range(3):
        _send(model, [tool])

    assert len(payloads) == 3
    assert len(set(payloads)) == 1
    assert len(payloads[0]) < 2 * len(json.dumps(tool.params_json_schema))
    (sent,) = json.loads(payloads[0])
    parameters = sent["function"]["parameters"]
    assert parameters["required"] == ["root"]
    # Every member keeps its fields under T0; the recursive budget cuts below it.
    root = parameters["properties"]["root"]
    for i in range(1, 8):
        member = root["properties"][f"t{i}"]
        assert member["description"] == f"Node type T{i}"
        assert len(member["properties"]) == 7
    assert root["properties"]["t1"]["properties"]["t2"]["description"] == "See: T2"


@pytest.mark.parametrize(
    "schema", [_ring_schema(250), _graph_schema(300, links=3)], ids=["ring", "graph"]
)
def test_large_recursive_schemas_are_cleaned_for_copilot_and_claude_oauth(monkeypatch, schema):
    tool = _mcp_tool(schema)
    payloads = _capture_request_tools(monkeypatch)

    # Inlining recursed once per definition on a path until the stack overflowed:
    # Copilot fell back to the raw schema and the Claude OAuth request failed.
    _send(_model(), [tool])
    openai_tools = _to_dump_compatible([ChatCompletionsConverter.tool_to_openai(tool)])
    (claude_tool,) = _claude_oauth_tools(openai_tools)

    (copilot_tool,) = json.loads(payloads[0])
    root_definition = _definition(schema, schema["properties"]["root"]["$ref"])
    for parameters in (copilot_tool["function"]["parameters"], claude_tool["input_schema"]):
        serialized = json.dumps(parameters)
        assert "$ref" not in serialized and "$defs" not in serialized
        assert parameters["required"] == ["root"]
        assert parameters["properties"]["root"]["required"] == root_definition["required"]


@pytest.mark.parametrize(
    ("tool_count", "schema"),
    [
        (1, _graph_schema(120, links=2, description=6 * _PROSE, spread=7)),
        (15, _graph_schema(16, links=3, description=_PROSE)),
    ],
    ids=["one-large-graph", "fifteen-small-graphs"],
)
def test_copilot_request_with_recursive_mcp_tools_passes_preflight(monkeypatch, tool_count, schema):
    tools = [_mcp_tool(schema, name=f"mcp__db__query_{i}") for i in range(tool_count)]
    payloads = _capture_request_tools(monkeypatch)
    model = RetryingLitellmModel(model="github_copilot/gpt-4.1", context_window=128_000)

    # Each recursive group used to unroll until the budget for shared
    # definitions ran out, so the tools JSON outgrew the context window.
    _send(model, tools)

    assert len(payloads) == 1
    assert len(json.loads(payloads[0])) == tool_count
    assert "$ref" not in payloads[0] and "$defs" not in payloads[0]
    assert len(payloads[0]) < 2 * tool_count * len(json.dumps(schema))


def test_clean_json_schema_is_pure_and_idempotent_for_builtin_tools():
    for tool in get_all_tools():
        schema = tool.params_json_schema
        schema_copy = copy.deepcopy(schema)

        once = clean_json_schema(schema)
        twice = clean_json_schema(once)

        assert schema == schema_copy, tool.name
        assert json.dumps(twice) == json.dumps(once), tool.name
        assert once.get("required", []) == schema_copy.get("required", []), tool.name
        serialized = json.dumps(once)
        assert "$ref" not in serialized and "$defs" not in serialized, tool.name


def _claude_oauth_tools(openai_tools):
    body = asyncio.run(
        ClaudeOAuthLLM()._build_request_body(
            "claude/claude-sonnet-4-5",
            [{"role": "user", "content": "hello"}],
            tools=openai_tools,
        )
    )
    return body["tools"]


def test_claude_oauth_tool_schemas_keep_required_fields_and_are_stable():
    tools = get_all_tools()
    original_by_name = {tool.name: copy.deepcopy(tool.params_json_schema) for tool in tools}
    # The OAuth request path hands the adapter SDK-converted chat tools.
    openai_tools = _to_dump_compatible(
        [ChatCompletionsConverter.tool_to_openai(tool) for tool in tools]
    )
    openai_tools_copy = copy.deepcopy(openai_tools)

    builds = [_claude_oauth_tools(openai_tools) for _ in range(3)]

    assert openai_tools == openai_tools_copy
    assert json.dumps(builds[0]) == json.dumps(builds[1]) == json.dumps(builds[2])
    cleaned_by_name = {tool["name"]: tool["input_schema"] for tool in builds[0]}
    assert list(cleaned_by_name) == [tool.name for tool in tools]
    for name, original in original_by_name.items():
        if original.get("properties"):
            assert cleaned_by_name[name]["required"] == original["required"], name
    _assert_required_fields_and_ref_targets(cleaned_by_name, original_by_name)


def test_claude_oauth_bounds_mutually_recursive_schema():
    tool = _mutually_recursive_mcp_tool()
    openai_tools = _to_dump_compatible([ChatCompletionsConverter.tool_to_openai(tool)])

    builds = [json.dumps(_claude_oauth_tools(openai_tools)) for _ in range(2)]

    assert builds[0] == builds[1]
    assert len(builds[0]) < 2 * len(json.dumps(tool.params_json_schema))
