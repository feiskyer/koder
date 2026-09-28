"""Single truncation point for tool outputs (prompt cache design 7.2.2, D1 hybrid, X02).

Where the configured route caches its session history, a tool output takes its
final form at creation and ``add_items`` stores it as this turn sent it; an
explicit ``KODER_MICRO_COMPACT_MAX_CHARS`` smaller than a creation cap applies
there, once. Elsewhere storage keeps truncating oversized outputs, as before.
Both routes below are the same loopback endpoint: declaring its cache protocol
is what makes history caching effective.
"""

import json
from contextlib import ExitStack, closing
from types import SimpleNamespace

import pytest
from agents import ModelSettings

import koder_agent.config.manager as config_manager
from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.agentic.prompt_cache import session_prompt_cache_key
from koder_agent.agentic.request_context import build_request_context, request_context_scope
from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness.agents import service as service_module
from koder_agent.harness.agents.definitions import BUILTIN_AGENT_DEFINITIONS
from koder_agent.harness.agents.runtime_context import agent_session_scope
from koder_agent.harness.memory.micro_compact import (
    DEFAULT_MAX_RESULT_CHARS,
    ENABLED_ENV,
    MAX_CHARS_ENV,
    TRUNCATION_MARKER,
)
from koder_agent.harness.memory.storage_policy import creation_char_cap, history_caching_effective
from koder_agent.mcp.limits import truncate_call_tool_result, truncate_mcp_text
from koder_agent.tools import file as file_tools
from koder_agent.tools.compat import DEFAULT_MAX_TOOL_OUTPUT_CHARS, function_tool
from koder_agent.tools.file_state import ReadFileState

LOOPBACK = "http://127.0.0.1:9/v1"
_ROUTE_ENV = (
    "KODER_MODEL",
    "KODER_BASE_URL",
    "KODER_API_KEY",
    "KODER_PROMPT_CACHE_MODE",
    "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "AZURE_API_VERSION",
    ENABLED_ENV,
    MAX_CHARS_ENV,
    "KODER_MAX_TOOL_OUTPUT_CHARS",
    "MAX_MCP_OUTPUT_TOKENS",
)


@pytest.fixture
def route(monkeypatch, tmp_path):
    """Pin the configured route; ``route(caching=...)`` declares the endpoint or not."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(config_manager, "_config_manager", None)
    for name in _ROUTE_ENV:
        monkeypatch.delenv(name, raising=False)

    def pin(*, caching: bool) -> None:
        monkeypatch.setenv("KODER_MODEL", "openai/koder-hybrid-fixture")
        monkeypatch.setenv("KODER_BASE_URL", LOOPBACK)
        if caching:
            monkeypatch.setenv("KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL", "implicit_prefix")
        else:
            monkeypatch.delenv("KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL", raising=False)
        assert history_caching_effective() is caching

    return pin


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "_file_state", ReadFileState())
    with ExitStack() as resources:

        def create(session_id: str) -> EnhancedSQLiteSession:
            return resources.enter_context(
                closing(EnhancedSQLiteSession(session_id, db_path=str(tmp_path / "hybrid.db")))
            )

        yield create


def _pair(call_id: str, output) -> list[dict]:
    return [
        {"type": "function_call", "call_id": call_id, "name": "read_file", "arguments": "{}"},
        {"type": "function_call_output", "call_id": call_id, "output": output},
    ]


async def invoke(tool, **arguments):
    return await tool.on_invoke_tool(None, json.dumps(arguments))


def _echo_tool():
    @function_tool
    def echo(size: int) -> str:
        """Return ``size`` characters."""
        return "".join(chr(ord("a") + index % 26) for index in range(size))

    return echo


def _raw_tool(value: str):
    @function_tool
    def raw() -> str:
        """Return the captured string unchanged."""
        return value

    return raw


def _agent_reply(size: int) -> str:
    """agent_tool's sync-mode reply carrying a ``size``-character result."""
    return json.dumps(
        {"status": "completed", "agent_type": "general-purpose", "result": "r" * size}
    )


def write_lines(path, count: int) -> None:
    """Write ``count`` lines that read_file renders as 97 characters each."""
    path.write_text(
        "".join(f"line {index:04d} " + "x" * 80 + "\n" for index in range(count)),
        encoding="utf-8",
    )


# -- which route caches its history -------------------------------------------


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        pytest.param({}, False, id="undeclared-endpoint"),
        pytest.param({"KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL": "openai_key_only"}, True, id="key"),
        pytest.param(
            {"KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL": "implicit_prefix"}, True, id="implicit"
        ),
        pytest.param(
            {"KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL": "bogus"}, False, id="invalid-setting"
        ),
        pytest.param(
            {"KODER_MODEL": "anthropic/claude-sonnet-4-5", "KODER_BASE_URL": None},
            True,
            id="anthropic-api-auto",
        ),
        pytest.param(
            {
                "KODER_MODEL": "anthropic/claude-sonnet-4-5",
                "KODER_BASE_URL": None,
                "KODER_PROMPT_CACHE_MODE": "passthrough",
            },
            False,
            id="anthropic-api-passthrough",
        ),
    ],
)
def test_history_caching_follows_the_configured_route(route, monkeypatch, env, expected):
    route(caching=False)
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
    assert history_caching_effective() is expected


# -- storage ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [25_000, 100_000])
async def test_caching_route_stores_new_outputs_as_sent(route, sessions, size):
    route(caching=True)
    session = sessions("as-sent")
    output = "Z" * size
    items = [*_pair("big", output), {"role": "tool", "content": output, "tool_call_id": "t"}]

    await session.add_items(items)

    assert await session.get_items() == items


@pytest.mark.asyncio
async def test_non_caching_route_still_truncates_on_save(route, sessions):
    route(caching=False)
    session = sessions("truncated")
    output = "Z" * 25_000

    await session.add_items(_pair("big", output))

    stored = (await session.get_items())[1]["output"]
    assert stored == output[:DEFAULT_MAX_RESULT_CHARS] + TRUNCATION_MARKER.format(
        original=25_000, truncated=DEFAULT_MAX_RESULT_CHARS
    )


# -- the route of the session being saved --------------------------------------

# The configured main route is one thing; a session's owner may run on another:
# an agent definition's or KODER_SUBAGENT_MODEL model, a fork on its parent's.
CACHED_ROUTE = "anthropic/claude-sonnet-4-5"
UNCACHED_ROUTE = "claude/claude-sonnet-4"  # A subscription route: no history caching.


def _wrapper(model: str) -> RetryingLitellmModel:
    return RetryingLitellmModel(model=model, api_key="sk-synthetic", context_window=128_000)


def _bound(owner: str, model: str):
    """Bind the request context an owner on ``model`` binds around its runs."""
    return request_context_scope(
        build_request_context(
            owner_id=owner,
            model=_wrapper(model),
            cache_key=session_prompt_cache_key(owner),
            model_settings=ModelSettings(),
        )
    )


def _truncated(output: str) -> str:
    return output[:DEFAULT_MAX_RESULT_CHARS] + TRUNCATION_MARKER.format(
        original=len(output), truncated=DEFAULT_MAX_RESULT_CHARS
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("main_caching", "child_route", "as_sent"),
    [
        pytest.param(False, CACHED_ROUTE, True, id="cached-child-of-uncached-main"),
        pytest.param(True, UNCACHED_ROUTE, False, id="uncached-child-of-cached-main"),
    ],
)
async def test_a_run_stores_outputs_by_its_own_route(
    route, sessions, monkeypatch, main_caching, child_route, as_sent
):
    route(caching=main_caching)
    child = sessions("child-run")
    output = "Z" * 25_000

    with _bound("child-run", child_route):
        await child.add_items(_pair("big", output))
        # Its tools create outputs for the same route the session stores by.
        monkeypatch.setenv(MAX_CHARS_ENV, "1000")
        assert creation_char_cap(DEFAULT_MAX_TOOL_OUTPUT_CHARS) == (
            1000 if as_sent else DEFAULT_MAX_TOOL_OUTPUT_CHARS
        )

    stored = (await child.get_items())[1]["output"]
    assert stored == (output if as_sent else _truncated(output))
    assert child.take_storage_truncation() is not as_sent


@pytest.mark.asyncio
async def test_another_owners_context_never_decides_a_sessions_storage(route, sessions):
    route(caching=False)
    output = "Z" * 25_000
    # A parent's run on a cached route saving into another session, such as a
    # child's seed before the child binds its own context.
    with _bound("parent-run", CACHED_ROUTE):
        seeded = sessions("seeded")
        await seeded.add_items(_pair("big", output))
        declared = sessions("declared")
        declared.history_caching = True  # The child's own route, set by its owner.
        await declared.add_items(_pair("big", output))

    assert (await seeded.get_items())[1]["output"] == _truncated(output)
    assert (await declared.get_items())[1]["output"] == output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("main_caching", "child_route", "as_sent"),
    [
        pytest.param(False, CACHED_ROUTE, True, id="cached-child-of-uncached-main"),
        pytest.param(True, UNCACHED_ROUTE, False, id="uncached-child-of-cached-main"),
    ],
)
async def test_a_childs_seed_is_stored_by_the_childs_route(
    route, monkeypatch, main_caching, child_route, as_sent
):
    route(caching=main_caching)
    output = "S" * 25_000
    seen = []

    async def create_dev_agent(tools, **kwargs):
        return SimpleNamespace(model=_wrapper(child_route), model_settings=ModelSettings())

    async def run(agent, run_input, *, session, **kwargs):
        seen.append(await session.get_items())
        return SimpleNamespace(final_output="done")

    monkeypatch.setattr(service_module, "create_dev_agent", create_dev_agent)
    monkeypatch.setattr(service_module, "Runner", SimpleNamespace(run=run))
    definition = next(d for d in BUILTIN_AGENT_DEFINITIONS if d.agent_type == "general-purpose")

    # Spawned from inside the parent's run, whose context is still bound.
    with _bound("parent-session", CACHED_ROUTE):
        await service_module._execute_agent_run(
            agent_definition=definition,
            prompt="Check it.",
            session_id="seeded-child",
            seed_items=[{"role": "user", "content": "Read it."}, *_pair("big", output)],
            cwd=None,
        )

    [items] = seen
    assert items[2]["output"] == (output if as_sent else _truncated(output))


@pytest.mark.asyncio
@pytest.mark.parametrize("caching", [True, False], ids=["caching", "non-caching"])
async def test_seeds_and_legacy_truncated_history_are_rewritten_byte_for_byte(
    route, sessions, caching
):
    """Fork/teammate seeds re-write stored items; neither route may alter them."""
    route(caching=caching)
    legacy = "L" * DEFAULT_MAX_RESULT_CHARS + TRUNCATION_MARKER.format(
        original=30_000, truncated=DEFAULT_MAX_RESULT_CHARS
    )
    parent = sessions("parent")
    await parent.add_items([*_pair("legacy", legacy), *_pair("fresh", "F" * 30_000)])
    stored = await parent.get_items()
    assert stored[1]["output"] == legacy
    assert (len(stored[3]["output"]) == 30_000) is caching

    child = sessions("child")
    await child.add_items(stored)

    assert await child.get_items() == stored


@pytest.mark.asyncio
async def test_explicit_limit_is_not_applied_again_on_save_where_caching(
    route, sessions, monkeypatch
):
    route(caching=True)
    monkeypatch.setenv(MAX_CHARS_ENV, "1000")
    session = sessions("explicit")
    items = _pair("big", "Q" * 5_000)

    await session.add_items(items)

    assert await session.get_items() == items


# -- creation -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_explicit_limit_applies_once_at_creation_with_the_compat_marker(
    route, sessions, monkeypatch
):
    route(caching=True)
    monkeypatch.setenv(MAX_CHARS_ENV, "1000")
    session = sessions("creation")

    output = await invoke(_echo_tool(), size=5_000)
    await session.add_items(_pair("echo", output))

    assert len(output) == 1_000
    assert "\n...[truncated 4" in output
    assert output.startswith("abcdefghij")
    # The turn sent exactly what storage keeps.
    assert (await session.get_items())[1]["output"] == output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caching", "env", "expected"),
    [
        pytest.param(True, {ENABLED_ENV: "0", MAX_CHARS_ENV: "1000"}, 5_000, id="disabled"),
        pytest.param(False, {MAX_CHARS_ENV: "1000"}, 5_000, id="non-caching"),
        pytest.param(True, {MAX_CHARS_ENV: "not-a-number"}, 5_000, id="invalid"),
        pytest.param(True, {MAX_CHARS_ENV: "-5"}, 5_000, id="non-positive"),
        pytest.param(True, {}, 5_000, id="default-limit-is-storage-only"),
        pytest.param(
            True,
            {MAX_CHARS_ENV: "4000", "KODER_MAX_TOOL_OUTPUT_CHARS": "3000"},
            3_000,
            id="creation-cap-smaller",
        ),
    ],
)
async def test_only_a_smaller_explicit_limit_on_a_caching_route_changes_creation(
    route, monkeypatch, caching, env, expected
):
    route(caching=caching)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    output = await invoke(_echo_tool(), size=5_000)

    assert len(output) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "sent_whole"),
    [
        pytest.param(_agent_reply(15_000), True, id="agent-reply"),
        pytest.param("[" * 100 + json.dumps("d" * 15_000) + "]" * 100, True, id="unvalidated"),
        pytest.param("[INFO] " + "x" * 15_000, False, id="json-like-text"),
    ],
)
async def test_explicit_limit_cuts_text_but_leaves_json_to_the_tool_output_cap(
    route, sessions, monkeypatch, payload, sent_whole
):
    """JSON is never cut, so the explicit limit could only replace it with an error.

    A finished subagent's reply between that limit and the tool-output cap
    reaches the turn whole and is stored as sent.
    """
    route(caching=True)
    monkeypatch.setenv(MAX_CHARS_ENV, "10000")
    session = sessions("json")

    output = await invoke(_raw_tool(payload))
    await session.add_items(_pair("json", output))

    assert (output == payload) is sent_whole
    assert len(output) == (len(payload) if sent_whole else 10_000)
    assert (await session.get_items())[1]["output"] == output


@pytest.mark.asyncio
async def test_json_above_the_tool_output_cap_reports_that_cap(route, monkeypatch):
    route(caching=True)
    monkeypatch.setenv(MAX_CHARS_ENV, "1000")
    monkeypatch.setenv("KODER_MAX_TOOL_OUTPUT_CHARS", "3000")
    payload = _agent_reply(5_000)

    output = await invoke(_raw_tool(payload))

    assert json.loads(output) == {
        "error": "tool_output_too_large",
        "original_chars": len(payload),
        "max_chars": 3_000,
    }


# -- MCP ----------------------------------------------------------------------


def _mcp_result(*texts: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text) for text in texts], isError=False
    )


@pytest.mark.asyncio
async def test_explicit_limit_cuts_mcp_output_after_the_token_cap(route, sessions, monkeypatch):
    route(caching=True)
    monkeypatch.setenv(MAX_CHARS_ENV, "1000")
    result = truncate_call_tool_result(_mcp_result("a" * 600, "b" * 50_000), "docs")

    first, second = (block.text for block in result.content)
    marker = "\n\n[MCP output from 'docs' truncated: 50600 chars -> limit 1000 chars]"
    assert (first, second) == ("a" * 600, "b" * 400 + marker)
    assert truncate_mcp_text("c" * 5_000, "docs") == "c" * 1_000 + marker.replace("50600", "5000")

    # The SDK hands MCP text to the model as input_text parts, stored as sent.
    session = sessions("mcp")
    output = [{"type": "input_text", "text": text} for text in (first, second)]
    await session.add_items(_pair("mcp", output))
    assert (await session.get_items())[1]["output"] == output


@pytest.mark.parametrize(
    ("caching", "env"),
    [
        pytest.param(False, {MAX_CHARS_ENV: "1000"}, id="non-caching"),
        pytest.param(True, {ENABLED_ENV: "off", MAX_CHARS_ENV: "1000"}, id="disabled"),
        pytest.param(True, {}, id="no-explicit-limit"),
    ],
)
def test_mcp_output_keeps_only_the_token_cap_otherwise(route, monkeypatch, caching, env):
    route(caching=caching)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    result = truncate_call_tool_result(_mcp_result("m" * 50_000), "docs")

    assert result.content[0].text == "m" * 50_000


def test_token_cap_below_the_explicit_limit_keeps_its_own_marker(route, monkeypatch):
    route(caching=True)
    monkeypatch.setenv(MAX_CHARS_ENV, "1000")
    monkeypatch.setenv("MAX_MCP_OUTPUT_TOKENS", "100")

    result = truncate_call_tool_result(_mcp_result("m" * 5_000), "docs")

    marker = "\n\n[MCP output from 'docs' truncated: 1250 tokens -> limit 100]"
    assert result.content[0].text == "m" * 400 + marker


# -- read-state ---------------------------------------------------------------


async def _read_then_edit(session, path) -> tuple[str, str]:
    with agent_session_scope(session):
        output = await invoke(file_tools.read_file, path=str(path))
    await session.add_items(_pair("read", output))
    with agent_session_scope(session):
        edited = await invoke(
            file_tools.edit_file, path=str(path), old_string="line 0000 ", new_string="LINE 0000 "
        )
    return output, edited


@pytest.mark.asyncio
async def test_full_read_above_the_storage_limit_stays_a_full_read(route, sessions, tmp_path):
    route(caching=True)
    session = sessions("full-read")
    path = tmp_path / "medium.txt"
    write_lines(path, 255)

    output, edited = await _read_then_edit(session, path)

    assert DEFAULT_MAX_RESULT_CHARS < len(output) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS
    assert (await session.get_items())[1]["output"] == output
    assert edited.startswith(f"Successfully edited {path}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lines", "env"),
    [
        pytest.param(510, {}, id="above-the-tool-output-cap"),
        pytest.param(255, {MAX_CHARS_ENV: "10000"}, id="above-an-explicit-limit"),
    ],
)
async def test_read_cut_at_creation_is_partial_and_blocks_edits(
    route, sessions, tmp_path, monkeypatch, lines, env
):
    route(caching=True)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    session = sessions("partial-read")
    path = tmp_path / "large.txt"
    write_lines(path, lines)

    output, edited = await _read_then_edit(session, path)

    assert "...[truncated" in output
    assert (await session.get_items())[1]["output"] == output
    assert session.file_read_state.is_partial_view(str(path))
    assert edited == "File was only partially read. Read the full file before editing."
    assert path.read_text(encoding="utf-8").startswith("line 0000 ")
