import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.testing import ScriptedModel

from koder_agent.agentic.agent import create_dev_agent
from koder_agent.harness.agents.definitions import (
    filter_tools_for_agent_definition,
    parse_agent_from_json,
)
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from tests.harness.sandbox.test_run_state import patch_provider
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest.mark.asyncio
@pytest.mark.parametrize("memory", [None, "project"])
@pytest.mark.parametrize(
    "denied,blocked",
    [
        ("exec_command", "exec_command"),
        ("LS", "list_directory"),
        ("list_directory", "list_directory"),
        ("view_image", "view_image"),
        ("apply_patch", "apply_patch"),
        ("Bash", "exec_command"),
    ],
)
async def test_review_generated_tools_keep_explicit_denials(
    binding, monkeypatch, denied, blocked, memory
):
    definition = parse_agent_from_json(
        "limited",
        {
            "description": "fixture",
            "prompt": "fixture",
            "tools": ["Read", "Bash", "Edit"],
            "disallowedTools": [denied],
            "memory": memory,
        },
    )
    base = filter_tools_for_agent_definition(
        definition, [SimpleNamespace(name=name) for name in binding.runtime.allowed]
    )
    runtime = await ManagedSandbox.from_settings(
        origin=binding.origin,
        history=binding.history,
        allowed_tools=base,
        data_root=binding.runtime.data_root / "limited",
    )
    patch_provider(monkeypatch, lambda **_: ScriptedModel([]))
    try:
        agent = await create_dev_agent(
            base,
            sandbox=runtime,
            instructions_override="fixture",
            tool_filter=partial(filter_tools_for_agent_definition, definition),
        )
        names = {tool.name for tool in agent.tools}
        assert blocked not in names
        assert blocked not in {tool.name for tool in runtime.tools}
        assert "read_file" in names
        if denied not in {"Bash", "exec_command"}:
            assert "exec_command" in names
        if denied != "apply_patch":
            assert "apply_patch" in names
    finally:
        await runtime.aclose()


def test_review_workspace_aliases_do_not_expand_host_allowlists():
    definition = parse_agent_from_json(
        "reader", {"description": "fixture", "prompt": "fixture", "tools": ["Read"]}
    )
    tools = [SimpleNamespace(name=name) for name in ("read_file", "list_directory", "view_image")]
    assert [tool.name for tool in filter_tools_for_agent_definition(definition, tools)] == [
        "read_file"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize(
    "command",
    ["touch ../.env", "printf bad >../.env", "touch ../.git/config", "touch {root}/repo/.env"],
)
async def test_review_protected_targets_use_command_directory(binding, absolute, command):
    (binding.origin / "src").mkdir()
    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    root = Path(session.state.manifest.root)
    command = command.format(root=root)
    workdir = str(root / "repo/src") if absolute else "src"
    denied = await binding.invoke("exec_command", {"cmd": command, "workdir": workdir})
    assert "protected path" in denied, denied
    assert not (root / "repo/.env").exists()
    result = json.loads(
        await binding.invoke("exec_command", {"cmd": "touch allowed", "workdir": workdir})
    )
    assert result["exit_code"] == 0
    assert (root / "repo/src/allowed").exists()


@pytest.mark.asyncio
async def test_review_configured_cwd_keeps_project_protected_roots(binding):
    (binding.origin / "src").mkdir()
    binding.runtime.cwd = "repo/src"
    denied = await binding.invoke("exec_command", {"cmd": "touch ../.env"})
    assert "protected path" in denied
    allowed = json.loads(await binding.invoke("exec_command", {"cmd": "touch ../ordinary"}))
    assert allowed["exit_code"] == 0


@pytest.mark.asyncio
async def test_review_workspace_root_resolves_imported_project_targets(binding):
    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    root = str(session.state.manifest.root)
    denied = await binding.invoke("exec_command", {"cmd": "touch repo/.env", "workdir": root})
    assert "protected path" in denied, denied
    allowed = json.loads(
        await binding.invoke("exec_command", {"cmd": "touch repo/ordinary", "workdir": root})
    )
    assert allowed["exit_code"] == 0


@pytest.mark.asyncio
async def test_review_script_source_exception_does_not_allow_later_protected_writes(binding):
    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    path = str(Path(session.state.manifest.root) / "repo/.koder/skill.py")
    for command in (f"python3 {path} ; touch {path}", f"python3 {path} > {path}"):
        denied = await binding.invoke("exec_command", {"cmd": command})
        assert "protected path" in denied, denied


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["; ", "\n"])
async def test_review_failed_cd_stops_entire_script(binding, separator):
    result = json.loads(
        await binding.invoke(
            "exec_command",
            {
                "cmd": "printf first" + separator + "touch misplaced",
                "workdir": "missing-dir",
            },
        )
    )
    session = await binding.runtime.workspace.start()
    root = Path(session.state.manifest.root)
    assert not (root / "misplaced").exists()
    assert not (root / "repo/misplaced").exists()
    assert result["exit_code"] != 0


@pytest.mark.asyncio
async def test_review_dot_directory_matches_default(binding):
    default = json.loads(await binding.invoke("exec_command", {"cmd": "pwd"}))
    explicit = json.loads(await binding.invoke("exec_command", {"cmd": "pwd", "workdir": "."}))
    assert explicit == default


@pytest.mark.asyncio
async def test_review_dot_directory_matches_default_for_host_exclusion(binding):
    from tests.harness.sandbox.test_sdk_binding import _configured_runtime

    runtime = await _configured_runtime(binding, importProject=False, excludedCommands=["pwd"])
    try:
        tool = next(tool for tool in runtime.tools if tool.name == "exec_command")
        default = json.loads(await tool.on_invoke_tool(None, json.dumps({"cmd": "pwd"})))
        explicit = json.loads(
            await tool.on_invoke_tool(None, json.dumps({"cmd": "pwd", "workdir": "."}))
        )
        assert explicit == default
        assert explicit["execution"] == "configured host exclusion"
    finally:
        await runtime.aclose()
