from types import SimpleNamespace

import pytest

from koder_agent.harness.agents.definitions import (
    get_agent_definitions,
    resolve_agent_mcp_server_configs,
)
from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.commands.agents_view import render_agent_details
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler


def agent_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\nname: linked-agent\ndescription: Linked fixture\n"
        "mcpServers:\n  - local-helper:\n      type: stdio\n      command: python\n"
        "---\nLinked agent instructions.\n"
    )
    return path


@pytest.mark.parametrize("source", ["user", "project"])
@pytest.mark.parametrize("layout", ["file", "directory", "root"])
def test_agent_definitions_support_linked_files_and_directories(
    tmp_path, monkeypatch, source, layout
):
    home, project = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    project.mkdir()
    (project / ".git").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    root = (home if source == "user" else project) / ".koder/agents"
    external = tmp_path / "external"
    target = agent_file(external / "nested/linked.md")
    if layout == "root":
        root.parent.mkdir()
        root.symlink_to(external, target_is_directory=True)
    else:
        root.mkdir(parents=True)
        if layout == "file":
            (root / "linked.md").symlink_to(target)
        else:
            (root / "library").symlink_to(external, target_is_directory=True)
    (external / "back").symlink_to(root, target_is_directory=True)
    (external / "broken").symlink_to(tmp_path / "absent", target_is_directory=True)
    definitions = get_agent_definitions(cwd=project)
    agent = next(a for a in definitions.active_agents if a.agent_type == "linked-agent")
    assert agent.source == ("userSettings" if source == "user" else "projectSettings")
    assert agent.system_prompt == "Linked agent instructions."
    details = render_agent_details([agent], requested_name=agent.agent_type)
    assert f"path: {agent.source_path}" in details
    if source == "project":
        assert str(project / ".koder/agents") in agent.source_path
        # Reading linked definitions does not bypass executable-source approval.
        assert resolve_agent_mcp_server_configs(agent) == []


@pytest.mark.asyncio
async def test_fork_uses_current_linked_definition_not_startup_snapshot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / ".git").mkdir()
    stale = get_agent_definitions(cwd=tmp_path)
    target = agent_file(tmp_path / "library/linked.md")
    directory = tmp_path / ".koder/agents"
    directory.mkdir(parents=True)
    (directory / "linked.md").symlink_to(target)
    seen = []

    async def execute(**kwargs):
        seen.append(kwargs["agent_definition"])
        return "linked result"

    monkeypatch.setattr("koder_agent.harness.agents.service._execute_agent_run", execute)
    service = AgentService.for_test(tmp_path)
    handler = HarnessInteractiveCommandHandler(agent_service=service, emit_console=False)
    try:
        output = await handler.handle_slash_input(
            "/fork linked-agent inspect", scheduler=SimpleNamespace(agent_definitions=stale)
        )
        assert "agent_type: linked-agent" in output
        record = service.list_records()[0]
        assert (await service.wait(record.id)).state == "completed"
        assert seen[0].system_prompt == "Linked agent instructions."
    finally:
        await service.aclose()
