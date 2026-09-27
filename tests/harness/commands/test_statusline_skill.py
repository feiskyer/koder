from types import SimpleNamespace

import pytest

from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.tools.skill import Skill
from koder_agent.tools.skill_context import get_active_restrictions


@pytest.mark.asyncio
async def test_statusline_wrapper_preserves_custom_skill_policy(monkeypatch):
    skill = Skill(
        name="update-config",
        description="Custom configuration",
        content="Human configuration recipe: $ARGUMENTS",
        allowed_tools=["read_file"],
        disable_model_invocation=True,
    )
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    monkeypatch.setattr(handler, "_available_skills", lambda: {skill.name: skill})

    async def handle(prompt, render_output=True):
        restrictions = get_active_restrictions()
        assert restrictions.loaded_skills == ["update-config"]
        assert restrictions.allowed_tools == {"read_file"}
        assert prompt == "Human configuration recipe: Configure the Koder statusLine: show model"
        return "configuration inspected, no edits"

    scheduler = SimpleNamespace(handle=handle, session=SimpleNamespace(session_id="policy"))
    assert await handler.handle_slash_input("/statusline show model", scheduler=scheduler) == (
        "configuration inspected, no edits"
    )
    assert get_active_restrictions() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["hidden", "disabled", "denied"])
async def test_statusline_wrapper_cannot_bypass_skill_availability_or_permissions(
    monkeypatch, reason
):
    permissions = PermissionService.default()
    if reason == "denied":
        permissions.add_rule("Skill", "deny", "Skill(update-config *)")
    skill = Skill(
        name="update-config",
        description="Custom configuration",
        content="Settings: $ARGUMENTS",
        user_invocable=reason != "hidden",
    )
    handler = HarnessInteractiveCommandHandler(emit_console=False, permission_service=permissions)
    monkeypatch.setattr(
        handler, "_available_skills", lambda: {} if reason == "disabled" else {skill.name: skill}
    )

    async def unexpected(*args, **kwargs):
        pytest.fail("Unavailable or denied skill reached the model")

    result = await handler.handle_slash_input(
        "/statusline show model", scheduler=SimpleNamespace(handle=unexpected)
    )
    assert ("skills: blocked" if reason == "denied" else "skill is unavailable") in result


@pytest.mark.asyncio
async def test_denied_plan_fork_never_falls_back_to_general_purpose(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / ".koder"
    directory.mkdir()
    (directory / "settings.json").write_text('{"permissions":{"deny":["Agent(Plan)"]}}')
    service = AgentService.for_test(tmp_path)
    try:
        handler = HarnessInteractiveCommandHandler(emit_console=False, agent_service=service)
        result = await handler.handle_slash_input("/fork Plan inspect", scheduler=None)
        assert result == "fork: agent is unavailable: Plan"
        assert not service.list_records()
    finally:
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["buddy", "stuck", "fewer-permission-prompts"])
async def test_retired_builtin_names_still_allow_user_owned_skills(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".koder" / "skills" / name / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        f"---\nname: {name}\ndescription: Human-owned recipe\n---\nHuman content: $ARGUMENTS"
    )
    before = path.read_bytes()
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    assert (
        await handler.handle_slash_input(f"/{name} test", scheduler=None) == "Human content: test"
    )
    assert path.read_bytes() == before
