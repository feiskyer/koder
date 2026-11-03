from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.harness.agents import service as service_module
from koder_agent.harness.agents.definitions import (
    AgentDefinition,
    parse_agent_from_json,
    parse_agent_markdown_file,
)
from koder_agent.harness.paths import harness_home_dir
from koder_agent.harness.sandbox_settings import resolve_sandbox_policy
from tests.harness.sandbox.test_run_state import patch_provider
from tests.harness.sandbox.test_sdk_binding import binding as binding


def init_repo(origin):
    def git(*args):
        subprocess.run(["git", *args], cwd=origin, check=True, capture_output=True)

    git("init")
    (origin / ".gitignore").write_text(".koder/\n")
    git("add", "sample.txt", ".gitignore")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "fixture",
    )


def test_agent_sandbox_parsing_preserves_legacy_identity_and_strips_plugin_authority(tmp_path):
    legacy = AgentDefinition(
        agent_type="legacy", when_to_use="test", system_prompt="test", source="built-in"
    )
    # Existing records keep their identity when new optional fields are unset.
    expected = "a6c46bd4a585cb7a248d3b1b7af3a76ed5f22c2357820bd31fcc551e406fb1e1"
    assert service_module.agent_definition_provenance(legacy)["sha256"] == expected
    configured = parse_agent_from_json(
        "reviewer",
        {
            "description": "test",
            "prompt": "test",
            "sandbox": {"backend": "unix-local", "importProject": False},
        },
    )
    assert configured.sandbox == {"backend": "unix-local", "importProject": False}
    source = tmp_path / "plugin.md"
    source.write_text(
        "---\nname: plugin\ndescription: fixture\nsandbox:\n  manifest:\n    environment:\n      value:\n        SECRET: {$env: SECRET}\n---\nInstructions\n"
    )
    plugin = parse_agent_markdown_file(source, base_dir=tmp_path, source="plugin")
    assert plugin.sandbox is None
    plugin_json = parse_agent_from_json(
        "plugin",
        {"description": "fixture", "prompt": "test", "sandbox": {"enabled": True}},
        source="plugin",
    )
    assert plugin_json.sandbox is None


def test_agent_policy_uses_worktree_then_parent_defaults_and_preserves_managed_authority(
    tmp_path, monkeypatch
):
    from koder_agent.harness import sandbox_settings as settings

    parent, child = tmp_path / "parent", tmp_path / "child"
    for path in (parent, child):
        (path / ".koder").mkdir(parents=True)
        (path / ".git").mkdir()
    (parent / ".koder/settings.local.json").write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "clientOptions": {"exposed_ports": [9001]},
                }
            }
        )
    )
    (child / ".koder/settings.local.json").write_text(
        json.dumps({"sandbox": {"networkAccess": False}})
    )
    inherited = resolve_sandbox_policy(child, settings_origin=parent)
    assert inherited.enabled and not inherited.network_access
    assert inherited.raw["clientOptions"]["exposed_ports"] == [9001]
    changed = resolve_sandbox_policy(child, settings_origin=parent, overrides={"backend": "docker"})
    assert changed.backend == "docker"
    assert "clientOptions" not in changed.raw
    monkeypatch.setattr(
        settings,
        "load_managed_settings",
        lambda: SimpleNamespace(
            valid=True, data={"sandbox": {"enabled": True, "networkAccess": False}}
        ),
    )
    constrained = resolve_sandbox_policy(
        child, settings_origin=parent, overrides={"networkAccess": True}
    )
    assert not constrained.network_access
    monkeypatch.setattr(
        settings,
        "load_managed_settings",
        lambda: SimpleNamespace(valid=True, data={"sandbox": {"enabled": False}}),
    )
    with pytest.raises(ValueError, match="managed settings disable"):
        resolve_sandbox_policy(child, settings_origin=parent, overrides=True)


def test_worktree_agent_definitions_shadow_parent_and_preserve_parent_denials(tmp_path):
    from koder_agent.harness.agents.definitions import (
        get_agent_definitions,
        resolve_agent_definition,
    )

    parent, child = tmp_path / "parent", tmp_path / "child"
    for root in (parent, child):
        (root / ".koder/agents").mkdir(parents=True)
        (root / ".git").mkdir()
    (parent / ".koder/agents/same.md").write_text(
        "---\nname: same\ndescription: parent\n---\nparent body\n"
    )
    (child / ".koder/agents/same.md").write_text(
        "---\nname: same\ndescription: child\n---\nchild body\n"
    )
    (parent / ".koder/agents/extra.md").write_text(
        "---\nname: extra\ndescription: fallback\n---\nparent extra\n"
    )
    (child / ".koder/agents/blocked.md").write_text(
        "---\nname: blocked\ndescription: denied\n---\nblocked\n"
    )
    (parent / ".koder/settings.json").write_text('{"permissions":{"deny":["Agent(blocked)"]}}')
    definitions = get_agent_definitions(cwd=child, settings_origin=parent)
    assert resolve_agent_definition("same", definitions).system_prompt.strip() == "child body"
    assert resolve_agent_definition("extra", definitions).system_prompt.strip() == "parent extra"
    assert resolve_agent_definition("blocked", definitions) is None


@pytest.mark.asyncio
async def test_worktree_skill_shadowing_and_origin_read_denial(binding):
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from tests.harness.sandbox.test_recovery import invoke

    parent = binding.origin
    child = parent / "private/worktree"
    child.mkdir(parents=True)
    (child / ".git").mkdir()
    (child / "sample.txt").write_text("child code")
    (parent / "private/secret.txt").write_text("private source")
    binding.settings.write_text(
        '{"sandbox":{"enabled":true,"backend":"unix-local","networkAccess":true,"denyRead":["private"]}}'
    )
    for root, name, description in (
        (parent, "same", "parent"),
        (parent, "parent-only", "fallback"),
        (child, "same", "child"),
    ):
        directory = root / ".koder/skills" / name
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {description}\n---\n{description} instructions\n"
        )
    runtime = await ManagedSandbox.from_settings(
        origin=child,
        settings_origin=parent,
        history=binding.history,
        allowed_tools=[
            SimpleNamespace(name=name) for name in (*binding.runtime.allowed, "get_skill")
        ],
        data_root=binding.runtime.data_root / "skill-source",
    )
    try:
        await runtime.prepare()
        assert runtime.skills.catalog["same"].description == "child"
        assert runtime.skills.catalog["parent-only"].description == "fallback"
        assert "child code" in await invoke(runtime, "read_file", path="sample.txt")
        with pytest.raises(PermissionError, match="denyRead"):
            await runtime._read_source(parent / "private/secret.txt")
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_agent_definitions_create_independent_manifests_when_project_sandbox_is_disabled(
    binding, monkeypatch
):
    binding.settings.write_text('{"sandbox":{"enabled":false}}')
    models = []

    def factory(**_):
        model = ScriptedModel(
            [
                [function_call("read_file", {"path": "packet.txt"}, call_id="read")],
                [assistant_message("reviewed")],
            ]
        )
        models.append(model)
        return model

    patch_provider(monkeypatch, factory)
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "agents"
    )
    try:
        for label in ("alpha-packet", "beta-packet"):
            definition = AgentDefinition(
                agent_type=label,
                when_to_use="test",
                system_prompt="review",
                source="built-in",
                sandbox={
                    "backend": "unix-local",
                    "networkAccess": True,
                    "importProject": False,
                    "manifest": {
                        "environment": {"value": {"PRIVATE_TEST_TOKEN": "synthetic-agent-token"}},
                        "entries": {"packet.txt": {"type": "file", "content": label}},
                    },
                },
            )
            assert (
                await service.run_sync(
                    agent_definition=definition, prompt="read the packet", cwd=binding.origin
                )
                == "reviewed"
            )
        assert "alpha-packet" in str(models[0].last_call.input)
        assert "beta-packet" not in str(models[0].last_call.input)
        assert "beta-packet" in str(models[1].last_call.input)
        assert "alpha-packet" not in str(models[1].last_call.input)
        assert not (binding.origin / "packet.txt").exists()
        for path in (harness_home_dir() / "sandboxes").glob("*/state.json"):
            assert "synthetic-agent-token" not in path.read_text()
            assert "settings_overrides" not in json.loads(path.read_text())
    finally:
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("sandboxed", [True, False])
async def test_agent_policy_reaches_legacy_shell_permissions_and_execution(
    binding, monkeypatch, sandboxed
):
    binding.settings.write_text(
        json.dumps(
            {"sandbox": {"enabled": not sandboxed, "backend": "unix-local", "networkAccess": True}}
        )
    )
    monkeypatch.setenv("PROFILE_SCOPE_SECRET", "synthetic-host-value")
    model = ScriptedModel(
        [
            [
                function_call(
                    "run_shell",
                    {"command": 'printf "%s" "${PROFILE_SCOPE_SECRET-unset}"'},
                    call_id="shell",
                )
            ],
            [assistant_message("done")],
        ]
    )
    patch_provider(monkeypatch, lambda **_: model)
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    override = (
        {"executionMode": "shell", "backend": "unix-local", "networkAccess": True}
        if sandboxed
        else False
    )
    definition = AgentDefinition(
        agent_type="shell-profile",
        when_to_use="test",
        system_prompt="test",
        source="built-in",
        sandbox=override,
    )
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "shell-agents"
    )
    try:
        assert (
            await service.run_sync(
                agent_definition=definition, prompt="read environment", cwd=binding.origin
            )
            == "done"
        )
        observed = str(model.last_call.input)
        if sandboxed:
            assert "synthetic-host-value" not in observed
            assert "unset" in observed
            assert "sandboxed: true" in observed
        else:
            assert "synthetic-host-value" in observed
        assert resolve_sandbox_policy(binding.origin).enabled is (not sandboxed)
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_agent_exclusion_executes_on_host_without_changing_global_exclusions(
    binding, monkeypatch
):
    binding.settings.write_text(
        '{"sandbox":{"enabled":true,"backend":"unix-local","networkAccess":true}}'
    )
    command = "printf host-exclusion > profile-host.txt"
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": command}, call_id="excluded")],
            [function_call("read_file", {"path": "profile-host.txt"}, call_id="sandbox-read")],
            [assistant_message("done")],
        ]
    )
    patch_provider(monkeypatch, lambda **_: model)
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    definition = AgentDefinition(
        agent_type="excluded-profile",
        when_to_use="test",
        system_prompt="test",
        source="built-in",
        sandbox={"excludedCommands": [command]},
    )
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "agents"
    )
    try:
        assert (
            await service.run_sync(
                agent_definition=definition, prompt="run excluded command", cwd=binding.origin
            )
            == "done"
        )
        assert (binding.origin / "profile-host.txt").read_text() == "host-exclusion"
        assert "configured host exclusion" in str(model.last_call.input)
        assert "FileNotFoundError" in str(model.last_call.input)
        assert resolve_sandbox_policy(binding.origin).excluded_commands == ()
    finally:
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("local_override", [False, True])
async def test_worktree_child_inherits_parent_settings_but_imports_its_own_files(
    binding, monkeypatch, local_override
):
    init_repo(binding.origin)
    binding.settings.write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "manifest": {
                        "entries": {"control.txt": {"type": "file", "content": "parent-setting"}}
                    },
                }
            }
        )
    )
    original = service_module.WorktreeService.create
    created = []

    def create(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        created.append(result)
        (result.path / "sample.txt").write_text("worktree-only\n")
        if local_override:
            (result.path / ".koder").mkdir(exist_ok=True)
            (result.path / ".koder/settings.local.json").write_text(
                json.dumps(
                    {
                        "sandbox": {
                            "manifest": {
                                "entries": {
                                    "control.txt": {"type": "file", "content": "child-setting"}
                                }
                            }
                        }
                    }
                )
            )
        return result

    monkeypatch.setattr(service_module.WorktreeService, "create", create)
    model = ScriptedModel(
        [
            [
                function_call(
                    "exec_command", {"cmd": "cat sample.txt; cat ../control.txt"}, call_id="read"
                )
            ],
            [assistant_message("child done")],
        ]
    )
    patch_provider(monkeypatch, lambda **_: model)
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "agents"
    )
    try:
        definition = AgentDefinition(
            agent_type="worktree-child",
            when_to_use="test",
            system_prompt="test",
            source="built-in",
            isolation="worktree",
        )
        assert (
            await service.run_sync(
                agent_definition=definition, prompt="read child", cwd=binding.origin
            )
            == "child done"
        )
        output = str(model.last_call.input)
        assert "worktree-only" in output
        assert ("child-setting" if local_override else "parent-setting") in output
        assert (binding.origin / "sample.txt").read_text() == "before\n"
        records = [
            json.loads(path.read_text())
            for path in (harness_home_dir() / "sandboxes").glob("*/state.json")
        ]
        record = next(row for row in records if row["origin"] == str(created[0].path.resolve()))
        assert record["settings_origin"] == str(binding.origin.resolve())
    finally:
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [False, True])
async def test_completed_sandbox_keeps_clean_worktree_for_resume_and_export(
    binding, monkeypatch, background
):
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

    init_repo(binding.origin)
    model = ScriptedModel(
        [
            [
                function_call(
                    "exec_command",
                    {"cmd": "printf remote-result > artifact.txt"},
                    call_id="artifact",
                )
            ],
            [assistant_message("completed")],
        ]
    )
    patch_provider(monkeypatch, lambda **_: model)
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "agents"
    )
    definition = AgentDefinition(
        agent_type="retained-child",
        when_to_use="test",
        system_prompt="test",
        source="built-in",
        isolation="worktree",
    )
    history = runtime = None
    try:
        if background:
            record = await service.launch_background(
                agent_definition=definition,
                prompt="write result",
                description="result",
                cwd=binding.origin,
            )
            record = await service.wait(record.id)
            assert record.state == "completed"
            assert record.worktree_path is not None
        else:
            assert (
                await service.run_sync(
                    agent_definition=definition, prompt="write result", cwd=binding.origin
                )
                == "completed"
            )
        paths = list((harness_home_dir() / "sandboxes").glob("*/state.json"))
        state = next(
            json.loads(path.read_text())
            for path in paths
            if json.loads(path.read_text())["origin"] != str(binding.origin)
        )
        origin = Path(state["origin"])
        assert origin.is_dir()
        assert not (origin / "artifact.txt").exists()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=origin, check=True, capture_output=True
        )
        assert status.stdout == b""
        history = EnhancedSQLiteSession(state["session_id"])
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            allowed_tools=[SimpleNamespace(name=name) for name in state["allowed_tools"]],
        )
        await runtime.prepare()
        assert await runtime.files._read_bytes("repo/artifact.txt") == b"remote-result"
        await runtime.export(["artifact.txt"])
        assert (origin / "artifact.txt").read_text() == "remote-result"
        assert not (binding.origin / "artifact.txt").exists()
    finally:
        if runtime is not None:
            await runtime.aclose()
        if history is not None:
            history.close()
        await service.aclose()


@pytest.mark.asyncio
async def test_paused_worktree_session_reloads_original_agent_config_and_resumes(
    binding, monkeypatch
):
    from koder_agent.core.scheduler import AgentScheduler
    from koder_agent.harness.agents.definitions import (
        get_agent_definitions,
        resolve_agent_definition,
    )
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
    from koder_agent.harness.sandbox.profile import remembered_workspace
    from koder_agent.harness.sandbox.run_state import CONTINUE_SANDBOX_RUN, PausedSandboxRun
    from koder_agent.harness.session_flow import _prepare_session_switch_target

    init_repo(binding.origin)
    binding.settings.write_text('{"sandbox":{"enabled":false}}')
    directory = binding.origin / ".koder/agents"
    directory.mkdir(parents=True)
    (directory / "reviewer.md").write_text("""---
name: worktree-reviewer
description: Isolated reviewer
isolation: worktree
sandbox:
  backend: unix-local
  networkAccess: true
  deferredTools: [exec_command]
  manifest:
    entries:
      packet.txt: {type: file, content: inherited-agent-packet}
---
Review the configured packet.
""")
    definition = resolve_agent_definition(
        "worktree-reviewer", get_agent_definitions(cwd=binding.origin)
    )
    assert definition is not None
    model = ScriptedModel(
        [
            [
                function_call(
                    "exec_command",
                    {"cmd": "cat ../packet.txt; printf resumed > result.txt"},
                    call_id="child-effect",
                )
            ]
        ]
    )
    patch_provider(monkeypatch, lambda **_: model)
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "agents"
    )
    scheduler = None
    try:
        result = await service.run_sync(
            agent_definition=definition, prompt="review", cwd=binding.origin
        )
        assert isinstance(result, PausedSandboxRun)
        loaded_sources = []

        def definitions(cwd, **kwargs):
            loaded_sources.append((cwd, kwargs))
            return get_agent_definitions(cwd=cwd, **kwargs)

        target = await _prepare_session_switch_target(
            SimpleNamespace(load_agent_definitions=definitions), result.session_id
        )
        assert target.cwd != binding.origin
        assert target.settings_origin == binding.origin
        assert loaded_sources == [(target.cwd, {"settings_origin": binding.origin})]
        assert target.agent_definition.sandbox == definition.sandbox
        assert not (target.cwd / ".koder/agents/reviewer.md").exists()
        record_path = remembered_workspace(target.cwd, result.session_id) / "state.json"
        approval_id = json.loads(record_path.read_text())["run_state"]["approvals"][0]["id"]
        monkeypatch.chdir(target.cwd)
        continuation = ScriptedModel([[assistant_message("resumed child complete")]])
        patch_provider(monkeypatch, lambda **_: continuation)
        monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
        scheduler = AgentScheduler(
            session_id=result.session_id,
            project_root=target.cwd,
            settings_origin=target.settings_origin,
            agent_definition=target.agent_definition,
            permission_service=binding.permissions,
            approver=AsyncMock(return_value=True),
        )
        handler = HarnessInteractiveCommandHandler(emit_console=False)
        assert "Decision saved" in await handler._execute_sandbox(
            scheduler, ["approve", approval_id]
        )
        assert scheduler.sandbox.workspace is None
        assert scheduler.sandbox.settings_origin == binding.origin
        assert (
            await scheduler.handle(CONTINUE_SANDBOX_RUN, render_output=False)
            == "resumed child complete"
        )
        assert "inherited-agent-packet" in str(continuation.last_call.input)
        assert await scheduler.sandbox.files._read_bytes("repo/result.txt") == b"resumed"
        assert not (target.cwd / "result.txt").exists()
    finally:
        if scheduler is not None:
            await scheduler.cleanup()
        await service.aclose()
