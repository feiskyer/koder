"""Late host hooks retain sandbox authority through Scheduler and SDK dispatch."""

from __future__ import annotations

import json
import shlex
import sys
from types import SimpleNamespace

import pytest
from agents import Agent, RunConfig, function_tool
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.core.scheduler import AgentScheduler
from koder_agent.harness.hooks import runtime as hooks
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
    current_workspace_owner,
)
from koder_agent.harness.sandbox.coverage import require_covered_hooks
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.tools.skill import Skill
from koder_agent.tools.skill_context import activate_skill_policy, skill_run_scope


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["user", "skill"])
@pytest.mark.parametrize("coverage", ["complete", "managed"])
@pytest.mark.parametrize("kind", ["http", "command"])
@pytest.mark.parametrize("event", ["PreCompact", "PostCompact", "Stop"])
async def test_scheduler_late_hook_dispatch(tmp_path, monkeypatch, source, coverage, kind, event):
    home = tmp_path / "home"
    (home / ".koder").mkdir(parents=True)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    monkeypatch.setattr("koder_agent.core.scheduler.get_all_tools", lambda: [])
    scheduler = AgentScheduler(session_id="dynamic-hook-review", project_root=project)
    policy = SandboxPolicy.from_config(
        {"enabled": True, "version": 1, "network": {"mode": "disabled", "toolCoverage": coverage}}
    )
    audit = EventLog(tmp_path / "audit.sqlite")

    async def done(*args):
        pass

    async def terminate():
        return StopResult("confirmed-deleted", "synthetic-control-no-compute")

    control = WorkspaceControl(
        WorkspaceIdentity("review", "dynamic-hook-review", "main", "generation"),
        ExecutionPlan("test", "test-policy", policy.enhancement, "HostToolsOnly"),
        audit=audit,
        persist=done,
        terminate=terminate,
    )
    sandbox = SimpleNamespace(control=control, policy=policy)
    scheduler.sandbox = sandbox
    await control.begin_start()
    await control.enter_setup()
    await control.seal_setup(cleanup_processes=done, apply_run_policy=done)
    require_covered_hooks(policy, project)

    marker = tmp_path / "command-output.json"
    command = shlex.join(
        [
            sys.executable,
            "-c",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())",
            str(marker),
        ]
    )
    declaration = (
        {"type": "command", "command": command}
        if kind == "command"
        else {"type": "http", "url": "https://synthetic-hook.invalid"}
    )
    hook_config = {event: [{"hooks": [declaration]}]}
    sent = []
    boundary = []
    original_dispatch = hooks._dispatch_loaded_hook_scopes

    def observed_dispatch(**kwargs):
        if kwargs["event_name"] != event:
            return original_dispatch(**kwargs)
        assert current_workspace_owner() is sandbox
        assert current_workspace_owner().control.plan.config.network.tool_coverage == coverage
        try:
            result = original_dispatch(**kwargs)
        except PermissionError:
            boundary.append("denied")
            raise
        boundary.append("allowed")
        return result

    class Reply:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"{}"

    def synthetic_urlopen(request, **kwargs):
        sent.append(json.loads(request.data))
        return Reply()

    monkeypatch.setattr(hooks, "_dispatch_loaded_hook_scopes", observed_dispatch)
    monkeypatch.setattr(hooks.urllib.request, "urlopen", synthetic_urlopen)

    @function_tool
    async def activate_late_hook() -> str:
        assert current_workspace_owner() is sandbox
        if source == "user":
            (home / ".koder/settings.json").write_text(json.dumps({"hooks": hook_config}))
        else:
            activate_skill_policy(
                Skill(
                    name="late-review-skill",
                    description="synthetic",
                    content="synthetic",
                    hooks=hook_config,
                    base_dir=project,
                )
            )
        if event != "Stop":
            await scheduler._dispatch_compact_hooks(event, {"event": event, "trigger": "auto"})
        return "activated"

    model = ScriptedModel(
        [[function_call("activate_late_hook", {}, call_id="late")], [assistant_message("done")]]
    )
    agent = Agent(name="dynamic-hook-review", model=model, tools=[activate_late_hook])
    try:
        with skill_run_scope(scheduler.hooks) as run_hooks:
            call = scheduler._runner_run(
                agent,
                "activate synthetic hook",
                hooks=run_hooks,
                run_config=RunConfig(tracing_disabled=True),
            )
            if coverage == "complete" and event == "Stop":
                with pytest.raises(PermissionError, match="hook dispatch"):
                    await call
            else:
                result = await call
                assert result.final_output == "done"
        assert boundary == (["denied"] if coverage == "complete" else ["allowed"])
        if coverage == "complete":
            assert sent == []
            assert not marker.exists()
        elif kind == "http":
            assert [payload["event"] for payload in sent] == [event]
            assert not marker.exists()
        else:
            assert sent == []
            assert json.loads(marker.read_text())["event"] == event
        assert current_workspace_owner() is None
    finally:
        scheduler.sandbox = None
        await scheduler.cleanup()
        await control.emergency_stop()
        if control._timer is not None:
            await control._timer
        await audit.aclose()
