"""Fetch wiring through the real SDK runtime; TLS and backend adapters are local."""

import asyncio
from dataclasses import replace

import pytest

from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.sandbox.config import BootstrapStep
from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup
from tests.harness.sandbox.test_setup_fetch import PAYLOAD, saved
from tests.harness.sandbox.test_setup_fetch import fetch_setup as fetch_setup


def configure_steps(env, steps):
    env.owner.plan = replace(env.owner.plan, config=replace(env.owner.plan.config, bootstrap=steps))
    env.runtime.execution_plan = env.owner.plan


async def prepare_maintenance(env):
    configure_steps(
        env,
        (
            BootstrapStep(
                "command",
                "none",
                argv=("python3", "-c", "from pathlib import Path; Path('unselected').touch()"),
            ),
            env.step,
        ),
    )

    async def noop(*args):
        pass

    await env.owner.seal_setup(cleanup_processes=noop, apply_run_policy=noop)
    events = []

    async def seal(workspace):
        assert workspace is env.runtime.workspace
        events.append((env.owner.phase, env.owner.epoch))

    env.runtime.backend_control.seal = seal
    env.runtime.backend_control.verify = noop
    return events


@pytest.mark.asyncio
async def test_initial_bootstrap_dispatches_fetch_with_separated_url_path(fetch_setup):
    async with fetch_setup() as env:
        configure_steps(env, (env.step,))
        await env.runtime._run_bootstrap()
        assert env.owner.phase == Phase.SETUP
        assert (env.root / "repo/fetched.bin").read_bytes() == PAYLOAD
        assert env.seen[0][0].target == b"/files/payload?version=one+two"
        assert saved(env)["content"]["fetches"][-1]["maintenance_operation_id"] is None
        assert not env.runtime._has_unresolved_content()


@pytest.mark.asyncio
async def test_maintenance_selects_fetch_and_reseals_the_existing_workspace(fetch_setup):
    async with fetch_setup() as env:
        events = await prepare_maintenance(env)
        # A download is bounded by its SETUP deadline, independently of the
        # shorter OS command limit.
        env.owner.plan = replace(
            env.owner.plan,
            config=replace(
                env.owner.plan.config,
                limits=replace(
                    env.owner.limits,
                    command_timeout_seconds=0.1,
                    max_command_timeout_seconds=0.1,
                ),
            ),
        )
        env.runtime.execution_plan = env.owner.plan
        workspace, plan, identity = env.runtime.workspace, env.owner.plan, env.owner.identity
        epoch, expires = env.owner.epoch, env.owner.absolute_expires_at
        (env.root / "repo/sample.txt").write_text("existing workspace edits\n")
        env.approvals.clear()
        env.permissions.mode = PermissionMode.DEFAULT

        async def approve(tool, arguments, decision):
            env.approvals.append((tool, arguments, decision))
            return tool == "sandbox_setup"

        token = set_tool_permission_context(env.permissions, approver=approve)
        try:
            result = await env.runtime.maintain(bootstrap_step=2, timeout=2)
        finally:
            reset_tool_permission_context(token)

        assert result.exit_code == 0 and result.stage == "complete"
        assert (env.root / "repo/fetched.bin").read_bytes() == PAYLOAD
        assert (env.root / "repo/sample.txt").read_text() == "existing workspace edits\n"
        assert not (env.root / "repo/unselected").exists()
        assert not (env.origin / "fetched.bin").exists()
        assert env.runtime.workspace is workspace and env.owner.plan is plan
        assert env.owner.identity == identity and env.owner.absolute_expires_at == expires
        assert events == [(Phase.SEALING, epoch + 1), (Phase.SEALING, epoch + 2)]
        assert env.owner.model_allowed
        assert [name for name, _, _ in env.approvals] == ["sandbox_setup"]
        approval = env.approvals[0][1]
        assert approval["bootstrap_step"] == 2 and approval["fetch_timeout_seconds"] == 2
        assert approval["fetch"]["destination"] == env.step.destination
        assert (
            saved(env)["content"]["fetches"][-1]["maintenance_operation_id"] == result.operation_id
        )


@pytest.mark.asyncio
async def test_copied_task_cannot_reuse_an_exited_approved_operation_scope(fetch_setup):
    async with fetch_setup() as env:
        await prepare_maintenance(env)
        env.permissions.mode = PermissionMode.DEFAULT
        started, release = asyncio.Event(), asyncio.Event()
        arguments = {"path": env.step.destination}

        async def decline(*args):
            return False

        async def delayed_authorization():
            started.set()
            await release.wait()
            await env.runtime._authorize("write_file", arguments)

        token = set_tool_permission_context(env.permissions, approver=decline)
        pending = None
        try:
            with env.runtime.approved_operation_scope("write_file", arguments):
                await env.runtime._authorize("write_file", arguments)
                pending = asyncio.create_task(delayed_authorization())
                await started.wait()
            release.set()
            with pytest.raises(PermissionError):
                await pending
            assert not env.seen and not env.runtime.files.content.fetches
        finally:
            if pending is not None and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            reset_tool_permission_context(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"bootstrap_step": 0},
        {"bootstrap_step": 2, "argv": ("echo", "unexpected")},
        {"bootstrap_step": 2, "timeout": 4},
    ],
)
async def test_invalid_step_selection_never_approves_or_fetches(fetch_setup, arguments):
    async with fetch_setup() as env:
        events = await prepare_maintenance(env)
        env.approvals.clear()
        with pytest.raises(ValueError):
            await env.runtime.maintain(**arguments)
        assert not events and not env.seen and not env.approvals
        assert env.owner.phase == Phase.RUN and env.owner.maintenance is None
        assert not env.runtime.files.content.fetches


@pytest.mark.asyncio
async def test_fetch_write_denial_prevents_maintenance_transition(fetch_setup):
    async with fetch_setup() as env:
        events = await prepare_maintenance(env)

        async def approve(*args):
            return True

        token = set_tool_permission_context(
            env.permissions, approver=approve, denied_tools={"write_file": "fetch writes denied"}
        )
        try:
            with pytest.raises(PermissionError, match="fetch writes denied"):
                await env.runtime.maintain(bootstrap_step=2)
        finally:
            reset_tool_permission_context(token)
        assert not events and not env.seen and env.owner.maintenance is None
        assert env.owner.phase == Phase.RUN and not env.runtime.files.content.fetches


@pytest.mark.asyncio
async def test_unknown_fetch_prevents_model_and_automatic_maintenance_replay(
    fetch_setup, monkeypatch
):
    import koder_agent.harness.sandbox.setup_fetch as module

    async with fetch_setup() as env:
        await prepare_maintenance(env)
        publish = module._publish

        async def lose_acknowledgement(*args):
            await publish(*args)
            raise ConnectionError("lost acknowledgement after publishing fetched file")

        monkeypatch.setattr(module, "_publish", lose_acknowledgement)
        with pytest.raises(ConnectionError, match="lost acknowledgement"):
            await env.runtime.maintain(bootstrap_step=2)
        assert (env.root / "repo/fetched.bin").read_bytes() == PAYLOAD
        assert env.runtime._has_unresolved_content()
        assert saved(env)["content"]["fetches"][-1]["status"] == "unknown"
        with pytest.raises(ControlDeniedError):
            await env.runtime.model_run_config()
        with pytest.raises(ControlDeniedError):
            await env.runtime.maintain(bootstrap_step=2)
        assert len(env.seen) == 1 and env.owner.phase == Phase.LOCKED
