"""Package preparation fetches use real SDK files, TLS and EgressGate.

The same-account Unix SDK fixture supplies a test seal/environment adapter;
these tests do not claim Docker isolation or repeat the MCP/restore acceptance.
"""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.sandbox import package_preparation, setup_fetch
from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_capabilities import local_skill, runtime_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_package_preparation_runtime import local_preparation_environment
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup
from tests.harness.sandbox.test_setup_fetch import PAYLOAD, saved
from tests.harness.sandbox.test_setup_fetch import fetch_setup as fetch_setup


@pytest_asyncio.fixture
async def package_fetch(fetch_setup, monkeypatch):
    @asynccontextmanager
    async def start(*, destination="${PACKAGE}/fetched.bin", reuse=False, command_limit=None):
        async with fetch_setup(maximum=65536) as env:
            runtime, owner = env.runtime, env.owner
            entry = local_skill(env.origin / "fetch-package")
            (entry.package / "version.txt").write_bytes(b"source-v1")
            adapter = runtime_for(
                env,
                capabilities={"tools": {"skillSource": "package-skill"}},
                local={"package-skill": entry},
            )
            step = replace(env.step, destination=destination)
            declaration = replace(adapter.policy.enhancement.capabilities[0], setup=(step,))
            config = replace(owner.plan.config, capabilities=(declaration,))
            if command_limit is not None:
                config = replace(
                    config,
                    limits=replace(
                        config.limits,
                        command_timeout_seconds=command_limit,
                        max_command_timeout_seconds=command_limit,
                    ),
                )
            owner.plan = replace(owner.plan, backend="unix-local", config=config)
            runtime.execution_plan = owner.plan
            adapter.policy = replace(adapter.policy, enhancement=config)
            adapter.control, adapter.execution_plan = owner, owner.plan
            packages = adapter.capability_packages
            await packages.configure({}, budget=env.budget)
            await packages.bind(env.session)
            package = packages.packages["tools"]
            root = Path(package.root)
            target = (
                root / "fetched.bin" if destination.startswith("${PACKAGE}/") else Path(destination)
            )
            await env.session.write(root / "old-output.txt", io.BytesIO(b"old prepared output"))
            if reuse:
                await env.session.write(target, io.BytesIO(PAYLOAD))
            await packages.seal_preparation()
            old = deepcopy(package.record)
            events = []

            async def seal(workspace):
                assert workspace is runtime.workspace
                assert not owner.model_allowed
                # SDK helper commands are finite and awaited. This is only the
                # explicit local test adapter's stop receipt, not a backend claim.
                assert all(process.returncode is not None for process in env.processes.values())
                events.append((owner.phase, owner.epoch))

            async def verify(workspace):
                assert workspace is runtime.workspace
                return ()

            async def done():
                pass

            with monkeypatch.context() as patch:
                patch.setattr(runtime, "capability_packages", packages)
                patch.setattr(runtime, "skills", adapter.skills)
                patch.setattr(runtime, "allowed", {*runtime.allowed, "get_skill"})
                patch.setattr(
                    runtime,
                    "backend_control",
                    SimpleNamespace(
                        seal=seal,
                        verify=verify,
                        preparation_environment=local_preparation_environment,
                    ),
                )
                packages.runtime = runtime
                adapter.skills.runtime = runtime
                try:
                    await runtime.skills.bind(env.session)
                    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
                    await env.session.write(root / "workspace-note", io.BytesIO(b"retained work"))
                    (entry.package / "version.txt").write_bytes(b"source-v2")
                    batch = await runtime.refresh_packages(["tools"])
                    assert batch["packages"]["tools"]["status"] == "requires_setup"
                    env.permissions.mode = PermissionMode.DEFAULT
                    env.approvals.clear()
                    events.clear()

                    async def approve(tool, arguments, decision):
                        env.approvals.append((tool, arguments, decision))
                        return tool == "sandbox_setup"

                    token = set_tool_permission_context(env.permissions, approver=approve)
                    try:
                        yield SimpleNamespace(
                            **vars(env),
                            packages=packages,
                            package=package,
                            package_root=root,
                            target=target,
                            batch=batch,
                            old=old,
                            events=events,
                        )
                    finally:
                        reset_tool_permission_context(token)
                finally:
                    packages.cleanup()
                    assert not list(env.root.rglob(".koder-fetch-*"))

    yield start


@pytest.mark.asyncio
@pytest.mark.parametrize("destination", ["${PACKAGE}/fetched.bin", "repo/fetched.bin"])
async def test_pending_package_fetch_publishes_and_charges_once(package_fetch, destination):
    async with package_fetch(destination=destination) as env:
        before, epoch = env.budget.summary(), env.owner.epoch
        result = await env.runtime.prepare_packages(env.batch["id"], ["tools"])
        assert result.stage == "complete" and result.exit_code == 0
        assert (env.root / env.target).read_bytes() == PAYLOAD
        assert (env.root / env.package_root / "workspace-note").read_bytes() == b"retained work"
        assert not (env.root / "${PACKAGE}").exists()
        if destination.startswith("${PACKAGE}/"):
            assert not (env.root / "repo/fetched.bin").exists()
            assert (
                env.package.record["prepared_files"]["fetched.bin"]["sha256"]
                == hashlib.sha256(PAYLOAD).hexdigest()
            )
        assert len(env.seen) == 1 and env.seen[0][0].target == b"/files/payload?version=one+two"
        record = saved(env)["content"]["fetches"][-1]
        assert record["path"] == env.target.as_posix()
        assert record["status"] == "applied" and record["charged"]
        assert record["maintenance_operation_id"] == result.operation_id
        after = env.budget.summary()
        assert {
            name: after[name] - before[name]
            for name in ("bytes", "files", "entries", "staging_bytes")
        } == {"bytes": len(PAYLOAD), "files": 1, "entries": 1, "staging_bytes": len(PAYLOAD)}
        assert [tool for tool, _, _ in env.approvals] == ["sandbox_setup"]
        approved_step = env.approvals[0][1]["package_preparation"]["candidates"]["tools"]["steps"][
            0
        ]
        assert approved_step["resolved_destination"] == env.target.as_posix()
        assert env.events == [(Phase.SEALING, epoch + 1), (Phase.SEALING, epoch + 2)]
        assert env.owner.model_allowed and not env.runtime._has_unresolved_content()


@pytest.mark.asyncio
async def test_matching_old_prepared_file_is_reused_without_network_or_charge(package_fetch):
    async with package_fetch(reuse=True) as env:
        before = env.budget.summary()
        result = await env.runtime.prepare_packages(env.batch["id"], ["tools"])
        record = saved(env)["content"]["fetches"][-1]
        assert result.stage == "complete" and record["status"] == "reused"
        assert not record["charged"] and not env.seen
        assert env.budget.summary() == before
        assert (env.root / env.target).read_bytes() == PAYLOAD
        assert (
            env.package.record["prepared_files"]["fetched.bin"]["sha256"]
            == hashlib.sha256(PAYLOAD).hexdigest()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["write_file", "plan"])
async def test_current_denial_after_preparation_approval_still_blocks_fetch(
    package_fetch, monkeypatch, denial
):
    async with package_fetch() as env:
        original = package_preparation.run_setup_fetch
        entered = []

        async def deny(runtime, step, *, package_id):
            assert runtime.control.phase == Phase.SETUP
            assert env.package.record["pending_preparation"]
            entered.append(package_id)
            policy, token = runtime.policy, None
            if denial == "write_file":
                token = set_tool_permission_context(
                    env.permissions,
                    denied_tools={"write_file": "explicit package fetch write denial"},
                )
            else:
                runtime.policy = replace(policy, deny_write=(env.target.as_posix(),))
            try:
                return await original(runtime, step, package_id=package_id)
            finally:
                runtime.policy = policy
                if token is not None:
                    reset_tool_permission_context(token)

        monkeypatch.setattr(package_preparation, "run_setup_fetch", deny)
        before = env.budget.summary()
        with pytest.raises(PermissionError) as denied:
            await env.runtime.prepare_packages(env.batch["id"], ["tools"])
        expected = (
            "explicit package fetch write denial"
            if denial == "write_file"
            else env.target.as_posix()
        )
        assert expected in str(denied.value)
        assert entered == ["tools"] and not env.seen
        assert not (env.root / env.target).exists()
        assert env.budget.summary() == before
        assert env.owner.phase == Phase.LOCKED and not env.owner.model_allowed


@pytest.mark.asyncio
async def test_lost_publish_ack_keeps_charge_and_preimage_without_replay(
    package_fetch, monkeypatch
):
    async with package_fetch() as env:
        publish = setup_fetch._publish

        async def lose_ack(*args, **kwargs):
            await publish(*args, **kwargs)
            raise ConnectionError("package fetch publication acknowledgement lost")

        monkeypatch.setattr(setup_fetch, "_publish", lose_ack)
        before = env.budget.summary()
        with pytest.raises(ConnectionError, match="acknowledgement lost"):
            await env.runtime.prepare_packages(env.batch["id"], ["tools"])
        assert (env.root / env.target).read_bytes() == PAYLOAD
        assert len(env.seen) == 1
        assert env.budget.bytes == before["bytes"] + len(PAYLOAD)
        assert env.owner.phase == Phase.LOCKED and not env.owner.model_allowed
        assert env.runtime._has_unresolved_content()
        state = saved(env)
        fetch = state["content"]["fetches"][-1]
        preparation = state["content"]["package_preparations"][-1]
        assert fetch["status"] == "unknown" and fetch["charged"]
        assert preparation["status"] != "complete"
        index = (
            env.runtime.data_root
            / "package-preparations/preimages"
            / preparation["packages"]["tools"]["preimage"]
        )
        preimage = json.loads(index.read_text())
        assert preimage["record"]["revision"] == env.old["revision"]
        assert (index.parent / preimage["blobs"]["workspace-note"]).read_bytes() == b"retained work"
        assert "fetched.bin" not in preimage["blobs"]
        with pytest.raises(ControlDeniedError):
            await env.runtime.prepare_packages(env.batch["id"], ["tools"])
        assert (
            len(env.seen) == 1 and saved(env)["content"]["fetches"] == state["content"]["fetches"]
        )


@pytest.mark.asyncio
async def test_fetch_only_timeout_can_exceed_command_limit_but_not_declared_setup(package_fetch):
    async with package_fetch(command_limit=0.1) as env:
        before = env.budget.summary()
        for timeout in (env.owner.limits.setup_timeout_seconds + 1, 3.5):
            with pytest.raises(ValueError, match="timeout"):
                await env.runtime.prepare_packages(env.batch["id"], ["tools"], timeout=timeout)
        assert env.owner.maintenance is None and not env.seen
        assert env.budget.summary() == before
        result = await env.runtime.prepare_packages(env.batch["id"], ["tools"], timeout=2)
        assert result.stage == "complete"
        assert (env.root / env.target).read_bytes() == PAYLOAD
        assert len(env.seen) == 1
