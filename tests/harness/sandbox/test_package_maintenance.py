"""Package maintenance uses real SDK files and the existing control fixture."""

from __future__ import annotations

import asyncio
import os
import pwd
import stat
import time
import uuid
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from agents.sandbox.entries import Dir
from agents.sandbox.types import Group, User

from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest.mark.asyncio
@pytest.mark.parametrize("limiting_window", ["input", "maintenance"])
async def test_maintenance_package_path_uses_current_window_and_preserves_usage(
    package_refresh, limiting_window
):
    env = package_refresh
    packages, owner, budget = env.packages, env.owner, env.budget
    original_expiry = owner.absolute_expires_at
    assert original_expiry is not None and original_expiry > time.time()
    budget.deadline = time.monotonic() - 1
    original_deadline, usage = budget.deadline, budget.summary()
    lock = packages._locks.setdefault("tools", asyncio.Lock())

    async def noop():
        pass

    async def maintain(setup, timeout):
        owner.plan = replace(
            owner.plan,
            config=replace(
                owner.plan.config,
                limits=replace(owner.limits, setup_timeout_seconds=timeout),
            ),
        )
        return await owner.maintain(
            operation_id=uuid.uuid4().hex,
            preflight=lambda: None,
            quiesce=noop,
            setup=setup,
            cleanup_processes=noop,
            apply_run_policy=noop,
            start_consumers=noop,
        )

    async def access(recheck):
        recheck()
        assert owner.phase == Phase.SETUP and owner._maintenance_active
        await lock.acquire()
        request = asyncio.create_task(packages.path_for("tools"))
        try:
            # Force a suspension: an already-expired timeout otherwise may
            # appear to work when a published path returns without awaiting.
            await asyncio.sleep(0.01)
            lock.release()
            assert await request == str(Path(env.session.state.manifest.root) / env.package.root)
        finally:
            if lock.locked():
                lock.release()
            if not request.done():
                request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        return 0

    await maintain(access, 1)
    assert budget.summary() == usage and budget.deadline == original_deadline
    assert owner.absolute_expires_at == original_expiry

    budget.limits = replace(budget.limits, timeout_seconds=0.1 if limiting_window == "input" else 1)
    request = None

    async def wait_for_path(recheck):
        nonlocal request
        recheck()
        await lock.acquire()
        request = asyncio.create_task(packages.path_for("tools"))
        # The operation must bound its own task, not depend on cancellation
        # propagating from the enclosing maintenance coordinator.
        await asyncio.shield(request)
        raise AssertionError("blocked package path outlived its operation deadline")

    try:
        with pytest.raises((TimeoutError, ControlDeniedError)):
            await maintain(wait_for_path, 0.2 if limiting_window == "maintenance" else 1)
        done, _ = await asyncio.wait({request}, timeout=0.2)
        assert request in done
        with pytest.raises(TimeoutError):
            await request
        assert budget.summary() == usage and budget.deadline == original_deadline
        assert owner.absolute_expires_at == original_expiry
    finally:
        if lock.locked():
            lock.release()
        if request is not None:
            if not request.done():
                request.cancel()
            await asyncio.gather(request, return_exceptions=True)


@pytest.mark.asyncio
async def test_refreshed_setup_modes_restore_w_without_recreating_or_expanding_directories(
    package_refresh,
    monkeypatch,
):
    env = package_refresh
    (env.entry.package / "source-dir").mkdir()
    await env.service.refresh(["tools"], recheck=env.ticket())
    root = Path(env.session.state.manifest.root) / env.package.root
    await env.session.exec("chmod", "u+w", root, shell=False)
    await env.session.rm(root / "empty", recursive=True)
    await env.session.mkdir(root / "workspace-only")
    await env.session.exec("chmod", "0550", root / "source-dir", shell=False)
    await env.session.exec("chmod", "0551", root / "workspace-only", shell=False)
    await env.session.exec("chmod", "0555", root, shell=False)
    await env.service.refresh(["tools"], recheck=env.ticket())

    record, usage = deepcopy(env.package.record), env.budget.summary()
    assert "empty" in record["directories"] and "empty" not in record["workspace_directories"]
    expected = {
        name: metadata["materialized_mode"]
        for name, metadata in record["workspace_directories"].items()
    }
    assert expected["source-dir"] != record["directories"]["source-dir"]["materialized_mode"]
    # This uses the current test account through the SDK, not a different-UID
    # claim; actual UID1000 maintenance belongs to the Docker acceptance path.
    runtime = env.packages.runtime
    current_user = User(name=pwd.getpwuid(os.getuid()).pw_name)
    runtime.run_as = current_user
    for name in ("ls", "read"):
        operation = getattr(env.session, name)

        async def as_current_account(*args, operation=operation, user=None, **kwargs):
            assert user in (None, current_user)
            return await operation(*args, **kwargs)

        monkeypatch.setattr(env.session, name, as_current_account)
    apply = Dir.apply

    async def apply_current_group(directory, session, *args, **kwargs):
        if directory.group is not None:
            assert directory.group == current_user
            directory = directory.model_copy(
                update={"group": Group(name=str(os.getgid()), users=[current_user])}
            )
        return await apply(directory, session, *args, **kwargs)

    # Unix-local uses sudo for explicit Users. The fixture selects the same
    # account/group already running it; chmod and reads remain real SDK I/O.
    monkeypatch.setattr(Dir, "apply", apply_current_group)
    try:
        await env.packages.enable_setup_writes("tools", env.ticket())
        for name, mode in expected.items():
            temporary = mode | 0o020 if name in record["directories"] else mode
            assert stat.S_IMODE((root / name).stat().st_mode) == temporary
        assert not (root / "empty").exists()
        await env.packages._verify(env.package, setup_writable=True)
        with pytest.raises(ValueError, match="explicit NEXT-03 preparation"):
            await env.packages._verify(env.package, capture_outputs=True, setup_writable=True)

        await env.packages.seal_preparation()
        assert not env.packages._setup_writable
        assert env.package.record == record
        assert env.budget.summary() == usage
        assert not (root / "empty").exists()
        for name, mode in expected.items():
            assert stat.S_IMODE((root / name).stat().st_mode) == mode
    finally:
        runtime.run_as = None
        for directory, _, _ in os.walk(root):
            path = Path(directory)
            path.chmod(path.stat().st_mode | 0o700)
