"""Real TLS and SDK files; the fixture selects its installed local interpreter."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.sandbox.config import BootstrapStep, InputLimits, parse_sandbox_config
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, EgressRequestError
from koder_agent.harness.sandbox.manifest import InputBudget
from koder_agent.harness.sandbox.setup_fetch import (
    SetupFetchError,
    has_unresolved_fetches,
    run_setup_fetch,
    validate_fetches,
)
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    loopback,
    network,
    upstream,
)
from tests.harness.sandbox.test_egress import (
    tls_contexts as tls_contexts,
)
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup

PAYLOAD = b"synthetic downloaded file\x00\xff"


@pytest_asyncio.fixture
async def fetch_setup(setup, tls_contexts, monkeypatch):
    env = setup

    @asynccontextmanager
    async def start(*, payload=PAYLOAD, wait=None, streaming=False, maximum=1024):
        async with upstream(
            tls_contexts[0], response_body=payload, wait=wait, streaming=streaming
        ) as (port, seen):
            config = parse_sandbox_config(
                {
                    "enabled": True,
                    "version": 1,
                    "network": {
                        "mode": "disabled",
                        "setup": network(
                            port,
                            methods=["GET"],
                            pathPrefixes=["/files/payload"],
                            queryKeys=["version"],
                        ),
                    },
                }
            )
            env.owner.plan = replace(env.owner.plan, config=config)
            env.runtime.execution_plan = env.owner.plan
            budget = InputBudget(
                InputLimits(max_bytes=maximum, max_file_bytes=maximum, staging_bytes=maximum)
            )
            env.runtime.prepared.input_budget = budget
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)

            with monkeypatch.context() as patch:
                execute = env.session.exec

                async def trace_exec(*args, **kwargs):
                    # This local SDK fixture uses its already-installed Python;
                    # /usr/bin/python3 is an Xcode launcher outside its profile.
                    # Docker exercises the production image executable separately.
                    if args[:4] == (
                        "/usr/bin/env",
                        "-i",
                        "PATH=/usr/local/bin:/usr/bin:/bin",
                        "python3",
                    ):
                        args = (*args[:3], sys.executable, *args[4:])
                    return await execute(*args, **kwargs)

                patch.setattr(env.session, "exec", trace_exec)
                patch.setattr(env.runtime, "backend_control", SimpleNamespace())
                patch.setattr(env.runtime, "control_runtime", SimpleNamespace(egress=gate))
                try:
                    yield SimpleNamespace(
                        **vars(env),
                        seen=seen,
                        gate=gate,
                        budget=budget,
                        step=BootstrapStep(
                            "fetch_artifact",
                            "host_tools",
                            timeout_seconds=3,
                            rule_id="api",
                            path="files/payload",
                            query=(("version", "one two"),),
                            sha256=hashlib.sha256(PAYLOAD).hexdigest(),
                            max_bytes=maximum,
                            destination="repo/fetched.bin",
                        ),
                    )
                finally:
                    await gate.aclose()

    yield start


def saved(env):
    return json.loads((env.runtime.data_root / "state.json").read_text())


@pytest.mark.asyncio
async def test_tls_fetch_publishes_and_persists_budget_then_reuses_existing_bytes(fetch_setup):
    async with fetch_setup() as env:
        assert await run_setup_fetch(env.runtime, env.step) == 0
        assert (env.root / "repo/fetched.bin").read_bytes() == PAYLOAD
        assert not (env.origin / "fetched.bin").exists()
        assert env.seen[0][0].target == b"/files/payload?version=one+two"
        first = env.runtime.files.content.fetches[-1]
        assert first["status"] == "applied" and first["charged"]
        assert first["maintenance_operation_id"] is None
        assert saved(env)["input_summary"] == env.budget.summary()
        before = env.budget.summary()
        assert await run_setup_fetch(env.runtime, env.step) == 0
        assert env.runtime.files.content.fetches[-1]["status"] == "reused"
        assert env.budget.summary() == before and len(env.seen) == 1
        assert (before["bytes"], before["files"], before["entries"], before["staging_bytes"]) == (
            len(PAYLOAD),
            1,
            1,
            len(PAYLOAD),
        )
        validate_fetches(saved(env)["content"]["fetches"])
        assert not list(env.root.glob(".koder-fetch-*"))


@pytest.mark.asyncio
async def test_writable_destination_ancestor_does_not_require_writable_workspace_root(fetch_setup):
    async with fetch_setup() as env:
        mode = env.root.stat().st_mode & 0o777
        env.root.chmod(0o555)
        try:
            step = replace(env.step, destination="repo/nested/files/fetched.bin")
            assert await run_setup_fetch(env.runtime, step) == 0
            assert (env.root / step.destination).read_bytes() == PAYLOAD
            assert not list(env.root.rglob(".koder-fetch-*"))
            assert env.budget.entries == 3
        finally:
            env.root.chmod(mode)


@pytest.mark.asyncio
async def test_destination_swapped_to_denied_link_after_stat_is_not_reused(
    fetch_setup, monkeypatch
):
    async with fetch_setup() as env:
        target = env.root / "repo/fetched.bin"
        target.write_bytes(PAYLOAD)
        (env.root / "repo/denied.bin").write_bytes(PAYLOAD)
        env.runtime.policy = replace(env.runtime.policy, deny_read=("denied.bin",))
        with pytest.raises(PermissionError):
            env.runtime._check_read_path(env.origin / "denied.bin")
        execute = env.session.exec
        # Execute the actual helper with one adversarial filesystem transition
        # immediately before its regular-file open, after its lstat completed.
        race = """\
import os, sys
original_open = os.open
swapped = False
def swapping_open(path, flags, *args, **kwargs):
    global swapped
    if path == 'fetched.bin' and not flags & os.O_DIRECTORY and not swapped:
        swapped = True
        os.unlink(path, dir_fd=kwargs['dir_fd'])
        os.symlink('denied.bin', path, dir_fd=kwargs['dir_fd'])
        with open(os.path.join(sys.argv[2], 'repo', 'swap-observed'), 'w') as marker:
            marker.write('swapped')
    return original_open(path, flags, *args, **kwargs)
os.open = swapping_open
"""

        async def race_on_open(*args, **kwargs):
            if args[-4] == "inspect" and args[-2] == "repo/fetched.bin":
                code = args.index("-c") + 1
                args = (*args[:code], race + args[code], *args[code + 1 :])
            return await execute(*args, **kwargs)

        monkeypatch.setattr(env.session, "exec", race_on_open)
        with pytest.raises(SetupFetchError, match="without following links"):
            await run_setup_fetch(env.runtime, env.step)
        assert (env.root / "repo/swap-observed").read_text() == "swapped"
        assert target.is_symlink()
        assert not env.runtime.files.content.fetches and not env.seen
        assert env.budget.bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["dirty", "symlink"])
async def test_fetch_does_not_replace_existing_work_or_follow_target_links(fetch_setup, kind):
    async with fetch_setup() as env:
        target = env.root / "repo/fetched.bin"
        original = env.root / "repo/sample.txt"
        if kind == "symlink":
            target.symlink_to(original)
        else:
            target.write_bytes(b"current workspace work")
        before = env.budget.summary()
        with pytest.raises(SetupFetchError, match="conflicts"):
            await run_setup_fetch(env.runtime, env.step)
        assert not env.seen and env.budget.summary() == before
        assert original.read_bytes() == b"before\n"
        assert env.runtime.files.content.fetches[-1]["status"] == "conflict"
        assert (
            target.is_symlink()
            if kind == "symlink"
            else target.read_bytes() == b"current workspace work"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("denied", ["read_file", "write_file"])
async def test_denial_prevents_fetch_and_reuse(fetch_setup, denied):
    async with fetch_setup() as env:
        (env.root / "repo/fetched.bin").write_bytes(PAYLOAD)
        token = set_tool_permission_context(env.permissions, denied_tools={denied: "fetch denied"})
        try:
            with pytest.raises(PermissionError, match="fetch denied"):
                await run_setup_fetch(env.runtime, env.step)
        finally:
            reset_tool_permission_context(token)
        assert not env.seen and not env.runtime.files.content.fetches


@pytest.mark.asyncio
async def test_unknown_budget_allows_only_existing_matching_bytes(fetch_setup):
    async with fetch_setup() as env:
        target = env.root / "repo/fetched.bin"
        target.write_bytes(PAYLOAD)
        env.budget.known = False
        assert await run_setup_fetch(env.runtime, env.step) == 0
        target.unlink()
        with pytest.raises(SetupFetchError, match="budget is unknown"):
            await run_setup_fetch(env.runtime, env.step)
        assert not env.seen and env.budget.summary() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("late_deny", [False, True])
async def test_one_write_approval_is_reused_but_new_denial_still_blocks_publish(
    fetch_setup, monkeypatch, late_deny
):
    async with fetch_setup() as env:
        env.permissions.mode = PermissionMode.DEFAULT
        env.approvals.clear()
        persist = env.runtime.files.persist

        async def change_permission_after_download():
            await persist()
            if env.runtime.files.content.fetches[-1]["status"] == "ready":
                env.permissions.add_rule("write_file", "deny", "*")

        if late_deny:
            monkeypatch.setattr(env.runtime.files, "persist", change_permission_after_download)
            with pytest.raises(PermissionError):
                await run_setup_fetch(env.runtime, env.step)
            assert not (env.root / "repo/fetched.bin").exists()
            assert env.runtime.files.content.fetches[-1]["status"] == "unknown"
        else:
            assert await run_setup_fetch(env.runtime, env.step) == 0
            assert (env.root / "repo/fetched.bin").read_bytes() == PAYLOAD
        assert [name for name, _, _ in env.approvals] == ["write_file"]
        assert len(env.seen) == 1
        assert env.budget.bytes == len(PAYLOAD)


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["budget", "digest", "timeout", "cancel", "revoke"])
async def test_incomplete_download_never_publishes_or_replays(fetch_setup, cause):
    wait = asyncio.Event() if cause in {"timeout", "cancel", "revoke"} else None
    payload = b"different" if cause == "digest" else PAYLOAD
    async with fetch_setup(
        payload=payload,
        wait=wait,
        streaming=wait is not None,
        maximum=8 if cause == "budget" else 1024,
    ) as env:
        step = replace(env.step, timeout_seconds=0.5) if cause == "timeout" else env.step
        pending = asyncio.create_task(run_setup_fetch(env.runtime, step))
        if cause in {"cancel", "revoke"}:
            async with asyncio.timeout(3):
                while not env.seen:
                    await asyncio.sleep(0.005)
            if cause == "cancel":
                pending.cancel()
            else:
                env.owner.revoke_access("test-revocation")
                wait.set()
        with pytest.raises(
            (
                SetupFetchError,
                EgressRequestError,
                TimeoutError,
                PermissionError,
                asyncio.CancelledError,
            )
        ):
            await pending
        assert not (env.root / "repo/fetched.bin").exists()
        assert env.budget.bytes == 0
        assert not list((env.runtime.data_root / "setup-fetch").glob("*"))
        assert has_unresolved_fetches(env.runtime.files.content.fetches)
        restored_budget = InputBudget(env.budget.limits)
        restored_budget.restore(saved(env)["input_summary"])
        ContentLedger(
            replace(env.runtime.prepared, input_budget=restored_budget),
            owner=env.runtime.files.namespace,
            state=saved(env)["content"],
        )
        assert not restored_budget.known
        count = len(env.seen)
        with pytest.raises((PermissionError, SetupFetchError)):
            await run_setup_fetch(env.runtime, step)
        assert len(env.seen) == count


@pytest.mark.asyncio
async def test_unknown_publication_retains_charge_and_candidate(fetch_setup, monkeypatch):
    import koder_agent.harness.sandbox.setup_fetch as module

    async with fetch_setup() as env:
        publish = module._publish

        async def lost_result(*args):
            await publish(*args)
            raise ConnectionError("published response lost")

        monkeypatch.setattr(module, "_publish", lost_result)
        with pytest.raises(ConnectionError):
            await run_setup_fetch(env.runtime, env.step)
        record = env.runtime.files.content.fetches[-1]
        assert record["status"] == "unknown" and record["charged"]
        assert (env.root / "repo/fetched.bin").read_bytes() == PAYLOAD
        assert (env.runtime.data_root / "setup-fetch" / record["id"]).read_bytes() == PAYLOAD
        assert saved(env)["input_summary"]["bytes"] == len(PAYLOAD)
        loaded = ContentLedger(
            env.runtime.prepared, owner=env.runtime.files.namespace, state=saved(env)["content"]
        )
        assert has_unresolved_fetches(loaded.fetches)
        with pytest.raises(PermissionError):
            await run_setup_fetch(env.runtime, env.step)
        assert len(env.seen) == 1


@pytest.mark.asyncio
async def test_compiled_rule_denies_a_different_fetch_path_before_upstream(fetch_setup):
    async with fetch_setup() as env:
        with pytest.raises(EgressDeniedError):
            await run_setup_fetch(env.runtime, replace(env.step, path="other/payload"))
        assert not env.seen
        assert not (env.root / "repo/fetched.bin").exists()
        assert env.budget.bytes == 0


@pytest.mark.asyncio
async def test_atomic_publication_preserves_a_target_created_after_preflight(
    fetch_setup, monkeypatch
):
    import koder_agent.harness.sandbox.setup_fetch as module

    async with fetch_setup() as env:
        publish = module._publish
        target = env.root / "repo/fetched.bin"

        async def raced(*args):
            target.write_bytes(b"new independent work")
            await publish(*args)

        monkeypatch.setattr(module, "_publish", raced)
        with pytest.raises(SetupFetchError, match="without replacing"):
            await run_setup_fetch(env.runtime, env.step)
        assert target.read_bytes() == b"new independent work"
        assert env.runtime.files.content.fetches[-1]["status"] == "unknown"
        assert env.budget.bytes == len(PAYLOAD)


@pytest.mark.asyncio
async def test_uncertain_budget_persistence_does_not_publish_known_free_input(
    fetch_setup, monkeypatch
):
    async with fetch_setup() as env:
        persist = env.runtime.files.persist

        async def interrupted():
            await persist()
            if env.runtime.files.content.fetches[-1]["status"] == "ready":
                raise OSError("uncertain budget save")

        monkeypatch.setattr(env.runtime.files, "persist", interrupted)
        with pytest.raises(OSError, match="uncertain budget save"):
            await run_setup_fetch(env.runtime, env.step)
        record = env.runtime.files.content.fetches[-1]
        assert record["charged"] and record["status"] == "unknown"
        assert env.budget.summary() is None
        assert not (env.root / "repo/fetched.bin").exists()
