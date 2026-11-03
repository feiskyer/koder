"""Git candidate maintenance with real SDK files and a substituted Git transport."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import replace

import pytest
import pytest_asyncio

from koder_agent.harness.commands.sandbox_control import input_refresh_command, maintenance_command
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.control import Phase
from koder_agent.harness.sandbox.git_refresh import GitCandidateFetch, validate_git_fetch
from tests.harness.sandbox.test_capabilities import runtime_for
from tests.harness.sandbox.test_git_candidate_freeze import source_tree
from tests.harness.sandbox.test_git_materialization import MANIFEST
from tests.harness.sandbox.test_maintenance_runtime import maintenance as maintenance
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup


@pytest_asyncio.fixture
async def git_runtime(maintenance, monkeypatch, request):
    env = maintenance
    options = getattr(request, "param", {})
    runtime = env.runtime
    env.owner.plan = replace(env.owner.plan, backend="unix-local")
    runtime.execution_plan = env.owner.plan
    factory = runtime_for(
        env,
        capabilities={
            "tools": {"manifestTarget": "source"},
            "nested": {"manifestTarget": "source/nested"},
            **options.get("capabilities", {}),
        },
        generation=env.owner.identity.generation,
    )
    packages = factory.capability_packages
    budget = runtime.prepared.input_budget
    budget.limits = env.owner.limits.inputs
    budget.deadline = time.monotonic() + budget.limits.timeout_seconds
    await packages.configure(
        {"entries": {**MANIFEST["entries"], **options.get("entries", {})}}, budget=budget
    )
    calls = []

    async def fetch(*args, **kwargs):
        calls.append(env.owner.phase)
        return source_tree("old" if len(calls) == 1 else "candidate"), str(len(calls)) * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    await packages.prepare_sources(env.session)
    await packages.bind(env.session)
    await packages.seal_preparation()
    previous = runtime.capability_packages, runtime.skills
    runtime.capability_packages, runtime.skills = packages, factory.skills
    runtime.skills.runtime = runtime
    packages.runtime = runtime
    try:
        yield env, packages, calls
    finally:
        runtime.capability_packages, runtime.skills = previous
        packages.cleanup()


@pytest.mark.asyncio
async def test_cli_fetches_one_canonical_candidate_without_publishing_views(git_runtime):
    env, packages, calls = git_runtime
    runtime = env.runtime
    result = await input_refresh_command(runtime, ["--package", "tools"])
    assert "requires maintenance" in result
    batch = runtime.files.content.package_refreshes[-1]
    before = deepcopy(packages.saved_state())
    workspaces = runtime.workspace, env.owner.identity, env.owner.absolute_expires_at
    (env.root / "repo/sample.txt").write_text("keep current workspace work\n")
    usage = packages.budget.summary()
    output = await maintenance_command(runtime, ["--package", "tools", "--batch", batch["id"]])
    assert "Git candidates: ready" in output, output
    assert "current packages not changed" in output
    fetch = batch["git_fetch"]
    validate_git_fetch(fetch)
    (source,) = fetch["sources"].values()
    assert set(source["views"]) == {"git:source", "tools", "nested"}
    assert source["candidate"]["record"]["git_commit"] == "2" * 40
    assert calls[-1] == Phase.SETUP and len(calls) == 2
    assert packages.saved_state() == before
    assert (env.root / "repo/sample.txt").read_text() == "keep current workspace work\n"
    assert workspaces == (runtime.workspace, env.owner.identity, env.owner.absolute_expires_at)
    assert packages.budget.bytes == usage["bytes"] + source["usage"]["bytes"]
    assert env.owner.model_allowed
    saved = json.loads((runtime.data_root / "state.json").read_text())
    assert saved["content"]["package_refreshes"][-1]["git_fetch"] == fetch
    restored = ContentLedger(
        prepared=runtime.prepared, owner=runtime.files.content.owner, state=saved["content"]
    )
    assert restored.package_refreshes[-1]["git_fetch"] == fetch
    corrupt = deepcopy(saved["content"])
    corrupt["package_refreshes"][-1]["git_fetch"]["sources"]["git:source"]["candidate"][
        "staging"
    ] = "../outside"
    with pytest.raises(ValueError):
        ContentLedger(prepared=runtime.prepared, owner=runtime.files.content.owner, state=corrupt)
    previous_runtime = fetch["identity"]["runtime_id"]
    try:
        fetch["identity"]["runtime_id"] = "foreign-runtime"
        with pytest.raises(PermissionError, match="another workspace generation"):
            GitCandidateFetch(runtime, batch["id"], ["tools"])._batch()
    finally:
        fetch["identity"]["runtime_id"] = previous_runtime
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_failed_git_fetch_preserves_work_and_does_not_restore_unknown_usage_as_zero(
    git_runtime, monkeypatch
):
    env, packages, calls = git_runtime
    runtime = env.runtime
    await input_refresh_command(runtime, ["--package", "tools"])
    batch = runtime.files.content.package_refreshes[-1]
    before = deepcopy(packages.saved_state())

    async def interrupted(*args, **kwargs):
        raise OSError("synthetic interrupted fetch")

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.git_materialization.materialize_git", interrupted
    )
    with pytest.raises(OSError, match="synthetic interrupted fetch"):
        await runtime.prepare_packages(batch["id"], ["tools"])
    assert batch["git_fetch"]["status"] == "unknown"
    assert not packages.budget.known and not env.owner.model_allowed
    assert packages.saved_state() == before
    saved = json.loads((runtime.data_root / "state.json").read_text())
    assert saved["input_summary"] is None
    # Even a stale prior summary cannot turn an uncharged fetch intent into zero usage.
    packages.budget.known = True
    ContentLedger(
        prepared=runtime.prepared, owner=runtime.files.content.owner, state=saved["content"]
    )
    assert not packages.budget.known
