"""Frozen Git application through real SDK files and public content controls."""

from copy import deepcopy

import pytest
from agents.sandbox.entries import Dir, File

from koder_agent.harness.commands.sandbox_control import input_refresh_command, maintenance_command
from koder_agent.harness.sandbox.git_apply import GitCandidateApply
from tests.harness.sandbox.test_git_candidate_freeze import source_tree
from tests.harness.sandbox.test_git_refresh import (
    binding as binding,
)
from tests.harness.sandbox.test_git_refresh import (
    git_runtime as git_runtime,
)
from tests.harness.sandbox.test_git_refresh import (
    maintenance as maintenance,
)
from tests.harness.sandbox.test_git_refresh import (
    setup as setup,
)


async def freeze(env):
    await input_refresh_command(env.runtime, ["--package", "tools"])
    batch = env.runtime.files.content.package_refreshes[-1]
    result = await maintenance_command(env.runtime, ["--package", "tools", "--batch", batch["id"]])
    assert "Git candidates: ready" in result, result
    return batch


@pytest.mark.asyncio
async def test_git_apply_preserves_work_and_publishes_all_views_without_refetch(git_runtime):
    env, packages, calls = git_runtime
    batch = await freeze(env)
    canonical = packages.packages["git:source"]
    target = env.root / canonical.workspace_target
    (target / "user.txt").write_text("keep this work")
    before = deepcopy(packages.saved_state())
    usage = packages.budget.summary()
    (target / "script.sh").write_text("conflicting workspace edit")
    output = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "Git application: planned" in output and "conflict:" in output, output
    assert all(package.record["git_commit"] == "1" * 40 for package in packages.packages.values())
    assert (env.root / canonical.root / "nested/info.txt").read_text() == "old"
    (target / "script.sh").write_text("#!/bin/sh\necho old\n")
    output = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "Git application: complete" in output, output
    assert len(calls) == 2 and packages.budget.summary() == usage
    for package in packages.packages.values():
        assert package.record["git_commit"] == "2" * 40
        assert package.record["revision"] != before["packages"][package.declaration.id]["revision"]
        await packages._verify(package)
    assert (target / "script.sh").read_text() == "#!/bin/sh\necho candidate\n"
    assert (target / "user.txt").read_text() == "keep this work"
    assert (env.root / packages.packages["nested"].root / "info.txt").read_text() == "candidate"
    assert env.owner.model_allowed


@pytest.mark.asyncio
async def test_git_deleted_subpath_removes_unchanged_package_root(git_runtime, monkeypatch):
    env, packages, calls = git_runtime

    async def fetch(*args, **kwargs):
        calls.append(env.owner.phase)
        tree = source_tree("candidate")
        tree.children.pop("nested")
        return tree, "2" * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    batch = await freeze(env)
    usage = packages.budget.summary()
    output = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "Git application: complete" in output, output
    assert "unavailable: workspace root is missing" in output
    package = packages.packages["nested"]
    assert not (env.root / package.root).exists()
    assert package.record["git_commit"] == "2" * 40
    assert len(calls) == 2 and packages.budget.summary() == usage
    await packages._verify(package)
    with pytest.raises(ValueError, match="root is missing"):
        await packages.path_for("nested")


@pytest.mark.asyncio
@pytest.mark.parametrize("after_write", [False, True])
async def test_git_partial_write_keeps_source_baseline_until_explicit_recovery(
    git_runtime, monkeypatch, after_write
):
    env, packages, calls = git_runtime
    batch = await freeze(env)
    original = GitCandidateApply._publish
    failed = False

    async def interrupt(self, *args):
        nonlocal failed
        if not failed:
            failed = True
            if after_write:
                await original(self, *args)
            raise OSError("synthetic Git publication interruption")
        return await original(self, *args)

    monkeypatch.setattr(GitCandidateApply, "_publish", interrupt)
    with pytest.raises(OSError, match="publication interruption"):
        await env.runtime.refresh_packages(batch_id=batch["id"])
    assert not env.owner.model_allowed
    assert batch["git_apply"]["status"] == "applying"
    assert all(package.record["git_commit"] == "1" * 40 for package in packages.packages.values())
    output = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "require reconciliation" in output
    await input_refresh_command(env.runtime, ["--package", "--reconcile", batch["id"]])
    if not after_write:
        assert any(item["status"] == "unknown" for item in batch["items"])
        output = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
        assert "require reconciliation" in output
        assert all(
            package.record["git_commit"] == "1" * 40 for package in packages.packages.values()
        )
        assert not env.owner.model_allowed and len(calls) == 2
        return
    assert not any(item["status"] == "unknown" for item in batch["items"])
    assert not env.owner.model_allowed
    output = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "Git application: complete" in output, output
    assert env.owner.model_allowed and len(calls) == 2


@pytest.mark.asyncio
async def test_git_candidate_tamper_is_rejected_before_any_view_write(git_runtime):
    env, packages, calls = git_runtime
    batch = await freeze(env)
    source = batch["git_fetch"]["sources"]["git:source"]
    (env.runtime.data_root / source["candidate"]["staging"] / "script.sh").write_text("changed")
    output = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "candidate changed" in output, output
    assert all(package.record["git_commit"] == "1" * 40 for package in packages.packages.values())
    assert not any(item["status"] in {"applied", "intent", "unknown"} for item in batch["items"])


@pytest.mark.asyncio
async def test_git_apply_removes_old_files_and_publishes_new_empty_directories(
    git_runtime, monkeypatch
):
    env, packages, calls = git_runtime

    async def fetch(*args, **kwargs):
        tree = source_tree("candidate")
        tree.children["nested"] = Dir(children={"new.txt": File(content=b"new")})
        tree.children["empty"] = Dir()
        return tree, "2" * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    batch = await freeze(env)
    result = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "Git application: complete" in result, result
    for package_id in ("git:source", "tools"):
        root = env.root / packages.packages[package_id].root
        assert (root / "empty").is_dir()
        assert not (root / "nested/info.txt").exists()
        assert (root / "nested/new.txt").read_bytes() == b"new"
    target = env.root / packages.packages["git:source"].workspace_target
    assert (target / "empty").is_dir() and not (target / "nested/info.txt").exists()
    assert (target / "empty").stat().st_mode & 0o200
    nested = env.root / packages.packages["nested"].root
    assert not (nested / "info.txt").exists() and (nested / "new.txt").read_bytes() == b"new"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "git_runtime",
    [
        {
            "capabilities": {
                "tools": {
                    "manifestTarget": "source",
                    "setup": [
                        {
                            "kind": "command",
                            "network": "none",
                            "argv": ["true"],
                            "timeoutSeconds": 1,
                        }
                    ],
                }
            }
        }
    ],
    indirect=True,
)
async def test_git_preparation_group_stays_on_old_version_until_maintenance(git_runtime):
    env, packages, calls = git_runtime
    batch = await freeze(env)
    before = deepcopy(packages.saved_state())
    result = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "git_preparation_requires_NEXT03" in result, result
    assert packages.saved_state() == before
    assert not batch["items"] and "git_apply" not in batch


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "git_runtime",
    [
        {
            "capabilities": {"local": {"manifestTarget": "local-source"}},
            "entries": {
                "local-source": {
                    "type": "dir",
                    "children": {"value": {"type": "file", "content": "local"}},
                }
            },
        }
    ],
    indirect=True,
)
async def test_git_apply_keeps_completed_local_items_in_mixed_batch(git_runtime):
    env, packages, _ = git_runtime
    await input_refresh_command(env.runtime, ["--package", "local", "tools"])
    batch = env.runtime.files.content.package_refreshes[-1]
    local_items = deepcopy(batch["items"])
    local_record = deepcopy(packages.packages["local"].record)
    assert local_items
    result = await maintenance_command(env.runtime, ["--package", "tools", "--batch", batch["id"]])
    assert "Git candidates: ready" in result, result
    result = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "Git application: complete" in result, result
    assert [item for item in batch["items"] if item["package_id"] == "local"] == local_items
    assert packages.packages["local"].record == local_record


@pytest.mark.asyncio
async def test_old_completed_git_batch_cannot_roll_back_new_source(git_runtime):
    env, packages, _ = git_runtime
    first = await freeze(env)
    await env.runtime.refresh_packages(batch_id=first["id"])
    second = await freeze(env)
    await env.runtime.refresh_packages(batch_id=second["id"])
    before = deepcopy(packages.saved_state())
    assert packages.packages["tools"].record["git_commit"] == "3" * 40
    result = await input_refresh_command(env.runtime, ["--package", "--reconcile", first["id"]])
    assert "source changed after candidate acquisition" in result, result
    assert packages.saved_state() == before
