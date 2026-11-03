"""Base file and tool authority follows real binding, handoff, and saved source plans."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.authority import BaseAuthorityPolicy, constrain_plan
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox_settings import resolve_sandbox_policy


@pytest.fixture
def runtimes(tmp_path, monkeypatch):
    home, origin = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    (origin / ".koder").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    (origin / ".koder/settings.json").write_text(
        json.dumps(
            {
                "sandbox": {
                    "version": 1,
                    "enabled": True,
                    "backend": "docker",
                    "mode": "workspace-write",
                }
            }
        )
    )

    def make(name, *, parent=None, options=None, worktree=False, tools=None):
        cwd = tmp_path / name if worktree else origin
        cwd.mkdir(exist_ok=True)
        policy = resolve_sandbox_policy(cwd, settings_origin=origin, overrides=options)
        runtime = ManagedSandbox(
            origin=cwd,
            settings_origin=origin,
            history=SimpleNamespace(session_id=name),
            state=SimpleNamespace(policy=policy, backend="docker"),
            allowed_tools=[
                SimpleNamespace(name=tool)
                for tool in (
                    tools if tools is not None else ("read_file", "write_file", "run_shell")
                )
            ],
            data_root=tmp_path / (name + "-data"),
            control_runtime=SimpleNamespace(),
        )
        runtime.files = SimpleNamespace(root=PurePosixPath("/workspace"))
        runtime.prepared = SimpleNamespace(
            source_path=lambda path: cwd / str(path).removeprefix("repo/"),
            host_path=lambda path: cwd / str(path).removeprefix("repo/"),
        )
        runtime.bind_authority(parent, key="root/" + name)
        return runtime

    return make


@pytest.mark.asyncio
async def test_child_cannot_remove_parent_read_only_but_can_read_allowed_files(runtimes):
    parent = runtimes("parent", options={"mode": "read-only", "denyRead": ["private.txt"]})
    child = runtimes(
        "child",
        parent=parent,
        worktree=True,
        options={
            "mode": "workspace-write",
            "denyRead": [],
        },
    )
    child._check_read_path(child.origin / "public.txt")
    with pytest.raises(PermissionError, match="denyRead"):
        child._check_read_path(child.origin / "private.txt")
    with pytest.raises(PermissionError, match="read-only"):
        await child._authorize("write_file", {"path": "repo/result.txt"})
    assert child._command_policy_violation("touch result.txt", "repo")
    assert child._command_policy_violation("cat public.txt", "repo") is None


@pytest.mark.parametrize("absolute", [False, True])
def test_relative_and_absolute_project_protection_survive_different_worktrees(runtimes, absolute):
    parent = runtimes("parent", worktree=True)
    prefix = str(parent.settings_origin) + "/" if absolute else ""
    parent.policy = resolve_sandbox_policy(
        parent.origin,
        settings_origin=parent.settings_origin,
        overrides={
            "denyRead": [prefix + "private/*.txt"],
            "protectedPaths": [prefix + "locked"],
            "denyWrite": [prefix + "config/*.json"],
        },
    )
    child = runtimes(
        "child",
        parent=parent,
        worktree=True,
        options={
            "denyRead": [],
            "protectedPaths": ["different"],
            "denyWrite": ["different"],
        },
    )
    with pytest.raises(PermissionError, match="denyRead"):
        child._check_read_path(child.origin / "private/key.txt")
    with pytest.raises(PermissionError, match="protected"):
        child._check_write_path(child.origin / "locked/result.txt")
    assert child._command_policy_violation("touch locked/result.txt", "repo")
    with pytest.raises(PermissionError, match="protected"):
        child._check_write_path(child.origin / "config/key.json")
    assert child._command_policy_violation("touch config/key.json", "repo")
    assert child._command_policy_violation("touch result.txt", "repo") is None
    child._check_write_path(child.origin / "result.txt")


@pytest.mark.asyncio
async def test_inherited_tool_allowlist_denies_child_enabled_operation(runtimes):
    parent = runtimes("parent", tools=("read_file",))
    child = runtimes("child", parent=parent)
    with pytest.raises(PermissionError, match="not delegated"):
        await child._authorize("run_shell", {"command": "pwd"})


@pytest.mark.asyncio
async def test_host_exclusion_and_export_cannot_drop_inherited_base_policy(runtimes):
    parent = runtimes("parent", options={"mode": "read-only"})
    child = runtimes("child", parent=parent, worktree=True)
    with pytest.raises(PermissionError, match="read-only"):
        await child._host_authorize("run_shell", {"command": "touch output.txt"})
    with pytest.raises(PermissionError, match="read-only"):
        await child._host_authorize("write_file", {"path": str(child.origin / "output.txt")})


def test_handoff_cycle_and_source_restore_keep_base_bounds_without_policy_raw(runtimes):
    anchor = runtimes("anchor")
    reader = runtimes(
        "reader",
        parent=anchor,
        worktree=True,
        options={
            "denyRead": ["secret.txt"],
            "protectedPaths": ["locked"],
            "clientOptions": {"environment": {"SYNTHETIC_SECRET": "must-not-be-saved"}},
        },
    )
    worker = runtimes("worker", parent=reader, worktree=True)
    sources = worker._delegation_sources()
    sources.pop(anchor.authority_key)
    anchor.bind_authority(bounds=tuple(sources.values()), source_keys=tuple(sources))
    restored = runtimes("restored", worktree=True)
    restored.bind_authority(bounds=tuple(sources.values()), source_keys=tuple(sources))
    for runtime in (anchor, restored):
        with pytest.raises(PermissionError, match="denyRead"):
            runtime._check_read_path(runtime.origin / "secret.txt")
        with pytest.raises(PermissionError, match="protected"):
            runtime._check_write_path(runtime.origin / "locked/result.txt")
        runtime._check_read_path(runtime.origin / "public.txt")
        runtime._check_write_path(runtime.origin / "result.txt")
    encoded = json.dumps([asdict(plan.base_policy) for plan in sources.values()])
    assert "must-not-be-saved" not in encoded
    assert "clientOptions" not in encoded
    assert "raw" not in encoded


def test_inherited_deny_read_keeps_link_name_and_target_checks(runtimes):
    parent = runtimes("parent", options={"denyRead": ["private.txt"]})
    child = runtimes("child", parent=parent, worktree=True)
    (child.origin / "private.txt").symlink_to(child.origin / "public.txt")
    with pytest.raises(PermissionError, match="denyRead"):
        child._check_read_path(child.origin / "private.txt")


def test_base_policy_changes_participate_in_authority_digest(runtimes):
    root, child = runtimes("root"), runtimes("child", options={"denyRead": ["secret"]})
    original = root._declared_execution_plan()
    constrained = constrain_plan(original, bounds=(child._declared_execution_plan(),))
    assert constrained.authority_digest
    assert constrained.authority_digest != original.authority_digest
    assert constrained.authority_bounds[0].base_policy.deny_read == ("secret",)
    assert (
        BaseAuthorityPolicy.capture(
            child.policy,
            origin=child.origin,
            settings_origin=child.settings_origin,
            allowed_tools=child.allowed,
        )
        == constrained.authority_bounds[0].base_policy
    )
