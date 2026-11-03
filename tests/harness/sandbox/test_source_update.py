"""Existing-source reload with real workspace files and synthetic Git/compute boundaries."""

import io
import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.control import Phase
from koder_agent.harness.sandbox.directory_refresh import _baseline
from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
from koder_agent.harness.sandbox.input_refresh import _same
from koder_agent.harness.sandbox.manifest import ImportedFile
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.source_update import SourceUpdatePreparation
from koder_agent.harness.sandbox.workspace_io import WorkspaceConflictError
from tests.harness.sandbox.test_capabilities import runtime_for
from tests.harness.sandbox.test_configuration_update import configure
from tests.harness.sandbox.test_git_materialization import MANIFEST
from tests.harness.sandbox.test_git_preparation import BUILD, declaration
from tests.harness.sandbox.test_git_refresh import git_runtime as git_runtime
from tests.harness.sandbox.test_maintenance_runtime import maintenance as maintenance
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup


async def settings(runtime, raw):
    policy = SandboxPolicy.from_config(raw)
    runtime.policy, runtime.digest = policy, sandbox_policy_digest(policy)
    runtime.state = replace(runtime.state, policy=policy)
    runtime.control.plan = replace(
        runtime.control.plan, policy_digest=runtime.digest, config=policy.enhancement
    )
    runtime.execution_plan = runtime.control.plan
    runtime.prepared.input_budget.limits = policy.enhancement.limits.inputs
    runtime.control.phase = Phase.SETUP
    await runtime.control.seal_setup(cleanup_processes=AsyncMock(), apply_run_policy=AsyncMock())
    (runtime.origin / ".koder/settings.local.json").write_text(json.dumps({"sandbox": raw}))


def request(runtime, raw):
    (runtime.origin / ".koder/settings.local.json").write_text(json.dumps({"sandbox": raw}))


@pytest.mark.asyncio
@pytest.mark.parametrize("git_runtime", [declaration(BUILD)], indirect=True)
async def test_git_source_reload_changes_ref_repo_and_publishes_all_stable_views(
    git_runtime, monkeypatch
):
    env, packages, calls = git_runtime
    runtime = env.runtime
    raw, _, _ = await configure(runtime, monkeypatch, backend="unix-local")
    raw.update(
        manifest=deepcopy(MANIFEST),
        capabilities={
            **declaration(BUILD)["capabilities"],
            "nested": {"manifestTarget": "source/nested"},
        },
    )
    await settings(runtime, raw)
    runtime.backend_control.preparation_environment = AsyncMock(
        return_value={"test_adapter": "unix-sdk"}
    )
    roots = {key: item.root for key, item in packages.packages.items()}
    (env.root / "source/note.txt").write_text("workspace work")
    raw["manifest"]["entries"]["source"].update(repo="other/repository", ref="release")
    raw["capabilities"]["tools"]["setup"][0]["argv"][2] += (
        "; Path('combined-recipe').write_text('requested')"
    )
    request(runtime, raw)
    before = packages.budget.bytes
    from koder_agent.harness.sandbox import git_materialization

    original_fetch = git_materialization.materialize_git

    async def fetch_requested(runtime, session, source, **limits):
        assert source.repo == "other/repository" and source.ref == "release"
        assert runtime.control.phase == Phase.SETUP
        return await original_fetch(runtime, session, source, **limits)

    monkeypatch.setattr(git_materialization, "materialize_git", fetch_requested)

    result = await runtime.reload_configuration()

    assert result.stage == "complete" and env.owner.model_allowed
    assert calls[-1] == Phase.SETUP and len(calls) == 2
    assert result.fetch_outcome == "success" and packages.budget.bytes > before
    assert (env.root / "source/script.sh").read_text() == "#!/bin/sh\necho candidate\n"
    assert (env.root / "source/note.txt").read_text() == "workspace work"
    assert (
        env.root / packages.packages["tools"].root / "deps/installed"
    ).read_text() == "#!/bin/sh\necho candidate\n"
    assert (
        env.root / packages.packages["tools"].root / "combined-recipe"
    ).read_text() == "requested"
    for key, package in packages.packages.items():
        assert package.root == roots[key]
        assert package.source.repo == "other/repository" and package.source.ref == "release"
        assert package.record["binding_digest"] == package.binding_digest
        assert package.record["git_commit"] == "2" * 40
        assert not package.record.get("pending_source_update")
        await packages._verify(package)
    await runtime.check_policy()
    assert runtime.files.content.package_refreshes[-1]["source_update"]["status"] == "complete"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["resources", "remove", "conflict", "plain", "plain_failure", "remove_then_rebind"]
)
async def test_local_source_reload_freezes_new_path_and_preserves_workspace_edits(
    maintenance, monkeypatch, change
):
    env = maintenance
    runtime = env.runtime
    old = env.origin / "old-library"
    new = env.origin / "new-library"
    old.mkdir()
    new.mkdir()
    for directory, version in ((old, "old"), (new, "new")):
        (directory / "value.txt").write_text(version)
        (directory / "stable.txt").write_text("baseline")
        (directory / "unselected.txt").write_text(version + " unselected")
    (new / "value.txt").chmod(0o700)
    manifest = {"entries": {"source": {"type": "local_dir", "src": str(old)}}}
    capabilities = {"tools": {"manifestTarget": "source"}}
    if change == "remove":
        capabilities["tools"]["setup"] = [
            {
                "kind": "command",
                "network": "none",
                "argv": ["python3", "-c", "raise RuntimeError('removed recipe ran')"],
                "timeoutSeconds": 5,
            }
        ]
    factory = runtime_for(
        env,
        capabilities=capabilities,
        generation=env.owner.identity.generation,
    )
    packages = factory.capability_packages
    await packages.configure(manifest, budget=runtime.prepared.input_budget)
    await packages.bind(env.session)
    await packages.seal_preparation()
    package = packages.packages["tools"]
    await env.session.mkdir("source")
    for name in ("value.txt", "stable.txt", "unselected.txt"):
        await env.session.write("source/" + name, io.BytesIO((old / name).read_bytes()))
        metadata = package.record["files"][name]
        runtime.prepared.imported["source/" + name] = ImportedFile(
            old / name, metadata["sha256"], metadata["source_mode"], metadata["source_mode"]
        )
    runtime.prepared.source_roots["source"] = old
    runtime.prepared.manifest.entries["source"] = deepcopy(package.directory)
    if change in {"plain", "plain_failure"}:
        # The ordinary LocalDir has a manifest baseline but no capability view.
        packages.packages.pop("tools")
        capabilities = {}
    previous = runtime.capability_packages, runtime.skills
    runtime.capability_packages, runtime.skills = packages, factory.skills
    packages.runtime = runtime
    runtime.skills.runtime = runtime
    try:
        raw, _, _ = await configure(runtime, monkeypatch, backend="unix-local")
        raw.update(manifest=manifest, capabilities=capabilities)
        await settings(runtime, raw)
        runtime.backend_control.preparation_environment = AsyncMock(
            return_value={"test_adapter": "unix-sdk"}
        )
        if change == "plain":
            from koder_agent.harness.sandbox import capabilities as capability_module
            from koder_agent.harness.sandbox import capability_refresh, package_preparation

            # A tiny package ceiling reproduces the distinction without large
            # inputs. The existing manifest envelope still admits this tree.
            for module in (capability_module, capability_refresh, package_preparation):
                monkeypatch.setattr(module, "MAX_PACKAGE_FILES", 2)
                monkeypatch.setattr(module, "MAX_PACKAGE_BYTES", 8)
                monkeypatch.setattr(module, "MAX_PACKAGE_FILE_BYTES", 7)
            with pytest.raises(ValueError, match="entry limit"):
                await packages._freeze_content(
                    replace(package, record=None, directory=None, staging=None),
                    deadline=packages.budget.operation_deadline(initial=False),
                )
        if change == "remove_then_rebind":
            raw["capabilities"].pop("tools")
            request(runtime, raw)
            retired = await runtime.reload_configuration()
            assert retired.stage == "complete" and "tools" not in packages.packages
        (env.root / "source/stable.txt").write_text("workspace edit")
        (env.root / "source/local-note.txt").write_text("untracked workspace edit")
        (env.root / package.root / "user-note.txt").write_text("package workspace edit")
        original = package.binding_digest
        alias = env.origin / "selected-library"
        alias.symlink_to(new, target_is_directory=True)
        raw["manifest"]["entries"]["source"]["src"] = str(alias)
        if change == "remove":
            raw["capabilities"].pop("tools")
        elif change not in {"plain", "plain_failure", "remove_then_rebind"}:
            raw["capabilities"]["tools"]["resources"] = ["value.txt"]
        if change == "conflict":
            (env.root / "source/value.txt").write_text("conflicting workspace edit")
        request(runtime, raw)
        budget_before = packages.budget.bytes
        source_bytes = sum(path.stat().st_size for path in new.iterdir())
        original_prepare = SourceUpdatePreparation.prepare_inputs
        operations = []

        async def retarget_after_freeze(operation, recheck):
            operations.append(operation)
            alias.unlink()
            alias.symlink_to(old, target_is_directory=True)
            (new / "value.txt").write_text("changed after freeze")
            await original_prepare(operation, recheck)

        monkeypatch.setattr(SourceUpdatePreparation, "prepare_inputs", retarget_after_freeze)

        if change == "plain_failure":
            freeze = AsyncMock(side_effect=OSError("unknown local source fetch"))
            monkeypatch.setattr(packages, "_freeze_content", freeze)
            with pytest.raises(OSError, match="unknown local source fetch"):
                await runtime.reload_configuration()
            assert runtime.control.maintenance.fetch_outcome == "unknown"
            assert not runtime.control.model_allowed and not packages.budget.known
            assert not packages.packages and not packages.saved_state()["packages"]
            receipt = runtime.files.content.package_refreshes[-1]["source_update"]
            assert receipt["status"] == "unknown"
            assert (
                next(iter(receipt["sources"].values()))["baseline"]["files"]["value.txt"]["size"]
                is None
            )
            assert (env.root / "source/value.txt").read_text() == "old"
            assert runtime.prepared.host_path("source/value.txt") == old / "value.txt"
            saved = json.loads(json.dumps(runtime.files.content.state()))
            packages.budget.known = True
            ContentLedger(runtime.prepared, owner=runtime.files.content.owner, state=saved)
            assert not packages.budget.known
            with pytest.raises(PermissionError):
                await runtime.reload_configuration()
            freeze.assert_awaited_once()
            return

        if change == "conflict":
            with pytest.raises(WorkspaceConflictError, match="source/value.txt"):
                await runtime.reload_configuration()
            assert not runtime.control.model_allowed
            assert (env.root / "source/value.txt").read_text() == "conflicting workspace edit"
            assert (env.root / package.root / "value.txt").read_text() == "old"
            assert package.binding_digest == original
            assert runtime.prepared.host_path("source/value.txt") == old / "value.txt"
            return

        result = await runtime.reload_configuration()

        assert result.stage == "complete" and env.owner.model_allowed
        assert (env.root / "source/value.txt").read_text() == "new"
        assert (env.root / "source/stable.txt").read_text() == "workspace edit"
        assert (env.root / "source/local-note.txt").read_text() == "untracked workspace edit"
        assert (env.root / "source/unselected.txt").read_text() == "new unselected"
        if change in {"remove", "plain", "remove_then_rebind"}:
            assert "tools" not in packages.packages
            if change != "plain":
                assert packages.retired_packages["tools"]["binding_digest"] == original
            assert (env.root / package.root / "value.txt").read_text() == "old"
            assert (env.root / package.root / "stable.txt").read_text() == "baseline"
            assert not operations[0].record["steps"]
        else:
            assert (env.root / package.root / "value.txt").read_text() == "new"
            assert not (env.root / package.root / "stable.txt").exists()
            assert not (env.root / package.root / "unselected.txt").exists()
            assert set(package.record["files"]) == {"value.txt"}
            assert package.source.src == alias and package.binding_digest != original
            await packages._verify(package)
        assert (env.root / package.root / "user-note.txt").read_text() == "package workspace edit"
        assert packages.budget.bytes == budget_before + source_bytes
        assert runtime.prepared.host_path("source/value.txt") == new / "value.txt"
        assert runtime.prepared.host_path("source/unselected.txt") == new / "unselected.txt"
        assert (old / "value.txt").read_text() == "old"
        (env.root / "source/value.txt").write_text("workspace result")
        with pytest.raises(WorkspaceConflictError):
            await runtime.export([str(env.root / "source/value.txt")])
        assert (new / "value.txt").read_text() == "changed after freeze"
        restored = runtime_for(
            env,
            capabilities=raw["capabilities"],
            generation="restored",
            recovery={
                "content": {"packages": packages.saved_state()},
                "control": {"identity": {"generation": env.owner.identity.generation}},
            },
        )
        await restored.capability_packages.configure(raw["manifest"], restoring=True)
        if change in {"remove", "remove_then_rebind"}:
            assert "tools" in restored.capability_packages.retired_packages
        elif change != "plain":
            assert (
                restored.capability_packages.packages["tools"].record["binding_digest"]
                == package.binding_digest
            )
        restored.capability_packages.cleanup()
        if change in {"plain", "remove_then_rebind"}:
            assert not packages.packages
            assert not packages.saved_state()["packages"]
            source_receipt = runtime.files.content.package_refreshes[-1]["source_update"]
            saved_source = next(iter(source_receipt["sources"].values()))
            assert saved_source["workspace_source"] == "source"
            assert saved_source["baseline"]["files"]["value.txt"]["size"] is None
            ledger = json.loads(json.dumps(runtime.files.content.state()))
            ContentLedger(runtime.prepared, owner=runtime.files.content.owner, state=ledger)
            from koder_agent.harness.sandbox.capability_refresh import validate_package_refreshes

            for field in ("host", "workspace"):
                invalid = deepcopy(runtime.files.content.package_refreshes)
                next(item for item in invalid[-1]["items"] if item["relative"] == "value.txt")[
                    field
                ]["size"] = None
                with pytest.raises(ValueError, match="invalid capability refresh content"):
                    validate_package_refreshes(invalid)
        with monkeypatch.context() as mode_check:
            # Exercise the incoming runAs baseline without changing the Unix SDK's
            # process identity. The preserved W-only content remains different.
            mode_check.setattr(runtime.files, "user", object())
            operations[0].publish_local_bindings()
            imported = runtime.prepared.imported["source/value.txt"]
            assert imported.source_mode == 0o700 and imported.materialized_mode == 0o770
            _, workspace_baseline, _ = _baseline(
                SimpleNamespace(files=runtime.files, records=runtime.files.content.refreshes)
            )
            assert _same(
                workspace_baseline["source/value.txt"],
                {"sha256": imported.sha256, "mode": 0o770},
            )
        operations[0].publish_local_bindings()
        await runtime.export([str(env.root / "source/stable.txt")])
        assert (new / "stable.txt").read_text() == "workspace edit"
        assert (old / "stable.txt").read_text() == "baseline"
        if change == "remove":
            # Rebind a second time after the combined rebind/removal retired
            # its last full-root capability; W and export now stand alone.
            third = env.origin / "third-library"
            third.mkdir()
            for name, content in {
                "value.txt": "new",
                "stable.txt": "workspace edit",
                "unselected.txt": "third unselected",
            }.items():
                (third / name).write_text(content)
            (third / "value.txt").chmod(0o700)
            raw["manifest"]["entries"]["source"]["src"] = str(third)
            request(runtime, raw)
            monkeypatch.setattr(SourceUpdatePreparation, "prepare_inputs", original_prepare)
            before = packages.budget.bytes
            rebound = await runtime.reload_configuration()
            assert rebound.stage == "complete" and runtime.control.model_allowed
            assert not packages.packages and not packages.saved_state()["packages"]
            assert (env.root / "source/value.txt").read_text() == "workspace result"
            assert (env.root / "source/local-note.txt").read_text() == "untracked workspace edit"
            assert (env.root / "source/unselected.txt").read_text() == "third unselected"
            assert packages.budget.bytes == before + sum(
                path.stat().st_size for path in third.iterdir()
            )
            assert runtime.prepared.host_path("source/value.txt") == third / "value.txt"
            await runtime.export([str(env.root / "source/value.txt")])
            assert (third / "value.txt").read_text() == "workspace result"
            assert (new / "value.txt").read_text() == "changed after freeze"
    finally:
        runtime.capability_packages, runtime.skills = previous
        packages.cleanup()


@pytest.mark.asyncio
async def test_failed_source_fetch_retains_baseline_and_pending_recovery_without_replay(
    git_runtime, monkeypatch
):
    env, packages, _ = git_runtime
    runtime = env.runtime
    raw, _, _ = await configure(runtime, monkeypatch, backend="unix-local")
    raw.update(
        manifest=deepcopy(MANIFEST),
        capabilities={
            "tools": {"manifestTarget": "source"},
            "nested": {"manifestTarget": "source/nested"},
        },
    )
    await settings(runtime, raw)
    before = deepcopy(packages.saved_state())
    raw["manifest"]["entries"]["source"]["ref"] = "new-ref"
    request(runtime, raw)
    fetch = AsyncMock(side_effect=OSError("unknown source fetch"))
    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    with pytest.raises(OSError, match="unknown source fetch"):
        await runtime.reload_configuration()
    assert runtime.control.maintenance.fetch_outcome == "unknown"
    assert not runtime.control.model_allowed and not packages.budget.known
    for key, package in packages.packages.items():
        assert package.record["revision"] == before["packages"][key]["revision"]
        assert package.record["binding_digest"] == before["packages"][key]["binding_digest"]
        assert package.record["pending_source_update"]
    saved = runtime.files.content.state()
    packages.budget.known = True
    ContentLedger(runtime.prepared, owner=runtime.files.content.owner, state=saved)
    assert not packages.budget.known
    packages._saved = packages.saved_state()
    with pytest.raises(ValueError, match="source update is pending"):
        packages._load_saved(required=set(packages.packages))
    with pytest.raises(PermissionError):
        await runtime.reload_configuration()
    fetch.assert_awaited_once()
