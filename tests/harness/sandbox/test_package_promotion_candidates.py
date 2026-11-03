"""Frozen candidate publication uses real SDK files and the maintenance handoff.

These tests stop at SETUP admission. The preparation suite owns execution and
successful sealing; a source publication alone must remain a pending rebuild.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.capability_refresh import validate_package_refreshes
from koder_agent.harness.sandbox.control import ControlDeniedError
from koder_agent.harness.sandbox.package_preparation import PackagePreparationOperation
from koder_agent.harness.sandbox.workspace_io import WorkspaceConflictError
from tests.harness.sandbox.test_capabilities import local_skill, runtime_for
from tests.harness.sandbox.test_capability_refresh import (
    package_refresh as package_refresh,
)
from tests.harness.sandbox.test_capability_refresh import (
    write_workspace,
)
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_sdk_binding import binding as binding

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize(
        "package_refresh",
        [{"declaration": {"setup": [{"kind": "command", "argv": ["/bin/true"]}]}}],
        indirect=True,
    ),
]


class SourceApplicationComplete(Exception):
    """End the source-only fixture before any setup executes."""


async def freeze(test, data=b"candidate-v2"):
    (test.entry.package / "value.bin").write_bytes(data)
    return await test.service.refresh(["tools"], recheck=test.ticket())


def operation_for(test, batch):
    runtime = test.packages.runtime
    runtime.workspace = test.files.workspace
    runtime.files = test.files
    runtime._save_content_record = test.service.persist

    async def environment(_workspace):
        return {"test_adapter": "same-account-unix-sdk", "python": sys.version, "os": sys.platform}

    runtime.backend_control = SimpleNamespace(preparation_environment=environment)
    operation = PackagePreparationOperation(runtime, batch["id"], ["tools"])
    operation.service = test.service
    return operation


async def maintain_inputs(test, operation, *, prepare=None):
    async def stopped():
        pass

    async def setup(_recheck):
        raise SourceApplicationComplete

    try:
        await test.owner.maintain(
            operation_id=operation.operation_id,
            preflight=lambda: None,
            quiesce=stopped,
            prepare_inputs=prepare or operation.prepare_inputs,
            setup=setup,
            cleanup_processes=stopped,
            apply_run_policy=stopped,
            start_consumers=stopped,
        )
    finally:
        await operation.aclose()


async def value(test, name="value.bin"):
    return await test.session.read_bounded(test.workspace_path / name, max_bytes=4096)


async def test_selected_frozen_bytes_apply_once_without_recharge_or_setup_completion(
    package_refresh,
):
    test = package_refresh
    batch = await freeze(test)
    frozen = next(item for item in batch["items"] if item["relative"] == "value.bin")
    original = deepcopy(test.package.record)
    charged = test.budget.summary()
    # The approved v2 is still the selected input even when H has reached v3.
    (test.entry.package / "value.bin").write_bytes(b"host-v3")

    async def no_new_host_read(_path):
        raise AssertionError("preparation must consume the frozen candidate")

    test.service.authorize_host = no_new_host_read
    operation = operation_for(test, batch)
    with pytest.raises(SourceApplicationComplete):
        await maintain_inputs(test, operation)
    assert await value(test) == b"candidate-v2"
    assert (test.entry.package / "value.bin").read_bytes() == b"host-v3"
    assert test.service._candidate(frozen).read_bytes() == b"candidate-v2"
    assert test.budget.summary() == charged
    receipt = test.service.records[-1]
    assert receipt["packages"]["tools"]["status"] == "preparing"
    validate_package_refreshes(test.service.records)
    assert test.package.record["pending_preparation"]["id"] == operation.operation_id
    assert "preparation_revision" not in test.package.record
    assert test.owner.maintenance.setup_outcome == "unknown"
    index = json.loads(
        (
            operation.preimage_root / test.package.record["pending_preparation"]["preimage"]
        ).read_text()
    )
    assert index["record"] == original
    blob = operation.preimage_root / test.package.record["pending_preparation"]["preimage"]
    assert (blob.parent / index["blobs"]["value.bin"]).read_bytes() == b"before"
    assert test.owner.maintenance.cleanup_outcome == "confirmed"
    with pytest.raises(PermissionError, match="owned SETUP"):
        await test.packages.path_for("tools")


async def test_workspace_only_edits_after_freeze_are_kept_in_actual_input(package_refresh):
    test = package_refresh
    batch = await freeze(test)
    await test.session.write(test.workspace_path / "notes.txt", io.BytesIO(b"user workspace note"))
    await test.session.mkdir(test.workspace_path / "user-notes")
    await test.session.write(test.workspace_path / "user-notes" / "draft", io.BytesIO(b"draft"))
    await write_workspace(test, "SKILL.md", b"workspace-only skill edit")
    operation = operation_for(test, batch)
    with pytest.raises(SourceApplicationComplete):
        await maintain_inputs(test, operation)
    assert await value(test) == b"candidate-v2"
    assert await value(test, "SKILL.md") == b"workspace-only skill edit"
    assert await value(test, "notes.txt") == b"user workspace note"
    assert await value(test, "user-notes/draft") == b"draft"
    items = {item["relative"]: item for item in test.service.records[-1]["items"]}
    assert items["SKILL.md"]["status"] == items["notes.txt"]["status"] == "kept"
    assert items["user-notes"]["status"] == items["user-notes/draft"]["status"] == "kept"
    assert (
        test.package.record["pending_preparation"]["input_files"]["notes.txt"]["sha256"]
        == hashlib.sha256(b"user workspace note").hexdigest()
    )


async def test_unselected_package_record_candidate_and_workspace_are_unchanged(package_refresh):
    test = package_refresh
    other = local_skill(test.binding.origin / "other-library", name="other-skill")
    (other.package / "value.bin").write_bytes(b"other-before")
    declaration = {"setup": [{"kind": "command", "argv": ["/bin/true"]}]}
    runtime = runtime_for(
        test.binding,
        capabilities={
            "tools": {"skillSource": "package-skill", **declaration},
            "other": {"skillSource": "other-skill", **declaration},
        },
        local={"package-skill": test.entry, "other-skill": other},
    )
    runtime.control = test.owner
    packages = runtime.capability_packages
    try:
        await packages.configure({}, budget=test.budget)
        # The original fixture already published this identical tools binding.
        packages.packages["tools"].record = deepcopy(test.package.record)
        packages.packages["tools"].published = True
        await packages.bind(test.session)
        await packages.seal_preparation()
        test.service.packages = test.packages = packages
        test.package = packages.packages["tools"]

        async def authorize_package(_tool, arguments):
            path = Path(arguments.get("path") or arguments.get("_sandbox_path"))
            assert any(path.is_relative_to(package.root) for package in packages.packages.values())

        test.service.authorize_workspace = authorize_package
        (test.entry.package / "value.bin").write_bytes(b"tools-candidate")
        (other.package / "value.bin").write_bytes(b"other-candidate")
        batch = await test.service.refresh(["tools", "other"], recheck=test.ticket())
        record = deepcopy(packages.packages["other"].record)
        items = [item for item in batch["items"] if item["package_id"] == "other"]
        charged = test.budget.summary()
        operation = operation_for(test, batch)
        with pytest.raises(SourceApplicationComplete):
            await maintain_inputs(test, operation)
        assert await value(test) == b"tools-candidate"
        assert (
            await test.session.read_bounded(
                Path(packages.packages["other"].root) / "value.bin", max_bytes=100
            )
            == b"other-before"
        )
        assert packages.packages["other"].record == record
        assert test.service.records[-1]["packages"]["other"] == batch["packages"]["other"]
        assert [
            item for item in test.service.records[-1]["items"] if item["package_id"] == "other"
        ] == items
        assert test.budget.summary() == charged
    finally:
        packages.cleanup()


async def test_new_workspace_conflict_stops_before_any_input_write(package_refresh):
    test = package_refresh
    (test.entry.package / "new.txt").write_bytes(b"safe candidate")
    batch = await freeze(test)
    await write_workspace(test, "value.bin", b"later W edit")
    operation = operation_for(test, batch)
    with pytest.raises(WorkspaceConflictError, match="conflicts"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"later W edit"
    assert not (
        await test.session.exec("test", "-e", test.workspace_path / "new.txt", shell=False)
    ).ok()
    assert test.owner.maintenance.setup_outcome == "not_started"
    assert test.service.records[-1]["packages"]["tools"]["status"] == "requires_setup"


async def test_source_baseline_or_binding_change_cannot_reuse_candidate(package_refresh):
    test = package_refresh
    batch = await freeze(test)
    test.package.record["revision"] = "0" * 64
    operation = operation_for(test, batch)
    with pytest.raises(WorkspaceConflictError, match="baseline changed"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"before"
    assert test.owner.maintenance.setup_outcome == "not_started"


async def test_new_source_cannot_relabel_identical_prepared_output(package_refresh):
    test = package_refresh
    await test.session.write(test.workspace_path / "generated.txt", io.BytesIO(b"generated"))
    await test.packages.seal_preparation()
    (test.entry.package / "generated.txt").write_bytes(b"generated")
    batch = await freeze(test)
    operation = operation_for(test, batch)
    with pytest.raises(WorkspaceConflictError, match="generated.txt"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"before"
    assert await value(test, "generated.txt") == b"generated"
    assert "generated.txt" not in test.package.record["files"]
    assert test.owner.maintenance.setup_outcome == "not_started"


async def test_changed_declaration_is_not_a_preparation_refresh(package_refresh):
    test = package_refresh
    batch = await freeze(test)
    test.package.declaration = replace(test.package.declaration, resources=("SKILL.md",))
    operation = operation_for(test, batch)
    with pytest.raises(PermissionError, match="binding changed"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"before"


async def test_retargeted_source_link_is_rejected_without_reading_new_host(package_refresh):
    test = package_refresh
    batch = await freeze(test)
    source = test.entry.package
    original = source.with_name("previous-library")
    source.rename(original)
    replacement = source.with_name("replacement-library")
    replacement.mkdir()
    (replacement / "value.bin").write_bytes(b"wrong source")
    source.symlink_to(replacement, target_is_directory=True)
    operation = operation_for(test, batch)
    with pytest.raises(PermissionError, match="binding changed"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"before"


async def test_corrupted_candidate_is_rejected_without_budget_or_workspace_change(package_refresh):
    test = package_refresh
    batch = await freeze(test)
    item = next(item for item in batch["items"] if item["relative"] == "value.bin")
    test.service._candidate(item).write_bytes(b"corrupted frozen bytes")
    before = test.budget.summary()
    operation = operation_for(test, batch)
    with pytest.raises(WorkspaceConflictError, match="candidate"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"before"
    assert test.budget.summary() == before


async def test_ordinary_apply_and_nonmaintenance_plan_cannot_promote(package_refresh):
    test = package_refresh
    batch = await freeze(test)
    result = await test.service.apply(batch["id"], recheck=test.ticket())
    assert result["packages"]["tools"]["status"] == "requires_setup"
    assert await value(test) == b"before"
    with pytest.raises(PermissionError, match="maintenance quiescence"):
        await test.service.plan_preparation(batch["id"], ["tools"], recheck=test.ticket())


async def test_application_requires_saved_preimage_and_matching_pending_record(package_refresh):
    test = package_refresh
    batch = await freeze(test)
    operation = operation_for(test, batch)

    async def without_preimage(recheck):
        plan = await test.service.plan_preparation(batch["id"], ["tools"], recheck=recheck)
        await test.service.apply_preparation(
            plan, preparation_id=operation.operation_id, recheck=recheck
        )

    with pytest.raises(PermissionError, match="durable workspace preimage"):
        await maintain_inputs(test, operation, prepare=without_preimage)
    assert await value(test) == b"before"


async def test_workspace_change_after_preimage_is_not_overwritten(package_refresh, monkeypatch):
    test = package_refresh
    batch = await freeze(test)
    operation = operation_for(test, batch)
    apply = test.service.apply_preparation

    async def race(plan, **kwargs):
        await write_workspace(test, "value.bin", b"changed after preimage")
        return await apply(plan, **kwargs)

    monkeypatch.setattr(test.service, "apply_preparation", race)
    with pytest.raises(WorkspaceConflictError, match="after its preparation preimage"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"changed after preimage"
    assert test.owner.maintenance.setup_outcome == "not_started"


@pytest.mark.parametrize("boundary", ["workspace", "transfer"])
async def test_write_denial_keeps_frozen_candidate_and_workspace(package_refresh, boundary):
    test = package_refresh
    batch = await freeze(test)
    before = test.budget.summary()
    authorized = test.service.authorize_workspace

    async def deny(tool, arguments):
        if tool == "write_file":
            raise PermissionError("denied package write")
        await authorized(tool, arguments)

    if boundary == "workspace":
        test.service.authorize_workspace = deny
    else:

        async def reject_transfer(_details):
            return False

        test.service.authorize_transfer = reject_transfer
    operation = operation_for(test, batch)
    with pytest.raises(PermissionError, match="denied package write|transfer was not authorized"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"before"
    assert test.budget.summary() == before
    assert test.owner.maintenance.setup_outcome == "not_started"


async def test_unknown_input_write_keeps_pending_and_cannot_be_replayed(
    package_refresh, monkeypatch
):
    test = package_refresh
    batch = await freeze(test)
    original = test.service._publish
    calls = []

    async def unconfirmed(*args):
        calls.append(True)
        await original(*args)
        raise TimeoutError("after candidate rename")

    monkeypatch.setattr(test.service, "_publish", unconfirmed)
    operation = operation_for(test, batch)
    with pytest.raises(TimeoutError, match="after candidate rename"):
        await maintain_inputs(test, operation)
    assert await value(test) == b"candidate-v2"
    assert test.package.record["pending_preparation"]["id"] == operation.operation_id
    assert test.package.record["refresh_intents"]
    assert any(item["status"] == "unknown" for item in test.service.records[-1]["items"])
    assert test.owner.maintenance.setup_outcome == "not_started"
    for reason in tuple(test.owner.lock_reasons):
        with pytest.raises(ControlDeniedError, match="must be recovered"):
            await test.owner.clear_lock(reason)
    with pytest.raises(PermissionError, match="quiescence"):
        await test.service.apply(batch["id"], recheck=lambda: None)
    assert len(calls) == 1
