"""Archive writers share state ownership with active and resuming workspaces."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from filelock import FileLock, Timeout

from koder_agent.harness.sandbox import input_migration, sdk_binding, state_store
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import ExecutionPlan, SandboxControlRuntime
from koder_agent.harness.sandbox.manifest import InputBudget
from koder_agent.harness.sandbox.profile import write_json
from koder_agent.harness.sandbox.recovery import control_generation
from koder_agent.harness.sandbox.sessions import SandboxSessionError
from koder_agent.harness.sandbox.state_store import update_workspace_state
from tests.harness.sandbox.test_input_budget_migration import legacy as legacy
from tests.harness.sandbox.test_output_artifacts import PRODUCER
from tests.harness.sandbox.test_output_artifacts import outputs as outputs
from tests.harness.sandbox.test_recovery import new_runtime
from tests.harness.sandbox.test_sdk_binding import binding as binding


def _disk(runtime):
    return json.loads((runtime.data_root / "state.json").read_text())


def _saved(record):
    record.update(save_status="saved", saved_location=f"saved/{record['id']}", saved_at=1)


def _archive(runtime, identifier):
    def update(state):
        record = next(item for item in state["content"]["outputs"] if item["id"] == identifier)
        _saved(record)
        return state

    return update_workspace_state(runtime.data_root, update)


def test_cross_process_writers_serialize_and_lock_wait_is_bounded(
    tmp_path, python_child_environment
):
    write_json(tmp_path / "state.json", {"writers": []})
    code = """
import sys
from pathlib import Path
from koder_agent.harness.sandbox.state_store import update_workspace_state

def update(state):
    print('locked', flush=True)
    if sys.argv[2] == 'first':
        sys.stdin.readline()
    state['writers'].append(sys.argv[2])
    return state

print('waiting', flush=True)
update_workspace_state(Path(sys.argv[1]), update)
"""
    first = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path), "first"],
        cwd=tmp_path,
        env=python_child_environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    second = None
    try:
        assert first.stdout.readline().strip() == "waiting"
        assert first.stdout.readline().strip() == "locked"
        called = []
        with pytest.raises(Timeout):
            update_workspace_state(
                tmp_path, lambda state: called.append(state), timeout_seconds=0.05
            )
        assert not called
        second = subprocess.Popen(
            [sys.executable, "-c", code, str(tmp_path), "second"],
            cwd=tmp_path,
            env=python_child_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert second.stdout.readline().strip() == "waiting"
        _, first_error = first.communicate("release\n", timeout=10)
        second_output, second_error = second.communicate(timeout=10)
        assert first.returncode == 0, first_error
        assert second.returncode == 0, second_error
        assert second_output.strip() == "locked"
        assert json.loads((tmp_path / "state.json").read_text()) == {"writers": ["first", "second"]}
    finally:
        for process in (first, second):
            if process is not None and process.poll() is None:
                process.kill()
                process.communicate(timeout=10)


@pytest.mark.parametrize("control_file", [False, True])
def test_expected_identity_is_checked_before_any_archive_side_effect(tmp_path, control_file):
    old = dict(runtime_id="old", session_id="session", node_id="main", generation="a" * 32)
    new = {**old, "generation": "b" * 32}
    state = {"control": {"identity": old if control_file else new}}
    write_json(tmp_path / "state.json", state)
    if control_file:
        write_json(tmp_path / "control.json", {"identity": new})
    called = []
    with pytest.raises(SandboxSessionError, match="generation changed"):
        update_workspace_state(
            tmp_path, lambda current: called.append(current), expected_identity=old
        )
    assert not called
    assert json.loads((tmp_path / "state.json").read_text()) == state


@pytest.mark.parametrize("new_control", [None, {}, {"identity": {"generation": "new"}}])
def test_legacy_archive_identity_is_fenced_before_side_effects(tmp_path, new_control):
    write_json(tmp_path / "state.json", {"control": None})
    if new_control is None:
        new_control = {
            "identity": dict(
                runtime_id="new", session_id="session", node_id="main", generation="b" * 32
            )
        }
    write_json(tmp_path / "control.json", new_control)
    called = []
    with pytest.raises(SandboxSessionError, match="generation changed|invalid identity"):
        update_workspace_state(
            tmp_path, lambda current: called.append(current), expected_identity=None
        )
    assert not called


@pytest.mark.parametrize("path_kind", ["symlink", "directory", "oversized"])
def test_state_update_rejects_nonordinary_or_unbounded_metadata(tmp_path, monkeypatch, path_kind):
    path = tmp_path / "state.json"
    if path_kind == "symlink":
        target = tmp_path / "target.json"
        write_json(target, {})
        path.symlink_to(target)
    elif path_kind == "directory":
        path.mkdir()
    else:
        write_json(path, {"payload": "x" * 20})
        monkeypatch.setattr(state_store, "MAX_WORKSPACE_STATE_BYTES", 10)
    with pytest.raises(SandboxSessionError, match="ordinary|metadata limit"):
        update_workspace_state(tmp_path, lambda current: {})


@pytest.mark.asyncio
async def test_checkpoint_and_close_preserve_archive_receipts_and_live_output_objects(outputs):
    runtime = outputs.binding.runtime
    first = await outputs.store.capture("sample.txt", producer=PRODUCER)
    second = await outputs.store.capture("sample.txt", producer=PRODUCER)
    first_local, second_local = runtime.files.content.outputs
    _archive(runtime, first["id"])
    second_local["save_status"] = "unknown"
    await runtime.snapshot()
    assert runtime.files.content.outputs[0] is first_local
    assert runtime.files.content.outputs[1] is second_local
    assert first_local["save_status"] == "saved"
    assert second_local["save_status"] == "unknown"
    _archive(runtime, second["id"])
    await runtime.aclose()
    assert all(record["save_status"] == "saved" for record in _disk(runtime)["content"]["outputs"])
    assert _disk(runtime)["status"] == "closed"


@pytest.mark.asyncio
async def test_runtime_save_keeps_record_reference_across_intermediate_persistence(outputs):
    runtime = outputs.binding.runtime
    captured = await outputs.store.capture("sample.txt", producer=PRODUCER)
    original = runtime.files.content.outputs[0]
    assert original["status"] == "complete"
    saved = await outputs.store.save(captured["id"])
    assert runtime.files.content.outputs[0] is original
    assert original == saved == _disk(runtime)["content"]["outputs"][0]
    assert saved["save_status"] == "saved"


@pytest.mark.asyncio
async def test_same_output_id_conflict_cannot_overwrite_archive_receipt(outputs):
    runtime = outputs.binding.runtime
    captured = await outputs.store.capture("sample.txt", producer=PRODUCER)
    state = _archive(runtime, captured["id"])
    original = runtime.files.content.outputs[0]
    original["save_status"] = "unknown"
    with pytest.raises(SandboxSessionError, match="changed concurrently"):
        await runtime._save_record("checkpoint")
    assert _disk(runtime) == state
    # Restore the local competing edit so fixture shutdown can save normally.
    original["save_status"] = "unsaved"


@pytest.mark.asyncio
async def test_inflight_local_edit_does_not_adopt_an_archive_receipt_as_its_before_image(
    outputs, monkeypatch
):
    runtime = outputs.binding.runtime
    captured = await outputs.store.capture("sample.txt", producer=PRODUCER)
    original = runtime.files.content.outputs[0]
    entered, release = threading.Event(), threading.Event()

    def delayed_update(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return update_workspace_state(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sdk_binding, "update_workspace_state", delayed_update)
        task = asyncio.create_task(runtime._save_record("checkpoint"))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            _archive(runtime, captured["id"])
            original["save_status"] = "unknown"
        finally:
            release.set()
        with pytest.raises(SandboxSessionError, match="changed concurrently"):
            await task
    with pytest.raises(SandboxSessionError, match="changed concurrently"):
        await runtime._save_record("checkpoint")
    assert _disk(runtime)["content"]["outputs"][0]["save_status"] == "saved"
    original["save_status"] = "unsaved"


@pytest.mark.asyncio
async def test_closed_output_update_preserves_new_nonoutput_state(outputs):
    runtime = outputs.binding.runtime
    first = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.capture("sample.txt", producer=PRODUCER)
    await runtime.aclose()
    state = _archive(runtime, first["id"])
    state.update(status="paused", checkpoint=state["checkpoint"] + 7, run_state={"new": True})
    write_json(runtime.data_root / "state.json", state)
    runtime.files.content.outputs[1]["save_status"] = "unknown"
    await runtime._save_output_content()
    updated = _disk(runtime)
    assert updated["content"]["outputs"][0]["save_status"] == "saved"
    assert updated["content"]["outputs"][1]["save_status"] == "unknown"
    updated["content"]["outputs"] = state["content"]["outputs"]
    assert updated == state


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", ["run_state", "memory_state"])
async def test_resuming_metadata_patch_keeps_archive_changes_and_other_fields(outputs, metadata):
    runtime = outputs.binding.runtime
    captured = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await runtime.aclose()
    resumed = await new_runtime(outputs.binding, data_root=runtime.data_root)
    try:
        state = _archive(runtime, captured["id"])
        state["checkpoint"] += 7
        write_json(runtime.data_root / "state.json", state)
        assert resumed.workspace is None
        if metadata == "run_state":
            resumed.pending_run = SimpleNamespace(data={"new": "run"})
            await resumed._save_pending_metadata()
            expected = {"new": "run"}
        else:
            resumed.memory = SimpleNamespace(state=lambda: {"new": "memory"}, session=None)
            await resumed.save_memory_metadata()
            expected = {"new": "memory"}
        state[metadata] = expected
        assert _disk(runtime) == state
        assert resumed.recovery_record == state
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_resume_uses_loaded_output_before_image_when_archive_changes_after_load(outputs):
    runtime = outputs.binding.runtime
    captured = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await runtime.aclose()
    resumed = await new_runtime(outputs.binding, data_root=runtime.data_root)
    try:
        _archive(runtime, captured["id"])
        await resumed.prepare()
        assert resumed.files.content.outputs[0]["save_status"] == "saved"
        await resumed.aclose()
        assert _disk(runtime)["content"]["outputs"][0]["save_status"] == "saved"
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["control", "state"])
async def test_old_runtime_cannot_overwrite_a_new_generation(binding, boundary):
    runtime = binding.runtime
    await runtime.prepare()
    original = _disk(runtime)
    identity = dict(
        runtime_id="new", session_id=binding.history.session_id, node_id="main", generation="b" * 32
    )
    if boundary == "control":
        write_json(runtime.data_root / "control.json", {"identity": identity})
    else:
        write_json(
            runtime.data_root / "state.json", {**original, "control": {"identity": identity}}
        )
    current = _disk(runtime)
    try:
        with pytest.raises(SandboxSessionError, match="generation"):
            await runtime._save_record("checkpoint")
        assert _disk(runtime) == current
    finally:
        (runtime.data_root / "control.json").unlink(missing_ok=True)
        write_json(runtime.data_root / "state.json", original)


@pytest.mark.asyncio
async def test_new_generation_can_merge_predecessor_outputs_after_control_cas(outputs):
    runtime = outputs.binding.runtime
    captured = await outputs.store.capture("sample.txt", producer=PRODUCER)
    original = _disk(runtime)
    old_identity = dict(
        runtime_id="old", session_id=runtime.history.session_id, node_id="main", generation="a" * 32
    )
    new_identity = {**old_identity, "runtime_id": "new", "generation": "b" * 32}
    previous = {**original, "control": {"identity": old_identity}}
    write_json(runtime.data_root / "state.json", previous)
    runtime._state_identity = old_identity
    runtime.control = SimpleNamespace(serialize=lambda: {"identity": new_identity})
    write_json(runtime.data_root / "control.json", {"identity": new_identity})
    try:
        # The archive update already belongs to the loaded predecessor; allocation
        # has selected a new generation, but that runtime has not saved state yet.
        _saved(previous["content"]["outputs"][0])
        write_json(runtime.data_root / "state.json", previous)
        await runtime._save_record("active")
        saved = _disk(runtime)
        assert saved["control"]["identity"] == new_identity
        assert saved["content"]["outputs"][0]["id"] == captured["id"]
        assert saved["content"]["outputs"][0]["save_status"] == "saved"
    finally:
        runtime.control = None
        runtime._state_identity = None
        (runtime.data_root / "control.json").unlink()
        saved = _disk(runtime)
        saved["control"] = None
        write_json(runtime.data_root / "state.json", saved)


@pytest.mark.asyncio
async def test_old_recovery_metadata_cannot_write_after_generation_switch(binding):
    runtime = binding.runtime
    await runtime.prepare()
    await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    previous = _disk(runtime)
    identity = dict(
        runtime_id="new", session_id=runtime.history.session_id, node_id="main", generation="b" * 32
    )
    write_json(runtime.data_root / "control.json", {"identity": identity})
    try:
        with pytest.raises(SandboxSessionError, match="generation changed"):
            await resumed._save_pending_metadata()
        assert _disk(runtime) == previous
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["origin", "session_id", "content.owner"])
async def test_runtime_rechecks_current_state_ownership_under_lock(binding, field):
    runtime = binding.runtime
    await runtime.prepare()
    original = _disk(runtime)
    changed = deepcopy(original)
    if field == "content.owner":
        changed["content"]["owner"] = "/another/workspace"
    else:
        changed[field] = "another-owner"
    write_json(runtime.data_root / "state.json", changed)
    try:
        with pytest.raises(SandboxSessionError, match="another"):
            await runtime._save_record("checkpoint")
        assert _disk(runtime) == changed
    finally:
        write_json(runtime.data_root / "state.json", original)


@pytest.mark.asyncio
async def test_migration_compares_latest_state_after_acquiring_shared_lock(legacy, monkeypatch):
    path, before = legacy
    entered = threading.Event()
    original = input_migration.update_workspace_state

    def updating(*args, **kwargs):
        entered.set()
        return original(*args, **kwargs)

    monkeypatch.setattr(input_migration, "update_workspace_state", updating)
    changed = deepcopy(before)
    changed["content"]["outputs"] = [{"id": "archive-evidence"}]
    with FileLock(str(path.parent / "control.lock"), timeout=1):
        task = asyncio.create_task(
            asyncio.to_thread(
                input_migration.migrate_legacy_input_budget, path, before, local_packages=False
            )
        )
        assert await asyncio.to_thread(entered.wait, 2)
        write_json(path, changed)
    assert await task is before
    assert json.loads(path.read_text()) == changed


@pytest_asyncio.fixture
async def starting_migration(legacy, binding, tmp_path, monkeypatch):
    """Exercise ManagedSandbox's actual start, control history and allocation CAS."""
    path, before = legacy
    write_json(path.parent / "control.json", before["control"])
    runtime = await new_runtime(binding, data_root=path.parent)
    controls = SandboxControlRuntime(audit_path=tmp_path / "current-control.sqlite")
    runtime.control_runtime = controls
    runtime._expected_control_generation = control_generation(path.parent)
    plan = ExecutionPlan(
        "test", before["control"]["policy_digest"], SandboxConfigV1(), "HostToolsOnly"
    )
    adapter = SimpleNamespace(
        bind_control=lambda control: None,
        prepare_recovery=AsyncMock(),
        allocation_identity=lambda: {},
        control_updated=AsyncMock(),
        aclose=AsyncMock(),
    )
    monkeypatch.setattr(runtime, "_declared_execution_plan", lambda: plan)
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.backend_control.prepare_backend_plan",
        lambda policy, state, prepared_plan: (prepared_plan, adapter),
    )
    try:
        await runtime._start_control(before)
        assert runtime.control.serialize()["phase"] == "STARTING"
        assert runtime.control.identity.generation != before["control"]["identity"]["generation"]
        assert control_generation(path.parent) == runtime.control.identity.generation
        assert json.loads(path.read_text()) == before
        yield runtime, path, before
    finally:
        await runtime.aclose()
        await controls.aclose()


@pytest.mark.asyncio
async def test_legacy_budget_migrates_after_real_start_control_without_rebinding_history(
    starting_migration,
):
    runtime, path, before = starting_migration
    migrated = input_migration.migrate_legacy_input_budget(
        path, before, local_packages=False, current_control=runtime.control.serialize
    )
    assert migrated["control"] == runtime.control.serialize()
    assert migrated["control"]["phase"] == "STARTING"
    assert migrated["content"] == before["content"]
    assert migrated["snapshots"] == before["snapshots"]
    assert migrated["sandbox_state"] == before["sandbox_state"]
    assert json.loads(path.read_text()) == migrated
    budget = InputBudget()
    budget.restore(migrated["input_summary"])
    assert budget.known
    assert budget.bytes == before["input_summary"]["bytes"] + sum(
        artifact["size"] for artifact in before["content"]["artifacts"]
    )
    old_generation = before["control"]["identity"]["generation"]
    archived = json.loads((path.parent / "control-history" / f"{old_generation}.json").read_text())
    assert archived == before["control"]


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["locked", "stopped", "unpersisted-revocation"])
async def test_legacy_migration_cannot_revive_control_after_start(starting_migration, transition):
    runtime, path, before = starting_migration
    if transition == "locked":
        await runtime.control.lock_network("migration-test")
    elif transition == "stopped":
        await runtime.control.emergency_stop("migration-test")
    else:
        runtime.control.revoke_access("migration-test")
    with pytest.raises(SandboxSessionError, match="STARTING control"):
        input_migration.migrate_legacy_input_budget(
            path, before, local_packages=False, current_control=runtime.control.serialize
        )
    assert json.loads(path.read_text()) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("record_kind", ["current", "incomplete", "local-packages"])
async def test_nonlegacy_or_incomplete_migration_never_adopts_current_control(
    starting_migration, record_kind
):
    runtime, path, before = starting_migration
    if record_kind == "current":
        before["input_summary"]["scope"] = "generation-inputs"
    elif record_kind == "incomplete":
        before["input_summary"].pop("files")
    write_json(path, before)

    def serializer():
        raise AssertionError("non-migratable evidence must not update its control")

    assert (
        input_migration.migrate_legacy_input_budget(
            path, before, local_packages=record_kind == "local-packages", current_control=serializer
        )
        is before
    )
    assert json.loads(path.read_text()) == before
