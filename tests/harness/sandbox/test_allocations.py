from __future__ import annotations

import asyncio
import json
import weakref
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.control import StopResult
from koder_agent.harness.sandbox.profile import (
    forget_workspace,
    remembered_settings_origin,
    remembered_workspace,
)
from koder_agent.harness.sandbox.recovery import (
    allocation_blocker,
    cleanup_allocations,
    load_allocations,
    persist_control_allocation,
    reconcile_allocations,
    request_allocation_cleanup,
    save_allocation,
)
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxSessionError
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest.fixture
def allocation(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr("koder_agent.harness.sandbox.profile.harness_home_dir", lambda: home)
    origin = tmp_path / "project"
    origin.mkdir()
    return {
        "version": 1,
        "generation": "a" * 32,
        "backend": "docker",
        "origin": str(origin),
        "settings_origin": str(origin),
        "session_id": "session",
        "root_session_id": "session",
        "node_id": "main",
        "runtime_id": "old-runtime",
        "data_root": str(home / "sandboxes" / ("d" * 32)),
        "policy_digest": "policy",
        "request_state": "intent",
        "creation_settled": True,
        "cleanup_requested": False,
        "resource_ids": {},
        "stop_result": None,
    }


def scope(record):
    return {
        "settings_origin": Path(record["settings_origin"]),
        "root_session_id": record["root_session_id"],
        "session_id": record["session_id"],
        "node_id": record["node_id"],
    }


def control(record, phase="STARTING"):
    return {
        "version": 1,
        "identity": {
            "runtime_id": record["runtime_id"],
            "session_id": record["session_id"],
            "node_id": record["node_id"],
            "generation": record["generation"],
        },
        "phase": phase,
        "stop_result": None,
        **{
            key: record[key]
            for key in (
                "backend",
                "origin",
                "settings_origin",
                "session_id",
                "root_session_id",
                "node_id",
            )
        },
    }


def publish(record, *, expected=None):
    return persist_control_allocation(
        Path(record["data_root"]),
        control=control(record),
        allocation=record,
        initial=True,
        expected_generation=expected,
    )


def issue(record, *, sdk=None):
    return allocation_blocker(
        Path(record["data_root"]),
        origin=Path(record["origin"]),
        session_id=record["session_id"],
        node_id=record["node_id"],
        records=load_allocations(**scope(record)),
        sdk_record=sdk,
    )


def test_reference_survives_before_sdk_state_and_request_is_not_silently_recreated(allocation):
    publish(allocation)
    root = Path(allocation["data_root"])
    assert not (root / "state.json").exists()
    assert remembered_workspace(Path(allocation["origin"]), "session") == root
    assert remembered_settings_origin(Path(allocation["origin"]), "session") == Path(
        allocation["settings_origin"]
    )
    allocation.update(request_state="requesting", creation_settled=False)
    save_allocation(allocation)
    before = (root / "control.json").read_bytes()
    assert "without matching SDK state" in issue(allocation)
    assert (root / "control.json").read_bytes() == before


def test_current_generation_publication_uses_compare_and_swap(allocation):
    publish(allocation)
    other = {**allocation, "generation": "b" * 32}
    with pytest.raises(SandboxSessionError, match="generation changed"):
        publish(other, expected=None)
    assert [item["generation"] for item in load_allocations(**scope(allocation))] == [
        allocation["generation"]
    ]


def test_late_old_control_save_cannot_replace_a_new_generation(allocation):
    publish(allocation)
    newer = {**allocation, "generation": "b" * 32}
    publish(newer, expected=allocation["generation"])
    persist_control_allocation(
        Path(allocation["data_root"]),
        control=control(allocation, "CLOSED"),
        allocation=allocation,
        initial=False,
        expected_generation=allocation["generation"],
    )
    root = Path(allocation["data_root"])
    assert (
        json.loads((root / "control.json").read_text())["identity"]["generation"]
        == newer["generation"]
    )
    assert (
        json.loads((root / "control-history" / (allocation["generation"] + ".json")).read_text())[
            "phase"
        ]
        == "CLOSED"
    )


def test_fresh_reference_retains_previous_unknown_cleanup_responsibility(allocation):
    allocation.update(request_state="requesting", creation_settled=False)
    publish(allocation)
    request_allocation_cleanup(supersede=True, **scope(allocation))
    forget_workspace(Path(allocation["origin"]), "session")
    newer = {
        **allocation,
        "generation": "b" * 32,
        "data_root": str(Path(allocation["data_root"]).parent / ("e" * 32)),
        "request_state": "intent",
        "creation_settled": True,
    }
    publish(newer)
    records = load_allocations(**scope(allocation))
    previous = next(item for item in records if item["generation"] == allocation["generation"])
    assert previous["cleanup_requested"] and previous["superseded"]
    assert previous["creation_settled"] is False
    assert remembered_workspace(Path(allocation["origin"]), "session") == Path(newer["data_root"])


def test_newer_generation_than_saved_sdk_state_is_blocked(allocation):
    publish(allocation)
    sdk = {"control": {"identity": {"generation": "f" * 32}}}
    assert issue(allocation, sdk=sdk)


def test_record_cannot_rebind_owner_or_drop_received_identity(allocation):
    allocation.update(
        request_state="acquired", creation_settled=True, resource_ids={"container_id": "one"}
    )
    save_allocation(allocation)
    stale = {
        **allocation,
        "creation_settled": False,
        "request_state": "unconfirmed",
        "resource_ids": {},
    }
    result = save_allocation(stale)
    assert result["creation_settled"] and result["resource_ids"] == {"container_id": "one"}
    with pytest.raises(SandboxSessionError, match="rebind"):
        save_allocation({**allocation, "resource_ids": {"container_id": "different"}})
    with pytest.raises(SandboxSessionError, match="ownership"):
        save_allocation({**allocation, "node_id": "sibling"})


@pytest.mark.asyncio
async def test_late_provider_allocation_is_cleaned_without_inventing_rpc_completion(
    allocation, monkeypatch
):
    allocation.update(request_state="requesting", creation_settled=False)
    save_allocation(allocation)
    present = False
    removed = asyncio.Event()
    seen = []

    async def terminate(self, owner, *, creation_settled=False, expected_context=None):
        nonlocal present
        seen.append(owner)
        if present:
            present = False
            removed.set()
        return StopResult(
            "confirmed-deleted" if creation_settled else "unconfirmed", "synthetic-owner-result"
        )

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.docker_control.DockerBackendControl.terminate_by_owner",
        terminate,
    )
    result = await cleanup_allocations(**scope(allocation))
    assert result[0]["status"] == "unconfirmed"
    assert load_allocations(**scope(allocation))[0]["creation_settled"] is False
    task = asyncio.create_task(reconcile_allocations(interval=0.01, **scope(allocation)))
    try:
        present = True
        await asyncio.wait_for(removed.wait(), 1)
        # Only a received native response/handle provides the missing proof.
        received = load_allocations(**scope(allocation))[0]
        received.update(
            request_state="acquired",
            creation_settled=True,
            resource_ids={"container_id": "late-handle"},
        )
        save_allocation(received)
        await asyncio.wait_for(task, 1)
        assert load_allocations(**scope(allocation)) == []
        assert set(seen) == {allocation["generation"]}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_stop_before_any_native_request_needs_no_backend_connection(allocation, monkeypatch):
    save_allocation(allocation)

    async def unexpected(*args, **kwargs):
        raise AssertionError("native allocation was never requested")

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.docker_control.DockerBackendControl.terminate_by_owner",
        unexpected,
    )
    result = await cleanup_allocations(**scope(allocation))
    assert result[0]["status"] == "confirmed-deleted"
    assert load_allocations(**scope(allocation)) == []


def test_catalog_scope_never_includes_a_sibling_conversation(allocation):
    save_allocation(allocation)
    different = deepcopy(allocation)
    different.update(root_session_id="another", session_id="another", generation="b" * 32)
    save_allocation(different)
    assert [item["session_id"] for item in load_allocations(**scope(allocation))] == ["session"]


async def metadata_runtime(binding, data_root):
    binding.settings.write_text(
        json.dumps({"sandbox": {"version": 1, "enabled": True, "backend": "unix-local"}})
    )
    return await ManagedSandbox.from_settings(
        origin=binding.origin,
        history=binding.history,
        data_root=data_root,
        allowed_tools=[SimpleNamespace(name=name) for name in binding.runtime.allowed],
    )


@pytest.mark.asyncio
async def test_runtime_quarantines_allocation_without_preparing_new_compute(binding, allocation):
    allocation.update(
        origin=str(binding.origin),
        settings_origin=str(binding.origin),
        session_id=binding.history.session_id,
        root_session_id=binding.history.session_id,
        backend="unix-local",
        request_state="requesting",
        creation_settled=False,
    )
    publish(allocation)
    runtime = await metadata_runtime(binding, Path(allocation["data_root"]))
    runtime._start_control = AsyncMock()
    try:
        assert runtime.status == "allocation-unconfirmed"
        with pytest.raises(SandboxSessionError, match="allocation survived"):
            await runtime.prepare()
        runtime._start_control.assert_not_called()
        assert runtime.workspace is None
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,settled,retained",
    [
        ("confirmed-deleted", True, False),
        ("confirmed-deleted", False, True),
        ("unconfirmed", True, True),
    ],
)
async def test_control_persistence_releases_only_settled_deleted_adapters(
    binding, allocation, status, settled, retained
):
    class Adapter:
        updated = False

        def allocation_identity(self):
            return {}

        async def control_updated(self, record):
            self.updated = True

    allocation.update(
        origin=str(binding.origin),
        settings_origin=str(binding.origin),
        session_id=binding.history.session_id,
        root_session_id=binding.history.session_id,
        backend="unix-local",
        request_state="acquired" if settled else "requesting",
        creation_settled=settled,
    )
    publish(allocation)
    root = Path(allocation["data_root"])
    runtime = await metadata_runtime(binding, root)
    generation = allocation["generation"]
    adapter = Adapter()
    ref = weakref.ref(adapter)
    runtime._allocation_receipts[generation] = allocation
    runtime._allocation_adapters[generation] = adapter
    runtime._published_control_generations.add(generation)
    record = {
        **control(allocation, "CLOSED"),
        "policy_digest": "policy",
        "stop_result": {"status": status, "reason": "synthetic termination"},
    }
    try:
        await runtime._save_control(record)
        assert adapter.updated
        assert (generation in runtime._allocation_adapters) is retained
        assert runtime._allocation_receipts[generation]["request_state"] == (
            "unconfirmed" if retained else "deleted"
        )
        assert (
            json.loads((root / "allocations" / f"{generation}.json").read_text())["stop_result"]
            == record["stop_result"]
        )
        del adapter
        assert (ref() is not None) is retained
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_runtime_detects_newer_allocation_than_durable_sdk_state(binding, allocation):
    root = Path(allocation["data_root"])
    initial = await metadata_runtime(binding, root)
    digest = initial.digest
    await initial.aclose()
    allocation.update(
        origin=str(binding.origin),
        settings_origin=str(binding.origin),
        session_id=binding.history.session_id,
        root_session_id=binding.history.session_id,
        backend="unix-local",
        request_state="requesting",
        creation_settled=False,
    )
    publish(allocation)
    state = {
        "version": 1,
        "session_id": binding.history.session_id,
        "origin": str(binding.origin),
        "settings_origin": str(binding.origin),
        "backend": "unix-local",
        "policy_digest": digest,
        "sandbox_state": {},
        "status": "closed",
        "control": {"identity": {"generation": "f" * 32}},
    }
    (root / "state.json").write_text(json.dumps(state))
    runtime = await metadata_runtime(binding, root)
    runtime._start_control = AsyncMock()
    try:
        with pytest.raises(SandboxSessionError, match="allocation survived"):
            await runtime.prepare()
        runtime._start_control.assert_not_called()
        assert json.loads((root / "state.json").read_text()) == state
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_concurrent_prepare_keeps_one_owner_through_async_allocation_precheck(
    binding, tmp_path
):
    runtime = await metadata_runtime(binding, tmp_path / "concurrent")
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def start(record):
        calls.append(record)
        entered.set()
        await release.wait()
        raise RuntimeError("stop before provider allocation")

    runtime._start_control = start
    tasks = [asyncio.create_task(runtime.prepare()) for _ in range(2)]
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.sleep(0.01)
        assert len(calls) == 1
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await runtime.aclose()


@pytest.mark.asyncio
async def test_runtime_owns_one_cleanup_observer_per_conversation_and_joins_it(
    monkeypatch, tmp_path
):
    from koder_agent.harness.sandbox.control import SandboxControlRuntime

    started, closed = [], []

    async def observer(**scope):
        started.append(scope)
        try:
            await asyncio.Event().wait()
        finally:
            closed.append(scope)

    monkeypatch.setattr("koder_agent.harness.sandbox.recovery.reconcile_allocations", observer)
    runtime = SandboxControlRuntime()
    one = runtime.watch_allocations(
        {
            "settings_origin": tmp_path,
            "root_session_id": "one",
            "session_id": "one.native.a",
            "node_id": "a",
        }
    )
    same = runtime.watch_allocations(
        {
            "settings_origin": tmp_path,
            "root_session_id": "one",
            "session_id": "one.native.b",
            "node_id": "b",
        }
    )
    two = runtime.watch_allocations({"settings_origin": tmp_path, "root_session_id": "two"})
    assert one is same and one is not two
    await asyncio.sleep(0)
    await runtime.aclose()
    assert len(started) == len(closed) == 2
    assert one.done() and two.done()


@pytest.mark.asyncio
async def test_observer_never_stops_unrequested_allocations(allocation, monkeypatch):
    allocation.update(request_state="acquired", creation_settled=True)
    save_allocation(allocation)

    async def unexpected(*args, **kwargs):
        raise AssertionError("operator did not request cleanup")

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.docker_control.DockerBackendControl.terminate_by_owner",
        unexpected,
    )
    await reconcile_allocations(interval=0.01, **scope(allocation))
    assert len(load_allocations(**scope(allocation))) == 1


def test_native_history_keeps_explicit_root_identity_without_parsing_names():
    from koder_agent.harness.sandbox.composition import _NodeHistory

    history = _NodeHistory(
        None, "user.native.literal.native.child", None, root_session_id="user.native.literal"
    )
    assert history.root_session_id == "user.native.literal"
