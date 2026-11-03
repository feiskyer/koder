"""Three-way refresh uses real SDK files and durable, bounded input receipts."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import uuid
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    Phase,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.input_refresh import (
    InputRefresh,
    InputRefreshError,
    validate_refreshes,
)
from koder_agent.harness.sandbox.profile import write_json
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def refresh(binding, tmp_path, request):
    runtime = binding.runtime
    initial = getattr(request, "param", {})
    for name in initial.get("directories", []):
        (binding.origin / name).mkdir(parents=True, exist_ok=True)
    for name, data in initial.get("files", {}).items():
        path = binding.origin / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    await runtime.prepare()
    audit = EventLog(tmp_path / "refresh-audit.sqlite")

    async def persist_control(record):
        write_json(tmp_path / "refresh-control.json", record)

    async def done():
        pass

    async def stop():
        return StopResult("confirmed-deleted", "fixture-control-only")

    config = SandboxConfigV1()
    config = replace(config, limits=replace(config.limits, workspace_ttl_seconds=300))
    owner = WorkspaceControl(
        WorkspaceIdentity("refresh-runtime", binding.history.session_id, "main", uuid.uuid4().hex),
        ExecutionPlan("unix-local", "refresh-policy", config, "HostToolsOnly"),
        audit=audit,
        persist=persist_control,
        terminate=stop,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    files = runtime.files
    files.prepared.input_budget.limits = owner.limits.inputs
    states = []
    path = tmp_path / "refresh-state.json"

    async def persist():
        state = {
            "content": files.content.state(),
            "input_summary": files.prepared.input_budget.summary(),
            "imported": {
                name: {**asdict(value), "source": str(value.source)}
                for name, value in files.prepared.imported.items()
            },
        }
        write_json(path, state)
        states.append(state)

    consent = []

    async def authorize_transfer(details):
        consent.append(deepcopy(details))
        return True

    service = InputRefresh(
        files=files,
        owner=owner,
        data_root=tmp_path / "refresh-data",
        authorize_host=runtime._read_source,
        authorize_workspace=runtime._authorize_operation,
        authorize_transfer=authorize_transfer,
        persist=persist,
    )

    def ticket():
        admission = owner.capture()
        return lambda: owner.recheck(admission)

    async def unlock():
        for reason in tuple(owner.lock_reasons):
            await owner.clear_lock(reason)
        return ticket()

    try:
        yield SimpleNamespace(
            service=service,
            binding=binding,
            owner=owner,
            files=files,
            budget=service.budget,
            states=states,
            path=path,
            consent=consent,
            ticket=ticket,
            unlock=unlock,
        )
    finally:
        await owner.emergency_stop()
        await owner.aclose()
        await audit.aclose()


async def workspace_bytes(refresh, path="repo/sample.txt"):
    session = await refresh.files.workspace.start()
    from agents.sandbox.errors import WorkspaceReadNotFoundError

    try:
        return await session.read_bounded(Path(path), max_bytes=1024 * 1024)
    except WorkspaceReadNotFoundError:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host,workspace,status,expected,baseline",
    [
        (b"host", b"before\n", "applied", b"host", b"host"),
        (b"before\n", b"workspace", "kept", b"workspace", b"before\n"),
        (b"same", b"same", "applied", b"same", b"same"),
        (b"host", b"workspace", "conflict", b"workspace", b"before\n"),
        (None, b"before\n", "applied", None, None),
        (None, None, "applied", None, None),
        (b"host", None, "conflict", None, b"before\n"),
        (None, b"workspace", "conflict", b"workspace", b"before\n"),
        (b"before\n", b"before\n", "unchanged", b"before\n", b"before\n"),
        (b"\x00\xff\x81", b"before\n", "applied", b"\x00\xff\x81", b"\x00\xff\x81"),
    ],
)
async def test_real_three_way_file_versions(refresh, host, workspace, status, expected, baseline):
    path = refresh.binding.origin / "sample.txt"
    if host is None:
        path.unlink()
    else:
        path.write_bytes(host)
    session = await refresh.files.workspace.start()
    if workspace is None:
        await session.rm(Path("repo/sample.txt"))
    else:
        await session.write(Path("repo/sample.txt"), io.BytesIO(workspace))
    batch = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    (item,) = batch["items"]
    assert item["status"] == status
    assert await workspace_bytes(refresh) == expected
    assert refresh.files.prepared.imported["repo/sample.txt"].sha256 == (
        hashlib.sha256(baseline).hexdigest() if baseline is not None else None
    )
    assert path.read_bytes() == host if host is not None else not path.exists()
    if status == "conflict" and host is not None:
        assert refresh.service._candidate(item).read_bytes() == host
    validate_refreshes(json.loads(refresh.path.read_text())["content"]["refreshes"])


@pytest.mark.asyncio
async def test_new_nested_file_counts_parent_entries_and_never_exports_host(refresh):
    source = refresh.binding.origin / "new" / "deep" / "value.bin"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"new\x00bytes")
    old = refresh.budget.summary()
    batch = await refresh.service.refresh(["new/deep/value.bin"], recheck=refresh.ticket())
    assert await workspace_bytes(refresh, "repo/new/deep/value.bin") == source.read_bytes()
    assert refresh.budget.bytes == old["bytes"] + len(source.read_bytes())
    assert refresh.budget.entries == old["entries"] + 3
    assert batch["directories"] == ["repo/new", "repo/new/deep"]
    assert refresh.files.content.exports == []


@pytest.mark.asyncio
async def test_runas_group_mode_is_not_a_conflict_and_exec_change_is_explicit(refresh):
    source = refresh.binding.origin / "sample.txt"
    source.chmod(0o644)
    baseline = refresh.files.prepared.imported["repo/sample.txt"]
    refresh.files.prepared.imported["repo/sample.txt"] = replace(
        baseline, mode=0o644, materialized_mode=0o664
    )
    session = await refresh.files.workspace.start()
    await session.exec("chmod", "664", Path("repo/sample.txt"), shell=False)
    first = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert first["items"][0]["status"] == "unchanged"
    source.chmod(0o755)
    second = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert second["items"][0]["status"] == "applied"
    assert refresh.files.prepared.imported["repo/sample.txt"].mode == 0o755
    assert refresh.files.prepared.imported["repo/sample.txt"].materialized_mode == 0o775
    source.chmod(0o711)
    third = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert third["items"][0]["status"] == "unchanged"
    assert refresh.files.prepared.imported["repo/sample.txt"].materialized_mode == 0o775


@pytest.mark.asyncio
async def test_frozen_conflict_candidate_is_reused_without_double_charge(refresh):
    (refresh.binding.origin / "sample.txt").write_bytes(b"host-version")
    session = await refresh.files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"workspace-version"))
    first = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    charged = refresh.budget.summary()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"before\n"))
    second = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert second["items"][0]["status"] == "applied"
    assert first["items"][0]["candidate"] == second["items"][0]["candidate"]
    assert refresh.budget.summary() == charged
    assert len(refresh.consent) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["host", "workspace", "transfer"])
async def test_permission_denials_leave_workspace_and_budget_unchanged(refresh, boundary):
    (refresh.binding.origin / "sample.txt").write_bytes(b"incoming")
    old = refresh.budget.summary()

    async def deny(*args):
        if boundary == "transfer":
            return False
        raise PermissionError("synthetic denied boundary")

    setattr(refresh.service, "authorize_" + boundary, deny)
    with pytest.raises(PermissionError):
        await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert await workspace_bytes(refresh) == b"before\n"
    assert refresh.budget.summary() == old
    assert not list(refresh.service.data_root.glob("candidates/*/*"))


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["../outside.txt", "../.koder/private.txt", ".env"])
async def test_refresh_cannot_expand_input_binding_or_exclusions(refresh, path):
    with pytest.raises(PermissionError):
        await refresh.service.refresh([path], recheck=refresh.ticket())


@pytest.mark.asyncio
async def test_new_source_symlink_and_swap_during_authorization_are_not_followed(refresh, tmp_path):
    target = tmp_path / "not-authorized"
    target.write_text("outside data")
    source = refresh.binding.origin / "link.txt"
    source.symlink_to(target)
    with pytest.raises(PermissionError, match="symlink"):
        await refresh.service.refresh(["link.txt"], recheck=refresh.ticket())
    source.unlink()
    source.write_text("inside")
    original = refresh.service.authorize_host

    async def replace_after_consent(path):
        await original(path)
        source.unlink()
        source.symlink_to(target)

    refresh.service.authorize_host = replace_after_consent
    with pytest.raises(OSError):
        await refresh.service.refresh(["link.txt"], recheck=refresh.ticket())
    assert not list(refresh.service.data_root.glob("candidates/*/*"))


@pytest.mark.asyncio
async def test_busy_or_revoked_ticket_blocks_even_with_a_noop_callback(refresh):
    activity = await refresh.owner.begin_activity(command=True, timeout=30)
    try:
        with pytest.raises(PermissionError, match="busy"):
            await refresh.service.refresh(["sample.txt"], recheck=lambda: None)
    finally:
        await refresh.owner.end_activity(activity)
    original = refresh.service.authorize_host

    async def revoke(path):
        await original(path)
        refresh.owner.revoke_access("synthetic revocation")

    refresh.service.authorize_host = revoke
    with pytest.raises(PermissionError):
        await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert await workspace_bytes(refresh) == b"before\n"


@pytest.mark.asyncio
async def test_budget_limit_and_unknown_budget_never_start_publication(refresh):
    (refresh.binding.origin / "sample.txt").write_bytes(b"incoming")
    old = refresh.budget.summary()
    refresh.budget.limits = replace(refresh.budget.limits, max_bytes=refresh.budget.bytes + 2)
    with pytest.raises(ValueError, match="byte"):
        await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert refresh.budget.summary() == old
    refresh.budget.known = False
    with pytest.raises(InputRefreshError, match="unknown"):
        await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert await workspace_bytes(refresh) == b"before\n"


@pytest.mark.asyncio
async def test_written_then_response_lost_reconciles_without_replaying(refresh, monkeypatch):
    (refresh.binding.origin / "sample.txt").write_bytes(b"incoming")
    session = await refresh.files.workspace.start()
    original = session.mv
    calls = []

    async def lose_response(*args, **kwargs):
        calls.append(args)
        await original(*args, **kwargs)
        raise ConnectionError("synthetic lost response")

    monkeypatch.setattr(session, "mv", lose_response)
    with pytest.raises(ConnectionError):
        await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    batch = refresh.service.records[-1]
    assert batch["items"][0]["status"] == "unknown"
    assert await workspace_bytes(refresh) == b"incoming"
    check = await refresh.unlock()
    charged = refresh.budget.summary()
    with pytest.raises(InputRefreshError, match="cannot be replayed"):
        await refresh.service.apply(batch["id"], recheck=check)
    reconciled = await refresh.service.reconcile(batch["id"], recheck=check)
    assert reconciled["items"][0]["status"] == "applied"
    assert len(calls) == 1 and refresh.budget.summary() == charged
    assert (
        refresh.files.prepared.imported["repo/sample.txt"].sha256
        == hashlib.sha256(b"incoming").hexdigest()
    )


@pytest.mark.asyncio
async def test_unknown_unapplied_write_does_not_become_replayable(refresh, monkeypatch):
    (refresh.binding.origin / "sample.txt").write_bytes(b"incoming")
    session = await refresh.files.workspace.start()

    async def unknown(*args, **kwargs):
        raise ConnectionError("synthetic unknown operation")

    monkeypatch.setattr(session, "mv", unknown)
    with pytest.raises(ConnectionError):
        await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    batch = refresh.service.records[-1]
    check = await refresh.unlock()
    observed = await refresh.service.reconcile(batch["id"], recheck=check)
    assert observed["items"][0]["status"] == "unknown"
    assert await workspace_bytes(refresh) == b"before\n"
    with pytest.raises(InputRefreshError, match="cannot be replayed"):
        await refresh.service.apply(batch["id"], recheck=check)


@pytest.mark.asyncio
async def test_item_n_failure_preserves_prior_applied_baseline(refresh, monkeypatch):
    (refresh.binding.origin / "sample.txt").write_text("first")
    (refresh.binding.origin / "second.txt").write_text("second")
    session = await refresh.files.workspace.start()
    original = session.mv
    count = 0

    async def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("second write failed")
        return await original(*args, **kwargs)

    monkeypatch.setattr(session, "mv", fail_second)
    with pytest.raises(OSError, match="second"):
        await refresh.service.refresh(["sample.txt", "second.txt"], recheck=refresh.ticket())
    saved = json.loads(refresh.path.read_text())
    items = saved["content"]["refreshes"][-1]["items"]
    assert [item["status"] for item in items] == ["applied", "unknown"]
    assert saved["imported"]["repo/sample.txt"]["sha256"] == hashlib.sha256(b"first").hexdigest()
    assert await workspace_bytes(refresh) == b"first"
    assert await workspace_bytes(refresh, "repo/second.txt") is None


@pytest.mark.asyncio
async def test_new_host_change_after_frozen_candidate_preserves_workspace(refresh):
    source = refresh.binding.origin / "sample.txt"
    source.write_text("first")
    original = refresh.service.persist
    changed = False

    async def mutate_after_stage():
        nonlocal changed
        await original()
        if not changed and list(refresh.service.data_root.glob("candidates/*/*")):
            changed = True
            source.write_text("second")

    refresh.service.persist = mutate_after_stage
    result = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert result["items"][0]["status"] == "conflict"
    assert await workspace_bytes(refresh) == b"before\n"
    assert source.read_text() == "second"


@pytest.mark.asyncio
async def test_old_snapshot_baseline_mismatch_refuses_refresh(refresh):
    refresh.files.content.reconciliation_required = True
    with pytest.raises(ValueError, match="reconciliation-required"):
        await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert refresh.service.records == []


@pytest.mark.asyncio
async def test_intent_and_budget_are_durable_before_actual_replace(refresh, monkeypatch):
    (refresh.binding.origin / "sample.txt").write_bytes(b"incoming")
    session = await refresh.files.workspace.start()
    original = session.mv
    previous = refresh.budget.bytes

    async def observe_intent(*args, **kwargs):
        state = json.loads(refresh.path.read_text())
        item = state["content"]["refreshes"][-1]["items"][0]
        assert item["status"] == "intent"
        assert (
            state["imported"]["repo/sample.txt"]["sha256"]
            == hashlib.sha256(b"before\n").hexdigest()
        )
        assert state["input_summary"]["bytes"] == previous + len(b"incoming")
        return await original(*args, **kwargs)

    monkeypatch.setattr(session, "mv", observe_intent)
    await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())


@pytest.mark.asyncio
async def test_completion_persistence_failure_keeps_known_usage_and_reconciles_once(refresh):
    (refresh.binding.origin / "sample.txt").write_bytes(b"incoming")
    original = refresh.service.persist
    failed = False

    async def fail_completion_once():
        nonlocal failed
        if not failed and any(
            item["status"] == "applied"
            for batch in refresh.service.records
            for item in batch["items"]
        ):
            failed = True
            raise OSError("synthetic completion persistence failure")
        await original()

    refresh.service.persist = fail_completion_once
    with pytest.raises(OSError, match="completion persistence"):
        await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert refresh.budget.known
    assert await workspace_bytes(refresh) == b"incoming"
    batch = refresh.service.records[-1]
    assert batch["items"][0]["status"] == "unknown"
    revision, usage = refresh.files.content.revision, refresh.budget.summary()
    await refresh.service.reconcile(batch["id"], recheck=await refresh.unlock())
    assert refresh.files.content.revision == revision
    assert refresh.budget.summary() == usage
    assert (
        json.loads(refresh.path.read_text())["content"]["refreshes"][-1]["items"][0]["status"]
        == "applied"
    )


@pytest.mark.asyncio
async def test_explicit_continue_reuses_pending_candidate_and_reports_unprepared_paths(refresh):
    source = refresh.binding.origin
    (source / "sample.txt").write_bytes(b"first")
    (source / "second.txt").write_bytes(b"second")
    original = refresh.service.authorize_host

    async def deny_second(path):
        if path.name == "second.txt":
            raise PermissionError("second source was not authorized")
        await original(path)

    refresh.service.authorize_host = deny_second
    with pytest.raises(PermissionError, match="second source"):
        await refresh.service.refresh(["sample.txt", "second.txt"], recheck=refresh.ticket())
    batch = refresh.service.records[-1]
    assert batch["unprepared"] == ["repo/second.txt"]
    assert batch["items"][0]["status"] == "pending"
    before = refresh.budget.summary()
    applied = await refresh.service.apply(batch["id"], recheck=refresh.ticket())
    assert applied["items"][0]["status"] == "applied"
    assert applied["unprepared"] == ["repo/second.txt"]
    assert await workspace_bytes(refresh) == b"first"
    assert refresh.budget.summary() == before


@pytest.mark.asyncio
async def test_sealing_ticket_preserves_absolute_deadline_and_blocks_model_admission(refresh):
    (refresh.binding.origin / "sample.txt").write_bytes(b"sealing update")
    owner = refresh.owner
    expiry, identity = owner.absolute_expires_at, owner.identity
    observed = []

    async def quiesce():
        epoch = owner.epoch
        assert owner.phase == Phase.SEALING
        assert not owner.model_allowed
        result = await refresh.service.refresh(
            ["sample.txt"], recheck=lambda: owner._require_sealing(epoch)
        )
        observed.append(result["items"][0]["status"])

    async def done(*args):
        pass

    await owner.rebind_authority(
        owner.plan,
        quiesce=quiesce,
        apply_limits=done,
        start_consumers=done,
        validate_source=lambda: None,
    )
    assert observed == ["applied"]
    assert owner.absolute_expires_at == expiry
    assert owner.identity == identity and owner.phase == Phase.RUN
    assert await workspace_bytes(refresh) == b"sealing update"


@pytest.mark.asyncio
async def test_fifo_source_cannot_block_or_enter_the_workspace(refresh):
    os.mkfifo(refresh.binding.origin / "pipe")
    async with asyncio.timeout(2):
        with pytest.raises(InputRefreshError, match="regular host file"):
            await refresh.service.refresh(["pipe"], recheck=refresh.ticket())
    assert not list(refresh.service.data_root.glob("candidates/*/*"))


@pytest.mark.asyncio
async def test_refresh_checkpoint_restores_workspace_without_rewriting_host(refresh):
    source = refresh.binding.origin / "sample.txt"
    source.write_bytes(b"incoming")
    batch = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    assert batch["checkpoint"] == 1
    assert await refresh.files.rewind(0) == ["repo/sample.txt"]
    assert await workspace_bytes(refresh) == b"before\n"
    assert source.read_bytes() == b"incoming"


@pytest.mark.asyncio
async def test_interrupted_private_candidate_is_classified_without_workspace_replay(refresh):
    source = refresh.binding.origin
    (source / "sample.txt").write_bytes(b"first")
    (source / "second.txt").write_bytes(b"second")
    original = refresh.service.authorize_host

    async def stop_preparation(path):
        if path.name == "second.txt":
            raise PermissionError("stop after first candidate")
        await original(path)

    refresh.service.authorize_host = stop_preparation
    with pytest.raises(PermissionError):
        await refresh.service.refresh(["sample.txt", "second.txt"], recheck=refresh.ticket())
    batch = refresh.service.records[-1]
    refresh.service._candidate(batch["items"][0]).write_bytes(b"partial")
    result = await refresh.service.reconcile(batch["id"], recheck=refresh.ticket())
    assert result["items"][0]["status"] == "failed"
    assert result["unprepared"] == ["repo/second.txt"]
    assert await workspace_bytes(refresh) == b"before\n"


@pytest.mark.asyncio
async def test_new_directory_tree_and_empty_directories_reach_real_workspace(refresh):
    root = refresh.binding.origin / "new"
    (root / "empty").mkdir(parents=True)
    (root / "nested").mkdir()
    (root / "nested/value.bin").write_bytes(b"directory\x00\xff")
    before = refresh.budget.summary()
    batch = await refresh.service.refresh(["new"], recheck=refresh.ticket())
    assert all(item["status"] == "applied" for item in batch["items"])
    session = await refresh.files.workspace.start()
    assert (await session.exec("test", "-d", Path("repo/new/empty"), shell=False)).ok()
    assert await workspace_bytes(refresh, "repo/new/nested/value.bin") == b"directory\x00\xff"
    assert refresh.budget.entries == before["entries"] + 4
    assert refresh.budget.files == before["files"] + 1
    assert refresh.budget.bytes == before["bytes"] + len(b"directory\x00\xff")
    assert refresh.files.content.exports == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refresh", [{"directories": ["old/empty"], "files": {"old/value": b"baseline"}}], indirect=True
)
async def test_directory_delete_preserves_workspace_additions_and_modifications(refresh):
    import shutil

    shutil.rmtree(refresh.binding.origin / "old")
    session = await refresh.files.workspace.start()
    await session.write(Path("repo/old/value"), io.BytesIO(b"workspace work"))
    await session.write(Path("repo/old/added"), io.BytesIO(b"new workspace file"))
    batch = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    states = {item["path"]: item["status"] for item in batch["items"]}
    assert states["repo/old"] == "conflict"
    assert states["repo/old/value"] == "conflict"
    assert states["repo/old/added"] == "kept"
    assert states["repo/old/empty"] == "applied"
    assert await workspace_bytes(refresh, "repo/old/value") == b"workspace work"
    assert await workspace_bytes(refresh, "repo/old/added") == b"new workspace file"
    assert not (await session.exec("test", "-e", Path("repo/old/empty"), shell=False)).ok()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refresh", [{"directories": ["old/empty"], "files": {"old/value": b"baseline"}}], indirect=True
)
async def test_unchanged_directory_is_removed_bottom_up_without_recursive_rm(refresh):
    import shutil

    shutil.rmtree(refresh.binding.origin / "old")
    batch = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    assert all(item["status"] == "applied" for item in batch["items"])
    session = await refresh.files.workspace.start()
    assert not (await session.exec("test", "-e", Path("repo/old"), shell=False)).ok()
    assert refresh.files.prepared.imported["repo/old/value"].sha256 is None
    assert any(
        state["content"]["refreshes"][-1]["items"]
        and state["content"]["refreshes"][-1]["items"][0]["status"] == "intent"
        for state in refresh.states
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("host_changed", [False, True])
@pytest.mark.parametrize("refresh", [{"files": {"old/value": b"baseline"}}], indirect=True)
async def test_workspace_directory_deletion_is_not_resurrected_by_host_children(
    refresh, host_changed
):
    session = await refresh.files.workspace.start()
    await session.rm(Path("repo/old"), recursive=True)
    if host_changed:
        (refresh.binding.origin / "old/new").write_bytes(b"new host content")
    before = refresh.budget.summary()
    batch = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    assert len(batch["items"]) == 1
    assert batch["items"][0]["status"] == ("conflict" if host_changed else "kept")
    assert not (await session.exec("test", "-e", Path("repo/old"), shell=False)).ok()
    assert refresh.budget.summary() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [{"directories": ["old"]}], indirect=True)
async def test_empty_directory_deletion_and_recreation_use_recorded_history(refresh):
    source = refresh.binding.origin / "old"
    source.rmdir()
    first = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    assert first["items"][0]["status"] == "applied"
    source.mkdir()
    source.chmod(0o700)
    second = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    (item,) = second["items"]
    assert item["baseline"]["sha256"] is None and item["baseline"]["mode"] is None
    assert item["status"] == "applied"
    assert item["materialized_mode"] == 0o700
    saved = json.loads(refresh.path.read_text())["content"]
    loaded = ContentLedger(refresh.files.prepared, owner=refresh.files.content.owner, state=saved)
    assert loaded.refreshes == refresh.files.content.refreshes


@pytest.mark.asyncio
async def test_file_to_directory_conflict_preserves_original_workspace_file(refresh):
    source = refresh.binding.origin / "sample.txt"
    source.unlink()
    source.mkdir()
    (source / "new-child").write_text("host directory content")
    batch = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    (item,) = batch["items"]
    assert item["status"] == "conflict"
    assert item["host"]["kind"] == "directory"
    assert item["trees_complete"] is False
    assert await workspace_bytes(refresh) == b"before\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [{"files": {"old/value": b"baseline"}}], indirect=True)
async def test_directory_to_file_conflict_keeps_workspace_tree_and_host_candidate(refresh):
    import shutil

    source = refresh.binding.origin / "old"
    shutil.rmtree(source)
    source.write_bytes(b"host file instead")
    batch = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    (item,) = batch["items"]
    assert item["status"] == "conflict"
    assert refresh.service._candidate(item).read_bytes() == b"host file instead"
    assert await workspace_bytes(refresh, "repo/old/value") == b"baseline"


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [{"directories": ["old"]}], indirect=True)
async def test_workspace_excluded_content_blocks_directory_removal(refresh):
    source = refresh.binding.origin / "old"
    source.rmdir()
    session = await refresh.files.workspace.start()
    await session.write(Path("repo/old/.env"), io.BytesIO(b"workspace private value"))
    batch = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    (item,) = batch["items"]
    assert item["status"] == "conflict"
    assert await workspace_bytes(refresh, "repo/old/.env") == b"workspace private value"


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [{"directories": ["old"]}], indirect=True)
async def test_missing_directory_history_is_not_rebuilt_from_current_host(refresh):
    refresh.files.prepared.manifest.entries = {}
    (refresh.binding.origin / "old").rmdir()
    batch = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    assert batch["items"][0]["status"] == "conflict"
    assert batch["items"][0]["baseline"]["kind"] == "unknown"
    session = await refresh.files.workspace.start()
    assert (await session.exec("test", "-d", Path("repo/old"), shell=False)).ok()


@pytest.mark.asyncio
async def test_directory_enumeration_is_bounded_before_any_copy(refresh, monkeypatch):
    from koder_agent.harness.sandbox import input_refresh

    root = refresh.binding.origin / "new"
    root.mkdir()
    for index in range(5):
        (root / str(index)).write_text("new")
    before = refresh.budget.summary()
    monkeypatch.setattr(input_refresh, "MAX_REFRESH_FILES", 4)
    with pytest.raises(InputRefreshError, match="entry limit"):
        await refresh.service.refresh(["new"], recheck=refresh.ticket())
    session = await refresh.files.workspace.start()
    assert not (await session.exec("test", "-e", Path("repo/new"), shell=False)).ok()
    assert refresh.budget.summary() == before


@pytest.mark.asyncio
async def test_directory_scan_never_follows_new_host_symlink(refresh, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private").write_text("outside")
    root = refresh.binding.origin / "new"
    root.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PermissionError, match="symlink"):
        await refresh.service.refresh(["new"], recheck=refresh.ticket())
    assert refresh.service.records == []


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [{"directories": ["old"]}], indirect=True)
async def test_unknown_rmdir_is_observed_without_replaying(refresh, monkeypatch):
    source = refresh.binding.origin / "old"
    source.rmdir()
    session = await refresh.files.workspace.start()
    original = session.exec
    calls = []

    async def lose_response(*args, **kwargs):
        result = await original(*args, **kwargs)
        if args and args[0] == "/bin/rmdir":
            calls.append(args)
            raise ConnectionError("directory response lost")
        return result

    monkeypatch.setattr(session, "exec", lose_response)
    with pytest.raises(ConnectionError):
        await refresh.service.refresh(["old"], recheck=refresh.ticket())
    batch = refresh.service.records[-1]
    assert batch["items"][0]["status"] == "unknown"
    result = await refresh.service.reconcile(batch["id"], recheck=await refresh.unlock())
    assert result["items"][0]["status"] == "applied"
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refresh",
    [{"files": {"old/host.txt": b"before host", "old/workspace.txt": b"before workspace"}}],
    indirect=True,
)
async def test_existing_directory_merges_independent_file_changes(refresh):
    (refresh.binding.origin / "old/host.txt").write_bytes(b"host update")
    (refresh.binding.origin / "old/new.txt").write_bytes(b"new host file")
    session = await refresh.files.workspace.start()
    await session.write(Path("repo/old/workspace.txt"), io.BytesIO(b"workspace update"))
    await session.write(Path("repo/old/local.txt"), io.BytesIO(b"workspace addition"))
    batch = await refresh.service.refresh(["old"], recheck=refresh.ticket())
    states = {item["path"]: item["status"] for item in batch["items"]}
    assert states["repo/old"] == "unchanged"
    assert states["repo/old/host.txt"] == states["repo/old/new.txt"] == "applied"
    assert states["repo/old/workspace.txt"] == states["repo/old/local.txt"] == "kept"
    assert await workspace_bytes(refresh, "repo/old/host.txt") == b"host update"
    assert await workspace_bytes(refresh, "repo/old/workspace.txt") == b"workspace update"
    assert (refresh.binding.origin / "old/workspace.txt").read_bytes() == b"before workspace"


@pytest.mark.asyncio
async def test_partial_directory_creation_keeps_receipts_and_never_replays_unknown(
    refresh, monkeypatch
):
    source = refresh.binding.origin / "new"
    (source / "a").mkdir(parents=True)
    (source / "b").mkdir()
    session = await refresh.files.workspace.start()
    original = session.mkdir
    calls = []

    async def lose_response(path, **kwargs):
        await original(path, **kwargs)
        calls.append(str(path))
        if str(path) == "repo/new/b":
            raise ConnectionError("mkdir response lost")

    monkeypatch.setattr(session, "mkdir", lose_response)
    with pytest.raises(ConnectionError):
        await refresh.service.refresh(["new"], recheck=refresh.ticket())
    batch = refresh.service.records[-1]
    assert [item["status"] for item in batch["items"]] == ["applied", "applied", "unknown"]
    usage = refresh.budget.summary()
    check = await refresh.unlock()
    with pytest.raises(InputRefreshError, match="cannot be replayed"):
        await refresh.service.apply(batch["id"], recheck=check)
    reconciled = await refresh.service.reconcile(batch["id"], recheck=check)
    assert all(item["status"] == "applied" for item in reconciled["items"])
    assert calls == ["repo/new", "repo/new/a", "repo/new/b"]
    assert refresh.budget.summary() == usage


@pytest.mark.asyncio
async def test_directory_listing_preserves_unicode_and_newline_names(refresh):
    source = refresh.binding.origin / "new"
    source.mkdir()
    name = "汉字\nvalue.bin"
    (source / name).write_bytes(b"name test")
    batch = await refresh.service.refresh(["new"], recheck=refresh.ticket())
    assert {item["path"] for item in batch["items"]} == {"repo/new", "repo/new/" + name}
    assert await workspace_bytes(refresh, "repo/new/" + name) == b"name test"


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [{"directories": ["old"]}], indirect=True)
async def test_workspace_directory_enumeration_stops_at_source_entry_limit(refresh, monkeypatch):
    from koder_agent.harness.sandbox import input_refresh

    session = await refresh.files.workspace.start()
    for index in range(5):
        await session.write(Path(f"repo/old/{index}"), io.BytesIO(b"workspace work"))
    before = refresh.budget.summary()
    monkeypatch.setattr(input_refresh, "MAX_REFRESH_FILES", 4)
    with pytest.raises(InputRefreshError, match="entry or name limit"):
        await refresh.service.refresh(["old"], recheck=refresh.ticket())
    assert refresh.service.records == []
    assert refresh.budget.summary() == before
    assert await workspace_bytes(refresh, "repo/old/4") == b"workspace work"


@pytest.mark.asyncio
async def test_refresh_receipts_reload_through_real_content_ledger(refresh):
    (refresh.binding.origin / "sample.txt").write_text("ledger round trip")
    result = await refresh.service.refresh(["sample.txt"], recheck=refresh.ticket())
    state = json.loads(refresh.path.read_text())["content"]
    ledger = ContentLedger(refresh.files.prepared, owner=refresh.files.content.owner, state=state)
    assert ledger.refreshes == [result]
    assert ledger.state()["refreshes"] == state["refreshes"]
    bad = deepcopy(state)
    bad["refreshes"][0]["items"][0]["path"] = "../escape"
    with pytest.raises(ValueError):
        ContentLedger(refresh.files.prepared, owner=refresh.files.content.owner, state=bad)
