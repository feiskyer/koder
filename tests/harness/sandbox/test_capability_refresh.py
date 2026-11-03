"""Package refresh exercises the production package writer and real Unix SDK files."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from copy import deepcopy
from pathlib import Path

import pytest
import pytest_asyncio
from agents.sandbox.entries import Dir

from koder_agent.harness.sandbox.capability_refresh import CapabilityRefresh
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.input_refresh import InputRefreshError
from koder_agent.harness.sandbox.profile import write_json
from tests.harness.sandbox.test_capabilities import local_skill, runtime_for
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def package_refresh(refresh, request):
    options = getattr(request, "param", {})
    entry = local_skill(
        refresh.binding.origin / "capability-library", flat=options.get("flat", False)
    )
    (entry.package / "value.bin").write_bytes(b"before")
    (entry.package / "empty").mkdir()
    if options.get("source_alias"):
        alias = refresh.binding.origin / "source-alias"
        if options["source_alias"] == "parent":
            alias.symlink_to(entry.package.parent, target_is_directory=True)
            entry.package = alias / entry.package.name
        else:
            alias.symlink_to(entry.package, target_is_directory=True)
            entry.package = alias
        entry.definition = entry.package / entry.definition.name
    runtime = runtime_for(
        refresh.binding,
        capabilities={"tools": {"skillSource": "package-skill", **options.get("declaration", {})}},
        local={"package-skill": entry},
    )
    runtime.control = refresh.owner
    packages = runtime.capability_packages
    await packages.configure({}, budget=refresh.budget)
    session = await refresh.files.workspace.start()
    await packages.bind(session)
    await packages.seal_preparation()
    path = refresh.path.with_name("package-refresh-state.json")

    async def persist():
        write_json(
            path,
            {
                "content": refresh.files.content.state(),
                "packages": packages.saved_state(),
                "input_summary": refresh.budget.summary(),
            },
        )

    async def authorize_package(tool, args):
        # This is the trusted control-plane callback, not a model write grant.
        target = args.get("path") or args.get("_sandbox_path")
        assert Path(target).is_relative_to(packages.packages["tools"].root)

    service = CapabilityRefresh(
        packages=packages,
        files=refresh.files,
        owner=refresh.owner,
        data_root=refresh.service.data_root / "packages",
        authorize_host=runtime._read_source,
        authorize_workspace=authorize_package,
        authorize_transfer=refresh.service.authorize_transfer,
        persist=persist,
    )
    refresh.service, refresh.packages, refresh.entry, refresh.path = service, packages, entry, path
    refresh.session = session
    refresh.package = packages.packages["tools"]
    refresh.workspace_path = Path(refresh.package.root)
    try:
        yield refresh
    finally:
        packages.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "package_refresh", [{"source_alias": "parent"}, {"source_alias": "root"}], indirect=True
)
async def test_initial_source_alias_is_pinned_before_refresh(package_refresh):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"from original resolved source")
    batch = await test.service.refresh(["tools"], recheck=test.ticket())
    assert (
        next(item for item in batch["items"] if item["relative"] == "value.bin")["status"]
        == "applied"
    )
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"from original resolved source"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [{"source_alias": "root"}], indirect=True)
async def test_retargeted_source_alias_cannot_replace_the_bound_package(package_refresh):
    test = package_refresh
    other = test.binding.origin / "other-source"
    other.mkdir()
    (other / "value.bin").write_bytes(b"unapproved replacement source")
    test.entry.package.unlink()
    test.entry.package.symlink_to(other, target_is_directory=True)
    before = test.budget.summary()
    batch = await test.service.refresh(["tools"], recheck=test.ticket())
    assert batch["packages"]["tools"]["status"] == "requires_setup"
    assert batch["items"] == [] and test.budget.summary() == before
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"before"
    )


async def write_workspace(test, name, data):
    path = test.workspace_path / name
    if data is None:
        await test.session.rm(path)
    else:
        await test.session.exec("chmod", "u+w", path, shell=False)
        await test.session.write(path, io.BytesIO(data))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host,workspace,status,expected,baseline",
    [
        (b"host", b"before", "applied", b"host", b"host"),
        (b"before", b"agent", "kept", b"agent", b"before"),
        (b"same", b"same", "applied", b"same", b"same"),
        (b"host", b"agent", "conflict", b"agent", b"before"),
        (None, b"before", "applied", None, None),
        (None, b"agent", "conflict", b"agent", b"before"),
        (b"host", None, "conflict", None, b"before"),
        (b"\x00\xff", b"before", "applied", b"\x00\xff", b"\x00\xff"),
    ],
)
async def test_package_three_way_and_restore_manifest(
    package_refresh, host, workspace, status, expected, baseline
):
    test = package_refresh
    source = test.entry.package / "value.bin"
    if host is None:
        source.unlink()
    else:
        source.write_bytes(host)
    if workspace != b"before":
        await write_workspace(test, "value.bin", workspace)
    batch = await test.service.refresh(["tools"], recheck=test.ticket())
    item = next(item for item in batch["items"] if item["relative"] == "value.bin")
    assert item["status"] == status
    value = test.package.record["files"].get("value.bin")
    assert (value["sha256"] if value else None) == (
        hashlib.sha256(baseline).hexdigest() if baseline is not None else None
    )
    actual = test.package.record["workspace_files"].get("value.bin")
    assert (actual["sha256"] if actual else None) == (
        hashlib.sha256(expected).hexdigest() if expected is not None else None
    )
    await test.packages._verify(test.package)
    if item["candidate"] is not None:
        assert test.service._candidate(item).read_bytes() == host
    state = json.loads(test.path.read_text())
    restored = ContentLedger(
        test.files.prepared, owner=test.files.content.owner, state=state["content"]
    )
    assert restored.package_refreshes == test.files.content.package_refreshes
    assert state["input_summary"] == test.budget.summary()
    assert not any(
        path.startswith(".koder/capabilities") for path in test.files.prepared.source_roots
    )
    recovery = {
        "content": {"packages": state["packages"]},
        "control": {"identity": {"generation": test.owner.identity.generation}},
    }
    runtime = runtime_for(
        test.binding,
        capabilities={"tools": {"skillSource": "package-skill"}},
        local={"package-skill": test.entry},
        generation="restored",
        recovery=recovery,
    )
    try:
        await runtime.capability_packages.configure({}, restoring=True)
        await runtime.capability_packages.bind(test.session)
        assert (
            runtime.capability_packages.packages["tools"].record["revision"]
            == test.package.record["revision"]
        )
    finally:
        runtime.capability_packages.cleanup()


@pytest.mark.asyncio
async def test_directory_add_delete_and_repeat_candidate_budget(package_refresh):
    test = package_refresh
    (test.entry.package / "new").mkdir()
    (test.entry.package / "new" / "binary").write_bytes(b"\x00new")
    (test.entry.package / "empty").rmdir()
    await write_workspace(test, "value.bin", b"agent")
    (test.entry.package / "value.bin").write_bytes(b"host-conflict")
    first = await test.service.refresh(["tools"], recheck=test.ticket())
    assert "new" in test.package.record["directories"]
    assert "empty" not in test.package.record["directories"]
    assert (
        await test.session.read_bounded(test.workspace_path / "new" / "binary", max_bytes=100)
        == b"\x00new"
    )
    before = test.budget.summary()
    second = await test.service.refresh(["tools"], recheck=test.ticket())
    assert before == test.budget.summary()
    conflict = next(item for item in second["items"] if item["relative"] == "value.bin")
    assert conflict["candidate"].startswith(first["id"])
    await test.packages._verify(test.package)


@pytest.mark.asyncio
async def test_missing_source_root_deletes_only_unchanged_work_and_restores_tombstone(
    package_refresh,
    monkeypatch,
):
    test = package_refresh
    shutil.rmtree(test.entry.package)
    original = test.session.exec

    async def lose_root_confirmation(*args, **kwargs):
        result = await original(*args, **kwargs)
        if args[0] == "/bin/rmdir" and str(args[-1]) == str(test.workspace_path):
            raise TimeoutError("root removal confirmation lost")
        return result

    with monkeypatch.context() as pending:
        pending.setattr(test.session, "exec", lose_root_confirmation)
        with pytest.raises(TimeoutError, match="root removal confirmation"):
            await test.service.refresh(["tools"], recheck=test.ticket())
    batch = test.service.records[-1]
    assert any(item["relative"] == "." and item["status"] == "unknown" for item in batch["items"])
    await test.packages._verify(test.package)
    budget = test.budget.summary()
    await test.service.reconcile(batch["id"], recheck=await test.unlock())
    assert test.budget.summary() == budget
    assert all(item["status"] == "applied" for item in batch["items"])
    assert test.package.record["workspace_files"] == {}
    assert test.package.record["workspace_directories"] == {}
    await test.packages._verify(test.package)
    saved = test.packages.saved_state()
    restored = runtime_for(
        test.binding,
        capabilities={"tools": {"skillSource": "package-skill"}},
        local={"package-skill": test.entry},
        generation="restored",
        recovery={
            "content": {"packages": saved},
            "control": {
                "identity": {
                    "generation": test.owner.identity.generation,
                }
            },
        },
    )
    try:
        await restored.capability_packages.configure({}, restoring=True)
        await restored.capability_packages.bind(test.session)
        with pytest.raises(ValueError, match="root is missing"):
            await restored.capability_packages.path_for("tools")
        await restored.skills.bind(test.session)
        assert "package-skill" not in restored.skills.catalog
    finally:
        restored.capability_packages.cleanup()


@pytest.mark.asyncio
async def test_missing_workspace_root_keeps_deletion_until_source_changes(package_refresh):
    test = package_refresh
    await test.session.rm(test.workspace_path, recursive=True)
    batch = await test.service.refresh(["tools"], recheck=test.ticket())
    assert all(item["status"] == "kept" for item in batch["items"])
    await test.packages._verify(test.package)
    with pytest.raises(ValueError, match="root is missing"):
        await test.packages.path_for("tools")


@pytest.mark.asyncio
async def test_unknown_root_creation_restores_recorded_after_state(package_refresh, monkeypatch):
    test = package_refresh
    shutil.rmtree(test.entry.package)
    await test.service.refresh(["tools"], recheck=test.ticket())
    test.entry.package.mkdir()
    original = Dir.apply

    async def lose_confirmation(directory, session, path, **kwargs):
        await original(directory, session, path, **kwargs)
        if path == test.workspace_path:
            raise TimeoutError("root creation confirmation lost")

    with monkeypatch.context() as pending:
        pending.setattr(Dir, "apply", lose_confirmation)
        with pytest.raises(TimeoutError, match="root creation confirmation"):
            await test.service.refresh(["tools"], recheck=test.ticket())
    restored = runtime_for(
        test.binding,
        capabilities={"tools": {"skillSource": "package-skill"}},
        local={"package-skill": test.entry},
        generation="restored",
        recovery={
            "content": {"packages": test.packages.saved_state()},
            "control": {"identity": {"generation": test.owner.identity.generation}},
        },
    )
    try:
        await restored.capability_packages.configure({}, restoring=True)
        await restored.capability_packages.bind(test.session)
        assert restored.capability_packages.packages["tools"].record["refresh_intents"]
    finally:
        restored.capability_packages.cleanup()
    batch = test.service.records[-1]
    await test.service.reconcile(batch["id"], recheck=await test.unlock())
    assert not test.package.record["refresh_intents"]
    assert await test.packages.path_for("tools") == str(
        Path(test.session.state.manifest.root) / test.workspace_path
    )


@pytest.mark.asyncio
async def test_root_type_conflict_preserves_work_then_accepts_matching_resolution(package_refresh):
    test = package_refresh
    await write_workspace(test, "value.bin", b"workspace work")
    shutil.rmtree(test.entry.package)
    test.entry.package.write_bytes(b"replacement file")
    batch = await test.service.refresh(["tools"], recheck=test.ticket())
    assert all(item["status"] == "conflict" for item in batch["items"])
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"workspace work"
    )
    await test.session.rm(test.workspace_path, recursive=True)
    await test.session.write(test.workspace_path, io.BytesIO(b"replacement file"))
    batch = await test.service.refresh(["tools"], recheck=test.ticket())
    assert all(item["status"] == "applied" for item in batch["items"])
    await test.packages._verify(test.package)
    with pytest.raises(ValueError, match="not a directory"):
        await test.packages.path_for("tools")


@pytest.mark.asyncio
async def test_prepared_outputs_keep_source_and_durable_candidate(package_refresh):
    test = package_refresh
    await test.session.mkdir(test.workspace_path / "deps")
    await test.session.write(test.workspace_path / "deps" / "installed", io.BytesIO(b"installed"))
    await test.packages.seal_preparation()
    old = deepcopy(test.package.record)
    (test.entry.package / "value.bin").write_bytes(b"new-build-source")
    result = await test.service.refresh(["tools"], recheck=test.ticket())
    assert result["packages"]["tools"]["status"] == "requires_setup"
    assert test.package.record["revision"] == old["revision"]
    assert test.package.record["preparation_revision"] == old["preparation_revision"]
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"before"
    )
    candidate = next(item for item in result["items"] if item["relative"] == "value.bin")
    assert test.service._candidate(candidate).read_bytes() == b"new-build-source"
    before = test.budget.summary()
    await test.service.apply(result["id"], recheck=test.ticket())
    assert test.budget.summary() == before


@pytest.mark.asyncio
async def test_unknown_publish_reconciles_without_replay(package_refresh, monkeypatch):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"new-source")
    original = test.service._publish

    async def unconfirmed(*args, **kwargs):
        await original(*args, **kwargs)
        raise TimeoutError("after rename")

    monkeypatch.setattr(test.service, "_publish", unconfirmed)
    with pytest.raises(TimeoutError, match="after rename"):
        await test.service.refresh(["tools"], recheck=test.ticket())
    batch = test.service.records[-1]
    assert any(item["status"] == "unknown" for item in batch["items"])
    assert test.package.record["refresh_intents"]
    await test.packages._verify(test.package)
    saved = test.packages.saved_state()
    runtime = runtime_for(
        test.binding,
        capabilities={"tools": {"skillSource": "package-skill"}},
        local={"package-skill": test.entry},
        generation="second",
        recovery={
            "content": {"packages": saved},
            "control": {"identity": {"generation": test.owner.identity.generation}},
        },
    )
    await runtime.capability_packages.configure({}, restoring=True)
    await runtime.capability_packages.bind(test.session)
    await runtime.capability_packages.seal_preparation()
    assert runtime.capability_packages.packages["tools"].record["refresh_intents"]
    before = test.budget.summary()
    ticket = await test.unlock()
    with pytest.raises(InputRefreshError, match="cannot be replayed"):
        await test.service.apply(batch["id"], recheck=ticket)
    reconciled = await test.service.reconcile(batch["id"], recheck=ticket)
    assert not test.package.record["refresh_intents"]
    assert not any(item["status"] == "unknown" for item in reconciled["items"])
    assert test.budget.summary() == before


@pytest.mark.asyncio
async def test_continue_uses_frozen_candidates_once(package_refresh, monkeypatch):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"new")
    original = test.service._apply

    async def pause(*_args):
        raise asyncio.CancelledError

    import asyncio

    monkeypatch.setattr(test.service, "_apply", pause)
    with pytest.raises(asyncio.CancelledError):
        await test.service.refresh(["tools"], recheck=test.ticket())
    before = test.budget.summary()
    batch = test.service.records[-1]
    monkeypatch.setattr(test.service, "_apply", original)
    await test.service.apply(batch["id"], recheck=test.ticket())
    assert test.budget.summary() == before
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100) == b"new"
    )


@pytest.mark.asyncio
async def test_unknown_preimage_is_retained_and_not_replayed(package_refresh, monkeypatch):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"new")

    async def pause(*_args):
        raise TimeoutError("before rename")

    monkeypatch.setattr(test.service, "_publish", pause)
    with pytest.raises(TimeoutError):
        await test.service.refresh(["tools"], recheck=test.ticket())
    await test.packages._verify(test.package)
    batch = test.service.records[-1]
    ticket = await test.unlock()
    await test.service.reconcile(batch["id"], recheck=ticket)
    assert any(item["status"] == "unknown" for item in batch["items"])
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"before"
    )
    await write_workspace(test, "value.bin", b"unrecorded")
    with pytest.raises(ValueError, match="both recorded versions"):
        await test.packages._verify(test.package)


@pytest.mark.asyncio
async def test_mode_refresh_preserves_workspace_rw_bits(package_refresh):
    test = package_refresh
    await test.session.exec("chmod", "664", test.workspace_path / "value.bin", shell=False)
    (test.entry.package / "value.bin").write_bytes(b"new")
    await test.service.refresh(["tools"], recheck=test.ticket())
    assert test.package.record["files"]["value.bin"]["materialized_mode"] == 0o664
    (test.entry.package / "value.bin").chmod(0o755)
    await test.service.refresh(["tools"], recheck=test.ticket())
    assert test.package.record["files"]["value.bin"]["materialized_mode"] == 0o775
    (test.entry.package / "empty").chmod(0o700)
    await test.service.refresh(["tools"], recheck=test.ticket())
    assert test.package.record["directories"]["empty"]["materialized_mode"] == 0o744
    await test.packages._verify(test.package)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "package_refresh", [{"flat": True, "declaration": {"resources": ["value.bin"]}}], indirect=True
)
async def test_flat_resources_do_not_expand_and_definition_alias_updates(package_refresh):
    test = package_refresh
    (test.entry.package / "unselected-secret").write_bytes(b"private")
    test.entry.definition.write_text(
        test.entry.definition.read_text().replace("Version one", "Version two")
    )
    batch = await test.service.refresh(["tools"], recheck=test.ticket())
    assert {item["relative"] for item in batch["items"]} == {
        ".",
        "value.bin",
        "package.md",
        "SKILL.md",
    }
    assert b"Version two" in await test.session.read_bounded(
        test.workspace_path / "SKILL.md", max_bytes=1024
    )
    await test.packages._verify(test.package)


@pytest.mark.asyncio
async def test_source_symlink_cannot_escape_and_changed_binding_requires_setup(package_refresh):
    from dataclasses import replace

    test = package_refresh
    source = test.entry.package / "value.bin"
    source.unlink()
    source.symlink_to(test.binding.origin / "sample.txt")
    with pytest.raises(InputRefreshError, match="source link"):
        await test.service.refresh(["tools"], recheck=test.ticket())
    test.package.declaration = replace(test.package.declaration, resources=("SKILL.md",))
    result = await test.service.refresh(["tools"], recheck=test.ticket())
    assert result["packages"]["tools"]["reason"] == "source_binding_changed_requires_NEXT03"
    assert not result["items"]


@pytest.mark.asyncio
async def test_directory_conflict_keeps_complete_host_candidate_tree(package_refresh):
    test = package_refresh
    source = test.entry.package / "tree"
    source.mkdir()
    (source / "file").write_bytes(b"first")
    await test.service.refresh(["tools"], recheck=test.ticket())
    await test.session.rm(test.workspace_path / "tree", recursive=True)
    (source / "file").write_bytes(b"second")
    batch = await test.service.refresh(["tools"], recheck=test.ticket())
    file = next(item for item in batch["items"] if item["relative"] == "tree/file")
    assert file["status"] == "conflict"
    assert test.service._candidate(file).read_bytes() == b"second"
    assert "tree/file" not in test.package.record["workspace_files"]


@pytest.mark.asyncio
@pytest.mark.parametrize("becomes_directory", [False, True])
async def test_static_directory_local_file_binding_uses_same_package_writer(
    package_refresh, becomes_directory
):
    test = package_refresh
    source = test.binding.origin / "static-value"
    source.write_bytes(b"initial")
    runtime = runtime_for(
        test.binding, capabilities={"static": {"manifestTarget": "inputs/static"}}
    )
    packages = runtime.capability_packages
    await packages.configure(
        {
            "entries": {
                "inputs/static": {
                    "type": "dir",
                    "children": {
                        "value": {"type": "local_file", "src": str(source)},
                        "inline": {"type": "file", "content": b"constant"},
                    },
                }
            }
        },
        budget=test.budget,
    )
    try:
        await packages.bind(test.session)
        test.service.packages = packages
        package = packages.packages["static"]

        async def authorize(tool, args):
            assert Path(args.get("path") or args.get("_sandbox_path")).is_relative_to(package.root)

        test.service.authorize_workspace = authorize
        if becomes_directory:
            source.unlink()
            source.mkdir()
            child = source / "not-authorized-by-file-binding"
            child.write_bytes(b"private directory child")
            read_paths = []
            read_source = test.service.authorize_host

            async def observe_read(path):
                read_paths.append(path)
                await read_source(path)

            test.service.authorize_host = observe_read
            before = test.budget.bytes
            result = await test.service.refresh(["static"], recheck=test.ticket())
            assert child not in read_paths
            assert test.budget.bytes == before
            assert (
                next(item for item in result["items"] if item["relative"] == "value")["status"]
                == "conflict"
            )
            assert (
                await test.session.read_bounded(Path(package.root) / "value", max_bytes=100)
                == b"initial"
            )
            return
        source.write_bytes(b"updated")
        result = await test.service.refresh(["static"], recheck=test.ticket())
        assert result["packages"]["static"]["status"] == "complete"
        assert (
            await test.session.read_bounded(Path(package.root) / "value", max_bytes=100)
            == b"updated"
        )
        await test.service.apply(result["id"], recheck=test.ticket())
        await packages._verify(package)
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_saved_budget_remains_charged_when_quiescence_expires(package_refresh):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"new")
    original = test.service.persist
    revoked = False

    async def persist():
        nonlocal revoked
        await original()
        if any(
            item["status"] == "staging" for batch in test.service.records for item in batch["items"]
        ):
            revoked = True

    def check():
        if revoked:
            raise PermissionError("ticket expired")

    test.service.persist = persist
    with pytest.raises(PermissionError, match="ticket expired"):
        await test.service.refresh(["tools"], recheck=check)
    state = json.loads(test.path.read_text())
    assert test.budget.summary() == state["input_summary"]
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"before"
    )
    test.service.persist = original
    batch = test.service.records[-1]
    await test.service.reconcile(batch["id"], recheck=test.ticket())
    before = test.budget.summary()
    await test.service.refresh(["tools"], recheck=test.ticket())
    assert test.budget.summary() == before
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100) == b"new"
    )


@pytest.mark.asyncio
async def test_failed_applied_persistence_keeps_intent_and_recovers(package_refresh):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"new")
    original = test.service.persist
    fail = True

    async def persist():
        nonlocal fail
        if fail and any(
            item["relative"] == "value.bin" and item["status"] == "applied"
            for batch in test.service.records
            for item in batch["items"]
        ):
            fail = False
            raise OSError("receipt disk failure")
        await original()

    test.service.persist = persist
    with pytest.raises(OSError, match="receipt disk failure"):
        await test.service.refresh(["tools"], recheck=test.ticket())
    assert test.package.record["refresh_intents"]
    await test.packages._verify(test.package)
    batch = test.service.records[-1]
    await test.service.reconcile(batch["id"], recheck=await test.unlock())
    assert not test.package.record["refresh_intents"]


@pytest.mark.asyncio
async def test_unknown_receipt_cannot_read_a_different_host_binding(package_refresh, monkeypatch):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"new")
    original = test.service._apply

    async def pause(*_args):
        raise TimeoutError("prepared")

    monkeypatch.setattr(test.service, "_apply", pause)
    with pytest.raises(TimeoutError):
        await test.service.refresh(["tools"], recheck=test.ticket())
    monkeypatch.setattr(test.service, "_apply", original)
    batch = test.service.records[-1]
    item = next(item for item in batch["items"] if item["relative"] == "value.bin")
    item["source"] = str(test.binding.origin / "sample.txt")
    with pytest.raises(PermissionError, match="source differs"):
        await test.service.apply(batch["id"], recheck=test.ticket())


@pytest.mark.asyncio
async def test_new_script_is_copied_without_running(package_refresh):
    test = package_refresh
    script = test.entry.package / "setup.sh"
    script.write_text("#!/bin/sh\ntouch unwanted-installation\n")
    script.chmod(0o755)
    await test.service.refresh(["tools"], recheck=test.ticket())
    assert (
        await test.session.exec("test", "!", "-e", Path("unwanted-installation"), shell=False)
    ).ok()
    assert test.package.record["files"]["setup.sh"]["source_mode"] == 0o755


@pytest.mark.asyncio
async def test_transfer_denial_preserves_workspace_and_budget(package_refresh):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"new")
    before = test.budget.summary()

    async def deny(_details):
        return False

    test.service.authorize_transfer = deny
    with pytest.raises(PermissionError, match="transfer was not authorized"):
        await test.service.refresh(["tools"], recheck=test.ticket())
    assert test.budget.summary() == before
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"before"
    )


@pytest.mark.asyncio
async def test_budget_denial_and_undeclared_binding_do_not_publish(package_refresh):
    test = package_refresh
    (test.entry.package / "value.bin").write_bytes(b"new")
    with pytest.raises(PermissionError, match="trusted execution plan"):
        await test.service.refresh(["undeclared"], recheck=test.ticket())
    from dataclasses import replace

    test.budget.limits = replace(test.budget.limits, max_bytes=test.budget.bytes)
    before = test.budget.summary()
    with pytest.raises(ValueError, match="byte or staging limit"):
        await test.service.refresh(["tools"], recheck=test.ticket())
    assert test.budget.summary() == before
    assert (
        await test.session.read_bounded(test.workspace_path / "value.bin", max_bytes=100)
        == b"before"
    )
