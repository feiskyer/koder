"""Real host freezing and accounting with only the Git transport substituted."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import shutil
import time
from pathlib import Path

import pytest
from agents.sandbox.entries import Dir, File
from agents.sandbox.types import Permissions

from koder_agent.harness.sandbox.capabilities import _source_revision
from tests.harness.sandbox.test_capabilities import DEFINITION, runtime_for
from tests.harness.sandbox.test_git_materialization import MANIFEST
from tests.harness.sandbox.test_sdk_binding import binding as binding


def source_tree(version):
    return Dir(
        children={
            "SKILL.md": File(content=DEFINITION.replace("Version one", version).encode()),
            "script.sh": File(
                content=f"#!/bin/sh\necho {version}\n".encode(),
                permissions=Permissions.from_mode(0o755),
            ),
            "unselected.bin": File(content=b"\x00\xff" + version.encode()),
            "nested": Dir(children={"info.txt": File(content=version.encode())}),
        }
    )


def active_state(packages):
    return copy.deepcopy(
        {
            "packages": {key: vars(value) for key, value in packages.packages.items()},
            "sources": {key: value.declaration.id for key, value in packages._git_sources.items()},
            "bindings": packages._git_bindings,
            "skills": {
                key: getattr(packages.runtime.skills, key)
                for key in ("catalog", "paths", "package_skills", "saved_policies")
            },
            "saved": packages.runtime.saved,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("with_views", [False, True])
async def test_git_candidate_freezes_full_canonical_bytes_once_without_replacing_active_state(
    binding, monkeypatch, with_views
):
    capabilities = (
        {
            "tools": {"manifestTarget": "source"},
            "selected": {"manifestTarget": "source", "resources": ["unselected.bin"]},
            "nested": {"manifestTarget": "source/nested"},
        }
        if with_views
        else {}
    )
    runtime = runtime_for(binding, capabilities=capabilities)
    packages = runtime.capability_packages
    await packages.configure(MANIFEST)
    calls = []

    async def fetch(*args, **limits):
        calls.append((args, limits))
        return source_tree("old" if len(calls) == 1 else "candidate"), str(len(calls)) * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    session = object()
    candidate_staging = None
    try:
        await packages.prepare_sources(session)
        active = active_state(packages)
        before = packages.budget.summary()
        canonical = packages.packages["git:source"]
        deadline = packages.budget.operation_deadline(initial=False)
        async with packages.budget.reserve(deadline):
            candidate = await packages.freeze_git_candidate(
                "git:source", session, deadline=deadline, recheck=lambda: None
            )
        assert not Path(candidate["staging"]).is_absolute()
        candidate_staging = runtime.data_root / candidate["staging"]
        record = candidate["record"]
        expected = {
            "SKILL.md": DEFINITION.replace("Version one", "candidate").encode(),
            "script.sh": b"#!/bin/sh\necho candidate\n",
            "unselected.bin": b"\x00\xffcandidate",
            "nested/info.txt": b"candidate",
        }
        assert {
            path.relative_to(candidate_staging).as_posix(): path.read_bytes()
            for path in candidate_staging.rglob("*")
            if path.is_file()
        } == expected
        assert set(record["files"]) == set(expected)
        for path, data in expected.items():
            assert record["files"][path]["sha256"] == hashlib.sha256(data).hexdigest()
            assert record["files"][path]["size"] == len(data)
        assert record["files"]["script.sh"]["source_mode"] == 0o755
        assert record["files"]["script.sh"]["materialized_mode"] == 0o555
        assert record["git_commit"] == "2" * 40
        assert record["revision"] == _source_revision(
            record["files"], record["directories"], record["git_commit"]
        )
        assert record["revision"] != canonical.record["revision"]
        assert record["binding_digest"] == canonical.binding_digest
        assert record["source_scope"] == "package-root"
        assert record["generation"] == "first"
        assert active_state(packages) == active
        assert (canonical.staging / "nested/info.txt").read_bytes() == b"old"
        assert calls[1][0] == (runtime, session, canonical.source)
        assert len(calls) == 2
        assert packages.budget.summary() == {
            **before,
            "bytes": before["bytes"] + sum(map(len, expected.values())),
            "staging_bytes": before["staging_bytes"] + sum(map(len, expected.values())),
            "files": before["files"] + len(expected),
            "entries": before["entries"] + len(expected) + len(record["directories"]),
        }
    finally:
        if candidate_staging is not None:
            shutil.rmtree(candidate_staging)
        packages.cleanup()


@pytest.mark.asyncio
async def test_git_candidate_uses_remaining_shared_limits_and_rejects_a_derived_view(
    binding, monkeypatch
):
    runtime = runtime_for(
        binding,
        capabilities={"view": {"manifestTarget": "source"}},
        inputs={"maxBytes": 13, "stagingBytes": 11, "maxEntries": 8, "maxFileBytes": 7},
    )
    packages = runtime.capability_packages
    await packages.configure(MANIFEST)
    calls = []

    async def fetch(*args, **limits):
        calls.append(limits)
        return Dir(children={"data": File(content=b"old" if len(calls) == 1 else b"new")}), (
            str(len(calls)) * 40
        )

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    candidate_staging = None
    try:
        await packages.prepare_sources(None)
        deadline = packages.budget.operation_deadline(initial=False)
        async with packages.budget.reserve(deadline):
            with pytest.raises(ValueError, match="canonical source"):
                await packages.freeze_git_candidate(
                    "view", None, deadline=deadline, recheck=lambda: None
                )
            candidate = await packages.freeze_git_candidate(
                "git:source", None, deadline=deadline, recheck=lambda: None
            )
        candidate_staging = runtime.data_root / candidate["staging"]
        assert (candidate_staging / "data").read_bytes() == b"new"
        assert calls == [
            {"max_entries": 8, "max_bytes": 11, "max_file_bytes": 7},
            {"max_entries": 6, "max_bytes": 8, "max_file_bytes": 7},
        ]
        assert packages.budget.summary() == {
            "scope": "generation-inputs",
            "bytes": 6,
            "staging_bytes": 6,
            "files": 2,
            "entries": 4,
        }
    finally:
        if candidate_staging is not None:
            shutil.rmtree(candidate_staging)
        packages.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [PermissionError, asyncio.CancelledError])
async def test_git_candidate_revocation_after_freeze_removes_only_owned_staging(
    binding, monkeypatch, error_type
):
    runtime = runtime_for(binding)
    packages = runtime.capability_packages
    await packages.configure(MANIFEST)

    async def fetch(*args, **limits):
        return source_tree("candidate"), "1" * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    try:
        await packages.prepare_sources(None)
        active = active_state(packages)
        before = packages.budget.summary()
        staging_parent = packages.packages["git:source"].staging.parent
        unrelated = staging_parent / "unrelated"
        unrelated.mkdir()
        (unrelated / "keep.txt").write_bytes(b"do not remove")
        original = set(staging_parent.iterdir())
        inspected = []

        def recheck():
            new = set(staging_parent.iterdir()) - original
            if new:
                staged = new.pop()
                assert (staged / "nested/info.txt").read_bytes() == b"candidate"
                inspected.append(staged)
                raise error_type("candidate revoked")

        deadline = packages.budget.operation_deadline(initial=False)
        with pytest.raises(error_type, match="candidate revoked"):
            async with packages.budget.reserve(deadline):
                await packages.freeze_git_candidate(
                    "git:source", None, deadline=deadline, recheck=recheck
                )
        assert inspected and all(not path.exists() for path in inspected)
        assert set(staging_parent.iterdir()) == original
        assert (unrelated / "keep.txt").read_bytes() == b"do not remove"
        assert packages.budget.summary() == before
        assert active_state(packages) == active
        assert (packages.packages["git:source"].staging / "nested/info.txt").read_bytes() == (
            b"candidate"
        )
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_git_candidate_fetch_obeys_current_operation_deadline(binding, monkeypatch):
    runtime = runtime_for(binding)
    packages = runtime.capability_packages
    await packages.configure(MANIFEST)
    cancelled = asyncio.Event()

    async def fetch(*args, **limits):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    before = packages.budget.summary()
    deadline = time.monotonic() + 0.05
    with pytest.raises(TimeoutError):
        async with packages.budget.reserve(deadline):
            await packages.freeze_git_candidate(
                "git:source", None, deadline=deadline, recheck=lambda: None
            )
    assert cancelled.is_set()
    assert packages.packages["git:source"].record is None
    assert packages.budget.summary() == before
    assert not (runtime.data_root / "capability-inputs").exists()
