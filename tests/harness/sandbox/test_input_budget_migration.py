"""Legacy accounting uses durable metadata, never the current host project."""

from __future__ import annotations

import base64
import json
import uuid
from copy import deepcopy
from pathlib import Path

import pytest
import pytest_asyncio
from mcp.types import BlobResourceContents, CallToolResult, EmbeddedResource, TextContent

from koder_agent.harness.sandbox import input_migration
from koder_agent.harness.sandbox.artifacts import ArtifactLimits, MCPArtifactStore
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import InputLimits, SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.manifest import InputBudget
from koder_agent.harness.sandbox.profile import write_json
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def legacy(binding, tmp_path):
    """Produce file/MCP/snapshot metadata with the real SDK and ledger serializers."""
    runtime = binding.runtime
    await runtime.prepare()
    audit = EventLog(tmp_path / "migration-audit.sqlite")

    async def persist(_):
        pass

    async def done():
        pass

    async def terminate():
        return StopResult("confirmed-deleted", "fixture_closed")

    owner = WorkspaceControl(
        WorkspaceIdentity(
            "migration-runtime", binding.history.session_id, "main", uuid.uuid4().hex
        ),
        ExecutionPlan("test", "a" * 64, SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=persist,
        terminate=terminate,
    )
    try:
        await owner.begin_start()
        await owner.enter_setup()
        await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)

        async def authorize(*_, **__):
            return True

        store = MCPArtifactStore(
            files=runtime.files,
            owner=owner,
            data_root=tmp_path / "mcp-staging",
            authorize=authorize,
            # No shared InputBudget reproduces the pre-fceff417 MCP accounting.
            limits=ArtifactLimits(inline_chars=1, ttl_seconds=1),
        )
        for parts in (
            [TextContent(type="text", text="legacy text")],
            [
                TextContent(type="text", text="two"),
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri="fixture://legacy/blob",
                        mimeType="application/octet-stream",
                        blob=base64.b64encode(b"\x00\xff\x81").decode(),
                    ),
                ),
            ],
        ):
            await store.materialize(
                "fixture",
                "produce",
                CallToolResult(content=parts),
                admission=owner.capture(),
                call_id=uuid.uuid4().hex,
            )
        await owner.begin_close()
        await runtime.aclose()
        path = runtime.data_root / "state.json"
        record = json.loads(path.read_text())
        # The SDK fixture runs Unix-local without enhanced network controls.
        # Graft only the independently exercised control serializer; production
        # recovery integration is tested separately through ManagedSandbox.
        record["control"] = owner.serialize()
        snapshot = record["snapshots"][record["sandbox_state"]["snapshot"]["id"]]
        snapshot["control_sealed"] = owner._receipts_valid()
        record["content"]["packages"] = {
            "version": 1,
            "owner": {"session_id": binding.history.session_id, "node_id": "main"},
            "packages": {},
        }
        record["input_summary"].pop("scope")
        write_json(path, record)
        yield path, record
    finally:
        await owner.emergency_stop()
        await owner.aclose()
        await audit.aclose()
        assert not list((tmp_path / "mcp-staging").glob(".mcp-content-*"))


def migrate(path, record, *, local_packages=False):
    return input_migration.migrate_legacy_input_budget(path, record, local_packages=local_packages)


def test_real_mcp_records_add_bytes_and_call_directories_once(legacy):
    path, record = legacy
    before = record["input_summary"].copy()
    artifacts = record["content"]["artifacts"]
    assert len(artifacts) == 3
    size = sum(item["size"] for item in artifacts)
    # Expiration affects access, never historical input usage.
    for item in artifacts:
        item["expires_at"] = 0
    write_json(path, record)
    upgraded = migrate(path, record)
    budget = InputBudget(InputLimits())
    budget.restore(upgraded["input_summary"])
    assert budget.known
    assert (budget.bytes, budget.files, budget.entries, budget.staging_bytes) == (
        before["bytes"] + size,
        before["files"] + 3,
        before["entries"] + 3 + 2,
        before["staging_bytes"] + size,
    )
    assert budget.summary() == upgraded["input_summary"]
    assert len(budget.migrated_from) == 64
    assert budget.migration_source_format == "pre-generation-inputs"
    assert budget.migration_algorithm_version == 1
    assert json.loads(path.read_text()) == upgraded
    saved = path.read_bytes()
    assert migrate(path, upgraded) is upgraded
    assert path.read_bytes() == saved


def test_existing_complete_summary_keeps_unknown_migration_version():
    summary = {
        "scope": "generation-inputs",
        "bytes": 7,
        "files": 1,
        "entries": 2,
        "staging_bytes": 7,
        "migrated_from": "a" * 64,
    }
    budget = InputBudget()
    budget.restore(summary)
    assert budget.known
    assert budget.summary() == summary
    assert budget.migration_source_format is None
    assert budget.migration_algorithm_version is None


@pytest.mark.parametrize("version", [None, True])
def test_incomplete_or_invalid_migration_version_does_not_restore_known_budget(version):
    budget = InputBudget()
    budget.restore(
        {
            "scope": "generation-inputs",
            "bytes": 7,
            "files": 1,
            "entries": 2,
            "staging_bytes": 7,
            "migrated_from": "a" * 64,
            "migration_source_format": "pre-generation-inputs",
            "migration_algorithm_version": version,
        }
    )
    assert not budget.known
    assert budget.summary() is None


def test_canonical_git_and_derived_views_are_already_in_legacy_summary(legacy):
    path, record = legacy
    packages = record["content"]["packages"]["packages"]
    for name in ("git:vendor", "nested-tools"):
        packages[name] = {
            "generation": record["control"]["identity"]["generation"],
            "git_commit": "b" * 40,
            "files": {"SKILL.md": {"size": 7}},
            "directories": {".": {}},
        }
    for name in ("bytes", "staging_bytes"):
        record["input_summary"][name] += 7
    record["input_summary"]["files"] += 1
    record["input_summary"]["entries"] += 2
    record["content"]["artifacts"] = []
    write_json(path, record)
    upgraded = migrate(path, record)
    assert {key: upgraded["input_summary"][key] for key in record["input_summary"]} == record[
        "input_summary"
    ]


@pytest.mark.parametrize(
    "damage",
    [
        "missing_staging",
        "missing_artifacts",
        "missing_packages",
        "missing_summary",
        "negative",
        "bool_count",
        "too_much_staging",
        "foreign_owner",
        "foreign_artifact",
        "mixed_package_generation",
        "artifact_gap",
        "artifact_duplicate",
        "artifact_bad_path",
        "snapshot_mismatch",
        "snapshot_unsealed",
        "bad_snapshot_id",
        "unconfirmed_stop",
        "bad_artifact_timestamp",
        "locked",
        "active",
        "unsettled",
    ],
)
def test_insufficient_or_corrupt_history_remains_unknown(legacy, damage):
    path, record = legacy
    if damage == "missing_staging":
        del record["input_summary"]["staging_bytes"]
    elif damage in {"missing_artifacts", "missing_packages"}:
        del record["content"][damage.removeprefix("missing_")]
    elif damage == "missing_summary":
        del record["input_summary"]
    elif damage == "negative":
        record["input_summary"]["bytes"] = -1
    elif damage == "bool_count":
        record["input_summary"]["files"] = True
    elif damage == "too_much_staging":
        record["input_summary"]["staging_bytes"] = record["input_summary"]["bytes"] + 1
    elif damage == "foreign_owner":
        record["content"]["owner"] = "/unrelated/checkpoints/remote"
    elif damage == "foreign_artifact":
        record["content"]["artifacts"][0]["identity"]["generation"] = "f" * 32
    elif damage == "mixed_package_generation":
        record["content"]["packages"]["packages"]["git:vendor"] = {
            "generation": "f" * 32,
            "git_commit": "b" * 40,
        }
    elif damage == "artifact_gap":
        artifact = record["content"]["artifacts"][0]
        artifact["id"] = artifact["id"].split(":")[0] + ":9"
    elif damage == "artifact_duplicate":
        record["content"]["artifacts"].append(record["content"]["artifacts"][0])
    elif damage == "artifact_bad_path":
        record["content"]["artifacts"][0]["path"] = "inputs/mcp/../other"
    elif damage in {"snapshot_mismatch", "snapshot_unsealed"}:
        snapshot = record["snapshots"][record["sandbox_state"]["snapshot"]["id"]]
        if damage == "snapshot_mismatch":
            snapshot["content_revision"] += 1
        else:
            snapshot["control_sealed"] = False
    elif damage == "bad_snapshot_id":
        record["sandbox_state"]["snapshot"]["id"] = {}
    elif damage == "unconfirmed_stop":
        record["control"]["stop_result"] = {"status": "unconfirmed"}
    elif damage == "bad_artifact_timestamp":
        record["content"]["artifacts"][0]["created_at"] = "invalid"
    elif damage == "locked":
        record["control"]["lock_reasons"] = ["artifact_cleanup_unconfirmed"]
    elif damage == "active":
        record["control"]["had_active_operations"] = True
    else:
        record["status"] = "stopped"
    write_json(path, record)
    unchanged = path.read_bytes()
    result = migrate(path, record)
    assert result is record
    assert path.read_bytes() == unchanged
    budget = InputBudget()
    budget.restore(result.get("input_summary"))
    assert not budget.known


def test_unpublished_local_package_catalog_cannot_be_assumed_unused(legacy):
    path, record = legacy
    unchanged = path.read_bytes()
    assert record["content"]["packages"]["packages"] == {}
    assert migrate(path, record, local_packages=True) is record
    assert path.read_bytes() == unchanged


def test_different_selected_snapshot_or_changed_record_is_not_overwritten(legacy):
    path, record = legacy
    selected = deepcopy(record)
    selected["checkpoint"] += 1
    unchanged = path.read_bytes()
    assert migrate(path, selected) is selected
    assert path.read_bytes() == unchanged
    changed = deepcopy(record)
    changed["status"] = "paused"
    write_json(path, changed)
    assert migrate(path, record) is record
    assert json.loads(path.read_text()) == changed


@pytest.mark.parametrize("after_replace", [False, True])
def test_interrupted_atomic_replace_recovers_without_double_charge(
    legacy, monkeypatch, after_replace
):
    path, record = legacy
    replace = Path.replace

    def interrupted(source, target):
        if after_replace:
            replace(source, target)
        raise OSError("synthetic interruption at atomic migration replacement")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupted)
        with pytest.raises(OSError, match="synthetic interruption"):
            migrate(path, record)
    remaining = json.loads(path.read_text())
    assert (remaining["input_summary"].get("scope") == "generation-inputs") is after_replace
    recovered = migrate(path, remaining)
    assert recovered["input_summary"]["bytes"] == record["input_summary"]["bytes"] + sum(
        item["size"] for item in record["content"]["artifacts"]
    )
    assert migrate(path, json.loads(path.read_text())) == recovered
    assert not path.with_suffix(".json.tmp").exists()


@pytest.mark.asyncio
async def test_migration_never_reads_current_project_and_preserves_limit_denial(
    legacy, monkeypatch
):
    path, record = legacy
    original_open = Path.open
    reads = []

    def only_state_files(source, mode="r", *args, **kwargs):
        reads.append(source)
        assert source == path
        return original_open(source, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", only_state_files)
        upgraded = migrate(path, record)
    assert reads == [path]
    budget = InputBudget(InputLimits(max_bytes=1))
    budget.restore(upgraded["input_summary"])
    assert budget.known and budget.bytes > budget.limits.max_bytes
    with pytest.raises(ValueError, match="byte or staging"):
        async with budget.reserve(None):
            budget.count_file(1)


def test_bad_migration_provenance_does_not_restore_known_budget():
    budget = InputBudget()
    budget.restore(
        {
            "scope": "generation-inputs",
            "bytes": 1,
            "files": 1,
            "entries": 1,
            "staging_bytes": 1,
            "migrated_from": "not-a-hash",
        }
    )
    assert not budget.known
    assert budget.summary() is None


@pytest.mark.parametrize(
    "channel",
    [
        "output_imports",
        "refreshes",
        "package_refreshes",
        "fetches",
        "package_preparations",
        "bridge_calls",
    ],
)
def test_new_input_channel_is_not_guessed_from_legacy_counters(legacy, channel):
    path, record = legacy
    record["content"][channel] = [{"status": "complete", "size": 19}]
    write_json(path, record)
    assert migrate(path, record) is record
    budget = InputBudget()
    budget.restore(record["input_summary"])
    assert not budget.known
    assert json.loads(path.read_text()) == record
    assert budget.summary() is None
