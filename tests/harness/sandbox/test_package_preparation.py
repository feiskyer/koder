"""Explicit preparation uses real SDK bytes and the existing local control fixture.

The fixture is a same-account Unix SDK adapter, not a Docker/UID1000 acceptance.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sys
from copy import deepcopy

import pytest

from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.control import Phase
from koder_agent.harness.sandbox.package_preparation import PackagePreparationOperation
from tests.harness.sandbox.test_capabilities import runtime_for
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_package_refresh_runtime import runtime_package as runtime_package
from tests.harness.sandbox.test_sdk_binding import binding as binding

BUILD = (
    "from pathlib import Path; import sys; "
    "root=Path(sys.argv[1]); assert root == Path.cwd(); "
    "assert Path(sys.argv[2]).is_dir(); "
    "Path('deps').mkdir(exist_ok=True); "
    "Path('deps/installed').write_bytes(Path('value.bin').read_bytes()); "
    "Path('deps/new').write_text('new output'); "
    "Path('deps/obsolete').unlink(missing_ok=True)"
)
DECLARATION = {
    "declaration": {
        "setup": [
            {
                "kind": "command",
                "network": "none",
                "argv": ["python3", "-c", BUILD, "${PACKAGE}", "${WORKSPACE}"],
                "timeoutSeconds": 5,
            }
        ]
    }
}


async def candidate(runtime, env, monkeypatch):
    async def environment(_workspace):
        return {"test_adapter": "same-account-unix-sdk", "python": sys.version, "os": sys.platform}

    monkeypatch.setattr(
        runtime.backend_control, "preparation_environment", environment, raising=False
    )
    monkeypatch.setattr(runtime.backend_control, "workload_environment", {}, raising=False)
    await env.session.mkdir(env.workspace_path / "deps")
    await env.session.write(env.workspace_path / "deps" / "installed", io.BytesIO(b"before"))
    await env.session.write(env.workspace_path / "deps" / "obsolete", io.BytesIO(b"old output"))
    await env.packages.seal_preparation()
    old = deepcopy(env.package.record)
    (env.entry.package / "value.bin").write_bytes(b"version two")
    env.entry.definition.write_text(
        env.entry.definition.read_text().replace("Version one", "Version two")
    )
    batch = await env.service.refresh(["tools"], recheck=env.ticket())
    operation = PackagePreparationOperation(runtime, batch["id"], ["tools"])
    # Preserve the fixture's candidate location and durable save callback.
    operation.service = env.service
    monkeypatch.setattr(runtime, "_save_content_record", env.service.persist)
    return operation, old


async def maintain(operation, env, *, setup=None, seal=None, inputs=None):
    async def stopped():
        # The fixture commands are finite and awaited. No backend/UID claim is
        # inferred from this control callback; real process-domain acceptance is separate.
        pass

    async def finalize(recheck):
        await (seal or operation.seal)(recheck)
        await operation.refresh_skills(recheck)

    try:
        return await env.owner.maintain(
            operation_id=operation.operation_id,
            preflight=lambda: None,
            quiesce=stopped,
            prepare_inputs=inputs or operation.prepare_inputs,
            setup=setup or operation.setup,
            cleanup_processes=stopped,
            complete_setup=finalize,
            apply_run_policy=env.packages.seal_preparation,
            start_consumers=stopped,
        )
    finally:
        await operation.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
async def test_preparation_executes_frozen_v2_and_preserves_workspace_inputs(
    runtime_package, monkeypatch
):
    runtime, env, _ = runtime_package
    operation, old = await candidate(runtime, env, monkeypatch)
    await env.session.write(env.workspace_path / "workspace-note", io.BytesIO(b"user work"))
    (env.entry.package / "value.bin").write_bytes(b"host version three is not selected")
    before, expiry = env.budget.summary(), env.owner.absolute_expires_at
    description = await operation.describe()
    assert description["candidates"]["tools"]["steps"][0]["argv"][2] == BUILD
    assert not env.files.content.package_preparations
    result = await maintain(operation, env)
    assert result.exit_code == 0 and result.stage == "complete"
    assert (
        await env.session.read_bounded(env.workspace_path / "deps" / "installed", max_bytes=100)
        == b"version two"
    )
    assert (
        await env.session.read_bounded(env.workspace_path / "workspace-note", max_bytes=100)
        == b"user work"
    )
    record = env.package.record
    assert record["revision"] != old["revision"]
    assert record["preparation_revision"] != old["preparation_revision"]
    assert record["workspace_revision"]
    assert (
        "deps/new" in record["prepared_files"] and "deps/obsolete" not in record["prepared_files"]
    )
    assert "workspace-note" not in record["prepared_files"]
    assert "workspace-note" in record["preparation_context"]["input_files"]
    assert env.budget.summary() == before and env.owner.absolute_expires_at == expiry
    assert not record.get("pending_preparation") and not env.packages._preparation_leases
    assert operation.record["skill_index"]["packages"]["tools"]["indexed"] == ["package-skill"]
    assert "Version two" in runtime.skills.catalog["package-skill"].content
    await env.packages._verify(env.package)
    state = json.loads(env.path.read_text())
    restored_content = ContentLedger(
        env.files.prepared, owner=env.files.content.owner, state=state["content"]
    )
    assert restored_content.package_preparations == env.files.content.package_preparations
    index = operation.preimage_root / operation.record["packages"]["tools"]["preimage"]
    preimage = json.loads(index.read_text())
    assert preimage["record"]["revision"] == old["revision"]
    assert (index.parent / preimage["blobs"]["deps/installed"]).read_bytes() == b"before"
    assert (index.parent / preimage["blobs"]["workspace-note"]).read_bytes() == b"user work"

    recovered = runtime_for(
        env.binding,
        capabilities={"tools": {"skillSource": "package-skill", **DECLARATION["declaration"]}},
        local={"package-skill": env.entry},
        generation="restored",
        recovery={
            "content": {"packages": state["packages"]},
            "control": {"identity": {"generation": env.owner.identity.generation}},
        },
    )
    recovered.workspace = runtime.workspace
    recovered.control.plan = runtime.control.plan
    recovered.backend_control = runtime.backend_control
    try:
        await recovered.capability_packages.configure({}, restoring=True)
        await recovered.capability_packages.bind(env.session)
        assert (
            recovered.capability_packages.packages["tools"].record["preparation_revision"]
            == record["preparation_revision"]
        )
    finally:
        recovered.capability_packages.cleanup()
    for field in ("input_revision", "recipe_digest", "environment_digest"):
        corrupted = deepcopy(state["packages"])
        corrupted["packages"]["tools"]["preparation_context"][field] = "0" * 64
        rejected = runtime_for(
            env.binding,
            capabilities={"tools": {"skillSource": "package-skill", **DECLARATION["declaration"]}},
            local={"package-skill": env.entry},
            generation="invalid",
            recovery={
                "content": {"packages": corrupted},
                "control": {"identity": {"generation": env.owner.identity.generation}},
            },
        )
        with pytest.raises(ValueError, match="preparation"):
            await rejected.capability_packages.configure({}, restoring=True)
        rejected.capability_packages.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
@pytest.mark.parametrize("timeout", [0, float("nan"), True])
async def test_invalid_timeout_is_rejected_before_any_preparation_record(
    runtime_package, monkeypatch, timeout
):
    runtime, env, _ = runtime_package
    original, _ = await candidate(runtime, env, monkeypatch)
    operation = PackagePreparationOperation(runtime, original.batch_id, ["tools"], timeout=timeout)
    with pytest.raises(ValueError, match="timeout"):
        await operation.describe()
    assert not env.files.content.package_preparations
    assert not env.package.record.get("pending_preparation")


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
async def test_dirty_old_output_prevents_setup(runtime_package, monkeypatch):
    runtime, env, _ = runtime_package
    operation, _ = await candidate(runtime, env, monkeypatch)
    await env.session.write(
        env.workspace_path / "deps" / "installed", io.BytesIO(b"user changed dependency")
    )
    with pytest.raises(ValueError, match="dirty prepared output"):
        await maintain(operation, env)
    assert operation.record is None
    assert env.owner.phase == Phase.LOCKED
    assert (
        await env.session.read_bounded(env.workspace_path / "value.bin", max_bytes=100) == b"before"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
@pytest.mark.parametrize("failure", ["source", "workspace", "cancel", "save", "commit"])
async def test_failed_preparation_keeps_preimage_and_cannot_replay(
    runtime_package, monkeypatch, failure
):
    runtime, env, _ = runtime_package
    operation, _ = await candidate(runtime, env, monkeypatch)
    await env.session.write(env.workspace_path / "workspace-note", io.BytesIO(b"user work"))
    calls = 0

    async def setup(recheck):
        nonlocal calls
        calls += 1
        assert env.owner.phase == Phase.SETUP
        with pytest.raises(PermissionError, match="owned SETUP"):
            await env.packages.path_for("tools")
        if failure == "cancel":
            from koder_agent.harness.sandbox import package_preparation

            execute = package_preparation.run_setup_command

            async def cancel_after_execution(*args, **kwargs):
                await execute(*args, **kwargs)
                raise asyncio.CancelledError

            monkeypatch.setattr(package_preparation, "run_setup_command", cancel_after_execution)
        result = await operation.setup(recheck)
        if failure in {"source", "workspace"}:
            name = "value.bin" if failure == "source" else "workspace-note"
            await env.session.exec("chmod", "u+w", env.workspace_path / name, shell=False)
            await env.session.write(env.workspace_path / name, io.BytesIO(b"modified during setup"))
        if failure == "save":

            async def reject():
                raise OSError("preparation durable save interrupted")

            monkeypatch.setattr(runtime, "_save_content_record", reject)
        if failure == "commit":
            persist = env.service.persist

            async def reject_commit():
                if operation.record["status"] == "complete":
                    raise OSError("preparation commit save interrupted")
                await persist()

            monkeypatch.setattr(env.service, "persist", reject_commit)
        return result

    error = (
        asyncio.CancelledError
        if failure == "cancel"
        else ValueError
        if failure in {"source", "workspace"}
        else OSError
    )
    message = (
        None
        if failure == "cancel"
        else "protected capability preparation input"
        if failure in {"source", "workspace"}
        else "save interrupted"
    )
    with pytest.raises(error, match=message):
        await maintain(operation, env, setup=setup)
    assert calls == 1 and env.owner.phase == Phase.LOCKED
    assert env.package.record["pending_preparation"]["id"] == operation.operation_id
    assert not operation.completed and not env.packages._preparation_leases
    index = operation.preimage_root / operation.record["packages"]["tools"]["preimage"]
    preimage = json.loads(index.read_text())
    assert (index.parent / preimage["blobs"]["value.bin"]).read_bytes() == b"before"
    assert (index.parent / preimage["blobs"]["workspace-note"]).read_bytes() == b"user work"
    assert (
        hashlib.sha256(
            (index.parent / preimage["blobs"]["deps/installed"]).read_bytes()
        ).hexdigest()
        == preimage["record"]["prepared_files"]["deps/installed"]["sha256"]
    )
    with pytest.raises((PermissionError, ValueError)):
        await PackagePreparationOperation(runtime, operation.batch_id, ["tools"]).describe()
    assert calls == 1
    assert (
        await env.session.read_bounded(env.workspace_path / "deps" / "installed", max_bytes=100)
        == b"version two"
    )
    if failure == "cancel":
        assert operation.record["steps"][0]["status"] == "unknown"
