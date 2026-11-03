"""Verify output versions through operator commands and real Docker files."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from types import SimpleNamespace


async def verify_outputs(*, workspace, command, report, client, run_as=None):
    from koder_agent.harness.sandbox.control import SandboxControlRuntime

    control_runtime = SandboxControlRuntime()
    try:
        await _verify_outputs(
            workspace=workspace,
            command=command,
            report=report,
            client=client,
            run_as=run_as,
            control_runtime=control_runtime,
        )
    finally:
        await control_runtime.aclose()


async def _verify_outputs(*, workspace, command, report, client, run_as, control_runtime):
    import docker

    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
    from koder_agent.harness.commands.sandbox_control import (
        artifact_command,
        preservation_receipts,
    )
    from koder_agent.harness.sandbox.artifact_catalog import ArtifactCatalog
    from koder_agent.tools.permission_context import get_tool_permission_context

    runtime = await workspace(
        "output-artifacts",
        version=1,
        control_runtime=control_runtime,
        network={"mode": "disabled", "transport": "host_tools"},
        **({"runAs": run_as} if run_as else {}),
    )
    session = await runtime.workspace.start()
    container_id = session.state.container_id
    volumes = tuple(runtime.backend_control.volume_mounts)
    source = "artifact.bin"
    payload = b"synthetic output\x00\xff"
    await command(
        runtime,
        "python3 -c \"from pathlib import Path;Path('artifact.bin').write_bytes(b'synthetic output\\x00\\xff')\"",
    )
    output = await artifact_command(runtime, ["capture", source, "--save"])
    (record,) = runtime.files.content.outputs
    assert "independent save: saved" in output
    assert record["sha256"] == hashlib.sha256(payload).hexdigest()
    assert record["producer"]["kind"] == "user"
    assert not (runtime.origin / source).exists()
    assert runtime.files.content.exports == []
    report["checks"].append(
        "operator capture/save freezes exact binary bytes without host project export"
    )

    await command(runtime, "printf newer-workspace-content > artifact.bin")
    await artifact_command(runtime, ["capture", source])
    newer = runtime.files.content.outputs[-1]
    assert record["id"] != newer["id"] and record["sha256"] != newer["sha256"]
    assert newer["save_status"] == "unsaved"
    assert await runtime.output_artifacts().read_saved(record["id"]) == payload
    report["checks"].append(
        "a changed workspace path creates a new version; the saved version keeps its original digest"
    )
    await artifact_command(runtime, ["save-on-close", newer["id"]])
    assert runtime.output_artifacts().reference(newer["id"])["save_status"] == "queued"
    await artifact_command(runtime, ["capture", source])
    deferred = runtime.files.content.outputs[-1]
    assert deferred["save_status"] == "unsaved"

    await runtime.aclose()
    assert await runtime.output_artifacts().read_saved(record["id"]) == payload
    assert await runtime.output_artifacts().read_saved(newer["id"]) == b"newer-workspace-content"
    state_path = runtime.data_root / "state.json"
    before = json.loads(state_path.read_text())
    context = get_tool_permission_context()
    scheduler = SimpleNamespace(
        sandbox=runtime,
        composition=None,
        agent_definition=None,
        settings_origin=runtime.settings_origin,
        permission_service=context.permission_service,
        approver=context.approver,
    )
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    owned = {"label": f"koder.workspace-acceptance={report['run_id']}"}
    assert not client.containers.list(all=True, filters=owned)
    saved = await handler._execute_sandbox(scheduler, ["artifacts", "save", deferred["id"]])
    assert "independent save: saved" in saved
    catalog = await ArtifactCatalog.load(
        data_root=runtime.data_root,
        origin=runtime.origin,
        session_id=runtime.history.session_id,
        node_id=runtime.node_id,
        authorize=lambda *_: _allow_archive_read(),
    )
    assert await catalog.read_saved(deferred["id"]) == b"newer-workspace-content"
    assert not client.containers.list(all=True, filters=owned)
    await runtime.output_artifacts().reconcile(record["id"])
    after = json.loads(state_path.read_text())
    assert after["status"] == before["status"] == "closed"
    assert after["sandbox_state"] == before["sandbox_state"]
    assert after["control"] == before["control"]
    preserved = json.loads(json.dumps(before))
    preserved["content"]["outputs"] = after["content"]["outputs"]
    assert preserved == after
    summary = preservation_receipts(after)
    assert "artifact_saved: 3/3 independent save receipts" in summary
    assert "host_exported: none" in summary
    report["checks"].append(
        "independent saved bytes remain readable after compute deletion; reconciliation preserves the closed workspace record"
    )
    report["checks"].append(
        "public archive save starts no compute; a stale closed runtime writer preserves the archive receipt and all other state"
    )
    restored = await workspace(
        "output-artifacts",
        version=1,
        control_runtime=control_runtime,
        network={"mode": "disabled", "transport": "host_tools"},
        **({"runAs": run_as} if run_as else {}),
    )
    current = await restored.workspace.start()
    assert current.state.container_id != container_id
    source = restored.output_artifacts(generation=record["identity"]["generation"])
    assert await source.read_saved(record["id"]) == payload
    before_bytes = restored.prepared.input_budget.bytes
    context = get_tool_permission_context()
    scheduler = SimpleNamespace(
        sandbox=restored,
        composition=None,
        agent_definition=None,
        settings_origin=restored.settings_origin,
        permission_service=context.permission_service,
        approver=context.approver,
    )
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    transfer_id = uuid.uuid4().hex
    args = [
        "artifacts",
        "--generation",
        record["identity"]["generation"],
        "transfer",
        record["id"],
        "--to",
        "main",
        "--transfer-id",
        transfer_id,
    ]
    transferred = await handler._execute_sandbox(scheduler, args)
    (copied,) = restored.files.content.output_imports
    assert copied["id"] == transfer_id and "status: complete" in transferred
    assert await current.read_bounded(Path(copied["path"]), max_bytes=len(payload) + 1) == payload
    assert restored.prepared.input_budget.bytes == before_bytes + len(payload)
    charged = restored.prepared.input_budget.summary()
    assert await handler._execute_sandbox(scheduler, args) == transferred
    assert restored.prepared.input_budget.summary() == charged
    report["output_transfer"] = copied
    report["output_transfer_budget"] = charged
    await restored.aclose()
    volumes = (*volumes, *restored.backend_control.volume_mounts)
    report["checks"].append(
        "disk-restored history is selected by exact generation and transferred into the new workspace with receiver consent and input charging"
    )
    report["output_artifacts"] = after["content"]["outputs"]
    report["output_volumes"] = volumes
    for identifier in (container_id, current.state.container_id):
        try:
            client.containers.get(identifier)
        except docker.errors.NotFound:
            continue
        raise AssertionError("output compute was not deleted")
    for name in volumes:
        try:
            client.volumes.get(name)
        except docker.errors.NotFound:
            continue
        raise AssertionError("output compute volume was not deleted")
    report["checks"].append(
        "owned Docker container and volumes confirmed absent while the independent artifact is intact"
    )


async def _allow_archive_read():
    return True
