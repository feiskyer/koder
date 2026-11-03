"""Returned MCP bytes become fixed-namespace files only under a bound source call."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from mcp.types import (
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
)

from koder_agent.harness.sandbox.artifacts import ArtifactError, ArtifactLimits, MCPArtifactStore
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import InputLimits, SandboxConfigV1
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.manifest import InputBudget
from koder_agent.mcp.server_factory import _install_output_truncation
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def artifacts(binding, tmp_path):
    await binding.runtime.prepare()
    audit = EventLog(tmp_path / "artifact-audit.sqlite")

    async def persist(_):
        pass

    async def terminate():
        return StopResult("retained", "fixture owned elsewhere")

    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", "node", "generation"),
        ExecutionPlan("test", "policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=persist,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()

    async def done():
        pass

    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    approvals = []

    async def authorize(server, tool, admission, call_id, *, transfer):
        owner.recheck(admission)
        approvals.append((server, tool, call_id))
        return server == "browser" and tool == "capture"

    store = MCPArtifactStore(
        files=binding.runtime.files,
        owner=owner,
        data_root=tmp_path / "private-artifacts",
        authorize=authorize,
        limits=ArtifactLimits(inline_chars=64),
    )
    value = SimpleNamespace(store=store, owner=owner, approvals=approvals, binding=binding)
    try:
        yield value
    finally:
        await owner.emergency_stop()
        await audit.aclose()
        if owner._timer is not None:
            await owner._timer


async def materialize(value, result, *, call_id=None):
    return await value.store.materialize(
        "browser",
        "capture",
        result,
        admission=value.owner.capture(),
        call_id=call_id or uuid.uuid4().hex,
    )


def binary_result(data=b"1234"):
    return CallToolResult(
        content=[
            ImageContent(type="image", data=base64.b64encode(data).decode(), mimeType="image/png")
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits", [{"max_bytes": 3}, {"staging_bytes": 3}, {"max_file_bytes": 3}, {"max_entries": 1}]
)
async def test_mcp_input_obeys_shared_generation_limits_before_staging(artifacts, limits):
    budget = artifacts.store.input_budget = InputBudget(InputLimits(**limits))
    with pytest.raises(ArtifactError, match="input budget"):
        await materialize(artifacts, binary_result())
    assert budget.bytes == budget.files == budget.entries == budget.staging_bytes == 0
    assert not artifacts.binding.runtime.files.content.artifacts
    assert not list(artifacts.store.data_root.glob(".mcp-content-*"))


@pytest.mark.asyncio
async def test_mcp_input_consumes_remaining_package_budget_once(artifacts):
    budget = artifacts.store.input_budget = InputBudget(
        InputLimits(max_bytes=7), bytes=4, files=1, entries=2, staging_bytes=4
    )
    result = await materialize(artifacts, binary_result(b"abc"))
    assert "MCP content saved" in result.content[0].text
    assert (budget.bytes, budget.files, budget.entries, budget.staging_bytes) == (7, 2, 4, 7)
    with pytest.raises(ArtifactError, match="input budget"):
        await materialize(artifacts, binary_result(b"d"))
    assert budget.bytes == 7 and budget.files == 2
    assert len(artifacts.binding.runtime.files.content.artifacts) == 1


@pytest.mark.asyncio
async def test_mcp_input_timeout_removes_partial_copy_and_rolls_back_usage(artifacts, monkeypatch):
    budget = artifacts.store.input_budget = InputBudget(InputLimits(timeout_seconds=0.05))
    session = await artifacts.binding.runtime.workspace.start()
    writes = []

    async def stalled_write(path, stream, **kwargs):
        writes.append(path)
        await asyncio.Event().wait()

    monkeypatch.setattr(session, "write", stalled_write)
    with pytest.raises(ArtifactError, match="transfer deadline"):
        await materialize(artifacts, binary_result())
    assert writes
    assert budget.bytes == budget.files == budget.entries == budget.staging_bytes == 0
    assert not artifacts.binding.runtime.files.content.artifacts
    assert not list(artifacts.store.data_root.glob(".mcp-content-*"))
    root = Path(session.state.manifest.root) / "inputs/mcp"
    assert not root.exists() or not list(root.iterdir())


@pytest.mark.asyncio
async def test_allowed_mcp_only_content_uses_fixed_inputs_and_exact_bytes(artifacts):
    binding = artifacts.binding
    binding.runtime.allowed = frozenset()
    before = len(binding.approvals)
    text = "完整的MCP输出\n" * 50
    image = b"synthetic-image-bytes"
    blob = b"binary\x00content"
    result = CallToolResult(
        content=[
            TextContent(type="text", text=text),
            ImageContent(type="image", data=base64.b64encode(image).decode(), mimeType="image/png"),
            EmbeddedResource(
                type="resource",
                resource=BlobResourceContents(
                    uri="file:///unrelated/private",
                    blob=base64.b64encode(blob).decode(),
                    mimeType="application/octet-stream",
                ),
            ),
        ]
    )
    rendered = await materialize(artifacts, result)
    assert len(binding.approvals) == before  # No generic host read/project write approvals.
    assert artifacts.approvals and len(rendered.content) == 3
    session = await binding.runtime.workspace.start()
    for record, expected in zip(
        binding.runtime.files.content.artifacts, (text.encode(), image, blob)
    ):
        assert record["path"].startswith("inputs/mcp/")
        assert record["sha256"] == hashlib.sha256(expected).hexdigest()
        assert (
            await session.read_bounded(Path(record["path"]), max_bytes=len(expected) + 1)
            == expected
        )
        assert artifacts.store.reference(record["id"])["size"] == len(expected)
    assert (binding.origin / "sample.txt").read_text() == "before\n"
    assert all("saved in workspace" in block.text for block in rendered.content)
    assert result.content[0].text == text  # Keep the original response object intact.
    assert list(artifacts.store.data_root.iterdir()) == []
    state = json.loads((binding.runtime.data_root / "state.json").read_text())
    assert len(state["content"]["artifacts"]) == 3
    restored = ContentLedger(
        binding.runtime.prepared, owner=binding.runtime.files.namespace, state=state["content"]
    )
    assert restored.artifacts == binding.runtime.files.content.artifacts


@pytest.mark.asyncio
async def test_plain_paths_and_resource_links_never_trigger_host_reads(artifacts):
    result = CallToolResult(
        content=[
            TextContent(type="text", text="/unrelated/private"),
            ResourceLink(
                type="resource_link", uri="file:///unrelated/private", name="untrusted-name"
            ),
        ]
    )
    assert await materialize(artifacts, result) is result
    assert not artifacts.binding.runtime.files.content.artifacts
    assert not artifacts.store.data_root.exists()


@pytest.mark.asyncio
async def test_unbound_or_denied_purpose_cannot_materialize(artifacts):
    result = CallToolResult(content=[TextContent(type="text", text="x" * 100)])
    with pytest.raises(PermissionError, match="bound source call"):
        await artifacts.store.materialize("browser", "capture", result)
    returned = await artifacts.store.materialize(
        "unapproved",
        "capture",
        result,
        admission=artifacts.owner.capture(),
        call_id=uuid.uuid4().hex,
    )
    assert returned.content[1].text == result.content[0].text
    assert "not copied" in returned.content[0].text
    assert not getattr(returned, "is_error", False)
    assert not artifacts.store.data_root.exists()


@pytest.mark.asyncio
async def test_host_mcp_result_needs_destination_consent_not_generic_file_permission(artifacts):
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    runtime = ManagedSandbox.__new__(ManagedSandbox)
    runtime.control = artifacts.owner
    runtime._mcp_server_names = {"browser"}
    runtime._mcp_workspace_sources = set()
    artifacts.store.authorize = runtime._authorize_mcp_artifact
    decisions = []

    async def deny(tool, arguments, decision):
        decisions.append((tool, arguments))
        return False

    token = set_tool_permission_context(SimpleNamespace(), approver=deny)
    try:
        result = CallToolResult(content=[TextContent(type="text", text="sensitive result" * 20)])
        returned = await materialize(artifacts, result)
        assert decisions[0][0] == "mcp_artifact_transfer"
        assert decisions[0][1]["destination"]["backend"] == "test"
        assert decisions[0][1]["destination"]["files"][0]["sha256"]
        assert "sensitive result" not in str(decisions)
        assert "not copied" in returned.content[0].text
        assert not artifacts.store.data_root.exists()
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_upload_interruption_cleans_partial_files_and_never_returns_a_reference(
    artifacts, monkeypatch
):
    result = CallToolResult(
        content=[TextContent(type="text", text="a" * 100), TextContent(type="text", text="b" * 100)]
    )
    session = await artifacts.binding.runtime.workspace.start()
    original = session.write
    count = 0

    async def fail(path, source, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise ConnectionError("synthetic transfer interruption")
        await original(path, source, **kwargs)

    monkeypatch.setattr(session, "write", fail)
    with pytest.raises(ConnectionError):
        await materialize(artifacts, result)
    assert not artifacts.binding.runtime.files.content.artifacts
    assert list(artifacts.store.data_root.iterdir()) == []
    assert not await session.ls(Path("inputs/mcp"))


@pytest.mark.asyncio
async def test_changed_epoch_during_upload_cannot_publish_under_new_authority(
    artifacts, monkeypatch
):
    result = CallToolResult(content=[TextContent(type="text", text="x" * 100)])
    session = await artifacts.binding.runtime.workspace.start()
    original = session.write

    async def change(path, source, **kwargs):
        await original(path, source, **kwargs)
        await artifacts.owner.lock_network("policy_changed")
        await artifacts.owner.clear_lock("policy_changed")

    monkeypatch.setattr(session, "write", change)
    with pytest.raises(PermissionError):
        await materialize(artifacts, result)
    assert not artifacts.binding.runtime.files.content.artifacts
    assert not await session.ls(Path("inputs/mcp"))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["base64", "bytes", "count"])
async def test_encoding_size_and_count_limits_precede_remote_publication(artifacts, mode):
    artifacts.store.limits = ArtifactLimits(
        inline_chars=1, max_file_bytes=4, max_batch_bytes=8, max_files=1
    )
    if mode == "base64":
        content = [ImageContent(type="image", data="invalid!", mimeType="image/png")]
    elif mode == "bytes":
        content = [TextContent(type="text", text="large")]
    else:
        content = [TextContent(type="text", text="ab"), TextContent(type="text", text="cd")]
    with pytest.raises(ArtifactError):
        await materialize(artifacts, CallToolResult(content=content))
    assert not artifacts.store.data_root.exists()
    assert not artifacts.binding.runtime.files.content.artifacts


@pytest.mark.asyncio
async def test_expired_and_foreign_generation_artifact_ids_are_rejected(artifacts, monkeypatch):
    from koder_agent.harness.sandbox import artifacts as module

    ticks = [1000.0]
    monkeypatch.setattr(module.time, "time", lambda: ticks[0])
    artifacts.store.limits = replace(artifacts.store.limits, ttl_seconds=1)
    await materialize(artifacts, CallToolResult(content=[TextContent(type="text", text="x" * 100)]))
    record = artifacts.binding.runtime.files.content.artifacts[0]
    assert artifacts.store.reference(record["id"])["expires_at"] == 1001
    ticks[0] = 1002
    with pytest.raises(PermissionError, match="expired"):
        artifacts.store.reference(record["id"])
    ticks[0] = 1000
    record["identity"]["generation"] = "other-generation"
    with pytest.raises(PermissionError, match="different"):
        artifacts.store.reference(record["id"])


@pytest.mark.asyncio
async def test_hook_materializes_full_result_before_text_truncation(artifacts, monkeypatch):
    monkeypatch.setenv("MAX_MCP_OUTPUT_TOKENS", "1000")
    full = "original-content-" * 1000

    async def call_tool(*_args, **_kwargs):
        return CallToolResult(content=[TextContent(type="text", text=full)])

    async def hook(tool, result, **context):
        return await artifacts.store.materialize("browser", tool, result, **context)

    server = SimpleNamespace(
        call_tool=call_tool, _koder_sandbox_owner=artifacts.owner, _koder_materialize_result=hook
    )
    _install_output_truncation(server, "browser")
    result = await server.call_tool("capture", {})
    assert "saved in workspace" in result.content[0].text
    record = artifacts.binding.runtime.files.content.artifacts[0]
    assert record["sha256"] == hashlib.sha256(full.encode()).hexdigest()
    assert record["size"] == len(full)


@pytest.mark.asyncio
async def test_denied_mcp_call_never_reaches_result_hook(artifacts):
    async def denied(*_args, **_kwargs):
        raise PermissionError("MCP tool is denied")

    async def unexpected(*_args, **_kwargs):
        pytest.fail("denied call reached artifact hook")

    server = SimpleNamespace(
        call_tool=denied, _koder_sandbox_owner=artifacts.owner, _koder_materialize_result=unexpected
    )
    _install_output_truncation(server, "browser")
    with pytest.raises(PermissionError, match="MCP tool is denied"):
        await server.call_tool("capture", {})
    assert not artifacts.store.data_root.exists()


@pytest.mark.asyncio
async def test_large_structured_result_is_saved_as_json_with_mcp2_field_names(artifacts):
    value = {"complete": "结构化结果" * 100}
    result = CallToolResult(content=[], structuredContent=value)
    rendered = await materialize(artifacts, result)
    assert (
        getattr(rendered, "structured_content", getattr(rendered, "structuredContent", None))
        is None
    )
    record = artifacts.binding.runtime.files.content.artifacts[0]
    session = await artifacts.binding.runtime.workspace.start()
    data = await session.read_bounded(Path(record["path"]), max_bytes=record["size"] + 1)
    assert json.loads(data) == value
    assert record["mime"] == "application/json"
    assert "saved in workspace" in rendered.content[0].text


@pytest.mark.asyncio
async def test_failed_receipt_write_removes_published_directory(artifacts, monkeypatch):
    async def fail():
        raise OSError("synthetic state write failure")

    monkeypatch.setattr(artifacts.binding.runtime.files, "_persist_content", fail)
    with pytest.raises(OSError):
        await materialize(
            artifacts, CallToolResult(content=[TextContent(type="text", text="x" * 100)])
        )
    assert artifacts.binding.runtime.files.content.artifacts == []
    session = await artifacts.binding.runtime.workspace.start()
    assert not await session.ls(Path("inputs/mcp"))


def test_default_artifact_inline_budget_tracks_configured_mcp_limit(monkeypatch):
    monkeypatch.setenv("MAX_MCP_OUTPUT_TOKENS", "200")
    assert ArtifactLimits().inline_chars == 800
