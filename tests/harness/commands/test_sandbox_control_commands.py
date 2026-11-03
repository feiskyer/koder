from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.commands.sandbox_control import network_summary
from koder_agent.harness.sandbox.control import StopResult
from koder_agent.harness.sandbox.policy import SandboxPolicy


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [[], ["node", "worker"]])
async def test_maintenance_slash_dispatch_preserves_quoted_command(prefix):
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    dispatch = AsyncMock(return_value="maintenance result")
    handler.commands = {"sandbox": dispatch}
    command = "/sandbox " + " ".join([*prefix, "setup", "--", "sh", "-c"])
    result = await handler.handle_slash_input(command + " 'printf installed > file.txt'", None)
    assert result == "maintenance result"
    dispatch.assert_awaited_once_with(
        None, [*prefix, "setup", "--", "sh", "-c", "printf installed > file.txt"]
    )


@pytest.mark.asyncio
async def test_maintenance_command_preserves_argv_timeout_and_observed_result(tmp_path):
    from koder_agent.harness.commands.sandbox_control import maintenance_command
    from koder_agent.harness.sandbox.control import MaintenanceRecord

    record = MaintenanceRecord(
        "approved",
        1,
        2,
        stage="complete",
        setup_outcome="success",
        exit_code=0,
        cleanup_outcome="confirmed",
    )
    sandbox = SimpleNamespace(
        control=SimpleNamespace(maintenance=record),
        workspace=object(),
        data_root=tmp_path,
        maintain=AsyncMock(return_value=record),
    )
    result = await maintenance_command(
        sandbox, ["--timeout", "2.5", "--", "python3", "file with spaces.py"]
    )
    sandbox.maintain.assert_awaited_once_with(("python3", "file with spaces.py"), timeout=2.5)
    assert "setup: success; exit_code: 0" in result
    assert "process_cleanup: confirmed" in result
    assert await maintenance_command(sandbox, ["--status"]) == result.split("\nworkspace_saved:")[0]


@pytest.mark.asyncio
async def test_configured_fetch_selection_shows_scope_and_reports_transfer_result(tmp_path):
    from koder_agent.harness.commands.sandbox_control import maintenance_command
    from koder_agent.harness.sandbox.config import BootstrapStep
    from koder_agent.harness.sandbox.control import MaintenanceRecord

    step = BootstrapStep(
        "fetch_artifact",
        "host_tools",
        rule_id="assets",
        path="one.bin",
        destination="repo/one.bin",
        sha256="a" * 64,
        max_bytes=64,
    )
    sandbox = SimpleNamespace(
        control=SimpleNamespace(
            maintenance=None, plan=SimpleNamespace(config=SimpleNamespace(bootstrap=(step,)))
        ),
        workspace=object(),
        data_root=tmp_path,
        files=SimpleNamespace(
            content=SimpleNamespace(fetches=[], package_preparations=[], package_refreshes=[])
        ),
    )

    async def maintain(*, bootstrap_step, timeout):
        assert bootstrap_step == 1 and timeout == 3
        sandbox.control.maintenance = MaintenanceRecord(
            "fetch-operation",
            1,
            2,
            stage="complete",
            setup_outcome="success",
            cleanup_outcome="confirmed",
            exit_code=0,
        )
        sandbox.files.content.fetches.append(
            {
                "maintenance_operation_id": "fetch-operation",
                "status": "applied",
                "path": "repo/one.bin",
                "size": 7,
            }
        )

    sandbox.maintain = AsyncMock(side_effect=maintain)
    listing = await maintenance_command(sandbox, ["--list"])
    assert "1. fetch_artifact" in listing and "rule=assets" in listing
    assert "destination=repo/one.bin" in listing and "sha256=" + "a" * 64 in listing
    sandbox.maintain.assert_not_awaited()
    result = await maintenance_command(sandbox, ["--timeout", "3", "--step", "1"])
    assert "setup: success; fetch: applied" in result
    assert "file: repo/one.bin; bytes: 7" in result and "exit_code:" not in result
    assert "fetch: applied" in await maintenance_command(sandbox, ["--status"])
    sandbox.maintain.assert_awaited_once()


@pytest.mark.asyncio
async def test_package_preparation_command_binds_batch_and_selected_packages(tmp_path):
    from koder_agent.harness.commands.sandbox_control import maintenance_command
    from koder_agent.harness.sandbox.control import MaintenanceRecord

    identifier = "a" * 32
    control = SimpleNamespace(maintenance=None)
    content = SimpleNamespace(fetches=[], package_preparations=[], package_refreshes=[])

    async def prepare(batch_id, package_ids, *, timeout):
        assert batch_id == identifier and package_ids == ["tools", "docs"] and timeout == 5
        control.maintenance = MaintenanceRecord(
            identifier, 1, 2, stage="complete", setup_outcome="success", cleanup_outcome="confirmed"
        )
        content.package_preparations.append(
            {"id": identifier, "status": "complete", "packages": {name: {} for name in package_ids}}
        )

    sandbox = SimpleNamespace(
        control=control,
        workspace=object(),
        files=SimpleNamespace(content=content),
        data_root=tmp_path,
        prepare_packages=AsyncMock(side_effect=prepare),
        maintain=AsyncMock(),
    )
    result = await maintenance_command(
        sandbox, ["--timeout", "5", "--package", "tools", "docs", "--batch", identifier]
    )
    sandbox.prepare_packages.assert_awaited_once_with(identifier, ["tools", "docs"], timeout=5)
    sandbox.maintain.assert_not_awaited()
    assert "preparation: complete" in result and "packages: tools, docs" in result
    assert "exit_code:" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args", [["python3", "job.py"], ["--timeout", "invalid", "--", "job"], ["--step", "one"]]
)
async def test_invalid_maintenance_command_does_not_start_work(args):
    from koder_agent.harness.commands.sandbox_control import maintenance_command

    sandbox = SimpleNamespace(
        control=SimpleNamespace(maintenance=None), workspace=object(), maintain=AsyncMock()
    )
    assert (await maintenance_command(sandbox, args)).startswith("Usage:")
    sandbox.maintain.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_maintenance_command_reports_exit_and_preservation_separately(tmp_path):
    from koder_agent.harness.commands.sandbox_control import maintenance_command
    from koder_agent.harness.sandbox.control import MaintenanceRecord

    record = MaintenanceRecord(
        "failed-install",
        1,
        2,
        stage="failed",
        setup_outcome="failed",
        exit_code=7,
        cleanup_outcome="confirmed",
        reason="setup_failed",
    )
    sandbox = SimpleNamespace(
        control=SimpleNamespace(maintenance=record),
        workspace=object(),
        data_root=tmp_path,
        maintain=AsyncMock(side_effect=PermissionError("maintenance setup exited with status 7")),
    )
    result = await maintenance_command(sandbox, ["--", "failed-install"])
    assert "setup: failed; exit_code: 7" in result
    assert "process_cleanup: confirmed" in result
    assert "workspace_saved: unknown" in result and "host_exported: unknown" in result


def test_network_summary_distinguishes_requested_from_not_started_enforcement():
    policy = SandboxPolicy.from_config({"enabled": True, "version": 1, "backend": "docker"})
    summary = network_summary(policy=policy)
    assert "phase: not-started" in summary
    assert "not yet verified" in summary
    assert "model_admission: false" in summary


def test_network_summary_discloses_native_subnets_and_credential_delivery():
    from tests.harness.sandbox.test_egress import binding

    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "version": 1,
            "backend": "vercel",
            "network": {
                "transport": "native",
                "mode": "restricted",
                "subnets": {"allow": ["192.0.2.0/24"], "deny": ["192.0.2.1/32"]},
            },
            "credentials": {
                "bindings": [{**binding(kind="host_auth"), "delivery": "provider_native"}]
            },
        }
    )
    summary = network_summary(policy=policy)
    assert "allowed subnets: 192.0.2.0/24" in summary
    assert "denied subnets: 192.0.2.1/32" in summary
    assert "raw subnet traffic bypasses HTTP transforms" in summary
    assert "delivery: provider_native" in summary
    assert "HTTPS on any port" in summary and "Vercel control plane" in summary
    assert "no per-request Koder audit" in summary


def test_network_summary_uses_active_coverage_and_correlated_credential_grants():
    from dataclasses import replace

    from koder_agent.harness.sandbox.authority import constrain_plan
    from koder_agent.harness.sandbox.control import ExecutionPlan
    from tests.harness.sandbox.test_egress import binding

    declared = SandboxPolicy.from_config(
        {
            "enabled": True,
            "version": 1,
            "backend": "docker",
            "network": {"mode": "enabled", "toolCoverage": "managed"},
            "credentials": {
                "bindings": [
                    {
                        **binding(kind="host_auth"),
                        "phases": ["setup", "run"],
                        "allowedHosts": ["a.test", "b.test"],
                    }
                ]
            },
        }
    )
    inherited = SandboxPolicy.from_config(
        {
            "enabled": True,
            "version": 1,
            "network": {"toolCoverage": "complete"},
            "credentials": {
                "bindings": [
                    {
                        **binding(kind="host_auth"),
                        "id": "first",
                        "phases": ["setup"],
                        "allowedHosts": ["a.test"],
                    },
                    {
                        **binding(kind="host_auth"),
                        "id": "second",
                        "phases": ["run"],
                        "allowedHosts": ["b.test"],
                    },
                ]
            },
        }
    )
    own = ExecutionPlan("docker", "own", declared.enhancement, "HostToolsOnly")
    parent = replace(own, policy_digest="parent", config=inherited.enhancement)
    plan = constrain_plan(own, bounds=(parent,))
    owner = SimpleNamespace(
        plan=plan,
        phase="RUN",
        model_allowed=True,
        epoch=4,
        lock_reasons=set(),
        idle_expires_at=None,
        absolute_expires_at=None,
        stop_result=None,
    )
    summary = network_summary(SimpleNamespace(policy=declared, control=owner))
    assert "tool_coverage: complete" in summary
    assert "Inherited layer 1 (parent)" in summary
    assert "native authority: none (broker or unknown provenance)" in summary
    assert "setup/a.test/auth" in summary and "run/b.test/auth" in summary
    assert "setup/b.test/auth" not in summary and "run/a.test/auth" not in summary


@pytest.mark.asyncio
async def test_stop_does_not_initialize_agent_or_wait_for_model(monkeypatch):
    control = SimpleNamespace(
        emergency_stop=AsyncMock(return_value=StopResult("unconfirmed", "timed-out"))
    )
    scheduler = SimpleNamespace(
        sandbox=SimpleNamespace(control=control),
        composition=None,
        agent_definition=None,
        settings_origin=None,
        _ensure_agent_initialized=AsyncMock(side_effect=AssertionError("must not initialize")),
    )
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    result = await handler._execute_sandbox(scheduler, ["stop"])
    assert "unconfirmed" in result and "timed-out" in result
    control.emergency_stop.assert_awaited_once()
    scheduler._ensure_agent_initialized.assert_not_awaited()


@pytest.mark.asyncio
async def test_all_owned_stop_uses_same_process_registry():
    runtime = SimpleNamespace(
        stop_all=AsyncMock(return_value=[StopResult("confirmed-deleted", "removed")])
    )
    service = SimpleNamespace(sandbox_runtime=runtime)
    scheduler = SimpleNamespace(
        sandbox=None,
        composition=None,
        agent_definition=None,
        settings_origin=None,
        _agent_service=service,
    )
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    result = await handler._execute_sandbox(scheduler, ["stop", "--all-owned"])
    assert "confirmed-deleted" in result
    runtime.stop_all.assert_awaited_once()


def test_compute_exposure_summary_never_prints_env_or_mount_credential_values():
    from koder_agent.harness.commands.sandbox_control import compute_exposure_summary

    policy = SimpleNamespace(
        raw={
            "manifest": {
                "environment": {
                    "value": {
                        "LITERAL": "synthetic-literal-secret",
                        "REFERENCE": {"$env": "SYNTHETIC_SECRET"},
                    }
                }
            },
            "clientOptions": {"env": {"OTHER": "synthetic-provider-secret"}},
            "mountCredentialExposure": {"mountScoped": ["private-mount"], "broad": []},
        }
    )
    result = compute_exposure_summary(policy)
    assert "$env=1" in result
    assert "mountScoped=1" in result
    assert "session environment" in result and "visible in compute" in result
    assert "does not remove values already copied" in result
    assert "synthetic-literal-secret" not in result
    assert "synthetic-provider-secret" not in result
    assert "SYNTHETIC_SECRET" not in result
    assert "private-mount" not in result


def test_workspace_details_show_mcp_placement_and_input_package_versions():
    from koder_agent.harness.commands.sandbox_control import workspace_details

    sandbox = SimpleNamespace(
        origin="/project",
        cwd="repo",
        recovery_record=None,
        prepared=SimpleNamespace(
            manifest=SimpleNamespace(root="/compute"),
            source_roots={"repo": "/project"},
            input_summary_known=True,
            input_bytes=24,
            input_files=2,
            input_entries=3,
        ),
        files=SimpleNamespace(content=SimpleNamespace(revision=7)),
        capability_packages=SimpleNamespace(
            saved_state=lambda: {
                "packages": {
                    "analysis": {
                        "root": "skills/analysis",
                        "revision": "source-v1",
                        "preparation_revision": "prepared-v2",
                    },
                }
            }
        ),
        _mcp_owners=[
            SimpleNamespace(
                servers=[
                    SimpleNamespace(name="browser", _koder_mcp_location="host"),
                    SimpleNamespace(name="index", _koder_mcp_location="workspace"),
                ]
            )
        ],
    )
    result = workspace_details(sandbox)
    for expected in (
        "MCP browser: host",
        "MCP index: workspace",
        "independent host effects",
        "input_budget: known",
        "input_bytes: 24",
        "input_files: 2",
        "input_entries: 3",
        "content_revision: 7",
        "source_revision=source-v1",
        "prepared_revision=prepared-v2",
    ):
        assert expected in result
    sandbox.prepared.input_summary_known = False
    sandbox.recovery_record = {"input_summary": None}
    assert "input_bytes: unknown" in workspace_details(sandbox)


@pytest.mark.parametrize(
    "summary,prepared,known",
    [
        ({"bytes": 0, "files": 0, "entries": 0}, SimpleNamespace(input_summary_known=False), False),
        ({"bytes": 0, "files": 0, "entries": 0}, None, False),
        (
            {
                "scope": "generation-inputs",
                "bytes": 7,
                "files": 1,
                "entries": 2,
                "staging_bytes": 7,
            },
            None,
            True,
        ),
        (
            {
                "scope": "generation-inputs",
                "bytes": 7,
                "files": 1,
                "entries": 2,
                "staging_bytes": 7,
            },
            SimpleNamespace(input_summary_known=False),
            False,
        ),
    ],
)
def test_workspace_budget_status_uses_current_or_validated_saved_accounting(
    summary, prepared, known
):
    from koder_agent.harness.commands.sandbox_control import workspace_details

    result = workspace_details(
        SimpleNamespace(prepared=prepared, recovery_record={"input_summary": summary})
    )
    assert f"input_budget: {'known' if known else 'unknown'}" in result
    for key in ("bytes", "files", "entries"):
        assert f"input_{key}: {summary[key] if known else 'unknown'}" in result
    assert ("start a new generation before adding inputs" in result) is not known


def test_preservation_summaries_distinguish_snapshot_artifact_and_partial_export_receipts():
    from koder_agent.harness.commands.sandbox_control import preservation_receipts

    record = {
        "status": "closed",
        "sandbox_state": {"snapshot": {"id": "snapshot-one"}},
        "snapshots": {"snapshot-one": {"checkpoint": 3}},
        "content": {
            "artifacts": [{"id": "artifact-one"}],
            "exports": [
                {"items": [{"status": "applied"}, {"status": "unknown"}]},
            ],
        },
    }
    result = preservation_receipts(record)
    assert "workspace_saved: snapshot receipt snapshot-one" in result
    assert "artifact_saved: unknown" in result
    assert "no independent durable artifact save receipt" in result
    assert "host_exported: applied=1, unknown=1" in result
    assert "latest state unknown; last snapshot receipt" in preservation_receipts(
        record, stopping=True
    )
    record["snapshots"] = {}
    assert (
        "workspace_saved: unknown (closed status has no snapshot receipt)"
        in preservation_receipts(record)
    )


@pytest.mark.asyncio
async def test_workspace_and_native_close_use_persisted_receipts(tmp_path):
    import json

    from koder_agent.harness.commands.sandbox_control import workspace_summary
    from koder_agent.harness.sandbox.native_commands import execute_native_command

    record = {
        "status": "closed",
        "sandbox_state": {"snapshot": {"id": "real-receipt"}},
        "snapshots": {"real-receipt": {"checkpoint": 2}},
        "content": {"exports": []},
    }
    (tmp_path / "state.json").write_text(json.dumps(record))
    sandbox = SimpleNamespace(
        state=SimpleNamespace(backend="docker"),
        workspace=None,
        status="closed",
        data_root=tmp_path,
        policy=SimpleNamespace(raw={}),
    )
    result = await workspace_summary(sandbox, node="root/worker")
    assert "workspace_started: false" in result
    assert "Host files are unchanged until" in result
    assert "Host MCP and host hooks" in result
    assert "workspace_saved: snapshot receipt real-receipt" in result
    graph = SimpleNamespace(
        data_root=tmp_path, nodes={"root/worker": SimpleNamespace(sandbox=sandbox)}
    )
    scheduler = SimpleNamespace(
        composition=graph, close_sandbox=AsyncMock(), reset_agent=AsyncMock()
    )
    result = await execute_native_command(scheduler, scheduler, ["close"], render_output=False)
    assert "Native workspaces closed; recovery state:" in result
    assert (
        "node: root/worker" in result and "workspace_saved: snapshot receipt real-receipt" in result
    )
    assert "artifact_saved: unsaved" in result and "host_exported: none" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["/sandbox bridge", "/sandbox node worker bridge"])
async def test_bridge_slash_dispatch_preserves_json_sources_and_arguments(prefix):
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    dispatch = AsyncMock(return_value="dispatched")
    handler.commands = {"sandbox": dispatch}
    sources = '{"file":{"path":"file with spaces.csv"}}'
    arguments = '{"edits":[{"oldText":"one value","newText":"two values"}]}'
    assert (
        await handler.handle_slash_input(
            f"{prefix} call mcp__files__edit_file filesystem.edit_file '{sources}' '{arguments}'",
            None,
        )
        == "dispatched"
    )
    args = dispatch.call_args.args[1]
    assert args[-2:] == [sources, arguments]


@pytest.mark.asyncio
async def test_bridge_call_does_not_enter_a_paused_native_graph(monkeypatch):
    import koder_agent.harness.commands.sandbox_control as commands

    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    handler.interactive_prompt = SimpleNamespace()
    selected = SimpleNamespace(control=object(), files=object())
    graph = SimpleNamespace(pending_run=object(), operator_hooks=AsyncMock())
    scheduler = SimpleNamespace(
        sandbox=selected,
        composition=graph,
        dev_agent=object(),
        hooks=object(),
        permission_service=None,
        approver=AsyncMock(return_value=True),
    )
    call = AsyncMock()
    monkeypatch.setattr(commands, "bridge_command", call)
    result = await handler._execute_sandbox(
        scheduler, ["bridge", "call", "mcp__files__edit_file", "filesystem.edit_file", "{}", "{}"]
    )
    assert "paused native SDK run" in result
    call.assert_not_awaited()
    graph.operator_hooks.assert_not_called()
