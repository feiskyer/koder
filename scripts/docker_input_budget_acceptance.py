"""Exercise legacy budget recovery and generation retirement on owned Docker compute."""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import ssl
import subprocess
import sys
import tarfile
import time
import uuid
import weakref
from pathlib import Path
from types import SimpleNamespace

import docker_workspace_acceptance as harness
from docker_git_capability_acceptance import fixture as git_fixture

COUNTERS = ("bytes", "files", "entries", "staging_bytes")
HISTORICAL_REVISION = "a9b1d7a"
OUTPUT = None


def legacy_summary(record):
    """Use a9b1d7a's _save_record four-counter shape, retaining real writer values."""
    return {name: record["input_summary"][name] for name in COUNTERS}


async def verify(base, image, run_id, *_):
    import docker
    from mcp.types import CallToolResult, TextContent

    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.harness.sandbox.artifacts import (
        ArtifactError,
        ArtifactLimits,
        MCPArtifactStore,
    )
    from koder_agent.harness.sandbox.control import SandboxControlRuntime
    from koder_agent.harness.sandbox.egress import EgressGate
    from koder_agent.harness.sandbox.profile import write_json
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    report = {
        "passed": False,
        "run_id": run_id,
        "checks": [],
        "containers": [],
        "volumes": [],
        "temporary_root": str(base),
        "recoveries": [],
        "runtime_cleanup": [],
    }
    OUTPUT.write_text(json.dumps({"passed": False, "run_id": run_id, "status": "started"}) + "\n")
    origin, root = base / "project", base / "workspace"
    origin.mkdir()
    source = origin / "sample.txt"
    source.write_text("original\n")
    history = EnhancedSQLiteSession("legacy-budget", db_path=base / "history.sqlite")
    secret = "synthetic-budget-git-" + run_id
    upstream = git_fixture(base, secret)
    vault = SecretStore(base / "vault.enc")
    await vault.unlock(UnlockSource.passphrase(b"synthetic-budget-vault"))
    await vault.put(CredentialRecord(SecretRef("fixture/git-budget"), secret))
    controls = SandboxControlRuntime(audit_path=base / "audit.sqlite", vault=vault)

    async def resolve(host, port):
        assert host == "git.test" and port == upstream.server.server_port
        return ("127.0.0.1",)

    controls._egress = EgressGate(
        vault, ssl_context=ssl.create_default_context(cafile=upstream.certificate), resolver=resolve
    )
    api = docker.from_env()
    runtime = store = None
    refs = []
    volume_owners = {}
    repository = Path(__file__).resolve().parents[1]
    historical_revision = subprocess.check_output(
        ["git", "rev-parse", HISTORICAL_REVISION], cwd=repository, text=True
    ).strip()
    writer_paths = ["manifest.py", "capabilities.py", "artifacts.py", "sdk_binding.py"]
    report["historical_writer"] = {
        "revision": historical_revision,
        "files": {
            name: hashlib.sha256(
                subprocess.check_output(
                    ["git", "show", f"{historical_revision}:koder_agent/harness/sandbox/{name}"],
                    cwd=repository,
                )
            ).hexdigest()
            for name in writer_paths
        },
        "conversion": "Only input_summary is projected to the historical four counters. Package, artifact, control and snapshot records come from real current production writers; legacy MCP publication intentionally has no shared InputBudget, as in a9b1d7a.",
    }
    source_paths = [
        "scripts/docker_input_budget_acceptance.py",
        "scripts/docker_git_capability_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name
            for name in [*writer_paths, "input_migration.py", "control.py", "runtime_inputs.py"]
        ],
    ]
    report["runtime"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("openai-agents", "docker", "mcp", "openai", "litellm", "anyio")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
            for name in source_paths
        },
        "image_id": api.images.get(image).id,
        "docker_version": api.version()["Version"],
        "daemon_id": api.info()["ID"],
    }

    async def approve(*args, **kwargs):
        return True

    token = set_tool_permission_context(
        PermissionService.default(workspace_root=origin, mode=PermissionMode.BYPASS),
        approver=approve,
    )

    def remember_resources(current):
        adapter = current.backend_control
        if adapter is None or current.control is None:
            return
        generation = current.control.identity.generation
        created = getattr(adapter, "created_container", None)
        if created is not None and created.id not in report["containers"]:
            report["containers"].append(created.id)
        for name in adapter.volume_mounts:
            if name not in volume_owners:
                report["volumes"].append(name)
                volume_owners[name] = generation

    async def start():
        current = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            data_root=root,
            control_runtime=controls,
            allowed_tools=[
                SimpleNamespace(name=name)
                for name in ("read_file", "write_file", "run_shell", "shell_output")
            ],
            overrides={
                "enabled": True,
                "version": 1,
                "backend": "docker",
                "skills": {"inherit": False},
                "memory": False,
                "network": {
                    "mode": "disabled",
                    "transport": "proxy",
                    "setup": {
                        "mode": "restricted",
                        "allowedHosts": ["git.test"],
                        "rules": [
                            {
                                "id": "budget-git",
                                "host": "git.test",
                                "port": upstream.server.server_port,
                                "methods": ["GET", "POST"],
                                "pathPrefixes": ["/fixture.git"],
                                "allowedNetworks": ["127.0.0.1/32"],
                            }
                        ],
                    },
                },
                "credentials": {
                    "bindings": [
                        {
                            "id": "budget-git",
                            "kind": "host_auth",
                            "source": {"secretRef": "vault://fixture/git-budget"},
                            "allowedHosts": ["git.test"],
                            "phases": ["setup"],
                        }
                    ]
                },
                "manifest": {
                    "entries": {
                        "fixture-source": {
                            "type": "git_repo",
                            "host": f"git.test:{upstream.server.server_port}",
                            "repo": "fixture",
                            "ref": "main",
                            "subpath": "library/git-fixture",
                        }
                    }
                },
                "capabilities": {"fixture": {"manifestTarget": "fixture-source"}},
                "limits": {
                    "workspaceTtlSeconds": 600,
                    "inputs": {"maxBytes": 16384, "maxFileBytes": 16384},
                },
                "clientOptions": {"image": image, "labels": {harness.LABEL: run_id}},
            },
        )
        refs.extend((weakref.ref(current),))
        try:
            await current.prepare()
        except BaseException:
            remember_resources(current)
            await current.aclose()
            raise
        session = await current.workspace.start()
        remember_resources(current)
        assert session.state.container_id in report["containers"]
        generation = current.control.identity.generation
        allocation = json.loads((root / "allocations" / f"{generation}.json").read_text())
        assert allocation["resource_ids"]["container_id"] == session.state.container_id
        assert allocation["backend_context"]["daemon_id"] == report["runtime"]["daemon_id"]
        report["recoveries"].append(
            {
                "generation": generation,
                "container_id": session.state.container_id,
                "absolute_expires_at": current.control.absolute_expires_at,
                "observed_at": time.time(),
                "allocation": allocation,
                "input_summary": current.prepared.input_budget.summary(),
            }
        )
        return current

    def artifacts(current, *, legacy=False):
        return MCPArtifactStore(
            files=current.files,
            owner=current.control,
            data_root=root / "mcp-staging",
            authorize=approve,
            limits=ArtifactLimits(inline_chars=1),
            input_budget=None if legacy else current.prepared.input_budget,
        )

    async def transfer(current, target, text):
        return await target.materialize(
            "fixture",
            "produce",
            CallToolResult(content=[TextContent(type="text", text=text)]),
            admission=current.control.capture(),
            call_id=uuid.uuid4().hex,
        )

    async def shell(current, code):
        result = await current.execute_owned_argv(["python3", "-c", code])
        assert result.exit_code == 0
        return result.stdout.decode().strip()

    async def closed_record(current, label):
        generation = current.control.identity.generation
        await current.aclose()
        record = json.loads((root / "state.json").read_text())
        descriptor = record["sandbox_state"]["snapshot"]
        path = root / "snapshots" / (descriptor["id"] + ".tar")
        with tarfile.open(path) as archive:
            names = [member.name for member in archive.getmembers()]
        allocation = json.loads((root / "allocations" / (generation + ".json")).read_text())
        assert allocation["request_state"] == "deleted"
        assert allocation["stop_result"]["status"] == "confirmed-deleted"
        report["runtime_cleanup"].append(
            {
                "label": label,
                "generation": generation,
                "volume_ids": [
                    name for name, owner in volume_owners.items() if owner == generation
                ],
                "allocation": allocation,
                "snapshot": {
                    "id": descriptor["id"],
                    "size": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "members": names,
                },
            }
        )
        return record

    def check_deadline(current, original):
        assert original is not None and math.isfinite(original) and original > time.time()
        assert current.control.absolute_expires_at == original

    async def check_git(current, initial_records):
        packages = current.capability_packages.saved_state()["packages"]
        assert set(packages) == {"git:fixture-source", "fixture"}, packages.keys()
        for name, record in packages.items():
            assert record["git_commit"] == upstream.first
            assert record["files"] == initial_records[name]["files"]
            assert (
                await current.files._read_bytes(record["root"] + "/version.txt") == b"version-one"
            )
        assert len(upstream.observed) == report["git"]["initial_request_count"]
        return packages

    try:
        runtime = await start()
        await shell(
            runtime, "from pathlib import Path;Path('sample.txt').write_text('workspace edit')"
        )
        original_usage = runtime.prepared.input_budget.summary().copy()
        original_deadline = runtime.control.absolute_expires_at
        check_deadline(runtime, original_deadline)
        git_records = runtime.capability_packages.saved_state()["packages"]
        canonical, derived = git_records["git:fixture-source"], git_records["fixture"]
        assert canonical["files"] == derived["files"]
        assert canonical["root"] != derived["root"]
        git_bytes = sum(item["size"] for item in canonical["files"].values())
        assert original_usage["bytes"] == len("original\n") + git_bytes
        assert original_usage["files"] == 1 + len(canonical["files"])
        report["git"] = {
            "commit": upstream.first,
            "canonical_bytes": git_bytes,
            "canonical_and_derived_records": git_records,
            "initial_request_count": len(upstream.observed),
            "original_budget": original_usage,
        }
        assert upstream.observed and all(
            item["authenticated"] and not item["proxy_auth_forwarded"] for item in upstream.observed
        )
        # Match a9b1d7a: MCP content had its own ledger, outside the shared budget.
        store = artifacts(runtime, legacy=True)
        await transfer(runtime, store, "legacy artifact")
        deleted = runtime.files.content.artifacts[-1].copy()
        await shell(
            runtime, "from pathlib import Path;Path(" + repr("../" + deleted["path"]) + ").unlink()"
        )
        assert (
            await shell(
                runtime,
                "from pathlib import Path;print(Path("
                + repr("../" + deleted["path"])
                + ").exists())",
            )
            == "False"
        )
        assert runtime.prepared.input_budget.summary() == original_usage
        record = await closed_record(runtime, "legacy-produced")
        assert record["content"]["artifacts"] == [deleted]
        assert not any(
            name == deleted["path"] or name.endswith("/" + deleted["path"])
            for name in report["runtime_cleanup"][-1]["snapshot"]["members"]
        )
        store = runtime = None
        path = root / "state.json"
        record["input_summary"] = legacy_summary(record)
        write_json(path, record)
        report["legacy_record_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["deleted_artifact"] = deleted
        report["legacy_input_summary"] = record["input_summary"].copy()
        # Changed host and remote sources must not replace recovered historical inputs.
        (origin / "host-only-after-close.txt").write_text("outside saved inputs\n" * 2000)
        upstream.select(upstream.second)

        runtime = await start()
        budget = runtime.prepared.input_budget
        assert budget.known and budget.migrated_from
        expected = {
            "bytes": original_usage["bytes"] + len("legacy artifact"),
            "files": original_usage["files"] + 1,
            "entries": original_usage["entries"] + 2,
            "staging_bytes": original_usage["staging_bytes"] + len("legacy artifact"),
        }
        assert all(getattr(budget, name) == value for name, value in expected.items())
        check_deadline(runtime, original_deadline)
        await check_git(runtime, git_records)
        assert (
            await shell(
                runtime,
                "from pathlib import Path;print(Path('host-only-after-close.txt').exists())",
            )
            == "False"
        )
        assert (
            await shell(
                runtime,
                "from pathlib import Path;print(Path("
                + repr("../" + deleted["path"])
                + ").exists())",
            )
            == "False"
        )
        assert (
            await shell(runtime, "from pathlib import Path;print(Path('sample.txt').read_text())")
            == "workspace edit"
        )
        assert source.read_text() == "original\n"
        store = artifacts(runtime)
        restored_summary = budget.summary().copy()
        assert restored_summary["migration_source_format"] == "pre-generation-inputs"
        assert restored_summary["migration_algorithm_version"] == 1
        remaining = budget.maximum_file_bytes(budget.limits.max_file_bytes)
        assert remaining > 0
        try:
            await transfer(runtime, store, "x" * (remaining + 1))
        except ArtifactError as error:
            assert "input budget" in str(error)
        else:
            raise AssertionError("restored remaining input allowance was not enforced")
        assert budget.summary() == restored_summary
        await transfer(runtime, store, "x" * remaining)
        assert budget.bytes == budget.limits.max_bytes
        full_summary = budget.summary().copy()
        report["migrated_budget"] = {
            "expected_counters": expected,
            "summary": restored_summary,
            "new_input_bytes": remaining,
            "remaining_plus_one_rejected": True,
            "after_new_input": full_summary,
            "deleted_usage_retained": True,
        }
        await runtime.export(["sample.txt"])
        assert source.read_text() == "workspace edit"
        report["checks"].append(
            "real canonical Git/derived and MCP writer records migrate after normal Docker close without Git refetch, host reimport or finite TTL extension"
        )
        report["checks"].append(
            "deleted legacy artifact consumption remains; remaining+1 input is rejected and the exact remaining allowance succeeds"
        )
        record = await closed_record(runtime, "migrated-plus-new-input")
        store = runtime = None
        assert record["input_summary"]["migrated_from"]
        assert record["input_summary"] == full_summary

        runtime = await start()
        check_deadline(runtime, original_deadline)
        await check_git(runtime, git_records)
        assert runtime.prepared.input_budget.summary() == full_summary
        report["current_format_restore"] = runtime.prepared.input_budget.summary()
        record = await closed_record(runtime, "current-format-idempotent")
        runtime = None
        # Deliberately damaged old evidence, not a claimed complete historical writer.
        record["input_summary"] = legacy_summary(record)
        del record["input_summary"]["staging_bytes"]
        write_json(path, record)

        runtime = await start()
        assert not runtime.prepared.input_budget.known
        check_deadline(runtime, original_deadline)
        await check_git(runtime, git_records)
        assert (
            await shell(runtime, "from pathlib import Path;print(Path('sample.txt').read_text())")
            == "workspace edit"
        )
        store = artifacts(runtime)
        try:
            await transfer(runtime, store, "must remain denied")
        except ArtifactError as error:
            assert "saved input budget is unknown" in str(error)
        else:
            raise AssertionError("unknown legacy accounting admitted new input")
        await runtime.export(["sample.txt"])
        report["unknown_budget"] = {
            "known": runtime.prepared.input_budget.known,
            "summary": runtime.prepared.input_budget.summary(),
            "new_input_rejected": True,
            "existing_read_export": True,
        }
        await closed_record(runtime, "unknown-readable-exportable")
        store = runtime = None
        report["checks"].append(
            "incomplete old evidence keeps existing Docker files readable/exportable but refuses new input"
        )
        async with asyncio.timeout(5):
            while any(ref() is not None for ref in refs):
                gc.collect()
                await asyncio.sleep(0.01)
        assert not controls.workspaces and not controls.pending_cleanup
        assert len(controls.closed) == 4
        report["checks"].append(
            "all four actual compute owners are collectible while the session control runtime stays alive"
        )
        report["passed"] = True
    except Exception as error:
        import traceback

        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
    finally:
        try:
            if runtime is not None:
                await runtime.aclose()
        finally:
            try:
                await controls.aclose()
            finally:
                await asyncio.to_thread(upstream.server.shutdown)
                upstream.server.server_close()
                await asyncio.to_thread(upstream.thread.join)
        report["git_requests"] = upstream.observed
        report["fixture_cleanup"] = {
            "server_thread_stopped": not upstream.thread.is_alive(),
            "vault_locked": not vault.is_unlocked,
        }
        history.close()
        reset_tool_permission_context(token)
        remaining = api.containers.list(all=True, filters={"label": f"{harness.LABEL}={run_id}"})
        for container in remaining:
            container.remove(force=True)
        if remaining:
            report["passed"] = False
            report["cleanup_fallback_containers"] = [container.id for container in remaining]
        for identifier in report["containers"]:
            try:
                api.containers.get(identifier)
            except docker.errors.NotFound:
                continue
            raise AssertionError("owned container still exists")
        for name in report["volumes"]:
            try:
                volume = api.volumes.get(name)
            except docker.errors.NotFound:
                continue
            assert (volume.attrs.get("Labels") or {}).get(
                "io.koder.workspace-control"
            ) == volume_owners[name]
            volume.remove()
            report["passed"] = False
            report.setdefault("cleanup_fallback_volumes", []).append(name)
        report["cleanup_confirmed"] = True
        api.close()
        OUTPUT.with_suffix(".resources.json").write_text(
            json.dumps(
                {
                    key: report.get(key)
                    for key in (
                        "run_id",
                        "containers",
                        "volumes",
                        "runtime_cleanup",
                        "cleanup_confirmed",
                        "cleanup_fallback_containers",
                        "cleanup_fallback_volumes",
                        "fixture_cleanup",
                    )
                },
                indent=2,
            )
            + "\n"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path, required=True)
    options, _ = parser.parse_known_args()
    OUTPUT = options.output.resolve()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    harness.verify = verify
    result = harness.main()
    completed = json.loads(OUTPUT.read_text())
    completed["temporary_root_removed"] = not Path(completed["temporary_root"]).exists()
    completed["invocation"] = sys.argv
    OUTPUT.write_text(json.dumps(completed, indent=2) + "\n")
    sys.exit(result)
