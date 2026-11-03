"""Exercise managed SETUP fetch accounting and reconciliation on real Docker files."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
import tarfile
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from docker_maintenance_checks import proxy_upstream


async def verify_setup_fetch(*, base, workspace, report, client, run_as=None):
    import docker

    from koder_agent.harness.commands.sandbox_control import preservation_receipts
    from koder_agent.harness.sandbox.control import Phase
    from koder_agent.harness.sandbox.setup_fetch import SetupFetchError

    repository = Path(__file__).resolve().parents[1]
    sources = [
        "scripts/docker_setup_fetch_checks.py",
        "scripts/docker_workspace_acceptance.py",
        "scripts/docker_maintenance_checks.py",
        "scripts/docker_egress_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in (
                "setup_fetch",
                "maintenance",
                "sdk_binding",
                "content",
                "manifest",
                "egress",
                "control",
            )
        ],
    ]
    report["fetch_runtime"] = {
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
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "docker_version": client.version()["Version"],
        "daemon_id": client.info()["ID"],
        "configured_run_as": run_as,
    }
    origin = base / "project"
    host_files = list(origin.iterdir())
    assert all(path.is_file() for path in host_files)
    base_bytes = sum(path.stat().st_size for path in host_files)
    destination = "repo/fetched.whl"

    async with proxy_upstream(base, report) as peer:
        payload = peer.wheel.read_bytes()
        digest, size = hashlib.sha256(payload).hexdigest(), len(payload)
        network = {**peer.network, "transport": "host_tools"}
        step = {
            "kind": "fetch_artifact",
            "network": "host_tools",
            "ruleId": "wheel",
            "path": peer.path.lstrip("/"),
            "query": {},
            "sha256": digest,
            "maxBytes": size,
            "destination": destination,
            "timeoutSeconds": 10,
        }
        report["fetch_plan"] = {
            "execution": "Host EgressGate fetch; Docker compute has network none",
            "network": network,
            "bootstrap_step_1": step,
            "source_outside_project": not peer.wheel.is_relative_to(origin),
        }
        try:
            runtime = await workspace(
                "setup-fetch",
                version=1,
                network=network,
                memory=False,
                skills={"inherit": False},
                limits={"workspaceTtlSeconds": 300},
                **({"runAs": run_as} if run_as is not None else {}),
                bootstrap={"steps": [step]},
                control_runtime=peer.controls,
                on_created=lambda current: setattr(peer, "runtime", current),
                credentials={
                    "bindings": [
                        {
                            "id": "wheel-auth",
                            "kind": "host_auth",
                            "source": {"secretRef": "vault://fixture/wheel"},
                            "allowedHosts": ["api.test"],
                            "phases": ["setup"],
                        }
                    ]
                },
            )
        finally:
            attempted = peer.runtime
            if attempted is not None and attempted.control is not None:
                allocation_path = (
                    attempted.data_root
                    / "allocations"
                    / (attempted.control.identity.generation + ".json")
                )
                if allocation_path.is_file():
                    allocation = json.loads(allocation_path.read_text())
                    report["fetch_allocation_attempt"] = allocation
                    identifier = allocation.get("resource_ids", {}).get("container_id")
                    if identifier and identifier not in report["containers"]:
                        report["containers"].append(identifier)
        control = runtime.control
        session = await runtime.workspace.start()
        container_id = session.state.container_id
        identity, plan = asdict(control.identity), control.plan
        expiry = control.absolute_expires_at
        assert expiry is not None and math.isfinite(expiry) and expiry > time.time()
        assert plan.network_path == "HostToolsOnly"
        container = client.containers.get(container_id)
        assert set(container.attrs["NetworkSettings"]["Networks"]) == {"none"}
        volumes = list(runtime.backend_control.volume_mounts)
        allocation_path = runtime.data_root / "allocations" / (identity["generation"] + ".json")
        allocation = json.loads(allocation_path.read_text())
        assert allocation["resource_ids"]["container_id"] == container_id
        assert allocation["backend_context"]["daemon_id"] == report["fetch_runtime"]["daemon_id"]
        report["fetch_resources"] = {
            "identity": identity,
            "container_id": container_id,
            "volume_ids": volumes,
            "allocation": allocation,
        }

        async def execute(argv):
            result = await runtime.execute_owned_argv(argv, timeout=10)
            value = {
                "argv": argv,
                "exit_code": result.exit_code,
                "stdout": result.stdout.decode(),
                "stderr": result.stderr.decode(),
            }
            report.setdefault("fetch_commands", []).append(value)
            assert result.exit_code == 0, value
            return value

        async def file_identity(label):
            result = await execute(
                [
                    "python3",
                    "-c",
                    "import json,os,stat;from pathlib import Path;s=Path('fetched.whl').stat();print(json.dumps({'uid':os.getuid(),'gid':os.getgid(),'file_uid':s.st_uid,'file_gid':s.st_gid,'mode':oct(stat.S_IMODE(s.st_mode))}))",
                ]
            )
            identity = json.loads(result["stdout"])
            expected_uid = 1000 if run_as is not None else 0
            assert identity["uid"] == identity["file_uid"] == expected_uid, identity
            report.setdefault("fetch_file_identity", {})[label] = identity

        def capture(label):
            value = {
                "budget": runtime.prepared.input_budget.summary(),
                "fetches": deepcopy(runtime.files.content.fetches),
                "phase": control.phase.value,
                "epoch": control.epoch,
                "absolute_expires_at": control.absolute_expires_at,
                "upstream_request_count": len(peer.requests),
            }
            report.setdefault("fetch_stages", {})[label] = value
            return value

        async def maintain(label):
            phases = []

            def observe():
                phases.append({"phase": control.phase.value, "epoch": control.epoch})

            remove = control.add_revoker(observe)
            before = control.epoch
            try:
                result = await runtime.maintain(bootstrap_step=1)
            finally:
                remove()
                report.setdefault("fetch_transitions", {})[label] = phases
            assert result.stage == "complete" and result.setup_outcome == "success"
            assert phases == [
                {"phase": "SEALING", "epoch": before + 1},
                {"phase": "SEALING", "epoch": before + 2},
            ]
            assert control.phase == Phase.RUN and control.model_allowed
            assert control.epoch == before + 2 and control.absolute_expires_at == expiry
            assert asdict(control.identity) == identity and control.plan is plan
            assert (await runtime.workspace.start()).state.container_id == container_id
            return capture(label)

        assert await runtime.files._read_bytes(destination) == payload
        assert not (origin / "fetched.whl").exists()
        initial = capture("initial_bootstrap")
        assert len(peer.requests) == 1 and peer.requests[0]["phase"] == "SETUP"
        assert initial["budget"]["bytes"] == base_bytes + size
        assert initial["budget"]["staging_bytes"] == base_bytes + size
        assert initial["budget"]["files"] == len(host_files) + 1
        receipt = initial["fetches"][-1]
        assert len(initial["fetches"]) == 1
        assert receipt["status"] == "applied" and receipt["charged"] is True
        assert receipt["sha256"] == digest and receipt["size"] == size
        assert receipt["path"] == destination and receipt["identity"] == identity
        assert receipt["maintenance_operation_id"] is None
        await file_identity("initial")

        await execute(
            [
                "python3",
                "-c",
                "from pathlib import Path;Path('kept.txt').write_text('independent workspace edit\\n');Path('fetched.whl').unlink()",
            ]
        )
        refreshed = await maintain("deleted_target_refetch")
        assert await runtime.files._read_bytes(destination) == payload
        assert await runtime.files._read_bytes("repo/kept.txt") == b"independent workspace edit\n"
        assert len(peer.requests) == 2
        for key in ("bytes", "staging_bytes"):
            assert refreshed["budget"][key] == initial["budget"][key] + size
        assert refreshed["budget"]["files"] == initial["budget"]["files"] + 1
        assert refreshed["budget"]["entries"] == initial["budget"]["entries"] + 1
        assert len(refreshed["fetches"]) == 2
        assert refreshed["fetches"][-1]["status"] == "applied"
        assert refreshed["fetches"][-1]["charged"] is True
        assert (
            refreshed["fetches"][-1]["maintenance_operation_id"] == control.maintenance.operation_id
        )
        await file_identity("refetched")

        reused = await maintain("matching_target_reuse")
        assert reused["budget"] == refreshed["budget"] and len(peer.requests) == 2
        assert reused["fetches"][-1]["status"] == "reused"
        assert reused["fetches"][-1]["charged"] is False
        assert len(reused["fetches"]) == 3
        await runtime.files.read(str(Path(session.state.manifest.root) / "repo/kept.txt"))
        await runtime.export(["kept.txt"])
        assert (origin / "kept.txt").read_text() == "independent workspace edit\n"
        assert not (origin / "fetched.whl").exists()
        report["fetch_host_export"] = deepcopy(runtime.files.content.exports)

        await execute(
            [
                "python3",
                "-c",
                "from pathlib import Path;Path('fetched.whl').write_bytes(b'workspace-owned-change\\n')",
            ]
        )
        try:
            await maintain("changed_target_conflict")
        except SetupFetchError as error:
            report["fetch_conflict_error"] = str(error)
        else:
            raise AssertionError("managed fetch overwrote a changed workspace target")
        conflicted = capture("changed_target_conflict")
        assert control.phase == Phase.LOCKED and not control.model_allowed
        assert conflicted["budget"] == reused["budget"] and len(peer.requests) == 2
        assert conflicted["fetches"][-1]["status"] == "conflict"
        assert conflicted["fetches"][-1]["charged"] is False
        assert len(conflicted["fetches"]) == 4
        assert len({item["step_fingerprint"] for item in conflicted["fetches"]}) == 1
        assert all(
            item["authenticated"] and not item["proxy_auth_forwarded"] and item["tls_version"]
            for item in peer.requests
        )
        await runtime.aclose()
        assert control.phase == Phase.CLOSED and control.stop_result.status == "confirmed-deleted"
        saved = json.loads((runtime.data_root / "state.json").read_text())
        assert saved["content"]["fetches"] == conflicted["fetches"]
        snapshot = saved["sandbox_state"]["snapshot"]
        snapshot_path = runtime.data_root / "snapshots" / (snapshot["id"] + ".tar")
        retained = {}
        with tarfile.open(snapshot_path) as archive:
            for member in archive.getmembers():
                if member.isfile() and Path(member.name).name in {"fetched.whl", "kept.txt"}:
                    retained[Path(member.name).name] = archive.extractfile(member).read()
        assert retained == {
            "fetched.whl": b"workspace-owned-change\n",
            "kept.txt": b"independent workspace edit\n",
        }
        assert peer.secret.encode() not in snapshot_path.read_bytes()
        report["fetch_snapshot"] = {
            "id": snapshot["id"],
            "size": snapshot_path.stat().st_size,
            "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
            "retained_sha256": {
                name: hashlib.sha256(value).hexdigest() for name, value in retained.items()
            },
            "preservation": preservation_receipts(saved),
        }
        allocation = json.loads(allocation_path.read_text())
        assert allocation["request_state"] == "deleted"
        report["fetch_allocation_closed"] = allocation
        for store, identifiers in ((client.containers, [container_id]), (client.volumes, volumes)):
            for identifier in identifiers:
                try:
                    store.get(identifier)
                except docker.errors.NotFound:
                    continue
                raise AssertionError("owned setup-fetch resource survived close: " + identifier)
        report["checks"].extend(
            [
                "initial managed host fetch validates exact source digest and publishes a charged workspace receipt",
                "selected prepared fetch step refetches a deleted target, preserving workspace edits, compute identity and finite deadline while charging new input",
                "matching workspace bytes reuse without network or charging; changed workspace bytes conflict without overwrite or a request replay",
                "close snapshot retains conflicted workspace bytes; explicit host export and independent artifact save status remain separate",
                "owned allocated Docker container and volumes are deleted",
            ]
        )
