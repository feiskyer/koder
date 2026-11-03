"""Exercise four WebSocket entries across the owned six-phase Docker lifecycle."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.metadata
import json
import shlex
import tarfile
from contextlib import asynccontextmanager
from pathlib import Path

from docker_gateway_checks import gateway_upstream, verify_gateway_rotation
from docker_websocket_checks import BINARY, FRAGMENTS, TEXT, websocket_handler_factory
from docker_websocket_entries_checks import (
    ENTRIES,
    STREAM_MARKER,
    copy_websocket_entries_packages,
    websocket_entries_client_source,
)

from koder_agent.utils.async_tasks import run_sync_owned


async def verify_websocket_rotation(
    *, base, workspace, report, client, run_as=None, evidence_output=None
):
    import docker
    from cryptography.hazmat.primitives import serialization

    held, runtimes = [], []
    audit_events = {}
    peer_ref = None
    evidence = report["websocket_rotation"] = {"admissions": [], "probes": []}
    expected_messages = [
        {"type": "text", "data": TEXT},
        {"type": "binary", "base64": base64.b64encode(BINARY).decode()},
        {"type": "text", "data": "".join(FRAGMENTS)},
    ]

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    async def collect_audit(runtime):
        identity = runtime.control.identity
        events = await runtime.control.audit.recent(
            identity.owner_id, identity.generation, limit=200
        )
        audit_events.update((event["event_id"], event) for event in events)

    @asynccontextmanager
    async def upstream(base, report):
        nonlocal peer_ref
        async with gateway_upstream(
            base, report, handler_factory=websocket_handler_factory
        ) as peer:
            peer_ref = peer
            project = base / "project"
            source = websocket_entries_client_source(peer.port)
            (project / "websocket_entries_client.py").write_text(source)
            evidence["client_sha256"] = hashlib.sha256(source.encode()).hexdigest()
            evidence["packages"] = copy_websocket_entries_packages(project)
            try:
                yield peer
            finally:
                evidence["upstream_requests"] = peer.websocket_requests

    async def workspace_values(runtime):
        session = await runtime.workspace.start()
        return {
            name: (await session.read_bounded(Path("repo") / name, max_bytes=100)).decode()
            for name in ("kept.txt", "gateway-setup-count.txt")
        }

    async def phase_probe(runtime, environment, current, history):
        if runtime not in runtimes:
            runtimes.append(runtime)
        route = json.loads(environment["KODER_GATEWAY_ROUTES"])["api"]
        held.extend(
            [
                peer_ref.secret.encode(),
                runtime.phase_access.password.encode(),
                runtime.phase_access.proxy_authorization.encode(),
                environment["HTTPS_PROXY"].encode(),
                *(value.encode() for value in route["headers"].values()),
                runtime.proxy._ca.key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                ),
            ]
        )
        admission = {
            **current,
            "proxy_authorization_sha256": hashlib.sha256(
                runtime.phase_access.proxy_authorization.encode()
            ).hexdigest(),
        }
        evidence["admissions"].append(admission)
        container = client.containers.get((await runtime.workspace.start()).state.container_id)
        assert container.labels.get("koder.workspace-acceptance") == report["run_id"]

        async def request(entry, request_environment, path, kind, previous=None):
            path = "/" + path.lstrip("/")
            before = len(peer_ref.websocket_requests)
            argv = ["python3", "/workspace/repo/websocket_entries_client.py", entry, "normal", path]
            result = await run_sync_owned(
                container.exec_run,
                argv,
                user=run_as or "0",
                environment=request_environment,
                workdir="/workspace/repo",
            )
            assert result.exit_code == 0, result.output
            value = json.loads(result.output)
            assert value["uid"] == (1000 if run_as else 0)
            assert value["connection_attempts"] == 1 and not value["automatic_reconnect"]
            assert value["client_sha256"] == evidence["client_sha256"]
            assert value["pure_python_masking"]
            for name, package in value["packages"].items():
                copied = evidence["packages"][name]
                assert package["version"] == copied["version"]
                assert package["sha256"] == copied["source_sha256"][name + "/__init__.py"]
            if kind == "allowed":
                assert value["http_status"] == (101 if entry == "gateway-h1" else 200)
                assert value["fragment_ping_pong"] and value["closed"]
                assert value["close_code"] == 1000 and value["messages"] == expected_messages
                async with asyncio.timeout(3):
                    await peer_ref.websocket_closed["normal"].wait()
                assert len(peer_ref.websocket_requests) == before + 1
                received = peer_ref.websocket_requests[-1]
                assert received["messages"] == expected_messages and received["closed"]
                assert received["path"] == path + "?case=normal"
                assert received["phase"] == current["phase"]
                if entry != "gateway-h1":
                    assert value["alpn"] == "h2"
                    assert value["enable_connect_observed_before_request"]
                    assert 1 in value["settings_received"]
            else:
                assert len(peer_ref.websocket_requests) == before
                assert value["messages"] == []
                if kind == "cross-phase":
                    assert value["http_status"] == 403
                    if entry in ("inner-h2", "outer-h2-inner-h2"):
                        assert value["http_connect"] == 200
                elif entry in ("gateway-h1", "gateway-h2"):
                    assert value["http_status"] in (401, 403)
                else:
                    assert value["http_connect"] == 407 and value["http_status"] == 0
            evidence["probes"].append(
                {
                    "from": previous,
                    "to": admission,
                    "entry": entry,
                    "kind": kind,
                    "path": path,
                    "argv": argv,
                    "observer": "raw Docker SDK exec; bypasses command admission only to observe actual SETUP/RUN network authority",
                    "upstream_effects": len(peer_ref.websocket_requests) - before,
                    "result": value,
                }
            )
            persist()

        allowed = "/setup/items" if current["phase"] == "SETUP" else "/allowed/items"
        forbidden = "/allowed/items" if current["phase"] == "SETUP" else "/setup/items"
        for entry in ENTRIES:
            await request(entry, environment, allowed, "allowed")
            await request(entry, environment, forbidden, "cross-phase")
            if history:
                previous = history[-1]
                await request(
                    entry,
                    previous["environment"],
                    previous["path"],
                    "previous-phase",
                    previous["public"],
                )
        old_generation = next(
            (
                item
                for item in reversed(history)
                if item["public"]["generation"] != current["generation"]
            ),
            None,
        )
        if current["phase"] == "RUN" and old_generation is not None:
            for entry in ENTRIES:
                await request(
                    entry,
                    old_generation["environment"],
                    old_generation["path"],
                    "old-generation",
                    old_generation["public"],
                )
            evidence["workspace_after_restore"] = await workspace_values(runtime)
        held.extend(path.read_bytes() for path in runtime.proxy._directory.glob("key-*.pem"))
        await collect_audit(runtime)

    @asynccontextmanager
    async def maintenance_probe(runtime, peer):
        before = await workspace_values(runtime)
        assert before == {"kept.txt": "workspace change", "gateway-setup-count.txt": "setup\n"}
        host_path = base / "project" / "kept.txt"
        host_path.write_text("host conflict during websocket rotation")
        argv = ["python3", "websocket_entries_client.py", "gateway-h2", "stream", "/allowed/items"]
        # Finite execute_owned_argv calls must finish before maintenance. The
        # existing retained command handle is explicitly supported by quiesce.
        with runtime.operation_scope():
            started = json.loads(
                await runtime._command(shlex.join(argv), None, False, 100, 1000, 30)
            )
        process_id = started["session_id"]
        assert process_id is not None and started["exit_code"] is None
        assert process_id in runtime._command_activities and process_id in runtime._processes
        session = await runtime.workspace.start()
        container = client.containers.get(session.state.container_id)
        assert container.labels.get("koder.workspace-acceptance") == report["run_id"]
        marker_argv = [
            "python3",
            "-c",
            "from pathlib import Path; p=Path("
            + repr(STREAM_MARKER)
            + "); print(p.read_text() if p.exists() else '')",
        ]
        async with asyncio.timeout(3):
            while True:
                marker = await run_sync_owned(
                    container.exec_run, marker_argv, user=run_as or "0", environment={}
                )
                if marker.exit_code == 0 and marker.output.strip() == b"first":
                    break
                assert await runtime.backend_control.command_running(runtime.workspace, process_id)
                await asyncio.sleep(0.05)
        stream = peer.websocket_requests[-1]
        assert stream["path"] == "/allowed/items?case=stream"
        assert stream["messages"] == [{"type": "text", "data": "first"}]
        assert not stream["closed"] and not peer.websocket_closed["stream"].is_set()
        assert await runtime.backend_control.command_running(runtime.workspace, process_id) is True
        evidence["maintenance_stream"] = {
            "argv": argv,
            "command_entry": "operation_scope + _command retained owned handle",
            "session_id": process_id,
            "first_received_before_maintenance": True,
            "backend_running_before_maintenance": True,
            "readiness_observer": "raw Docker SDK exec reads only the client marker",
            "workspace_before": before,
            "host_conflicting_content": host_path.read_text(),
            "client_json_required_after_backend_stop": False,
        }
        persist()
        yield
        async with asyncio.timeout(3):
            await peer.websocket_closed["stream"].wait()
        running = await runtime.backend_control.command_running(runtime.workspace, process_id)
        assert running is False
        assert (
            process_id not in runtime._command_activities and process_id not in runtime._processes
        )
        assert stream["closed"] and stream["transport_closing"] and stream["close_code"] != 1000
        assert stream["messages"] == [{"type": "text", "data": "first"}]
        evidence["maintenance_stream"].update(
            backend_running_after_maintenance=running,
            command_handle_retired=True,
            upstream_closed=True,
            upstream_close_code=stream["close_code"],
            workspace_after=await workspace_values(runtime),
        )
        await collect_audit(runtime)
        persist()

    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/docker_websocket_rotation_checks.py",
        "scripts/docker_websocket_entries_checks.py",
        "scripts/docker_websocket_checks.py",
        "scripts/docker_trailers_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in (
                "gateway",
                "proxy",
                "websocket",
                "http2_server",
                "egress",
                "control",
                "sdk_binding",
                "maintenance",
                "docker_control",
            )
        ],
    )
    report["websocket_rotation_runtime"] = {
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("websockets", "h2", "hpack", "hyperframe", "aiohttp")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
    }
    try:
        await verify_gateway_rotation(
            base=base,
            workspace=workspace,
            report=report,
            client=client,
            run_as=run_as,
            evidence_output=evidence_output,
            upstream_factory=upstream,
            phase_probe=phase_probe,
            rule_methods=("GET", "CONNECT"),
            maintenance_probe=maintenance_probe,
        )
        admissions = evidence["admissions"]
        assert len(admissions) == 6
        assert len({(item["generation"], item["epoch"], item["phase"]) for item in admissions}) == 6
        assert len({item["proxy_authorization_sha256"] for item in admissions}) == 6
        assert len({item["absolute_expires_at"] for item in admissions}) == 1
        counts = {
            kind: sum(probe["kind"] == kind for probe in evidence["probes"])
            for kind in ("allowed", "cross-phase", "previous-phase", "old-generation")
        }
        assert counts == {
            "allowed": 24,
            "cross-phase": 24,
            "previous-phase": 20,
            "old-generation": 4,
        }
        retained = {"kept.txt": "workspace change", "gateway-setup-count.txt": "setup\nsetup\n"}
        assert evidence["maintenance_stream"]["workspace_after"] == retained
        assert evidence["workspace_after_restore"] == retained
        requests = evidence["upstream_requests"]
        assert len(requests) == 25
        assert sum("case=stream" in item["path"] for item in requests) == 1
        assert all(
            item["authenticated"]
            and not item["gateway_auth_forwarded"]
            and not item["proxy_auth_forwarded"]
            and item["closed"]
            for item in requests
        )
        for runtime in runtimes:
            await collect_audit(runtime)
        evidence["audit"] = list(audit_events.values())
        terminal = [
            event
            for event in audit_events.values()
            if event["scope"] == "forced-proxy-websocket"
            and event["result"] in ("success", "unknown")
        ]
        assert len(terminal) == 25
        assert len({event["operation_id"] for event in terminal}) == 25
        unknown = [event for event in terminal if event["result"] == "unknown"]
        assert len(unknown) == 1 and unknown[0]["method"] == "CONNECT"
        assert all(event["credential_id"] == "gateway-auth" for event in terminal)
        evidence["counts"] = {
            **counts,
            "upstream": len(requests),
            "unknown_terminal": 1,
            "replays": 0,
        }
        scanned, snapshots = [], []
        for root in {runtime.data_root for runtime in runtimes}:
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix == ".tar":
                    size = 0
                    with tarfile.open(path, "r:*") as archive:
                        for member in archive:
                            if member.isfile():
                                size += member.size
                                assert size <= 32 * 1024 * 1024
                                with archive.extractfile(member) as stream:
                                    payload = stream.read(member.size + 1)
                                assert len(payload) == member.size
                                assert all(secret not in payload for secret in held), member.name
                    snapshots.append({"name": path.name, "member_bytes_scanned": size})
                else:
                    assert all(secret not in path.read_bytes() for secret in held), path.name
                scanned.append(str(path.resolve().relative_to(base.resolve())))
        for path in (base / "gateway-upstream").glob("audit.sqlite*"):
            assert all(secret not in path.read_bytes() for secret in held)
            scanned.append(str(path.resolve().relative_to(base.resolve())))
        assert snapshots and all(secret not in json.dumps(report).encode() for secret in held)
        for store, identifiers in (
            (client.containers, set(report["containers"])),
            (
                client.volumes,
                {
                    volume
                    for owner in report["gateway_rotation"]["owners"]
                    for volume in owner["volumes"]
                },
            ),
        ):
            for identifier in identifiers:
                try:
                    store.get(identifier)
                except docker.errors.NotFound:
                    continue
                raise AssertionError("owned rotation resource survived close: " + identifier)
        evidence["retained_state"] = {
            "files_scanned": scanned,
            "snapshots": snapshots,
            "phase_tokens_host_secret_and_private_keys_absent": True,
        }
        assert all(report["gateway_listener_cleanup"].values())
        report["checks"].append(
            "Four real WebSocket entries across six SETUP/RUN admissions; cross-phase paths and previous identities denied; maintenance stops one live owned H2 session with one unknown terminal and no replay; bootstrap count, workspace W and absolute expiry survive maintenance and snapshot restore despite conflicting host W; phase credentials and private keys absent from decompressed snapshots/state/audit"
        )
    finally:
        persist()
