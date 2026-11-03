"""Verify four HTTP/2 guest clients through the existing six-phase Docker lifecycle."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import tarfile
from contextlib import asynccontextmanager
from pathlib import Path

from docker_gateway_checks import CLIENT as GATEWAY_CLIENT
from docker_gateway_checks import verify_gateway_rotation
from docker_http2_checks import http2_upstream
from docker_http2_proxy_checks import CLIENT as CONNECT_CLIENT
from docker_trailers_checks import content_digest, copy_h2_packages, native_client_source

from koder_agent.utils.async_tasks import run_sync_owned

ENTRYPOINTS = {
    "gateway": "rotation_gateway_client.py",
    "h1-connect": "rotation_h1_connect_client.py",
    "h2-connect": "rotation_h2_connect_client.py",
    "forward": "rotation_forward_client.py",
}

_DISPATCHER = r"""
import json
import subprocess
import sys
from pathlib import Path

clients = __ENTRYPOINTS__
entry = sys.argv[1]
kind = sys.argv[2] if len(sys.argv) > 2 else "probe"
command = [sys.executable, str(Path(__file__).with_name(clients[entry])), kind]
if len(sys.argv) > 3:
    command.append(sys.argv[3])
result = subprocess.run(command, text=True, capture_output=True, timeout=12)
if result.returncode:
    sys.stderr.write(result.stderr)
    raise SystemExit(result.returncode)
payload = json.loads(result.stdout)
payload["entry"] = entry
print(json.dumps(payload))
"""


def rotation_client_sources(*, port: int) -> dict[str, str]:
    """Return filename/source pairs for the existing api.test fixture.

    Run ``python3 http2_rotation_client.py ENTRY KIND PATH``; ENTRY is one of
    ENTRYPOINTS, KIND can be setup/run/probe, and PATH is setup/items or
    allowed/items. The client result keeps its actual curl_exit_code/exit_code,
    http_version, trailers, and raw curl http_connect fields without rewriting.

    Gateway uses route/header credentials through stdin. H1 CONNECT retains its
    environment-only proxy configuration; H2 CONNECT uses the existing explicit
    stdin proxy adaptation. Native forward keeps explicit TE and digest tails.
    """
    connect = CONNECT_CLIENT.replace("__UPSTREAM_PORT__", str(port))
    return {
        ENTRYPOINTS["gateway"]: GATEWAY_CLIENT,
        ENTRYPOINTS["h1-connect"]: connect.replace("__OUTER_HTTP2__", "False"),
        ENTRYPOINTS["h2-connect"]: connect.replace("__OUTER_HTTP2__", "True"),
        ENTRYPOINTS["forward"]: native_client_source(port=port),
        "http2_rotation_client.py": _DISPATCHER.replace("__ENTRYPOINTS__", repr(ENTRYPOINTS)),
    }


async def verify_http2_rotation(
    *, base, workspace, report, client, run_as=None, evidence_output=None
):
    import docker
    from cryptography.hazmat.primitives import serialization

    held, runtimes, observed_proxies = [], [], []
    active_probe = None
    peer_ref = None
    report["http2_rotation"] = {"probes": [], "admissions": [], "outer_connects": []}
    evidence = report["http2_rotation"]

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    @asynccontextmanager
    async def upstream(base, report):
        nonlocal peer_ref
        tails = (("content-digest", content_digest(b"gateway-accepted")),)
        async with http2_upstream(
            base, report, response_trailers=tails, record_request_trailers=True
        ) as peer:
            peer_ref = peer
            project = base / "project"
            report["http2_rotation_packages"] = copy_h2_packages(project)
            for name, source in rotation_client_sources(port=peer.port).items():
                (project / name).write_text(source)
            yield peer

    def observe(proxy):
        if proxy in observed_proxies:
            return
        original = proxy._prepare_h2_connect

        def record(writer, headers):
            tls = writer.get_extra_info("ssl_object")
            event = {
                "probe": active_probe,
                "outer_alpn": tls.selected_alpn_protocol(),
                "outer_tls_version": tls.version(),
                **{name: value for name, value in headers if name in (":method", ":authority")},
            }
            evidence["outer_connects"].append(event)
            try:
                result = original(writer, headers)
            except Exception as exc:
                event.update(result="denied", status=getattr(exc, "status", None))
                raise
            event["result"] = "prepared"
            return result

        proxy._prepare_h2_connect = record
        observed_proxies.append(proxy)

    async def phase_probe(runtime, environment, current, history):
        nonlocal active_probe
        if runtime not in runtimes:
            runtimes.append(runtime)
        observe(runtime.proxy)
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
            nonlocal active_probe
            active_probe = {
                "entry": entry,
                "kind": kind,
                "generation": current["generation"],
                "epoch": current["epoch"],
            }
            before = len(peer_ref.requests)
            outer_start = len(evidence["outer_connects"])
            argv = ["python3", "/workspace/repo/http2_rotation_client.py", entry, "probe", path]
            try:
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
                outer = evidence["outer_connects"][outer_start:]
                if entry == "h2-connect":
                    assert outer and all(
                        event["outer_alpn"] == "h2"
                        and event[":method"] == "CONNECT"
                        and event[":authority"] == f"api.test:{peer_ref.port}"
                        for event in outer
                    )
                    assert value["http_connect"] == 0
                if kind == "allowed":
                    assert value["http_status"] == 200 and value["response"] == "gateway-accepted"
                    assert value["http_version"] == "2" and len(peer_ref.requests) == before + 1
                    assert peer_ref.requests[-1]["alpn"] == "h2"
                else:
                    assert len(peer_ref.requests) == before
                if kind in ("allowed", "cross-phase"):
                    assert value["exit_code" if entry == "forward" else "curl_exit_code"] == 0
                    if entry == "h1-connect":
                        assert value["http_connect"] == 200
                    if kind == "cross-phase":
                        assert value["http_status"] == 403
                    if entry == "h2-connect":
                        assert all(event["result"] == "prepared" for event in outer)
                elif entry == "gateway":
                    assert value["curl_exit_code"] == 0 and value["http_status"] in (401, 403)
                elif entry == "forward":
                    assert value["exit_code"] == 0 and value["http_status"] == 407
                elif entry == "h1-connect":
                    assert value["curl_exit_code"] == 56 and value["http_connect"] == 407
                else:
                    assert (
                        value["curl_exit_code"] == 56
                        and outer[-1]["result"] == "denied"
                        and outer[-1]["status"] == 407
                    )
                if entry == "gateway":
                    assert (
                        value["proxy_bypassed"]
                        and value["authentication_input"]
                        == "stdin config from KODER_GATEWAY_ROUTES"
                    )
                else:
                    assert not value["proxy_bypassed"]
                evidence["probes"].append(
                    {
                        "from": previous,
                        "to": admission,
                        "entry": entry,
                        "kind": kind,
                        "path": path,
                        "argv": argv,
                        "observer": "raw Docker SDK exec; bypasses command admission only to observe actual SETUP/RUN network authority",
                        "result": value,
                    }
                )
                persist()
            finally:
                active_probe = None

        allowed = "setup/items" if current["phase"] == "SETUP" else "allowed/items"
        forbidden = "allowed/items" if current["phase"] == "SETUP" else "setup/items"
        for entry in ENTRYPOINTS:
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
            for entry in ENTRYPOINTS:
                await request(
                    entry,
                    old_generation["environment"],
                    old_generation["path"],
                    "old-generation",
                    old_generation["public"],
                )
        held.extend(path.read_bytes() for path in runtime.proxy._directory.glob("key-*.pem"))

    repository = Path(__file__).resolve().parents[1]
    source_paths = [
        "scripts/docker_http2_rotation_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_http2_checks.py",
        "scripts/docker_http2_proxy_checks.py",
        "scripts/docker_trailers_checks.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in (
                "proxy",
                "gateway",
                "egress",
                "http2_server",
                "http2_client",
                "tls_stream",
                "control",
                "sdk_binding",
            )
        ],
    ]
    report["http2_rotation_runtime"] = {
        "versions": {
            name: importlib.metadata.version(name) for name in ("h2", "hpack", "hyperframe")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
            for name in source_paths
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
        )
        admissions = evidence["admissions"]
        assert len(admissions) == 6
        assert len({(item["generation"], item["epoch"], item["phase"]) for item in admissions}) == 6
        assert len({item["proxy_authorization_sha256"] for item in admissions}) == 6
        assert len({item["absolute_expires_at"] for item in admissions}) == 1
        assert {
            item["kind"]: sum(probe["kind"] == item["kind"] for probe in evidence["probes"])
            for item in evidence["probes"]
        } == {"allowed": 24, "cross-phase": 24, "previous-phase": 20, "old-generation": 4}
        assert all(
            item["alpn"] == "h2"
            and item["authenticated"]
            and not item["gateway_auth_forwarded"]
            and not item["proxy_auth_forwarded"]
            for item in report["gateway_upstream_requests"]
        )
        scanned, snapshots = [], []
        roots = {runtime.data_root for runtime in runtimes}
        for root in roots:
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix == ".tar":
                    size = 0
                    with tarfile.open(path) as archive:
                        for member in archive:
                            if member.isfile():
                                size += member.size
                                assert size <= 16 * 1024 * 1024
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
            "four real HTTP2 entry clients across six unique SETUP/RUN admissions; preceding identities and cross-phase paths denied, old generation rejected after restore; original bootstrap count/W/absolute expiry retained; all phase credentials and keys absent from retained snapshots/state/audit"
        )
    finally:
        for proxy in observed_proxies:
            del proxy._prepare_h2_connect
        evidence["observers_restored"] = True
        persist()
