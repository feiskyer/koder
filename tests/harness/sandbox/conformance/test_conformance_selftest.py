"""Self-tests: the report logic, the synthetic upstream, and failing defects.

The defect runs execute the actual contract tests in a separate pytest process
against the host-fake stand-in, so a broken backend must turn exactly the
matching ``sandbox_contract`` red rather than merely failing a helper.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import ec

from koder_agent.harness.sandbox.conformance.contracts import (
    CONTRACTS,
    build_report,
    contracts_for,
    resolve_profiles,
)
from koder_agent.harness.sandbox.conformance.tls_fixture import (
    FORBIDDEN_PATH,
    OK_BODY,
    SyntheticUpstreamFixture,
)

ROOT = Path(__file__).resolve().parents[4]
SUITE = Path(__file__).resolve().parent


def passed(contract, outcome="passed"):
    return {"id": contract, "outcome": outcome, "contracts": [contract]}


def report(tests, *, profiles=("core",), exit_code=0, filtered=False):
    return build_report(
        backend="example",
        profiles=profiles,
        tests=tests,
        exit_code=exit_code,
        filtered=filtered,
        started_at="start",
        finished_at="finish",
    )


def test_profiles_always_include_core_and_their_dependencies():
    assert resolve_profiles([]) == ("core",)
    assert resolve_profiles(["proxy-tls"]) == ("core", "proxy", "proxy-tls")
    with pytest.raises(ValueError, match="unknown"):
        resolve_profiles(["gpu"])
    assert {CONTRACTS[key].profile for key in contracts_for(["core"])} == {"core"}
    assert len(CONTRACTS) == 23


def test_only_a_complete_passing_selection_conforms():
    core = [passed(contract) for contract in contracts_for(["core"])]
    assert report(core)["conforms"] and not report(core)["partial_run"]
    for variant in (
        report(core, filtered=True),
        report(core[1:]),
        report([*core[:-1], passed(core[-1]["id"], "skipped")]),
        report([*core[:-1], passed(core[-1]["id"], "xfailed")]),
        report([]),
    ):
        assert not variant["conforms"] and variant["partial_run"], variant["contracts"]
    failed = report([*core[:-1], passed(core[-1]["id"], "failed")], exit_code=1)
    assert not failed["conforms"] and not failed["partial_run"]
    assert failed["contracts"][core[-1]["id"]] == "failed"
    unknown = report([*core, passed("C-NOPE-01")])
    assert not unknown["conforms"] and unknown["unknown_contracts"] == ["C-NOPE-01"]


@pytest.mark.asyncio
@pytest.mark.parametrize("http2", [False, True], ids=["http1", "http2"])
async def test_upstream_routes_record_requests_with_an_ephemeral_root(tmp_path, http2):
    async with SyntheticUpstreamFixture(tmp_path / "upstream") as upstream:
        root = x509.load_pem_x509_certificate(upstream.ca_bundle.read_bytes())
        assert isinstance(root.public_key(), ec.EllipticCurvePublicKey)
        assert root.public_key().curve.name == "secp256r1"
        lifetime = root.not_valid_after_utc - root.not_valid_before_utc
        assert lifetime <= datetime.timedelta(hours=24, minutes=5)
        assert b"PRIVATE KEY" not in upstream.ca_bundle.read_bytes()
        assert sorted(path.name for path in upstream.directory.iterdir()) == [
            "conformance-root.pem"
        ]
        async with httpx.AsyncClient(
            verify=upstream.client_context(), http2=http2, trust_env=False
        ) as client:
            ok = await client.get(upstream.url("/ok"))
            assert ok.status_code == 200 and ok.content == OK_BODY
            assert ok.http_version == ("HTTP/2" if http2 else "HTTP/1.1")
            echo = await client.get(
                upstream.url("/echo-auth"), headers={"Authorization": "Bearer echo-me"}
            )
            assert echo.json() == {"authorization": "Bearer echo-me"}
            assert echo.headers["x-echo-authorization"] == "Bearer echo-me"
            moved = await client.get(upstream.url("/redirect-forbidden"))
            assert moved.status_code == 302 and moved.headers["location"] == FORBIDDEN_PATH
            async with client.stream("GET", upstream.url("/slow-stream")) as stream:
                async for chunk in stream.aiter_raw():
                    assert chunk.startswith(b"data: tick")
                    break
        await asyncio.wait_for(upstream.streams[0].closed.wait(), 5)
        paths = [request.path for request in upstream.requests]
        assert paths == ["/ok", "/echo-auth", "/redirect-forbidden", "/slow-stream"]
        assert {request.protocol for request in upstream.requests} == {
            "HTTP/2" if http2 else "HTTP/1.1"
        }


@pytest.mark.asyncio
async def test_upstream_websocket_echo_and_loopback_only(tmp_path):
    from websockets.asyncio.client import connect

    with pytest.raises(ValueError, match="loopback"):
        SyntheticUpstreamFixture(tmp_path, host="192.0.2.1")
    async with SyntheticUpstreamFixture(tmp_path / "upstream", alpn=("http/1.1",)) as upstream:
        context = upstream.client_context()
        context.set_alpn_protocols(["http/1.1"])
        uri = f"wss://{upstream.host}:{upstream.port}/ws-echo"
        async with connect(uri, ssl=context, proxy=None, compression=None) as socket:
            await socket.send("hello")
            assert await socket.recv() == "hello"
            await socket.send(b"\x00\xff")
            assert await socket.recv() == b"\x00\xff"
        assert upstream.requests_for("/ws-echo")[0].protocol == "HTTP/1.1-websocket"


def run_suite(tmp_path, *arguments) -> tuple[subprocess.CompletedProcess, dict]:
    report_path = tmp_path / "report.json"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-c",
        str(ROOT / "pyproject.toml"),
        "--rootdir",
        str(ROOT),
        "-p",
        "pytest_asyncio.plugin",
        "-p",
        "anyio.pytest_plugin",
        "-p",
        "tests.harness.sandbox.conformance.plugin",
        "-p",
        "no:cacheprovider",
        "--basetemp",
        str(tmp_path / "run"),
        "-q",
        "--sandbox-backend",
        "host-fake",
        "--sandbox-profile",
        "stdio",
        "--sandbox-profile",
        "proxy-tls",
        "--sandbox-tls-client",
        "python",
        "--sandbox-report",
        str(report_path),
        *arguments,
        str(SUITE),
    ]
    result = subprocess.run(
        command, cwd=tmp_path, env=dict(os.environ), capture_output=True, text=True, timeout=300
    )
    assert report_path.exists(), result.stdout + result.stderr
    return result, json.loads(report_path.read_text())


SELECTED = {
    "C-EXEC-05": "timeout_kills",
    "C-STDIO-02": "large_binary",
    "C-TLS-03": "redirects_to",
    "C-TLS-04": "secret_echoes",
}


def test_healthy_stand_in_passes_and_a_filtered_run_never_conforms(tmp_path):
    result, data = run_suite(tmp_path, "-k", " or ".join(SELECTED.values()))
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(data["contracts"][contract] == "passed" for contract in SELECTED), data
    assert data["partial_run"] and not data["conforms"]


@pytest.mark.parametrize(
    "defect, contract",
    [
        ("ignore-timeout", "C-EXEC-05"),
        ("truncate-stream", "C-STDIO-02"),
        ("lenient-redirects", "C-TLS-03"),
        ("no-redaction", "C-TLS-04"),
    ],
)
def test_each_injected_defect_fails_its_contract(tmp_path, defect, contract):
    result, data = run_suite(tmp_path, "--sandbox-defect", defect, "-k", SELECTED[contract])
    assert result.returncode != 0, result.stdout
    assert data["contracts"][contract] == "failed", data["contracts"]
    assert not data["conforms"]
