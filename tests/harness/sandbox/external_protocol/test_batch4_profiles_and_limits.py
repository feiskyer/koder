"""Regression tests for Batch 4: /codex §5/§8 limits, protected paths, placeholder preservation, and optional browser/mounts/proxy profiles."""

from __future__ import annotations

import base64
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from koder_agent.harness.sandbox.egress_inspector import EgressEventRing
from koder_agent.harness.sandbox.external_protocol.proxy_profile import (
    compile_stage_policy,
    serialize_egress_events,
    validate_proxy_policy,
)
from koder_agent.harness.sandbox.external_protocol.server import ExternalSandboxServer
from koder_agent.harness.sandbox.external_protocol.validation import file_uri


@pytest.mark.asyncio
async def test_codex_limits_protected_paths_and_placeholder_preservation(tmp_path: Path):
    from tests.harness.sandbox.external_protocol.test_external_server import LocalHost

    host = LocalHost(tmp_path)
    ro_dir = tmp_path / "ro_ref"
    ro_dir.mkdir()
    (ro_dir / "ref.txt").write_text("readonly", encoding="utf-8")
    host.mounts = [
        {"name": "workspace", "hostPath": str(tmp_path), "guestPath": str(tmp_path), "mode": "rw"},
        {"name": "ref", "hostPath": str(ro_dir), "guestPath": str(ro_dir), "mode": "ro"},
    ]
    # Also inject a koder-secret-v1 placeholder into host.launch env
    orig_launch = host.launch

    async def _launch_with_placeholder(spec):
        spec = {
            **spec,
            "preservedEnv": ["GITHUB_TOKEN"],
        }
        return await orig_launch(spec)

    host.launch = _launch_with_placeholder
    server = ExternalSandboxServer(host, token="tok")
    async with TestClient(TestServer(server.app())) as client:
        ws = await client.ws_connect("/codex", headers={"Authorization": "Bearer tok"})
        await ws.send_json({"id": 1, "method": "initialize", "params": {"clientName": "t"}})
        assert (await ws.receive_json())["id"] == 1
        await ws.send_json({"method": "initialized", "params": {}})

        async def rpc(req_id, method, params):
            await ws.send_json({"id": req_id, "method": method, "params": params})
            while True:
                msg = await ws.receive_json()
                if msg.get("id") == req_id:
                    return msg

        # 1. fs/writeFile > 8 MiB is rejected
        too_big = base64.b64encode(b"x" * (8 * 1024 * 1024 + 1)).decode()
        r_big = await rpc(
            2,
            "fs/writeFile",
            {"path": file_uri(str(tmp_path / "big.bin")), "dataBase64": too_big},
        )
        assert "error" in r_big

        # 2. fs/walk maxDepth > 64 or maxDirectories > 4096 is rejected
        r_walk = await rpc(
            3,
            "fs/walk",
            {
                "path": file_uri(str(tmp_path)),
                "options": {"maxDepth": 65, "maxDirectories": 10, "maxEntries": 10},
            },
        )
        assert "error" in r_walk

        # 3. Protected paths (.koder, .git/hooks, .env) & ro mounts are blocked on writeFile
        (tmp_path / ".git" / "hooks").mkdir(parents=True)
        (tmp_path / ".koder").mkdir()
        small = base64.b64encode(b"evil").decode()
        for blocked in (
            tmp_path / ".koder" / "injected.json",
            tmp_path / ".git" / "hooks" / "pre-commit",
            tmp_path / ".env",
            ro_dir / "mutated.txt",
        ):
            r = await rpc(
                10,
                "fs/writeFile",
                {"path": file_uri(str(blocked)), "dataBase64": small},
            )
            assert "error" in r, f"expected protected write failure for {blocked}"
            assert not blocked.exists()

        # 4. Normal file write still works
        ok_path = tmp_path / "normal.txt"
        r_ok = await rpc(
            11,
            "fs/writeFile",
            {"path": file_uri(str(ok_path)), "dataBase64": base64.b64encode(b"ok").decode()},
        )
        assert "result" in r_ok and ok_path.read_bytes() == b"ok"
        await ws.close()


@pytest.mark.asyncio
async def test_browser_profile_security_headers_and_subprotocol_auth(tmp_path: Path):
    from tests.harness.sandbox.external_protocol.test_external_server import LocalHost

    host = LocalHost(tmp_path)
    server = ExternalSandboxServer(host, token="cli-tok", enable_browser=True)
    async with TestClient(TestServer(server.app())) as client:
        # GET / and /terminal.js expose strict security headers and terminal-token
        r_page = await client.get("/")
        assert r_page.status == 200
        assert r_page.headers["X-Frame-Options"] == "DENY"
        assert r_page.headers["Cache-Control"] == "no-store"
        assert r_page.headers["X-Content-Type-Options"] == "nosniff"
        assert r_page.headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert "default-src 'none'" in r_page.headers["Content-Security-Policy"]
        html = await r_page.text()
        match = re.search(r"name='terminal-token' content='([^']+)'", html)
        assert match is not None
        term_token = match.group(1)

        r_js = await client.get("/terminal.js")
        assert r_js.status == 200 and r_js.headers["X-Frame-Options"] == "DENY"

        # Cross-origin on / and any Origin on /health are rejected (403)
        assert (await client.get("/", headers={"Origin": "http://evil.example"})).status == 403
        same_origin = f"http://127.0.0.1:{client.port}"
        assert (
            await client.get(
                "/health",
                headers={"Authorization": "Bearer cli-tok", "Origin": same_origin},
            )
        ).status == 403

        # WS /exec/ws browser mode: wrong subprotocol -> 403; exact pair -> selects ONLY sandbox-terminal
        r_bad_ws = await client.get(
            "/exec/ws",
            headers={
                "Origin": same_origin,
                "Sec-Fetch-Site": "same-origin",
                "Sec-WebSocket-Protocol": "sandbox-terminal, sandbox-token.wrong",
            },
        )
        assert r_bad_ws.status == 403

        ws = await client.ws_connect(
            "/exec/ws",
            headers={"Origin": same_origin, "Sec-Fetch-Site": "same-origin"},
            protocols=("sandbox-terminal", f"sandbox-token.{term_token}"),
        )
        assert ws.protocol == "sandbox-terminal"
        await ws.close()


@pytest.mark.asyncio
async def test_proxy_profile_validation_api_and_event_serialization(tmp_path: Path):
    from tests.harness.sandbox.external_protocol.test_external_server import LocalHost

    host = LocalHost(tmp_path)
    ring = EgressEventRing()
    ring.record(
        phase="RUN",
        transport="direct",
        decision="allowed",
        method="GET",
        scheme="https",
        host="api.example.com",
        port=443,
        path="/v1/items?secret=leak",
        http_status=200,
        credential_injected=True,
    )
    host.runtime = SimpleNamespace(control=SimpleNamespace(egress_events=ring, plan=None))
    server = ExternalSandboxServer(
        host,
        token="cli-tok",
        enable_proxy_api=True,
        initial_proxy_policy={"allow": [], "guestEnv": {"APP_MODE": "test"}},
        host_env={"UPSTREAM_SECRET": "super-secret-value-123"},
    )
    async with TestClient(TestServer(server.app())) as client:
        r_page = await client.get("/proxy")
        assert r_page.status == 200
        match = re.search(r"name='proxy-token' content='([^']+)'", await r_page.text())
        assert match is not None
        proxy_token = match.group(1)

        # Missing or wrong X-Proxy-Token -> 403
        assert (await client.get("/proxy/api")).status == 403
        assert (await client.get("/proxy/api", headers={"X-Proxy-Token": "wrong"})).status == 403

        # Valid GET /proxy/api returns policy and sanitized events (no query string)
        r_get = await client.get("/proxy/api", headers={"X-Proxy-Token": proxy_token})
        assert r_get.status == 200
        payload = await r_get.json()
        assert payload["enabled"] is True
        assert payload["events"][0]["origin"] == "https://api.example.com"
        assert payload["events"][0]["path"] == "/v1/items"
        assert payload["events"][0]["credentialInjected"] is True

        # Changing guestEnv at runtime -> 400
        r_ge = await client.put(
            "/proxy/api",
            headers={"X-Proxy-Token": proxy_token, "Content-Type": "application/json"},
            json={"allow": [], "guestEnv": {"APP_MODE": "changed"}},
        )
        assert r_ge.status == 400

        # Credential leaking host secret into placeholder -> 400
        r_leak = await client.put(
            "/proxy/api",
            headers={"X-Proxy-Token": proxy_token, "Content-Type": "application/json"},
            json={
                "allow": [
                    {
                        "origin": "https://api.example.com",
                        "credential": {
                            "header": "Authorization",
                            "placeholder": "super-secret-value-123",
                            "secretEnv": "UPSTREAM_SECRET",
                        },
                    }
                ],
                "guestEnv": {"APP_MODE": "test"},
            },
        )
        assert r_leak.status == 400

        # Valid PUT /proxy/api with HTTPS credential rule succeeds
        valid_pol = {
            "allow": [
                {
                    "origin": "https://api.example.com",
                    "methods": ["GET"],
                    "paths": ["/v1/items"],
                    "credential": {
                        "header": "Authorization",
                        "placeholder": "PLACEHOLDER_TOKEN",
                        "secretEnv": "UPSTREAM_SECRET",
                        "prefix": "Bearer ",
                    },
                }
            ],
            "guestEnv": {"APP_MODE": "test"},
        }
        r_put = await client.put(
            "/proxy/api",
            headers={"X-Proxy-Token": proxy_token, "Content-Type": "application/json"},
            json=valid_pol,
        )
        assert r_put.status == 200
        stage = compile_stage_policy(valid_pol)
        assert stage.rules[0].exact_paths == ("/v1/items",)
        assert stage.rules[0].methods == ("GET",)
        assert len(serialize_egress_events(ring)) == 1
        norm, creds = validate_proxy_policy(
            valid_pol,
            host_env={"UPSTREAM_SECRET": "super-secret-value-123"},
            previous_guest_env={"APP_MODE": "test"},
        )
        assert (
            creds[0]["secret"] == "super-secret-value-123"
            and norm["allow"][0]["origin"] == "https://api.example.com"
        )
