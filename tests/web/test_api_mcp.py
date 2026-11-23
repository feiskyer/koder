"""``/api/mcp``: the servers ``koder mcp`` manages, without their secrets."""

import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

import pytest
import yaml

FIXTURE_SERVER = Path(__file__).resolve().parents[1] / "fixtures" / "mcp_stdio_server.py"
# A project server must name a regular file: the runtime refuses a symlinked executable.
PYTHON = os.path.realpath(sys.executable)


def _manager():
    from koder_agent.mcp.server_manager import MCPServerManager

    return MCPServerManager()


def _stored(client):
    return yaml.safe_load((client.home / ".koder" / "config.yaml").read_text())


def _project_file(client):
    return json.loads((client.project / ".mcp.json").read_text())


async def _add(client, scope, server, **extra):
    body = {"scope": scope, "cwd": str(client.project), "server": server, **extra}
    return await client.post("/api/mcp", json=body)


async def _listing(client, cwd=True):
    query = {"cwd": str(client.project)} if cwd else {}
    response = await client.get("/api/mcp", params=query)
    assert response.status == 200, await response.text()
    return await response.json()


def _named(listing, name, scope=None):
    return next(
        server
        for server in listing["servers"]
        if server["name"] == name and scope in (None, server["scope"])
    )


def _fixture_server(name: str, trace: Path, mode: str = "normal", **extra) -> dict:
    return {
        "name": name,
        "transport": "stdio",
        "command": PYTHON,
        "args": [str(FIXTURE_SERVER), "--trace", str(trace), "--mode", mode],
        **extra,
    }


@pytest.mark.asyncio
async def test_an_empty_list_names_the_scopes_that_can_be_written(api):
    listing = await _listing(api)
    user_only = await _listing(api, cwd=False)

    assert listing["servers"] == [] and listing["sources"] == []
    assert [(scope["scope"], scope["writable"]) for scope in listing["scopes"]] == [
        ("user", True),
        ("project", True),
        ("local", True),
    ]
    assert listing["scopes"][1]["path"] == str(api.project / ".mcp.json")
    assert user_only["cwd"] is None and [s["scope"] for s in user_only["scopes"]] == ["user"]


@pytest.mark.asyncio
async def test_a_server_added_in_each_scope_is_the_one_the_cli_reads(api):
    stdio = {"name": "files", "transport": "stdio", "command": "npx", "args": ["-y", "pkg"]}
    remote = {"name": "docs", "transport": "http", "url": "https://mcp.example.com/mcp"}

    user = await _add(api, "user", stdio)
    local = await _add(api, "local", remote)
    project = await _add(api, "project", {**remote, "name": "shared", "transport": "sse"})

    assert [user.status, local.status, project.status] == [201, 201, 201], await project.text()
    manager = _manager()
    cwd = str(api.project)
    by_scope = {
        scope: await manager.list_servers(scope=scope, cwd=cwd)
        for scope in ("user", "local", "project")
    }
    assert [(s.name, s.command, s.args) for s in by_scope["user"]] == [
        ("files", "npx", ["-y", "pkg"])
    ]
    assert [(s.name, s.transport_type.value, s.url) for s in by_scope["local"]] == [
        ("docs", "http", "https://mcp.example.com/mcp")
    ]
    assert [(s.name, s.transport_type.value) for s in by_scope["project"]] == [("shared", "sse")]
    assert _stored(api)["mcp_local_projects"][0]["project_root"] == cwd
    assert _project_file(api) == {
        "mcpServers": {"shared": {"type": "sse", "url": "https://mcp.example.com/mcp"}}
    }
    listed = (await project.json())["servers"]
    assert [(s["scope"], s["name"], s["transport"]) for s in listed] == [
        ("user", "files", "stdio"),
        ("project", "shared", "sse"),
        ("local", "docs", "http"),
    ]


@pytest.mark.asyncio
async def test_put_and_delete_work_across_all_scopes_and_track_overrides(api):
    cwd = str(api.project)
    assert (
        await _add(
            api,
            "user",
            {
                "name": "shared",
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "old-pkg"],
                "cache_tools_list": False,
                "allowed_tools": ["read", "read"],
            },
        )
    ).status == 201
    assert (
        await _add(
            api,
            "project",
            {"name": "shared", "transport": "http", "url": "https://project.example.com/mcp"},
        )
    ).status == 201
    assert (
        await _add(
            api,
            "local",
            {"name": "shared", "transport": "sse", "url": "https://local.example.com/sse"},
        )
    ).status == 201

    listing = await _listing(api)
    assert _named(listing, "shared", "user")["overridden_by"] == "local"
    assert _named(listing, "shared", "project")["overridden_by"] == "local"
    assert _named(listing, "shared", "local")["overridden_by"] is None
    assert _named(listing, "shared", "user")["allowed_tools"] == ["read"]

    # Switch user server from stdio to http; stdio fields are cleared.
    switched = await api.put(
        "/api/mcp/shared",
        json={
            "scope": "user",
            "cwd": cwd,
            "server": {
                "transport": "http",
                "url": "https://user.example.com/mcp",
                "cache_tools_list": True,
                "allowed_tools": [],
                "blocked_tools": ["danger"],
            },
        },
    )
    assert switched.status == 200, await switched.text()
    updated_user = _named(await switched.json(), "shared", "user")
    assert updated_user["transport"] == "http"
    assert updated_user["url"] == "https://user.example.com/mcp"
    assert updated_user["command"] is None and updated_user["args"] == []
    assert updated_user["cache_tools_list"] is True
    assert updated_user["allowed_tools"] == [] and updated_user["blocked_tools"] == ["danger"]

    # Update project server from http to stdio; remote fields are cleared.
    proj_updated = await api.put(
        "/api/mcp/shared",
        json={
            "scope": "project",
            "cwd": cwd,
            "server": {"transport": "stdio", "command": PYTHON, "args": ["-V"]},
        },
    )
    assert proj_updated.status == 200, await proj_updated.text()
    proj_entry = _named(await proj_updated.json(), "shared", "project")
    assert proj_entry["transport"] == "stdio" and proj_entry["url"] is None
    assert _project_file(api)["mcpServers"]["shared"] == {
        "type": "stdio",
        "command": PYTHON,
        "args": ["-V"],
    }

    # Update local server URL.
    local_updated = await api.put(
        "/api/mcp/shared",
        json={
            "scope": "local",
            "cwd": cwd,
            "server": {"url": "https://local-v2.example.com/sse"},
        },
    )
    assert local_updated.status == 200, await local_updated.text()
    assert _named(await local_updated.json(), "shared", "local")["url"] == (
        "https://local-v2.example.com/sse"
    )

    # Delete local, then user, then project; overrides follow local > user > project trust order.
    del_local = await api.delete("/api/mcp/shared", params={"scope": "local", "cwd": cwd})
    assert del_local.status == 200
    after_local = await del_local.json()
    assert _named(after_local, "shared", "user")["overridden_by"] is None
    assert _named(after_local, "shared", "project")["overridden_by"] == "user"

    del_user = await api.delete("/api/mcp/shared", params={"scope": "user", "cwd": cwd})
    assert del_user.status == 200
    assert _named(await del_user.json(), "shared", "project")["overridden_by"] is None

    del_project = await api.delete("/api/mcp/shared", params={"scope": "project", "cwd": cwd})
    assert del_project.status == 200
    assert (await del_project.json())["servers"] == []

    # Deleting again or updating a missing server returns 404.
    assert (await api.delete("/api/mcp/shared", params={"scope": "user"})).status == 404
    assert (
        await api.put(
            "/api/mcp/shared",
            json={"scope": "project", "cwd": cwd, "server": {"command": "echo"}},
        )
    ).status == 404


@pytest.mark.asyncio
async def test_secrets_are_masked_in_all_responses_and_preserved_via_sentinel(api):
    cwd = str(api.project)
    env_secret = "sk-env-secret-998877"
    hdr_secret = "Bearer tok-header-secret-445566"
    hdr_other = "x-second-secret-112233"
    url_secret = "pass-in-url-776655"
    query_secret = "q-api-key-554433"

    added_stdio = await _add(
        api,
        "user",
        {
            "name": "vault-stdio",
            "transport": "stdio",
            "command": "npx",
            "args": ["--api-key", "arg-secret-332211"],
            "env": {"API_KEY": env_secret, "EMPTY_FLAG": ""},
        },
    )
    added_http = await _add(
        api,
        "local",
        {
            "name": "vault-http",
            "transport": "http",
            "url": f"https://alice:{url_secret}@mcp.example.com/mcp?api_key={query_secret}",
            "headers": {"Authorization": hdr_secret, "X-Extra": hdr_other},
        },
    )

    assert added_stdio.status == 201 and added_http.status == 201
    for response in (added_stdio, added_http, await api.get("/api/mcp", params={"cwd": cwd})):
        body_text = await response.text()
        assert env_secret not in body_text
        assert hdr_secret not in body_text
        assert hdr_other not in body_text

    listing = await _listing(api)
    stdio_entry = _named(listing, "vault-stdio", "user")
    http_entry = _named(listing, "vault-http", "local")
    assert stdio_entry["env"] == {
        "API_KEY": {"$secret": True, "set": True},
        "EMPTY_FLAG": {"$secret": True, "set": False},
    }
    assert http_entry["headers"] == {
        "Authorization": {"$secret": True, "set": True},
        "X-Extra": {"$secret": True, "set": True},
    }
    # Display targets redact secrets in CLI args, URL passwords, and secret query parameters.
    assert "arg-secret-332211" not in stdio_entry["target"]
    assert "<redacted>" in stdio_entry["target"]
    assert url_secret not in http_entry["target"] and query_secret not in http_entry["target"]
    assert "<redacted>" in http_entry["target"]

    # PUT with {"$secret": True} keeps the stored secret while adding/removing other keys.
    kept_stdio = await api.put(
        "/api/mcp/vault-stdio",
        json={
            "scope": "user",
            "cwd": cwd,
            "server": {"env": {"API_KEY": {"$secret": True}, "ADDED": "new-secret-000"}},
        },
    )
    kept_http = await api.put(
        "/api/mcp/vault-http",
        json={
            "scope": "local",
            "cwd": cwd,
            "server": {"headers": {"Authorization": {"$secret": True}}},
        },
    )
    assert kept_stdio.status == 200 and kept_http.status == 200
    assert (
        env_secret not in await kept_stdio.text()
        and "new-secret-000" not in await kept_stdio.text()
    )
    assert hdr_secret not in await kept_http.text()

    manager = _manager()
    stored_stdio = await manager.get_server("vault-stdio", scope="user")
    stored_http = await manager.get_server("vault-http", scope="local", cwd=cwd)
    assert stored_stdio.env_vars == {"API_KEY": env_secret, "ADDED": "new-secret-000"}
    assert stored_http.headers == {"Authorization": hdr_secret}

    # Replacing a secret overwrites it without returning it in the response.
    rotated = await api.put(
        "/api/mcp/vault-stdio",
        json={"scope": "user", "server": {"env": {"API_KEY": "rotated-secret-value"}}},
    )
    assert rotated.status == 200
    assert "rotated-secret-value" not in await rotated.text()
    assert (await manager.get_server("vault-stdio", scope="user")).env_vars == {
        "API_KEY": "rotated-secret-value"
    }

    # Asking to preserve a secret that was never stored is refused with 400.
    missing_keep = await api.put(
        "/api/mcp/vault-stdio",
        json={"scope": "user", "server": {"env": {"NEVER_SET": {"$secret": True}}}},
    )
    add_keep = await _add(
        api,
        "user",
        {"name": "brand-new", "command": "echo", "env": {"TOKEN": {"$secret": True}}},
    )
    assert (missing_keep.status, add_keep.status) == (400, 400)
    assert "no stored value to keep" in (await missing_keep.json())["error"]


@pytest.mark.asyncio
async def test_json_import_handles_single_wrapper_flat_and_atomic_refusals(api):
    cwd = str(api.project)
    single_def = {
        "type": "http",
        "url": "https://mcp.example.com/mcp",
        "headers": {"Authorization": "Bearer import-hdr-secret"},
        "oauth": {"clientId": "cid-1", "clientSecret": "import-oauth-secret"},
    }

    single = await api.post(
        "/api/mcp/import",
        json={"scope": "user", "name": "cloud", "json": json.dumps(single_def)},
    )
    assert single.status == 201, await single.text()
    single_text = await single.text()
    assert "import-hdr-secret" not in single_text and "import-oauth-secret" not in single_text
    assert (await single.json())["added"] == ["cloud"]

    wrapper = {
        "mcpServers": {
            "alpha": {"command": PYTHON, "args": ["-c", "pass"]},
            "beta": {"type": "sse", "url": "https://beta.example.com/sse"},
        }
    }
    wrapped = await api.post(
        "/api/mcp/import",
        json={"scope": "project", "cwd": cwd, "json": json.dumps(wrapper)},
    )
    assert wrapped.status == 201, await wrapped.text()
    assert (await wrapped.json())["added"] == ["alpha", "beta"]
    assert set(_project_file(api)["mcpServers"]) == {"alpha", "beta"}

    flat = {"gamma": {"command": "uvx", "args": ["tool"]}}
    imported_flat = await api.post(
        "/api/mcp/import",
        json={"scope": "local", "cwd": cwd, "json": json.dumps(flat)},
    )
    assert imported_flat.status == 201, await imported_flat.text()
    assert (await imported_flat.json())["added"] == ["gamma"]

    # Refusal paths: malformed JSON, non-object, ambiguous name/shape, empty, invalid def, duplicate.
    refusals = [
        await api.post("/api/mcp/import", json={"scope": "user", "json": "{not json"}),
        await api.post("/api/mcp/import", json={"scope": "user", "json": "[]"}),
        await api.post(
            "/api/mcp/import",
            json={"scope": "user", "json": json.dumps({"command": "npx"})},
        ),
        await api.post(
            "/api/mcp/import",
            json={"scope": "user", "name": "wrap", "json": json.dumps(wrapper)},
        ),
        await api.post("/api/mcp/import", json={"scope": "user", "json": "{}"}),
        await api.post(
            "/api/mcp/import",
            json={"scope": "user", "json": json.dumps({"bad": "not-an-object"})},
        ),
        await api.post(
            "/api/mcp/import",
            json={"scope": "user", "json": json.dumps({"bad": {"type": "http", "url": "ftp://x"}})},
        ),
    ]
    assert [r.status for r in refusals] == [400] * len(refusals)

    # Atomic refusal: a batch containing one new name and one existing name adds neither.
    dup_batch = await api.post(
        "/api/mcp/import",
        json={
            "scope": "user",
            "json": json.dumps(
                {
                    "mcpServers": {
                        "fresh-entry": {"command": "echo"},
                        "cloud": {"command": "echo"},
                    }
                }
            ),
        },
    )
    assert dup_batch.status == 409
    names = {s["name"] for s in (await _listing(api))["servers"]}
    assert "fresh-entry" not in names


@pytest.mark.asyncio
async def test_oauth_status_reports_configured_authenticated_and_expired_states(api):
    from koder_agent.mcp.oauth import MCPOAuthConfig, MCPOAuthFlow, save_tokens

    oauth = {"clientId": "cid", "clientSecret": "oauth-client-secret-1"}
    definition = {"type": "http", "url": "https://mcp.example.com/mcp", "oauth": oauth}
    assert (
        await api.post(
            "/api/mcp/import",
            json={"scope": "user", "name": "cloud", "json": json.dumps(definition)},
        )
    ).status == 201
    assert (
        await _add(
            api, "user", {"name": "plain", "transport": "http", "url": "https://plain.example.com"}
        )
    ).status == 201

    # Configured without saved tokens -> authenticated is False; plain server -> configured False.
    resp = await api.get("/api/mcp", params={"cwd": str(api.project)})
    raw = await resp.text()
    listing = await resp.json()
    assert "oauth-client-secret-1" not in raw
    assert _named(listing, "cloud")["oauth"] == {"configured": True, "authenticated": False}
    assert _named(listing, "plain")["oauth"] == {"configured": False, "authenticated": None}

    # Unauthenticated OAuth server refuses live connection test without network calls.
    unauth_test = await api.post("/api/mcp/cloud/test", json={"scope": "user"})
    assert unauth_test.status == 200
    unauth_text = await unauth_test.text()
    unauth_body = await unauth_test.json()
    assert "oauth-client-secret-1" not in unauth_text
    assert unauth_body["ok"] is False and unauth_body["tools"] == []
    assert "OAuth" in unauth_body["error"]

    # Saved valid token -> authenticated is True and tokens never leak.
    flow = MCPOAuthFlow("cloud", definition["url"], MCPOAuthConfig.from_dict(oauth))
    save_tokens(
        flow.cache_identity, {"access_token": "at-secret-1", "refresh_token": "rt-secret-1"}
    )
    resp = await api.get("/api/mcp", params={"cwd": str(api.project)})
    raw = await resp.text()
    assert (
        "at-secret-1" not in raw and "rt-secret-1" not in raw and "oauth-client-secret-1" not in raw
    )
    assert _named(await resp.json(), "cloud")["oauth"] == {
        "configured": True,
        "authenticated": True,
    }

    # Expired access token WITH refresh token -> still authenticated (refreshable).
    save_tokens(
        flow.cache_identity,
        {
            "access_token": "at-expired",
            "expires_in": 10,
            "obtained_at": 0,
            "refresh_token": "rt-ok",
        },
    )
    assert _named(await _listing(api), "cloud")["oauth"] == {
        "configured": True,
        "authenticated": True,
    }

    # Expired access token WITHOUT refresh token -> authenticated is False.
    save_tokens(
        flow.cache_identity,
        {"access_token": "at-expired", "expires_in": 10, "obtained_at": 0},
    )
    assert _named(await _listing(api), "cloud")["oauth"] == {
        "configured": True,
        "authenticated": False,
    }
    expired_test = await api.post("/api/mcp/cloud/test", json={"scope": "user"})
    assert expired_test.status == 200
    assert (await expired_test.json())["ok"] is False


@pytest.mark.asyncio
async def test_url_encoded_server_names_with_spaces_and_slashes(api, tmp_path):
    name = "my docs/v2"
    encoded = quote(name, safe="")
    trace = tmp_path / "encoded-trace.jsonl"

    # Missing server with encoded name returns 404.
    missing = await api.put(
        f"/api/mcp/{encoded}", json={"scope": "user", "server": {"command": "y"}}
    )
    assert missing.status == 404

    added = await _add(api, "user", _fixture_server(name, trace))
    assert added.status == 201, await added.text()
    assert _named(await added.json(), name, "user")["name"] == name

    # Test connection through the URL-encoded route.
    tested = await api.post(f"/api/mcp/{encoded}/test", json={"scope": "user"})
    assert tested.status == 200, await tested.text()
    tested_body = await tested.json()
    assert tested_body["ok"] is True
    assert tested_body["tools"][0]["name"] == "startup_echo"

    # Update and delete through the URL-encoded route.
    updated = await api.put(
        f"/api/mcp/{encoded}",
        json={"scope": "user", "server": {"command": "echo", "args": ["ok"]}},
    )
    assert updated.status == 200, await updated.text()
    assert _named(await updated.json(), name, "user")["command"] == "echo"

    deleted = await api.delete(f"/api/mcp/{encoded}", params={"scope": "user"})
    assert deleted.status == 200, await deleted.text()
    assert (await deleted.json())["servers"] == []


@pytest.mark.asyncio
async def test_project_approval_approve_reject_reset_and_test_gating(api, tmp_path):
    cwd = str(api.project)
    trace = tmp_path / "project-trace.jsonl"
    assert (await _add(api, "project", _fixture_server("proj-echo", trace))).status == 201

    initial = await _listing(api)
    entry = _named(initial, "proj-echo", "project")
    assert entry["approval"] == "pending" and entry["loaded"] is True
    assert len(initial["sources"]) == 1
    source = initial["sources"][0]
    digest = source["digest"]
    assert source["approval"] == "pending" and digest
    assert source["servers"][0]["name"] == "proj-echo"
    assert source["servers"][0]["executable"] == PYTHON

    # Testing an unapproved project server is refused before spawning it.
    unapproved = await api.post("/api/mcp/proj-echo/test", json={"scope": "project", "cwd": cwd})
    assert unapproved.status == 200
    unapproved_body = await unapproved.json()
    assert unapproved_body["ok"] is False and "Approval required" in unapproved_body["error"]
    assert not trace.exists()

    # Stale digest is refused with 409.
    stale = await api.post(
        "/api/mcp/proj-echo/approval",
        json={"cwd": cwd, "decision": "approve", "digest": "wrong-digest"},
    )
    assert stale.status == 409 and "changed since it was shown" in (await stale.json())["error"]

    # Approving with the current digest enables the server for connection tests.
    approved = await api.post(
        "/api/mcp/proj-echo/approval",
        json={"cwd": cwd, "decision": "approve", "digest": digest},
    )
    assert approved.status == 200, await approved.text()
    approved_body = await approved.json()
    assert _named(approved_body, "proj-echo", "project")["approval"] == "approved"
    assert approved_body["sources"][0]["approval"] == "approved"

    tested = await api.post("/api/mcp/proj-echo/test", json={"scope": "project", "cwd": cwd})
    assert tested.status == 200, await tested.text()
    tested_body = await tested.json()
    assert tested_body["ok"] is True
    assert tested_body["tools"] == [
        {"name": "startup_echo", "description": "Offline startup test tool"}
    ]
    assert trace.is_file()

    # Rejecting blocks connection tests again.
    rejected = await api.post(
        "/api/mcp/proj-echo/approval",
        json={"cwd": cwd, "decision": "reject", "digest": digest},
    )
    assert rejected.status == 200
    assert _named(await rejected.json(), "proj-echo", "project")["approval"] == "rejected"
    blocked = await api.post("/api/mcp/proj-echo/test", json={"scope": "project", "cwd": cwd})
    assert (await blocked.json())["ok"] is False

    # Reset clears stored choices back to pending.
    reset = await api.post(
        "/api/mcp/proj-echo/approval",
        json={"cwd": cwd, "decision": "reset"},
    )
    assert reset.status == 200
    reset_body = await reset.json()
    assert reset_body["reset"] >= 1
    assert _named(reset_body, "proj-echo", "project")["approval"] == "pending"

    # Approval refusal paths.
    bad_decision = await api.post(
        "/api/mcp/proj-echo/approval", json={"cwd": cwd, "decision": "allow"}
    )
    no_cwd = await api.post("/api/mcp/proj-echo/approval", json={"decision": "approve"})
    unknown = await api.post("/api/mcp/absent/approval", json={"cwd": cwd, "decision": "approve"})
    assert (bad_decision.status, no_cwd.status, unknown.status) == (400, 400, 404)


@pytest.mark.asyncio
async def test_connection_test_reports_stdio_success_failure_and_unloaded_project_server(
    api, tmp_path
):
    cwd = str(api.project)
    ok_trace = tmp_path / "ok.jsonl"
    fail_trace = tmp_path / "fail.jsonl"

    assert (await _add(api, "user", _fixture_server("good", ok_trace, mode="normal"))).status == 201
    assert (await _add(api, "user", _fixture_server("bad", fail_trace, mode="fail"))).status == 201

    ok_resp = await api.post("/api/mcp/good/test", json={"scope": "user", "cwd": cwd})
    assert ok_resp.status == 200
    assert await ok_resp.json() == {
        "ok": True,
        "tools": [{"name": "startup_echo", "description": "Offline startup test tool"}],
        "error": None,
        "output": None,
    }

    fail_resp = await api.post("/api/mcp/bad/test", json={"scope": "user", "cwd": cwd})
    assert fail_resp.status == 200
    fail_body = await fail_resp.json()
    assert fail_body["ok"] is False and fail_body["tools"] == []
    assert "fixture failure" in (fail_body["error"] or "")

    # Missing server -> 404.
    assert (await api.post("/api/mcp/nope/test", json={"scope": "user"})).status == 404

    # Project server referencing an unset env variable is declared but not loaded.
    (api.project / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "needs-env": {
                        "type": "http",
                        "url": "${KODER_TEST_UNSET_MCP_ENDPOINT}/mcp",
                    }
                }
            }
        )
    )
    listing = await _listing(api)
    unloaded = _named(listing, "needs-env", "project")
    assert unloaded["loaded"] is False and unloaded["problem"]

    unloaded_test = await api.post("/api/mcp/needs-env/test", json={"scope": "project", "cwd": cwd})
    assert unloaded_test.status == 200
    assert (await unloaded_test.json())["ok"] is False
    assert "does not load" in (await unloaded_test.json())["error"]

    unloaded_approve = await api.post(
        "/api/mcp/needs-env/approval", json={"cwd": cwd, "decision": "approve"}
    )
    assert unloaded_approve.status == 409


@pytest.mark.asyncio
async def test_validation_and_damaged_file_refusals(api, tmp_path):
    bad_requests = [
        await api.post(
            "/api/mcp", json={"scope": "global", "server": {"name": "a", "command": "x"}}
        ),
        await api.post(
            "/api/mcp", json={"scope": "project", "server": {"name": "a", "command": "x"}}
        ),
        await api.post(
            "/api/mcp", json={"scope": "local", "server": {"name": "a", "command": "x"}}
        ),
        await api.post("/api/mcp", json={"scope": "user", "server": "not-an-object"}),
        await _add(api, "user", {"name": "", "command": "x"}),
        await _add(api, "user", {"name": "!!!", "command": "x"}),
        await _add(api, "user", {"name": "line\nbreak", "command": "x"}),
        await _add(api, "user", {"name": "n" * 129, "command": "x"}),
        await _add(api, "user", {"name": "bad-t", "transport": "grpc", "command": "x"}),
        await _add(api, "user", {"name": "no-cmd", "transport": "stdio"}),
        await _add(api, "user", {"name": "no-url", "transport": "http"}),
        await _add(
            api, "user", {"name": "bad-url", "transport": "http", "url": "ftp://example.com"}
        ),
        await _add(
            api,
            "user",
            {
                "name": "conflict-tools",
                "command": "x",
                "allowed_tools": ["t1"],
                "blocked_tools": ["t1"],
            },
        ),
        await _add(api, "user", {"name": "bad-env", "command": "x", "env": {"A=B": "1"}}),
        await _add(
            api,
            "user",
            {
                "name": "bad-hdr",
                "transport": "http",
                "url": "https://example.com",
                "headers": {"Bad Header": "1"},
            },
        ),
        await _add(api, "user", {"name": "bad-cache", "command": "x", "cache_tools_list": "yes"}),
        await api.delete("/api/mcp/anything", params={"scope": "project"}),
        await api.delete("/api/mcp/anything", params={"scope": "bogus"}),
    ]
    assert [r.status for r in bad_requests] == [400] * len(bad_requests)

    # Duplicate server in same scope returns 409; attempting to rename on PUT returns 400.
    assert (await _add(api, "user", {"name": "orig", "command": "echo"})).status == 201
    dup = await _add(api, "user", {"name": "orig", "command": "echo"})
    rename = await api.put(
        "/api/mcp/orig", json={"scope": "user", "server": {"name": "renamed", "command": "echo"}}
    )
    assert (dup.status, rename.status) == (409, 400)
    assert "cannot be renamed" in (await rename.json())["error"]

    # Damaged .mcp.json marks project scope unwritable and refuses writes with 409.
    (api.project / ".mcp.json").write_text("{broken json")
    damaged_listing = await _listing(api)
    proj_scope = next(s for s in damaged_listing["scopes"] if s["scope"] == "project")
    assert proj_scope["writable"] is False and proj_scope["error"]
    assert (await _add(api, "project", {"name": "p1", "command": "echo"})).status == 409

    # Symlinked .mcp.json is also refused with 409 and marked unwritable.
    (api.project / ".mcp.json").unlink()
    outside = tmp_path / "outside.json"
    outside.write_text('{"mcpServers": {}}')
    (api.project / ".mcp.json").symlink_to(outside)
    symlink_listing = await _listing(api)
    proj_scope = next(s for s in symlink_listing["scopes"] if s["scope"] == "project")
    assert proj_scope["writable"] is False and "symlink" in proj_scope["error"]
    assert (await _add(api, "project", {"name": "p2", "command": "echo"})).status == 409

    # Damaged config.yaml marks user scope unwritable and refuses writes with 409.
    (api.home / ".koder" / "config.yaml").write_text("model:\n  reasoning_effort: [unterminated\n")
    broken_cfg = await _listing(api)
    user_scope = next(s for s in broken_cfg["scopes"] if s["scope"] == "user")
    assert user_scope["writable"] is False and user_scope["error"]
    assert (await _add(api, "user", {"name": "u2", "command": "echo"})).status == 409


@pytest.mark.asyncio
async def test_mcp_oauth_form_fields_round_trip_and_keep_secret(api):
    # Create an HTTP server with structured OAuth fields
    created = await api.post(
        "/api/mcp",
        json={
            "scope": "user",
            "server": {
                "name": "oauth-srv",
                "transport": "http",
                "url": "https://mcp.example.com/mcp",
                "oauth": {
                    "client_id": "web-client-1",
                    "client_secret": "super-secret-oauth-val",
                    "callback_port": 8765,
                    "auth_server_metadata_url": "https://auth.example.com/.well-known/oauth-authorization-server",
                    "scopes": ["read:tools", "write:tools"],
                },
            },
        },
    )
    assert created.status == 201, await created.text()
    raw = await created.text()
    assert "super-secret-oauth-val" not in raw
    entry = _named(json.loads(raw), "oauth-srv", "user")
    assert entry["oauth"] == {"configured": True, "authenticated": False}
    assert entry["oauth_config"] == {
        "client_id": "web-client-1",
        "client_secret_set": True,
        "callback_port": 8765,
        "auth_server_metadata_url": "https://auth.example.com/.well-known/oauth-authorization-server",
        "scopes": ["read:tools", "write:tools"],
    }

    # Update client_id while keeping stored client_secret via {"$secret": True}
    updated = await api.put(
        "/api/mcp/oauth-srv",
        json={
            "scope": "user",
            "server": {
                "transport": "http",
                "url": "https://mcp.example.com/mcp",
                "oauth": {
                    "client_id": "web-client-2",
                    "client_secret": {"$secret": True},
                    "callback_port": 9001,
                    "scopes": ["read:tools"],
                },
            },
        },
    )
    assert updated.status == 200, await updated.text()
    up_raw = await updated.text()
    assert "super-secret-oauth-val" not in up_raw
    up_entry = _named(json.loads(up_raw), "oauth-srv", "user")
    assert up_entry["oauth_config"]["client_id"] == "web-client-2"
    assert up_entry["oauth_config"]["client_secret_set"] is True
    assert up_entry["oauth_config"]["callback_port"] == 9001
    assert up_entry["oauth_config"]["scopes"] == ["read:tools"]

    # Clearing OAuth with null removes it cleanly
    cleared = await api.put(
        "/api/mcp/oauth-srv",
        json={
            "scope": "user",
            "server": {
                "transport": "http",
                "url": "https://mcp.example.com/mcp",
                "oauth": None,
            },
        },
    )
    assert cleared.status == 200
    clr_entry = _named(await cleared.json(), "oauth-srv", "user")
    assert clr_entry["oauth"] == {"configured": False, "authenticated": None}
    assert clr_entry["oauth_config"] is None
