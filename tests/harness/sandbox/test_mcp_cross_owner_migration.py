"""Store-level migration retires live legacy MCP consumers outside its caller."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.harness.sandbox.control import WorkspaceControl
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.mcp import oauth
from koder_agent.mcp.oauth_vault import MCPOAuthVault
from koder_agent.mcp.server_config import MCPServerType
from tests.harness.auth.test_mcp_vault_commands import write_project
from tests.harness.auth.test_vault_commands import input_fd
from tests.harness.sandbox.test_mcp_active_migration import (
    assert_unselected_unchanged,
    tool_calls,
)
from tests.harness.sandbox.test_mcp_active_migration import (
    legacy_runtime as legacy_runtime,
)
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.harness.sandbox.test_mcp_runtime_auth import runtime_binding as runtime_binding
from tests.mcp.test_managed_http import fixture as fixture
from tests.mcp.test_managed_http import reply


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
@pytest.mark.parametrize("protocol", ["http", "sse"])
async def test_direct_store_migration_retires_legacy_connection_and_preserves_peer(
    legacy_runtime, protocol
):
    env = legacy_runtime
    call_target = "/mcp"
    selected_targets = {b"/mcp"}
    if protocol == "sse":
        base = f"https://mcp.test:{env.port}"
        config = env.selected_config.model_copy(
            update={"transport_type": MCPServerType.SSE, "url": base + "/sse"}
        )
        flow = oauth.MCPOAuthFlow(
            config.name, config.url, oauth.MCPOAuthConfig.from_dict(config.oauth)
        )
        assert flow.cache_identity != env.adapter.identity
        tokens = oauth._bound_tokens(
            {**oauth.load_tokens(env.adapter.identity), "resource": config.url},
            flow._server_binding(
                {
                    "issuer": base + "/",
                    "authorization_endpoint": base + "/authorize",
                    "token_endpoint": base + "/token",
                    "registration_endpoint": base + "/register",
                }
            ),
        )
        oauth.save_tokens(flow.cache_identity, tokens)
        env.adapter = MCPOAuthVault(flow.cache_identity, env.vault)
        env.selected_config = config
        env.config_manager.list_servers.return_value = [env.unselected_config, config]
        call_target = "/messages?session_id=synthetic"
        selected_targets = {b"/sse", call_target.encode()}
    owner = await env.load()
    selected = owner.reconnection_managers["selected"].server
    selected_transport = selected._koder_current_transport()
    peer = owner.reconnection_managers["unselected"].server
    peer_transport = peer._koder_current_transport()
    epoch = env.runtime.control.epoch

    assert (await selected.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    before = tool_calls(env, call_target)
    assert len(before) == 1
    assert dict(before[0][0].headers)[b"authorization"] == b"Bearer synthetic-access-old"
    if protocol == "sse":
        assert any(
            request.method == b"GET" and request.target == b"/sse" for request, _ in env.requests
        )
        assert env.runtime._legacy_mcp_uses["selected"]._connections
        assert env.unselected_config.transport_type == MCPServerType.HTTP
    await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)

    # This is the same storage entry point used by a standalone migration. It
    # has no reference to the ManagedSandbox or MCPServerSet above.
    receipt = await asyncio.wait_for(env.adapter.migrate(), 5)
    assert receipt.cleanup_complete
    assert (oauth._token_dir(env.adapter.identity) / "vault-route.json").is_file()
    assert not oauth._token_file(env.adapter.identity).exists()
    assert (await env.adapter.load()).tokens["access_token"] == "synthetic-access-old"
    await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
    requests_at_cutover = sum(request.target in selected_targets for request, _ in env.requests)

    response, error = None, None
    try:
        response = await asyncio.wait_for(selected.call_tool("echo", {}), 3)
    except Exception as caught:
        error = caught
    after = tool_calls(env, call_target)
    assert error is not None, (
        f"migration left the legacy consumer usable: response={response}, "
        f"new_calls={len(after) - len(before)}, "
        f"authorization={dict(after[-1][0].headers).get(b'authorization')!r}"
    )
    assert len(after) == len(before)
    assert (
        sum(request.target in selected_targets for request, _ in env.requests)
        == requests_at_cutover
    )
    assert selected_transport.session is None
    assert selected_transport._koder_connection._task.done()
    assert not env.runtime._legacy_mcp_uses["selected"]._connections
    assert owner.pending_servers == ("selected",)
    assert not owner.is_closed and "selected" not in env.runtime.control.ready_mcp
    await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_direct_migration_retires_selected_connections_in_every_owner(legacy_runtime):
    env = legacy_runtime
    first, second = await env.load(), await env.load()
    assert first is not second
    epoch = env.runtime.control.epoch
    connections = []
    for owner in (first, second):
        selected = owner.reconnection_managers["selected"].server
        peer = owner.reconnection_managers["unselected"].server
        peer_transport = peer._koder_current_transport()
        connections.append(
            (owner, selected, selected._koder_current_transport(), peer, peer_transport)
        )
        assert (await selected.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
    assert len(tool_calls(env, "/mcp")) == 2

    assert (await asyncio.wait_for(env.adapter.migrate(), 5)).cleanup_complete
    for owner, selected, transport, peer, peer_transport in connections:
        assert transport.session is None
        assert owner.pending_servers == ("selected",) and not owner.is_closed
        with pytest.raises(Exception):
            await selected.call_tool("echo", {})
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
    assert len(tool_calls(env, "/mcp")) == 2
    assert "selected" not in env.runtime.control.ready_mcp


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_direct_migration_retires_shared_identity_across_distinct_workspaces(
    legacy_runtime, binding, tmp_path
):
    from tests.harness.sandbox.test_mcp_active_migration import legacy_runtime as legacy_fixture

    first = legacy_runtime
    first_owner = await first.load()
    with pytest.MonkeyPatch.context() as second_patch:
        second_runtime = runtime_binding.__wrapped__(
            binding, tmp_path / "second-workspace", second_patch
        )
        second_legacy = None
        try:
            second_legacy = legacy_fixture.__wrapped__(await anext(second_runtime), second_patch)
            second = await anext(second_legacy)
            second_owner = await second.load()
            assert isinstance(first.runtime, ManagedSandbox)
            assert isinstance(second.runtime, ManagedSandbox)
            assert isinstance(first.runtime.control, WorkspaceControl)
            assert isinstance(second.runtime.control, WorkspaceControl)
            assert first.runtime is not second.runtime
            assert first.runtime.control is not second.runtime.control
            assert first.controls.runtime_id != second.controls.runtime_id
            assert first.runtime.origin != second.runtime.origin
            assert first.runtime.data_root != second.runtime.data_root
            assert first.runtime._legacy_mcp_uses["selected"].identity == (
                second.runtime._legacy_mcp_uses["selected"].identity
            )

            connections = []
            for env, owner in ((first, first_owner), (second, second_owner)):
                selected = owner.reconnection_managers["selected"].server
                transport = selected._koder_current_transport()
                peer = owner.reconnection_managers["unselected"].server
                peer_transport = peer._koder_current_transport()
                epoch = env.runtime.control.epoch
                connections.append((env, owner, selected, transport, peer, peer_transport, epoch))
                assert (await selected.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
                await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
            assert len(tool_calls(first, "/mcp")) == 2

            assert (await asyncio.wait_for(first.adapter.migrate(), 5)).cleanup_complete
            for env, owner, selected, transport, peer, peer_transport, epoch in connections:
                assert transport.session is None
                assert owner.pending_servers == ("selected",) and not owner.is_closed
                assert "selected" not in env.runtime.control.ready_mcp
                with pytest.raises(Exception):
                    await selected.call_tool("echo", {})
                await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
            assert len(tool_calls(first, "/mcp")) == 2
        finally:
            # Both workspaces share the fixture's gate/Vault; drain their
            # connections before either control runtime closes those services.
            await first.runtime.aclose()
            if second_legacy is not None:
                await second_legacy.aclose()
            await second_runtime.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
@pytest.mark.parametrize("construction", ["initial", "reconnect"])
async def test_pending_migration_cancels_and_joins_constructor_waiting_for_refresh_lock(
    legacy_runtime, monkeypatch, construction
):
    env = legacy_runtime
    owner = original_transport = None
    if construction == "reconnect":
        owner = await env.load()
        selected = owner.reconnection_managers["selected"].server
        original_transport = selected._koder_current_transport()
        assert (await selected.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    before_calls = len(tool_calls(env, "/mcp"))
    tokens = oauth.load_tokens(env.adapter.identity)
    oauth.save_tokens(env.adapter.identity, {**tokens, "expires_in": 0})
    migration_entered, refresh_entered = asyncio.Event(), asyncio.Event()
    refresh_acquired, refresh_exited = asyncio.Event(), asyncio.Event()
    release_prepare = threading.Event()
    loop = asyncio.get_running_loop()
    original_prepare = env.adapter._prepare
    original_refresh_grant = oauth._locked_refresh_grant

    def held_prepare():
        # migrate() already owns the real refresh lock at this boundary.
        loop.call_soon_threadsafe(migration_entered.set)
        assert release_prepare.wait(10), "test did not release migration preparation"
        return original_prepare()

    @asynccontextmanager
    async def observed_refresh_grant(identity):
        assert identity == env.adapter.identity
        refresh_entered.set()
        try:
            async with original_refresh_grant(identity):
                refresh_acquired.set()
                yield
        finally:
            refresh_exited.set()

    monkeypatch.setattr(env.adapter, "_prepare", held_prepare)
    monkeypatch.setattr(oauth, "_locked_refresh_grant", observed_refresh_grant)
    migration = asyncio.create_task(env.adapter.migrate())
    operation = None
    try:
        await asyncio.wait_for(migration_entered.wait(), 3)
        operation = asyncio.create_task(
            env.load()
            if owner is None
            else owner.reconnection_managers["selected"].reconnect_if_needed(force=True)
        )
        await asyncio.wait_for(refresh_entered.wait(), 5)
        owner = env.runtime._mcp_owners[0]
        use = env.runtime._legacy_mcp_uses["selected"]
        (constructor,) = use._constructing
        peer = owner.reconnection_managers["unselected"].server
        peer_transport = peer._koder_current_transport()
        epoch = env.runtime.control.epoch
        assert not constructor.done() and not refresh_acquired.is_set()
        assert not (oauth._token_dir(env.adapter.identity) / "vault-route.json").exists()
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)

        release_prepare.set()
        assert (await asyncio.wait_for(asyncio.shield(migration), 5)).cleanup_complete
        assert refresh_exited.is_set() and not refresh_acquired.is_set()
        assert constructor.cancelled()
        assert use._released and not use._constructing
        assert not (oauth._token_dir(env.adapter.identity) / use.lease.name).exists()
        outcome = await asyncio.wait_for(asyncio.shield(operation), 3)
        assert not operation.cancelled()
        if construction == "initial":
            assert outcome is owner
        else:
            assert outcome is False and original_transport.session is None
        assert owner.pending_servers == ("selected",) and not owner._connecting
        assert len(tool_calls(env, "/mcp")) == before_calls
        assert not any(request.target == b"/token" for request, _ in env.requests)
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
    finally:
        release_prepare.set()
        operations = [migration, *([operation] if operation is not None else [])]
        await asyncio.wait_for(
            asyncio.shield(asyncio.gather(*operations, return_exceptions=True)), 12
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_independent_cli_waits_for_active_transport_retirement_then_explicit_bind(
    legacy_runtime, tmp_path, monkeypatch, python_child_environment
):
    env = legacy_runtime
    owner = await env.load()
    selected = owner.reconnection_managers["selected"].server
    transport = selected._koder_current_transport()
    peer = owner.reconnection_managers["unselected"].server
    peer_transport = peer._koder_current_transport()
    epoch = env.runtime.control.epoch
    assert (await selected.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)

    write_project(env.runtime.origin / ".mcp.json", [env.selected_config])
    passphrase = b"synthetic-cli-migration-passphrase"
    cli_vault = SecretStore()
    assert cli_vault.path == Path.home() / ".koder/vault/v1/vault.enc"
    await cli_vault.unlock(UnlockSource.passphrase(passphrase))
    await cli_vault.lock()
    child_environment = {
        **python_child_environment,
        "HOME": str(Path.home()),
        "USERPROFILE": str(Path.home()),
    }
    entered, release_response = asyncio.Event(), asyncio.Event()
    cleanup_entered, release_cleanup = asyncio.Event(), asyncio.Event()
    original_cleanup = transport.cleanup

    async def held_call(request, body):
        message = json.loads(body) if body else {}
        if message.get("method") == "tools/call":
            entered.set()
            await release_response.wait()
        result = reply(message)
        return (200, result) if result is not None else (202, {})

    async def held_cleanup():
        cleanup_entered.set()
        await release_cleanup.wait()
        await original_cleanup()

    env.routes["/mcp"] = held_call
    monkeypatch.setattr(transport, "cleanup", held_cleanup)
    call = asyncio.create_task(selected.call_tool("echo", {}))
    process = communication = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        with input_fd(tmp_path / "cli-unlock", passphrase) as descriptor:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "koder_agent.cli",
                "vault",
                "migrate-mcp",
                "selected",
                "--unlock-fd",
                str(descriptor),
                pass_fds=(descriptor,),
                env=child_environment,
                cwd=env.runtime.origin,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        communication = asyncio.create_task(process.communicate())
        await asyncio.wait_for(cleanup_entered.wait(), 10)
        assert process.returncode is None and not communication.done()
        route_path = oauth._token_dir(env.adapter.identity) / "vault-route.json"
        assert json.loads(route_path.read_text())["phase"] == "pending"
        assert oauth._token_file(env.adapter.identity).is_file()
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)

        release_cleanup.set()
        stdout, stderr = await asyncio.wait_for(asyncio.shield(communication), 10)
        output = (stdout + stderr).decode()
        assert process.returncode == 0, output
        assert "Migrated MCP server selected:" in output
        assert "legacy source cleanup complete" in output
        assert "synthetic" not in output
        assert transport.session is None
        done, _pending = await asyncio.wait({call}, timeout=2)
        assert call in done and not call.cancelled()
        assert getattr(call.exception(), "unsafe_to_replay", False)
        assert len(tool_calls(env, "/mcp")) == 2
        assert owner.pending_servers == ("selected",)
        assert "selected" not in env.runtime.control.ready_mcp
        assert json.loads(route_path.read_text())["phase"] == "active"
        assert not oauth._token_file(env.adapter.identity).exists()
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)

        release_response.set()
        env.routes.pop("/mcp")
        await cli_vault.unlock(UnlockSource.passphrase(passphrase))
        assert (await MCPOAuthVault(env.adapter.identity, cli_vault).load()).tokens[
            "access_token"
        ] == "synthetic-access-old"
        monkeypatch.setattr(env.controls, "_vault", cli_vault)
        assert (await env.command("bind-mcp", "selected")).startswith("MCP OAuth bound:")
        assert owner in env.runtime._mcp_owners and owner.pending_servers == ()
        assert env.runtime.mcp_oauth_consumer(env.selected_config) is not None
        rebound = owner.reconnection_managers["selected"].server
        assert (await rebound.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
        assert len(tool_calls(env, "/mcp")) == 3
        await assert_unselected_unchanged(env, owner, peer, peer_transport, epoch)
    finally:
        release_cleanup.set()
        release_response.set()
        env.routes.pop("/mcp", None)
        if process is not None and process.returncode is None:
            process.kill()
        if communication is not None:
            await asyncio.wait_for(asyncio.shield(communication), 10)
        await asyncio.wait_for(asyncio.shield(asyncio.gather(call, return_exceptions=True)), 12)
        await env.runtime.aclose()
        await cli_vault.lock()
