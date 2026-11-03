"""Exercise Provider OAuth across live workspace refresh and close-time Memory."""

from __future__ import annotations

import hashlib
import json
import ssl
import tempfile
import traceback
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@asynccontextmanager
async def provider_peer(base, current_runtime):
    """Serve synthetic responses with a private CA and record content-free facts."""
    from aiohttp import web

    from koder_agent.harness.sandbox.control import Phase
    from koder_agent.harness.sandbox.proxy import _RuntimeCA

    with tempfile.TemporaryDirectory(prefix="provider-tls-", dir=base) as directory:
        ca = _RuntimeCA(Path(directory), maximum_hosts=1)
        context = ssl.create_default_context(cafile=str(ca.ca_certificate))
        assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
        peer = SimpleNamespace(
            secret="synthetic-docker-provider-access",
            requests=[],
            stage="before-refresh",
            client_context=context,
            ca_path=ca.ca_certificate,
            ca_sha256=hashlib.sha256(ca.ca_certificate.read_bytes()).hexdigest(),
            closed=False,
        )
        extracted = json.dumps({"rollout_slug": "", "rollout_summary": "", "raw_memory": ""})

        async def handle(request):
            runtime = current_runtime()
            payload = await request.json()
            tls = request.transport.get_extra_info("ssl_object")
            authorized = request.headers.get("Authorization") == f"Bearer {peer.secret}"
            peer.requests.append(
                {
                    "stage": peer.stage,
                    "phase": runtime.control.phase.value,
                    "epoch": runtime.control.epoch,
                    "path": request.path,
                    "tls_version": tls.version() if tls is not None else None,
                    "authorized": authorized,
                    "message_count": len(payload.get("messages", [])),
                }
            )
            if not authorized:
                return web.json_response(
                    {
                        "error": {
                            "type": "authentication_error",
                            "message": "synthetic credential required",
                        }
                    },
                    status=401,
                )
            assert tls is not None and payload["messages"]
            assert runtime.control.phase == (
                Phase.CLOSING if peer.stage == "normal-close" else Phase.RUN
            )
            assert runtime._closing_compute.get() is False  # Independent server task.
            return web.json_response(
                {
                    "id": "msg_synthetic_provider",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {
                            "type": "text",
                            "text": extracted
                            if peer.stage == "normal-close"
                            else "Provider request authorized",
                        }
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 20, "output_tokens": 10},
                }
            )

        app = web.Application()
        app.router.add_post("/{tail:.*}", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ca.context("127.0.0.1")).start()
            peer.origin = f"https://127.0.0.1:{runner.addresses[0][1]}"
            yield peer
        finally:
            await runner.cleanup()
            ca.contexts.clear()
            peer.closed = True


def verified_session_factory(context):
    """Keep the real aiohttp transport and traces with this private trust root."""
    import aiohttp

    session_type = aiohttp.ClientSession

    def session(**kwargs):
        if "connector" not in kwargs:
            kwargs["connector"] = aiohttp.TCPConnector(ssl=context)
        return session_type(**kwargs)

    return session


async def verify_provider_oauth(*, base, workspace, report, client):
    import aiohttp
    import docker
    from agents import Runner

    from koder_agent.agentic.agent import create_dev_agent
    from koder_agent.auth import client_integration, providers
    from koder_agent.auth.base import OAuthTokens
    from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
    from koder_agent.auth.providers.claude import ClaudeOAuthLLM
    from koder_agent.auth.token_storage import OAuthVaultRequiredError, TokenStorage
    from koder_agent.auth.vault import UnlockSource
    from koder_agent.harness.auth.vault_commands import vault_session_command
    from koder_agent.harness.sandbox import provider_auth
    from koder_agent.harness.sandbox.control import Phase, workspace_authority_scope
    from koder_agent.mcp import MCPServerSet

    runtime = peer = None
    template_owner = MCPServerSet()
    try:
        async with provider_peer(base, lambda: runtime) as peer:
            source = TokenStorage(base / "synthetic-provider-tokens")
            source._use_keychain = False
            source.save(OAuthTokens("claude", peer.secret, "synthetic-refresh", 9_999_999_999_999))

            def synthetic_origins(provider):
                assert provider == "claude", "acceptance requested an unconfigured provider"
                return (peer.origin,)

            async with AsyncExitStack() as overrides:
                overrides.enter_context(
                    patch.object(client_integration, "get_token_storage", lambda: source)
                )
                overrides.enter_context(
                    patch.object(provider_auth, "provider_origins", synthetic_origins)
                )
                overrides.enter_context(
                    patch.object(providers, "_claude_oauth_llm", ClaudeOAuthLLM())
                )
                overrides.enter_context(
                    patch("koder_agent.auth.providers.claude.ANTHROPIC_API_BASE", peer.origin)
                )
                overrides.enter_context(
                    patch.object(
                        aiohttp, "ClientSession", verified_session_factory(peer.client_context)
                    )
                )
                runtime = await workspace(
                    "provider-preservation",
                    version=1,
                    network={"mode": "disabled", "transport": "host_tools"},
                    limits={"workspaceTtlSeconds": 300},
                    memory={
                        "read": None,
                        "generate": {
                            "phase_one_model": "claude/claude-sonnet-4-5",
                            "phase_two_model": "claude/claude-sonnet-4-5",
                        },
                    },
                )

                async def close_with_local_provider():
                    peer.stage = "normal-close"
                    await runtime.aclose()

                # Keep the synthetic source, endpoint and TLS trust alive even
                # if an assertion fails before normal close is reached.
                overrides.push_async_callback(close_with_local_provider)
                vault = runtime.control_runtime.vault
                await vault.unlock(UnlockSource.passphrase(b"synthetic-owned-acceptance-vault"))
                migrated = await vault_session_command(
                    runtime.control_runtime, ["migrate-provider", "claude"], source=source
                )
                assert "Migrated provider claude" in migrated
                assert not source._get_token_path("claude").exists()
                bound = await vault_session_command(
                    runtime.control_runtime,
                    ["bind-provider", "claude"],
                    sandbox=runtime,
                    source=source,
                )
                assert "Provider OAuth bound: claude" in bound
                assert runtime._provider_auth.status()[0]["content_updates"] is True

                def provider_approvals():
                    return [
                        item
                        for item in report.get("approval_calls", [])
                        if item["tool"] == "sandbox_provider_oauth"
                    ]

                assert len(provider_approvals()) == 1
                session = await runtime.workspace.start()
                identity = asdict(runtime.control.identity)
                container = session.state.container_id
                epoch, expiry = runtime.control.epoch, runtime.control.absolute_expires_at
                assert expiry is not None
                volumes = tuple(runtime.backend_control.volume_mounts)
                report["provider_resources"] = {
                    "identity": identity,
                    "container_id": container,
                    "volume_ids": list(volumes),
                }
                allocation_path = (
                    runtime.data_root / "allocations" / f"{identity['generation']}.json"
                )
                allocation = json.loads(allocation_path.read_text())
                daemon_id = client.info()["ID"]
                assert allocation["backend_context"]["daemon_id"] == daemon_id
                assert allocation["resource_ids"]["container_id"] == container
                report["provider_allocation"] = {
                    key: allocation[key]
                    for key in (
                        "generation",
                        "request_state",
                        "creation_settled",
                        "backend_context",
                        "resource_ids",
                    )
                }
                old_consumer = runtime._provider_auth._consumer
                with workspace_authority_scope(runtime):
                    template = await create_dev_agent(
                        [],
                        name="synthetic-provider-template",
                        instructions_override="Return a brief confirmation.",
                        model_override="claude/claude-sonnet-4-5",
                        _mcp_servers=template_owner,
                    )
                agent = runtime.agent(
                    name="synthetic-provider-main",
                    instructions="Return a brief confirmation.",
                    model=template.model,
                    model_settings=template.model_settings,
                    tools=runtime.tools,
                )
                agent_identity = id(agent)

                async def run_model(stage):
                    peer.stage = stage
                    with workspace_authority_scope(runtime):
                        result = await Runner.run(
                            agent,
                            f"Synthetic provider request {stage}",
                            run_config=await runtime.run_config(),
                        )
                        assert result.final_output == "Provider request authorized", (
                            result.final_output
                        )
                        await runtime.capture_result(result, agent=agent)

                await run_model("before-refresh")
                written = await runtime.execute_owned_argv(
                    [
                        "python3",
                        "-c",
                        "from pathlib import Path; Path('provider-kept.txt').write_text('workspace independent edit\\n')",
                    ],
                    timeout=10,
                )
                assert written.exit_code == 0, written.stderr
                budget_before = runtime.prepared.input_budget.summary()
                host_value = b"provider host refresh\n"
                (runtime.origin / "sample.txt").write_bytes(host_value)
                refreshed = await runtime.refresh_inputs(["sample.txt"])
                assert any(
                    item["path"] == "repo/sample.txt" and item["status"] == "applied"
                    for item in refreshed["items"]
                ), refreshed
                assert await runtime.files._read_bytes("repo/sample.txt") == host_value
                assert (
                    await runtime.files._read_bytes("repo/provider-kept.txt")
                    == b"workspace independent edit\n"
                )
                assert not (runtime.origin / "provider-kept.txt").exists()
                assert (runtime.origin / "sample.txt").read_bytes() == host_value
                assert id(agent) == agent_identity and asdict(runtime.control.identity) == identity
                assert (await runtime.workspace.start()).state.container_id == container
                assert (
                    runtime.control.epoch == epoch + 1
                    and runtime.control.absolute_expires_at == expiry
                )
                budget_after = runtime.prepared.input_budget.summary()
                assert budget_after["bytes"] == budget_before["bytes"] + len(host_value)
                assert budget_after["files"] == budget_before["files"] + 1
                assert len(provider_approvals()) == 1
                assert runtime._provider_auth.status()[0]["owner_admission"] == "current"
                try:
                    await old_consumer.tokens("claude")
                except OAuthConsumerDeniedError:
                    pass
                else:
                    raise AssertionError("retired provider consumer regained access")
                await run_model("after-refresh")
                with workspace_authority_scope(None):
                    try:
                        await client_integration.async_get_oauth_token("claude")
                    except OAuthVaultRequiredError:
                        pass
                    else:
                        raise AssertionError("unbound boundary inherited a provider grant")
                report["provider_content_refresh"] = {
                    "batch": refreshed["id"],
                    "epoch_before": epoch,
                    "epoch_after": runtime.control.epoch,
                    "absolute_expiry_before": expiry,
                    "absolute_expiry_after": runtime.control.absolute_expires_at,
                    "budget_before": budget_before,
                    "budget_after": budget_after,
                    "provider_approval_count": 1,
                    "same_agent": True,
                    "workspace_edit_preserved": True,
                    "old_consumer_rejected": True,
                }
                assert runtime.memory.pending
                pending_memory = len(runtime.memory.pending)
                peer.stage = "normal-close"
                await runtime.aclose()
                assert runtime.memory.status == "generated", runtime.memory.state()
                assert runtime.control.phase == Phase.CLOSED
                assert runtime.control.stop_result.status == "confirmed-deleted"
                assert [item["stage"] for item in peer.requests[:2]] == [
                    "before-refresh",
                    "after-refresh",
                ]
                assert (
                    len([item for item in peer.requests if item["phase"] == "CLOSING"])
                    == pending_memory
                )
                assert all(item["authorized"] and item["tls_version"] for item in peer.requests)
                assert runtime._provider_auth._consumer is None and not vault.is_unlocked
                saved = json.loads((runtime.data_root / "state.json").read_text())
                assert (
                    saved["status"] == "closed" and saved["memory_state"]["status"] == "generated"
                )
                assert peer.secret not in json.dumps(saved)
                snapshot = saved["sandbox_state"]["snapshot"]
                snapshot_path = runtime.data_root / "snapshots" / f"{snapshot['id']}.tar"
                assert snapshot_path.is_file()
                report["provider_snapshot"] = {
                    "id": snapshot["id"],
                    "size": snapshot_path.stat().st_size,
                    "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                }
                allocation = json.loads(allocation_path.read_text())
                assert allocation["request_state"] == "deleted"
                assert allocation["stop_result"]["status"] == "confirmed-deleted"
                assert allocation["backend_context"]["daemon_id"] == daemon_id
                report["provider_allocation_closed"] = {
                    key: allocation[key]
                    for key in (
                        "generation",
                        "request_state",
                        "creation_settled",
                        "backend_context",
                        "resource_ids",
                        "stop_result",
                    )
                }
                report["provider_requests"] = peer.requests
                report["provider_volumes"] = list(volumes)
                report["provider_tls"] = {"ca_sha256": peer.ca_sha256, "certificate_verified": True}
                for name in volumes:
                    try:
                        client.volumes.get(name)
                    except docker.errors.NotFound:
                        continue
                    raise AssertionError("owned provider workspace volume survived close")
                report["checks"].extend(
                    [
                        "explicit synthetic migration/bind authorizes controlled content continuation without another provider approval",
                        "same real SDK agent makes verified TLS Provider calls in RUN before and after workspace content refresh",
                        "refresh preserves independent workspace edits, generation/container/absolute deadline and cumulative input budget",
                        "old provider consumer cannot send after refresh; unbound host/child boundary cannot inherit its grant",
                        "normal-close real SDK Memory still uses the approved preservation scope, then releases the consumer and Vault",
                        "closed snapshot and generated Memory persist without credential material; owned volumes are absent",
                    ]
                )
    except BaseException as error:
        report["provider_error_frames"] = traceback.format_tb(
            (error.__cause__ or error).__traceback__
        )
        raise
    finally:
        await template_owner.aclose()
        if peer is not None:
            report["provider_requests"] = peer.requests
            report["provider_tls_cleanup"] = {
                "server_closed": peer.closed,
                "ca_directory_removed": not peer.ca_path.parent.exists(),
            }
