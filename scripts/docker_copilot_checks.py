"""Real Docker and installed Copilot SDK acceptance against an owned TLS issuer."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import socket
import ssl
import tarfile
import tempfile
import time
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docker_provider_oauth_checks import verified_session_factory

PROVIDER = "github_copilot"
REPLY = "Copilot workspace authorized"


@asynccontextmanager
async def copilot_peer(base):
    """Synthetic device login, token exchange, Chat and Responses on localhost TLS."""
    from aiohttp import web
    from cryptography.hazmat.primitives import serialization

    from koder_agent.harness.sandbox.proxy import _RuntimeCA

    temporary = tempfile.TemporaryDirectory(prefix="copilot-tls-", dir=base)
    with temporary as directory:
        ca = _RuntimeCA(Path(directory), maximum_hosts=1)
        peer = SimpleNamespace(
            api_token="synthetic-docker-copilot-api",
            github_token="synthetic-docker-copilot-github",
            requests=[],
            stage="initial",
            hold=False,
            first=asyncio.Event(),
            release=asyncio.Event(),
            login_hold=False,
            login_started=asyncio.Event(),
            login_release=asyncio.Event(),
            closed=False,
            cleanup={},
            ca_path=ca.ca_certificate,
            client_context=ssl.create_default_context(cafile=ca.ca_certificate),
        )

        def api_info():
            return {
                "token": peer.api_token,
                "expires_at": int(time.time()) + 3600,
                "endpoints": {"api": peer.origin},
            }

        peer.api_info = api_info

        async def handle(request):
            payload = await request.json() if request.method == "POST" else {}
            tls = request.transport.get_extra_info("ssl_object")
            path = request.path
            expected = (
                "token " + peer.github_token
                if path == "/token"
                else "Bearer " + peer.api_token
                if path in ("/chat/completions", "/responses")
                else None
            )
            authorized = expected is None or request.headers.get("Authorization") == expected
            peer.requests.append(
                {
                    "stage": peer.stage,
                    "path": path,
                    "method": request.method,
                    "stream": bool(payload.get("stream")),
                    "tls_version": tls.version() if tls else None,
                    "authorized": authorized,
                }
            )
            assert tls and authorized, "unexpected synthetic peer request"
            if path == "/device/code":
                return web.json_response(
                    {
                        "device_code": "owned-device",
                        "user_code": "OWNED-CODE",
                        "verification_uri": peer.origin + "/activate",
                        "interval": 0.01,
                    }
                )
            if path == "/oauth/access_token":
                peer.login_started.set()
                if peer.login_hold:
                    await peer.login_release.wait()
                return web.json_response({"access_token": peer.github_token})
            if path == "/token":
                return web.json_response(api_info())
            assert path in ("/chat/completions", "/responses")
            message = {
                "id": "msg_owned",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": REPLY, "annotations": []}],
            }
            response = {
                "id": "resp_owned",
                "object": "response",
                "created_at": 1,
                "model": payload["model"],
                "status": "completed",
                "output": [message],
                "usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
                "parallel_tool_calls": False,
                "tools": [],
                "tool_choice": "auto",
                "error": None,
            }
            chat = path == "/chat/completions"
            chunk = {
                "id": "chat_owned",
                "object": "chat.completion.chunk" if payload.get("stream") else "chat.completion",
                "created": 1,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta" if payload.get("stream") else "message": {
                            "role": "assistant",
                            "content": REPLY,
                        },
                        "finish_reason": None if payload.get("stream") else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            }
            if not payload.get("stream"):
                return web.json_response(chunk if chat else response)
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)
            event = (
                chunk
                if chat
                else {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {**response, "output": [], "status": "in_progress"},
                }
            )
            try:
                await stream.write(("data: " + json.dumps(event) + "\n\n").encode())
                peer.first.set()
                if peer.hold:
                    await peer.release.wait()
                await stream.write_eof()
            except ConnectionError:
                pass
            return stream

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ca.context("127.0.0.1")).start()
            peer.origin = f"https://127.0.0.1:{runner.addresses[0][1]}"
            peer.private_keys = [
                ca.key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                ),
                *(path.read_bytes() for path in Path(directory).glob("key-*.pem")),
            ]
            yield peer
        finally:
            peer.release.set()
            peer.login_release.set()
            await runner.cleanup()
            ca.contexts.clear()
            peer.closed = True
            temporary.cleanup()
            peer.cleanup.update(
                server_closed=True, ca_directory_removed=not Path(directory).exists()
            )


def _scan(payload, secrets, label):
    assert all(secret not in payload for secret in secrets), f"credential leak in {label}"
    assert b"-----BEGIN PRIVATE KEY-----" not in payload, f"private key in {label}"


def _scan_archive(archive, secrets):
    files, size = 0, 0
    edits = []
    expected = {
        "copilot-kept.txt": b"independent workspace edit\n",
        "copilot-private.txt": b"snapshot only\n",
    }
    for member in archive:
        if member.isfile():
            size += member.size
            assert size <= 32 * 1024 * 1024, "owned fixture archive exceeds 32 MiB"
            with archive.extractfile(member) as stream:
                payload = stream.read(member.size + 1)
            assert len(payload) == member.size
            _scan(payload, secrets, member.name)
            name = Path(member.name).name
            if name in expected:
                assert payload == expected[name], f"workspace edit changed in {member.name}"
                edits.append(name)
            files += 1
    return {"files": files, "decompressed_bytes": size, "workspace_edits": sorted(edits)}


async def verify_copilot(*, base, workspace, report, client, run_as=None):
    import aiohttp
    import docker
    import httpx
    from agents import ModelSettings
    from agents.models.interface import ModelTracing

    from koder_agent.agentic.agent import RetryingLitellmModel
    from koder_agent.auth import client_integration
    from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
    from koder_agent.auth.oauth_vault import ProviderOAuthVault
    from koder_agent.auth.token_storage import OAuthVaultRequiredError, TokenStorage
    from koder_agent.auth.vault import SecretStore, UnlockSource
    from koder_agent.harness.auth.commands import handle_login, handle_revoke
    from koder_agent.harness.auth.vault_commands import vault_session_command
    from koder_agent.harness.sandbox.control import Phase, workspace_authority_scope
    from koder_agent.harness.sandbox.provider_auth import workspace_provider_scope
    from koder_agent.utils.client import replay_vetoed

    evidence = report["copilot"] = {
        "run_as": run_as,
        "real_subscription_account": False,
        "model_transport": "host TLS with installed LiteLLM; compute is real Docker",
        "runtime": {name: version(name) for name in ("litellm", "openai", "openai-agents")},
    }
    tasks, retired = [], []
    async with copilot_peer(base) as peer, AsyncExitStack() as stack:
        evidence.update(requests=peer.requests, tls_cleanup=peer.cleanup)
        source = TokenStorage(base / "copilot-source")
        source._use_keychain = False
        native = base / "copilot-native"
        native.mkdir(mode=0o700)
        access, api = native / "access-token", native / "api-key.json"
        access.write_text(peer.github_token)
        api.write_text(json.dumps(peer.api_info()))
        access.chmod(0o600)
        api.chmod(0o600)
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "GITHUB_COPILOT_TOKEN_DIR": str(native),
                    "GITHUB_COPILOT_ACCESS_TOKEN_FILE": access.name,
                    "GITHUB_COPILOT_API_KEY_FILE": api.name,
                    "GITHUB_COPILOT_API_KEY_URL": peer.origin + "/token",
                    "GITHUB_COPILOT_DEVICE_CODE_URL": peer.origin + "/device/code",
                    "GITHUB_COPILOT_ACCESS_TOKEN_URL": peer.origin + "/oauth/access_token",
                },
            )
        )
        stack.enter_context(patch.object(client_integration, "get_token_storage", lambda: source))
        stack.enter_context(
            patch.object(aiohttp, "ClientSession", verified_session_factory(peer.client_context))
        )
        client_type = httpx.AsyncClient

        def verified_client(**kwargs):
            kwargs.setdefault("verify", peer.client_context)
            kwargs.setdefault("trust_env", False)
            return client_type(**kwargs)

        stack.enter_context(patch.object(httpx, "AsyncClient", verified_client))
        original_connect, original_connect_ex = socket.socket.connect, socket.socket.connect_ex

        def local_connect(original):
            def connect(sock, address):
                if sock.family in (socket.AF_INET, socket.AF_INET6):
                    assert address[0] in ("127.0.0.1", "::1"), "acceptance forbids remote accounts"
                return original(sock, address)

            return connect

        stack.enter_context(patch.object(socket.socket, "connect", local_connect(original_connect)))
        stack.enter_context(
            patch.object(socket.socket, "connect_ex", local_connect(original_connect_ex))
        )
        runtime = await workspace(
            "copilot-workspace",
            version=1,
            network={"mode": "disabled", "transport": "host_tools"},
            memory=False,
            skills={"inherit": False},
            limits={"workspaceTtlSeconds": 300},
            **({"runAs": run_as} if run_as else {}),
        )
        stack.push_async_callback(runtime.aclose)

        async def finish_tasks():
            peer.release.set()
            peer.login_release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        stack.push_async_callback(finish_tasks)
        vault = runtime.control_runtime.vault
        await vault.unlock(UnlockSource.passphrase(b"synthetic-owned-copilot-vault"))
        adapter = ProviderOAuthVault(source, vault)

        async def vault_command(action):
            return await vault_session_command(
                runtime.control_runtime, [action, PROVIDER], sandbox=runtime, source=source
            )

        assert "Migrated provider github_copilot" in await vault_command("migrate-provider")
        assert not access.exists() and not api.exists()
        model_names = {
            "chat": "github_copilot/gpt-4.1",
            "responses": "github_copilot/gpt-5.1-codex",
        }

        async def model_call(surface, *, stream=False):
            model = RetryingLitellmModel(model=model_names[surface], context_window=100_000)
            args = (
                "Synthetic workspace",
                "Confirm authorization",
                ModelSettings(max_tokens=32),
                [],
                None,
                [],
                ModelTracing.DISABLED,
            )
            with (
                workspace_authority_scope(runtime),
                workspace_provider_scope(runtime._provider_auth),
            ):
                if stream:
                    async for _ in model.stream_response(*args):
                        pass
                    raise AssertionError("revoked stream completed successfully")
                result = await model.get_response(*args)
            assert (
                "".join(
                    part.text
                    for item in result.output
                    if item.type == "message"
                    for part in item.content
                    if part.type == "output_text"
                )
                == REPLY
            )
            assert (result.usage.input_tokens, result.usage.output_tokens) == (12, 3)

        async def denied(call):
            before = len(peer.requests)
            try:
                await call
            except (OAuthConsumerDeniedError, OAuthVaultRequiredError):
                pass
            else:
                raise AssertionError("retired or unbound consumer was admitted")
            assert len(peer.requests) == before

        await denied(model_call("chat"))
        assert "Provider OAuth bound" in await vault_command("bind-provider")
        control = runtime.control
        identity, expiry = asdict(control.identity), control.absolute_expires_at
        container_id = (await runtime.workspace.start()).state.container_id
        container = client.containers.get(container_id)
        volumes = list(runtime.backend_control.volume_mounts)
        evidence["resources"] = {
            "identity": identity,
            "container_id": container_id,
            "volume_ids": volumes,
        }
        for surface in model_names:
            await model_call(surface)
        written = await runtime.execute_owned_argv(
            [
                "python3",
                "-c",
                "import json, os; from pathlib import Path; Path('copilot-kept.txt').write_text('independent workspace edit\\n'); Path('copilot-private.txt').write_text('snapshot only\\n'); print(json.dumps({'uid': os.getuid(), 'environment': dict(os.environ)}))",
            ],
            timeout=10,
        )
        assert written.exit_code == 0, written.stderr
        process = json.loads(written.stdout)
        assert process["uid"] == (1000 if run_as else 0)
        snapshot_before = await runtime.snapshot()
        assert not (runtime.origin / "copilot-kept.txt").exists()

        async def held_stream(surface):
            peer.stage = surface + "-stream"
            peer.hold = True
            peer.first.clear()
            peer.release.clear()
            task = asyncio.create_task(model_call(surface, stream=True))
            tasks.append(task)
            await asyncio.wait_for(peer.first.wait(), 10)
            assert not task.done(), "stream settled before revocation"
            return task

        async def stopped(task):
            try:
                await asyncio.wait_for(asyncio.shield(task), 10)
            except Exception as error:
                assert not isinstance(error, (AssertionError, TimeoutError)), type(error).__name__
                assert replay_vetoed(error), "revoked stream lost its no-replay marker"
                name = type(error).__name__
            else:
                raise AssertionError("revoked stream was not stopped")
            peer.release.set()
            peer.hold = False
            return name

        old = runtime._provider_auth._consumer
        retired.append(old)
        stream = await held_stream("chat")
        await control.lock_network("copilot-acceptance")
        evidence["chat_lock_stream_error"] = await stopped(stream)
        await denied(old.tokens(PROVIDER))
        await control.clear_lock("copilot-acceptance")
        assert "Provider OAuth bound" in await vault_command("rebind-provider")
        assert runtime._provider_auth._consumer is not old
        await denied(old.tokens(PROVIDER))
        await model_call("chat")

        stream = await held_stream("responses")
        old_snapshot = runtime._provider_auth._consumer._binding(PROVIDER)
        peer.login_hold = True
        login = asyncio.create_task(
            handle_login(PROVIDER, timeout=30, runtime=runtime.control_runtime, source=source)
        )
        tasks.append(login)
        await asyncio.wait_for(peer.login_started.wait(), 10)
        independent = SecretStore(vault.path)
        stack.push_async_callback(independent.lock)
        await independent.unlock(UnlockSource.passphrase(b"synthetic-owned-copilot-vault"))
        assert await handle_revoke(PROVIDER, source=source, store=independent)
        evidence["responses_revoke_stream_error"] = await stopped(stream)
        peer.login_release.set()
        assert await asyncio.wait_for(login, 10) is False
        assert await adapter.load(PROVIDER) is None
        assert "binding failed" in await vault_command("rebind-provider")
        await denied(model_call("responses"))
        peer.login_hold = False
        peer.stage = "fresh-login"
        assert await handle_login(
            PROVIDER, timeout=30, runtime=runtime.control_runtime, source=source
        )
        await denied(model_call("responses"))
        assert "Provider OAuth bound" in await vault_command("rebind-provider")
        await denied(runtime._provider_auth._consumer.require_current(old_snapshot))
        for consumer in retired:
            await denied(consumer.tokens(PROVIDER))
            assert not consumer._sessions
        for surface in model_names:
            await model_call(surface)
        assert not access.exists() and not api.exists()
        assert asdict(control.identity) == identity and control.absolute_expires_at == expiry
        assert (await runtime.workspace.start()).state.container_id == container_id
        assert (
            await runtime.files._read_bytes("repo/copilot-kept.txt")
            == b"independent workspace edit\n"
        )
        await runtime.files.read(
            str(
                Path((await runtime.workspace.start()).state.manifest.root)
                / "repo/copilot-kept.txt"
            )
        )
        exported = await runtime.export(["copilot-kept.txt"])
        assert (runtime.origin / "copilot-kept.txt").read_bytes() == b"independent workspace edit\n"
        assert not (runtime.origin / "copilot-private.txt").exists()

        secrets = [peer.api_token.encode(), peer.github_token.encode(), *peer.private_keys]
        _scan(json.dumps(process["environment"]).encode(), secrets, "compute environment")
        container.reload()
        _scan(
            json.dumps(container.attrs["Config"]["Env"]).encode(), secrets, "container environment"
        )
        compute_scans = {}
        for target in sorted(
            {item["Destination"] for item in container.attrs["Mounts"]}
            | set(container.attrs["HostConfig"].get("Tmpfs") or {})
        ):
            chunks, _ = await asyncio.to_thread(container.get_archive, target)
            with tarfile.open(fileobj=io.BytesIO(b"".join(chunks)), mode="r:*") as archive:
                compute_scans[target] = _scan_archive(archive, secrets)
        evidence["audit"] = await control.audit.recent(
            control.identity.owner_id, control.identity.generation, limit=100
        )
        await runtime.aclose()
        assert control.phase == Phase.CLOSED and control.stop_result.status == "confirmed-deleted"
        assert not vault.is_unlocked and runtime._provider_auth._consumer is None
        saved = json.loads((runtime.data_root / "state.json").read_text())
        assert saved["status"] == "closed" and saved["sandbox_state"]["snapshot"]
        snapshot_scans = {}
        for path in (runtime.data_root / "snapshots").glob("*.tar"):
            with tarfile.open(path, mode="r:*") as archive:
                snapshot_scans[path.name] = _scan_archive(archive, secrets)
        for descriptor in (snapshot_before, saved["sandbox_state"]["snapshot"]):
            assert snapshot_scans[descriptor["id"] + ".tar"]["workspace_edits"] == [
                "copilot-kept.txt",
                "copilot-private.txt",
            ]
        retained = [
            path
            for path in base.rglob("*")
            if path.is_file() and not path.is_relative_to(peer.ca_path.parent)
        ]
        for path in retained:
            _scan(path.read_bytes(), secrets, path.name)
        evidence.update(
            requests=peer.requests,
            compute_uid=process["uid"],
            compute_files=compute_scans,
            snapshots=snapshot_scans,
            export=exported,
            retained_files_scanned=len(retained),
            absolute_expiry_before=expiry,
            absolute_expiry_after=control.absolute_expires_at,
            ca_sha256=hashlib.sha256(peer.ca_path.read_bytes()).hexdigest(),
            late_login_rejected=True,
            old_consumers_and_snapshot_rejected=True,
            independent_edit_and_snapshot_preserved=True,
        )
        assert all(item["authorized"] and item["tls_version"] for item in peer.requests)
        for store, identifiers in ((client.containers, [container_id]), (client.volumes, volumes)):
            for identifier in identifiers:
                try:
                    store.get(identifier)
                except docker.errors.NotFound:
                    continue
                raise AssertionError("owned Copilot compute survived close")
        _scan(json.dumps(report).encode(), secrets, "evidence report")
        report["checks"].extend(
            [
                "Copilot native pair migrates and explicit workspace bind admits real LiteLLM Chat/Responses over verified localhost TLS",
                "live Chat lock and Responses independent-Vault revoke stop streams; late device login cannot restore revoked credentials",
                "fresh login requires explicit rebind; retired consumer and old snapshot remain denied without extra requests",
                "same Docker workspace preserves independent edits and original deadline; snapshot and exact host export remain separate",
                "compute environment/files, retained host state/audit and decompressed snapshots exclude synthetic tokens and TLS private keys",
            ]
        )
