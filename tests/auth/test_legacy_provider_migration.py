"""Legacy model requests cannot outlive an explicit credential migration."""

import asyncio
import os
import sys
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth import client_integration, oauth_routing, providers
from koder_agent.auth.legacy_session import current_legacy_use
from koder_agent.auth.oauth_vault import OAuthMigrationError, ProviderOAuthVault
from koder_agent.auth.provider_leases import wait_provider_legacy_idle
from koder_agent.auth.token_storage import TokenStorage
from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
    workspace_authority_scope,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.utils import client
from koder_agent.utils.client import replay_vetoed
from tests.auth.providers.test_stream_usage import _expected_sdk_view, _sdk_usage_view
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import (
    HANDLERS,
    MODELS,
    _wrapper_call_args,
    intercept_refresh_connection,
    tokens,
)
from tests.auth.test_oauth_vault_refresh import (
    sdk_logging as sdk_logging,
)
from tests.auth.test_oauth_vault_refresh import (
    sdk_state as sdk_state,
)
from tests.auth.test_oauth_vault_refresh import (
    server as server,
)
from tests.auth.test_oauth_vault_refresh import (
    unexpected_native_calls as unexpected_native_calls,
)
from tests.test_llm_completion_responses import _write_config
from tests.test_llm_completion_responses import isolate_config as isolate_config


@pytest_asyncio.fixture
async def legacy(setup, tmp_path, monkeypatch):
    source, vault, _ = setup
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    audit = EventLog(tmp_path / "legacy-audit.sqlite")

    async def done(*args):
        pass

    async def stop():
        return StopResult("confirmed-deleted", "no-process-fixture")

    owner = WorkspaceControl(
        WorkspaceIdentity("legacy-runtime", "session", "main", "generation"),
        ExecutionPlan("fixture", "policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=done,
        terminate=stop,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    sandbox = SimpleNamespace(
        policy=SandboxPolicy.from_config({"enabled": True, "version": 1}),
        control=owner,
        workspace=object(),
        closed=False,
    )
    try:
        yield SimpleNamespace(source=source, vault=vault, owner=owner, sandbox=sandbox)
    finally:
        await owner.emergency_stop()
        await owner.aclose()
        await audit.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_migration_stops_sdk_request_after_token_capture(
    legacy, server, monkeypatch, sdk_state
):
    provider = "claude"
    legacy.source.save(tokens(provider, fresh=True))
    handler = HANDLERS[provider]()
    monkeypatch.setattr(providers, "_claude_oauth_llm", handler)
    captured, release = asyncio.Event(), asyncio.Event()
    original = handler._build_request_body

    async def held_body(*args, **kwargs):
        body = await original(*args, **kwargs)
        captured.set()
        await release.wait()
        return body

    monkeypatch.setattr(handler, "_build_request_body", held_body)

    async def request():
        with workspace_authority_scope(legacy.sandbox):
            model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
            return await model.get_response(**_wrapper_call_args())

    task = asyncio.create_task(request())
    try:
        await asyncio.wait_for(captured.wait(), 5)
        receipt = await ProviderOAuthVault(legacy.source, legacy.vault).migrate(provider)
        assert receipt.cleanup_complete and not legacy.source._get_token_path(provider).exists()
        release.set()
        result, error = None, None
        try:
            result = await asyncio.wait_for(asyncio.shield(task), 5)
        except Exception as failure:
            error = failure
        requests = [item for item in server.requests if item["path"].startswith("/model/claude")]
        assert error is not None and not requests, (
            f"legacy request survived migration: result={result}, requests={requests}"
        )
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_migration_stops_sdk_stream_waiting_for_data(legacy, server, monkeypatch, sdk_state):
    provider = "claude"
    legacy.source.save(tokens(provider, fresh=True))
    monkeypatch.setattr(providers, "_claude_oauth_llm", HANDLERS[provider]())
    server.stall_model = True
    events = []

    async def request():
        with workspace_authority_scope(legacy.sandbox):
            model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
            async for event in model.stream_response(**_wrapper_call_args()):
                events.append(event)

    task = asyncio.create_task(request())
    try:
        await asyncio.wait_for(server.stream_started.wait(), 5)
        assert not task.done()
        before = legacy.owner.capture()
        receipt = await asyncio.wait_for(
            ProviderOAuthVault(legacy.source, legacy.vault).migrate(provider), 5
        )
        assert receipt.cleanup_complete
        with pytest.raises(Exception) as failure:
            await asyncio.wait_for(asyncio.shield(task), 5)
        assert replay_vetoed(failure.value)
        assert all(event.type != "response.completed" for event in events)
        requests = [item for item in server.requests if item["path"].startswith("/model/claude")]
        assert len(requests) == 1
        assert not list(legacy.source.base_dir.glob(".claude.use-*.lock"))
        legacy.owner.recheck(before)
        legacy.owner.require_model()
    finally:
        server.stream_release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
@pytest.mark.parametrize("provider", ["claude", "google", "chatgpt", "antigravity"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
async def test_legacy_sdk_response_and_usage_are_preserved(
    legacy, server, monkeypatch, sdk_state, provider, stream
):
    original = tokens(provider, fresh=True)
    legacy.source.save(original)
    monkeypatch.setattr(providers, f"_{provider}_oauth_llm", HANDLERS[provider]())
    with workspace_authority_scope(legacy.sandbox):
        model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
        if stream:
            events = [event async for event in model.stream_response(**_wrapper_call_args())]
            assert events[-1].type == "response.completed"
            result = events[-1].response
        else:
            result = await model.get_response(**_wrapper_call_args())
    assert result.output[0].content[0].text == "Hello"
    assert _sdk_usage_view(result.usage) == _expected_sdk_view(provider)
    assert server.requests
    assert not any(item["path"].startswith("/token/") for item in server.requests)
    assert all(item["auth"] == f"Bearer {original.access_token}" for item in server.requests)
    assert legacy.source.load(provider) == original
    assert not list(legacy.source.base_dir.glob(f".{provider}.use-*.lock"))


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_migration_retires_only_its_source_and_provider(
    legacy, server, monkeypatch, sdk_state, tmp_path
):
    other_source = TokenStorage(tmp_path / "other-tokens")
    other_source._use_keychain = False
    selected_source = ContextVar("legacy-fixture-source", default=legacy.source)
    monkeypatch.setattr(client_integration, "get_token_storage", selected_source.get)
    for source, provider in (
        (legacy.source, "claude"),
        (legacy.source, "chatgpt"),
        (other_source, "claude"),
    ):
        source.save(tokens(provider, fresh=True))
    entered = {name: asyncio.Event() for name in ("target", "other-provider", "other-source")}
    release = asyncio.Event()
    for provider in ("claude", "chatgpt"):
        handler = HANDLERS[provider]()
        original = handler._build_request_body

        async def held_body(model, messages, *, _original=original, **kwargs):
            body = await _original(model, messages, **kwargs)
            name = messages[-1]["content"]
            entered[name].set()
            await release.wait()
            return body

        monkeypatch.setattr(handler, "_build_request_body", held_body)
        monkeypatch.setattr(providers, f"_{provider}_oauth_llm", handler)

    async def request(name, source, provider):
        token = selected_source.set(source)
        try:
            with workspace_authority_scope(legacy.sandbox):
                model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
                return await model.get_response(**{**_wrapper_call_args(), "input": name})
        finally:
            selected_source.reset(token)

    tasks = [
        asyncio.create_task(request("target", legacy.source, "claude")),
        asyncio.create_task(request("other-provider", legacy.source, "chatgpt")),
        asyncio.create_task(request("other-source", other_source, "claude")),
    ]
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 5)
        admission = legacy.owner.capture()
        receipt = await asyncio.wait_for(
            ProviderOAuthVault(legacy.source, legacy.vault).migrate("claude"), 5
        )
        assert receipt.cleanup_complete
        assert all(not task.done() for task in tasks[1:])
        release.set()
        with pytest.raises(Exception):
            await asyncio.wait_for(asyncio.shield(tasks[0]), 5)
        for result in await asyncio.wait_for(asyncio.gather(*tasks[1:]), 5):
            assert result.output[0].content[0].text == "Hello"
        assert len(server.requests) == 2
        assert legacy.source.load("chatgpt") == tokens("chatgpt", fresh=True)
        assert other_source.load("claude") == tokens("claude", fresh=True)
        for source in (legacy.source, other_source):
            assert not list(source.base_dir.glob(".*.use-*.lock"))
        legacy.owner.recheck(admission)
        legacy.owner.require_model()
    finally:
        release.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_workspace_model_configuration_defers_expired_oauth_to_owned_request(
    legacy, monkeypatch, tmp_path
):
    provider = "claude"
    old, fresh = tokens(provider), tokens(provider, fresh=True)
    legacy.source.save(old)
    _write_config(tmp_path, {"model": {"name": "claude-sonnet-4-5", "provider": provider}})
    monkeypatch.delenv("KODER_API_KEY", raising=False)
    refreshes = []

    def refresh(selected_provider, previous, *, storage=None):
        assert previous == old and storage is legacy.source
        refreshes.append(selected_provider)
        return fresh

    monkeypatch.setattr(client_integration, "_sync_refresh_token", refresh)
    with workspace_authority_scope(legacy.sandbox):
        kwargs = client.get_litellm_model_kwargs()
        snapshot = client.get_model_client_snapshot()
    assert refreshes == []
    assert kwargs["model"] == MODELS[provider]
    assert kwargs["api_key"] is None and "extra_headers" not in kwargs
    assert snapshot["model_name"] == "litellm/" + MODELS[provider]
    assert snapshot["api_key"] is None
    assert snapshot["litellm_kwargs"]["api_key"] is None
    assert "extra_headers" not in snapshot["litellm_kwargs"]
    assert legacy.source.load(provider) == old

    # The same existing host configuration still resolves its legacy credential.
    kwargs = client.get_litellm_model_kwargs()
    assert kwargs["model"] == MODELS[provider] and kwargs["api_key"] == fresh.access_token
    assert refreshes and set(refreshes) == {provider}


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_owner_revoked_after_refresh_tls_connect_sends_no_grant(
    legacy, server, monkeypatch, sdk_state
):
    provider = "claude"
    original = tokens(provider)
    legacy.source.save(original)
    monkeypatch.setattr(providers, "_claude_oauth_llm", HANDLERS[provider]())
    connected = asyncio.Event()

    async def revoke_after_connect():
        connected.set()
        legacy.owner.revoke_access("synthetic-before-refresh-send")

    intercept_refresh_connection(monkeypatch, revoke_after_connect)
    with workspace_authority_scope(legacy.sandbox):
        model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
        with pytest.raises(Exception) as failure:
            await asyncio.wait_for(model.get_response(**_wrapper_call_args()), 5)
    assert connected.is_set()
    assert replay_vetoed(failure.value)
    assert server.requests == []
    assert legacy.source.load(provider) == original
    assert not list(legacy.source.base_dir.glob(".claude.use-*.lock"))


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_sent_refresh_settles_before_migration_after_owner_revocation(
    legacy, server, monkeypatch, sdk_state
):
    provider = "claude"
    legacy.source.save(tokens(provider))
    monkeypatch.setattr(providers, "_claude_oauth_llm", HANDLERS[provider]())
    server.token_release.clear()

    async def request():
        with workspace_authority_scope(legacy.sandbox):
            model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
            return await model.get_response(**_wrapper_call_args())

    task = asyncio.create_task(request())
    migration = None
    adapter = ProviderOAuthVault(legacy.source, legacy.vault)
    try:
        await asyncio.wait_for(server.token_started.wait(), 5)
        legacy.owner.revoke_access("synthetic-after-refresh-send")
        migration = asyncio.create_task(adapter.migrate(provider))
        done, _pending = await asyncio.wait({migration}, timeout=0.1)
        assert not done
        server.token_release.set()
        receipt = await asyncio.wait_for(asyncio.shield(migration), 5)
        assert receipt.cleanup_complete
        current = await adapter.load(provider)
        assert current.tokens.access_token == tokens(provider, fresh=True).access_token
        assert current.tokens.refresh_token == tokens(provider, fresh=True).refresh_token
        with pytest.raises(Exception) as failure:
            await asyncio.wait_for(asyncio.shield(task), 5)
        assert replay_vetoed(failure.value)
        assert [item["path"] for item in server.requests] == ["/token/claude"]
        assert not list(legacy.source.base_dir.glob(".claude.use-*.lock"))
    finally:
        server.token_release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(
            task, *([migration] if migration is not None else []), return_exceptions=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_independent_cli_migration_retires_parent_stream_only(
    legacy, server, monkeypatch, sdk_state, tmp_path, python_child_environment
):
    # Both processes resolve their normal TokenStorage and passphrase Vault paths.
    # Only native Keychain availability is disabled in the child; its inherited
    # isolated-test bootstrap and the actual CLI/migration code remain intact.
    child_home = Path(python_child_environment["HOME"])
    monkeypatch.setenv("HOME", str(child_home))
    monkeypatch.setenv("USERPROFILE", str(child_home))
    source = TokenStorage()
    source._use_keychain = False
    other_source = TokenStorage(tmp_path / "cli-other-tokens")
    other_source._use_keychain = False
    selected_source = ContextVar("cli-legacy-fixture-source", default=source)
    monkeypatch.setattr(client_integration, "get_token_storage", selected_source.get)
    for selected, provider in (
        (source, "claude"),
        (source, "chatgpt"),
        (other_source, "claude"),
    ):
        selected.save(tokens(provider, fresh=True))
    passphrase = b"synthetic-independent-cli-vault"
    vault = SecretStore()
    await vault.unlock(UnlockSource.passphrase(passphrase))
    entered = {name: asyncio.Event() for name in ("other-provider", "other-source")}
    release = asyncio.Event()
    for provider in ("claude", "chatgpt"):
        handler = HANDLERS[provider]()
        original = handler._build_request_body

        async def held_body(model, messages, *, _original=original, **kwargs):
            body = await _original(model, messages, **kwargs)
            name = messages[-1]["content"]
            if name in entered:
                entered[name].set()
                await release.wait()
            return body

        monkeypatch.setattr(handler, "_build_request_body", held_body)
        monkeypatch.setattr(providers, f"_{provider}_oauth_llm", handler)

    events = []

    async def request(name, selected, provider, *, stream=False):
        token = selected_source.set(selected)
        try:
            with workspace_authority_scope(legacy.sandbox):
                model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
                arguments = {**_wrapper_call_args(), "input": name}
                if stream:
                    async for event in model.stream_response(**arguments):
                        events.append(event)
                    return None
                return await model.get_response(**arguments)
        finally:
            selected_source.reset(token)

    script = """
import asyncio
import sys
from koder_agent.auth.secure_storage import SecureStorage
SecureStorage.is_available = lambda self: False
assert getattr(sys, "_koder_isolated_test_state", None) is not None
from koder_agent.cli import main
raise SystemExit(asyncio.run(main()))
"""
    server.stall_model = True
    target = asyncio.create_task(request("target", source, "claude", stream=True))
    others = []
    process = communication = None
    read_fd = None
    try:
        await asyncio.wait_for(server.stream_started.wait(), 5)
        assert not target.done()
        server.stall_model = False
        others = [
            asyncio.create_task(request("other-provider", source, "chatgpt")),
            asyncio.create_task(request("other-source", other_source, "claude")),
        ]
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 5)
        admission = legacy.owner.capture()
        read_fd, write_fd = os.pipe()
        try:
            os.write(write_fd, passphrase)
        finally:
            os.close(write_fd)
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            "vault",
            "migrate-provider",
            "claude",
            "--unlock-fd",
            str(read_fd),
            env=python_child_environment,
            cwd=tmp_path,
            pass_fds=(read_fd,),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        os.close(read_fd)
        read_fd = None
        communication = asyncio.create_task(process.communicate())
        stdout, stderr = await asyncio.wait_for(asyncio.shield(communication), 20)
        assert process.returncode == 0, (stdout.decode(), stderr.decode())
        assert b"Migrated provider claude" in stdout
        assert passphrase not in stdout + stderr
        assert tokens("claude", fresh=True).access_token.encode() not in stdout + stderr
        # Observe retirement at child completion, before releasing either peer.
        assert target.done()
        with pytest.raises(Exception) as failure:
            await target
        assert replay_vetoed(failure.value)
        assert not list(source.base_dir.glob(".claude.use-*.lock"))
        assert not source._get_token_path("claude").exists()
        assert all(event.type != "response.completed" for event in events)
        assert all(not task.done() for task in others)
        assert source.load("chatgpt") == tokens("chatgpt", fresh=True)
        assert other_source.load("claude") == tokens("claude", fresh=True)
        snapshot = await ProviderOAuthVault(source, vault).load("claude")
        assert snapshot.tokens.access_token == tokens("claude", fresh=True).access_token
        release.set()
        for result in await asyncio.wait_for(asyncio.gather(*others), 5):
            assert result.output[0].content[0].text == "Hello"
        assert len(server.requests) == 3
        for selected in (source, other_source):
            assert not list(selected.base_dir.glob(".*.use-*.lock"))
        legacy.owner.recheck(admission)
        legacy.owner.require_model()
    finally:
        if read_fd is not None:
            os.close(read_fd)
        if process is not None:
            if process.returncode is None:
                process.kill()
            await process.wait()
        if communication is not None:
            await asyncio.gather(communication, return_exceptions=True)
        server.stream_release.set()
        release.set()
        for task in (target, *others):
            if not task.done():
                task.cancel()
        await asyncio.gather(target, *others, return_exceptions=True)
        await vault.lock()


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_failed_real_session_close_retains_lease_until_confirmed_retry(
    legacy, server, monkeypatch, sdk_state
):
    provider = "claude"
    legacy.source.save(tokens(provider, fresh=True))
    monkeypatch.setattr(providers, "_claude_oauth_llm", HANDLERS[provider]())
    session_factory = aiohttp.ClientSession
    captured = []
    fail_close = True

    def session(**kwargs):
        actual = session_factory(**kwargs)
        use = current_legacy_use()
        assert use is not None
        captured.append((use, actual))
        original_close = actual.close

        async def close():
            if fail_close:
                raise RuntimeError("synthetic selected-session close failure")
            await original_close()

        monkeypatch.setattr(actual, "close", close)
        return actual

    monkeypatch.setattr(aiohttp, "ClientSession", session)
    try:
        with workspace_authority_scope(legacy.sandbox):
            model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
            with pytest.raises(Exception, match="synthetic selected-session close failure"):
                await asyncio.wait_for(model.get_response(**_wrapper_call_args()), 5)
        assert len(captured) == 1
        use, actual = captured[0]
        assert not actual.closed and actual in use.sessions
        with pytest.raises(OAuthMigrationError, match="still active"):
            await wait_provider_legacy_idle(legacy.source, provider, timeout=0.01)
        assert len(server.requests) == 1
        fail_close = False
        await asyncio.wait_for(use.aclose(), 5)
        assert actual.closed and not use.sessions
        assert not list(legacy.source.base_dir.glob(".claude.use-*.lock"))
        await wait_provider_legacy_idle(legacy.source, provider, timeout=0.01)
    finally:
        fail_close = False
        for use, _actual in captured:
            await use.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_public_sdk_stream_close_retries_failed_session_cleanup(
    legacy, server, monkeypatch, sdk_state
):
    provider = "claude"
    legacy.source.save(tokens(provider, fresh=True))
    monkeypatch.setattr(providers, "_claude_oauth_llm", HANDLERS[provider]())
    server.stall_model = True
    session_factory = aiohttp.ClientSession
    captured = []
    fail_close = True
    close_calls = 0

    def session(**kwargs):
        actual = session_factory(**kwargs)
        captured.append((current_legacy_use(), actual))
        original_close = actual.close

        async def close():
            nonlocal close_calls
            close_calls += 1
            if fail_close:
                raise RuntimeError("synthetic public-stream close failure")
            await original_close()

        monkeypatch.setattr(actual, "close", close)
        return actual

    monkeypatch.setattr(aiohttp, "ClientSession", session)
    stream = reader = None
    try:
        with workspace_authority_scope(legacy.sandbox):
            stream = await oauth_routing.acompletion(
                model=MODELS[provider],
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                num_retries=0,
            )
            reader = asyncio.create_task(anext(stream))
        await asyncio.wait_for(server.stream_started.wait(), 5)
        with pytest.raises(RuntimeError, match="synthetic public-stream close failure"):
            await asyncio.wait_for(stream.aclose(), 5)
        await asyncio.wait_for(asyncio.gather(reader, return_exceptions=True), 5)
        assert len(captured) == 1
        _use, actual = captured[0]
        assert not actual.closed
        with pytest.raises(OAuthMigrationError, match="still active"):
            await wait_provider_legacy_idle(legacy.source, provider, timeout=0.01)
        attempts_before_retry = close_calls
        fail_close = False
        # Retry only through the returned SDK stream's close entrance.
        await asyncio.wait_for(stream.aclose(), 5)
        assert close_calls > attempts_before_retry and actual.closed
        assert not list(legacy.source.base_dir.glob(".claude.use-*.lock"))
        assert len(server.requests) == 1
    finally:
        fail_close = False
        server.stream_release.set()
        if reader is not None:
            if not reader.done():
                reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if stream is not None:
            await stream.aclose()
        # A failed assertion must still retire the owned fixture resource.
        for use, _actual in captured:
            await use.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
@pytest.mark.parametrize("change", ["parent-revoked", "preservation-expired"])
async def test_close_preservation_allows_output_but_blocks_late_request(
    legacy, server, monkeypatch, sdk_state, change
):
    provider = "claude"
    legacy.source.save(tokens(provider, fresh=True))
    handler = HANDLERS[provider]()
    monkeypatch.setattr(providers, "_claude_oauth_llm", handler)
    ticks = [legacy.owner._clock()]

    async def done(*args):
        pass

    child = WorkspaceControl(
        WorkspaceIdentity("legacy-runtime", "session", "child", "child-generation"),
        ExecutionPlan("fixture", "policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=legacy.owner.audit,
        persist=done,
        terminate=lambda: asyncio.sleep(0, result=StopResult("confirmed-deleted", "fixture")),
        parent=legacy.owner,
        clock=lambda: ticks[0],
    )
    await child.begin_start()
    await child.enter_setup()
    await child.seal_setup(cleanup_processes=done, apply_run_policy=done)
    sandbox = SimpleNamespace(
        policy=legacy.sandbox.policy,
        control=child,
        workspace=object(),
        closed=False,
        _closing_compute=ContextVar("legacy-child-preservation", default=False),
    )
    await child.begin_close(preservation_timeout_seconds=10)

    async def request(*, preserving):
        token = sandbox._closing_compute.set(preserving)
        try:
            with workspace_authority_scope(sandbox):
                model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
                return await model.get_response(**_wrapper_call_args())
        finally:
            sandbox._closing_compute.reset(token)

    release, captured = asyncio.Event(), asyncio.Event()
    late = None
    try:
        with pytest.raises(Exception):
            await request(preserving=False)
        assert server.requests == []
        result = await request(preserving=True)
        assert result.output[0].content[0].text == "Hello"
        assert len(server.requests) == 1
        original = handler._build_request_body

        async def held_body(*args, **kwargs):
            body = await original(*args, **kwargs)
            captured.set()
            await release.wait()
            return body

        monkeypatch.setattr(handler, "_build_request_body", held_body)
        late = asyncio.create_task(request(preserving=True))
        await asyncio.wait_for(captured.wait(), 5)
        if change == "parent-revoked":
            legacy.owner.revoke_access("synthetic-parent-revoked")
        else:
            ticks[0] += 11
        release.set()
        with pytest.raises(Exception) as failure:
            await asyncio.wait_for(asyncio.shield(late), 5)
        assert replay_vetoed(failure.value)
        assert len(server.requests) == 1
        assert not list(legacy.source.base_dir.glob(".claude.use-*.lock"))
    finally:
        release.set()
        if late is not None:
            if not late.done():
                late.cancel()
            await asyncio.gather(late, return_exceptions=True)
        await child.emergency_stop()
        await child.aclose()
