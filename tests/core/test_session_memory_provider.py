"""Scheduled session-memory calls retain their workspace and OAuth authority."""

import asyncio
import json
import ssl
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web

from koder_agent.auth import providers
from koder_agent.auth.legacy_session import current_legacy_use
from koder_agent.auth.oauth_session import ProviderOAuthConsumer
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.core.turn_cancellation import (
    TurnCancellationScope,
    reset_turn_cancellation_scope,
    set_turn_cancellation_scope,
)
from koder_agent.harness.sandbox.control import current_workspace_owner
from koder_agent.harness.sandbox.proxy import _RuntimeCA
from tests.auth.test_legacy_provider_migration import legacy as legacy
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import (
    ANTHROPIC_RAW,
    HANDLERS,
    MODELS,
    tokens,
)
from tests.auth.test_oauth_vault_refresh import sdk_logging as sdk_logging
from tests.auth.test_oauth_vault_refresh import sdk_state as sdk_state
from tests.auth.test_oauth_vault_refresh import unexpected_native_calls as unexpected_native_calls
from tests.core.test_session_memory_background import (
    EXTRACTED,
    HISTORY,
    NOTE_LINE,
    _extractions,
    _result,
)
from tests.core.test_session_memory_background import make_scheduler as make_scheduler
from tests.test_llm_completion_responses import _write_config
from tests.test_llm_completion_responses import isolate_config as isolate_config


@pytest_asyncio.fixture
async def memory_peer(tmp_path, monkeypatch):
    state = SimpleNamespace(requests=[], clients=[])

    async def handle(request):
        body = await request.json()
        state.requests.append((request.path, request.headers.get("Authorization"), body))
        return web.json_response(
            {
                "id": "msg_memory",
                "content": [{"type": "text", "text": json.dumps({"memories": [EXTRACTED]})}],
                "stop_reason": "end_turn",
                "usage": ANTHROPIC_RAW,
            }
        )

    app = web.Application()
    app.router.add_post("/messages", handle)
    directory = tmp_path / "memory-ca"
    directory.mkdir(mode=0o700)
    ca = _RuntimeCA(directory, maximum_hosts=1)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ca.context("127.0.0.1")).start()
    state.base = f"https://127.0.0.1:{runner.addresses[0][1]}"
    client_context = ssl.create_default_context(cafile=str(ca.ca_certificate))
    session_type = aiohttp.ClientSession

    def session(**kwargs):
        state.clients.append((current_workspace_owner(), current_legacy_use()))
        kwargs.setdefault("connector", aiohttp.TCPConnector(ssl=client_context))
        return session_type(**kwargs)

    monkeypatch.setattr(aiohttp, "ClientSession", session)
    monkeypatch.setattr("koder_agent.auth.providers.claude.ANTHROPIC_API_BASE", state.base)
    monkeypatch.setattr(providers, "_claude_oauth_llm", HANDLERS["claude"]())
    try:
        yield state
    finally:
        await runner.cleanup()
        ca.ca_certificate.unlink()
        ca.directory.rmdir()


@pytest_asyncio.fixture
async def extraction(legacy, memory_peer, make_scheduler, monkeypatch, tmp_path, request):
    migrated = request.param
    legacy.source.save(tokens("claude", fresh=True))
    consumer = None
    if migrated:
        adapter = ProviderOAuthVault(legacy.source, legacy.vault)
        await adapter.migrate("claude")
        admission = legacy.owner.capture()
        consumer = ProviderOAuthConsumer(adapter, lambda: legacy.owner.recheck(admission))
        await consumer.bind("claude", origins=(memory_peer.base,))
        legacy.sandbox._provider_auth = SimpleNamespace(scope=consumer.scope)
    _write_config(
        tmp_path,
        {"model": {"name": "gpt-4.1", "provider": "openai", "small_model": MODELS["claude"]}},
    )
    scheduler = make_scheduler()
    scheduler.sandbox = legacy.sandbox
    scheduler.composition = SimpleNamespace(
        active_node=SimpleNamespace(sandbox=legacy.sandbox), compaction=None
    )
    await scheduler.session.add_items(list(HISTORY))
    entered, release = asyncio.Event(), asyncio.Event()
    original = scheduler.session.get_items

    async def held_history(*args, **kwargs):
        if asyncio.current_task() is scheduler._session_memory_task:
            entered.set()
            await release.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(scheduler.session, "get_items", held_history)
    try:
        yield SimpleNamespace(
            scheduler=scheduler,
            owner=legacy.owner,
            sandbox=legacy.sandbox,
            source=legacy.source,
            peer=memory_peer,
            entered=entered,
            release=release,
            migrated=migrated,
        )
    finally:
        release.set()
        await scheduler._stop_session_memory_extraction()
        scheduler.composition = None
        scheduler.sandbox = None
        if consumer is not None:
            await consumer.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("extraction", [False, True], indirect=True, ids=["legacy", "vault"])
async def test_scheduled_memory_keeps_captured_provider_after_native_node_switch(
    extraction, sdk_state
):
    env = extraction
    turn = TurnCancellationScope()
    turn.cancel()
    token = set_turn_cancellation_scope(turn)
    try:
        await env.scheduler._capture_usage(_result())
    finally:
        reset_turn_cancellation_scope(token)
    task = env.scheduler._session_memory_task
    assert task is not None
    await asyncio.wait_for(env.entered.wait(), 5)
    env.scheduler.composition.active_node = SimpleNamespace(sandbox=None)
    env.release.set()
    await asyncio.wait_for(task, 5)
    assert NOTE_LINE in env.scheduler._session_memory.notes_path.read_text()
    [(path, authorization, body)] = env.peer.requests
    assert path == "/messages"
    assert authorization == f"Bearer {tokens('claude', fresh=True).access_token}"
    assert "How does the parser work?" in json.dumps(body)
    [(owner, legacy_use)] = env.peer.clients
    assert owner is env.sandbox
    assert (legacy_use is None) == env.migrated
    [record] = _extractions(env.scheduler.usage_tracker)
    assert record["status"] == "completed"
    assert not list(env.source.base_dir.glob(".claude.use-*.lock"))


@pytest.mark.asyncio
@pytest.mark.parametrize("extraction", [False, True], indirect=True, ids=["legacy", "vault"])
async def test_scheduled_memory_revocation_cancels_before_late_provider_send(extraction, sdk_state):
    env = extraction
    await env.scheduler._capture_usage(_result())
    task = env.scheduler._session_memory_task
    assert task is not None
    await asyncio.wait_for(env.entered.wait(), 5)
    env.owner.revoke_access("synthetic-background-memory-revocation")
    env.release.set()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 5)
    assert env.peer.requests == []
    assert not env.scheduler._session_memory.notes_path.exists()
    assert not list(env.source.base_dir.glob(".claude.use-*.lock"))


@pytest.mark.asyncio
@pytest.mark.parametrize("extraction", [False], indirect=True, ids=["legacy"])
async def test_old_memory_job_cannot_borrow_resumed_workspace_epoch(extraction, sdk_state):
    env = extraction
    await env.scheduler._capture_usage(_result())
    previous = env.scheduler._session_memory_task
    assert previous is not None
    await asyncio.wait_for(env.entered.wait(), 5)
    epoch = env.owner.epoch

    async def done(*args):
        pass

    await env.owner.update_content(
        preflight=lambda: None,
        quiesce=done,
        update=done,
        start_consumers=done,
    )
    assert env.owner.epoch > epoch
    env.owner.require_model()
    env.release.set()
    await asyncio.wait_for(asyncio.gather(previous, return_exceptions=True), 5)
    assert previous.cancelled()
    assert env.peer.requests == []
    assert not env.scheduler._session_memory.notes_path.exists()

    # A new due trigger can use the newly admitted epoch; the old job cannot.
    await env.scheduler._capture_usage(_result())
    assert env.scheduler._session_memory_task is not previous
    await asyncio.wait_for(env.scheduler._session_memory_task, 5)
    assert NOTE_LINE in env.scheduler._session_memory.notes_path.read_text()
    assert len(env.peer.requests) == 1
    assert not list(env.source.base_dir.glob(".claude.use-*.lock"))
