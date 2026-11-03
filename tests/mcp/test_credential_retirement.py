"""Credential changes close owned transports without cancelling business tasks."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.control import Phase
from koder_agent.mcp.reconnection import LiveMCPServer, ReconnectionConfig, ReconnectionManager
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory
from tests.mcp import test_managed_http as managed_http
from tests.mcp.test_live_server import _Server
from tests.mcp.test_managed_http import fixture as fixture


def manager_for(old, factory=None):
    live = LiveMCPServer(old.name, old)
    manager = ReconnectionManager(ReconnectionConfig(initial_delay=0, max_attempts=1))
    manager.bind(server=live, connect_fn=factory)
    return live, manager


@pytest.mark.asyncio
async def test_parked_iterator_cannot_deliver_old_buffer_after_credential_rebind():
    old, new = _Server("index", "old"), _Server("index", "new")

    async def buffered():
        yield "first"
        yield "old-buffer"

    old.session.events = buffered
    live, manager = manager_for(old, AsyncMock(return_value=new))
    events = aiter(live.session.events())
    try:
        assert await anext(events) == "first"
        suspension = asyncio.create_task(manager.suspend_for_workspace())
        await asyncio.sleep(0)
        assert not suspension.done()
        manager.begin_credential_change()
        await asyncio.wait_for(manager.wait_credential_change(), 1)
        await suspension
        assert old.cleanup_count == 1
        assert await manager.reconnect_if_needed(resume_workspace=True)
        with pytest.raises(PermissionError, match="retired") as error:
            await anext(events)
        assert error.value.unsafe_to_replay
        assert await live.call_tool("echo", {}) == "new"
    finally:
        await events.aclose()
        await manager.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("lock_name", ["_reconnect_lock", "_transition_lock"])
async def test_credential_change_seals_before_locks_and_requires_explicit_resume(lock_name):
    old, new = _Server("index", "old"), _Server("index", "new")
    factory = AsyncMock(return_value=new)
    live, manager = manager_for(old, factory)
    lock = getattr(manager if lock_name == "_reconnect_lock" else live, lock_name)
    await lock.acquire()
    suspension = asyncio.create_task(manager.suspend_for_workspace())
    try:
        await asyncio.sleep(0)
        assert not suspension.done()
        manager.begin_credential_change()
        with pytest.raises(RuntimeError, match="closed"):
            await live.call_tool("echo", {})
        await asyncio.wait_for(manager.wait_credential_change(), 1)
        assert old.cleanup_count == 1
    finally:
        lock.release()
        await suspension
    assert not await manager.reconnect_if_needed(force=True)
    factory.assert_not_called()
    assert await manager.reconnect_if_needed(resume_workspace=True)
    assert await live.call_tool("echo", {}) == "new"
    await manager.cleanup()
    assert (old.cleanup_count, new.cleanup_count) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", [MCPServerType.HTTP, MCPServerType.SSE])
async def test_forced_retirement_wakes_idle_wait_and_stops_real_sdk_call(
    fixture, monkeypatch, transport
):
    started, waiting = asyncio.Event(), asyncio.Event()
    original_reply = managed_http.reply

    def reply(message):
        if message.get("method") == "tools/call":
            started.set()
            return None  # Keep the real SDK request awaiting its result.
        return original_reply(message)

    monkeypatch.setattr(managed_http, "reply", reply)
    config = MCPServerConfig(
        name="remote",
        transport_type=transport,
        url=f"https://mcp.test:{fixture.port}/"
        + ("sse" if transport == MCPServerType.SSE else "mcp"),
        headers={"Authorization": "Bearer synthetic-before-migration"},
        execution={"location": "host"},
    )
    concrete = await MCPServerFactory.create_server(config, sandbox=fixture.sandbox)
    await concrete.connect()
    live, manager = manager_for(concrete)
    original_wait = live._wait_until_idle

    async def wait_until_idle(server):
        waiting.set()
        await original_wait(server)

    monkeypatch.setattr(live, "_wait_until_idle", wait_until_idle)
    business = asyncio.create_task(live.call_tool("echo", {}))
    suspension = None
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert not business.done()
        suspension = asyncio.create_task(manager.suspend_for_workspace())
        await asyncio.wait_for(waiting.wait(), 2)
        assert not suspension.done()
        manager.begin_credential_change()
        await asyncio.wait_for(manager.wait_credential_change(), 2)
        await asyncio.wait_for(suspension, 2)
        with pytest.raises(Exception) as failed:
            await asyncio.wait_for(asyncio.shield(business), 2)
        assert not isinstance(failed.value, TimeoutError)
        assert failed.value.unsafe_to_replay
        assert business.cancelling() == 0 and not business.cancelled()
        assert concrete._koder_connection._task.done()
        assert fixture.sandbox.control.phase == Phase.RUN
        assert not manager._retirement_owner.pending_count
    finally:
        for task in (business, suspension):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            *(task for task in (business, suspension) if task is not None),
            return_exceptions=True,
        )
        await manager.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["factory", "publication"])
async def test_credential_change_rejects_late_reconnect_candidate(phase):
    old, late = _Server("index", "old"), _Server("index", "late")
    old.session = None
    constructed, release = asyncio.Event(), asyncio.Event()

    async def factory():
        constructed.set()
        if phase == "factory":
            await release.wait()
        return late

    live, manager = manager_for(old, factory)
    if phase == "publication":
        await live._transition_lock.acquire()
    reconnect = asyncio.create_task(manager.reconnect_if_needed())
    try:
        await asyncio.wait_for(constructed.wait(), 1)
        await asyncio.sleep(0)
        manager.begin_credential_change()
        await manager.wait_credential_change()
        release.set()
        if phase == "publication":
            live._transition_lock.release()
        assert not await asyncio.wait_for(reconnect, 1)
        await manager.wait_credential_change()
        assert live._koder_current_transport() is old
        assert (old.cleanup_count, late.cleanup_count) == (1, 1)
        with pytest.raises(RuntimeError, match="closed"):
            await live.call_tool("echo", {})
    finally:
        release.set()
        if live._transition_lock.locked():
            live._transition_lock.release()
        await asyncio.gather(reconnect, return_exceptions=True)
        await manager.cleanup()


@pytest.mark.asyncio
async def test_failed_and_cancelled_wait_keeps_single_retirement_owner():
    closing, release = asyncio.Event(), asyncio.Event()

    class Unsettled(_Server):
        async def cleanup(self):
            self.cleanup_count += 1
            if self.cleanup_count == 1:
                raise ConnectionError("cleanup not confirmed")
            closing.set()
            await release.wait()

    old = Unsettled("index", "old")
    live, manager = manager_for(old)
    manager.begin_credential_change()
    with pytest.raises(ConnectionError, match="not confirmed"):
        await manager.wait_credential_change()
    assert manager._retirement_owner.pending_count == 1
    assert manager._retirement_owner.owns_or_closed(old)
    waiter = asyncio.create_task(manager.wait_credential_change())
    await asyncio.wait_for(closing.wait(), 1)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert old.cleanup_count == 2
    assert manager._retirement_owner.pending_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        await live.call_tool("echo", {})
    release.set()
    await manager.wait_credential_change()
    assert not manager._retirement_owner.pending_count
    assert not await manager.reconnect_if_needed()
    await manager.cleanup()
    assert old.cleanup_count == 2


@pytest.mark.asyncio
async def test_unpublished_manager_owns_candidates_held_before_and_after_sealing():
    manager = ReconnectionManager()
    first, late = _Server("index", "first"), _Server("index", "late")
    manager._retirement_owner.hold(first)
    manager.begin_credential_change()
    manager._retirement_owner.hold(late)
    await manager.wait_credential_change()
    assert manager.server is None
    assert not manager._retirement_owner.held_count
    assert (first.cleanup_count, late.cleanup_count) == (1, 1)
    assert not await manager.reconnect_if_needed()
