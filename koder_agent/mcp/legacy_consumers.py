"""Retire workspace legacy MCP consumers before a persistent Vault cutover."""

from __future__ import annotations

import asyncio
import weakref

from koder_agent.harness.sandbox.egress import EgressDeniedError
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .oauth_leases import LegacyMCPLease
from .oauth_session import REVISION_CHECK_INTERVAL, MCPOAuthConsumerDeniedError

_uses: weakref.WeakSet = weakref.WeakSet()


def revoke_legacy_uses(identity):
    """Prompt local loops; other processes observe the same persistent route."""
    key = identity.cache_key()
    for use in tuple(_uses):
        if use.identity.cache_key() == key and not use.loop.is_closed():
            use.loop.call_soon_threadsafe(use.begin_retirement)


class LegacyMCPUse:
    def __init__(self, identity, owner, retire):
        self.identity, self.owner, self._retire = identity, owner, retire
        self.loop = asyncio.get_running_loop()
        self.lease = LegacyMCPLease(identity)
        self.credential_id = "mcp-legacy:" + identity.cache_key()
        self.cookie_jars = {}
        self._connections = set()
        self._constructing = set()
        self._revoked = False
        self._released = False
        self._watcher = None
        self._closing = None

    async def acquire(self):
        try:
            await run_sync_owned(self.lease.acquire)
        except BaseException:
            await run_sync_owned(self.lease.close)
            raise
        _uses.add(self)
        self._watcher = asyncio.create_task(self._watch(), name="mcp-legacy-route")

    def start_construction(self, build):
        self.require_current()
        task = asyncio.create_task(build(), name="mcp-legacy-construction")
        self._constructing.add(task)
        task.add_done_callback(self._constructing.discard)
        return task

    def require_current(self):
        if self._revoked:
            raise MCPOAuthConsumerDeniedError("Legacy MCP credential requires a new Vault bind")

    async def check(self, owner, admission, **request):
        self.require_current()
        if owner is not self.owner:
            raise MCPOAuthConsumerDeniedError("Legacy MCP credential belongs to another workspace")
        owner.recheck(admission)
        try:
            await run_sync_owned(self.lease.check)
        except Exception as error:
            self.begin_retirement()
            raise MCPOAuthConsumerDeniedError("Legacy MCP storage authority changed") from error
        self.require_current()
        owner.recheck(admission)

    def bind_connection(self, close):
        self.require_current()
        self._connections.add(close)
        return lambda: self._connections.discard(close)

    def mark_sent(self):
        self.require_current()

    def expected_disconnect(self, error: BaseException) -> bool:
        """A denied in-flight request may terminate the SDK's task group."""
        if not self._revoked:
            return False
        if isinstance(error, BaseExceptionGroup):
            return all(self.expected_disconnect(item) for item in error.exceptions)
        return isinstance(error, EgressDeniedError) and error.reason == "request_guard_denied"

    async def _watch(self):
        try:
            while not self._revoked:
                await asyncio.sleep(REVISION_CHECK_INTERVAL)
                await run_sync_owned(self.lease.check)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.begin_retirement()

    def begin_retirement(self):
        if self._released or self._closing is not None and not self._closing.done():
            return
        self._revoked = True
        for close in tuple(self._connections):
            close()
        self._connections.clear()
        self.cookie_jars.clear()
        tasks = tuple(self._constructing)
        for task in tasks:
            task.cancel()
        self._closing = asyncio.create_task(self._finish(tasks), name="mcp-legacy-retirement")
        self._closing.add_done_callback(self._observe_close)

    @staticmethod
    def _observe_close(task):
        if not task.cancelled():
            task.exception()  # A failed attempt remains owned and can be retried.

    async def _finish(self, tasks):
        await self._retire()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._watcher is not None:
            self._watcher.cancel()
            await asyncio.gather(self._watcher, return_exceptions=True)
        await run_sync_owned(self.lease.close)
        self._released = True
        _uses.discard(self)

    async def aclose(self):
        self.begin_retirement()
        if self._closing is not None:
            await await_owned_task(self._closing)
