"""Own one enabled-workspace legacy OAuth request through migration or close."""

from __future__ import annotations

import asyncio
import inspect
import threading
from contextlib import contextmanager, suppress
from contextvars import ContextVar

from koder_agent.harness.sandbox.control import Phase, current_workspace_owner
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .oauth_session import OAuthConsumerDeniedError, current_consumer, uses_vault
from .provider_leases import ProviderLegacyLease

_current = ContextVar("legacy_provider_request", default=None)
_uses = set()
_uses_lock = threading.Lock()


def current_legacy_use():
    return _current.get()


def enabled_workspace():
    sandbox = current_workspace_owner()
    if (
        sandbox is None
        or not sandbox.policy.enabled
        or sandbox.policy.enhancement is None
        or sandbox.policy.raw.get("executionMode", "workspace") != "workspace"
    ):
        return None
    return sandbox


def revoke_legacy_uses(source, provider):
    key = source.base_dir.resolve(), provider
    with _uses_lock:
        uses = tuple(_uses)
    for use in uses:
        if use.key == key and not use.loop.is_closed():
            use.loop.call_soon_threadsafe(use.revoke)


async def prepare_legacy_use(provider):
    sandbox = enabled_workspace()
    if sandbox is None:
        return None
    from .client_integration import get_token_storage

    source = await run_sync_owned(get_token_storage)
    if await run_sync_owned(uses_vault, source, provider):
        current_consumer(source, provider).require_request()
        return None
    use = LegacyProviderUse(source, provider, sandbox)
    try:
        await run_sync_owned(use.lease.acquire)
        use.check_owner()
    except BaseException:
        await run_sync_owned(use.lease.close)
        raise
    with _uses_lock:
        _uses.add(use)
    use.removers = [node.add_revoker(use.authority_changed) for node, *_ in use.chain]
    use.watcher = asyncio.create_task(use.watch(), name="provider-legacy-route")
    return use


class LegacyProviderUse:
    def __init__(self, source, provider, sandbox):
        self.source, self.provider, self.sandbox = source, provider, sandbox
        self.key = source.base_dir.resolve(), provider
        self.loop = asyncio.get_running_loop()
        self.lease = ProviderLegacyLease(source, provider)
        self.control = sandbox.control
        if self.control is None:
            raise OAuthConsumerDeniedError("Legacy OAuth requires a prepared workspace")
        closing = getattr(sandbox, "_closing_compute", None)
        self.preserving = (
            self.control.phase == Phase.CLOSING and closing is not None and closing.get()
        )
        self.admission = None if self.preserving else self.control.capture()
        self.chain = []
        node = self.control
        while node is not None:
            self.chain.append((node, node.identity, node.plan, node.phase, node.epoch))
            node = node.parent
        self.revoked = False
        self.sessions = set()
        self.responses = set()
        self.work = set()
        self.stream = None
        self.watcher = self.closing = None
        self.removers = []
        self.sent = False
        self.check_owner()

    def check_owner(self):
        if self.revoked or self.sandbox.closed or self.sandbox.control is not self.control:
            raise OAuthConsumerDeniedError("Legacy OAuth request was retired")
        if not self.preserving:
            self.control.recheck(self.admission)
            self.control.require_model()
            return
        current = self.control
        for node, identity, plan, phase, epoch in self.chain:
            remaining = node.remaining_lease_seconds()
            if (
                node is not current
                or node.identity != identity
                or node.plan is not plan
                or node.lock_reasons
                or not node.audit.available
                or node.deadline_reason() is not None
                or remaining is None
                or remaining <= 0
                or node._stop_task is not None
                or not (
                    node.phase == phase
                    and node.epoch == epoch
                    or phase == Phase.RUN
                    and node.phase == Phase.CLOSING
                    and node.epoch == epoch + 1
                )
            ):
                raise OAuthConsumerDeniedError("Legacy OAuth preservation authority changed")
            current = node.parent
        if current is not None:
            raise OAuthConsumerDeniedError("Legacy OAuth preservation ancestry changed")

    async def check(self):
        self.check_owner()
        try:
            await run_sync_owned(self.lease.check)
        except Exception as error:
            self.revoke()
            raise OAuthConsumerDeniedError("Legacy OAuth storage authority changed") from error
        self.check_owner()

    @contextmanager
    def scope(self):
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)

    async def run(self, operation):
        await self.check()

        async def scoped():
            with self.scope():
                result = await operation()
                if hasattr(result, "__aiter__"):
                    self.stream = result
                return result

        task = asyncio.create_task(scoped(), name="provider-legacy-request")
        self.work.add(task)
        try:
            result = await asyncio.shield(task)
            await self.check()
            return result
        except asyncio.CancelledError:
            if not task.done() and not task.cancelling():
                task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(task)
            if asyncio.current_task().cancelling():
                raise
            raise OAuthConsumerDeniedError("Legacy OAuth request was revoked") from None
        except Exception as error:
            if self.sent or self.revoked:
                error.unsafe_to_replay = True
            raise
        finally:
            self.work.discard(task)

    def authority_changed(self):
        try:
            self.check_owner()
        except OAuthConsumerDeniedError:
            self.revoke()
        except PermissionError:
            self.revoke()

    async def watch(self):
        try:
            while not self.revoked:
                await asyncio.sleep(0.25)
                await self.check()
        except asyncio.CancelledError:
            raise
        except Exception:
            self.revoke()

    def revoke(self):
        self.revoked = True
        for response in tuple(self.responses):
            response.close()
        for task in tuple(self.work):
            if not task.done() and not task.cancelling():
                task.cancel()
        if self.closing is None or (
            self.closing.done()
            and (self.closing.cancelled() or self.closing.exception() is not None)
        ):
            self.closing = asyncio.create_task(self.finish(), name="provider-legacy-close")
            self.closing.add_done_callback(self.observe_close)

    @staticmethod
    def observe_close(task):
        if not task.cancelled():
            task.exception()

    async def finish(self):
        results = await asyncio.gather(
            *(session.close() for session in tuple(self.sessions)), return_exceptions=True
        )
        self.sessions.difference_update(
            session for session in tuple(self.sessions) if session.closed
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        if self.sessions:
            raise OAuthConsumerDeniedError("Legacy OAuth HTTP cleanup remains unconfirmed")
        if self.work:
            await asyncio.gather(*tuple(self.work), return_exceptions=True)
        if self.stream is not None:
            close = getattr(self.stream, "aclose", None) or getattr(self.stream, "close", None)
            if close is not None:
                with self.scope():
                    result = close()
                    if inspect.isawaitable(result):
                        await result
            self.stream = None
        if self.watcher is not None:
            self.watcher.cancel()
            await asyncio.gather(self.watcher, return_exceptions=True)
        await run_sync_owned(self.lease.close)
        for remove in self.removers:
            remove()
        self.removers.clear()
        with _uses_lock:
            _uses.discard(self)

    async def aclose(self):
        self.revoke()
        await await_owned_task(self.closing)
