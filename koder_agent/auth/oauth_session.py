"""Explicit, owner-bound provider OAuth consumers and shared rotating grants."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlsplit

import aiohttp

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .constants import TOKEN_EXPIRY_BUFFER_MS
from .oauth_vault import OAuthVaultSnapshot, ProviderOAuthVault, _lease
from .token_storage import OAuthVaultRequiredError, TokenStorage
from .vault import VaultError


class OAuthConsumerDeniedError(RuntimeError):
    """A stale or unbound consumer cannot silently obtain new credentials."""

    unsafe_to_replay = True


class OAuthRefreshUncertainError(RuntimeError):
    """A rotating grant may have run; replay requires an explicit new login."""

    unsafe_to_replay = True


class OAuthBindingRequiredError(OAuthConsumerDeniedError):
    """A migrated provider needs an explicit current workspace grant."""

    provider_oauth_binding_required = True


class _HTTPResource(Protocol):
    @property
    def closed(self) -> bool: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class _RefreshLineage:
    previous_revision: int
    claim_revision: int
    successor: OAuthVaultSnapshot


@dataclass
class _RefreshFlight:
    adapter: ProviderOAuthVault
    snapshot: OAuthVaultSnapshot
    consumers: set[ProviderOAuthConsumer] = field(default_factory=set)
    waiters: dict[ProviderOAuthConsumer, int] = field(default_factory=dict)
    task: asyncio.Task | None = None
    write_started: bool = False
    send_denial: OAuthConsumerDeniedError | None = None
    claim: OAuthVaultSnapshot | None = None
    mutation: str | None = None
    settled: _RefreshLineage | None = None

    def require_owner(self):
        for consumer in self.consumers | self.waiters.keys():
            try:
                consumer._check_owner()
                return
            except OAuthConsumerDeniedError:
                continue
        raise OAuthConsumerDeniedError("No authorized OAuth refresh consumer remains")


_consumers: ContextVar[ProviderOAuthConsumer | None] = ContextVar(
    "provider_oauth_consumer", default=None
)
_refreshes: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_active_refresh: ContextVar[_RefreshFlight | None] = ContextVar(
    "oauth_refresh_flight", default=None
)
_live_consumers: weakref.WeakSet = weakref.WeakSet()


@contextmanager
def provider_oauth_scope(consumer: ProviderOAuthConsumer | None):
    """Bind one explicit consumer, clearing inherited grants for unbound work."""
    if consumer is not None:
        consumer._check_owner()
    token = _consumers.set(consumer)
    try:
        yield
    finally:
        _consumers.reset(token)


def uses_vault(source, provider: str) -> bool:
    """A route is authoritative even while migration is pending or corrupt."""
    if not isinstance(source, TokenStorage):
        return False
    path = source.vault_route_path(provider)
    return path.exists() or path.is_symlink()


def current_consumer(source: TokenStorage, provider: str) -> ProviderOAuthConsumer:
    consumer = _consumers.get()
    if consumer is None or consumer.adapter.source.base_dir != source.base_dir:
        raise OAuthVaultRequiredError(
            "Migrated OAuth requires the enabled sandbox's explicitly bound Vault consumer"
        )
    consumer._binding(provider)
    return consumer


def oauth_consumer_cache(provider: str) -> dict | None:
    """Keep account/project hints with the bound revision, outside singleton handlers."""
    consumer = _consumers.get()
    if consumer is None or not uses_vault(consumer.adapter.source, provider):
        return None
    consumer._binding(provider)
    return consumer._metadata[provider]


def provider_origins(provider: str) -> tuple[str, ...]:
    """Return the existing model endpoints for a trusted provider selection."""
    from .constants import (
        ANTHROPIC_API_BASE,
        ANTIGRAVITY_ENDPOINT_FALLBACKS,
        CHATGPT_CODEX_BASE,
        CLAUDE_ENDPOINT_FALLBACKS,
        GEMINI_CODE_ASSIST_ENDPOINT,
    )

    endpoints = {
        "google": (GEMINI_CODE_ASSIST_ENDPOINT,),
        "claude": (ANTHROPIC_API_BASE,),
        "chatgpt": (CHATGPT_CODEX_BASE,),
        "antigravity": (*ANTIGRAVITY_ENDPOINT_FALLBACKS, *CLAUDE_ENDPOINT_FALLBACKS),
    }
    if provider not in endpoints:
        raise ValueError("Unsupported OAuth provider")
    return tuple(
        dict.fromkeys(
            f"{scheme}://{host}:{port}" for scheme, host, port in map(_origin, endpoints[provider])
        )
    )


def _origin(value: str) -> tuple[str, str, int]:
    url = urlsplit(value)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
        raise ValueError("OAuth origin must be an HTTP(S) server without user information")
    return url.scheme, url.hostname.lower(), url.port or (443 if url.scheme == "https" else 80)


async def _refresh(flight: _RefreshFlight) -> _RefreshLineage:
    context = _active_refresh.set(flight)
    try:
        return await _perform_refresh(flight)
    finally:
        _active_refresh.reset(context)


async def _cancel_refresh(flight: _RefreshFlight, claim: OAuthVaultSnapshot) -> None:
    flight.mutation = "cancel"
    try:
        successor = await flight.adapter.cancel_refresh(claim)
        if successor is not None:
            flight.settled = _RefreshLineage(
                flight.snapshot.record.revision, claim.record.revision, successor
            )
    finally:
        flight.mutation = None


async def _perform_refresh(flight: _RefreshFlight) -> _RefreshLineage:
    from .client_integration import OAUTH_REFRESH_TIMEOUT_SECONDS

    adapter, previous = flight.adapter, flight.snapshot
    if previous.provider != "github_copilot":
        from .providers import get_provider

    deadline = asyncio.get_running_loop().time() + OAUTH_REFRESH_TIMEOUT_SECONDS
    lease = await run_sync_owned(adapter.source.refresh_lock, previous.provider)
    async with _lease(lease, OAUTH_REFRESH_TIMEOUT_SECONDS):
        flight.require_owner()
        current = await adapter.load(previous.provider)
        if current is None:
            raise OAuthConsumerDeniedError("OAuth credential was removed")
        if current.refresh_pending:
            raise OAuthRefreshUncertainError(
                "OAuth refresh is unsettled; reauthorize this credential"
            )
        if current.record.revision != previous.record.revision:
            raise OAuthConsumerDeniedError("OAuth credential changed before refresh")
        try:
            flight.mutation = "claim"
            claim = await adapter.claim_refresh(current)
        finally:
            flight.mutation = None
        if claim is None:
            raise OAuthConsumerDeniedError("OAuth credential changed before refresh")
        flight.claim = claim
        try:
            flight.require_owner()
        except OAuthConsumerDeniedError:
            # No network work has started; clearing this claim is safe.
            await _cancel_refresh(flight, claim)
            raise
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            await _cancel_refresh(flight, claim)
            raise OAuthConsumerDeniedError("OAuth refresh expired before sending")
        try:
            if previous.provider == "github_copilot":
                from .copilot_refresh import refresh_tokens

                refresh = refresh_tokens(claim.tokens)
            else:
                refresh = get_provider(previous.provider).refresh_tokens(claim.tokens.refresh_token)
            result = await asyncio.wait_for(
                refresh,
                timeout=remaining,
            )
            if not result.success or result.tokens is None:
                raise OAuthRefreshUncertainError("OAuth refresh did not return a usable credential")
            try:
                flight.mutation = "commit"
                successor = await adapter.complete_refresh(claim, result.tokens)
                if successor is not None:
                    flight.settled = _RefreshLineage(
                        previous.record.revision, claim.record.revision, successor
                    )
            finally:
                flight.mutation = None
        except (Exception, asyncio.CancelledError) as error:
            if flight.send_denial is not None and not flight.write_started:
                # The final pre-write trace rejected the attempt before headers
                # or body reached aiohttp's writer. A transport exception alone
                # is not evidence that a rotating grant was never sent.
                await _cancel_refresh(flight, claim)
                raise flight.send_denial from error
            # Keep the durable claim. Losing a rotating response must not make
            # the original token eligible for a blind subsequent request.
            if isinstance(error, OAuthRefreshUncertainError):
                raise
            raise OAuthRefreshUncertainError(
                "OAuth refresh result is unsettled; reauthorize"
            ) from error
        if successor is None:
            raise OAuthConsumerDeniedError(
                "OAuth credential was revoked or replaced during refresh"
            )
        await adapter.vault.check_revisions(((successor.record.ref, successor.record.revision),))
        return flight.settled


@asynccontextmanager
async def oauth_refresh_client_session(provider: str, **kwargs):
    """Recheck a migrated grant's remaining owners at the actual write boundary."""
    flight = _active_refresh.get()
    if flight is None:
        from .legacy_session import current_legacy_use

        legacy = current_legacy_use()
        if legacy is not None:
            if legacy.provider != provider:
                raise OAuthConsumerDeniedError("Legacy refresh changed provider")
            trace = aiohttp.TraceConfig()

            async def before_write(_session, _context, _params):
                await legacy.check()
                legacy.sent = True

            # Once the rotating grant is sent, its existing bounded refresh
            # task owns response/publication even if this model caller leaves.
            trace.on_request_headers_sent.append(before_write)
            kwargs["trace_configs"] = [*kwargs.get("trace_configs", ()), trace]
        async with aiohttp.ClientSession(**kwargs) as session:
            yield session
        return
    if provider != flight.snapshot.provider:
        raise OAuthConsumerDeniedError("OAuth refresh provider differs from its claimed credential")
    trace = aiohttp.TraceConfig()

    async def require_owner():
        try:
            flight.require_owner()
            claim = flight.claim
            if claim is None:
                raise OAuthConsumerDeniedError("OAuth refresh has no confirmed claim")
            await flight.adapter.vault.check_revisions(((claim.record.ref, claim.record.revision),))
            flight.require_owner()
        except OAuthConsumerDeniedError as error:
            flight.send_denial = error
            raise
        except (VaultError, OSError, TimeoutError) as error:
            flight.send_denial = OAuthConsumerDeniedError("OAuth refresh claim verification failed")
            raise flight.send_denial from error

    async def sending_headers(_session, _context, _params):
        await require_owner()
        # The writer may send headers immediately or coalesce them with the
        # body. From this point onward, failures retain the pending claim.
        flight.write_started = True

    async def sending_body(_session, _context, _params):
        await require_owner()
        flight.write_started = True

    trace.on_request_headers_sent.append(sending_headers)
    trace.on_request_chunk_sent.append(sending_body)
    kwargs["trace_configs"] = [*kwargs.get("trace_configs", ()), trace]
    async with aiohttp.ClientSession(**kwargs) as session:
        yield session


async def _shared_refresh(consumer: ProviderOAuthConsumer, snapshot: OAuthVaultSnapshot):
    loop = asyncio.get_running_loop()
    flights = _refreshes.setdefault(loop, {})
    key = (str(consumer.adapter.vault.path.absolute()), snapshot.record.ref.id)
    flight = flights.get(key)
    if flight is None:
        flight = _RefreshFlight(consumer.adapter, snapshot)
        flights[key] = flight
        flight.task = asyncio.create_task(_refresh(flight), name="oauth-vault-refresh")
        for peer in tuple(_live_consumers):
            peer._track_refresh(flight)

        def settled(task):
            if flights.get(key) is flight:
                del flights[key]
            flight.consumers.clear()
            flight.waiters.clear()
            if not task.cancelled():
                task.exception()

        flight.task.add_done_callback(settled)
    return await _wait_refresh(consumer, flight)


async def _wait_refresh(consumer: ProviderOAuthConsumer, flight: _RefreshFlight):
    registered = not flight.task.done()
    if registered:
        flight.waiters[consumer] = flight.waiters.get(consumer, 0) + 1

    def leave():
        nonlocal registered
        if registered:
            count = flight.waiters.get(consumer, 0)
            if count > 1:
                flight.waiters[consumer] = count - 1
            else:
                flight.waiters.pop(consumer, None)
            registered = False

    try:
        return await asyncio.shield(flight.task)
    except asyncio.CancelledError:
        # A started grant owns its bounded response and CAS publication even if
        # this waiter leaves. Another owner's valid rotation is not discarded.
        leave()
        with suppress(Exception, asyncio.CancelledError):
            await await_owned_task(flight.task)
        raise
    finally:
        leave()


class ProviderOAuthConsumer:
    """One owner/generation/epoch captured by a trusted synchronous check.

    ``bind`` authorizes a credential and its normal rotating grants. Only a
    proven refresh successor can update that binding automatically; external
    Vault replacement requires another explicit bind.
    """

    def __init__(
        self,
        adapter: ProviderOAuthVault,
        check_owner: Callable[[], None],
        *,
        check_request: Callable[[], None] | None = None,
    ):
        self.adapter, self.check_owner = adapter, check_owner
        self.check_request = check_request
        self._loop = asyncio.get_running_loop()
        self._bindings: dict[str, OAuthVaultSnapshot] = {}
        self._origins: dict[str, frozenset[tuple[str, str, int]]] = {}
        self._metadata: dict[str, dict] = {}
        self._invalid: set[str] = set()
        self._refreshing: dict[str, _RefreshFlight] = {}
        self._sessions: dict[_HTTPResource, str] = {}
        self._close_tasks: set[asyncio.Task] = set()
        self._close_errors: list[BaseException] = []
        self._watcher: asyncio.Task | None = None
        self._revoked = False
        self._checkpoint_task: asyncio.Task[dict[str, OAuthVaultSnapshot]] | None = None
        self._unlisten = adapter.vault.add_revocation_listener(self._vault_changed)
        _live_consumers.add(self)

    def _check_owner(self):
        if self._revoked:
            raise OAuthConsumerDeniedError("OAuth consumer was revoked")
        try:
            self.check_owner()
        except PermissionError as error:
            raise OAuthConsumerDeniedError("OAuth owner admission changed") from error

    def _binding(self, provider: str) -> OAuthVaultSnapshot:
        self._check_owner()
        snapshot = self._bindings.get(provider)
        if snapshot is None or provider in self._invalid:
            raise OAuthBindingRequiredError("OAuth revision requires an explicit consumer bind")
        return snapshot

    @property
    def bound_providers(self) -> frozenset[str]:
        """Existing grant names only; no owner check, credential read, or refresh."""
        return frozenset() if self._revoked else frozenset(self._bindings.keys() - self._invalid)

    def _track_refresh(self, flight: _RefreshFlight):
        provider = flight.snapshot.provider
        snapshot = self._bindings.get(provider)
        if (
            self._loop is not asyncio.get_running_loop()
            or snapshot is None
            or provider in self._invalid
            or snapshot.record.ref != flight.snapshot.record.ref
            or snapshot.record.revision != flight.snapshot.record.revision
            or self.adapter.vault.path.absolute() != flight.adapter.vault.path.absolute()
        ):
            return
        try:
            self._check_owner()
        except OAuthConsumerDeniedError:
            return
        self._refreshing[provider] = flight
        flight.consumers.add(self)
        self._close_provider_sessions(provider)

    async def bind(
        self,
        provider: str,
        *,
        origins: tuple[str, ...],
        refresh: bool = False,
        expected_snapshot: OAuthVaultSnapshot | None = None,
        defer_refresh: bool = False,
    ) -> None:
        """Adopt one provider and exact allowed origins after caller authorization."""
        self._check_owner()
        allowed = frozenset(_origin(value) for value in origins)
        if not allowed:
            raise ValueError("OAuth consumer requires explicit allowed origins")
        if expected_snapshot is not None and expected_snapshot.provider != provider:
            raise ValueError("OAuth checkpoint provider differs from its binding")
        if defer_refresh and (expected_snapshot is None or refresh):
            raise ValueError(
                "Deferred OAuth refresh requires an exact checkpoint without refresh=True"
            )
        self._invalidate(provider)
        await self._drain_closures()
        self._bindings.pop(provider, None)
        snapshot = (
            await self.adapter.load(provider)
            if expected_snapshot is None
            else await self.adapter.load_exact(expected_snapshot)
        )
        self._check_owner()
        if snapshot is None:
            raise OAuthConsumerDeniedError("OAuth credential was removed")
        if defer_refresh and snapshot.refresh_pending:
            raise OAuthRefreshUncertainError(
                "OAuth refresh is unsettled; reauthorize this credential"
            )
        if (
            refresh
            or snapshot.refresh_pending
            or not defer_refresh
            and snapshot.tokens.is_expired(TOKEN_EXPIRY_BUFFER_MS)
        ):
            snapshot = (await _shared_refresh(self, snapshot)).successor
        self._check_owner()
        await self.adapter.vault.check_revisions(((snapshot.record.ref, snapshot.record.revision),))
        self._check_owner()
        self._bindings[provider] = snapshot
        self._origins[provider] = allowed
        self._metadata[provider] = {}
        self._invalid.discard(provider)
        if self._watcher is None:
            self._watcher = asyncio.create_task(self._watch(), name="oauth-consumer-revisions")

    async def _verify_snapshot(self, snapshot: OAuthVaultSnapshot) -> _RefreshFlight | None:
        if self._binding(snapshot.provider) is not snapshot:
            raise OAuthConsumerDeniedError("OAuth request belongs to a previous binding")
        flight = self._refreshing.get(snapshot.provider)
        if flight is not None:
            return flight
        try:
            await self.adapter.vault.check_revisions(
                ((snapshot.record.ref, snapshot.record.revision),)
            )
        except (VaultError, OSError, TimeoutError) as error:
            flight = self._refreshing.get(snapshot.provider)
            if flight is not None:
                return flight
            if self._bindings.get(snapshot.provider) is not snapshot:
                self._binding(snapshot.provider)
                return None
            self._invalidate(snapshot.provider)
            raise OAuthConsumerDeniedError(
                "OAuth credential verification failed; rebind required"
            ) from error
        self._binding(snapshot.provider)
        return self._refreshing.get(snapshot.provider)

    async def require_current(self, snapshot: OAuthVaultSnapshot) -> None:
        if await self._verify_snapshot(snapshot) is not None:
            raise OAuthConsumerDeniedError("OAuth refresh is replacing this request's credential")
        if self._binding(snapshot.provider) is not snapshot:
            raise OAuthConsumerDeniedError("OAuth request belongs to a previous binding")
        if snapshot.tokens.is_expired(0):
            self._close_provider_sessions(snapshot.provider)
            raise OAuthConsumerDeniedError("OAuth request credential expired")

    async def _adopt_refresh(
        self, previous: OAuthVaultSnapshot, flight: _RefreshFlight, lineage: _RefreshLineage
    ) -> None:
        provider = previous.provider
        current = self._binding(provider)
        successor = lineage.successor
        if current is not previous:
            if (
                current.record.ref == successor.record.ref
                and current.record.revision == successor.record.revision
            ):
                await self.require_current(current)
                return
            raise OAuthConsumerDeniedError("OAuth binding changed while refresh completed")
        if (
            self._refreshing.get(provider) is not flight
            or lineage.previous_revision != previous.record.revision
            or flight.claim is None
            or lineage.claim_revision != flight.claim.record.revision
            or successor.record.ref != previous.record.ref
        ):
            raise OAuthConsumerDeniedError("OAuth refresh does not follow the authorized revision")
        try:
            await self.adapter.vault.check_revisions(
                ((successor.record.ref, successor.record.revision),)
            )
        except (VaultError, OSError, TimeoutError) as error:
            self._invalidate(provider)
            raise OAuthConsumerDeniedError(
                "OAuth refresh successor is no longer current"
            ) from error
        current = self._binding(provider)
        if current is previous and self._refreshing.get(provider) is flight:
            self._bindings[provider] = successor
            self._metadata[provider] = {}
            self._refreshing.pop(provider)
        elif (
            current.record.ref != successor.record.ref
            or current.record.revision != successor.record.revision
        ):
            raise OAuthConsumerDeniedError("OAuth binding changed while refresh completed")

    async def tokens(self, provider: str):
        self.require_request()
        value = await self._tokens(provider)
        self.require_request()
        return value

    def require_request(self):
        """Check the purpose of a request separately from credential maintenance."""
        self._check_owner()
        if self.check_request is not None:
            try:
                self.check_request()
            except PermissionError as error:
                raise OAuthConsumerDeniedError("OAuth request purpose is not authorized") from error

    async def _tokens(self, provider: str):
        while True:
            snapshot = self._binding(provider)
            flight = await self._verify_snapshot(snapshot)
            if self._binding(provider) is not snapshot:
                continue
            if flight is None and not snapshot.tokens.is_expired(TOKEN_EXPIRY_BUFFER_MS):
                return deepcopy(snapshot.tokens)
            try:
                if flight is None:
                    lineage = await _shared_refresh(self, snapshot)
                    flight = self._refreshing.get(provider)
                else:
                    lineage = await _wait_refresh(self, flight)
                if flight is None:
                    # The watcher may already have adopted this exact result.
                    current = self._binding(provider)
                    if (
                        current.record.revision == lineage.successor.record.revision
                        and current.record.ref == lineage.successor.record.ref
                    ):
                        await self.require_current(current)
                        return deepcopy(current.tokens)
                    raise OAuthConsumerDeniedError("OAuth refresh binding was revoked")
                await self._adopt_refresh(snapshot, flight, lineage)
                return deepcopy(self._binding(provider).tokens)
            except (
                VaultError,
                OSError,
                TimeoutError,
                OAuthConsumerDeniedError,
                OAuthRefreshUncertainError,
            ):
                self._invalidate(provider)
                raise

    def scope(self):
        """Bind model/Memory/child call sites to this exact consumer, not a global store."""
        return provider_oauth_scope(self)

    def _vault_changed(self, ref):
        def invalidate():
            for provider, snapshot in tuple(self._bindings.items()):
                if ref is None or ref == snapshot.record.ref:
                    flight = _active_refresh.get()
                    if (
                        ref is not None
                        and flight is not None
                        and flight is self._refreshing.get(provider)
                        and flight.mutation in {"claim", "commit", "cancel"}
                    ):
                        self._close_provider_sessions(provider)
                    else:
                        self._invalidate(provider)

        try:
            same_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            same_loop = False
        if same_loop:
            invalidate()
        else:
            self._loop.call_soon_threadsafe(invalidate)

    def _invalidate(self, provider):
        self._invalid.add(provider)
        flight = self._refreshing.pop(provider, None)
        if flight is not None:
            flight.consumers.discard(self)
        self._close_provider_sessions(provider)

    def _close_provider_sessions(self, provider):
        for session, active_provider in tuple(self._sessions.items()):
            if active_provider == provider and not session.closed:
                task = asyncio.create_task(session.close())
                self._close_tasks.add(task)

                def closed(done):
                    self._close_tasks.discard(done)
                    if not done.cancelled() and (error := done.exception()) is not None:
                        self._close_errors.append(error)

                task.add_done_callback(closed)

    def revoke(self):
        self._revoked = True
        for provider in tuple(self._bindings):
            self._invalidate(provider)

    def suspend_requests(self):
        """Close old HTTP requests while retaining authorized refresh lineage."""
        for provider in tuple(self._bindings):
            self._close_provider_sessions(provider)

    async def _drain_closures(self):
        if self._close_tasks:
            await asyncio.gather(*tuple(self._close_tasks), return_exceptions=True)
        if self._close_errors:
            raise OAuthConsumerDeniedError("OAuth transport cleanup is unconfirmed")

    async def _watch(self):
        while not self._revoked:
            await asyncio.sleep(1)
            for snapshot in tuple(self._bindings.values()):
                if (
                    snapshot.provider not in self._invalid
                    and self._bindings.get(snapshot.provider) is snapshot
                ):
                    try:
                        flight = await self._verify_snapshot(snapshot)
                        if flight is not None:
                            if not flight.task.done():
                                continue
                            if flight.task.cancelled():
                                if self._bindings.get(snapshot.provider) is snapshot:
                                    self._invalidate(snapshot.provider)
                                continue
                            lineage = flight.task.result()
                            await self._adopt_refresh(snapshot, flight, lineage)
                        elif snapshot.tokens.is_expired(0):
                            self._close_provider_sessions(snapshot.provider)
                    except (
                        VaultError,
                        OSError,
                        TimeoutError,
                        OAuthConsumerDeniedError,
                        OAuthRefreshUncertainError,
                    ):
                        if self._bindings.get(snapshot.provider) is snapshot:
                            self._invalidate(snapshot.provider)

    async def aclose(self):
        self.revoke()
        self._unlisten()
        _live_consumers.discard(self)
        if self._watcher is not None:
            self._watcher.cancel()
            await asyncio.gather(self._watcher, return_exceptions=True)
        await self._drain_closures()
        self._bindings.clear()
        self._origins.clear()
        self._metadata.clear()

    def start_checkpoint(self) -> asyncio.Task[dict[str, OAuthVaultSnapshot]]:
        """Capture existing facts and revoke before scheduling any awaited cleanup.

        The transition caller checks its control ticket. Model admission may
        already be closed here, so taking a checkpoint does not call the old
        request/owner predicate or grant a new request permission.
        """
        if self._checkpoint_task is None:
            if self._revoked:
                raise OAuthConsumerDeniedError("OAuth consumer was already revoked")
            snapshots = {
                provider: snapshot
                for provider, snapshot in self._bindings.items()
                if provider not in self._invalid
            }
            flights = {
                provider: self._refreshing[provider]
                for provider in snapshots
                if provider in self._refreshing
            }
            self.revoke()
            self._checkpoint_task = asyncio.create_task(
                self._finish_checkpoint(snapshots, flights), name="oauth-consumer-checkpoint"
            )
        return self._checkpoint_task

    async def checkpoint_and_close(self) -> dict[str, OAuthVaultSnapshot]:
        """Join the consumer-owned checkpoint, even through repeated cancellation."""
        return dict(await await_owned_task(self.start_checkpoint()))

    async def _finish_checkpoint(self, snapshots, flights):
        # Join every captured flight even if transport cleanup or another
        # flight fails; no task is abandoned when the caller is cancelled.
        results = await asyncio.gather(
            self.aclose(), *(flight.task for flight in flights.values()), return_exceptions=True
        )
        if isinstance(results[0], BaseException):
            raise results[0]
        checkpoints = dict(snapshots)
        for provider, flight in flights.items():
            previous = snapshots[provider]
            lineage = flight.settled
            if (
                lineage is None
                or flight.claim is None
                or lineage.previous_revision != previous.record.revision
                or lineage.claim_revision != flight.claim.record.revision
                or lineage.successor.record.ref != previous.record.ref
                or lineage.successor.provider != provider
                or lineage.successor.refresh_pending
            ):
                raise OAuthRefreshUncertainError(
                    "OAuth refresh has no proven checkpoint; reauthorize"
                )
            checkpoints[provider] = lineage.successor
        return checkpoints


@asynccontextmanager
async def oauth_client_session(provider: str, access_token: str, **kwargs):
    """Use aiohttp's public pre-write traces for migrated model credentials."""
    consumer = _consumers.get()
    if consumer is None or not uses_vault(consumer.adapter.source, provider):
        from .legacy_session import current_legacy_use

        legacy = current_legacy_use()
        if legacy is None:
            async with aiohttp.ClientSession(**kwargs) as session:
                yield session
        else:
            async with _legacy_client_session(legacy, provider, access_token, kwargs) as session:
                yield session
        return
    consumer.require_request()
    snapshot = consumer._binding(provider)
    if access_token != snapshot.tokens.access_token:
        raise OAuthConsumerDeniedError("OAuth request token differs from its authorized revision")
    await consumer.require_current(snapshot)
    trace = aiohttp.TraceConfig()
    sent = False

    async def check(_session, _context, params):
        consumer.require_request()
        if _origin(str(params.url)) not in consumer._origins[provider]:
            raise OAuthConsumerDeniedError("OAuth destination is outside its authorized origins")
        if params.headers.get("Authorization") != f"Bearer {access_token}":
            raise OAuthConsumerDeniedError("OAuth authorization header changed")
        await consumer.require_current(snapshot)
        consumer.require_request()

    async def sending_headers(session, context, params):
        nonlocal sent
        await check(session, context, params)
        sent = True

    async def check_body(_session, _context, _params):
        consumer.require_request()
        await consumer.require_current(snapshot)
        consumer.require_request()

    trace.on_request_start.append(check)
    trace.on_request_headers_sent.append(sending_headers)
    trace.on_request_chunk_sent.append(check_body)
    kwargs["trace_configs"] = [*kwargs.get("trace_configs", ()), trace]
    async with aiohttp.ClientSession(**kwargs) as session:
        consumer._sessions[session] = provider
        try:
            yield session
        except Exception as error:
            if sent:
                error.unsafe_to_replay = True
            raise
        finally:
            consumer._sessions.pop(session, None)


@asynccontextmanager
async def _legacy_client_session(legacy, provider, access_token, kwargs):
    if legacy.provider != provider:
        raise OAuthConsumerDeniedError("Legacy OAuth request changed provider")
    await legacy.check()
    trace = aiohttp.TraceConfig()

    async def check(_session, _context, params):
        await legacy.check()
        if params.headers.get("Authorization") != f"Bearer {access_token}":
            raise OAuthConsumerDeniedError("Legacy OAuth authorization header changed")

    async def sending(session, context, params):
        await check(session, context, params)
        legacy.sent = True

    async def sending_body(_session, _context, _params):
        await legacy.check()

    async def received(_session, _context, params):
        legacy.responses.add(params.response)
        await legacy.check()

    trace.on_request_start.append(check)
    trace.on_request_headers_sent.append(sending)
    trace.on_request_chunk_sent.append(sending_body)
    trace.on_request_end.append(received)
    kwargs["trace_configs"] = [*kwargs.get("trace_configs", ()), trace]
    session = aiohttp.ClientSession(**kwargs)
    legacy.sessions.add(session)
    try:
        async with session:
            yield session
            await legacy.check()
    finally:
        if session.closed:
            legacy.sessions.discard(session)
