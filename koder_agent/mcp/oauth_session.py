"""Explicit MCP Vault consumers with request guards and owned rotating grants."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import time
import weakref
from collections.abc import Callable
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from urllib.parse import urlencode

import h11
import httpx

from koder_agent.auth.vault import VaultError
from koder_agent.harness.sandbox.audit import AuditEvent
from koder_agent.harness.sandbox.egress import _url
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .oauth import (
    _SERVER_BINDING_KEY,
    MCPOAuthConfig,
    MCPOAuthFlow,
    _normalize_cache_url,
    _OAuthBindingMismatchError,
)
from .oauth_vault import MCPOAuthSnapshot, MCPOAuthVault, _remaining_seconds
from .server_config import MCPServerType

REFRESH_TIMEOUT_SECONDS = 20.0
REVISION_CHECK_INTERVAL = 0.25


class MCPOAuthConsumerDeniedError(RuntimeError):
    """The approved MCP credential or owner admission is no longer current."""

    unsafe_to_replay = True


class _RevokedConsumerError(MCPOAuthConsumerDeniedError):
    """A local denial attributable to one already-revoked consumer."""

    def __init__(self, consumer):
        super().__init__("MCP OAuth consumer was revoked")
        self.consumer = consumer


class MCPOAuthReauthorizationRequiredError(MCPOAuthConsumerDeniedError):
    """Stored credentials cannot restore this authorization without a new login."""


class MCPOAuthRefreshUncertainError(MCPOAuthReauthorizationRequiredError):
    """A rotating grant may have run and must not be replayed."""


@dataclass(eq=False)
class _RefreshFlight:
    adapter: MCPOAuthVault
    previous: MCPOAuthSnapshot = field(repr=False)
    metadata: dict = field(repr=False)
    consumers: set = field(default_factory=set, repr=False)
    claim: MCPOAuthSnapshot | None = field(default=None, repr=False)
    task: asyncio.Task | None = field(default=None, repr=False)
    mutation: bool = False
    sent: bool = False
    settled: MCPOAuthSnapshot | None = field(default=None, repr=False)

    def authorized_consumer(self):
        for consumer in tuple(self.consumers):
            try:
                consumer._check_owner()
                return consumer
            except MCPOAuthConsumerDeniedError:
                continue
        raise MCPOAuthConsumerDeniedError("No authorized MCP refresh consumer remains")


_flights: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_consumers: weakref.WeakSet = weakref.WeakSet()
_active_mutation: ContextVar[_RefreshFlight | None] = ContextVar(
    "mcp_oauth_refresh_mutation", default=None
)


def _key(adapter, snapshot):
    return str(adapter.vault.path.absolute()), snapshot.record.ref.id


class _ControlTransport(httpx.AsyncBaseTransport):
    """Fixed OAuth maintenance requests, independent of business connection state.

    A sent rotating grant owns its bounded response until publication, even
    when a requesting workspace closes. This transport has no business API,
    redirect support, cookies, SDK retry, or ambient credentials.
    """

    def __init__(self, consumer, *, flight=None, endpoint=None, body=b""):
        self.consumer, self.flight = consumer, flight
        self.endpoint, self.body = endpoint, body

    async def _before_write(
        self, target, method, body, *, gate=None, peer=None, connect_elapsed=0, only=None
    ):
        candidates = (
            (only,)
            if only is not None
            else (self.consumer,)
            if self.flight is None
            else tuple(dict.fromkeys((self.consumer, *self.flight.consumers)))
        )
        for consumer in candidates:
            try:
                consumer._check_owner()
                # An established TLS connection cannot acquire a different
                # runtime's trust roots or DNS resolver by changing sponsors.
                if gate is not None and consumer.gate is not gate:
                    continue
                rule, matches = consumer.gate._request_rules(
                    consumer.owner, consumer.admission, target, method, None
                )
                if (
                    len(body) > rule.max_request_bytes
                    or connect_elapsed > rule.connect_timeout_seconds
                ):
                    continue
                if peer is not None:
                    address = ipaddress.ip_address(peer)
                    if (
                        address.is_multicast
                        or address.is_unspecified
                        or any(
                            not address.is_global
                            and not any(
                                address in ipaddress.ip_network(network)
                                for network in item.allowed_networks
                            )
                            for item in matches
                        )
                    ):
                        continue
                if self.flight is None:
                    await consumer._verify_record(consumer._snapshot, allow_refresh=True)
                else:
                    await consumer._verify_record(self.flight.claim)
                return consumer, rule, matches
            except (MCPOAuthConsumerDeniedError, PermissionError):
                continue
        raise MCPOAuthConsumerDeniedError("No MCP refresh sponsor authorizes this physical request")

    @staticmethod
    def _narrow_limits(previous, current):
        return replace(
            current,
            **{
                name: min(getattr(previous, name), getattr(current, name))
                for name in (
                    "connect_timeout_seconds",
                    "read_timeout_seconds",
                    "request_timeout_seconds",
                    "max_request_bytes",
                    "max_response_bytes",
                )
            },
        )

    async def handle_async_request(self, request):
        consumer = self.consumer
        target = _url(str(request.url))
        body = await request.aread()
        if self.flight is None:
            if request.method != "GET" or target.url not in consumer._discovery_urls or body:
                raise MCPOAuthConsumerDeniedError("OAuth discovery destination is not approved")
        elif request.method != "POST" or target.url != _url(self.endpoint).url or body != self.body:
            raise MCPOAuthConsumerDeniedError("OAuth refresh request differs from its claim")
        if any(
            name.lower() in {"authorization", "proxy-authorization", "cookie"}
            for name in request.headers
        ):
            raise MCPOAuthConsumerDeniedError("OAuth control authentication override")
        started = asyncio.get_running_loop().time()
        consumer, rule, matches = await self._before_write(target, request.method, body)
        connection_gate = consumer.gate
        writer = None
        event = None
        sent = False
        received = bytearray()
        try:
            async with asyncio.timeout_at(
                started + min(REFRESH_TIMEOUT_SECONDS, rule.request_timeout_seconds)
            ) as deadline:
                addresses = await connection_gate._addresses(
                    target, tuple((item,) for item in matches)
                )
                connection_started = asyncio.get_running_loop().time()
                async with asyncio.timeout(rule.connect_timeout_seconds):
                    reader, writer = await asyncio.open_connection(
                        addresses[0],
                        target.port,
                        ssl=connection_gate.ssl_context if target.scheme == "https" else None,
                        server_hostname=target.host if target.scheme == "https" else None,
                        ssl_shutdown_timeout=1 if target.scheme == "https" else None,
                        limit=32 * 1024,
                    )
                connect_elapsed = asyncio.get_running_loop().time() - connection_started
                peer = writer.get_extra_info("peername")[0]
                if ipaddress.ip_address(peer) != ipaddress.ip_address(addresses[0]):
                    raise MCPOAuthConsumerDeniedError(
                        "OAuth control peer differs from its pinned address"
                    )
                consumer, sponsor_rule, _ = await self._before_write(
                    target,
                    request.method,
                    body,
                    gate=connection_gate,
                    peer=peer,
                    connect_elapsed=connect_elapsed,
                )
                rule = self._narrow_limits(rule, sponsor_rule)
                deadline.reschedule(
                    started + min(REFRESH_TIMEOUT_SECONDS, rule.request_timeout_seconds)
                )
                event = AuditEvent(
                    kind="network_request",
                    owner_id=consumer.owner.identity.owner_id,
                    generation=consumer.owner.identity.generation,
                    phase=str(consumer.admission.phase),
                    epoch=consumer.admission.epoch,
                    result="started",
                    method=request.method,
                    rule_id=rule.id,
                    host=target.host,
                    peer_ip=peer,
                    path_digest=hashlib.sha256(target.path.encode()).hexdigest(),
                    credential_id=consumer._snapshot.record.ref.id,
                    request_bytes=len(body),
                    scope="oauth-control",
                )
                await consumer.owner.audit.emit(event)
                # The audited sponsor is fixed for the actual write. If it
                # leaves during audit persistence, no HTTP bytes are written.
                _, sponsor_rule, _ = await self._before_write(
                    target,
                    request.method,
                    body,
                    gate=connection_gate,
                    peer=peer,
                    connect_elapsed=connect_elapsed,
                    only=consumer,
                )
                rule = self._narrow_limits(rule, sponsor_rule)
                deadline.reschedule(
                    started + min(REFRESH_TIMEOUT_SECONDS, rule.request_timeout_seconds)
                )
                if asyncio.get_running_loop().time() >= deadline.when():
                    raise TimeoutError("OAuth control deadline expired before writing")
                protocol = h11.Connection(h11.CLIENT, max_incomplete_event_size=32 * 1024)
                headers = [
                    (b"Host", target.authority.encode()),
                    (b"Connection", b"close"),
                    (b"Accept-Encoding", b"identity"),
                    (b"Content-Length", str(len(body)).encode()),
                ]
                if body:
                    headers.append((b"Content-Type", b"application/x-www-form-urlencoded"))
                outgoing = protocol.send(
                    h11.Request(
                        method=request.method.encode(),
                        target=target.target.encode(),
                        headers=headers,
                    )
                )
                outgoing += protocol.send(h11.Data(data=body))
                outgoing += protocol.send(h11.EndOfMessage())
                if self.flight is not None:
                    self.flight.sent = True
                sent = True
                writer.write(outgoing)
                await writer.drain()
                response = None
                while True:
                    incoming = protocol.next_event()
                    if incoming is h11.NEED_DATA:
                        async with asyncio.timeout(rule.read_timeout_seconds):
                            chunk = await reader.read(16384)
                        protocol.receive_data(chunk)
                    elif isinstance(incoming, h11.Response):
                        response = incoming
                        if any(
                            name.lower() == b"content-encoding" and value.lower() != b"identity"
                            for name, value in incoming.headers
                        ):
                            raise MCPOAuthConsumerDeniedError(
                                "OAuth control response must use identity encoding"
                            )
                    elif isinstance(incoming, h11.Data):
                        if len(received) + len(incoming.data) > min(
                            rule.max_response_bytes, 1024 * 1024
                        ):
                            raise MCPOAuthConsumerDeniedError("OAuth control response is too large")
                        received.extend(incoming.data)
                    elif isinstance(incoming, h11.EndOfMessage):
                        if response is None:
                            raise MCPOAuthConsumerDeniedError(
                                "OAuth control response is incomplete"
                            )
                        await consumer.owner.audit.emit(
                            replace(event, result="success", response_bytes=len(received))
                        )
                        return httpx.Response(
                            response.status_code,
                            headers=response.headers,
                            content=bytes(received),
                            request=request,
                        )
                    elif isinstance(incoming, h11.ConnectionClosed):
                        raise MCPOAuthRefreshUncertainError(
                            "OAuth control connection closed before its response"
                        )
        except BaseException:
            if event is not None:
                await consumer.owner.audit.emit(
                    replace(
                        event,
                        result="unknown" if sent else "failure",
                        response_bytes=len(received),
                        reason="oauth_control_failed",
                    )
                )
            raise
        finally:
            if writer is not None:
                writer.close()
                with suppress(OSError, TimeoutError, asyncio.CancelledError):
                    async with asyncio.timeout(1):
                        await writer.wait_closed()


class _RequestGuard:
    def __init__(self, consumer, snapshot, method, url, body, trailers=()):
        self.consumer, self.snapshot = consumer, snapshot
        self.method, self.url, self.body = method, _url(url).url, body
        self.trailers = tuple((name.lower(), value) for name, value in trailers)
        self.credential_id = snapshot.record.ref.id
        self.cookie_jars = consumer._cookies

    async def check(self, owner, admission, *, method, url, headers, body, trailers=()):
        consumer = self.consumer
        if owner is not consumer.owner or admission != consumer.admission:
            raise MCPOAuthConsumerDeniedError("MCP OAuth request owner changed")
        consumer._check_owner()
        if (
            method != self.method
            or _url(url).url != self.url
            or body != self.body
            or tuple(trailers) != self.trailers
        ):
            raise MCPOAuthConsumerDeniedError("MCP OAuth request changed after authorization")
        authorization = [value for name, value in headers if name.lower() == "authorization"]
        if authorization != [f"Bearer {self.snapshot.tokens['access_token']}"]:
            raise MCPOAuthConsumerDeniedError("MCP OAuth authorization header changed")
        await consumer._require_snapshot(self.snapshot)
        consumer._check_owner()

    def bind_connection(self, close):
        self.consumer._check_owner()
        connections = self.consumer._connections
        connections.add(close)
        return lambda: connections.discard(close)

    def mark_sent(self):
        pass


async def _perform_refresh(flight):
    adapter = flight.adapter
    token = _active_mutation.set(flight)
    try:
        async with asyncio.timeout(REFRESH_TIMEOUT_SECONDS):
            consumer = flight.authorized_consumer()
            await consumer._verify_record(flight.previous)
            flight.mutation = True
            try:
                flight.claim = await adapter.claim_refresh(flight.previous)
            finally:
                flight.mutation = False
            claim = flight.claim
            try:
                consumer = flight.authorized_consumer()
                payload = {
                    "grant_type": "refresh_token",
                    "refresh_token": claim.tokens["refresh_token"],
                    "client_id": claim.tokens.get("client_id") or consumer.flow.config.client_id,
                }
                secret = claim.tokens.get("client_secret") or consumer.flow._client_secret
                if secret:
                    payload["client_secret"] = secret
                if claim.tokens.get("resource"):
                    payload["resource"] = claim.tokens["resource"]
                endpoint = str(
                    consumer.flow._validated_oauth_url(
                        flight.metadata.get("token_endpoint"), "token_endpoint"
                    )
                )
                body = urlencode(payload).encode()
                async with httpx.AsyncClient(
                    transport=_ControlTransport(
                        consumer, flight=flight, endpoint=endpoint, body=body
                    ),
                    trust_env=False,
                    follow_redirects=False,
                ) as client:
                    response = await client.post(
                        endpoint,
                        content=body,
                        headers={"Content-Type": "application/x-www-form-urlencoded"},
                    )
                    response.raise_for_status()
                    data = response.json()
                if not isinstance(data, dict) or not data.get("access_token"):
                    raise MCPOAuthRefreshUncertainError("MCP refresh response is invalid")
                data["obtained_at"] = time.time()
                flight.mutation = True
                try:
                    successor = await adapter.complete_refresh(claim, data)
                finally:
                    flight.mutation = False
                flight.settled = successor
                return successor
            except BaseException:
                if not flight.sent:
                    # Gate marks sent immediately before its writer. This is
                    # transport evidence, not an inference from the exception.
                    flight.mutation = True
                    try:
                        flight.settled = await adapter.cancel_refresh(claim)
                    finally:
                        flight.mutation = False
                raise
    except BaseException as error:
        if flight.sent:
            raise MCPOAuthRefreshUncertainError(
                "MCP refresh result is unsettled; explicit reauthorization required"
            ) from error
        if isinstance(error, asyncio.CancelledError):
            raise
        raise MCPOAuthConsumerDeniedError("MCP refresh was denied before writing") from error
    finally:
        _active_mutation.reset(token)


class MCPOAuthConsumer:
    """One explicitly approved config, Vault revision and workspace admission.

    Construction is private to ``bind``; migration alone grants no request
    access. SETUP and RUN admissions use the same transport checks.
    """

    @classmethod
    async def bind(
        cls, config, adapter, owner, admission, gate, *, on_revoke: Callable[[], None] | None = None
    ):
        owner.recheck(admission)
        oauth = MCPOAuthConfig.from_dict(config.oauth)
        if oauth is None or config.transport_type not in {MCPServerType.HTTP, MCPServerType.SSE}:
            raise MCPOAuthConsumerDeniedError(
                "MCP Vault OAuth requires an HTTP or SSE OAuth config"
            )
        if config.headers_helper or any(
            name.lower() in {"authorization", "proxy-authorization", "cookie"}
            for name in (config.headers or {})
        ):
            raise MCPOAuthConsumerDeniedError(
                "MCP Vault OAuth forbids static or helper authentication"
            )
        flow = MCPOAuthFlow(config.name, config.url, oauth)
        if flow.cache_identity != adapter.identity:
            raise MCPOAuthConsumerDeniedError("MCP OAuth cache identity differs from its approval")
        self = cls()
        self.adapter, self.owner, self.admission, self.gate = adapter, owner, admission, gate
        self.flow, self.transport = flow, config.transport_type
        self._loop = asyncio.get_running_loop()
        self._snapshot = await adapter.load()
        self._route = await run_sync_owned(adapter._route)
        if self._route.ref != self._snapshot.record.ref.uri or any(
            self._snapshot.record.metadata.get(key) != value
            for key, value in adapter._metadata(self._route).items()
        ):
            raise MCPOAuthConsumerDeniedError("MCP OAuth route changed during binding")
        self._revoked = False
        self._on_revoke = on_revoke
        self._cookies: dict[tuple[str, str, int], httpx.Cookies] = {}
        self._connections = set()
        self._refresh = None
        self._owned = set()
        self._watcher = None
        self._close_task = None
        self._discovery_lock = asyncio.Lock()
        source = _url(flow.server_url)
        base = f"{source.scheme}://{source.authority}"
        self._discovery_urls = {
            _url(f"{base}/.well-known/oauth-protected-resource").url,
            _url(f"{base}/.well-known/oauth-authorization-server").url,
        }
        if oauth.auth_server_metadata_url:
            self._discovery_urls.add(_url(oauth.auth_server_metadata_url).url)
        flow._http_client_factory = self._control_client
        flow._authorization_server_validator = self._approve_discovered_issuer
        self._unlisten = adapter.vault.add_revocation_listener(self._vault_changed)
        _consumers.add(self)
        try:
            self._check_owner()
            flights = _flights.get(self._loop, {})
            flight = flights.get(_key(adapter, self._snapshot))
            if flight is not None:
                self._join(flight, initial=True)
            if self._snapshot.refresh_pending and self._refresh is None:
                raise MCPOAuthRefreshUncertainError("MCP refresh is unsettled; reauthorize")
            metadata = await self._discover()
            await self._tokens(metadata)
            self._watcher = asyncio.create_task(self._watch(), name="mcp-oauth-revisions")
            return self
        except BaseException:
            await self.aclose()
            raise

    def _check_owner(self):
        if self._revoked:
            raise _RevokedConsumerError(self)
        try:
            self.owner.recheck(self.admission)
        except PermissionError as error:
            raise MCPOAuthConsumerDeniedError("MCP OAuth owner admission changed") from error

    def expected_disconnect(self, error: BaseException) -> bool:
        """Acknowledge only this consumer's known revoked SDK request exits."""
        if not self._revoked:
            return False
        if isinstance(error, BaseExceptionGroup):
            return all(self.expected_disconnect(item) for item in error.exceptions)
        return isinstance(error, _RevokedConsumerError) and error.consumer is self

    def _control_client(self, **_kwargs):
        return httpx.AsyncClient(
            transport=_ControlTransport(self), trust_env=False, follow_redirects=False
        )

    def _approve_discovered_issuer(self, issuer):
        if (
            _normalize_cache_url(issuer).transport_fingerprint
            != self._snapshot.tokens[_SERVER_BINDING_KEY]["authorization_server"]
        ):
            raise _OAuthBindingMismatchError(
                "Discovered OAuth issuer differs from the cached binding"
            )
        self._discovery_urls.add(
            _url(f"{issuer.rstrip('/')}/.well-known/oauth-authorization-server").url
        )

    async def _verify_record(self, snapshot, *, allow_refresh=False):
        self._check_owner()
        if allow_refresh and self._refresh is not None:
            flight = self._refresh
            if flight.mutation:
                # The short storage mutation is owned by the flight; discovery
                # carries no credential and its result is checked again below.
                return
            snapshot = (
                flight.task.result() if flight.task.done() else (flight.claim or flight.previous)
            )
        try:
            route = await run_sync_owned(self.adapter._route)
            if route != self._route:
                raise MCPOAuthConsumerDeniedError("MCP OAuth Vault route changed")
            await self.adapter.vault.check_revisions(
                ((snapshot.record.ref, snapshot.record.revision),)
            )
        except (VaultError, OSError, TimeoutError) as error:
            flight = self._refresh
            if flight is not None and snapshot.record.revision in {
                flight.previous.record.revision,
                flight.claim.record.revision if flight.claim is not None else None,
            }:
                if allow_refresh:
                    successor = await asyncio.shield(flight.task)
                    return await self._verify_record(successor)
                raise MCPOAuthConsumerDeniedError(
                    "MCP refresh is replacing this request's credential"
                ) from error
            self.revoke()
            raise MCPOAuthConsumerDeniedError(
                "MCP OAuth credential changed; rebind required"
            ) from error
        self._check_owner()

    async def _require_snapshot(self, snapshot):
        if snapshot is not self._snapshot or self._refresh is not None:
            raise MCPOAuthConsumerDeniedError("MCP request belongs to a previous credential")
        await self._verify_record(snapshot)
        if (
            snapshot is not self._snapshot
            or self._refresh is not None
            or _remaining_seconds(snapshot.tokens) <= 0
        ):
            raise MCPOAuthConsumerDeniedError("MCP request credential expired or changed")

    async def _discover(self):
        self._check_owner()
        async with self._discovery_lock:
            try:
                metadata = await self.flow._discover_fresh_metadata()
            except _OAuthBindingMismatchError as error:
                self.revoke()
                raise MCPOAuthReauthorizationRequiredError(
                    "MCP OAuth issuer binding changed"
                ) from error
            if (
                self.flow._server_binding(metadata).as_dict()
                != self._snapshot.tokens[_SERVER_BINDING_KEY]
            ):
                self.revoke()
                raise MCPOAuthReauthorizationRequiredError(
                    "MCP OAuth issuer or endpoint binding changed"
                )
        self._check_owner()
        return metadata

    def _join(self, flight, *, initial=False):
        snapshot = self._snapshot
        revisions = {flight.previous.record.revision}
        if initial and flight.claim is not None:
            revisions.add(flight.claim.record.revision)
        if (
            _key(self.adapter, snapshot) != _key(flight.adapter, flight.previous)
            or snapshot.identity != flight.previous.identity
            or snapshot.record.revision not in revisions
        ):
            return
        try:
            self._check_owner()
            self.gate._request_rules(
                self.owner, self.admission, _url(flight.metadata["token_endpoint"]), "POST", None
            )
        except (MCPOAuthConsumerDeniedError, PermissionError):
            return
        self._refresh = flight
        flight.consumers.add(self)
        self._owned.add(flight.task)
        self._close_connections()

    async def _tokens(self, metadata):
        self._check_owner()
        if self._refresh is None:
            await self._verify_record(self._snapshot, allow_refresh=True)
        if self._refresh is None:
            if _remaining_seconds(self._snapshot.tokens) > 0:
                return self._snapshot
            if self._snapshot.refresh_pending:
                raise MCPOAuthRefreshUncertainError("MCP refresh is unsettled; reauthorize")
            if not self._snapshot.tokens.get("refresh_token"):
                raise MCPOAuthReauthorizationRequiredError(
                    "MCP credential expired without a refresh token"
                )
            flights = _flights.setdefault(self._loop, {})
            key = _key(self.adapter, self._snapshot)
            flight = flights.get(key)
            if flight is None:
                flight = _RefreshFlight(self.adapter, self._snapshot, metadata)
                flights[key] = flight
                flight.task = asyncio.create_task(
                    _perform_refresh(flight), name="mcp-vault-refresh"
                )
                for peer in tuple(_consumers):
                    if peer._loop is self._loop and not peer._revoked:
                        peer._join(flight)

                def settled(task):
                    if flights.get(key) is flight:
                        del flights[key]
                    if not task.cancelled():
                        task.exception()

                flight.task.add_done_callback(settled)
            self._join(flight)
        flight = self._refresh
        if flight is None:
            raise MCPOAuthConsumerDeniedError("MCP refresh does not follow this consumer revision")
        try:
            successor = await asyncio.shield(flight.task)
        except asyncio.CancelledError:
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(flight.task)
            raise
        self._check_owner()
        if self._refresh is None and self._snapshot == successor:
            await self._require_snapshot(self._snapshot)
            return self._snapshot
        if self._refresh is not flight or flight.claim is None:
            raise MCPOAuthConsumerDeniedError("MCP refresh authorization changed")
        await self._verify_record(successor)
        self._snapshot = successor
        self._refresh = None
        flight.consumers.discard(self)
        return successor

    async def prepare_request(self, method, url, headers, body, *, trailers=()):
        """Return dynamic authentication for exactly one business request."""
        self._check_owner()
        if any(
            name.lower() in {"authorization", "proxy-authorization", "cookie"}
            for name, _ in headers
        ):
            raise MCPOAuthConsumerDeniedError("MCP Vault OAuth forbids authentication overrides")
        target, source = _url(url), _url(self.flow.server_url)
        if (target.scheme, target.host, target.port) != (source.scheme, source.host, source.port):
            raise MCPOAuthConsumerDeniedError("MCP OAuth destination changed origin")
        if self.transport != MCPServerType.SSE and target.url != source.url:
            raise MCPOAuthConsumerDeniedError("MCP OAuth destination differs from its resource")
        metadata = await self._discover()
        snapshot = await self._tokens(metadata)
        await self._require_snapshot(snapshot)
        guard = _RequestGuard(self, snapshot, method, url, body, trailers)
        return (*headers, ("Authorization", f"Bearer {snapshot.tokens['access_token']}")), guard

    def _close_connections(self):
        for close in tuple(self._connections):
            close()
        self._cookies.clear()

    def _vault_changed(self, ref):
        def changed():
            if ref is not None and ref != self._snapshot.record.ref:
                return
            flight = _active_mutation.get()
            if (
                ref is not None
                and flight is self._refresh
                and flight is not None
                and flight.mutation
            ):
                self._close_connections()
            else:
                self.revoke()

        try:
            same_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            same_loop = False
        if same_loop:
            changed()
        else:
            self._loop.call_soon_threadsafe(changed)

    async def _watch(self):
        try:
            while not self._revoked:
                await asyncio.sleep(REVISION_CHECK_INTERVAL)
                flight = self._refresh
                if flight is not None:
                    if flight.mutation:
                        continue
                    if flight.task.done():
                        await self._tokens(flight.metadata)
                    else:
                        await self._verify_record(
                            flight.claim or flight.previous, allow_refresh=True
                        )
                else:
                    await self._verify_record(self._snapshot, allow_refresh=True)
                    if _remaining_seconds(self._snapshot.tokens) <= 0:
                        self._close_connections()
        except (MCPOAuthConsumerDeniedError, VaultError, OSError, TimeoutError):
            self.revoke()

    def revoke(self):
        first = not self._revoked
        self._revoked = True
        if self._refresh is not None:
            self._refresh.consumers.discard(self)
        try:
            if first and self._on_revoke is not None:
                self._on_revoke()
        finally:
            self._close_connections()

    async def aclose(self):
        """Retire requests and join every refresh this consumer owned."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._finish_close(), name="mcp-oauth-close")
        await await_owned_task(self._close_task)

    async def checkpoint_after_close(self):
        """Return only this consumer's proven revision after retiring its requests.

        A shared flight may settle after this owner leaves. Its actual CAS
        receipt remains evidence of the successor; loading a newer Vault
        revision or inferring one from its number would not be equivalent.
        """
        await self.aclose()
        flight = self._refresh
        if flight is not None and flight.claim is not None:
            if flight.settled is None:
                raise MCPOAuthRefreshUncertainError(
                    "MCP refresh has no settled successor; reauthorize"
                )
            return flight.settled
        return self._snapshot

    async def _finish_close(self):
        self.revoke()
        self._unlisten()
        _consumers.discard(self)
        if self._watcher is not None:
            self._watcher.cancel()
            await asyncio.gather(self._watcher, return_exceptions=True)
        for task in tuple(self._owned):
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(task)
        self._owned.clear()
