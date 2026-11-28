"""One authorization and credential boundary for host HTTP and the forward proxy."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import re
import secrets
import socket
import ssl
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit
from weakref import WeakKeyDictionary

import h11
import httpx

from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, VaultError
from koder_agent.utils.async_tasks import await_owned_task

from .audit import AuditEvent, AuditUnavailableError
from .authority import credential_grants
from .config import CredentialBinding, NetworkRule, StageNetworkPolicy, normalize_host
from .control import Admission, ControlDeniedError, Phase, WorkspaceControl

_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_MARKER_PREFIX = "koder-secret-v1."
_MARKER = re.compile(r"koder-secret-v1\.[a-f0-9]{48}(?![A-Za-z0-9_.-])")
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_MAX_HEADER_BYTES = 32 * 1024
_CREDENTIAL_CHECK_INTERVAL = 1.0


class EgressDeniedError(PermissionError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"sandbox egress denied: {reason}")


class EgressRequestError(RuntimeError):
    """An upstream request failed; its effect is never automatically replayed."""


class RequestGuard(Protocol):
    """Trusted authentication for one request, in addition to the workspace plan."""

    credential_id: str
    cookie_jars: dict[tuple[str, str, int], httpx.Cookies]

    async def check(
        self,
        owner: WorkspaceControl,
        admission: Admission,
        *,
        method: str,
        url: str,
        headers: tuple[tuple[str, str], ...],
        body: bytes,
        trailers: tuple[tuple[str, str], ...] = (),
    ) -> None: ...

    def bind_connection(self, close: Callable[[], None]) -> Callable[[], None]: ...

    def mark_sent(self) -> None: ...


@dataclass(frozen=True)
class RequestIntent:
    method: str
    url: str
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    body: bytes = field(default=b"", repr=False)
    rule_id: str | None = None
    admission: Admission | None = None
    via_proxy: bool = False
    guard: RequestGuard | None = field(default=None, repr=False)
    trailers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    transport: str | None = None
    extra_rules: tuple[NetworkRule, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class ManagedResponse:
    status: int
    headers: tuple[tuple[str, str], ...]
    body: bytes = field(repr=False)
    trailers: tuple[tuple[str, str], ...] = field(default=(), repr=False)


@dataclass
class ManagedStreamResponse:
    status: int
    headers: tuple[tuple[str, str], ...]
    body: AsyncIterator[bytes] = field(repr=False)
    complete: bool = False
    received_bytes: int = 0
    is_sse: bool = False
    deadline: float | None = None
    http_version: str = "HTTP/1.1"
    trailers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    headers_end_stream: bool = False
    credential_redacted: bool = False


class _SSEFrames:
    """Count bounded SSE wire frames while preserving incremental HTTP delivery."""

    def __init__(self, maximum_bytes: int):
        self.maximum_bytes = maximum_bytes
        self.frame_bytes = 0
        self.line_bytes = 0
        self.after_cr = False
        self.ended_frame_bytes = 0
        self.starting = True
        self.prefix = bytearray()

    def feed(self, data: bytes):
        for value in data:
            if self.after_cr and value == 10:
                self.after_cr = False
                if self.ended_frame_bytes:
                    size = self.ended_frame_bytes + 1
                    self.ended_frame_bytes = 0
                else:
                    self.frame_bytes += 1
                    size = self.frame_bytes
                if size > self.maximum_bytes:
                    raise EgressDeniedError("sse_frame_too_large")
                continue
            self.ended_frame_bytes = 0
            self.frame_bytes += 1
            if self.frame_bytes > self.maximum_bytes:
                raise EgressDeniedError("sse_frame_too_large")
            self.after_cr = value == 13
            if value in (10, 13):
                self.starting = False
                self.prefix.clear()
                empty = self.line_bytes == 0
                self.line_bytes = 0
                if empty:
                    if self.after_cr:
                        self.ended_frame_bytes = self.frame_bytes
                    self.frame_bytes = 0
            else:
                self.line_bytes += 1
                if self.starting:
                    self.prefix.append(value)
                    if not b"\xef\xbb\xbf".startswith(self.prefix):
                        self.starting = False
                        self.prefix.clear()
                    elif len(self.prefix) == 3:
                        self.line_bytes = 0
                        self.starting = False
                        self.prefix.clear()


_REDACTION_MIN_BYTES = 8
_REDACTION_DERIVED_MIN_BYTES = 12
_REDACTION_WINDOW = 4096


def _redaction_mask(size: int) -> bytes:
    """Exactly ``size`` mask bytes, so framing and offsets never change."""
    if size >= 16:
        return b"<REDACTED:koder" + b"*" * (size - 16) + b">"
    return b"*" * size


def _credential_literals(binding: CredentialBinding, record: CredentialRecord) -> set[bytes]:
    """The injected secret bytes plus their common direct echo encodings."""
    auth = binding.auth
    values = [record.value]
    if auth is not None and auth.type == "sigv4":
        try:
            parts = json.loads(record.value)
            values = [value for value in parts.values() if isinstance(value, str)]
        except (ValueError, AttributeError):
            pass
    elif auth is not None and auth.type == "basic":
        values.append(base64.b64encode(f"{auth.username}:{record.value}".encode()).decode())
    literals = set()
    for value in values:
        raw = value.encode()
        if len(raw) < _REDACTION_MIN_BYTES:
            continue
        literals.add(raw)
        if len(raw) >= _REDACTION_DERIVED_MIN_BYTES:
            literals.add(quote(value, safe="").encode())
            literals.add(base64.b64encode(raw).rstrip(b"="))
            literals.add(base64.urlsafe_b64encode(raw).rstrip(b"="))
    return literals


class _StreamingLiteralRedactor:
    """Scans arbitrary chunk boundaries with O(max_secret_len) tail holdback.

    Only a tail that is a proper prefix of some secret literal is retained, so
    ordinary stream bytes are released at once. Every occurrence starting
    before the emitted boundary is therefore complete in the scanned buffer and
    masked; a mask crossing the boundary carries over onto the retained bytes.
    """

    def __init__(self, secrets) -> None:
        literals = set()
        for secret in secrets:
            if len(secret) < _REDACTION_MIN_BYTES:
                continue
            if len(secret) <= _REDACTION_WINDOW:
                literals.add(bytes(secret))
                continue
            # Overlapping windows cover every byte while bounding the holdback.
            # When the secret is valid UTF-8, snap window edges to code point
            # boundaries so masking never leaves orphaned continuation bytes.
            try:
                secret.decode("utf-8")
                is_utf8 = True
            except UnicodeDecodeError:
                is_utf8 = False
            if is_utf8:
                start = 0
                total = len(secret)
                while start < total:
                    end = min(start + _REDACTION_WINDOW, total)
                    while end > start and end < total and (secret[end] & 0xC0) == 0x80:
                        end -= 1
                    if end - start >= _REDACTION_MIN_BYTES:
                        literals.add(bytes(secret[start:end]))
                    if end >= total:
                        break
                    next_start = start + _REDACTION_WINDOW // 2
                    while next_start < total and (secret[next_start] & 0xC0) == 0x80:
                        next_start += 1
                    if total - next_start <= _REDACTION_WINDOW:
                        tail = max(0, total - _REDACTION_WINDOW)
                        while tail < total and (secret[tail] & 0xC0) == 0x80:
                            tail += 1
                        if total - tail >= _REDACTION_MIN_BYTES:
                            literals.add(bytes(secret[tail:total]))
                        break
                    start = next_start if next_start > start else end
            else:
                last = len(secret) - _REDACTION_WINDOW
                for start in (*range(0, last, _REDACTION_WINDOW // 2), last):
                    literals.add(bytes(secret[start : start + _REDACTION_WINDOW]))
        if not literals:
            raise ValueError("no redactable credential literal")
        self._literals = tuple((literal, _prefix_table(literal)) for literal in sorted(literals))
        self._pending = b""
        self._overlay = b""
        self.redacted = False

    def _mask(self, data: bytes, overlay: bytes) -> tuple[bytearray, list[list[int]]]:
        found = []
        for literal, _ in self._literals:
            start = data.find(literal)
            while start >= 0:
                found.append((start, start + len(literal)))
                start = data.find(literal, start + 1)
        regions: list[list[int]] = []
        for start, end in sorted(found):
            if regions and start <= regions[-1][1]:
                regions[-1][1] = max(regions[-1][1], end)
            else:
                regions.append([start, end])
        masked = bytearray(data)
        masked[: len(overlay)] = overlay
        for start, end in regions:
            # Overlay bytes keep the mask whose first part was already emitted.
            start = max(start, len(overlay))
            if start < end:
                masked[start:end] = _redaction_mask(end - start)
        return masked, regions

    def redact(self, data: bytes) -> tuple[bytes, bool]:
        """Mask one complete value, such as a header, outside the stream state."""
        masked, regions = self._mask(bytes(data), b"")
        self.redacted |= bool(regions)
        return bytes(masked), bool(regions)

    def feed(self, chunk: bytes, *, final: bool = False) -> tuple[bytes, bool]:
        data = self._pending + bytes(chunk)
        masked, regions = self._mask(data, self._overlay)
        cut = len(data) - (
            0
            if final
            else max(_partial_suffix(literal, table, data) for literal, table in self._literals)
        )
        mask_end = max(
            [len(self._overlay), *(end for start, end in regions if start < cut)], default=0
        )
        hit = bool(self._overlay) or any(start < cut for start, _ in regions)
        self._overlay = bytes(masked[cut:mask_end]) if mask_end > cut else b""
        self._pending = data[cut:]
        self.redacted |= hit
        return bytes(masked[:cut]), hit


def _prefix_table(literal: bytes) -> tuple[int, ...]:
    """Knuth-Morris-Pratt failure function for one literal."""
    table, length = [0] * len(literal), 0
    for index in range(1, len(literal)):
        while length and literal[index] != literal[length]:
            length = table[length - 1]
        if literal[index] == literal[length]:
            length += 1
        table[index] = length
    return tuple(table)


def _partial_suffix(literal: bytes, table: tuple[int, ...], data: bytes) -> int:
    """Length of the longest proper prefix of ``literal`` that ends ``data``."""
    length = 0
    for value in data[-(len(literal) - 1) :]:
        while length and value != literal[length]:
            length = table[length - 1]
        if value == literal[length]:
            length += 1
            if length == len(literal):
                length = table[length - 1]
    return length


@dataclass(frozen=True)
class PhaseAccess:
    username: str = field(repr=False)
    password: str = field(repr=False)
    env: Mapping[str, str] = field(repr=False)
    admission: Admission
    credential_revisions: tuple[tuple[str, int], ...] = ()

    @property
    def proxy_authorization(self) -> str:
        return "Basic " + base64.b64encode(f"{self.username}:{self.password}".encode()).decode()


@dataclass(frozen=True)
class _URL:
    scheme: str
    host: str
    port: int
    path: str
    query: tuple[tuple[str, str], ...]

    @property
    def authority(self) -> str:
        return (
            self.host
            if self.port == (443 if self.scheme == "https" else 80)
            else f"{self.host}:{self.port}"
        )

    @property
    def target(self) -> str:
        return self.path + ("?" + urlencode(self.query) if self.query else "")

    @property
    def url(self) -> str:
        return urlunsplit((self.scheme, self.authority, self.path, urlencode(self.query), ""))


class _ByteReader(Protocol):
    async def read(self, n: int = -1) -> bytes: ...


class _ByteWriter(Protocol):
    def write(self, data: bytes) -> None: ...
    async def drain(self) -> None: ...
    def close(self) -> None: ...
    def is_closing(self) -> bool: ...


@dataclass
class _PhaseState:
    owner: WorkspaceControl
    access: PhaseAccess = field(repr=False)
    credentials: tuple[tuple[CredentialBinding, CredentialRecord], ...] = field(repr=False)
    markers: dict[str, tuple[CredentialBinding, CredentialRecord]] = field(repr=False)
    cookies: dict[tuple[str, str, int], httpx.Cookies] = field(default_factory=dict, repr=False)
    writers: set[_ByteWriter] = field(default_factory=set, repr=False)
    requests: dict[str, int] = field(default_factory=dict)


Resolver = Callable[[str, int], Awaitable[tuple[str, ...]]]


async def _resolve(host: str, port: int) -> tuple[str, ...]:
    results = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return tuple(dict.fromkeys(item[4][0] for item in results))


def _url(value: str) -> _URL:
    if not isinstance(value, str) or len(value) > 16384 or any(ord(c) < 32 for c in value):
        raise EgressDeniedError("invalid_url")
    if _MARKER_PREFIX in value:
        raise EgressDeniedError("credential_in_url")
    try:
        parts = urlsplit(value)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.netloc
            or parts.username is not None
            or parts.password is not None
            or parts.fragment
        ):
            raise ValueError
        host = normalize_host(parts.hostname)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        if not 1 <= port <= 65535:
            raise ValueError
        raw_path = parts.path or "/"
        if re.search(r"%(?![A-Fa-f0-9]{2})|%(?:5c|2e|25)", raw_path, re.I):
            raise ValueError
        encoded_separator = re.search(r"%2f", raw_path, re.I) is not None
        from urllib.parse import unquote

        path = unquote(raw_path, errors="strict")
        if (
            not path.startswith("/")
            or path.startswith("//")
            or "\\" in path
            or any(ord(c) < 32 for c in path)
            or any(segment in {".", ".."} for segment in path.split("/"))
        ):
            raise ValueError
        if re.search(r"%(?![A-Fa-f0-9]{2})", parts.query):
            raise ValueError
        query = tuple(
            parse_qsl(
                parts.query,
                keep_blank_values=True,
                encoding="utf-8",
                errors="strict",
                max_num_fields=256,
            )
        )
        if any(_MARKER_PREFIX in key or _MARKER_PREFIX in val for key, val in query):
            raise EgressDeniedError("credential_in_url")
        if encoded_separator:
            if not raw_path.isascii() or quote(raw_path, safe="/:@!$&'()*+,;=-._~%") != raw_path:
                raise ValueError
            wire_path = raw_path
        else:
            wire_path = quote(path, safe="/:@!$&'()*+,;=-._~")
        return _URL(parts.scheme, host, port, wire_path, query)
    except (ValueError, UnicodeError):
        raise EgressDeniedError("invalid_url") from None


# Denials a user may resolve with network.onDenied "ask"; deny lists never qualify.
ASKABLE_DENIALS = frozenset({"host_not_allowed", "rule_mismatch", "rule_required"})


def _path_matches(path: str, prefix: str) -> bool:
    from urllib.parse import unquote

    path, prefix = unquote(path), prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


def _match_rule(
    policy: StageNetworkPolicy, url: _URL, method: str | None, rule_id: str | None = None
) -> NetworkRule:
    if policy.mode == "disabled" or url.host in policy.denied_hosts:
        raise EgressDeniedError("network_disabled" if policy.mode == "disabled" else "host_denied")
    if policy.mode == "restricted" and url.host not in policy.allowed_hosts:
        raise EgressDeniedError("host_not_allowed")
    rules = [rule for rule in policy.rules if rule.host == url.host]
    encoded_separator = re.search(r"%2f", url.path, re.I) is not None
    if not rules:
        if rule_id is not None or url.scheme != "https" or url.port != 443 or encoded_separator:
            raise EgressDeniedError("rule_required")
        return NetworkRule("host-default", url.host)
    matches = [
        rule
        for rule in rules
        if (rule_id is None or rule.id == rule_id)
        and (url.scheme, url.port) == (rule.scheme, rule.port)
        and (method is None or rule.methods is None or method in rule.methods)
        and (
            method is None
            or (
                url.path in rule.exact_paths
                if rule.exact_paths is not None
                else not encoded_separator
                and (
                    rule.path_prefixes is None
                    or any(_path_matches(url.path, prefix) for prefix in rule.path_prefixes)
                )
            )
        )
        and (
            method is None
            or rule.query_keys is None
            or all(key in rule.query_keys for key, _ in url.query)
        )
    ]
    if not matches:
        raise EgressDeniedError("rule_mismatch")
    # CONNECT validates the common destination only. Its decrypted HTTP request
    # must later select one exact method/path rule before any business bytes go out.
    return matches[0]


def _headers(values: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
    if len(values) > 128:
        raise EgressDeniedError("headers_too_large")
    result, size = [], 0
    for name, value in values:
        if (
            not isinstance(name, str)
            or not _TOKEN.fullmatch(name)
            or not isinstance(value, str)
            or any(ord(c) < 32 and c != "\t" or ord(c) == 127 for c in value)
        ):
            raise EgressDeniedError("invalid_header")
        try:
            size += len(name.encode("ascii")) + len(value.encode("latin-1")) + 4
        except UnicodeError:
            raise EgressDeniedError("invalid_header") from None
        if size > _MAX_HEADER_BYTES:
            raise EgressDeniedError("headers_too_large")
        result.append((name, value))
    return result


# Late fields cannot change decisions made from the initial header section.
_FORBIDDEN_TRAILERS = _HOP_HEADERS | {
    "host",
    "content-length",
    "content-type",
    "content-encoding",
    "content-range",
    "content-location",
    "content-language",
    "content-disposition",
    "authorization",
    "cookie",
    "set-cookie",
    "www-authenticate",
    "authentication-info",
    "proxy-authentication-info",
    "location",
    "retry-after",
    "vary",
    "cache-control",
    "pragma",
    "expires",
    "age",
    "date",
    "expect",
    "max-forwards",
    "range",
    "if-match",
    "if-none-match",
    "if-modified-since",
    "if-unmodified-since",
    "if-range",
    "mcp-session-id",
    "mcp-protocol-version",
    "last-event-id",
}


class EgressGate:
    def __init__(
        self,
        vault: SecretStore,
        *,
        ssl_context: ssl.SSLContext | None = None,
        websocket_ssl_context: ssl.SSLContext | None = None,
        upstream_ca_bundle: str | Path | None = None,
        resolver: Resolver = _resolve,
        maximum_sse_frame_bytes: int = 1024 * 1024,
    ):
        if type(maximum_sse_frame_bytes) is not int or maximum_sse_frame_bytes <= 0:
            raise ValueError("SSE frame limit must be a positive integer")
        if upstream_ca_bundle is not None:
            # Explicit upstream roots replace system trust, e.g. for a local fixture.
            if ssl_context is not None or websocket_ssl_context is not None:
                raise ValueError("upstream_ca_bundle replaces both upstream TLS contexts")
            ssl_context = ssl.create_default_context(cafile=str(upstream_ca_bundle))
            websocket_ssl_context = ssl.create_default_context(cafile=str(upstream_ca_bundle))
        self.maximum_sse_frame_bytes = maximum_sse_frame_bytes
        self.vault = vault
        self.ssl_context = ssl_context or ssl.create_default_context()
        if self.ssl_context.verify_mode != ssl.CERT_REQUIRED or not self.ssl_context.check_hostname:
            raise ValueError("managed HTTPS requires certificate and hostname verification")
        if websocket_ssl_context is self.ssl_context:
            raise ValueError("WebSocket TLS requires a separate SSL context")
        # ALPN is context-wide; custom callers supply both complete TLS configurations.
        self.websocket_ssl_context = (
            websocket_ssl_context
            if websocket_ssl_context is not None or ssl_context is not None
            else ssl.create_default_context()
        )
        if self.websocket_ssl_context is not None:
            if (
                self.websocket_ssl_context.verify_mode != ssl.CERT_REQUIRED
                or not self.websocket_ssl_context.check_hostname
            ):
                raise ValueError("managed WSS requires certificate and hostname verification")
            self.websocket_ssl_context.set_alpn_protocols(["http/1.1"])
        self.ssl_context.set_alpn_protocols(["h2", "http/1.1"])
        self._resolver = resolver
        self._states: dict[WorkspaceControl, _PhaseState] = {}
        self._tokens: dict[bytes, _PhaseState] = {}
        self._locks: WeakKeyDictionary[WorkspaceControl, asyncio.Lock] = WeakKeyDictionary()
        self._unsubscribe = vault.add_revocation_listener(self._vault_revoked)
        # network.onDenied "ask": per-owner approvers and grants for one epoch/phase.
        self._denial_approvers: dict = {}
        self._session_grants: dict = {}
        # PROTOCOL.md §7 proxy-tls ephemeral in-memory credential bindings per owner.
        self._proxy_credentials: dict = {}
        self._credential_watch: asyncio.Task | None = None
        self._closed = False

    def set_proxy_credentials(
        self, owner: WorkspaceControl, credentials: Sequence[Mapping[str, Any]]
    ) -> None:
        """Install ephemeral PROTOCOL.md §7 credential bindings for ``owner``."""
        if credentials:
            self._proxy_credentials[owner] = tuple(dict(item) for item in credentials)
        else:
            self._proxy_credentials.pop(owner, None)

    def _vault_revoked(self, ref: SecretRef | None) -> None:
        for state in tuple(self._states.values()):
            if state.credentials and (
                ref is None or any(record.ref == ref for _, record in state.credentials)
            ):
                state.owner.revoke_access("credential_revoked")
                self.revoke(state.owner)

    @staticmethod
    def _token(value: str) -> bytes:
        return hashlib.sha256(value.encode("ascii")).digest()

    async def prepare_phase_access(self, owner: WorkspaceControl) -> PhaseAccess:
        admission = owner.capture(setup=owner.phase == Phase.SETUP)
        if self._closed:
            raise EgressDeniedError("gate_closed")
        if owner not in self._locks:
            self._locks[owner] = asyncio.Lock()
            owner.add_revoker(lambda: self.revoke(owner))
        async with self._locks[owner]:
            owner.recheck(admission)
            current = self._states.get(owner)
            if current is not None and current.access.admission == admission:
                await self._check_credentials(current)
                return current.access
            phase = "setup" if admission.phase == Phase.SETUP else "run"
            credentials, markers, environment = [], {}, {}
            for binding in owner.plan.config.credentials:
                if phase not in binding.phases:
                    continue
                record = await self.vault.get(SecretRef.from_uri(binding.secret_ref))
                owner.recheck(admission)
                credentials.append((binding, record))
                if binding.kind == "sandbox_env":
                    marker = _MARKER_PREFIX + secrets.token_hex(24)
                    markers[marker] = (binding, record)
                    environment[binding.env] = marker
            access = PhaseAccess(
                "koder",
                secrets.token_urlsafe(48),
                MappingProxyType(environment),
                admission,
                tuple((record.ref.uri, record.revision) for _, record in credentials),
            )
            self.revoke(owner)
            state = _PhaseState(owner, access, tuple(credentials), markers)
            self._states[owner] = state
            self._tokens[self._token(access.proxy_authorization)] = state
            await self._check_credentials(state)
            if credentials and self._credential_watch is None:
                self._credential_watch = asyncio.create_task(self._watch_credentials())
            return access

    async def _check_credentials(self, state: _PhaseState) -> None:
        self._check(state)
        if not state.credentials:
            return
        try:
            await self.vault.check_revisions(
                tuple((record.ref, record.revision) for _, record in state.credentials)
            )
        except (VaultError, OSError, TimeoutError):
            # A check started for an old phase must not revoke its replacement.
            if self._states.get(state.owner) is state:
                state.owner.revoke_access("credential_revoked")
                self.revoke(state.owner)
            raise EgressDeniedError("credential_revoked") from None
        self._check(state)

    async def native_credential_headers(self, owner: WorkspaceControl):
        """Resolve an approved native delivery from the revocable phase records."""
        access = await self.prepare_phase_access(owner)
        state = self._states[owner]
        headers = {}
        phase = "setup" if access.admission.phase == Phase.SETUP else "run"
        for binding, record in state.credentials:
            if binding.delivery != "provider_native":
                continue
            if "oauth_kind" in record.metadata:
                raise EgressDeniedError("native_delivery_requires_static_secret")
            auth = binding.auth
            if auth is None or auth.type not in {"bearer", "basic", "header"}:
                raise EgressDeniedError("native_auth_type_unsupported")
            value = record.value
            if auth.type == "bearer":
                value = "Bearer " + value
            elif auth.type == "basic":
                value = "Basic " + base64.b64encode(f"{auth.username}:{value}".encode()).decode()
            for granted_phase, host, position in credential_grants(
                binding, owner.plan.authority_bounds
            ):
                if granted_phase == phase and position == "auth":
                    selected = headers.setdefault(host, {"Host": host})
                    selected[auth.header] = value
                    _headers(tuple(selected.items()))
        await self._check_credentials(state)
        return headers, access

    async def _watch_credentials(self) -> None:
        """Observe independent CLI writes even while a stream consumer is idle.

        The interval excludes local storage/lock latency. Sending a new request
        always validates again immediately before writing its business bytes.
        """
        while not self._closed:
            await asyncio.sleep(_CREDENTIAL_CHECK_INTERVAL)
            for state in tuple(self._states.values()):
                try:
                    if state.credentials:
                        await self._check_credentials(state)
                except (EgressDeniedError, ControlDeniedError):
                    pass
                finally:
                    # An empty next iteration must not retain a revoked owner or secrets.
                    del state

    def revoke(self, owner: WorkspaceControl) -> None:
        state = self._states.pop(owner, None)
        if state is None:
            return
        self._tokens.pop(self._token(state.access.proxy_authorization), None)
        for writer in tuple(state.writers):
            if not writer.is_closing():
                writer.close()
        state.cookies.clear()

    def authorize_proxy(self, authorization: str) -> tuple[WorkspaceControl, Admission]:
        try:
            kind, value = authorization.split(" ", 1)
            if kind.lower() != "basic" or len(value) > 256:
                raise ValueError
            decoded = base64.b64decode(value, validate=True).decode("ascii")
            if decoded.count(":") != 1:
                raise ValueError
            normalized = "Basic " + base64.b64encode(decoded.encode()).decode()
            state = self._tokens.get(self._token(normalized))
            if state is None:
                raise ValueError
            self._check(state)
            return state.owner, state.access.admission
        except (ValueError, UnicodeError, ControlDeniedError):
            raise EgressDeniedError("invalid_proxy_credential") from None

    def _check(self, state: _PhaseState) -> None:
        state.owner.recheck(state.access.admission)
        if self._closed or self._states.get(state.owner) is not state:
            raise EgressDeniedError("phase_access_revoked")

    def can_tunnel(
        self, owner: WorkspaceControl, target: str, admission: Admission | None = None
    ) -> bool:
        """Classify CONNECT without granting or resolving its upstream connection."""
        captured = admission or owner.capture(setup=owner.phase == Phase.SETUP)
        owner.recheck(captured)
        if self._closed:
            raise EgressDeniedError("gate_closed")
        url = _url("https://" + target)
        if url.path != "/" or url.query:
            raise EgressDeniedError("invalid_connect_target")
        policies = self._effective_policies(owner, captured)
        # A classification fallback must never hide a destination policy denial.
        for policy in policies:
            _match_rule(policy, url, None)
        configs = (owner.plan.config, *(bound.config for bound in owner.plan.authority_bounds))
        if any(config.network.tls_inspection != "selective" for config in configs):
            return False
        try:
            ipaddress.ip_address(url.host)
        except ValueError:
            pass
        else:
            # An IP literal cannot satisfy the observable DNS-name SNI contract.
            return False
        if any(
            cred.get("host") == url.host and cred.get("port") == url.port
            for cred in self._proxy_credentials.get(owner, ())
        ):
            return False
        if any(
            rule.host == url.host
            and any(
                value is not None
                for value in (rule.methods, rule.path_prefixes, rule.exact_paths, rule.query_keys)
            )
            for policy in policies
            for rule in policy.rules
        ):
            return False
        phase = "setup" if captured.phase == Phase.SETUP else "run"
        if any(
            grant_phase == phase and host == url.host
            for config in configs
            for binding in config.credentials
            for grant_phase, host, _ in credential_grants(binding, ())
        ):
            return False
        state = self._states.get(owner)
        if state is not None and any(host == url.host for _, host, _ in state.cookies):
            return False
        return True

    async def record_tunnel_denial(
        self,
        owner: WorkspaceControl,
        target: str,
        admission: Admission,
        reason: str,
        *,
        transport: str = "direct",
    ) -> None:
        """Record rejected TLS admission without storing untrusted ClientHello data."""
        self._observe_connect(
            owner,
            admission,
            target,
            scheme="https",
            decision="denied",
            reason=reason,
            transport=transport,
        )
        try:
            await owner.audit.emit(
                AuditEvent(
                    kind="network_request",
                    owner_id=owner.identity.owner_id,
                    generation=owner.identity.generation,
                    phase=str(admission.phase),
                    epoch=admission.epoch,
                    result="denied",
                    host_digest=hashlib.sha256(target.encode()).hexdigest(),
                    reason=reason,
                    scope="host-tunnel",
                ),
                durable=False,
            )
        except AuditUnavailableError:
            owner.revoke_access("audit_unavailable")
            raise

    async def relay_tunnel(
        self,
        owner: WorkspaceControl,
        target: str,
        reader: _ByteReader,
        writer: _ByteWriter,
        initial_bytes: bytes,
        *,
        admission: Admission,
        max_request_bytes: int,
        max_response_bytes: int,
        transport: str = "direct",
    ) -> None:
        """Relay validated TLS with connection-level quotas and no reconnect."""
        state = None
        upstream_writer = None
        started = time.monotonic()
        tasks = []
        acquired_keys = []
        event = None
        sent = False
        counts = [0, 0]

        def stop():
            for task in tasks:
                task.cancel()
            if not writer.is_closing():
                writer.close()
            if upstream_writer is not None and not upstream_writer.is_closing():
                upstream_writer.close()

        try:
            if not self.can_tunnel(owner, target, admission):
                raise EgressDeniedError("connect_requires_inspection")
            url = _url("https://" + target)
            rule, rules = await self._rules_or_ask(owner, admission, url, None, None)
            deadline = asyncio.get_running_loop().time() + rule.request_timeout_seconds
            limits = (
                min(rule.max_request_bytes, max_request_bytes),
                min(rule.max_response_bytes, max_response_bytes),
            )
            async with asyncio.timeout_at(deadline):
                access = await self.prepare_phase_access(owner)
                owner.recheck(admission)
                if access.admission != admission:
                    raise EgressDeniedError("phase_access_changed")
                state = self._states[owner]
                if not self.can_tunnel(owner, target, admission):
                    raise EgressDeniedError("connect_requires_inspection")
                for index, limit in enumerate(rules):
                    key = f"{index}:{limit.id}"
                    if state.requests.get(key, 0) >= limit.max_concurrent_requests:
                        raise EgressDeniedError("request_concurrency_limit")
                for index, limit in enumerate(rules):
                    key = f"{index}:{limit.id}"
                    state.requests[key] = state.requests.get(key, 0) + 1
                    acquired_keys.append(key)
                if len(initial_bytes) > limits[0]:
                    raise EgressDeniedError("request_too_large")
                async with asyncio.timeout(
                    min(rule.connect_timeout_seconds, self._remaining(deadline))
                ):
                    addresses = await self._addresses(
                        url, tuple((item,) for item in rules), self._policies(owner, admission)
                    )
                self._check(state)
                policy = self._policy(owner, admission)
                trusted_host = url.host in policy.allowed_hosts or any(
                    item.host == url.host for item in policy.rules
                )
                event = AuditEvent(
                    kind="network_request",
                    owner_id=owner.identity.owner_id,
                    generation=owner.identity.generation,
                    phase=str(admission.phase),
                    epoch=admission.epoch,
                    result="begin",
                    operation_id=uuid.uuid4().hex,
                    rule_id=rule.id,
                    host=url.host if trusted_host else None,
                    host_digest=None
                    if trusted_host
                    else hashlib.sha256(url.host.encode()).hexdigest(),
                    method="CONNECT",
                    request_bytes=0,
                    response_bytes=0,
                    scope="host-tunnel",
                )
                await owner.audit.emit(event, durable=True)
                await self._check_credentials(state)
                async with asyncio.timeout(
                    min(rule.connect_timeout_seconds, self._remaining(deadline))
                ):
                    upstream_reader, upstream_writer = await asyncio.open_connection(
                        host=addresses[0],
                        port=url.port,
                        family=socket.AF_INET6 if ":" in addresses[0] else socket.AF_INET,
                        limit=_MAX_HEADER_BYTES,
                    )
                state.writers.update((writer, upstream_writer))
                event = replace(event, peer_ip=addresses[0])
                await self._check_credentials(state)
                self._remaining(deadline)
                sent = True
                counts[0] = len(initial_bytes)
                upstream_writer.write(initial_bytes)
                await asyncio.wait_for(
                    upstream_writer.drain(),
                    timeout=min(rule.read_timeout_seconds, self._remaining(deadline)),
                )

                async def pump(source, destination, direction):
                    while True:
                        self._check(state)
                        chunk = await asyncio.wait_for(
                            source.read(min(65536, limits[direction] - counts[direction] + 1)),
                            timeout=min(rule.read_timeout_seconds, self._remaining(deadline)),
                        )
                        self._check(state)
                        if not chunk:
                            return
                        if counts[direction] + len(chunk) > limits[direction]:
                            raise EgressDeniedError(
                                "request_too_large" if direction == 0 else "response_too_large"
                            )
                        await self._check_credentials(state)
                        self._remaining(deadline)
                        counts[direction] += len(chunk)
                        destination.write(chunk)
                        await asyncio.wait_for(
                            destination.drain(),
                            timeout=min(rule.read_timeout_seconds, self._remaining(deadline)),
                        )

                tasks = [
                    asyncio.create_task(
                        pump(reader, upstream_writer, 0), name="sandbox-tunnel-upload"
                    ),
                    asyncio.create_task(
                        pump(upstream_reader, writer, 1), name="sandbox-tunnel-download"
                    ),
                ]
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                stop()
                for task in done:
                    task.result()
                await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
                self._check(state)
                upstream_eof = tasks[1] in done
                self._observe_connect(
                    owner,
                    admission,
                    target,
                    scheme="https",
                    decision="allowed",
                    reason=None if upstream_eof else "client_closed_early",
                    transport=transport,
                    started=started,
                )
                await owner.audit.emit(
                    replace(
                        event,
                        result="success" if upstream_eof else "unknown",
                        reason=None if upstream_eof else "client_closed_early",
                        request_bytes=counts[0],
                        response_bytes=counts[1],
                    ),
                    durable=True,
                )
        except AuditUnavailableError:
            owner.revoke_access("audit_unavailable")
            raise
        except BaseException as exc:
            stop()
            reason = (
                exc.reason
                if isinstance(exc, EgressDeniedError)
                else "authority_changed"
                if isinstance(exc, ControlDeniedError)
                else "cancelled"
                if isinstance(exc, asyncio.CancelledError)
                else "deadline_exceeded"
                if isinstance(exc, TimeoutError)
                else "upstream_failed"
            )
            if event is not None:
                self._observe_connect(
                    owner,
                    admission,
                    target,
                    scheme="https",
                    decision="error",
                    reason=reason,
                    transport=transport,
                    started=started,
                )
                await self._end_event(
                    owner,
                    replace(event, request_bytes=counts[0], response_bytes=counts[1]),
                    "unknown" if sent else "failure",
                    reason,
                    True,
                )
            elif isinstance(exc, (EgressDeniedError, ControlDeniedError)):
                await self.record_tunnel_denial(
                    owner, target, admission, reason, transport=transport
                )
            raise
        finally:
            stop()
            try:
                if tasks:
                    await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
                if upstream_writer is not None:
                    try:
                        async with asyncio.timeout(1):
                            await upstream_writer.wait_closed()
                    except (OSError, TimeoutError):
                        pass
            finally:
                if state is not None:
                    state.writers.discard(writer)
                    state.writers.discard(upstream_writer)
                    for key in acquired_keys:
                        state.requests[key] -= 1

    def connect_schemes(self, owner, target, admission, *, extra=()):
        """Classify declared origins before reading a CONNECT payload; never guess by port."""
        owner.recheck(admission)
        if self._closed:
            raise EgressDeniedError("gate_closed")
        allowed = []
        reason = "rule_required"
        policies = self._effective_policies(owner, admission, extra=extra)
        for scheme in ("https", "http"):
            url = _url(scheme + "://" + target)
            if url.path != "/" or url.query:
                raise EgressDeniedError("invalid_connect_target")
            try:
                for policy in policies:
                    _match_rule(policy, url, None)
            except EgressDeniedError as exc:
                if exc.reason not in {"rule_required", "rule_mismatch"}:
                    raise
                reason = exc.reason
            else:
                allowed.append(scheme)
        if not allowed:
            raise EgressDeniedError(reason)
        return tuple(allowed)

    async def authorize_connect(
        self,
        owner: WorkspaceControl,
        target: str,
        admission: Admission,
        *,
        transport: str = "direct",
    ) -> tuple[tuple[str, ...], tuple[NetworkRule, ...]]:
        """Authorize outer CONNECT, invoking onDenied='ask' and recording denials."""
        try:
            return self.connect_schemes(owner, target, admission), ()
        except EgressDeniedError as exc:
            if (
                exc.reason in ASKABLE_DENIALS
                and owner.plan.config.network.on_denied == "ask"
                and self._denial_approvers.get(owner) is not None
                and admission.phase in {Phase.SETUP, Phase.RUN}
            ):
                url = _url("https://" + target)
                if url.path != "/" or url.query:
                    self._observe_connect(
                        owner,
                        admission,
                        target,
                        scheme="https",
                        decision="denied",
                        reason="invalid_connect_target",
                        transport=transport,
                    )
                    raise EgressDeniedError("invalid_connect_target") from None
                try:
                    effective, _ = await self._rules_or_ask(owner, admission, url, None, None)
                except (EgressDeniedError, ControlDeniedError) as ask_exc:
                    reason = (
                        ask_exc.reason
                        if isinstance(ask_exc, EgressDeniedError)
                        else "authority_changed"
                    )
                    self._observe_connect(
                        owner,
                        admission,
                        target,
                        scheme="https",
                        decision="denied",
                        reason=reason,
                        transport=transport,
                    )
                    raise
                # If the user chose "session", it is now in _session_grants; if "once",
                # pass the one-shot rule forward so the inner request is not prompted twice.
                in_session = any(rule.id == effective.id for rule in self.session_grants(owner))
                extra = () if in_session else (effective,)
                return self.connect_schemes(owner, target, admission, extra=extra), extra
            self._observe_connect(
                owner,
                admission,
                target,
                scheme="https",
                decision="denied",
                reason=exc.reason,
                transport=transport,
            )
            raise
        except ControlDeniedError:
            self._observe_connect(
                owner,
                admission,
                target,
                scheme="https",
                decision="denied",
                reason="authority_changed",
                transport=transport,
            )
            raise

    async def validate_connect(
        self,
        owner: WorkspaceControl,
        target: str,
        admission: Admission | None = None,
        *,
        scheme: str = "https",
        extra: tuple[NetworkRule, ...] = (),
        transport: str = "direct",
    ) -> None:
        captured = admission or owner.capture(setup=owner.phase == Phase.SETUP)
        owner.recheck(captured)
        url = _url(scheme + "://" + target)
        if url.path != "/" or url.query:
            self._observe_connect(
                owner,
                captured,
                target,
                scheme=scheme,
                decision="denied",
                reason="invalid_connect_target",
                transport=transport,
            )
            raise EgressDeniedError("invalid_connect_target")
        policies = self._effective_policies(owner, captured, extra=extra)
        try:
            layers = []
            for policy in policies:
                selected = _match_rule(policy, url, None)
                layers.append(
                    tuple(
                        rule
                        for rule in policy.rules
                        if (rule.host, rule.scheme, rule.port) == (url.host, url.scheme, url.port)
                    )
                    or (selected,)
                )
            timeout = min(max(rule.connect_timeout_seconds for rule in layer) for layer in layers)
            async with asyncio.timeout(timeout):
                await self._addresses(url, tuple(layers), policies)
            owner.recheck(captured)
        except (EgressDeniedError, ControlDeniedError) as exc:
            reason = exc.reason if isinstance(exc, EgressDeniedError) else "authority_changed"
            self._observe_connect(
                owner,
                captured,
                target,
                scheme=scheme,
                decision="denied",
                reason=reason,
                transport=transport,
            )
            raise

    @staticmethod
    def _policy(owner: WorkspaceControl, admission: Admission) -> StageNetworkPolicy:
        network = owner.plan.config.network
        return network.setup if admission.phase == Phase.SETUP else network.run

    @staticmethod
    def _policies(owner: WorkspaceControl, admission: Admission) -> tuple[StageNetworkPolicy, ...]:
        configs = (owner.plan.config, *(bound.config for bound in owner.plan.authority_bounds))
        return tuple(
            config.network.setup if admission.phase == Phase.SETUP else config.network.run
            for config in configs
        )

    def set_denial_approver(self, owner: WorkspaceControl, approver):
        """Let an interactive user allow an eligible denied request once or for the session."""
        self._denial_approvers[owner] = approver

        def remove() -> None:
            if self._denial_approvers.get(owner) is approver:
                del self._denial_approvers[owner]
            self._session_grants.pop(owner, None)

        return remove

    def session_grants(self, owner: WorkspaceControl) -> tuple[NetworkRule, ...]:
        return tuple(
            rule
            for epoch, phase, rule in self._session_grants.get(owner, ())
            if (epoch, phase) == (owner.epoch, owner.phase)
        )

    def _effective_policies(
        self, owner: WorkspaceControl, admission: Admission, extra: tuple[NetworkRule, ...] = ()
    ) -> tuple[StageNetworkPolicy, ...]:
        policies = list(self._policies(owner, admission))
        granted = (
            *(
                rule
                for epoch, phase, rule in self._session_grants.get(owner, ())
                if (epoch, phase) == (admission.epoch, admission.phase)
            ),
            *extra,
        )
        if granted:
            # Grants widen only the owner's own layer; ancestor layers still decide.
            own = policies[0]
            policies[0] = replace(
                own,
                mode="restricted" if own.mode == "disabled" else own.mode,
                allowed_hosts=tuple(
                    dict.fromkeys((*own.allowed_hosts, *(r.host for r in granted)))
                ),
                rules=(*own.rules, *granted),
            )
        return tuple(policies)

    def _request_rules(self, owner, admission, url, method, rule_id, extra=()):
        policies = self._effective_policies(owner, admission, extra=extra)
        matches = tuple(
            _match_rule(policy, url, method, rule_id if index == 0 else None)
            for index, policy in enumerate(policies)
        )
        effective = replace(
            matches[0],
            **{
                name: min(getattr(rule, name) for rule in matches)
                for name in (
                    "connect_timeout_seconds",
                    "read_timeout_seconds",
                    "request_timeout_seconds",
                    "max_request_bytes",
                    "max_response_bytes",
                )
            },
        )
        return effective, matches

    async def _rules_or_ask(self, owner, admission, url, method, rule_id, *, extra=()):
        try:
            return self._request_rules(owner, admission, url, method, rule_id, extra=extra)
        except EgressDeniedError as error:
            approver = self._denial_approvers.get(owner)
            if (
                approver is None
                or rule_id is not None
                or owner.plan.config.network.on_denied != "ask"
                or error.reason not in ASKABLE_DENIALS
                or admission.phase not in {Phase.SETUP, Phase.RUN}
            ):
                raise
            segments = [part for part in url.path.split("/") if part]
            prefix = "/" + segments[0] if method is not None and segments else None
            # A configured destination keeps its own networks, limits and query keys,
            # so asking widens only method/path; a new host gets no private networks.
            existing = next(
                (
                    item
                    for item in self._policies(owner, admission)[0].rules
                    if (item.host, item.scheme, item.port) == (url.host, url.scheme, url.port)
                ),
                NetworkRule("asked", url.host, scheme=url.scheme, port=url.port),
            )
            rule = replace(
                existing,
                id=f"asked-{url.host}-{len(self._session_grants.get(owner, ())) + 1}",
                methods=(method,) if method is not None else ("GET", "HEAD"),
                path_prefixes=(prefix,) if prefix else None,
                exact_paths=None,
            )
            try:
                # Never ask for what an ancestor (or a deny list) still forbids.
                self._request_rules(owner, admission, url, method, None, extra=(rule,))
            except EgressDeniedError:
                raise error from None
            choice = await approver(
                url=f"{url.scheme}://{url.host}:{url.port}",
                methods=rule.methods,
                path_prefix=prefix,
                phase=admission.phase.value,
                reason=error.reason,
            )
            owner.recheck(admission)
            if choice not in {"once", "session"}:
                raise error from None
            if choice == "session":
                self._session_grants.setdefault(owner, []).append(
                    (admission.epoch, admission.phase, rule)
                )
            await owner.record_live_network_update("on_denied_" + choice)
            return self._request_rules(
                owner, admission, url, method, None, extra=(rule,) if choice == "once" else ()
            )

    async def _addresses(
        self, url: _URL, layers: tuple[tuple[NetworkRule, ...], ...], policies=()
    ) -> tuple[str, ...]:
        values = await self._resolver(url.host, url.port)
        if not values or len(values) > 32:
            raise EgressDeniedError("invalid_dns_result")
        result = []
        for value in values:
            try:
                address = ipaddress.ip_address(value)
            except ValueError:
                raise EgressDeniedError("invalid_dns_result") from None
            if address.is_multicast or address.is_unspecified:
                raise EgressDeniedError("address_not_allowed")
            if any(
                address in ipaddress.ip_network(network)
                for policy in policies
                if policy.subnets is not None
                for network in policy.subnets.deny
            ):
                raise EgressDeniedError("address_denied")
            result.append(str(address))
        for candidates in layers:
            permitted = False
            for rule in candidates:
                networks = tuple(ipaddress.ip_network(value) for value in rule.allowed_networks)
                if all(
                    ipaddress.ip_address(value).is_global
                    or any(ipaddress.ip_address(value) in network for network in networks)
                    for value in result
                ):
                    permitted = True
                    break
            if not permitted:
                # Only non-global addresses can fail: public ones always pass.
                raise EgressDeniedError("private_ip_blocked")
        return tuple(dict.fromkeys(result))

    def _replace_markers(
        self, state: _PhaseState, value: str, url: _URL, *, body: bool = False
    ) -> tuple[str, set[str]]:
        if _MARKER_PREFIX not in value:
            return value, set()
        found = list(_MARKER.finditer(value))
        if not found or value.count(_MARKER_PREFIX) != len(found):
            raise EgressDeniedError("unrecognized_credential_marker")
        if body and (len(found) != 1 or found[0].group() != value):
            raise EgressDeniedError("body_marker_must_be_complete_value")
        used = set()
        for match in found:
            entry = state.markers.get(match.group())
            if entry is None:
                raise EgressDeniedError("unrecognized_credential_marker")
            binding, record = entry
            if (
                url.scheme != "https"
                or url.host not in binding.allowed_hosts
                or not (binding.inject_body if body else binding.inject_header)
                or (
                    "setup" if state.access.admission.phase == Phase.SETUP else "run",
                    url.host,
                    "body" if body else "header",
                )
                not in credential_grants(binding, state.owner.plan.authority_bounds)
            ):
                raise EgressDeniedError("credential_scope_mismatch")
            used.add(binding.id)
            value = value.replace(match.group(), record.value)
        return value, used

    @staticmethod
    def validate_trailers(owner, values, headers=(), *, request):
        """Relay a separate metadata section; callers retain field-definition responsibility."""
        if not values:
            return ()
        items = _headers(values)
        configs = (owner.plan.config, *(bound.config for bound in owner.plan.authority_bounds))
        protected = _FORBIDDEN_TRAILERS | {
            binding.auth.header.lower()
            for config in configs
            for binding in config.credentials
            if binding.auth is not None
        }
        if any(
            binding.auth is not None and binding.auth.type == "sigv4"
            for config in configs
            for binding in config.credentials
        ):
            from .sigv4 import AUTH_HEADERS

            protected |= AUTH_HEADERS
        if any(name.lower() in protected for name, _ in items):
            raise EgressDeniedError("forbidden_trailer_field")
        if request and any(
            _MARKER_PREFIX in name or _MARKER_PREFIX in value for name, value in items
        ):
            raise EgressDeniedError("credential_position_not_allowed")
        if (
            len(headers) + len(items) > 128
            or sum(
                len(name.encode("ascii")) + len(value.encode("latin-1")) + 32
                for name, value in (*headers, *items)
            )
            > _MAX_HEADER_BYTES
        ):
            raise EgressDeniedError("trailers_too_large")
        return tuple((name.lower(), value) for name, value in items)

    def _prepare_request(
        self, state: _PhaseState, intent: RequestIntent, url: _URL, rule: NetworkRule
    ) -> tuple[list[tuple[str, str]], bytes, tuple[str, ...]]:
        headers = _headers(intent.headers)
        body = intent.body
        if not isinstance(body, bytes) or len(body) > rule.max_request_bytes:
            raise EgressDeniedError("request_too_large")
        names = [name.lower() for name, _ in headers]
        if any(
            names.count(name) > 1
            for name in {
                "host",
                "authorization",
                "content-length",
                "content-type",
                "content-encoding",
                "cookie",
                "proxy-authorization",
            }
        ):
            raise EgressDeniedError("duplicate_protected_header")
        if any(name.lower() in {"upgrade", "expect"} for name, _ in headers):
            raise EgressDeniedError("unsupported_http_protocol")
        connection_headers = {
            piece.strip().lower()
            for name, value in headers
            if name.lower() == "connection"
            for piece in value.split(",")
        }
        used, outgoing = set(), []
        for name, value in headers:
            lower = name.lower()
            if lower == "te" and value.strip().lower() == "trailers":
                outgoing.append(("te", "trailers"))
                continue
            if (
                lower in {"host", "proxy-authorization", "content-length"}
                or lower in _HOP_HEADERS
                or lower in connection_headers
            ):
                if _MARKER_PREFIX in value:
                    raise EgressDeniedError("credential_position_not_allowed")
                continue
            value, ids = self._replace_markers(state, value, url)
            used.update(ids)
            if url.scheme == "https":
                for cred in self._proxy_credentials.get(state.owner, ()):
                    if (
                        cred.get("host") == url.host
                        and cred.get("port") == url.port
                        and str(cred.get("header", "")).lower() == lower
                    ):
                        expected = f"{cred.get('prefix', '')}{cred['placeholder']}"
                        if value == expected:
                            value = f"{cred.get('prefix', '')}{cred['secret']}"
                            used.add(f"proxy-api:{cred['origin']}")
            outgoing.append((name, value))
        if _MARKER_PREFIX.encode() in body:
            content_type = next(
                (
                    value.split(";")[0].strip().lower()
                    for name, value in headers
                    if name.lower() == "content-type"
                ),
                "",
            )
            encoding = next(
                (value for name, value in headers if name.lower() == "content-encoding"), "identity"
            )
            if encoding.lower() != "identity":
                raise EgressDeniedError("unsupported_credential_body")

            def substitute(value):
                if isinstance(value, str):
                    replaced, ids = self._replace_markers(state, value, url, body=True)
                    used.update(ids)
                    return replaced
                if isinstance(value, list):
                    return [substitute(item) for item in value]
                if isinstance(value, dict):
                    if any(_MARKER_PREFIX in key for key in value):
                        raise EgressDeniedError("credential_in_body_key")
                    return {key: substitute(item) for key, item in value.items()}
                return value

            try:
                text = body.decode("utf-8")
                if content_type == "application/json":
                    body = json.dumps(
                        substitute(json.loads(text)), ensure_ascii=False, separators=(",", ":")
                    ).encode()
                elif content_type == "application/x-www-form-urlencoded":
                    pairs = parse_qsl(
                        text, keep_blank_values=True, errors="strict", max_num_fields=256
                    )
                    if any(_MARKER_PREFIX in key for key, _ in pairs):
                        raise EgressDeniedError("credential_in_body_key")
                    body = urlencode([(key, substitute(value)) for key, value in pairs]).encode()
                else:
                    raise EgressDeniedError("unsupported_credential_body")
            except (UnicodeError, ValueError, RecursionError):
                raise EgressDeniedError("invalid_credential_body") from None
        signature = None
        for binding, record in state.credentials:
            if (
                binding.kind != "host_auth"
                or binding.delivery != "host"
                or url.host not in binding.allowed_hosts
            ):
                continue
            phase = "setup" if state.access.admission.phase == Phase.SETUP else "run"
            if (phase, url.host, "auth") not in credential_grants(
                binding, state.owner.plan.authority_bounds
            ):
                continue
            if url.scheme != "https":
                raise EgressDeniedError("credential_requires_https")
            auth = binding.auth
            assert auth is not None
            if any(name.lower() == auth.header.lower() for name, _ in outgoing):
                raise EgressDeniedError("protected_auth_override")
            if auth.type == "sigv4":
                if intent.trailers:
                    raise EgressDeniedError("sigv4_request_trailers_unsupported")
                signature = auth, record
                used.add(binding.id)
                continue
            value = record.value
            if auth.type == "bearer":
                value = "Bearer " + value
            elif auth.type == "basic":
                value = "Basic " + base64.b64encode(f"{auth.username}:{value}".encode()).decode()
            outgoing.append((auth.header, value))
            used.add(binding.id)
        cookies = state.cookies if intent.guard is None else intent.guard.cookie_jars
        jar = cookies.get((url.scheme, url.host, url.port))
        if jar is not None:
            request = httpx.Request(intent.method, url.url)
            jar.jar.clear_expired_cookies()
            jar.set_cookie_header(request)
            cookie = request.headers.get("cookie")
            if cookie:
                if any(name.lower() == "cookie" for name, _ in outgoing):
                    raise EgressDeniedError("protected_cookie_override")
                outgoing.append(("Cookie", cookie))
        if used and state.owner.plan.config.network.redact_compressed_echoes:
            # Literal echo redaction cannot inspect compressed response bytes.
            outgoing = [
                (name, value) for name, value in outgoing if name.lower() != "accept-encoding"
            ]
            outgoing.append(("accept-encoding", "identity"))
        if len(body) > rule.max_request_bytes:
            raise EgressDeniedError("request_too_large")
        if signature is not None:
            from .sigv4 import SigV4Error, sign_request

            auth, record = signature
            try:
                outgoing = sign_request(
                    intent.method,
                    url.url,
                    url.query,
                    _headers(outgoing),
                    body,
                    value=record.value,
                    service=auth.service,
                    region=auth.region,
                )
            except SigV4Error as exc:
                raise EgressDeniedError(str(exc)) from None
        return _headers(outgoing), body, tuple(sorted(used))

    async def send(self, owner: WorkspaceControl, request: RequestIntent) -> ManagedResponse:
        async with self.stream(owner, request) as response:
            chunks = [chunk async for chunk in response.body]
            return ManagedResponse(
                response.status, response.headers, b"".join(chunks), response.trailers
            )

    def stream(self, owner: WorkspaceControl, request: RequestIntent):
        """A bounded service stream; callers own user-task activity separately.

        HTTP/SSE headers become available immediately, while the same captured
        authorization, connection, byte limit and total deadline remain in force.
        """
        return self._request(owner, request)

    @asynccontextmanager
    async def websocket(
        self,
        owner: WorkspaceControl,
        request: RequestIntent,
        writer,
        *,
        max_request_bytes: int,
        max_response_bytes: int,
        max_header_bytes: int = _MAX_HEADER_BYTES,
        extended_connect: bool = False,
    ):
        """Keep one inspected WebSocket under the HTTP request's captured authority."""
        from .websocket import WebSocketRelay

        if request.body or request.trailers:
            raise EgressDeniedError("websocket_handshake_body")
        relay = WebSocketRelay(
            request.method, request.url, request.headers, extended_connect=extended_connect
        )
        async with self._request(
            owner,
            request,
            websocket=relay,
            websocket_limits=(max_request_bytes, max_response_bytes, max_header_bytes),
        ) as response:
            state = self._states[owner]
            state.writers.add(writer)
            try:
                yield response
            finally:
                state.writers.discard(writer)

    @asynccontextmanager
    async def _request(self, owner, request, *, websocket=None, websocket_limits=None):
        admission = request.admission or owner.capture(setup=owner.phase == Phase.SETUP)
        owner.recheck(admission)
        state = None
        rule = None
        event = None
        response = None
        sent = False
        durable = True
        acquired = False
        acquired_keys = []
        url = policy = None
        started = time.monotonic()
        try:
            if (
                not isinstance(request.method, str)
                or not re.fullmatch(r"[A-Z]{1,32}", request.method)
                or request.method == "TRACE"
                or (
                    request.method == "CONNECT"
                    and not (websocket is not None and websocket.extended_connect)
                )
            ):
                raise EgressDeniedError("unsupported_http_method")
            url = _url(request.url)
            if (
                websocket is not None
                and url.scheme == "https"
                and self.websocket_ssl_context is None
            ):
                raise EgressDeniedError("websocket_tls_context_required")
            policy = self._policy(owner, admission)
            rule, rules = await self._rules_or_ask(
                owner,
                admission,
                url,
                request.method,
                request.rule_id,
                extra=request.extra_rules,
            )
            if websocket is not None:
                rule = replace(
                    rule,
                    max_request_bytes=min(rule.max_request_bytes, websocket_limits[0]),
                    max_response_bytes=min(rule.max_response_bytes, websocket_limits[1]),
                )
            deadline = asyncio.get_running_loop().time() + rule.request_timeout_seconds
            async with asyncio.timeout(rule.request_timeout_seconds):
                access = await self.prepare_phase_access(owner)
            owner.recheck(admission)
            if access.admission != admission:
                raise EgressDeniedError("phase_access_changed")
            state = self._states[owner]
            for index, limit in enumerate(rules):
                key = f"{index}:{limit.id}"
                if state.requests.get(key, 0) >= limit.max_concurrent_requests:
                    raise EgressDeniedError("request_concurrency_limit")
            for index, limit in enumerate(rules):
                key = f"{index}:{limit.id}"
                state.requests[key] = state.requests.get(key, 0) + 1
                acquired_keys.append(key)
            acquired = True
            outgoing = request
            if websocket is not None:
                application = websocket.application_headers
                removed = set(request.headers) - set(application)
                if any(_MARKER_PREFIX in value for _, value in removed):
                    raise EgressDeniedError("credential_position_not_allowed")
                outgoing = replace(request, method=websocket.upstream_method, headers=application)
            headers, body, used = self._prepare_request(state, outgoing, url, rule)
            redactor = self._response_redactor(state, used)
            if websocket is not None:
                headers = _headers(websocket.prepare_request(headers))
                websocket.redactor = redactor
            trailers = self.validate_trailers(owner, request.trailers, headers, request=True)
            await self._check_guard(
                request.guard, state, outgoing.method, url, headers, body, trailers, deadline
            )
            self._check(state)
            async with asyncio.timeout(
                min(rule.connect_timeout_seconds, self._remaining(deadline))
            ):
                addresses = await self._addresses(
                    url, tuple((rule,) for rule in rules), self._policies(owner, admission)
                )
            self._check(state)
            public_headers = {
                "accept",
                "accept-encoding",
                "accept-language",
                "user-agent",
                "content-type",
            }
            durable = (
                websocket is not None
                or bool(used)
                or request.guard is not None
                or request.method not in {"GET", "HEAD", "OPTIONS"}
                or bool(body)
                or bool(trailers)
                or bool(url.query)
                or any(name.lower() not in public_headers for name, _ in headers)
            )
            trusted_host = url.host in policy.allowed_hosts or any(
                item.host == url.host for item in policy.rules
            )
            event = AuditEvent(
                kind="network_request",
                owner_id=owner.identity.owner_id,
                generation=owner.identity.generation,
                phase=str(admission.phase),
                epoch=admission.epoch,
                result="begin",
                operation_id=uuid.uuid4().hex,
                rule_id=rule.id,
                host=url.host if trusted_host else None,
                host_digest=None if trusted_host else hashlib.sha256(url.host.encode()).hexdigest(),
                method=request.method,
                path_digest=hashlib.sha256(url.path.encode()).hexdigest(),
                credential_id=",".join((*used, request.guard.credential_id))
                if request.guard is not None
                else ",".join(used) or None,
                request_bytes=len(body),
                scope=("forced-proxy" if request.via_proxy else "host-tools")
                + ("-websocket" if websocket is not None else ""),
                peer_ip=addresses[0],
            )
            async with asyncio.timeout(self._remaining(deadline)):
                await owner.audit.emit(event, durable=durable)
            self._check(state)

            def writing():
                nonlocal sent
                sent = True

            async with self._exchange(
                state,
                outgoing.method,
                url,
                rule,
                addresses[0],
                headers,
                body,
                deadline,
                guard=request.guard,
                trailers=trailers,
                on_write=writing,
                websocket=websocket,
                websocket_header_bytes=websocket_limits[2]
                if websocket is not None
                else _MAX_HEADER_BYTES,
                redactor=redactor,
            ) as response:
                if response.http_version == "HTTP/2":
                    event = replace(event, scope=event.scope + "-upstream-h2")
                if response.is_sse:
                    # HTTP target and raw SSE frame bytes are observed, not event semantics.
                    event = replace(event, scope=event.scope + "-sse")
                yield response
                self._check(state)
                self._remaining(deadline)
                await owner.audit.emit(
                    replace(
                        event,
                        result="success" if response.complete else "unknown",
                        response_bytes=response.received_bytes,
                        request_bytes=websocket.request_bytes
                        if websocket is not None
                        else event.request_bytes,
                        reason=None if response.complete else "stream_closed_early",
                        credential_redacted=response.credential_redacted or None,
                    ),
                    durable=durable,
                )
                self._observe(
                    owner,
                    admission,
                    request,
                    url,
                    policy,
                    decision="allowed" if response.complete else "error",
                    reason=None if response.complete else "stream_closed_early",
                    rule=rule,
                    status=response.status,
                    started=started,
                    injected=event.credential_id is not None,
                    redacted=response.credential_redacted,
                )
        except (EgressDeniedError, ControlDeniedError) as exc:
            reason = exc.reason if isinstance(exc, EgressDeniedError) else "authority_changed"
            self._observe(
                owner,
                admission,
                request,
                url,
                policy,
                decision="denied" if event is None else "error",
                reason=reason,
                rule=rule,
                started=started,
            )
            if event is not None:
                if response is not None:
                    event = replace(
                        event,
                        response_bytes=response.received_bytes,
                        request_bytes=websocket.request_bytes
                        if websocket is not None
                        else event.request_bytes,
                        credential_redacted=response.credential_redacted or None,
                    )
                await self._end_event(
                    owner, event, "unknown" if sent else "failure", reason, durable
                )
            else:
                await owner.audit.emit(
                    AuditEvent(
                        kind="network_request",
                        owner_id=owner.identity.owner_id,
                        generation=owner.identity.generation,
                        phase=str(admission.phase),
                        epoch=admission.epoch,
                        result="denied",
                        host_digest=hashlib.sha256(str(request.url).encode()).hexdigest(),
                        reason=reason,
                        scope="forced-proxy" if request.via_proxy else "host-tools",
                    ),
                    durable=False,
                )
            raise
        except AuditUnavailableError:
            owner.revoke_access("audit_unavailable")
            raise
        except BaseException as exc:
            if not isinstance(exc, (asyncio.CancelledError, GeneratorExit)):
                self._observe(
                    owner,
                    admission,
                    request,
                    url,
                    policy,
                    decision="error",
                    reason="upstream_tls_failed"
                    if isinstance(exc, ssl.SSLError)
                    else "upstream_failed",
                    rule=rule,
                    started=started,
                )
            if event is not None:
                if response is not None:
                    event = replace(
                        event,
                        response_bytes=response.received_bytes,
                        request_bytes=websocket.request_bytes
                        if websocket is not None
                        else event.request_bytes,
                        credential_redacted=response.credential_redacted or None,
                    )
                await self._end_event(
                    owner,
                    event,
                    "unknown" if sent else "failure",
                    "cancelled" if isinstance(exc, asyncio.CancelledError) else "upstream_failed",
                    durable,
                )
            if isinstance(exc, (asyncio.CancelledError, GeneratorExit)):
                raise
            raise EgressRequestError(
                "sandbox upstream request failed; no automatic replay"
            ) from None
        finally:
            if acquired and state is not None and rule is not None:
                for key in acquired_keys:
                    state.requests[key] -= 1

    def _response_redactor(self, state, used) -> _StreamingLiteralRedactor | None:
        """Mask echoes of secrets this request actually injected (defense in depth)."""
        literals = set()
        for binding, record in state.credentials:
            if binding.id in used:
                literals |= _credential_literals(binding, record)
        for cred in self._proxy_credentials.get(state.owner, ()):
            if f"proxy-api:{cred['origin']}" in used:
                raw_secret = cred.get("secret", "")
                if (
                    isinstance(raw_secret, str)
                    and len(raw_secret.encode("utf-8")) >= _REDACTION_MIN_BYTES
                ):
                    literals.add(raw_secret.encode("utf-8"))
        return _StreamingLiteralRedactor(literals) if literals else None

    @staticmethod
    def _observe_connect(
        owner,
        admission,
        target: str,
        *,
        scheme: str,
        decision: str,
        reason: str | None = None,
        transport: str = "direct",
        started: float | None = None,
    ) -> None:
        ring = getattr(owner, "egress_events", None)
        if ring is None:
            return
        host = port = None
        try:
            parsed = _url(f"{scheme}://{target}")
            host, port = parsed.host, parsed.port
        except Exception:
            host = target
        ring.record(
            phase=admission.phase,
            transport=transport,
            decision=decision,
            method="CONNECT",
            scheme=scheme,
            host=host,
            port=port,
            path="/",
            reason=reason,
            started=started,
        )

    @staticmethod
    def _observe(
        owner,
        admission,
        request,
        url,
        policy,
        *,
        decision,
        reason=None,
        rule=None,
        status=None,
        started=None,
        injected=False,
        redacted=False,
    ):
        ring = getattr(owner, "egress_events", None)
        if ring is None:
            return
        if reason == "rule_mismatch" and url is not None and policy is not None:
            from .egress_inspector import explain_mismatch

            reason = explain_mismatch(policy, url, request.method)
        ring.record(
            phase=admission.phase,
            transport=request.transport or ("direct" if request.via_proxy else "host_tools"),
            decision=decision,
            method=request.method,
            scheme=getattr(url, "scheme", None),
            host=getattr(url, "host", None),
            port=getattr(url, "port", None),
            path=getattr(url, "path", None),
            rule_id=getattr(rule, "id", None),
            reason=reason,
            http_status=status,
            started=started,
            credential_injected=injected,
            credential_redacted=redacted,
        )

    @staticmethod
    async def _end_event(owner, event, result, reason, durable):
        try:
            await owner.audit.emit(replace(event, result=result, reason=reason), durable=durable)
        except AuditUnavailableError:
            owner.revoke_access("audit_unavailable")

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("sandbox request deadline expired")
        return remaining

    async def _check_guard(self, guard, state, method, url, headers, body, trailers, deadline):
        if guard is None:
            return
        try:
            async with asyncio.timeout(self._remaining(deadline)):
                await guard.check(
                    state.owner,
                    state.access.admission,
                    method=method,
                    url=url.url,
                    headers=headers,
                    body=body,
                    trailers=trailers,
                )
        except (EgressDeniedError, ControlDeniedError):
            raise
        except Exception:
            raise EgressDeniedError("request_guard_denied") from None

    async def _http1_exchange(
        self,
        reader,
        writer,
        method,
        url,
        headers,
        body,
        deadline,
        read_timeout,
        check,
        on_write,
        request_trailers,
    ):
        protocol = h11.Connection(h11.CLIENT, max_incomplete_event_size=_MAX_HEADER_BYTES)
        outgoing = [(name.encode("ascii"), value.encode("latin-1")) for name, value in headers]
        outgoing.append((b"Host", url.authority.encode()))
        outgoing.append(
            (
                b"Connection",
                b"close, TE" if any(name.lower() == "te" for name, _ in headers) else b"close",
            )
        )
        if request_trailers:
            outgoing.extend(
                [
                    (b"Transfer-Encoding", b"chunked"),
                    (b"Trailer", ", ".join(name for name, _ in request_trailers).encode("ascii")),
                ]
            )
        else:
            outgoing.append((b"Content-Length", str(len(body)).encode()))
        await check()
        on_write()
        writer.write(
            protocol.send(
                h11.Request(
                    method=method.encode(), target=url.target.encode("ascii"), headers=outgoing
                )
            )
        )
        if body:
            writer.write(protocol.send(h11.Data(data=body)))
        writer.write(
            protocol.send(
                h11.EndOfMessage(
                    headers=[
                        (name.encode("ascii"), value.encode("latin-1"))
                        for name, value in request_trailers
                    ]
                )
            )
        )
        await asyncio.wait_for(writer.drain(), timeout=self._remaining(deadline))

        async def next_event():
            while True:
                await check()
                event = protocol.next_event()
                if event is not h11.NEED_DATA:
                    return event
                data = await asyncio.wait_for(
                    reader.read(65536), timeout=min(read_timeout, self._remaining(deadline))
                )
                protocol.receive_data(data)

        interim = 0
        while True:
            event = await next_event()
            if isinstance(event, h11.InformationalResponse):
                interim += 1
                if event.status_code == 101 or interim > 4:
                    raise EgressDeniedError("unsupported_http_protocol")
            elif isinstance(event, h11.Response):
                if event.http_version != b"1.1":
                    raise EgressDeniedError("unsupported_http_protocol")
                status = event.status_code
                response_headers = tuple(
                    (name.decode("ascii"), value.decode("latin-1")) for name, value in event.headers
                )
                break
            else:
                raise EgressRequestError("upstream response was incomplete")

        response_trailers = []

        async def chunks():
            while True:
                event = await next_event()
                if isinstance(event, h11.Data):
                    yield bytes(event.data)
                elif isinstance(event, h11.EndOfMessage):
                    response_trailers.extend(
                        (name.decode("ascii"), value.decode("latin-1"))
                        for name, value in event.headers
                    )
                    return
                else:
                    raise EgressRequestError("upstream response was incomplete")

        return status, response_headers, chunks(), response_trailers

    @asynccontextmanager
    async def _exchange(
        self,
        state,
        method,
        url,
        rule,
        address,
        headers,
        body,
        deadline,
        *,
        guard=None,
        trailers=(),
        on_write,
        websocket=None,
        websocket_header_bytes=_MAX_HEADER_BYTES,
        redactor=None,
    ):
        from .http2_client import Http2ExchangeError, exchange_http2
        from .websocket import WebSocketError

        writer = None
        expiration = None
        unbind_guard = None
        protocol_stack = AsyncExitStack()
        try:
            async with asyncio.timeout(
                min(rule.connect_timeout_seconds, self._remaining(deadline))
            ):
                reader, writer = await asyncio.open_connection(
                    host=address,
                    port=url.port,
                    family=socket.AF_INET6 if ":" in address else socket.AF_INET,
                    ssl=(self.websocket_ssl_context if websocket is not None else self.ssl_context)
                    if url.scheme == "https"
                    else None,
                    server_hostname=url.host if url.scheme == "https" else None,
                    limit=_MAX_HEADER_BYTES,
                )
            state.writers.add(writer)

            def close_writer():
                if not writer.is_closing():
                    writer.close()

            if guard is not None:
                unbind_guard = guard.bind_connection(close_writer)
            # A service response may be consumed/closed by a different task than
            # the one that requested its headers. Expire the owned connection,
            # not that original task or an AnyIO cancellation scope.
            expiration = asyncio.get_running_loop().call_later(
                self._remaining(deadline), close_writer
            )
            async with asyncio.timeout(self._remaining(deadline)):
                await self._check_credentials(state)
            await self._check_guard(guard, state, method, url, headers, body, trailers, deadline)
            self._check(state)
            self._remaining(deadline)

            async def check():
                async with asyncio.timeout(self._remaining(deadline)):
                    await self._check_credentials(state)
                    await self._check_guard(
                        guard, state, method, url, headers, body, trailers, deadline
                    )
                self._check(state)
                self._remaining(deadline)

            def writing():
                if guard is not None:
                    guard.mark_sent()
                on_write()

            tls = writer.get_extra_info("ssl_object")
            negotiated = tls.selected_alpn_protocol() if tls is not None else None
            if websocket is not None:
                if negotiated not in {None, "http/1.1"}:
                    raise EgressDeniedError("websocket_upstream_http2_unsupported")
                await websocket.open(
                    reader,
                    writer,
                    deadline=deadline,
                    read_timeout=rule.read_timeout_seconds,
                    check=check,
                    on_write=writing,
                    max_request_bytes=rule.max_request_bytes,
                    max_response_bytes=rule.max_response_bytes,
                    max_header_bytes=min(_MAX_HEADER_BYTES, websocket_header_bytes),
                )
                status, response_headers = websocket.status, websocket.headers
            elif negotiated == "h2":
                if tls.version() not in {"TLSv1.2", "TLSv1.3"}:
                    raise EgressDeniedError("unsupported_http2_tls")
                wire = await protocol_stack.enter_async_context(
                    exchange_http2(
                        reader,
                        writer,
                        method=method,
                        authority=url.authority,
                        target=url.target,
                        headers=tuple(headers),
                        body=body,
                        trailers=trailers,
                        deadline=deadline,
                        read_timeout=rule.read_timeout_seconds,
                        check=check,
                        on_write=writing,
                        max_response_bytes=rule.max_response_bytes,
                        max_header_bytes=_MAX_HEADER_BYTES,
                    )
                )
                status, response_headers, data = wire.status, wire.headers, wire.body
            elif negotiated in {None, "http/1.1"}:
                status, response_headers, data, response_trailers = await self._http1_exchange(
                    reader,
                    writer,
                    method,
                    url,
                    headers,
                    body,
                    deadline,
                    rule.read_timeout_seconds,
                    check,
                    writing,
                    trailers,
                )
            else:
                raise EgressDeniedError("unsupported_http_protocol")
            origin = (url.scheme, url.host, url.port)
            cookies = state.cookies if guard is None else guard.cookie_jars
            if any(name.lower() == "set-cookie" for name, _ in response_headers):
                if origin not in cookies and len(cookies) >= 128:
                    raise EgressDeniedError("cookie_origin_limit")
                jar = cookies.setdefault(origin, httpx.Cookies())
                jar.extract_cookies(
                    httpx.Response(
                        status, headers=response_headers, request=httpx.Request(method, url.url)
                    )
                )
                if len(jar.jar) > 128:
                    cookies.pop(origin, None)
                    raise EgressDeniedError("cookie_count_limit")
            protected = {
                binding.auth.header.lower()
                for binding, _ in state.credentials
                if binding.auth is not None
            }
            protected.update({"authorization", "set-cookie", "content-length", *_HOP_HEADERS})
            if any(
                binding.auth is not None and binding.auth.type == "sigv4"
                for binding, _ in state.credentials
            ):
                protected.add("x-amz-security-token")
            protected.update(
                piece.strip().lower()
                for name, value in response_headers
                if name.lower() == "connection"
                for piece in value.split(",")
            )

            def redacted(items):
                if redactor is None:
                    return tuple(items)
                return tuple(
                    (name, redactor.redact(value.encode("latin-1"))[0].decode("latin-1"))
                    for name, value in items
                )

            def visible(items):
                return redacted(
                    (name, value) for name, value in items if name.lower() not in protected
                )

            if websocket is not None:
                protected.update(
                    {"sec-websocket-accept", "sec-websocket-extensions", "sec-websocket-protocol"}
                )
                websocket.headers = visible(response_headers)
                websocket.credential_redacted = redactor is not None and redactor.redacted
                yield websocket
                return
            is_sse = any(
                name.lower() == "content-type"
                and value.partition(";")[0].strip().lower() == "text/event-stream"
                for name, value in response_headers
            )
            if is_sse and any(
                name.lower() == "content-encoding" and value.strip().lower() != "identity"
                for name, value in response_headers
            ):
                raise EgressDeniedError("sse_content_encoding_unsupported")
            frames = _SSEFrames(self.maximum_sse_frame_bytes) if is_sse else None

            async def chunks():
                async for chunk in data:
                    await check()
                    response.received_bytes += len(chunk)
                    if response.received_bytes > rule.max_response_bytes:
                        raise EgressDeniedError("response_too_large")
                    if frames is not None:
                        frames.feed(chunk)
                    if redactor is not None:
                        chunk, _ = redactor.feed(chunk)
                        response.credential_redacted = redactor.redacted
                        if not chunk:
                            continue
                    yield chunk
                if redactor is not None:
                    tail, _ = redactor.feed(b"", final=True)
                    response.credential_redacted = redactor.redacted
                    if tail:
                        yield tail
                response.trailers = redacted(
                    self.validate_trailers(
                        state.owner,
                        wire.trailers if negotiated == "h2" else response_trailers,
                        response_headers,
                        request=False,
                    )
                )
                response.credential_redacted = redactor is not None and redactor.redacted
                response.complete = True

            response = ManagedStreamResponse(
                status,
                visible(response_headers),
                chunks(),
                is_sse=is_sse,
                deadline=deadline,
                http_version="HTTP/2" if negotiated == "h2" else "HTTP/1.1",
                headers_end_stream=negotiated == "h2" and wire.headers_end_stream,
                credential_redacted=redactor is not None and redactor.redacted,
            )
            try:
                yield response
            finally:
                await response.body.aclose()
        except WebSocketError as exc:
            raise EgressDeniedError(exc.reason) from None
        except Http2ExchangeError as exc:
            if exc.reason in {
                "response_too_large",
                "response_headers_too_large",
                "request_headers_too_large",
                "unsupported_push",
            }:
                raise EgressDeniedError(exc.reason) from None
            raise EgressRequestError(
                "HTTP/2 upstream response was incomplete; no automatic replay"
            ) from None
        finally:
            try:
                await protocol_stack.aclose()
            finally:
                if expiration is not None:
                    expiration.cancel()
                if writer is not None:
                    state.writers.discard(writer)
                    close_writer()
                    if unbind_guard is not None:
                        unbind_guard()
                    try:
                        await asyncio.wait_for(writer.wait_closed(), timeout=1)
                    except (TimeoutError, OSError, ssl.SSLError):
                        writer.transport.abort()

    async def aclose(self) -> None:
        self._closed = True
        self._unsubscribe()
        for owner in tuple(self._states):
            self.revoke(owner)
        if self._credential_watch is not None:
            self._credential_watch.cancel()
            await asyncio.gather(self._credential_watch, return_exceptions=True)
        self._locks.clear()


class HostHttpClient:
    """Trusted host-tool adapter bound to one real workspace owner."""

    def __init__(self, gate: EgressGate, owner: WorkspaceControl):
        self.gate, self.owner = gate, owner

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers=(),
        body: bytes = b"",
        rule_id: str | None = None,
        trailers=(),
    ) -> ManagedResponse:
        return await self.gate.send(
            self.owner,
            RequestIntent(method, url, tuple(headers), body, rule_id, trailers=tuple(trailers)),
        )

    async def get(self, url: str, *, headers=(), rule_id: str | None = None) -> ManagedResponse:
        return await self.request("GET", url, headers=headers, rule_id=rule_id)
