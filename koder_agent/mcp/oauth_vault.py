"""Explicit, recoverable MCP OAuth cache migration and SDK token storage.

The complete endpoint-bound cache record remains encrypted, including issuer,
resource and dynamic-client metadata. Callers supply an already unlocked Vault;
this module neither discovers accounts nor unlocks platform credentials.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from mcp.client.auth import TokenStorage
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import ValidationError

from koder_agent.auth.vault import (
    CredentialRecord,
    SecretRef,
    SecretStore,
    VaultError,
    VaultLockedError,
    VaultRevisionError,
)
from koder_agent.utils.async_tasks import run_sync_owned

from .oauth import (
    _SERVER_BINDING_KEY,
    _VAULT_ROUTE_NAME,
    OAuthCacheIdentity,
    _locked_refresh_grant,
    _locked_token_store,
    _normalize_cache_url,
    _OAuthServerBinding,
    _token_record_digest,
    _TokenStore,
    _validate_oauth_url,
    _validate_opened_named_file,
)


class MCPOAuthMigrationError(VaultError):
    """The selected cache has incomplete or conflicting migration state."""


@dataclass(frozen=True)
class MCPVaultRoute:
    version: int
    identity: str
    vault_path: str
    ref: str
    source_digest: str
    phase: str = "pending"
    cleanup_complete: bool = False
    login_nonce: str | None = None


@dataclass(frozen=True)
class MCPLoginAttempt:
    identity: str
    ref: SecretRef
    nonce: str
    expected_revision: int
    route_identity: tuple
    created_pending: bool


@dataclass(frozen=True)
class MCPOAuthSnapshot:
    identity: str
    record: CredentialRecord = field(repr=False)
    tokens: dict[str, Any] = field(repr=False)

    @property
    def refresh_pending(self) -> bool:
        return "oauth_refresh_claim" in self.record.metadata


@dataclass(frozen=True)
class MCPOAuthMigrationReceipt:
    identity: str
    ref: SecretRef
    revision: int
    cleanup_complete: bool
    retained_sources: tuple[str, ...]


def _encoded(tokens: dict[str, Any]) -> str:
    return json.dumps(tokens, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _validate_tokens(tokens: Any) -> dict[str, Any]:
    try:
        if not isinstance(tokens, dict):
            raise ValueError
        binding = _OAuthServerBinding(**tokens[_SERVER_BINDING_KEY])
        for key, value in binding.as_dict().items():
            if key == "registration_endpoint" and value is None:
                continue
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError
        if not tokens.get("access_token") and not tokens.get("client_id"):
            raise ValueError
        if tokens.get("access_token"):
            # Expiry is projected conservatively at the SDK boundary. Preserve
            # incomplete legacy metadata without granting indefinite validity.
            OAuthToken.model_validate({**tokens, "expires_in": None})
        expiry = tokens.get("expires_at")
        if expiry is not None and (
            isinstance(expiry, bool)
            or not isinstance(expiry, (int, float))
            or not math.isfinite(expiry)
        ):
            raise ValueError
        return tokens
    except (KeyError, TypeError, ValueError, RuntimeError):
        raise MCPOAuthMigrationError("MCP OAuth credential or issuer binding is invalid") from None


def _remaining_seconds(tokens: dict[str, Any]) -> int:
    expiry = tokens.get("expires_at")
    try:
        if expiry is None:
            obtained_at, duration = tokens.get("obtained_at"), tokens.get("expires_in")
            if type(obtained_at) not in {int, float} or type(duration) not in {int, float}:
                return 0
            # Legacy authorization and refresh store a timestamp plus duration.
            # Keep MCPOAuthFlow's 30-second early-refresh window on those records.
            expiry = float(obtained_at) + float(duration) - 30
        remaining = float(expiry) - time.time()
        return max(0, int(remaining)) if math.isfinite(remaining) else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def _read_route(store: _TokenStore) -> MCPVaultRoute | None:
    try:
        info = store._validate_named_file(_VAULT_ROUTE_NAME, label="Vault route")
    except FileNotFoundError:
        return None
    descriptor = store._open_named_readonly(_VAULT_ROUTE_NAME)
    with os.fdopen(descriptor, "rb") as stream:
        _validate_opened_named_file(
            os.fstat(stream.fileno()),
            info,
            label="Vault route",
            enforce_mode=store.capabilities.enforce_posix_modes,
        )
        content = stream.read(16385)
    try:
        route = MCPVaultRoute(**json.loads(content))
        if (
            len(content) > 16384
            or type(route.version) is not int
            or route.version != 1
            or route.identity != store.identity.cache_key()
            or not isinstance(route.vault_path, str)
            or not Path(route.vault_path).is_absolute()
            or route.phase not in {"pending", "active"}
            or type(route.cleanup_complete) is not bool
            or (route.cleanup_complete and route.phase != "active")
            or not isinstance(route.source_digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", route.source_digest)
            or (
                route.login_nonce is not None
                and (
                    route.phase != "active"
                    or not isinstance(route.login_nonce, str)
                    or not re.fullmatch(r"[0-9a-f]{32}", route.login_nonce)
                )
            )
        ):
            raise ValueError
        SecretRef.from_uri(route.ref)
        return route
    except (ValueError, TypeError, KeyError):
        raise MCPOAuthMigrationError(
            "MCP OAuth Vault route is invalid; fallback is forbidden"
        ) from None


def _write_route(store: _TokenStore, route: MCPVaultRoute) -> None:
    """Publish under the same trusted directory descriptor and token lock."""
    temporary = f".vault-route-{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    if store.parent_fd is not None:
        descriptor = os.open(
            temporary, flags | store.capabilities.nofollow_flag, 0o600, dir_fd=store.parent_fd
        )
    else:
        store._validate_non_posix_parent()
        descriptor = os.open(store.parent_path / temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            data = asdict(route)
            if route.login_nonce is None:
                data.pop("login_nonce")
            stream.write(json.dumps(data, sort_keys=True).encode())
            stream.flush()
            os.fsync(stream.fileno())
        if store.parent_fd is not None:
            os.replace(
                temporary, _VAULT_ROUTE_NAME, src_dir_fd=store.parent_fd, dst_dir_fd=store.parent_fd
            )
            os.fsync(store.parent_fd)
        else:
            store._validate_non_posix_parent()
            os.replace(store.parent_path / temporary, store.parent_path / _VAULT_ROUTE_NAME)
            store._validate_non_posix_parent()
    finally:
        try:
            store._unlink_name(temporary)
        except FileNotFoundError:
            pass


class MCPOAuthVault:
    """One explicitly selected server/cache identity and one encrypted store."""

    def __init__(self, identity: OAuthCacheIdentity, vault: SecretStore):
        self.identity = identity
        self.vault = vault

    def _route(self, *, active: bool = True) -> MCPVaultRoute:
        with _locked_token_store(self.identity, create=False) as store:
            route = _read_route(store) if store is not None else None
        return self._validate_route(route, active=active)

    def _validate_route(self, route, *, active=True) -> MCPVaultRoute:
        if route is None:
            raise MCPOAuthMigrationError("Migrate the selected MCP OAuth record explicitly first")
        if route.vault_path != str(self.vault.path.absolute()):
            raise MCPOAuthMigrationError("MCP OAuth record is bound to a different Vault")
        if active and route.phase != "active":
            raise MCPOAuthMigrationError("MCP OAuth migration is pending; resume it before use")
        return route

    @staticmethod
    def _metadata(route: MCPVaultRoute) -> dict[str, str]:
        return {
            "oauth_kind": "mcp",
            "oauth_identity": route.identity,
            "migration_source_digest": route.source_digest,
        }

    def _snapshot(self, route, record) -> MCPOAuthSnapshot:
        if self._login_pending(route, record):
            raise MCPOAuthMigrationError(
                "MCP OAuth login is pending; complete or restart it explicitly"
            )
        if record.ref.uri != route.ref or any(
            record.metadata.get(key) != value for key, value in self._metadata(route).items()
        ):
            raise MCPOAuthMigrationError("MCP OAuth credential identity does not match its route")
        if "oauth_refresh_claim" in record.metadata and not re.fullmatch(
            r"[0-9a-f]{32}", record.metadata["oauth_refresh_claim"]
        ):
            raise MCPOAuthMigrationError("MCP OAuth refresh claim is invalid")
        try:
            tokens = json.loads(record.value)
        except (ValueError, TypeError):
            raise MCPOAuthMigrationError("MCP OAuth Vault credential is invalid") from None
        return MCPOAuthSnapshot(route.identity, record, _validate_tokens(tokens))

    async def load(self) -> MCPOAuthSnapshot:
        route = await run_sync_owned(self._route)
        record = await self.vault.get(SecretRef.from_uri(route.ref))
        return self._snapshot(route, record)

    @staticmethod
    def _login_identity(route: MCPVaultRoute) -> tuple:
        return (
            route.version,
            route.identity,
            route.vault_path,
            route.ref,
            route.source_digest,
            route.phase,
            route.cleanup_complete,
        )

    def _login_pending(self, route: MCPVaultRoute, record: CredentialRecord) -> bool:
        metadata = dict(record.metadata)
        nonce = metadata.pop("oauth_login_claim", None)
        if nonce is None:
            return False
        if (
            not isinstance(nonce, str)
            or not re.fullmatch(r"[0-9a-f]{32}", nonce)
            or record.ref.uri != route.ref
            or record.value != ""
            or metadata != self._metadata(route)
        ):
            raise MCPOAuthMigrationError("MCP OAuth login record does not match its route")
        return True

    async def begin_login(self) -> MCPLoginAttempt:
        """Reserve explicit authorization without replacing a usable credential.

        Only an absent credential receives a typed placeholder. Its positive
        revision keeps a late login from recreating a generically deleted record.
        Authorization network work happens after this short transaction returns.
        """
        async with _locked_refresh_grant(self.identity):
            route = await run_sync_owned(self._route)
            try:
                record = await self.vault.get(SecretRef.from_uri(route.ref))
            except VaultRevisionError:
                record = None
            pending = record is None or self._login_pending(route, record)
            if record is not None and not pending:
                self._snapshot(route, record)
            nonce = uuid.uuid4().hex
            if pending:
                record = await self.vault.put_record(
                    CredentialRecord(
                        SecretRef.from_uri(route.ref),
                        "",
                        metadata={**self._metadata(route), "oauth_login_claim": nonce},
                    ),
                    expected_revision=record.revision if record is not None else None,
                )
            await run_sync_owned(self._publish, route, replace(route, login_nonce=nonce))
            return MCPLoginAttempt(
                route.identity,
                record.ref,
                nonce,
                record.revision,
                self._login_identity(route),
                pending,
            )

    async def complete_login(
        self, attempt: MCPLoginAttempt, tokens: dict[str, Any]
    ) -> MCPOAuthSnapshot | None:
        """Publish one complete bound authorization onto its reserved revision."""
        if not isinstance(tokens, dict) or not tokens.get("access_token"):
            raise MCPOAuthMigrationError("MCP OAuth login response is incomplete")
        try:
            encoded = _encoded(tokens)
            candidate = _validate_tokens(json.loads(encoded))
            OAuthToken.model_validate(candidate)
            candidate_record = CredentialRecord(attempt.ref, encoded)
        except (TypeError, ValueError):
            raise MCPOAuthMigrationError("MCP OAuth login response is invalid") from None
        async with _locked_refresh_grant(self.identity):
            route = await run_sync_owned(self._route)
            if (
                route.login_nonce != attempt.nonce
                or self._login_identity(route) != attempt.route_identity
            ):
                return None
            candidate_record = replace(candidate_record, metadata=self._metadata(route))
            # Consume publication before CAS: interrupted/uncertain writes must
            # never make the same authorization result eligible for replay.
            completed = replace(route, login_nonce=None)
            await run_sync_owned(self._publish, route, completed)
            try:
                record = await self.vault.put_record(
                    candidate_record,
                    expected_revision=attempt.expected_revision,
                )
            except VaultRevisionError:
                return None
            return self._snapshot(completed, record)

    async def cancel_login(self, attempt: MCPLoginAttempt) -> bool:
        """Cancel this nonce, removing only its exact empty placeholder."""
        async with _locked_refresh_grant(self.identity):
            route = await run_sync_owned(self._route)
            if (
                route.login_nonce != attempt.nonce
                or self._login_identity(route) != attempt.route_identity
            ):
                return False
            await run_sync_owned(self._publish, route, replace(route, login_nonce=None))
            if attempt.created_pending:
                try:
                    record = await self.vault.get(attempt.ref, attempt.expected_revision)
                    if (
                        self._login_pending(route, record)
                        and record.metadata["oauth_login_claim"] == attempt.nonce
                    ):
                        await self.vault.remove(attempt.ref, attempt.expected_revision)
                except VaultRevisionError:
                    pass
            return True

    async def _selected(self, previous: MCPOAuthSnapshot) -> tuple[MCPVaultRoute, MCPOAuthSnapshot]:
        route = await run_sync_owned(self._route)
        if route.identity != previous.identity or route.ref != previous.record.ref.uri:
            raise VaultRevisionError("MCP OAuth credential route changed")
        record = await self.vault.get(previous.record.ref, previous.record.revision)
        if record != previous.record:
            raise VaultRevisionError("MCP OAuth credential snapshot changed")
        return route, self._snapshot(route, record)

    @staticmethod
    def _require_settled(snapshot: MCPOAuthSnapshot) -> None:
        if snapshot.refresh_pending:
            raise MCPOAuthMigrationError(
                "MCP OAuth refresh is unsettled; explicit reauthorization required"
            )

    async def replace(self, previous: MCPOAuthSnapshot, tokens: dict[str, Any]) -> MCPOAuthSnapshot:
        route, previous = await self._selected(previous)
        self._require_settled(previous)
        _validate_tokens(tokens)
        if tokens[_SERVER_BINDING_KEY] != previous.tokens[_SERVER_BINDING_KEY]:
            raise MCPOAuthMigrationError(
                "MCP OAuth issuer binding changed; reauthorization required"
            )
        record = await self.vault.put_record(
            CredentialRecord(
                previous.record.ref, _encoded(tokens), metadata=previous.record.metadata
            ),
            expected_revision=previous.record.revision,
        )
        return self._snapshot(route, record)

    async def claim_refresh(self, previous: MCPOAuthSnapshot) -> MCPOAuthSnapshot:
        """Persist one rotating-grant claim before the consumer can send it.

        A claim surviving restart, cancellation or an uncertain response remains
        pending. Loading it never grants permission to replay the refresh.
        """
        route, previous = await self._selected(previous)
        self._require_settled(previous)
        if not previous.tokens.get("refresh_token"):
            raise MCPOAuthMigrationError("MCP OAuth credential has no refresh token")
        record = await self.vault.put_record(
            CredentialRecord(
                previous.record.ref,
                previous.record.value,
                metadata={**previous.record.metadata, "oauth_refresh_claim": uuid.uuid4().hex},
            ),
            expected_revision=previous.record.revision,
        )
        return self._snapshot(route, record)

    async def complete_refresh(
        self, claim: MCPOAuthSnapshot, tokens: dict[str, Any]
    ) -> MCPOAuthSnapshot:
        """Commit a response only onto its exact, still-current claim revision.

        The consumer supplies token response fields and any computed expiry.
        Issuer, resource and client identity stay fixed; unrelated cache and
        credential metadata survive the refresh unchanged.
        """
        route, claim = await self._selected(claim)
        if not claim.refresh_pending:
            raise MCPOAuthMigrationError("MCP OAuth refresh requires a claimed credential")
        if not isinstance(tokens, dict) or not tokens.get("access_token"):
            raise MCPOAuthMigrationError("MCP OAuth refresh response is invalid")
        for key in (
            _SERVER_BINDING_KEY,
            "client_id",
            "client_secret",
            "redirect_uri",
            "resource",
            "_sdk_client_info",
        ):
            if key in tokens and tokens[key] != claim.tokens.get(key):
                raise MCPOAuthMigrationError(
                    "MCP OAuth issuer or client identity changed; reauthorization required"
                )
        data = dict(claim.tokens)
        for key in ("expires_at", "expires_in", "obtained_at"):
            data.pop(key, None)
        for key in (
            "access_token",
            "refresh_token",
            "token_type",
            "scope",
            "id_token",
            "expires_at",
            "expires_in",
            "obtained_at",
        ):
            if key in tokens:
                data[key] = tokens[key]
        _validate_tokens(data)
        metadata = dict(claim.record.metadata)
        del metadata["oauth_refresh_claim"]
        record = await self.vault.put_record(
            CredentialRecord(claim.record.ref, _encoded(data), metadata=metadata),
            expected_revision=claim.record.revision,
        )
        return self._snapshot(route, record)

    async def cancel_refresh(self, claim: MCPOAuthSnapshot) -> MCPOAuthSnapshot:
        """Release a claim only when a trusted consumer proves no request was written.

        This is not timeout/error recovery: once writing may have started, an
        unknown outcome must remain pending until explicit reauthorization.
        The caller owns that transport proof; this storage API cannot infer it.
        """
        route, claim = await self._selected(claim)
        if not claim.refresh_pending:
            raise MCPOAuthMigrationError("MCP OAuth refresh requires a claimed credential")
        metadata = dict(claim.record.metadata)
        del metadata["oauth_refresh_claim"]
        record = await self.vault.put_record(
            CredentialRecord(claim.record.ref, claim.record.value, metadata=metadata),
            expected_revision=claim.record.revision,
        )
        return self._snapshot(route, record)

    async def remove(self, previous: MCPOAuthSnapshot) -> None:
        route = await run_sync_owned(self._route)
        if route.identity != previous.identity or route.ref != previous.record.ref.uri:
            raise VaultRevisionError("MCP OAuth credential route changed")
        await self.vault.remove(previous.record.ref, previous.record.revision)

    def _prepare(self) -> tuple[MCPVaultRoute, dict[str, Any] | None]:
        with _locked_token_store(self.identity, create=False) as store:
            if store is None:
                raise MCPOAuthMigrationError("No selected MCP OAuth source record to migrate")
            route = _read_route(store)
            if route is None:
                tokens = _validate_tokens(store.load())
                route = MCPVaultRoute(
                    1,
                    self.identity.cache_key(),
                    str(self.vault.path.absolute()),
                    SecretRef(f"oauth/mcp/{self.identity.cache_key()}/{uuid.uuid4().hex}").uri,
                    _token_record_digest(tokens),
                )
                _write_route(store, route)
            self._validate_route(route, active=False)
            tokens = store.load() if route.phase == "pending" else None
            if route.phase == "pending" and (
                tokens is None or _token_record_digest(tokens) != route.source_digest
            ):
                raise MCPOAuthMigrationError("MCP OAuth source changed; both stores preserved")
            return route, tokens

    def _publish(self, previous, route) -> None:
        with _locked_token_store(self.identity, create=False) as store:
            if store is None or _read_route(store) != previous:
                raise MCPOAuthMigrationError("MCP OAuth migration route changed")
            _write_route(store, route)

    def _cleanup(self, route) -> tuple[str, ...]:
        with _locked_token_store(self.identity, create=False) as store:
            if store is None or _read_route(store) != route:
                raise MCPOAuthMigrationError("MCP OAuth migration route changed")
            try:
                tokens = store.load()
            except (OSError, ValueError):
                return ("cache",)
            if tokens is not None:
                if _token_record_digest(tokens) != route.source_digest:
                    return ("cache",)
                store.clear()
            return ()

    async def migrate(self) -> MCPOAuthMigrationReceipt:
        from .legacy_consumers import revoke_legacy_uses
        from .oauth_leases import wait_legacy_mcp_idle

        if not self.vault.is_unlocked:
            raise VaultLockedError("Unlock the selected Vault before MCP OAuth migration")
        async with _locked_refresh_grant(self.identity):
            route, tokens = await run_sync_owned(self._prepare)
            revoke_legacy_uses(self.identity)
            await wait_legacy_mcp_idle(self.identity)
            ref = SecretRef.from_uri(route.ref)
            if route.phase == "pending":
                try:
                    record = await self.vault.get(ref)
                except VaultRevisionError:
                    await self.vault.put(
                        CredentialRecord(ref, _encoded(tokens), metadata=self._metadata(route))
                    )
                    record = await self.vault.get(ref)
                if record.value != _encoded(tokens) or record.metadata != self._metadata(route):
                    raise MCPOAuthMigrationError(
                        "MCP OAuth destination failed read-back verification"
                    )
                active = replace(route, phase="active")
                await run_sync_owned(self._publish, route, active)
                route = active
            record = await self.vault.get(ref)
            self._snapshot(route, record)
            retained = ()
            if not route.cleanup_complete:
                retained = await run_sync_owned(self._cleanup, route)
                if not retained:
                    complete = replace(route, cleanup_complete=True)
                    await run_sync_owned(self._publish, route, complete)
                    route = complete
            return MCPOAuthMigrationReceipt(
                route.identity, ref, record.revision, route.cleanup_complete, retained
            )


class MCPVaultTokenStorage(TokenStorage):
    """SDK adapter pinned to the revision first read by this flow.

    A late refresh cannot rebase itself onto a logout, replacement or recreated
    record. Instantiate a new adapter for a new authorized SDK flow.

    Client-info projection requires the authorization-server URL from the
    caller's fresh, managed discovery. The legacy cache stores only URL hashes;
    matching that hash verifies identity, not that discovery itself occurred.
    """

    def __init__(self, storage: MCPOAuthVault, *, discovered_issuer: str | None = None):
        self.storage = storage
        self._discovered_issuer = discovered_issuer
        self._current: MCPOAuthSnapshot | None = None
        self._lock = asyncio.Lock()

    @staticmethod
    def _verified_issuer(value: str | None, tokens: dict[str, Any]) -> str:
        if value is None:
            raise MCPOAuthMigrationError(
                "MCP OAuth SDK client info requires a freshly discovered issuer"
            )
        try:
            issuer = str(_validate_oauth_url(value, "issuer"))
            fingerprint = _normalize_cache_url(issuer).transport_fingerprint
        except (ValueError, RuntimeError):
            raise MCPOAuthMigrationError("MCP OAuth discovered issuer URL is invalid") from None
        if fingerprint != tokens[_SERVER_BINDING_KEY]["authorization_server"]:
            raise MCPOAuthMigrationError("MCP OAuth discovered issuer does not match its binding")
        return issuer

    async def _load(self) -> MCPOAuthSnapshot:
        if self._current is None:
            self._current = await self.storage.load()
        else:
            await self.storage.vault.check_revisions(
                ((self._current.record.ref, self._current.record.revision),)
            )
        self.storage._require_settled(self._current)
        return self._current

    async def get_tokens(self) -> OAuthToken | None:
        async with self._lock:
            data = dict((await self._load()).tokens)
            if not data.get("access_token"):
                return None
            data["expires_in"] = _remaining_seconds(data)
            return OAuthToken.model_validate(data)

    async def set_tokens(self, tokens: OAuthToken) -> None:
        async with self._lock:
            previous = await self._load()
            data = {**previous.tokens, **tokens.model_dump(mode="json", exclude_none=True)}
            data.pop("expires_at", None)
            data.pop("expires_in", None)
            if tokens.expires_in is not None:
                data["expires_in"] = tokens.expires_in
                data["expires_at"] = time.time() + tokens.expires_in
            self._current = await self.storage.replace(previous, data)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        async with self._lock:
            data = (await self._load()).tokens
            if not data.get("client_id"):
                return None
            issuer = self._verified_issuer(self._discovered_issuer, data)
            try:
                client = dict(data.get("_sdk_client_info") or {})
                client.update(
                    client_id=data["client_id"],
                    client_secret=data.get("client_secret"),
                    issuer=issuer,
                )
                if data.get("redirect_uri") and "redirect_uris" not in client:
                    client["redirect_uris"] = [data["redirect_uri"]]
                return OAuthClientInformationFull.model_validate(client)
            except (ValidationError, ValueError, TypeError):
                raise MCPOAuthMigrationError("MCP OAuth DCR credential is invalid") from None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        async with self._lock:
            previous = await self._load()
            self._verified_issuer(client_info.issuer, previous.tokens)
            if previous.tokens.get("client_id") not in {None, client_info.client_id}:
                raise MCPOAuthMigrationError(
                    "MCP OAuth DCR client changed; reauthorization required"
                )
            data = {
                **previous.tokens,
                "client_id": client_info.client_id,
                "client_secret": client_info.client_secret,
                "_sdk_client_info": client_info.model_dump(mode="json"),
            }
            self._current = await self.storage.replace(previous, data)
