"""Explicit provider OAuth migration and revision-bound encrypted storage.

Legacy readers only see a durable route marker. Secrets are returned solely by
the async adapter after its caller supplies the configured, unlocked Vault.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from koder_agent.utils.async_tasks import run_sync_owned
from koder_agent.utils.atomic_file import write_text_atomic

from .base import OAuthTokens
from .constants import VAULT_PROVIDERS
from .copilot_cache import (
    CopilotCacheError,
    CopilotCachePaths,
    CopilotCacheSource,
    cleanup_cache,
    read_cache,
    resolve_cache_paths,
    validate_tokens,
)
from .token_storage import TOKEN_LOCK_TIMEOUT_SECONDS, TokenStorage, _decode_keychain_record
from .vault import (
    CredentialRecord,
    SecretRef,
    SecretStore,
    VaultError,
    VaultLockedError,
    VaultRevisionError,
)


class OAuthMigrationError(VaultError):
    """Migration state is incomplete, conflicting or bound to another store."""


@dataclass(frozen=True)
class ProviderVaultRoute:
    version: int
    provider: str
    vault_path: str
    ref: str
    source_digest: str
    phase: str = "pending"
    cleanup_complete: bool = False
    copilot_source: CopilotCacheSource | None = None
    login_nonce: str | None = None


@dataclass(frozen=True)
class LoginAttempt:
    provider: str
    ref: SecretRef
    nonce: str
    expected_revision: int
    route_identity: tuple
    created_pending: bool


@dataclass(frozen=True)
class OAuthRevocationReceipt:
    removed: bool
    cancelled_login: bool
    tokens: OAuthTokens | None = field(default=None, repr=False)

    def __bool__(self):
        return self.removed or self.cancelled_login


@dataclass(frozen=True)
class OAuthVaultSnapshot:
    """A complete revision snapshot for one trusted refresh or logout."""

    provider: str
    record: CredentialRecord = field(repr=False)
    tokens: OAuthTokens = field(repr=False)

    @property
    def refresh_pending(self) -> bool:
        return "oauth_refresh_claim" in self.record.metadata


@dataclass(frozen=True)
class OAuthMigrationReceipt:
    provider: str
    ref: SecretRef
    revision: int
    cleanup_complete: bool
    retained_sources: tuple[str, ...]


def _encoded(tokens: OAuthTokens) -> str:
    if tokens.provider == "github_copilot":
        validate_tokens(tokens)
    return json.dumps(tokens.to_dict(), ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _digest(tokens: OAuthTokens) -> str:
    return hashlib.sha256(_encoded(tokens).encode()).hexdigest()


def _read_route(storage: TokenStorage, provider: str) -> ProviderVaultRoute | None:
    path = storage.vault_route_path(provider)
    if path.is_symlink():
        raise OAuthMigrationError("Refusing a symlink OAuth Vault route")
    try:
        with path.open("rb") as stream:
            content = stream.read(16385)
    except FileNotFoundError:
        return None
    try:
        if len(content) > 16384:
            raise ValueError
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError
        if data.get("copilot_source") is not None:
            data["copilot_source"] = CopilotCacheSource(**data["copilot_source"])
        route = ProviderVaultRoute(**data)
        if (
            type(route.version) is not int
            or route.version != (2 if provider == "github_copilot" else 1)
            or route.provider != provider
            or route.provider not in VAULT_PROVIDERS
            or not Path(route.vault_path).is_absolute()
            or route.phase not in {"pending", "active"}
            or type(route.cleanup_complete) is not bool
            or (route.cleanup_complete and route.phase != "active")
            or not re.fullmatch(r"[0-9a-f]{64}", route.source_digest)
            or ((route.copilot_source is not None) != (route.version == 2))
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
        raise OAuthMigrationError(
            "OAuth Vault route is invalid; legacy fallback is forbidden"
        ) from None


def _write_route(storage: TokenStorage, route: ProviderVaultRoute) -> None:
    path = storage.vault_route_path(route.provider)
    if path.is_symlink():
        raise OAuthMigrationError("Refusing a symlink OAuth Vault route")
    if path.exists():
        os.chmod(path, 0o600)
    data = asdict(route)
    if route.version == 1:
        data.pop("copilot_source")
    if route.login_nonce is None:
        data.pop("login_nonce")
    write_text_atomic(path, json.dumps(data, sort_keys=True))
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@asynccontextmanager
async def _lease(lock: FileLock, timeout: float):
    deadline = asyncio.get_running_loop().time() + timeout
    acquired = False

    def acquire():
        nonlocal acquired
        lock.acquire(timeout=0)
        acquired = True

    try:
        while not acquired:
            try:
                await run_sync_owned(acquire)
            except FileLockTimeout:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise OAuthMigrationError(
                        "OAuth storage is busy; retry after its current operation"
                    ) from None
                await asyncio.sleep(min(0.05, remaining))
        yield
    finally:
        if acquired:
            await run_sync_owned(lock.release)


class ProviderOAuthVault:
    """One selected provider record, with no implicit migration or key unlock."""

    def __init__(self, source: TokenStorage, vault: SecretStore):
        self.source = source
        self.vault = vault

    def _route(self, provider: str, *, active: bool = True) -> ProviderVaultRoute:
        route = _read_route(self.source, provider)
        if route is None:
            raise OAuthMigrationError("OAuth record has no Vault route; migrate it explicitly")
        if route.vault_path != str(self.vault.path.absolute()):
            raise OAuthMigrationError("OAuth record is bound to a different Vault")
        if active and route.phase != "active":
            raise OAuthMigrationError("OAuth migration is pending; resume it before credential use")
        return route

    @asynccontextmanager
    async def _provider_lease(self, provider: str):
        self.source._get_token_path(provider)
        path = self.source.base_dir / f".{provider}.lock"
        if path.is_symlink():
            raise OAuthMigrationError("Refusing a symlink OAuth token lock")
        lock = FileLock(str(path), thread_local=False, mode=0o600)
        async with _lease(lock, TOKEN_LOCK_TIMEOUT_SECONDS):
            yield

    async def load(self, provider: str) -> OAuthVaultSnapshot | None:
        route = await run_sync_owned(self._route, provider)
        try:
            record = await self.vault.get(SecretRef.from_uri(route.ref))
        except VaultRevisionError:
            return None
        return self._snapshot(route, record)

    async def load_exact(self, expected: OAuthVaultSnapshot) -> OAuthVaultSnapshot:
        """Read a proven checkpoint without adopting a newer credential revision."""
        route = await run_sync_owned(self._route, expected.provider)
        if route.ref != expected.record.ref.uri:
            raise VaultRevisionError("OAuth checkpoint route changed")
        record = await self.vault.get(expected.record.ref, expected.record.revision)
        if record != expected.record:
            raise VaultRevisionError("OAuth checkpoint record changed")
        return self._snapshot(route, record)

    def _snapshot(self, route: ProviderVaultRoute, record: CredentialRecord) -> OAuthVaultSnapshot:
        if self._login_pending(route, record):
            raise OAuthMigrationError(
                "Provider login is pending; complete or restart it explicitly"
            )
        metadata = dict(record.metadata)
        claim = metadata.pop("oauth_refresh_claim", None)
        if metadata != self._metadata(route) or (
            claim is not None and not re.fullmatch(r"[0-9a-f]{32}", claim)
        ):
            raise OAuthMigrationError("OAuth Vault credential identity does not match its route")
        try:
            tokens = OAuthTokens.from_dict(json.loads(record.value))
            if tokens.provider != route.provider:
                raise ValueError
            if route.provider == "github_copilot":
                validate_tokens(tokens)
        except (ValueError, TypeError, KeyError):
            raise OAuthMigrationError("OAuth Vault credential is invalid") from None
        return OAuthVaultSnapshot(route.provider, record, tokens)

    @staticmethod
    def _metadata(route: ProviderVaultRoute) -> dict[str, str]:
        metadata = {
            "oauth_kind": "provider",
            "oauth_identity": route.provider,
            "migration_source_digest": route.source_digest,
        }
        if route.copilot_source is not None:
            descriptor = json.dumps(asdict(route.copilot_source), sort_keys=True).encode()
            metadata["migration_sources_digest"] = hashlib.sha256(descriptor).hexdigest()
        return metadata

    def _login_identity(self, route):
        return (
            route.provider,
            route.vault_path,
            route.ref,
            tuple(sorted(self._metadata(route).items())),
        )

    def _login_pending(self, route, record):
        metadata = dict(record.metadata)
        nonce = metadata.pop("oauth_login_claim", None)
        if nonce is None:
            return False
        if (
            not isinstance(nonce, str)
            or not re.fullmatch(r"[0-9a-f]{32}", nonce)
            or record.value != ""
            or metadata != self._metadata(route)
        ):
            raise OAuthMigrationError("Provider login record does not match its route")
        return True

    async def _login_record(self, route):
        try:
            record = await self.vault.get(SecretRef.from_uri(route.ref))
        except VaultRevisionError:
            return None
        if not self._login_pending(route, record):
            self._snapshot(route, record)
        return record

    async def begin_login(self, provider: str) -> LoginAttempt:
        """Reserve an explicit login while keeping an existing credential usable."""
        async with self._provider_lease(provider):
            route = await run_sync_owned(self._route, provider)
            record = await self._login_record(route)
            nonce = uuid.uuid4().hex
            pending = record is None or self._login_pending(route, record)
            if pending:
                record = await self.vault.put_record(
                    CredentialRecord(
                        SecretRef.from_uri(route.ref),
                        "",
                        metadata={**self._metadata(route), "oauth_login_claim": nonce},
                    ),
                    expected_revision=record.revision if record is not None else None,
                )
            await run_sync_owned(_write_route, self.source, replace(route, login_nonce=nonce))
            return LoginAttempt(
                provider, record.ref, nonce, record.revision, self._login_identity(route), pending
            )

    async def complete_login(
        self, attempt: LoginAttempt, tokens: OAuthTokens
    ) -> OAuthVaultSnapshot | None:
        if tokens.provider != attempt.provider:
            raise ValueError("Login token provider mismatch")
        encoded = _encoded(OAuthTokens.from_dict(tokens.to_dict()))
        async with self._provider_lease(attempt.provider):
            route = await run_sync_owned(self._route, attempt.provider)
            if (
                route.login_nonce != attempt.nonce
                or self._login_identity(route) != attempt.route_identity
            ):
                return None
            # Consume the one-shot publication right before CAS. A crash cannot
            # make an already-published result eligible for another completion.
            route = replace(route, login_nonce=None)
            await run_sync_owned(_write_route, self.source, route)
            try:
                record = await self.vault.put_record(
                    CredentialRecord(attempt.ref, encoded, metadata=self._metadata(route)),
                    expected_revision=attempt.expected_revision,
                )
            except VaultRevisionError:
                return None
            return self._snapshot(route, record)

    async def cancel_login(self, attempt: LoginAttempt) -> bool:
        async with self._provider_lease(attempt.provider):
            route = await run_sync_owned(self._route, attempt.provider)
            if (
                route.login_nonce != attempt.nonce
                or self._login_identity(route) != attempt.route_identity
            ):
                return False
            await run_sync_owned(_write_route, self.source, replace(route, login_nonce=None))
            if attempt.created_pending:
                try:
                    record = await self.vault.get(attempt.ref, attempt.expected_revision)
                    if self._login_pending(route, record):
                        await self.vault.remove(attempt.ref, attempt.expected_revision)
                except VaultRevisionError:
                    pass
            return True

    async def revoke(self, provider: str) -> OAuthRevocationReceipt:
        """Cancel pending login and remove exactly the current local revision."""
        async with self._provider_lease(provider):
            route = await run_sync_owned(self._route, provider)
            cancelled = route.login_nonce is not None
            if cancelled:
                route = replace(route, login_nonce=None)
                await run_sync_owned(_write_route, self.source, route)
            record = await self._login_record(route)
            if record is None:
                return OAuthRevocationReceipt(False, cancelled)
            tokens = (
                None if self._login_pending(route, record) else self._snapshot(route, record).tokens
            )
            await self.vault.remove(record.ref, record.revision)
            return OAuthRevocationReceipt(True, cancelled, tokens)

    async def replace(self, previous: OAuthVaultSnapshot, tokens: OAuthTokens) -> bool:
        """Conditionally replace a credential without granting refresh lineage."""
        if tokens.provider != previous.provider:
            raise ValueError("Refresh token provider mismatch")
        route = await run_sync_owned(self._route, previous.provider)
        if route.ref != previous.record.ref.uri:
            return False
        self._snapshot(route, previous.record)
        try:
            await self.vault.put(
                CredentialRecord(
                    previous.record.ref, _encoded(tokens), metadata=self._metadata(route)
                ),
                expected_revision=previous.record.revision,
            )
        except VaultRevisionError:
            return False
        return True

    async def claim_refresh(self, previous: OAuthVaultSnapshot) -> OAuthVaultSnapshot | None:
        """Durably claim a rotating grant before any request can reach its issuer.

        A surviving claim means the response was not committed. Callers must not
        automatically replay it after timeout, cancellation or process recovery.
        """
        if previous.refresh_pending:
            raise OAuthMigrationError(
                "OAuth refresh is unsettled; explicit reauthorization required"
            )
        route = await run_sync_owned(self._route, previous.provider)
        if route.ref != previous.record.ref.uri:
            return None
        self._snapshot(route, previous.record)
        claim = uuid.uuid4().hex
        try:
            record = await self.vault.put_record(
                CredentialRecord(
                    previous.record.ref,
                    previous.record.value,
                    metadata={**self._metadata(route), "oauth_refresh_claim": claim},
                ),
                expected_revision=previous.record.revision,
            )
        except VaultRevisionError:
            return None
        return self._snapshot(route, record)

    async def complete_refresh(
        self, claim: OAuthVaultSnapshot, tokens: OAuthTokens
    ) -> OAuthVaultSnapshot | None:
        """Return the exact successor of a successful rotating grant's claim."""
        if not claim.refresh_pending or tokens.provider != claim.provider:
            raise ValueError("OAuth refresh requires a matching claimed credential")
        route = await run_sync_owned(self._route, claim.provider)
        if route.ref != claim.record.ref.uri:
            return None
        self._snapshot(route, claim.record)
        try:
            record = await self.vault.put_record(
                CredentialRecord(
                    claim.record.ref, _encoded(tokens), metadata=self._metadata(route)
                ),
                expected_revision=claim.record.revision,
            )
        except VaultRevisionError:
            return None
        return self._snapshot(route, record)

    async def cancel_refresh(self, claim: OAuthVaultSnapshot) -> OAuthVaultSnapshot | None:
        """Return the exact CAS receipt for a grant proven not to have been sent."""
        if not claim.refresh_pending:
            raise ValueError("OAuth cancellation requires a claimed credential")
        route = await run_sync_owned(self._route, claim.provider)
        if route.ref != claim.record.ref.uri:
            return None
        self._snapshot(route, claim.record)
        try:
            record = await self.vault.put_record(
                CredentialRecord(
                    claim.record.ref, claim.record.value, metadata=self._metadata(route)
                ),
                expected_revision=claim.record.revision,
            )
        except VaultRevisionError:
            return None
        return self._snapshot(route, record)

    async def remove(self, previous: OAuthVaultSnapshot) -> bool:
        """Revoke a revision without removing the durable no-fallback route."""
        route = await run_sync_owned(self._route, previous.provider)
        if route.ref != previous.record.ref.uri:
            return False
        self._snapshot(route, previous.record)
        try:
            await self.vault.remove(previous.record.ref, previous.record.revision)
        except VaultRevisionError:
            return False
        return True

    async def migrate(self, provider: str) -> OAuthMigrationReceipt:
        """Resume one explicitly selected migration; never scan credential stores."""
        if provider not in VAULT_PROVIDERS:
            raise ValueError("Unsupported OAuth provider")
        if not self.vault.is_unlocked:
            raise VaultLockedError("Unlock the selected Vault before OAuth migration")
        # Finish an existing rotating grant before freezing its input. Ordinary
        # logout/storage mutations retain their separate short provider lock.
        refresh = await run_sync_owned(self.source.refresh_lock, provider)
        async with _lease(refresh, 30):
            if provider == "github_copilot":
                from .copilot_native import wait_native_idle

                # Native work may still need its publication lock to finish.
                # Drain it before taking either short storage lock.
                await wait_native_idle(self.source)
            else:
                from .legacy_session import revoke_legacy_uses
                from .provider_leases import wait_provider_legacy_idle

                async with self._provider_lease(provider):
                    route = await run_sync_owned(_read_route, self.source, provider)
                    await self._prepare_migration(provider, route, None)
                # Route publication blocks new uses. Existing consumers must be
                # able to finish storage work without our short provider lock.
                revoke_legacy_uses(self.source, provider)
                await wait_provider_legacy_idle(self.source, provider)
            async with self._provider_lease(provider):
                route = await run_sync_owned(_read_route, self.source, provider)
                async with self._copilot_source_lease(provider, route) as paths:
                    return await self._migrate_locked(provider, route, paths)

    @asynccontextmanager
    async def _copilot_source_lease(self, provider, route):
        if provider != "github_copilot":
            yield None
            return
        paths = await run_sync_owned(resolve_cache_paths)
        if route is not None and paths != route.copilot_source.paths:
            raise OAuthMigrationError("Copilot cache source changed; preserved its Vault route")
        if paths.lock_path.is_symlink():
            raise OAuthMigrationError("Refusing a symbolic-link Copilot publication lock")
        if not paths.token_dir.is_dir():
            if (
                route is not None
                and route.phase == "active"
                and all(
                    not path.exists() and not path.is_symlink()
                    for path in (paths.access_token_file, paths.api_key_file)
                )
            ):
                yield paths
                return
            raise OAuthMigrationError("Selected Copilot cache directory does not exist")
        lock = FileLock(str(paths.lock_path), thread_local=False, mode=0o600)
        async with _lease(lock, TOKEN_LOCK_TIMEOUT_SECONDS):
            yield paths

    async def _migration_tokens(self, provider, paths):
        if paths is not None:
            try:
                return await run_sync_owned(read_cache, paths)
            except (CopilotCacheError, FileNotFoundError) as error:
                raise OAuthMigrationError("No valid Copilot source pair to migrate") from error
        return await run_sync_owned(self.source._load_legacy, provider, strict=True), None

    async def _prepare_migration(
        self, provider: str, route: ProviderVaultRoute | None, paths: CopilotCachePaths | None
    ) -> ProviderVaultRoute:
        if route is None:
            tokens, copilot_source = await self._migration_tokens(provider, paths)
            if tokens is None:
                raise OAuthMigrationError("No valid OAuth source record to migrate")
            route = ProviderVaultRoute(
                2 if copilot_source is not None else 1,
                provider,
                str(self.vault.path.absolute()),
                SecretRef(f"oauth/provider/{provider}/{uuid.uuid4().hex}").uri,
                _digest(tokens),
                copilot_source=copilot_source,
            )
            await run_sync_owned(_write_route, self.source, route)
        return await run_sync_owned(self._route, provider, active=False)

    async def _migrate_locked(
        self, provider: str, route: ProviderVaultRoute | None, paths: CopilotCachePaths | None
    ) -> OAuthMigrationReceipt:
        route = await self._prepare_migration(provider, route, paths)
        if route.phase == "pending":
            tokens, copilot_source = await self._migration_tokens(provider, paths)
            if (
                tokens is None
                or _digest(tokens) != route.source_digest
                or copilot_source != route.copilot_source
            ):
                raise OAuthMigrationError(
                    "OAuth source changed during migration; preserved both stores"
                )
            ref = SecretRef.from_uri(route.ref)
            try:
                record = await self.vault.get(ref)
            except VaultRevisionError:
                await self.vault.put(
                    CredentialRecord(ref, _encoded(tokens), metadata=self._metadata(route))
                )
                record = await self.vault.get(ref)
            if record.value != _encoded(tokens) or record.metadata != self._metadata(route):
                raise OAuthMigrationError("OAuth migration destination does not match its source")
            route = replace(route, phase="active")
            await run_sync_owned(_write_route, self.source, route)
        record = await self.vault.get(SecretRef.from_uri(route.ref))
        self._snapshot(route, record)
        retained = ()
        if not route.cleanup_complete:
            retained = await run_sync_owned(self._cleanup_legacy, route)
            if not retained:
                route = replace(route, cleanup_complete=True)
                await run_sync_owned(_write_route, self.source, route)
        return OAuthMigrationReceipt(
            provider, record.ref, record.revision, route.cleanup_complete, retained
        )

    def _cleanup_legacy(self, route: ProviderVaultRoute) -> tuple[str, ...]:
        """Delete each current legacy record only when its content still matches."""
        if route.copilot_source is not None:
            return cleanup_cache(route.copilot_source)
        retained = []
        path = self.source._get_token_path(route.provider)
        if path.exists():
            try:
                tokens = OAuthTokens.from_dict(json.loads(path.read_text(encoding="utf-8")))
                matches = (
                    tokens.provider == route.provider and _digest(tokens) == route.source_digest
                )
            except (ValueError, TypeError, KeyError):
                matches = False
            if matches:
                path.unlink()
            else:
                retained.append("file")
        if self.source._use_keychain:
            value = self.source._secure_storage.retrieve_checked("koder-oauth", route.provider)
            if value is not None:
                try:
                    tokens = OAuthTokens.from_dict(_decode_keychain_record(value))
                    matches = (
                        tokens.provider == route.provider and _digest(tokens) == route.source_digest
                    )
                except (ValueError, TypeError, KeyError):
                    matches = False
                if matches:
                    self.source._secure_storage.delete_checked("koder-oauth", route.provider)
                else:
                    retained.append("keychain")
        return tuple(retained)
