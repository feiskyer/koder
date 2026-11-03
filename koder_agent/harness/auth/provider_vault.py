"""Operator login/revoke against the Vault selected by a persistent provider route."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from koder_agent.auth.oauth_vault import OAuthMigrationError, ProviderOAuthVault, _read_route
from koder_agent.auth.vault import SecretStore, VaultError
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

logger = logging.getLogger(__name__)


@asynccontextmanager
async def selected_provider_vault(
    source, provider, *, runtime=None, store=None, unlock_fd=None, passphrase=False
):
    from .vault_commands import unlock_vault

    route = await run_sync_owned(_read_route, source, provider)
    if route is None or route.phase != "active":
        raise OAuthMigrationError("Resume the provider migration before credential changes")
    selected = Path(route.vault_path)
    if store is not None and store.path.absolute() != selected:
        raise VaultError("Provider route selects a different Vault")
    candidate = runtime.vault if runtime is not None else None
    owned = store is None and (candidate is None or candidate.path.absolute() != selected)
    store = store or (SecretStore(selected) if owned else candidate)
    try:
        await unlock_vault(store, descriptor=unlock_fd, passphrase=passphrase)
        yield ProviderOAuthVault(source, store)
    finally:
        if owned:
            await await_owned_task(asyncio.create_task(store.lock()))


async def login_provider(source, provider, acquire, **options):
    """Publish only the still-current, explicit login attempt's result."""
    async with selected_provider_vault(source, provider, **options) as adapter:
        attempt = await adapter.begin_login(provider)
        try:
            tokens = await acquire()
            if tokens is None:
                await await_owned_task(asyncio.create_task(adapter.cancel_login(attempt)))
                return None
            result = await adapter.complete_login(attempt, tokens)
            if result is None:
                raise OAuthMigrationError(
                    "Provider credentials changed during login; result was not stored"
                )
            return result
        except BaseException:
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(asyncio.create_task(adapter.cancel_login(attempt)))
            raise


async def revoke_provider(source, provider, **options):
    async with selected_provider_vault(source, provider, **options) as adapter:
        receipt = await adapter.revoke(provider)
        if receipt.tokens is not None and provider != "github_copilot":
            from koder_agent.auth.providers import get_provider

            try:
                await get_provider(provider).revoke_token(receipt.tokens.refresh_token)
            except Exception as error:
                # The local revision is already gone. Server failure must not
                # restore it or imply that a repeated grant is safe to replay.
                logger.debug("Server revocation failed for %s (%s)", provider, type(error).__name__)
        return receipt
