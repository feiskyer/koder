"""Operator-only Vault management; credentials never enter command arguments."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import suppress

from koder_agent.auth.vault import (
    CredentialRecord,
    SecretRef,
    SecretStore,
    UnlockSource,
    VaultError,
)
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned


async def read_secret(prompt_text: str, *, timeout: float = 120) -> bytes:
    from koder_agent.ui.interactions import get_input_port

    port = get_input_port()
    if port is not None:
        async with asyncio.timeout(timeout):
            async with port.session("secret") as lease:
                value = await lease.read(prompt_text)
        if not value:
            raise VaultError("secret input cannot be empty")
        return value.encode("utf-8")
    if not sys.stdin.isatty():
        raise VaultError("non-interactive secret input requires a protected file descriptor")
    from prompt_toolkit import PromptSession
    from prompt_toolkit.application import in_terminal
    from prompt_toolkit.history import DummyHistory

    prompt = PromptSession(
        history=DummyHistory(),
        enable_open_in_editor=False,
        enable_system_prompt=False,
        enable_suspend=False,
    )
    async with in_terminal():
        task = asyncio.create_task(prompt.prompt_async(prompt_text, is_password=True))
        try:
            async with asyncio.timeout(timeout):
                value = await asyncio.shield(task)
        except BaseException:
            task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(task)
            raise
    if not value:
        raise VaultError("secret input cannot be empty")
    return value.encode("utf-8")


async def unlock_vault(store: SecretStore, *, descriptor=None, passphrase=False, creating=False):
    if store.is_unlocked and descriptor is None and not passphrase and not creating:
        return
    if not creating and not store.path.is_file():
        raise VaultError("Vault is not initialized; run koder vault init first")
    if descriptor is not None:
        source = UnlockSource.fd(descriptor)
    elif passphrase:
        value = await read_secret("Vault passphrase: ")
        if creating and value != await read_secret("Confirm Vault passphrase: "):
            raise VaultError("Vault passphrases did not match")
        source = UnlockSource.passphrase(value)
    else:
        source = UnlockSource.keychain()
    await store.unlock(source)


async def _read_credential(descriptor) -> str:
    if descriptor is None:
        value = await read_secret("Credential value: ")
    else:
        source = UnlockSource.fd(descriptor)
        try:
            value = await run_sync_owned(source.material, maximum_bytes=64 * 1024)
        finally:
            source.close()
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        raise VaultError("credential input must be UTF-8 text") from None


async def migrate_provider(store, provider, *, source=None) -> str:
    """Migrate one operator-selected record without echoing credential material."""
    from koder_agent.auth.constants import VAULT_PROVIDERS
    from koder_agent.auth.oauth_vault import ProviderOAuthVault
    from koder_agent.auth.token_storage import get_token_storage

    if provider not in VAULT_PROVIDERS:
        raise ValueError("Unsupported OAuth provider")
    source = source or await run_sync_owned(get_token_storage)
    adapter = ProviderOAuthVault(source, store)
    receipt = await adapter.migrate(provider)
    cleanup = (
        "legacy source cleanup complete"
        if receipt.cleanup_complete
        else "changed legacy sources retained: " + ", ".join(receipt.retained_sources)
    )
    result = f"Migrated provider {receipt.provider}: {receipt.ref.uri} revision={receipt.revision}; {cleanup}."
    if provider == "github_copilot":
        route = await run_sync_owned(adapter._route, provider)
        result += (
            f" Sources: {route.copilot_source.access_token_file}, {route.copilot_source.api_key_file}."
            f" Vault: {route.vault_path}."
        )
    else:
        result += f" Sources: {source._get_token_path(provider)}"
        if source._use_keychain:
            result += f", native Keychain koder-oauth/{provider}"
        result += f". Vault: {store.path.absolute()}."
    return result


def _unique_mcp_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise VaultError(
                "Duplicate MCP configuration key; migration requires unique definitions"
            )
        result[key] = value
    return result


def _mcp_migration_identity(server, *, configs=None):
    from koder_agent.harness.execution_context import get_execution_cwd
    from koder_agent.mcp.oauth import MCPOAuthConfig, MCPOAuthFlow
    from koder_agent.mcp.server_config import MCPServerScope, MCPServerType
    from koder_agent.mcp.server_manager import MCPServerManager

    try:
        if configs is None:
            manager = MCPServerManager()
            cwd = get_execution_cwd()
            # Inspect scopes before the normal precedence merge hides collisions.
            configs = [
                *manager._load_user_servers().values(),
                *manager._load_local_servers(cwd).values(),
            ]
            root = manager.project_boundary(cwd)
            for candidate in manager._project_candidate_paths(cwd):
                if not candidate.exists():
                    continue
                path = manager.validate_project_source_path(candidate, root)
                raw = json.loads(
                    path.read_text(encoding="utf-8"), object_pairs_hook=_unique_mcp_json
                )
                mapping = raw.get("mcpServers", {})
                if not isinstance(mapping, dict):
                    raise ValueError
                if server in mapping:
                    configs.append(
                        manager._config_from_mapping(
                            server,
                            mapping[server],
                            scope=MCPServerScope.PROJECT,
                            source_path=str(path),
                            expand_env=True,
                        )
                    )
    except VaultError:
        raise
    except Exception:
        # Config/parser errors may contain URLs, environment values or client secrets.
        raise VaultError(
            "MCP configuration is invalid or duplicated; migration was not started"
        ) from None
    matches = [config for config in configs if config.name == server]
    if not matches:
        raise VaultError("No configured MCP server has that exact name")
    if len(matches) != 1:
        raise VaultError("Ambiguous MCP server name; remove duplicate definitions before migration")
    config = matches[0]
    if config.transport_type not in {MCPServerType.HTTP, MCPServerType.SSE} or not config.url:
        raise VaultError("MCP OAuth migration requires a configured HTTP or SSE server")
    try:
        oauth = MCPOAuthConfig.from_dict(config.oauth)
        if oauth is None:
            raise VaultError("Selected MCP server has no OAuth configuration")
        # Construction shares legacy v4 identity and environment fallback semantics;
        # no authorization, discovery, refresh or HTTP operation is invoked.
        return MCPOAuthFlow(config.name, config.url, oauth).cache_identity
    except VaultError:
        raise
    except Exception:
        raise VaultError("Selected MCP OAuth configuration is invalid") from None


async def migrate_mcp(store, server, *, configs=None, configuration_source=None) -> str:
    """Migrate one configured cache identity without authorizing a workspace."""
    from koder_agent.mcp.oauth import _token_file
    from koder_agent.mcp.oauth_vault import MCPOAuthVault

    identity = await run_sync_owned(_mcp_migration_identity, server, configs=configs)
    try:
        receipt = await MCPOAuthVault(identity, store).migrate()
    except VaultError:
        raise
    except Exception:
        raise VaultError("Selected MCP OAuth record could not be migrated") from None
    cleanup = (
        "legacy source cleanup complete"
        if receipt.cleanup_complete
        else "changed legacy source retained"
    )
    return (
        f"Migrated MCP server {server}: {receipt.ref.uri} revision={receipt.revision}; {cleanup}."
        + (f" Configuration: {configuration_source}." if configuration_source else "")
        + f" Source cache: {_token_file(identity)}. Vault: {store.path}."
    )


async def handle_vault_subcommand(
    args, *, runtime=None, store=None, source=None, configs=None
) -> int:
    store = store or (runtime.vault if runtime is not None else SecretStore())
    action = args.vault_action
    try:
        if action is None:
            print("Usage: koder vault <init|import|list|remove|migrate-provider|migrate-mcp>")
            return 2
        if action == "init" and store.path.exists():
            raise VaultError("Vault already exists; initialization does not overwrite it")
        configuration_source = None
        if action == "migrate-mcp" and (
            getattr(args, "mcp_plugin", None) is not None
            or getattr(args, "mcp_agent_file", None) is not None
        ):
            from .mcp_sources import load_mcp_migration_config

            selected = await run_sync_owned(
                load_mcp_migration_config,
                args.server,
                plugin=args.mcp_plugin,
                agent_file=args.mcp_agent_file,
            )
            configs = (selected,)
            configuration_source = selected.source_path
        secret_fd = getattr(args, "secret_fd", None)
        unlock_fd = getattr(args, "unlock_fd", None)
        if secret_fd is not None and secret_fd == unlock_fd:
            raise VaultError("credential input and unlocking require separate descriptors")
        await unlock_vault(
            store, descriptor=unlock_fd, passphrase=args.passphrase, creating=action == "init"
        )
        if action == "init":
            print(f"Initialized encrypted Vault: {store.path}")
        elif action == "list":
            records = await store.list()
            for record in records:
                print(f"{record.ref.uri} revision={record.revision}")
            if not records:
                print("Vault contains no credentials.")
        elif action == "import":
            ref = SecretRef.from_uri(args.credential)
            value = await _read_credential(secret_fd)
            await store.put(CredentialRecord(ref, value), expected_revision=args.expected_revision)
            record = await store.get(ref)
            print(f"Imported {ref.uri} revision={record.revision}")
        elif action == "remove":
            ref = SecretRef.from_uri(args.credential)
            record = await store.get(ref)
            revision = (
                args.expected_revision if args.expected_revision is not None else record.revision
            )
            await store.remove(ref, expected_revision=revision)
            print(f"Removed {ref.uri}")
        elif action == "migrate-provider":
            print(await migrate_provider(store, args.provider, source=source))
        elif action == "migrate-mcp":
            print(
                await migrate_mcp(
                    store, args.server, configs=configs, configuration_source=configuration_source
                )
            )
        return 0
    except (VaultError, OSError, ValueError, EOFError, TimeoutError) as error:
        # Exception messages from SecretStore are purpose-built, without input values.
        print(f"Vault operation failed: {error}", file=sys.stderr)
        return 1
    finally:
        await store.lock()


async def vault_session_command(
    runtime, args: list[str], *, sandbox=None, source=None, configs=None
) -> str:
    if len(args) == 2 and args[0] == "migrate-provider":
        return await migrate_provider(runtime.vault, args[1], source=source)
    if len(args) == 2 and args[0] == "migrate-mcp":
        if configs is None and sandbox is not None and sandbox.policy.enhancement is not None:
            return await sandbox.migrate_mcp_oauth(args[1])
        return await migrate_mcp(runtime.vault, args[1], configs=configs)
    if args and args[0] in {"bind-mcp", "rebind-mcp", "mcp-status"}:
        action = args[0]
        if len(args) > 2 or action != "mcp-status" and len(args) != 2:
            return f"Usage: /vault {action} <server>"
        name = args[1] if len(args) == 2 else None
        if action == "mcp-status":
            helper = getattr(sandbox, "_mcp_auth", None) if sandbox is not None else None
            scopes = helper.status() if helper is not None else []
            scopes = [item for item in scopes if name is None or item["server"] == name]
            pending = (
                sorted(
                    {
                        server
                        for owner in sandbox._mcp_owners
                        for server in owner.pending_servers
                        if name is None or server == name
                    }
                )
                if sandbox is not None
                else []
            )
            lines = ["MCP OAuth authorization scopes:"]
            lines.extend(
                f"{item['server']}: {item['credential_ref']}; owner={item['owner_admission']}; "
                f"epoch={item['epoch']}; Vault={item['vault_state']}"
                for item in scopes
            )
            lines.extend(
                f"{server}: authorization required; connection pending" for server in pending
            )
            if not scopes and not pending:
                lines.append("none")
            lines.append(
                "Credential validity is checked at each request; status does not refresh tokens."
            )
            return "\n".join(lines)
        if sandbox is None:
            return "MCP OAuth binding requires a prepared version 1 workspace."
        try:
            options = {"reauthorize": True} if action == "rebind-mcp" else {}
            scope = await sandbox.bind_mcp_oauth(name, **options)
        except (PermissionError, RuntimeError, ConnectionError) as error:
            return f"MCP OAuth binding failed: {error}"
        return (
            f"MCP OAuth bound: {scope['server']} -> {scope['credential_ref']}; "
            f"workspace generation={scope['identity']['generation']}; epoch={scope['epoch']}."
        )
    if args and args[0] in {"bind-provider", "rebind-provider", "provider-status"}:
        from koder_agent.auth.constants import VAULT_PROVIDERS
        from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
        from koder_agent.harness.sandbox.provider_auth import ProviderWorkspaceAuth

        action = args[0]
        if len(args) > 2 or action != "provider-status" and len(args) != 2:
            return f"Usage: /vault {action} <provider>"
        provider = args[1] if len(args) == 2 else None
        if provider is not None and provider not in VAULT_PROVIDERS:
            return "Unsupported OAuth provider."
        helper = getattr(sandbox, "_provider_auth", None) if sandbox is not None else None
        if action == "provider-status":
            scopes = helper.status(provider) if helper is not None else []
            return (
                "Provider OAuth authorization scopes:\n"
                + (
                    "\n".join(
                        f"{item['provider']}: {item['credential_ref']}; owner={item['owner_admission']}; "
                        f"epoch={item['epoch']}; Vault={item['vault_state']}; origins={', '.join(item['origins'])}"
                        for item in scopes
                    )
                    or "none"
                )
                + "\nCredential validity is checked at each request; status does not refresh tokens."
            )
        if sandbox is None:
            return "Provider OAuth binding requires a prepared version 1 workspace."
        if helper is None:
            helper = ProviderWorkspaceAuth(sandbox, source=source)
            sandbox._provider_auth = helper
        try:
            scope = await helper.bind(provider)
        except (OAuthConsumerDeniedError, VaultError) as error:
            return f"Provider OAuth binding failed: {error}"
        return (
            f"Provider OAuth bound: {scope['provider']} -> {scope['credential_ref']}; "
            f"workspace generation={scope['identity']['generation']}; epoch={scope['epoch']}."
        )
    if args == ["lock"]:
        await runtime.vault.lock()
        return "Vault locked; dependent workspace access was revoked."
    if args == ["status"] or not args:
        return "Vault is " + ("unlocked." if runtime.vault.is_unlocked else "locked.")
    if args in (["unlock"], ["unlock", "--passphrase"]):
        await unlock_vault(runtime.vault, passphrase=len(args) == 2)
        return "Vault unlocked for this Koder process."
    if len(args) == 3 and args[:2] == ["unlock", "--fd"]:
        if not args[2].isascii() or not args[2].isdecimal():
            return "Usage: /vault unlock --fd <descriptor>"
        await unlock_vault(runtime.vault, descriptor=int(args[2]))
        return "Vault unlocked for this Koder process."
    return (
        "Usage: /vault [status|lock|unlock [--passphrase|--fd <descriptor>]|"
        "migrate-provider <provider>|migrate-mcp <server>|bind-provider <provider>|rebind-provider <provider>|"
        "provider-status [provider]|bind-mcp <server>|rebind-mcp <server>|mcp-status [server]]"
    )
