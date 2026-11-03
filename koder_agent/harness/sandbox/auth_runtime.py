"""Own credential transitions for one controlled workspace operation."""

from __future__ import annotations

import asyncio

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .control import Phase
from .sessions import SandboxSessionError


class AuthTransitionBatch:
    def __init__(self, runtimes, kind):
        self.runtimes = tuple(runtimes)
        self.kind = kind
        self.tokens = {}
        self.finished = set()
        self.attributes = tuple(
            attribute
            for attribute in ("_provider_auth", "_mcp_auth")
            if any(getattr(runtime, attribute) is not None for runtime in self.runtimes)
        )

    def check(self):
        for runtime in self.runtimes:
            for attribute in self.attributes:
                helper = getattr(runtime, attribute)
                if helper is not None:
                    helper.require_continuation(self.kind)

    def capture(self):
        from .mcp_auth import MCPWorkspaceAuth
        from .provider_auth import ProviderWorkspaceAuth

        factories = {"_provider_auth": ProviderWorkspaceAuth, "_mcp_auth": MCPWorkspaceAuth}
        # Complete every synchronous capture before allowing a watcher or I/O.
        for attribute in self.attributes:
            for runtime in self.runtimes:
                helper = getattr(runtime, attribute)
                if helper is None:
                    helper = factories[attribute](runtime)
                    setattr(runtime, attribute, helper)
                self.tokens[runtime, attribute] = helper.begin_transition(
                    self.kind,
                    parent_transition=self.tokens.get((runtime.authority_parent, attribute)),
                )

    async def wait(self):
        for (runtime, attribute), token in self.tokens.items():
            await getattr(runtime, attribute).wait_transition(token)

    async def finish(self, runtime):
        for attribute in ("_mcp_auth", "_provider_auth"):
            key = runtime, attribute
            if key in self.tokens:
                await getattr(runtime, attribute).finish_transition(self.tokens[key])
                self.finished.add(key)

    async def abort_unfinished(self):
        results = await await_owned_task(
            asyncio.gather(
                *(
                    getattr(runtime, attribute).abort_transition(token)
                    for (runtime, attribute), token in self.tokens.items()
                    if (runtime, attribute) not in self.finished
                    or runtime.control.phase != Phase.RUN
                ),
                return_exceptions=True,
            )
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result


class RetiringAuthConsumers:
    """Retire one node's old credential grants before its authority changes."""

    def __init__(self, runtime, *, operation="reload"):
        self.runtime = runtime
        self.operation = operation
        self.helpers = tuple(
            helper for helper in (runtime._provider_auth, runtime._mcp_auth) if helper is not None
        )
        self.legacy = dict(runtime._legacy_mcp_uses)
        self.legacy_configs = []
        self.vault_configs = []
        self.retiring = []

    def check(self):
        current = tuple(
            helper
            for helper in (self.runtime._provider_auth, self.runtime._mcp_auth)
            if helper is not None
        )
        if current != self.helpers:
            raise SandboxSessionError(
                f"Credential consumers changed while {self.operation} was pending"
            )
        if self.runtime._legacy_mcp_uses != self.legacy:
            raise SandboxSessionError(
                f"Legacy MCP consumers changed while {self.operation} was pending"
            )
        for config in self.legacy_configs:
            self.legacy[config.name].require_current()
        if (
            self.runtime._mcp_oauth_lock.locked()
            or self.runtime._legacy_mcp_lock.locked()
            or self.runtime._provider_auth is not None
            and self.runtime._provider_auth._bind_lock.locked()
            or any(helper._transition is not None for helper in self.helpers)
        ):
            raise SandboxSessionError(f"Finish credential transitions before {self.operation}")

    def capture(self):
        for helper in self.helpers:
            helper.revoke()
        for use in self.legacy.values():
            use.begin_retirement()
        for config in self.vault_configs:
            self.runtime._mcp_migration_pending.add(config.name)
            self.runtime.mcp_unready(config.name)
            for owner in tuple(self.runtime._mcp_owners):
                if config.name in owner.server_names and not owner.is_closed:
                    self.retiring.append(
                        (owner, config.name, owner.begin_oauth_migration(self.runtime, config.name))
                    )

    async def wait(self):
        results = await await_owned_task(
            asyncio.gather(
                *(
                    owner.wait_oauth_migration(name, connecting)
                    for owner, name, connecting in self.retiring
                ),
                *(helper.abort_transition() for helper in self.helpers),
                *(use.aclose() for use in self.legacy.values()),
                return_exceptions=True,
            )
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def finish(self, runtime):
        from koder_agent.mcp.oauth import OAuthVaultRequiredError, _require_legacy_cache

        admission = runtime.control.capture()
        for config in self.legacy_configs:
            use = self.legacy[config.name]
            if runtime._legacy_mcp_uses.get(config.name) is not use:
                raise SandboxSessionError(
                    f"Legacy MCP cleanup owner changed during {self.operation}"
                )
            # Retirement intentionally seals both the legacy use and its connection
            # owner. Only a still-legacy route may restart without a Vault bind.
            try:
                await run_sync_owned(_require_legacy_cache, use.identity)
            except OAuthVaultRequiredError:
                continue
            runtime.control.recheck(admission)
            runtime._legacy_mcp_uses.pop(config.name)
            runtime._mcp_migration_pending.discard(config.name)
            for owner in tuple(runtime._mcp_owners):
                if config.name in owner.server_names and not owner.is_closed:
                    # The factory acquires a new LegacyMCPLease under the token lock,
                    # so a concurrent route cutover cannot reuse the old cache.
                    await owner.restore_authorized_server(runtime, config.name)
                    runtime.control.recheck(admission)
