"""Host-only, explicitly approved MCP OAuth grants for prepared workspaces."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field

from koder_agent.auth.vault import SecretRef, VaultLockedError, VaultRevisionError
from koder_agent.harness.auth.vault_commands import _mcp_migration_identity
from koder_agent.harness.permissions.results import PermissionEvaluationResult
from koder_agent.mcp.oauth_session import MCPOAuthConsumer, MCPOAuthConsumerDeniedError
from koder_agent.mcp.oauth_vault import MCPOAuthVault
from koder_agent.tools.permission_context import (
    _ALLOW_ALWAYS_RESULTS,
    _ALLOW_ONCE_RESULTS,
    _ALLOW_SESSION_RESULTS,
    _ask_once_only,
    get_tool_permission_context,
)
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .auth_transition import (
    AuthTransitionDeniedError,
    WorkspaceAuthTransition,
    WorkspaceAuthTransitions,
)
from .control import Admission, Phase


def _fingerprint(config):
    return hashlib.sha256(config.model_dump_json().encode()).hexdigest()


class _AuthorizedMCPOAuthVault(MCPOAuthVault):
    """Pin the operator's route and, for continuation, the proven CAS record."""

    def __init__(self, identity, vault, route, *, expected=None):
        super().__init__(identity, vault)
        self.authorized_route = self._route_identity(route)
        self.expected = expected

    @staticmethod
    def _route_identity(route):
        return route.identity, route.vault_path, route.ref, route.source_digest

    def _route(self, *, active=True):
        route = super()._route(active=active)
        if self._route_identity(route) != self.authorized_route:
            raise MCPOAuthConsumerDeniedError("MCP OAuth route changed; authorize a new bind")
        return route

    async def load(self):
        if self.expected is None:
            return await super().load()
        route = await run_sync_owned(self._route)
        record = await self.vault.get(SecretRef.from_uri(route.ref), self.expected.record.revision)
        if record != self.expected.record:
            raise VaultRevisionError("MCP OAuth continuation record changed")
        return self._snapshot(route, record)


@dataclass
class _Grant:
    config: object
    route: object
    scope: dict
    consumer: MCPOAuthConsumer


@dataclass(eq=False)
class _Transition:
    proof: WorkspaceAuthTransition
    issuer: MCPWorkspaceAuth = field(repr=False)
    parent_transition: _Transition | None = field(default=None, repr=False)
    checkpoints: dict = field(default_factory=dict, repr=False)
    consumers: dict[str, MCPOAuthConsumer] = field(default_factory=dict, repr=False)
    retiring: tuple[MCPOAuthConsumer, ...] = field(default=(), repr=False)
    waited: bool = False

    @property
    def ancestor_epoch(self) -> int | None:
        return self.proof.ancestor_epoch

    @property
    def finished_admission(self) -> Admission | None:
        return self.proof.finished_admission


class MCPWorkspaceAuth:
    """Consent outlives an epoch only across an owned control transaction.

    ``begin_transition`` captures and revokes synchronously; ``wait_transition``
    settles the captured consumers after the control revokes its phase.
    The caller finishes only its successful control transaction;
    every other phase change invalidates that opaque continuation token.
    """

    def __init__(self, sandbox):
        self.sandbox = sandbox
        self._grants = {}
        self._control = None
        self._remove_revoker = None
        self._transition = None
        self._transitions = WorkspaceAuthTransitions(sandbox)
        self._closed = False
        self._lock = asyncio.Lock()
        self._close_task = None

    def _capture(self):
        sandbox = self.sandbox
        if (
            self._closed
            or sandbox.closed
            or not sandbox.policy.enabled
            or sandbox.policy.enhancement is None
            or sandbox.policy.raw.get("executionMode", "workspace") != "workspace"
            or sandbox.control is None
            or sandbox.workspace is None
        ):
            raise MCPOAuthConsumerDeniedError("MCP OAuth requires a prepared version 1 workspace")
        control = sandbox.control
        return control, control.capture(setup=control.phase == Phase.SETUP)

    def _check(self, control, admission):
        if self._closed or self.sandbox.closed or self.sandbox.control is not control:
            raise MCPOAuthConsumerDeniedError("MCP OAuth belongs to a retired workspace")
        control.recheck(admission)

    def _config_key(self, config):
        key = _fingerprint(config)
        if key not in (self.sandbox._mcp_configs or ()):
            raise MCPOAuthConsumerDeniedError("MCP OAuth config is outside the prepared plan")
        return key

    def _unready(self, control, name):
        if self.sandbox.control is control:
            self.sandbox.mcp_unready(name)

    async def bind(
        self, config, *, before_replace: Callable[[], None] | None = None, reauthorize=False
    ):
        """Approve one fixed config/route before reading credentials or using HTTP."""
        async with self._lock:
            control, admission = self._capture()
            config = config.model_copy(deep=True)
            key = self._config_key(config)
            if self._transition is not None:
                raise MCPOAuthConsumerDeniedError("MCP OAuth transition is in progress")
            await self.sandbox.check_policy()
            self._check(control, admission)
            identity = await run_sync_owned(_mcp_migration_identity, config.name, configs=[config])
            adapter = MCPOAuthVault(identity, self.sandbox.control_runtime.vault)
            route = await run_sync_owned(adapter._route)
            self._check(control, admission)
            scope = {
                "server": config.name,
                "source_url": config.url,
                "config_digest": key,
                "credential_ref": route.ref,
                "vault": route.vault_path,
                "identity": asdict(admission.identity),
                "epoch": admission.epoch,
                "continuation": "same plan and generation only; controlled setup seal and content update",
                "maintenance": True,
            }
            await _authorize(scope)
            self._check(control, admission)
            self._config_key(config)
            await self.sandbox.check_policy()
            self._check(control, admission)
            if not adapter.vault.is_unlocked:
                raise VaultLockedError("Unlock the selected Vault before binding MCP OAuth")
            if before_replace is not None:
                before_replace()
                self._check(control, admission)
            old = self._grants.get(key)
            if old is not None:
                await old.consumer.aclose()
            if self._control is not control:
                self.revoke()
                await self._close_consumers()
                if self._remove_revoker is not None:
                    self._remove_revoker()
                self._control = control
                self._remove_revoker = control.add_revoker(self._control_changed)
            self._check(control, admission)
            from koder_agent.mcp.oauth_session import MCPOAuthReauthorizationRequiredError
            from koder_agent.mcp.oauth_vault import MCPOAuthMigrationError

            authorized = _AuthorizedMCPOAuthVault(identity, adapter.vault, route)

            async def create_consumer():
                return await MCPOAuthConsumer.bind(
                    config,
                    authorized,
                    control,
                    admission,
                    self.sandbox.control_runtime.egress,
                    on_revoke=lambda: self._unready(control, config.name),
                )

            try:
                consumer = await create_consumer()
            except (
                MCPOAuthReauthorizationRequiredError,
                MCPOAuthMigrationError,
                VaultRevisionError,
            ):
                if not reauthorize:
                    raise
                snapshot = await self._reauthorize(config, authorized, control, admission)
                route = await run_sync_owned(adapter._route)
                authorized = _AuthorizedMCPOAuthVault(
                    identity, adapter.vault, route, expected=snapshot
                )
                consumer = await create_consumer()
                scope["reauthorized"] = True
            # Own cleanup before the final admission check can raise.
            self._grants[key] = _Grant(config.model_copy(deep=True), route, scope, consumer)
            self._check(control, admission)
            return deepcopy(scope)

    async def _reauthorize(self, config, adapter, control, admission):
        from koder_agent.mcp.reauthorization import MCPReauthorization

        self._check(control, admission)
        attempt = await adapter.begin_login()
        try:
            cached = None
            if not attempt.created_pending:
                record = await adapter.vault.get(attempt.ref, attempt.expected_revision)
                route = await run_sync_owned(adapter._route)
                cached = adapter._snapshot(route, record).tokens
            authorization = MCPReauthorization(
                config,
                adapter,
                attempt,
                control,
                admission,
                self.sandbox.control_runtime.egress,
                _authorize,
            )
            tokens = await authorization.acquire(cached=cached)
            await self.sandbox.check_policy()
            self._check(control, admission)
            publication = asyncio.create_task(
                adapter.complete_login(attempt, tokens), name="mcp-reauthorization-publication"
            )
            remove_revoker = control.add_revoker(publication.cancel)
            try:
                snapshot = await asyncio.shield(publication)
            except asyncio.CancelledError:
                publication.cancel()
                try:
                    await await_owned_task(publication)
                except (Exception, asyncio.CancelledError):
                    pass
                if asyncio.current_task().cancelling():
                    raise
                raise MCPOAuthConsumerDeniedError(
                    "MCP reauthorization lost workspace authorization"
                ) from None
            finally:
                remove_revoker()
            if snapshot is None:
                raise MCPOAuthConsumerDeniedError("MCP credential changed during reauthorization")
            self._check(control, admission)
            return snapshot
        except BaseException:
            try:
                await adapter.cancel_login(attempt)
            except BaseException:
                pass  # The original failure wins; a remaining attempt stays unusable.
            raise

    def consumer(self, config):
        """Return only already-authorized current authority, never load a token."""
        try:
            key = self._config_key(config)
            control, admission = self._capture()
            grant = self._grants.get(key)
            if (
                grant is None
                or self._transition is not None
                or grant.consumer.owner is not control
                or grant.consumer.admission != admission
            ):
                return None
            grant.consumer._check_owner()
            return grant.consumer
        except (PermissionError, MCPOAuthConsumerDeniedError):
            return None

    async def retire_config(self, config):
        """Retire one grant while retaining its status for explicit rebinding."""
        async with self._lock:
            grant = self._grants.get(self._config_key(config))
            if grant is not None:
                grant.consumer.revoke()
                await grant.consumer.aclose()

    def status(self):
        """Report grant metadata without reading credential material."""
        return [
            {
                **deepcopy(grant.scope),
                "owner_admission": "current" if self.consumer(grant.config) else "revoked",
                "vault_state": "unlocked"
                if self.sandbox.control_runtime.vault.is_unlocked
                else "locked",
            }
            for grant in self._grants.values()
        ]

    def require_continuation(self, kind):
        """Reject an unapproved continuation before any consumer is revoked."""
        if kind not in {"seal", "content", "maintenance"}:
            raise MCPOAuthConsumerDeniedError("MCP OAuth continuation kind is not supported")
        if self._lock.locked():
            raise MCPOAuthConsumerDeniedError("MCP OAuth operation is in progress")
        if self._transition is not None:
            raise MCPOAuthConsumerDeniedError("MCP OAuth transition is already in progress")
        if kind == "maintenance":
            for grant in self._grants.values():
                if (
                    self.consumer(grant.config) is not None
                    and grant.scope.get("maintenance") is not True
                ):
                    raise MCPOAuthConsumerDeniedError(
                        f"Rebind MCP server {grant.config.name} to authorize maintenance"
                    )

    def begin_transition(self, kind, *, parent_transition=None):
        """Capture existing authority and revoke it without I/O or an async gap."""
        self.require_continuation(kind)
        control, admission = self._capture()
        if admission.phase != (Phase.SETUP if kind == "seal" else Phase.RUN):
            raise MCPOAuthConsumerDeniedError("MCP OAuth transition kind does not match admission")
        if parent_transition is not None and (
            kind not in {"content", "maintenance"}
            or not isinstance(parent_transition, _Transition)
            or parent_transition.proof.kind != kind
            or parent_transition.issuer._transition is not parent_transition
        ):
            raise MCPOAuthConsumerDeniedError("MCP OAuth parent transition is not linked")
        if self._control is not control:
            if self._remove_revoker is not None:
                self._remove_revoker()
            self._control = control
            self._remove_revoker = control.add_revoker(self._control_changed)
        current = {
            key: grant
            for key, grant in self._grants.items()
            if self.consumer(grant.config) is not None
        }
        fingerprints = self.sandbox._mcp_configs
        try:
            proof = self._transitions.begin(
                kind,
                parent=parent_transition.proof if parent_transition is not None else None,
                matches_context=lambda: (
                    not self._closed
                    and self._control is control
                    and self.sandbox._mcp_configs == fingerprints
                ),
            )
        except AuthTransitionDeniedError as error:
            raise MCPOAuthConsumerDeniedError(f"MCP OAuth {error}") from error
        token = _Transition(
            proof,
            self,
            parent_transition,
            consumers={key: grant.consumer for key, grant in current.items()},
            retiring=tuple(grant.consumer for grant in self._grants.values()),
        )
        self._transition = token
        for consumer in token.retiring:
            consumer.revoke()
        return token

    def _check_wait(self, token):
        if token is None or token is not self._transition:
            raise MCPOAuthConsumerDeniedError("MCP OAuth transition token is not current")
        control = token.proof.control
        if control.phase in {Phase.SEALING, Phase.LOCKED}:
            if not self._transitions.observe():
                raise MCPOAuthConsumerDeniedError("MCP OAuth transition was revoked")
        else:
            # External unit callers may prepare before asking the control to
            # seal. Production callers revoke the phase before awaiting here.
            self._check(control, token.proof.admission)

    async def wait_transition(self, token):
        """Join only the consumers captured by this helper's current token."""
        async with self._lock:
            if token is None or token is not self._transition:
                raise MCPOAuthConsumerDeniedError("MCP OAuth transition token is not current")
            try:
                self._check_wait(token)
                if not token.waited:
                    for key, consumer in token.consumers.items():
                        token.checkpoints[key] = await consumer.checkpoint_after_close()
                    await self._close_captured(token.retiring)
                    token.waited = True
                self._check_wait(token)
            except BaseException:
                self.revoke()
                await self._close_captured(token.retiring)
                raise

    async def prepare_transition(self, kind, *, parent_transition=None):
        """Compatibility entry for callers that prepare before control sealing."""
        token = self.begin_transition(kind, parent_transition=parent_transition)
        await self.wait_transition(token)
        return token

    def _control_changed(self):
        if self._transition is not None and self._transitions.observe():
            return
        self.revoke()

    def _completion_admission(self, token):
        if token is None or token is not self._transition:
            raise MCPOAuthConsumerDeniedError("MCP OAuth continuation token is not current")
        if not token.waited:
            raise MCPOAuthConsumerDeniedError("MCP OAuth transition consumers have not settled")
        try:
            return self._transitions.validate(token.proof)
        except AuthTransitionDeniedError as error:
            raise MCPOAuthConsumerDeniedError(f"MCP OAuth {error}") from error

    async def finish_transition(self, token):
        async with self._lock:
            try:
                control, admission = self._completion_admission(token)
                await self.sandbox.check_policy()
                self._check(control, admission)
                self._completion_admission(token)
                for key, checkpoint in token.checkpoints.items():
                    grant = self._grants[key]
                    self._config_key(grant.config)
                    old = grant.consumer
                    consumer = await MCPOAuthConsumer.bind(
                        grant.config,
                        _AuthorizedMCPOAuthVault(
                            old.adapter.identity,
                            old.adapter.vault,
                            grant.route,
                            expected=checkpoint,
                        ),
                        control,
                        admission,
                        self.sandbox.control_runtime.egress,
                        on_revoke=lambda name=grant.config.name: self._unready(control, name),
                    )
                    grant.consumer = consumer
                    grant.scope = {**grant.scope, "epoch": admission.epoch}
                    self._check(control, admission)
                    self._completion_admission(token)
                try:
                    self._transitions.complete(token.proof)
                except AuthTransitionDeniedError as error:
                    raise MCPOAuthConsumerDeniedError(f"MCP OAuth {error}") from error
                self._transition = None
            except BaseException:
                self.revoke()
                await self._close_consumers()
                raise

    async def abort_transition(self, token=None):
        captured = (
            token if isinstance(token, _Transition) and token.issuer is self else self._transition
        )
        self.revoke()
        async with self._lock:
            try:
                if captured is not None:
                    await self._close_captured(captured.retiring)
            finally:
                await self._close_consumers()

    def revoke(self):
        """Remove send/continuation authority synchronously; retain cleanup owners."""
        self._transition = None
        self._transitions.revoke()
        for grant in self._grants.values():
            grant.consumer.revoke()

    async def _close_consumers(self):
        await self._close_captured(tuple(grant.consumer for grant in self._grants.values()))

    async def _close_captured(self, consumers):
        results = await await_owned_task(
            asyncio.gather(*(consumer.aclose() for consumer in consumers), return_exceptions=True)
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def aclose(self):
        captured = self._transition
        self._closed = True
        self._transitions.close()
        self.revoke()
        if self._close_task is None:
            self._close_task = asyncio.create_task(
                self._finish_close(captured), name="mcp-grants-close"
            )
        await await_owned_task(self._close_task)

    async def _finish_close(self, captured):
        async with self._lock:
            try:
                if captured is not None:
                    await self._close_captured(captured.retiring)
            finally:
                await self._close_consumers()
            if self._remove_revoker is not None:
                self._remove_revoker()
                self._remove_revoker = None
            self._grants.clear()


async def _authorize(scope):
    context = get_tool_permission_context()
    if context is None or context.approver is None:
        raise PermissionError("MCP OAuth binding requires explicit authorization")
    tool = "sandbox_mcp_oauth"
    if reason := context.denied_tools.get(tool):
        raise PermissionError(reason)
    if context.permission_service is not None:
        decision = await context.permission_service.evaluate_tool_call_async(tool, scope)
        if not decision.allowed and not decision.requires_approval:
            raise PermissionError(decision.reason)
    decision = PermissionEvaluationResult.approval_required(
        tool_name=tool,
        reason=(
            "Authorize a new browser login using the listed endpoints. Save its credentials "
            "only onto the selected Vault revision; workspace access remains owner-bound."
            if scope.get("reauthorization")
            else "Authorize this exact MCP config, source URL, Vault route and current credential "
            "revision for this workspace. Its verified OAuth refresh successors may continue "
            "across this same plan and generation's controlled setup seal and content updates. "
            "They may also continue through approved maintenance using the existing SETUP "
            "network rules, without authorizing new destinations or a wider plan. "
            "Locks, stops, unknown refresh results and external replacements require a new bind."
        ),
    )
    verdict = await _ask_once_only(context.approver, tool, deepcopy(scope), decision)
    if verdict not in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS):
        raise PermissionError("MCP OAuth binding was not authorized")
