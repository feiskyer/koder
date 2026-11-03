"""Operator-authorized provider OAuth scopes for existing workspace controls."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from urllib.parse import urlsplit

from koder_agent.auth.constants import VAULT_PROVIDERS
from koder_agent.auth.oauth_session import (
    OAuthConsumerDeniedError,
    ProviderOAuthConsumer,
    provider_oauth_scope,
    provider_origins,
)
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.providers import get_provider
from koder_agent.auth.token_storage import get_token_storage
from koder_agent.auth.vault import VaultLockedError
from koder_agent.harness.permissions.results import PermissionEvaluationResult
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
from .control import Phase


class _AuthorizedProviderVault(ProviderOAuthVault):
    """Pin the route identity selected by the operator, not mutable route text."""

    def __init__(self, source, vault):
        super().__init__(source, vault)
        self.routes = {}

    @staticmethod
    def _identity(route):
        return route.provider, route.vault_path, route.ref, route.source_digest

    def authorize_route(self, route):
        self.routes[route.provider] = self._identity(route)

    def _route(self, provider, *, active=True):
        route = super()._route(provider, active=active)
        if self.routes.get(provider) != self._identity(route):
            raise OAuthConsumerDeniedError("Provider OAuth route changed; authorize a new bind")
        return route


@dataclass(eq=False)
class _ProviderTransition:
    proof: WorkspaceAuthTransition
    issuer: ProviderWorkspaceAuth = field(repr=False)
    scopes: dict = field(repr=False)
    source: object = field(repr=False)
    routes: dict = field(repr=False)
    pending: asyncio.Task | None = field(default=None, repr=False)
    checkpoints: dict = field(default_factory=dict, repr=False)
    waited: bool = False


class ProviderWorkspaceAuth:
    """Bind credentials after explicit consent, without creating compute.

    Phase changes revoke the consumer except its explicitly authorized normal
    close-time preservation scope. Another bind is a new authorization. Status
    reports authorization facts; each send checks credential validity again.
    """

    def __init__(self, sandbox, *, source=None):
        self.sandbox = sandbox
        self._source = source
        self._consumer = None
        self._control = None
        self._admission = None
        self._remove_revoker = None
        self._scopes = {}
        self._revoked = False
        self._closed = False
        self._bind_lock = asyncio.Lock()
        self._close_task = None
        self._transitions = WorkspaceAuthTransitions(sandbox)
        self._transition = None
        self._completed_transition = None

    def _capture(self):
        sandbox = self.sandbox
        if (
            self._closed
            or not sandbox.policy.enabled
            or sandbox.policy.enhancement is None
            or sandbox.policy.raw.get("executionMode", "workspace") != "workspace"
            or sandbox.control is None
            or sandbox.workspace is None
            or sandbox.closed
        ):
            raise OAuthConsumerDeniedError("Provider OAuth requires a prepared version 1 workspace")
        control = sandbox.control
        admission = control.capture()
        if not control.model_allowed:
            raise OAuthConsumerDeniedError("Provider OAuth requires ready model admission")
        return control, admission

    def _check(self, control, admission):
        if self._closed or self.sandbox.closed or self.sandbox.control is not control:
            raise OAuthConsumerDeniedError("Provider OAuth belongs to a retired workspace")
        if control.phase == Phase.CLOSING:
            node, saved = control, admission
            while node is not None:
                remaining = node.remaining_lease_seconds()
                if (
                    saved is None
                    or node.identity != saved.identity
                    or node.plan.policy_digest != saved.policy_digest
                    or node.plan.authority_digest != saved.authority_digest
                    or node.lock_reasons
                    or not node.audit.available
                    or node.deadline_reason() is not None
                    or remaining is None
                    or remaining <= 0
                    or node._stop_task is not None
                    or not (
                        node.phase == Phase.CLOSING
                        and node.epoch == saved.epoch + 1
                        or node.phase == Phase.RUN
                        and node.epoch == saved.epoch
                    )
                ):
                    raise OAuthConsumerDeniedError(
                        "Provider OAuth preservation authority expired or changed"
                    )
                node = node.parent
                saved = saved.ancestors[0] if saved.ancestors else None
            return
        control.recheck(admission)
        if not control.model_allowed:
            transition = self._transition or self._completed_transition
            if transition is not None:
                try:
                    check = (
                        self._transitions.validate
                        if self._transition is transition
                        else self._transitions.validate_completed
                    )
                    current_control, current_admission = check(transition.proof)
                    if current_control is control and current_admission == admission:
                        return  # Credential maintenance only in this proved RUN window.
                except (PermissionError, AuthTransitionDeniedError):
                    pass
            raise OAuthConsumerDeniedError("Provider OAuth model admission is not ready")

    def _check_request(self, control, admission):
        self._check(control, admission)
        if control.phase == Phase.CLOSING:
            scope = getattr(self.sandbox, "_closing_compute", None)
            if scope is None or not scope.get():
                raise OAuthConsumerDeniedError(
                    "Provider OAuth is restricted to close-time result preservation"
                )
        elif not control.model_allowed:
            raise OAuthConsumerDeniedError("Provider model requests require ready model admission")

    async def bind(self, provider: str):
        """Authorize the current record and its legitimate refresh successors."""
        if provider not in VAULT_PROVIDERS:
            raise ValueError("Unsupported OAuth provider")
        async with self._bind_lock:
            if self._transition is not None:
                raise OAuthConsumerDeniedError("Provider OAuth transition is in progress")
            control, admission = self._capture()
            await self.sandbox.check_policy()
            self._check(control, admission)
            source = self._source or await run_sync_owned(get_token_storage)
            adapter = ProviderOAuthVault(source, self.sandbox.control_runtime.vault)
            # The route is host metadata, not credential material or permission.
            route = await run_sync_owned(adapter._route, provider)
            self._check(control, admission)
            snapshot = None
            if provider == "github_copilot":
                if not adapter.vault.is_unlocked:
                    raise VaultLockedError(
                        "Unlock the selected Vault before binding provider OAuth"
                    )
                snapshot = await adapter.load(provider)
                self._check(control, admission)
                if snapshot is None:
                    raise OAuthConsumerDeniedError("Copilot credential was removed")
                origins = _copilot_origins(snapshot)
                refresh_url = snapshot.tokens.extra["copilot_exchange_url"]
            else:
                origins = provider_origins(provider)
                refresh_url = get_provider(provider).token_url
            scope = {
                "provider": provider,
                "credential_ref": route.ref,
                "vault": route.vault_path,
                "origins": list(origins),
                "refresh_url": refresh_url,
                "identity": asdict(admission.identity),
                "epoch": admission.epoch,
                "normal_close": "next epoch only; bounded credential maintenance and result-preservation model requests",
                "content_updates": True,
                "maintenance": True,
            }
            await _authorize(scope)
            self._check(control, admission)
            await self.sandbox.check_policy()
            self._check(control, admission)
            if not adapter.vault.is_unlocked:
                raise VaultLockedError("Unlock the selected Vault before binding provider OAuth")
            if (
                self._consumer is None
                or self._admission != admission
                or self._revoked
                or self._consumer.adapter.source.base_dir != source.base_dir
                or self._consumer.adapter.vault is not adapter.vault
            ):
                await self._retire_consumer()
                self._check(control, admission)
                self._control, self._admission = control, admission
                self._revoked = False
                self._consumer = ProviderOAuthConsumer(
                    _AuthorizedProviderVault(source, adapter.vault),
                    lambda: self._check(control, admission),
                    check_request=lambda: self._check_request(control, admission),
                )
                self._remove_revoker = control.add_revoker(self._control_changed)
            self._scopes.pop(provider, None)
            self._consumer.adapter.authorize_route(route)
            if snapshot is None:
                await self._consumer.bind(provider, origins=origins)
            else:
                try:
                    await self._consumer.bind(provider, origins=origins, expected_snapshot=snapshot)
                    current = self._consumer._binding(provider)
                    if (
                        _copilot_origins(current) != origins
                        or current.tokens.extra["copilot_exchange_url"] != refresh_url
                    ):
                        raise OAuthConsumerDeniedError(
                            "Copilot endpoint changed during refresh; authorize a new bind"
                        )
                    await self._consumer.require_current(current)
                except BaseException:
                    self._consumer._invalidate(provider)
                    await await_owned_task(asyncio.create_task(self._consumer._drain_closures()))
                    raise
            self._check(control, admission)
            self._scopes[provider] = scope
            return deepcopy(scope)

    def require_continuation(self, kind):
        """Check the granted range before any participant's consumer is closed."""
        if kind not in {"content", "maintenance"}:
            raise OAuthConsumerDeniedError("Provider continuation kind is not supported")
        if self._transition is not None or self._bind_lock.locked():
            raise OAuthConsumerDeniedError("Provider OAuth operation is already in progress")
        if self._consumer is None or self._revoked:
            return
        scope_key = "content_updates" if kind == "content" else "maintenance"
        for provider in self._consumer.bound_providers:
            if self._scopes.get(provider, {}).get(scope_key) is not True:
                raise OAuthConsumerDeniedError(
                    f"Rebind provider {provider} to authorize controlled {kind} updates"
                )

    def require_content_continuation(self):
        self.require_continuation("content")

    def _scope_context(self):
        adapter = self._consumer.adapter if self._consumer is not None else None
        return (
            self._control,
            adapter.source.base_dir if adapter is not None else None,
            dict(adapter.routes) if adapter is not None else {},
            {
                provider: {key: deepcopy(value) for key, value in scope.items() if key != "epoch"}
                for provider, scope in self._scopes.items()
            },
        )

    def begin_transition(self, kind, *, parent_transition=None):
        """Capture the whole tree synchronously before a watcher or await runs."""
        self.require_continuation(kind)
        if parent_transition is not None and not isinstance(parent_transition, _ProviderTransition):
            raise OAuthConsumerDeniedError("Provider parent transition is not linked")
        if parent_transition is not None and parent_transition.proof.kind != kind:
            raise OAuthConsumerDeniedError("Provider parent transition kind differs")
        control = self.sandbox.control
        if control is None:
            raise OAuthConsumerDeniedError("Provider OAuth requires a prepared workspace")
        if self._control is None:
            self._control = control
            self._remove_revoker = control.add_revoker(self._control_changed)
        elif self._control is not control:
            raise OAuthConsumerDeniedError("Provider OAuth belongs to a retired workspace")
        context = self._scope_context()
        try:
            proof = self._transitions.begin(
                kind,
                parent=parent_transition.proof if parent_transition is not None else None,
                matches_context=lambda: self._scope_context() == context,
            )
        except AuthTransitionDeniedError as error:
            raise OAuthConsumerDeniedError(str(error)) from error
        consumer = self._consumer
        active = (
            consumer.bound_providers
            if consumer is not None and not self._revoked and self._admission == proof.admission
            else ()
        )
        token = _ProviderTransition(
            proof,
            self,
            {provider: deepcopy(self._scopes[provider]) for provider in active},
            consumer.adapter.source if consumer is not None else None,
            dict(consumer.adapter.routes) if consumer is not None else {},
        )
        self._transition = token
        self._completed_transition = None
        self._revoked = True
        if active:
            token.pending = consumer.start_checkpoint()
        elif consumer is not None:
            consumer.revoke()
        return token

    async def wait_transition(self, token):
        async with self._bind_lock:
            if token is not self._transition or token.issuer is not self:
                raise OAuthConsumerDeniedError("Provider OAuth transition is not current")
            if token.pending is not None:
                token.checkpoints = await await_owned_task(token.pending)
            elif self._consumer is not None:
                await self._consumer.aclose()
            if token is not self._transition:
                raise OAuthConsumerDeniedError("Provider OAuth transition was revoked")
            proof = token.proof
            if proof.control.phase in {Phase.SEALING, Phase.LOCKED}:
                if not self._transitions.observe():
                    raise OAuthConsumerDeniedError("Provider OAuth transition was revoked")
            else:
                proof.control.recheck(proof.admission)
            token.waited = True

    async def prepare_transition(self, kind, *, parent_transition=None):
        token = self.begin_transition(kind, parent_transition=parent_transition)
        try:
            await self.wait_transition(token)
            return token
        except BaseException:
            await self.abort_transition(token)
            raise

    async def finish_transition(self, token):
        async with self._bind_lock:
            try:
                if token is not self._transition or token.issuer is not self or not token.waited:
                    raise OAuthConsumerDeniedError("Provider OAuth transition is not current")
                control, admission = self._transitions.validate(token.proof)
                await self.sandbox.check_policy()
                self._transitions.validate(token.proof)
                if token.checkpoints:
                    adapter = _AuthorizedProviderVault(token.source, token.proof.vault)
                    adapter.routes = dict(token.routes)
                    self._consumer = ProviderOAuthConsumer(
                        adapter,
                        lambda: self._check(control, admission),
                        check_request=lambda: self._check_request(control, admission),
                    )
                    consumer = self._consumer
                    restored = set()
                    for provider, snapshot in token.checkpoints.items():
                        await consumer.bind(
                            provider,
                            origins=tuple(token.scopes[provider]["origins"]),
                            expected_snapshot=snapshot,
                            defer_refresh=True,
                        )
                        restored.add(provider)
                        if (
                            self._consumer is not consumer
                            or not restored <= consumer.bound_providers
                        ):
                            raise OAuthConsumerDeniedError(
                                "Provider OAuth was revoked while completing continuation"
                            )
                        self._transitions.validate(token.proof)
                self._transitions.complete(token.proof)
                self._admission = admission
                for provider in token.checkpoints:
                    self._scopes[provider] = {**token.scopes[provider], "epoch": admission.epoch}
                self._revoked = not bool(token.checkpoints)
                self._completed_transition = token
                self._transition = None
            except BaseException:
                self.revoke()
                if self._consumer is not None:
                    await self._consumer.aclose()
                raise

    async def _settle_transition(self, token):
        if token is not None and token.pending is not None:
            # No continuation is granted on this path; its operation error is
            # already reported by wait_transition. Still own its full cleanup.
            await await_owned_task(asyncio.gather(token.pending, return_exceptions=True))

    async def abort_transition(self, token=None):
        self.revoke()
        async with self._bind_lock:
            await self._settle_transition(token or self._transition)
            if self._consumer is not None:
                await self._consumer.aclose()
            self._transition = None

    def scope(self):
        """Unbound or retired work explicitly clears any inherited consumer."""
        consumer = self._consumer
        if consumer is not None and not self._revoked:
            try:
                self._check_request(self._control, self._admission)
            except (PermissionError, OAuthConsumerDeniedError):
                consumer = None
        else:
            consumer = None
        return provider_oauth_scope(consumer)

    def status(self, provider: str | None = None):
        """Report granted scopes without reading secrets or refreshing tokens."""
        if provider is not None and provider not in VAULT_PROVIDERS:
            raise ValueError("Unsupported OAuth provider")
        current = not self._closed and not self._revoked
        if current and self._control is not None:
            try:
                self._check(self._control, self._admission)
            except (PermissionError, OAuthConsumerDeniedError):
                current = False
        return [
            {
                **deepcopy(scope),
                "owner_admission": (
                    "preservation-only"
                    if current
                    and scope["epoch"] == self._admission.epoch
                    and self._control.phase == Phase.CLOSING
                    else "current"
                    if current and scope["epoch"] == self._admission.epoch
                    else "revoked"
                ),
                "vault_state": "unlocked"
                if self.sandbox.control_runtime.vault.is_unlocked
                else "locked",
            }
            for name, scope in sorted(self._scopes.items())
            if provider is None or name == provider
        ]

    def _control_changed(self):
        if self._transition is not None and self._transitions.observe():
            return
        if self._control is not None and self._control.phase == Phase.CLOSING:
            try:
                self._check(self._control, self._admission)
            except (PermissionError, OAuthConsumerDeniedError):
                pass
            else:
                if self._consumer is not None:
                    self._consumer.suspend_requests()
                return
        self.revoke()

    def revoke(self):
        """Synchronously remove send authority; transport cleanup remains owned."""
        self._revoked = True
        self._transitions.revoke()
        self._completed_transition = None
        if self._consumer is not None:
            self._consumer.revoke()

    async def _retire_consumer(self):
        self.revoke()
        await self._settle_transition(self._transition)
        if self._consumer is not None:
            await self._consumer.aclose()
        if self._remove_revoker is not None:
            self._remove_revoker()
        self._consumer = self._remove_revoker = None
        self._transition = None
        self._scopes.clear()

    async def aclose(self):
        """Join the consumer before releasing the workspace's auth references."""
        self._closed = True
        self._transitions.close()
        self.revoke()
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._retire_consumer())
        await await_owned_task(self._close_task)


def workspace_provider_scope(helper: ProviderWorkspaceAuth | None):
    """Use for every workspace/host boundary, including unbound children."""
    return helper.scope() if helper is not None else provider_oauth_scope(None)


def _copilot_origins(snapshot):
    from httpx import InvalidURL

    from koder_agent.auth.copilot_session import api_base

    try:
        endpoint = urlsplit(api_base(snapshot.tokens))
    except (InvalidURL, ValueError):
        raise OAuthConsumerDeniedError("Copilot API endpoint is invalid") from None
    return (f"{endpoint.scheme}://{endpoint.netloc}",)


async def _authorize(scope):
    context = get_tool_permission_context()
    if context is None or context.approver is None:
        raise PermissionError("Provider OAuth binding requires explicit authorization")
    tool = "sandbox_provider_oauth"
    if reason := context.denied_tools.get(tool):
        raise PermissionError(reason)
    if context.permission_service is not None:
        decision = await context.permission_service.evaluate_tool_call_async(tool, scope)
        if not decision.allowed and not decision.requires_approval:
            raise PermissionError(decision.reason)
    decision = PermissionEvaluationResult.approval_required(
        tool_name=tool,
        reason=(
            "Authorize this provider credential's current revision and normal OAuth refresh "
            "successors for these exact destinations and this workspace epoch, plus bounded "
            "credential maintenance and result preservation in the next normal-close epoch. "
            "The grant may continue through this same plan and generation's explicitly "
            "controlled content updates and maintenance SETUP windows using the existing "
            "SETUP network rules, followed by their next normal-close epoch. "
            "This does not authorize new network destinations or a wider plan. "
            "The refresh URL is fixed by the provider implementation or selected migrated record. "
            "External replacements require a new bind."
        ),
    )
    verdict = await _ask_once_only(context.approver, tool, deepcopy(scope), decision)
    if verdict not in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS):
        raise PermissionError("Provider OAuth binding was not authorized")
