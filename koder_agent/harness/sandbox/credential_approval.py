"""Explicit process-scoped consent for project-supplied credential use."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from koder_agent.harness.managed_settings import managed_settings_path
from koder_agent.harness.paths import harness_home_dir
from koder_agent.harness.permissions.results import PermissionEvaluationResult
from koder_agent.harness.sandbox_settings import _iter_effective_sources, _load_json
from koder_agent.tools.permission_context import (
    _ALLOW_ALWAYS_RESULTS,
    _ALLOW_ONCE_RESULTS,
    _ALLOW_SESSION_RESULTS,
    _ask_once_only,
    get_tool_permission_context,
)
from koder_agent.utils.async_tasks import run_sync_owned

from .authority import credential_grants
from .config import config_digest_data

_SCOPE_FIELDS = {"credentials", "network", "networkAccess", "allowedDomains", "deniedDomains"}


def provider_credential_scope(plan, context):
    """Describe the native exposure without resolving any Vault value."""
    data = config_digest_data(plan.config)
    return {
        "provider": "vercel",
        "project_id": context["project_id"],
        "team_id": context["team_id"],
        "delivery": "provider_native",
        "scheme": "https",
        "ports": "any",
        "host_header": "pinned to the exact authorized domain",
        "exposure": "Vercel control plane receives the secret header values",
        "request_audit": "native requests are not recorded in Koder's per-request audit",
        "credentials": [
            item for item in data["credentials"] if item.get("delivery") == "provider_native"
        ],
        "network": data["network"],
        "network_bounds": [
            config_digest_data(bound.config)["network"] for bound in plan.authority_bounds
        ],
        "credential_grants": {
            binding.id: sorted(credential_grants(binding, plan.authority_bounds))
            for binding in plan.config.credentials
            if binding.delivery == "provider_native"
        },
    }


def provider_credential_consent_key(plan, context):
    return (
        "provider_native:"
        + hashlib.sha256(
            json.dumps(
                provider_credential_scope(plan, context), sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
    )


def require_provider_credential_consent(owner, context):
    if (
        provider_credential_consent_key(owner.plan, context)
        not in owner._registry._credential_scope_consents
    ):
        raise PermissionError(
            "native provider credential exposure needs exact process-scoped approval"
        )


def project_scope_sources(origin: Path, settings_origin: Path, overrides) -> tuple[str, ...]:
    trusted = {managed_settings_path().resolve(), (harness_home_dir() / "settings.json").resolve()}
    sources = []
    for path in _iter_effective_sources(origin, settings_origin):
        raw = _load_json(path).get("sandbox")
        if (
            path.resolve() not in trusted
            and isinstance(raw, dict)
            and _SCOPE_FIELDS.intersection(raw)
        ):
            sources.append(str(path.resolve()))
    # Overrides without host-derived source provenance cannot establish Vault authority.
    if isinstance(overrides, dict) and _SCOPE_FIELDS.intersection(overrides):
        sources.append("agent sandbox override")
    return tuple(sources)


async def authorize_credential_scope(
    sandbox, *, plan=None, recheck=None, check_policy=None
) -> None:
    initializing = plan is None
    plan = sandbox.execution_plan if plan is None else plan
    check = recheck or sandbox.control.require_initializing
    verify_policy = check_policy or sandbox.check_policy
    check()
    config = plan.config
    native = any(binding.delivery == "provider_native" for binding in config.credentials)
    provider_context = None
    if native:
        from .vercel_control import credential_provider_context

        provider_context = credential_provider_context(sandbox.policy)

    def authorized():
        check()
        if initializing:
            sandbox._credential_scope_authorized = True
        if provider_context is not None:
            sandbox.control_runtime._credential_scope_consents.add(
                provider_credential_consent_key(plan, provider_context)
            )

    if not config.credentials:
        authorized()
        return
    context = get_tool_permission_context()
    if context is not None and "sandbox_credentials" in context.denied_tools:
        raise PermissionError(context.denied_tools["sandbox_credentials"])
    parent = sandbox.authority_parent
    if not native and parent is not None and getattr(parent, "_credential_scope_authorized", False):
        # constrain_plan already intersected the real parent's credential and
        # network bounds; a child cannot introduce a new source or broader use.
        parent.control.capture()
        authorized()
        return
    sources = await run_sync_owned(
        project_scope_sources, sandbox.origin, sandbox.settings_origin, sandbox.settings_overrides
    )
    check()
    if not sources and not native:
        authorized()
        return
    digest_data = config_digest_data(config)
    payload = {
        "settings_origin": str(sandbox.settings_origin),
        "credentials": digest_data["credentials"],
        "network": digest_data["network"],
        "network_bounds": [
            config_digest_data(bound.config)["network"] for bound in plan.authority_bounds
        ],
        "credential_grants": {
            binding.id: sorted(credential_grants(binding, plan.authority_bounds))
            for binding in config.credentials
        },
    }
    if provider_context is not None:
        payload["provider_native"] = provider_credential_scope(plan, provider_context)
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    runtime = sandbox.control_runtime
    async with runtime._credential_scope_consent_lock:
        if digest in runtime._credential_scope_consents:
            authorized()
            return
        if context is None or context.approver is None:
            raise PermissionError(
                "project credential scope needs explicit approval before Vault access"
            )
        reason = (
            "Authorize these exact credential references, destinations and network rules for this Koder process. "
            "Project configuration and knowing a Vault reference do not grant credential use."
        )
        if native:
            reason += (
                " Native delivery sends these secret header values to the specified Vercel project/team "
                "control plane for exact-domain HTTPS on any port, with the Host header pinned. "
                "Vercel returns only redacted header names; Koder cannot audit each native request."
            )
        decision = PermissionEvaluationResult.approval_required(
            tool_name="sandbox_credentials", reason=reason
        )
        # Do not let project PermissionRequest hooks approve their own Vault scope.
        verdict = await _ask_once_only(
            context.approver, "sandbox_credentials", {**payload, "sources": list(sources)}, decision
        )
        if verdict not in (_ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS):
            raise PermissionError("project credential scope was not approved")
        await verify_policy()
        check()
        if parent is not None:
            parent.control.capture()
        runtime._credential_scope_consents.add(digest)
        authorized()
