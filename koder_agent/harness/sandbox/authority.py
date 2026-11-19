"""Conjunction of existing workspace plans across delegation boundaries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .config import (
    CredentialBinding,
    InputLimits,
    ResourceLimits,
    SandboxConfigV1,
    SandboxLimits,
    StageNetworkPolicy,
    config_digest_data,
)
from .policy import SandboxMode, SandboxPolicy

if TYPE_CHECKING:
    from .control import ExecutionPlan, WorkspaceControl


@dataclass(frozen=True)
class BaseAuthorityPolicy:
    """Nonsecret policy fields, interpreted in the declaring node's file namespace."""

    origin: str
    settings_origin: str
    mode: SandboxMode
    allowed_tools: tuple[str, ...]
    writable_roots: tuple[str, ...] = ()
    allow_read: tuple[str, ...] = ()
    deny_read: tuple[str, ...] = ()
    allow_write: tuple[str, ...] = ()
    deny_write: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()

    @classmethod
    def capture(cls, policy, *, origin, settings_origin, allowed_tools):
        return cls(
            origin=str(Path(origin).resolve()),
            settings_origin=str(Path(settings_origin).resolve()),
            mode=policy.mode,
            allowed_tools=tuple(sorted(allowed_tools)),
            **{
                name: getattr(policy, name)
                for name in (
                    "writable_roots",
                    "allow_read",
                    "deny_read",
                    "allow_write",
                    "deny_write",
                    "protected_paths",
                )
            },
        )

    def policy(self):
        return SandboxPolicy(
            mode=self.mode,
            **{
                name: getattr(self, name)
                for name in (
                    "writable_roots",
                    "allow_read",
                    "deny_read",
                    "allow_write",
                    "deny_write",
                    "protected_paths",
                )
            },
        )

    def path_views(self, path, *, origin, settings_origin):
        """Map a project's working copy back to both of its trusted source roots."""
        views = []
        for candidate in (Path(path), Path(path).resolve(strict=False)):
            for current in (origin, settings_origin):
                if candidate.is_relative_to(current):
                    relative = candidate.relative_to(current)
                    views.extend(
                        (Path(root) / relative, Path(root))
                        for root in (self.origin, self.settings_origin)
                    )
                    break
            else:
                views.append((candidate, Path(self.settings_origin)))
        return tuple(dict.fromkeys(views))


@dataclass(frozen=True)
class AuthorityBound:
    policy_digest: str
    config: SandboxConfigV1
    base_policy: BaseAuthorityPolicy | None = None
    native_backend: str | None = None

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(
                {
                    "config": config_digest_data(self.config),
                    "base_policy": asdict(self.base_policy) if self.base_policy else None,
                    **(
                        {"native_backend": self.native_backend}
                        if self.native_backend is not None
                        else {}
                    ),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()


def plan_bounds(plan: ExecutionPlan) -> tuple[AuthorityBound, ...]:
    return (
        AuthorityBound(
            plan.policy_digest,
            plan.declared_config or plan.config,
            plan.base_policy,
            plan.backend if plan.network_path == "NativeRestricted" else None,
        ),
        *plan.authority_bounds,
    )


def require_native_authority(plan: ExecutionPlan, phase: str) -> bool:
    """Return false for closed phases; do not reinterpret broker scopes as native."""
    configs = (plan.config, *(bound.config for bound in plan.authority_bounds))
    if any(getattr(config.network, phase).mode == "disabled" for config in configs):
        return False
    if any(bound.native_backend != plan.backend for bound in plan.authority_bounds):
        raise ValueError(
            "NativeRestricted networking requires explicit same-backend native authority; "
            "broker, unknown and cross-provider bounds cannot grant native scope"
        )
    return True


def intersect_native_hosts(plan: ExecutionPlan, phase: str) -> StageNetworkPolicy:
    """Intersect exact-host native policies without dropping ancestor predicates."""
    if not require_native_authority(plan, phase):
        return StageNetworkPolicy()
    stages = (
        getattr(plan.config.network, phase),
        *(getattr(bound.config.network, phase) for bound in plan.authority_bounds),
    )
    if any(stage.rules or stage.subnets is not None for stage in stages):
        raise ValueError("Native host policy cannot represent HTTP rules or subnet predicates")
    restricted = [set(stage.allowed_hosts) for stage in stages if stage.mode == "restricted"]
    denied = tuple(sorted({host for stage in stages for host in stage.denied_hosts}))
    return StageNetworkPolicy(
        mode="restricted" if restricted else "enabled",
        allowed_hosts=tuple(sorted(set.intersection(*restricted))) if restricted else (),
        denied_hosts=denied,
    )


def authority_digest(bounds: tuple[AuthorityBound, ...]) -> str:
    if not bounds:
        return ""
    return hashlib.sha256("\n".join(bound.digest for bound in bounds).encode()).hexdigest()


def _minimum(*values):
    present = [value for value in values if value is not None]
    return min(present) if present else None


def narrow_limits(limits: SandboxLimits, parents: tuple[SandboxLimits, ...]) -> SandboxLimits:
    values = (limits, *parents)
    maximum = min(item.max_command_timeout_seconds for item in values)
    return SandboxLimits(
        command_timeout_seconds=min(maximum, *(item.command_timeout_seconds for item in values)),
        max_command_timeout_seconds=maximum,
        setup_timeout_seconds=min(item.setup_timeout_seconds for item in values),
        workspace_idle_timeout_seconds=min(item.workspace_idle_timeout_seconds for item in values),
        workspace_ttl_seconds=_minimum(*(item.workspace_ttl_seconds for item in values)),
        idle_network_lock_seconds=_minimum(*(item.idle_network_lock_seconds for item in values)),
        max_concurrent_commands=min(item.max_concurrent_commands for item in values),
        resources=ResourceLimits(
            cpu=_minimum(*(item.resources.cpu for item in values)),
            memory_mib=_minimum(*(item.resources.memory_mib for item in values)),
            pids=_minimum(*(item.resources.pids for item in values)),
        ),
        inputs=InputLimits(
            max_bytes=min(item.inputs.max_bytes for item in values),
            max_file_bytes=min(item.inputs.max_file_bytes for item in values),
            max_entries=min(item.inputs.max_entries for item in values),
            staging_bytes=min(item.inputs.staging_bytes for item in values),
            timeout_seconds=min(item.inputs.timeout_seconds for item in values),
        ),
        require_native_expiry=any(item.require_native_expiry for item in values),
    )


def _same_credential(child: CredentialBinding, parent: CredentialBinding) -> bool:
    return (
        child.secret_ref == parent.secret_ref
        and child.kind == parent.kind
        and child.delivery == parent.delivery
        and child.env == parent.env
        and child.auth == parent.auth
    )


def _grants(binding: CredentialBinding) -> set[tuple[str, str, str]]:
    positions = (
        ("auth",)
        if binding.kind == "host_auth"
        else tuple(
            name
            for name, enabled in (("header", binding.inject_header), ("body", binding.inject_body))
            if enabled
        )
    )
    return {
        (phase, host, position)
        for phase in binding.phases
        for host in binding.allowed_hosts
        for position in positions
    }


def credential_grants(
    binding: CredentialBinding, bounds: tuple[AuthorityBound, ...]
) -> frozenset[tuple[str, str, str]]:
    """Preserve phase/host/position correlation instead of flattening allowlists."""
    grants = _grants(binding)
    for bound in bounds:
        allowed = set()
        for parent in bound.config.credentials:
            if _same_credential(binding, parent):
                allowed.update(_grants(parent))
        grants.intersection_update(allowed)
    return frozenset(grants)


def constrain_plan(
    plan: ExecutionPlan,
    *,
    parent: WorkspaceControl | None = None,
    bounds: tuple[ExecutionPlan, ...] = (),
) -> ExecutionPlan:
    """Narrow a plan before allocating compute; no new credential source is inferred."""
    inherited = [*plan.authority_bounds]
    if parent is not None:
        inherited.extend(plan_bounds(parent.plan))
    for source in bounds:
        inherited.extend(plan_bounds(source))
    unique = {}
    declared = plan.declared_config or plan.config
    own = AuthorityBound(
        plan.policy_digest,
        declared,
        plan.base_policy,
        plan.backend if plan.network_path == "NativeRestricted" else None,
    ).digest
    for bound in inherited:
        if bound.digest == own:
            continue
        unique.setdefault(bound.digest, bound)
    inherited = tuple(unique[key] for key in sorted(unique))
    if not inherited:
        return plan
    credentials = []
    for binding in declared.credentials:
        grants = credential_grants(binding, inherited)
        if not grants:
            raise ValueError(f"credential binding {binding.id} was not delegated by its parent")
        credentials.append(
            replace(
                binding,
                phases=tuple(
                    phase for phase in binding.phases if any(item[0] == phase for item in grants)
                ),
                allowed_hosts=tuple(
                    host
                    for host in binding.allowed_hosts
                    if any(item[1] == host for item in grants)
                ),
                inject_header=binding.inject_header
                and any(item[2] in {"header", "auth"} for item in grants),
                inject_body=binding.inject_body and any(item[2] == "body" for item in grants),
            )
        )
    coverage = (
        "complete"
        if any(bound.config.network.tool_coverage == "complete" for bound in inherited)
        else declared.network.tool_coverage
    )
    enforcement = (
        "required"
        if any(bound.config.network.enforcement == "required" for bound in inherited)
        else declared.network.enforcement
    )
    redact = declared.network.redact_compressed_echoes or any(
        bound.config.network.redact_compressed_echoes for bound in inherited
    )
    config = replace(
        declared,
        credentials=tuple(credentials),
        limits=narrow_limits(declared.limits, tuple(bound.config.limits for bound in inherited)),
        network=replace(
            declared.network,
            tool_coverage=coverage,
            enforcement=enforcement,
            redact_compressed_echoes=redact,
        ),
    )
    return replace(plan, config=config, authority_bounds=inherited, declared_config=declared)
