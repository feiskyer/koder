"""Verified controls around SDK creation, recovery and process-domain teardown."""

from __future__ import annotations

import math
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .control import ExecutionPlan, StopResult, WorkspaceControl
from .enforcement import sandbox_policy_digest
from .sessions import SandboxSessionError

if TYPE_CHECKING:
    from agents.sandbox import Manifest
    from agents.sandbox.session import SandboxSession
    from agents.sandbox.session.sandbox_client import BaseSandboxClient
    from agents.sandbox.snapshot import SnapshotBase
    from agents.sandbox.types import User

    from .enforcement import PolicyEnforcement
    from .manifest import PreparedManifest
    from .sessions import SandboxWorkspace
    from .snapshots import SnapshotStore
    from .workspace_stdio import WorkspaceStdioProcess


@dataclass(frozen=True)
class BackendExecutionIdentity:
    default_user: str | None = None
    environment_setup_user: str | None = None
    legacy_environment_setup_user: str | None = None

    def environment_user(self, *, enhanced: bool) -> str | None:
        return self.environment_setup_user if enhanced else self.legacy_environment_setup_user


@runtime_checkable
class BackendControl(Protocol):
    """Existing v1 compute controls; authorization remains in WorkspaceControl.

    Allocation context is opaque to orchestration and checked by its adapter.
    A completed termination request is not necessarily confirmed deletion.
    """

    plan: ExecutionPlan
    owner: str
    allocation_started: bool
    workload_environment: dict[str, str]
    execution_identity: BackendExecutionIdentity

    @property
    def client_environment(self) -> dict[str, str]: ...

    def bind_control(self, control: WorkspaceControl) -> None: ...
    def check_required_capabilities(self, *, workspace_stdio: bool = False) -> None: ...
    def configure(
        self, client: BaseSandboxClient, options: Any, manifest: Manifest
    ) -> tuple[BaseSandboxClient, Any]: ...
    async def prepare_recovery(
        self, record: dict, *, data_root: Path, allocations: list[dict]
    ) -> None: ...
    def allocation_identity(self) -> dict[str, str]: ...
    def allocation_context_hint(self) -> dict[str, str]: ...
    async def allocation_context(self) -> dict[str, str]: ...
    async def control_updated(self, record: dict) -> None: ...
    async def verify(self, workspace: SandboxWorkspace) -> tuple[PolicyEnforcement, ...]: ...
    async def seal(self, workspace: SandboxWorkspace) -> None: ...
    async def apply_limits(self, new_plan: ExecutionPlan) -> None: ...
    async def command_running(
        self, workspace: SandboxWorkspace, process_id: int
    ) -> bool | None: ...
    async def closed_result(self, workspace: SandboxWorkspace) -> StopResult: ...
    async def terminate(
        self, client: BaseSandboxClient | None, session: SandboxSession | None
    ) -> StopResult: ...
    async def terminate_by_owner(
        self,
        owner: str,
        *,
        creation_settled: bool = False,
        expected_context: dict[str, str] | None = None,
    ) -> StopResult: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class PreparationEnvironmentBackend(Protocol):
    """Stable native environment identity for preparation and later recovery."""

    async def preparation_environment(self, workspace: SandboxWorkspace) -> dict[str, str]: ...


@runtime_checkable
class ProxyBackendControl(Protocol):
    """A measured guest route with a backend-enforced proxy boundary."""

    async def proxy_host(self, client: BaseSandboxClient | None = None) -> str: ...
    def configure_proxy(self, ip: str, port: int, public_ca: Path | str | None = None) -> None: ...


@runtime_checkable
class RelayProxyBackend(Protocol):
    """A guest without external interfaces reaching the host proxy over stdio.

    ``select_proxy_relay`` decides the route before creation; a relayed route
    uses a guest-loopback listener and a host loopback proxy, never a network.
    """

    proxy_relay: bool

    async def select_proxy_relay(self, client: BaseSandboxClient, options: Any) -> bool: ...


RELAY_BACKENDS = frozenset(
    {"docker", "apple-container", "quicksand", "e2b", "modal", "daytona", "blaxel", "cloudflare"}
)


def relay_requested(policy, config) -> bool:
    """Whether a cloud plan reaches Koder's proxy through the stdio relay.

    Cloud compute cannot reach this machine, so without a ``proxyRoute`` a
    forced proxy (explicit, or implied by proxied SETUP work) is relayed.
    """
    from .git_materialization import declared_git_sources

    network = config.network
    if network.transport in {"proxy_relay", "proxy"}:
        return network.transport == "proxy_relay" or network.proxy_route is None
    if network.transport != "auto":
        return False
    steps = (
        *config.bootstrap,
        *(step for package in config.capabilities for step in package.setup),
    )
    return (
        bool(tuple(declared_git_sources(policy.raw)))
        or any(step.kind == "command" and step.network == "proxy" for step in steps)
        or any(binding.kind == "sandbox_env" for binding in config.credentials)
    )


@runtime_checkable
class LoopbackPairBackend(Protocol):
    requires_loopback_pair: bool


@runtime_checkable
class SetupReplacementControl(Protocol):
    """Seal SETUP by restoring validated bytes into a fresh process domain."""

    async def checkpoint(
        self, workspace: SandboxWorkspace, store: SnapshotStore
    ) -> SnapshotBase: ...
    async def replacement_options(self, workspace: SandboxWorkspace, options: Any) -> Any: ...


@runtime_checkable
class WorkspaceStdioControl(Protocol):
    """An owned non-PTY process with separate byte streams and an observed exit."""

    async def prepare_stdio(
        self, workspace: SandboxWorkspace, *, cwd: str, user: Any = None, env: Any = None
    ) -> WorkspaceStdioProcess: ...


@runtime_checkable
class BoundedFileReader(Protocol):
    """Read a prefix as the declared user; acquisition follows backend guarantees."""

    async def read_bounded(
        self,
        workspace: SandboxWorkspace,
        path: Path,
        *,
        user: User | str | None,
        max_bytes: int,
        timeout: float,
    ) -> bytes: ...


@runtime_checkable
class WorkspaceFilePolicyBackend(Protocol):
    def bind_file_policy(
        self, prepared: PreparedManifest, *, origin: Path, settings_origin: Path
    ) -> None: ...


@runtime_checkable
class WorkspaceFileOperationsBackend(Protocol):
    async def workspace_metadata(
        self, session, path: Path, *, user=None
    ) -> tuple[str, int] | None: ...
    async def chmod_workspace(self, session, path: Path, mode: int, *, user=None) -> None: ...
    async def remove_empty_directory(self, session, path: Path, *, user=None) -> None: ...


@runtime_checkable
class PackagePublicationBackend(Protocol):
    async def publish_directory(self, session, source: Path, destination: Path) -> Any: ...


@runtime_checkable
class CommandEnvironmentBackend(Protocol):
    async def prepare_command_environment(
        self, session, command: str, values
    ) -> tuple[str, Path]: ...
    async def cleanup_command_environment(self, session, path: Path) -> None: ...


@runtime_checkable
class PackageSetupBackend(Protocol):
    def package_setup_scope(self, session, root: Path) -> AbstractAsyncContextManager[None]: ...


class BackendControlError(SandboxSessionError):
    """A required compute boundary is unsupported or was not confirmed."""


def validate_bounded_read_limits(max_bytes: int, timeout: float) -> None:
    """Reject invalid limits before a reader can start or inspect compute."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("bounded read max_bytes must be a positive integer")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("bounded read timeout must be finite and positive")


def _backend_control_type(backend: str) -> type[BackendControl] | None:
    if backend == "unix-local":
        from .macos_control import UnixLocalBackendControl

        return UnixLocalBackendControl
    if backend == "docker":
        from .docker_control import DockerBackendControl

        return DockerBackendControl
    if backend == "e2b":
        from .e2b_control import E2BBackendControl

        return E2BBackendControl
    if backend == "apple-container":
        from .apple_container_control import AppleContainerBackendControl

        return AppleContainerBackendControl
    if backend == "quicksand":
        from .quicksand_control import QuicksandBackendControl

        return QuicksandBackendControl
    if backend == "vercel":
        from .vercel_control import VercelBackendControl

        return VercelBackendControl
    if backend == "modal":
        from .modal_control import ModalBackendControl

        return ModalBackendControl
    if backend == "blaxel":
        from .blaxel_control import BlaxelBackendControl

        return BlaxelBackendControl
    if backend == "daytona":
        from .daytona_control import DaytonaBackendControl

        return DaytonaBackendControl
    if backend == "cloudflare":
        from .cloudflare_control import CloudflareBackendControl

        return CloudflareBackendControl
    return None


def execution_identity_for(backend: str) -> BackendExecutionIdentity:
    """Read defaults before agent construction, without allocating compute."""
    if backend == "unix-local":
        return BackendExecutionIdentity()
    adapter = _backend_control_type(backend)
    return adapter.execution_identity if adapter is not None else BackendExecutionIdentity()


def backend_control_for(plan: ExecutionPlan) -> BackendControl:
    """Select implemented controls for creation or saved-owner cleanup."""
    adapter = _backend_control_type(plan.backend)
    if adapter is None:
        raise BackendControlError(f"{plan.backend} has no version 1 backend control adapter")
    return adapter(plan)


def prepare_backend_plan(
    policy, state, *, prepared_plan: ExecutionPlan | None = None
) -> tuple[ExecutionPlan, BackendControl]:
    """Compile only implemented paths; never silently substitute open compute."""
    if policy.enhancement is None:
        raise ValueError("backend enhancement controls require sandbox.version: 1")
    config = prepared_plan.config if prepared_plan is not None else policy.enhancement
    backend = state.backend
    configs = (
        (config, *(bound.config for bound in prepared_plan.authority_bounds))
        if prepared_plan
        else (config,)
    )
    if backend != "vercel" and any(
        any(stage.subnets is not None for stage in (item.network.setup, item.network.run))
        or any(binding.delivery == "provider_native" for binding in item.credentials)
        for item in configs
    ):
        raise BackendControlError("native subnets and provider credential delivery require Vercel")
    from .git_materialization import declared_git_sources, git_url

    git_sources = tuple(declared_git_sources(policy.raw))
    for source in git_sources:
        git_url(source)
    if config.network.transport == "proxy_relay" and backend not in RELAY_BACKENDS:
        raise BackendControlError(f"{backend} has no verified stdio proxy relay")
    if git_sources and config.network.transport not in {"auto", "proxy", "proxy_relay"}:
        raise BackendControlError(
            "Git sources require ForcedProxy SETUP; HostToolsOnly cannot fetch Git"
        )
    if git_sources and config.network.setup.mode == "disabled":
        raise BackendControlError("Git sources require an enabled SETUP network policy")
    if prepared_plan is not None and prepared_plan.backend != backend:
        raise BackendControlError("constrained plan belongs to a different backend")
    plan, adapter = _prepare_backend(policy, config, prepared_plan, backend, git_sources)
    if git_sources and plan.network_path != "ForcedProxy":
        raise BackendControlError(
            "Git sources require a verified ForcedProxy SETUP; "
            f"{backend} resolved {plan.network_path}"
        )
    return plan, adapter


def _prepare_backend(policy, config, prepared_plan, backend, git_sources):
    if backend == "unix-local":
        from .macos_control import prepare_unix_local_plan

        return prepare_unix_local_plan(policy, config, prepared_plan)
    if backend == "e2b":
        return _prepare_e2b(policy, config, prepared_plan)
    if backend == "apple-container":
        from .apple_container_control import prepare_apple_container_plan

        return prepare_apple_container_plan(policy, config, prepared_plan)
    if backend == "quicksand":
        from .quicksand_control import prepare_quicksand_plan

        return prepare_quicksand_plan(policy, config, prepared_plan)
    if backend == "vercel":
        from .vercel_control import prepare_vercel_plan

        return prepare_vercel_plan(policy, config, prepared_plan)
    if backend == "modal":
        from .modal_control import prepare_modal_plan

        return prepare_modal_plan(policy, config, prepared_plan)
    if backend == "blaxel":
        from .blaxel_control import prepare_blaxel_plan

        return prepare_blaxel_plan(policy, config, prepared_plan)
    if backend == "daytona":
        from .daytona_control import prepare_daytona_plan

        return prepare_daytona_plan(policy, config, prepared_plan)
    if backend == "cloudflare":
        from .cloudflare_control import prepare_cloudflare_plan

        return prepare_cloudflare_plan(policy, config, prepared_plan)
    if backend != "docker":
        raise BackendControlError(
            f"{backend} has no verified version 1 network/process-domain adapter"
        )
    if config.network.transport == "native":
        raise BackendControlError(
            "Docker has no native L7 policy; use the forced proxy or HostToolsOnly"
        )
    if config.network.transport == "proxy_relay" and config.network.gateway_rules:
        raise BackendControlError("Docker proxy_relay transport does not support gatewayRules")
    if config.limits.require_native_expiry:
        raise BackendControlError("Docker has no native expiry independent of the Koder process")
    steps = (
        *config.bootstrap,
        *(step for package in config.capabilities for step in package.setup),
    )
    needs_proxy = (
        bool(git_sources)
        or any(step.kind == "command" and step.network == "proxy" for step in steps)
        or any(binding.kind == "sandbox_env" for binding in config.credentials)
    )
    path = (
        "ForcedProxy"
        if config.network.transport in {"proxy", "proxy_relay"}
        or (config.network.transport == "auto" and needs_proxy)
        else "HostToolsOnly"
    )
    if prepared_plan is not None:
        if prepared_plan.network_path not in {"ForcedProxy", "HostToolsOnly"}:
            raise BackendControlError("constrained Docker network path is unsupported")
        path = prepared_plan.network_path
    if path == "HostToolsOnly" and needs_proxy:
        if git_sources:
            raise BackendControlError(
                "Git sources require Docker ForcedProxy SETUP; HostToolsOnly cannot fetch Git"
            )
        raise BackendControlError(
            "HostToolsOnly cannot run a bootstrap command requiring proxy networking"
        )
    raw = policy.raw
    options = raw.get("clientOptions", {})
    if raw.get("exposedPorts") or options.get("exposed_ports"):
        raise BackendControlError("Docker HostToolsOnly cannot expose ports with network_mode=none")
    if options.get("network_mode") not in {None, "none"}:
        raise BackendControlError("Docker HostToolsOnly requires network_mode=none")
    plan = (
        replace(prepared_plan, backend=backend, config=config, network_path=path)
        if prepared_plan is not None
        else ExecutionPlan(backend, sandbox_policy_digest(policy), config, path)
    )
    return plan, backend_control_for(plan)


def _prepare_e2b(policy, config, prepared_plan):
    from .e2b_control import resource_values, select_template

    if policy.raw.get("runAs") not in {None, "koder-workload"}:
        raise BackendControlError(
            "E2B version 1 requires its unprivileged koder-workload user; privileged installation is unsupported"
        )
    resource_values(config.limits.resources)
    steps = (
        *config.bootstrap,
        *(step for package in config.capabilities for step in package.setup),
    )
    path = (
        "ForcedProxy"
        if config.network.proxy_route is not None or relay_requested(policy, config)
        else "HostToolsOnly"
    )
    if prepared_plan is not None:
        path = prepared_plan.network_path
    if config.network.transport == "native" or path not in {"HostToolsOnly", "ForcedProxy"}:
        raise BackendControlError(
            "E2B version 1 requires HostToolsOnly or a forced proxy (proxyRoute or stdio relay)"
        )
    if config.network.gateway_rules and (
        config.network.proxy_route is None or config.network.transport == "proxy_relay"
    ):
        raise BackendControlError("E2B proxy_relay transport does not support gatewayRules")
    if path == "HostToolsOnly" and (
        any(step.kind == "command" and step.network == "proxy" for step in steps)
        or any(binding.kind == "sandbox_env" for binding in config.credentials)
    ):
        raise BackendControlError("E2B HostToolsOnly cannot provide guest proxy networking")
    options = policy.raw.get("clientOptions", {})
    select_template(options.get("sandbox_type"), options.get("template"))
    if options.get("mcp") is not None:
        raise BackendControlError("E2B clientOptions.mcp bypasses managed MCP and is unsupported")
    if policy.raw.get("exposedPorts") or options.get("exposed_ports"):
        raise BackendControlError("E2B version 1 does not expose public ports")
    for name, expected in (
        ("allow_internet_access", False),
        ("on_timeout", "kill"),
        ("auto_resume", False),
        ("pause_on_exit", False),
        ("secure", True),
        ("workspace_persistence", "tar"),
    ):
        if name in options and options[name] != expected:
            raise BackendControlError(f"E2B version 1 requires clientOptions.{name}={expected}")
    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan is not None
        else ExecutionPlan("e2b", sandbox_policy_digest(policy), config, path)
    )
    return plan, backend_control_for(plan)
