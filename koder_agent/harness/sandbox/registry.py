"""Lazy sandbox backend registry for OpenAI Agents SDK sandboxes."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable

from .backend import SandboxBackendCapabilities, SandboxBackendStatus
from .provider_options import build_options, resolve_environment_references

DEFAULT_BACKEND_ID = "unix-local"
BACKEND_ALIASES = {
    "local": "unix-local",
    "sdk-unix-local": "unix-local",
    "unix-local": "unix-local",
    "sdk-docker": "docker",
    "docker": "docker",
    "apple-container": "apple-container",
    "apple_container": "apple-container",
    "sdk-apple-container": "apple-container",
    "quicksand": "quicksand",
    "sdk-quicksand": "quicksand",
    "sdk-cloudflare": "cloudflare",
    "cloudflare": "cloudflare",
    "sdk-e2b": "e2b",
    "e2b": "e2b",
    "sdk-modal": "modal",
    "modal": "modal",
    "sdk-vercel": "vercel",
    "vercel": "vercel",
    "sdk-blaxel": "blaxel",
    "blaxel": "blaxel",
    "sdk-daytona": "daytona",
    "daytona": "daytona",
}


@dataclass(frozen=True)
class BackendSpec:
    backend_id: str
    module: str
    client_class: str
    options_class: str | None = None
    dependency_modules: tuple[str, ...] = ()
    credential_groups: tuple[tuple[str, ...], ...] = ()
    setup_hint: str | None = None
    validation_tier: str = "mocked-unit"
    capabilities: SandboxBackendCapabilities = SandboxBackendCapabilities()
    availability_check: Callable[[], tuple[bool, str | None]] | None = None


def _check_unix_local() -> tuple[bool, str | None]:
    if sys.platform == "win32":
        return False, "Unix local sandbox is not supported on native Windows"
    if sys.platform == "darwin":
        if shutil.which("sandbox-exec") is None:
            return False, "missing /usr/bin/sandbox-exec"
        return True, None
    # On non-darwin POSIX hosts (Linux, *BSD) the SDK unix_local backend returns
    # the command unchanged — it applies NO kernel confinement. Reporting the
    # backend as available here would let Koder claim sandboxed:true with zero
    # confinement (finding #1). Fail closed: mark it unavailable so callers must
    # pick a real sandbox backend or disable the sandbox explicitly.
    return (
        False,
        "unix-local backend provides no kernel confinement on this platform; "
        "use a real sandbox backend (docker/e2b/modal/…) or disable the sandbox",
    )


def _check_docker_daemon() -> tuple[bool, str | None]:
    docker = shutil.which("docker")
    if docker is None:
        return False, "docker CLI not found"
    try:
        subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception as exc:
        return False, f"docker daemon unavailable: {exc}"
    return True, None


def _check_apple_container() -> tuple[bool, str | None]:
    hint = "Run 'container system start' on an Apple silicon Mac (macOS 26+)"
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False, f"Apple container requires Apple silicon macOS; {hint}"
    binary = shutil.which("container")
    if binary is None:
        return False, f"container CLI not found; {hint}"
    try:
        subprocess.run([binary, "system", "status"], check=True, capture_output=True, timeout=3)
    except Exception:
        return False, f"container system service is not running; {hint}"
    return True, None


def _modal_auth_configured() -> bool:
    try:
        modal_config = importlib.import_module("modal.config").config
        return bool(modal_config.get("token_id") and modal_config.get("token_secret"))
    except Exception:
        return False


def _check_modal_auth() -> tuple[bool, str | None]:
    if _modal_auth_configured():
        return True, None
    return False, "missing Modal credentials; run `python -m modal setup` or `modal token new`"


BACKEND_SPECS: tuple[BackendSpec, ...] = (
    BackendSpec(
        backend_id="unix-local",
        module="agents.sandbox.sandboxes.unix_local",
        client_class="UnixLocalSandboxClient",
        options_class="UnixLocalSandboxClientOptions",
        setup_hint=(
            "Requires macOS with /usr/bin/sandbox-exec; version 1 controls also require "
            "the optional signed Koder runtime on macOS 27+."
        ),
        validation_tier="required-local-smoke",
        availability_check=_check_unix_local,
        capabilities=SandboxBackendCapabilities(
            supports_shell=True,
            supports_filesystem=True,
            supports_pty="yes",
            supports_background=False,
            supports_host_process_isolation="unsupported",
            supports_workspace_isolation="not-proven",
            supports_repository_sync="not-applicable-host-workspace",
            supports_read_only_filesystem="not-proven",
            supports_network_policy="unsupported",
            supports_domain_policy="unsupported",
            supports_protected_paths="unsupported",
        ),
    ),
    BackendSpec(
        backend_id="docker",
        module="agents.sandbox.sandboxes.docker",
        client_class="DockerSandboxClient",
        options_class="DockerSandboxClientOptions",
        setup_hint="Install the Python docker package and start a reachable Docker daemon.",
        validation_tier="required-when-available",
        availability_check=_check_docker_daemon,
        capabilities=SandboxBackendCapabilities(
            supports_shell=True,
            supports_filesystem=True,
            supports_pty="yes",
            supports_background=False,
            supports_host_process_isolation="container",
            supports_workspace_isolation="not-proven",
            supports_repository_sync="unsupported",
            supports_read_only_filesystem="not-proven",
            supports_network_policy="enforced",
            supports_domain_policy="unsupported",
            supports_protected_paths="unsupported",
        ),
    ),
    BackendSpec(
        backend_id="cloudflare",
        module="agents.extensions.sandbox.cloudflare",
        client_class="CloudflareSandboxClient",
        options_class="CloudflareSandboxClientOptions",
        credential_groups=(("CLOUDFLARE_SANDBOX_WORKER_URL",),),
        setup_hint="Set CLOUDFLARE_SANDBOX_WORKER_URL and optional CLOUDFLARE_SANDBOX_API_KEY.",
        validation_tier="credential-gated-live-smoke",
    ),
    BackendSpec(
        backend_id="e2b",
        module="agents.extensions.sandbox.e2b",
        client_class="E2BSandboxClient",
        options_class="E2BSandboxClientOptions",
        credential_groups=(("E2B_API_KEY",),),
        setup_hint="Set E2B_API_KEY and optional KODER_SANDBOX_E2B_TYPE.",
        validation_tier="credential-gated-live-smoke",
        capabilities=SandboxBackendCapabilities(
            supports_shell=True,
            supports_filesystem=True,
            supports_pty="unknown",
            supports_background=False,
            supports_host_process_isolation="remote-sandbox",
            supports_workspace_isolation="not-proven",
            supports_repository_sync="unsupported",
            supports_read_only_filesystem="not-proven",
            supports_network_policy="enforced",
            supports_domain_policy="unsupported",
            supports_protected_paths="unsupported",
        ),
    ),
    BackendSpec(
        backend_id="modal",
        module="agents.extensions.sandbox.modal",
        client_class="ModalSandboxClient",
        options_class="ModalSandboxClientOptions",
        setup_hint=(
            "Install the Modal sandbox extra and run `python -m modal setup` or `modal token new`; "
            "optional KODER_SANDBOX_MODAL_APP_NAME sets the Modal app name."
        ),
        validation_tier="credential-gated-live-smoke",
        availability_check=_check_modal_auth,
    ),
    BackendSpec(
        backend_id="vercel",
        module="agents.extensions.sandbox.vercel",
        client_class="VercelSandboxClient",
        options_class="VercelSandboxClientOptions",
        credential_groups=(("VERCEL_TOKEN", "VERCEL_OIDC_TOKEN"),),
        setup_hint=(
            "Set VERCEL_OIDC_TOKEN, or VERCEL_TOKEN with "
            "KODER_SANDBOX_VERCEL_PROJECT_ID and KODER_SANDBOX_VERCEL_TEAM_ID. "
            "VERCEL_PROJECT_ID and VERCEL_TEAM_ID are also accepted."
        ),
        validation_tier="credential-gated-live-smoke",
        capabilities=SandboxBackendCapabilities(
            supports_pty="yes",
            supports_host_process_isolation="remote-sandbox",
            supports_network_policy="enforced",
            supports_domain_policy="allow-list",
        ),
    ),
    BackendSpec(
        backend_id="blaxel",
        module="agents.extensions.sandbox.blaxel",
        client_class="BlaxelSandboxClient",
        options_class="BlaxelSandboxClientOptions",
        dependency_modules=("blaxel.core.sandbox",),
        credential_groups=(("BL_API_KEY",), ("BL_WORKSPACE",)),
        setup_hint="Use Koder's blaxel extra without the default-runtime dependency group; set BL_API_KEY and BL_WORKSPACE.",
        validation_tier="credential-gated-live-smoke",
    ),
    BackendSpec(
        backend_id="daytona",
        module="agents.extensions.sandbox.daytona",
        client_class="DaytonaSandboxClient",
        options_class="DaytonaSandboxClientOptions",
        dependency_modules=("daytona",),
        credential_groups=(("DAYTONA_API_KEY",),),
        setup_hint="Use Koder's daytona extra without the default-runtime dependency group; set DAYTONA_API_KEY and optionally DAYTONA_API_URL.",
        validation_tier="credential-gated-live-smoke",
    ),
)

BACKEND_SPECS += (
    BackendSpec(
        backend_id="apple-container",
        module="koder_agent.harness.sandbox.apple_container_sdk",
        client_class="AppleContainerSandboxClient",
        options_class="AppleContainerSandboxClientOptions",
        setup_hint="Install Apple's container CLI and run 'container system start' "
        "on an Apple silicon Mac (macOS 26+).",
        validation_tier="required-when-available",
        availability_check=_check_apple_container,
        capabilities=SandboxBackendCapabilities(
            supports_shell=True,
            supports_filesystem=True,
            supports_pty="unsupported",
            supports_background=False,
        ),
    ),
)


def _check_quicksand_availability(client_options: dict | None = None) -> tuple[bool, str | None]:
    from .quicksand_platform import check_quicksand

    opts = client_options or {}
    allow_sw = bool(opts.get("allow_software_emulation") or opts.get("allowSoftwareEmulation"))
    return check_quicksand(allow_software_emulation=allow_sw)


def _run_availability_check(check, client_options: dict | None) -> tuple[bool, str | None]:
    import inspect

    try:
        sig = inspect.signature(check)
        accepts_arg = any(
            param.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
            for param in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_arg = False
    return check(client_options) if accepts_arg else check()


BACKEND_SPECS += (
    BackendSpec(
        backend_id="quicksand",
        module="koder_agent.harness.sandbox.quicksand_sdk",
        client_class="QuicksandSandboxClient",
        options_class="QuicksandSandboxClientOptions",
        dependency_modules=("quicksand_core",),
        setup_hint="Install the quicksand extra with a native-architecture Python; the "
        "default ubuntu image comes from https://microsoft.github.io/quicksand/simple/.",
        validation_tier="required-when-available",
        availability_check=_check_quicksand_availability,
        capabilities=SandboxBackendCapabilities(
            supports_shell=True,
            supports_filesystem=True,
            supports_pty="unsupported",
            supports_background=False,
        ),
    ),
)
BACKEND_IDS = tuple(spec.backend_id for spec in BACKEND_SPECS)
_SPECS_BY_ID = {spec.backend_id: spec for spec in BACKEND_SPECS}


def normalize_backend_id(backend_id: str | None) -> str:
    normalized = str(backend_id or DEFAULT_BACKEND_ID).strip().lower()
    if not normalized or normalized == "auto":
        return DEFAULT_BACKEND_ID
    return BACKEND_ALIASES.get(normalized, normalized)


def get_backend_spec(backend_id: str) -> BackendSpec | None:
    return _SPECS_BY_ID.get(normalize_backend_id(backend_id))


def _import_backend(spec: BackendSpec) -> tuple[bool, tuple[str, ...]]:
    try:
        for dependency in spec.dependency_modules:
            importlib.import_module(dependency)
        module = importlib.import_module(spec.module)
        getattr(module, spec.client_class)
        if spec.options_class:
            getattr(module, spec.options_class)
    except Exception as exc:
        return False, (f"{spec.module}: {type(exc).__name__}",)
    return True, ()


def _credential_errors(spec: BackendSpec, client_options: dict | None = None) -> tuple[str, ...]:
    errors: list[str] = []
    configured_worker = (
        (client_options or {}).get("worker_url") if spec.backend_id == "cloudflare" else None
    )
    if isinstance(configured_worker, dict) and set(configured_worker) == {"$env"}:
        name = configured_worker["$env"]
        configured_worker = os.environ.get(name) if isinstance(name, str) else None
    for group in spec.credential_groups:
        if (
            group == ("CLOUDFLARE_SANDBOX_WORKER_URL",)
            and isinstance(configured_worker, str)
            and configured_worker
        ):
            continue
        if not any(os.environ.get(name) for name in group):
            errors.append("missing " + " or ".join(group))
    if spec.backend_id == "vercel" and not errors:
        from vercel.oidc.credentials import get_credentials

        options = client_options or {}
        try:
            get_credentials(
                token=os.environ.get("VERCEL_TOKEN"),
                **resolve_environment_references(
                    {key: options.get(key, value) for key, value in _vercel_scope().items()}
                ),
            )
        except Exception:
            errors.append(
                "Vercel credentials need project and team IDs; configure "
                "KODER_SANDBOX_VERCEL_PROJECT_ID and KODER_SANDBOX_VERCEL_TEAM_ID "
                "or a VERCEL_OIDC_TOKEN containing that scope"
            )
    return tuple(errors)


def _vercel_scope() -> dict[str, str | None]:
    return {
        "project_id": os.environ.get("KODER_SANDBOX_VERCEL_PROJECT_ID")
        or os.environ.get("VERCEL_PROJECT_ID"),
        "team_id": os.environ.get("KODER_SANDBOX_VERCEL_TEAM_ID")
        or os.environ.get("VERCEL_TEAM_ID"),
    }


def get_backend_status(
    backend_id: str,
    *,
    selected: bool = False,
    client_options: dict | None = None,
    conformance_report_dir=None,
) -> SandboxBackendStatus:
    backend_id = normalize_backend_id(backend_id)
    spec = get_backend_spec(backend_id)
    if spec is None:
        return SandboxBackendStatus(
            backend_id=backend_id,
            selected=selected,
            available=False,
            reason="unknown backend",
            setup_hint="Choose one of: " + ", ".join(BACKEND_IDS),
        )

    imported, dependency_errors = _import_backend(spec)
    credential_errors = _credential_errors(spec, client_options) if imported else ()
    availability_error: str | None = None
    if imported and spec.availability_check is not None:
        ok, availability_error = _run_availability_check(spec.availability_check, client_options)
        if not ok and availability_error:
            dependency_errors = (*dependency_errors, availability_error)

    available = imported and not dependency_errors and not credential_errors
    if available:
        reason = "available"
    elif dependency_errors:
        reason = dependency_errors[0]
    elif credential_errors:
        reason = credential_errors[0]
    else:
        reason = availability_error or "unavailable"

    from .conformance.contracts import conformance_validation_tier

    tier = conformance_validation_tier(backend_id, conformance_report_dir) or spec.validation_tier
    return SandboxBackendStatus(
        backend_id=backend_id,
        selected=selected,
        available=available,
        reason=reason,
        dependency_errors=dependency_errors,
        credential_errors=credential_errors,
        capabilities=spec.capabilities,
        validation_tier=tier,
        setup_hint=spec.setup_hint,
    )


def select_backend_id(requested: str | None) -> str:
    return normalize_backend_id(requested)


def get_backend_statuses(
    requested: str | None = None, *, client_options: dict | None = None
) -> list[SandboxBackendStatus]:
    selected = select_backend_id(requested)
    return [
        get_backend_status(
            backend_id,
            selected=backend_id == selected,
            client_options=client_options if backend_id == selected else None,
        )
        for backend_id in BACKEND_IDS
    ]


def create_backend_client_and_options(
    backend_id: str, *, policy=None, dependencies=None
) -> tuple[Any, Any]:
    """Instantiate an SDK sandbox client and options for execution."""

    spec = get_backend_spec(backend_id)
    if spec is None:
        raise ValueError(f"unknown sandbox backend: {backend_id}")
    module = importlib.import_module(spec.module)
    client_class = getattr(module, spec.client_class)
    options_class = getattr(module, spec.options_class) if spec.options_class else None

    backend_id = normalize_backend_id(backend_id)
    client_args = ()
    client_kwargs = {}
    defaults = {}
    if backend_id == "unix-local":
        from .unix_compat import snapshot_mode_client

        client_class = snapshot_mode_client(client_class)
        client_kwargs["inherit_host_environment"] = False
    elif backend_id == "docker":
        docker = importlib.import_module("docker")
        client_args = (docker.from_env(),)
        defaults = {
            "image": os.environ.get("KODER_SANDBOX_DOCKER_IMAGE", "python:3.13-slim"),
            "network_mode": "none" if policy is not None and not policy.network_access else None,
        }
    elif backend_id == "apple-container":
        defaults = {
            "image": os.environ.get("KODER_SANDBOX_APPLE_CONTAINER_IMAGE", "python:3.13-slim"),
            "container_bin": shutil.which("container") or "container",
        }
    elif backend_id == "quicksand":
        defaults = {}
    elif backend_id == "cloudflare":
        defaults = {
            "worker_url": os.environ.get("CLOUDFLARE_SANDBOX_WORKER_URL", ""),
            "api_key": os.environ.get("CLOUDFLARE_SANDBOX_API_KEY"),
        }
    elif backend_id == "e2b":
        from .e2b_compat import account_aware_client

        client_class = account_aware_client(client_class)
        defaults = {
            "sandbox_type": os.environ.get(
                "KODER_SANDBOX_E2B_TYPE",
                "e2b"
                if policy is not None and policy.enhancement is not None
                else "e2b_code_interpreter",
            ),
            "allow_internet_access": True if policy is None else bool(policy.network_access),
        }
    elif backend_id == "modal":
        defaults = {"app_name": os.environ.get("KODER_SANDBOX_MODAL_APP_NAME", "koder-sandbox")}
    elif backend_id == "vercel":
        client_kwargs = {"token": os.environ.get("VERCEL_TOKEN")}
        defaults = _vercel_scope()
    elif backend_id == "blaxel":
        client_kwargs = {"token": os.environ.get("BL_API_KEY")}
    elif backend_id == "daytona":
        client_kwargs = {
            "api_key": os.environ.get("DAYTONA_API_KEY"),
            "api_url": os.environ.get("DAYTONA_API_URL"),
        }
    else:
        raise ValueError(f"unsupported sandbox backend: {backend_id}")
    options = (
        build_options(options_class, defaults=defaults, policy=policy, backend=backend_id)
        if options_class
        else None
    )
    if dependencies is not None:
        client_kwargs["dependencies"] = dependencies
    return client_class(*client_args, **client_kwargs), options
