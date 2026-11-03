"""Helpers for local sandbox policy settings and status."""

from __future__ import annotations

import json
import os
import shutil
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from koder_agent.harness.managed_settings import load_managed_settings, managed_settings_path
from koder_agent.harness.paths import harness_home_dir, settings_path
from koder_agent.harness.permissions.rules import match_permission_rule, parse_permission_rule
from koder_agent.harness.sandbox.backend import SandboxBackendStatus
from koder_agent.harness.sandbox.config import SANDBOX_KEYS, normalize_sandbox_source
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.registry import get_backend_statuses, normalize_backend_id

_UNSET = object()
_ACTIVE_SANDBOX_SETTINGS = ContextVar("active_agent_sandbox_settings", default=None)


@dataclass(frozen=True)
class AgentSandboxSettingsContext:
    origin: Path
    settings_origin: Path
    overrides: Any = field(repr=False)


def current_sandbox_settings_context():
    return _ACTIVE_SANDBOX_SETTINGS.get()


def inherited_settings_origin(origin):
    origin = Path(origin).resolve()
    context = current_sandbox_settings_context()
    return context.settings_origin if context is not None and context.origin == origin else origin


def set_sandbox_settings_context(origin, *, settings_origin=None, overrides=None):
    from copy import deepcopy

    return _ACTIVE_SANDBOX_SETTINGS.set(
        AgentSandboxSettingsContext(
            Path(origin).resolve(), Path(settings_origin or origin).resolve(), deepcopy(overrides)
        )
    )


def reset_sandbox_settings_context(token):
    try:
        _ACTIVE_SANDBOX_SETTINGS.reset(token)
    except (LookupError, ValueError):
        _ACTIVE_SANDBOX_SETTINGS.set(None)


@contextmanager
def sandbox_settings_context(origin, *, settings_origin=None, overrides=None):
    token = set_sandbox_settings_context(
        origin, settings_origin=settings_origin, overrides=overrides
    )
    try:
        yield
    finally:
        reset_sandbox_settings_context(token)


def _context_values(settings_origin, overrides):
    context = current_sandbox_settings_context()
    if settings_origin is _UNSET:
        settings_origin = context.settings_origin if context is not None else None
    if overrides is _UNSET:
        overrides = context.overrides if context is not None else None
    return settings_origin, overrides


@dataclass(frozen=True)
class SandboxSettingsState:
    """Resolved sandbox configuration for the current working directory."""

    enabled: bool
    auto_allow_bash_if_sandboxed: bool
    excluded_commands: tuple[str, ...]
    enabled_platforms: tuple[str, ...] | None
    settings_path: Path
    policy_locked: bool
    platform: str
    platform_supported: bool
    platform_enabled: bool
    dependency_errors: tuple[str, ...]
    policy_mode: str = "danger-full-access"
    backend: str = "unix-local"
    backend_available: bool = False
    backend_reason: str = "not checked"
    network_access: bool = False
    allowed_domains: tuple[str, ...] = ()
    denied_domains: tuple[str, ...] = ()
    writable_roots: tuple[str, ...] = ()
    allow_read: tuple[str, ...] = ()
    deny_read: tuple[str, ...] = ()
    allow_write: tuple[str, ...] = ()
    deny_write: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()
    policy: SandboxPolicy | None = None
    backend_statuses: tuple[SandboxBackendStatus, ...] = ()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _iter_project_settings_paths(cwd: str | Path) -> list[Path]:
    paths: list[Path] = []
    current = Path(cwd).resolve()
    home = Path.home().resolve()
    while True:
        local = current / ".koder" / "settings.local.json"
        if local.exists():
            paths.append(local)
        project = settings_path(current)
        if project.exists():
            paths.append(project)
        if current == home or current.parent == current:
            break
        if (current / ".git").exists():
            break
        current = current.parent
    return paths


def _iter_effective_sources(cwd: str | Path, settings_origin=None) -> list[Path]:
    managed = managed_settings_path()
    sources: list[Path] = []
    if managed.exists():
        sources.append(managed)
    sources.extend(_iter_project_settings_paths(cwd))
    if settings_origin is not None and Path(settings_origin).resolve() != Path(cwd).resolve():
        sources.extend(_iter_project_settings_paths(settings_origin))
    user = harness_home_dir() / "settings.json"
    if user.exists():
        sources.append(user)
    return list(dict.fromkeys(sources))


def _collect_excluded_commands(cwd: str | Path, settings_origin=None) -> tuple[str, ...]:
    seen: set[str] = set()
    collected: list[str] = []
    for path in _iter_effective_sources(cwd, settings_origin):
        sandbox = _load_json(path).get("sandbox")
        values = sandbox.get("excludedCommands") if isinstance(sandbox, dict) else None
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, str):
                continue
            normalized = value.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            collected.append(normalized)
    return tuple(collected)


def _resolve_sandbox_dict(
    cwd: str | Path, *, settings_origin=None, overrides=None
) -> dict[str, Any]:
    sources = [
        value
        for path in _iter_effective_sources(cwd, settings_origin)
        if isinstance(value := _load_json(path).get("sandbox"), dict)
    ]
    if isinstance(overrides, bool):
        overrides = {"enabled": overrides}
    authority = None
    if overrides is not None:
        if not isinstance(overrides, dict) or set(overrides) - SANDBOX_KEYS:
            raise ValueError("agent sandbox contains unsupported configuration fields")
        managed = load_managed_settings()
        authority = managed.data.get("sandbox") if managed.valid else None
        if (
            isinstance(authority, dict)
            and authority.get("enabled") is False
            and overrides.get("enabled", True) is True
        ):
            raise ValueError("managed settings disable the requested agent sandbox")
    precedence = [
        *([authority] if isinstance(authority, dict) else []),
        *([overrides] if overrides is not None else []),
        *sources,
    ]
    version = next((source["version"] for source in precedence if "version" in source), None)
    enhanced = version == 1
    inherited_hosts = None
    for source in precedence:
        network = source.get("network")
        if isinstance(network, dict) and "allowedHosts" in network:
            inherited_hosts = network["allowedHosts"]
            break
        if "allowedDomains" in source:
            inherited_hosts = source["allowedDomains"]
            break

    def normalize(source):
        return normalize_sandbox_source(
            source, enhanced=enhanced, inherited_allowed_domains=inherited_hosts
        )

    def merge(target, source):
        for key, value in normalize(source).items():
            if key not in SANDBOX_KEYS:
                continue
            if enhanced and key == "network":
                network = {**target.get("network", {}), **value}
                if isinstance(value.get("setup"), dict):
                    network["setup"] = {
                        **target.get("network", {}).get("setup", {}),
                        **value["setup"],
                    }
                target[key] = network
            else:
                target[key] = value

    resolved: dict[str, Any] = {}
    for source in reversed(sources):
        merge(resolved, source)
    excluded = _collect_excluded_commands(cwd, settings_origin)
    if excluded:
        resolved["excludedCommands"] = list(excluded)
    if overrides is not None:
        # SDK manifests and provider options are complete per-agent values,
        # avoiding accidental cross-provider or cross-workspace field merging.
        if "backend" in overrides and normalize_backend_id(
            overrides["backend"]
        ) != normalize_backend_id(resolved.get("backend")):
            resolved.pop("clientOptions", None)
        resolved["enabled"] = True
        merge(resolved, overrides)
        if isinstance(authority, dict):
            merge(resolved, authority)
    return resolved


def _local_settings_path(cwd: str | Path) -> Path:
    return Path(cwd).resolve() / ".koder" / "settings.local.json"


def _detect_platform() -> str:
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        if "WSL_DISTRO_NAME" in os.environ or "WSL_INTEROP" in os.environ:
            return "wsl"
        return "linux"
    if sys.platform.startswith("win"):
        return "windows"
    return sys.platform


def _is_supported_platform(platform: str) -> bool:
    if platform in {"macos", "linux"}:
        return True
    if platform == "wsl":
        return "WSL_INTEROP" in os.environ
    return False


def _check_dependencies(platform: str) -> tuple[str, ...]:
    if platform not in {"linux", "wsl"}:
        return ()
    missing: list[str] = []
    if shutil.which("bwrap") is None:
        missing.append("bubblewrap")
    if shutil.which("socat") is None:
        missing.append("socat")
    return tuple(missing)


def _normalize_enabled_platforms(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        return None
    normalized = [str(item).strip().lower() for item in value if str(item).strip()]
    return tuple(normalized)


def resolve_sandbox_policy(
    cwd: str | Path, *, settings_origin=_UNSET, overrides=_UNSET
) -> SandboxPolicy:
    """Read policy with active agent defaults, without probing compute providers.

    Explicit None source/override values bypass the corresponding scoped default.
    """
    settings_origin, overrides = _context_values(settings_origin, overrides)
    return SandboxPolicy.from_config(
        _resolve_sandbox_dict(cwd, settings_origin=settings_origin, overrides=overrides)
    )


def agent_sandbox_options(definition=None, *, origin=None, settings_origin=None):
    options = {}
    if settings_origin is not None and (
        origin is None or Path(settings_origin).resolve() != Path(origin).resolve()
    ):
        options["settings_origin"] = settings_origin
    override = getattr(definition, "sandbox", None)
    if override is not None:
        options["overrides"] = override
    return options


async def create_sandbox_for_agent(
    *,
    origin: Path,
    history,
    tools,
    history_factory=None,
    settings_origin=_UNSET,
    overrides=_UNSET,
    control_runtime=None,
):
    """Keep SDK workspace imports and provider probes out of ordinary host mode."""
    from koder_agent.utils.async_tasks import run_sync_owned

    settings_origin, overrides = _context_values(settings_origin, overrides)

    history_id = getattr(history, "session_id", None)
    if settings_origin is None and isinstance(history_id, str) and history_id:
        from koder_agent.harness.sandbox.profile import remembered_settings_origin

        settings_origin = await run_sync_owned(remembered_settings_origin, origin, history_id)
    policy = await run_sync_owned(
        resolve_sandbox_policy, origin, settings_origin=settings_origin, overrides=overrides
    )
    from koder_agent.harness.sandbox.control import current_workspace_owner

    parent = current_workspace_owner()
    if (
        parent is not None
        and parent.policy.enhancement is not None
        and (
            not policy.enabled
            or policy.enhancement is None
            or policy.raw.get("executionMode") == "shell"
        )
    ):
        raise PermissionError(
            "a controlled sandbox parent cannot delegate into an uncontrolled host or legacy workspace"
        )
    if not policy.enabled or policy.raw.get("executionMode") == "shell":
        return None
    if history is None and history_factory is not None:
        history = history_factory()
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

    return await ManagedSandbox.from_settings(
        origin=origin,
        history=history,
        allowed_tools=tools,
        settings_origin=settings_origin,
        overrides=overrides,
        control_runtime=control_runtime,
    )


def resolve_sandbox_settings(
    cwd: str | Path, *, settings_origin=_UNSET, overrides=_UNSET
) -> SandboxSettingsState:
    policy = resolve_sandbox_policy(cwd, settings_origin=settings_origin, overrides=overrides)
    platform = _detect_platform()
    enabled_platforms = policy.enabled_platforms
    platform_supported = _is_supported_platform(platform)
    platform_enabled = enabled_platforms is None or platform in enabled_platforms
    managed = load_managed_settings()
    managed_sandbox = managed.data.get("sandbox") if managed.valid else None
    policy_locked = False
    if isinstance(managed_sandbox, dict):
        policy_locked = any(
            key in managed_sandbox
            for key in (
                "enabled",
                "mode",
                "backend",
                "networkAccess",
                "version",
                "network",
                "credentials",
                "bootstrap",
                "limits",
                "writableRoots",
                "allowRead",
                "denyRead",
                "allowWrite",
                "denyWrite",
                "protectedPaths",
                "autoAllowBashIfSandboxed",
            )
        )

    backend = normalize_backend_id(policy.backend)
    client_options = policy.raw.get("clientOptions")
    backend_statuses = tuple(
        get_backend_statuses(
            backend, client_options=client_options if isinstance(client_options, dict) else None
        )
    )
    backend_status = next(
        (status for status in backend_statuses if status.backend_id == backend),
        None,
    )
    backend_available = bool(backend_status and backend_status.available)
    backend_reason = backend_status.reason if backend_status else "unknown backend"

    dependency_errors = _check_dependencies(platform)
    if backend_status and backend_status.dependency_errors:
        dependency_errors = (*dependency_errors, *backend_status.dependency_errors)

    return SandboxSettingsState(
        enabled=policy.enabled,
        auto_allow_bash_if_sandboxed=policy.auto_allow_bash_if_sandboxed,
        excluded_commands=policy.excluded_commands,
        enabled_platforms=enabled_platforms,
        settings_path=_local_settings_path(cwd),
        policy_locked=policy_locked,
        platform=platform,
        platform_supported=platform_supported,
        platform_enabled=platform_enabled,
        dependency_errors=dependency_errors,
        policy_mode=policy.mode,
        backend=backend,
        backend_available=backend_available,
        backend_reason=backend_reason,
        network_access=policy.network_access,
        allowed_domains=policy.allowed_domains,
        denied_domains=policy.denied_domains,
        writable_roots=policy.writable_roots,
        allow_read=policy.allow_read,
        deny_read=policy.deny_read,
        allow_write=policy.allow_write,
        deny_write=policy.deny_write,
        protected_paths=policy.protected_paths,
        policy=policy,
        backend_statuses=backend_statuses,
    )


def is_excluded_command(command: str, *, cwd: str | Path) -> bool:
    for pattern in resolve_sandbox_settings(cwd).excluded_commands:
        if match_permission_rule(parse_permission_rule(pattern), command):
            return True
    return False


def update_local_sandbox_settings(
    cwd: str | Path,
    *,
    enabled: bool | None = None,
    backend: str | None = None,
    auto_allow_bash_if_sandboxed: bool | None = None,
) -> Path:
    target = _local_settings_path(cwd)
    loaded = _load_json(target) if target.exists() else {}
    sandbox = loaded.get("sandbox")
    if not isinstance(sandbox, dict):
        sandbox = {}
    if enabled is not None:
        sandbox["enabled"] = enabled
        if enabled is False:
            sandbox["mode"] = "danger-full-access"
        else:
            sandbox["mode"] = "workspace-write"
    if backend is not None:
        sandbox["backend"] = normalize_backend_id(backend)
    if auto_allow_bash_if_sandboxed is not None:
        sandbox["autoAllowBashIfSandboxed"] = auto_allow_bash_if_sandboxed
    loaded["sandbox"] = sandbox
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(loaded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def add_excluded_command(cwd: str | Path, command_pattern: str) -> tuple[Path, str]:
    target = _local_settings_path(cwd)
    loaded = _load_json(target) if target.exists() else {}
    sandbox = loaded.get("sandbox")
    if not isinstance(sandbox, dict):
        sandbox = {}
    existing = sandbox.get("excludedCommands")
    values = [str(value).strip() for value in existing] if isinstance(existing, list) else []
    normalized = command_pattern.strip()
    if normalized and normalized not in values:
        values.append(normalized)
    sandbox["excludedCommands"] = values
    loaded["sandbox"] = sandbox
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(loaded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target, normalized
