"""Immutable, validated configuration for the enabled workspace contract."""

from __future__ import annotations

import ipaddress
import math
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal
from urllib.parse import quote, unquote

NetworkMode = Literal["disabled", "restricted", "enabled"]
Phase = Literal["setup", "run"]

ENHANCEMENT_KEYS = frozenset(
    {"version", "network", "credentials", "bootstrap", "limits", "audit", "capabilities"}
)
LEGACY_KEYS = frozenset(
    {
        "enabled",
        "mode",
        "backend",
        "networkAccess",
        "allowedDomains",
        "deniedDomains",
        "writableRoots",
        "allowRead",
        "denyRead",
        "allowWrite",
        "denyWrite",
        "protectedPaths",
        "autoAllowBashIfSandboxed",
        "excludedCommands",
        "enabledPlatforms",
        "executionMode",
        "cwd",
        "importProject",
        "exclude",
        "manifest",
        "mountCredentialExposure",
        "clientOptions",
        "exposedPorts",
        "runAs",
        "snapshot",
        "snapshotStore",
        "deferredTools",
        "skills",
        "memory",
        "compaction",
    }
)
SANDBOX_KEYS = LEGACY_KEYS | ENHANCEMENT_KEYS
# Upper-case names owned by a forced-proxy route; credentials may not bind them.
FORCED_PROXY_ENVIRONMENT = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "NODE_USE_ENV_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "CURL_HOME",
        "PIP_CERT",
        "NODE_EXTRA_CA_CERTS",
    }
)


@dataclass(frozen=True)
class NetworkRule:
    id: str
    host: str
    scheme: Literal["http", "https"] = "https"
    port: int = 443
    methods: tuple[str, ...] | None = None
    path_prefixes: tuple[str, ...] | None = None
    query_keys: tuple[str, ...] | None = None
    allowed_networks: tuple[str, ...] = ()
    connect_timeout_seconds: float = 10
    read_timeout_seconds: float = 30
    request_timeout_seconds: float = 30
    max_request_bytes: int = 1024 * 1024
    max_response_bytes: int = 10 * 1024 * 1024
    max_concurrent_requests: int = 8
    exact_paths: tuple[str, ...] | None = None


@dataclass(frozen=True)
class NetworkSubnets:
    """Native raw-IP grants, independent of host grants; denies apply to both."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()


@dataclass(frozen=True)
class StageNetworkPolicy:
    mode: NetworkMode = "disabled"
    allowed_hosts: tuple[str, ...] = ()
    denied_hosts: tuple[str, ...] = ()
    rules: tuple[NetworkRule, ...] = ()
    subnets: NetworkSubnets | None = None


@dataclass(frozen=True)
class ProxyRoute:
    bind_address: str
    advertised_address: str


@dataclass(frozen=True)
class NetworkConfig:
    run: StageNetworkPolicy = field(default_factory=StageNetworkPolicy)
    setup: StageNetworkPolicy = field(default_factory=StageNetworkPolicy)
    transport: Literal["auto", "proxy", "proxy_relay", "host_tools", "native"] = "auto"
    tls_inspection: Literal["all", "selective"] = "all"
    enforcement: Literal["required", "cooperative"] = "required"
    tool_coverage: Literal["managed", "complete"] = "managed"
    gateway_rules: tuple[str, ...] = ()
    proxy_route: ProxyRoute | None = None
    redact_compressed_echoes: bool = True
    # "ask" lets an interactive user allow an eligible denied request once or for
    # the session; ancestor layers still apply and nothing is written to settings.
    on_denied: Literal["deny", "ask"] = "deny"


@dataclass(frozen=True)
class CredentialAuth:
    type: Literal["bearer", "basic", "header", "sigv4"] = "bearer"
    header: str = "Authorization"
    username: str | None = None
    service: str | None = None
    region: str | None = None


@dataclass(frozen=True)
class CredentialBinding:
    id: str
    kind: Literal["sandbox_env", "host_auth"]
    secret_ref: str
    allowed_hosts: tuple[str, ...]
    phases: tuple[Phase, ...]
    env: str | None = None
    inject_header: bool = True
    inject_body: bool = False
    auth: CredentialAuth | None = None
    delivery: Literal["host", "provider_native"] = "host"


@dataclass(frozen=True)
class BootstrapStep:
    kind: Literal["command", "fetch_artifact"]
    network: Literal["none", "proxy", "host_tools"]
    argv: tuple[str, ...] = ()
    timeout_seconds: float = 300
    rule_id: str | None = None
    path: str | None = None
    query: tuple[tuple[str, str], ...] = ()
    sha256: str | None = None
    max_bytes: int = 10 * 1024 * 1024
    destination: str | None = None


@dataclass(frozen=True)
class ResourceLimits:
    cpu: float | None = None
    memory_mib: int | None = None
    pids: int | None = None


@dataclass(frozen=True)
class InputLimits:
    max_bytes: int = 1024 * 1024 * 1024
    max_file_bytes: int = 50 * 1024 * 1024
    max_entries: int = 20000
    staging_bytes: int = 1024 * 1024 * 1024
    timeout_seconds: float = 120


@dataclass(frozen=True)
class SandboxLimits:
    command_timeout_seconds: float = 120
    max_command_timeout_seconds: float = 600
    setup_timeout_seconds: float = 600
    workspace_idle_timeout_seconds: float = 3600
    workspace_ttl_seconds: float | None = None
    idle_network_lock_seconds: float | None = None
    max_concurrent_commands: int = 4
    resources: ResourceLimits = field(default_factory=ResourceLimits)
    inputs: InputLimits = field(default_factory=InputLimits)
    require_native_expiry: bool = False


@dataclass(frozen=True)
class AuditConfig:
    retention_days: int = 30
    max_bytes: int = 100 * 1024 * 1024
    queue_size: int = 4096
    max_event_bytes: int = 8192


@dataclass(frozen=True)
class CapabilityPackageConfig:
    id: str
    manifest_target: str | None = None
    skill_source: str | None = None
    platform: tuple[str, ...] = ()
    setup: tuple[BootstrapStep, ...] = ()
    resources: tuple[str, ...] | None = None
    require_read_only: bool = False


@dataclass(frozen=True)
class SandboxConfigV1:
    version: Literal[1] = 1
    network: NetworkConfig = field(default_factory=NetworkConfig)
    credentials: tuple[CredentialBinding, ...] = ()
    bootstrap: tuple[BootstrapStep, ...] = ()
    limits: SandboxLimits = field(default_factory=SandboxLimits)
    audit: AuditConfig = field(default_factory=AuditConfig)
    capabilities: tuple[CapabilityPackageConfig, ...] = ()


def config_digest_data(config: SandboxConfigV1) -> dict[str, Any]:
    """Preserve existing policy identities when optional features are unused."""
    data = asdict(config)
    if not config.network.gateway_rules:
        data["network"].pop("gateway_rules")
    if config.network.proxy_route is None:
        data["network"].pop("proxy_route")
    if config.network.redact_compressed_echoes:
        data["network"].pop("redact_compressed_echoes")
    if config.network.on_denied == "deny":
        data["network"].pop("on_denied")
    for phase in ("setup", "run"):
        if data["network"][phase]["subnets"] is None:
            data["network"][phase].pop("subnets")
        for rule in data["network"][phase]["rules"]:
            if rule["exact_paths"] is None:
                rule.pop("exact_paths")
    for binding in data["credentials"]:
        if binding["delivery"] == "host":
            binding.pop("delivery")
        auth = binding["auth"]
        if auth is not None and auth["type"] != "sigv4":
            for name in ("service", "region"):
                if auth[name] is None:
                    auth.pop(name)
    return data


def _object(value: Any, allowed: set[str] | frozenset[str], label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unsupported {label} fields: {', '.join(sorted(unknown))}")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise ValueError(f"{label} must be a nonempty string without control characters")
    return value


def _choice(value: Any, choices: tuple[str, ...], label: str):
    if value not in choices:
        raise ValueError(f"{label} must be one of: {', '.join(choices)}")
    return value


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _positive(value: Any, label: str, *, integer=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, int if integer else (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{label} must be a positive {'integer' if integer else 'number'}")
    return value


def _strings(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return tuple(dict.fromkeys(_text(item, label) for item in value))


def normalize_host(value: Any, label: str = "host") -> str:
    value = _text(value, label)
    if any(c in value for c in "/\\:@*?#[]%") or value != value.strip():
        raise ValueError(f"{label} requires an exact host without wildcard, URL, or port")
    try:
        host = value.removesuffix(".").encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise ValueError(f"invalid {label}") from exc
    if len(host) > 253 or any(
        not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", part) for part in host.split(".")
    ):
        raise ValueError(f"invalid {label}")
    return host


def _hosts(value: Any, label: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(normalize_host(host, label) for host in _strings(value, label)))


def _relative(value: Any, label: str) -> str:
    text = _text(value, label)
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or "\\" in text or "$" in text or text == ".":
        raise ValueError(f"{label} must stay within its declared relative root")
    return path.as_posix()


def _path_prefix(value: Any, label: str) -> str:
    value = _text(value, label)
    decoded = unquote(value)
    if (
        not value.startswith("/")
        or value.startswith("//")
        or "\\" in decoded
        or any(c in decoded for c in "?#")
        or "%" in decoded
        or any(part in {".", ".."} for part in decoded.split("/"))
        or any(ord(c) < 32 for c in decoded)
        or re.search(r"%(?:2f|5c|2e)", value, re.I)
    ):
        raise ValueError(f"{label} contains an ambiguous or non-absolute URL path")
    return decoded


def _exact_path(value: Any, label: str) -> str:
    value = _text(value, label)
    if (
        not value.startswith("/")
        or any(not 33 <= ord(c) <= 126 for c in value)
        or quote(value, safe="/:%@!$&'()*+,;=-._~") != value
        or re.search(r"%(?![A-Fa-f0-9]{2})|%(?:5c|2e|25)", value, re.I)
    ):
        raise ValueError(f"{label} requires an unambiguous absolute ASCII wire path")
    try:
        decoded = unquote(value, errors="strict")
    except UnicodeError as exc:
        raise ValueError(f"{label} requires a valid UTF-8 URL path") from exc
    if (
        decoded.startswith("//")
        or "\\" in decoded
        or any(ord(c) < 32 or ord(c) == 127 for c in decoded)
        or any(part in {".", ".."} for part in decoded.split("/"))
    ):
        raise ValueError(f"{label} contains an ambiguous URL path")
    if not re.search(r"%2f", value, re.I) and quote(decoded, safe="/:@!$&'()*+,;=-._~") != value:
        raise ValueError(f"{label} requires canonical URL path spelling")
    return value


def normalize_sandbox_source(
    data: dict[str, Any],
    *,
    enhanced: bool | None = None,
    inherited_allowed_domains: Any = None,
) -> dict[str, Any]:
    """Normalize each source before precedence merging, without widening legacy lists."""
    result = deepcopy(data)
    if "version" in data and (type(data["version"]) is not int or data["version"] != 1):
        raise ValueError("unsupported sandbox.version; expected 1")
    enhanced = data.get("version") == 1 if enhanced is None else enhanced
    if not enhanced:
        if set(data) & {"security", "files"}:
            raise ValueError("sandbox.security/files are unsupported; use sandbox.version: 1")
        return result
    _object(data, SANDBOX_KEYS, "sandbox")
    network = deepcopy(
        _object(
            data.get("network", {}),
            {
                "mode",
                "allowedHosts",
                "deniedHosts",
                "rules",
                "setup",
                "transport",
                "tlsInspection",
                "enforcement",
                "toolCoverage",
                "gatewayRules",
                "proxyRoute",
                "redactCompressedEchoes",
                "onDenied",
                "subnets",
            },
            "sandbox.network",
        )
    )
    if "setup" in network:
        _object(
            network["setup"],
            {"mode", "allowedHosts", "deniedHosts", "rules", "subnets"},
            "sandbox.network.setup",
        )
    for old, new in (("allowedDomains", "allowedHosts"), ("deniedDomains", "deniedHosts")):
        if old not in data:
            continue
        value = list(_hosts(data[old], f"sandbox.{old}"))
        if new in network and set(_hosts(network[new], f"sandbox.network.{new}")) != set(value):
            raise ValueError(f"sandbox.{old} conflicts with sandbox.network.{new}")
        network[new] = value
        result.pop(old)
    if "networkAccess" in data:
        enabled = _boolean(data["networkAccess"], "sandbox.networkAccess")
        allowed = network.get("allowedHosts", inherited_allowed_domains or [])
        mode = "restricted" if enabled and allowed else "enabled" if enabled else "disabled"
        if "mode" in network and network["mode"] != mode:
            raise ValueError("sandbox.networkAccess conflicts with sandbox.network.mode")
        network["mode"] = mode
        result.pop("networkAccess")
    if network or "network" in data:
        result["network"] = network
    return result


def _rule(raw: Any, label: str) -> NetworkRule:
    data = _object(
        raw,
        {
            "id",
            "host",
            "scheme",
            "port",
            "methods",
            "pathPrefixes",
            "exactPaths",
            "queryKeys",
            "allowedNetworks",
            "connectTimeoutSeconds",
            "readTimeoutSeconds",
            "requestTimeoutSeconds",
            "maxRequestBytes",
            "maxResponseBytes",
            "maxConcurrentRequests",
        },
        label,
    )
    scheme = _choice(data.get("scheme", "https"), ("http", "https"), f"{label}.scheme")
    port = _positive(
        data.get("port", 443 if scheme == "https" else 80), f"{label}.port", integer=True
    )
    if port > 65535:
        raise ValueError(f"{label}.port exceeds 65535")
    methods = None
    if "methods" in data:
        methods = _strings(data["methods"], f"{label}.methods")
        if not methods or any(not re.fullmatch(r"[A-Z]+", item) for item in methods):
            raise ValueError(f"{label}.methods must contain uppercase HTTP methods")
    prefixes = None
    if "pathPrefixes" in data and "exactPaths" in data:
        raise ValueError(f"{label}.pathPrefixes and exactPaths are mutually exclusive")
    if "pathPrefixes" in data:
        prefixes = tuple(
            _path_prefix(item, f"{label}.pathPrefixes")
            for item in _strings(data["pathPrefixes"], f"{label}.pathPrefixes")
        )
        if not prefixes:
            raise ValueError(f"{label}.pathPrefixes must not be empty")
    exact_paths = None
    if "exactPaths" in data:
        exact_paths = tuple(
            _exact_path(item, f"{label}.exactPaths")
            for item in _strings(data["exactPaths"], f"{label}.exactPaths")
        )
        if not exact_paths:
            raise ValueError(f"{label}.exactPaths must not be empty")
    networks = []
    for value in _strings(data.get("allowedNetworks", []), f"{label}.allowedNetworks"):
        try:
            networks.append(str(ipaddress.ip_network(value, strict=True)))
        except ValueError as exc:
            raise ValueError(f"{label}.allowedNetworks requires exact CIDR networks") from exc
    return NetworkRule(
        id=_text(data.get("id"), f"{label}.id"),
        host=normalize_host(data.get("host"), f"{label}.host"),
        scheme=scheme,
        port=port,
        methods=methods,
        path_prefixes=prefixes,
        exact_paths=exact_paths,
        query_keys=_strings(data["queryKeys"], f"{label}.queryKeys")
        if "queryKeys" in data
        else None,
        allowed_networks=tuple(networks),
        **{
            name: _positive(data.get(key, default), f"{label}.{key}", integer=integer)
            for name, key, default, integer in (
                ("connect_timeout_seconds", "connectTimeoutSeconds", 10, False),
                ("read_timeout_seconds", "readTimeoutSeconds", 30, False),
                ("request_timeout_seconds", "requestTimeoutSeconds", 30, False),
                ("max_request_bytes", "maxRequestBytes", 1024 * 1024, True),
                ("max_response_bytes", "maxResponseBytes", 10 * 1024 * 1024, True),
                ("max_concurrent_requests", "maxConcurrentRequests", 8, True),
            )
        },
    )


def _rules_overlap(left: NetworkRule, right: NetworkRule) -> bool:
    if (left.host, left.scheme, left.port) != (right.host, right.scheme, right.port):
        return False
    if (
        left.methods is not None
        and right.methods is not None
        and not set(left.methods) & set(right.methods)
    ):
        return False
    if left.exact_paths is not None and right.exact_paths is not None:
        return bool(set(left.exact_paths) & set(right.exact_paths))
    if left.exact_paths is not None or right.exact_paths is not None:
        exact, prefix = (left, right) if left.exact_paths is not None else (right, left)
        for path in exact.exact_paths:
            if re.search(r"%2f", path, re.I):
                continue
            path = unquote(path)
            for value in prefix.path_prefixes or ("/",):
                value = value.rstrip("/")
                if path == value or path.startswith(value + "/"):
                    return True
        return False
    for first in left.path_prefixes or ("/",):
        for second in right.path_prefixes or ("/",):
            first, second = first.rstrip("/"), second.rstrip("/")
            if first == second or first.startswith(second + "/") or second.startswith(first + "/"):
                return True
    return False


def _stage(raw: Any, label: str) -> StageNetworkPolicy:
    data = _object(raw, {"mode", "allowedHosts", "deniedHosts", "rules", "subnets"}, label)
    mode = _choice(
        data.get("mode", "disabled"), ("disabled", "restricted", "enabled"), f"{label}.mode"
    )
    hosts = _hosts(data.get("allowedHosts", []), f"{label}.allowedHosts")
    denied = _hosts(data.get("deniedHosts", []), f"{label}.deniedHosts")
    if mode == "enabled" and hosts:
        raise ValueError(f"{label}.allowedHosts requires restricted or disabled mode")
    raw_rules = data.get("rules", [])
    if not isinstance(raw_rules, list):
        raise ValueError(f"{label}.rules must be an array")
    rules = tuple(_rule(item, f"{label}.rules[{i}]") for i, item in enumerate(raw_rules))
    seen = set()
    for i, rule in enumerate(rules):
        if rule.id in seen:
            raise ValueError(f"duplicate {label} rule id: {rule.id}")
        seen.add(rule.id)
        if mode != "enabled" and rule.host not in hosts:
            raise ValueError(f"{label} rule {rule.id} cannot open an unapproved host")
        if any(_rules_overlap(rule, other) for other in rules[:i]):
            raise ValueError(f"ambiguous overlapping {label} rule: {rule.id}")
    subnets = None
    if "subnets" in data:
        values = _object(data["subnets"], {"allow", "deny"}, f"{label}.subnets")
        ranges = {}
        for name in ("allow", "deny"):
            try:
                ranges[name] = tuple(
                    str(ipaddress.ip_network(value, strict=True))
                    for value in _strings(values.get(name, []), f"{label}.subnets.{name}")
                )
            except ValueError as exc:
                raise ValueError(f"{label}.subnets.{name} requires exact CIDR networks") from exc
        if mode == "enabled":
            raise ValueError(f"{label}.subnets requires restricted or disabled mode")
        subnets = NetworkSubnets(**ranges)
    return StageNetworkPolicy(mode, hosts, denied, rules, subnets)


def _network(raw: Any) -> NetworkConfig:
    label = "sandbox.network"
    data = _object(
        raw,
        {
            "mode",
            "allowedHosts",
            "deniedHosts",
            "rules",
            "subnets",
            "setup",
            "transport",
            "tlsInspection",
            "enforcement",
            "toolCoverage",
            "gatewayRules",
            "proxyRoute",
            "redactCompressedEchoes",
            "onDenied",
        },
        label,
    )
    gateway_rules = _strings(data.get("gatewayRules", []), f"{label}.gatewayRules")
    if len(gateway_rules) != len(data.get("gatewayRules", [])):
        raise ValueError(f"duplicate {label}.gatewayRules rule id")
    if len(gateway_rules) > 128:
        raise ValueError(f"{label}.gatewayRules exceeds 128 routes")
    route = None
    if "proxyRoute" in data:
        raw_route = _object(
            data["proxyRoute"], {"bindAddress", "advertisedAddress"}, f"{label}.proxyRoute"
        )
        addresses = {}
        for name in ("bindAddress", "advertisedAddress"):
            value = raw_route.get(name)
            try:
                if not isinstance(value, str):
                    raise ValueError
                address = ipaddress.IPv4Address(value)
                if address.is_multicast or name == "advertisedAddress" and address.is_unspecified:
                    raise ValueError
            except ValueError:
                raise ValueError(
                    f"{label}.proxyRoute.{name} requires a literal usable IPv4 address"
                ) from None
            addresses[name] = str(address)
        route = ProxyRoute(addresses["bindAddress"], addresses["advertisedAddress"])
    network = NetworkConfig(
        run=_stage(
            {
                key: data[key]
                for key in ("mode", "allowedHosts", "deniedHosts", "rules", "subnets")
                if key in data
            },
            label,
        ),
        setup=_stage(data.get("setup", {}), f"{label}.setup"),
        transport=_choice(
            data.get("transport", "auto"),
            ("auto", "proxy", "proxy_relay", "host_tools", "native"),
            f"{label}.transport",
        ),
        tls_inspection=_choice(
            data.get("tlsInspection", "all"),
            ("all", "selective"),
            f"{label}.tlsInspection",
        ),
        enforcement=_choice(
            data.get("enforcement", "required"), ("required", "cooperative"), f"{label}.enforcement"
        ),
        tool_coverage=_choice(
            data.get("toolCoverage", "managed"), ("managed", "complete"), f"{label}.toolCoverage"
        ),
        gateway_rules=gateway_rules,
        proxy_route=route,
        redact_compressed_echoes=_boolean(
            data.get("redactCompressedEchoes", True), f"{label}.redactCompressedEchoes"
        ),
        on_denied=_choice(data.get("onDenied", "deny"), ("deny", "ask"), f"{label}.onDenied"),
    )
    if network.proxy_route is not None and network.transport != "proxy":
        raise ValueError(f"{label}.proxyRoute requires explicit transport: proxy")
    if any(stage.subnets is not None for stage in (network.setup, network.run)):
        if network.transport != "native":
            raise ValueError(f"{label}.subnets requires explicit transport: native")
    if network.tls_inspection == "selective" and network.transport != "proxy":
        raise ValueError(f"{label}.tlsInspection selective requires explicit transport: proxy")
    if gateway_rules:
        if network.transport != "proxy":
            raise ValueError(f"{label}.gatewayRules requires explicit transport: proxy")
        known_rules = {rule.id for stage in (network.setup, network.run) for rule in stage.rules}
        unknown_rules = set(gateway_rules) - known_rules
        if unknown_rules:
            raise ValueError(
                f"{label}.gatewayRules requires existing setup or run rules: "
                + ", ".join(sorted(unknown_rules))
            )
    return network


def _credentials(raw: Any) -> tuple[CredentialBinding, ...]:
    data = _object(raw, {"bindings"}, "sandbox.credentials")
    items = data.get("bindings", [])
    if not isinstance(items, list):
        raise ValueError("sandbox.credentials.bindings must be an array")
    bindings = []
    for i, raw in enumerate(items):
        label = f"sandbox.credentials.bindings[{i}]"
        item = _object(
            raw,
            {"id", "kind", "source", "allowedHosts", "phases", "env", "inject", "auth", "delivery"},
            label,
        )
        kind = _choice(item.get("kind"), ("sandbox_env", "host_auth"), f"{label}.kind")
        delivery = _choice(
            item.get("delivery", "host"), ("host", "provider_native"), f"{label}.delivery"
        )
        if delivery == "provider_native" and kind != "host_auth":
            raise ValueError(f"{label}.delivery provider_native requires host_auth")
        source = _object(item.get("source"), {"secretRef"}, f"{label}.source")
        ref = _text(source.get("secretRef"), f"{label}.source.secretRef")
        identifier = ref.removeprefix("vault://")
        if (
            not ref.startswith("vault://")
            or not 1 <= len(identifier) <= 256
            or any(
                not re.fullmatch(r"[A-Za-z0-9_.-]+", segment) or segment in {".", ".."}
                for segment in identifier.split("/")
            )
        ):
            raise ValueError(f"{label}.source.secretRef must reference a Vault record")
        phases = _strings(item.get("phases", ["run"]), f"{label}.phases")
        if not phases or set(phases) - {"setup", "run"}:
            raise ValueError(f"{label}.phases must select setup and/or run")
        hosts = _hosts(item.get("allowedHosts", []), f"{label}.allowedHosts")
        if not hosts:
            raise ValueError(f"{label}.allowedHosts must not be empty")
        inject = _object(item.get("inject", {}), {"header", "body"}, f"{label}.inject")
        header = _boolean(inject.get("header", True), f"{label}.inject.header")
        body = _boolean(inject.get("body", False), f"{label}.inject.body")
        env, auth = None, None
        if kind == "sandbox_env":
            env = _text(item.get("env"), f"{label}.env")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
                raise ValueError(f"{label}.env must be an environment variable name")
            if env.upper() in FORCED_PROXY_ENVIRONMENT | {"KODER_GATEWAY_ROUTES"}:
                raise ValueError(f"{label}.env conflicts with managed proxy/TLS configuration")
            if "auth" in item or not (header or body):
                raise ValueError(
                    f"{label} sandbox_env requires an injection position and cannot set auth"
                )
        else:
            if "env" in item or "inject" in item:
                raise ValueError(f"{label} host_auth cannot set env or inject")
            definition = _object(
                item.get("auth", {}),
                {"type", "header", "username", "service", "region"},
                f"{label}.auth",
            )
            auth_type = _choice(
                definition.get("type", "bearer"),
                ("bearer", "basic", "header", "sigv4"),
                f"{label}.auth.type",
            )
            auth_header = _text(definition.get("header", "Authorization"), f"{label}.auth.header")
            if not re.fullmatch(
                r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", auth_header
            ) or auth_header.lower() in {
                "host",
                "proxy-authorization",
                "content-length",
                "transfer-encoding",
                "connection",
                "cookie",
                "keep-alive",
                "proxy-authenticate",
                "te",
                "trailer",
                "upgrade",
            }:
                raise ValueError(f"{label}.auth.header is not an allowed authentication header")
            if auth_type != "header" and auth_header.lower() != "authorization":
                raise ValueError(
                    f"{label}.auth.header must be Authorization for bearer/basic/sigv4"
                )
            username = definition.get("username")
            if auth_type == "basic":
                username = _text(username, f"{label}.auth.username")
                if ":" in username:
                    raise ValueError(f"{label}.auth.username cannot contain a colon")
            elif username is not None or (auth_type == "sigv4" and "username" in definition):
                raise ValueError(f"{label}.auth.username is only supported for basic")
            service, region = None, None
            if auth_type == "sigv4":
                scope = []
                for name in ("service", "region"):
                    value = _text(definition.get(name), f"{label}.auth.{name}")
                    if not re.fullmatch(r"[a-z0-9-]{1,63}", value):
                        raise ValueError(
                            f"{label}.auth.{name} requires 1-63 lowercase ASCII letters, digits or hyphens"
                        )
                    scope.append(value)
                service, region = scope
            elif "service" in definition or "region" in definition:
                raise ValueError(f"{label}.auth.service and region are only supported for sigv4")
            auth = CredentialAuth(auth_type, auth_header, username, service, region)
        binding = CredentialBinding(
            _text(item.get("id"), f"{label}.id"),
            kind,
            ref,
            hosts,
            phases,
            env,
            header,
            body,
            auth,
            delivery,
        )
        for other in bindings:
            if other.id == binding.id:
                raise ValueError(f"duplicate credential binding id: {binding.id}")
            if other.env is not None and other.env == env:
                raise ValueError(f"duplicate credential environment name: {env}")
            if set(other.phases) & set(phases) and set(other.allowed_hosts) & set(hosts):
                if (
                    other.kind != kind
                    and (other.inject_header if other.kind == "sandbox_env" else header)
                ) or (other.auth and auth and other.auth.header.lower() == auth.header.lower()):
                    raise ValueError(
                        f"conflicting credential header bindings: {other.id}, {binding.id}"
                    )
        bindings.append(binding)
    return tuple(bindings)


def _steps(raw: Any, label: str, *, package: bool = False) -> tuple[BootstrapStep, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be an array")
    steps = []
    for i, value in enumerate(raw):
        name = f"{label}[{i}]"
        data = _object(
            value,
            {
                "kind",
                "network",
                "argv",
                "timeoutSeconds",
                "ruleId",
                "path",
                "query",
                "sha256",
                "maxBytes",
                "destination",
            },
            name,
        )
        kind = _choice(data.get("kind"), ("command", "fetch_artifact"), f"{name}.kind")
        timeout = _positive(data.get("timeoutSeconds", 300), f"{name}.timeoutSeconds")
        if kind == "command":
            if set(data) & {"ruleId", "path", "query", "sha256", "maxBytes", "destination"}:
                raise ValueError(f"{name} command contains fetch_artifact fields")
            argv = _strings(data.get("argv"), f"{name}.argv")
            if not argv:
                raise ValueError(f"{name}.argv must not be empty")
            # Arguments are ordered and may repeat; unlike allowlists they are not sets.
            argv = tuple(data["argv"])
            network = _choice(data.get("network", "none"), ("none", "proxy"), f"{name}.network")
            steps.append(BootstrapStep(kind, network, argv=argv, timeout_seconds=timeout))
        else:
            if "argv" in data:
                raise ValueError(f"{name} fetch_artifact cannot set argv")
            network = _choice(data.get("network", "host_tools"), ("host_tools",), f"{name}.network")
            sha = _text(data.get("sha256"), f"{name}.sha256")
            if not re.fullmatch(r"[a-fA-F0-9]{64}", sha):
                raise ValueError(f"{name}.sha256 must be a SHA-256 hex digest")
            query = data.get("query", {})
            if not isinstance(query, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in query.items()
            ):
                raise ValueError(f"{name}.query must map strings to strings")
            path = _relative(data.get("path"), f"{name}.path")
            if "?" in path or "#" in path or "%" in path:
                raise ValueError(f"{name}.path must not contain query, fragment, or escapes")
            destination = _text(data.get("destination"), f"{name}.destination")
            if package and destination.startswith("${PACKAGE}/"):
                destination = "${PACKAGE}/" + _relative(
                    destination.removeprefix("${PACKAGE}/"), f"{name}.destination"
                )
            else:
                destination = _relative(destination, f"{name}.destination")
            steps.append(
                BootstrapStep(
                    kind,
                    network,
                    timeout_seconds=timeout,
                    rule_id=_text(data.get("ruleId"), f"{name}.ruleId"),
                    path=path,
                    query=tuple(query.items()),
                    sha256=sha.lower(),
                    max_bytes=_positive(
                        data.get("maxBytes", 10 * 1024 * 1024), f"{name}.maxBytes", integer=True
                    ),
                    destination=destination,
                )
            )
    return tuple(steps)


def _limits(raw: Any) -> SandboxLimits:
    names = {
        "commandTimeoutSeconds": "command_timeout_seconds",
        "maxCommandTimeoutSeconds": "max_command_timeout_seconds",
        "setupTimeoutSeconds": "setup_timeout_seconds",
        "workspaceIdleTimeoutSeconds": "workspace_idle_timeout_seconds",
        "workspaceTtlSeconds": "workspace_ttl_seconds",
        "idleNetworkLockSeconds": "idle_network_lock_seconds",
        "maxConcurrentCommands": "max_concurrent_commands",
    }
    data = _object(raw, {*names, "resources", "inputs", "requireNativeExpiry"}, "sandbox.limits")
    values = {}
    for key, name in names.items():
        if key in data:
            value = data[key]
            values[name] = (
                None
                if value is None and key in {"workspaceTtlSeconds", "idleNetworkLockSeconds"}
                else _positive(
                    value, f"sandbox.limits.{key}", integer=key == "maxConcurrentCommands"
                )
            )
    resources = _object(
        data.get("resources", {}), {"cpu", "memoryMiB", "pids"}, "sandbox.limits.resources"
    )
    values["resources"] = ResourceLimits(
        **{
            name: _positive(resources[key], f"sandbox.limits.resources.{key}", integer=key != "cpu")
            for key, name in (("cpu", "cpu"), ("memoryMiB", "memory_mib"), ("pids", "pids"))
            if key in resources
        }
    )
    values["require_native_expiry"] = _boolean(
        data.get("requireNativeExpiry", False), "sandbox.limits.requireNativeExpiry"
    )
    input_names = {
        "maxBytes": "max_bytes",
        "maxFileBytes": "max_file_bytes",
        "maxEntries": "max_entries",
        "stagingBytes": "staging_bytes",
        "timeoutSeconds": "timeout_seconds",
    }
    inputs = _object(data.get("inputs", {}), set(input_names), "sandbox.limits.inputs")
    values["inputs"] = InputLimits(
        **{
            input_names[key]: _positive(
                value, f"sandbox.limits.inputs.{key}", integer=key != "timeoutSeconds"
            )
            for key, value in inputs.items()
        }
    )
    limits = SandboxLimits(**values)
    if limits.command_timeout_seconds > limits.max_command_timeout_seconds:
        raise ValueError("sandbox.limits.commandTimeoutSeconds exceeds maxCommandTimeoutSeconds")
    return limits


def _capabilities(raw: Any) -> tuple[CapabilityPackageConfig, ...]:
    if not isinstance(raw, dict):
        raise ValueError("sandbox.capabilities must be an object keyed by package id")
    packages = []
    for package_id, value in raw.items():
        label = f"sandbox.capabilities.{_text(package_id, 'package id')}"
        data = _object(
            value,
            {"manifestTarget", "skillSource", "platform", "setup", "resources", "requireReadOnly"},
            label,
        )
        if ("manifestTarget" in data) == ("skillSource" in data):
            raise ValueError(f"{label} requires exactly one of manifestTarget or skillSource")
        platform = _strings(data.get("platform", []), f"{label}.platform")
        packages.append(
            CapabilityPackageConfig(
                id=package_id,
                manifest_target=_relative(data["manifestTarget"], f"{label}.manifestTarget")
                if "manifestTarget" in data
                else None,
                skill_source=_text(data["skillSource"], f"{label}.skillSource")
                if "skillSource" in data
                else None,
                platform=platform,
                setup=_steps(data.get("setup", []), f"{label}.setup", package=True),
                resources=tuple(
                    _relative(item, f"{label}.resources")
                    for item in _strings(data["resources"], f"{label}.resources")
                )
                if "resources" in data
                else None,
                require_read_only=_boolean(
                    data.get("requireReadOnly", False), f"{label}.requireReadOnly"
                ),
            )
        )
    return tuple(packages)


def parse_sandbox_config(data: dict[str, Any]) -> SandboxConfigV1 | None:
    """Compile v1 declarations; absence of v1 preserves the existing legacy contract."""
    if "version" not in data:
        if ENHANCEMENT_KEYS & data.keys():
            raise ValueError("sandbox enhancement fields require sandbox.version: 1")
        return None
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("unsupported sandbox.version; expected 1")
    _object(data, SANDBOX_KEYS, "sandbox")
    if data.get("enabled") is not True or data.get("mode") == "danger-full-access":
        raise ValueError("sandbox.version: 1 requires an enabled workspace")
    if data.get("mode", "workspace-write") not in {"workspace-write", "read-only"}:
        raise ValueError("sandbox.version: 1 requires a valid sandbox.mode")
    if data.get("executionMode", "workspace") != "workspace":
        raise ValueError("sandbox.version: 1 requires executionMode: workspace")
    network = _network(data.get("network", {}))
    credentials = _credentials(data.get("credentials", {}))
    bootstrap = _object(data.get("bootstrap", {}), {"steps"}, "sandbox.bootstrap")
    audit = _object(
        data.get("audit", {}),
        {"retentionDays", "maxBytes", "queueSize", "maxEventBytes"},
        "sandbox.audit",
    )
    config = SandboxConfigV1(
        network=network,
        credentials=credentials,
        bootstrap=_steps(bootstrap.get("steps", []), "sandbox.bootstrap.steps"),
        limits=_limits(data.get("limits", {})),
        audit=AuditConfig(
            **{
                name: _positive(audit[key], f"sandbox.audit.{key}", integer=True)
                for key, name in (
                    ("retentionDays", "retention_days"),
                    ("maxBytes", "max_bytes"),
                    ("queueSize", "queue_size"),
                    ("maxEventBytes", "max_event_bytes"),
                )
                if key in audit
            }
        ),
        capabilities=_capabilities(data.get("capabilities", {})),
    )
    manifest = data.get("manifest") or {}
    if not isinstance(manifest, dict):
        raise ValueError("sandbox.manifest must be an object")
    environment = manifest.get("environment", {})
    if not isinstance(environment, dict) or not isinstance(environment.get("value", {}), dict):
        raise ValueError("sandbox.manifest.environment.value must be an object")
    environment = environment.get("value", {})
    if network.gateway_rules and "KODER_GATEWAY_ROUTES" in environment:
        raise ValueError(
            "KODER_GATEWAY_ROUTES conflicts with managed gateway configuration "
            "in sandbox.manifest.environment"
        )
    for binding in credentials:
        if binding.env is not None and binding.env in environment:
            raise ValueError(
                f"credential env {binding.env} conflicts with sandbox.manifest.environment"
            )
    setup_rules = {rule.id for rule in network.setup.rules}
    for step in (
        *config.bootstrap,
        *(step for package in config.capabilities for step in package.setup),
    ):
        if step.kind == "fetch_artifact" and step.rule_id not in setup_rules:
            raise ValueError(f"bootstrap fetch_artifact requires a SETUP rule: {step.rule_id}")
        if step.network == "proxy" and network.transport not in {"auto", "proxy", "proxy_relay"}:
            raise ValueError(
                "bootstrap proxy command requires network.transport: auto, proxy or proxy_relay"
            )
    return config
