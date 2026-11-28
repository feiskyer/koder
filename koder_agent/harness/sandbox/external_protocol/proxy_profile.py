"""External Sandbox PROTOCOL.md §7 managed HTTP(S) proxy profile translator.

Validates ``Policy``/``Rule``/``Credential`` payloads strictly per Revision 1,
compiles them into Koder ``StageNetworkPolicy`` + ephemeral in-memory secret
bindings, and serializes ``EgressEventRing`` entries into PROTOCOL.md ``Event``
objects with zero bodies, headers, query strings, or real credentials.
"""

from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import replace
from datetime import datetime, timezone
from urllib.parse import urlsplit

from koder_agent.harness.sandbox.config import NetworkRule, StageNetworkPolicy

MAX_RULES = 64
MAX_GUEST_ENV = 128
MAX_POLICY_STRING = 16 * 1024
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_METHOD = re.compile(r"^[A-Z]+$")
_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_FORBIDDEN_CREDENTIAL_HEADERS = frozenset(
    {
        "host",
        "connection",
        "content-length",
        "transfer-encoding",
        "upgrade",
        "trailer",
        "te",
        "proxy-connection",
        "proxy-authorization",
        "proxy-authenticate",
    }
)


def _check_string(value, label: str, *, printable_ascii: bool = False) -> str:
    if not isinstance(value, str) or len(value.encode("utf-8")) > MAX_POLICY_STRING:
        raise ValueError(f"{label} must be a string up to 16 KiB")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{label} must not contain control characters")
    if printable_ascii and any(ord(c) < 32 or ord(c) > 126 for c in value):
        raise ValueError(f"{label} must contain printable ASCII only")
    return value


def _canonical_origin(raw: str) -> tuple[str, str, int]:
    _check_string(raw, "rule.origin")
    if "/" not in raw or raw.endswith("/"):
        raise ValueError("rule.origin must be a canonical origin without trailing slash")
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("rule.origin must use http or https")
    if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("rule.origin must not include userinfo, path, query, or fragment")
    host = parsed.hostname
    if not host or "*" in host:
        raise ValueError("rule.origin host must be an exact non-wildcard host")
    default_port = 443 if parsed.scheme == "https" else 80
    port = parsed.port or default_port
    expected_netloc = (f"[{host}]" if ":" in host else host) + (
        "" if port == default_port else f":{port}"
    )
    if parsed.netloc != expected_netloc or host != host.lower():
        raise ValueError("rule.origin must be canonical (lowercase host, no default port)")
    return parsed.scheme, host, port


def _normalized_path(raw: str) -> str:
    _check_string(raw, "rule.paths[]")
    if not raw.startswith("/") or raw.startswith("//") or "?" in raw or "#" in raw:
        raise ValueError("rule.paths entry must start with a single / without query or fragment")
    parts = raw.split("/")
    if any(part in {".", ".."} for part in parts):
        raise ValueError("rule.paths entry must be normalized")
    return raw


def validate_proxy_policy(
    raw: dict,
    *,
    host_env: dict[str, str] | None = None,
    previous_guest_env: dict[str, str] | None = None,
) -> tuple[dict, list[dict]]:
    """Validate a PROTOCOL.md §7 ``Policy`` and return ``(normalized_policy, resolved_credentials)``."""
    if not isinstance(raw, dict):
        raise ValueError("policy must be a JSON object")
    unknown = set(raw) - {"allow", "guestEnv"}
    if unknown:
        raise ValueError(f"unknown policy keys: {', '.join(sorted(unknown))}")
    allow = raw.get("allow")
    if not isinstance(allow, list) or len(allow) > MAX_RULES:
        raise ValueError(f"policy.allow must be a list of at most {MAX_RULES} rules")

    guest_env: dict[str, str] = {}
    if "guestEnv" in raw:
        ge = raw["guestEnv"]
        if not isinstance(ge, dict) or len(ge) > MAX_GUEST_ENV:
            raise ValueError(f"policy.guestEnv must be a map of at most {MAX_GUEST_ENV} entries")
        for key, value in ge.items():
            if not isinstance(key, str) or not _ENV_NAME.fullmatch(key):
                raise ValueError(f"invalid guestEnv name: {key!r}")
            guest_env[key] = _check_string(value, f"guestEnv.{key}")

    if previous_guest_env is not None and guest_env != previous_guest_env:
        raise ValueError("changing guestEnv at runtime requires a server restart")

    env_source = os.environ if host_env is None else host_env
    seen_origins: set[str] = set()
    normalized_rules: list[dict] = []
    resolved_credentials: list[dict] = []
    placeholders: list[str] = []

    for index, item in enumerate(allow):
        if not isinstance(item, dict):
            raise ValueError(f"allow[{index}] must be an object")
        bad_keys = set(item) - {"origin", "methods", "paths", "allowCidrs", "credential"}
        if bad_keys:
            raise ValueError(f"unknown rule keys: {', '.join(sorted(bad_keys))}")
        origin = item.get("origin")
        scheme, host, port = _canonical_origin(origin)
        if origin in seen_origins:
            raise ValueError(f"duplicate rule origin: {origin}")
        seen_origins.add(origin)

        norm_rule: dict = {"origin": origin}
        if "methods" in item:
            methods = item["methods"]
            if (
                not isinstance(methods, list)
                or not methods
                or len(set(methods)) != len(methods)
                or any(not isinstance(m, str) or not _METHOD.fullmatch(m) for m in methods)
            ):
                raise ValueError(
                    "rule.methods must be a nonempty deduplicated list of uppercase methods"
                )
            norm_rule["methods"] = list(methods)
        if "paths" in item:
            paths = item["paths"]
            if not isinstance(paths, list) or not paths or len(set(paths)) != len(paths):
                raise ValueError("rule.paths must be a nonempty deduplicated list of paths")
            norm_rule["paths"] = [_normalized_path(p) for p in paths]
        if "allowCidrs" in item:
            cidrs = item["allowCidrs"]
            if not isinstance(cidrs, list) or not cidrs or len(set(cidrs)) != len(cidrs):
                raise ValueError("rule.allowCidrs must be a nonempty deduplicated list of CIDRs")
            for cidr in cidrs:
                _check_string(cidr, "rule.allowCidrs[]")
                ipaddress.ip_network(cidr, strict=False)
            norm_rule["allowCidrs"] = list(cidrs)
        if "credential" in item:
            cred = item["credential"]
            if scheme != "https":
                raise ValueError("rule.credential is only allowed for https origins")
            if not isinstance(cred, dict):
                raise ValueError("rule.credential must be an object")
            bad_cred = set(cred) - {"header", "placeholder", "secretEnv", "prefix"}
            if bad_cred:
                raise ValueError(f"unknown credential keys: {', '.join(sorted(bad_cred))}")
            header = _check_string(cred.get("header"), "credential.header", printable_ascii=True)
            if (
                not _HEADER_NAME.fullmatch(header)
                or header.lower() in _FORBIDDEN_CREDENTIAL_HEADERS
            ):
                raise ValueError(f"forbidden or invalid credential header: {header!r}")
            placeholder = _check_string(
                cred.get("placeholder"), "credential.placeholder", printable_ascii=True
            )
            if not placeholder:
                raise ValueError("credential.placeholder must be nonempty")
            secret_env = cred.get("secretEnv")
            if not isinstance(secret_env, str) or not _ENV_NAME.fullmatch(secret_env):
                raise ValueError("credential.secretEnv must be a valid environment variable name")
            secret_val = env_source.get(secret_env)
            if not isinstance(secret_val, str) or not secret_val.strip():
                raise ValueError(
                    f"host secret environment variable {secret_env!r} is missing or blank"
                )
            _check_string(secret_val, f"host env {secret_env}", printable_ascii=True)
            prefix = ""
            if "prefix" in cred:
                prefix = _check_string(cred["prefix"], "credential.prefix", printable_ascii=True)
            placeholders.append(placeholder)
            resolved_credentials.append(
                {
                    "origin": origin,
                    "host": host,
                    "port": port,
                    "header": header,
                    "placeholder": placeholder,
                    "secret": secret_val,
                    "prefix": prefix,
                }
            )
            norm_cred = {"header": header, "placeholder": placeholder, "secretEnv": secret_env}
            if "prefix" in cred:
                norm_cred["prefix"] = prefix
            norm_rule["credential"] = norm_cred
        normalized_rules.append(norm_rule)

    # Ensure no resolved secret appears in guestEnv or any placeholder.
    for resolved in resolved_credentials:
        sec = resolved["secret"]
        if any(sec in val for val in guest_env.values()) or any(sec in ph for ph in placeholders):
            raise ValueError("resolved host secret must not appear in guestEnv or any placeholder")

    normalized_policy: dict = {"allow": normalized_rules}
    if "guestEnv" in raw:
        normalized_policy["guestEnv"] = guest_env
    return normalized_policy, resolved_credentials


def compile_stage_policy(normalized_policy: dict) -> StageNetworkPolicy:
    """Compile a validated PROTOCOL.md §7 policy dict into a Koder ``StageNetworkPolicy``."""
    rules: list[NetworkRule] = []
    hosts: list[str] = []
    for idx, item in enumerate(normalized_policy.get("allow", ())):
        scheme, host, port = _canonical_origin(item["origin"])
        if host not in hosts:
            hosts.append(host)
        methods = tuple(item["methods"]) if "methods" in item else None
        cidrs = tuple(item.get("allowCidrs", ()))
        if "paths" not in item:
            rules.append(
                NetworkRule(
                    id=f"proxy-api-{idx + 1}",
                    host=host,
                    scheme=scheme,
                    port=port,
                    methods=methods,
                    path_prefixes=None,
                    exact_paths=None,
                    allowed_networks=cidrs,
                )
            )
            continue
        prefixes = tuple(p for p in item["paths"] if p.endswith("/"))
        exacts = tuple(p for p in item["paths"] if not p.endswith("/"))
        if exacts:
            rules.append(
                NetworkRule(
                    id=f"proxy-api-{idx + 1}-exact",
                    host=host,
                    scheme=scheme,
                    port=port,
                    methods=methods,
                    path_prefixes=None,
                    exact_paths=exacts,
                    allowed_networks=cidrs,
                )
            )
        if prefixes:
            rules.append(
                NetworkRule(
                    id=f"proxy-api-{idx + 1}-prefix",
                    host=host,
                    scheme=scheme,
                    port=port,
                    methods=methods,
                    path_prefixes=prefixes,
                    exact_paths=None,
                    allowed_networks=cidrs,
                )
            )
    return StageNetworkPolicy(
        mode="restricted",
        allowed_hosts=tuple(hosts),
        denied_hosts=(),
        rules=tuple(rules),
    )


def serialize_egress_events(ring, *, limit: int = 500) -> list[dict]:
    """Serialize Koder ``EgressEventRing`` entries into PROTOCOL.md §7 ``Event`` objects."""
    if ring is None:
        return []
    events = []
    for item in ring.snapshot(limit=limit):
        scheme = item.scheme or "http"
        host = item.host or ""
        default_port = 443 if scheme == "https" else 80
        port = item.port or default_port
        origin = f"{scheme}://{host}" + ("" if port == default_port else f":{port}")
        raw_path = (item.sanitized_path or "/").split("?", 1)[0].split("#", 1)[0]
        if not raw_path.startswith("/"):
            raw_path = "/" + raw_path
        ts = datetime.fromtimestamp(item.timestamp, tz=timezone.utc).isoformat()
        events.append(
            {
                "timestamp": ts,
                "method": item.method or "GET",
                "origin": origin,
                "path": raw_path,
                "status": int(item.http_status or 0),
                "decision": item.decision
                if item.decision in {"allowed", "denied", "error"}
                else "denied",
                "reason": item.reason or "",
                "durationMs": float(item.duration_ms or 0),
                "credentialInjected": bool(item.credential_injected),
            }
        )
    return events


async def apply_proxy_policy_to_workspace(
    host, normalized_policy: dict, resolved_credentials: list[dict] | None = None
) -> None:
    """Atomically swap the running workspace's RUN network policy, credentials, and phase_access."""
    runtime = getattr(host, "runtime", None)
    control = getattr(runtime, "control", None) if runtime is not None else None
    if control is None or getattr(control, "plan", None) is None:
        return
    stage = compile_stage_policy(normalized_policy)
    new_network = replace(control.plan.config.network, run=stage)
    new_config = replace(control.plan.config, network=new_network)
    new_plan = replace(control.plan, config=new_config)
    await control.apply_network_allowance(new_plan)
    control_runtime = getattr(runtime, "control_runtime", None)
    egress = getattr(control_runtime, "egress", None) if control_runtime is not None else None
    if egress is not None and hasattr(egress, "set_proxy_credentials"):
        egress.set_proxy_credentials(control, resolved_credentials or ())
    if hasattr(runtime, "execution_plan"):
        runtime.execution_plan = new_plan
    if hasattr(runtime, "_prepare_phase_access"):
        runtime.phase_access = None
        await runtime._prepare_phase_access()
