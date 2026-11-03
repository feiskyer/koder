"""Validate declarative provider options against the installed SDK contract."""

from __future__ import annotations

import os
from dataclasses import fields, is_dataclass
from typing import Any

from pydantic import TypeAdapter, ValidationError

PROVIDER_ENVIRONMENT_FIELDS = ("env", "envs", "env_vars", "base_envs", "base_env_vars")


def redact_provider_environment(state: dict, raw_options: dict) -> None:
    from koder_agent.harness.session_env import is_probably_secret_env_name

    private_names = {
        name
        for section in PROVIDER_ENVIRONMENT_FIELDS
        for name, value in (raw_options.get(section) or {}).items()
        if has_environment_reference(value)
    }
    for section in PROVIDER_ENVIRONMENT_FIELDS:
        values = state.get(section)
        if isinstance(values, dict):
            for name in list(values):
                if name in private_names or is_probably_secret_env_name(name):
                    values.pop(name)


def has_environment_reference(value: Any) -> bool:
    if isinstance(value, dict):
        return set(value) == {"$env"} or any(
            has_environment_reference(item) for item in value.values()
        )
    return isinstance(value, list) and any(has_environment_reference(item) for item in value)


def resolve_environment_references(value: Any) -> Any:
    """Resolve explicitly named runtime secrets without copying the host environment."""
    if isinstance(value, dict):
        if set(value) == {"$env"}:
            name = value["$env"]
            if not isinstance(name, str) or not name or name not in os.environ:
                raise ValueError("a sandbox $env reference is unset or invalid")
            return os.environ[name]
        return {key: resolve_environment_references(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_environment_references(item) for item in value]
    return value


def build_options(options_class, *, defaults: dict, policy, backend: str):
    raw = {} if policy is None else policy.raw.get("clientOptions", {})
    if not isinstance(raw, dict):
        raise ValueError("sandbox.clientOptions must be an object")
    values = {**defaults, **resolve_environment_references(raw)}
    ports = None if policy is None else policy.raw.get("exposedPorts")
    if ports is not None:
        if not isinstance(ports, list) or any(
            type(port) is not int or not 1 <= port <= 65535 for port in ports
        ):
            raise ValueError("sandbox.exposedPorts must contain TCP ports from 1 to 65535")
        if backend != "blaxel":
            values["exposed_ports"] = tuple(ports)
    if policy is not None:
        if backend == "docker" and not policy.network_access:
            if raw.get("network_mode") not in (None, "none"):
                raise ValueError("clientOptions.network_mode conflicts with networkAccess=false")
            values["network_mode"] = "none"
        if backend == "e2b" and not policy.network_access:
            if raw.get("allow_internet_access") not in (None, False):
                raise ValueError(
                    "clientOptions.allow_internet_access conflicts with networkAccess=false"
                )
            values["allow_internet_access"] = False
        if backend == "vercel":
            expected = None
            if not policy.network_access:
                expected = "deny-all"
            elif policy.allowed_domains and not policy.denied_domains:
                expected = {"allow": list(policy.allowed_domains)}
            if expected is not None:
                if "network_policy" in raw and values["network_policy"] != expected:
                    raise ValueError(
                        "clientOptions.network_policy conflicts with sandbox network policy"
                    )
                values["network_policy"] = expected
    if raw or ports is not None:
        if hasattr(options_class, "model_fields"):
            allowed = set(options_class.model_fields)
        elif is_dataclass(options_class):
            allowed = {field.name for field in fields(options_class)}
        else:
            raise ValueError("this SDK provider does not expose a declarative options schema")
        unknown = set(values) - allowed
        if unknown:
            raise ValueError("unknown sandbox clientOptions fields: " + ", ".join(sorted(unknown)))
        try:
            return TypeAdapter(options_class).validate_python(values)
        except (ValidationError, TypeError, ValueError):
            raise ValueError(
                f"invalid {backend} clientOptions; check the SDK provider schema"
            ) from None
    return options_class(**values)
