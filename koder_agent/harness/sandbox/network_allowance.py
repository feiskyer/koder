"""Session-scoped public HTTP(S) allowances for a running workspace.

An allowance adds one ``NetworkRule`` without rebuilding compute. It is narrowed
by every ancestor's ``AuthorityBound`` and must survive that narrowing intact; it
never adds or widens a credential binding. Adoption bumps the workspace epoch,
so old admissions and every proxied connection end at once. It lives in memory
unless the user explicitly saves it to the local project settings.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from .config import NetworkRule

USAGE = (
    "Usage: /sandbox network allow <https://host[:port]> [--methods GET,HEAD] "
    "[--path-prefix /path] [--phase run|setup] [--save-project]"
)
_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE"})


@dataclass(frozen=True)
class AllowRequest:
    scheme: str
    host: str
    port: int
    methods: tuple[str, ...] = ("GET", "HEAD")
    path_prefixes: tuple[str, ...] | None = None
    phase: str = "run"
    save_project: bool = False

    @property
    def origin(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}"


def parse_allow_args(args) -> AllowRequest:
    rest = list(args)
    if not rest:
        raise ValueError(USAGE)
    parts = urlsplit(rest.pop(0))
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.path not in {"", "/"}
        or parts.query
        or parts.fragment
    ):
        raise ValueError("allow takes a credential-free origin such as https://pypi.org")
    options = {"methods": ("GET", "HEAD"), "path_prefixes": None, "phase": "run", "save": False}
    while rest:
        option = rest.pop(0)
        if option == "--save-project":
            options["save"] = True
        elif option in {"--methods", "--path-prefix", "--phase"} and rest:
            value = rest.pop(0)
            if option == "--methods":
                methods = tuple(dict.fromkeys(item.strip().upper() for item in value.split(",")))
                if not methods or not set(methods) <= _METHODS:
                    raise ValueError(f"methods must be among {', '.join(sorted(_METHODS))}")
                options["methods"] = methods
            elif option == "--path-prefix":
                if not value.startswith("/") or any(ord(c) < 33 for c in value) or "?" in value:
                    raise ValueError("path prefixes are absolute paths without queries")
                options["path_prefixes"] = (*(options["path_prefixes"] or ()), value)
            elif value in {"run", "setup"}:
                options["phase"] = value
            else:
                raise ValueError(USAGE)
        else:
            raise ValueError(USAGE)
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as error:
        raise ValueError("invalid origin port") from error
    return AllowRequest(
        parts.scheme,
        parts.hostname.lower().rstrip("."),
        port,
        options["methods"],
        options["path_prefixes"],
        options["phase"],
        options["save"],
    )


def allowance_rule(request: AllowRequest, existing) -> NetworkRule:
    used = {rule.id for rule in existing}
    index = 1
    while f"live-{request.host}-{index}" in used:
        index += 1
    return NetworkRule(
        id=f"live-{request.host}-{index}",
        host=request.host,
        scheme=request.scheme,
        port=request.port,
        methods=request.methods,
        path_prefixes=request.path_prefixes,
    )


def _widen(config, request: AllowRequest, rule: NetworkRule):
    stage = getattr(config.network, request.phase)
    if request.host in stage.denied_hosts:
        raise PermissionError(f"{request.host} is explicitly denied for {request.phase}")
    widened = replace(
        stage,
        mode="restricted" if stage.mode == "disabled" else stage.mode,
        allowed_hosts=tuple(dict.fromkeys((*stage.allowed_hosts, request.host))),
        rules=(*stage.rules, rule),
    )
    return replace(config, network=replace(config.network, **{request.phase: widened}))


def allowance_plan(control, request: AllowRequest):
    """Return the narrowed plan and its rule, or refuse what ancestors forbid."""
    from .authority import constrain_plan
    from .egress import EgressDeniedError, _match_rule, _url

    plan = control.plan
    if plan.network_path not in {"ForcedProxy", "HostToolsOnly"}:
        raise PermissionError("live allowances need a proxied or host-tools network path")
    stage = getattr(plan.config.network, request.phase)
    rule = allowance_rule(request, stage.rules)
    candidate = replace(
        plan,
        config=_widen(plan.config, request, rule),
        declared_config=None
        if plan.declared_config is None
        else _widen(plan.declared_config, request, rule),
    )
    constrained = constrain_plan(candidate, parent=control.parent)
    if constrained.config.credentials != plan.config.credentials:
        raise PermissionError("allowances never add or widen credential bindings")
    # The gate checks the plan and every inherited bound; so must the allowance.
    layers = (constrained.config, *(bound.config for bound in constrained.authority_bounds))
    path = (request.path_prefixes or ("/",))[0]
    for method in request.methods:
        for index, config in enumerate(layers):
            try:
                matched = _match_rule(
                    getattr(config.network, request.phase),
                    _url(f"{request.origin}{path}"),
                    method,
                    rule.id if index == 0 else None,
                )
            except EgressDeniedError as error:
                raise PermissionError(
                    f"an ancestor's authority does not allow {method} {request.origin} "
                    f"({error.reason})"
                ) from None
            if index == 0 and matched.id != rule.id:
                raise PermissionError("the allowance did not survive authority narrowing intact")
    return constrained, rule


def persist_allowance(cwd, request: AllowRequest, rule: NetworkRule, *, resolve) -> Path:
    """Append the rule to .koder/settings.local.json, keeping all other policy.

    The effective policy is re-resolved afterwards; if anything besides this host
    and rule changed (settings layers do not merge as expected), the file is restored.
    """
    target = Path(cwd).resolve() / ".koder" / "settings.local.json"
    original = target.read_text(encoding="utf-8") if target.exists() else None
    policy = resolve()
    before = getattr(policy.enhancement.network, request.phase)
    loaded = json.loads(original) if original else {}
    if not isinstance(loaded, dict):
        raise ValueError("settings.local.json must contain an object")
    sandbox = loaded.setdefault("sandbox", {})
    if "network" not in sandbox:
        # A local network section replaces lower layers, so start from the effective one.
        sandbox["network"] = copy.deepcopy(policy.raw.get("network") or {})
    network = sandbox["network"]
    # The RUN policy sits at the top of sandbox.network; SETUP is nested.
    stage = network if request.phase == "run" else network.setdefault("setup", {})
    stage.setdefault("mode", "restricted" if before.mode == "disabled" else before.mode)
    stage["allowedHosts"] = list(dict.fromkeys([*stage.get("allowedHosts", []), request.host]))
    stage["rules"] = [
        *stage.get("rules", []),
        {
            "id": rule.id,
            "host": rule.host,
            "scheme": rule.scheme,
            "port": rule.port,
            "methods": list(rule.methods or ()),
            **({"pathPrefixes": list(rule.path_prefixes)} if rule.path_prefixes else {}),
        },
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(loaded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        after = getattr(resolve().enhancement.network, request.phase)
        expected_hosts = set(before.allowed_hosts) | {request.host}
        if (
            set(after.allowed_hosts) != expected_hosts
            or {item.id for item in after.rules} != {item.id for item in before.rules} | {rule.id}
            or after.denied_hosts != before.denied_hosts
            or after.subnets != before.subnets
            or after.mode != ("restricted" if before.mode == "disabled" else before.mode)
        ):
            raise ValueError("saving would change other effective network policy")
    except BaseException:
        if original is None:
            target.unlink(missing_ok=True)
        else:
            target.write_text(original, encoding="utf-8")
        raise
    return target
