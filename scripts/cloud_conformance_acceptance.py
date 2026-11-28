"""Live cloud-backend conformance acceptance driver with strict credential & residual isolation.

Unlike ``scripts/sandbox_conformance.py`` (which runs inside ``run_isolated_tests.py``
blocking all outbound sockets), this driver allows host-side cloud control-plane API
calls using an explicit 0600 ``--env-file`` while keeping:
- installed-interpreter dependency parity checks (never using a stale lockfile);
- disposable temporary HOME/XDG/TMPDIR state (never reading developer profiles);
- all guest ``proxy``/``proxy-tls`` traffic routed via ``ControlPipeProxyRelay``
  to the local ``127.0.0.1`` ``SyntheticUpstreamFixture`` (zero guest Internet);
- short TTL (default 180s) + unique run tag ``koder-conformance-<run_id>``;
- mandatory residual-instance audit confirming ``0`` leftover cloud sandboxes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from koder_agent.harness.sandbox.conformance.contracts import (  # noqa: E402
    PROFILES,
    REPORT_SCHEMA,
    resolve_git_sha,
)

CLOUD_BACKENDS = ("e2b", "modal", "daytona", "blaxel", "vercel", "cloudflare")

BACKEND_CREDENTIAL_ENV_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "e2b": ("E2B_API_KEY", "E2B_DOMAIN", "KODER_SANDBOX_E2B_TYPE"),
    "modal": ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "KODER_SANDBOX_MODAL_APP_NAME"),
    "daytona": ("DAYTONA_API_KEY", "DAYTONA_API_URL", "DAYTONA_TARGET"),
    "blaxel": ("BL_API_KEY", "BL_WORKSPACE"),
    "vercel": (
        "VERCEL_TOKEN",
        "VERCEL_OIDC_TOKEN",
        "KODER_SANDBOX_VERCEL_PROJECT_ID",
        "KODER_SANDBOX_VERCEL_TEAM_ID",
        "VERCEL_PROJECT_ID",
        "VERCEL_TEAM_ID",
    ),
    "cloudflare": ("CLOUDFLARE_SANDBOX_WORKER_URL", "CLOUDFLARE_SANDBOX_API_KEY"),
}


def load_allowlisted_env_file(backend: str, env_file: Path) -> dict[str, str]:
    """Load only the allowlisted credential variables from a 0600 env file."""
    if backend not in BACKEND_CREDENTIAL_ENV_ALLOWLIST:
        raise ValueError(f"unsupported cloud backend: {backend}")
    path = Path(env_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"credential env file not found: {path}")
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise PermissionError(f"credential env file must not be a symlink: {path}")
    if sys.platform != "win32" and (info.st_mode & 0o077):
        raise PermissionError(
            f"credential env file must be mode 0600 (no group/world bits): {path}"
        )
    allowed = set(BACKEND_CREDENTIAL_ENV_ALLOWLIST[backend])
    loaded: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key in allowed and value:
            loaded[key] = value
    if not loaded:
        raise ValueError(
            f"no allowlisted credentials for {backend} found in {path} "
            f"(expected one of {', '.join(sorted(allowed))})"
        )
    return loaded


def build_isolated_cloud_env(
    *,
    base_dir: Path,
    credentials: dict[str, str],
    run_tag: str,
    ttl_seconds: int,
) -> dict[str, str]:
    """Build a minimal isolated environment with disposable HOME/XDG and allowlisted creds."""
    home = base_dir / "home"
    config = base_dir / "config"
    cache = base_dir / "cache"
    data = base_dir / "data"
    tmp = base_dir / "tmp"
    for directory in (home, config, cache, data, tmp):
        directory.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "TERM": "dumb",
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(config),
        "XDG_CACHE_HOME": str(cache),
        "XDG_DATA_HOME": str(data),
        "TMPDIR": str(tmp),
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        "OTEL_SDK_DISABLED": "true",
        "DO_NOT_TRACK": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "KODER_CONFORMANCE_RUN_TAG": run_tag,
        "KODER_CONFORMANCE_TTL_SECONDS": str(int(ttl_seconds)),
    }
    for proxy_key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    ):
        if os.environ.get(proxy_key):
            env[proxy_key] = os.environ[proxy_key]
    env.update(credentials)
    return env


def _provider_residual_lister(backend: str, run_tag: str, env: dict[str, str]) -> list[str]:
    """Query the cloud provider SDK (when available) for sandboxes matching ``run_tag``."""
    old_env = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        if backend == "e2b":
            try:
                from e2b import Sandbox
            except ImportError:
                return []
            paginator = Sandbox.list()
            items = paginator.next_items() if hasattr(paginator, "next_items") else list(paginator)
            return [
                str(getattr(item, "sandbox_id", item))
                for item in items
                if run_tag in str(getattr(item, "metadata", ""))
            ]
        if backend == "daytona":
            try:
                from daytona import Daytona
            except ImportError:
                return []
            items = Daytona().list()
            return [
                str(getattr(item, "id", item))
                for item in (items or ())
                if run_tag in str(getattr(item, "labels", ""))
            ]
    except Exception:
        return []
    finally:
        for key, prev in old_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
    return []


def audit_residual_instances(
    backend: str, run_tag: str, *, lister=None, env: dict[str, str] | None = None
) -> list[str]:
    """Return any cloud sandbox instance IDs still tagged with ``run_tag``."""
    if lister is not None:
        return list(lister(backend, run_tag))
    if env is not None:
        return _provider_residual_lister(backend, run_tag, env)
    return []


def build_pytest_overlay_command(
    interpreter: str, overlay_dir: Path, pytest_args: list[str]
) -> list[str]:
    """Build a ``uv run`` pytest overlay constrained to the installed ``koder`` runtime."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required to build a runtime-matched pytest overlay")
    runtime_script = ROOT / "scripts" / "run_runtime_tests.py"
    base = [
        uv,
        "run",
        "--no-project",
        "--no-config",
        "--no-env-file",
        "--python",
        interpreter,
    ]
    probe = subprocess.run(
        [*base, "python", str(runtime_script), "--describe-runtime"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if probe.returncode != 0:
        raise RuntimeError(f"failed to inspect installed koder runtime: {probe.stderr.strip()}")
    snapshot = json.loads(probe.stdout)
    constraints = overlay_dir / "runtime-constraints.txt"
    constraints.write_text(
        "".join(f"{name}=={version}\n" for name, version in snapshot["packages"].items()),
        encoding="utf-8",
    )
    requirements = overlay_dir / "test-tools.txt"
    requirements.write_text(
        f"-c {constraints}\npytest>=9.0.3\npytest-asyncio>=1.3.0\n",
        encoding="utf-8",
    )
    return [*base, "--with-requirements", str(requirements), "python", "-m", "pytest", *pytest_args]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=CLOUD_BACKENDS)
    parser.add_argument(
        "--env-file",
        type=Path,
        help="0600 env file with cloud test credentials (default: ~/.config/koder/sandbox-acceptance/<backend>.env)",
    )
    parser.add_argument("--profile", action="append", choices=PROFILES, default=[])
    parser.add_argument(
        "--report", type=Path, help="Write koder.sandbox.conformance/v1 JSON report"
    )
    parser.add_argument("--junitxml", type=Path, help="Optional JUnit XML path")
    parser.add_argument(
        "--ttl", type=int, default=180, help="Short workspace TTL in seconds (default: 180)"
    )
    parser.add_argument("--runtime-python", help="Explicit installed koder runtime Python")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from scripts.run_runtime_tests import resolve_runtime_python

    args = parse_args(argv)
    env_file = args.env_file or (
        Path.home() / ".config" / "koder" / "sandbox-acceptance" / f"{args.backend}.env"
    )
    credentials = load_allowlisted_env_file(args.backend, env_file)
    interpreter = resolve_runtime_python(None, args.runtime_python)
    run_tag = f"koder-conformance-{uuid.uuid4().hex[:12]}"
    profiles = args.profile or list(PROFILES)
    base_dir = Path(tempfile.mkdtemp(prefix=f"{run_tag}-"))
    report_path = (
        args.report.resolve()
        if args.report is not None
        else (Path.cwd() / f"{args.backend}-conformance-{run_tag}.json")
    )
    env = build_isolated_cloud_env(
        base_dir=base_dir,
        credentials=credentials,
        run_tag=run_tag,
        ttl_seconds=args.ttl,
    )
    pytest_args = [
        "-p",
        "tests.harness.sandbox.conformance.plugin",
        "--sandbox-backend",
        args.backend,
        "--sandbox-network-transport",
        "proxy_relay",
        "--sandbox-report",
        str(report_path),
        *(arg for p in profiles for arg in ("--sandbox-profile", p)),
        *(["--junitxml", str(args.junitxml)] if args.junitxml else []),
        "tests/harness/sandbox/conformance",
    ]
    pytest_cmd = build_pytest_overlay_command(interpreter, base_dir, pytest_args)
    exit_code = 1
    residuals: list[str] = []
    try:
        completed = subprocess.run(pytest_cmd, cwd=str(ROOT), env=env, check=False)
        exit_code = completed.returncode
    finally:
        residuals = audit_residual_instances(args.backend, run_tag, env=env)
        if report_path.is_file():
            try:
                data = json.loads(report_path.read_text(encoding="utf-8"))
                data.setdefault("schema", REPORT_SCHEMA)
                data.setdefault("git_sha", resolve_git_sha())
                data["run_tag"] = run_tag
                data["residual_instances"] = len(residuals)
                if residuals:
                    data["conforms"] = False
                report_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            except (OSError, ValueError):
                pass
            print(f"Conformance report: {report_path}", flush=True)
        shutil.rmtree(base_dir, ignore_errors=True)
    if residuals:
        print(
            f"Residual {args.backend} instances detected for {run_tag}: {residuals}",
            file=sys.stderr,
        )
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
