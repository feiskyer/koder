"""Shared diagnostics (doctor) helpers usable from interactive and headless CLI."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def detect_installation_type() -> str:
    """Return how koder appears to be installed (development/local/unknown)."""
    repo_root = Path(__file__).resolve().parents[2]
    executable = Path(sys.executable).resolve()
    argv0 = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else executable

    if (repo_root / "pyproject.toml").exists() and str(repo_root) in {
        *map(str, executable.parents),
        *map(str, argv0.parents),
    }:
        return "development"
    if ".venv" in str(executable):
        return "local"
    return "unknown"


def detect_invoked_binary() -> str:
    """Return the resolved path to the invoked entrypoint binary."""
    candidate = sys.argv[0] if sys.argv and sys.argv[0] else sys.executable
    try:
        return str(Path(candidate).expanduser().resolve())
    except Exception:
        return candidate


def detect_ripgrep_status() -> tuple[bool, str, str]:
    """Return (working, mode, path) for the ripgrep binary."""
    rg_path = shutil.which("rg")
    if not rg_path:
        return False, "missing", "not found"
    try:
        proc = subprocess.run(
            [rg_path, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return True, "system", rg_path
    except Exception:
        pass
    return False, "system", rg_path


async def collect_doctor_report() -> dict[str, object]:
    """Collect the diagnostic report as a plain dictionary.

    Shared by the interactive `/doctor` command and the top-level
    `koder doctor` subcommand so both surfaces stay in sync.
    """
    from koder_agent.config import get_config
    from koder_agent.harness.onboarding import check_onboarding_state, get_onboarding_steps
    from koder_agent.harness.paths import harness_home_dir
    from koder_agent.mcp.server_manager import MCPServerManager

    config = get_config()
    mcp_manager = MCPServerManager()
    servers = await mcp_manager.list_servers(cwd=os.getcwd())
    rg_working, rg_mode, rg_path = detect_ripgrep_status()
    setup_state = check_onboarding_state(Path(os.getcwd()))
    setup_steps = get_onboarding_steps(setup_state)
    return {
        "cwd": os.getcwd(),
        "python": sys.executable,
        "installation_type": detect_installation_type(),
        "invoked_binary": detect_invoked_binary(),
        "config_path": str(harness_home_dir() / "config.yaml"),
        "model": config.model.name,
        "provider": config.model.provider,
        "permission_mode": config.harness.permission_mode,
        "auth_configured": setup_state.api_key_configured,
        "workspace_trusted": setup_state.workspace_trusted,
        "setup_steps": setup_steps,
        "mcp_servers": len(servers),
        "ripgrep_working": rg_working,
        "ripgrep_mode": rg_mode,
        "ripgrep_path": rg_path,
    }


def render_doctor_text(report: dict[str, object]) -> str:
    """Render the doctor report as the human-readable key: value text block."""
    lines = [
        f"cwd: {report['cwd']}",
        f"python: {report['python']}",
        f"installation_type: {report['installation_type']}",
        f"invoked_binary: {report['invoked_binary']}",
        f"config_path: {report['config_path']}",
        f"model: {report['model']}",
        f"provider: {report['provider']}",
        f"permission_mode: {report['permission_mode']}",
        f"auth_configured: {str(report.get('auth_configured', False)).lower()}",
        f"workspace_trusted: {str(report.get('workspace_trusted', False)).lower()}",
        f"mcp_servers: {report['mcp_servers']}",
        f"ripgrep_working: {str(report['ripgrep_working']).lower()}",
        f"ripgrep_mode: {report['ripgrep_mode']}",
        f"ripgrep_path: {report['ripgrep_path']}",
    ]
    setup_steps = report.get("setup_steps")
    if isinstance(setup_steps, list) and setup_steps:
        lines.append("setup_steps:")
        lines.extend(f"  - {step}" for step in setup_steps)
    return "\n".join(lines)


def redact_doctor_report(report: dict[str, object]) -> dict[str, object]:
    """Return a JSON-safe, redacted copy of the doctor report.

    Filesystem paths that may leak the current user/home are collapsed to a
    home-relative form to avoid disclosing absolute local paths in machine
    output.
    """
    home = str(Path.home())

    def _redact_path(value: object) -> object:
        if isinstance(value, str) and value.startswith(home):
            return "~" + value[len(home) :]
        return value

    redacted = dict(report)
    for key in ("cwd", "python", "invoked_binary", "config_path", "ripgrep_path"):
        if key in redacted:
            redacted[key] = _redact_path(redacted[key])
    return redacted
