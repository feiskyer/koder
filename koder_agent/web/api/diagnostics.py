"""Facts about this installation, and the checks the command line makes of it.

Versions and paths are read where the runtime reads them. The checks are the
ones behind ``koder doctor``, the update status is what ``koder upgrade
--dry-run`` detects together with the runtime's own version lookup, and the
model test sends one request through the client the agent's helpers use.
Nothing here installs anything or returns a credential.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import logging
import os
import platform
import re
import shlex
import stat
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from aiohttp import web

from .. import store
from ..http import SETTINGS, SUPERVISOR, ApiError, blocking, json_response
from ..jsonfile import settings_file

logger = logging.getLogger(__name__)

DOCTOR_TIMEOUT = 60.0
MODEL_TEST_TIMEOUT = 30.0
MODEL_TEST_PROMPT = "Reply with OK"
ERROR_LIMIT = 600
LIBRARIES = ("openai-agents", "litellm", "mcp", "aiohttp")
# The model client exports these for LiteLLM (Azure, Vertex AI) when they are
# unset. Left in the gateway they would be inherited by every later session and
# keep winning over a changed config.yaml.
_ROUTING_ENVIRONMENT = (
    "AZURE_API_VERSION",
    "AZURE_API_BASE",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "VERTEXAI_LOCATION",
)
_SECRET_NAME = re.compile(r"(?i)(key|token|secret|password)")
_SECRET_SHAPES = (
    re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\b(?:sk|pk|rk|gh[opusr]|xox[abprs])[-_][A-Za-z0-9_-]{16,}"),
)
MODEL_TEST: web.AppKey[asyncio.Lock] = web.AppKey("diagnostics_model_test", asyncio.Lock)


# -- facts --------------------------------------------------------------------------


def _library_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _versions() -> dict[str, str | None]:
    from koder_agent.harness.version_info import resolve_runtime_version

    versions: dict[str, str | None] = {
        "koder": resolve_runtime_version(),
        "python": platform.python_version(),
    }
    versions.update({name: _library_version(name) for name in LIBRARIES})
    return versions


def _platform() -> dict[str, str]:
    system, release, machine = platform.system(), platform.release(), platform.machine()
    macos = platform.mac_ver()[0] if system == "Darwin" else ""
    name = f"macOS {macos}" if macos else f"{system} {release}".strip()
    return {
        "system": system,
        "release": release,
        "machine": machine,
        "summary": f"{name} ({machine})" if machine else name,
    }


def _path(identity: str, path: Path, kind: str) -> dict[str, Any]:
    """Where something lives and whether it is there; a file also gets its size."""
    entry: dict[str, Any] = {
        "id": identity,
        "path": str(path),
        "kind": kind,
        "exists": False,
        "size": None,
    }
    try:
        info = path.stat()
    except OSError:
        return entry
    if kind == "directory":
        entry["exists"] = stat.S_ISDIR(info.st_mode)
    elif stat.S_ISREG(info.st_mode):
        entry.update(exists=True, size=info.st_size)
    return entry


def _paths(cwd: str, worker_logs: Path) -> list[dict[str, Any]]:
    from koder_agent.config import get_config_manager
    from koder_agent.harness.paths import harness_home_dir

    return [
        _path("config", Path(get_config_manager().config_path), "file"),
        _path("settings", settings_file("user"), "file"),
        _path("project_settings", settings_file("project", cwd), "file"),
        _path("database", store.database_path(), "file"),
        _path("logs", harness_home_dir() / "logs", "directory"),
        _path("worker_logs", worker_logs, "directory"),
        _path("cwd", Path(cwd), "directory"),
        _path("python", Path(sys.executable), "file"),
    ]


def _gateway(request: web.Request) -> dict[str, Any]:
    """The gateway's address as this server sees it: the socket and the Host it was asked for."""
    address = request.transport.get_extra_info("sockname") if request.transport else None
    host, port = address[:2] if isinstance(address, tuple) and len(address) >= 2 else (None, None)
    try:
        url = str(request.url.origin())
    except ValueError:
        url = None
    return {
        "url": url,
        "host": host,
        "port": port,
        "pid": os.getpid(),
        "cwd": request.app[SETTINGS]["cwd"],
    }


def _describe(cwd: str, worker_logs: Path) -> dict[str, Any]:
    return {"versions": _versions(), "platform": _platform(), "paths": _paths(cwd, worker_logs)}


async def get_diagnostics(request: web.Request) -> web.Response:
    cwd = request.app[SETTINGS]["cwd"]
    facts = await blocking(_describe, cwd, Path(request.app[SUPERVISOR].log_dir))
    return json_response({**facts, "gateway": _gateway(request)})


# -- doctor -------------------------------------------------------------------------


def _doctor_report() -> dict[str, object]:
    """What ``koder doctor`` collects.

    The collector probes ripgrep with a blocking call, so it runs in a loop of
    its own on a worker thread instead of on the gateway's loop.
    """
    from koder_agent.harness.diagnostics import collect_doctor_report

    return asyncio.run(collect_doctor_report())


def _doctor_checks(report: dict[str, object]) -> list[dict[str, str]]:
    """The report as checks: facts are ``ok``; ripgrep and auth can report ``fail``."""
    checks: list[dict[str, str]] = []
    for name, value in report.items():
        if name.startswith("ripgrep_") or name == "setup_steps":
            continue
        if name == "auth_configured":
            checks.append(
                {
                    "name": name,
                    "status": "ok" if value else "fail",
                    "detail": "true" if value else "false",
                }
            )
            continue
        if name == "workspace_trusted":
            checks.append(
                {
                    "name": name,
                    "status": "ok",
                    "detail": "true" if value else "false",
                }
            )
            continue
        checks.append({"name": name, "status": "ok", "detail": str(value)})
    if "ripgrep_working" in report:
        checks.append(
            {
                "name": "ripgrep",
                "status": "ok" if report["ripgrep_working"] else "fail",
                "detail": f"{report.get('ripgrep_path')} ({report.get('ripgrep_mode')})",
            }
        )
    return checks


def _run_doctor() -> dict[str, Any]:
    from koder_agent.harness.diagnostics import render_doctor_text

    try:
        report = _doctor_report()
    except Exception as error:  # noqa: BLE001 - a doctor that cannot run is itself a finding
        logger.debug("The doctor report could not be collected", exc_info=True)
        failure = {"name": "doctor", "status": "fail", "detail": _redact(_error_text(error))}
        return {"checks": [failure], "output": ""}
    return {"checks": _doctor_checks(report), "output": render_doctor_text(report)}


async def run_doctor(_request: web.Request) -> web.Response:
    try:
        result = await asyncio.wait_for(blocking(_run_doctor), DOCTOR_TIMEOUT)
    except TimeoutError:
        raise ApiError(
            504, f"The checks did not finish within {int(DOCTOR_TIMEOUT)} seconds."
        ) from None
    return json_response(result)


# -- updates ------------------------------------------------------------------------


def _update_status(refresh: bool) -> dict[str, Any]:
    """The installed and the latest version, and the command that upgrades this install."""
    from koder_agent.harness import version_info
    from koder_agent.harness.upgrade import detect_upgrade_plan

    plan = detect_upgrade_plan()
    current = version_info.resolve_runtime_version()
    status: dict[str, Any] = {
        "current": current,
        "latest": None,
        "available": None,
        "reason": None,
        "channel": plan.channel,
        "command": shlex.join(plan.command),
    }
    switched_off = next(
        (name for name in (version_info.VERSION_CHECK_ENV_OPT_OUT, "CI") if os.environ.get(name)),
        None,
    )
    if switched_off:
        status["reason"] = f"Update checks are turned off by ${switched_off}."
        return status
    latest = version_info.get_latest_version(force=refresh)
    if not latest:
        status["reason"] = "PyPI could not be reached to look up the latest version."
        return status
    status.update(latest=latest, available=version_info.is_newer_version(latest, current))
    return status


async def get_update(request: web.Request) -> web.Response:
    refresh = request.query.get("refresh", "") not in ("", "0", "false")
    return json_response(await blocking(_update_status, refresh))


# -- model test ---------------------------------------------------------------------


def _load_client() -> Any:
    """The model client module. Importing it loads LiteLLM: call off the loop."""
    from koder_agent.utils import client

    return client


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _known_secrets() -> list[str]:
    """Credential values this process can see, longest first."""
    values = {value for name, value in os.environ.items() if _SECRET_NAME.search(name)}
    try:
        from koder_agent.config import get_config

        config = get_config()
        values.update((config.model.api_key or "", config.voice.api_key or ""))
    except Exception:  # noqa: BLE001 - an unreadable config holds no key to hide
        logger.debug("config.yaml could not be read for redaction", exc_info=True)
    return sorted((value for value in values if len(value) >= 8), key=len, reverse=True)


def _redact(text: str) -> str:
    """One bounded line of an error, with anything that looks like a credential removed."""
    for secret in _known_secrets():
        text = text.replace(secret, "[hidden]")
    for shape in _SECRET_SHAPES:
        text = shape.sub("[hidden]", text)
    line = " ".join(text.split())
    return line if len(line) <= ERROR_LIMIT else line[: ERROR_LIMIT - 1] + "…"


@contextmanager
def _routing_environment_restored() -> Iterator[None]:
    """Remove the routing variables a model call exported into this process."""
    unset = [name for name in _ROUTING_ENVIRONMENT if name not in os.environ]
    try:
        yield
    finally:
        for name in unset:
            os.environ.pop(name, None)


async def _test_model() -> dict[str, Any]:
    """Ask the configured model for one short reply and time it."""
    result: dict[str, Any] = {"ok": False, "model": None, "latency_ms": None, "error": None}
    client = await blocking(_load_client)
    try:
        result["model"] = await blocking(client.get_model_name)
    except Exception as error:  # noqa: BLE001 - an unusable configuration is the test's answer
        result["error"] = await blocking(_redact, _error_text(error))
        return result
    started = time.monotonic()
    try:
        with _routing_environment_restored():
            await asyncio.wait_for(
                client.llm_completion([{"role": "user", "content": MODEL_TEST_PROMPT}]),
                MODEL_TEST_TIMEOUT,
            )
        result["ok"] = True
    except TimeoutError:
        result["error"] = f"No reply within {int(MODEL_TEST_TIMEOUT)} seconds."
    except Exception as error:  # noqa: BLE001 - whatever the provider raised is the answer
        result["error"] = await blocking(_redact, _error_text(error))
    result["latency_ms"] = round((time.monotonic() - started) * 1000)
    return result


async def run_model_test(request: web.Request) -> web.Response:
    # One at a time: a test must not find its routing variables removed by another.
    async with request.app[MODEL_TEST]:
        return json_response(await _test_model())


# -- wiring -------------------------------------------------------------------------


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/diagnostics", get_diagnostics)
    routes.add_post("/api/diagnostics/doctor", run_doctor)
    routes.add_get("/api/diagnostics/update", get_update)
    routes.add_post("/api/diagnostics/model-test", run_model_test)


def setup(app: web.Application) -> None:
    app[MODEL_TEST] = asyncio.Lock()
