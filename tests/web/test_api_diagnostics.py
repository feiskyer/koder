"""``/api/diagnostics``: facts about the installation and the command line's own checks."""

import asyncio
import json
import os
import platform
import sys
import time

import pytest

LIBRARIES = ("openai-agents", "litellm", "mcp", "aiohttp")
API_KEY = "sk-live-secret-1234567890abcdef"


@pytest.fixture(autouse=True)
def _plain_environment(monkeypatch):
    for name in ("KODER_MODEL", "KODER_API_KEY", "OPENAI_API_KEY", "KODER_NO_UPDATE_CHECK", "CI"):
        monkeypatch.delenv(name, raising=False)


async def _json(response, status=200):
    payload = await response.json()
    assert response.status == status, payload
    return payload


def _configure(api, text):
    """Write this test's ``config.yaml``."""
    home = api.home / ".koder"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(text)


# -- facts --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_diagnostics_report_versions_platform_paths_and_the_gateway(api):
    from koder_agent.harness.version_info import resolve_runtime_version
    from koder_agent.web.http import SUPERVISOR

    payload = await _json(await api.get("/api/diagnostics"))

    assert set(payload) == {"versions", "platform", "paths", "gateway"}
    assert list(payload["versions"]) == ["koder", "python", *LIBRARIES]
    assert payload["versions"]["koder"] == resolve_runtime_version()
    assert payload["versions"]["python"] == platform.python_version()
    assert all(payload["versions"][name] for name in LIBRARIES)
    assert payload["platform"]["system"] == platform.system()
    assert payload["platform"]["machine"] == platform.machine()
    assert payload["platform"]["machine"] in payload["platform"]["summary"]

    paths = {entry["id"]: entry for entry in payload["paths"]}
    home = api.home / ".koder"
    assert list(paths) == [
        "config",
        "settings",
        "project_settings",
        "database",
        "logs",
        "worker_logs",
        "cwd",
        "python",
    ]
    assert paths["config"]["path"] == str(home / "config.yaml")
    assert paths["settings"]["path"] == str(home / "settings.json")
    assert paths["project_settings"]["path"] == str(api.project / ".koder" / "settings.json")
    assert paths["database"]["path"] == str(home / "koder.db")
    assert paths["logs"]["path"] == str(home / "logs")
    assert paths["worker_logs"]["path"] == str(api.app[SUPERVISOR].log_dir)
    # Nothing has been written to this home yet.
    for name in ("config", "settings", "project_settings", "database", "logs", "worker_logs"):
        assert (paths[name]["exists"], paths[name]["size"]) == (False, None), name
    assert paths["cwd"] == {
        "id": "cwd",
        "path": str(api.project.resolve()),
        "kind": "directory",
        "exists": True,
        "size": None,
    }
    assert paths["python"]["path"] == sys.executable and paths["python"]["exists"] is True

    gateway = payload["gateway"]
    assert gateway["host"] == "127.0.0.1" and gateway["port"] == api.server.port
    assert gateway["url"] == f"http://127.0.0.1:{api.server.port}"
    assert gateway["pid"] == os.getpid() and gateway["cwd"] == str(api.project.resolve())


@pytest.mark.asyncio
async def test_paths_report_what_exists_and_how_large_the_database_is(api):
    from koder_agent.web import store

    home = api.home / ".koder"
    (home / "logs" / "mcp").mkdir(parents=True)
    _configure(api, "model:\n  name: demo\n")
    (home / "settings.json").mkdir()  # A directory where a file belongs is not the file.
    await store.rename_session("s1", "A session")

    payload = await _json(await api.get("/api/diagnostics"))
    paths = {entry["id"]: entry for entry in payload["paths"]}

    assert (paths["config"]["exists"], paths["config"]["size"]) == (True, 20)
    assert paths["settings"]["exists"] is False
    assert paths["logs"]["exists"] is True and paths["logs"]["size"] is None
    assert paths["database"]["exists"] is True
    assert paths["database"]["size"] == (home / "koder.db").stat().st_size > 0


# -- doctor -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_doctor_returns_the_command_lines_report_as_checks(api, monkeypatch):
    from koder_agent.harness import diagnostics

    _configure(api, f"model:\n  provider: anthropic\n  name: claude-demo\n  api_key: {API_KEY}\n")
    monkeypatch.setattr(
        diagnostics, "detect_ripgrep_status", lambda: (True, "system", "/usr/bin/rg")
    )

    response = await api.post("/api/diagnostics/doctor")
    text = await response.text()
    payload = json.loads(text)
    checks = {check["name"]: check for check in payload["checks"]}

    assert response.status == 200 and API_KEY not in text
    assert list(checks) == [
        "cwd",
        "python",
        "installation_type",
        "invoked_binary",
        "config_path",
        "model",
        "provider",
        "permission_mode",
        "auth_configured",
        "workspace_trusted",
        "mcp_servers",
        "ripgrep",
    ]
    assert all(set(check) == {"name", "status", "detail"} for check in payload["checks"])
    assert {check["status"] for check in payload["checks"]} == {"ok"}
    assert checks["model"]["detail"] == "claude-demo"
    assert checks["provider"]["detail"] == "anthropic"
    assert checks["config_path"]["detail"] == str(api.home / ".koder" / "config.yaml")
    assert checks["auth_configured"]["detail"] == "true"
    assert checks["mcp_servers"]["detail"] == "0"
    assert checks["ripgrep"] == {
        "name": "ripgrep",
        "status": "ok",
        "detail": "/usr/bin/rg (system)",
    }
    # What `koder doctor` prints, as printed.
    assert payload["output"].splitlines()[5:7] == ["model: claude-demo", "provider: anthropic"]
    assert "ripgrep_path: /usr/bin/rg" in payload["output"]


@pytest.mark.asyncio
async def test_doctor_fails_the_check_it_measured(api, monkeypatch):
    from koder_agent.harness import diagnostics

    monkeypatch.setattr(
        diagnostics, "detect_ripgrep_status", lambda: (False, "missing", "not found")
    )

    payload = await _json(await api.post("/api/diagnostics/doctor"))
    statuses = {check["name"]: check["status"] for check in payload["checks"]}

    assert statuses.pop("ripgrep") == "fail"
    assert statuses.pop("auth_configured") == "fail"
    assert set(statuses.values()) == {"ok"}
    assert payload["checks"][-1]["detail"] == "not found (missing)"
    assert "ripgrep_working: false" in payload["output"]


@pytest.mark.asyncio
async def test_a_doctor_that_cannot_run_is_a_failed_check(api):
    _configure(api, "model:\n  reasoning_effort: extreme\n")

    payload = await _json(await api.post("/api/diagnostics/doctor"))

    assert [check["name"] for check in payload["checks"]] == ["doctor"]
    assert payload["checks"][0]["status"] == "fail"
    assert "reasoning_effort" in payload["checks"][0]["detail"]
    assert payload["output"] == ""


@pytest.mark.asyncio
async def test_doctor_is_bounded_in_time(api, monkeypatch):
    from koder_agent.harness import diagnostics as doctor
    from koder_agent.web.api import diagnostics

    async def slow():
        await asyncio.sleep(0.5)
        return {}

    monkeypatch.setattr(doctor, "collect_doctor_report", slow)
    monkeypatch.setattr(diagnostics, "DOCTOR_TIMEOUT", 0.05)

    started = time.monotonic()
    payload = await _json(await api.post("/api/diagnostics/doctor"), 504)

    assert time.monotonic() - started < 0.4
    assert "did not finish" in payload["error"]


# -- updates ------------------------------------------------------------------------


@pytest.fixture
def pypi(monkeypatch):
    """PyPI's answer, and proof that nothing was installed while asking."""
    from koder_agent.harness import upgrade, version_info

    state = {"latest": "99.1.0", "calls": 0}

    def fetch(timeout=3.0):
        state["calls"] += 1
        return state["latest"]

    def refuse(*_args, **_kwargs):
        raise AssertionError("an update check must not run the upgrade command")

    monkeypatch.setattr(version_info, "_fetch_latest_pypi_version", fetch)
    monkeypatch.setattr(upgrade.subprocess, "run", refuse)
    monkeypatch.setattr(upgrade, "run_upgrade", refuse)
    return state


@pytest.mark.asyncio
async def test_update_reports_the_latest_version_and_the_upgrade_command(api, pypi):
    from koder_agent.harness.upgrade import detect_upgrade_plan
    from koder_agent.harness.version_info import resolve_runtime_version

    payload = await _json(await api.get("/api/diagnostics/update"))
    plan = detect_upgrade_plan()

    assert payload == {
        "current": resolve_runtime_version(),
        "latest": "99.1.0",
        "available": True,
        "reason": None,
        "channel": plan.channel,
        "command": payload["command"],
    }
    # The command `koder upgrade --dry-run` prints, quoted for a shell.
    assert payload["command"].split()[-1] == "koder" and plan.command[0] in payload["command"]
    assert pypi["calls"] == 1

    # The runtime's own cache answers for a day; asking again does not go out.
    pypi["latest"] = "99.2.0"
    cached = await _json(await api.get("/api/diagnostics/update"))
    refreshed = await _json(await api.get("/api/diagnostics/update?refresh=1"))

    assert (
        json.loads((api.home / ".koder" / "version_check.json").read_text())["latest"] == "99.2.0"
    )
    assert (cached["latest"], refreshed["latest"], pypi["calls"]) == ("99.1.0", "99.2.0", 2)


@pytest.mark.asyncio
async def test_update_says_when_this_version_is_the_latest(api, pypi):
    pypi["latest"] = "0.0.1"

    payload = await _json(await api.get("/api/diagnostics/update"))

    assert (payload["latest"], payload["available"], payload["reason"]) == ("0.0.1", False, None)


@pytest.mark.asyncio
async def test_an_unreachable_index_is_unknown_with_a_reason(api, pypi):
    pypi["latest"] = None

    payload = await _json(await api.get("/api/diagnostics/update"))

    assert payload["latest"] is None and payload["available"] is None
    assert "PyPI" in payload["reason"]
    assert payload["current"] and payload["command"]
    assert not (api.home / ".koder" / "version_check.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("variable", ["KODER_NO_UPDATE_CHECK", "CI"])
async def test_the_update_check_stays_off_when_the_environment_says_so(
    api, pypi, monkeypatch, variable
):
    monkeypatch.setenv(variable, "1")

    payload = await _json(await api.get("/api/diagnostics/update?refresh=1"))

    assert pypi["calls"] == 0
    assert payload["latest"] is None and payload["available"] is None
    assert variable in payload["reason"] and payload["command"]


# -- model test ---------------------------------------------------------------------


@pytest.fixture
def model(monkeypatch):
    """The model call, scripted: what it is asked, and what it answers or raises."""
    from koder_agent.utils import client

    state = {"asked": [], "answer": "OK", "delay": 0.0, "exports": {}}

    async def llm_completion(messages, **options):
        state["asked"].append((messages, options))
        os.environ.update(state["exports"])
        await asyncio.sleep(state["delay"])
        if isinstance(state["answer"], Exception):
            raise state["answer"]
        return state["answer"]

    monkeypatch.setattr(client, "llm_completion", llm_completion)
    return state


@pytest.mark.asyncio
async def test_the_model_test_sends_one_small_request_and_times_it(api, model):
    model["delay"] = 0.02

    payload = await _json(await api.post("/api/diagnostics/model-test"))

    assert set(payload) == {"ok", "model", "latency_ms", "error"}
    assert payload["ok"] is True and payload["error"] is None
    assert payload["model"].endswith("gpt-4.1")
    assert 20 <= payload["latency_ms"] < 5000
    assert model["asked"] == [([{"role": "user", "content": "Reply with OK"}], {})]


@pytest.mark.asyncio
async def test_a_failed_model_test_reports_the_error_without_the_key(api, model, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", API_KEY)
    model["answer"] = RuntimeError(
        f"401 Incorrect API key provided: {API_KEY}.\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.signature"
    )

    response = await api.post("/api/diagnostics/model-test")
    text = await response.text()
    payload = json.loads(text)

    assert response.status == 200
    assert API_KEY not in text and "eyJhbGciOiJIUzI1NiJ9" not in text
    assert payload["ok"] is False and payload["model"] == "gpt-4.1"
    assert payload["error"] == (
        "RuntimeError: 401 Incorrect API key provided: [hidden]. Authorization: [hidden]"
    )
    assert isinstance(payload["latency_ms"], int)


@pytest.mark.asyncio
async def test_a_key_stored_in_the_configuration_is_hidden_too(api, model):
    _configure(
        api,
        "model:\n  provider: openrouter\n  name: demo/model\n  api_key: config-stored-credential\n",
    )
    model["answer"] = ValueError("rejected credential config-stored-credential")

    payload = await _json(await api.post("/api/diagnostics/model-test"))

    assert payload["error"] == "ValueError: rejected credential [hidden]"
    assert payload["model"] == "litellm/openrouter/demo/model"


@pytest.mark.asyncio
async def test_a_model_that_does_not_answer_times_out(api, model, monkeypatch):
    from koder_agent.web.api import diagnostics

    monkeypatch.setattr(diagnostics, "MODEL_TEST_TIMEOUT", 0.05)
    model["delay"] = 5

    started = time.monotonic()
    payload = await _json(await api.post("/api/diagnostics/model-test"))

    assert time.monotonic() - started < 2
    assert payload["ok"] is False and payload["error"] == "No reply within 0 seconds."


@pytest.mark.asyncio
async def test_an_invalid_configuration_fails_the_model_test_before_any_request(api, model):
    _configure(api, "model:\n  reasoning_effort: extreme\n")

    payload = await _json(await api.post("/api/diagnostics/model-test"))

    assert payload["ok"] is False and payload["model"] is None and payload["latency_ms"] is None
    assert "reasoning_effort" in payload["error"]
    assert model["asked"] == []


@pytest.mark.asyncio
async def test_the_model_test_leaves_no_routing_variables_in_the_gateway(api, model, monkeypatch):
    """The client exports Azure and Vertex settings; sessions started later must not inherit them."""
    monkeypatch.delenv("AZURE_API_BASE", raising=False)
    monkeypatch.setenv("AZURE_API_VERSION", "2024-01-01")
    model["exports"] = {
        "AZURE_API_BASE": "https://example.invalid",
        "AZURE_API_VERSION": "2025-02-02",
    }

    payload = await _json(await api.post("/api/diagnostics/model-test"))

    assert payload["ok"] is True
    assert "AZURE_API_BASE" not in os.environ
    # What was set before the test belongs to whoever set it.
    assert os.environ["AZURE_API_VERSION"] == "2025-02-02"


def test_the_three_areas_are_served():
    from koder_agent.web.api import areas

    assert {"accounts", "usage", "diagnostics"} <= set(areas())
