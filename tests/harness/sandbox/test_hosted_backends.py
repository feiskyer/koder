import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from koder_agent.harness.sandbox.backend import (
    SandboxBackendCapabilities,
    SandboxExecutionContext,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.registry import (
    BACKEND_IDS,
    create_backend_client_and_options,
    get_backend_spec,
    get_backend_status,
)

HOSTED_BACKENDS = (
    "cloudflare",
    "e2b",
    "modal",
    "vercel",
    "blaxel",
    "daytona",
)


class _FakeClient:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _FakeOptions:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


def _patch_backend_module(monkeypatch, backend_id: str):
    from koder_agent.harness.sandbox import registry

    spec = get_backend_spec(backend_id)
    assert spec is not None
    module = types.SimpleNamespace(
        **{
            spec.client_class: _FakeClient,
            spec.options_class or "Options": _FakeOptions,
        }
    )

    def fake_import_module(name: str):
        if name in spec.dependency_modules:
            return types.SimpleNamespace()
        if name == spec.module:
            return module
        if name == "docker":
            return types.SimpleNamespace(from_env=lambda: "docker-client")
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(registry.importlib, "import_module", fake_import_module)


def test_hosted_backend_status_reports_missing_credentials_without_secret_values(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_SANDBOX_WORKER_URL", raising=False)
    monkeypatch.setenv("CLOUDFLARE_SANDBOX_API_KEY", "secret-should-not-appear")

    status = get_backend_status("cloudflare")

    rendered = "\n".join((*status.credential_errors, status.reason, status.setup_hint or ""))

    assert status.available is False
    assert "CLOUDFLARE_SANDBOX_WORKER_URL" in rendered
    assert "secret-should-not-appear" not in rendered


def test_backend_import_diagnostics_do_not_copy_sdk_exception_secrets(monkeypatch):
    from koder_agent.harness.sandbox import registry

    def fail(_name):
        raise RuntimeError("malformed credential: synthetic-import-secret")

    monkeypatch.setattr(registry.importlib, "import_module", fail)
    status = get_backend_status("blaxel")
    assert not status.available
    assert "RuntimeError" in status.reason
    assert "synthetic-import-secret" not in str(status)


def test_blaxel_probe_accepts_the_published_core_sandbox_package_layout(
    tmp_path, python_child_environment
):
    package = tmp_path / "blaxel"
    for directory in (package, package / "core", package / "core" / "sandbox"):
        directory.mkdir()
        (directory / "__init__.py").write_text("")
    code = """
import os
os.environ['BL_API_KEY'] = 'synthetic-key'
os.environ['BL_WORKSPACE'] = 'synthetic-workspace'
from koder_agent.harness.sandbox.registry import get_backend_status
status = get_backend_status('blaxel')
assert status.available, status.reason
print('published layout accepted')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=python_child_environment,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "published layout accepted" in result.stdout


def test_cloudflare_worker_configuration_does_not_require_duplicate_environment_setting(
    monkeypatch,
):
    _patch_backend_module(monkeypatch, "cloudflare")
    monkeypatch.delenv("CLOUDFLARE_SANDBOX_WORKER_URL", raising=False)
    monkeypatch.setenv("KODER_TEST_WORKER", "https://worker.example")
    for value in ("https://worker.example", {"$env": "KODER_TEST_WORKER"}):
        status = get_backend_status("cloudflare", client_options={"worker_url": value})
        assert status.available
        assert not status.credential_errors


@pytest.mark.parametrize("auth", ["oidc", "access_token", "missing_scope"])
def test_vercel_availability_uses_provider_credential_resolution(monkeypatch, auth):
    import base64
    import json

    _patch_backend_module(monkeypatch, "vercel")
    for name in (
        "VERCEL_TOKEN",
        "VERCEL_OIDC_TOKEN",
        "VERCEL_PROJECT_ID",
        "VERCEL_TEAM_ID",
        "KODER_SANDBOX_VERCEL_PROJECT_ID",
        "KODER_SANDBOX_VERCEL_TEAM_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    if auth == "oidc":
        payload = (
            base64.urlsafe_b64encode(
                json.dumps({"project_id": "prj_fixture", "owner_id": "team_fixture"}).encode()
            )
            .decode()
            .rstrip("=")
        )
        monkeypatch.setenv("VERCEL_OIDC_TOKEN", f"e30.{payload}.synthetic-signature")
    else:
        monkeypatch.setenv("VERCEL_TOKEN", "synthetic-access-token")
        if auth == "access_token":
            monkeypatch.setenv("VERCEL_PROJECT_ID", "prj_fixture")
            monkeypatch.setenv("VERCEL_TEAM_ID", "team_fixture")
    status = get_backend_status("vercel")
    assert status.available is (auth != "missing_scope"), status.reason
    assert "synthetic-access-token" not in str(status)
    assert "synthetic-signature" not in str(status)
    if auth == "access_token":
        _, options = create_backend_client_and_options("vercel")
        assert options.kwargs == {"project_id": "prj_fixture", "team_id": "team_fixture"}


def test_modal_backend_status_requires_local_auth(monkeypatch):
    from koder_agent.harness.sandbox import registry

    _patch_backend_module(monkeypatch, "modal")
    monkeypatch.setattr(registry, "_modal_auth_configured", lambda: False)

    status = get_backend_status("modal")

    assert status.available is False
    assert "Modal credentials" in status.reason


def test_modal_backend_status_accepts_local_auth(monkeypatch):
    from koder_agent.harness.sandbox import registry

    _patch_backend_module(monkeypatch, "modal")
    monkeypatch.setattr(registry, "_modal_auth_configured", lambda: True)

    status = get_backend_status("modal")

    assert status.available is True
    assert status.reason == "available"


def test_unknown_backend_status_is_actionable():
    status = get_backend_status("nope")

    assert status.available is False
    assert status.reason == "unknown backend"
    assert "unix-local" in (status.setup_hint or "")


@pytest.mark.parametrize("backend_id", HOSTED_BACKENDS)
def test_hosted_backend_status_reports_import_failures(backend_id, monkeypatch):
    from koder_agent.harness.sandbox import registry

    spec = get_backend_spec(backend_id)
    assert spec is not None

    def missing_import(name: str):
        if name == spec.module:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return types.SimpleNamespace()

    monkeypatch.setattr(registry.importlib, "import_module", missing_import)

    status = get_backend_status(backend_id)

    assert status.available is False
    assert status.dependency_errors
    assert spec.module in status.dependency_errors[0]


@pytest.mark.parametrize("backend_id", HOSTED_BACKENDS)
def test_hosted_backend_status_reports_missing_credentials(backend_id, monkeypatch):
    spec = get_backend_spec(backend_id)
    assert spec is not None
    if not spec.credential_groups:
        pytest.skip(f"{backend_id} uses provider-local auth instead of required env vars")
    for group in spec.credential_groups:
        for name in group:
            monkeypatch.delenv(name, raising=False)
    _patch_backend_module(monkeypatch, backend_id)

    status = get_backend_status(backend_id)

    assert status.available is False
    assert status.credential_errors
    assert any(group[0] in status.credential_errors[0] for group in spec.credential_groups)


@pytest.mark.parametrize(
    ("backend_id", "env", "client_kwargs", "options_kwargs"),
    (
        (
            "cloudflare",
            {
                "CLOUDFLARE_SANDBOX_WORKER_URL": "https://worker.example",
                "CLOUDFLARE_SANDBOX_API_KEY": "cf-token",
            },
            {},
            {"worker_url": "https://worker.example", "api_key": "cf-token"},
        ),
        (
            "e2b",
            {"E2B_API_KEY": "e2b-token", "KODER_SANDBOX_E2B_TYPE": "custom-type"},
            {},
            {"sandbox_type": "custom-type", "allow_internet_access": True},
        ),
        (
            "modal",
            {"KODER_SANDBOX_MODAL_APP_NAME": "koder-test"},
            {},
            {"app_name": "koder-test"},
        ),
        (
            "vercel",
            {
                "VERCEL_TOKEN": "vercel-token",
                "KODER_SANDBOX_VERCEL_PROJECT_ID": "project-123",
                "KODER_SANDBOX_VERCEL_TEAM_ID": "team-123",
            },
            {"token": "vercel-token"},
            {"project_id": "project-123", "team_id": "team-123"},
        ),
        ("blaxel", {"BL_API_KEY": "synthetic-blaxel"}, {"token": "synthetic-blaxel"}, {}),
        (
            "daytona",
            {"DAYTONA_API_KEY": "synthetic-daytona", "DAYTONA_API_URL": "https://daytona.example"},
            {"api_key": "synthetic-daytona", "api_url": "https://daytona.example"},
            {},
        ),
    ),
)
def test_hosted_backend_options_are_constructed(
    backend_id, env, client_kwargs, options_kwargs, monkeypatch
):
    _patch_backend_module(monkeypatch, backend_id)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    client, options = create_backend_client_and_options(backend_id)

    assert client.kwargs == client_kwargs
    assert options.kwargs == options_kwargs


def test_docker_backend_options_are_constructed(monkeypatch):
    _patch_backend_module(monkeypatch, "docker")
    monkeypatch.setenv("KODER_SANDBOX_DOCKER_IMAGE", "python:test")

    client, options = create_backend_client_and_options("docker")

    assert client.args == ("docker-client",)
    assert options.kwargs == {"image": "python:test", "network_mode": None}


@pytest.mark.parametrize("network_access", (False, True))
def test_docker_network_access_is_wired_to_sdk_option(network_access, monkeypatch):
    _patch_backend_module(monkeypatch, "docker")
    policy = SandboxPolicy(mode="workspace-write", backend="docker", network_access=network_access)

    _, options = create_backend_client_and_options("docker", policy=policy)

    assert options.kwargs["network_mode"] == (None if network_access else "none")


@pytest.mark.asyncio
@pytest.mark.parametrize("network_access", (False, True))
async def test_real_docker_sdk_applies_network_policy_at_container_creation(
    network_access, monkeypatch
):
    import docker
    from agents.sandbox import Manifest

    requests = []
    container = types.SimpleNamespace(id="synthetic-container", start=lambda: None)

    def create_container(**kwargs):
        requests.append(kwargs)
        return container

    transport = types.SimpleNamespace(
        images=types.SimpleNamespace(get=lambda _image: object()),
        containers=types.SimpleNamespace(create=create_container),
    )
    monkeypatch.setattr(docker, "from_env", lambda: transport)
    policy = SandboxPolicy(mode="workspace-write", backend="docker", network_access=network_access)
    client, options = create_backend_client_and_options("docker", policy=policy)

    session = await client.create(manifest=Manifest(), options=options)

    assert len(requests) == 1
    assert requests[0].get("network_mode") == (None if network_access else "none")
    assert session.state.network_mode == (None if network_access else "none")


@pytest.mark.parametrize(
    ("network_access", "expected"),
    ((False, False), (True, True)),
)
def test_e2b_network_access_is_wired_to_sdk_option(network_access, expected, monkeypatch):
    _patch_backend_module(monkeypatch, "e2b")
    policy = SandboxPolicy(
        mode="workspace-write",
        backend="e2b",
        network_access=network_access,
    )

    _, options = create_backend_client_and_options("e2b", policy=policy)

    assert options.kwargs["allow_internet_access"] is expected


def test_e2b_capabilities_do_not_claim_domain_filtering(monkeypatch):
    from koder_agent.harness.sandbox import registry

    _patch_backend_module(monkeypatch, "e2b")
    monkeypatch.setenv("E2B_API_KEY", "e2b-token")

    status = registry.get_backend_status("e2b")

    assert status.capabilities.supports_network_policy == "enforced"
    assert status.capabilities.supports_domain_policy == "unsupported"


@pytest.mark.parametrize("backend_id", ("docker", *HOSTED_BACKENDS))
def test_current_backends_do_not_claim_workspace_sync_for_autoapproval(backend_id):
    spec = get_backend_spec(backend_id)
    assert spec is not None

    assert spec.capabilities.supports_workspace_isolation != "enforced"
    assert spec.capabilities.supports_repository_sync != "enforced"
    assert spec.capabilities.supports_protected_paths != "enforced"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_id", HOSTED_BACKENDS)
async def test_hosted_backend_uses_generic_sdk_adapter(backend_id, tmp_path, monkeypatch):
    from koder_agent.harness.sandbox import sdk_backend

    calls: list[str] = []

    class FakeStatus:
        available = True
        reason = "available"
        unavailable_reasons = ()
        capabilities = SandboxBackendCapabilities()

    class FakeExecResult:
        stdout = b"hosted-ok"
        stderr = b""
        exit_code = 0

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return None

        async def exec(self, command, *, timeout, shell):
            calls.append(f"exec:{command}:{timeout}:{shell}")
            return FakeExecResult()

    class FakeClient:
        async def create(self, *, manifest, options):
            calls.append(f"create:{manifest.root}:{options}")
            return FakeSession()

        async def delete(self, session):
            calls.append(f"delete:{session.__class__.__name__}")

    monkeypatch.setattr(sdk_backend, "select_backend_id", lambda requested: requested)
    monkeypatch.setattr(sdk_backend, "get_backend_status", lambda *_a, **_k: FakeStatus())
    monkeypatch.setattr(
        sdk_backend,
        "create_backend_client_and_options",
        lambda requested, *, policy: (FakeClient(), f"options:{requested}"),
    )

    result = await sdk_backend.execute_with_sdk_backend(
        SandboxExecutionContext(
            cwd=tmp_path,
            repo_root=tmp_path,
            command="printf hosted-ok",
            env={},
            timeout=5,
            background=False,
            session_id=None,
            policy=SandboxPolicy(mode="workspace-write", backend=backend_id),
            degradation_approved=True,
        )
    )

    assert result.sandboxed is True
    assert result.created is True
    assert result.executed is True
    assert result.backend_id == backend_id
    assert result.stdout == "hosted-ok"
    expected_root = "/workspace" if backend_id == "cloudflare" else str(tmp_path)
    assert calls == [
        f"create:{expected_root}:options:{backend_id}",
        "exec:printf hosted-ok:5:True",
        "delete:FakeSession",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_id", ("docker", *HOSTED_BACKENDS))
async def test_live_backend_workspace_scope_and_repository_sync_contract(backend_id, tmp_path):
    """Any future capability claim must pass the live workspace contract."""

    spec = get_backend_spec(backend_id)
    assert spec is not None
    capabilities = spec.capabilities
    if not (
        capabilities.supports_workspace_isolation == "enforced"
        and capabilities.supports_repository_sync == "enforced"
    ):
        pytest.skip(f"{backend_id} is intentionally ineligible for auto-approval")
    if os.environ.get("KODER_RUN_LIVE_SANDBOX_TESTS") != "1":
        pytest.skip("set KODER_RUN_LIVE_SANDBOX_TESTS=1 for credential-gated smoke tests")

    from koder_agent.harness.sandbox.sdk_backend import execute_with_sdk_backend

    status = get_backend_status(backend_id)
    if not status.available:
        pytest.skip(status.reason)
    (tmp_path / "AGENTS.md").write_text("# live contract\n", encoding="utf-8")
    outside_marker = "/tmp/koder-sandbox-live-outside-workspace"
    Path(outside_marker).unlink(missing_ok=True)
    result = await execute_with_sdk_backend(
        SandboxExecutionContext(
            cwd=tmp_path,
            repo_root=tmp_path,
            command=(
                "test -f AGENTS.md && touch backend-roundtrip.txt && "
                f"if touch {outside_marker}; then exit 42; fi"
            ),
            env={},
            timeout=30,
            background=False,
            session_id=None,
            policy=SandboxPolicy(
                mode="workspace-write",
                backend=backend_id,
                network_access=True,
            ),
            degradation_approved=True,
        )
    )

    assert result.exit_code == 0
    assert (tmp_path / "backend-roundtrip.txt").exists()
    assert not Path(outside_marker).exists()


def test_registry_still_covers_user_facing_backend_matrix():
    assert all(backend_id in BACKEND_IDS for backend_id in (*HOSTED_BACKENDS, "docker"))
