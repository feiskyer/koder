from __future__ import annotations

import io
import json
import tarfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from agents.extensions.sandbox.e2b import E2BSandboxClient, E2BSandboxClientOptions
from agents.sandbox import Manifest
from e2b.sandbox.sandbox_api import SandboxInfo

from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.e2b_control import E2B_V1_TEMPLATE, validate_workspace_archive
from koder_agent.harness.sandbox.policy import SandboxPolicy


def configured(**values):
    policy = SandboxPolicy.from_config(
        {"enabled": True, "executionMode": "workspace", "version": 1, "backend": "e2b", **values}
    )
    return prepare_backend_plan(policy, SimpleNamespace(backend="e2b"))


@pytest.mark.parametrize(
    "values",
    [
        {"clientOptions": {"mcp": {}}},
        {"clientOptions": {"auto_resume": True}},
        {"clientOptions": {"on_timeout": "pause"}},
        {"clientOptions": {"workspace_persistence": "snapshot"}},
        {"network": {"transport": "proxy"}},
        {"runAs": "root"},
        {"clientOptions": {"sandbox_type": "e2b_code_interpreter"}},
    ],
)
def test_unsupported_e2b_controls_reject_before_client_creation(values):
    with pytest.raises(BackendControlError):
        configured(**values)


def test_e2b_requires_host_tools_and_preserves_constrained_authority():
    from koder_agent.harness.sandbox.authority import AuthorityBound

    plan, adapter = configured()
    assert plan.network_path == "HostToolsOnly"
    adapter.check_required_capabilities(workspace_stdio=True)
    policy = SandboxPolicy.from_config(
        {"enabled": True, "executionMode": "workspace", "version": 1, "backend": "e2b"}
    )
    constrained = replace(plan, authority_bounds=(AuthorityBound("parent", plan.config),))
    actual, _ = prepare_backend_plan(
        policy, SimpleNamespace(backend="e2b"), prepared_plan=constrained
    )
    assert actual.authority_bounds == constrained.authority_bounds


def test_version_one_default_uses_verified_base_without_changing_legacy(monkeypatch):
    from koder_agent.harness.sandbox.registry import create_backend_client_and_options

    monkeypatch.delenv("KODER_SANDBOX_E2B_TYPE", raising=False)
    policy = SandboxPolicy.from_config({"enabled": True, "version": 1, "backend": "e2b"})
    client, options = create_backend_client_and_options("e2b", policy=policy)
    assert options.sandbox_type == "e2b"
    _, adapter = configured()
    _, effective = adapter.configure(client, options, Manifest())
    assert effective.template == E2B_V1_TEMPLATE
    _, legacy = create_backend_client_and_options("e2b")
    assert legacy.sandbox_type == "e2b_code_interpreter"


def test_unverified_environment_selected_type_fails_before_create(monkeypatch):
    from koder_agent.harness.sandbox.registry import create_backend_client_and_options

    monkeypatch.setenv("KODER_SANDBOX_E2B_TYPE", "e2b_code_interpreter")
    policy = SandboxPolicy.from_config({"enabled": True, "version": 1, "backend": "e2b"})
    client, options = create_backend_client_and_options("e2b", policy=policy)
    _, adapter = configured()
    with pytest.raises(BackendControlError, match="Code Interpreter"):
        adapter.configure(client, options, Manifest())


@pytest.mark.parametrize("root", ["/", "/etc", "/home/user", "/home/user/.config", "/proc"])
def test_workspace_restore_cannot_replace_template_startup_paths(root):
    _, adapter = configured()
    with pytest.raises(BackendControlError, match="dedicated"):
        adapter.configure(
            E2BSandboxClient(), E2BSandboxClientOptions(sandbox_type="e2b"), Manifest(root=root)
        )


@pytest.mark.parametrize("kind", ["escape", "symlink", "setuid", "native"])
def test_unsafe_workspace_archives_never_reach_a_new_vm(kind):
    stream = io.BytesIO()
    if kind == "native":
        stream.write(b'E2B_SANDBOX_SNAPSHOT_V1\n{"snapshot_id":"synthetic"}')
    else:
        with tarfile.open(fileobj=stream, mode="w") as archive:
            member = tarfile.TarInfo("../etc/profile" if kind == "escape" else "repo/file")
            if kind == "symlink":
                member.type, member.linkname = tarfile.SYMTYPE, "/etc/profile"
            if kind == "setuid":
                member.mode = 0o4755
            archive.addfile(member, io.BytesIO())
    with pytest.raises((ValueError, tarfile.TarError, BackendControlError)):
        validate_workspace_archive(stream)


def test_native_lease_tracks_real_idle_and_absolute_without_touching_them():
    _, adapter = configured()
    saved = {
        "absolute_expires_at": time.time() + 40,
        "idle_expires_at": time.time() + 7,
        "had_active_operations": False,
    }

    def remaining():
        deadlines = [saved["absolute_expires_at"]]
        if not saved["had_active_operations"]:
            deadlines.append(saved["idle_expires_at"])
        return min(deadlines) - time.time()

    adapter.bind_control(
        SimpleNamespace(
            identity=SimpleNamespace(generation="lease-test"), remaining_lease_seconds=remaining
        )
    )
    assert 5 <= adapter.lease_seconds() <= 7
    saved["had_active_operations"] = True
    assert 38 <= adapter.lease_seconds() <= 40
    assert saved["idle_expires_at"] < time.time() + 8


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_recovery_reuses_original_account_after_allocation_retirement(
    tmp_path, monkeypatch, cached
):
    from koder_agent.harness.sandbox.recovery import save_allocation

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.profile.harness_home_dir", lambda: tmp_path / "home"
    )
    _, adapter = configured()
    identity = SimpleNamespace(generation="b" * 32, session_id="session", node_id="main")
    adapter.bind_control(SimpleNamespace(identity=identity))
    previous = save_allocation(
        {
            "version": 1,
            "generation": "a" * 32,
            "backend": "e2b",
            "origin": str(tmp_path),
            "settings_origin": str(tmp_path),
            "session_id": "session",
            "root_session_id": "session",
            "node_id": "main",
            "runtime_id": "old-runtime",
            "data_root": str(tmp_path / "workspace"),
            "policy_digest": "policy",
            "request_state": "deleted",
            "creation_settled": True,
            "cleanup_requested": True,
            "backend_context": {"domain": "test.invalid", "credential_fingerprint": "f" * 64},
            "resource_ids": {"sandbox_id": "old-vm"},
            "stop_result": {"status": "confirmed-deleted", "reason": "test-retirement"},
        }
    )
    await adapter.prepare_recovery(
        {"sandbox_state": {"metadata": {"koder_workspace_generation": "a" * 32}}},
        data_root=Path(previous["data_root"]),
        allocations=[previous] if cached else [],
    )
    assert adapter.owner == identity.generation
    assert adapter.recovery_context == previous["backend_context"]
    assert adapter.sandbox is None  # Context lookup does not allocate compute.


@pytest.mark.asyncio
async def test_preparation_environment_uses_verified_template_and_native_runtime():
    _, adapter = configured()
    info = SandboxInfo(
        sandbox_id="first-instance",
        sandbox_domain=None,
        template_id=E2B_V1_TEMPLATE,
        name=None,
        metadata={"koder_workspace_generation": adapter.owner},
        started_at=datetime.now(timezone.utc),
        end_at=datetime.now(timezone.utc),
        state="running",
        cpu_count=2,
        memory_mb=512,
        envd_version="0.4.2",
        allow_internet_access=False,
        network={"deny_out": ["0.0.0.0/0"]},
        lifecycle={"on_timeout": "kill", "auto_resume": False},
    )
    measured = {
        "os": "Linux",
        "architecture": "x86_64",
        "python_version": "3.13.1",
        "os_release_sha256": "a" * 64,
        "python_sha256": "b" * 64,
        "shell_sha256": "c" * 64,
    }
    command = AsyncMock(return_value=SimpleNamespace(exit_code=0, stdout=json.dumps(measured)))
    adapter.sandbox = SimpleNamespace(
        get_info=AsyncMock(return_value=info), commands=SimpleNamespace(run=command)
    )
    session = SimpleNamespace(state=SimpleNamespace(sandbox_id=info.sandbox_id))
    workspace = SimpleNamespace(start=AsyncMock(return_value=session))
    first = await adapter.preparation_environment(workspace)
    assert first == {
        "kind": "e2b-template-runtime-v1",
        "template_id": E2B_V1_TEMPLATE,
        "envd_version": "0.4.2",
        **measured,
    }
    sent = command.call_args.kwargs
    assert sent["user"] == "root" and sent["envs"]["HOME"] == "/root"
    assert sent["timeout"] == 10 and sent["request_timeout"] == 15
    info.sandbox_id = session.state.sandbox_id = "replacement-instance"
    assert await adapter.preparation_environment(workspace) == first
    info.envd_version = "0.4.3"
    assert await adapter.preparation_environment(workspace) != first
    info.metadata = {"koder_workspace_generation": "another-owner"}
    command.reset_mock()
    with pytest.raises(BackendControlError, match="ownership"):
        await adapter.preparation_environment(workspace)
    command.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_template_keeps_native_policy_and_identity_checks():
    template = "explicit-template-id"
    _, adapter = configured(clientOptions={"template": template})
    _, options = adapter.configure(
        E2BSandboxClient(),
        E2BSandboxClientOptions(sandbox_type="e2b", template=template),
        Manifest(root="/workspace"),
    )
    assert options.template == template and options.allow_internet_access is False
    info = SimpleNamespace(
        sandbox_id="owned",
        metadata={"koder_workspace_generation": adapter.owner},
        allow_internet_access=False,
        network={"deny_out": ["0.0.0.0/0"]},
        lifecycle={"on_timeout": "kill", "auto_resume": False},
        state="running",
        template_id=template,
    )
    adapter.sandbox = SimpleNamespace(get_info=AsyncMock(return_value=info))
    session = SimpleNamespace(state=SimpleNamespace(sandbox_id="owned"))
    assert await adapter._verified_info(session) is info
    info.template_id = "alias-resolved-to-another-id"
    with pytest.raises(BackendControlError, match="exact ID"):
        await adapter._verified_info(session)
    info.template_id = template
    info.network = {}
    with pytest.raises(BackendControlError, match="ownership"):
        await adapter._verified_info(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["session_id", "node_id"])
async def test_recovery_rejects_another_owners_account_context(tmp_path, field):
    _, adapter = configured()
    adapter.bind_control(
        SimpleNamespace(
            identity=SimpleNamespace(generation="b" * 32, session_id="session", node_id="main")
        )
    )
    previous = {
        "generation": "a" * 32,
        "session_id": "session",
        "node_id": "main",
        "backend_context": {"domain": "test.invalid"},
        field: "another-owner",
    }
    with pytest.raises(BackendControlError, match="different ownership"):
        await adapter.prepare_recovery(
            {"sandbox_state": {"metadata": {"koder_workspace_generation": "a" * 32}}},
            data_root=tmp_path,
            allocations=[previous],
        )
    assert adapter.recovery_context is None


@pytest.mark.asyncio
async def test_setup_replacement_preserves_actual_template_without_mutating_options():
    _, adapter = configured()
    options = E2BSandboxClientOptions(sandbox_type="e2b", template="base", timeout=29)
    workspace = SimpleNamespace(
        start=AsyncMock(return_value=SimpleNamespace(state=SimpleNamespace(template="resolved")))
    )
    replacement = await adapter.replacement_options(workspace, options)
    assert replacement.template == "resolved"
    assert options.template == "base"
    assert replacement.timeout == options.timeout


@pytest.mark.asyncio
async def test_create_uses_clean_control_environment_and_wraps_workload_in_owned_domain(
    monkeypatch,
):
    import koder_agent.harness.sandbox.e2b_control as module

    _, adapter = configured()
    adapter.allocation_context = AsyncMock(return_value={})
    adapter.prepare_process_domain = AsyncMock()
    adapter.verify_session = AsyncMock()
    adapter.start_lease = Mock()
    native = SimpleNamespace(
        sandbox_id="synthetic",
        commands=Mock(),
        pty=Mock(),
        files=SimpleNamespace(make_dir=AsyncMock(), write=AsyncMock(), read=AsyncMock()),
    )
    create = AsyncMock(return_value=native)
    monkeypatch.setattr(module, "_import_sandbox_class", lambda _: SimpleNamespace(create=create))
    manifest = Manifest(environment={"value": {"LD_PRELOAD": "/workspace/repo/loader.so"}})
    client, options = adapter.configure(
        E2BSandboxClient(), E2BSandboxClientOptions(sandbox_type="e2b"), manifest
    )
    session = await client.create(manifest=manifest, options=options)
    args = create.call_args.kwargs
    assert "LD_PRELOAD" not in args["envs"]
    assert args["envs"]["PYTHONSAFEPATH"] == "1"
    assert args["allow_internet_access"] is False
    assert args["lifecycle"] == {"on_timeout": "kill", "auto_resume": False}
    assert args["idempotency_key"] == adapter.owner
    assert adapter.workload_environment["LD_PRELOAD"] == "/workspace/repo/loader.so"
    launch = session._inner._prepare_exec_command("id", shell=False, user="koder-workload")
    assert launch == ["exec", "/usr/bin/python3", "-I", adapter.launcher_path, "id"]
    with pytest.raises(BackendControlError, match="identity"):
        session._inner._prepare_exec_command("id", shell=False, user="another-user")
    path = Path("/workspace/memories/raw_memories")
    session._inner._check_mkdir_with_exec = AsyncMock(return_value=path)
    await session._inner.mkdir(path, parents=True, user="koder-workload")
    assert native.files.make_dir.call_args.kwargs["user"] == "koder-workload"
    session._inner._check_write_with_exec = AsyncMock()
    session._inner._validate_path_access = AsyncMock(return_value=path / "entry.md")
    await session._inner.write(path / "entry.md", io.BytesIO(b"synthetic"), user="koder-workload")
    assert native.files.write.call_args.kwargs["user"] == "koder-workload"
