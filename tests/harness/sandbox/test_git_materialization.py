from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import time
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
from agents.sandbox.entries import Dir, File, GitRepo

from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.git_materialization import (
    compile_git_blobs,
    git_url,
    materialize_git,
    parse_git_tree,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from tests.harness.sandbox.test_capabilities import DEFINITION, runtime_for, session_for
from tests.harness.sandbox.test_sdk_binding import binding as binding

SOURCE = {"type": "git_repo", "host": "git.example.test", "repo": "owner/tools", "ref": "main"}
MANIFEST = {"entries": {"source": SOURCE}}


def test_git_plan_selects_forced_proxy_and_rejects_unsupported_paths_before_create():
    raw = {
        "version": 1,
        "enabled": True,
        "manifest": MANIFEST,
        "network": {"setup": {"mode": "enabled"}},
    }
    policy = SandboxPolicy.from_config(raw)
    for backend in ("docker", "apple-container", "quicksand"):
        plan, _ = prepare_backend_plan(policy, SimpleNamespace(backend=backend))
        assert plan.network_path == "ForcedProxy", backend
    # Cloud compute fetches Git through the stdio relay when no proxyRoute is set.
    plan, adapter = prepare_backend_plan(policy, SimpleNamespace(backend="e2b"))
    assert plan.network_path == "ForcedProxy" and adapter.proxy_relay
    with pytest.raises(BackendControlError, match="Git sources require a verified ForcedProxy"):
        prepare_backend_plan(policy, SimpleNamespace(backend="vercel"))
    raw["network"]["transport"] = "host_tools"
    with pytest.raises(BackendControlError, match="HostToolsOnly cannot fetch Git"):
        prepare_backend_plan(SandboxPolicy.from_config(raw), SimpleNamespace(backend="docker"))
    raw["network"] = {"setup": {"mode": "disabled"}}
    with pytest.raises(BackendControlError, match="enabled SETUP"):
        prepare_backend_plan(SandboxPolicy.from_config(raw), SimpleNamespace(backend="docker"))


@pytest.mark.parametrize(
    "fields",
    [
        {"host": "ssh://git.example.test"},
        {"host": "user:secret@git.example.test"},
        {"repo": "git@git.example.test:repo"},
        {"repo": "https://git.example.test/repo"},
        {"repo": "../escape"},
        {"ref": "--upload-pack=bad"},
        {"ref": "main:other"},
        {"subpath": "../escape"},
        {"ephemeral": True},
    ],
)
def test_git_source_rejects_ssh_helpers_credentials_and_traversal(fields):
    with pytest.raises(ValueError):
        git_url(GitRepo.model_validate({**SOURCE, **fields}))


def tree_entry(path, content=b"payload", mode="100644", kind="blob"):
    oid = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    return f"{mode} {kind} {oid} {len(content)}\t{path}\0".encode(), oid


def parse(data, **limits):
    return parse_git_tree(
        data, **{"max_entries": 20, "max_bytes": 1000, "max_file_bytes": 1000, **limits}
    )


@pytest.mark.parametrize(
    "path,mode,kind",
    [
        ("../escape", "100644", "blob"),
        ("/escape", "100644", "blob"),
        ("link", "120000", "blob"),
        ("submodule", "160000", "commit"),
    ],
)
def test_git_tree_rejects_links_submodules_and_paths(path, mode, kind):
    data, _ = tree_entry(path, mode=mode, kind=kind)
    with pytest.raises(ValueError):
        parse(data)


def test_git_tree_and_blob_stream_are_bounded_and_verify_exact_content():
    data, oid = tree_entry("scripts/run.py", b"print('safe')\n", mode="100755")
    private, _ = tree_entry(".env", b"private")
    entries = parse(data + private)
    assert entries == [(PurePosixPath("scripts/run.py"), oid, 14, 0o755)]
    blob = f"{oid} blob 14\n".encode() + b"print('safe')\n\n"
    compiled = compile_git_blobs(io.BytesIO(blob), entries)
    assert compiled.children["scripts"].children["run.py"].content == b"print('safe')\n"
    assert compiled.children["scripts"].children["run.py"].permissions.to_mode() & 0o777 == 0o755
    with pytest.raises(ValueError, match="fetched commit"):
        compile_git_blobs(io.BytesIO(blob.replace(b"safe", b"evil")), entries)
    with pytest.raises(ValueError, match="byte limit"):
        parse(data, max_bytes=1)
    with pytest.raises(ValueError, match="entry limit"):
        parse(data, max_entries=1)
    with pytest.raises(ValueError, match="duplicate"):
        parse(data + data)


@pytest.mark.asyncio
async def test_git_package_defers_fetch_freezes_source_and_restores_without_fetch(
    binding, monkeypatch
):
    runtime = runtime_for(binding, capabilities={"tools": {"manifestTarget": "source"}})
    runtime.execution_plan = SimpleNamespace(config=runtime.policy.enhancement)
    packages = runtime.capability_packages
    manifest = await packages.configure(MANIFEST, eager_ids=("tools",))
    assert manifest["entries"] == {}
    assert packages.packages["tools"].record is None
    session = await session_for(binding)
    await packages.bind(session)
    with pytest.raises(ValueError, match="initial SETUP"):
        await packages.path_for("tools")
    calls = []

    async def fetch(*args, **kwargs):
        calls.append(args[2])
        return Dir(
            children={
                "SKILL.md": File(content=DEFINITION.encode()),
                "script.py": File(content=b"version-one"),
            }
        ), "1" * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    await packages.prepare_sources(session)
    await packages.bind(session)
    await runtime.skills.bind(session)
    skill = await runtime.skills.get("package-skill", activate=False)
    assert "Version one" in skill.content
    record = packages.saved_state()["packages"]["tools"]
    assert record["git_commit"] == "1" * 40
    assert "script.py" in record["files"]
    assert "prepared_files" not in record
    assert len(calls) == 1
    saved = packages.saved_state()
    restored = runtime_for(
        binding,
        capabilities={"tools": {"manifestTarget": "source"}},
        generation="second",
        recovery={"content": {"packages": saved}, "control": {"identity": {"generation": "first"}}},
    )
    restored.execution_plan = SimpleNamespace(config=restored.policy.enhancement)
    await restored.capability_packages.configure(MANIFEST, restoring=True)
    await restored.capability_packages.prepare_sources(session)
    await restored.capability_packages.bind(session)
    assert len(calls) == 1
    assert runtime.capability_packages.budget.files == 2
    assert runtime.capability_packages.budget.bytes == len(DEFINITION.encode()) + len(
        b"version-one"
    )
    assert restored.capability_packages.budget.files == 0
    assert restored.capability_packages.packages["tools"].record["revision"] == record["revision"]
    corrupted = copy.deepcopy(saved)
    corrupted["packages"]["tools"]["git_commit"] = "2" * 40
    invalid = runtime_for(
        binding,
        capabilities={"tools": {"manifestTarget": "source"}},
        generation="third",
        recovery={
            "content": {"packages": corrupted},
            "control": {"identity": {"generation": "first"}},
        },
    )
    with pytest.raises(ValueError, match="recovery manifest is invalid"):
        await invalid.capability_packages.configure(MANIFEST, restoring=True)
    packages.cleanup()
    restored.capability_packages.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["from_", "lazy_from"])
async def test_native_git_skills_share_one_package_and_register_child_definitions(
    binding, monkeypatch, field
):
    runtime = runtime_for(binding)
    source = SOURCE if field == "from_" else {"source": SOURCE}
    raw = {
        **runtime.policy.raw,
        "importProject": False,
        "skills": {field: source, "skills_path": "library"},
    }
    runtime.policy = SandboxPolicy.from_config(raw)
    runtime.execution_plan = SimpleNamespace(config=runtime.policy.enhancement)
    manifest = await runtime.skills.configure({})
    assert isinstance(manifest["entries"][PurePosixPath("library")], GitRepo)
    passive = await runtime.capability_packages.configure(manifest)
    assert passive["entries"] == {}
    assert set(runtime.capability_packages.packages) == {"git:library"}

    async def fetch(*_, **kwargs):
        return Dir(
            children={"child": Dir(children={"SKILL.md": File(content=DEFINITION.encode())})}
        ), "a" * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    session = await session_for(binding)
    await runtime.capability_packages.prepare_sources(session)
    await runtime.capability_packages.bind(session)
    await runtime.skills.bind(session)
    canonical = runtime.capability_packages.packages["git:library"].root
    assert canonical.startswith(".koder/capabilities/")
    assert runtime.skills.paths["package-skill"] == canonical + "/child"
    assert "Version one" in (await runtime.skills.get("package-skill", activate=False)).content
    runtime.capability_packages.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [False, True])
async def test_git_manifest_target_is_independent_from_shared_frozen_package(
    binding, monkeypatch, declared
):
    options = (
        {
            "tools": {"manifestTarget": "source"},
            "selected": {"manifestTarget": "source", "resources": ["file.txt"]},
            "nested": {"manifestTarget": "source/nested"},
        }
        if declared
        else {}
    )
    runtime = runtime_for(binding, capabilities=options)
    runtime.execution_plan = SimpleNamespace(config=runtime.policy.enhancement)
    packages = runtime.capability_packages
    await packages.configure(MANIFEST)
    calls = []

    async def fetch(*args, **kwargs):
        calls.append(args[2])
        return Dir(
            children={
                "file.txt": File(content=b"frozen"),
                "other.txt": File(content=b"other"),
                "nested": Dir(children={"value.txt": File(content=b"inside")}),
            }
        ), "3" * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    session = await session_for(binding)
    await packages.prepare_sources(session)
    await packages.bind(session)
    root = Path(session.state.manifest.root)
    canonical = Path(await packages.path_for("tools" if declared else "git:source"))
    assert canonical != root / "source"
    with await session.read(root / "source/file.txt") as stream:
        assert stream.read() == b"frozen"
    with await session.read(canonical / "file.txt") as stream:
        assert stream.read() == b"frozen"
    if declared:
        assert (
            packages.packages["tools"].record["revision"]
            == packages.packages["git:source"].record["revision"]
        )
        assert set(packages.packages["selected"].record["files"]) == {"file.txt"}
        assert packages.packages["selected"].staging == packages.packages["git:source"].staging
        nested = Path(await packages.path_for("nested"))
        with await session.read(nested / "value.txt") as stream:
            assert stream.read() == b"inside"
    assert len(calls) == 1
    assert (
        runtime.capability_packages.budget.bytes
        == runtime.capability_packages.budget.staging_bytes
        == 17
    )
    assert runtime.capability_packages.budget.files == 3
    await session.write(root / "source/file.txt", io.BytesIO(b"workspace edit"))
    await packages.seal_preparation()
    saved = packages.saved_state()
    restored = runtime_for(
        binding,
        capabilities=options,
        generation="second",
        recovery={"content": {"packages": saved}, "control": {"identity": {"generation": "first"}}},
    )
    restored.execution_plan = SimpleNamespace(config=restored.policy.enhancement)
    await restored.capability_packages.configure(MANIFEST, restoring=True)
    await restored.capability_packages.prepare_sources(session)
    await restored.capability_packages.bind(session)
    with await session.read(root / "source/file.txt") as stream:
        assert stream.read() == b"workspace edit"
    with await session.read(canonical / "file.txt") as stream:
        assert stream.read() == b"frozen"
    assert len(calls) == 1
    assert (
        restored.capability_packages.packages["git:source"].record["revision"]
        == saved["packages"]["git:source"]["revision"]
    )
    packages.cleanup()
    restored.capability_packages.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("staging_bytes", [0, 1])
async def test_git_inputs_use_remaining_manifest_budget_and_original_deadline(
    binding, monkeypatch, staging_bytes
):
    runtime = runtime_for(binding, capabilities={"tools": {"manifestTarget": "source"}})
    runtime.policy = SandboxPolicy.from_config(
        {
            **runtime.policy.raw,
            "limits": {
                "inputs": {"maxBytes": 5, "stagingBytes": 4, "maxEntries": 8, "maxFileBytes": 3}
            },
        }
    )
    runtime.execution_plan = SimpleNamespace(config=runtime.policy.enhancement)
    packages = runtime.capability_packages
    await packages.configure(MANIFEST)
    packages.budget.bytes = 1
    packages.budget.files = 1
    packages.budget.entries = 2
    packages.budget.deadline = time.monotonic() - 1
    packages.budget.staging_bytes = staging_bytes
    calls = []

    async def fetch(*_, **limits):
        calls.append(limits)
        return Dir(children={"data": File(content=b"abc")}), "1" * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    with pytest.raises(TimeoutError):
        await packages.prepare_sources(None)
    assert calls == []
    runtime.capability_packages.budget.deadline = time.monotonic() + 10
    await packages.prepare_sources(None)
    assert calls == [{"max_entries": 6, "max_bytes": 4 - staging_bytes, "max_file_bytes": 3}]
    assert runtime.capability_packages.budget.bytes == 4
    assert runtime.capability_packages.budget.files == 2
    assert runtime.capability_packages.budget.entries == 4
    assert runtime.capability_packages.budget.staging_bytes == staging_bytes + 3
    await packages.prepare_sources(None)
    assert len(calls) == 1 and runtime.capability_packages.budget.bytes == 4
    packages.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "denied", "timeout", "locked"])
async def test_git_commands_use_setup_admission_trusted_environment_and_owned_cleanup(
    monkeypatch, outcome
):
    from agents.sandbox.types import User

    calls, environments, removed, writes, dispatched = [], [], [], [], []
    data, oid = tree_entry("SKILL.md", b"data")
    body = f"{oid} blob 4\n".encode() + b"data\n"
    phase = "SETUP"

    def capture(*, setup=False):
        assert setup and phase == "SETUP"
        return "admission"

    def recheck(value):
        assert value == "admission"
        if phase != "SETUP":
            raise PermissionError("fixture phase revoked")

    @asynccontextmanager
    async def activity(**kwargs):
        assert kwargs["command"]
        yield

    async def authorize(tool, payload):
        assert tool == "run_shell"
        calls.append(payload["command"])
        if outcome == "denied":
            raise PermissionError("fixture denial")

    async def environment():
        return {
            "PATH": "/project/bin",
            "HOME": "/project",
            "LD_PRELOAD": "/project/evil.so",
            "ENV": "/project/evil.sh",
            "GIT_CONFIG_PARAMETERS": "evil",
            "UNRELATED_SECRET": "real-secret",
            "HTTPS_PROXY": "https://phase-placeholder@proxy:443",
        }

    async def prepare_env(session, command, values, **kwargs):
        nonlocal phase
        environments.append(dict(values))
        assert kwargs["user"].name == "workload"
        if outcome == "locked":
            phase = "LOCKED"
        return command, None

    async def cleanup(*_, **kwargs):
        pass

    async def execute(command, **kwargs):
        dispatched.append(command)
        assert kwargs["user"].name == "workload"
        if outcome == "timeout" and "fetch" in command:
            await asyncio.sleep(1)
        return SimpleNamespace(
            exit_code=0, stdout=("1" * 40 + "\n").encode() if "rev-parse" in command else b""
        )

    async def read(path, **kwargs):
        return io.BytesIO(data if str(path).endswith("/tree") else body)

    async def write(path, stream, **kwargs):
        writes.append(stream.read())

    async def remove(path, **kwargs):
        removed.append(path)
        if outcome == "timeout":
            raise RuntimeError("deadline already stopped the container")

    session = SimpleNamespace(
        state=SimpleNamespace(manifest=SimpleNamespace(root="/workspace")),
        exec=execute,
        read=read,
        write=write,
        rm=remove,
        register_persist_workspace_skip_path=lambda _: None,
    )
    runtime = SimpleNamespace(
        control=SimpleNamespace(capture=capture, recheck=recheck, activity=activity),
        execution_plan=SimpleNamespace(
            config=SimpleNamespace(
                limits=SimpleNamespace(
                    inputs=SimpleNamespace(timeout_seconds=0.05), max_command_timeout_seconds=1
                )
            )
        ),
        workload_environment=environment,
        backend_control=SimpleNamespace(proxy_ca_path="/public/ca.pem"),
        run_as=User(name="workload"),
        _command_environment_directory=".env-owned",
        _authorize=authorize,
        _command_policy_violation=lambda *_: None,
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.git_materialization.prepare_command_environment", prepare_env
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.git_materialization.cleanup_environment_file", cleanup
    )
    if outcome == "success":
        directory, commit = await materialize_git(
            runtime,
            session,
            GitRepo.model_validate(SOURCE),
            max_entries=10,
            max_bytes=100,
            max_file_bytes=100,
        )
        assert commit == "1" * 40 and directory.children["SKILL.md"].content == b"data"
        assert writes == [(oid + "\n").encode()]
        for values in environments:
            assert values["PATH"] == "/usr/bin:/bin"
            assert values["GIT_CONFIG_GLOBAL"] == "/dev/null"
            assert values["HTTPS_PROXY"] == "https://phase-placeholder@proxy:443"
            assert not set(values) & {
                "LD_PRELOAD",
                "ENV",
                "GIT_CONFIG_PARAMETERS",
                "UNRELATED_SECRET",
            }
        git_commands = [command for command in calls if "git" in command and "mkdir" not in command]
        assert all(command.startswith("/usr/bin/git ") for command in git_commands)
        assert all("http.proxyAuthMethod=basic" in command for command in git_commands)
        assert all(
            "http.sslCAInfo=/public/ca.pem" in command
            and "http.proxySSLCAInfo=/public/ca.pem" in command
            for command in git_commands
        )
    else:
        with pytest.raises(TimeoutError if outcome == "timeout" else PermissionError):
            await materialize_git(
                runtime,
                session,
                GitRepo.model_validate(SOURCE),
                max_entries=10,
                max_bytes=100,
                max_file_bytes=100,
            )
    assert len(removed) == 1 and str(removed[0]).startswith("/workspace/.koder-git-")
    if outcome == "locked":
        assert dispatched == []
