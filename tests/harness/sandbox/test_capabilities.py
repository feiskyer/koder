from __future__ import annotations

import asyncio
import copy
import io
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.sandbox.capabilities import Skills as SDKSkills

from koder_agent.harness.sandbox.capabilities import CapabilityPackages
from koder_agent.harness.sandbox.manifest import prepare_manifest
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.skills import LocalSkill, SandboxSkills, _AuthorizedLazySource
from koder_agent.tools.skill import SkillLoader
from tests.harness.sandbox.test_sdk_binding import binding as binding

DEFINITION = "---\nname: package-skill\ndescription: package fixture\nallowed-tools: [read_file]\n---\nVersion one\n"


@pytest.mark.asyncio
async def test_preparation_outputs_have_separate_revision_and_restore_without_rerunning(binding):
    entry = local_skill(binding.origin / "prepared-library")
    options = {"tools": {"skillSource": "package-skill"}}
    runtime = runtime_for(binding, capabilities=options, local={"package-skill": entry})
    packages = runtime.capability_packages
    await packages.configure({})
    session = await session_for(binding)
    await packages.bind(session)
    root = Path(await packages.path_for("tools"))
    source_revision = packages.packages["tools"].record["revision"]
    await session.mkdir(root / "deps", parents=True)
    await session.write(root / "deps" / "installed.txt", io.BytesIO(b"installed dependency"))
    await packages.seal_preparation()
    prepared_revision = packages.packages["tools"].record["preparation_revision"]
    runtime.control.identity.generation = "replacement"
    await packages.seal_preparation()
    assert packages.packages["tools"].published
    assert packages.packages["tools"].record["generation"] == "replacement"
    assert packages.packages["tools"].record["preparation_revision"] == prepared_revision
    saved = packages.saved_state()
    record = saved["packages"]["tools"]
    assert record["revision"] == source_revision
    assert record["preparation_revision"] != source_revision
    assert "deps/installed.txt" in record["prepared_files"]
    await session.mkdir(root / "__pycache__", parents=True)
    await session.write(root / "__pycache__/ignored.pyc", io.BytesIO(b"runtime cache"))
    restored = runtime_for(
        binding,
        capabilities=options,
        local={"package-skill": entry},
        generation="second",
        recovery={
            "content": {"packages": saved},
            "control": {"identity": {"generation": "replacement"}},
        },
    )
    await restored.capability_packages.configure({}, eager_ids=("tools",), restoring=True)
    await restored.capability_packages.bind(session)
    assert (
        restored.capability_packages.saved_state()["packages"]["tools"]["preparation_revision"]
        == record["preparation_revision"]
    )
    packages.cleanup()
    restored.capability_packages.cleanup()


@pytest.mark.asyncio
async def test_preparation_cannot_relabel_a_changed_source_as_an_installation_output(binding):
    entry = local_skill(binding.origin / "source-library")
    runtime = runtime_for(
        binding,
        capabilities={"tools": {"skillSource": "package-skill"}},
        local={"package-skill": entry},
    )
    packages = runtime.capability_packages
    await packages.configure({})
    session = await session_for(binding)
    await packages.bind(session)
    definition = Path(await packages.path_for("tools")) / "SKILL.md"
    await session.exec("chmod", "u+w", str(definition), shell=False)
    await session.write(definition, io.BytesIO(b"changed source"))
    with pytest.raises(ValueError, match="manifest changed|content"):
        await packages.seal_preparation()
    assert "preparation_revision" not in packages.packages["tools"].record
    packages.cleanup()


def runtime_for(
    binding, *, capabilities=None, local=None, recovery=None, generation="first", inputs=None
):
    runtime = SimpleNamespace(
        origin=binding.origin,
        settings_origin=binding.origin,
        data_root=binding.runtime.data_root / generation,
        history=binding.history,
        node_id="main",
        control=SimpleNamespace(identity=SimpleNamespace(generation=generation)),
        state=SimpleNamespace(backend="unix-local", platform="macos"),
        policy=SandboxPolicy.from_config(
            {
                "version": 1,
                "enabled": True,
                "capabilities": capabilities or {},
                "limits": {"inputs": inputs or {}},
            }
        ),
        allowed={"get_skill", "read_file"},
        run_as=None,
        backend_control=None,
        recovery_record=recovery,
        _read_source=binding.runtime._read_source,
    )
    runtime.saved = []
    runtime.execution_plan = SimpleNamespace(config=runtime.policy.enhancement)

    async def save():
        runtime.saved.append(runtime.capability_packages.saved_state())

    runtime._save_content_record = save
    runtime.skills = SandboxSkills(runtime)
    runtime.skills.local.update(local or {})
    if local:
        runtime.skills.capabilities.append(
            SDKSkills(
                lazy_from=_AuthorizedLazySource(adapter=runtime.skills, entries=dict(local)),
                skills_path=".koder/skills",
            )
        )
    runtime.capability_packages = CapabilityPackages(runtime)
    return runtime


def local_skill(root, *, flat=False, name="package-skill"):
    root.mkdir(parents=True)
    definition = root / ("package.md" if flat else "SKILL.md")
    definition.write_text(DEFINITION.replace("name: package-skill", "name: " + name))
    skill = SkillLoader(root).load_skill(definition, source="user")
    return LocalSkill(skill, ".koder/skills/original", definition, root)


async def session_for(binding):
    await binding.runtime.prepare()
    return await binding.runtime.workspace.start()


@pytest.mark.asyncio
async def test_explicit_package_shares_frozen_skill_assets_and_mcp_program(binding):
    entry = local_skill(binding.origin / "library" / "tools")
    (entry.package / "script.py").write_text("print('version-one')\n")
    (entry.package / "image.bin").write_bytes(b"\x00\xff\x01")
    (entry.package / "script.py").chmod(0o755)
    (entry.package / ".env").write_text("excluded-private-value")
    runtime = runtime_for(
        binding,
        capabilities={"tools": {"skillSource": "package-skill"}},
        local={"package-skill": entry},
    )
    packages = runtime.capability_packages
    try:
        await packages.configure({}, eager_ids=("tools",))
        frozen = packages.packages["tools"].record["revision"]
        (entry.package / "script.py").write_text("print('version-two')\n")
        session = await session_for(binding)
        await packages.bind(session)
        assert all(
            str(packages.packages["tools"].staging) != grant.path
            for grant in session.state.manifest.extra_path_grants
        )
        await runtime.skills.bind(session)
        loaded = await runtime.skills.get("package-skill", activate=False)
        assert loaded.allowed_tools == entry.skill.allowed_tools
        path = Path(await packages.path_for("tools"))
        assert runtime.skills.paths["package-skill"] == packages.packages["tools"].root
        with await session.read(path / "script.py") as stream:
            assert stream.read() == b"print('version-one')\n"
        with await session.read(path / "image.bin") as stream:
            assert stream.read() == b"\x00\xff\x01"
        result = await session.exec("python3", str(path / "script.py"), shell=False)
        assert result.stdout == b"version-one\n"
        assert "private-value" not in str(packages.saved_state())
        assert ".env" not in packages.packages["tools"].record["files"]
        assert packages.saved_state()["packages"]["tools"]["revision"] == frozen
        assert packages.saved_state()["packages"]["tools"]["read_only"] == "cooperative"
        assert runtime.saved
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_flat_skill_is_lazy_and_does_not_copy_neighbor_files(binding):
    entry = local_skill(binding.origin / "flat-library", flat=True)
    (entry.package / "neighbor-private.txt").write_text("not-part-of-the-package")
    runtime = runtime_for(binding, local={"package-skill": entry})
    packages = runtime.capability_packages
    try:
        await packages.configure({})
        assert packages.packages[entry.capability_id].record is None
        session = await session_for(binding)
        await packages.bind(session)
        await runtime.skills.bind(session)
        loaded = await runtime.skills.get("package-skill", activate=False)
        assert "Version one" in loaded.content
        path = Path(await packages.path_for(entry.capability_id))
        files = packages.saved_state()["packages"][entry.capability_id]["files"]
        assert set(files) == {"package.md", "SKILL.md"}
        assert (
            packages.saved_state()["packages"][entry.capability_id]["source_scope"]
            == "definition-only"
        )
        entry.definition.write_text(DEFINITION.replace("Version one", "Version two"))
        assert await packages.path_for(entry.capability_id) == str(path)
        with await session.read(path / "SKILL.md") as stream:
            assert b"Version one" in stream.read()
        with pytest.raises(ValueError, match="trusted execution plan"):
            await packages.path_for("new-undeclared-package")
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_flat_skill_declared_resources_are_confined_and_complete(binding):
    entry = local_skill(binding.origin / "flat-selected", flat=True)
    (entry.package / "scripts").mkdir()
    (entry.package / "scripts/run.py").write_text("print('selected')")
    (entry.package / "unselected").write_text("other")
    runtime = runtime_for(
        binding,
        capabilities={"tools": {"skillSource": "package-skill", "resources": ["scripts"]}},
        local={"package-skill": entry},
    )
    try:
        await runtime.capability_packages.configure({})
        files = runtime.capability_packages.packages["tools"].record["files"]
        assert set(files) == {"package.md", "SKILL.md", "scripts/run.py"}
    finally:
        runtime.capability_packages.cleanup()


@pytest.mark.asyncio
async def test_manifest_package_restores_same_bytes_without_host_staging(binding):
    source = binding.origin / "programs"
    source.mkdir()
    (source / "server.py").write_text("VERSION = 1\n")
    configuration = {"tools": {"manifestTarget": "inputs/tools"}}
    manifest = {"entries": {"inputs/tools": {"type": "local_dir", "src": str(source)}}}
    runtime = runtime_for(binding, capabilities=configuration)
    packages = runtime.capability_packages
    session = await session_for(binding)
    try:
        await packages.configure(manifest)
        await packages.bind(session)
        saved = packages.saved_state()
        packages.cleanup()
        (source / "server.py").write_text("VERSION = 2\n")
        recovery = {
            "content": {"packages": saved},
            "control": {"identity": {"generation": "first"}},
        }
        recovered = runtime_for(
            binding, capabilities=configuration, recovery=recovery, generation="second"
        )
        await recovered.capability_packages.configure(manifest, restoring=True)
        await recovered.capability_packages.bind(session)
        path = Path(await recovered.capability_packages.path_for("tools"))
        with await session.read(path / "server.py") as stream:
            assert stream.read() == b"VERSION = 1\n"
        assert (
            recovered.capability_packages.saved_state()["packages"]["tools"]["generation"]
            == "second"
        )
        import io

        await session.exec("chmod", "u+w", str(path / "server.py"), shell=False)
        await session.write(path / "server.py", io.BytesIO(b"tampered"))
        third = runtime_for(
            binding, capabilities=configuration, recovery=recovery, generation="third"
        )
        await third.capability_packages.configure(manifest, restoring=True)
        with pytest.raises(ValueError, match="manifest changed|content or executable"):
            await third.capability_packages.bind(session)
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_outside_symlink_and_budget_fail_before_publication(binding, monkeypatch):
    from koder_agent.harness.sandbox import capabilities as module

    source = binding.origin / "source"
    source.mkdir()
    outside = binding.origin / "outside-secret"
    outside.write_text("never-copy")
    (source / "escape").symlink_to(outside)
    runtime = runtime_for(binding, capabilities={"tools": {"manifestTarget": "tools"}})
    manifest = {"entries": {"tools": {"type": "local_dir", "src": str(source)}}}
    with pytest.raises(PermissionError, match="escapes"):
        await runtime.capability_packages.configure(manifest)
    assert runtime.saved == []
    assert not list((runtime.data_root / "capability-inputs").iterdir())
    (source / "escape").unlink()
    (source / "one").write_bytes(b"123456")
    (source / "two").write_bytes(b"123456")
    monkeypatch.setattr(module, "MAX_PACKAGE_BYTES", 10)
    runtime = runtime_for(binding, capabilities={"tools": {"manifestTarget": "tools"}})
    with pytest.raises(ValueError, match="exceeds"):
        await runtime.capability_packages.configure(manifest)
    assert runtime.saved == []
    assert not list((runtime.data_root / "capability-inputs").iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["maxBytes", "stagingBytes"])
async def test_local_packages_share_generation_budget_and_failed_copy_is_removed(binding, limit):
    entries = {}
    for name in ("one", "two"):
        source = binding.origin / name
        source.mkdir()
        (source / "asset").write_bytes(b"1234")
        entries[name] = {"type": "local_dir", "src": str(source)}
    runtime = runtime_for(
        binding,
        capabilities={name: {"manifestTarget": name} for name in entries},
        inputs={limit: 7},
    )
    packages = runtime.capability_packages
    try:
        with pytest.raises(ValueError, match="exceeds"):
            await packages.configure({"entries": entries})
        assert packages.packages["one"].record is not None
        assert packages.packages["two"].record is None
        assert packages.budget.bytes == packages.budget.staging_bytes == 4
        assert packages.budget.files == 1
        staged = list((runtime.data_root / "capability-inputs").glob("package-*/asset"))
        assert len(staged) == 1 and staged[0].read_bytes() == b"1234"
    finally:
        packages.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("limits", [{"maxFileBytes": 3}, {"maxEntries": 1}])
async def test_local_package_obeys_configured_file_and_entry_limits(binding, limits):
    source = binding.origin / "limited"
    source.mkdir()
    (source / "asset").write_bytes(b"1234")
    runtime = runtime_for(
        binding, capabilities={"tools": {"manifestTarget": "tools"}}, inputs=limits
    )
    packages = runtime.capability_packages
    with pytest.raises(ValueError, match="exceeds"):
        await packages.configure({"entries": {"tools": {"type": "local_dir", "src": str(source)}}})
    assert packages.packages["tools"].record is None
    assert packages.budget.bytes == packages.budget.entries == 0
    assert not list((runtime.data_root / "capability-inputs").iterdir())


@pytest.mark.asyncio
async def test_project_manifest_cannot_exceed_budget_already_used_by_local_package(binding):
    runtime = runtime_for(
        binding, capabilities={"tools": {"manifestTarget": "tools"}}, inputs={"maxBytes": 5}
    )
    packages = runtime.capability_packages
    await packages.configure(
        {
            "entries": {
                "tools": {"type": "dir", "children": {"asset": {"type": "file", "content": "abc"}}}
            }
        }
    )
    try:
        with pytest.raises(ValueError, match="byte limit"):
            await prepare_manifest(
                origin=binding.origin,
                staging_parent=runtime.data_root / "inputs",
                authorize_read=runtime._read_source,
                manifest_data={"entries": {"project": {"type": "file", "content": "def"}}},
                import_project=False,
                input_budget=packages.budget,
            )
        assert packages.budget.bytes == 3
        assert not list((runtime.data_root / "inputs").iterdir())
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_lazy_packages_share_budget_but_not_expired_initial_deadline(binding):
    entries = {name: local_skill(binding.origin / name, name=name) for name in ("first", "second")}
    total = sum(entry.definition.stat().st_size for entry in entries.values())
    runtime = runtime_for(binding, local=entries, inputs={"maxBytes": total - 1})
    packages = runtime.capability_packages
    await packages.configure({})
    packages.budget.deadline = time.monotonic() - 1
    session = await session_for(binding)
    await packages.bind(session)
    first, second = (entries[name].capability_id for name in ("first", "second"))
    try:
        path = await packages.path_for(first)
        used = packages.budget.bytes, packages.budget.files, packages.budget.entries
        assert await packages.path_for(first) == path
        assert (packages.budget.bytes, packages.budget.files, packages.budget.entries) == used
        with pytest.raises(ValueError, match="exceeds"):
            await packages.path_for(second)
        assert packages.packages[second].record is None
        assert (packages.budget.bytes, packages.budget.files, packages.budget.entries) == used
        assert not (Path(session.state.manifest.root) / packages.packages[second].root).exists()
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_concurrent_lazy_packages_cannot_overbook_one_generation_budget(binding):
    entries = {name: local_skill(binding.origin / name, name=name) for name in ("first", "second")}
    maximum = max(entry.definition.stat().st_size for entry in entries.values())
    runtime = runtime_for(binding, local=entries, inputs={"maxBytes": maximum})
    packages = runtime.capability_packages
    await packages.configure({})
    await packages.bind(await session_for(binding))
    try:
        results = await asyncio.gather(
            *(packages.path_for(entry.capability_id) for entry in entries.values()),
            return_exceptions=True,
        )
        assert sum(isinstance(result, str) for result in results) == 1
        assert sum(isinstance(result, ValueError) for result in results) == 1
        assert packages.budget.bytes <= maximum
        assert packages.budget.files == 1
        assert sum(package.published for package in packages.packages.values()) == 1
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_restored_package_retains_budget_and_does_not_refreeze_saved_source(binding):
    first = local_skill(binding.origin / "first", name="first")
    second = local_skill(binding.origin / "second", name="second")
    maximum = first.definition.stat().st_size + second.definition.stat().st_size - 1
    original = runtime_for(
        binding, local={"first": first, "second": second}, inputs={"maxBytes": maximum}
    )
    packages = original.capability_packages
    await packages.configure({})
    session = await session_for(binding)
    await packages.bind(session)
    await packages.path_for(first.capability_id)
    usage = packages.budget
    saved_usage = {
        "scope": "generation-inputs",
        "bytes": usage.bytes,
        "files": usage.files,
        "entries": usage.entries,
        "staging_bytes": usage.staging_bytes,
    }
    saved_packages = packages.saved_state()
    first.definition.write_text(
        DEFINITION.replace("name: package-skill", "name: first").replace(
            "Version one", "Version two"
        )
    )
    restored_entries = {
        name: copy.copy(entry) for name, entry in {"first": first, "second": second}.items()
    }
    for entry in restored_entries.values():
        entry.capability_id = None
    restored = runtime_for(
        binding,
        local=restored_entries,
        generation="restored",
        recovery={
            "content": {"packages": saved_packages},
            "control": {"identity": {"generation": "first"}},
        },
        inputs={"maxBytes": maximum},
    )
    replacement = restored.capability_packages
    try:
        await replacement.configure({}, restoring=True)
        replacement.budget.restore(saved_usage)
        await replacement.bind(session)
        assert replacement.budget.bytes == usage.bytes
        assert replacement.budget.files == usage.files
        path = Path(await replacement.path_for(first.capability_id)) / "SKILL.md"
        with await session.read(path) as stream:
            assert stream.read() != first.definition.read_bytes()
        with pytest.raises(ValueError, match="exceeds"):
            await replacement.path_for(second.capability_id)
        assert replacement.budget.bytes == usage.bytes
    finally:
        packages.cleanup()
        replacement.cleanup()


@pytest.mark.asyncio
async def test_legacy_input_summary_does_not_grant_unaccounted_lazy_package_budget(binding):
    entry = local_skill(binding.origin / "legacy-budget")
    runtime = runtime_for(binding, local={"package-skill": entry})
    packages = runtime.capability_packages
    await packages.configure({})
    packages.budget.restore({"bytes": 1, "files": 1, "entries": 2, "staging_bytes": 1})
    await packages.bind(await session_for(binding))
    with pytest.raises(ValueError, match="saved input budget is unknown"):
        await packages.path_for(entry.capability_id)
    assert packages.packages[entry.capability_id].record is None


@pytest.mark.asyncio
async def test_frozen_package_publish_retries_keep_deadline_and_do_not_recharge(
    binding, monkeypatch
):
    entry = local_skill(binding.origin / "retry-package")
    runtime = runtime_for(binding, local={"package-skill": entry}, inputs={"timeoutSeconds": 0.15})
    packages = runtime.capability_packages
    await packages.configure({})
    session = await session_for(binding)
    await packages.bind(session)
    execute = session.exec
    attempts = []

    async def stall_publication(*args, **kwargs):
        if args[:2] == ("sh", "-c") and args[2].startswith('test ! -e "$2"'):
            attempts.append(args)
            await asyncio.sleep(0.25)
            return SimpleNamespace(exit_code=1)
        return await execute(*args, **kwargs)

    package = packages.packages[entry.capability_id]
    try:
        with monkeypatch.context() as patch:
            patch.setattr(session, "exec", stall_publication)
            for _ in range(2):
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(packages.path_for(entry.capability_id), 1)
                assert package.record is not None and not package.published
                assert packages.budget.files == 1
                assert packages.budget.bytes == entry.definition.stat().st_size
                target = Path(session.state.manifest.root) / package.root
                assert not target.exists()
                assert not list(target.parent.glob(".loading-*"))
        assert len(attempts) == 2
        path = await packages.path_for(entry.capability_id)
        assert (Path(path) / "SKILL.md").is_file()
        assert packages.budget.files == 1
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_verification_timeout_after_rename_removes_owned_target_and_can_retry(
    binding, monkeypatch
):
    entry = local_skill(binding.origin / "verify-timeout-package")
    runtime = runtime_for(binding, local={"package-skill": entry}, inputs={"timeoutSeconds": 0.15})
    packages = runtime.capability_packages
    await packages.configure({})
    session = await session_for(binding)
    await packages.bind(session)
    package = packages.packages[entry.capability_id]
    target = Path(session.state.manifest.root) / package.root
    renamed = []

    async def stalled_verification(candidate, **kwargs):
        assert candidate is package
        assert (target / "SKILL.md").read_bytes() == entry.definition.read_bytes()
        renamed.append(target)
        await asyncio.Event().wait()

    try:
        with monkeypatch.context() as patch:
            patch.setattr(packages, "_verify", stalled_verification)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(packages.path_for(entry.capability_id), 1)
        assert renamed == [target]
        assert not target.exists()
        assert not list(target.parent.glob(".loading-*"))
        assert package.record is not None and not package.published
        assert package.staging.is_dir()
        usage = packages.budget.bytes, packages.budget.files, packages.budget.entries
        assert await packages.path_for(entry.capability_id) == str(target)
        assert package.published and (target / "SKILL.md").is_file()
        assert (packages.budget.bytes, packages.budget.files, packages.budget.entries) == usage
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_failed_publication_does_not_remove_an_existing_unknown_target(binding):
    entry = local_skill(binding.origin / "existing-target-package")
    runtime = runtime_for(binding, local={"package-skill": entry})
    packages = runtime.capability_packages
    await packages.configure({})
    session = await session_for(binding)
    await packages.bind(session)
    package = packages.packages[entry.capability_id]
    target = Path(session.state.manifest.root) / package.root
    await session.mkdir(target, parents=True)
    await session.write(target / "existing", io.BytesIO(b"keep the existing content"))
    try:
        with pytest.raises(ValueError, match="published atomically"):
            await packages.path_for(entry.capability_id)
        assert (target / "existing").read_bytes() == b"keep the existing content"
        assert not (target / "SKILL.md").exists()
        assert not package.published
        assert not list(target.parent.glob(".loading-*"))
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_cancelled_publication_settles_delayed_rename_response_before_cleanup(
    binding, monkeypatch
):
    entry = local_skill(binding.origin / "delayed-rename-package")
    runtime = runtime_for(binding, local={"package-skill": entry}, inputs={"timeoutSeconds": 0.15})
    packages = runtime.capability_packages
    await packages.configure({})
    session = await session_for(binding)
    await packages.bind(session)
    package = packages.packages[entry.capability_id]
    target = Path(session.state.manifest.root) / package.root
    execute = session.exec
    renamed = []

    async def delayed_response(*args, **kwargs):
        result = await execute(*args, **kwargs)
        if args[:2] == ("sh", "-c") and args[2].startswith('test ! -e "$2"'):
            assert result.exit_code == 0 and (target / "SKILL.md").is_file()
            renamed.append(target)
            await asyncio.sleep(0.25)
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(session, "exec", delayed_response)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(packages.path_for(entry.capability_id), 2)
        assert renamed == [target]
        assert not target.exists()
        assert not package.publication_unknown
        assert not package.published and packages.budget.files == 1
        assert await packages.path_for(entry.capability_id) == str(target)
        assert packages.budget.files == 1
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_unconfirmed_rename_is_not_replayed_or_deleted(binding, monkeypatch):
    entry = local_skill(binding.origin / "unknown-rename-package")
    runtime = runtime_for(binding, local={"package-skill": entry})
    packages = runtime.capability_packages
    await packages.configure({})
    session = await session_for(binding)
    await packages.bind(session)
    package = packages.packages[entry.capability_id]
    target = Path(session.state.manifest.root) / package.root
    execute = session.exec
    attempts = []

    async def unknown_response(*args, **kwargs):
        result = await execute(*args, **kwargs)
        if args[:2] == ("sh", "-c") and args[2].startswith('test ! -e "$2"'):
            assert result.exit_code == 0
            attempts.append(target)
            raise RuntimeError("synthetic transport lost the rename response")
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(session, "exec", unknown_response)
            with pytest.raises(ValueError, match="publication outcome is unknown"):
                await packages.path_for(entry.capability_id)
            with pytest.raises(ValueError, match="publication outcome is unknown"):
                await packages.path_for(entry.capability_id)
        assert attempts == [target]
        assert package.publication_unknown and not package.published
        assert (target / "SKILL.md").read_bytes() == entry.definition.read_bytes()
        assert packages.budget.files == 1
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_package_copy_deadline_joins_worker_and_removes_partial_staging(binding, monkeypatch):
    source = binding.origin / "slow-package"
    source.mkdir()
    asset = source / "asset"
    contents = b"x" * (2 * 1024 * 1024)
    asset.write_bytes(contents)
    runtime = runtime_for(
        binding,
        capabilities={"tools": {"manifestTarget": "tools"}},
        inputs={"timeoutSeconds": 0.15},
    )
    packages = runtime.capability_packages
    original_open = Path.open
    copied = []

    @contextmanager
    def slow_reader(*args, **kwargs):
        with original_open(asset, *args, **kwargs) as stream:

            class Reader:
                reads = 0

                def read(self, size=-1):
                    self.reads += 1
                    if self.reads == 2:
                        partial = next((runtime.data_root / "capability-inputs").glob("*/asset"))
                        copied.append(partial.stat().st_size)
                        time.sleep(0.25)
                    return stream.read(size)

            yield Reader()

    def open_path(path, *args, **kwargs):
        if path == asset and args and args[0] == "rb":
            return slow_reader(*args, **kwargs)
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_path)
        with pytest.raises(TimeoutError):
            await packages.configure(
                {"entries": {"tools": {"type": "local_dir", "src": str(source)}}}
            )
    assert copied == [1024 * 1024]
    assert packages.packages["tools"].record is None
    assert packages.budget.bytes == packages.budget.entries == 0
    assert not list((runtime.data_root / "capability-inputs").iterdir())
    assert asset.read_bytes() == contents


@pytest.mark.asyncio
async def test_recovery_rejects_other_owner_and_changed_source_binding(binding):
    entry = local_skill(binding.origin / "recovery-skill")
    runtime = runtime_for(
        binding,
        capabilities={"tools": {"skillSource": "package-skill"}},
        local={"package-skill": entry},
    )
    packages = runtime.capability_packages
    try:
        await packages.configure({})
        await packages.bind(await session_for(binding))
        saved = copy.deepcopy(packages.saved_state())
        saved["owner"]["node_id"] = "sibling"
        recovery = {
            "content": {"packages": saved},
            "control": {"identity": {"generation": "first"}},
        }
        replacement = runtime_for(
            binding,
            capabilities={"tools": {"skillSource": "package-skill"}},
            local={"package-skill": entry},
            recovery=recovery,
        )
        with pytest.raises(ValueError, match="another owner"):
            await replacement.capability_packages.configure({}, restoring=True)
    finally:
        packages.cleanup()


@pytest.mark.asyncio
async def test_manifest_skill_catalog_and_binary_inline_source_survive_recovery(binding):
    configuration = {"tools": {"manifestTarget": "tools"}}
    manifest = {
        "entries": {
            "tools": {
                "type": "dir",
                "children": {
                    "SKILL.md": {"type": "file", "content": DEFINITION.encode()},
                    "assets/image.bin": {"type": "file", "content": b"\xff\x00"},
                },
            }
        }
    }
    runtime = runtime_for(binding, capabilities=configuration)
    packages = runtime.capability_packages
    try:
        await packages.configure(manifest)
        session = await session_for(binding)
        await packages.bind(session)
        await runtime.skills.bind(session)
        assert "package-skill" in runtime.skills.catalog
        assert (await runtime.skills.get("package-skill", activate=False)).hooks is None
        saved = packages.saved_state()
        recovery = {
            "content": {"packages": saved},
            "control": {"identity": {"generation": "first"}},
        }
        recovered = runtime_for(
            binding, capabilities=configuration, recovery=recovery, generation="second"
        )
        await recovered.capability_packages.configure(manifest, restoring=True)
        await recovered.capability_packages.bind(session)
        await recovered.skills.bind(session)
        assert (
            "Version one" in (await recovered.skills.get("package-skill", activate=False)).content
        )
    finally:
        packages.cleanup()
