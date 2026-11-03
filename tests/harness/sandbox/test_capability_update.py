"""Capability declarations publish real inputs and retain removed workspace work."""

import hashlib
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from agents.sandbox.entries import Dir, File

from koder_agent.harness.commands.sandbox_control import input_refresh_command, maintenance_command
from koder_agent.harness.sandbox.control import Phase
from koder_agent.mcp.server_config import MCPServerConfig
from tests.harness.sandbox.test_capabilities import DEFINITION, runtime_for
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_configuration_declarations import save
from tests.harness.sandbox.test_configuration_update import configure
from tests.harness.sandbox.test_git_apply import freeze
from tests.harness.sandbox.test_git_candidate_freeze import source_tree
from tests.harness.sandbox.test_git_materialization import MANIFEST
from tests.harness.sandbox.test_git_refresh import git_runtime as git_runtime
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_maintenance_runtime import maintenance as maintenance
from tests.harness.sandbox.test_package_refresh_runtime import runtime_package as runtime_package
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup
from tests.harness.sandbox.test_source_update import settings


async def prepare(runtime, monkeypatch, capabilities):
    raw, _, _ = await configure(
        runtime, monkeypatch, backend="unix-local", capabilities=capabilities
    )
    runtime.backend_control.verify = AsyncMock()
    runtime.backend_control.workload_environment = {}
    runtime.backend_control.preparation_environment = AsyncMock(
        return_value={"test_adapter": "unix-sdk"}
    )
    return raw


@pytest.mark.asyncio
async def test_add_prepares_and_indexes_real_package_then_remove_retains_work(
    runtime_package, monkeypatch
):
    runtime, env, _ = runtime_package
    raw = await prepare(runtime, monkeypatch, {"tools": {"skillSource": "package-skill"}})
    source = runtime.origin / "extra-input"
    source.mkdir()
    (source / "SKILL.md").write_text(DEFINITION.replace("package-skill", "extra-skill"))
    (source / "data.txt").write_text("new source")
    raw["capabilities"]["extra"] = {
        "manifestTarget": "repo/extra-input",
        "setup": [
            {
                "kind": "command",
                "network": "none",
                "argv": [
                    "python3",
                    "-c",
                    "from pathlib import Path; Path('built.txt').write_text(Path('data.txt').read_text())",
                ],
                "timeoutSeconds": 5,
            }
        ],
    }
    save(runtime, raw)
    result = await runtime.reload_configuration()
    assert result.stage == "complete" and runtime.control.model_allowed
    package = runtime.capability_packages.packages["extra"]
    root = Path(env.session.state.manifest.root) / package.root
    assert package.published and (root / "built.txt").read_text() == "new source"
    assert "extra-skill" in runtime.skills.catalog
    assert package.record["preparation_context"]["recipe_digest"]
    (root / "user-work.txt").write_text("preserve unexported work")
    declaration = raw["capabilities"].pop("extra")
    save(runtime, raw)
    output = await maintenance_command(runtime, ["--reload"])
    assert runtime.control.maintenance.stage == "complete", output
    assert (root / "user-work.txt").read_text() == "preserve unexported work"
    assert "extra" not in runtime.capability_packages.packages
    assert "extra-skill" not in runtime.skills.catalog
    assert "workspace files retained" in output and package.root in output
    assert runtime.capability_packages.retired_packages["extra"]["root"] == package.root
    restored = runtime_for(
        env.binding,
        capabilities=raw["capabilities"],
        local={"package-skill": env.entry},
        generation="restored",
        recovery={
            "content": {"packages": runtime.capability_packages.saved_state()},
            "control": {"identity": {"generation": runtime.control.identity.generation}},
        },
    )
    await restored.capability_packages.configure({}, restoring=True)
    assert "extra" in restored.capability_packages.retired_packages
    restored.capability_packages.cleanup()
    raw["capabilities"]["extra"] = declaration
    save(runtime, raw)
    await runtime.reload_configuration()
    assert (root / "user-work.txt").read_text() == "preserve unexported work"
    assert runtime.skills.paths["extra-skill"] == package.root
    assert "extra" not in runtime.capability_packages.retired_packages


@pytest.mark.asyncio
async def test_rebind_resources_keeps_work_and_local_catalog_and_blocks_required_removal(
    runtime_package, monkeypatch
):
    runtime, env, _ = runtime_package
    raw = await prepare(runtime, monkeypatch, {"tools": {"skillSource": "package-skill"}})
    config = MCPServerConfig(
        name="required",
        transport_type="stdio",
        execution={
            "location": "workspace",
            "package": "tools",
            "required": True,
            "launch": {"command": "python3", "args": ["${PACKAGE}/server.py"]},
        },
    )
    with monkeypatch.context() as required:
        required.setattr(runtime, "_mcp_configurations", (config,))
        required.setattr(
            runtime,
            "_mcp_configs",
            (hashlib.sha256(config.model_dump_json().encode()).hexdigest(),),
        )
        denied = deepcopy(raw)
        denied["capabilities"] = {}
        save(runtime, denied)
        with pytest.raises(ValueError, match="required MCP.*depends"):
            await runtime.reload_configuration()
        assert runtime.control.maintenance is None
    source = runtime.origin / "replacement"
    source.mkdir()
    (source / "SKILL.md").write_text(DEFINITION.replace("package-skill", "replacement-skill"))
    (source / "data.txt").write_text("selected")
    (source / "excluded.txt").write_text("excluded")
    root = Path(env.session.state.manifest.root) / env.package.root
    (root / "user-note").write_text("keep W")
    raw["capabilities"]["tools"] = {
        "manifestTarget": "repo/replacement",
        "resources": ["SKILL.md", "data.txt"],
    }
    save(runtime, raw)
    await runtime.reload_configuration()
    assert (root / "data.txt").read_text() == "selected" and not (root / "excluded.txt").exists()
    assert (root / "user-note").read_text() == "keep W"
    assert runtime.skills.local["package-skill"].capability_id == "skill:package-skill"
    assert "replacement-skill" in runtime.skills.catalog
    assert "package-skill" in runtime.skills.catalog
    assert runtime.skills.paths["package-skill"] != env.package.root
    await runtime.skills.get("package-skill", activate=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("refreshed", [False, True])
async def test_add_git_views_reuses_canonical_bytes_and_budget(git_runtime, monkeypatch, refreshed):
    env, packages, calls = git_runtime
    runtime = env.runtime
    raw = await prepare(
        runtime,
        monkeypatch,
        {"tools": {"manifestTarget": "source"}, "nested": {"manifestTarget": "source/nested"}},
    )
    raw["manifest"] = deepcopy(MANIFEST)
    await settings(runtime, raw)
    if refreshed:
        batch = await freeze(env)
        output = await input_refresh_command(runtime, ["--package", "--continue", batch["id"]])
        assert "Git application: complete" in output, output
    version, commit = ("candidate", "2" * 40) if refreshed else ("old", "1" * 40)
    raw["capabilities"]["extra"] = {"manifestTarget": "source/nested"}
    raw["capabilities"]["nested"]["resources"] = ["info.txt"]
    raw["capabilities"]["selected"] = {
        "manifestTarget": "source",
        "resources": ["nested/info.txt"],
    }
    save(runtime, raw)
    before = packages.budget.summary()
    (env.root / "source/nested/info.txt").write_text("workspace work")
    fetch = AsyncMock(return_value=(source_tree("moving ref"), "3" * 40))
    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    await runtime.reload_configuration()
    package = packages.packages["extra"]
    assert package.published and package.record["git_commit"] == commit
    assert (env.root / package.root / "info.txt").read_text() == version
    selected = packages.packages["selected"]
    assert (env.root / selected.root / "nested/info.txt").read_text() == version
    assert not (env.root / selected.root / "unselected.bin").exists()
    assert not (env.root / selected.root / "SKILL.md").exists()
    assert (env.root / "source/nested/info.txt").read_text() == "workspace work"
    assert packages._git_bindings["extra"][0] == "source"
    assert packages.budget.summary() == before and len(calls) == 1 + refreshed
    fetch.assert_not_awaited()
    assert runtime.control.model_allowed


@pytest.mark.asyncio
async def test_changed_git_source_fetches_once_for_changed_and_new_views(git_runtime, monkeypatch):
    env, packages, calls = git_runtime
    runtime = env.runtime
    runtime.allowed = {*runtime.allowed, "get_skill"}
    await runtime.skills.bind(env.session)
    raw = await prepare(
        runtime,
        monkeypatch,
        {"tools": {"manifestTarget": "source"}, "nested": {"manifestTarget": "source/nested"}},
    )
    raw["manifest"] = deepcopy(MANIFEST)
    await settings(runtime, raw)
    runtime.skills.git_path = "source"
    packages.packages["git:source"].skill_collection = True
    raw["manifest"]["entries"]["source"]["ref"] = "release"
    raw["capabilities"]["tools"]["resources"] = ["script.sh"]
    raw["capabilities"]["extra"] = {
        "manifestTarget": "source",
        "resources": ["nested/info.txt", "collection"],
    }
    save(runtime, raw)
    before = packages.budget.bytes

    async def fetch(runtime, session, source, **limits):
        assert runtime.control.phase == Phase.SETUP
        assert source.ref == "release" and source.subpath is None
        calls.append(runtime.control.phase)
        tree = source_tree("release")
        tree.children["collection"] = Dir(
            children={
                "SKILL.md": File(
                    content=DEFINITION.replace("package-skill", "collection-skill").encode()
                )
            }
        )
        return tree, "2" * 40

    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    await runtime.reload_configuration()
    assert len(calls) == 2 and runtime.control.model_allowed
    canonical = packages.packages["git:source"]
    assert packages.budget.bytes == before + sum(
        metadata["size"] for metadata in canonical.record["files"].values()
    )
    for package in packages.packages.values():
        assert package.record["git_commit"] == "2" * 40
        assert package.source.ref == "release"
    selected = packages.packages["extra"]
    assert (env.root / selected.root / "nested/info.txt").read_text() == "release"
    assert not (env.root / selected.root / "unselected.bin").exists()
    assert not (env.root / selected.root / "SKILL.md").exists()
    assert (env.root / "source/nested/info.txt").read_text() == "release"
    assert runtime.skills.paths["collection-skill"] == selected.root + "/collection"
    assert "Version one" in (await runtime.skills.get("collection-skill", activate=False)).content


@pytest.mark.asyncio
async def test_missing_frozen_git_bytes_do_not_refetch_or_use_workspace(git_runtime, monkeypatch):
    env, packages, _ = git_runtime
    runtime = env.runtime
    raw = await prepare(
        runtime,
        monkeypatch,
        {"tools": {"manifestTarget": "source"}, "nested": {"manifestTarget": "source/nested"}},
    )
    raw["manifest"] = deepcopy(MANIFEST)
    await settings(runtime, raw)
    canonical = packages.packages["git:source"]
    canonical.staging = canonical.directory = None
    (env.root / "source/nested/info.txt").write_text("untrusted workspace edit")
    raw["capabilities"]["extra"] = {"manifestTarget": "source/nested"}
    save(runtime, raw)
    fetch = AsyncMock(return_value=(source_tree("moving ref"), "3" * 40))
    monkeypatch.setattr("koder_agent.harness.sandbox.git_materialization.materialize_git", fetch)
    with pytest.raises(ValueError, match="canonical Git bytes are unavailable"):
        await runtime.reload_configuration()
    fetch.assert_not_awaited()
    assert not runtime.control.model_allowed
    assert not packages.packages["extra"].published
    assert not (env.root / packages.packages["extra"].root).exists()
    assert (env.root / "source/nested/info.txt").read_text() == "untrusted workspace edit"
