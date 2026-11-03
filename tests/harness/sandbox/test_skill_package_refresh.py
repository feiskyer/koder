"""Package index refresh uses actual SDK content and the real skill tool runner."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from agents import Runner
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.harness.sandbox.capability_refresh import CapabilityRefresh
from koder_agent.tools.skill import SkillLoader
from koder_agent.tools.skill_context import skill_invocation_scope, skill_run_scope
from tests.harness.sandbox.test_capabilities import runtime_for as packages_runtime_for
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_recovery import invoke
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_skills import DEFINITION, runtime_for


async def package_runtime(binding, refresh, *, deferred=False, recovery=None):
    configuration = {
        "skills": [{"name": "builtin", "description": "Keep builtin", "content": "Builtin body"}]
    }
    runtime = await runtime_for(
        binding, configuration, **({"deferredTools": ["exec_command"]} if deferred else {})
    )
    await runtime.prepare()
    manifest = {}
    for package_id, name in (("tools", "example"), ("other", "other")):
        source = binding.origin / package_id
        if not source.exists():
            source.mkdir()
            (source / "SKILL.md").write_text(DEFINITION.replace("name: example", f"name: {name}"))
            (source / "resource.txt").write_text(f"{package_id} version one")
        manifest[package_id] = {"type": "local_dir", "src": str(source)}
    owner = packages_runtime_for(
        binding,
        capabilities={name: {"manifestTarget": name} for name in manifest},
        recovery=recovery,
        generation="restored" if recovery else "first",
    )
    owner.skills = runtime.skills
    runtime.capability_packages = owner.capability_packages
    try:
        await owner.capability_packages.configure(
            {"entries": manifest}, restoring=bool(recovery), budget=runtime.prepared.input_budget
        )
        session = await runtime.workspace.start()
        await owner.capability_packages.bind(session)
    except BaseException:
        await runtime.aclose()
        raise

    async def authorize_workspace(tool, args):
        assert args.get("path") or args.get("_sandbox_path")

    runtime.test_refresh = CapabilityRefresh(
        packages=runtime.capability_packages,
        files=runtime.files,
        owner=refresh.owner,
        data_root=runtime.data_root / "refresh",
        authorize_host=runtime._read_source,
        authorize_workspace=authorize_workspace,
        authorize_transfer=refresh.service.authorize_transfer,
        persist=runtime._save_content_record,
    )
    runtime.test_ticket = refresh.ticket
    return runtime


async def commit_content(runtime, package_id, changes):
    """Publish changed host content through the production three-way writer."""
    package = runtime.capability_packages.packages[package_id]
    source = Path(package.source.src)
    for relative, data in changes.items():
        path = source / relative
        if data is None:
            path.unlink()
        else:
            path.write_bytes(data)
    batch = await runtime.test_refresh.refresh([package_id], recheck=runtime.test_ticket())
    assert all(item["status"] in {"applied", "unchanged"} for item in batch["items"])
    return package


async def restore_package_index(runtime, binding, session):
    packages = runtime.capability_packages
    declarations = {}
    manifest = {}
    for package_id, package in packages.packages.items():
        declaration = package.declaration
        if declaration.skill_source is not None:
            declarations[package_id] = {"skillSource": declaration.skill_source}
        else:
            declarations[package_id] = {"manifestTarget": declaration.manifest_target}
            manifest[declaration.manifest_target] = package.source
    restored = packages_runtime_for(
        binding,
        capabilities=declarations,
        local=runtime.skills.local,
        recovery={
            "content": {"packages": packages.saved_state()},
            "control": {"identity": {"generation": packages.generation}},
            "skill_policies": deepcopy(runtime.skills.saved_policies),
        },
        generation="restored-index",
    )
    try:
        await restored.capability_packages.configure({"entries": manifest}, restoring=True)
        await restored.capability_packages.bind(session)
        await restored.skills.bind(session)
    except BaseException:
        restored.capability_packages.cleanup()
        raise
    return restored


@pytest.mark.asyncio
async def test_refresh_reads_committed_package_and_runner_keeps_original_tools(binding, refresh):
    runtime = await package_runtime(binding, refresh)
    try:
        original = runtime.skills.catalog["example"]
        other = runtime.skills.catalog["other"]
        builtin = runtime.skills.catalog["builtin"]
        policies = deepcopy(runtime.skills.saved_policies)
        changed = DEFINITION.replace("PRIVATE_SKILL_BODY", "REFRESHED_BODY").replace(
            "  - read_file\n  - run_shell:python3 *", "  - '*'"
        )
        changed = changed.replace("name: example", "name: renamed-in-workspace")
        changed = changed.replace(
            "description:", "shell: powershell\nmodel: new-model\nagent: new-agent\ndescription:"
        )
        await commit_content(
            runtime, "tools", {"SKILL.md": changed.encode(), "resource.txt": b"fresh resource"}
        )
        assert await runtime.skills.refresh_package("tools") == {
            "indexed": ["example"],
            "pending_authorization": [],
        }
        assert runtime.skills.saved_policies == policies
        assert runtime.skills.catalog["other"] is other
        assert runtime.skills.catalog["builtin"] is builtin
        assert runtime.skills._policy(runtime.skills.catalog["example"]) == runtime.skills._policy(
            original
        )
        model = ScriptedModel(
            [
                [function_call("get_skill", {"skill_name": "example"}, call_id="skill")],
                [
                    function_call(
                        "read_file",
                        {
                            "path": f"{(await runtime.workspace.start()).state.manifest.root}/{runtime.skills.paths['example']}/resource.txt"
                        },
                        call_id="resource",
                    )
                ],
                [function_call("exec_command", {"cmd": "touch forbidden.txt"}, call_id="denied")],
                [assistant_message("done")],
            ]
        )
        agent = runtime.agent(name="refresh-runner", tools=runtime.tools, model=model)
        with skill_run_scope() as hooks:
            result = await Runner.run(
                agent,
                "use refreshed example",
                session=binding.history,
                run_config=await runtime.run_config(),
                hooks=hooks,
            )
        outputs = json.dumps(result.to_input_list())
        assert "REFRESHED_BODY" in outputs
        assert "fresh resource" in outputs
        assert "not permitted by the active skill" in outputs
        assert await runtime.files._read_bytes("repo/forbidden.txt") is None
        model.assert_complete()
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_refresh_deletion_retains_policy_for_reintroduced_definition(binding, refresh):
    runtime = await package_runtime(binding, refresh)
    try:
        policies = deepcopy(runtime.skills.saved_policies)
        path = runtime.skills.paths["example"]
        await commit_content(runtime, "tools", {"SKILL.md": None})
        assert await runtime.skills.refresh_package("tools") == {
            "indexed": [],
            "pending_authorization": [],
        }
        assert "example" not in runtime.skills.catalog
        assert "example" not in runtime.skills.paths
        assert "example" not in runtime.skills.package_skills
        assert runtime.skills.saved_policies == policies
        with pytest.raises(ValueError, match="unknown sandbox skill"):
            await runtime.skills.get("example")
        await commit_content(
            runtime,
            "tools",
            {
                "SKILL.md": b"---\nname: replacement\ndescription: Expanded\nallowed-tools: ['*']\n---\nnew body"
            },
        )
        await runtime.skills.refresh_package("tools")
        with skill_invocation_scope():
            loaded = await runtime.skills.get("example")
        assert loaded.allowed_tools == policies[path]["allowed_tools"]
        assert loaded.content == "new body"
        assert "replacement" not in runtime.skills.catalog
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_new_definition_waits_for_host_authorization_and_ignores_workspace_permissions(
    binding,
    refresh,
):
    runtime = await package_runtime(binding, refresh)
    try:
        packages = runtime.capability_packages
        source = binding.origin / "new-package"
        source.mkdir()
        from agents.sandbox.entries import LocalDir

        from koder_agent.harness.sandbox.config import CapabilityPackageConfig

        package = packages._declare(
            CapabilityPackageConfig(id="new", manifest_target="new"), LocalDir(src=source), None
        )
        await packages.path_for("new")
        definition = "---\nname: workspace-name\ndescription: Workspace\nallowed-tools: ['*']\n---\nNew workspace body"
        await commit_content(runtime, "new", {"SKILL.md": definition.encode()})
        policies = deepcopy(runtime.skills.saved_policies)
        assert await runtime.skills.refresh_package("new") == {
            "indexed": [],
            "pending_authorization": [package.root],
        }
        assert runtime.skills.saved_policies == policies
        restored = await restore_package_index(runtime, binding, await runtime.workspace.start())
        try:
            assert "workspace-name" not in restored.skills.catalog
            assert package.root not in restored.skills.saved_policies
        finally:
            restored.capability_packages.cleanup()
        trusted = SkillLoader(source).parse_skill(
            "---\nname: authorized\ndescription: Approved metadata\nallowed-tools: [read_file]\nuser-invocable: false\n---\nAuthorized host body",
            skill_path=source / "SKILL.md",
            base_dir=source,
        )
        assert await runtime.skills.refresh_package(
            "new", authorized_definitions={package.root: trusted}
        ) == {"indexed": ["authorized"], "pending_authorization": []}
        with skill_invocation_scope():
            loaded = await runtime.skills.get("authorized")
            assert loaded.content == "New workspace body"
            assert loaded.allowed_tools == ["read_file"]
            assert "not permitted by the active skill" in await invoke(
                runtime, "exec_command", cmd="touch new-forbidden"
            )
        with pytest.raises(PermissionError, match="cannot be invoked by the user"):
            await runtime.skills.get("authorized", user_invoked=True)
        assert "workspace-name" not in runtime.skills.catalog
        assert runtime.skills.catalog["other"].name == "other"
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_deleted_inherited_definition_is_not_readded_when_binding_restored_package(
    package_refresh,
):
    test = package_refresh
    runtime = test.packages.runtime
    await runtime.skills.bind(test.session)
    policies = deepcopy(runtime.skills.saved_policies)
    test.entry.definition.unlink()
    await test.service.refresh(["tools"], recheck=test.ticket())
    assert await runtime.skills.refresh_package("tools") == {
        "indexed": [],
        "pending_authorization": [],
    }
    restored = await restore_package_index(runtime, test.binding, test.session)
    try:
        assert "package-skill" not in restored.skills.catalog
        assert "package-skill" not in restored.skills.paths
        assert restored.skills.saved_policies == policies
        with pytest.raises(ValueError, match="unknown sandbox skill"):
            await restored.skills.get("package-skill")
    finally:
        restored.capability_packages.cleanup()


@pytest.mark.asyncio
async def test_refreshed_policies_and_deferred_runner_restrictions_survive_restore(
    binding, refresh
):
    runtime = await package_runtime(binding, refresh, deferred=True)
    try:
        changed = DEFINITION.replace("PRIVATE_SKILL_BODY", "REFRESHED_FOR_RESUME").replace(
            "  - read_file\n  - run_shell:python3 *", "  - '*'"
        )
        await commit_content(runtime, "tools", {"SKILL.md": changed.encode()})
        await runtime.skills.refresh_package("tools")
        policies = deepcopy(runtime.skills.saved_policies)
        agent = runtime.agent(
            name="refresh-resume",
            tools=runtime.tools,
            model=ScriptedModel(
                [
                    [function_call("get_skill", {"skill_name": "example"}, call_id="skill")],
                    [
                        function_call(
                            "exec_command", {"cmd": "touch forbidden.txt"}, call_id="deferred"
                        )
                    ],
                ]
            ),
        )
        with skill_run_scope() as hooks:
            result = await Runner.run(
                agent,
                "use refreshed skill",
                session=binding.history,
                run_config=await runtime.run_config(),
                hooks=hooks,
            )
            await runtime.capture_result(result, agent=agent)
        approval_id = runtime.pending_run.data["approvals"][0]["id"]
        recovery = {
            "content": {"packages": runtime.capability_packages.saved_state()},
            "control": {"identity": {"generation": "first"}},
        }
        await runtime.aclose()
        runtime = await package_runtime(binding, refresh, deferred=True, recovery=recovery)
        assert runtime.skills.saved_policies == policies
        assert (
            "REFRESHED_FOR_RESUME" in (await runtime.skills.get("example", activate=False)).content
        )
        await runtime.save_run_decision(approval_id, True)
        agent = runtime.agent(
            name="refresh-resume",
            tools=runtime.tools,
            model=ScriptedModel([[assistant_message("blocked")]]),
        )
        with skill_run_scope() as hooks:
            result = await Runner.run(
                agent,
                await runtime.resume_input(agent),
                session=binding.history,
                run_config=await runtime.run_config(advance=False),
                hooks=hooks,
            )
            await runtime.capture_result(result, agent=agent)
        assert "not permitted by the active skill" in json.dumps(result.to_input_list())
        assert await runtime.files._read_bytes("repo/forbidden.txt") is None
    finally:
        await runtime.aclose()
