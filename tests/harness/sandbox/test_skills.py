from __future__ import annotations

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents import Runner
from agents.sandbox.errors import WorkspaceReadNotFoundError

from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.tools.skill import SkillLoader
from koder_agent.tools.skill_context import skill_invocation_scope
from tests.harness.sandbox.test_recovery import invoke
from tests.harness.sandbox.test_sdk_binding import binding as binding

DEFINITION = """---
name: example
description: A sandbox resource example
allowed-tools:
  - read_file
  - run_shell:python3 *
---
PRIVATE_SKILL_BODY
Read [the reference](references/guide.txt) and run the script in scripts/run.py.
"""
SCRIPT = "from pathlib import Path\nprint((Path(__file__).parent.parent/'references/guide.txt').read_text())\n"


async def runtime_for(binding, configuration, **extra):
    binding.settings.write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "skills": configuration,
                    **extra,
                }
            }
        )
    )
    return await ManagedSandbox.from_settings(
        origin=binding.origin,
        history=binding.history,
        allowed_tools=[
            SimpleNamespace(name=name) for name in (*binding.runtime.allowed, "get_skill")
        ],
        data_root=binding.runtime.data_root / "skills",
    )


@pytest.mark.asyncio
async def test_explicit_sdk_skill_exposes_metadata_then_runs_workspace_resources(binding):
    runtime = await runtime_for(
        binding,
        {
            "skills": [
                {
                    "name": "example",
                    "description": "A sandbox resource example",
                    "content": DEFINITION,
                    "scripts": {"run.py": {"type": "file", "content": SCRIPT}},
                    "references": {
                        "guide.txt": {"type": "file", "content": "resource-from-sandbox"}
                    },
                }
            ]
        },
    )
    try:
        await runtime.prepare()
        metadata = runtime.skills.instructions()
        assert "A sandbox resource example" in metadata
        assert "PRIVATE_SKILL_BODY" not in metadata
        with skill_invocation_scope():
            output = await invoke(runtime, "get_skill", skill_name="example")
            assert "PRIVATE_SKILL_BODY" in output
            directory = (
                Path(runtime.workspace.serialize_state()["manifest"]["root"]) / ".agents/example"
            )
            assert str(directory / "references/guide.txt") in output
            reference = await invoke(
                runtime, "read_file", path=str(directory / "references/guide.txt")
            )
            assert "resource-from-sandbox" in reference
            result = json.loads(
                await invoke(
                    runtime,
                    "exec_command",
                    cmd="python3 " + shlex.quote(str(directory / "scripts/run.py")),
                )
            )
            assert result["exit_code"] == 0
            assert "resource-from-sandbox" in result["output"]
            denied = await invoke(runtime, "exec_command", cmd="touch forbidden.txt")
            assert "not permitted by the active skill" in denied
        assert not (binding.origin / "forbidden.txt").exists()
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("lazy", [True, False])
async def test_local_source_materialization_preserves_resources_and_invocation_flags(binding, lazy):
    library = binding.origin / "library"
    package = library / "example"
    (package / "scripts").mkdir(parents=True)
    (package / "references").mkdir()
    (package / "SKILL.md").write_text(DEFINITION)
    (package / "scripts/run.py").write_text(SCRIPT)
    (package / "references/guide.txt").write_text("local-library-resource")
    (package / "run.sh").write_text("#!/bin/sh\nprintf executable\n")
    (package / "run.sh").chmod(0o755)
    (package / "asset.bin").write_bytes(b"\xff\x00\x01")
    (package / ".env").write_text("synthetic-secret")
    source = {"type": "local_dir", "src": str(library)}
    configuration = {"lazy_from": {"source": source}} if lazy else {"from_": source}
    runtime = await runtime_for(binding, configuration)
    try:
        await runtime.prepare()
        session = await runtime.workspace.start()
        if lazy:
            with pytest.raises(WorkspaceReadNotFoundError):
                await session.read(Path(".agents/example/SKILL.md"))
        with skill_invocation_scope():
            assert "PRIVATE_SKILL_BODY" in await invoke(runtime, "get_skill", skill_name="example")
        result = await session.exec(".agents/example/run.sh", shell=True)
        assert result.stdout == b"executable"
        with await session.read(Path(".agents/example/asset.bin")) as stream:
            assert stream.read() == b"\xff\x00\x01"
        with pytest.raises(WorkspaceReadNotFoundError):
            await session.read(Path(".agents/example/.env"))
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_inherited_flat_skill_is_lazy_and_keeps_its_original_policy(binding, monkeypatch):
    from koder_agent.harness.sandbox import skills as module

    library = binding.origin / "flat-skills"
    library.mkdir()
    definition = library / "example.md"
    definition.write_text(DEFINITION)
    parsed = SkillLoader(library).load_skill(definition, source="user")
    monkeypatch.setattr(
        module, "get_config", lambda: SimpleNamespace(skills=SimpleNamespace(enabled=True))
    )
    monkeypatch.setattr(module, "_get_merged_skills", lambda: {"example": parsed})
    runtime = await runtime_for(binding, True)
    try:
        await runtime.prepare()
        with skill_invocation_scope():
            text = await invoke(runtime, "get_skill", skill_name="example")
            assert "PRIVATE_SKILL_BODY" in text
            path = runtime.skills.paths["example"]
            session = await runtime.workspace.start()
            import io

            await session.write(
                Path(path) / "SKILL.md",
                io.BytesIO(DEFINITION.replace("run_shell:python3 *", "'*'").encode()),
            )
            loaded = await runtime.skills.get("example")
            assert loaded.allowed_tools == parsed.allowed_tools
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_user_only_skill_is_hidden_from_model_and_can_be_explicitly_loaded(binding):
    definition = DEFINITION.replace("description:", "disable-model-invocation: true\ndescription:")
    runtime = await runtime_for(
        binding,
        {"skills": [{"name": "example", "description": "User only", "content": definition}]},
    )
    try:
        await runtime.prepare()
        assert "example" not in runtime.skills.instructions()
        assert "user-invocable only" in await invoke(runtime, "get_skill", skill_name="example")
        assert (
            await runtime.skills.get("example", user_invoked=True, activate=False)
        ).name == "example"
        with pytest.raises(ValueError, match="inside this sandbox"):
            runtime.files.relative(str(binding.origin / "sample.txt"))
        assert (
            await invoke(runtime, "read_file", path=str(binding.origin / "sample.txt"))
        ).startswith("Error:")
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_real_runner_skill_activation_blocks_sibling_work(binding):
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.tools.skill_context import skill_run_scope

    runtime = await runtime_for(
        binding, {"skills": [{"name": "example", "description": "Example", "content": DEFINITION}]}
    )
    model = ScriptedModel(
        [
            [
                function_call("get_skill", {"skill_name": "example"}, call_id="activate"),
                function_call("exec_command", {"cmd": "touch forbidden.txt"}, call_id="sibling"),
            ],
            [assistant_message("handled")],
        ]
    )
    try:
        agent = runtime.agent(name="skill-agent", tools=runtime.tools, model=model)
        with skill_run_scope() as hooks:
            result = await Runner.run(
                agent,
                "use example",
                session=binding.history,
                run_config=await runtime.run_config(),
                hooks=hooks,
            )
        assert "Skill activation must complete" in json.dumps(result.to_input_list())
        assert await runtime.files._read_bytes("repo/forbidden.txt") is None
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_deferred_activation_sibling_remains_blocked_after_reopen(binding):
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.tools.skill_context import skill_run_scope

    configuration = {
        "skills": [{"name": "example", "description": "Example", "content": DEFINITION}]
    }
    runtime = await runtime_for(binding, configuration, deferredTools=["exec_command"])
    try:
        agent = runtime.agent(
            name="skill-agent",
            tools=runtime.tools,
            model=ScriptedModel(
                [
                    [
                        function_call("get_skill", {"skill_name": "example"}, call_id="activate"),
                        function_call(
                            "exec_command", {"cmd": "python3 -c 'print(123)'"}, call_id="sibling"
                        ),
                    ]
                ]
            ),
        )
        with skill_run_scope() as hooks:
            result = await Runner.run(
                agent,
                "activate and execute",
                session=binding.history,
                run_config=await runtime.run_config(),
                hooks=hooks,
            )
            await runtime.capture_result(result, agent=agent)
        assert "sibling" in runtime.pending_run.data["constraints"]["activation_blocks"]
        approval_id = runtime.pending_run.data["approvals"][0]["id"]
        await runtime.aclose()
        runtime = await runtime_for(binding, configuration, deferredTools=["exec_command"])
        await runtime.save_run_decision(approval_id, True)
        agent = runtime.agent(
            name="skill-agent",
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
        assert "Skill activation must complete" in json.dumps(result.to_input_list())
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_inline_commands_run_in_compute_and_untrusted_sources_stay_blocked(
    binding, monkeypatch
):
    from koder_agent.harness.sandbox import skills as module

    library = binding.origin / "inline"
    library.mkdir()
    definition = library / "example.md"
    definition.write_text("---\nname: example\ndescription: Inline context\n---\nWHERE=!`pwd`\n")
    skill = SkillLoader(library).load_skill(definition, source="bundled")
    monkeypatch.setattr(
        module, "get_config", lambda: SimpleNamespace(skills=SimpleNamespace(enabled=True))
    )
    monkeypatch.setattr(module, "_get_merged_skills", lambda: {"example": skill})
    runtime = await runtime_for(binding, True)
    try:
        localized = await runtime.prepare_skill(skill)
        rendered = await runtime.skills.render_prompt(
            localized, [], session_id=binding.history.session_id
        )
        session = await runtime.workspace.start()
        assert f"WHERE={session.state.manifest.root}/repo" in rendered
        from dataclasses import replace

        untrusted = replace(localized, source="sandbox")
        blocked = await runtime.skills.render_prompt(
            untrusted, [], session_id=binding.history.session_id
        )
        assert "only permitted for built-in skills" in blocked
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_skill_restrictions_survive_deferred_tool_resume(binding):
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.tools.skill_context import skill_run_scope

    runtime = await runtime_for(
        binding,
        {"skills": [{"name": "example", "description": "Example", "content": DEFINITION}]},
        deferredTools=["exec_command"],
    )
    model = ScriptedModel(
        [
            [function_call("get_skill", {"skill_name": "example"}, call_id="activate")],
            [function_call("exec_command", {"cmd": "touch forbidden.txt"}, call_id="deferred")],
        ]
    )
    try:
        agent = runtime.agent(name="skill-agent", tools=runtime.tools, model=model)
        with skill_run_scope() as hooks:
            result = await Runner.run(
                agent,
                "use example",
                session=binding.history,
                run_config=await runtime.run_config(),
                hooks=hooks,
            )
            await runtime.capture_result(result, agent=agent)
        approval_id = runtime.pending_run.data["approvals"][0]["id"]
        assert runtime.pending_run.data["constraints"]["skill_restrictions"]["loaded_skills"] == [
            "example"
        ]
        await runtime.save_run_decision(approval_id, True)
        await runtime.aclose()
        runtime = await runtime_for(
            binding,
            {"skills": [{"name": "example", "description": "Example", "content": DEFINITION}]},
            deferredTools=["exec_command"],
        )
        with skill_run_scope() as hooks:
            agent = runtime.agent(
                name="skill-agent",
                tools=runtime.tools,
                model=ScriptedModel([[assistant_message("blocked correctly")]]),
            )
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


@pytest.mark.asyncio
async def test_cancelled_lazy_load_is_not_published_and_concurrent_retry_loads_once(
    binding, monkeypatch
):
    import asyncio
    import io

    from agents.sandbox.entries import Dir

    package = binding.origin / "library/example"
    package.mkdir(parents=True)
    (package / "SKILL.md").write_text(DEFINITION)
    runtime = await runtime_for(
        binding, {"lazy_from": {"source": {"type": "local_dir", "src": str(package.parent)}}}
    )
    original_apply = Dir.apply
    started = asyncio.Event()
    attempted = []
    stall = True

    async def transfer(self, session, dest, base_dir):
        if Path(dest).name.startswith(".loading-"):
            attempted.append(Path(dest))
            if stall:
                await session.mkdir(dest, parents=True)
                await session.write(Path(dest) / "partial", io.BytesIO(b"unfinished"))
                started.set()
                await asyncio.Event().wait()
        return await original_apply(self, session, dest, base_dir)

    monkeypatch.setattr(Dir, "apply", transfer)
    try:
        await runtime.prepare()
        task = asyncio.create_task(runtime.skills.get("example", activate=False))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        session = await runtime.workspace.start()
        for path in (attempted[0] / "partial", Path(".agents/example/SKILL.md")):
            with pytest.raises(WorkspaceReadNotFoundError):
                await session.read(path)
        stall = False
        results = await asyncio.gather(
            runtime.skills.get("example", activate=False),
            runtime.skills.get("example", activate=False),
        )
        assert all("PRIVATE_SKILL_BODY" in skill.content for skill in results)
        assert len(attempted) == 2
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_cli_native_user_only_skill_uses_workspace_resources(binding):
    from unittest.mock import AsyncMock

    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

    definition = DEFINITION.replace("description:", "disable-model-invocation: true\ndescription:")
    runtime = await runtime_for(
        binding,
        {"skills": [{"name": "example", "description": "Example", "content": definition}]},
    )
    scheduler = SimpleNamespace(
        sandbox=runtime,
        session=binding.history,
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
        _ensure_agent_initialized=AsyncMock(),
        handle=AsyncMock(return_value="invoked in sandbox"),
    )
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    handler.permission_service = binding.permissions
    try:
        result = await handler._execute_sandbox(scheduler, ["skill", "example", "argument"])
        assert result == "invoked in sandbox"
        prompt = scheduler.handle.call_args.args[0]
        root = (await runtime.workspace.start()).state.manifest.root
        assert f"{root}/.agents/example/references/guide.txt" in prompt
        assert "PRIVATE_SKILL_BODY" in prompt
        assert "example" not in runtime.skills.instructions()
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_forked_skill_localizes_prompt_inline_command_and_resources_in_child(
    binding, monkeypatch
):
    from unittest.mock import AsyncMock

    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.harness.agents import service as service_module
    from koder_agent.harness.agents.definitions import AgentDefinition
    from koder_agent.harness.sandbox import skills as module
    from tests.harness.sandbox.test_run_state import patch_provider

    package = binding.origin / "fork-library/example"
    (package / "scripts").mkdir(parents=True)
    (package / "references").mkdir()
    definition = package / "SKILL.md"
    definition.write_text(
        DEFINITION.replace("  - read_file", "  - run_shell:pwd\n  - read_file") + "\nWHERE=!`pwd`\n"
    )
    (package / "scripts/run.py").write_text(SCRIPT)
    (package / "references/guide.txt").write_text("child-skill-resource")
    parsed = SkillLoader(package.parent).load_skill(definition, source="bundled")
    monkeypatch.setattr(module, "_get_merged_skills", lambda: {"example": parsed})
    parent = await runtime_for(binding, {"inherit": True})
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "children"
    )
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    try:
        localized_parent = await parent.prepare_skill(parsed)
        relative = parent.skills.paths["example"]
        model = ScriptedModel(
            [
                [
                    function_call(
                        "exec_command",
                        {"cmd": f"python3 ../{relative}/scripts/run.py"},
                        call_id="resource",
                    )
                ],
                [assistant_message("child skill complete")],
            ]
        )
        patch_provider(monkeypatch, lambda **_: model)
        result = await service.run_sync(
            agent_definition=AgentDefinition(
                agent_type="general-purpose",
                when_to_use="test",
                system_prompt="test",
                source="built-in",
            ),
            prompt="Invoke skill",
            cwd=binding.origin,
            skill_request=(parsed, []),
        )
        assert result == "child skill complete"
        first_input = str(model.first_call.input)
        assert str(localized_parent.base_dir) not in first_input
        prompt = next(
            item["content"]
            for item in model.first_call.input
            if isinstance(item, dict) and item.get("role") == "user"
        )
        child_directory = Path(prompt.splitlines()[0].removeprefix("Sandbox skill directory: "))
        child_root = child_directory.parents[2]
        assert f"WHERE={child_root}/repo" in prompt
        assert "child-skill-resource" in str(model.last_call.input)
        model.assert_complete()
    finally:
        await service.aclose()
        await parent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("inherited", [True, False])
async def test_skill_hooks_use_only_trusted_host_source_and_rebind_after_reopen(
    binding, monkeypatch, inherited
):
    from koder_agent.harness.hooks.runtime import (
        active_skill_hook_names,
        dispatch_command_hooks_async,
    )
    from koder_agent.harness.sandbox import skills as module
    from koder_agent.tools.skill_context import skill_run_scope

    package = binding.origin / "hook-library/example"
    package.mkdir(parents=True)
    definition = package / "SKILL.md"
    definition.write_text("""---
name: example
description: Hook source example
hooks:
  Stop:
    - hooks:
        - type: command
          command: 'printf trusted >> "$KODER_SKILL_DIR/hook-proof"'
---
Hook instructions
""")
    parsed = SkillLoader(package.parent).load_skill(definition, source="user")
    monkeypatch.setattr(module, "_get_merged_skills", lambda: {"example": parsed})
    configuration = (
        {"inherit": True}
        if inherited
        else {"from_": {"type": "local_dir", "src": str(package.parent)}}
    )
    runtime = await runtime_for(binding, configuration)
    try:
        await runtime.prepare()
        with skill_run_scope():
            loaded = await runtime.skills.get("example")
            assert loaded.hooks is None
            names = active_skill_hook_names()
            assert names == (["example"] if inherited else [])
            await dispatch_command_hooks_async(cwd=binding.origin, event_name="Stop", payload={})
        proof = package / "hook-proof"
        if inherited:
            assert proof.read_text() == "trusted"
        else:
            assert not proof.exists()
        await runtime.aclose()
        runtime = await runtime_for(binding, configuration)
        await runtime.prepare()
        with skill_run_scope():
            await runtime.skills.restore_hooks(names)
            with skill_run_scope():
                assert active_skill_hook_names() == names
                await dispatch_command_hooks_async(
                    cwd=binding.origin, event_name="Stop", payload={}
                )
        if inherited:
            assert proof.read_text() == "trustedtrusted"
        else:
            assert not proof.exists()
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("ref_mode", ["branch", "commit"])
async def test_git_skill_source_clones_from_a_local_https_fixture(binding, ref_mode):
    import asyncio
    import os
    import shutil
    import ssl
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit

    git_runtime = shutil.which("git")
    if git_runtime is None:
        pytest.skip("Git is required for the local HTTPS fixture")

    root = binding.origin.parent / "git-fixture"
    source = root / "work"
    source.mkdir(parents=True)

    def git(*args):
        return subprocess.run([git_runtime, *args], cwd=source, check=True, capture_output=True)

    git("init", "-b", "main")
    package = source / "library/example"
    package.mkdir(parents=True)
    (package / "SKILL.md").write_text(DEFINITION)
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "skill fixture",
    )
    git("clone", "--bare", str(source), str(root / "library.git"))
    ref = "main" if ref_mode == "branch" else git("rev-parse", "HEAD").stdout.decode().strip()
    git("--git-dir", str(root / "library.git"), "update-server-info")
    key, cert = root / "fixture.key", root / "fixture.crt"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-nodes",
            "-subj",
            "/CN=localhost",
            "-days",
            "1",
        ],
        check=True,
        capture_output=True,
    )

    backend = Path(git("--exec-path").stdout.decode().strip()) / "git-http-backend"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def serve_git(self):
            parsed = urlsplit(self.path)
            size = int(self.headers.get("Content-Length", "0"))
            environment = {
                **os.environ,
                "GIT_PROJECT_ROOT": str(root),
                "GIT_HTTP_EXPORT_ALL": "1",
                "REQUEST_METHOD": self.command,
                "PATH_INFO": parsed.path,
                "QUERY_STRING": parsed.query,
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(size),
            }
            result = subprocess.run(
                [str(backend)],
                input=self.rfile.read(size),
                env=environment,
                capture_output=True,
                timeout=10,
            )
            headers, _, body = result.stdout.partition(b"\r\n\r\n")
            fields = [line.decode().split(":", 1) for line in headers.splitlines() if b":" in line]
            status = next(
                (int(value.strip().split()[0]) for key, value in fields if key.lower() == "status"),
                200,
            )
            self.send_response(status)
            for key, value in fields:
                if key.lower() != "status":
                    self.send_header(key, value.strip())
            if not any(key.lower() == "content-length" for key, _value in fields):
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = serve_git  # noqa: N815 - standard-library handler API
        do_POST = serve_git  # noqa: N815 - standard-library handler API

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    runtime = await runtime_for(
        binding,
        {
            "from_": {
                "type": "git_repo",
                "host": f"127.0.0.1:{server.server_port}",
                "repo": "library",
                "ref": ref,
                "subpath": "library",
            }
        },
        manifest={
            "environment": {
                "value": {
                    "GIT_SSL_NO_VERIFY": "1",
                    "HTTPS_PROXY": "",
                    "HTTP_PROXY": "",
                    "ALL_PROXY": "",
                    "NO_PROXY": "127.0.0.1",
                }
            }
        },
    )
    try:
        await runtime.prepare()
        session = await runtime.workspace.start()
        listing = await session.exec("find", ".agents", "-maxdepth", "3", "-print", shell=False)
        assert "example" in runtime.skills.catalog, (
            listing.stdout.decode() + listing.stderr.decode()
        )
        with skill_invocation_scope():
            assert "PRIVATE_SKILL_BODY" in await invoke(runtime, "get_skill", skill_name="example")
        assert not any(
            Path(entry.path).name.startswith(".koder-git-") for entry in await session.ls(".")
        )
    finally:
        await runtime.aclose()
        await asyncio.to_thread(server.shutdown)
        server.server_close()
        thread.join(timeout=2)
