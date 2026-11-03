"""Real Docker authority checks used by the isolated workspace acceptance runner."""

from __future__ import annotations

import asyncio
import json
import time


async def verify_authority(
    *,
    base,
    client,
    report,
    origin,
    history,
    allowed,
    runtimes,
    image,
    label,
    run_id,
    invoke,
    command,
    finish,
    host_port,
):
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.harness.sandbox.composition import (
        NativeAgentGraph,
        NativeAgentNode,
        NativeAgentSpec,
    )
    from koder_agent.harness.sandbox.control import Phase, workspace_authority_scope
    from koder_agent.harness.sandbox.egress import EgressDeniedError, RequestIntent
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.harness.sandbox_settings import create_sandbox_for_agent

    def settings(*, narrow=False):
        return {
            "version": 1,
            "enabled": True,
            "backend": "docker",
            "importProject": True,
            **(
                {
                    "denyRead": ["private.txt"],
                    "protectedPaths": ["locked"],
                    "denyWrite": ["denied/*.txt"],
                }
                if narrow
                else {}
            ),
            "network": {
                "mode": "restricted",
                "transport": "host_tools",
                "allowedHosts": ["127.0.0.1"],
                "rules": [
                    {
                        "id": "fixture",
                        "host": "127.0.0.1",
                        "scheme": "http",
                        "port": host_port,
                        "allowedNetworks": ["127.0.0.1/32"],
                        **({"methods": ["GET"], "pathPrefixes": ["/proof"]} if narrow else {}),
                    }
                ],
            },
            "limits": {
                "workspaceIdleTimeoutSeconds": 120,
                "resources": {
                    "cpu": 0.25 if narrow else 0.5,
                    "memoryMiB": 128 if narrow else 256,
                    "pids": 32 if narrow else 64,
                },
            },
            "clientOptions": {"image": image, "labels": {label: run_id}},
        }

    async def create(
        name,
        *,
        narrow=False,
        parent=None,
        key=None,
        prepare=True,
        view=None,
        sources=None,
        base_policy=None,
    ):
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=view or history,
            allowed_tools=allowed,
            data_root=base / name,
            overrides={**settings(narrow=narrow), **(base_policy or {})},
            control_runtime=parent.control_runtime if parent else None,
            node_id=name,
            authority_parent=parent,
        )
        if key is not None or sources:
            runtime.bind_authority(
                parent,
                key=key,
                bounds=tuple((sources or {}).values()),
                source_keys=tuple(sources or {}),
            )
        runtimes.append(runtime)
        if prepare:
            await runtime.run_config()
            report["containers"].append((await runtime.workspace.start()).state.container_id)
        return runtime

    def host_config(runtime):
        identifier = runtime.workspace.serialize_state()["container_id"]
        container = client.containers.get(identifier)
        container.reload()
        return container.attrs["HostConfig"]

    anchor = await create("authority-anchor", key="root/anchor")
    reader = await create("authority-reader", narrow=True, parent=anchor, key="root/reader")
    worker = await create("authority-worker", parent=reader, key="root/reader/ask/worker")
    assert worker.control.parent is reader.control and reader.control.parent is anchor.control
    limited = host_config(worker)
    assert (limited["NanoCpus"], limited["Memory"], limited["PidsLimit"]) == (
        250_000_000,
        128 * 1024 * 1024,
        32,
    )
    report["checks"].append(
        "nested child create-time Docker resources intersect actual parent plans"
    )

    url = f"http://127.0.0.1:{host_port}"
    gate = anchor.control_runtime.egress
    assert (await gate.send(worker.control, RequestIntent("GET", url + "/proof"))).status == 200
    for request in (RequestIntent("POST", url + "/proof"), RequestIntent("GET", url + "/outside")):
        try:
            await gate.send(worker.control, request)
        except EgressDeniedError:
            pass
        else:
            raise AssertionError("child bypassed an ancestor network rule")
    report["checks"].append(
        "real child managed HTTP succeeds only inside ancestor method/path bounds"
    )

    with workspace_authority_scope(reader):
        direct = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            allowed_tools=allowed,
            data_root=base / "authority-direct",
            overrides=settings(),
            node_id="authority-direct",
        )
        runtimes.append(direct)
        await direct.run_config()
        report["containers"].append((await direct.workspace.start()).state.container_id)
        assert direct.control.parent is reader.control
        try:
            await create_sandbox_for_agent(
                origin=origin, history=history, tools=allowed, overrides=False
            )
        except PermissionError:
            pass
        else:
            raise AssertionError("a v1 parent delegated to an unbounded local child")
    report["checks"].append(
        "direct Service-style context binds actual parent and rejects local downgrade"
    )

    marker = "authority-orphan-" + run_id
    pending = await command(
        worker, f"python3 -c 'import time; time.sleep(90)' {marker}", yield_time_ms=0, timeout=100
    )
    assert pending["session_id"] is not None
    scan = "from pathlib import Path; import sys; needle=sys.argv[1].encode(); print(sum(needle in p.read_bytes() for p in Path('/proc').glob('[0-9]*/cmdline') if p.exists() and str(__import__('os').getpid()) not in p.parts))"
    worker_container = client.containers.get(worker.workspace.serialize_state()["container_id"])
    async with asyncio.timeout(5):
        while True:
            alive = worker_container.exec_run(["python3", "-c", scan, marker], user="root")
            if alive.exit_code == 0 and int(alive.output.strip()) > 0:
                break
            await asyncio.sleep(0.05)
    old_anchor = await gate.prepare_phase_access(anchor.control)
    old_reader = await gate.prepare_phase_access(reader.control)
    await anchor.restrict_handoff(reader)
    narrowed = host_config(anchor)
    assert (narrowed["NanoCpus"], narrowed["Memory"], narrowed["PidsLimit"]) == (
        250_000_000,
        128 * 1024 * 1024,
        32,
    )
    assert anchor.control.model_allowed and reader.control.phase == Phase.LOCKED
    for old in (old_anchor, old_reader):
        try:
            gate.authorize_proxy(old.proxy_authorization)
        except EgressDeniedError:
            pass
        else:
            raise AssertionError("pre-handoff proxy authorization remained usable")
    inspected = client.containers.get(worker.workspace.serialize_state()["container_id"]).exec_run(
        ["python3", "-c", scan, marker], user="root"
    )
    assert inspected.exit_code == 0 and inspected.output.strip() == b"0", inspected.output
    report["checks"].append(
        "active handoff revokes old epochs, narrows Docker limits and quiesces descendant PID domains"
    )

    await reader.refresh_parent_authority()
    await worker.refresh_parent_authority()
    reader.control.require_model()
    worker.control.require_model()
    assert (await gate.send(worker.control, RequestIntent("GET", url + "/proof"))).status == 200
    report["checks"].append(
        "new authorized child invocation rebinds without reviving old proxy access"
    )

    sources = {"root/reader": reader._declared_execution_plan()}
    await anchor.snapshot()
    await direct.aclose()
    await worker.aclose()
    await reader.aclose()
    await anchor.aclose()
    restored = await create("authority-anchor", key="root/anchor", sources=sources, prepare=False)
    from koder_agent.harness.sandbox.authority import constrain_plan

    saved_control = json.loads((base / "authority-anchor/control.json").read_text())
    expected = constrain_plan(restored._declared_execution_plan(), bounds=tuple(sources.values()))
    report["recovery_diagnostics"] = {
        "saved_policy": saved_control["policy_digest"],
        "new_policy": expected.policy_digest,
        "saved_authority": saved_control.get("authority_digest"),
        "new_authority": expected.authority_digest,
        "saved_locks": saved_control["lock_reasons"],
        "saved_phase": saved_control["phase"],
        "idle_remaining_seconds": saved_control["idle_expires_at"] - time.time(),
        "seal_started": saved_control["seal_started"],
        "setup_policy": saved_control["setup_receipt"]["policy_digest"],
        "seal_policy": saved_control["seal_receipt"]["policy_digest"],
    }
    try:
        await restored.run_config()
    except BaseException:
        actual = restored.control.serialize() if restored.control else {}
        report["recovery_diagnostics"].update(
            {
                "saved_identity": saved_control["identity"],
                "actual_identity": actual.get("identity"),
                "actual_authority": actual.get("authority_digest"),
                "actual_policy": actual.get("policy_digest"),
                "actual_locks": actual.get("lock_reasons"),
                "setup_generation": saved_control["setup_receipt"]["generation"],
                "seal_generation": saved_control["seal_receipt"]["generation"],
                "had_active_operations": saved_control["had_active_operations"],
                "saved_created_at": saved_control.get("created_at"),
                "saved_last_activity": saved_control["last_activity"],
            }
        )
        raise
    report["containers"].append(restored.workspace.serialize_state()["container_id"])
    assert restored.control.model_allowed
    restored_limits = host_config(restored)
    assert (
        restored_limits["NanoCpus"],
        restored_limits["Memory"],
        restored_limits["PidsLimit"],
    ) == (250_000_000, 128 * 1024 * 1024, 32)
    try:
        await restored.control_runtime.egress.send(
            restored.control, RequestIntent("POST", url + "/proof")
        )
    except EgressDeniedError:
        pass
    else:
        raise AssertionError("restoration lost the handoff network bound")
    report["checks"].append("new-generation recovery retains handoff bounds and narrowed resources")
    assert "denyRead" in await invoke(restored, "read_file", path="private.txt")
    assert "protected" in await invoke(
        restored,
        "apply_patch",
        patch="*** Begin Patch\n*** Add File: locked/blocked.txt\n+blocked\n*** End Patch\n",
    )
    assert "Done!" == await invoke(
        restored,
        "apply_patch",
        patch="*** Begin Patch\n*** Add File: allowed.txt\n+allowed\n*** End Patch\n",
    )
    report["checks"].append(
        "restored handoff retains denyRead/protected writes while a legitimate new file write succeeds"
    )

    file_parent = await create(
        "authority-file-parent",
        key="root/file-parent",
        base_policy={"mode": "read-only", "denyRead": ["private.txt"]},
    )
    file_child = await create(
        "authority-file-child",
        parent=file_parent,
        key="root/file-child",
        base_policy={"mode": "workspace-write", "denyRead": []},
    )
    allowed_read = await invoke(file_child, "read_file", path="sample.txt")
    denied_read = await invoke(file_child, "read_file", path="private.txt")
    denied_command = await invoke(file_child, "exec_command", cmd="touch blocked.txt")
    denied_patch = await invoke(
        file_child,
        "apply_patch",
        patch="*** Begin Patch\n*** Add File: blocked.txt\n+blocked\n*** End Patch\n",
    )
    report["base_authority_results"] = {
        "allowed_read": allowed_read,
        "denied_read": denied_read,
        "denied_command": denied_command,
        "denied_patch": denied_patch,
    }
    assert "before" in allowed_read, allowed_read
    assert "denyRead" in denied_read, denied_read
    assert "read-only" in denied_command, denied_command
    assert "read-only" in denied_patch, denied_patch
    report["checks"].append(
        "real child file tools and shell preserve parent read-only/denyRead while allowed reads succeed"
    )
    await file_child.aclose()
    await file_parent.aclose()

    # The public NativeAgentGraph drives an actual differing-policy cycle. Only
    # model responses are synthetic; compute, ownership and transitions are real.
    models = {
        "a": ScriptedModel(
            [
                [function_call("transfer_to_b", {}, call_id="to-b")],
                [assistant_message("cycle complete")],
            ]
        ),
        "b": ScriptedModel(
            [
                [function_call("exec_command", {"cmd": "printf child-cycle"}, call_id="child")],
                [function_call("transfer_to_a", {}, call_id="back-a")],
            ]
        ),
    }
    graph_runtimes = {}

    async def factory(profile, key, view, *, authority_parent=None, authority_sources=()):
        runtime = await create(
            "authority-cycle-" + profile,
            narrow=profile == "b",
            parent=authority_parent,
            key=key,
            prepare=False,
            view=view,
        )
        graph_runtimes[profile] = runtime
        agent = runtime.agent(name=profile, model=models[profile], tools=runtime.tools)
        return NativeAgentNode(agent, runtime)

    graph = await NativeAgentGraph.create(
        root="a",
        specs={"a": NativeAgentSpec(handoffs=("b",)), "b": NativeAgentSpec(handoffs=("a",))},
        history=history,
        data_root=base / "authority-cycle",
        factory=factory,
        configuration_digest="authority-cycle-v1",
    )
    try:
        result = await graph.run("Exercise the authority cycle")
        assert result.final_output == "cycle complete"
        assert graph_runtimes["a"].control.parent is None
        assert graph_runtimes["b"].control.parent is graph_runtimes["a"].control
        assert host_config(graph_runtimes["a"])["NanoCpus"] == 250_000_000
        assert "denyRead" in await invoke(graph_runtimes["a"], "read_file", path="private.txt")
        assert "protected" in await invoke(
            graph_runtimes["a"],
            "apply_patch",
            patch="*** Begin Patch\n*** Add File: locked/cycle.txt\n+blocked\n*** End Patch\n",
        )
        assert all(
            not runtime.control.serialize()["had_active_operations"]
            for runtime in graph_runtimes.values()
        )
        for runtime in graph_runtimes.values():
            report["containers"].append(runtime.workspace.serialize_state()["container_id"])
        report["checks"].append(
            "real NativeAgentGraph executes a differing-policy handoff cycle without an owner cycle"
        )
    finally:
        await graph.aclose()

    for mode in ("read-only", "protected"):
        await verify_native_approval_authority(
            base=base,
            report=report,
            settings=settings(),
            mode=mode,
            run_id=run_id,
        )

    stop_root = await create("authority-stop-root")
    stop_child = await create("authority-stop-child", parent=stop_root)
    child_id = stop_child.workspace.serialize_state()["container_id"]
    await stop_root.control.emergency_stop()
    assert stop_child.control.stop_result.status == "confirmed-deleted"
    assert not client.containers.list(all=True, filters={"id": child_id})
    report["checks"].append("parent emergency stop deletes owned child containers")


async def verify_native_approval_authority(*, base, report, settings, mode, run_id):
    """Real Scheduler, definition loader, native graph, UI commands and SDK resume.

    The model boundary and optional title model are synthetic. Authority, files,
    saved approvals, node reconstruction, Docker compute and command routing are real.
    """
    import os
    from contextlib import ExitStack
    from unittest.mock import AsyncMock, patch

    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.agentic import agent as provider
    from koder_agent.core.scheduler import AgentScheduler
    from koder_agent.harness.agents.definitions import get_agent_definitions
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.persistence import PermissionStore
    from koder_agent.harness.permissions.service import PermissionService

    origin = base / ("native-approval-" + mode)
    agents = origin / ".koder/agents"
    agents.mkdir(parents=True)
    (origin / ".git").mkdir()
    (origin / "sample.txt").write_text("public synthetic input\n")
    # Each file is parsed by the production trusted project definition loader,
    # including when prepare_root_authority recompiles saved handoff source keys.
    common_tools = ["Read", "Write", "Edit", "Bash", "Agent"]
    declarations = {
        "a": {"handoffs": ["b"], "agentTools": {"ask_worker": "worker"}},
        "b": {
            "handoffs": ["a"],
            "sandbox": {
                "mode": "read-only" if mode == "read-only" else "workspace-write",
                "denyRead": ["private.txt"],
                "protectedPaths": ["locked"],
            },
        },
        "worker": {
            "sandbox": {
                "mode": "workspace-write",
                "denyRead": [],
                "protectedPaths": ["different"],
                "deferredTools": ["apply_patch"],
            },
        },
    }
    for name, declaration in declarations.items():
        metadata = {
            "name": name,
            "description": "Synthetic authority acceptance",
            "tools": common_tools,
            "model": "gpt-4.1-" + name,
            **declaration,
            "sandbox": {**settings, **declaration.get("sandbox", {})},
        }
        (agents / (name + ".md")).write_text(
            "---\n" + json.dumps(metadata) + "\n---\nFollow the synthetic model script.\n"
        )
    definitions = get_agent_definitions(cwd=origin)
    definition = next(item for item in definitions.active_agents if item.agent_type == "a")
    permissions = PermissionService.default(
        workspace_root=origin,
        mode=PermissionMode.BYPASS,
        store=PermissionStore(origin / ".permissions.json"),
    )

    async def approve(*_):
        return True

    def scheduler():
        return AgentScheduler(
            session_id=f"native-authority-{mode}-{run_id}",
            project_root=origin,
            agent_definition=definition,
            permission_service=permissions,
            approver=approve,
        )

    denied_target = "blocked.txt" if mode == "read-only" else "locked/blocked.txt"
    denied_patch = (
        f"*** Begin Patch\n*** Add File: {denied_target}\n+must not appear\n*** End Patch\n"
    )
    models = {
        "gpt-4.1-a": ScriptedModel(
            [
                [function_call("transfer_to_b", {}, call_id="to-b")],
                [
                    function_call(
                        "ask_worker", {"input": "attempt the bounded work"}, call_id="delegate"
                    )
                ],
            ]
        ),
        "gpt-4.1-b": ScriptedModel([[function_call("transfer_to_a", {}, call_id="back-a")]]),
        "gpt-4.1-worker": ScriptedModel(
            [
                [function_call("apply_patch", {"patch": denied_patch}, call_id="bounded-patch")],
            ]
        ),
    }
    proof = {"mode": mode}
    report.setdefault("native_approval_results", []).append(proof)

    def snapshot(model_name):
        return {
            "model_name": model_name,
            "native_openai": True,
            "context_window": 128000,
            "max_output_tokens": 1024,
            "api_key": "synthetic",
            "base_url": "http://127.0.0.1:1/v1",
        }

    def scripted(*, model, **_):
        result = models[model]
        result.context_window = 128000
        result.model = model
        return result

    previous_cwd = os.getcwd()
    os.chdir(origin)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(provider, "get_model_client_snapshot", snapshot))
            stack.enter_context(patch.object(provider, "PreflightOpenAIResponsesModel", scripted))
            stack.enter_context(
                patch.object(AgentScheduler, "_generate_title_background", AsyncMock())
            )
            first = scheduler()
            first_runtimes = {}
            try:
                notice = await first.handle(
                    "Verify inherited authority through a native tool", render_output=False
                )
                assert "paused for approval" in notice, notice
                pending = first.composition.pending_run
                approval_id = pending.data["approvals"][0]["id"]
                child_key = "root/a/ask_worker/worker"
                child = first.composition.nodes[child_key].sandbox
                first_runtimes = {
                    key: node.sandbox for key, node in first.composition.nodes.items()
                }
                assert await child.files._read_bytes("repo/" + denied_target) is None
                proof["paused_approval"] = {
                    "agent": pending.data["approvals"][0]["agent"],
                    "tool": pending.data["approvals"][0]["tool"],
                    "source_keys": list(
                        first.composition.nodes["root/a"].sandbox.authority_source_keys
                    ),
                }
                assert "root/b" in proof["paused_approval"]["source_keys"]
                proof["first_model_calls"] = {
                    name: len(model.calls) for name, model in models.items()
                }
                for node in first.composition.nodes.values():
                    if node.sandbox.workspace is not None:
                        report["containers"].append(
                            node.sandbox.workspace.serialize_state()["container_id"]
                        )
            finally:
                await first.cleanup()
                proof["closed_nodes"] = {}
                for key, runtime in first_runtimes.items():
                    saved = json.loads((runtime.data_root / "state.json").read_text())
                    control = json.loads((runtime.data_root / "control.json").read_text())
                    proof["closed_nodes"][key] = {
                        "status": saved.get("status"),
                        "phase": control.get("phase"),
                        "locks": control.get("lock_reasons"),
                        "stop_result": control.get("stop_result"),
                    }

            models = {
                "gpt-4.1-a": ScriptedModel([[assistant_message("parent finished")]]),
                "gpt-4.1-b": ScriptedModel([]),
                "gpt-4.1-worker": ScriptedModel(
                    [
                        [
                            function_call(
                                "read_file", {"path": "private.txt"}, call_id="denied-read"
                            )
                        ],
                        [
                            function_call(
                                "read_file", {"path": "sample.txt"}, call_id="allowed-read"
                            )
                        ],
                        [
                            function_call(
                                "exec_command",
                                {"cmd": "printf once >> effect.txt"},
                                call_id="effect",
                            )
                        ],
                        [assistant_message("child finished")],
                    ]
                ),
            }
            resumed = scheduler()
            try:
                handler = HarnessInteractiveCommandHandler(
                    emit_console=False,
                    permission_service=permissions,
                    agent_service=resumed.get_agent_service(),
                )
                approvals = await handler._execute_sandbox(resumed, ["approvals"])
                assert approval_id in approvals, approvals
                undecided = await handler._execute_sandbox(resumed, ["continue"])
                assert "paused for approval" in undecided, undecided
                assert not any(model.calls for model in models.values())
                decision = await handler._execute_sandbox(resumed, ["approve", approval_id])
                assert "Decision saved" in decision, decision
                result = await handler._execute_sandbox(resumed, ["continue"])
                assert result == "parent finished", result
                child = resumed.composition.nodes[child_key].sandbox
                observed = str(models["gpt-4.1-worker"].last_call.input)
                assert ("read-only" if mode == "read-only" else "protected") in observed, observed
                assert "denyRead" in observed, observed
                assert "public synthetic input" in observed, observed
                assert await child.files._read_bytes("repo/" + denied_target) is None
                effect = await child.files._read_bytes("repo/effect.txt")
                assert effect == (None if mode == "read-only" else b"once"), effect
                assert not (origin / "effect.txt").exists()
                assert resumed.composition.pending_run is None
                assert not models["gpt-4.1-b"].calls
                settled_calls = {name: len(model.calls) for name, model in models.items()}
                repeat = await handler._execute_sandbox(resumed, ["continue"])
                assert "No paused native run" in repeat, repeat
                assert settled_calls == {name: len(model.calls) for name, model in models.items()}
                proof["resumed_model_calls"] = {
                    name: len(model.calls) for name, model in models.items()
                }
                proof["denied_file_absent"] = True
                proof["ordinary_effect"] = effect.decode() if effect is not None else None
                proof["observed_denials"] = [
                    word for word in ("read-only", "protected", "denyRead") if word in observed
                ]
                proof["allowed_read_visible"] = True
                proof["approved_call_did_not_bypass_policy"] = True
                proof["second_continue_did_not_replay"] = True
                proof["child_declared_mode"] = child.policy.mode
                proof["effective_file_modes"] = sorted(
                    {bound.mode for bound in child._base_authorities()}
                )
                for node in resumed.composition.nodes.values():
                    if node.sandbox.workspace is not None:
                        report["containers"].append(
                            node.sandbox.workspace.serialize_state()["container_id"]
                        )
            finally:
                await resumed.cleanup()
    finally:
        os.chdir(previous_cwd)
    report["checks"].append(
        f"real Scheduler native agent-as-tool and UI approval/SDK resume retain {mode} and denyRead handoff bounds"
    )
