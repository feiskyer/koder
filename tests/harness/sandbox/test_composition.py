from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from types import SimpleNamespace

import pytest
from agents import Agent, FunctionTool, RunContextWrapper, RunHooks
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.tool_context import ToolContext

from koder_agent.harness.sandbox.composition import (
    NativeAgentGraph,
    NativeAgentNode,
    NativeAgentSpec,
)
from koder_agent.harness.sandbox.run_state import CONTINUE_SANDBOX_RUN, digest
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxSessionError
from tests.harness.sandbox.test_sdk_binding import binding as binding


async def build_graph(
    binding, specs, steps, sandboxes, *, directory="graph", configuration="fixture"
):
    models = {}

    async def factory(profile, key, history):
        model = ScriptedModel(steps.get(key, steps.get(profile, [])))
        models[key] = model
        settings = sandboxes.get(profile)
        runtime = None
        if settings is not None:
            runtime = await ManagedSandbox.from_settings(
                origin=binding.origin,
                history=history,
                allowed_tools=[
                    SimpleNamespace(name=name) for name in (*binding.runtime.allowed, "get_skill")
                ],
                data_root=binding.runtime.data_root / directory / digest(key)[:24],
                node_id=key,
                overrides={
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "importProject": False,
                    **settings,
                },
            )
        agent = (
            runtime.agent(name=profile, model=model, tools=runtime.tools)
            if runtime is not None
            else Agent(name=profile, model=model)
        )
        return NativeAgentNode(agent, runtime)

    graph = await NativeAgentGraph.create(
        root="intake",
        specs=specs,
        history=binding.history,
        data_root=binding.runtime.data_root / directory,
        factory=factory,
        configuration_digest=digest({"configuration": configuration, "sandboxes": sandboxes}),
    )
    return graph, models


def manifest(path, content):
    return {"manifest": {"entries": {path: {"type": "file", "content": content}}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_hook", [False, True])
async def test_operator_hooks_route_nested_node_without_changing_sdk_constraints(
    binding, shared_hook
):
    from unittest.mock import AsyncMock

    from koder_agent.agentic.approval_hooks import ApprovalHooks

    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(agent_tools={"ask_leaf": "leaf"}),
        "leaf": NativeAgentSpec(),
    }
    graph, _ = await build_graph(binding, specs, {}, {})
    selected_scope = ContextVar("selected_operator_scope", default=None)
    events = []
    key = "root/intake/ask_worker/worker/ask_leaf/leaf"
    node = graph.nodes[key]

    @contextmanager
    def scope():
        token = selected_scope.set(key)
        try:
            yield
        finally:
            selected_scope.reset(token)

    class Hooks(RunHooks):
        def __init__(self, name):
            self.name = name

        async def on_tool_start(self, context, agent, tool):
            events.append((self.name, "start", selected_scope.get(), context, agent, tool, None))

        async def on_tool_end(self, context, agent, tool, result):
            events.append((self.name, "end", selected_scope.get(), context, agent, tool, result))

    async def invoke(context, arguments):
        raise AssertionError("this regression exercises operator hooks, not the target tool")

    target = FunctionTool(
        name="mcp__host__edit_file",
        description="edit private copy",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    arguments = json.dumps(
        {"path": "/private/bridge/work/input.csv", "edits": [{"oldText": "a", "newText": "b"}]}
    )
    context = ToolContext.from_agent_context(
        RunContextWrapper(context=None),
        "operator-call",
        agent=node.agent,
        tool_name=target.name,
        tool_arguments=arguments,
    )
    journal = AsyncMock()
    permission_calls = []
    permission = SimpleNamespace(
        evaluate_tool_call=lambda **args: (
            permission_calls.append(args) or SimpleNamespace(allowed=True, requires_approval=False)
        )
    )
    operator = ApprovalHooks(Hooks("operator"), permission, journal)
    node.scope = scope
    node.hooks = operator if shared_hook else ApprovalHooks(Hooks("node"), permission, journal)
    original_sdk_hooks = graph.runner_hooks(Hooks("original-root"))
    original_sdk_hooks.calls = [("held_tool", "held_call")]
    for group in graph.groups.values():
        group.constraints = {
            "activation_blocks": {"held_call": group.key},
            "denied_tools": {"write_file": "held denial"},
        }
    original = {
        key: (group.hooks, group.constraints, deepcopy(group.constraints), group.pending_call)
        for key, group in graph.groups.items()
    }
    pending, turn = graph.pending_run, graph._turn
    try:
        hooks = graph.operator_hooks(node, operator)
        await hooks.on_tool_start(context, node.agent, target)
        await hooks.on_tool_end(context, node.agent, target, "changed")
        names = ["operator"] if shared_hook else ["operator", "node"]
        assert events == [
            (name, event, key, context, node.agent, target, result)
            for event, result in (("start", None), ("end", "changed"))
            for name in names
        ]
        assert context.tool_arguments == arguments and selected_scope.get() is None
        journal.assert_not_awaited()
        assert operator._tool_call_journal is node.hooks._tool_call_journal is journal
        assert operator._permission_service is node.hooks._permission_service is permission
        assert permission_calls == [{"tool_name": target.name, "arguments": {}}] * len(names)
        for key, (old_hooks, constraints, values, pending_call) in original.items():
            group = graph.groups[key]
            assert group.hooks is old_hooks and group.constraints is constraints
            assert group.constraints == values and group.pending_call == pending_call
        assert original_sdk_hooks.calls == [("held_tool", "held_call")]
        assert graph.pending_run is pending and graph._turn == turn
        with pytest.raises(SandboxSessionError, match="selected native node"):
            await hooks.on_tool_start(context, graph.active_agent, target)
        assert len(events) == len(names) * 2
        with pytest.raises(SandboxSessionError, match="outside"):
            graph.operator_hooks(NativeAgentNode(node.agent), operator)
    finally:
        await graph.aclose()


@pytest.mark.asyncio
async def test_native_handoffs_use_independent_layouts_and_adopt_writer_across_restart(binding):
    specs = {
        "intake": NativeAgentSpec(handoffs=("alpha",)),
        "alpha": NativeAgentSpec(handoffs=("beta",)),
        "beta": NativeAgentSpec(handoffs=("writer",)),
        "writer": NativeAgentSpec(),
    }
    steps = {
        "intake": [[function_call("transfer_to_alpha", {}, call_id="to-alpha")]],
        "alpha": [
            [function_call("read_file", {"path": "alpha.txt"}, call_id="alpha-read")],
            [function_call("transfer_to_beta", {}, call_id="to-beta")],
        ],
        "beta": [
            [function_call("read_file", {"path": "beta.txt"}, call_id="beta-read")],
            [function_call("transfer_to_writer", {}, call_id="to-writer")],
        ],
        "writer": [[assistant_message("finished")], [assistant_message("still writer")]],
    }
    sandboxes = {
        "alpha": {"cwd": "nested", **manifest("nested/alpha.txt", "alpha-value")},
        "beta": manifest("beta.txt", "beta-value"),
    }
    graph, models = await build_graph(binding, specs, steps, sandboxes)
    try:
        assert (await graph.run("inspect both")).final_output == "finished"
        assert graph.active_agent.name == "root/writer"
        assert "alpha-value" in str(models["root/alpha"].last_call.input)
        assert "beta-value" in str(models["root/beta"].last_call.input)
        alpha, beta = graph.nodes["root/alpha"].sandbox, graph.nodes["root/beta"].sandbox
        assert await alpha.files._read_bytes("beta.txt") is None
        assert await beta.files._read_bytes("nested/alpha.txt") is None
        assert (await graph.run("continue writing")).final_output == "still writer"
    finally:
        await graph.aclose()
    restored, _ = await build_graph(
        binding, specs, {"writer": [[assistant_message("restored writer")]]}, sandboxes
    )
    try:
        assert (await restored.run("next day")).final_output == "restored writer"
        assert restored.nodes["root/alpha"].sandbox.workspace is None
    finally:
        await restored.aclose()


@pytest.mark.asyncio
async def test_two_native_tools_have_independent_histories_and_workspaces(binding):
    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_left": "worker", "ask_right": "worker"}),
        "worker": NativeAgentSpec(),
    }
    steps = {
        "intake": [
            [
                function_call("ask_left", {"input": "left-only"}, call_id="left"),
                function_call("ask_right", {"input": "right-only"}, call_id="right"),
            ],
            [assistant_message("joined")],
        ],
        "root/intake/ask_left/worker": [
            [
                function_call(
                    "exec_command", {"cmd": "printf left > artifact"}, call_id="left-write"
                )
            ],
            [assistant_message("left result")],
        ],
        "root/intake/ask_right/worker": [
            [
                function_call(
                    "exec_command", {"cmd": "printf right > artifact"}, call_id="right-write"
                )
            ],
            [assistant_message("right result")],
        ],
    }
    graph, models = await build_graph(binding, specs, steps, {"worker": {}})
    try:
        result = await graph.run("delegate both")
        assert result.final_output == "joined"
        left = graph.nodes["root/intake/ask_left/worker"].sandbox
        right = graph.nodes["root/intake/ask_right/worker"].sandbox
        assert await left.files._read_bytes("artifact") == b"left"
        assert await right.files._read_bytes("artifact") == b"right"
        assert "right-only" not in str(models["root/intake/ask_left/worker"].last_call.input)
        assert "left-only" not in str(models["root/intake/ask_right/worker"].last_call.input)
        assert not (binding.origin / "artifact").exists()
        root = json.dumps(await binding.history.get_items())
        assert "left result" in root and "right result" in root
        assert "left-write" not in root and "right-write" not in root
    finally:
        await graph.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_parent_checkpoint_restores_nested_native_approval_without_replay(binding, approved):
    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(),
    }
    sandboxes = {"worker": {"deferredTools": ["exec_command"]}}
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [[function_call("ask_worker", {"input": "write once"}, call_id="delegate")]],
            "worker": [
                [function_call("exec_command", {"cmd": "printf once >> effect"}, call_id="effect")]
            ],
        },
        sandboxes,
    )
    try:
        result = await graph.run("delegate")
        assert result.interruptions
        approval = graph.pending_run.data["approvals"][0]["id"]
        child = graph.nodes["root/intake/ask_worker/worker"].sandbox
        assert child.pending_run is None
        assert await child.files._read_bytes("effect") is None
    finally:
        await graph.aclose()
    resumed, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [[assistant_message("parent done")]],
            "worker": [[assistant_message("child done")]],
        },
        sandboxes,
    )
    try:
        await resumed.save_run_decision(approval, approved)
        assert all(
            node.sandbox is None or node.sandbox.workspace is None
            for node in resumed.nodes.values()
        )
        result = await resumed.run(CONTINUE_SANDBOX_RUN)
        assert result.final_output == "parent done"
        child = resumed.nodes["root/intake/ask_worker/worker"].sandbox
        assert await child.files._read_bytes("effect") == (b"once" if approved else None)
        assert resumed.pending_run is None
        with pytest.raises(SandboxSessionError, match="no paused"):
            await resumed.run(CONTINUE_SANDBOX_RUN)
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_native_graph_rejects_recursive_tool_cycles_before_creating_any_agent(binding):
    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(handoffs=("intake",)),
    }
    with pytest.raises(ValueError, match="recursive cycle"):
        await build_graph(binding, specs, {}, {})


@pytest.mark.asyncio
async def test_same_native_branch_pauses_without_deadlocking_the_parent_batch(binding):
    import asyncio

    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(),
    }
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [
                [
                    function_call("ask_worker", {"input": "first"}, call_id="first"),
                    function_call("ask_worker", {"input": "second"}, call_id="second"),
                ]
            ],
            "worker": [
                [function_call("exec_command", {"cmd": "printf once >> effect"}, call_id="effect")]
            ],
        },
        {"worker": {"deferredTools": ["exec_command"]}},
    )
    try:
        result = await asyncio.wait_for(graph.run("both"), timeout=10)
        assert len(result.interruptions) == 1
        assert "paused invocation" in json.dumps(result.to_input_list())
        assert graph.groups["root/intake/ask_worker"].pending_call == "first"
        assert len(graph.pending_run.data["approvals"]) == 1
    finally:
        await graph.aclose()


@pytest.mark.asyncio
async def test_handoff_back_to_previous_sandbox_reuses_its_files(binding):
    specs = {
        "intake": NativeAgentSpec(handoffs=("worker",)),
        "worker": NativeAgentSpec(handoffs=("intake",)),
    }
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [
                [function_call("exec_command", {"cmd": "printf kept > value"}, call_id="write")],
                [function_call("transfer_to_worker", {}, call_id="delegate")],
                [function_call("read_file", {"path": "value"}, call_id="read")],
                [assistant_message("back")],
            ],
            "worker": [[function_call("transfer_to_intake", {}, call_id="return")]],
        },
        {"intake": {}, "worker": {}},
    )
    try:
        result = await graph.run("round trip")
        assert result.final_output == "back"
        assert "kept" in str(result.to_input_list())
        assert await graph.nodes["root/worker"].sandbox.files._read_bytes("value") is None
    finally:
        await graph.aclose()


@pytest.mark.asyncio
async def test_native_exact_approval_keeps_current_denials_and_never_authorizes_export(binding):
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(),
    }
    sandboxes = {"worker": {"deferredTools": ["exec_command"]}}
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [[function_call("ask_worker", {"input": "write once"}, call_id="delegate")]],
            "worker": [
                [function_call("exec_command", {"cmd": "printf once >> effect"}, call_id="effect")]
            ],
        },
        sandboxes,
    )
    await graph.run("delegate")
    approval = graph.pending_run.data["approvals"][0]["id"]
    await graph.aclose()
    resumed, _ = await build_graph(
        binding,
        specs,
        {"intake": [[assistant_message("done")]], "worker": [[assistant_message("done")]]},
        sandboxes,
    )
    binding.permissions.mode = PermissionMode.DEFAULT
    prompts = []

    async def deny_execution(tool, arguments, decision):
        prompts.append((tool, decision.reason))
        return "degradation" in decision.reason

    token = set_tool_permission_context(binding.permissions, approver=deny_execution)
    try:
        await resumed.save_run_decision(approval, True)
        await resumed.run(CONTINUE_SANDBOX_RUN)
        child = resumed.nodes["root/intake/ask_worker/worker"].sandbox
        assert await child.files._read_bytes("effect") == b"once"
        assert all("degradation" in reason for _, reason in prompts)
        with pytest.raises(PermissionError):
            await child.export(["effect"])
        assert not (binding.origin / "effect").exists()
    finally:
        await resumed.aclose()
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_native_nested_read_evidence_survives_parent_restore(binding):
    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(),
    }
    sandboxes = {"worker": {"deferredTools": ["apply_patch"], **manifest("sample", "before\n")}}
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [[function_call("ask_worker", {"input": "edit sample"}, call_id="delegate")]],
            "worker": [
                [function_call("read_file", {"path": "sample"}, call_id="read")],
                [
                    function_call(
                        "apply_patch",
                        {
                            "patch": "*** Begin Patch\n*** Update File: sample\n@@\n-before\n+after\n*** End Patch\n"
                        },
                        call_id="patch",
                    )
                ],
            ],
        },
        sandboxes,
    )
    await graph.run("edit")
    approval = graph.pending_run.data["approvals"][0]["id"]
    await graph.aclose()
    resumed, _ = await build_graph(
        binding,
        specs,
        {"intake": [[assistant_message("done")]], "worker": [[assistant_message("done")]]},
        sandboxes,
    )
    try:
        await resumed.save_run_decision(approval, True)
        await resumed.run(CONTINUE_SANDBOX_RUN)
        child = resumed.nodes["root/intake/ask_worker/worker"].sandbox
        assert await child.files._read_bytes("sample") == b"after\n"
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_native_nested_history_and_configuration_changes_refuse_resume(binding):
    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(),
    }
    sandboxes = {"worker": {"deferredTools": ["exec_command"]}}
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [[function_call("ask_worker", {"input": "work"}, call_id="delegate")]],
            "worker": [[function_call("exec_command", {"cmd": "touch effect"}, call_id="effect")]],
        },
        sandboxes,
    )
    try:
        await graph.run("work")
        await graph.save_run_decision(graph.pending_run.data["approvals"][0]["id"], True)
        child = graph.groups["root/intake/ask_worker"]
        await child.history.add_items([{"role": "user", "content": "edited history"}])
        with pytest.raises(SandboxSessionError, match="nested agent history changed"):
            await graph.run(CONTINUE_SANDBOX_RUN)
        assert (
            await graph.nodes["root/intake/ask_worker/worker"].sandbox.files._read_bytes("effect")
            is None
        )
    finally:
        await graph.aclose()
    with pytest.raises(SandboxSessionError, match="configuration or owner changed"):
        await build_graph(binding, specs, {}, sandboxes, configuration="changed")


@pytest.mark.asyncio
@pytest.mark.parametrize("same_batch", [False, True])
async def test_nested_skill_limits_and_activation_barrier_survive_parent_resume(
    binding, same_batch
):
    from koder_agent.tools.skill_context import snapshot_skill_restrictions

    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(),
    }
    sandboxes = {
        "worker": {
            "deferredTools": ["exec_command"],
            "skills": {
                "skills": [
                    {
                        "name": "reading",
                        "description": "Read only",
                        "content": "---\nname: reading\ndescription: Read only\nallowed-tools:\n  - read_file\n---\nRead files only.",
                    }
                ]
            },
        }
    }
    get_skill = function_call("get_skill", {"skill_name": "reading"}, call_id="get-skill")
    execute = function_call("exec_command", {"cmd": "touch forbidden"}, call_id="forbidden")
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [
                [function_call("ask_worker", {"input": "load reading"}, call_id="delegate")]
            ],
            "worker": [[get_skill, execute]] if same_batch else [[get_skill], [execute]],
        },
        sandboxes,
    )
    try:
        assert (await graph.run("read")).interruptions
        approval = graph.pending_run.data["approvals"][0]["id"]
        constraints = graph.groups["root/intake/ask_worker"].constraints
        assert constraints["skill_restrictions"]["loaded_skills"] == ["reading"]
        assert bool(constraints["activation_blocks"]) == same_batch
        assert snapshot_skill_restrictions() is None
    finally:
        await graph.aclose()
    resumed, models = await build_graph(
        binding,
        specs,
        {
            "intake": [[assistant_message("done")]],
            "worker": [[assistant_message("blocked")]],
        },
        sandboxes,
    )
    try:
        await resumed.save_run_decision(approval, True)
        await resumed.run(CONTINUE_SANDBOX_RUN)
        child = resumed.nodes["root/intake/ask_worker/worker"].sandbox
        assert await child.files._read_bytes("forbidden") is None
        observed = str(models["root/intake/ask_worker/worker"].last_call.input)
        assert "skill" in observed.lower()
        assert snapshot_skill_restrictions() is None
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_streamed_native_handoff_keeps_events_and_active_agent(binding):
    specs = {"intake": NativeAgentSpec(handoffs=("worker",)), "worker": NativeAgentSpec()}
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [[function_call("transfer_to_worker", {}, call_id="handoff")]],
            "worker": [
                [
                    function_call(
                        "exec_command", {"cmd": "printf streamed > output"}, call_id="write"
                    )
                ],
                [assistant_message("stream complete")],
            ],
        },
        {"worker": {}},
    )
    events = []
    try:
        result = await graph.run("work", on_event=events.append)
        assert result.final_output == "stream complete"
        assert graph.active_agent.name == "root/worker"
        assert any(getattr(event, "type", None) == "agent_updated_stream_event" for event in events)
        assert await graph.nodes["root/worker"].sandbox.files._read_bytes("output") == b"streamed"
    finally:
        await graph.aclose()


@pytest.mark.asyncio
async def test_stream_cancellation_settles_the_model_before_releasing_graph(binding):
    import asyncio

    started, settled = asyncio.Event(), asyncio.Event()

    class WaitingModel(ScriptedModel):
        async def stream_response(self, *args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
                yield None
            finally:
                await asyncio.sleep(0.01)
                settled.set()

    graph, _ = await build_graph(binding, {"intake": NativeAgentSpec()}, {}, {})
    graph.active_agent.model = WaitingModel([])
    task = asyncio.create_task(graph.run("wait", on_event=lambda _: None))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert settled.is_set()
    finally:
        await graph.aclose()


@pytest.mark.asyncio
async def test_native_handoff_preserves_compacted_view_for_ordinary_writer(binding):
    marker = {"type": "compaction", "id": "cmp_native", "encrypted_content": "opaque"}
    specs = {"intake": NativeAgentSpec(handoffs=("writer",)), "writer": NativeAgentSpec()}
    graph, models = await build_graph(
        binding,
        specs,
        {
            "intake": [[marker, function_call("transfer_to_writer", {}, call_id="transfer")]],
            "writer": [[assistant_message("report")]],
        },
        {"intake": {"compaction": True}},
    )
    try:
        assert (await graph.run("OLD_TASK_BEFORE_COMPACTION")).final_output == "report"
        assert "OLD_TASK_BEFORE_COMPACTION" not in str(models["root/writer"].last_call.input)
        assert "opaque" in str(models["root/writer"].last_call.input)
        assert (
            models["root/writer"].last_call.model_settings.extra_args["context_management"][0][
                "type"
            ]
            == "compaction"
        )
        assert "OLD_TASK_BEFORE_COMPACTION" in str(await binding.history.get_items())
    finally:
        await graph.aclose()


@pytest.mark.asyncio
async def test_native_child_memory_records_its_own_interrupted_rollout(binding, monkeypatch):
    from unittest.mock import AsyncMock

    specs = {"intake": NativeAgentSpec(agent_tools={"ask": "worker"}), "worker": NativeAgentSpec()}
    graph, _ = await build_graph(
        binding,
        specs,
        {
            "intake": [[function_call("ask", {"input": "CHILD_MEMORY_TASK"}, call_id="delegate")]],
            "worker": [[function_call("exec_command", {"cmd": "touch blocked"}, call_id="effect")]],
        },
        {"worker": {"deferredTools": ["exec_command"], "memory": {"read": None}}},
    )
    try:
        assert (await graph.run("PARENT_MEMORY_TASK")).interruptions
        runtime = graph.nodes["root/intake/ask/worker"].sandbox
        memory = runtime.memory
        monkeypatch.setattr(memory, "generate", AsyncMock())
        filename = next(iter(memory.pending.values()))
        data = await runtime.files._read_bytes(
            f"{memory.capability.layout.sessions_dir}/{filename}"
        )
        payload = json.loads(data.decode().splitlines()[-1])
        assert payload["terminal_metadata"]["terminal_state"] == "interrupted"
        assert "CHILD_MEMORY_TASK" in str(payload)
        assert "PARENT_MEMORY_TASK" not in str(payload)
        assert payload["interruptions"][0]["call_id"] == "effect"
    finally:
        await graph.aclose()
