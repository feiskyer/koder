from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents import Agent
from agents.testing import ScriptedModel

from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.authority import (
    constrain_plan,
    credential_grants,
    intersect_native_hosts,
)
from koder_agent.harness.sandbox.composition import (
    NativeAgentGraph,
    NativeAgentNode,
    NativeAgentSpec,
)
from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    Phase,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, RequestIntent
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    binding,
    loopback,
    network,
    upstream,
)
from tests.harness.sandbox.test_egress import (
    tls_contexts as tls_contexts,
)


def plan(name, **config):
    return ExecutionPlan(
        "test", name, parse_sandbox_config({"version": 1, "enabled": True, **config}), "ForcedProxy"
    )


def test_native_host_intersection_uses_each_ancestor_phase():
    from dataclasses import replace

    child = replace(
        plan(
            "child",
            network={"transport": "native", "mode": "enabled", "setup": {"mode": "enabled"}},
        ),
        backend="blaxel",
        network_path="NativeRestricted",
    )
    parent = replace(
        plan(
            "parent",
            network={
                "transport": "native",
                "mode": "restricted",
                "allowedHosts": ["run.test"],
                "setup": {
                    "mode": "restricted",
                    "allowedHosts": ["setup.test", "blocked.test"],
                    "deniedHosts": ["blocked.test"],
                },
            },
        ),
        backend="blaxel",
        network_path="NativeRestricted",
    )
    bounded = constrain_plan(child, bounds=(parent,))
    setup = intersect_native_hosts(bounded, "setup")
    assert setup.allowed_hosts == ("blocked.test", "setup.test")
    assert setup.denied_hosts == ("blocked.test",)
    assert intersect_native_hosts(bounded, "run").allowed_hosts == ("run.test",)


async def done(*args):
    pass


@asynccontextmanager
async def controls(tmp_path):
    owned = []

    async def create(name, definition, parent=None, *, ready=True):
        audit = EventLog(tmp_path / f"{name}.sqlite")
        stops = []

        async def terminate():
            stops.append(name)
            return StopResult("confirmed-deleted", name)

        owner = WorkspaceControl(
            WorkspaceIdentity("runtime", "session", name, name + "-generation"),
            definition,
            parent=parent,
            audit=audit,
            persist=done,
            terminate=terminate,
        )
        owner.test_stops = stops
        owned.append(owner)
        if ready:
            await owner.begin_start()
            await owner.enter_setup()
            await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
        return owner

    try:
        yield create
    finally:
        for owner in reversed(owned):
            await owner.aclose()
            await owner.audit.aclose()


def test_limits_credentials_and_complete_coverage_only_narrow():
    parent = plan(
        "parent",
        network={"toolCoverage": "complete"},
        credentials={"bindings": [binding()]},
        limits={
            "maxCommandTimeoutSeconds": 60,
            "commandTimeoutSeconds": 30,
            "workspaceTtlSeconds": 300,
            "resources": {"cpu": 0.5, "memoryMiB": 128, "pids": 32},
            "inputs": {
                "maxBytes": 12,
                "maxFileBytes": 5,
                "maxEntries": 9,
                "stagingBytes": 7,
                "timeoutSeconds": 15,
            },
        },
    )
    child = plan(
        "child",
        credentials={
            "bindings": [
                {
                    **binding(body=True),
                    "phases": ["setup", "run"],
                    "allowedHosts": ["api.test", "other.test"],
                }
            ]
        },
        limits={"resources": {"cpu": 2, "memoryMiB": 1024, "pids": 256}},
    )
    effective = constrain_plan(child, bounds=(parent,))
    assert effective.config.limits.command_timeout_seconds == 30
    assert effective.config.limits.max_command_timeout_seconds == 60
    assert effective.config.limits.workspace_ttl_seconds == 300
    assert effective.config.limits.resources.cpu == 0.5
    assert effective.config.limits.resources.memory_mib == 128
    assert effective.config.limits.resources.pids == 32
    assert effective.config.limits.inputs == parent.config.limits.inputs
    assert effective.config.network.tool_coverage == "complete"
    assert effective.config.credentials[0].allowed_hosts == ("api.test",)
    assert effective.config.credentials[0].phases == ("run",)
    assert effective.config.credentials[0].inject_body is False
    with pytest.raises(ValueError, match="not delegated"):
        constrain_plan(
            plan(
                "bad",
                credentials={
                    "bindings": [{**binding(), "source": {"secretRef": "vault://another/key"}}]
                },
            ),
            bounds=(parent,),
        )


def test_credential_phase_and_host_correlation_is_not_flattened():
    first = {
        **binding(kind="host_auth"),
        "id": "setup-a",
        "allowedHosts": ["a.test"],
        "phases": ["setup"],
    }
    second = {
        **binding(kind="host_auth"),
        "id": "run-b",
        "allowedHosts": ["b.test"],
        "phases": ["run"],
    }
    parent = plan("parent", credentials={"bindings": [first, second]})
    child = plan(
        "child",
        credentials={
            "bindings": [
                {
                    **binding(kind="host_auth"),
                    "allowedHosts": ["a.test", "b.test"],
                    "phases": ["setup", "run"],
                }
            ]
        },
    )
    effective = constrain_plan(child, bounds=(parent,))
    assert credential_grants(
        effective.config.credentials[0], effective.authority_bounds
    ) == frozenset({("setup", "a.test", "auth"), ("run", "b.test", "auth")})


@pytest.mark.asyncio
async def test_request_obeys_parent_paths_methods_query_and_response_cap(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0], response_body=b"four") as (port, seen):
        async with controls(tmp_path) as create:
            parent = await create(
                "parent",
                plan(
                    "parent",
                    network=network(
                        port,
                        methods=["GET"],
                        pathPrefixes=["/allowed"],
                        queryKeys=["page"],
                        maxResponseBytes=3,
                    ),
                ),
            )
            child = await create("child", plan("child", network=network(port)), parent)
            from koder_agent.harness.commands.sandbox_control import network_summary
            from koder_agent.harness.sandbox.policy import SandboxPolicy

            summary = network_summary(
                SimpleNamespace(
                    policy=SandboxPolicy.from_config(
                        {
                            "version": 1,
                            "enabled": True,
                            "network": network(port),
                        }
                    ),
                    control=child,
                )
            )
            assert "every layer below must allow" in summary
            assert "Inherited layer 1" in summary
            assert "methods=GET paths=/allowed query_keys=page" in summary
            assert "max_response_bytes=3" in summary
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            for method, path in (
                ("POST", "/allowed"),
                ("GET", "/other"),
                ("GET", "/allowed?secret=value"),
            ):
                with pytest.raises(EgressDeniedError, match="rule_mismatch"):
                    await gate.send(child, RequestIntent(method, f"https://api.test:{port}{path}"))
            with pytest.raises(EgressDeniedError, match="response_too_large"):
                await gate.send(
                    child, RequestIntent("GET", f"https://api.test:{port}/allowed?page=1")
                )
            assert len(seen) == 1
            await gate.aclose()


@pytest.mark.asyncio
async def test_dns_address_must_satisfy_each_ancestor_cidr(tmp_path, tls_contexts):
    async with controls(tmp_path) as create:
        grandparent = await create("grand", plan("grand", network=network(443)))
        parent = await create(
            "parent",
            plan("parent", network=network(443, allowedNetworks=["127.0.0.0/8"])),
            grandparent,
        )
        child = await create(
            "child", plan("child", network=network(443, allowedNetworks=["127.0.0.0/8"])), parent
        )

        async def broad_address(*args):
            return ("127.0.0.2",)

        gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=broad_address)
        with pytest.raises(EgressDeniedError, match="address_not_allowed"):
            await gate.send(child, RequestIntent("GET", "https://api.test/"))
        await gate.aclose()


@pytest.mark.asyncio
async def test_child_setup_uses_conjunction_of_declared_setup_policies(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with controls(tmp_path) as create:
            parent = await create(
                "parent",
                plan(
                    "parent",
                    network={"setup": network(port, methods=["GET"], pathPrefixes=["/install"])},
                ),
            )
            child = await create(
                "child", plan("child", network={"setup": network(port)}), parent, ready=False
            )
            await child.begin_start()
            await child.enter_setup()
            assert parent.phase == Phase.RUN and child.phase == Phase.SETUP
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            assert (
                await gate.send(child, RequestIntent("GET", f"https://api.test:{port}/install"))
            ).status == 200
            with pytest.raises(EgressDeniedError, match="rule_mismatch"):
                await gate.send(child, RequestIntent("POST", f"https://api.test:{port}/install"))
            await child.seal_setup(cleanup_processes=done, apply_run_policy=done)
            with pytest.raises(EgressDeniedError, match="network_disabled"):
                await gate.send(child, RequestIntent("GET", f"https://api.test:{port}/install"))
            assert len(seen) == 1
            await gate.aclose()


@pytest.mark.asyncio
async def test_parent_epoch_change_during_dns_revokes_nested_request_and_old_proxy(
    tmp_path, tls_contexts
):
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed(*args):
        started.set()
        await release.wait()
        return ("127.0.0.1",)

    async with controls(tmp_path) as create:
        root = await create("root", plan("root", network=network(443)))
        parent = await create("parent", plan("parent", network=network(443)), root)
        child = await create("child", plan("child", network=network(443)), parent)
        gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=delayed)
        access = await gate.prepare_phase_access(child)
        task = asyncio.create_task(gate.send(child, RequestIntent("GET", "https://api.test/")))
        await started.wait()
        await root.lock_network("user")
        await root.clear_lock("user")
        release.set()
        with pytest.raises((ControlDeniedError, EgressDeniedError)):
            await task
        with pytest.raises(EgressDeniedError):
            gate.authorize_proxy(access.proxy_authorization)
        assert child.lock_reasons == {"ancestor_revoked"}
        await gate.aclose()


@pytest.mark.asyncio
async def test_parent_stop_terminates_nested_children_but_not_sibling_root(tmp_path):
    async with controls(tmp_path) as create:
        root = await create("root", plan("root"))
        child = await create("child", plan("child"), root)
        grand = await create("grand", plan("grand"), child)
        sibling = await create("sibling", plan("sibling"))
        await root.emergency_stop()
        assert root.test_stops == ["root"]
        assert child.test_stops == ["child"]
        assert grand.test_stops == ["grand"]
        assert sibling.test_stops == []
        sibling.require_model()


@pytest.mark.asyncio
async def test_handoff_back_to_anchor_narrows_without_parent_cycle(tmp_path, tls_contexts):
    async with controls(tmp_path) as create:
        anchor = await create("anchor", plan("anchor", network=network(443)))
        source = await create(
            "source", plan("source", network=network(443, methods=["GET"])), anchor
        )
        gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
        old = await gate.prepare_phase_access(anchor)
        captured = source.capture()
        order = []

        async def quiesce():
            order.append("quiesce")
            assert not anchor.model_allowed
            with pytest.raises(EgressDeniedError):
                gate.authorize_proxy(old.proxy_authorization)

        async def apply(new_plan):
            order.append("limits")

        async def restart():
            order.append("consumers")
            await gate.prepare_phase_access(anchor)

        await anchor.rebind_authority(
            constrain_plan(anchor.plan, bounds=(source.plan,)),
            quiesce=quiesce,
            apply_limits=apply,
            start_consumers=restart,
            validate_source=lambda: source.recheck_handoff_source(captured, anchor),
        )
        assert order == ["quiesce", "limits", "consumers"]
        assert anchor.parent is None and source.parent is anchor
        anchor.require_model()
        with pytest.raises(ControlDeniedError):
            source.capture()
        with pytest.raises(EgressDeniedError, match="rule_mismatch"):
            await gate.send(anchor, RequestIntent("POST", "https://api.test/"))
        await gate.aclose()


@pytest.mark.asyncio
async def test_rebind_failure_keeps_model_and_old_consumers_closed(tmp_path):
    async with controls(tmp_path) as create:
        source = await create("source", plan("source"))
        target = await create("target", plan("target", network={"mode": "enabled"}))
        captured = source.capture()

        async def fail(*args):
            raise OSError("synthetic backend failure")

        with pytest.raises(OSError):
            await target.rebind_authority(
                constrain_plan(target.plan, bounds=(source.plan,)),
                quiesce=done,
                apply_limits=fail,
                start_consumers=done,
                validate_source=lambda: source.recheck_handoff_source(captured, target),
            )
        assert target.phase == Phase.LOCKED
        assert "authority_rebind_unconfirmed" in target.lock_reasons


@pytest.mark.asyncio
async def test_rebound_control_restores_with_recompiled_source_bounds(tmp_path):
    async with controls(tmp_path) as create:
        original = plan("anchor", network=network(443))
        anchor = await create("anchor", original)
        source = await create(
            "source", plan("source", network=network(443, methods=["GET"])), anchor
        )
        captured = source.capture()
        narrowed = constrain_plan(anchor.plan, bounds=(source.plan,))
        await anchor.rebind_authority(
            narrowed,
            quiesce=done,
            apply_limits=done,
            start_consumers=done,
            validate_source=lambda: source.recheck_handoff_source(captured, anchor),
        )
        await anchor.finish_close(StopResult("confirmed-deleted", "test"))
        saved = anchor.serialize()
        audit = EventLog(tmp_path / "restored.sqlite")
        restored = WorkspaceControl(
            WorkspaceIdentity("runtime-new", "session", "anchor", "new-generation"),
            constrain_plan(original, bounds=(source.plan,)),
            audit=audit,
            persist=done,
            terminate=lambda: asyncio.sleep(0, result=StopResult("confirmed-deleted", "test")),
        )
        try:
            await restored.begin_start(recovery=saved)
            assert restored.phase == Phase.STARTING
        finally:
            await restored.aclose()
            await audit.aclose()


@pytest.mark.asyncio
async def test_rebind_reopens_model_only_after_required_mcp_is_reinitialized(tmp_path):
    async with controls(tmp_path) as create:
        source = await create("source", plan("source"))
        target_plan = plan("target", network={"mode": "enabled"})
        from dataclasses import replace

        target = await create("target", replace(target_plan, required_mcp=("required",)))
        await target.mark_mcp_ready("required")
        captured = source.capture()

        async def restart():
            target.capture()
            assert not target.model_allowed
            await target.mark_mcp_ready("required")

        await target.rebind_authority(
            constrain_plan(target.plan, bounds=(source.plan,)),
            quiesce=done,
            apply_limits=done,
            start_consumers=restart,
            validate_source=lambda: source.recheck_handoff_source(captured, target),
        )
        target.require_model()


def test_root_handoff_bounds_are_recompiled_from_trusted_definitions_before_mcp(
    tmp_path, monkeypatch
):
    from unittest.mock import Mock

    from koder_agent.harness.agents.definitions import AgentDefinition
    from koder_agent.harness.agents.native_graph import prepare_root_authority
    from koder_agent.harness.sandbox.policy import SandboxPolicy
    from koder_agent.harness.sandbox.profile import native_graph_directory

    home, origin = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    (origin / ".koder").mkdir(parents=True)
    (origin / ".git").mkdir()
    monkeypatch.setenv("HOME", str(home))
    configuration = {
        "version": 1,
        "enabled": True,
        "backend": "docker",
        "network": {"mode": "enabled"},
    }
    (origin / ".koder/settings.json").write_text(json.dumps({"sandbox": configuration}))
    definition = AgentDefinition(
        agent_type="a",
        when_to_use="fixture",
        system_prompt="fixture",
        source="user",
        handoffs=["b"],
    )
    child = AgentDefinition(
        agent_type="b",
        when_to_use="fixture",
        system_prompt="fixture",
        source="user",
        sandbox={"network": {"mode": "disabled"}, "mode": "read-only", "denyRead": ["private.txt"]},
        tools=["Read"],
    )
    definitions = SimpleNamespace(active_agents=[definition, child], denied_names=set())
    history = SimpleNamespace(session_id="fixture")
    reference = native_graph_directory(origin, history.session_id)
    reference.mkdir(parents=True)
    (reference / "source.json").write_text(json.dumps({"graph_id": "a" * 32}))
    data = reference / ("a" * 32)
    data.mkdir()
    state = {"groups": {"root": {"authority_sources": {"a": ["root/b"]}}}}
    (data / "state.json").write_text(json.dumps(state))
    sandbox = SimpleNamespace(
        policy=SandboxPolicy.from_config(configuration),
        authority_parent=None,
        bind_authority=Mock(),
    )
    prepare_root_authority(
        definition=definition,
        sandbox=sandbox,
        origin=origin,
        settings_origin=origin,
        history=history,
        definitions=definitions,
    )
    arguments = sandbox.bind_authority.call_args.kwargs
    assert arguments["source_keys"] == ["root/b"]
    assert arguments["bounds"][0].config.network.run.mode == "disabled"
    restored_base = arguments["bounds"][0].base_policy
    assert restored_base.mode == "read-only"
    assert restored_base.deny_read == ("private.txt",)
    assert "read_file" in restored_base.allowed_tools
    assert "run_shell" not in restored_base.allowed_tools
    sandbox.bind_authority.reset_mock()
    state["groups"]["root"]["authority_sources"]["a"] = ["root/unknown"]
    (data / "state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="outside"):
        prepare_root_authority(
            definition=definition,
            sandbox=sandbox,
            origin=origin,
            settings_origin=origin,
            history=history,
            definitions=definitions,
        )
    sandbox.bind_authority.assert_not_called()


@pytest.mark.asyncio
async def test_group_parent_is_actual_invoker_and_handoff_nodes_share_anchor(tmp_path):
    from agents import SQLiteSession

    from koder_agent.tools.file_state import ReadFileState

    history = SQLiteSession("graph", db_path=str(tmp_path / "history.sqlite"))
    history.file_read_state = ReadFileState()
    received = {}

    async def factory(profile, key, view, *, authority_parent=None, authority_sources=()):
        runtime = SimpleNamespace(
            key=key, compaction=SimpleNamespace(enabled=False), aclose=AsyncMock()
        )
        received[key] = (runtime, authority_parent, authority_sources)
        return NativeAgentNode(Agent(name=profile, model=ScriptedModel([])), runtime)

    specs = {
        "a": NativeAgentSpec(handoffs=("b", "c")),
        "b": NativeAgentSpec(handoffs=("a", "c"), agent_tools={"ask": "d"}),
        "c": NativeAgentSpec(),
        "d": NativeAgentSpec(handoffs=("e",)),
        "e": NativeAgentSpec(agent_tools={"deep": "f"}),
        "f": NativeAgentSpec(),
    }
    graph = await NativeAgentGraph.create(
        root="a",
        specs=specs,
        history=history,
        data_root=tmp_path / "graph",
        factory=factory,
        configuration_digest="fixture",
    )
    try:
        assert received["root/b"][1] is received["root/a"][0]
        assert received["root/c"][1] is received["root/a"][0]
        assert received["root/b/ask/d"][1] is received["root/b"][0]
        assert received["root/b/ask/e"][1] is received["root/b/ask/d"][0]
        assert received["root/b/ask/e/deep/f"][1] is received["root/b/ask/e"][0]
    finally:
        await graph.aclose()
        history.close()


@pytest.mark.asyncio
async def test_native_close_finishes_descendants_before_revoking_parent(tmp_path):
    from agents import SQLiteSession

    from koder_agent.tools.file_state import ReadFileState

    history = SQLiteSession("closing-graph", db_path=str(tmp_path / "close.sqlite"))
    history.file_read_state = ReadFileState()
    closed = []

    async def factory(profile, key, view, *, authority_parent=None):
        async def close():
            if authority_parent is not None:
                assert authority_parent.key not in closed
            closed.append(key)

        runtime = SimpleNamespace(
            key=key,
            authority_parent=authority_parent,
            compaction=SimpleNamespace(enabled=False),
            aclose=close,
        )
        return NativeAgentNode(Agent(name=profile, model=ScriptedModel([])), runtime)

    graph = await NativeAgentGraph.create(
        root="a",
        specs={
            "a": NativeAgentSpec(handoffs=("b", "c")),
            "b": NativeAgentSpec(agent_tools={"deep": "d"}),
            "c": NativeAgentSpec(),
            "d": NativeAgentSpec(),
        },
        history=history,
        data_root=tmp_path / "graph",
        factory=factory,
        configuration_digest="closing-graph",
    )
    try:
        await graph.aclose()
        assert closed == ["root/b/deep/d", "root/b", "root/c", "root/a"]
    finally:
        history.close()
