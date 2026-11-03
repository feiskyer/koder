"""Transfer a saved output after releasing and rebuilding its native Docker graph."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import importlib.metadata
import json
import sys
import weakref
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock, patch

from docker_native_artifact_checks import _host_files

ROOT = "root/entry"
SOURCE = "root/entry/open_source/source"
TARGET = "root/entry/open_target/target"
PAYLOAD = b"saved-catalog-output"
KEEP = b"target original\n"
TRANSFER_ID = "c" * 32
OWNER_LABEL = "io.koder.workspace-control"


def _definitions(image, label, run_id, run_as):
    from koder_agent.harness.agents.definitions import (
        AgentDefinitionsResult,
        parse_agent_from_json,
    )

    entry = parse_agent_from_json(
        "entry",
        {
            "description": "synthetic archive transfer coordinator",
            "prompt": "Coordinate two independent workspaces.",
            "tools": ["Read", "Write", "Agent(source,target)"],
            "agentTools": {"open_source": "source", "open_target": "target"},
            "sandbox": {"enabled": False},
        },
    )
    agents = [entry]
    for name, filename, content in (
        ("source", "source.txt", PAYLOAD),
        ("target", "keep.txt", KEEP),
    ):
        agents.append(
            parse_agent_from_json(
                name,
                {
                    "description": f"synthetic archive {name}",
                    "prompt": "Use this workspace's files.",
                    "tools": ["Read", "Write"],
                    "sandbox": {
                        "version": 1,
                        "enabled": True,
                        "backend": "docker",
                        "network": {"mode": "disabled", "transport": "host_tools"},
                        "importProject": False,
                        "memory": False,
                        "skills": {"inherit": False},
                        "limits": {"workspaceTtlSeconds": 300},
                        "manifest": {
                            "entries": {filename: {"type": "file", "content": content.decode()}}
                        },
                        "clientOptions": {"image": image, "labels": {label: run_id}},
                        **({"runAs": run_as} if run_as else {}),
                    },
                },
            )
        )
    return AgentDefinitionsResult(agents, agents)


class _Approvals:
    def __init__(self, service, report, persist, *, phase, image, label, run_id):
        from koder_agent.core.queued_input import ApprovalBroker

        self.broker = ApprovalBroker()
        self.broker.activate()
        self.service, self.report, self.persist = service, report, persist
        self.phase, self.image, self.label, self.run_id = phase, image, label, run_id
        self.nodes = {}
        self.output_id = report["catalog_transfer"].get("saved", {}).get("id")

    def subagent_channel(self):
        return self.broker

    async def __call__(self, tool, arguments, decision, *, requester=None):
        from koder_agent.harness.agents.runtime_context import (
            get_bound_agent_service,
            get_runtime_agent_session,
        )
        from koder_agent.harness.execution_context import get_execution_cwd
        from koder_agent.harness.sandbox.control import current_workspace_owner

        owner = current_workspace_owner()
        session, cwd = get_runtime_agent_session(), get_execution_cwd()
        initializing = tool == "run_shell" and arguments == {
            "command": "initialize persistent sandbox"
        }
        operation = arguments.get("operation")
        key = next(key for key in (SOURCE, TARGET) if self.nodes[key].sandbox is owner)
        runtime = self.nodes[key].sandbox
        call = {
            "phase": self.phase,
            "tool": tool,
            "arguments": deepcopy(arguments),
            "node": key,
            "owner_node": owner.node_id,
            "current_identity": asdict(owner.control.identity) if owner.control else None,
            "session_id": getattr(session, "session_id", None),
            "cwd": str(cwd),
            "requester": asdict(requester) if requester is not None else None,
            "approved": False,
        }
        self.report.setdefault("approval_calls", []).append(call)
        self.persist()
        assert owner is runtime and session is runtime.history and cwd == runtime.origin
        assert get_bound_agent_service() is self.service
        assert requester.label == key.rsplit("/", 1)[-1]
        assert requester.agent_id == runtime.history.session_id
        assert requester.owner and requester.generation == self.broker.activation_generation
        assert not requester.background
        if initializing:
            assert key == (SOURCE if self.phase == "capture" else TARGET)
            assert runtime.state.backend == "docker"
            assert runtime.policy.raw["clientOptions"] == {
                "image": self.image,
                "labels": {self.label: self.run_id},
            }
        else:
            assert operation in {"capture", "save", "transfer", "read_saved", "receive"}, tool
            assert tool == f"sandbox_artifact_{operation}"
            assert key == (TARGET if operation == "receive" else SOURCE)
            assert arguments["size"] == len(PAYLOAD)
            assert arguments["sha256"] == hashlib.sha256(PAYLOAD).hexdigest()
            if operation == "capture":
                assert self.phase == "capture" and self.output_id is None
                assert arguments["producer"]["kind"] == "user"
                self.output_id = arguments["id"]
            source_identity = (
                asdict(self.nodes[SOURCE].sandbox.control.identity)
                if self.phase == "capture"
                else self.report["catalog_transfer"]["saved"]["identity"]
            )
            if operation in {"capture", "save", "read_saved"}:
                assert arguments["id"] == self.output_id
                assert arguments["path"] == "source.txt"
                assert arguments["identity"] == source_identity
                if operation == "save":
                    assert Path(arguments["destination"]) == (
                        runtime.data_root / "output-artifacts" / "saved" / self.output_id
                    )
            else:
                target = self.nodes[TARGET].sandbox
                assert arguments["id"] == TRANSFER_ID
                assert arguments["path"] == f"inputs/artifacts/{TRANSFER_ID}/payload"
                assert arguments["identity"] == asdict(target.control.identity)
                assert arguments["source"] == {"id": self.output_id, "identity": source_identity}
                assert arguments["receiver"] == {
                    "node": target.node_id,
                    "purpose": "workspace input",
                }
                assert arguments["backend"] == "docker"
            if self.phase == "transfer" and key == SOURCE:
                assert owner.control is None and owner.workspace is None and owner.files is None
                assert arguments["source_path"] == str(runtime.origin / "source.txt")
        call["approved"] = True
        self.persist()
        return True


class _Allocations:
    """Keep only plain resource receipts after each graph lifetime ends."""

    def __init__(self, report, persist):
        self.report, self.persist = report, persist
        self.watched = {}
        self.items = report.setdefault("native_allocations", [])

    def record(self):
        before = json.dumps(self.items, sort_keys=True)
        for key, runtime in self.watched.items():
            receipts = dict(runtime._allocation_receipts)
            adapters = dict(runtime._allocation_adapters)
            if runtime.control is not None:
                generation = runtime.control.identity.generation
                receipts.setdefault(generation, {})
                adapters[generation] = runtime.backend_control
            for generation, receipt in receipts.items():
                item = next((item for item in self.items if item["generation"] == generation), None)
                if item is None:
                    item = {
                        "node": key,
                        "session_id": runtime.history.session_id,
                        "generation": generation,
                        "data_root": str(runtime.data_root),
                        "container_ids": [],
                        "volume_ids": [],
                    }
                    self.items.append(item)
                resources = dict(receipt.get("resource_ids", {}))
                if (adapter := adapters.get(generation)) is not None:
                    resources.update(adapter.allocation_identity())
                    item["backend_context"] = adapter.allocation_context_hint()
                    item["volume_ids"] = list(adapter.volume_mounts)
                if identifier := resources.get("container_id"):
                    if identifier not in item["container_ids"]:
                        item["container_ids"].append(identifier)
                    if identifier not in self.report["containers"]:
                        self.report["containers"].append(identifier)
                if receipt:
                    item["allocation_receipt"] = deepcopy(receipt)
        if before != json.dumps(self.items, sort_keys=True):
            self.persist()

    async def observe(self, stopping):
        while not stopping.is_set():
            self.record()
            try:
                await asyncio.wait_for(stopping.wait(), timeout=0.02)
            except TimeoutError:
                pass

    def cleanup(self, client, label, run_id):
        import docker

        errors = self.report.setdefault("cleanup_errors", [])
        for item in self.items:
            cleanup = {"node": item["node"], "generation": item["generation"]}
            self.report.setdefault("runtime_cleanup", []).append(cleanup)
            for kind, identifiers in (
                ("container", item["container_ids"]),
                ("volume", item["volume_ids"]),
            ):
                collection = client.containers if kind == "container" else client.volumes
                absent, remaining = [], []
                cleanup[f"{kind}_ids"] = identifiers
                cleanup[f"confirmed_absent_{kind}s"] = absent
                cleanup[f"leftover_{kind}_ids"] = remaining
                for identifier in identifiers:
                    try:
                        resource = collection.get(identifier)
                    except docker.errors.NotFound:
                        absent.append(identifier)
                        continue
                    except docker.errors.APIError as error:
                        errors.append(f"catalog {kind} inspection {identifier}: {error}")
                        continue
                    remaining.append(identifier)
                    labels = resource.labels if kind == "container" else resource.attrs["Labels"]
                    if labels.get(OWNER_LABEL) != item["generation"] or (
                        kind == "container" and labels.get(label) != run_id
                    ):
                        errors.append(f"catalog {kind} ownership mismatch: {identifier}")
                        continue
                    errors.append(f"SDK left catalog {kind}: {identifier}")
                    try:
                        resource.remove(force=True) if kind == "container" else resource.remove()
                        try:
                            collection.get(identifier)
                        except docker.errors.NotFound:
                            absent.append(identifier)
                        else:
                            errors.append(f"catalog {kind} still exists: {identifier}")
                    except docker.errors.APIError as error:
                        errors.append(f"catalog {kind} cleanup {identifier}: {error}")
                self.persist()


def _source_snapshot(source, client, label, run_id, generation):
    return {
        "allocation_files": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((source.data_root / "allocations").glob("*.json"))
        },
        "run_containers": sorted(
            (container.id, container.labels[OWNER_LABEL])
            for container in client.containers.list(
                all=True, filters={"label": f"{label}={run_id}"}
            )
        ),
        "source_containers": sorted(
            container.id
            for container in client.containers.list(
                all=True, filters={"label": [f"{label}={run_id}", f"{OWNER_LABEL}={generation}"]}
            )
        ),
        "source_volumes": sorted(
            volume.name
            for volume in client.volumes.list(filters={"label": f"{OWNER_LABEL}={generation}"})
        ),
    }


async def verify_catalog_artifacts(
    *, base, origin, permissions, image, label, run_id, report, client, persist, run_as=None
):
    from agents.testing import ScriptedModel

    from koder_agent.agentic import agent as factory
    from koder_agent.core.scheduler import AgentScheduler
    from koder_agent.harness.agents.runtime_context import agent_service_scope
    from koder_agent.harness.agents.service import AgentService
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
    from koder_agent.harness.config.schema import RuntimeConfig
    from koder_agent.harness.sandbox.control import Phase
    from koder_agent.harness.sandbox.docker_control import DockerBackendControl
    from koder_agent.mcp import MCPServerSet
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    project = Path(__file__).resolve().parents[1]
    report["runtime"] = {
        "python": sys.executable,
        "versions": {
            name: importlib.metadata.version(name) for name in ("openai-agents", "mcp", "docker")
        },
    }
    report["daemon"] = {"id": client.info()["ID"], "endpoint": client.api.base_url}
    report["source_sha256"] = {
        name: hashlib.sha256((project / name).read_bytes()).hexdigest()
        for name in (
            "scripts/docker_catalog_artifact_checks.py",
            "scripts/docker_workspace_acceptance.py",
            "koder_agent/core/scheduler.py",
            "koder_agent/harness/agents/native_graph.py",
            "koder_agent/harness/commands/interactive.py",
            "koder_agent/harness/commands/sandbox_control.py",
            "koder_agent/harness/sandbox/artifact_catalog.py",
            "koder_agent/harness/sandbox/docker_control.py",
            "koder_agent/harness/sandbox/output_artifacts.py",
        )
    }
    evidence = report["catalog_transfer"] = {"run_as": run_as, "model_turns": 0, "nodes": {}}
    before_host = _host_files(origin)
    allocations = _Allocations(report, persist)
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    session_id = f"catalog-transfer-{run_id}"

    async def phase(action):
        service = AgentService(output_root=base / "catalog-agents", permission_service=permissions)
        approvals = _Approvals(
            service, report, persist, phase=action, image=image, label=label, run_id=run_id
        )
        scheduler = None
        models, released = [], {}
        observer, stopping = None, asyncio.Event()

        def make_model(**_):
            model = ScriptedModel([])
            models.append(model)
            return model

        token = set_tool_permission_context(permissions, approver=approvals)
        try:
            with ExitStack() as stack:
                stack.enter_context(agent_service_scope(service))
                stack.enter_context(
                    patch.object(
                        factory,
                        "load_mcp_servers",
                        AsyncMock(side_effect=lambda **_: MCPServerSet()),
                    )
                )
                stack.enter_context(patch.object(factory, "get_config", lambda: RuntimeConfig()))
                stack.enter_context(
                    patch.object(
                        factory,
                        "get_model_client_snapshot",
                        lambda *_: {
                            "model_name": "gpt-4.1",
                            "native_openai": True,
                            "context_window": 128000,
                            "max_output_tokens": 1024,
                            "api_key": "synthetic",
                            "base_url": "http://127.0.0.1:1/v1",
                        },
                    )
                )
                stack.enter_context(
                    patch.object(factory, "PreflightOpenAIResponsesModel", make_model)
                )
                available = _definitions(image, label, run_id, run_as)
                scheduler = AgentScheduler(
                    session_id=session_id,
                    project_root=origin,
                    agent_definition=available.active_agents[0],
                    permission_service=permissions,
                    approver=approvals,
                    agent_service=service,
                )
                scheduler.agent_definitions = available
                report["status"] = f"building_catalog_graph:{action}"
                persist()
                await scheduler._ensure_agent_initialized()
                graph = scheduler.composition
                assert set(graph.nodes) == {ROOT, SOURCE, TARGET}
                assert graph.nodes[ROOT].sandbox is None and scheduler.sandbox is None
                source, target = graph.nodes[SOURCE].sandbox, graph.nodes[TARGET].sandbox
                assert source.history is not target.history
                assert source.authority_parent is None and target.authority_parent is None
                assert all(
                    node.control is None and node.workspace is None and node.files is None
                    for node in (source, target)
                )
                approvals.nodes = graph.nodes
                allocations.watched.update({SOURCE: source, TARGET: target})
                observer = asyncio.create_task(allocations.observe(stopping))
                key = SOURCE if action == "capture" else TARGET
                runtime = graph.nodes[key].sandbox
                with graph.nodes[key].scope():
                    try:
                        await runtime.prepare()
                    finally:
                        allocations.record()
                    assert isinstance(runtime.backend_control, DockerBackendControl)
                    assert runtime.control.phase == Phase.RUN
                    assert runtime.control_runtime is service.sandbox_runtime
                    container_id = (await runtime.workspace.start()).state.container_id
                    container = client.containers.get(container_id)
                    assert container.labels[label] == run_id
                    assert container.labels[OWNER_LABEL] == runtime.control.identity.generation
                    assert container.image.id == report["image_id"]
                    assert container.attrs["HostConfig"]["NetworkMode"] == "none"
                    for name in runtime.backend_control.volume_mounts:
                        assert client.volumes.get(name).attrs["Labels"][OWNER_LABEL] == (
                            runtime.control.identity.generation
                        )
                    assert (runtime.run_as.name if runtime.run_as is not None else None) == run_as
                    evidence["nodes"][key] = {
                        "identity": asdict(runtime.control.identity),
                        "data_root": str(runtime.data_root),
                        "container_id": container_id,
                        "volume_ids": list(runtime.backend_control.volume_mounts),
                        "run_as": runtime.run_as.name if runtime.run_as is not None else None,
                    }
                    persist()
                if action == "capture":
                    result = await handler._execute_sandbox(
                        scheduler, ["node", SOURCE, "artifacts", "capture", "source.txt", "--save"]
                    )
                    (saved,) = source.files.content.outputs
                    assert saved["id"] in result and saved["save_status"] == "saved", result
                    saved_path = source.data_root / "output-artifacts" / "saved" / saved["id"]
                    assert saved_path.read_bytes() == PAYLOAD
                    assert saved_path.is_relative_to(Path.home().resolve())
                    evidence.update(saved=deepcopy(saved), saved_path=str(saved_path))
                    released = {
                        "source_runtime": weakref.ref(source),
                        "source_control": weakref.ref(source.control),
                        "source_backend": weakref.ref(source.backend_control),
                        "control_runtime": weakref.ref(source.control_runtime),
                    }
                    assert (
                        target.control is None and target.workspace is None and target.files is None
                    )
                    report["checks"].append(
                        "production CLI captured and saved source bytes; target stayed unprepared"
                    )
                else:
                    saved = evidence["saved"]
                    assert str(source.data_root) == evidence["nodes"][SOURCE]["data_root"]
                    assert saved["identity"]["session_id"] == source.history.session_id
                    assert saved["identity"]["node_id"] == source.node_id
                    assert target.control.identity.generation != saved["identity"]["generation"]
                    before = _source_snapshot(
                        source, client, label, run_id, saved["identity"]["generation"]
                    )
                    assert not before["source_containers"] and not before["source_volumes"]
                    assert set(before["allocation_files"]) == {
                        saved["identity"]["generation"] + ".json"
                    }
                    before_budget = deepcopy(target.prepared.input_budget.summary())
                    command = [
                        "node",
                        SOURCE,
                        "artifacts",
                        "--generation",
                        saved["identity"]["generation"],
                        "transfer",
                        saved["id"],
                        "--to",
                        TARGET,
                        "--transfer-id",
                        TRANSFER_ID,
                    ]
                    evidence.update(
                        command="/sandbox " + " ".join(command),
                        source_before=before,
                        target_budget_before=before_budget,
                    )
                    persist()
                    forbidden_prepare = AsyncMock(
                        side_effect=AssertionError("archive source prepare was called")
                    )
                    with patch.object(source, "prepare", forbidden_prepare):
                        try:
                            result = await handler._execute_sandbox(scheduler, command)
                        finally:
                            allocations.record()
                            evidence["source_after"] = _source_snapshot(
                                source, client, label, run_id, saved["identity"]["generation"]
                            )
                            evidence["source_prepare_calls"] = forbidden_prepare.await_count
                            persist()
                        assert "status: complete" in result, result
                        (receipt,) = deepcopy(target.files.content.output_imports)
                        assert receipt["source"] == {
                            "id": saved["id"],
                            "identity": saved["identity"],
                        }
                        assert receipt["identity"] == asdict(target.control.identity)
                        with graph.nodes[TARGET].scope():
                            assert await target.files._read_bytes(receipt["path"]) == PAYLOAD
                            assert await target.files._read_bytes("keep.txt") == KEEP
                        read = next(
                            tool
                            for tool in graph.nodes[TARGET].agent.tools
                            if tool.name == "read_file"
                        )
                        tool_output = await read.on_invoke_tool(
                            None, json.dumps({"path": receipt["path"]})
                        )
                        assert tool_output == f"     1|{PAYLOAD.decode()}", tool_output
                        after_budget = deepcopy(target.prepared.input_budget.summary())
                        assert after_budget == {
                            **before_budget,
                            "bytes": before_budget["bytes"] + len(PAYLOAD),
                            "files": before_budget["files"] + 1,
                            "entries": before_budget["entries"] + 2,
                            "staging_bytes": before_budget["staging_bytes"] + len(PAYLOAD),
                        }
                        assert await handler._execute_sandbox(scheduler, command) == result
                        forbidden_prepare.assert_not_awaited()
                    after = _source_snapshot(
                        source, client, label, run_id, saved["identity"]["generation"]
                    )
                    assert after == before
                    assert (
                        source.control is None and source.workspace is None and source.files is None
                    )
                    assert source.backend_control is None
                    assert target.files.content.output_imports == [receipt]
                    assert target.prepared.input_budget.summary() == after_budget
                    state = json.loads((target.data_root / "state.json").read_text())
                    assert state["content"]["output_imports"] == [receipt]
                    assert state["input_summary"] == after_budget
                    assert Path(evidence["saved_path"]).read_bytes() == PAYLOAD
                    evidence.update(
                        transfer=receipt,
                        target_tool_read={"path": receipt["path"], "output": tool_output},
                        source_after=after,
                        target_budget_after=after_budget,
                        source_prepare_calls=forbidden_prepare.await_count,
                    )
                    report["checks"].append(
                        "rebuilt sibling graph transferred archived source without compute, under both native approvals; real target facade read exact bytes and transfer ID charged once"
                    )
                assert _host_files(origin) == before_host
                assert len(models) == 3 and all(model.last_call is None for model in models)
                persist()
        finally:
            allocations.record()
            for name, close in (
                ("scheduler", scheduler.cleanup if scheduler is not None else None),
                ("agent service", service.aclose),
            ):
                if close is not None:
                    try:
                        await close()
                    except BaseException as error:
                        report.setdefault("cleanup_errors", []).append(
                            f"{action} {name}: {type(error).__name__}: {error}"
                        )
                    finally:
                        allocations.record()
            stopping.set()
            if observer is not None:
                await observer
            allocations.watched.clear()
            approvals.nodes = {}
            models.clear()
            reset_tool_permission_context(token)
            persist()
        return released

    try:
        released = await phase("capture")
        await asyncio.sleep(0)
        gc.collect()
        evidence["old_objects_released"] = {
            name: reference() is None for name, reference in released.items()
        }
        assert all(evidence["old_objects_released"].values()), evidence["old_objects_released"]
        assert Path(evidence["saved_path"]).read_bytes() == PAYLOAD
        report["checks"].append(
            "closed scheduler/service and garbage-collected original source runtime, backend and controls while preserving saved bytes"
        )
        persist()
        await phase("transfer")
        assert len(allocations.items) == 2
        assert {item["node"] for item in allocations.items} == {SOURCE, TARGET}
        operations = {
            call["tool"]
            for call in report["approval_calls"]
            if call["tool"].startswith("sandbox_artifact_")
        }
        assert operations == {
            f"sandbox_artifact_{name}"
            for name in ("capture", "save", "transfer", "read_saved", "receive")
        }
        assert _host_files(origin) == before_host
        report["status"] = "catalog_transfer_verified"
    finally:
        allocations.cleanup(client, label, run_id)
        persist()
    assert not report["cleanup_errors"], report["cleanup_errors"]
    report["checks"].append(
        "only one source generation and one target generation allocated; recorded containers and volumes confirmed absent; host project unchanged"
    )
