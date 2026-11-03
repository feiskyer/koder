"""Exercise artifact CLI transfers through a production native graph and Docker."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import sys
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock, patch

SOURCE = "root/source"
TARGET = "root/source/send_to_target/target"
PAYLOAD = b"synthetic-native-output"
KEEP = b"target original\n"
TRANSFER_ID = "a" * 32
DENIED_ID = "b" * 32


def _definitions(image, label, run_id, run_as):
    from koder_agent.harness.agents.definitions import (
        AgentDefinitionsResult,
        parse_agent_from_json,
    )

    def sandbox(filename, content):
        return {
            "version": 1,
            "enabled": True,
            "backend": "docker",
            "network": {"mode": "disabled", "transport": "host_tools"},
            "importProject": False,
            "memory": False,
            "skills": {"inherit": False},
            "limits": {"workspaceTtlSeconds": 300},
            "manifest": {"entries": {filename: {"type": "file", "content": content}}},
            "clientOptions": {"image": image, "labels": {label: run_id}},
            **({"runAs": run_as} if run_as else {}),
        }

    source = parse_agent_from_json(
        "source",
        {
            "description": "synthetic native artifact source",
            "prompt": "Use the managed output artifact CLI.",
            "tools": ["Read", "Write", "Agent(target)"],
            "sandbox": sandbox("source.txt", PAYLOAD.decode()),
            "agentTools": {"send_to_target": "target"},
        },
    )
    target = parse_agent_from_json(
        "target",
        {
            "description": "synthetic native artifact receiver",
            "prompt": "Keep received inputs in this workspace.",
            "tools": ["Read", "Write"],
            "sandbox": sandbox("keep.txt", KEEP.decode()),
        },
    )
    return AgentDefinitionsResult([source, target], [source, target])


def _host_files(origin):
    return {
        str(path.relative_to(origin)): path.read_bytes()
        for path in origin.rglob("*")
        if path.is_file()
    }


class _Approvals:
    """Parent consent for only this fixture's exact content and receiver."""

    def __init__(self, service, report, persist, *, image, label, run_id):
        from koder_agent.core.queued_input import ApprovalBroker

        self.broker = ApprovalBroker()
        self.broker.activate()
        self.service, self.report, self.persist = service, report, persist
        self.image, self.label, self.run_id = image, label, run_id
        self.nodes = {}
        self.output_id = None
        self.calls = report.setdefault("approval_calls", [])

    def subagent_channel(self):
        return self.broker

    async def __call__(self, tool, arguments, decision, *, requester=None):
        from koder_agent.harness.agents.runtime_context import (
            get_bound_agent_service,
            get_runtime_agent_session,
        )
        from koder_agent.harness.execution_context import get_execution_cwd
        from koder_agent.harness.sandbox.control import current_workspace_owner

        owner, session, cwd = (
            current_workspace_owner(),
            get_runtime_agent_session(),
            get_execution_cwd(),
        )
        initializing = tool == "run_shell" and arguments == {
            "command": "initialize persistent sandbox"
        }
        operation = arguments.get("operation")
        if initializing:
            key = next(key for key, node in self.nodes.items() if node.sandbox is owner)
        else:
            assert operation in {"capture", "save", "transfer", "receive", "read_saved"}, tool
            assert tool == f"sandbox_artifact_{operation}", tool
            key = TARGET if operation == "receive" else SOURCE
        source, target = self.nodes[SOURCE].sandbox, self.nodes[TARGET].sandbox
        child = key == TARGET
        runtime = self.nodes[key].sandbox
        call = {
            "tool": tool,
            "arguments": deepcopy(arguments),
            "node": key,
            "owner_node": getattr(owner, "node_id", None),
            "owner_generation": owner.control.identity.generation if owner else None,
            "session_id": getattr(session, "session_id", None),
            "cwd": str(cwd),
            "requester": asdict(requester) if requester is not None else None,
            "approved": False,
        }
        self.calls.append(call)
        self.persist()
        assert owner is runtime and session is runtime.history and cwd == runtime.origin
        assert get_bound_agent_service() is self.service
        if child:
            assert requester.label == "target"
            assert requester.agent_id == runtime.history.session_id
            assert requester.owner and requester.generation == self.broker.activation_generation
            assert not requester.background
        else:
            assert requester is None
        if initializing:
            assert runtime.state.backend == "docker"
            options = runtime.policy.raw["clientOptions"]
            assert options["image"] == self.image
            assert options["labels"] == {self.label: self.run_id}
            call["approved"] = True
            self.persist()
            return True
        assert arguments["size"] == len(PAYLOAD)
        assert arguments["sha256"] == hashlib.sha256(PAYLOAD).hexdigest()
        if operation == "capture":
            assert self.output_id is None
            assert arguments["producer"]["kind"] == "user"
            self.output_id = arguments["id"]
        if operation in {"capture", "save", "read_saved"}:
            assert arguments["id"] == self.output_id
            assert arguments["path"] == "source.txt"
            assert arguments["identity"] == asdict(source.control.identity)
            if operation == "save":
                assert Path(arguments["destination"]) == (
                    source.data_root / "output-artifacts" / "saved" / self.output_id
                )
        else:
            assert arguments["id"] in {TRANSFER_ID, DENIED_ID}
            assert arguments["path"] == f"inputs/artifacts/{arguments['id']}/payload"
            assert arguments["identity"] == asdict(target.control.identity)
            assert arguments["source"] == {
                "id": self.output_id,
                "identity": asdict(source.control.identity),
            }
            assert arguments["receiver"] == {"node": target.node_id, "purpose": "workspace input"}
            assert arguments["backend"] == "docker"
        call["approved"] = True
        self.persist()
        return True


async def verify_native_artifacts(
    *, base, origin, permissions, image, label, run_id, report, client, persist, run_as=None
):
    """Own the scheduler/service lifetime; never replace native scopes or backends."""
    import docker
    from agents.testing import ScriptedModel

    from koder_agent.agentic import agent as factory
    from koder_agent.core.scheduler import AgentScheduler
    from koder_agent.harness.agents.runtime_context import agent_service_scope
    from koder_agent.harness.agents.service import AgentService
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
    from koder_agent.harness.config.schema import RuntimeConfig
    from koder_agent.harness.sandbox.control import Phase
    from koder_agent.mcp import MCPServerSet
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    project = Path(__file__).resolve().parents[1]
    report["runtime"] = {
        "python": sys.executable,
        "argv": sys.argv,
        "versions": {
            name: importlib.metadata.version(name) for name in ("openai-agents", "mcp", "docker")
        },
    }
    report["daemon"] = {"id": client.info()["ID"], "endpoint": client.api.base_url}
    report["source_sha256"] = {
        name: hashlib.sha256((project / name).read_bytes()).hexdigest()
        for name in (
            "scripts/docker_native_artifact_checks.py",
            "scripts/docker_workspace_acceptance.py",
            "koder_agent/core/scheduler.py",
            "koder_agent/harness/agents/native_graph.py",
            "koder_agent/harness/commands/interactive.py",
            "koder_agent/harness/sandbox/sdk_binding.py",
            "koder_agent/harness/sandbox/authority.py",
            "koder_agent/harness/sandbox/docker_control.py",
            "koder_agent/harness/sandbox/output_artifacts.py",
        )
    }
    report["native_artifacts"] = {"run_as": run_as, "nodes": {}, "model_turns": 0}
    report["status"] = "initializing_native_graph"
    before_host = _host_files(origin)
    service = AgentService(output_root=base / "native-agents", permission_service=permissions)
    control_runtime = service.sandbox_runtime
    approvals = _Approvals(service, report, persist, image=image, label=label, run_id=run_id)
    scheduler = None
    watched = {}
    allocations = report.setdefault("native_allocations", [])
    observed = {}
    observer = None
    stopping = asyncio.Event()
    models = []

    def make_model(**_):
        model = ScriptedModel([])
        models.append(model)
        return model

    def record_allocations():
        before = json.dumps(allocations, sort_keys=True)
        for key, runtime in watched.items():
            receipts = dict(runtime._allocation_receipts)
            adapters = dict(runtime._allocation_adapters)
            if runtime.control is not None:
                generation = runtime.control.identity.generation
                receipts.setdefault(generation, {})
                if runtime.backend_control is not None:
                    adapters[generation] = runtime.backend_control
            for generation, receipt in receipts.items():
                if generation not in observed:
                    item = {
                        "node": key,
                        "session_id": runtime.history.session_id,
                        "generation": generation,
                        "data_root": str(runtime.data_root),
                        "container_ids": [],
                        "volume_ids": [],
                    }
                    observed[generation] = item
                    allocations.append(item)
                item = observed[generation]
                adapter = adapters.get(generation)
                resources = dict(receipt.get("resource_ids", {}))
                if adapter is not None:
                    resources.update(adapter.allocation_identity())
                    item["volume_ids"] = list(adapter.volume_mounts)
                if identity := resources.get("container_id"):
                    if identity not in item["container_ids"]:
                        item["container_ids"].append(identity)
                    if identity not in report["containers"]:
                        report["containers"].append(identity)
                if receipt:
                    item["allocation_receipt"] = deepcopy(receipt)
        if before != json.dumps(allocations, sort_keys=True):
            persist()

    async def observe_allocations():
        while not stopping.is_set():
            record_allocations()
            try:
                await asyncio.wait_for(stopping.wait(), timeout=0.02)
            except TimeoutError:
                pass

    token = set_tool_permission_context(permissions, approver=approvals)
    try:
        with ExitStack() as stack:
            stack.enter_context(agent_service_scope(service))
            stack.enter_context(
                patch.object(
                    factory, "load_mcp_servers", AsyncMock(side_effect=lambda **_: MCPServerSet())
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
            stack.enter_context(patch.object(factory, "PreflightOpenAIResponsesModel", make_model))
            available = _definitions(image, label, run_id, run_as)
            scheduler = AgentScheduler(
                session_id=f"native-artifacts-{run_id}",
                project_root=origin,
                agent_definition=available.active_agents[0],
                permission_service=permissions,
                approver=approvals,
                agent_service=service,
            )
            scheduler.agent_definitions = available
            persist()
            await scheduler._ensure_agent_initialized()
            graph = scheduler.composition
            assert set(graph.nodes) == {SOURCE, TARGET}
            approvals.nodes = graph.nodes
            watched.update({key: node.sandbox for key, node in graph.nodes.items()})
            assert all(runtime.workspace is None for runtime in watched.values())
            observer = asyncio.create_task(observe_allocations())
            for key in (SOURCE, TARGET):
                node = graph.nodes[key]
                runtime = node.sandbox
                report["status"] = f"preparing:{key}"
                persist()
                with node.scope():
                    try:
                        await runtime.prepare()
                    finally:
                        record_allocations()
                    assert runtime.control.phase == Phase.RUN
                    assert runtime.control_runtime is control_runtime
                    session = await runtime.workspace.start()
                    container = client.containers.get(session.state.container_id)
                    container.reload()
                    assert container.labels[label] == run_id
                    assert (
                        container.labels["io.koder.workspace-control"]
                        == runtime.control.identity.generation
                    )
                    assert container.attrs["HostConfig"]["NetworkMode"] == "none"
                    for volume_id in runtime.backend_control.volume_mounts:
                        volume = client.volumes.get(volume_id)
                        assert (
                            volume.attrs["Labels"]["io.koder.workspace-control"]
                            == runtime.control.identity.generation
                        )
                    report["native_artifacts"]["nodes"][key] = {
                        "identity": asdict(runtime.control.identity),
                        "container_id": session.state.container_id,
                        "volume_ids": list(runtime.backend_control.volume_mounts),
                        "network_mode": container.attrs["HostConfig"]["NetworkMode"],
                        "run_as": runtime.run_as.name if runtime.run_as is not None else None,
                        "origin": str(runtime.origin),
                        "allowed_tools": sorted(runtime.allowed),
                    }
                    assert (runtime.run_as.name if runtime.run_as is not None else None) == run_as
                    persist()
            source, target = watched[SOURCE], watched[TARGET]
            assert source.history is not target.history
            assert source.control.identity.generation != target.control.identity.generation
            assert source.authority_parent is None and target.authority_parent is source
            assert "write_file" in source.allowed and "write_file" in target.allowed
            assert _host_files(origin) == before_host
            report["checks"].append(
                "production native graph prepared two distinct Docker owners sharing AgentService control runtime"
            )
            handler = HarnessInteractiveCommandHandler(emit_console=False)
            before_source_budget = deepcopy(source.prepared.input_budget.summary())
            before_target_budget = deepcopy(target.prepared.input_budget.summary())
            report["status"] = "capturing_native_output"
            persist()
            capture = await handler._execute_sandbox(
                scheduler, ["node", SOURCE, "artifacts", "capture", "source.txt", "--save"]
            )
            (saved,) = source.files.content.outputs
            assert saved["id"] in capture and saved["save_status"] == "saved"
            report["native_artifacts"]["captured_output"] = deepcopy(saved)
            persist()
            command = [
                "node",
                SOURCE,
                "artifacts",
                "transfer",
                saved["id"],
                "--to",
                TARGET,
                "--transfer-id",
                TRANSFER_ID,
            ]
            result = await handler._execute_sandbox(scheduler, command)
            assert "status: complete" in result, result
            (receipt,) = deepcopy(target.files.content.output_imports)
            assert receipt["id"] == TRANSFER_ID
            assert receipt["source"] == {"id": saved["id"], "identity": saved["identity"]}
            assert receipt["identity"] == asdict(target.control.identity)
            assert receipt["receiver"] == {"node": target.node_id, "purpose": "workspace input"}
            with graph.nodes[TARGET].scope():
                target_session = await target.workspace.start()
                assert (
                    await target_session.read_bounded(
                        Path(receipt["path"]), max_bytes=len(PAYLOAD) + 1
                    )
                    == PAYLOAD
                )
                assert await target.files._read_bytes("keep.txt") == KEEP
                assert await target.files._read_bytes("source.txt") is None
            read_tool = next(
                tool for tool in graph.nodes[TARGET].agent.tools if tool.name == "read_file"
            )
            tool_read = await read_tool.on_invoke_tool(None, json.dumps({"path": receipt["path"]}))
            assert tool_read == f"     1|{PAYLOAD.decode()}", tool_read
            report["native_artifacts"]["target_tool_read"] = {
                "tool": read_tool.name,
                "path": receipt["path"],
                "run_as": target.run_as.name if target.run_as is not None else None,
                "output": tool_read,
            }
            with graph.nodes[SOURCE].scope():
                assert await source.files._read_bytes("source.txt") == PAYLOAD
                assert await source.files._read_bytes("keep.txt") is None
            assert source.prepared.input_budget.summary() == before_source_budget
            after_target_budget = deepcopy(target.prepared.input_budget.summary())
            assert after_target_budget == {
                **before_target_budget,
                "bytes": before_target_budget["bytes"] + len(PAYLOAD),
                "files": before_target_budget["files"] + 1,
                "entries": before_target_budget["entries"] + 2,
                "staging_bytes": before_target_budget["staging_bytes"] + len(PAYLOAD),
            }
            persisted = json.loads((target.data_root / "state.json").read_text())
            assert persisted["content"]["output_imports"] == [receipt]
            assert persisted["input_summary"] == after_target_budget
            operations = {
                call["tool"]
                for call in approvals.calls
                if call["tool"].startswith("sandbox_artifact_")
            }
            assert operations == {
                f"sandbox_artifact_{operation}"
                for operation in ("capture", "save", "transfer", "receive", "read_saved")
            }
            report["native_artifacts"].update(
                transfer=receipt,
                source_budget_before=before_source_budget,
                source_budget_after=source.prepared.input_budget.summary(),
                target_budget_before=before_target_budget,
                target_budget_after=after_target_budget,
            )
            persist()
            assert await handler._execute_sandbox(scheduler, command) == result
            assert target.files.content.output_imports == [receipt]
            assert target.prepared.input_budget.summary() == after_target_budget
            report["checks"].append(
                "native CLI capture/save and transfer preserve exact bytes, scoped parent approvals, persisted receiver receipt and input budget; reusing success ID does not charge twice"
            )

            # Re-evaluate a live ancestor after success, rather than only inspecting links.
            source.allowed = source.allowed - {"write_file"}
            assert "write_file" in target.allowed
            denied_calls = len(approvals.calls)
            report["status"] = "checking_tightened_ancestor"
            persist()
            try:
                await handler._execute_sandbox(scheduler, [*command[:-1], DENIED_ID])
            except PermissionError as error:
                assert "write_file was not delegated" in str(error), str(error)
                report["native_artifacts"]["denied_transfer"] = {
                    "id": DENIED_ID,
                    "error": str(error),
                    "source_allowed_tools": sorted(source.allowed),
                    "target_allowed_tools": sorted(target.allowed),
                }
            else:
                raise AssertionError("tightened source authority did not deny the next transfer")
            assert not any(
                call["tool"] == "sandbox_artifact_receive"
                for call in approvals.calls[denied_calls:]
            )
            assert target.files.content.output_imports == [receipt]
            assert target.prepared.input_budget.summary() == after_target_budget
            persisted = json.loads((target.data_root / "state.json").read_text())
            assert persisted["content"]["output_imports"] == [receipt]
            assert persisted["input_summary"] == after_target_budget
            with graph.nodes[TARGET].scope():
                assert (
                    await target.files._read_bytes(f"inputs/artifacts/{DENIED_ID}/payload") is None
                )
                assert await target.files._read_bytes("keep.txt") == KEEP
            assert _host_files(origin) == before_host
            assert not source.files.content.exports and not target.files.content.exports
            assert len(models) == 2 and all(model.last_call is None for model in models)
            report["checks"].append(
                "same graph rejects a new transfer after ancestor write delegation is removed, without a receiver receipt, budget charge, or host project changes"
            )
            report["status"] = "native_artifacts_verified"
            persist()
    finally:
        record_allocations()
        errors = report.setdefault("cleanup_errors", [])
        for label_name, close in (
            ("native scheduler", scheduler.cleanup if scheduler is not None else None),
            ("native agent service", service.aclose),
        ):
            if close is None:
                continue
            try:
                await close()
            except BaseException as error:
                errors.append(f"{label_name}: {type(error).__name__}: {error}")
            finally:
                record_allocations()
        stopping.set()
        if observer is not None:
            try:
                await observer
            except BaseException as error:
                errors.append(f"allocation evidence: {type(error).__name__}: {error}")
        for item in allocations:
            cleanup = {
                "node": item["node"],
                "generation": item["generation"],
                "container_ids": item["container_ids"],
                "volume_ids": item["volume_ids"],
                "leftover_container_ids": [],
                "leftover_volume_ids": [],
                "confirmed_absent_containers": [],
                "confirmed_absent_volumes": [],
            }
            report.setdefault("runtime_cleanup", []).append(cleanup)
            for kind, identifiers in (
                ("container", item["container_ids"]),
                ("volume", item["volume_ids"]),
            ):
                collection = client.containers if kind == "container" else client.volumes
                for identifier in identifiers:
                    try:
                        resource = collection.get(identifier)
                    except docker.errors.NotFound:
                        cleanup[f"confirmed_absent_{kind}s"].append(identifier)
                        continue
                    except docker.errors.APIError as error:
                        errors.append(f"native {kind} inspection {identifier}: {error}")
                        continue
                    cleanup[f"leftover_{kind}_ids"].append(identifier)
                    errors.append(f"SDK left native {kind}: {identifier}")
                    labels = (
                        resource.labels
                        if kind == "container"
                        else resource.attrs.get("Labels") or {}
                    )
                    if labels.get("io.koder.workspace-control") != item["generation"] or (
                        kind == "container" and labels.get(label) != run_id
                    ):
                        errors.append(f"native {kind} ownership mismatch: {identifier}")
                        continue
                    try:
                        if kind == "container":
                            resource.remove(force=True)
                        else:
                            resource.remove()
                        try:
                            collection.get(identifier)
                        except docker.errors.NotFound:
                            cleanup[f"confirmed_absent_{kind}s"].append(identifier)
                        else:
                            errors.append(f"native {kind} still exists after removal: {identifier}")
                    except docker.errors.APIError as error:
                        errors.append(f"native {kind} cleanup: {error}")
            persist()
        reset_tool_permission_context(token)
        if not errors:
            report["checks"].append(
                "all recorded native Docker containers and volumes confirmed absent after scheduler/service cleanup"
            )
        persist()
    assert not report["cleanup_errors"], report["cleanup_errors"]
