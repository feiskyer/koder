"""SDK memory formats and phases using Koder's guarded workspace tools."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from dataclasses import fields
from pathlib import Path, PurePosixPath

from agents import Runner, SQLiteSession
from agents.sandbox.capabilities import Memory
from agents.sandbox.config import MemoryGenerateConfig, MemoryLayoutConfig, MemoryReadConfig
from agents.sandbox.entries import Dir
from agents.sandbox.memory.interface import RolloutExtractionArtifacts
from agents.sandbox.memory.phase_one import (
    normalize_rollout_slug,
    render_phase_one_prompt,
    validate_rollout_artifacts,
)
from agents.sandbox.memory.prompts import (
    render_memory_consolidation_prompt,
    render_rollout_extraction_prompt,
)
from agents.sandbox.memory.rollouts import (
    RolloutTerminalMetadata,
    build_rollout_payload,
    build_rollout_payload_from_result,
    dump_rollout_json,
    terminal_metadata_for_exception,
    write_rollout,
)
from agents.sandbox.memory.storage import (
    PhaseTwoInputSelection,
    PhaseTwoSelectionItem,
    SandboxMemoryStorage,
)
from agents.sandbox.types import FileMode, Permissions
from agents.sandbox.workspace_paths import SandboxWorkspaceScope

from koder_agent.agentic.request_context import request_context_scope
from koder_agent.core.usage_collector import MEMORY_EXTRACTION, current_usage_scope, usage_scope
from koder_agent.harness.execution_context import execution_directory
from koder_agent.harness.prompt_context import confirmed_layout, task_view
from koder_agent.tools.permission_context import (
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
)
from koder_agent.tools.skill_context import restore_skill_restrictions, skill_run_scope
from koder_agent.tools.tool_search import deferred_tool_scope
from koder_agent.utils.async_tasks import run_sync_owned

from .run_state import PendingSandboxRun


class MemoryGenerationError(RuntimeError):
    """Memory work failed; the workspace still needs to be saved and closed."""


class _MemoryPausedError(Exception):
    """Yield the generation pipeline with its current SDK phase preserved."""


class _MemorySession:
    """Keep SDK memory storage operations under the configured execution user."""

    def __init__(self, session, runtime):
        self.session, self.runtime = session, runtime

    def __getattr__(self, name):
        if name in {"read", "write", "mkdir", "ls", "exec"}:

            async def call(*args, **kwargs):
                if name in {"read", "ls"} and self.runtime.memory.status == "generating":
                    path = Path(args[0])
                    if path.is_absolute():
                        path = path.relative_to(self.session.state.manifest.root)
                    await self.runtime._authorize("read_file", {"path": path.as_posix()})
                kwargs.setdefault("user", self.runtime.run_as)
                return await getattr(self.session, name)(*args, **kwargs)

            return call
        return getattr(self.session, name)


def _check_fields(value, allowed, label):
    if value is None:
        return
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object or null")
    if unknown := set(value) - set(allowed):
        raise ValueError(f"unknown {label} fields: {', '.join(sorted(unknown))}")


class SandboxMemory:
    def __init__(self, runtime):
        self.runtime = runtime
        self.capability = None
        self.storage = None
        self.session = None
        saved = (runtime.recovery_record or {}).get("memory_state", {})
        self.pending = dict(saved.get("pending", {}))
        self.status = saved.get("status", "idle")
        self.error = saved.get("error")
        self.workflow = saved.get("workflow")
        self.conversation_id = None
        self.group_id = None
        self._last_result = None
        self._last_error = None
        self.permissions = None
        self.usage_owner = None

    def bind_run_context(self):
        if context := get_tool_permission_context():
            self.permissions = context
        if scope := current_usage_scope():
            self.usage_owner = scope.owner

    def configure(self):
        raw = self.runtime.policy.raw.get("memory")
        if raw is None or raw is False:
            return
        if raw is True:
            raw = {}
        _check_fields(
            raw, {"read", "generate", "layout", "conversationId", "groupId"}, "sandbox.memory"
        )
        raw = dict(raw)
        self.conversation_id = raw.pop("conversationId", None)
        self.group_id = raw.pop("groupId", None)
        for name, value in (("conversationId", self.conversation_id), ("groupId", self.group_id)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"sandbox.memory.{name} must be a nonempty string")
        for name, schema in (
            ("read", MemoryReadConfig),
            ("generate", MemoryGenerateConfig),
            ("layout", MemoryLayoutConfig),
        ):
            if name in raw:
                _check_fields(
                    raw[name], {field.name for field in fields(schema)}, f"sandbox.memory.{name}"
                )
        self.capability = Memory.model_validate(raw)
        if self.capability.read is not None and "read_file" not in self.runtime.allowed:
            raise ValueError("sandbox memory reads require the read_file tool")
        if (
            self.capability.generate is not None
            and self.capability.generate.phase_two_max_turns <= 0
        ):
            raise ValueError("sandbox memory phase_two_max_turns must be positive")
        layout = self.capability.layout
        memories, sessions = PurePosixPath(layout.memories_dir), PurePosixPath(layout.sessions_dir)
        if memories.is_relative_to(sessions) or sessions.is_relative_to(memories):
            raise ValueError("sandbox memory and rollout directories must not overlap")
        if self.runtime.policy.raw.get("importProject", True) and any(
            path == PurePosixPath("repo") or path.is_relative_to("repo")
            for path in (memories, sessions)
        ):
            raise ValueError("memory layouts must be outside the automatically imported repo")

    def prepare_manifest(self, raw_manifest):
        if self.capability is None or self.capability.generate is None:
            return raw_manifest
        entries = dict((raw_manifest or {}).get("entries", {}))
        for path in (self.capability.layout.memories_dir, self.capability.layout.sessions_dir):
            if not any(PurePosixPath(path).is_relative_to(str(key)) for key in entries):
                entries[path] = Dir(
                    group=self.runtime.run_as,
                    permissions=Permissions(owner=FileMode.ALL, group=FileMode.ALL),
                )
        return {**(raw_manifest or {}), "entries": entries}

    def bind(self, session):
        self.session = session
        if self.capability is None:
            return
        self.capability.bind(session)
        self.capability.bind_run_as(self.runtime.run_as)
        self.capability.bind_workspace_scope(
            SandboxWorkspaceScope.from_cwd(self.runtime.cwd or None)
        )
        self.storage_session = _MemorySession(session, self.runtime)
        self.storage = SandboxMemoryStorage(
            session=self.storage_session, layout=self.capability.layout
        )

    def state(self):
        return {
            "status": self.status,
            "error": self.error,
            "pending": dict(self.pending),
            "workflow": self.workflow,
        }

    @property
    def pending_run(self):
        phase = self.workflow.get("phase") if self.workflow else None
        data = phase.get("run_state") if phase else None
        return PendingSandboxRun(data) if data is not None else None

    def approvals(self):
        pending = self.pending_run
        if pending is None:
            return "No paused memory phase."
        return pending.summary(command_prefix=f"{self.runtime.command_prefix} memory")

    async def decide(self, approval_id, approved):
        pending = self.pending_run
        if pending is None:
            raise MemoryGenerationError("No paused memory phase.")
        pending.decide(
            approval_id, approved, command_prefix=f"{self.runtime.command_prefix} memory"
        )
        await self.runtime.save_memory_metadata()

    async def discard_run(self):
        if self.workflow is None or self.workflow.get("phase") is None:
            raise MemoryGenerationError("No memory phase to discard.")
        self.workflow["phase"] = None
        self.status, self.error = (
            "failed",
            f"phase discarded; use {self.runtime.command_prefix} memory generate to retry",
        )
        await self.runtime.save_memory_metadata()

    def summary(self):
        if self.capability is None:
            return "Sandbox memory is disabled."
        memory = self.capability
        return "\n".join(
            [
                f"memory_status: {self.status}",
                f"read: {memory.read is not None}",
                f"live_update: {memory.read.live_update if memory.read is not None else False}",
                f"generate: {memory.generate is not None}",
                f"memories_dir: {memory.layout.memories_dir}",
                f"sessions_dir: {memory.layout.sessions_dir}",
                f"pending_rollouts: {len(self.pending)}",
                *([f"generation_error: {self.error}"] if self.error else []),
                *([self.approvals()] if self.pending_run is not None else []),
            ]
        )

    async def instructions(self):
        if self.capability is None or self.status == "generating":
            return ""
        if self.capability.read is not None:
            await self.runtime._authorize(
                "read_file", {"path": f"{self.capability.layout.memories_dir}/memory_summary.md"}
            )
        return await self.capability.instructions(self.session.state.manifest) or ""

    async def capture(self, result):
        if self.capability is None or self.capability.generate is None:
            return
        if self._last_result is result:
            return
        inputs = result.input
        if isinstance(inputs, list):
            inputs = task_view(inputs, await confirmed_layout(self.runtime.history))
        payload = build_rollout_payload_from_result(result, input_override=inputs)
        await self._append(payload)
        self._last_result = result

    async def capture_failure(self, error, result=None):
        if self.capability is None or self.capability.generate is None or self._last_error is error:
            return
        data = result if result is not None else getattr(error, "run_data", None)
        inputs = data.input if data is not None else await self.runtime.history.get_items()
        if isinstance(inputs, list):
            inputs = task_view(inputs, await confirmed_layout(self.runtime.history))
        terminal = terminal_metadata_for_exception(error)
        terminal.exception_message = None
        payload = build_rollout_payload(
            input=inputs,
            new_items=data.new_items if data is not None else [],
            final_output=None,
            interruptions=[],
            terminal_metadata=terminal,
        )
        await self._append(payload)
        self._last_error = error

    async def capture_interruption(self, interruptions):
        """Record a native child pause from its own persisted conversation."""
        if self.capability is None or self.capability.generate is None:
            return
        items = await self.runtime.history.get_items()
        inputs = task_view(items, await confirmed_layout(self.runtime.history))
        await self._append(
            build_rollout_payload(
                input=inputs,
                new_items=[],
                final_output=None,
                interruptions=interruptions,
                terminal_metadata=RolloutTerminalMetadata(
                    terminal_state="interrupted", has_final_output=False
                ),
            )
        )

    async def _append(self, payload):
        identity = (
            self.conversation_id
            or getattr(self.runtime.history, "session_id", None)
            or self.group_id
            or uuid.uuid4().hex
        )
        # IDs used as storage filenames are never interpreted as paths.
        rollout_id = "conversation-" + hashlib.sha256(identity.encode()).hexdigest()[:32]
        payload["conversation_id"] = identity
        payload["rollout_id"] = rollout_id
        await self.storage.ensure_layout()
        path = await write_rollout(
            session=self.storage_session,
            rollout_contents=dump_rollout_json(payload),
            rollouts_path=self.capability.layout.sessions_dir,
            file_name=f"{rollout_id}.jsonl",
        )
        self.pending[rollout_id] = path.name
        if self.status != "failed":
            self.status = "pending"

    async def _agent(self, phase, instructions, output_type=None):
        from koder_agent.agentic.agent import create_dev_agent
        from koder_agent.mcp import MCPServerSet

        config = self.capability.generate
        name = f"sandbox-memory-phase-{phase}"
        model = getattr(config, f"phase_{phase}_model")
        settings = getattr(config, f"phase_{phase}_model_settings")
        # Reuse provider routing without discovering or connecting MCP servers.
        template = await create_dev_agent(
            [],
            name=name,
            instructions_override=instructions or "",
            model_override=model if isinstance(model, str) else None,
            _mcp_servers=MCPServerSet(),
        )
        tools = [
            tool
            for tool in self.runtime.tools
            if tool.name
            in {
                "exec_command",
                "write_stdin",
                "read_file",
                "apply_patch",
                "list_directory",
                "view_image",
            }
        ]
        return self.runtime.agent(
            preserve_compaction_context=False,
            name=name,
            instructions=instructions,
            tools=tools,
            model=template.model if isinstance(model, str) else model,
            model_settings=template.model_settings.resolve(settings),
            output_type=output_type,
        )

    async def _run(self, phase, prompt, instructions=None, output_type=None):
        agent = await self._agent(phase, instructions, output_type)
        record = self.workflow["phase"]
        history = SQLiteSession(
            record["history_id"], db_path=self.runtime.data_root / "memory-runs.sqlite"
        )
        pending = self.pending_run
        try:
            with skill_run_scope() as hooks:
                if pending is not None:
                    prompt = await pending.restore(agent, history)
                    constraints = pending.data.get("constraints", {})
                    restore_skill_restrictions(constraints.get("skill_restrictions"))
                    await self.runtime.skills.restore_hooks(constraints.get("skill_hooks", []))
                    self.runtime.history.file_read_state.restore_workspace_evidence(
                        self.runtime.files.namespace, pending.data["read_evidence"]
                    )
                    # Freeze compute before marking the exact SDK continuation claimed.
                    await self.runtime.snapshot()
                    pending.data["phase"] = "executing"
                record["state"] = "executing"
                await self.runtime.save_memory_metadata()
                with self.runtime.approval_scope(pending):
                    result = await Runner.run(
                        agent,
                        prompt,
                        session=history,
                        run_config=await self.runtime.model_run_config(),
                        hooks=hooks,
                        max_turns=self.capability.generate.phase_two_max_turns
                        if phase == "two"
                        else 10,
                    )
                if result.interruptions:
                    checkpoint = await PendingSandboxRun.capture(
                        result,
                        agent=agent,
                        history=history,
                        read_evidence=self.runtime.history.file_read_state.export_workspace_evidence(
                            self.runtime.files.namespace
                        ),
                    )
                    record["run_state"] = checkpoint.data
                    record["state"] = "paused"
                    self.status = "paused"
                    await self.runtime.snapshot()
                    raise _MemoryPausedError
                record["run_state"] = None
                record["state"] = "completed"
                return result
        finally:
            await run_sync_owned(history.close)

    async def generate(self, *, retry=False, resume=False):
        if self.capability is None or self.capability.generate is None or not self.pending:
            return
        pending = self.pending_run
        if pending is not None:
            if not resume:
                return
            if not pending.ready:
                raise MemoryGenerationError(self.approvals())
        elif resume:
            raise MemoryGenerationError("No paused memory phase.")
        if self.status == "failed" and not (retry or resume):
            return
        if (
            retry
            and pending is None
            and self.workflow is not None
            and not (self.workflow.get("phase") or {}).get("artifacts")
        ):
            self.workflow["phase"] = None
        self.status, self.error = "generating", None
        permissions = get_tool_permission_context() or self.permissions
        token = set_tool_permission_context(
            permissions.permission_service if permissions is not None else None,
            approver=permissions.approver if permissions is not None else None,
            denied_tools=permissions.denied_tools if permissions is not None else {},
            hook_cwd=self.runtime.origin,
        )
        try:
            with (
                execution_directory(self.runtime.origin),
                usage_scope(self.usage_owner, MEMORY_EXTRACTION, agent_run=True),
                request_context_scope(None),
                deferred_tool_scope(),
            ):
                await self.runtime.check_policy()
                await self._generate()
                completed = []
                for rollout_id, content_hash in self.workflow["processed"].items():
                    contents = await self.storage.read_text(
                        self.storage.sessions_dir / self.pending[rollout_id]
                    )
                    if hashlib.sha256(contents.encode()).hexdigest() == content_hash:
                        completed.append(rollout_id)
                for rollout_id in completed:
                    self.pending.pop(rollout_id)
        except _MemoryPausedError:
            self.status = "paused"
        except BaseException as error:
            self.status = "failed"
            # Provider errors can contain request data; persist only the type.
            self.error = type(error).__name__
            if isinstance(error, asyncio.CancelledError):
                raise
            raise MemoryGenerationError(
                f"sandbox memory generation failed ({self.error}); rollout files remain available"
            ) from error
        else:
            self.workflow = None
            self.status = "pending" if self.pending else "generated"
        finally:
            reset_tool_permission_context(token)

    async def _generate(self):
        config = self.capability.generate
        await self.storage.ensure_layout()
        if self.workflow is None:
            self.workflow = {
                "id": uuid.uuid4().hex,
                "rollouts": sorted(self.pending.items()),
                "index": 0,
                "processed": {},
                "extracted": False,
                "consolidated": False,
                "selection": None,
                "phase": None,
            }
        workflow = self.workflow
        while workflow["index"] < len(workflow["rollouts"]):
            rollout_id, file_name = workflow["rollouts"][workflow["index"]]
            prompt = None
            if workflow["phase"] is None:
                contents = await self.storage.read_text(self.storage.sessions_dir / file_name)
                payload = json.loads(contents.strip().splitlines()[-1])
                workflow["phase"] = {
                    "kind": "one",
                    "history_id": uuid.uuid4().hex,
                    "source_hash": hashlib.sha256(contents.encode()).hexdigest(),
                    "updated_at": payload.get("updated_at", "unknown"),
                    "terminal_state": payload.get("terminal_metadata", {}).get(
                        "terminal_state", "unknown"
                    ),
                }
                prompt = render_phase_one_prompt(rollout_contents=contents)
            phase = workflow["phase"]
            if "artifacts" not in phase:
                result = await self._run(
                    "one",
                    prompt,
                    instructions=render_rollout_extraction_prompt(extra_prompt=config.extra_prompt),
                    output_type=RolloutExtractionArtifacts,
                )
                artifacts = result.final_output_as(
                    RolloutExtractionArtifacts, raise_if_incorrect_type=True
                )
                phase["artifacts"] = artifacts.model_dump(mode="json")
                await self.runtime.save_memory_metadata()
            else:
                artifacts = RolloutExtractionArtifacts.model_validate(phase["artifacts"])
            if validate_rollout_artifacts(artifacts):
                slug = normalize_rollout_slug(artifacts.rollout_slug)
                summary_file = f"rollout_summaries/{rollout_id}_{slug}.md"
                provenance = (
                    f"updated_at: {phase['updated_at']}\n"
                    f"rollout_path: {self.storage.sessions_dir / file_name}\n"
                    f"terminal_state: {phase['terminal_state']}\n"
                )
                await self.storage.write_text(
                    self.storage.raw_memories_dir / f"{rollout_id}.md",
                    f"rollout_id: {rollout_id}\n{provenance}rollout_summary_file: {summary_file}\n\n{artifacts.raw_memory.rstrip()}\n",
                )
                await self.storage.write_text(
                    self.storage.memories_dir / summary_file,
                    f"session_id: {self.session.state.session_id}\n{provenance}\n{artifacts.rollout_summary.rstrip()}\n",
                )
                workflow["extracted"] = True
            workflow["processed"][rollout_id] = phase["source_hash"]
            workflow["index"] += 1
            workflow["phase"] = None
            await self.runtime.save_memory_metadata()
        if not workflow["extracted"]:
            return
        if workflow["selection"] is None:
            selection = await self.storage.build_phase_two_input_selection(
                max_raw_memories_for_consolidation=config.max_raw_memories_for_consolidation
            )
            if not await self.storage.rebuild_raw_memories(selected_items=selection.selected):
                return
            workflow["selection"] = {
                "selected": [item.to_dict() for item in selection.selected],
                "retained_rollout_ids": sorted(selection.retained_rollout_ids),
                "removed": [item.to_dict() for item in selection.removed],
            }
        saved = workflow["selection"]
        selection = PhaseTwoInputSelection(
            selected=[PhaseTwoSelectionItem(**item) for item in saved["selected"]],
            retained_rollout_ids=set(saved["retained_rollout_ids"]),
            removed=[PhaseTwoSelectionItem(**item) for item in saved["removed"]],
        )
        if not workflow.get("consolidated", False):
            if workflow["phase"] is None:
                workflow["phase"] = {"kind": "two", "history_id": uuid.uuid4().hex}
            await self._run(
                "two",
                render_memory_consolidation_prompt(
                    memory_root=str(
                        Path(self.session.state.manifest.root) / self.capability.layout.memories_dir
                    ),
                    selection=selection,
                    extra_prompt=config.extra_prompt,
                ),
            )
            workflow["consolidated"] = True
            await self.runtime.save_memory_metadata()
        await self.storage.write_phase_two_selection(selected_items=selection.selected)
        workflow["phase"] = None
