"""Native SDK agent graphs with Koder-owned compute and parent-owned pauses."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from agents import Agent, FunctionTool, RunConfig, RunHooks, Runner, SQLiteSession, handoff
from agents.sandbox import SandboxRunConfig

from koder_agent.tools.skill_context import restore_skill_restrictions, skill_run_scope
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .profile import write_json
from .run_state import CONTINUE_SANDBOX_RUN, PendingSandboxRun, capture_constraints, digest
from .sessions import SandboxSessionError


@dataclass(frozen=True)
class NativeAgentSpec:
    """Edges between named profiles; each tool edge owns a separate agent group."""

    handoffs: tuple[str, ...] = ()
    agent_tools: Mapping[str, str] = field(default_factory=dict)
    max_turns: int = 100


class _NodeHistory:
    def __init__(self, session, session_id, read_state, *, root_session_id=None):
        self.session = session
        self.session_id = session_id
        self.root_session_id = root_session_id or session_id
        self.file_read_state = read_state

    async def get_items(self, limit=None):
        return await self.session.get_items(limit)

    async def get_prompt_layout(self):
        get_layout = getattr(self.session, "get_prompt_layout", None)
        return await get_layout() if get_layout is not None else None


@dataclass
class NativeAgentNode:
    agent: Agent
    sandbox: Any = None
    scope: Callable = nullcontext
    hooks: RunHooks | None = None
    close: Callable | None = None
    authorize_edge: Callable | None = None


@dataclass
class _Group:
    key: str
    entry: str
    history: Any
    nodes: dict[str, NativeAgentNode] = field(default_factory=dict)
    active: str = ""
    pending_call: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    config: RunConfig = field(default_factory=lambda: RunConfig(sandbox=SandboxRunConfig()))
    constraints: dict = field(default_factory=dict)
    hooks: RunHooks = field(default_factory=RunHooks)

    @property
    def compaction(self):
        return next(
            (
                node.sandbox.compaction
                for node in self.nodes.values()
                if node.sandbox is not None and node.sandbox.compaction.enabled
            ),
            None,
        )


class _GroupHooks(RunHooks):
    def __init__(self, group):
        self.group = group
        self.calls = []

    async def _node_hook(self, event, context, agent, *args):
        node = next(node for node in self.group.nodes.values() if node.agent is agent)
        if node.hooks is not None:
            with node.scope():
                await getattr(node.hooks, event)(context, agent, *args)

    async def on_llm_start(self, *args, **kwargs):
        await self.group.hooks.on_llm_start(*args, **kwargs)

    async def on_llm_end(self, context, agent, response):
        await self.group.hooks.on_llm_end(context, agent, response)
        self.calls = [
            (item.name, item.call_id)
            for item in response.output
            if getattr(item, "type", None) == "function_call"
        ]
        node = next(node for node in self.group.nodes.values() if node.agent is agent)
        with node.scope():
            self.group.constraints = capture_constraints(self.calls)
        if self.group.compaction is not None:
            self.group.compaction.observe(response.output)

    async def on_agent_start(self, context, agent):
        await self.group.hooks.on_agent_start(context, agent)
        await self._node_hook("on_agent_start", context, agent)

    async def on_agent_end(self, context, agent, output):
        await self.group.hooks.on_agent_end(context, agent, output)
        await self._node_hook("on_agent_end", context, agent, output)

    async def on_handoff(self, *args, **kwargs):
        await self.group.hooks.on_handoff(*args, **kwargs)

    async def on_tool_start(self, context, agent, tool):
        await self.group.hooks.on_tool_start(context, agent, tool)
        await self._node_hook("on_tool_start", context, agent, tool)

    async def on_tool_end(self, context, agent, tool, result):
        await self.group.hooks.on_tool_end(context, agent, tool, result)
        await self._node_hook("on_tool_end", context, agent, tool, result)
        node = next(node for node in self.group.nodes.values() if node.agent is agent)
        with node.scope():
            self.group.constraints = capture_constraints(self.calls)


class _OperatorHooks(RunHooks):
    """Forward one node's operator tool events without SDK run bookkeeping."""

    def __init__(self, node, wrapped):
        from koder_agent.agentic.approval_hooks import ApprovalHooks

        self.node = node
        originals = [wrapped] if wrapped is not None else []
        if node.hooks is not None and node.hooks is not wrapped:
            originals.append(node.hooks)
        self.callbacks = tuple(
            hook.for_operator_call() if isinstance(hook, ApprovalHooks) else hook
            for hook in originals
        )

    async def _forward(self, event, context, agent, *args):
        if agent is not self.node.agent:
            raise SandboxSessionError("operator hook agent differs from its selected native node")
        with self.node.scope():
            for hook in self.callbacks:
                await getattr(hook, event)(context, agent, *args)

    async def on_tool_start(self, context, agent, tool):
        await self._forward("on_tool_start", context, agent, tool)

    async def on_tool_end(self, context, agent, tool, result):
        await self._forward("on_tool_end", context, agent, tool, result)


NodeFactory = Callable[[str, str, Any], Awaitable[NativeAgentNode]]


def handoff_tool_name(profile):
    name = re.sub(r"[^A-Za-z0-9_-]", "_", profile)
    if name != profile or len(name) > 48:
        name = name[:36] + "_" + digest(profile)[:10]
    return "transfer_to_" + name


class NativeAgentGraph:
    """A graph owns all injected sessions; its root RunState owns nested approvals.

    The factory receives (profile, unique node key, history view). It must return
    a fresh agent and, when applicable, a ManagedSandbox bound to that view.
    Building agents does not start compute. Handoff groups share conversation
    history, while each agents-as-tools edge has its own private SQLite history.
    """

    def __init__(self, *, root, specs, history, data_root, configuration_digest):
        self.root = root
        self.specs = deepcopy(dict(specs))
        self.history = history
        self.data_root = Path(data_root)
        self.configuration_digest = digest(
            {
                "configuration": configuration_digest,
                "root": root,
                "specs": {key: asdict(value) for key, value in sorted(specs.items())},
            }
        )
        self.groups: dict[str, _Group] = {}
        self.pending_run = None
        self._lock = asyncio.Lock()
        self._close_task = None
        self._closed = False
        self._turn = 0
        self._saved_authority = {}

    @classmethod
    async def create(
        cls, *, root, specs, history, data_root, factory: NodeFactory, configuration_digest
    ):
        graph = cls(
            root=root,
            specs=specs,
            history=history,
            data_root=data_root,
            configuration_digest=configuration_digest,
        )
        graph._validate()
        saved = await run_sync_owned(graph._read_record)
        graph._saved_authority = saved or {}
        try:
            await graph._build_group("root", root, factory, history)
            if saved is not None:
                graph._turn = saved["turn"]
                if set(saved["groups"]) != set(graph.groups):
                    raise SandboxSessionError("saved native agent graph no longer matches")
                for key, value in saved["groups"].items():
                    group = graph.groups[key]
                    if value["active"] not in group.nodes:
                        raise SandboxSessionError("saved native active agent is unavailable")
                    group.active = value["active"]
                    group.pending_call = value["pending_call"]
                    group.constraints = value["constraints"]
                if saved["run_state"] is not None:
                    graph.pending_run = PendingSandboxRun(saved["run_state"])
            return graph
        except BaseException:
            await graph.aclose()
            raise

    def _validate(self):
        def visit(name, path, tool_depth):
            if name not in self.specs:
                raise ValueError(f"unknown native agent target: {name}")
            if name in path:
                if path[name] != tool_depth:
                    raise ValueError("native agent tool edges cannot form a recursive cycle")
                return
            spec = self.specs[name]
            if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", name) or name in {".", ".."}:
                raise ValueError("invalid native agent profile name")
            if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool) for tool in spec.agent_tools):
                raise ValueError("invalid native agent tool name")
            if len(spec.handoffs) != len(set(spec.handoffs)):
                raise ValueError("duplicate native handoff target")
            if type(spec.max_turns) is not int or spec.max_turns < 1:
                raise ValueError("native agent max_turns must be positive")
            current = {**path, name: tool_depth}
            for target in spec.handoffs:
                visit(target, current, tool_depth)
            for target in spec.agent_tools.values():
                visit(target, current, tool_depth + 1)

        visit(self.root, {}, 0)

    def _read_record(self):
        path = self.data_root / "state.json"
        if not path.exists():
            return None
        value = json.loads(path.read_text())
        if (
            value.get("version") != 1
            or value.get("session_id") != self.history.session_id
            or value.get("configuration_digest") != self.configuration_digest
        ):
            raise SandboxSessionError("native agent graph configuration or owner changed")
        return value

    async def _build_group(self, key, entry, factory, history=None, parent=None):
        if history is None:
            self.data_root.mkdir(parents=True, exist_ok=True)
            history = SQLiteSession(key, db_path=str(self.data_root / "histories.db"))
        group = _Group(key=key, entry=entry, history=history, active=entry)
        self.groups[key] = group

        async def filter_input(data):
            for node in group.nodes.values():
                if node.agent.name != data.agent.name:
                    continue
                with node.scope():
                    if node.sandbox is not None and node.sandbox.compaction.enabled:
                        return await node.sandbox.compaction.filter_input(data)
                    if group.compaction is not None:
                        from agents.run_config import ModelInputData

                        return ModelInputData(
                            input=group.compaction.project(data.model_data.input, observe=True),
                            instructions=data.model_data.instructions,
                        )
            return data.model_data

        group.config.call_model_input_filter = filter_input

        async def build(profile):
            if profile in group.nodes:
                return
            node_key = f"{key}/{profile}"
            view = _NodeHistory(
                history,
                f"{self.history.session_id}.native.{digest(node_key)[:24]}",
                self.history.file_read_state,
                root_session_id=getattr(self.history, "root_session_id", self.history.session_id),
            )
            parameters = inspect.signature(factory).parameters
            kwargs = {}
            if "authority_parent" in parameters:
                authority_parent = parent if profile == entry else group.nodes[entry]
                kwargs["authority_parent"] = authority_parent.sandbox if authority_parent else None
            if "authority_sources" in parameters:
                sources = (
                    self._saved_authority.get("groups", {})
                    .get(key, {})
                    .get("authority_sources", {})
                    .get(profile, [])
                )
                if not isinstance(sources, list) or any(
                    not isinstance(source, str) for source in sources
                ):
                    raise SandboxSessionError("invalid saved native authority sources")
                kwargs["authority_sources"] = tuple(sources)
            node = await factory(profile, node_key, view, **kwargs)
            # Unique names let public SDK RunState resolve duplicate profiles in
            # different tool branches without relying on opaque hook identity.
            node.agent.name = node_key
            group.nodes[profile] = node
            for target in self.specs[profile].handoffs:
                await build(target)

        await build(entry)
        if group.compaction is not None:
            for node in group.nodes.values():
                capability = group.compaction.capability(
                    node.agent.model, node.agent.model_settings
                )
                if node.sandbox is None or not node.sandbox.compaction.enabled:
                    extra = dict(node.agent.model_settings.extra_args or {})
                    sampling = {**extra, "model": getattr(node.agent.model, "model", None)}
                    node.agent.model_settings = replace(
                        node.agent.model_settings,
                        extra_args={**extra, **capability.sampling_params(sampling)},
                    )
        for profile, node in group.nodes.items():
            spec = self.specs[profile]
            # The caller may pass the shared host registry. Scope only this node's
            # copies, before adding native Agent.as_tool objects owned by the graph.
            node.agent.tools = [copy(tool) for tool in node.agent.tools]
            for target in spec.handoffs:
                node.agent.handoffs.append(
                    handoff(
                        group.nodes[target].agent,
                        tool_name_override=handoff_tool_name(target),
                        on_handoff=self._handoff_activation(group, target, node),
                    )
                )
            for tool_name, target in spec.agent_tools.items():
                if any(tool.name == tool_name for tool in node.agent.tools):
                    raise ValueError(
                        f"native agent tool name collides with an existing tool: {tool_name}"
                    )
                child = await self._build_group(
                    f"{key}/{profile}/{tool_name}", target, factory, parent=node
                )
                node.agent.tools.append(self._agent_tool(child, tool_name))
            for tool in node.agent.tools:
                if isinstance(tool, FunctionTool):
                    self._scope_tool(node, tool, spec.agent_tools.get(tool.name))
        return group

    def scope_mcp_tools(self, node, tools):
        """Bind newly refreshed MCP facades without rewrapping native edges."""
        for tool in tools:
            if isinstance(tool, FunctionTool):
                self._scope_tool(node, tool, None)

    def _scope_tool(self, node, tool, target):
        invoke = tool.on_invoke_tool

        async def scoped(context, arguments):
            with node.scope():
                owner = getattr(node.sandbox, "control", None)
                admission = owner.capture() if owner is not None else None
                if target is not None and node.authorize_edge is not None:
                    await node.authorize_edge(target)
                if admission is not None:
                    owner.recheck(admission)
                return await invoke(context, arguments)

        tool.on_invoke_tool = scoped
        for attribute in ("tool_input_guardrails", "tool_output_guardrails"):
            guards = getattr(tool, attribute, None)
            if guards:
                setattr(tool, attribute, [self._scope_guardrail(node, guard) for guard in guards])

    @staticmethod
    def _scope_guardrail(node, guard):
        wrapped = copy(guard)
        invoke = guard.guardrail_function

        async def scoped(data):
            with node.scope():
                result = invoke(data)
                return await result if inspect.isawaitable(result) else result

        wrapped.guardrail_function = scoped
        return wrapped

    def _handoff_activation(self, group, target, source):
        async def activate(_context):
            with source.scope():
                owner = getattr(source.sandbox, "control", None)
                admission = owner.capture() if owner is not None else None
                if source.authorize_edge is not None:
                    await source.authorize_edge(target)
                if admission is not None:
                    owner.recheck(admission)
                destination = group.nodes[target].sandbox
                restrict = getattr(destination, "restrict_handoff", None)
                if restrict is not None:
                    await restrict(source.sandbox, admission=admission)
            await self._activate(group, target)

        return activate

    def _agent_tool(self, group, tool_name):
        completed = False

        async def extract(result):
            nonlocal completed
            self._adopt(group, result.last_agent)
            await self._capture_memory(group, result)
            completed = True
            return result.final_output

        async def failed(_context, error):
            await self._failed_group(group, error)
            return f"Native agent failed ({type(error).__name__}); unfinished calls have no observed result."

        tool = group.nodes[group.entry].agent.as_tool(
            tool_name=tool_name,
            tool_description=group.nodes[group.entry].agent.handoff_description
            or f"Ask {group.entry} to complete a task in its own workspace.",
            run_config=group.config,
            session=group.history,
            max_turns=self.specs[group.entry].max_turns,
            custom_output_extractor=extract,
            hooks=_GroupHooks(group),
            failure_error_function=failed,
        )
        invoke = tool.on_invoke_tool

        async def owned(context, arguments):
            nonlocal completed
            async with group.lock:
                if group.pending_call is not None and group.pending_call != context.tool_call_id:
                    return "This agent branch has a paused invocation; complete it before submitting another task."
                if group.pending_call is None:
                    group.active = group.entry
                group.pending_call = context.tool_call_id
                completed = False
                with skill_run_scope() as hooks:
                    group.hooks = hooks
                    await self._restore_constraints(group)
                    await self._activate(group, group.active)
                    # Keep the native FunctionTool and its SDK metadata intact.
                    try:
                        output = await invoke(context, arguments)
                    except BaseException as error:
                        await self._failed_group(group, error)
                        raise
                if completed:
                    group.pending_call = None
                return output

        tool.on_invoke_tool = owned
        return tool

    async def _failed_group(self, group, error):
        group.pending_call = None
        for node in group.nodes.values():
            if node.sandbox is not None:
                with node.scope():
                    await node.sandbox.capture_failure(error)

    async def _activate(self, group, profile):
        node = group.nodes[profile]
        runtime = node.sandbox
        if runtime is not None:
            with node.scope():
                refresh = getattr(runtime, "refresh_parent_authority", None)
                if refresh is not None:
                    await refresh()
                config = await runtime.run_config(checkpoint=max(self._turn, 1))
            group.config.sandbox.session = config.sandbox.session
        # SDK workspace scope is captured once per run. A group-wide cwd would
        # override every node's layout; Koder's guarded tools own their cwd.
        group.active = profile

    def _adopt(self, group, agent):
        for profile, node in group.nodes.items():
            if node.agent is agent:
                group.active = profile
                return
        raise SandboxSessionError("SDK returned an agent outside its native handoff group")

    @property
    def active_agent(self):
        group = self.groups["root"]
        return group.nodes[group.active].agent

    @property
    def active_node(self):
        group = self.groups["root"]
        return group.nodes[group.active]

    @property
    def compaction(self):
        return self.groups["root"].compaction

    async def run_config(self, *, advance=True, checkpoint=None):
        if self._closed:
            raise SandboxSessionError("native agent graph is closed")
        if checkpoint is not None:
            self._turn = max(self._turn, checkpoint)
        elif advance:
            self._turn += 1
        await self._restore_constraints(self.groups["root"])
        await self._activate(self.groups["root"], self.groups["root"].active)
        return self.groups["root"].config

    def runner_hooks(self, wrapped):
        group = self.groups["root"]
        group.hooks = wrapped
        return _GroupHooks(group)

    def operator_hooks(self, node: NativeAgentNode, hooks: RunHooks | None):
        """Bind a new operator tool call to its selected node, outside SDK runs."""
        if self._closed:
            raise SandboxSessionError("native agent graph is closed")
        if not any(candidate is node for candidate in self.nodes.values()):
            raise SandboxSessionError("operator node is outside this native agent graph")
        return _OperatorHooks(node, hooks)

    @property
    def agents(self):
        return [node.agent for group in self.groups.values() for node in group.nodes.values()]

    @property
    def nodes(self):
        return {
            f"{group.key}/{profile}": node
            for group in self.groups.values()
            for profile, node in group.nodes.items()
        }

    @contextmanager
    def invocation(self):
        with ExitStack() as stack:
            for group in self.groups.values():
                pending = self.pending_run
                if pending is not None:
                    pending = PendingSandboxRun({**pending.data, "constraints": group.constraints})
                for node in group.nodes.values():
                    if node.sandbox is not None:
                        stack.enter_context(node.sandbox.approval_scope(pending))
            yield

    async def _restore_constraints(self, group):
        if self.pending_run is None:
            return
        restore_skill_restrictions(group.constraints.get("skill_restrictions"))
        for node in group.nodes.values():
            if node.sandbox is not None and node.sandbox.skills is not None:
                await node.sandbox.skills.restore_hooks(group.constraints.get("skill_hooks", []))

    async def run(self, input, *, on_event=None, **kwargs):
        """Run to settlement; an optional event callback uses SDK streaming.

        Callback failures and cancellation settle the SDK stream before this
        method releases ownership. A caller can then safely close the graph.
        """
        if "session" in kwargs or "run_config" in kwargs:
            raise ValueError("native graph owns its session and run configuration")
        async with self._lock:
            if self._closed:
                raise SandboxSessionError("native agent graph is closed")
            resume = input == CONTINUE_SANDBOX_RUN if isinstance(input, str) else False
            if self.pending_run is not None and not resume:
                raise SandboxSessionError(self.pending_run.summary())
            group = self.groups["root"]
            with skill_run_scope(kwargs.pop("hooks", None)) as hooks:
                group.hooks = hooks
                if resume:
                    input = await self.resume_input()
                else:
                    self._turn += 1
                await self._restore_constraints(group)
                return await self._run(input, group, kwargs, on_event)

    async def _run(self, input, group, kwargs, on_event):
        with self.invocation():
            await self._activate(group, group.active)
            options = {
                "session": self.history,
                "run_config": group.config,
                "hooks": _GroupHooks(group),
                "max_turns": self.specs[group.active].max_turns,
                **kwargs,
            }
            try:
                if on_event is None:
                    result = await Runner.run(self.active_agent, input, **options)
                else:
                    result = Runner.run_streamed(self.active_agent, input, **options)
                    stream = result.stream_events()
                    try:
                        async for event in stream:
                            value = on_event(event)
                            if inspect.isawaitable(value):
                                await value
                    except BaseException:
                        if not result.is_complete:
                            result.cancel(mode="immediate")

                        async def settle():
                            try:
                                await stream.aclose()
                            finally:
                                if result.run_loop_task is not None:
                                    await asyncio.gather(
                                        result.run_loop_task, return_exceptions=True
                                    )

                        with suppress(Exception, asyncio.CancelledError):
                            await await_owned_task(asyncio.create_task(settle()))
                        raise
            except BaseException as error:
                for node in self.nodes.values():
                    if node.sandbox is not None:
                        await node.sandbox.capture_failure(error)
                raise
            await self.capture_result(result)
        return result

    async def _capture_memory(self, group, result):
        for node in group.nodes.values():
            if node.sandbox is not None and node.sandbox.memory is not None:
                await node.sandbox.memory.capture(result)

    async def capture_result(self, result, *, agent=None):
        for node in self.nodes.values():
            end_activity = getattr(node.sandbox, "_end_turn_activity", None)
            if end_activity is not None:
                await end_activity()
        self._adopt(self.groups["root"], result.last_agent)
        await self._capture_memory(self.groups["root"], result)
        if result.interruptions:
            for key, group in self.groups.items():
                if key == "root" or group.pending_call is None:
                    continue
                names = {node.agent.name for node in group.nodes.values()}
                interruptions = [item for item in result.interruptions if item.agent.name in names]
                for node in group.nodes.values():
                    if node.sandbox is not None and node.sandbox.memory is not None:
                        with node.scope():
                            await node.sandbox.memory.capture_interruption(interruptions)
            evidence = {}
            for key, node in self.nodes.items():
                runtime = node.sandbox
                if runtime is not None and runtime.files is not None:
                    evidence[key] = self.history.file_read_state.export_workspace_evidence(
                        runtime.files.namespace
                    )
            self.pending_run = await PendingSandboxRun.capture(
                result,
                agent=self.groups["root"].nodes[self.root].agent,
                agents=self.agents,
                history=self.history,
                read_evidence=evidence,
            )
            self.pending_run.data["nested_history"] = {
                key: digest(await group.history.get_items())
                for key, group in self.groups.items()
                if key != "root"
            }
        else:
            self.pending_run = None
        for node in self.nodes.values():
            if node.sandbox is not None and node.sandbox.workspace is not None:
                with node.scope():
                    await node.sandbox.snapshot()
        await self._save()
        return self.pending_run.summary() if self.pending_run is not None else None

    async def resume_input(self, agent=None):
        pending = self.pending_run
        if pending is None:
            raise SandboxSessionError("this native graph has no paused run")
        for key, expected in pending.data["nested_history"].items():
            if digest(await self.groups[key].history.get_items()) != expected:
                raise SandboxSessionError("nested agent history changed since the pause")
        state = await pending.restore(
            self.groups["root"].nodes[self.root].agent, self.history, agents=self.agents
        )
        for key, evidence in pending.data["read_evidence"].items():
            node = self.nodes[key]
            runtime = node.sandbox
            with node.scope():
                await runtime.prepare()
                self.history.file_read_state.restore_workspace_evidence(
                    runtime.files.namespace, evidence
                )
                await runtime.snapshot()
        pending.data["phase"] = "executing"
        await self._save()
        await self._restore_constraints(self.groups["root"])
        return state

    async def capture_failure(self, error, result=None):
        for node in self.nodes.values():
            if node.sandbox is not None:
                with node.scope():
                    await node.sandbox.capture_failure(error, result)

    async def save_run_decision(self, approval_id, approved):
        if self.pending_run is None:
            raise SandboxSessionError("this native graph has no paused run")
        self.pending_run.decide(approval_id, approved)
        await self._save()

    async def discard_run(self):
        self.pending_run = None
        for group in self.groups.values():
            group.pending_call = None
        await self._save()

    async def _save(self):
        await run_sync_owned(
            write_json,
            self.data_root / "state.json",
            {
                "version": 1,
                "session_id": self.history.session_id,
                "configuration_digest": self.configuration_digest,
                "turn": self._turn,
                "groups": {
                    key: {
                        "active": group.active,
                        "pending_call": group.pending_call,
                        "constraints": group.constraints,
                        "authority_sources": {
                            profile: list(getattr(node.sandbox, "authority_source_keys", ()))
                            for profile, node in group.nodes.items()
                        },
                    }
                    for key, group in self.groups.items()
                },
                "run_state": self.pending_run.data if self.pending_run is not None else None,
            },
        )

    async def aclose(self):
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await await_owned_task(self._close_task)

    async def _close(self):
        async with self._lock:
            self._closed = True
            errors = []

            def authority_depth(node):
                depth = 0
                parent = getattr(node.sandbox, "authority_parent", None)
                while parent is not None:
                    depth += 1
                    parent = parent.authority_parent
                return depth

            # A parent's close revokes descendant admission. Keep it available
            # until each child's Memory, final snapshot and MCP cleanup settle.
            for node in sorted(self.nodes.values(), key=authority_depth, reverse=True):
                if node.sandbox is not None:
                    try:
                        with node.scope():
                            await node.sandbox.aclose()
                    except Exception as error:
                        errors.append(error)
                if node.close is not None:
                    try:
                        await node.close()
                    except Exception as error:
                        errors.append(error)
            for key, group in self.groups.items():
                if key != "root":
                    group.history.close()
            if errors:
                raise ExceptionGroup("native agent workspace cleanup failed", errors)
