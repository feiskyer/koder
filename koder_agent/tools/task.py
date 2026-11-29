"""Task delegation operations."""

import asyncio
import logging
import os
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Annotated, List, Union

from agents import RunConfig, Runner
from pydantic import BaseModel, Field

from ..core.constants import get_max_turns
from ..core.usage_collector import SUBAGENT, usage_operation
from ..harness.config.task_delegate_limits import (
    DEFAULT_TASK_DELEGATE_BATCH_SIZE,
    HARD_MAX_TASK_DELEGATE_BATCH_SIZE,
    TASK_DELEGATE_MAX_BATCH_SIZE_ENV,
    TASK_DELEGATE_MAX_CONCURRENCY_ENV,
    parse_task_delegate_limit,
)
from ..harness.config.task_delegate_limits import (
    DEFAULT_TASK_DELEGATE_MAX_CONCURRENCY as DEFAULT_TASK_DELEGATE_MAX_CONCURRENCY,
)
from ..harness.execution_context import get_execution_cwd
from .compat import function_tool
from .skill_context import skill_run_scope
from .tool_search import deferred_tool_scope

TASK_DELEGATE_CHILD_RESULT_MAX_CHARS = 10_000
TASK_DELEGATE_AGGREGATE_MAX_CHARS = 30_000
TASK_DELEGATE_DESCRIPTION_MAX_CHARS = 500
# Fixed so sibling delegates without an agent_type share one cacheable
# instructions prefix; each task's description leads its first user message.
TASK_DELEGATE_CHILD_INSTRUCTIONS = """You are a task agent handling the task given in the first user message.

You have access to tools to help complete this task effectively.
Be concise and focused on the specific task at hand.
Return your findings or results directly without unnecessary explanation."""

logger = logging.getLogger(__name__)


class TaskModel(BaseModel):
    description: str
    prompt: str
    agent_type: str | None = None


TaskBatch = Annotated[
    List[TaskModel],
    Field(min_length=1, max_length=HARD_MAX_TASK_DELEGATE_BATCH_SIZE),
]
TaskInput = Union[TaskBatch, TaskModel]


class TaskDelegateModel(BaseModel):
    tasks: TaskInput


@dataclass(frozen=True)
class TaskDelegateLimits:
    max_batch_size: int
    max_concurrency: int


def resolve_task_delegate_max_batch_size() -> int:
    """Resolve the effective accepted task delegation batch size."""
    env_value = os.environ.get(TASK_DELEGATE_MAX_BATCH_SIZE_ENV)
    if env_value is not None:
        return parse_task_delegate_limit(
            env_value,
            source=TASK_DELEGATE_MAX_BATCH_SIZE_ENV,
        )

    from ..harness.config.service import RuntimeConfigService

    configured = RuntimeConfigService().load().harness.task_delegate_max_batch_size
    return parse_task_delegate_limit(
        configured,
        source="harness.task_delegate_max_batch_size",
    )


def resolve_task_delegate_limits() -> TaskDelegateLimits:
    """Resolve and validate effective batch and concurrency limits."""
    from ..harness.config.service import RuntimeConfigService

    harness_config = RuntimeConfigService().load().harness
    batch_value = os.environ.get(
        TASK_DELEGATE_MAX_BATCH_SIZE_ENV,
        harness_config.task_delegate_max_batch_size,
    )
    concurrency_value = os.environ.get(
        TASK_DELEGATE_MAX_CONCURRENCY_ENV,
        harness_config.task_delegate_max_concurrency,
    )
    batch_source = (
        TASK_DELEGATE_MAX_BATCH_SIZE_ENV
        if TASK_DELEGATE_MAX_BATCH_SIZE_ENV in os.environ
        else "harness.task_delegate_max_batch_size"
    )
    concurrency_source = (
        TASK_DELEGATE_MAX_CONCURRENCY_ENV
        if TASK_DELEGATE_MAX_CONCURRENCY_ENV in os.environ
        else "harness.task_delegate_max_concurrency"
    )
    max_batch_size = parse_task_delegate_limit(batch_value, source=batch_source)
    max_concurrency = parse_task_delegate_limit(
        concurrency_value,
        source=concurrency_source,
    )
    if max_concurrency > max_batch_size:
        raise ValueError(
            "Invalid task delegation configuration: "
            f"{concurrency_source} ({max_concurrency}) must be less than or equal to "
            f"{batch_source} ({max_batch_size})"
        )
    return TaskDelegateLimits(
        max_batch_size=max_batch_size,
        max_concurrency=max_concurrency,
    )


def _bounded_report_text(value: object, max_chars: int, *, label: str) -> str:
    """Bound report text with exact original/omitted character metadata."""
    text = value if isinstance(value, str) else str(value)
    total = len(text)
    if total <= max_chars:
        return text
    if max_chars <= 0:
        return ""

    marker = f"\n...[{label} truncated: original {total} characters]...\n"
    for _ in range(3):
        content_budget = max(0, max_chars - len(marker))
        omitted = total - content_budget
        updated = f"\n...[{label} truncated: omitted {omitted} of {total} characters]...\n"
        if updated == marker:
            break
        marker = updated

    if len(marker) >= max_chars:
        return marker[:max_chars]
    content_budget = max_chars - len(marker)
    head_length = (content_budget * 7) // 10
    tail_length = content_budget - head_length
    tail = text[-tail_length:] if tail_length else ""
    return "".join((text[:head_length], marker, tail))


def _result_budgets(display_descriptions: list[str]) -> list[int]:
    """Allocate bounded child-result space while retaining every task section."""
    if len(display_descriptions) == 1:
        prefix = f"Delegated task '{display_descriptions[0]}' completed successfully:\n\n"
        return [
            min(
                TASK_DELEGATE_CHILD_RESULT_MAX_CHARS,
                max(0, TASK_DELEGATE_AGGREGATE_MAX_CHARS - len(prefix)),
            )
        ]

    report_header = "# Delegated Tasks Results\n\n"
    section_prefixes = [
        f"## Task {index}: {description}\n\n"
        for index, description in enumerate(display_descriptions, 1)
    ]
    fixed_size = len(report_header) + sum(len(prefix) + 2 for prefix in section_prefixes)
    available = max(0, TASK_DELEGATE_AGGREGATE_MAX_CHARS - fixed_size)
    base, remainder = divmod(available, len(display_descriptions))
    return [
        min(TASK_DELEGATE_CHILD_RESULT_MAX_CHARS, base + (index < remainder))
        for index in range(len(display_descriptions))
    ]


async def _drain_child_tasks(child_tasks: list[asyncio.Task]) -> None:
    """Wait for child cancellation and cleanup despite repeated parent cancellation."""
    drain = asyncio.gather(*child_tasks, return_exceptions=True)
    while not drain.done():
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            continue
    drain.result()


async def _task_delegate_impl(tasks: TaskInput) -> str:
    """Delegate one or more tasks and return their input-ordered results."""
    from .todo import (
        TodoRuntimeIdentity,
        TodoStore,
        get_todo_store_or_none,
        reset_todo_context,
        set_todo_context,
    )

    direct_todo_token = None
    if get_todo_store_or_none() is None:
        direct_todo_token = set_todo_context(
            TodoStore(
                TodoRuntimeIdentity(
                    session_id="__direct__",
                    agent_id="task_delegate",
                    run_id=f"task-delegate-{uuid.uuid4().hex}",
                )
            )
        )

    try:
        limits = resolve_task_delegate_limits()
        task_list = [tasks] if isinstance(tasks, TaskModel) else list(tasks)

        if not task_list:
            raise ValueError("task_delegate requires at least one task")
        if len(task_list) > limits.max_batch_size:
            raise ValueError(
                f"task_delegate batch size {len(task_list)} exceeds the configured "
                f"maximum of {limits.max_batch_size}"
            )

        display_descriptions = [
            _bounded_report_text(
                task.description,
                TASK_DELEGATE_DESCRIPTION_MAX_CHARS,
                label="task description",
            )
            for task in task_list
        ]
        result_budgets = _result_budgets(display_descriptions)
        semaphore = asyncio.Semaphore(limits.max_concurrency)
        from ..core.display_context import current_tool_display_call

        parent_display_call = current_tool_display_call()
        parent_call_id = (
            parent_display_call.call_id
            if parent_display_call is not None and parent_display_call.tool_name == "task_delegate"
            else None
        )
        display_group_id = f"task-delegate-{uuid.uuid4().hex}"

        async def run_single_task(index: int, task: TaskModel) -> tuple[str, str]:
            with deferred_tool_scope():
                return await run_scoped_task(index, task)

        async def run_scoped_task(index: int, task: TaskModel) -> tuple[str, str]:
            """Run a single task and return (description, result)."""
            description = display_descriptions[index]
            result_budget = result_budgets[index]
            async with semaphore:
                delegated_agent = None
                delegated_session = None
                display_hooks = None
                display_status = "failed"
                display_detail = None
                permission_token = None
                todo_token = None
                primary_error: BaseException | None = None
                sandbox = None
                composition = None
                workflow = None
                sandbox_settings_token = None
                had_handled_error = False

                def bounded_outcome(value) -> tuple[str, str]:
                    from ..harness.sandbox.run_state import PausedSandboxRun

                    text = _bounded_report_text(value, result_budget, label="task result")
                    if isinstance(value, PausedSandboxRun):
                        text = PausedSandboxRun(
                            text, session_id=value.session_id, resumable=value.resumable
                        )
                    return (
                        description,
                        text,
                    )

                try:
                    try:
                        from ..agentic import create_dev_agent, get_subagent_display_hooks
                        from ..agentic.prompt_cache import task_delegate_prompt_cache_key
                        from ..agentic.request_context import (
                            build_request_context,
                            forget_prompt_cache_owner,
                            request_context_scope,
                        )
                        from ..core.session import EnhancedSQLiteSession
                        from ..harness.agents.definitions import (
                            build_agent_system_prompt,
                            filter_tools_for_agent_definition,
                            get_agent_definitions,
                            resolve_agent_definition,
                            resolve_agent_mcp_server_configs,
                            resolve_agent_model,
                        )
                        from ..harness.agents.hooks import SubagentLifecycleHooks
                        from ..harness.agents.runtime_context import (
                            agent_session_scope,
                        )
                        from ..harness.agents.service import (
                            _cleanup_agent_mcp_servers,
                            _deny_approver,
                        )
                        from ..harness.plan.mode import PlanModeService
                        from ..utils.async_tasks import run_sync_owned
                        from . import get_all_tools
                        from .permission_context import (
                            get_tool_permission_context,
                            reset_tool_permission_context,
                            subagent_permission_scope,
                        )
                        from .plan_mode import plan_service_scope
                        from .todo import get_todo_store

                        agent_definitions = get_agent_definitions(cwd=get_execution_cwd())
                        display_hooks = get_subagent_display_hooks(
                            group_id=display_group_id,
                            agent_id=f"{display_group_id}:{index}",
                            label=description,
                            parent_call_id=parent_call_id,
                            order=index,
                        )
                        selected_agent = None
                        if task.agent_type:
                            selected_agent = resolve_agent_definition(
                                task.agent_type, agent_definitions
                            )
                            if selected_agent is None:
                                return description, _bounded_report_text(
                                    f"Error: unknown agent type {task.agent_type}",
                                    result_budget,
                                    label="task result",
                                )

                        native_edges = selected_agent is not None and bool(
                            selected_agent.handoffs or selected_agent.agent_tools
                        )

                        spawning_tools = frozenset({"agent_tool", "task_delegate"})
                        tools = [
                            tool for tool in get_all_tools() if tool.name not in spawning_tools
                        ]
                        if selected_agent is not None:
                            tools = filter_tools_for_agent_definition(selected_agent, tools)

                        from ..harness.sandbox_settings import (
                            agent_sandbox_options,
                            create_sandbox_for_agent,
                            inherited_settings_origin,
                            reset_sandbox_settings_context,
                            set_sandbox_settings_context,
                        )

                        settings_origin = inherited_settings_origin(get_execution_cwd())
                        sandbox_settings_token = set_sandbox_settings_context(
                            get_execution_cwd(),
                            settings_origin=settings_origin,
                            overrides=getattr(selected_agent, "sandbox", None),
                        )

                        sandbox = await create_sandbox_for_agent(
                            origin=get_execution_cwd(),
                            history=None,
                            tools=tools,
                            **agent_sandbox_options(selected_agent),
                        )
                        workflow = sandbox

                        delegated_agent = await create_dev_agent(
                            tools,
                            name=(
                                selected_agent.agent_type
                                if selected_agent
                                else "general-purpose"
                                if sandbox is not None
                                else f"Delegated Agent - {task.description[:30]}..."
                            ),
                            instructions_override=(
                                build_agent_system_prompt(selected_agent, cwd=get_execution_cwd())
                                if selected_agent is not None
                                else TASK_DELEGATE_CHILD_INSTRUCTIONS
                            ),
                            model_override=resolve_agent_model(selected_agent),
                            extra_mcp_server_configs=(
                                resolve_agent_mcp_server_configs(selected_agent)
                                if selected_agent is not None
                                else None
                            ),
                            tool_filter=(
                                partial(filter_tools_for_agent_definition, selected_agent)
                                if selected_agent is not None
                                else None
                            ),
                            **({"sandbox": sandbox} if sandbox is not None else {}),
                        )
                        # Each delegate starts a fresh model conversation. Its
                        # file-read evidence must belong to that conversation,
                        # never the parent binding inherited by asyncio tasks.
                        delegated_session = EnhancedSQLiteSession(
                            session_id=f"task-{uuid.uuid4().hex}",
                            db_path=None if sandbox is not None or native_edges else ":memory:",
                        )
                        if sandbox is not None:
                            sandbox.bind_history(delegated_session)
                            await EnhancedSQLiteSession.record_session_cwd(
                                delegated_session.session_id,
                                str(get_execution_cwd()),
                                db_path=delegated_session.db_path,
                            )
                            await EnhancedSQLiteSession.record_session_agent(
                                delegated_session.session_id,
                                selected_agent.agent_type if selected_agent else "general-purpose",
                                db_path=delegated_session.db_path,
                            )
                        # Shares no history with the parent: its own session key
                        # (design 4.4, D2), never the parent's.
                        prompt_cache = build_request_context(
                            owner_id=delegated_session.session_id,
                            model=getattr(delegated_agent, "model", None),
                            cache_key=task_delegate_prompt_cache_key(delegated_session.session_id),
                            model_settings=getattr(delegated_agent, "model_settings", None),
                        )

                        # Routed to the main session's approval queue only on
                        # a managed channel (next renderer); otherwise denied.
                        permission_token = subagent_permission_scope(
                            deny_approver=_deny_approver,
                            requester_label=description,
                            requester_id=f"{display_group_id}:{index}",
                        )
                        parent_identity = get_todo_store().identity
                        todo_token = set_todo_context(
                            TodoStore(
                                TodoRuntimeIdentity(
                                    session_id=parent_identity.session_id,
                                    agent_id=(
                                        selected_agent.agent_type
                                        if selected_agent
                                        else "delegated-task"
                                    ),
                                    run_id=f"task-{uuid.uuid4().hex}",
                                )
                            )
                        )
                        try:
                            if native_edges:
                                from ..harness.agents.native_graph import create_native_graph

                                composition = await create_native_graph(
                                    definition=selected_agent,
                                    root_agent=delegated_agent,
                                    root_sandbox=sandbox,
                                    origin=get_execution_cwd(),
                                    settings_origin=settings_origin,
                                    history=delegated_session,
                                    definitions=agent_definitions,
                                )
                                workflow = composition
                                delegated_agent = composition.active_agent
                                await EnhancedSQLiteSession.record_session_cwd(
                                    delegated_session.session_id,
                                    str(get_execution_cwd()),
                                    db_path=delegated_session.db_path,
                                )
                                await EnhancedSQLiteSession.record_session_agent(
                                    delegated_session.session_id,
                                    selected_agent.agent_type,
                                    db_path=delegated_session.db_path,
                                )
                            if selected_agent is not None and selected_agent.max_turns:
                                max_turns = selected_agent.max_turns
                            else:
                                max_turns = get_max_turns()
                            scoped_plan = PlanModeService()
                            if (
                                selected_agent is not None
                                and selected_agent.permission_mode == "plan"
                            ):
                                scoped_plan.enter_plan_mode(permission_mode="plan")
                            active_perm_ctx = get_tool_permission_context()
                            lifecycle_hooks = (
                                SubagentLifecycleHooks(
                                    agent_definition=selected_agent,
                                    cwd=get_execution_cwd(),
                                    wrapped_hooks=display_hooks,
                                    permission_service=(
                                        active_perm_ctx.permission_service
                                        if active_perm_ctx is not None
                                        else None
                                    ),
                                )
                                if selected_agent is not None
                                else display_hooks
                            )
                            # Recorded for the parent session's owner as subagent
                            # requests, outside the parent's own run.
                            with (
                                plan_service_scope(scoped_plan),
                                agent_session_scope(delegated_session),
                                skill_run_scope(lifecycle_hooks) as run_hooks,
                                usage_operation(SUBAGENT, agent_run=True),
                                request_context_scope(prompt_cache),
                                composition.invocation()
                                if composition is not None
                                else nullcontext(),
                            ):
                                if composition is not None:
                                    run_hooks = composition.runner_hooks(run_hooks)
                                result = await Runner.run(
                                    delegated_agent,
                                    (
                                        task.prompt
                                        if selected_agent is not None
                                        else f"Task: {task.description}\n\n{task.prompt}"
                                    ),
                                    session=delegated_session,
                                    max_turns=max_turns,
                                    run_config=await workflow.run_config()
                                    if workflow is not None
                                    else RunConfig(),
                                    hooks=run_hooks,
                                )
                                notice = (
                                    await workflow.capture_result(result, agent=delegated_agent)
                                    if workflow is not None
                                    else None
                                )
                            if notice:
                                from ..harness.sandbox.run_state import PausedSandboxRun

                                task_result = PausedSandboxRun(
                                    f"Sandbox child paused; resume with /resume {delegated_session.session_id}\n"
                                    + notice,
                                    session_id=delegated_session.session_id,
                                )
                                display_status = "awaiting_approval"
                            else:
                                task_result = result.final_output
                                display_status = "completed"
                        finally:
                            if todo_token is not None:
                                reset_todo_context(todo_token)
                                todo_token = None
                            if permission_token is not None:
                                reset_tool_permission_context(permission_token)
                                permission_token = None
                            forget_prompt_cache_owner(delegated_session.session_id)

                        outcome = bounded_outcome(task_result)

                    except Exception as exc:
                        if workflow is not None:
                            await workflow.capture_failure(exc)
                        had_handled_error = True
                        display_detail = str(exc)
                        outcome = bounded_outcome(f"Error: {exc}")
                except BaseException as exc:
                    if workflow is not None:
                        await workflow.capture_failure(exc)
                    primary_error = exc
                    display_status = (
                        "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
                    )
                    display_detail = str(exc)
                    raise
                finally:
                    try:
                        cleanup_error: BaseException | None = None
                        try:
                            if todo_token is not None:
                                reset_todo_context(todo_token)
                            if permission_token is not None:
                                reset_tool_permission_context(permission_token)
                            if delegated_agent is not None and composition is None:
                                await _cleanup_agent_mcp_servers(
                                    delegated_agent,
                                    propagate_cancellation=primary_error is None,
                                )
                        except BaseException as exc:
                            cleanup_error = exc
                        try:
                            if workflow is not None:
                                await workflow.aclose()
                        except BaseException as exc:
                            if cleanup_error is None:
                                cleanup_error = exc
                        try:
                            if delegated_session is not None:
                                await run_sync_owned(delegated_session.close)
                        except BaseException as exc:
                            if cleanup_error is None:
                                raise
                            if isinstance(cleanup_error, Exception) and not isinstance(
                                exc, Exception
                            ):
                                # A newly requested cancellation/exit outranks
                                # an ordinary earlier cleanup failure.
                                raise exc from cleanup_error
                            logger.debug(
                                "Suppressed delegated-session close failure while preserving %s",
                                type(cleanup_error).__name__,
                                exc_info=True,
                            )
                        if cleanup_error is not None:
                            # A first cancellation from MCP cleanup must not
                            # become a normal error or a later cancellation.
                            raise cleanup_error
                    except BaseException as exc:
                        if primary_error is not None:
                            logger.debug(
                                "Suppressed delegated-agent cleanup failure while preserving %s",
                                type(primary_error).__name__,
                                exc_info=True,
                            )
                        elif had_handled_error and not isinstance(exc, asyncio.CancelledError):
                            logger.debug(
                                "Suppressed delegated-agent cleanup failure after task error",
                                exc_info=True,
                            )
                        else:
                            display_status = (
                                "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
                            )
                            display_detail = str(exc)
                            raise
                    finally:
                        if sandbox_settings_token is not None:
                            reset_sandbox_settings_context(sandbox_settings_token)
                        if display_hooks is not None:
                            display_hooks.finish(display_status, display_detail)
                return outcome

        child_tasks = [
            asyncio.create_task(run_single_task(index, task), name=f"task-delegate:{index}")
            for index, task in enumerate(task_list)
        ]
        try:
            # Unlike gather(), a child whose own run was cancelled does not
            # cancel its siblings or leak a CancelledError into a parent that
            # is not itself being cancelled; it is reported as cancelled.
            pending = set(child_tasks)
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
                for child_task in done:
                    if not child_task.cancelled() and child_task.exception() is not None:
                        raise child_task.exception()
        except BaseException:
            for child_task in child_tasks:
                if not child_task.done() and child_task.cancelling() == 0:
                    child_task.cancel()
            await _drain_child_tasks(child_tasks)
            raise
        results = [
            (
                (
                    display_descriptions[index],
                    _bounded_report_text(
                        "Cancelled: the delegated task was cancelled before it finished.",
                        result_budgets[index],
                        label="task result",
                    ),
                )
                if child_task.cancelled()
                else child_task.result()
            )
            for index, child_task in enumerate(child_tasks)
        ]

        if len(results) == 1:
            description, result = results[0]
            from ..harness.sandbox.run_state import PausedSandboxRun

            if isinstance(result, PausedSandboxRun):
                return f"Delegated task '{description}' is awaiting approval:\n\n{result}"
            return f"Delegated task '{description}' completed successfully:\n\n{result}"

        report_parts = ["# Delegated Tasks Results\n\n"]
        for index, (description, result) in enumerate(results, 1):
            report_parts.extend((f"## Task {index}: {description}\n\n", result, "\n\n"))
        return "".join(report_parts)

    except Exception as exc:
        return f"Error delegating tasks: {exc}"
    finally:
        if direct_todo_token is not None:
            reset_todo_context(direct_todo_token)


@function_tool
async def task_delegate(tasks: TaskInput) -> str:
    """Delegate one or more tasks to sub-agents and wait for their results.

    Tasks in one call run in parallel, and the call returns only after all of
    them finish. Sub-agents cannot see this conversation, so each prompt must be
    self-contained: include the goal, file paths, constraints, and expected output.
    Use agent_tool with run_in_background=true instead when the caller has other
    work to do while a task runs. Do small directed lookups locally; review the
    returned work before integrating it.

    Args:
        tasks: Task or list of tasks; each has description (short label),
            prompt (full self-contained instructions), and optional agent_type
            (a named agent definition to use instead of the default)
    """
    return await _task_delegate_impl(tasks)


def _set_task_delegate_schema_limit(limit: int) -> None:
    tasks_schema = task_delegate.params_json_schema["properties"]["tasks"]
    array_schema = next(branch for branch in tasks_schema["anyOf"] if branch.get("type") == "array")
    array_schema["maxItems"] = limit


def refresh_task_delegate_schema_limit(*, strict: bool = True) -> int:
    """Refresh model-visible maxItems without making tool registration fragile."""
    try:
        limit = resolve_task_delegate_max_batch_size()
    except Exception:
        _set_task_delegate_schema_limit(DEFAULT_TASK_DELEGATE_BATCH_SIZE)
        if strict:
            raise
        return DEFAULT_TASK_DELEGATE_BATCH_SIZE
    _set_task_delegate_schema_limit(limit)
    return limit


_set_task_delegate_schema_limit(DEFAULT_TASK_DELEGATE_BATCH_SIZE)
