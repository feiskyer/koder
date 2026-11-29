"""Agent scheduler for managing agent execution."""

import asyncio
import contextvars
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

from agents import (
    AgentUpdatedStreamEvent,
    RawResponsesStreamEvent,
    RunConfig,
    RunItemStreamEvent,
    Runner,
    ToolCallItem,
    ToolCallOutputItem,
)
from openai.types.responses import ResponseFunctionToolCall
from openai.types.responses.response_text_delta_event import ResponseTextDeltaEvent
from rich.console import Group
from rich.live import Live
from rich.text import Text

from ..agentic import ApprovalHooks, create_dev_agent, get_display_hooks
from ..agentic.api_errors import ApiErrorCategory, classify_api_error
from ..agentic.prefix_diagnostics import PrefixCounts
from ..agentic.prompt_cache import (
    PromptCacheConfigError,
    caller_cache_fields,
    session_prompt_cache_key,
)
from ..agentic.prompt_render import canonical_json, strip_cache_markers
from ..agentic.request_context import (
    RequestContext,
    build_request_context,
    claim_prompt_cache_owner,
    declare_prefix_event,
    forget_prompt_cache_owner,
    owner_prefix_counts,
    prompt_cache_error_hint,
    prompt_cache_state,
    request_context_scope,
)
from ..core.constants import get_max_turns, get_turn_timeout
from ..core.display_context import (
    SubagentDisplayEvent,
    console_output_enabled,
    console_output_scope,
    subagent_display_scope,
)
from ..core.goal_prompts import GOAL_CONTEXT_MARKER
from ..core.goal_runtime import GoalRuntime
from ..core.goals import GoalStore
from ..core.keyboard_listener import escape_listener, iter_with_cancellation
from ..core.legacy_sessions import LegacySessionMigrationError
from ..core.queued_input import QueuedInputManager, wrap_function_tool_for_queued_input
from ..core.session import EnhancedSQLiteSession, migrate_legacy_sessions
from ..core.streaming_display import StreamingDisplayManager
from ..core.terminal_reflow import print_reflowable
from ..core.turn_cancellation import (
    TurnCancellationScope,
    await_with_turn_cancellation,
    current_turn_cancellation_scope,
    reset_turn_cancellation_scope,
    set_turn_cancellation_scope,
)
from ..core.usage_accounting import RequestUsageRecord, normalize_responses_usage
from ..core.usage_collector import (
    COMPACTION,
    MAIN,
    MEMORY_EXTRACTION,
    MEMORY_RETRIEVAL,
    TITLE,
    UsageOwner,
    UsageScope,
    context_with_usage_scope,
    current_usage_scope,
)
from ..core.usage_collector import usage_scope as bind_usage_scope
from ..core.usage_tracker import session_usage_tracker, usage_snapshot_path
from ..core.working_indicator import working_indicator
from ..harness.agents.definitions import (
    AgentDefinition,
    build_agent_system_prompt,
    filter_tools_for_agent_definition,
    resolve_agent_mcp_server_configs,
    resolve_agent_model,
)
from ..harness.agents.hooks import SubagentLifecycleHooks
from ..harness.agents.runtime_context import (
    reset_agent_service_provider,
    reset_agent_session,
    set_agent_service_provider,
    set_agent_session,
)
from ..harness.config.service import RuntimeConfigService
from ..harness.memory.auto_compact import AutoCompactManager
from ..harness.memory.budget import (
    ContextPreflightError,
    ContextPreflightEstimate,
    estimate_context_preflight,
    estimate_message_tokens,
    estimate_messages_tokens,
)
from ..harness.memory.compact import (
    SideJobReply,
    SideJobUnavailableError,
    build_compacted_session_items,
    compactable_session_items,
    compacted_head_count,
    compacted_prompt_layout,
    llm_compact_messages,
    replayable_session_items,
)
from ..harness.memory.extraction import llm_extract_memories
from ..harness.memory.post_compact import PostCompactRepair
from ..harness.memory.session_memory import SessionMemoryManager
from ..harness.permissions.rule_sources import (
    reset_permission_session_id,
    set_permission_session_id,
)
from ..harness.plugins.context import (
    get_plugin_root,
    plugin_root_scope,
    reset_plugin_root,
    set_plugin_root,
)
from ..harness.prompt_context import (
    MEMORY_CONTEXT_MARKER,
    PreparedUserTurn,
    PromptLayout,
    assemble_user_turn,
    confirmed_layout,
    prepare_user_turn,
    task_view,
)
from ..harness.reasoning_display import normalize_reasoning_display_mode
from ..providers.stream_integrity import is_truncated_stream_error
from ..tools import BackgroundShellManager, get_all_tools
from ..tools.goal import reset_goal_context, set_goal_context
from ..tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from ..tools.skill_context import skill_invocation_scope, skill_run_scope
from ..tools.todo import (
    TodoRuntimeIdentity,
    TodoStore,
    reset_todo_context,
    set_todo_context,
)
from ..utils.async_tasks import await_owned_task as _await_owned_task
from ..utils.async_tasks import run_sync_owned
from ..utils.client import get_configured_context_window, get_model_name, get_small_model_name
from ..utils.model_info import get_maximum_output_tokens
from ..utils.terminal_theme import get_adaptive_console

logger = logging.getLogger(__name__)

console = get_adaptive_console()
# Upper bound on how long shutdown waits for an in-flight title call.
TITLE_SHUTDOWN_GRACE_SECONDS = 2.0
# Upper bound on how long retiring a session waits for its memory extraction
# before cancelling it (design 7.4).
SESSION_MEMORY_SHUTDOWN_GRACE_SECONDS = 2.0
# Recent runs whose SDK usage aggregate disagreed with their observed requests.
USAGE_MISMATCH_HISTORY = 32


_AUTO_COMPACT_FAILED = "Auto-compaction failed ({reason}); full conversation kept."


def _print_scheduler_status(message: str) -> None:
    if console_output_enabled():
        console.print(Text(message, style="dim"))
    else:
        # Preserve useful diagnostics without contaminating a JSON/JSONL stream.
        print(message, file=sys.stderr)


def _print_scheduler_notice(message: str) -> None:
    """Show a notice on an interactive terminal; otherwise use stderr, never stdout."""
    if console_output_enabled() and console.is_terminal:
        console.print(Text(message, style="dim"))
    else:
        print(message, file=sys.stderr)


def _aggregate_usage_fields(usage: Any) -> dict[str, Any]:
    """An SDK usage aggregate's numeric counters in Responses shape; others stay absent."""

    def number(container: Any, name: str) -> int | None:
        value = getattr(container, name, None)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return {
        "input_tokens": number(usage, "input_tokens"),
        "output_tokens": number(usage, "output_tokens"),
        "input_tokens_details": {
            "cached_tokens": number(input_details, "cached_tokens"),
            "cache_write_tokens": number(input_details, "cache_write_tokens"),
        },
        "output_tokens_details": {"reasoning_tokens": number(output_details, "reasoning_tokens")},
    }


@dataclass(frozen=True)
class UsageMismatch:
    """A run whose SDK usage aggregate disagrees with its observed requests.

    ``observed`` sums the run's requests the SDK received and ``sdk`` holds the
    aggregate, for each counter known on both sides; ``mismatched`` names the
    counters that differ. A diagnostic only: the observed requests are billed
    and the aggregate is never added to them (design 5.1).
    """

    observed: dict[str, int]
    sdk: dict[str, int]
    mismatched: tuple[str, ...]


def _usage_mismatch(observed: list[RequestUsageRecord], usage: Any) -> UsageMismatch | None:
    """How a run's SDK usage aggregate disagrees with its observed requests, if it does.

    The aggregate holds only responses the SDK received, so only completed
    requests and those whose response went back to the SDK (a non-stream
    response that did not complete) are summed; requests that raised are not.
    A counter that a summed request did not report, or that the aggregate
    lacks, is unknown and not compared.
    """
    if usage is None:
        return None
    fields = _aggregate_usage_fields(usage)
    details = fields["input_tokens_details"]
    # Each aggregate counter with the request-record field it sums.
    counters = {
        "input_tokens": (fields["input_tokens"], "input_total"),
        "cached_tokens": (details["cached_tokens"], "cache_read"),
        "cache_write_tokens": (details["cache_write_tokens"], "cache_write"),
        "output_tokens": (fields["output_tokens"], "output_total"),
    }
    received = [
        record
        for record in observed
        if record.status == "completed" or getattr(record, "response_returned", False)
    ]
    observed_totals: dict[str, int] = {}
    sdk_totals: dict[str, int] = {}
    for counter, (aggregate, field_name) in counters.items():
        values = [getattr(record, field_name) for record in received]
        if aggregate is None or None in values:
            continue
        observed_totals[counter] = sum(values)
        sdk_totals[counter] = aggregate
    mismatched = tuple(
        counter for counter, total in observed_totals.items() if total != sdk_totals[counter]
    )
    return UsageMismatch(observed_totals, sdk_totals, mismatched) if mismatched else None


# Recalled memories enter the first turn as their own block, which starts with
# MEMORY_CONTEXT_MARKER (harness/prompt_context.py). The SDK persists the run
# input verbatim, so legacy string turns that start with it stay filtered from
# display and memory extraction.

# Marker prefixed to hidden goal-continuation prompts so display filtering can
# recognize them (same convention as MEMORY_CONTEXT_MARKER). The prompt itself
# is persisted into session history by the SDK like any other run input.
GOAL_CONTINUATION_MARKER = GOAL_CONTEXT_MARKER

# Backstop for the automatic goal-continuation loop inside a single handle()
# call. Codex's loop is purely status-driven (budget crossing, update_goal, or
# an error terminates it); this cap only guards against a model that never
# calls update_goal on an unbudgeted goal.
DEFAULT_GOAL_MAX_CONTINUATIONS = 25

# Cumulative-token backstop for the automatic goal-continuation loop. An
# unbudgeted ACTIVE goal never transitions to BUDGET_LIMITED, so the count cap
# alone can let a large number of continuation turns burn an unbounded number
# of tokens. This guard breaks the loop once the continuations have spent more
# than this many billable tokens (measured against a baseline captured before
# the loop). The count cap remains as a secondary backstop.
DEFAULT_GOAL_MAX_CONTINUATION_TOKENS = 400_000

SYNTHETIC_INTERRUPTION_MARKER = (
    "[Synthetic interruption marker] The previous assistant turn was interrupted after "
    "the completed tool call(s) above. No final assistant conclusion was produced."
)


def _goal_max_continuations() -> int:
    raw = os.environ.get("KODER_GOAL_MAX_CONTINUATIONS")
    if raw:
        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
    return DEFAULT_GOAL_MAX_CONTINUATIONS


def _goal_max_continuation_tokens() -> int:
    raw = os.environ.get("KODER_GOAL_MAX_CONTINUATION_TOKENS")
    if raw:
        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
    return DEFAULT_GOAL_MAX_CONTINUATION_TOKENS


class _GoalTurnLifecycle:
    """Finalize one scheduler turn exactly once and reset its execution contexts."""

    def __init__(self, scheduler: "AgentScheduler"):
        self.scheduler = scheduler
        self.error = False
        self.cancelled = False
        self.output = None
        self._managed_owner = None
        self._managed_scope = None
        self._finish_task: asyncio.Task[None] | None = None
        self._perm_token = None
        self._goal_token = None
        self._todo_token = None
        self._plugin_token = None
        self._agent_service_token = None
        self._agent_session_token = None
        self._permission_session_token = None
        self._sandbox_settings_token = None

    async def __aenter__(self) -> "_GoalTurnLifecycle":
        self.scheduler._last_turn_cancelled = False
        self.scheduler._last_turn_errored = False
        self.scheduler._last_turn_paused = False
        self.scheduler._last_sandbox_approvals = []
        try:
            if callable(inspect.getattr_static(self.scheduler, "_claim_managed_session", None)):
                self._managed_owner = self.scheduler._claim_managed_session()
                if self._managed_owner is not None:
                    self._managed_scope = self._managed_owner.scope()
                    self._managed_scope.__enter__()
                    self._managed_owner.start_turn()
            from ..harness.sandbox_settings import set_sandbox_settings_context

            self._sandbox_settings_token = set_sandbox_settings_context(
                getattr(self.scheduler, "project_root", None) or Path.cwd(),
                settings_origin=getattr(self.scheduler, "settings_origin", None),
                overrides=getattr(
                    getattr(self.scheduler, "agent_definition", None), "sandbox", None
                ),
            )
            self._plugin_token = set_plugin_root(self.scheduler.plugin_root)
            self._perm_token = set_tool_permission_context(
                self.scheduler.permission_service,
                approver=self.scheduler.approver,
            )
            self._goal_token = set_goal_context(self.scheduler.goal_runtime)
            self._todo_token = set_todo_context(self.scheduler.todo_store)
            self._agent_service_token = set_agent_service_provider(
                lambda scheduler=self.scheduler: scheduler.get_agent_service()
            )
            self._agent_session_token = set_agent_session(self.scheduler.session)
            # Session-scoped approvals (§13.2) key on this id; copied contexts
            # (subagents, background agents) inherit it (D3).
            self._permission_session_token = set_permission_session_id(
                getattr(self.scheduler.session, "session_id", None)
            )
            await self.scheduler.goal_runtime.on_turn_start(
                self.scheduler._goal_cumulative_tokens()
            )
        except BaseException as error:
            try:
                if self._managed_owner is not None:
                    self._managed_owner.finish_turn(
                        f"Agent setup failed ({type(error).__name__})",
                        error=not isinstance(error, asyncio.CancelledError),
                        cancelled=isinstance(error, asyncio.CancelledError),
                    )
            finally:
                self._reset_contexts()
            raise
        return self

    def mark_error(self) -> None:
        self.error = True
        self.scheduler._last_turn_errored = True

    def mark_cancelled(self) -> None:
        self.cancelled = True
        self.scheduler._last_turn_cancelled = True

    async def __aexit__(self, exc_type, _exc, _traceback) -> bool:
        if exc_type is not None:
            if self.output is None:
                self.output = f"Agent turn failed ({exc_type.__name__})"
            if issubclass(exc_type, asyncio.CancelledError):
                self.mark_cancelled()
            else:
                self.mark_error()
        try:
            await self.finish()
        finally:
            self._reset_contexts()
        return False

    async def finish(self) -> None:
        if self._finish_task is None:
            # Some paths return diagnostics or partial text instead of raising.
            # Freeze their status before releasing ownership of this turn.
            async def finish_owned():
                await self.scheduler._finish_goal_turn(
                    error=self.error or self.scheduler._last_turn_errored,
                    cancelled=self.cancelled or self.scheduler._last_turn_cancelled,
                )
                if self._managed_owner is not None:
                    self._managed_owner.finish_turn(
                        str(self.output) if self.output is not None else None,
                        paused=self.scheduler._last_turn_paused,
                        error=self.error or self.scheduler._last_turn_errored,
                        cancelled=self.cancelled or self.scheduler._last_turn_cancelled,
                    )

            self._finish_task = asyncio.create_task(finish_owned())
        await _await_owned_task(self._finish_task)

    def _reset_contexts(self) -> None:
        if self._sandbox_settings_token is not None:
            from ..harness.sandbox_settings import reset_sandbox_settings_context

            reset_sandbox_settings_context(self._sandbox_settings_token)
            self._sandbox_settings_token = None
        if self._permission_session_token is not None:
            reset_permission_session_id(self._permission_session_token)
            self._permission_session_token = None
        if self._agent_session_token is not None:
            reset_agent_session(self._agent_session_token)
            self._agent_session_token = None
        if self._agent_service_token is not None:
            reset_agent_service_provider(self._agent_service_token)
            self._agent_service_token = None
        if self._todo_token is not None:
            reset_todo_context(self._todo_token)
            self._todo_token = None
        if self._goal_token is not None:
            reset_goal_context(self._goal_token)
            self._goal_token = None
        if self._perm_token is not None:
            reset_tool_permission_context(self._perm_token)
            self._perm_token = None
        if self._plugin_token is not None:
            reset_plugin_root(self._plugin_token)
            self._plugin_token = None
        if self._managed_scope is not None:
            self._managed_scope.__exit__(None, None, None)
            self._managed_scope = None


async def _run_sync_and_join(function) -> Any:
    """Run blocking resource closure off-loop and join its one-shot owner thread."""
    result: list[Any] = []
    error: list[BaseException] = []

    def worker() -> None:
        try:
            result.append(function())
        except BaseException as exc:
            error.append(exc)

    thread = threading.Thread(
        target=worker,
        name="koder-resource-close",
        daemon=False,
    )
    thread.start()
    while thread.is_alive():
        await asyncio.sleep(0.01)
    thread.join()
    if error:
        raise error[0]
    return result[0] if result else None


@dataclass
class _HandoffToolItem:
    """Lightweight stand-in for a ToolCallItem during handoff events."""

    @dataclass
    class _RawItem:
        name: str = "agent_handoff"
        arguments: str = "{}"
        id: str = "handoff"

    raw_item: "_HandoffToolItem._RawItem" = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.raw_item is None:
            self.raw_item = self._RawItem()


@dataclass
class _HandoffOutputItem:
    """Lightweight stand-in for a ToolCallOutputItem during handoff events."""

    output: str = "Agent switched"
    tool_call_id: str = "handoff"


class StreamingOutputUI(Protocol):
    """The interactive TUI's per-turn stream port (semantic sections)."""

    def update_sections(self, manager: Any) -> None: ...

    def finish_sections(self, phase: Any = ..., *, notice: str | None = None) -> None: ...

    def set_final_text(self, text: str) -> None: ...


def _observe_presentation(callback, *args, **kwargs) -> bool:
    """Projection errors must not turn successful execution into a failed turn."""
    try:
        callback(*args, **kwargs)
        return True
    except Exception:
        logger.debug("Terminal presentation callback failed", exc_info=True)
        return False


def _stream_item_source_id(item) -> str | None:
    raw = getattr(item, "raw_item", None)
    identity = (
        raw.get("call_id") or raw.get("id")
        if isinstance(raw, dict)
        else getattr(raw, "call_id", None) or getattr(raw, "id", None)
    )
    return identity if isinstance(identity, str) and identity else None


def _error_status_code(error: Exception) -> int | None:
    """Best-effort HTTP status extraction from an exception."""
    if hasattr(error, "status_code"):
        return error.status_code
    if hasattr(error, "response") and hasattr(error.response, "status_code"):
        return error.response.status_code
    return None


def _is_context_overflow_error(error: Exception) -> bool:
    """Classify whether an exception is a context-window overflow."""
    classified = classify_api_error(error, status_code=_error_status_code(error))
    return classified.category == ApiErrorCategory.CONTEXT_OVERFLOW


def _format_execution_error(error: Exception) -> str:
    from ..utils.error_text import compact_error_details

    status_code = _error_status_code(error)

    classified = classify_api_error(error, status_code=status_code)
    if classified.category == ApiErrorCategory.UNKNOWN:
        details = compact_error_details(str(error))
        # An unexplained refusal of fields the user's endpoint declaration added.
        hint = prompt_cache_error_hint(error)
        return details if hint is None else f"{details}\n\n{hint}"
    if classified.category == ApiErrorCategory.GITHUB_COPILOT_AUTH:
        return classified.user_message
    return f"{classified.user_message}\n\nDetails: {compact_error_details(str(error))}"


# What happened / what to do, per category (§11.5). The raw chain stays in
# ExecutionErrorCopy.details, logs and the returned turn text.
_SWITCH_MODEL = "/model to switch"
_ERROR_COPY: dict[ApiErrorCategory, tuple[str, str]] = {
    ApiErrorCategory.RATE_LIMIT: (
        "Rate limited by provider",
        f"Wait a moment, then send again · {_SWITCH_MODEL}",
    ),
    ApiErrorCategory.OVERLOADED: ("Provider is overloaded", f"Try again shortly · {_SWITCH_MODEL}"),
    ApiErrorCategory.SERVER: ("Provider server error", f"Try again shortly · {_SWITCH_MODEL}"),
    ApiErrorCategory.AUTH: ("Authentication failed", "Check your API key, or run koder auth login"),
    ApiErrorCategory.PROVIDER_BINDING: (
        "Provider OAuth binding required",
        "Use /vault unlock, then /vault bind-provider <provider>",
    ),
    ApiErrorCategory.GITHUB_COPILOT_AUTH: (
        "GitHub Copilot sign-in expired",
        "Run koder auth login github_copilot, then send again",
    ),
    ApiErrorCategory.CONTEXT_OVERFLOW: ("Context window is full", "Run /compact, then send again"),
    ApiErrorCategory.TIMEOUT: ("Request timed out", "Send again · check your network or endpoint"),
    ApiErrorCategory.CONNECTION: (
        "Could not reach the provider",
        "Check your network and KODER_BASE_URL, then send again",
    ),
    ApiErrorCategory.MODEL_NOT_FOUND: ("Model not found", f"Check KODER_MODEL · {_SWITCH_MODEL}"),
    ApiErrorCategory.CONTENT_FILTER: (
        "Request blocked by content filter",
        "Rephrase the request and send again",
    ),
}
_UNKNOWN_ERROR_HINT = "Send again, or tell Koder what to do differently"
_ERROR_HEADLINE_LIMIT = 120
# "litellm.APIError: APIError: OpenAIException - " style wrapper prefixes.
_ERROR_PREFIX = re.compile(r"^\s*(?:(?:litellm\.)?\w*(?:Error|Exception)\s*(?::|-)\s*)+")
# Provider message embedded in an SDK repr, e.g. ``ResponseError(code=..., message='...')``.
_EMBEDDED_MESSAGE = re.compile(r"""\bmessage=(['"])(.+?)\1""")


@dataclass(frozen=True)
class ExecutionErrorCopy:
    """User-facing copy for a failed turn: what happened, what to do, raw details."""

    headline: str
    hint: str
    details: str

    @property
    def notice(self) -> str:
        return f"■ {self.headline}\n{self.hint}"


def _execution_error_copy(error: Exception) -> ExecutionErrorCopy:
    from ..utils.error_text import compact_error_details

    details = compact_error_details(str(error))
    if is_truncated_stream_error(error):
        # A 200 response cut off before its terminal chunk (D9); LiteLLM
        # wraps it as a 503 fallback error that would read as a server fault.
        return ExecutionErrorCopy(
            "Connection lost mid-response",
            "Send again · check your network or endpoint",
            details,
        )
    classified = classify_api_error(error, status_code=_error_status_code(error))
    copy = _ERROR_COPY.get(classified.category)
    if copy is None:
        first_line = next((line for line in details.splitlines() if line.strip()), "")
        embedded = _EMBEDDED_MESSAGE.search(first_line)
        if embedded and embedded.group(2).strip():
            # The provider's own words beat the SDK wrapper that would fill the line.
            first_line = embedded.group(2)
        summary = _ERROR_PREFIX.sub("", first_line).strip() or type(error).__name__
        headline = f"Request failed: {summary}"
        if len(headline) > _ERROR_HEADLINE_LIMIT:
            headline = headline[: _ERROR_HEADLINE_LIMIT - 1].rstrip() + "…"
        # Sending again would fail again when the endpoint refused declared cache fields.
        hint = prompt_cache_error_hint(error) or _UNKNOWN_ERROR_HINT
        return ExecutionErrorCopy(headline, hint, details)
    headline, hint = copy
    if classified.category == ApiErrorCategory.RATE_LIMIT:
        from ..agentic.agent import retry_after_seconds
        from ..ui.copy import format_duration

        wait = retry_after_seconds(error)
        if wait is not None and wait >= 1:
            seconds = int(wait + 0.5)
            when = f"{seconds}s" if seconds < 60 else format_duration(seconds)
            hint = f"Wait {when}, then send again · {_SWITCH_MODEL}"
    return ExecutionErrorCopy(headline, hint, details)


def _reasoning_stream_payload(event_data, mode: str) -> dict | None:
    """Return display payload for SDK reasoning stream events."""

    if mode == "off":
        return None

    event_type = getattr(event_data, "type", "")
    if event_type == "response.reasoning_summary_text.delta":
        text = getattr(event_data, "delta", "") or ""
        if not text:
            return None
        return {
            "kind": "summary",
            "text": text,
            "done": False,
            "item_id": getattr(event_data, "item_id", None),
            "output_index": getattr(event_data, "output_index", 0),
            "part_index": getattr(event_data, "summary_index", 0),
        }
    if event_type == "response.reasoning_summary_text.done":
        text = getattr(event_data, "text", "") or ""
        if not text:
            return None
        return {
            "kind": "summary",
            "text": text,
            "done": True,
            "item_id": getattr(event_data, "item_id", None),
            "output_index": getattr(event_data, "output_index", 0),
            "part_index": getattr(event_data, "summary_index", 0),
        }
    if mode != "full":
        return None
    if event_type == "response.reasoning_text.delta":
        text = getattr(event_data, "delta", "") or ""
        if not text:
            return None
        return {
            "kind": "text",
            "text": text,
            "done": False,
            "item_id": getattr(event_data, "item_id", None),
            "output_index": getattr(event_data, "output_index", 0),
            "part_index": getattr(event_data, "content_index", 0),
        }
    if event_type == "response.reasoning_text.done":
        text = getattr(event_data, "text", "") or ""
        if not text:
            return None
        return {
            "kind": "text",
            "text": text,
            "done": True,
            "item_id": getattr(event_data, "item_id", None),
            "output_index": getattr(event_data, "output_index", 0),
            "part_index": getattr(event_data, "content_index", 0),
        }
    return None


# A same-prefix side job's cache is cold once the main request it continues is
# older than this: the five-minute lifetime of the cache markers Koder renders
# (design 4.3), which is also the shortest in-memory retention of OpenAI's cache.
SIDE_JOB_CACHE_TTL_SECONDS = 300.0


def _item_field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _side_job_reply(response: Any, max_tokens: int) -> SideJobReply:
    """A side job's text, and whether it completed or asked for tools."""
    texts: list[str] = []
    tool_calls = 0
    complete = True
    for item in getattr(response, "output", None) or []:
        item_type = _item_field(item, "type")
        if _item_field(item, "status") == "incomplete":
            complete = False
        if item_type == "message":
            for part in _item_field(item, "content") or []:
                text = _item_field(part, "text")
                if _item_field(part, "type") == "output_text" and isinstance(text, str):
                    texts.append(text)
        elif isinstance(item_type, str) and item_type.endswith("_call"):
            tool_calls += 1
    output_tokens = getattr(getattr(response, "usage", None), "output_tokens", None)
    if (
        isinstance(output_tokens, int)
        and not isinstance(output_tokens, bool)
        and output_tokens >= max_tokens
    ):
        complete = False  # Stopped at its output cap, however the route reports the stop.
    return SideJobReply("".join(texts), complete=complete, tool_calls=tool_calls)


@dataclass(frozen=True)
class _SideJobRequest:
    """One prepared side-job request: the arguments of the agent model's ``get_response``."""

    context: RequestContext
    system_prompt: str | None
    input: list[Any]
    settings: Any
    tools: list[Any]
    output_schema: Any
    handoffs: list[Any]
    prompt: Any


class _MainSessionSideJob:
    """Same-prefix side jobs of one session's current agent (design 7.2.1).

    A side job continues the main lane's latest request snapshot: the session
    history prepared as the Runner prepares it, plus one appended user
    instruction. It is sent once through the agent's own model object with the
    agent's instructions, tools and settings as the Runner passes them, only
    ``max_tokens`` set, never through the Runner and never saved to the
    session. It renders in the side-job lane with the snapshot's cache key: a
    warm cache is read at the previous request's tail and nothing new is
    written. A snapshot older than :data:`SIDE_JOB_CACHE_TTL_SECONDS` is cold:
    without a cache read the request costs more than the flat summary, so it is
    unavailable unless ``allow_cold``, when the flat request cannot fit, and
    then takes the one-shot form. The request records as the session's compaction usage,
    and its prefix diagnostic, in the session's side-job lane, compares it
    with the snapshot it continues. Like the flat summary, it ends when the
    turn is cancelled.
    :class:`SideJobUnavailableError` means the flat path applies: before any
    provider I/O whatever keeps the request from sharing that prefix or fitting
    the main model, after it only a provider's context-length refusal.
    """

    def __init__(self, scheduler: Any, agent: Any) -> None:
        self._scheduler = scheduler
        self._agent = agent

    @property
    def serves_compaction_model(self) -> bool:
        return self._scheduler._compaction_uses_main_model()

    async def run(
        self, instruction: str, *, max_tokens: int, allow_cold: bool = False
    ) -> SideJobReply:
        from agents.models.interface import ModelTracing

        try:
            request = await self._prepare(instruction, max_tokens, allow_cold)
        except SideJobUnavailableError:
            raise
        except Exception as error:
            # SDK internals changed or failed: the flat path still works.
            logger.debug("Failed to prepare a same-prefix side job", exc_info=True)
            raise SideJobUnavailableError(f"preparation failed: {error}") from error
        max_tokens = request.settings.max_tokens
        try:
            with (
                self._scheduler.usage_scope(COMPACTION),
                request_context_scope(request.context),
            ):
                response = await await_with_turn_cancellation(
                    self._agent.model.get_response(
                        request.system_prompt,
                        request.input,
                        request.settings,
                        request.tools,
                        request.output_schema,
                        request.handoffs,
                        ModelTracing.DISABLED,
                        previous_response_id=None,
                        conversation_id=None,
                        prompt=request.prompt,
                    )
                )
        except ContextPreflightError as error:
            raise SideJobUnavailableError("the request does not fit the main model") from error
        except Exception as error:
            if _is_context_overflow_error(error):
                raise SideJobUnavailableError(
                    "the provider refused the request as too long"
                ) from error
            raise
        return _side_job_reply(response, max_tokens)

    async def _prepare(
        self, instruction: str, max_tokens: int, allow_cold: bool
    ) -> _SideJobRequest:
        # SDK internals the Runner uses to prepare each model call, reused so the
        # request shares its prefix byte for byte.
        from agents.run_context import RunContextWrapper
        from agents.run_internal.items import deduplicate_input_items_preferring_latest
        from agents.run_internal.prompt_cache_key import (
            PromptCacheKeyResolver,
            model_settings_with_prompt_cache_key,
        )
        from agents.run_internal.session_persistence import prepare_input_with_session
        from agents.run_internal.turn_preparation import (
            get_handoffs,
            get_model_settings,
            get_output_schema,
        )

        scheduler, agent = self._scheduler, self._agent
        session = scheduler.session
        model = getattr(agent, "model", None)
        owner = scheduler._prompt_cache_owner()
        if owner is None or inspect.getattr_static(model, "prompt_cache_endpoint", None) is None:
            raise SideJobUnavailableError("no prompt-cache owner for this model")
        state = prompt_cache_state()
        snapshot = state.snapshots.latest(owner, "main")
        if snapshot is None:
            raise SideJobUnavailableError("no main request snapshot")
        pending = state.pending_event(owner)
        if pending is not None:
            # The next main request starts a new prefix the snapshot does not describe.
            raise SideJobUnavailableError(f"a {pending} prefix event is pending")
        cold = time.time() - snapshot.sent_at > SIDE_JOB_CACHE_TTL_SECONDS
        if cold and not allow_cold:
            raise SideJobUnavailableError("main-session cache is cold")

        run_config = RunConfig()
        wrapper = RunContextWrapper(context=None)
        settings = get_model_settings(agent, run_config)
        # The key the Runner itself adds on official OpenAI clients.
        runner_key = PromptCacheKeyResolver().resolve(
            settings,
            model=model,
            conversation_id=None,
            session=session,
            group_id=run_config.group_id,
        )
        settings = model_settings_with_prompt_cache_key(settings, runner_key)
        if settings.tool_choice is not None and snapshot.settings().get("tool_choice") is None:
            # The Runner reset it once the agent used tools (reset_tool_choice).
            settings = replace(settings, tool_choice=None)
        cap = settings.max_tokens
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            max_tokens = min(max_tokens, cap)
        settings = replace(settings, max_tokens=max_tokens)

        try:
            context = build_request_context(
                owner_id=owner,
                model=model,
                cache_key=snapshot.cache_key,
                layout=await confirmed_layout(session),
                model_settings=settings,
                lane="side_job",
                baseline=snapshot,
                side_job_cold=cold,
            )
        except PromptCacheConfigError as error:
            raise SideJobUnavailableError(f"prompt-cache settings: {error}") from error
        if context is None:
            raise SideJobUnavailableError("no prompt-cache context for this model")
        managed = caller_cache_fields(settings, generated_prompt_cache_key=context.cache_key)
        if not context.capabilities(caller_managed=bool(managed)).history_caching_effective:
            raise SideJobUnavailableError("history caching is not effective on this route")

        prepared, _ = await prepare_input_with_session(
            instruction,
            session,
            run_config.session_input_callback,
            run_config.session_settings,
            reasoning_item_id_policy=run_config.reasoning_item_id_policy,
            wrapper=wrapper,
        )
        # The Runner dedupes once more right before each model call.
        prepared = deduplicate_input_items_preferring_latest(prepared)
        count = len(snapshot.input_json)
        continued = tuple(canonical_json(strip_cache_markers(item)) for item in prepared[:count])
        if len(prepared) <= count or continued != snapshot.input_json:
            raise SideJobUnavailableError("the session history does not continue the snapshot")
        system_prompt = await agent.get_system_prompt(wrapper)
        if system_prompt != snapshot.instructions:
            raise SideJobUnavailableError("the instructions changed since the snapshot")
        return _SideJobRequest(
            context=context,
            system_prompt=system_prompt,
            input=prepared,
            settings=settings,
            tools=await agent.get_all_tools(wrapper),
            output_schema=get_output_schema(agent),
            handoffs=await get_handoffs(agent, wrapper),
            prompt=await agent.get_prompt(wrapper),
        )


class AgentScheduler:
    """Scheduler for managing agent execution with context and security."""

    def __init__(
        self,
        session_id: str = "default",
        streaming: bool = False,
        agent_definition: AgentDefinition | None = None,
        instructions_override: str | None = None,
        instructions_append: str | None = None,
        permission_service=None,
        approver=None,
        todo_store: TodoStore | None = None,
        project_root: str | Path | None = None,
        plugin_root: str | Path | None = None,
        agent_service: Any = None,
        queued_input: QueuedInputManager | None = None,
        settings_origin: str | Path | None = None,
    ):
        runtime_cwd = Path(project_root or os.getcwd()).expanduser().resolve()
        if settings_origin is None:
            from ..harness.sandbox.profile import remembered_settings_origin

            remembered_origin = remembered_settings_origin(runtime_cwd, session_id)
            if remembered_origin != runtime_cwd:
                settings_origin = remembered_origin
        self.session = EnhancedSQLiteSession(session_id=session_id)
        self.project_root = runtime_cwd
        self.settings_origin = (
            Path(settings_origin).resolve() if settings_origin is not None else None
        )
        self.plugin_root = (
            get_plugin_root() if plugin_root is None else Path(plugin_root).expanduser()
        )
        if not self.plugin_root.is_absolute():
            self.plugin_root = runtime_cwd / self.plugin_root
        self.agent_definition = agent_definition
        self.instructions_override = instructions_override
        self.instructions_append = instructions_append
        self.queued_input = queued_input if queued_input is not None else QueuedInputManager()
        base_tools = (
            filter_tools_for_agent_definition(agent_definition, get_all_tools())
            if agent_definition is not None
            else get_all_tools()
        )
        self.tools = [
            wrap_function_tool_for_queued_input(copy(tool), self.queued_input)
            for tool in base_tools
        ]
        self.dev_agent = None  # Will be initialized in async method
        self.sandbox = None
        self.composition = None
        self._sandbox_checked = False
        self._sandbox_turn_number = 0
        self.streaming = streaming
        self.permission_service = permission_service
        self._agent_service = agent_service
        self._owns_agent_service = agent_service is None
        self._managed_session_context = None
        self._managed_session_owner = None
        self._managed_claim_checked = False
        # Interactive approver seam: when a call requires approval, this callback
        # (tool_name, arguments, decision) -> "allow"/"always"/"deny" is consulted
        # by enforce_tool_permission. Passing it through to the permission context
        # is what makes the "always allow -> persist a rule" flow reachable at
        # runtime (without it, add_approval_rule is never called on the main path).
        self.approver = approver
        # Create hooks that wrap display hooks with permission checking
        display_hooks = get_display_hooks(streaming_mode=streaming)
        if agent_definition is not None and not (
            agent_definition.handoffs or agent_definition.agent_tools
        ):
            self.hooks = SubagentLifecycleHooks(
                agent_definition=agent_definition,
                cwd=runtime_cwd,
                wrapped_hooks=display_hooks,
                permission_service=permission_service,
            )
        else:
            self.hooks = ApprovalHooks(
                display_hooks,
                permission_service=permission_service,
                tool_call_journal=self._journal_started_tool_call,
            )
        self._agent_initialized = False
        self._mcp_servers = []  # Track MCP servers for cleanup
        self.usage_path = (
            None
            if getattr(self.session, "db_path", None) == ":memory:"
            else usage_snapshot_path(session_id)
        )
        # Track token usage and cost. A resumed session shares the live tracker
        # its still-running background requests record into.
        self.usage_tracker = session_usage_tracker(self.usage_path)
        # Diagnostics only: a run's observed requests stay its bill (design 5.1).
        self.usage_mismatches: deque[UsageMismatch] = deque(maxlen=USAGE_MISMATCH_HISTORY)
        self._runtime_config_service = RuntimeConfigService()
        self._title_generation_task: asyncio.Task | None = None  # Async title generation
        self._migration_done = False  # Automatic import completed or explicitly deferred
        # Memory management - will be initialized after agent is created
        self._auto_compact: AutoCompactManager | None = None
        self._session_memory = SessionMemoryManager(project_dir=runtime_cwd)
        # The session's one background memory extraction (design 7.4).
        self._session_memory_task: asyncio.Task[None] | None = None
        self._tool_call_count = 0  # Track tool calls for session memory extraction
        self._static_context_tokens_cache: int | None = None
        self._instruction_context_tokens_cache: int | None = None
        self._tool_schema_tokens_cache: int | None = None
        self._context_model_name: str | None = None
        # Endpoint of the last agent built, to tell a model switch from a rebuild.
        self._prompt_cache_endpoint: Any = None
        # This scheduler holds its session's prompt-cache state from now on; a
        # scheduler it replaces under the same session id forgets none of it.
        self._prompt_cache_claim = object()
        if (owner := self._prompt_cache_owner()) is not None:
            claim_prompt_cache_owner(owner, self._prompt_cache_claim)
        self._turn_lock = asyncio.Lock()
        agent_id = agent_definition.agent_type if agent_definition is not None else "main"
        if todo_store is not None and (
            todo_store.identity.session_id != session_id or todo_store.identity.agent_id != agent_id
        ):
            raise ValueError(
                "todo store runtime identity does not match scheduler session and agent"
            )
        self.todo_store = todo_store or TodoStore(
            TodoRuntimeIdentity(
                session_id=session_id,
                agent_id=agent_id,
                run_id=f"scheduler-{uuid.uuid4().hex}",
            )
        )
        # Goal runtime: long-running objectives with token budgets and hidden
        # continuation turns. Uses an in-memory store when the session does.
        goal_db_path = getattr(self.session, "db_path", None)
        self.goal_store = GoalStore(db_path=goal_db_path)
        self.goal_runtime = GoalRuntime(session_id=session_id, store=self.goal_store)
        self._last_turn_cancelled = False
        self._last_turn_errored = False
        self._last_turn_paused = False
        self._last_sandbox_approvals = []
        self._cancelled_stream_settlement: asyncio.Future[Any] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None
        self._background_shell_cleanup_ids: frozenset[str] | None = None
        # The SDK persists tool results through EnhancedSQLiteSession.add_items,
        # whose override owns micro-compaction. This scheduler owns full
        # conversation summarization rather than a second truncation path.

    def _has_content(self, content) -> bool:
        """Check if Rich or string content has any content."""
        if isinstance(content, str):
            return bool(content.strip())
        elif isinstance(content, Text):
            return bool(str(content).strip())
        elif isinstance(content, Group):
            return bool(content.renderables)
        else:
            return content is not None

    def _reasoning_display_mode(self) -> str:
        config = self._runtime_config_service.load()
        return normalize_reasoning_display_mode(
            os.environ.get("KODER_REASONING_DISPLAY")
            or getattr(config.harness, "reasoning_display", "off")
        )

    async def _load_memory_context(self, query: str) -> str:
        """Load relevant memories from project and user directories."""
        from pathlib import Path

        from ..harness.memory.retrieval import llm_retrieve_relevant_memories

        memory_dirs = [
            Path.cwd() / ".koder" / "memory",
            Path.home() / ".koder" / "memory",
        ]
        # Filter to existing dirs
        memory_dirs = [d for d in memory_dirs if d.exists()]

        if not memory_dirs:
            return ""

        try:
            # Use LLM-based retrieval with the query
            with self.usage_scope(MEMORY_RETRIEVAL):
                result = await llm_retrieve_relevant_memories(
                    query=query or "",
                    memory_dirs=memory_dirs,
                    max_tokens=5000,
                )
            if result.memories:
                memory_lines = []
                for mem in result.memories:
                    desc = mem.parsed.description or "Memory"
                    memory_lines.append(f"# {desc}\n{mem.parsed.body}")
                return "\n\n".join(memory_lines)
        except Exception:
            pass  # Best effort - memory retrieval is optional

        return ""

    async def _ensure_agent_initialized(self):
        """Initialization may need the same explicit approvals as a model turn."""
        from ..tools.permission_context import get_tool_permission_context

        if get_tool_permission_context() is not None:
            return await self._initialize_agent()
        service = getattr(self, "permission_service", None)
        approver = getattr(self, "approver", None)
        if service is None and approver is None:
            return await self._initialize_agent()
        token = set_tool_permission_context(service, approver=approver)
        try:
            return await self._initialize_agent()
        finally:
            reset_tool_permission_context(token)

    async def _initialize_agent(self):
        """Initialize the agent after attempting the legacy import once."""
        self._claim_managed_session()
        if not self._migration_done:
            try:
                await migrate_legacy_sessions(self.session.db_path)
            except LegacySessionMigrationError:
                # Legacy-data repair must not take unrelated modern sessions
                # offline. I/O failures and cancellation still abort startup.
                # Keep diagnostics off stdout so JSON/JSONL output stays valid.
                print(
                    "Legacy session import deferred: old records need repair or conflict "
                    "with existing history. No histories were changed. "
                    "Run /backfill-sessions for details.",
                    file=sys.stderr,
                )
            self._migration_done = True

        if not self._agent_initialized:
            origin = getattr(self, "project_root", None) or Path.cwd()
            settings_origin = getattr(self, "settings_origin", None)
            self.composition = getattr(self, "composition", None)
            instructions_override = None
            model_override = None
            name = "Koder"
            if self.agent_definition is not None:
                name = self.agent_definition.agent_type
                agent_prompt = build_agent_system_prompt(
                    self.agent_definition,
                    cwd=os.getcwd(),
                )
                instructions_override = self.instructions_override or agent_prompt
                model_override = resolve_agent_model(self.agent_definition)
            else:
                instructions_override = self.instructions_override
            with plugin_root_scope(self.plugin_root):
                if not getattr(self, "_sandbox_checked", False):
                    from ..harness.sandbox_settings import (
                        agent_sandbox_options,
                        create_sandbox_for_agent,
                    )

                    self.sandbox = await create_sandbox_for_agent(
                        origin=origin,
                        history=getattr(self, "session", None),
                        tools=self.tools,
                        control_runtime=self._agent_service.sandbox_runtime
                        if getattr(self, "_agent_service", None) is not None
                        else None,
                        **agent_sandbox_options(
                            self.agent_definition,
                            origin=origin,
                            settings_origin=settings_origin,
                        ),
                    )
                    self._sandbox_checked = True
                    if self.sandbox is not None:
                        source = self.sandbox.settings_origin
                        self.settings_origin = source if source != origin else None
                if (
                    self.sandbox is not None
                    and self.agent_definition is not None
                    and (self.agent_definition.handoffs or self.agent_definition.agent_tools)
                ):
                    from ..harness.agents.native_graph import prepare_root_authority

                    await run_sync_owned(
                        prepare_root_authority,
                        definition=self.agent_definition,
                        sandbox=self.sandbox,
                        origin=origin,
                        settings_origin=settings_origin,
                        history=self.session,
                    )
                dev_agent = await create_dev_agent(
                    self.tools,
                    name=name,
                    instructions_override=instructions_override,
                    instructions_append=self.instructions_append,
                    model_override=model_override,
                    extra_mcp_server_configs=(
                        resolve_agent_mcp_server_configs(self.agent_definition)
                        if self.agent_definition is not None
                        else None
                    ),
                    tool_filter=(
                        partial(filter_tools_for_agent_definition, self.agent_definition)
                        if self.agent_definition is not None
                        else None
                    ),
                    **({"sandbox": self.sandbox} if self.sandbox is not None else {}),
                )
                if self.agent_definition is not None and (
                    self.agent_definition.handoffs or self.agent_definition.agent_tools
                ):
                    from ..harness.agents.native_graph import create_native_graph

                    try:
                        self.composition = await create_native_graph(
                            definition=self.agent_definition,
                            root_agent=dev_agent,
                            root_sandbox=self.sandbox,
                            origin=origin,
                            settings_origin=settings_origin,
                            history=self.session,
                            definitions=getattr(self, "agent_definitions", None),
                        )
                    except BaseException:
                        from ..harness.agents.service import _cleanup_agent_mcp_servers

                        await _cleanup_agent_mcp_servers(dev_agent, propagate_cancellation=False)
                        if self.sandbox is not None:
                            await self.sandbox.aclose()
                        self.sandbox = None
                        self._sandbox_checked = False
                        raise
                    dev_agent = self.composition.active_agent
                    self.sandbox = self.composition.active_node.sandbox
            try:
                tracked_servers = getattr(dev_agent, "_koder_mcp_servers", None)
                for node_agent in self.composition.agents if self.composition else [dev_agent]:
                    self._bind_queued_input_to_agent_tools(node_agent)
                self._configure_context_budget(dev_agent, model_override)
            except BaseException:
                from koder_agent.harness.agents.service import _cleanup_agent_mcp_servers

                await _cleanup_agent_mcp_servers(dev_agent)
                raise

            self.dev_agent = dev_agent
            self._mcp_servers = tracked_servers if tracked_servers is not None else []
            self._agent_initialized = True
            self._note_prompt_cache_endpoint(dev_agent)

    def _configure_context_budget(self, agent, fallback_model=None):
        model = agent.model
        model_name = model if isinstance(model, str) else getattr(model, "model", None)
        if not isinstance(model_name, str) or not model_name:
            model_name = fallback_model or get_model_name()
        self._context_model_name = model_name
        context_window = getattr(model, "context_window", None)
        if not isinstance(context_window, int) or context_window <= 0:
            context_window = get_configured_context_window(model_name)
        max_output_tokens = getattr(agent.model_settings, "max_tokens", None)
        if not isinstance(max_output_tokens, int) or max_output_tokens < 0:
            max_output_tokens = get_maximum_output_tokens(
                model_name, max_context_size=context_window
            )
        self._auto_compact = AutoCompactManager(context_window, max_output_tokens)
        if self._active_compaction() is not None:
            self._active_compaction().todo_provider = self._active_todo_preserved_message

    def _bind_queued_input_to_agent_tools(self, dev_agent: Any) -> None:
        """Deliver steer messages at every tool boundary, MCP tools included (§13.1).

        Built-in tools were bound on copies in ``__init__``; MCP tools are built
        per agent inside ``create_dev_agent``, so they are bound here in place.
        Binding is idempotent for tools already bound to this queue.
        """
        queued_input = getattr(self, "queued_input", None)
        tools = getattr(dev_agent, "tools", None)
        if queued_input is None or not isinstance(tools, list):
            return
        dev_agent.tools = [
            wrap_function_tool_for_queued_input(tool, queued_input) for tool in tools
        ]

    async def refresh_mcp_tools(self) -> bool:
        """Publish reinitialized MCP schemas on the same agents and workspaces."""
        from contextlib import nullcontext

        from ..agentic.agent import refresh_dev_agent_mcp_tools
        from ..agentic.request_context import current_request_context
        from ..tools.tool_search import _set_deferred_tools

        graph = getattr(self, "composition", None)
        nodes = list(graph.nodes.values()) if graph is not None else [None]
        changed = False
        for node in nodes:
            agent = node.agent if node is not None else self.dev_agent
            owner = getattr(agent, "_koder_mcp_servers", None)
            revision = getattr(owner, "schema_revision", None)
            if revision is None or revision == getattr(agent, "_koder_mcp_schema_revision", None):
                continue
            self._declare_prefix_event("agent_rebuild")
            with node.scope() if node is not None else nullcontext():
                context = current_request_context()
                if context is not None:
                    declare_prefix_event(context.owner_id, "agent_rebuild")
                new_tools = await refresh_dev_agent_mcp_tools(agent)
                if node is not None:
                    graph.scope_mcp_tools(node, new_tools)
                self._bind_queued_input_to_agent_tools(agent)
            changed = True
        if changed:
            _set_deferred_tools(
                self.dev_agent.tools if self.dev_agent._koder_tool_search_enabled else None
            )
        return changed

    async def _reconnect_unhealthy_mcp_servers(self) -> None:
        """Probe retained MCP servers and reconnect any that dropped.

        MCP servers can silently die between turns (idle timeout, network blip).
        The reconnection managers are retained by ``load_mcp_servers`` but were
        never consulted at runtime, so a dropped server stayed dead for the whole
        session. Called at the start of every turn: it is a best-effort, bounded
        health check (each manager only reconnects when its own liveness probe
        says the server is unhealthy) and must never break the turn — any failure
        is swallowed so a flaky server degrades gracefully rather than crashing
        the session.
        """
        try:
            from ..mcp.runtime_authorization import validate_project_server_authorizations

            await validate_project_server_authorizations(self._mcp_servers)
        except Exception:
            logger.debug("Project MCP turn-boundary validation failed", exc_info=True)

        try:
            from ..mcp import get_reconnection_managers
        except Exception:
            return
        try:
            managers = get_reconnection_managers(self._mcp_servers)
        except Exception:
            return
        if not managers:
            return
        for name, manager in list(managers.items()):
            try:
                healthy = await manager.reconnect_if_needed()
                if not healthy:
                    logger.warning("MCP server %s is unhealthy and could not reconnect", name)
            except Exception:
                logger.debug("MCP reconnect probe failed for %s", name, exc_info=True)

    def _retain_cancelled_stream_settlement(self, result: Any) -> None:
        """Retain the SDK task that owns late session persistence after cancellation."""
        settlement = getattr(result, "run_loop_task", None)
        if settlement is None:
            # Test doubles and compatibility shims may expose the same ownership
            # handle under a descriptive name instead of the SDK field.
            settlement = getattr(result, "late_task", None)
        if settlement is None:
            return
        if not asyncio.isfuture(settlement):
            settlement = asyncio.create_task(settlement)
        self._cancelled_stream_settlement = settlement
        self._cancelled_stream_result = result

    async def _await_cancelled_stream_settlement(self) -> None:
        """Wait for late SDK persistence, preserving repeated caller cancellation."""
        settlement = self._cancelled_stream_settlement
        if settlement is None:
            return

        caller_cancelled = False
        while not settlement.done():
            try:
                await asyncio.shield(settlement)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    caller_cancelled = True
            except BaseException:
                # The task owns persistence settlement, not turn success. Its
                # terminal exception is observed and logged below after the
                # session writes it owns have stopped racing transcript repair.
                if settlement.done():
                    break

        if self._cancelled_stream_settlement is settlement:
            self._cancelled_stream_settlement = None

        if not settlement.cancelled():
            try:
                settlement.result()
            except BaseException:
                logger.debug("Cancelled stream settlement failed", exc_info=True)

        result = getattr(self, "_cancelled_stream_result", None)
        self._cancelled_stream_result = None
        if result is not None:
            await self._capture_sandbox_failure(asyncio.CancelledError(), result)

        if caller_cancelled:
            raise asyncio.CancelledError

    async def _generate_title_background(self, user_input: str) -> None:
        """Background task to generate and save session title."""
        try:
            if self._sandbox_model_admission_error() is not None:
                return
            # Bound when the task starts: a title finishing after a session
            # switch still records into this session.
            with self.usage_scope(TITLE):
                title = await self.session.generate_title(user_input)
            if title:
                await self.session.set_title(title)
        except Exception:
            pass  # Silent failure - best effort

    @staticmethod
    def _direct_first_turn(user_input: str, multimodal_input: list | None) -> PreparedUserTurn:
        """Prepare the first turn of a caller that passed no prepared turn.

        Such input may still carry the legacy ``User request:`` framing, so only
        this path keeps the old parse for the title and the memory query.
        """
        task_text = user_input
        if "User request:" in user_input:
            task_text = user_input.split("User request:")[-1].strip()
        return prepare_user_turn(user_input, multimodal_input=multimodal_input, task_text=task_text)

    @staticmethod
    def _first_turn_input(
        turn: PreparedUserTurn | None, entry_input: Any
    ) -> tuple[Any, PromptLayout | None]:
        """Return the model input for ``turn`` and the layout to stage for it.

        A turn with implicit blocks becomes one structured user message; any
        other input reaches the model exactly as its entry supplied it.
        """
        if turn is None or not turn.has_implicit_blocks:
            return entry_input, None
        message, layout = assemble_user_turn(turn)
        return [message], layout

    async def _stage_prompt_layout(self, layout: PromptLayout) -> None:
        """Stage the first turn's layout before the SDK persists that input."""
        compaction = self._active_compaction()
        if compaction is not None:
            compaction.stage_layout(layout)
        stage = getattr(self.session, "stage_prompt_layout", None)
        if not callable(stage):
            return
        try:
            await stage(layout)
        except Exception:
            # Without its layout the session reads as legacy: every block
            # stays visible and none of the user's content is dropped.
            logger.warning("Failed to stage the first-turn prompt layout", exc_info=True)

    def _prompt_cache_owner(self) -> str | None:
        """The owner of this session's prompt-cache state: its session id."""
        session_id = getattr(getattr(self, "session", None), "session_id", None)
        return session_id if isinstance(session_id, str) and session_id.strip() else None

    def _declare_prefix_event(self, event: str | None) -> None:
        """Declare ``event`` for this session's next main request (design 7.1)."""
        owner = self._prompt_cache_owner()
        if event is not None and owner is not None:
            declare_prefix_event(owner, event)

    def _note_prompt_cache_endpoint(self, dev_agent: Any) -> None:
        """Declare a model or provider switch when a rebuilt agent's endpoint changed."""
        model = getattr(dev_agent, "model", None)
        if inspect.getattr_static(model, "prompt_cache_endpoint", None) is None:
            return
        try:
            endpoint = model.prompt_cache_endpoint()
        except Exception:
            logger.debug("Failed to describe the agent's prompt-cache endpoint", exc_info=True)
            return
        previous = getattr(self, "_prompt_cache_endpoint", None)
        if previous is not None and endpoint != previous:
            self._declare_prefix_event("model_switch")
        self._prompt_cache_endpoint = endpoint

    async def _prompt_cache_context(
        self, staged_layout: PromptLayout | None = None
    ) -> RequestContext | None:
        """This session's prompt-cache context for its next agent run (design 4.5).

        The run's model renders each request with the session's confirmed
        first-turn layout, or the one staged for this first turn, the cache
        capabilities of its endpoint and the session-level cache key (D2). A
        storage truncation since the previous run is declared for its first
        request.
        Raises ``PromptCacheConfigError`` for a setting the endpoint cannot
        honor, before any provider I/O.
        """
        owner = self._prompt_cache_owner()
        agent = self.dev_agent
        model = getattr(agent, "model", None)
        if owner is None or inspect.getattr_static(model, "prompt_cache_endpoint", None) is None:
            return None
        # A tool output shortened as it was saved reaches the provider first in
        # this run; its divergence is declared, not unexpected.
        if inspect.getattr_static(self.session, "take_storage_truncation", None) is not None:
            if self.session.take_storage_truncation():
                self._declare_prefix_event("storage_truncation")
        layout = await confirmed_layout(self.session) or staged_layout
        return build_request_context(
            owner_id=owner,
            model=model,
            cache_key=session_prompt_cache_key(owner),
            layout=layout,
            model_settings=getattr(agent, "model_settings", None),
        )

    async def _check_prompt_cache_settings(self) -> None:
        """Raise ``PromptCacheConfigError`` before the turn's first model request (design 4.1).

        The turn's auxiliary calls, memory recall and the title, start before
        its run builds a context, so an unsupported ``prefix_only`` mode must
        fail here to reach no provider at all.
        """
        await self._prompt_cache_context()

    def prefix_counts(self) -> PrefixCounts:
        """Prefix diagnostics of this session's requests; ``unexpected`` is the health metric."""
        owner = self._prompt_cache_owner()
        return owner_prefix_counts(owner) if owner is not None else PrefixCounts()

    def _forget_prompt_cache_state(self) -> None:
        """Drop this session's snapshots and prefix baselines when it is retired.

        Only while this scheduler still holds them: a replacement for the same
        session id (a quick switch away and back) keeps its own.
        """
        owner = self._prompt_cache_owner()
        if owner is not None:
            forget_prompt_cache_owner(owner, getattr(self, "_prompt_cache_claim", None))

    async def handle(
        self,
        user_input: str,
        *,
        render_output: bool = True,
        streaming_ui: StreamingOutputUI | None = None,
        multimodal_input: list | None = None,
        prepared_turn: PreparedUserTurn | None = None,
    ) -> str:
        """Handle user input and execute agent.

        After each completed turn, an active session goal triggers hidden
        continuation turns (still under the turn lock) until the goal leaves
        the active state, the token budget is crossed, or the backstop cap is
        reached — mirroring codex's idle goal continuation.

        ``multimodal_input``, when provided, is the multimodal ``Runner.run``
        input (a ``list[TResponseInputItem]`` carrying image blocks plus text)
        that is sent to the model for the FIRST turn only. The plain
        ``user_input`` string is still used for all bookkeeping (memory,
        title, goal accounting, magic docs). Hidden goal
        continuations never carry images.

        ``prepared_turn`` is an empty session's first turn as its entry
        prepared it: task text, task blocks (images included) and, unless the
        session is bare, the project context. It replaces ``multimodal_input``
        for the model input.
        """
        async with self._turn_lock:
            with skill_invocation_scope(), console_output_scope(render_output):
                from ..harness.sandbox.run_state import CONTINUE_SANDBOX_RUN

                continuing = user_input == CONTINUE_SANDBOX_RUN
                if not continuing:
                    self._sandbox_turn_number = getattr(self, "_sandbox_turn_number", 0) + 1
                # Bind file checkpointing to this session and open a new checkpoint
                # for this user turn, so file tools snapshot pre-edit content that
                # /rewind (code mode) can restore. Hidden goal continuations below
                # stay within this same checkpoint (they are one logical turn).
                try:
                    from ..harness import checkpoint as _checkpoint

                    _checkpoint.set_active_session(self.session.session_id)
                    if not continuing:
                        _checkpoint.begin_turn()
                except Exception:
                    logger.debug("Failed to begin file checkpoint turn", exc_info=True)

                response = await self._handle_unlocked(
                    user_input,
                    render_output=render_output,
                    streaming_ui=streaming_ui,
                    multimodal_input=multimodal_input,
                    prepared_turn=prepared_turn,
                )

                async def run_continuation(prompt: str) -> str:
                    return await self._handle_unlocked(
                        prompt,
                        render_output=render_output,
                        streaming_ui=streaming_ui,
                    )

                return await self._run_goal_continuations(response, run_continuation)

    async def _run_goal_continuations(self, response: str, run_turn) -> str:
        """Run hidden continuation turns while the active goal asks for them.

        Bounded by two backstops: a cumulative-token guard (primary) and the
        continuation count cap (secondary). An unbudgeted ACTIVE goal never
        becomes BUDGET_LIMITED, so the count cap alone would let the loop burn
        an unbounded number of tokens; the token guard breaks once the
        continuations spend more than ``KODER_GOAL_MAX_CONTINUATION_TOKENS``
        beyond the baseline captured before the loop.
        """
        max_continuations = _goal_max_continuations()
        max_tokens = _goal_max_continuation_tokens()
        token_baseline = self._goal_cumulative_tokens()
        continuations = 0
        while continuations < max_continuations:
            if getattr(getattr(self, "sandbox", None), "pending_run", None) is not None:
                break
            # Primary guard: stop once the continuation turns have collectively
            # spent more than the configured token budget beyond the baseline.
            if max_tokens and (self._goal_cumulative_tokens() - token_baseline) > max_tokens:
                logger.debug(
                    "Goal continuation loop hit cumulative-token cap (%d tokens)",
                    max_tokens,
                )
                break
            try:
                continuation = await self.goal_runtime.next_continuation_prompt()
            except Exception:
                logger.debug("Goal continuation check failed", exc_info=True)
                break
            if continuation is None:
                break
            continuations += 1
            response = await run_turn(f"{GOAL_CONTINUATION_MARKER}\n\n{continuation}")
        return response

    async def _handle_unlocked(
        self,
        user_input: str,
        *,
        render_output: bool = True,
        streaming_ui: StreamingOutputUI | None = None,
        multimodal_input: list | None = None,
        prepared_turn: PreparedUserTurn | None = None,
    ) -> str:
        """Handle a single turn after the turn lock has been acquired."""
        import sys

        # Start before agent init/memory retrieval so the indicator covers the
        # whole pre-stream setup gap, not just the model call.
        working_indicator.begin()
        cancellation_scope = TurnCancellationScope()
        cancellation_context = set_turn_cancellation_scope(cancellation_scope)
        ui_set_cancel = (
            getattr(streaming_ui, "set_cancel_callback", None) if streaming_ui is not None else None
        )
        if callable(ui_set_cancel):
            ui_set_cancel(cancellation_scope.cancel)

        async def handle_escape() -> None:
            cancellation_scope.cancel()

        esc_enabled = streaming_ui is None and sys.platform != "win32" and sys.stdin.isatty()
        try:
            async with escape_listener(on_escape=handle_escape, enabled=esc_enabled):
                async with _GoalTurnLifecycle(self) as goal_turn:
                    goal_turn.output = await self._run_turn_unlocked(
                        user_input,
                        render_output=render_output,
                        streaming_ui=streaming_ui,
                        multimodal_input=multimodal_input,
                        prepared_turn=prepared_turn,
                        goal_turn=goal_turn,
                    )
                    return goal_turn.output
        except asyncio.CancelledError:
            if cancellation_scope.is_cancelled:
                self._last_turn_cancelled = True
                return "Operation cancelled. You can provide additional instructions."
            raise
        finally:
            if callable(ui_set_cancel):
                ui_set_cancel(None)
            reset_turn_cancellation_scope(cancellation_context)
            working_indicator.finish()

    async def _run_turn_unlocked(
        self,
        user_input: str,
        *,
        render_output: bool = True,
        streaming_ui: StreamingOutputUI | None = None,
        multimodal_input: list | None = None,
        prepared_turn: PreparedUserTurn | None = None,
        goal_turn: _GoalTurnLifecycle | None = None,
    ) -> str:
        """Execute one turn; the caller owns the working-indicator lifecycle.

        When ``multimodal_input`` is provided it becomes the actual model
        ``input`` (image blocks + text) for this turn, while the plain
        ``user_input`` string continues to drive all bookkeeping (title,
        memory, goal accounting, magic docs). Only the first turn
        carries images; goal continuations always pass ``None``.
        """
        if goal_turn is None:
            async with _GoalTurnLifecycle(self) as owned_goal_turn:
                owned_goal_turn.output = await self._run_turn_unlocked(
                    user_input,
                    render_output=render_output,
                    streaming_ui=streaming_ui,
                    multimodal_input=multimodal_input,
                    prepared_turn=prepared_turn,
                    goal_turn=owned_goal_turn,
                )
                return owned_goal_turn.output

        turn_user_input = user_input

        await self._await_cancelled_stream_settlement()

        # Ensure agent is initialized with MCP servers and the legacy import checked
        cancellation_scope = current_turn_cancellation_scope()
        if cancellation_scope is not None:
            cancellation_scope.raise_if_cancelled()
        await self._ensure_agent_initialized()
        # Best-effort: reconnect any MCP server that dropped since the last turn.
        await self._reconnect_unhealthy_mcp_servers()
        await self.refresh_mcp_tools()

        if self.dev_agent is None:
            goal_turn.mark_error()
            if render_output:
                console.print("[dim red]Agent not initialized[/dim red]")
            return "Agent not initialized"

        from ..harness.sandbox.run_state import CONTINUE_SANDBOX_RUN

        resuming = user_input == CONTINUE_SANDBOX_RUN
        if notice := self._sandbox_pause_notice(user_input):
            return notice

        if error := self._sandbox_model_admission_error():
            goal_turn.mark_error()
            response = f"Execution error: {error}\n\nPlease provide new instructions."
            if render_output:
                print_reflowable(console, Text(response, style="red"))
            return response

        try:
            await self._check_prompt_cache_settings()
        except PromptCacheConfigError as error:
            goal_turn.mark_error()
            error_text = f"Execution error: {_format_execution_error(error)}"
            response = f"{error_text}\n\nPlease provide new instructions."
            if render_output:
                print_reflowable(
                    console,
                    Text.assemble((error_text, "red"), "\n\nPlease provide new instructions."),
                )
            return response

        # Refuse a new paid model call once the ceiling is already crossed;
        # the post-turn check alone lets every later turn overshoot it.
        cost_error = self._check_session_cost_limit()
        if cost_error:
            goal_turn.mark_error()
            if render_output:
                print_reflowable(console, Text(cost_error, style="red"))
            return cost_error

        if not resuming:
            await self._repair_unreplayable_session_items()
        if cancellation_scope is not None:
            cancellation_scope.raise_if_cancelled()

        # Note: Input panel is now displayed in InteractivePrompt, so we skip showing it here

        # Check if this is the first message for title generation and memory injection.
        # Reject an intrinsically impossible input before either auxiliary call
        # can reach a provider.
        history = await self.session.get_items()
        first_turn = not resuming and not history and self._title_generation_task is None
        turn = None if resuming else prepared_turn
        if turn is None and first_turn:
            turn = self._direct_first_turn(user_input, multimodal_input)
        if prepared_turn is not None and not resuming:
            # The prepared turn holds the entry's whole task, images included.
            entry_input = prepared_turn.plain_input()
        else:
            entry_input = (
                "" if resuming else multimodal_input if multimodal_input is not None else user_input
            )

        initial_run_input, _ = self._first_turn_input(turn, entry_input)
        initial_estimate = await self._estimate_main_call_preflight(
            initial_run_input,
            history_tokens=0,
        )
        if not initial_estimate.fits:
            goal_turn.mark_error()
            error = ContextPreflightError(initial_estimate, subject="Current input")
            response = str(error)
            if render_output:
                print_reflowable(console, Text(response, style="red"))
            return response

        if first_turn:
            # Recall memories for the task alone. They become their own block
            # after the project context, framed as untrusted background, and
            # the staged layout lets display and memory extraction omit them.
            memory_context = await self._load_memory_context(turn.task_text)
            if cancellation_scope is not None:
                cancellation_scope.raise_if_cancelled()
            if memory_context:
                turn = turn.with_recalled_memory(memory_context)

        # The actual model input: the structured first turn when it carries
        # implicit blocks, else the entry's multimodal list or plain string.
        # Preflight, the SDK call and persistence all use this one value; all
        # bookkeeping below still uses the `user_input` string.
        run_input, layout = self._first_turn_input(turn, entry_input)

        try:
            if not resuming:
                await self._preflight_main_model_call(run_input)
        except ContextPreflightError as error:
            goal_turn.mark_error()
            response = str(error)
            if render_output:
                print_reflowable(console, Text(response, style="red"))
            return response

        if layout is not None:
            await self._stage_prompt_layout(layout)
        if first_turn:
            self._title_generation_task = asyncio.create_task(
                self._generate_title_background(turn.task_text)
            )

        if render_output and streaming_ui is None:
            # A progress notice, not answer text: keep piped stdout clean.
            status_console = console if console.is_terminal else get_adaptive_console(stderr=True)
            status_console.print()
            status_console.print("[dim]thinking...[/dim]")

        async def _run_once() -> str:
            # Re-runs on a context-overflow retry use the SAME run_input so the
            # multimodal (image blocks + text) payload is preserved across the
            # single compaction retry below.
            # Each run renders its requests against the session's current state.
            prompt_cache = await self._prompt_cache_context(layout)
            if self.streaming:
                with request_context_scope(prompt_cache):
                    return await self._handle_streaming(
                        user_input,
                        render_output=render_output,
                        streaming_ui=streaming_ui,
                        run_input=run_input,
                    )
            turn_timeout = get_turn_timeout()
            # The run's model requests record into this session as they finish.
            with self.usage_scope(MAIN, agent_run=True), request_context_scope(prompt_cache):
                with skill_run_scope(self.hooks) as run_hooks:
                    config = await self._sandbox_run_config(user_input)
                    sdk_input = await self._sandbox_run_input(user_input, run_input)
                    coro = self._runner_run(
                        self.dev_agent,
                        sdk_input,
                        session=self.session,  # Automatic history management
                        run_config=config,
                        hooks=run_hooks,
                        max_turns=get_max_turns(),
                    )
                    try:
                        if turn_timeout > 0:
                            result = await asyncio.wait_for(
                                await_with_turn_cancellation(coro),
                                timeout=turn_timeout,
                            )
                        else:
                            result = await await_with_turn_cancellation(coro)
                    except BaseException as error:
                        await self._capture_sandbox_failure(error)
                        raise
                    finally:
                        # A resumed result can include earlier outputs; count only this run's completions.
                        self._tool_call_count += run_hooks.completed_tool_calls
                    pause_notice = await self._capture_sandbox_result(result)
                # Capture token usage from result
                await self._capture_usage(result)

            # Filter output for security
            turn_response = self._filter_output(pause_notice or result.final_output)

            # Clean response output without heavy panels
            if render_output:
                if streaming_ui is not None:
                    presentation = StreamingDisplayManager(console)
                    presentation.handle_text_delta(0, turn_response)
                    presentation.finalize_text_sections()
                    _observe_presentation(streaming_ui.update_sections, presentation)
                    if not _observe_presentation(streaming_ui.finish_sections):
                        _observe_presentation(streaming_ui.set_final_text, turn_response)
                else:
                    print()  # Add space before response
                    print_reflowable(console, Text(turn_response))
                    print()  # Add space after response
            return turn_response

        # Single-shot guard: a CONTEXT_OVERFLOW on the first attempt triggers one
        # auto-compaction + re-run. A second overflow (or a broken circuit) falls
        # through to the normal error handling instead of looping.
        context_overflow_retried = False
        try:
            try:
                response = await _run_once()
            except Exception as e:
                if (
                    not context_overflow_retried
                    and not resuming
                    and not self._uses_sdk_compaction()
                    and _is_context_overflow_error(e)
                    and self._auto_compact is not None
                    and not self._auto_compact.is_circuit_broken()
                ):
                    context_overflow_retried = True
                    logger.debug(
                        "Context overflow on turn; compacting and retrying once",
                        exc_info=True,
                    )
                    # The provider refused this history as too long for the
                    # main model, so a same-prefix summary cannot fit either.
                    await self._run_auto_compact(same_prefix=False)
                    try:
                        response = await _run_once()
                    except Exception as retry_error:
                        # Still failing (or overflowing again): fall through to
                        # the normal terminal-error handling below.
                        goal_turn.mark_error()
                        error_text = f"Execution error: {_format_execution_error(retry_error)}"
                        response = f"{error_text}\n\nPlease provide new instructions."
                        if render_output:
                            print_reflowable(
                                console,
                                Text.assemble(
                                    (error_text, "red"), "\n\nPlease provide new instructions."
                                ),
                            )
                        return response
                else:
                    # Handle execution errors gracefully
                    goal_turn.mark_error()
                    error_text = f"Execution error: {_format_execution_error(e)}"
                    response = f"{error_text}\n\nPlease provide new instructions."
                    if render_output:
                        print_reflowable(
                            console,
                            Text.assemble(
                                (error_text, "red"), "\n\nPlease provide new instructions."
                            ),
                        )
                    return response
        finally:
            if self._last_turn_errored:
                goal_turn.mark_error()
            if self._last_turn_cancelled:
                goal_turn.mark_cancelled()

        # Check session cost ceiling after each turn
        cost_error = self._check_session_cost_limit()
        if cost_error:
            goal_turn.mark_error()
            if render_output:
                print_reflowable(console, Text(cost_error, style="red"))
            return cost_error

        # History is automatically saved by the session
        # No manual save needed!

        await self._refresh_magic_docs_after_turn(turn_user_input, response)

        return response

    async def handle_stream_json(
        self,
        user_input: str,
        *,
        on_event,
        include_partial_messages: bool = False,
        prepared_turn: PreparedUserTurn | None = None,
    ) -> str:
        """Handle headless stream-json execution and emit NDJSON-friendly events."""
        turn_timeout = get_turn_timeout()
        async with self._turn_lock:
            with skill_invocation_scope(), console_output_scope(False):
                from ..harness.sandbox.run_state import CONTINUE_SANDBOX_RUN

                if user_input != CONTINUE_SANDBOX_RUN:
                    self._sandbox_turn_number = getattr(self, "_sandbox_turn_number", 0) + 1
                deadline = (
                    asyncio.get_running_loop().time() + turn_timeout if turn_timeout > 0 else None
                )

                async def run_turn(prompt: str, turn: PreparedUserTurn | None = None) -> str:
                    async with _GoalTurnLifecycle(self) as goal_turn:
                        turn_coro = self._handle_stream_json_unlocked(
                            prompt,
                            on_event=on_event,
                            include_partial_messages=include_partial_messages,
                            prepared_turn=turn,
                        )
                        if deadline is None:
                            goal_turn.output = await turn_coro
                            return goal_turn.output
                        remaining = deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            turn_coro.close()
                            raise asyncio.TimeoutError
                        goal_turn.output = await asyncio.wait_for(turn_coro, timeout=remaining)
                        return goal_turn.output

                response = await run_turn(user_input, prepared_turn)

                async def run_continuation(prompt: str) -> str:
                    return await run_turn(prompt)

                return await self._run_goal_continuations(response, run_continuation)

    async def _handle_stream_json_unlocked(
        self,
        user_input: str,
        *,
        on_event,
        include_partial_messages: bool = False,
        prepared_turn: PreparedUserTurn | None = None,
    ) -> str:
        """Handle a single headless stream-json turn after the turn lock is held."""
        await self._await_cancelled_stream_settlement()
        await self._ensure_agent_initialized()
        # Best-effort: reconnect any MCP server that dropped since the last turn.
        await self._reconnect_unhealthy_mcp_servers()
        await self.refresh_mcp_tools()

        if self.dev_agent is None:
            raise RuntimeError("Agent not initialized")
        from ..harness.sandbox.run_state import CONTINUE_SANDBOX_RUN

        resuming = user_input == CONTINUE_SANDBOX_RUN
        if notice := self._sandbox_pause_notice(user_input):
            return notice
        if error := self._sandbox_model_admission_error():
            self._last_turn_errored = True
            response = f"Execution error: {error}"
            on_event({"type": "error", "error": response})
            return response
        await self._check_prompt_cache_settings()

        if not resuming:
            await self._repair_unreplayable_session_items()

        history = await self.session.get_items()
        first_turn = not resuming and not history and self._title_generation_task is None
        turn = None if resuming else prepared_turn
        if turn is None and first_turn:
            turn = self._direct_first_turn(user_input, None)
        # Stream-json never recalls memories; only a project context can
        # structure its first turn.
        run_input, layout = self._first_turn_input(turn, "" if resuming else user_input)

        initial_estimate = await self._estimate_main_call_preflight(run_input, history_tokens=0)
        if not initial_estimate.fits:
            self._last_turn_errored = True
            response = str(ContextPreflightError(initial_estimate, subject="Current input"))
            on_event({"type": "error", "error": response})
            return response

        try:
            if not resuming:
                await self._preflight_main_model_call(run_input)
        except ContextPreflightError as error:
            self._last_turn_errored = True
            response = str(error)
            on_event({"type": "error", "error": response})
            return response

        if layout is not None:
            await self._stage_prompt_layout(layout)
        if first_turn:
            self._title_generation_task = asyncio.create_task(
                self._generate_title_background(turn.task_text)
            )

        skill_scope = ExitStack()
        result = None
        run_usage = None
        try:
            prompt_cache = await self._prompt_cache_context(layout)
            run_hooks = skill_scope.enter_context(skill_run_scope(self.hooks))
            # The streamed run's task inherits this session's usage scope and
            # prompt-cache context.
            with (
                self.usage_scope(MAIN, agent_run=True) as run_usage,
                request_context_scope(prompt_cache),
            ):
                config = await self._sandbox_run_config(user_input)
                sdk_input = await self._sandbox_run_input(user_input, run_input)
                result = self._runner_run_streamed(
                    self.dev_agent,
                    sdk_input,
                    session=self.session,
                    run_config=config,
                    hooks=run_hooks,
                    max_turns=get_max_turns(),
                )

            partial_text_chunks: list[str] = []
            tool_names: dict[str, str] = {}
            reasoning_display_mode = self._reasoning_display_mode()
            async for event in result.stream_events():
                if isinstance(event, RawResponsesStreamEvent):
                    reasoning_payload = _reasoning_stream_payload(
                        event.data,
                        reasoning_display_mode,
                    )
                    if reasoning_payload is not None:
                        if include_partial_messages:
                            delta_type = (
                                "reasoning_text_delta"
                                if reasoning_payload["kind"] == "text"
                                else "reasoning_summary_delta"
                            )
                            if reasoning_payload["done"]:
                                delta_type = delta_type.replace("_delta", "_done")
                            on_event(
                                {
                                    "type": "stream_event",
                                    "event": {
                                        "delta": {
                                            "type": delta_type,
                                            "text": reasoning_payload["text"],
                                        },
                                        "output_index": reasoning_payload["output_index"],
                                    },
                                }
                            )
                        continue

                    if isinstance(event.data, ResponseTextDeltaEvent):
                        delta_text = event.data.delta
                        if delta_text:
                            partial_text_chunks.append(delta_text)
                            if include_partial_messages:
                                on_event(
                                    {
                                        "type": "stream_event",
                                        "event": {
                                            "delta": {
                                                "type": "text_delta",
                                                "text": delta_text,
                                            },
                                            "output_index": event.data.output_index,
                                        },
                                    }
                                )
                    continue

                if not isinstance(event, RunItemStreamEvent):
                    continue

                if (
                    event.name == "tool_called"
                    and hasattr(event, "item")
                    and isinstance(event.item, ToolCallItem)
                    and isinstance(event.item.raw_item, ResponseFunctionToolCall)
                ):
                    raw_item = event.item.raw_item
                    call_id = getattr(raw_item, "call_id", None) or getattr(raw_item, "id", None)
                    if call_id:
                        tool_names[call_id] = raw_item.name
                    payload = {
                        "type": "stream_event",
                        "event": {
                            "type": "tool_called",
                            "tool_name": raw_item.name,
                        },
                    }
                    arguments = getattr(raw_item, "arguments", None)
                    if arguments:
                        payload["event"]["arguments"] = arguments
                    on_event(payload)
                    continue

                if (
                    event.name == "tool_output"
                    and hasattr(event, "item")
                    and isinstance(event.item, ToolCallOutputItem)
                ):
                    self._tool_call_count += 1
                    output_item = event.item
                    tool_call_id = getattr(output_item, "tool_call_id", None)
                    output = getattr(output_item, "output", None)
                    payload = {
                        "type": "stream_event",
                        "event": {
                            "type": "tool_output",
                            "tool_name": tool_names.get(tool_call_id),
                            "output": self._filter_output(str(output or "")),
                        },
                    }
                    on_event(payload)
            pause_notice = await self._capture_sandbox_result(result)
        except asyncio.CancelledError:
            if result is not None:
                self._retain_cancelled_stream_settlement(result)
            raise
        except Exception as error:
            await self._capture_sandbox_failure(error, result)
            raise
        finally:
            skill_scope.close()
            if result is not None:
                await self._capture_available_usage(result, run_usage)

        # Check session cost ceiling after each headless turn
        if notice := pause_notice:
            for row in self._last_sandbox_approvals:
                on_event(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "approval_requested",
                            "approval_id": row["id"],
                            "tool_name": row["tool"],
                            "call_id": row["call_id"],
                            "arguments": row["arguments"],
                        },
                    }
                )
            on_event({"type": "sandbox_paused", "approvals": self._last_sandbox_approvals})
            return notice
        cost_error = self._check_session_cost_limit()
        if cost_error:
            self._last_turn_errored = True
            on_event({"type": "error", "error": cost_error})
            return cost_error

        final_response = result.final_output
        if final_response is None:
            final_response = "".join(partial_text_chunks)
        else:
            final_response = str(final_response)
        filtered_response = self._filter_output(final_response)
        await self._refresh_magic_docs_after_turn(user_input, filtered_response)
        return filtered_response

    def _goal_cumulative_tokens(self) -> int:
        """Cumulative billable tokens used as the goal accounting baseline."""
        usage = self.usage_tracker.session_usage
        return int(getattr(usage, "input_tokens", 0)) + int(getattr(usage, "output_tokens", 0))

    def _check_session_cost_limit(self) -> str | None:
        """Return an error message if the session cost exceeds the configured ceiling.

        The ceiling is read from ``KODER_MAX_SESSION_COST`` (default: no limit).
        When unset or set to ``0``, cost limiting is disabled. It compares the
        request-level cost floor: a complete cost as it is, a partial one by
        the least it can be (its known subtotal plus input of an unreported
        cache class at the lowest rate it may carry), which the message says.
        An unknown cost (OAuth or unpriced models) never counts as zero; it
        cannot trigger the ceiling, and a notice says so once per session.
        """
        from .constants import get_max_session_cost

        max_cost = get_max_session_cost()
        if max_cost <= 0:
            return None
        summary = self.usage_tracker.summary()
        completeness = getattr(summary, "cost_completeness", "complete")
        current_cost = float(getattr(summary, "cost_floor", summary.total_cost))
        if current_cost >= max_cost:
            spent, note = f"${current_cost:.4f}", ""
            if completeness != "complete":
                spent, note = f"at least {spent}", "; some request costs are unavailable"
            return (
                f"Session cost limit reached ({spent} >= ${max_cost:.2f}{note}). "
                "Adjust KODER_MAX_SESSION_COST to raise the ceiling."
            )
        if completeness != "complete" and not getattr(self, "_cost_limit_notice_shown", False):
            self._cost_limit_notice_shown = True
            if completeness == "unknown" and current_cost <= 0:
                notice = (
                    "Session cost is unavailable (unpriced model or no provider usage), "
                    "so KODER_MAX_SESSION_COST cannot be enforced."
                )
            else:
                notice = (
                    "Some request costs are unavailable; KODER_MAX_SESSION_COST is "
                    f"checked against the known minimum (${current_cost:.4f})."
                )
            _print_scheduler_notice(notice)
        return None

    async def _finish_goal_turn(self, *, error: bool = False, cancelled: bool = False) -> None:
        """Charge the finished turn against the session goal (best effort)."""
        try:
            await self.goal_runtime.on_turn_end(
                self._goal_cumulative_tokens(),
                error=error,
                cancelled=cancelled,
            )
        except Exception:
            logger.debug("Goal turn accounting failed", exc_info=True)

    async def _refresh_magic_docs_after_turn(self, user_input: str, response: str) -> None:
        """Best-effort Magic Doc refresh after a completed Koder turn."""

        try:
            from ..harness.magic_docs import refresh_tracked_magic_docs

            await asyncio.to_thread(
                refresh_tracked_magic_docs,
                user_input,
                response,
                cwd=Path(os.getcwd()),
            )
        except Exception:
            logger.debug("Magic Doc refresh failed", exc_info=True)

    async def _handle_streaming(
        self,
        user_input: str,
        *,
        render_output: bool = True,
        streaming_ui: StreamingOutputUI | None = None,
        run_input: Any = None,
    ) -> str:
        """Handle streaming execution while preserving terminal scrollback.

        ``run_input`` is the actual model input (multimodal list or plain
        string). When ``None`` we fall back to the ``user_input`` string so the
        plain-text path is unchanged. ``user_input`` remains the string used for
        display/bookkeeping regardless.
        Disabling rendering keeps the SDK stream, result and existing cancellation
        owner, but must not mount Rich Live or write human output.
        """
        import sys

        if run_input is None:
            run_input = user_input

        render_console = render_output and streaming_ui is None
        # Create the streaming display manager
        display_manager = StreamingDisplayManager(console)
        # Two presentations only: the interactive TUI's semantic sections, or
        # (headless) Rich Live / plain output on the console.
        semantic_ui = streaming_ui if render_output else None
        display_manager.strict_identity = semantic_ui is not None

        # The raw-terminal ESC listener only works when we own stdin (Unix TTY,
        # no interactive TUI). In the TUI, prompt_toolkit owns stdin, so
        # cancellation is routed via the stream's ESC keybinding instead
        # (set_cancel_callback below).
        esc_enabled = streaming_ui is None and sys.platform != "win32" and sys.stdin.isatty()

        def _body_with_indicator():
            # Rich Live refreshes on its own timer thread, so the indicator
            # animates during silent gaps.
            body = display_manager.get_display_content()
            if not working_indicator.is_active:
                return body
            status = working_indicator.status_text(esc_hint=esc_enabled)
            return Group(body, Text(status, style="dim"))

        def refresh_external_display():
            if semantic_ui is not None:
                _observe_presentation(semantic_ui.update_sections, display_manager)

        def finish_external_display(*args, **kwargs):
            if not _observe_presentation(semantic_ui.finish_sections, *args, **kwargs):
                text = display_manager.get_final_text()
                if kwargs.get("notice"):
                    text = text + "\n" + kwargs["notice"]
                _observe_presentation(semantic_ui.set_final_text, text)

        refresh_subagent_display = refresh_external_display

        def handle_subagent_display_event(event: SubagentDisplayEvent) -> None:
            if display_manager.handle_subagent_event(event):
                refresh_subagent_display()

        # Add space before streaming starts
        if render_console:
            print()
        elif semantic_ui is not None:
            refresh_external_display()

        # Run the agent in streaming mode
        if self.dev_agent is None:
            if render_output:
                console.print("[dim red]Agent not initialized[/dim red]")
            return "Agent not initialized"

        skill_scope = ExitStack()
        run_hooks = skill_scope.enter_context(skill_run_scope(self.hooks))
        skill_scope.enter_context(subagent_display_scope(handle_subagent_display_event))
        try:
            # The streamed run's task inherits this session's usage scope.
            with self.usage_scope(MAIN, agent_run=True) as run_usage:
                config = await self._sandbox_run_config(user_input)
                sdk_input = await self._sandbox_run_input(user_input, run_input)
                pending = getattr(self._sandbox_workflow(), "pending_run", None)
                if pending is not None and pending.data["phase"] == "executing":
                    # The SDK resumes the approved call without emitting its old call event.
                    display_manager.strict_identity = True
                    for row in pending.data["approvals"]:
                        display_manager.handle_tool_called(
                            SimpleNamespace(
                                raw_item=SimpleNamespace(
                                    name=row["tool"],
                                    call_id=row["call_id"],
                                    arguments=row["arguments"],
                                )
                            )
                        )
                        display_manager.active_tool_calls[row["call_id"]].rejected = (
                            pending.data["decisions"][row["id"]] == "rejected"
                        )
                result = self._runner_run_streamed(
                    self.dev_agent,
                    sdk_input,
                    session=self.session,  # Automatic history management
                    run_config=config,
                    hooks=run_hooks,
                    max_turns=get_max_turns(),
                )
            reasoning_display_mode = self._reasoning_display_mode()
        except BaseException:
            skill_scope.close()
            raise

        # Reuse the turn-wide cancellation scope established before retrieval
        # and preflight. Direct unit callers get a local scope as a fallback.
        cancellation_scope = current_turn_cancellation_scope()
        local_cancellation_scope = cancellation_scope is None
        if cancellation_scope is None:
            cancellation_scope = TurnCancellationScope()
        cancel_token = cancellation_scope.token
        execution_error = None  # Track errors for handling after Live context exits

        async def handle_escape():
            """Callback when ESC key is pressed."""
            cancellation_scope.cancel()

        def handle_escape_sync():
            """Synchronous ESC hook for the prompt_toolkit streaming UI."""
            cancellation_scope.cancel()

        remove_result_cancel = cancellation_scope.add_callback(
            lambda: result.cancel(mode="immediate")
        )

        # In the interactive TUI, register cancellation with its ESC binding.
        ui_set_cancel = (
            getattr(streaming_ui, "set_cancel_callback", None) if streaming_ui is not None else None
        )
        if callable(ui_set_cancel) and local_cancellation_scope:
            try:
                ui_set_cancel(handle_escape_sync)
            except BaseException:
                try:
                    remove_result_cancel()
                finally:
                    skill_scope.close()
                raise

        async def consume_stream_events(on_update) -> None:
            nonlocal execution_error
            try:
                async with escape_listener(
                    on_escape=handle_escape,
                    enabled=esc_enabled and local_cancellation_scope,
                ):
                    stream_iter = result.stream_events()
                    async for event in iter_with_cancellation(stream_iter, cancel_token):
                        if cancellation_scope.is_cancelled:
                            break

                        try:
                            should_update = False

                            if isinstance(event, RawResponsesStreamEvent):
                                # Spinner "↓ N tokens" and "thinking" substatus.
                                stream_delta = getattr(event.data, "delta", None)
                                if isinstance(stream_delta, str) and stream_delta:
                                    working_indicator.note_output(
                                        stream_delta,
                                        reasoning=str(
                                            getattr(event.data, "type", "") or ""
                                        ).startswith("response.reasoning"),
                                    )
                                reasoning_payload = _reasoning_stream_payload(
                                    event.data,
                                    reasoning_display_mode,
                                )
                                if reasoning_payload is not None:
                                    if reasoning_payload["kind"] == "summary":
                                        # Latest summary title becomes the spinner verb.
                                        working_indicator.note_reasoning_summary(
                                            reasoning_payload["text"],
                                            key=(
                                                reasoning_payload["item_id"],
                                                reasoning_payload["output_index"],
                                                reasoning_payload["part_index"],
                                            ),
                                            done=reasoning_payload["done"],
                                        )
                                    if reasoning_payload["done"]:
                                        should_update = display_manager.handle_reasoning_done(
                                            reasoning_payload["item_id"],
                                            reasoning_payload["output_index"],
                                            reasoning_payload["text"],
                                            kind=reasoning_payload["kind"],
                                            part_index=reasoning_payload["part_index"],
                                        )
                                    else:
                                        should_update = display_manager.handle_reasoning_delta(
                                            reasoning_payload["item_id"],
                                            reasoning_payload["output_index"],
                                            reasoning_payload["text"],
                                            kind=reasoning_payload["kind"],
                                            part_index=reasoning_payload["part_index"],
                                        )
                                elif isinstance(event.data, ResponseTextDeltaEvent):
                                    delta_text = event.data.delta
                                    output_index = event.data.output_index

                                    if delta_text:
                                        should_update = display_manager.handle_text_delta(
                                            output_index, delta_text
                                        )

                            elif isinstance(event, RunItemStreamEvent):
                                if event.name == "tool_called":
                                    if (
                                        hasattr(event, "item")
                                        and isinstance(event.item, ToolCallItem)
                                        and isinstance(
                                            event.item.raw_item, ResponseFunctionToolCall
                                        )
                                    ):
                                        working_indicator.set_activity(event.item.raw_item.name)
                                        should_update = display_manager.handle_tool_called(
                                            event.item
                                        )

                                elif event.name == "tool_output":
                                    if hasattr(event, "item") and isinstance(
                                        event.item, ToolCallOutputItem
                                    ):
                                        self._tool_call_count += 1
                                        # Only advertise a tool while it is running.
                                        working_indicator.set_activity(None)
                                        should_update = display_manager.handle_tool_output(
                                            event.item
                                        )

                                elif event.name == "message_output_created":
                                    pass
                                elif event.name == "handoff_requested":
                                    working_indicator.set_activity("agent_handoff")
                                    if semantic_ui is not None:
                                        should_update = display_manager.handle_notice(
                                            "Agent handoff requested",
                                            source_id=_stream_item_source_id(
                                                getattr(event, "item", None)
                                            ),
                                        )
                                    else:
                                        should_update = display_manager.handle_tool_called(
                                            _HandoffToolItem()
                                        )
                                elif event.name == "handoff_occured":
                                    working_indicator.set_activity(None)
                                    if semantic_ui is not None:
                                        should_update = display_manager.handle_notice(
                                            "Agent handoff completed",
                                            source_id=_stream_item_source_id(
                                                getattr(event, "item", None)
                                            ),
                                        )
                                    else:
                                        should_update = display_manager.handle_tool_output(
                                            _HandoffOutputItem()
                                        )
                                elif event.name == "reasoning_item_created":
                                    if reasoning_display_mode != "off" and hasattr(event, "item"):
                                        should_update = display_manager.handle_reasoning_item(
                                            getattr(event.item, "raw_item", None),
                                            mode=reasoning_display_mode,
                                        )

                            elif isinstance(event, AgentUpdatedStreamEvent):
                                pass

                            if should_update:
                                on_update()

                        except Exception as e:
                            logger.debug("Event processing error", exc_info=True)
                            if render_console:
                                console.print(f"[dim red]Event processing error: {e}[/dim red]")
                            elif semantic_ui is not None and display_manager.handle_notice(
                                f"Event processing error: {e}"
                            ):
                                on_update()

            except Exception as e:
                execution_error = e

        try:
            try:
                if render_console:
                    # Use Rich Live for proper formatting during streaming.
                    with Live(
                        get_renderable=_body_with_indicator,
                        console=console,
                        refresh_per_second=8,
                        transient=True,
                        vertical_overflow="crop",
                    ) as live:
                        refresh_subagent_display = live.refresh
                        await consume_stream_events(live.refresh)
                else:
                    await consume_stream_events(refresh_external_display)
                if execution_error is not None:
                    await self._capture_sandbox_failure(execution_error, result)
                pause_notice = (
                    await self._capture_sandbox_result(result)
                    if execution_error is None and not cancellation_scope.is_cancelled
                    else None
                )
            except asyncio.CancelledError:
                self._retain_cancelled_stream_settlement(result)
                await self._capture_available_usage(result, run_usage)
                raise
        finally:
            try:
                # Detach the ESC hook so a stale callback can't cancel a later turn.
                if callable(ui_set_cancel) and local_cancellation_scope:
                    ui_set_cancel(None)
            finally:
                try:
                    remove_result_cancel()
                finally:
                    skill_scope.close()

        await self._capture_available_usage(result, run_usage)

        # After Rich Live context ends, perform intelligent cleanup
        working_indicator.set_activity(None)
        display_manager.finalize_text_sections()
        if semantic_ui is not None:
            refresh_external_display()

        # Handle execution error after Live context has properly closed
        if execution_error is not None:
            # A context-window overflow must propagate so the caller's single
            # compact+retry guard can fire. Swallowing it into a returned error
            # string here (as every non-overflow error is) made that retry DEAD
            # CODE on the default streaming path — the guard only ever ran on the
            # rarely-used non-streaming path. The Live context has already closed
            # cleanly above, so re-raising here is safe; _run_once() propagates it
            # and the except-block in _run_turn_unlocked compacts and re-runs once.
            if _is_context_overflow_error(execution_error):
                raise execution_error
            # Record for goal accounting: a terminal turn error blocks the goal
            # so automatic continuation cannot loop on the same failure.
            self._last_turn_errored = True
            error_msg = f"Execution error: {_format_execution_error(execution_error)}"
            if semantic_ui is not None:
                from ..ui.contracts import SectionPhase
                from ..ui.copy import ui_debug_enabled

                error_copy = _execution_error_copy(execution_error)
                logger.info("Turn failed: %s", error_copy.details, exc_info=execution_error)
                notice = error_copy.notice
                if ui_debug_enabled():
                    notice = f"{notice}\nDetails: {error_copy.details}"
                finish_external_display(SectionPhase.FAILED, notice=notice)
                return f"{error_msg}\n\nPlease provide new instructions."
            partial_content = display_manager.get_display_content()
            error_renderables: list[Any] = []
            if self._has_content(partial_content):
                error_renderables.extend([partial_content, Text()])
            error_renderables.extend(
                [
                    Text(error_msg, style="red"),
                    Text(),
                    Text("Please provide new instructions."),
                ]
            )
            final_content = Group(*error_renderables)
            if render_console:
                print()
                print_reflowable(console, final_content)
                print()
            return f"{error_msg}\n\nPlease provide new instructions."

        # Handle cancellation case
        if cancellation_scope.is_cancelled:
            self._retain_cancelled_stream_settlement(result)
            # Record for goal accounting: a user interrupt pauses the active goal.
            self._last_turn_cancelled = True
            if semantic_ui is not None:
                from ..ui.contracts import SectionPhase

                finish_external_display(
                    SectionPhase.CANCELLED, notice="Operation cancelled by user"
                )
                return (
                    display_manager.get_final_text()
                    or "Operation cancelled. You can provide additional instructions."
                )
            # Rich Live with transient=True clears content on exit, so we need to re-print
            # Get partial content that was accumulated during streaming (as Rich renderable)
            partial_content = display_manager.get_display_content()
            partial_text = display_manager.get_final_text()

            if render_console:
                # Show the partial output with proper formatting (colors and markdown preserved)
                if self._has_content(partial_content):
                    print()  # Add spacing
                    print_reflowable(console, partial_content)
                elif partial_text and partial_text.strip():
                    print()  # Add spacing
                    print_reflowable(console, Text(partial_text))

                # Show cancellation message
                console.print("\n[yellow]Operation cancelled by user[/yellow]")
                console.print()

            # Return partial text for session history
            return partial_text or "Operation cancelled. You can provide additional instructions."

        if pause_notice:
            for item in result.interruptions:
                display_manager.handle_tool_approval(item)
            display_manager.handle_notice(pause_notice, source_id="sandbox-run-pause")
            if semantic_ui is not None:
                refresh_external_display()
                finish_external_display()
            elif render_console:
                print_reflowable(console, display_manager.get_display_content())
            return pause_notice

        if semantic_ui is not None:
            final_response = display_manager.get_final_text()
            if not final_response:
                final_response = self._filter_output(result.final_output)
                if final_response:
                    display_manager.handle_text_delta(0, final_response)
                    display_manager.finalize_text_sections()
                    refresh_external_display()
            finish_external_display()
            return self._filter_output(final_response)

        # Get final content for permanent display (Rich Group with proper formatting)
        final_content = display_manager.get_display_content()

        # Rich Live uses in-place updates while streaming. Re-print the final
        # renderable so the completed turn is written to scrollback and remains
        # reviewable after the next prompt is drawn.
        if render_console and self._has_content(final_content):
            print()  # Add spacing
            print_reflowable(console, final_content)
            print()  # Add spacing after

        # Get final text response for context saving
        final_response = display_manager.get_final_text()
        if not final_response:
            # Fallback to result.final_output if no text was captured
            final_response = self._filter_output(result.final_output)
        else:
            final_response = self._filter_output(final_response)

        return final_response

    def _get_display_input(self, user_input: str) -> str:
        """Get a filtered version of user input for display purposes."""
        # Hidden goal-continuation prompts are collapsed to their marker line.
        if user_input.startswith(GOAL_CONTINUATION_MARKER):
            return GOAL_CONTINUATION_MARKER

        # Strip the injected ephemeral memory block so it never shows up in the
        # displayed user message. The block ends at the "---" separator that the
        # injection adds between memories and the real user request.
        if user_input.startswith(MEMORY_CONTEXT_MARKER):
            separator = "\n\n---\n\n"
            idx = user_input.find(separator)
            if idx != -1:
                user_input = user_input[idx + len(separator) :]

        # Check if input contains AGENTS.md content
        if "AGENTS.md content:" in user_input:
            lines = user_input.split("\n")
            filtered_lines = []
            skip_koder_content = False

            for line in lines:
                if "AGENTS.md content:" in line:
                    skip_koder_content = True
                    continue
                elif skip_koder_content and line.startswith("User request:"):
                    skip_koder_content = False
                    filtered_lines.append(line)
                elif not skip_koder_content:
                    filtered_lines.append(line)

            return "\n".join(filtered_lines)

        return user_input

    def _filter_output(self, text: str) -> str:
        """Filter sensitive information from output."""
        import re

        # Handle None or non-string input
        if text is None:
            return ""
        if not isinstance(text, str):
            text = str(text)

        # Filter API keys and tokens
        text = re.sub(r"sk-\w{10,}", "[TOKEN]", text)
        text = re.sub(
            r"(api[_-]?key|token|secret)[\s:=]+[\w-]{10,}", "[REDACTED]", text, flags=re.IGNORECASE
        )
        return text

    def _encode_token_count(self, text: str) -> int:
        """Estimate tokens with the session encoder, falling back to chars/4."""
        if not text:
            return 0
        try:
            encoder = getattr(self.session, "encoder", None)
            if encoder is not None:
                return len(encoder.encode(text))
        except Exception:
            pass
        return max(1, len(text) // 4)

    def _estimate_instruction_context_tokens(self) -> int:
        """Estimate the agent's fixed system/developer instructions."""
        if self._instruction_context_tokens_cache is not None:
            return self._instruction_context_tokens_cache
        instructions = getattr(self.dev_agent, "instructions", None)
        total = 0
        if isinstance(instructions, str):
            total = self._encode_token_count(instructions)
        self._instruction_context_tokens_cache = total
        return total

    def _estimate_tool_schema_tokens(self) -> int:
        """Estimate serialized tool definitions sent with each request."""
        if self._tool_schema_tokens_cache is not None:
            return self._tool_schema_tokens_cache

        tool_payload = []
        tools = getattr(self.dev_agent, "tools", None) or self.tools
        for tool in tools or []:
            tool_payload.append(
                {
                    "name": getattr(tool, "name", None),
                    "description": getattr(tool, "description", None),
                    "parameters": getattr(tool, "params_json_schema", None),
                }
            )

        total = 0
        if tool_payload:
            try:
                total = self._encode_token_count(
                    json.dumps(tool_payload, ensure_ascii=False, default=str)
                )
            except Exception:
                total = self._encode_token_count(str(tool_payload))

        self._tool_schema_tokens_cache = total
        return total

    def _estimate_static_context_tokens(self) -> int:
        """Estimate system prompt and tool schema tokens sent with each request."""
        if self._static_context_tokens_cache is not None:
            return self._static_context_tokens_cache

        total = self._estimate_instruction_context_tokens() + self._estimate_tool_schema_tokens()
        self._static_context_tokens_cache = total
        return total

    def _estimate_run_input_tokens(self, run_input: Any) -> int:
        """Estimate only the current turn input, excluding persisted history."""
        try:
            return estimate_message_tokens(
                {"role": "user", "content": run_input},
                model=self._context_model_name,
            )
        except Exception:
            return self._encode_token_count(str(run_input))

    async def _estimate_session_tokens(self) -> int:
        """Estimate tokens persisted in the conversation session."""
        session_items = await self.session.get_items()
        if self._uses_sdk_compaction():
            await self._active_compaction().refresh_pins()
            session_items = self._active_compaction().project(session_items)
        if not session_items:
            return 0
        complete_item_estimate = estimate_messages_tokens(
            [item for item in session_items if isinstance(item, dict)],
            model=self._context_model_name,
        )
        try:
            session_estimate = self.session._estimate_tokens(session_items)
            if inspect.isawaitable(session_estimate):
                session_estimate = await session_estimate
            return max(
                complete_item_estimate,
                int(session_estimate),
            )
        except Exception:
            return complete_item_estimate

    async def _estimate_main_call_preflight(
        self,
        run_input: Any,
        *,
        history_tokens: int | None = None,
    ) -> ContextPreflightEstimate:
        """Estimate all context components for a main scheduler model call."""
        if self._auto_compact is not None:
            context_window = self._auto_compact.context_window
            response_reserve = self._auto_compact.max_output_tokens
        else:
            model_name = self._context_model_name or get_model_name()
            context_window = get_configured_context_window(model_name)
            response_reserve = get_maximum_output_tokens(
                model_name,
                max_context_size=context_window,
            )

        if history_tokens is None:
            history_tokens = await self._estimate_session_tokens()

        return estimate_context_preflight(
            context_window=context_window,
            response_reserve=response_reserve,
            static_tokens=self._estimate_instruction_context_tokens(),
            tool_tokens=self._estimate_tool_schema_tokens(),
            history_tokens=history_tokens,
            input_tokens=self._estimate_run_input_tokens(run_input),
        )

    async def _preflight_main_model_call(self, run_input: Any) -> ContextPreflightEstimate:
        """Compact recoverable history pressure once or reject before provider I/O."""
        estimate = await self._estimate_main_call_preflight(run_input)
        if estimate.fits:
            return estimate
        if not estimate.history_recoverable:
            raise ContextPreflightError(estimate, subject="Current input")
        if self._uses_sdk_compaction():
            raise ContextPreflightError(
                estimate, subject="Request history (use /compact before continuing)"
            )
        if self._auto_compact is None or self._auto_compact.is_circuit_broken():
            raise ContextPreflightError(estimate, subject="Request history")

        await self._run_auto_compact()
        compacted_estimate = await self._estimate_main_call_preflight(run_input)
        if not compacted_estimate.fits:
            raise ContextPreflightError(compacted_estimate, subject="Request after compaction")
        return compacted_estimate

    def _uses_sdk_compaction(self):
        return getattr(self._active_compaction(), "enabled", False) is True

    def _active_compaction(self):
        graph = getattr(self, "composition", None)
        if graph is not None:
            return graph.compaction
        sandbox = getattr(self, "sandbox", None)
        return getattr(sandbox, "compaction", None)

    async def refresh_context_usage_from_session(
        self,
        session_items: list[dict] | None = None,
    ) -> int:
        """Refresh status-line context tokens from the current persisted session."""
        if session_items is None:
            try:
                session_items = [
                    item for item in await self.session.get_items() if isinstance(item, dict)
                ]
            except Exception:
                session_items = []

        if self._uses_sdk_compaction():
            await self._active_compaction().refresh_pins()
            session_items = self._active_compaction().project(session_items)
        session_tokens = estimate_messages_tokens(session_items) if session_items else 0
        context_tokens = self._estimate_static_context_tokens() + session_tokens
        self.usage_tracker.session_usage.current_context_tokens = context_tokens
        self._save_usage_snapshot()
        return context_tokens

    async def _journal_started_tool_call(self, call_id: str, name: str, arguments: str) -> None:
        """Record an admitted main-agent call until the SDK persists its result."""
        record = getattr(self.session, "record_tool_call_started", None)
        if callable(record):
            await record(call_id, name, arguments)

    async def recover_interrupted_tool_calls(self) -> list[str]:
        """Close calls a killed/cancelled run left without a result; never re-run.

        Call only at a startup or run boundary, after cancelled-stream
        settlement, so no tool of this process is still executing.
        """
        recover = getattr(self.session, "recover_interrupted_tool_calls", None)
        if not callable(recover):
            return []
        try:
            return list(await recover())
        except Exception:
            logger.debug("Failed to recover interrupted tool calls", exc_info=True)
            return []

    async def _repair_unreplayable_session_items(self) -> None:
        """Drop invalid persisted items that would make the SDK reject the next run."""
        if not hasattr(self.session, "get_items"):
            return
        await self.recover_interrupted_tool_calls()
        if self._session_replace_items() is None and (
            not hasattr(self.session, "clear_session") or not hasattr(self.session, "add_items")
        ):
            return
        try:
            items = await self.session.get_items()
        except Exception:
            return

        replayable_items = replayable_session_items(items)
        if len(replayable_items) == len(items):
            await self._append_interruption_marker_if_needed(replayable_items)
            return

        # Snapshot the original items so any failed rewrite can restore exactly
        # the pre-operation history.
        original_snapshot = list(items)
        uses_atomic_replace = self._session_replace_items() is not None
        try:
            # Dropping items the provider would reject rolls the history back.
            await self._replace_session_items(replayable_items, prefix_event="rewind")
            await self.refresh_context_usage_from_session(replayable_items)
            await self._append_interruption_marker_if_needed(replayable_items)
        except Exception:
            logger.debug("Failed to repair unreplayable session items", exc_info=True)
            if not uses_atomic_replace:
                await self._restore_session_items(original_snapshot)

    def _session_replace_items(self):
        """Return a real replace capability without inventing one on mocks."""
        if inspect.getattr_static(self.session, "replace_items", None) is None:
            return None
        replace_items = getattr(self.session, "replace_items", None)
        return replace_items if callable(replace_items) else None

    @staticmethod
    def _ends_with_complete_tool_pair(items: list[dict]) -> bool:
        """Return whether history ends in a complete Responses tool-call/result run."""
        if not items or items[-1].get("type") != "function_call_output":
            return False

        start = len(items)
        for index in range(len(items) - 1, -1, -1):
            if items[index].get("type") in {"function_call", "function_call_output"}:
                start = index
                continue
            break

        tail = items[start:]
        calls: set[str] = set()
        outputs: set[str] = set()
        for item in tail:
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                return False
            if item.get("type") == "function_call":
                if call_id in calls:
                    return False
                calls.add(call_id)
            else:
                if call_id not in calls or call_id in outputs:
                    return False
                outputs.add(call_id)
        return bool(calls) and calls == outputs

    async def _append_interruption_marker_if_needed(
        self,
        items: list[dict] | None = None,
    ) -> bool:
        """Close an interrupted tool tail with one synthetic assistant message."""
        if not hasattr(self.session, "get_items") or not hasattr(self.session, "add_items"):
            return False
        if items is None:
            try:
                items = [item for item in await self.session.get_items() if isinstance(item, dict)]
            except Exception:
                return False
        if not self._ends_with_complete_tool_pair(items):
            return False

        marker = {"role": "assistant", "content": SYNTHETIC_INTERRUPTION_MARKER}
        try:
            await self.session.add_items([marker])
            await self.refresh_context_usage_from_session([*items, marker])
        except Exception:
            logger.debug("Failed to append synthetic interruption marker", exc_info=True)
            return False
        return True

    async def _replace_session_items(
        self,
        items: list,
        *,
        prefix_event: str | None = "compaction",
        prompt_layout: PromptLayout | None = None,
    ) -> None:
        """Replace history, preferring the atomic exact session capability.

        The new history is no continuation of the requests sent so far, so a
        completed replacement declares ``prefix_event`` for the next request
        (design 7.1): compaction unless the caller names the event, and none
        for an exact restore of the history those requests continued.
        ``prompt_layout`` describes the new first user item and is written in
        the same exact replacement (design 3.4), which it requires.
        """
        replace_items = self._session_replace_items()
        if replace_items is not None:
            if prompt_layout is None:
                await replace_items(items)
            else:
                await replace_items(items, prompt_layout=prompt_layout)
            self._declare_prefix_event(prefix_event)
            return
        if prompt_layout is not None:
            raise RuntimeError("Session cannot replace its history together with its layout")

        if not hasattr(self.session, "clear_session") or not hasattr(self.session, "add_items"):
            raise RuntimeError("Session does not support exact history replacement")

        await self.session.clear_session()
        saved_threshold = getattr(self.session, "summarization_threshold", None)
        try:
            if hasattr(self.session, "summarization_threshold"):
                self.session.summarization_threshold = 2**31
            await self.session.add_items(items)
        finally:
            if hasattr(self.session, "summarization_threshold"):
                self.session.summarization_threshold = saved_threshold
        self._declare_prefix_event(prefix_event)

    async def _restore_session_items(self, snapshot: list) -> None:
        """Restore exactly the pre-rewrite snapshot or raise loudly."""
        try:
            # The fallback replacement clears any partially-written compacted
            # items before restoring, preventing append-style duplication.
            await self._replace_session_items(snapshot, prefix_event=None)
            if not hasattr(self.session, "get_items"):
                raise RuntimeError("Session cannot verify restored history")
            restored = await self.session.get_items()
            if restored != snapshot:
                raise RuntimeError(
                    "Session history restoration verification failed: restored items differ"
                )
        except Exception as exc:
            logger.critical(
                "Failed to restore session items exactly after a failed rewrite",
                exc_info=True,
            )
            raise RuntimeError("Failed to restore session history exactly") from exc

    @staticmethod
    def _usage_int(obj, *names: str) -> int:
        """Read an integer usage field without letting mocks leak into math."""
        for name in names:
            value = getattr(obj, name, 0)
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                return int(value)
        return 0

    def _save_usage_snapshot(self) -> None:
        if self.usage_path is None:
            return
        try:
            self.usage_tracker.save(self.usage_path)
        except Exception:
            logger.debug("Failed to save usage snapshot to %s", self.usage_path, exc_info=True)

    def _usage_owner(self) -> UsageOwner | None:
        """This session's usage owner, resolved from the current tracker."""
        tracker = getattr(self, "usage_tracker", None)
        if tracker is None:
            return None
        session_id = getattr(getattr(self, "session", None), "session_id", None)
        return UsageOwner(
            tracker=tracker,
            session_id=session_id if isinstance(session_id, str) else None,
            snapshot_path=getattr(self, "usage_path", None),
        )

    def usage_scope(self, operation_kind: str = MAIN, *, agent_run: bool = False):
        """Bind this session's usage owner for model requests started in the scope.

        Hold it only in synchronous or coroutine code. Slash commands and side
        jobs (such as a compaction executor calling the agent's model) bind
        their ``operation_kind`` here, so their requests record into this
        session even if they finish after a session switch.
        """
        return bind_usage_scope(self._usage_owner(), operation_kind, agent_run=agent_run)

    async def _capture_available_usage(
        self, result: Any, run_usage: UsageScope | None = None
    ) -> None:
        """Capture partial provider usage without letting caller cancellation skip it.

        ``run_usage`` is the run's usage scope, so the flush sees the requests
        its model wrappers already recorded.
        """
        task = asyncio.create_task(
            self._capture_usage(result), context=context_with_usage_scope(run_usage)
        )
        await _await_owned_task(task)

    async def _capture_usage(self, result) -> None:
        """Flush one agent run's usage and refresh the context estimate.

        The run's model wrappers already recorded each of its requests in this
        session's tracker, so the SDK aggregate is never added on top of them;
        it only checks them (``_reconcile_run_usage``). Only when the run
        observed nothing (models without Koder's wrappers, such as test
        doubles) are the SDK's per-request entries normalized instead. Missing
        usage is recorded as missing, never billed from an estimate. The
        separate ``context_tokens`` value drives the status-line "context
        window size" and may use the larger of the API or estimated context so
        we do not under-report the effective context. A due session memory
        extraction starts in the background; the flush never waits for it.
        """
        try:
            usage = getattr(getattr(result, "context_wrapper", None), "usage", None)
            scope = current_usage_scope()
            observed = (
                list(scope.run.records)
                if scope is not None
                and scope.run is not None
                and scope.owner.tracker is self.usage_tracker
                else []
            )
            if not observed:
                records, per_request = self._sdk_usage_records(usage)
                for record in records:
                    self.usage_tracker.record_request(record, per_request=per_request)
            else:
                self._reconcile_run_usage(observed, usage)
            self.usage_tracker.record_run()

            context_tokens = None
            api_context_tokens = self._api_context_tokens(observed, usage)
            output_tokens = 0
            final_output = getattr(result, "final_output", None)
            if api_context_tokens <= 0 and final_output and hasattr(self.session, "encoder"):
                # Sizes the context only; an estimate is never billed.
                output_tokens = self._encode_token_count(str(final_output))

            try:
                session_tokens = await self._estimate_session_tokens()
            except Exception:
                # Usage capture is observational and must not discard otherwise
                # usable API/output accounting when session storage is
                # temporarily unavailable. Main-call preflight remains fail
                # closed and does not use this fallback.
                logger.debug("Failed to estimate session tokens for usage capture", exc_info=True)
                session_tokens = 0
            static_tokens = self._estimate_static_context_tokens()
            estimated_context_tokens = static_tokens + session_tokens

            # CONTEXT (status line) — independent of billing. Use the larger of
            # the API-reported context and our estimate so we do not under-report
            # the effective context window.
            if api_context_tokens > 0 or estimated_context_tokens > 0:
                context_tokens = max(api_context_tokens, estimated_context_tokens)
                if api_context_tokens <= 0 and output_tokens > 0:
                    context_tokens += output_tokens
            if context_tokens is not None:
                self.usage_tracker.session_usage.current_context_tokens = context_tokens
            self._save_usage_snapshot()

            # Check auto-compact threshold
            interruptions = getattr(result, "interruptions", None)
            paused = isinstance(interruptions, list) and bool(interruptions)
            if (
                self._auto_compact
                and context_tokens
                and not paused
                and not self._uses_sdk_compaction()
            ):
                if self._auto_compact.should_compact(context_tokens):
                    await self._run_auto_compact()

            # Check session memory extraction trigger
            if context_tokens:
                self._start_session_memory_extraction(context_tokens, self._tool_call_count)
        except Exception:
            logger.debug("Failed to capture usage from result", exc_info=True)

    def _reconcile_run_usage(self, observed: list[RequestUsageRecord], usage: Any) -> None:
        """Keep a diagnostic when the run's SDK aggregate disagrees with its observed requests.

        The observed records are the run's bill; the aggregate is compared with
        them, never added (design 5.1). A disagreement joins
        ``usage_mismatches`` and is logged at debug level.
        """
        mismatch = _usage_mismatch(observed, usage)
        if mismatch is None:
            return
        self.usage_mismatches.append(mismatch)
        logger.debug(
            "Run usage disagrees with the SDK aggregate on %s: observed %s, SDK %s",
            ", ".join(mismatch.mismatched),
            mismatch.observed,
            mismatch.sdk,
        )

    def _sdk_usage_records(self, usage: Any) -> tuple[list[RequestUsageRecord], bool]:
        """Normalize a run's SDK usage when no model wrapper observed its requests.

        Each ``request_usage_entries`` item is one request priced on its own;
        requests without an entry reported no usage. With only an aggregate,
        one record carries it, marked partial and never given a price tier:
        the second value says whether records are single requests.
        """
        if usage is None:
            return [], True

        def normalize(entry: Any) -> RequestUsageRecord:
            try:
                return normalize_responses_usage(entry, zero_filled=True)
            except Exception:
                return RequestUsageRecord(usage_quality="invalid")

        requests = getattr(usage, "requests", None)
        if isinstance(requests, bool) or not isinstance(requests, int) or requests < 0:
            requests = None
        entries = getattr(usage, "request_usage_entries", None)
        records = [normalize(entry) for entry in entries or ()] if isinstance(entries, list) else []
        per_request = any(record.usage_quality in ("reported", "partial") for record in records)
        if not per_request:
            aggregate = normalize(_aggregate_usage_fields(usage))
            count = requests if requests is not None else int(aggregate.usage_quality != "missing")
            records = []
            if count and aggregate.usage_quality != "missing":
                quality = "partial" if aggregate.usage_quality == "reported" else None
                records.append(
                    replace(
                        aggregate,
                        usage_quality=quality or aggregate.usage_quality,
                        cache_details_known=False,
                    )
                )
        else:
            count = requests if requests is not None else len(records)
        records.extend(RequestUsageRecord() for _ in range(max(0, count - len(records))))

        session_id = getattr(self.session, "session_id", None)
        identity = {
            "operation_kind": MAIN,
            "public_model": self._context_model_name or get_model_name(),
            "owner_session_id": session_id if isinstance(session_id, str) else None,
        }
        return [replace(record, **identity) for record in records], per_request

    def _api_context_tokens(self, observed: list[RequestUsageRecord], usage: Any) -> int:
        """Input plus output of the run's last main request, as the provider reported it."""
        for record in reversed(observed):
            if record.operation_kind == MAIN and record.input_total is not None:
                return record.input_total + (record.output_total or 0)
        entries = getattr(usage, "request_usage_entries", None)
        if isinstance(entries, list) and entries:
            return self._usage_int(entries[-1], "total_tokens")
        return 0

    @staticmethod
    def _compact_keep_recent(default: int = 6) -> int:
        """Number of recent plain-text messages to keep during compaction.

        Configurable via ``KODER_COMPACT_KEEP_RECENT``. Defaults to 6 (vs the
        helper's own default of 2) so meaningfully more recent conversation
        survives a compaction.
        """
        raw = os.environ.get("KODER_COMPACT_KEEP_RECENT")
        if raw:
            try:
                value = int(raw)
                if value > 0:
                    return value
            except ValueError:
                pass
        return default

    async def compaction_options(self, *, same_prefix: bool = True) -> dict[str, Any]:
        """``llm_compact_messages`` options of this session (design 7.2, 7.2.1).

        Only options that apply are given: the confirmed first-turn layout that
        pins the project Context block, with the budget of what compaction keeps
        verbatim, and, unless ``same_prefix`` is false, the side-job executor.
        """
        options: dict[str, Any] = {}
        layout = await confirmed_layout(getattr(self, "session", None))
        if layout is not None:
            options["layout"] = layout
            budget = self._compaction_pinned_budget()
            if budget is not None:
                options["pinned_budget"] = budget
        side_job = self.compaction_side_job() if same_prefix else None
        if side_job is not None:
            options["side_job"] = side_job
        return options

    def compaction_side_job(self) -> _MainSessionSideJob | None:
        """The same-prefix summary executor bound to this session's current agent."""
        agent = getattr(self, "dev_agent", None)
        if agent is None or not getattr(self, "_agent_initialized", False):
            return None
        return _MainSessionSideJob(self, agent)

    def _compaction_pinned_budget(self) -> int | None:
        """History tokens the main window holds beside the output reserve, instructions and tools."""
        window = getattr(getattr(self, "_auto_compact", None), "effective_window", None)
        if not isinstance(window, int) or isinstance(window, bool):
            return None
        return max(0, window - self._estimate_static_context_tokens())

    def _compaction_uses_main_model(self) -> bool:
        """Whether compaction summaries use the main model: no other small model is set."""
        small = get_small_model_name()
        if not small:
            return True
        try:
            return get_model_name(small) == get_model_name(self._context_model_name)
        except Exception:
            logger.debug("Failed to compare the small model with the main one", exc_info=True)
            return False

    def _active_todo_preserved_message(self) -> dict | None:
        """Formatted active todo list as a replayable message, or None.

        The plan lives in this scheduler's in-memory runtime store (not in
        session history), so a compaction that rewrites the transcript would
        otherwise leave the model without its plan. Pinning the formatted list
        as a plain ``{"role", "content"}`` message keeps it replayable and
        visible after compaction. Best effort: any failure yields None.
        """
        try:
            from ..tools.todo import _format_todo_list

            todos = self.todo_store.todos
            if not todos:
                return None
            formatted = _format_todo_list(todos, title="Active Plan (pinned across compaction)")
            return {"role": "user", "content": formatted}
        except Exception:
            logger.debug("Failed to build pinned todo message", exc_info=True)
            return None

    async def _run_auto_compact(self, *, same_prefix: bool = True) -> None:
        """Run LLM-based auto-compaction on the session history.

        ``same_prefix=False`` skips the same-prefix summary (design 7.2.1), as
        after the provider refused this history as too long for the main model.
        """
        if self._uses_sdk_compaction():
            return
        try:
            items = await self.session.get_items()
            # Keep only items worth summarizing so compacted history stays small.
            messages = compactable_session_items(items)
            if not messages:
                return

            context_before = await self.refresh_context_usage_from_session(
                [item for item in items if isinstance(item, dict)]
            )
            await self._dispatch_compact_hooks(
                "PreCompact",
                {
                    "event": "PreCompact",
                    "trigger": "auto",
                    "session_id": self.session.session_id,
                    "context_tokens": context_before,
                },
            )
            _print_scheduler_status("compacting...")
            # Keep more recent conversation so the model retains working context
            # after a compaction instead of re-reading everything.
            #
            # The helper retains instructions, recent conversation and eligible
            # trailing tool items. Increasing keep_recent does not retain every
            # older tool output; recently accessed files are restored below.
            keep_recent = self._compact_keep_recent()
            options = await self.compaction_options(same_prefix=same_prefix)
            with self.usage_scope(COMPACTION):
                result = await llm_compact_messages(messages, keep_recent=keep_recent, **options)

            original_dict_items = [item for item in items if isinstance(item, dict)]
            compacted_items = build_compacted_session_items(result)
            # No-op detection MUST run against the pre-todo compacted items so
            # pinning the todo list never turns a legitimate no-op into a false
            # "did something" path (which would wrongly trip the circuit breaker
            # logic in the no-op branch below).
            did_compact = bool(result.summary) or compacted_items != original_dict_items
            if did_compact:
                # Replace with summary plus compact plain-text tail.

                # Pin the active todo list verbatim into the compacted head so
                # the plan survives compaction. Placed right after the summary
                # so it reads as part of the preserved context, not the tail.
                todo_message = self._active_todo_preserved_message()
                if todo_message is not None:
                    insert_at = compacted_head_count(result)
                    compacted_items = (
                        compacted_items[:insert_at] + [todo_message] + compacted_items[insert_at:]
                    )

                # Keep the original snapshot for post-compact file restoration;
                # the history rewrite itself is one transaction in the session
                # layer and rolls back on failure or cancellation.
                original_snapshot = list(items)
                uses_atomic_replace = self._session_replace_items() is not None
                try:
                    await self._replace_session_items(
                        compacted_items,
                        prefix_event="compaction",
                        prompt_layout=compacted_prompt_layout(result),
                    )
                except Exception:
                    logger.warning(
                        "Auto-compact session replacement failed",
                        exc_info=True,
                    )
                    if not uses_atomic_replace:
                        await self._restore_session_items(original_snapshot)
                    self._auto_compact.record_failure()
                    _print_scheduler_status(_AUTO_COMPACT_FAILED.format(reason="history not saved"))
                    return

                # Restore recently-accessed files so edits/reads survive the
                # compaction. Files are collected from the ORIGINAL items (which
                # still carry the read_file tool calls) and appended as extra
                # attachments. Failure here must not undo the successful compaction.
                attachments = await self._append_post_compact_file_restoration(original_snapshot)

                context_after = await self.refresh_context_usage_from_session(
                    compacted_items + attachments
                )

                self._auto_compact.record_success()

                await self._dispatch_compact_hooks(
                    "PostCompact",
                    {
                        "event": "PostCompact",
                        "trigger": "auto",
                        "session_id": self.session.session_id,
                        "summary": result.summary or "",
                        "original_count": result.original_count,
                        "kept_count": len(result.kept_messages),
                        "context_before": context_before,
                        "context_after": context_after,
                    },
                )
                _print_scheduler_status(
                    f"compacted, context size {context_before:,} -> {context_after:,}"
                )
            else:
                # Legitimate no-op: history is already minimal, so compaction
                # produced no summary and the kept messages are identical to the
                # original. This is NOT a failure and must not advance the
                # circuit breaker (otherwise 3 no-ops would wedge auto-compact
                # forever). Only genuine failures — the add_items rollback path
                # above or the outer except — record_failure.
                logger.debug("Auto-compact no-op: history already minimal")
        except Exception as e:
            if self._auto_compact:
                self._auto_compact.record_failure()
            logger.warning("Auto-compact failed: %s", e)
            # The session was never rewritten; say so instead of leaving the
            # earlier "compacting..." line as the last word.
            _print_scheduler_status(_AUTO_COMPACT_FAILED.format(reason=e))

    async def _append_post_compact_file_restoration(self, original_items: list) -> list[dict]:
        """Re-attach recently-read files so they survive compaction.

        Collects read_file targets from ``original_items`` (the pre-compaction
        history, which still carries the tool calls) and appends their current
        contents to the session as restoration attachments. This is best-effort:
        any failure is logged and swallowed so it can never undo a successful
        compaction. Returns the attachments actually persisted (empty on any
        failure or when there is nothing to restore).
        """
        try:
            if not hasattr(self.session, "add_items"):
                return []
            dict_items = [item for item in original_items if isinstance(item, dict)]
            if not dict_items:
                return []
            repair = PostCompactRepair()
            file_paths = repair.collect_recently_accessed_files(dict_items)
            if not file_paths:
                return []
            attachments = await repair.build_file_restoration_attachments(file_paths)
            if attachments:
                await self.session.add_items(attachments)
            return attachments
        except Exception:
            logger.debug("Post-compact file restoration failed", exc_info=True)
            return []

    async def _dispatch_compact_hooks(self, event_name: str, payload: dict) -> None:
        """Best-effort PreCompact/PostCompact dispatch for automatic compaction.

        Matches the payload contract of the manual /compact command with
        trigger="auto"; hook problems never break compaction itself.
        """
        try:
            from pathlib import Path

            from koder_agent.harness.hooks.runtime import dispatch_command_hooks_async
            from koder_agent.harness.sandbox.control import workspace_authority_scope

            with workspace_authority_scope(getattr(self, "sandbox", None)):
                await dispatch_command_hooks_async(
                    cwd=Path.cwd(), event_name=event_name, match_value="auto", payload=payload
                )
        except Exception:
            logger.debug("%s hook dispatch failed", event_name, exc_info=True)

    def _start_session_memory_extraction(self, context_tokens: int, tool_call_count: int) -> None:
        """Start a due session memory extraction as a background task (design 7.4).

        The scheduler owns the task, so turn finalization and the next input
        never wait for it. It runs in a fresh context: the turn's cancellation
        scope, which ``llm_completion`` waits on, cannot interrupt it. At most
        one runs per session; a trigger while one runs is skipped, not queued.
        A retiring scheduler starts none, and retirement settles the running one.
        """
        running = self._session_memory_task
        if running is not None and not running.done():
            return
        if self._cleanup_task is not None:
            return
        if not self._session_memory.should_extract(context_tokens, tool_call_count):
            return
        from ..harness.sandbox.control import workspace_authority_scope

        graph = getattr(self, "composition", None)
        sandbox = graph.active_node.sandbox if graph is not None else getattr(self, "sandbox", None)
        control = getattr(sandbox, "control", None)
        admission = None
        if control is not None:
            control.require_model()
            admission = control.capture()

        def provider_context():
            # Capture only this node and its current consumer in a fresh context;
            # later handoffs/rebinds cannot lend this job another owner's grant.
            with workspace_authority_scope(sandbox):
                return contextvars.copy_context()

        context = contextvars.Context().run(provider_context)

        async def extract():
            if control is not None:
                control.recheck(admission)
            await self._run_session_memory_extraction(context_tokens, tool_call_count)

        task = self._session_memory_task = asyncio.create_task(extract(), context=context)
        if control is not None:
            # History/config preparation can await before the provider captures
            # its own request admission. Revoke that pending work at this epoch.
            remove = control.add_revoker(task.cancel)
            task.add_done_callback(lambda _task: remove())

    async def _stop_session_memory_extraction(self) -> None:
        """Wait a bounded time for a running extraction, then cancel it.

        Every retirement (a clear, a session switch, exit, and the end of print
        and stream-json runs) passes here. The extraction's request commits the
        usage observed so far either way (design 5.5).
        """
        task = self._session_memory_task
        self._session_memory_task = None
        if task is None:
            return
        if not task.done():
            await asyncio.wait({task}, timeout=SESSION_MEMORY_SHUTDOWN_GRACE_SECONDS)
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _sandbox_run_config(self, user_input: str = ""):
        from ..harness.sandbox.run_state import CONTINUE_SANDBOX_RUN

        sandbox = self._sandbox_workflow()
        if sandbox is None:
            return RunConfig()
        if user_input == CONTINUE_SANDBOX_RUN:
            return await sandbox.run_config(advance=False)
        return await sandbox.run_config(checkpoint=max(1, getattr(self, "_sandbox_turn_number", 1)))

    def _sandbox_pause_notice(self, user_input):
        from ..harness.sandbox.run_state import CONTINUE_SANDBOX_RUN

        sandbox = self._sandbox_workflow()
        pending = sandbox.pending_run if sandbox is not None else None
        if pending is None:
            if user_input == CONTINUE_SANDBOX_RUN:
                self._last_turn_errored = True
                return "This conversation has no paused sandbox run."
            return None
        if user_input == CONTINUE_SANDBOX_RUN and pending.ready:
            return None
        if user_input != CONTINUE_SANDBOX_RUN:
            self._sandbox_turn_number = max(0, getattr(self, "_sandbox_turn_number", 1) - 1)
        self._last_turn_paused = pending.resumable
        self._last_turn_errored = not pending.resumable
        self._last_sandbox_approvals = pending.data["approvals"]
        return pending.summary()

    async def _sandbox_run_input(self, user_input, ordinary_input):
        from ..harness.sandbox.run_state import CONTINUE_SANDBOX_RUN

        if user_input == CONTINUE_SANDBOX_RUN:
            return await self._sandbox_workflow().resume_input(self.dev_agent)
        return ordinary_input

    async def _capture_sandbox_result(self, result):
        sandbox = self._sandbox_workflow()
        if sandbox is None:
            return None
        notice = await sandbox.capture_result(result, agent=self.dev_agent)
        self._adopt_sandbox_agent()
        if notice:
            self._last_turn_paused = True
            self._last_sandbox_approvals = sandbox.pending_run.data["approvals"]
        return notice

    def _adopt_sandbox_agent(self):
        if getattr(self, "composition", None) is not None:
            changed_agent = self.dev_agent is not self.composition.active_agent
            self.dev_agent = self.composition.active_agent
            self.sandbox = self.composition.active_node.sandbox
            if changed_agent:
                self._configure_context_budget(self.dev_agent)
            self._instruction_context_tokens_cache = None
            self._tool_schema_tokens_cache = None
            self._static_context_tokens_cache = None

    async def _capture_sandbox_failure(self, error, result=None):
        sandbox = self._sandbox_workflow()
        if sandbox is not None:
            await sandbox.capture_failure(error, result)
            self._adopt_sandbox_agent()

    async def close_sandbox(self):
        sandbox = self._sandbox_workflow()
        if sandbox is not None:
            from ..tools.permission_context import get_tool_permission_context

            token = None
            if get_tool_permission_context() is None:
                token = set_tool_permission_context(
                    getattr(self, "permission_service", None),
                    approver=getattr(self, "approver", None),
                )
            try:
                await sandbox.aclose()
            except Exception:
                self._last_turn_errored = True
                raise
            finally:
                if token is not None:
                    reset_tool_permission_context(token)
            self.sandbox = None
            self.composition = None
        self._sandbox_checked = False

    def _sandbox_workflow(self):
        return getattr(self, "composition", None) or getattr(self, "sandbox", None)

    def _sandbox_model_admission_error(self) -> str | None:
        """Keep first-turn auxiliary calls behind the active workspace's gate."""
        graph = getattr(self, "composition", None)
        sandbox = graph.active_node.sandbox if graph is not None else getattr(self, "sandbox", None)
        control = getattr(sandbox, "control", None)
        if control is not None:
            try:
                control.require_model()
            except PermissionError as error:
                return _format_execution_error(error)
        return None

    async def _runner_run(self, *args, **kwargs):
        from ..harness.sandbox.control import workspace_authority_scope

        graph = getattr(self, "composition", None)
        if graph is None:
            with workspace_authority_scope(getattr(self, "sandbox", None)):
                return await Runner.run(*args, **kwargs)
        kwargs["hooks"] = graph.runner_hooks(kwargs.get("hooks"))
        with graph.invocation():
            return await Runner.run(*args, **kwargs)

    def _runner_run_streamed(self, *args, **kwargs):
        from ..harness.sandbox.control import workspace_authority_scope

        graph = getattr(self, "composition", None)
        if graph is None:
            with workspace_authority_scope(getattr(self, "sandbox", None)):
                return Runner.run_streamed(*args, **kwargs)
        kwargs["hooks"] = graph.runner_hooks(kwargs.get("hooks"))
        with graph.invocation():
            return Runner.run_streamed(*args, **kwargs)

    async def _run_session_memory_extraction(
        self, context_tokens: int, tool_call_count: int
    ) -> None:
        """Run LLM-based session memory extraction."""
        try:
            items = await self.session.get_items()
            layout = await confirmed_layout(self.session)
            # A structured first turn contributes only its task: implicit
            # project instructions and recalled memories are not user facts.
            view = task_view(items, layout, text_only=True)
            messages = [
                {"role": item.get("role", "unknown"), "content": item.get("content", "")}
                for item in view
                if isinstance(item, dict)
                # A legacy session (no layout) may hold an injected memory
                # block: never re-extract previously-retrieved memories. A v2
                # session keeps its recalled memories in a block the view
                # dropped, so none of its messages is judged by its text.
                and not (
                    layout is None
                    and isinstance(item.get("content"), str)
                    and item["content"].startswith(MEMORY_CONTEXT_MARKER)
                )
            ]
            if not messages:
                return

            with self.usage_scope(MEMORY_EXTRACTION):
                # An auxiliary call: a configured small model does it (design 7.4).
                result = await llm_extract_memories(messages, use_small=True)

            if result.memories:
                # Persist memories to session notes file
                notes_path = self._session_memory.ensure_notes_file()
                memory_lines = []
                for mem in result.memories:
                    mem_type = mem.get("type", "reference")
                    content = mem.get("content", "")
                    memory_lines.append(f"- [{mem_type}] {content}")

                if memory_lines:
                    with open(notes_path, "a", encoding="utf-8") as f:
                        f.write("\n\n## Extracted Memories\n")
                        f.write("\n".join(memory_lines))
                        f.write("\n")

            self._session_memory.record_extraction(context_tokens, tool_call_count)
        except Exception as e:
            # Best effort - record extraction attempt so we don't retry immediately
            self._session_memory.record_extraction(context_tokens, tool_call_count)
            logger.warning("Session memory extraction failed: %s", e)

    async def cleanup(self):
        """Clean every scheduler-owned resource exactly once despite cancellation."""
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup_resources())
        await _await_owned_task(self._cleanup_task)

    def get_agent_service(self):
        """Retain one service for SDK tools; managed sessions may share an app owner."""
        if self._agent_service is None:
            from koder_agent.harness.agents.service import AgentService

            self._agent_service = AgentService(permission_service=self.permission_service)
        return self._agent_service

    def _claim_managed_session(self):
        if getattr(self, "_managed_claim_checked", False):
            return getattr(self, "_managed_session_owner", None)
        session_id = getattr(getattr(self, "session", None), "session_id", None)
        service = getattr(self, "_agent_service", None)
        if (
            service is None
            and isinstance(session_id, str)
            and session_id.startswith("subagent-agent-")
        ):
            service = self.get_agent_service()
        if service is not None and callable(
            inspect.getattr_static(service, "foreground_session", None)
        ):
            context = service.foreground_session(
                session_id,
                agent_definition=getattr(self, "agent_definition", None),
                cwd=getattr(self, "project_root", None) or Path.cwd(),
                settings_origin=getattr(self, "settings_origin", None),
            )
            if context is not None:
                owner = context.__enter__()
                self._managed_session_context = context
                self._managed_session_owner = owner
        self._managed_claim_checked = True
        return getattr(self, "_managed_session_owner", None)

    def _release_managed_session(self):
        context = getattr(self, "_managed_session_context", None)
        self._managed_session_context = None
        self._managed_session_owner = None
        if context is not None:
            context.__exit__(None, None, None)

    def prepare_uncommitted_cleanup(self) -> None:
        """Mark an aborted replacement as owning no pre-existing shells."""
        if self._background_shell_cleanup_ids is None:
            self._background_shell_cleanup_ids = frozenset()

    def prepare_retirement(self) -> None:
        """Freeze shell ownership before a replacement scheduler admits work.

        The manager is process-global for lookup, but each model-launched shell
        carries the Todo runtime identity inherited by SDK child tasks. Snapshot
        only this scheduler's IDs so concurrent in-process agents keep ownership
        of their own processes.
        """
        if self._background_shell_cleanup_ids is None:
            try:
                shell_ids = BackgroundShellManager.get_owned_ids(self.todo_store.identity)
            except BaseException:
                # Failing closed can leak an old shell, but cannot select a
                # foreign agent or future session shell for termination.
                logger.warning("Failed to snapshot scheduler background shells", exc_info=True)
                shell_ids = []
            self._background_shell_cleanup_ids = frozenset(shell_ids)

    async def _cleanup_resources(self) -> None:
        try:
            self._save_usage_snapshot()
        except BaseException:
            logger.debug("Usage snapshot cleanup failed", exc_info=True)

        await self._cleanup_guard(
            "cancelled stream settlement",
            self._await_cancelled_stream_settlement,
        )
        await self._cleanup_guard("title generation task", self._stop_title_generation)
        await self._cleanup_guard("session memory extraction", self._stop_session_memory_extraction)
        await self._cleanup_guard("sandbox workspace", self.close_sandbox)
        await self._cleanup_guard("MCP agent reset", self.reset_agent)
        await self._cleanup_guard("managed session lease", self._release_managed_session)
        await self._cleanup_guard("owned agent service", self._stop_owned_agent_service)
        await self._cleanup_guard("background shells", self._stop_background_shells)
        await self._cleanup_guard("goal store", self.goal_store.close)
        await self._cleanup_guard("session", self._close_session)
        # Retiring (a clear, a session switch or exit) ends the session's
        # in-memory request snapshots and prefix baselines (design 4.5).
        await self._cleanup_guard("prompt cache state", self._forget_prompt_cache_state)

    async def _stop_owned_agent_service(self) -> None:
        if self._owns_agent_service and self._agent_service is not None:
            await self._agent_service.aclose()

    async def _cleanup_guard(self, label: str, action) -> None:
        try:
            result = action()
            if inspect.isawaitable(result):
                await result
        except BaseException:
            logger.debug("Scheduler %s cleanup failed", label, exc_info=True)

    async def _stop_title_generation(self) -> None:
        task = self._title_generation_task
        self._title_generation_task = None
        if task is None:
            return
        if not task.done():
            # Let a short in-flight call settle: cancelling LiteLLM while it
            # hands its coroutine back from a worker thread drops it unawaited.
            await asyncio.wait({task}, timeout=TITLE_SHUTDOWN_GRACE_SECONDS)
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _stop_background_shells(self) -> None:
        if self._background_shell_cleanup_ids is None:
            self.prepare_retirement()
        for shell_id in self._background_shell_cleanup_ids:
            try:
                await BackgroundShellManager.terminate(shell_id)
            except ValueError:
                # Another owner/user may already have explicitly terminated it.
                continue
            except BaseException:
                logger.debug("Background shell cleanup failed: %s", shell_id, exc_info=True)

    async def _close_session(self) -> None:
        close = getattr(self.session, "close", None)
        if not callable(close):
            return
        if inspect.iscoroutinefunction(close):
            await close()
        else:
            await _run_sync_and_join(close)

    async def reset_agent(self):
        """Dispose the current agent so config changes apply on the next prompt."""
        if getattr(self, "composition", None) is not None:
            await self.close_sandbox()
        retiring = getattr(self, "_cleanup_task", None) is not None
        if not retiring and (
            getattr(self, "dev_agent", None) is not None
            or getattr(self, "_agent_initialized", False)
        ):
            # The rebuilt agent's first request may start a new prefix (design
            # 7.1). A retiring scheduler builds none; the session id may already
            # belong to its replacement.
            self._declare_prefix_event("agent_rebuild")
        owned_servers = self._mcp_servers
        dev_agent = self.dev_agent
        self._mcp_servers = []
        self.dev_agent = None
        self._agent_initialized = False
        try:
            from koder_agent.mcp import close_mcp_servers, detach_mcp_server_owner

            agent_owner = detach_mcp_server_owner(dev_agent)
            await close_mcp_servers(owned_servers)
            if agent_owner is not owned_servers:
                await close_mcp_servers(agent_owner)
        except Exception as exc:
            console.print(f"[dim red]Unexpected error while resetting agent: {exc}[/dim red]")
