"""Request-scoped usage observation bound to an explicit owner tracker.

Implements the ownership contract of docs/specs/2026-09-28-prompt-cache-design.md
section 5.5. A :class:`UsageScope` names the owner (one session's
``UsageTracker``) and the operation for model requests that start inside it.
Model wrappers and ``llm_completion`` resolve the scope once, when a call
starts, and commit one :class:`RequestUsageRecord` per call to that owner, so a
late completion never lands in whichever session is current by then.

Bind scopes in synchronous or coroutine code, before creating the tasks or
generators that inherit them; never hold a scope token across an
async-generator yield. A side job becomes an accounting entry point by calling
a model inside ``usage_scope(owner, COMPACTION)`` (or its own operation kind).
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

from .usage_accounting import (
    TTL_PROVIDER_DEFAULT,
    RequestStatus,
    RequestUsageRecord,
    normalize_anthropic_usage,
    normalize_chat_usage,
    normalize_gemini_usage,
    normalize_responses_usage,
)

logger = logging.getLogger(__name__)

# Operation kinds. Agent runs record their model requests as MAIN, SUBAGENT or
# HOOK; auxiliary calls name what they do, and unnamed ones inside a run are
# AUXILIARY.
MAIN = "main"
SUBAGENT = "subagent"
AUXILIARY = "auxiliary"
TITLE = "title"
MEMORY_RETRIEVAL = "memory_retrieval"
MEMORY_EXTRACTION = "memory_extraction"
COMPACTION = "compaction"
CLASSIFIER = "classifier"
ADVISOR = "advisor"
SIDE_QUESTION = "side_question"
SESSION_NAME = "session_name"
HOOK = "hook"

TransportKind = Literal["native_responses", "litellm_chat", "litellm_responses", "oauth"]

# Stream events that carry model output. Heartbeats, lifecycle and usage-only
# events are not the first content, and reasoning is not text or a tool call.
_CONTENT_DELTA_EVENTS = frozenset(
    {
        "response.output_text.delta",
        "response.refusal.delta",
        "response.function_call_arguments.delta",
        "response.custom_tool_call_input.delta",
    }
)
_TOOL_CALL_ITEMS = frozenset({"function_call", "custom_tool_call"})
_FAILED_EVENTS = frozenset({"response.failed", "response.incomplete", "error", "response.error"})
# Responses statuses of a request that ended without completing. The SDK hands
# a non-stream result back whatever its status says (design 5.4).
_UNFINISHED_STATUSES: dict[str, RequestStatus] = {
    "failed": "failed",
    "incomplete": "failed",
    "cancelled": "cancelled",
}
# What a record says about the request itself; every other field is its usage.
_REQUEST_FIELDS = frozenset(
    {
        "schema_version",
        "local_request_id",
        "owner_session_id",
        "operation_kind",
        "public_model",
        "transport_kind",
        "status",
        "first_content_ms",
        "elapsed_ms",
        "cache_decision",
        "cache_decision_reason",
    }
)


def _field(container: Any, name: str) -> Any:
    if isinstance(container, Mapping):
        return container.get(name)
    return getattr(container, name, None)


def _unfinished_status(response: Any) -> RequestStatus | None:
    """The record status of a Responses result whose own status says it did not complete."""
    status = _field(response, "status")
    return _UNFINISHED_STATUSES.get(status) if isinstance(status, str) else None


@dataclass(frozen=True)
class ObservedRequestRecord(RequestUsageRecord):
    """The record of one observed call, with its attempt coverage (design 5.5).

    ``attempts_known`` is False unless the wrapper owns every retry of the
    call. A provider client that retries a failed attempt out of the wrapper's
    sight may make more HTTP attempts than the one call recorded. ``prefix``
    is the content-free prefix diagnostic of a request rendered for a
    prompt-cache owner (design 8): its lane, first divergence from the owner's
    previous request and that divergence's classification.
    ``cache_requested_mode`` and ``cache_effective_mode`` are the prompt-cache
    policy's configured and applied modes for the request (design 8).
    ``response_returned`` means the call handed its response back to its
    caller, whose usage the SDK then counts even when its status says it did
    not complete.
    """

    attempts_known: bool = False
    prefix: dict[str, Any] | None = None
    cache_requested_mode: str | None = None
    cache_effective_mode: str | None = None
    response_returned: bool = False

    @classmethod
    def from_record(cls, record: RequestUsageRecord, **changes: Any) -> ObservedRequestRecord:
        """``record``'s fields with ``changes`` applied, as an observed record."""
        values = {item.name: getattr(record, item.name) for item in fields(record)}
        return cls(**{**values, **changes})


def _without_usage(record: RequestUsageRecord) -> RequestUsageRecord:
    """``record`` as a request whose usage is unusable: who made it, how it ended, its timing."""
    unusable = RequestUsageRecord(usage_quality="invalid")
    return replace(
        record,
        **{
            item.name: getattr(unusable, item.name)
            for item in fields(RequestUsageRecord)
            if item.name not in _REQUEST_FIELDS
        },
    )


@dataclass(frozen=True, eq=False)
class UsageOwner:
    """The tracker a request's usage belongs to, and where that tracker is saved."""

    tracker: Any
    session_id: str | None = None
    snapshot_path: Path | None = None

    def commit(self, record: RequestUsageRecord) -> RequestUsageRecord:
        """Account ``record`` once and persist it; failures only lower completeness.

        Recording and saving are one step under the tracker's lock, so a reload
        on another thread cannot land between them and drop the request. A
        record the tracker fails to account is counted as an accounting
        failure, which keeps the session cost from reading as complete, and is
        accounted again without its usage, marked invalid, so the request still
        counts; unless the failure came after the tracker had counted it.
        """
        lock = getattr(self.tracker, "lock", None)
        with lock if isinstance(lock, AbstractContextManager) else nullcontext():
            accounted = record
            counted = getattr(self.tracker, "model_request_count", None)
            try:
                result = self.tracker.record_request(record)
                if isinstance(result, RequestUsageRecord):
                    accounted = result
            except Exception:
                logger.warning("Failed to account a model request's usage", exc_info=True)
                note_failure = getattr(self.tracker, "record_accounting_failure", None)
                if callable(note_failure):
                    note_failure()
                if counted is None or self.tracker.model_request_count == counted:
                    try:
                        self.tracker.record_request(_without_usage(record))
                    except Exception:
                        logger.warning("Failed to account a model request", exc_info=True)
                        return record
            if self.snapshot_path is not None:
                try:
                    self.tracker.save(self.snapshot_path)
                except Exception:
                    logger.debug("Failed to save usage for %s", self.snapshot_path, exc_info=True)
            return accounted


@dataclass(eq=False)
class RunUsage:
    """Model requests observed for one agent run.

    The run's flush uses them instead of the SDK aggregate, which would count
    the same requests again. Child runs have their own, so they never mark
    the parent run as observed.
    """

    records: list[RequestUsageRecord] = field(default_factory=list)


@dataclass(frozen=True, eq=False)
class UsageScope:
    """An owner and operation kind for requests that start inside the scope."""

    owner: UsageOwner
    operation_kind: str
    run: RunUsage | None = None

    @property
    def completion_kind(self) -> str:
        """Kind for ``llm_completion`` calls that name none: auxiliary inside an agent run."""
        return AUXILIARY if self.run is not None else self.operation_kind


_SCOPE: contextvars.ContextVar[UsageScope | None] = contextvars.ContextVar(
    "koder_usage_scope", default=None
)


def current_usage_scope() -> UsageScope | None:
    return _SCOPE.get()


@contextmanager
def usage_scope(
    owner: UsageOwner | None,
    operation_kind: str = MAIN,
    *,
    agent_run: bool = False,
    run: RunUsage | None = None,
) -> Iterator[UsageScope | None]:
    """Bind ``owner`` for requests started in this synchronous or coroutine scope.

    ``agent_run`` scopes also collect the run's observed requests. A native
    SDK child can retain its parent's ``run`` because the SDK aggregates both.
    Without an owner nothing is bound and requests record nothing.
    """
    if owner is None:
        yield None
        return
    scope = UsageScope(
        owner, operation_kind, run if run is not None else (RunUsage() if agent_run else None)
    )
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


def scheduler_usage_scope(scheduler: Any, operation_kind: str) -> AbstractContextManager:
    """Bind ``scheduler``'s session owner for model calls outside its agent runs.

    Slash commands and shutdown jobs use it; objects that own no usage (test
    doubles, no scheduler) bind nothing, so their calls record nothing.
    """
    bind = getattr(scheduler, "usage_scope", None) if scheduler is not None else None
    scope = bind(operation_kind) if callable(bind) else None
    return scope if isinstance(scope, AbstractContextManager) else nullcontext()


@contextmanager
def usage_operation(operation_kind: str, *, agent_run: bool = False) -> Iterator[UsageScope | None]:
    """Record requests in this scope as ``operation_kind`` for the current owner, if any.

    Managed children use ``usage_operation(SUBAGENT, agent_run=True)``, so their
    usage lands in the parent session without joining the parent's run.
    """
    current = _SCOPE.get()
    owner = current.owner if current is not None else None
    with usage_scope(owner, operation_kind, agent_run=agent_run) as scope:
        yield scope


def context_with_usage_scope(scope: UsageScope | None) -> contextvars.Context:
    """Copy the current context with ``scope`` bound, e.g. for a task that flushes a run."""
    context = contextvars.copy_context()
    if scope is not None:
        context.run(_SCOPE.set, scope)
    return context


class OAuthUsageObserver:
    """Receives one provider response's raw usage from a Koder OAuth handler.

    ``protocol`` is ``"anthropic"``, ``"responses"`` or ``"gemini"`` and
    ``raw_usage`` uses that protocol's native field names. A report is the
    response's final usage unless ``final`` is False: the running counts of a
    stream that failed or was cut off, which make the record partial.
    """

    __slots__ = ("_generation", "_observation")

    def __init__(self, observation: RequestObservation, generation: int) -> None:
        self._observation = observation
        self._generation = generation

    def report(self, protocol: str, raw_usage: Any, *, final: bool = True) -> None:
        self._observation._report(self._generation, protocol, raw_usage, final=final)


def _normalize_openai_responses(raw: Any) -> RequestUsageRecord:
    # The Responses usage contract reports cache writes wherever they are billed.
    return normalize_responses_usage(
        raw, default_write_ttl=TTL_PROVIDER_DEFAULT, absent_write_is_zero=True
    )


_PROTOCOL_NORMALIZERS: dict[str, Callable[[Any], RequestUsageRecord]] = {
    "anthropic": normalize_anthropic_usage,
    "responses": _normalize_openai_responses,
    "gemini": normalize_gemini_usage,
}


def _chat_usage_contract(model: str | None) -> tuple[bool, bool]:
    """Whether a LiteLLM Chat route's absent cache (read, write) counters are zeros.

    The route's provider protocol decides (design 5.3): Gemini omits zero
    counters and, like DeepSeek, bills no per-request cache writes, so the
    Gemini protocol reads the same through LiteLLM as through its OAuth
    adapter. Other routes keep absent counters unknown.
    """
    provider, _, name = (model or "").lower().removeprefix("litellm/").partition("/")
    if provider == "gemini" or (
        provider in ("vertex_ai", "vertex_ai_beta") and name.startswith("gemini")
    ):
        return True, True
    return False, provider == "deepseek"


class RequestObservation:
    """One model-wrapper or ``llm_completion`` call, committed at most once.

    Retries inside the wrapper are attempts of this call, and usage comes from
    the attempt that answered. Provider-reported usage (an OAuth report, raw
    LiteLLM usage, or the native raw snapshot) wins over the SDK's converted
    terminal usage; OAuth routes use only their report. The status is the
    call's outcome unless the response reports that it did not complete, and
    it never depends on whether usage was reported. Without a scope the
    observation records nothing.
    """

    def __init__(
        self,
        *,
        scope: UsageScope | None,
        model: str | None,
        transport_kind: TransportKind | None,
        operation_kind: str | None = None,
        collect: bool = True,
        sent: bool = True,
        absent_write_is_zero: bool = False,
        attempts_known: bool = False,
    ) -> None:
        self._scope = scope
        self.model = model
        self.transport_kind = transport_kind
        self.operation_kind = operation_kind or (scope.operation_kind if scope else None)
        self.attempts_known = attempts_known
        self._collect = collect
        self._sent = sent
        self._absent_write_is_zero = absent_write_is_zero
        self._started = time.monotonic()
        self._first_content_ms: float | None = None
        self._provider: RequestUsageRecord | None = None
        self._terminal: RequestUsageRecord | None = None
        self._terminal_status: RequestStatus | None = None
        self._cache_decision: str | None = None
        self._cache_decision_reason: str | None = None
        self._cache_modes: tuple[str | None, str | None] = (None, None)
        self._prefix: dict[str, Any] | None = None
        self._generation = 0
        self._done = False

    @property
    def active(self) -> bool:
        return self._scope is not None and not self._done

    def set_request(self, *, model: str, transport_kind: TransportKind) -> None:
        """Name the actual request once a caller has resolved it."""
        self.model = model
        self.transport_kind = transport_kind

    def begin_attempt(self) -> None:
        """Start one provider attempt; only the answering attempt's usage counts."""
        self._sent = True
        self._provider = self._terminal = None
        self._terminal_status = None

    def note_content(self) -> None:
        if self._first_content_ms is None:
            self._first_content_ms = self._elapsed_ms()

    def note_prompt_cache(
        self,
        *,
        decision: str,
        reason: str,
        requested_mode: str | None = None,
        effective_mode: str | None = None,
        prefix: Mapping[str, Any] | None = None,
    ) -> None:
        """Keep the request's prompt-cache decision and prefix diagnostic (design 5.2, 8)."""
        self._cache_decision = decision
        self._cache_decision_reason = reason
        self._cache_modes = (requested_mode, effective_mode)
        self._prefix = None if prefix is None else dict(prefix)

    def note_event(self, event: Any) -> None:
        """Observe one Responses stream event: first content and terminal usage."""
        event_type = _field(event, "type")
        if self._first_content_ms is None and (
            (event_type in _CONTENT_DELTA_EVENTS and _field(event, "delta"))
            or (
                event_type == "response.output_item.added"
                and _field(_field(event, "item"), "type") in _TOOL_CALL_ITEMS
            )
        ):
            self.note_content()
        if event_type != "response.completed" and event_type not in _FAILED_EVENTS:
            return
        response = _field(event, "response")
        if event_type == "response.completed":
            self._terminal_status = _unfinished_status(response) or "completed"
        else:
            self._terminal_status = "failed"
        usage = _field(response, "usage")
        if usage is not None and self.transport_kind != "oauth":
            # The SDK fills absent counters with 0 when it converts Chat streams.
            zero_filled = True if self.transport_kind == "litellm_chat" else None
            self._terminal = self._safe(self._responses_record, usage, zero_filled=zero_filled)

    def observe_chat_usage(self, raw: Any) -> None:
        """Keep raw OpenAI-compatible / LiteLLM usage from the provider response."""
        if raw is not None and self.transport_kind != "oauth":
            absent_read_is_zero, absent_write_is_zero = _chat_usage_contract(self.model)
            self._provider = self._safe(
                normalize_chat_usage,
                raw,
                absent_read_is_zero=absent_read_is_zero,
                absent_write_is_zero=self._absent_write_is_zero or absent_write_is_zero,
            )

    def observe_responses_usage(self, raw: Any) -> None:
        """Keep raw Responses-shaped usage from the provider response."""
        if raw is not None and self.transport_kind != "oauth":
            self._provider = self._safe(self._responses_record, raw)

    def note_response_status(self, response: Any) -> None:
        """Keep the status of a non-stream Responses result that did not complete."""
        status = _unfinished_status(response)
        if status is not None:
            self._terminal_status = status

    def observe_model_response(self, response: Any) -> None:
        """Fall back to a non-stream SDK ``ModelResponse`` when nothing rawer was seen."""
        if self.transport_kind == "oauth" or self._provider is not None:
            return
        raw_usage = getattr(response, "raw_usage", None)
        if isinstance(raw_usage, Mapping):
            self._provider = self._safe(self._responses_record, raw_usage)
            return
        usage = getattr(response, "usage", None)
        requests = getattr(usage, "requests", None)
        if requests == 1 and not isinstance(requests, bool):
            self._terminal = self._safe(self._responses_record, usage)

    def oauth_observer(self) -> OAuthUsageObserver:
        """Return the observer for one new OAuth provider request of this call."""
        self._generation += 1
        self._provider = None
        return OAuthUsageObserver(self, self._generation)

    def _report(self, generation: int, protocol: str, raw_usage: Any, *, final: bool) -> None:
        if generation != self._generation or self._done:
            return  # A superseded attempt, or a report after the call ended.
        normalize = _PROTOCOL_NORMALIZERS.get(protocol)
        if normalize is None:
            logger.debug("Ignoring usage for unknown protocol %r", protocol)
            return
        record = self._safe(normalize, raw_usage)
        if not final and record is not None and record.usage_quality == "reported":
            # Running counts are known but are not the response's last (design 5.4).
            record = replace(record, usage_quality="partial")
        self._provider = record

    def _responses_record(self, raw: Any, *, zero_filled: bool | None = None) -> RequestUsageRecord:
        if self.transport_kind == "native_responses":
            return normalize_responses_usage(
                raw,
                default_write_ttl=TTL_PROVIDER_DEFAULT,
                absent_write_is_zero=self._absent_write_is_zero,
                zero_filled=zero_filled,
            )
        return normalize_responses_usage(raw, zero_filled=zero_filled)

    @staticmethod
    def _safe(normalize: Callable[..., RequestUsageRecord], raw: Any, **kwargs: Any):
        try:
            return normalize(raw, **kwargs)
        except Exception:
            logger.debug("Failed to normalize provider usage", exc_info=True)
            return None

    def _elapsed_ms(self) -> float:
        return round((time.monotonic() - self._started) * 1000, 1)

    def status_for(self, error: BaseException | None) -> RequestStatus:
        """Terminal status of a call that ended with ``error`` (None: it returned)."""
        if self._terminal_status is not None:
            # A completed response stays completed when its consumer closes the stream.
            return self._terminal_status
        if error is None:
            return "completed"
        if isinstance(error, (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt)):
            return "cancelled"
        return "failed"

    def discard(self) -> None:
        """End without a record: no provider request was sent."""
        self._done = True

    def close(self, error: BaseException | None = None) -> RequestUsageRecord | None:
        """Commit the call from its ``finally`` path, keeping whatever usage was seen."""
        from ..harness.memory.budget import ContextPreflightError

        if isinstance(error, ContextPreflightError):
            self.discard()  # Rejected before provider I/O.
            return None
        return self.finish(self.status_for(error), returned=error is None)

    def finish(self, status: RequestStatus, *, returned: bool = False) -> RequestUsageRecord | None:
        """Commit one record to the owner resolved when the call started.

        ``returned`` means the call handed its response back to its caller.
        """
        if self._done:
            return None
        self._done = True
        scope = self._scope
        if scope is None or not self._sent:
            return None
        usage = self._provider
        if usage is None and self.transport_kind != "oauth":
            # OAuth adapters report usage themselves. Anything else on those
            # routes is LiteLLM's local estimate, which is never billed.
            usage = self._terminal
        record = ObservedRequestRecord.from_record(
            usage if usage is not None else RequestUsageRecord(),
            local_request_id=uuid.uuid4().hex,
            owner_session_id=scope.owner.session_id,
            operation_kind=self.operation_kind,
            public_model=self.model,
            transport_kind=self.transport_kind,
            status=status,
            first_content_ms=self._first_content_ms,
            elapsed_ms=self._elapsed_ms(),
            cache_decision=self._cache_decision,
            cache_decision_reason=self._cache_decision_reason,
            attempts_known=self.attempts_known,
            prefix=self._prefix,
            cache_requested_mode=self._cache_modes[0],
            cache_effective_mode=self._cache_modes[1],
            response_returned=returned,
        )
        accounted = scope.owner.commit(record)
        if self._collect and scope.run is not None:
            scope.run.records.append(accounted)
        return accounted


def observe_request(
    *,
    model: str,
    transport_kind: TransportKind,
    absent_write_is_zero: bool = False,
    attempts_known: bool = False,
) -> RequestObservation:
    """Start observing one model-wrapper call in the current scope.

    Set ``absent_write_is_zero`` only when the route's capability contract says
    cache writes are reported wherever they are billed, and ``attempts_known``
    only when the wrapper owns every retry: no provider client or adapter
    retries a failed attempt on its own.
    """
    return RequestObservation(
        scope=_SCOPE.get(),
        model=model,
        transport_kind=transport_kind,
        absent_write_is_zero=absent_write_is_zero,
        attempts_known=attempts_known,
    )


def observe_completion(
    *, owner: UsageOwner | None = None, operation_kind: str | None = None
) -> RequestObservation:
    """Start observing one ``llm_completion`` call.

    An explicit ``owner`` wins over the current scope. The call is never part
    of an agent run and is committed only once a provider attempt started. Its
    attempts stay unknown: LiteLLM keeps its own retries for these calls, and
    on OAuth routes, where they are off, the adapters may retry themselves.
    """
    scope = _SCOPE.get()
    if owner is not None:
        scope = UsageScope(owner, operation_kind or AUXILIARY)
    elif scope is not None:
        scope = UsageScope(scope.owner, operation_kind or scope.completion_kind)
    return RequestObservation(
        scope=scope, model=None, transport_kind=None, collect=False, sent=False
    )


_REQUEST: contextvars.ContextVar[RequestObservation | None] = contextvars.ContextVar(
    "koder_request_observation", default=None
)


def current_request_observation() -> RequestObservation | None:
    """The active observation of the provider call awaited in this coroutine scope."""
    observation = _REQUEST.get()
    return observation if observation is not None and observation.active else None


@contextmanager
def observing(observation: RequestObservation) -> Iterator[RequestObservation]:
    """Expose ``observation`` to the provider call awaited inside a coroutine scope."""
    token = _REQUEST.set(observation)
    try:
        yield observation
    finally:
        _REQUEST.reset(token)
