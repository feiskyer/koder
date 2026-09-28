"""Per-run prompt-cache context for Koder's model wrappers.

Wiring for docs/specs/2026-09-28-prompt-cache-design.md sections 4.1-4.5, 7.1
and 8. An owner binds one :class:`RequestContext` around the agent runs it
starts: the scheduler for its session's main requests, task_delegate for each
child. The context names the owner and lane, the owner's verified first-turn
layout, the cache capabilities of the owner's model endpoint and the owner's
session-level cache key. A model wrapper resolves it once at call entry, like
the usage owner, and only when the context was bound for that very wrapper, so
child and hook agents never render with their parent's context. The wrapper
renders its request, and after the send records that owner's request snapshot
and prefix diagnostic. A refused request records nothing; when it carried the
fields of the user's ``endpoint_protocol`` declaration, its error names that
setting (design 4.1, X10). Nothing here enters a message, an API parameter or
the session history.

Snapshots, prefix baselines, declared prefix events and per-owner prefix
counts are process-level and memory-only (:class:`PromptCacheState`): they end
with the process, and :func:`forget_prompt_cache_owner` drops an owner's when
its session is cleared, switched away from or retired. A scheduler claims its
session's owner id (:func:`claim_prompt_cache_owner`), so retiring one it
replaced leaves the replacement's state alone.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from inspect import getattr_static
from typing import Any

from ..harness.prompt_context import PromptLayout as TurnLayout
from ..harness.prompt_context import first_user_item
from .api_errors import is_explicit_context_overflow
from .prefix_diagnostics import (
    PREFIX_EVENTS,
    PrefixCounts,
    PrefixDiagnostic,
    PrefixTracker,
    RequestFingerprint,
    fingerprint_request,
)
from .prompt_cache import (
    CALLER_MANAGED,
    DECLARED_BY_USER,
    PROMPT_CACHE_ENDPOINT_PROTOCOL_ENV,
    PROMPT_CACHE_MODE_ENV,
    CacheCapabilities,
    PromptCacheSettings,
    TransportKind,
    caller_cache_fields,
    resolve_cache_capabilities,
    resolve_prompt_cache_settings,
)
from .prompt_render import (
    CacheDecision,
    CanonicalIndexMap,
    Lane,
    RenderedChatRequest,
    RenderedResponses,
    RequestSnapshot,
    SnapshotStore,
    build_canonical_index_map,
    chat_request_snapshot,
    render_chat_request,
    render_responses_kwargs,
    responses_request_snapshot,
)
from .prompt_render import PromptLayout as RenderLayout
from .responses_compat import present_request_value

logger = logging.getLogger(__name__)

# Of several events declared before one request, the one reported changes the
# earliest part of the prompt: a model switch or rebuild before a history rewrite,
# and any of them before a saved tool output that was shortened.
_EVENT_RANK = {
    event: rank
    for rank, event in enumerate(
        ("storage_truncation", "clear", "rewind", "compaction", "agent_rebuild", "model_switch")
    )
}


@dataclass(frozen=True)
class PromptCacheEndpoint:
    """Where a model wrapper sends its requests, as capability matching needs it (design 4.1).

    ``model`` is the routed identifier as sent. ``base_url`` is the effective
    endpoint, ``None`` for the route's default one; ``configured_base_url`` is
    what the configuration named, the endpoint a user's ``endpoint_protocol``
    declaration can describe. ``api_version`` is the Azure API version of a
    LiteLLM ``azure/`` route.
    """

    transport: TransportKind
    model: str
    base_url: str | None = None
    configured_base_url: str | None = None
    api_version: str | None = None


def native_responses_endpoint(model: str, client: Any) -> PromptCacheEndpoint:
    """The endpoint of a native Responses model: its client's base URL."""
    base_url = getattr(client, "base_url", None)
    text = None if base_url is None else str(base_url)
    return PromptCacheEndpoint("native_responses", model, text, text)


def litellm_endpoint(
    model: str, base_url: str | None, *, transport: TransportKind
) -> PromptCacheEndpoint:
    """The endpoint of a LiteLLM route as LiteLLM resolves it."""
    return PromptCacheEndpoint(
        transport,
        model,
        effective_litellm_endpoint(model, base_url),
        base_url,
        _azure_api_version(model),
    )


def effective_litellm_endpoint(model: str, base_url: str | None) -> str | None:
    """The endpoint of a LiteLLM call; ``None`` is the route's default endpoint.

    Without a base_url, LiteLLM's OpenAI chat handler still prefers
    ``litellm.api_base``, ``OPENAI_BASE_URL`` and ``OPENAI_API_BASE`` over
    api.openai.com (``litellm.main._resolve_openai_api_base``), and such a
    gateway must not pass for the official API.
    """
    if base_url or not model.lower().removeprefix("litellm/").startswith("openai/"):
        return base_url
    from ..litellm_cost_map import get_litellm

    return (
        getattr(get_litellm(), "api_base", None)
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
    )


def _azure_api_version(model: str) -> str | None:
    """The API version LiteLLM uses for an ``azure/`` route; Koder sets its environment."""
    if not model.lower().removeprefix("litellm/").startswith("azure/"):
        return None
    from ..litellm_cost_map import get_litellm

    return getattr(get_litellm(), "api_version", None) or os.environ.get("AZURE_API_VERSION")


def _same_url(first: str | None, second: str | None) -> bool:
    if not first or not second:
        return False
    return str(first).strip().rstrip("/") == str(second).strip().rstrip("/")


@dataclass(frozen=True)
class CapabilityQuery:
    """The inputs of :func:`resolve_cache_capabilities` for one endpoint and setting."""

    transport: TransportKind
    model: str
    base_url: str | None
    api_version: str | None
    mode: str
    endpoint_protocol: str

    def resolve(self, *, caller_managed: bool) -> CacheCapabilities:
        return resolve_cache_capabilities(
            transport=self.transport,
            model=self.model,
            base_url=self.base_url,
            api_version=self.api_version,
            mode=self.mode,
            endpoint_protocol=self.endpoint_protocol,
            caller_managed=caller_managed,
        )


def capability_query(
    endpoint: PromptCacheEndpoint,
    settings: PromptCacheSettings,
    *,
    declared_base_url: str | None,
) -> CapabilityQuery:
    """Capability inputs for ``endpoint`` under ``settings``.

    ``declared_base_url`` is the base URL that ``model.prompt_cache.
    endpoint_protocol`` describes, the main model's; the declaration applies
    only to an endpoint configured with that same URL.
    """
    protocol = settings.endpoint_protocol
    if protocol != "unknown" and not _same_url(endpoint.configured_base_url, declared_base_url):
        protocol = "unknown"
    return CapabilityQuery(
        transport=endpoint.transport,
        model=endpoint.model,
        base_url=endpoint.base_url,
        api_version=endpoint.api_version,
        mode=settings.mode,
        endpoint_protocol=protocol,
    )


def prefix_record_fields(diagnostic: PrefixDiagnostic) -> dict[str, Any]:
    """The content-free prefix fields of one request's usage diagnostics (design 8)."""
    divergence = diagnostic.divergence
    return {
        "lane": diagnostic.lane,
        "compared": diagnostic.compared,
        "event": diagnostic.event,
        "classification": diagnostic.classification,
        "divergence": None
        if divergence is None
        else {
            "reason": divergence.reason,
            "index": divergence.index,
            "settings": list(divergence.settings),
        },
        "input_count": diagnostic.input_count,
    }


# An endpoint refusing a request as malformed, such as for a field it does not
# accept; authentication, missing models and rate limits are no field's fault.
_REJECTED_REQUEST_STATUSES = frozenset({400, 422})
_ERROR_HINT_ATTRIBUTE = "koder_prompt_cache_hint"


def declared_endpoint_hint(endpoint_protocol: str) -> str:
    """What to do when an endpoint refuses the cache fields of its declaration (design 4.1)."""
    return (
        "The endpoint rejected a request carrying the prompt-cache fields of "
        f"model.prompt_cache.endpoint_protocol {endpoint_protocol}; Koder did not resend it. "
        "If this endpoint does not accept them, set model.prompt_cache.endpoint_protocol or "
        f"{PROMPT_CACHE_ENDPOINT_PROTOCOL_ENV} back to unknown, or model.prompt_cache.mode or "
        f"{PROMPT_CACHE_MODE_ENV} to passthrough."
    )


def prompt_cache_error_hint(error: BaseException) -> str | None:
    """The hint a model wrapper attached to ``error``, or to the error that caused it."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        hint = getattr(current, _ERROR_HINT_ATTRIBUTE, None)
        if isinstance(hint, str) and hint:
            return hint
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return None


def _status_code(error: BaseException) -> Any:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status


class PromptCacheState:
    """Process-level snapshots, prefix baselines, declared events and prefix counts."""

    def __init__(self) -> None:
        self.snapshots = SnapshotStore()
        self.prefixes = PrefixTracker()
        self._lock = threading.Lock()
        self._events: dict[str, str] = {}
        self._counts: dict[tuple[str, Lane], PrefixCounts] = {}
        self._claims: dict[str, object] = {}

    def claim(self, owner_id: str, claimant: object) -> None:
        """Make ``claimant`` the holder of ``owner_id``'s state, replacing an earlier one."""
        with self._lock:
            self._claims[owner_id] = claimant

    def declare(self, owner_id: str, event: str) -> None:
        """Record ``event`` for ``owner_id``'s next main request (design 7.1)."""
        if event not in PREFIX_EVENTS:
            raise ValueError(f"Unknown prefix event: {event!r}")
        with self._lock:
            pending = self._events.get(owner_id)
            if pending is None or _EVENT_RANK[event] >= _EVENT_RANK[pending]:
                self._events[owner_id] = event

    def pending_event(self, owner_id: str) -> str | None:
        with self._lock:
            return self._events.get(owner_id)

    def record_prefix(
        self,
        fingerprint: Any,
        *,
        owner_id: str,
        lane: Lane,
        baseline: RequestFingerprint | None = None,
    ) -> PrefixDiagnostic:
        """Compare one sent request with its baseline; a main request consumes the pending event.

        ``baseline`` replaces the lane's previous request, as for a side job
        built on the main request's snapshot (design 7.2.1).
        """
        with self._lock:
            event = self._events.pop(owner_id, None) if lane == "main" else None
        diagnostic = self.prefixes.record(
            fingerprint, owner=owner_id, lane=lane, event=event, baseline=baseline
        )
        key = (owner_id, lane)
        with self._lock:
            self._counts[key] = self._counts.get(key, PrefixCounts()).add(diagnostic)
        return diagnostic

    def counts(self, owner_id: str, lane: Lane = "main") -> PrefixCounts:
        """Cumulative prefix counts of ``owner_id``'s ``lane``; ``unexpected`` is the health metric."""
        with self._lock:
            return self._counts.get((owner_id, lane), PrefixCounts())

    def forget(self, owner_id: str, claimant: object | None = None) -> None:
        """Drop everything kept for ``owner_id``.

        With ``claimant``, only while it still holds the owner's claim: an
        owner id another claimant took over since is left alone.
        """
        if claimant is not None:
            with self._lock:
                if self._claims.get(owner_id, claimant) is not claimant:
                    return
                self._claims.pop(owner_id, None)
        self.snapshots.discard(owner_id)
        self.prefixes.forget(owner_id)
        with self._lock:
            self._events.pop(owner_id, None)
            for key in [key for key in self._counts if key[0] == owner_id]:
                del self._counts[key]


_STATE = PromptCacheState()


def prompt_cache_state() -> PromptCacheState:
    """The process-level prompt-cache state."""
    return _STATE


def declare_prefix_event(owner_id: str, event: str) -> None:
    """Declare ``event`` for ``owner_id``'s next main request."""
    _STATE.declare(owner_id, event)


def claim_prompt_cache_owner(owner_id: str, claimant: object) -> None:
    """Make ``claimant`` the holder of ``owner_id``'s state; see :meth:`PromptCacheState.forget`."""
    _STATE.claim(owner_id, claimant)


def forget_prompt_cache_owner(owner_id: str, claimant: object | None = None) -> None:
    """Drop ``owner_id``'s snapshots, baselines, pending event and counts.

    With ``claimant``, only while it still holds the owner's claim.
    """
    _STATE.forget(owner_id, claimant)


def owner_prefix_counts(owner_id: str, lane: Lane = "main") -> PrefixCounts:
    """Cumulative prefix counts of ``owner_id``'s ``lane`` requests in this process."""
    return _STATE.counts(owner_id, lane)


def snapshot_fingerprint(snapshot: RequestSnapshot) -> RequestFingerprint:
    """The prefix fingerprint of the request ``snapshot`` keeps."""
    return fingerprint_request(
        tools=snapshot.tools(),
        instructions=snapshot.instructions,
        settings=snapshot.settings(),
        input_items=snapshot.input_items(),
    )


@dataclass(frozen=True, eq=False)
class RequestContext:
    """One owner's prompt-cache context for the requests of one model wrapper.

    ``model`` is the wrapper the context was bound for; any other wrapper
    ignores it. ``layout`` is the owner's first-turn layout, used only for a
    request whose first user item it exactly describes. ``cache_key`` is the
    owner's session-level key: ``session_prompt_cache_key`` for a session, its
    fork or task_delegate variant for a child. ``baseline`` is the snapshot a
    side job continues instead of its lane's latest request (design 7.2.1),
    and ``side_job_cold`` says that snapshot's cache has expired, so the side
    job takes the one-shot form. ``caller_managed`` says whether the owner's
    model settings carry their own cache fields; ``None`` when they were not
    given.
    """

    owner_id: str
    model: Any
    query: CapabilityQuery
    cache_key: str | None = None
    layout: TurnLayout | None = None
    lane: Lane = "main"
    state: PromptCacheState = field(default_factory=prompt_cache_state)
    baseline: RequestSnapshot | None = None
    side_job_cold: bool = False
    caller_managed: bool | None = None
    _capabilities: dict[bool, CacheCapabilities] = field(
        default_factory=dict, init=False, repr=False
    )

    def capabilities(self, *, caller_managed: bool) -> CacheCapabilities:
        """The endpoint's capabilities; raises ``PromptCacheConfigError`` before any I/O."""
        resolved = self._capabilities.get(caller_managed)
        if resolved is None:
            resolved = self.query.resolve(caller_managed=caller_managed)
            self._capabilities[caller_managed] = resolved
        return resolved

    def history_caching_effective(self) -> bool | None:
        """Whether the owner's route reads its session history at the cached price.

        ``None`` without the owner's model settings. The storage decision of
        design 7.2.2 follows the route of the session being saved.
        """
        if self.caller_managed is None:
            return None
        return self.capabilities(caller_managed=self.caller_managed).history_caching_effective

    def render_layout(self, items: Any) -> RenderLayout | None:
        """The renderer's layout for canonical ``items`` whose first user item it describes."""
        layout = self.layout
        if layout is None or not isinstance(items, (list, tuple)):
            return None
        item = first_user_item(items)
        if item is None or not layout.describes(item):
            return None
        return RenderLayout(tuple(block.kind for block in layout.blocks))

    def previous_snapshot(self) -> RequestSnapshot | None:
        if self.baseline is not None:
            return self.baseline
        return self.state.snapshots.latest(self.owner_id, self.lane)


def build_request_context(
    *,
    owner_id: str,
    model: Any,
    cache_key: str | None,
    layout: TurnLayout | None = None,
    model_settings: Any = None,
    settings: PromptCacheSettings | None = None,
    declared_base_url: Callable[[], str | None] | None = None,
    lane: Lane = "main",
    state: PromptCacheState | None = None,
    baseline: RequestSnapshot | None = None,
    side_job_cold: bool = False,
) -> RequestContext | None:
    """The request context of ``owner_id``'s runs on ``model``.

    Returns ``None`` for a model that is not one of Koder's wrappers. The
    settings default to ``model.prompt_cache`` (ENV > config), and the declared
    base URL to the main model's configured one. With ``model_settings`` the
    capabilities of its requests are resolved now, so an unsupported
    ``prefix_only`` mode or contradictory caller cache fields raise
    ``PromptCacheConfigError`` before any provider I/O. ``baseline`` and
    ``side_job_cold`` are a side job's, as :class:`RequestContext` describes.
    """
    # Static lookup: test doubles and mocks must not invent a cache endpoint.
    if getattr_static(model, "prompt_cache_endpoint", None) is None:
        return None
    if not isinstance(owner_id, str) or not owner_id.strip():
        return None
    endpoint = model.prompt_cache_endpoint()
    if settings is None:
        from ..config import get_config

        settings = resolve_prompt_cache_settings(getattr(get_config(), "model", None))
    base_url = None
    if settings.endpoint_protocol != "unknown":
        if declared_base_url is None:
            from ..utils.client import get_base_url

            declared_base_url = get_base_url
        base_url = declared_base_url()
    managed = None
    if model_settings is not None:
        managed = bool(caller_cache_fields(model_settings, generated_prompt_cache_key=cache_key))
    context = RequestContext(
        owner_id=owner_id,
        model=model,
        query=capability_query(endpoint, settings, declared_base_url=base_url),
        cache_key=cache_key,
        layout=layout,
        lane=lane,
        state=state or _STATE,
        baseline=baseline,
        side_job_cold=side_job_cold,
        caller_managed=managed,
    )
    if managed is not None:
        context.capabilities(caller_managed=managed)
    return context


_CONTEXT: ContextVar[RequestContext | None] = ContextVar("koder_prompt_cache_context", default=None)


@contextmanager
def request_context_scope(context: RequestContext | None) -> Iterator[RequestContext | None]:
    """Bind ``context`` for the agent runs started in this synchronous or coroutine scope.

    Bind it where the usage scope is bound, before creating the run's task;
    ``None`` hides an outer owner's context from a child's run.
    """
    token = _CONTEXT.set(context)
    try:
        yield context
    finally:
        _CONTEXT.reset(token)


def current_request_context() -> RequestContext | None:
    return _CONTEXT.get()


@dataclass(frozen=True)
class ChatRequest:
    """The chat messages and tools one request sends, with how they were rendered."""

    messages: list[Any]
    tools: list[Any]
    body_fields: dict[str, Any] = field(default_factory=dict)
    binding: RequestBinding | None = None
    rendering: RenderedChatRequest | None = None
    index_map: CanonicalIndexMap | None = None
    items: Any = None
    instructions: str | None = None

    def record_sent(self, settings: Mapping[str, Any]) -> None:
        """Snapshot and diagnose the request once sent; ``settings`` are its other arguments."""
        if self.binding is not None and self.rendering is not None:
            self.binding.chat_sent(self, settings)

    def record_rejected(self, error: BaseException) -> None:
        """The send raised ``error``: nothing is recorded, a refused declaration is named."""
        if self.binding is not None and self.rendering is not None:
            self.binding.note_rejection(error, self.rendering.decision)


class RequestBinding:
    """One wrapper call's use of its owner's context: render, then record once sent.

    Created at the call's entry and never shared, so the rendered request it
    keeps between building and sending belongs to this call alone. Recording
    is diagnostics and never fails the request.
    """

    __slots__ = ("context", "observation", "_pending")

    def __init__(self, context: RequestContext, observation: Any = None) -> None:
        self.context = context
        self.observation = observation
        self._pending: RenderedResponses | None = None

    @property
    def model(self) -> Any:
        return self.context.model

    def capabilities(self, model_settings: Any) -> CacheCapabilities:
        """Capabilities for a request with ``model_settings``, caller-managed if it sets cache fields.

        The key the Agents SDK Runner adds for the owner's session is the
        owner's own, not a caller's.
        """
        managed = caller_cache_fields(
            model_settings, generated_prompt_cache_key=self.context.cache_key
        )
        return self.context.capabilities(caller_managed=bool(managed))

    def render_responses(
        self, create_kwargs: Mapping[str, Any], model_settings: Any
    ) -> dict[str, Any]:
        """Native Responses kwargs with the owner's cache fields."""
        context = self.context
        rendered = render_responses_kwargs(
            create_kwargs,
            self.capabilities(model_settings),
            context.render_layout(present_request_value(create_kwargs.get("input"))),
            context.previous_snapshot(),
            lane=context.lane,
            one_shot=False,
            side_job_cold=context.side_job_cold,
            cache_key=context.cache_key,
        )
        self._pending = rendered
        return rendered.create_kwargs

    def responses_sent(self) -> None:
        """Record the rendered Responses request once it was sent."""
        rendered, self._pending = self._pending, None
        if rendered is not None:
            self._record_responses(rendered)

    def responses_rejected(self, error: BaseException) -> None:
        """The rendered Responses request raised ``error``: nothing is recorded."""
        rendered, self._pending = self._pending, None
        if rendered is not None:
            self.note_rejection(error, rendered.decision)

    def note_rejection(self, error: BaseException, decision: CacheDecision) -> None:
        """Name the declaration whose cache fields an endpoint refused (design 4.1, 4.5, X10).

        Only for a request that carried fields because the user declared the
        endpoint's protocol, refused as malformed. Koder does not resend it; the
        error keeps its type and text and gains a hint the error display shows.
        An explicit context-window overflow is no field's fault: it gets no
        hint, so the scheduler still compacts on it.
        """
        if decision.reason != DECLARED_BY_USER or decision.effective_mode == "passthrough":
            return
        status = _status_code(error)
        if not isinstance(status, int) or status not in _REJECTED_REQUEST_STATUSES:
            return
        if is_explicit_context_overflow(error):
            return
        hint = declared_endpoint_hint(self.context.query.endpoint_protocol)
        try:
            setattr(error, _ERROR_HINT_ATTRIBUTE, hint)
        except Exception:
            logger.debug("Failed to attach the prompt-cache hint", exc_info=True)

    def passthrough_sent(self, request_kwargs: Mapping[str, Any], model_settings: Any) -> None:
        """Record a request sent without Koder cache fields, such as LiteLLM's Responses path."""
        caps = self.capabilities(model_settings)
        decision = CacheDecision(
            requested_mode=caps.requested_mode,
            effective_mode="passthrough",
            reason=caps.reason,
            caller_managed=caps.reason == CALLER_MANAGED,
        )
        self._record_responses(RenderedResponses(dict(request_kwargs), decision))

    def render_chat(
        self,
        items: Any,
        messages: list[Any],
        tools: list[Any],
        model_settings: Any,
        *,
        instructions: str | None,
        responses_bridge: Callable[[], bool] | None = None,
    ) -> ChatRequest:
        """Chat messages after the SDK conversion, rendered for the owner.

        ``items`` is the canonical input the messages were converted from.
        ``responses_bridge`` says whether LiteLLM sends the call through its
        Responses API bridge; it is asked only when markers could be placed.
        """
        context = self.context
        caps = self.capabilities(model_settings)
        index_map = build_canonical_index_map(items, messages)
        bridged = False
        if responses_bridge is not None and (caps.anthropic_blocks or caps.openai_breakpoints):
            bridged = bool(responses_bridge())
        rendered = render_chat_request(
            messages,
            tools,
            caps,
            context.render_layout(items),
            index_map,
            context.previous_snapshot(),
            lane=context.lane,
            one_shot=False,
            side_job_cold=context.side_job_cold,
            cache_key=context.cache_key,
            responses_bridge=bridged,
        )
        return ChatRequest(
            messages=rendered.messages,
            tools=rendered.tools,
            body_fields=rendered.body_fields,
            binding=self,
            rendering=rendered,
            index_map=index_map,
            items=items,
            instructions=instructions,
        )

    def chat_sent(self, request: ChatRequest, settings: Mapping[str, Any]) -> None:
        rendering = request.rendering
        if rendering is None:
            return
        lane = self.context.lane
        self._record(
            lambda: chat_request_snapshot(
                rendering,
                request.items,
                request.index_map,
                instructions=request.instructions,
                settings=settings,
                lane=lane,
                sent_at=time.time(),
            ),
            lambda: fingerprint_request(
                tools=request.tools,
                instructions=request.instructions,
                settings=settings,
                input_items=request.items,
            ),
            rendering.decision,
        )

    def _record_responses(self, rendered: RenderedResponses) -> None:
        kwargs = rendered.create_kwargs
        lane = self.context.lane
        self._record(
            lambda: responses_request_snapshot(rendered, lane=lane, sent_at=time.time()),
            lambda: fingerprint_request(
                tools=present_request_value(kwargs.get("tools")),
                instructions=present_request_value(kwargs.get("instructions")),
                settings=kwargs,
                input_items=present_request_value(kwargs.get("input")),
            ),
            rendered.decision,
        )

    def _record(
        self,
        snapshot: Callable[[], RequestSnapshot],
        fingerprint: Callable[[], Any],
        decision: CacheDecision,
    ) -> None:
        context = self.context
        diagnostic = None
        try:
            context.state.snapshots.save(context.owner_id, snapshot())
        except Exception:
            logger.debug("Failed to save the request snapshot", exc_info=True)
        try:
            baseline = context.baseline
            diagnostic = context.state.record_prefix(
                fingerprint(),
                owner_id=context.owner_id,
                lane=context.lane,
                baseline=None if baseline is None else snapshot_fingerprint(baseline),
            )
        except Exception:
            logger.debug("Failed to record the request's prefix diagnostic", exc_info=True)
        note = getattr(self.observation, "note_prompt_cache", None)
        if callable(note):
            # The usage collector's hook for per-request diagnostics (design 6.4, 8).
            try:
                note(
                    decision=decision.outcome,
                    reason=decision.reason,
                    requested_mode=decision.requested_mode,
                    effective_mode=decision.effective_mode,
                    prefix=None if diagnostic is None else prefix_record_fields(diagnostic),
                )
            except Exception:
                logger.debug("Failed to note prompt-cache diagnostics", exc_info=True)


def resolve_request_binding(model: Any, observation: Any = None) -> RequestBinding | None:
    """At a wrapper call's entry: the call's binding, when the bound context is ``model``'s."""
    context = _CONTEXT.get()
    if context is None or context.model is not model:
        return None
    return RequestBinding(context, observation)


_BINDING: ContextVar[RequestBinding | None] = ContextVar("koder_prompt_cache_binding", default=None)


@contextmanager
def request_binding_scope(binding: RequestBinding | None) -> Iterator[RequestBinding | None]:
    """Expose ``binding`` to the request built inside an awaited (non-generator) call."""
    if binding is None:
        yield None
        return
    token = _BINDING.set(binding)
    try:
        yield binding
    finally:
        _BINDING.reset(token)


def current_request_binding(model: Any) -> RequestBinding | None:
    """The awaiting call's binding, if it belongs to ``model``."""
    binding = _BINDING.get()
    return binding if binding is not None and binding.model is model else None
