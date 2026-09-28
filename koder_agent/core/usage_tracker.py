"""Token usage and cost tracking for API calls.

:meth:`UsageTracker.record_request` is the runtime accounting entry (design
section 6.4): one normalized :class:`RequestUsageRecord` per model request,
priced on its own and summed per session, model and operation.
:meth:`UsageTracker.record_usage` remains a legacy entry whose totals are kept
as unverified history, like v1 snapshots. :func:`session_usage_tracker` gives
each saved session one live tracker per process.
"""

import copy
import json
import logging
import math
import threading
import weakref
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from ..litellm_cost_map import MODEL_COST_MAP_FILENAME, MODEL_COST_MAP_PACKAGE, get_litellm
from ..utils.atomic_file import write_text_atomic
from ..utils.client import get_model_name
from ..utils.model_info import get_model_name_variants_for_lookup
from .usage_accounting import (
    TTL_1H,
    TTL_5M,
    TTL_PROVIDER_DEFAULT,
    TTL_UNKNOWN,
    AggregateCostCompleteness,
    CacheHitRate,
    CostCompleteness,
    ModelPricing,
    RequestUsageRecord,
    aggregate_cost_completeness,
    price_request,
    request_record_to_dict,
    resolve_model_pricing,
    vendored_cost_map_digest,
)

litellm = get_litellm()
logger = logging.getLogger(__name__)

SNAPSHOT_SCHEMA_VERSION = 2
# Recent per-request diagnostics kept in a snapshot. Totals never shrink with them.
MAX_RECENT_REQUESTS = 128
_MAIN_OPERATION = "main"


def usage_snapshot_path(session_id: str, *, home: Path | None = None) -> Path:
    """Return the durable usage snapshot path for a session id."""
    root = home or Path.home()
    safe_session_id = quote(session_id or "default", safe="")
    return root / ".koder" / "usage" / f"{safe_session_id}.json"


# Live trackers by resolved snapshot path; see session_usage_tracker().
_LIVE_TRACKERS: "weakref.WeakValueDictionary[Path, UsageTracker]" = weakref.WeakValueDictionary()
_LIVE_TRACKERS_LOCK = threading.Lock()


def session_usage_tracker(path: Path | None) -> "UsageTracker":
    """Return the live tracker of the session whose snapshot is ``path``.

    A session has one tracker per process. A scheduler that resumes a session
    shares it with requests still committing for that session (background
    agents, a late title) instead of loading a second copy, which would
    overwrite their snapshot writes and lose its own on the next reload. The
    first user loads the snapshot; an unsaved session (``None``) gets a tracker
    of its own.
    """
    if path is None:
        return UsageTracker()
    key = UsageTracker._path_key(path)
    with _LIVE_TRACKERS_LOCK:
        tracker = _LIVE_TRACKERS.get(key)
        if tracker is None:
            tracker = UsageTracker()
            try:
                tracker.load(path)
            except Exception:
                logger.debug("Failed to load usage snapshot from %s", path, exc_info=True)
            _LIVE_TRACKERS[key] = tracker
    return tracker


@dataclass
class SessionUsage:
    """Cumulative compatibility totals: legacy usage plus every request record.

    ``input_tokens`` sums request ``input_total`` (cache reads and writes
    included), ``total_cost`` is the known cost subtotal, and ``request_count``
    counts agent runs rather than model requests.
    """

    input_tokens: int = 0  # Cumulative input tokens
    output_tokens: int = 0  # Cumulative output tokens
    total_cost: float = 0.0
    request_count: int = 0
    last_input_tokens: int = 0  # Last API call's input tokens
    last_output_tokens: int = 0  # Last API call's output tokens
    current_context_tokens: int = 0  # Estimated current context size (tokens)
    cache_read_tokens: int = 0  # Cumulative cache-read (prompt cache hit) tokens
    cache_write_tokens: int = 0  # Cumulative cache-write (prompt cache creation) tokens
    # A recorded request reported usage that no known price covers (unpriced or
    # subscription model); missing or partial usage alone never sets it.
    cost_unavailable: bool = False


# (aggregate attribute, RequestUsageRecord attribute) for each summed token class.
_TOKEN_CLASSES = (
    ("input_total", "input_total"),
    ("input_uncached", "input_uncached"),
    ("cache_read", "cache_read"),
    ("cache_write", "cache_write"),
    ("output", "output_total"),
    ("reasoning", "reasoning_output"),
)


@dataclass
class UsageAggregate:
    """Request-level totals over non-overlapping token classes.

    A token class stays ``None`` until a request reports it, then sums the
    requests that did. ``cache`` limits the hit rate to requests with complete
    cache details, and ``cost_counts`` counts request costs by completeness.
    ``cost_floor`` sums what each request cost at least (see ``price_request``).
    """

    model_request_count: int = 0
    input_total: int | None = None
    input_uncached: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    cache_write_by_ttl: dict[str, int] = field(default_factory=dict)
    output: int | None = None
    reasoning: int | None = None
    extra_usage: dict[str, int] = field(default_factory=dict)
    known_cost: Decimal = Decimal(0)
    cost_floor: Decimal = Decimal(0)
    cost_counts: dict[str, int] = field(default_factory=dict)
    statuses: dict[str, int] = field(default_factory=dict)
    usage_quality: dict[str, int] = field(default_factory=dict)
    cache: CacheHitRate = field(default_factory=CacheHitRate)

    def add(self, record: RequestUsageRecord) -> None:
        self.model_request_count += 1
        for name, source in _TOKEN_CLASSES:
            tokens = getattr(record, source)
            if tokens is not None:
                setattr(self, name, (getattr(self, name) or 0) + tokens)
        for totals, counts in (
            (self.cache_write_by_ttl, record.cache_write_by_ttl),
            (self.extra_usage, record.extra_usage),
        ):
            for name, tokens in counts.items():
                totals[name] = totals.get(name, 0) + tokens
        if record.cost_estimate is not None:
            self.known_cost += record.cost_estimate
        floor = record.cost_estimate if record.cost_floor is None else record.cost_floor
        if floor is not None:
            self.cost_floor += floor
        for counts, key in (
            (self.cost_counts, record.cost_completeness),
            (self.statuses, record.status),
            (self.usage_quality, record.usage_quality),
        ):
            counts[key] = counts.get(key, 0) + 1
        self.cache = self.cache.add(record)

    @property
    def cost_completeness(self) -> AggregateCostCompleteness:
        return aggregate_cost_completeness(self.cost_counts)

    @property
    def cache_hit_rate(self) -> float | None:
        return self.cache.rate

    @property
    def cache_coverage(self) -> float | None:
        return self.cache.coverage

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["known_cost"] = str(self.known_cost)
        data["cost_floor"] = str(self.cost_floor)
        data["cost_completeness"] = self.cost_completeness
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "UsageAggregate":
        if not isinstance(data, dict):
            raise ValueError("usage totals must be an object")
        cache = data.get("cache") or {}
        if not isinstance(cache, dict):
            raise ValueError("cache totals must be an object")
        return cls(
            model_request_count=_count(data.get("model_request_count", 0)),
            **{name: _optional_count(data.get(name)) for name, _ in _TOKEN_CLASSES},
            cache_write_by_ttl=_counts(data.get("cache_write_by_ttl")),
            extra_usage=_counts(data.get("extra_usage")),
            known_cost=_amount(data.get("known_cost", "0")),
            cost_floor=_amount(data.get("cost_floor", data.get("known_cost", "0"))),
            cost_counts=_counts(data.get("cost_counts")),
            statuses=_counts(data.get("statuses")),
            usage_quality=_counts(data.get("usage_quality")),
            cache=CacheHitRate(
                **{name: _count(cache.get(name, 0)) for name in asdict(CacheHitRate())}
            ),
        )


def _pricing_unknown(record: RequestUsageRecord) -> bool:
    """Whether ``record`` reported usage that its model has no price for.

    This is the legacy ``cost_unavailable`` meaning: an unpriced model or a
    subscription route. Missing or partial usage of a priced model is a
    partial cost instead, still shown as a known subtotal.
    """
    snapshot = record.pricing_snapshot
    if snapshot is not None:
        rates = snapshot.get("rates")
        # No rates: the long-context tier, not the price, is unknown.
        if not isinstance(rates, dict) or any(rate is not None for rate in rates.values()):
            return False
    counts = (
        record.input_total,
        record.input_uncached,
        record.cache_read,
        record.cache_write,
        record.output_total,
        *record.extra_usage.values(),
    )
    return any(counts)


def _count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"invalid token count: {value!r}")
    return value


def _optional_count(value: Any) -> int | None:
    return None if value is None else _count(value)


def _counts(value: Any) -> dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError("counts must be an object keyed by name")
    return {key: _count(count) for key, count in value.items()}


def _amount(value: Any) -> Decimal:
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"invalid amount: {value!r}") from exc
    if isinstance(value, bool) or not amount.is_finite() or amount < 0:
        raise ValueError(f"invalid amount: {value!r}")
    return amount


@dataclass
class LegacyUsage:
    """Usage recorded without request-level accounting: v1 snapshots and ``record_usage``.

    Amounts stay as recorded and are never repriced; ``request_count`` counts
    runs, never model requests.
    """

    request_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_cost: float = 0.0
    cost_unavailable: bool = False

    @property
    def empty(self) -> bool:
        return not any(
            (
                self.request_count,
                self.input_tokens,
                self.output_tokens,
                self.cache_read_tokens,
                self.cache_write_tokens,
                self.total_cost,
            )
        )

    @property
    def cost_completeness(self) -> CostCompleteness:
        """Completeness of this history's cost, counted like one more request."""
        if not self.cost_unavailable:
            return "complete"
        return "partial" if self.total_cost > 0 else "unavailable"


@dataclass
class UsageSummary:
    """A snapshot of session usage suitable for /cost-style reporting.

    ``cost_unavailable`` is set when a recorded request has unknown pricing
    (e.g. a subscription/OAuth model that litellm has no price for), or when no
    recorded cost is known at all, so an unknown total never reads as free. In
    mixed sessions ``total_cost`` retains the known subtotal, not a complete
    bill. Callers should mark the total unavailable rather than present that
    subtotal as the full session cost. Missing or incomplete usage of priced
    requests leaves it unset: ``cost_completeness`` is then ``"partial"`` and
    callers label the subtotal as incomplete.

    Request-level fields cover model requests recorded by
    :meth:`UsageTracker.record_request`. ``input_total`` includes cache reads
    and writes and ``input_uncached`` excludes them; each is ``None`` until a
    request reports it. ``cache_hit_rate`` is ``sum(cache_read) /
    sum(input_total)`` over requests with complete cache details, and
    ``cache_coverage`` is the share of model requests it describes.
    ``request_count`` keeps counting runs while ``model_request_count`` counts
    model requests; ``accounting_failures`` counts requests the tracker could
    not account, whose cost is then unknown. ``known_cost`` is the exact known subtotal, complete only
    when ``cost_completeness`` is ``"complete"``; ``cost_floor`` is the least
    the recorded usage can cost, which limits compare. ``legacy_unverified``
    marks totals recorded before request-level accounting.
    """

    request_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    context_tokens: int = 0
    total_cost: float = 0.0
    cost_unavailable: bool = False
    input_total: int | None = None
    input_uncached: int | None = None
    cache_write_by_ttl: dict[str, int] = field(default_factory=dict)
    reasoning_tokens: int | None = None
    cache_hit_rate: float | None = None
    cache_coverage: float | None = None
    model_request_count: int = 0
    known_cost: Decimal = Decimal(0)
    cost_floor: Decimal = Decimal(0)
    cost_completeness: AggregateCostCompleteness = "complete"
    legacy_unverified: bool = False
    snapshot_status: str = "new"
    operations: dict[str, UsageAggregate] = field(default_factory=dict)
    accounting_failures: int = 0

    @property
    def fresh_input_tokens(self) -> int | None:
        """Input tokens neither read from nor written to the prompt cache.

        Equal to ``input_uncached``: ``None`` when no request reported the
        split, never the cache-inclusive total.
        """
        return self.input_uncached


@dataclass
class ModelUsage:
    """Per-model token usage breakdown."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost: float = 0.0
    request_count: int = 0
    cost_unavailable: bool = False
    request_totals: UsageAggregate = field(default_factory=UsageAggregate)


_SCALAR_FIELD_TYPES: dict[Any, Any] = {int: int, float: (int, float), bool: bool, str: str}


def _dataclass_from(cls, data: Any, **defaults: Any):
    """Build a legacy-shaped dataclass from snapshot data, validating scalar fields."""
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__} must be an object")
    values = dict(defaults)
    for item in fields(cls):
        if item.name == "request_totals" or item.name not in data:
            continue
        value = data[item.name]
        expected = _SCALAR_FIELD_TYPES.get(item.type)
        numeric = expected is not None and expected not in (bool, str)
        if expected is not None and (
            not isinstance(value, expected)
            or (expected is not bool and isinstance(value, bool))
            or (numeric and not (math.isfinite(value) and value >= 0))
        ):
            raise ValueError(f"invalid {cls.__name__}.{item.name}: {value!r}")
        values[item.name] = value
    return cls(**values)


@dataclass
class _SnapshotState:
    session_usage: SessionUsage
    per_model: dict[str, ModelUsage]
    totals: UsageAggregate
    per_operation: dict[str, UsageAggregate]
    legacy: LegacyUsage
    recent: list[dict[str, Any]]
    price_versions: set[str]
    accounting_failures: int = 0


class UsageTracker:
    """Tracks and calculates token usage and costs.

    One tracker can receive requests from several threads (a hook agent runs
    on a worker thread while the event loop keeps recording), so updates,
    reloads and snapshots of its totals hold ``_lock``.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.session_usage = SessionUsage()
        self._cached_costs: dict[str, tuple[float, float]] = {}
        self._per_model: dict[str, ModelUsage] = {}
        self._reset_request_state()

    def _reset_request_state(self) -> None:
        self._totals = UsageAggregate()
        self._per_operation: dict[str, UsageAggregate] = {}
        self._legacy = LegacyUsage()
        self._recent: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT_REQUESTS)
        self._price_versions: set[str] = set()
        self._accounting_failures = 0
        self._pricing: dict[str, ModelPricing | None] = {}
        # new | v2 | legacy_v1 | unsupported_version | unreadable
        self.snapshot_status = "new"
        # Resolved snapshot path -> whether save() may replace it.
        self._snapshot_paths: dict[Path, bool] = {}

    @property
    def lock(self) -> threading.RLock:
        """Hold it to make several calls one step, such as recording then saving."""
        return self._lock

    @property
    def model_request_count(self) -> int:
        """Model requests accounted so far."""
        with self._lock:
            return self._totals.model_request_count

    def record_accounting_failure(self) -> None:
        """Count one model request whose usage could not be accounted."""
        with self._lock:
            self._accounting_failures += 1

    @property
    def model(self) -> str:
        """Resolve the active configuration, independent of recorded usage."""
        return get_model_name()

    def get_model_costs(self, model: Optional[str] = None) -> tuple[float, float]:
        """
        Get input and output cost per token for a model (default: active model).

        Returns:
            Tuple of (input_cost_per_token, output_cost_per_token)
        """
        model = model or self.model
        if model in self._cached_costs:
            return self._cached_costs[model]

        variants = get_model_name_variants_for_lookup(model)

        for name in variants:
            try:
                info = litellm.model_cost.get(name, {})
                input_cost = info.get("input_cost_per_token", 0.0)
                output_cost = info.get("output_cost_per_token", 0.0)
                if input_cost > 0 or output_cost > 0:
                    self._cached_costs[model] = (input_cost, output_cost)
                    return self._cached_costs[model]
            except Exception:
                logger.debug("Failed to lookup model cost info", exc_info=True)
                continue

        self._cached_costs[model] = (0.0, 0.0)
        return self._cached_costs[model]

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Calculate cost for given token counts.

        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens

        Returns:
            Total cost in USD
        """
        input_cost_per_token, output_cost_per_token = self.get_model_costs()
        return (input_tokens * input_cost_per_token) + (output_tokens * output_cost_per_token)

    def record_request(
        self, record: RequestUsageRecord, *, per_request: bool = True
    ) -> RequestUsageRecord:
        """Account one model request: the single runtime accounting entry.

        The request is priced on its own unless it arrives priced; OAuth routes
        stay unpriced. It then joins the session, model and operation totals
        and the compatibility counters. ``per_request=False`` marks an
        aggregate of several requests, which never selects a long-context tier.
        Returns the accounted record.
        """
        with self._lock:
            return self._record_request(record, per_request=per_request)

    def _record_request(
        self, record: RequestUsageRecord, *, per_request: bool
    ) -> RequestUsageRecord:
        model = record.public_model or self.model
        record = replace(record, public_model=model)
        if record.pricing_snapshot is None and record.cost_estimate is None:
            record = self._price(record, per_request=per_request)
        kind = record.operation_kind or _MAIN_OPERATION
        self._totals.add(record)
        self._per_operation.setdefault(kind, UsageAggregate()).add(record)
        model_usage = self._per_model.setdefault(model, ModelUsage(model=model))
        model_usage.request_totals.add(record)

        cost = float(record.cost_estimate or 0)
        unpriced = _pricing_unknown(record)
        for usage in (self.session_usage, model_usage):
            usage.input_tokens += record.input_total or 0
            usage.output_tokens += record.output_total or 0
            usage.cache_read_tokens += record.cache_read or 0
            usage.cache_write_tokens += record.cache_write or 0
            usage.cost_unavailable |= unpriced
        self.session_usage.total_cost += cost
        model_usage.cost += cost
        model_usage.request_count += 1
        if kind == _MAIN_OPERATION:
            if record.input_total is not None:
                self.session_usage.last_input_tokens = record.input_total
            if record.output_total is not None:
                self.session_usage.last_output_tokens = record.output_total
        self._recent.append(request_record_to_dict(record))
        return record

    def _price(self, record: RequestUsageRecord, *, per_request: bool) -> RequestUsageRecord:
        pricing = None
        if record.transport_kind != "oauth":
            # Subscription routes have no public per-token bill.
            pricing = self._model_pricing(record.pricing_model or record.public_model)
            if pricing is not None and pricing.long_context and not per_request:
                pricing = None  # Several requests together cannot select a price tier.
        priced = price_request(record, pricing)
        snapshot = priced.pricing_snapshot
        if snapshot is not None and snapshot.get("source") == "litellm_cost_map":
            digest = vendored_cost_map_digest()
            if digest is not None:
                self._price_versions.add(digest)
                priced = replace(priced, pricing_snapshot={**snapshot, "cost_map_sha256": digest})
        return priced

    def _model_pricing(self, model: str | None) -> ModelPricing | None:
        if not model:
            return None
        if model not in self._pricing:
            try:
                self._pricing[model] = resolve_model_pricing(model)
            except Exception:
                logger.debug("Failed to resolve pricing for %s", model, exc_info=True)
                self._pricing[model] = None
        return self._pricing[model]

    def record_run(self) -> None:
        """Count one agent run: ``request_count`` keeps its per-run meaning."""
        with self._lock:
            self.session_usage.request_count += 1

    def record_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        context_tokens: Optional[int] = None,
        model: Optional[str] = None,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> None:
        """
        Record usage from an API call.

        Legacy compatibility entry: its token split is unverified, so its
        totals join the ``legacy_unverified`` history rather than request-level
        accounting. Runtime usage goes through :meth:`record_request`.

        Args:
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens generated
            context_tokens: Optional explicit context size (if different from input+output)
            model: Request model for pricing and attribution; defaults to active model
            cache_read_tokens: Number of cache read tokens (e.g., Anthropic prompt caching)
            cache_write_tokens: Number of cache write tokens
        """
        with self._lock:
            self._record_usage(
                input_tokens,
                output_tokens,
                context_tokens,
                model,
                cache_read_tokens,
                cache_write_tokens,
            )

    def _record_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        context_tokens: Optional[int],
        model: Optional[str],
        cache_read_tokens: int,
        cache_write_tokens: int,
    ) -> None:
        model = model or self.model
        input_rate, output_rate = self.get_model_costs(model)
        cost = input_tokens * input_rate + output_tokens * output_rate
        cost_unavailable = (
            input_tokens + output_tokens + cache_read_tokens + cache_write_tokens > 0
            and input_rate == output_rate == 0.0
        )
        self.session_usage.input_tokens += input_tokens
        self.session_usage.output_tokens += output_tokens
        self.session_usage.cache_read_tokens += cache_read_tokens
        self.session_usage.cache_write_tokens += cache_write_tokens
        self.session_usage.total_cost += cost
        self.session_usage.cost_unavailable |= cost_unavailable
        self.session_usage.request_count += 1
        self.session_usage.last_input_tokens = input_tokens
        self.session_usage.last_output_tokens = output_tokens

        if context_tokens is not None:
            self.session_usage.current_context_tokens = context_tokens
        else:
            # Fallback: assume context is roughly input + output of the run
            self.session_usage.current_context_tokens = input_tokens + output_tokens

        if model not in self._per_model:
            self._per_model[model] = ModelUsage(model=model)

        model_usage = self._per_model[model]
        model_usage.input_tokens += input_tokens
        model_usage.output_tokens += output_tokens
        model_usage.cache_read_tokens += cache_read_tokens
        model_usage.cache_write_tokens += cache_write_tokens
        model_usage.cost += cost
        model_usage.cost_unavailable |= cost_unavailable
        model_usage.request_count += 1

        legacy = self._legacy
        legacy.request_count += 1
        legacy.input_tokens += input_tokens
        legacy.output_tokens += output_tokens
        legacy.cache_read_tokens += cache_read_tokens
        legacy.cache_write_tokens += cache_write_tokens
        legacy.total_cost += cost
        legacy.cost_unavailable |= cost_unavailable

    def get_per_model_usage(self) -> dict[str, ModelUsage]:
        """
        Get per-model usage breakdown.

        Returns:
            Dictionary mapping model names to ModelUsage instances
        """
        with self._lock:
            return dict(self._per_model)

    def get_per_operation_usage(self) -> dict[str, UsageAggregate]:
        """Request-level totals by operation kind (main, subagent, title, ...)."""
        with self._lock:
            return dict(self._per_operation)

    def recent_requests(self) -> list[dict[str, Any]]:
        """Diagnostics of the most recent model requests, oldest first."""
        with self._lock:
            return [dict(item) for item in self._recent]

    def pricing_known(self) -> bool:
        """Return True when per-token pricing is known for the current model.

        On subscription/OAuth backends (or unrecognized models) litellm has no
        price, so both per-token costs are zero. Callers use this to decide
        whether to render a dollar figure or mark cost as unavailable.
        """
        input_cost, output_cost = self.get_model_costs()
        return input_cost > 0 or output_cost > 0

    def _cost_completeness(self) -> AggregateCostCompleteness:
        counts = dict(self._totals.cost_counts)
        if self._accounting_failures:
            # A request that could not be accounted has an unknown cost.
            counts["unavailable"] = counts.get("unavailable", 0) + self._accounting_failures
        if not self._legacy.empty:
            key = self._legacy.cost_completeness
            counts[key] = counts.get(key, 0) + 1
        return aggregate_cost_completeness(counts)

    def summary(self) -> "UsageSummary":
        """Return a structured usage snapshot for /cost-style reporting.

        Aggregates cache-read/cache-write tokens across all recorded requests
        (falling back to per-model totals for snapshots recorded before those
        counters existed). Unknown request pricing remains unavailable across
        model switches; selecting a model never reprices recorded usage.

        Returns:
            A :class:`UsageSummary` with token counts, context size, cost, and
            a ``cost_unavailable`` flag, plus request-level totals.
        """
        with self._lock:
            return self._summary()

    def _summary(self) -> "UsageSummary":
        usage = self.session_usage

        cache_read = getattr(usage, "cache_read_tokens", 0)
        cache_write = getattr(usage, "cache_write_tokens", 0)

        # Backfill from per-model totals for snapshots that predate session-level
        # cache counters (older saved usage files, or callers that only recorded
        # per-model cache tokens).
        if cache_read == 0 and cache_write == 0 and self._per_model:
            cache_read = sum(m.cache_read_tokens for m in self._per_model.values())
            cache_write = sum(m.cache_write_tokens for m in self._per_model.values())

        completeness = self._cost_completeness()
        # Nothing priced at all is unknown, never a free $0.
        cost_unavailable = (
            usage.cost_unavailable
            or completeness == "unknown"
            or (usage.total_cost <= 0.0 and not self.pricing_known())
        )
        totals = self._totals
        legacy_cost = _amount(self._legacy.total_cost)

        return UsageSummary(
            request_count=usage.request_count,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            context_tokens=usage.current_context_tokens,
            total_cost=usage.total_cost,
            cost_unavailable=cost_unavailable,
            input_total=totals.input_total,
            input_uncached=totals.input_uncached,
            cache_write_by_ttl=dict(totals.cache_write_by_ttl),
            reasoning_tokens=totals.reasoning,
            cache_hit_rate=totals.cache_hit_rate,
            cache_coverage=totals.cache_coverage,
            model_request_count=totals.model_request_count,
            known_cost=legacy_cost + totals.known_cost,
            cost_floor=legacy_cost + totals.cost_floor,
            cost_completeness=completeness,
            legacy_unverified=not self._legacy.empty,
            snapshot_status=self.snapshot_status,
            operations=copy.deepcopy(self._per_operation),
            accounting_failures=self._accounting_failures,
        )

    @staticmethod
    def _path_key(path: Path) -> Path:
        return Path(path).expanduser().resolve()

    def _refuse_snapshot(
        self, key: Path, status: str, path: Path, error: BaseException | None = None
    ) -> None:
        # Commands reload the snapshot before each run; report a state once.
        reported = self._snapshot_paths.get(key) is False and self.snapshot_status == status
        self.snapshot_status = status
        self._snapshot_paths[key] = False
        (logger.debug if reported else logger.warning)(
            "Usage snapshot %s is %s and will not be overwritten%s",
            path,
            status.replace("_", " "),
            f" ({type(error).__name__})" if error is not None else "",
        )

    def _snapshot_writable(self, path: Path) -> bool:
        key = self._path_key(path)
        writable = self._snapshot_paths.get(key)
        if writable is None:
            # A snapshot this tracker never loaded may be unreadable or newer.
            if key.exists():
                status, _state, error = self._read_snapshot(key)
                if status not in ("v2", "legacy_v1"):
                    self._refuse_snapshot(key, status, path, error)
                    return False
            writable = self._snapshot_paths[key] = True
        return writable

    @classmethod
    def _read_snapshot(cls, path: Path) -> tuple[str, _SnapshotState | None, BaseException | None]:
        """Parse a snapshot into ``(status, state, error)`` without changing any tracker."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("usage snapshot must be a JSON object")
            version = data.get("schema_version", 1)
            if isinstance(version, bool) or not isinstance(version, int) or version < 1:
                raise ValueError("invalid usage snapshot version")
        except (OSError, ValueError) as exc:
            return "unreadable", None, exc
        if version > SNAPSHOT_SCHEMA_VERSION:
            return "unsupported_version", None, None
        try:
            if version == SNAPSHOT_SCHEMA_VERSION:
                return "v2", cls._parse_v2(data), None
            return "legacy_v1", cls._parse_v1(data), None
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            return "unreadable", None, exc

    def _snapshot(self) -> dict[str, Any]:
        per_model = {}
        for model, usage in self._per_model.items():
            data = {item.name: getattr(usage, item.name) for item in fields(usage)}
            data["request_totals"] = usage.request_totals.to_dict()
            per_model[model] = data
        return {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "basis": "request",
            "completeness": {
                "cost": self._cost_completeness(),
                "legacy_unverified": not self._legacy.empty,
                "cache_coverage": self._totals.cache_coverage,
                "accounting_failures": self._accounting_failures,
            },
            "pricing": {
                "cost_map": f"{MODEL_COST_MAP_PACKAGE}/{MODEL_COST_MAP_FILENAME}",
                "cost_map_sha256": sorted(self._price_versions),
            },
            "session_usage": asdict(self.session_usage),
            "per_model": per_model,
            "totals": self._totals.to_dict(),
            "per_operation": {
                kind: totals.to_dict() for kind, totals in self._per_operation.items()
            },
            "legacy": None if self._legacy.empty else asdict(self._legacy),
            "recent_requests": list(self._recent),
        }

    def save(self, path: Path) -> None:
        """
        Save usage data to JSON file.

        Writes a v2 snapshot atomically (same-directory temporary file, then
        replace) and keeps an existing file's permissions. A snapshot this
        tracker could not read, or one from a newer version, is never replaced.

        Args:
            path: Path to save usage data
        """
        with self._lock:
            if not self._snapshot_writable(path):
                logger.debug("Keeping usage snapshot %s (%s)", path, self.snapshot_status)
                return
            write_text_atomic(Path(path), json.dumps(self._snapshot(), indent=2))

    def load(self, path: Path) -> None:
        """
        Load usage data from JSON file.

        v2 snapshots restore request-level totals. v1 snapshots load as
        ``legacy_unverified`` history: amounts are kept and never repriced, and
        their run counts never become model request counts. An unreadable
        snapshot or one from a newer version leaves this tracker unchanged,
        is reported in ``snapshot_status`` and is never overwritten by
        :meth:`save`.

        Args:
            path: Path to load usage data from
        """
        path = Path(path)
        # Read under the lock too: a file read before a concurrent commit saves
        # would otherwise replace that commit's request with older totals.
        with self._lock:
            if not path.exists():
                return
            key = self._path_key(path)
            status, state, error = self._read_snapshot(path)
            if state is None:
                self._refuse_snapshot(key, status, path, error)
                return

            self.session_usage = state.session_usage
            self._per_model = state.per_model
            self._totals = state.totals
            self._per_operation = state.per_operation
            self._legacy = state.legacy
            self._recent = deque(state.recent, maxlen=MAX_RECENT_REQUESTS)
            self._price_versions = state.price_versions
            self._accounting_failures = state.accounting_failures
            self.snapshot_status = status
            self._snapshot_paths[key] = True

    @staticmethod
    def _parse_v1(data: dict[str, Any]) -> _SnapshotState:
        session_data = data.get("session_usage") or {}
        model_data = data.get("per_model") or {}
        if not isinstance(model_data, dict):
            raise ValueError("per_model must be an object")
        session_usage = _dataclass_from(SessionUsage, session_data)
        per_model = {
            model: _dataclass_from(ModelUsage, usage_data, model=model)
            for model, usage_data in model_data.items()
        }

        # Legacy snapshots have no completeness flag. A zero recorded cost with
        # tokens cannot be assumed free just because the newly selected model
        # has pricing. Preserve historical amounts; never reprice them on load.
        for model, usage in per_model.items():
            if "cost_unavailable" not in model_data.get(model, {}):
                usage.cost_unavailable = usage.cost <= 0.0 and any(
                    (
                        usage.input_tokens,
                        usage.output_tokens,
                        usage.cache_read_tokens,
                        usage.cache_write_tokens,
                    )
                )
        usage = session_usage
        if "cost_unavailable" not in session_data:
            usage.cost_unavailable = (
                usage.total_cost <= 0.0
                and any(
                    (
                        usage.input_tokens,
                        usage.output_tokens,
                        usage.cache_read_tokens,
                        usage.cache_write_tokens,
                    )
                )
            ) or any(item.cost_unavailable for item in per_model.values())

        # Everything a v1 snapshot counted is unverified history.
        legacy = LegacyUsage(
            **{
                item.name: getattr(usage, item.name)
                for item in fields(LegacyUsage)
                if hasattr(usage, item.name)
            }
        )
        return _SnapshotState(
            session_usage=session_usage,
            per_model=per_model,
            totals=UsageAggregate(),
            per_operation={},
            legacy=legacy,
            recent=[],
            price_versions=set(),
        )

    @staticmethod
    def _parse_v2(data: dict[str, Any]) -> _SnapshotState:
        model_data = data.get("per_model") or {}
        operation_data = data.get("per_operation") or {}
        recent = data.get("recent_requests") or []
        pricing = data.get("pricing") or {}
        if not all(isinstance(value, dict) for value in (model_data, operation_data, pricing)):
            raise ValueError("snapshot sections must be objects")
        if not isinstance(recent, list):
            raise ValueError("recent_requests must be a list")
        per_model = {}
        for model, usage_data in model_data.items():
            usage = _dataclass_from(ModelUsage, usage_data, model=model)
            usage.request_totals = UsageAggregate.from_dict(usage_data.get("request_totals") or {})
            per_model[model] = usage
        versions = pricing.get("cost_map_sha256") or []
        if not isinstance(versions, list) or not all(isinstance(item, str) for item in versions):
            raise ValueError("cost_map_sha256 must be a list of digests")
        completeness = data.get("completeness") or {}
        failures = (
            completeness.get("accounting_failures", 0) if isinstance(completeness, dict) else 0
        )
        if isinstance(failures, bool) or not isinstance(failures, int) or failures < 0:
            raise ValueError("accounting_failures must be a non-negative integer")
        return _SnapshotState(
            session_usage=_dataclass_from(SessionUsage, data.get("session_usage") or {}),
            per_model=per_model,
            totals=UsageAggregate.from_dict(data.get("totals") or {}),
            per_operation={
                kind: UsageAggregate.from_dict(totals) for kind, totals in operation_data.items()
            },
            legacy=_dataclass_from(LegacyUsage, data.get("legacy") or {}),
            recent=[dict(item) for item in recent if isinstance(item, dict)][-MAX_RECENT_REQUESTS:],
            price_versions=set(versions),
            accounting_failures=failures,
        )

    def format_summary(self) -> str:
        """
        Format a human-readable usage summary.

        Returns:
            Formatted summary string with session totals, per-model and
            per-operation breakdowns. Includes the cache split (input with
            an unknown split as unclassified), TTL buckets and hit rate (with
            its request coverage) when known, and marks a partial cost as a
            known subtotal and an unknown one as unavailable (rather than
            ``$0.0000``), with the reason.
        """
        with self._lock:
            return self._format_summary()

    def _format_summary(self) -> str:
        summary = self.summary()
        lines = ["Usage Summary:", f"  Total Requests: {summary.request_count}"]
        if summary.model_request_count:
            lines.append(f"  Model Requests: {summary.model_request_count}")
        lines.append(f"  Total Input Tokens: {summary.input_tokens:,}")
        if summary.input_uncached is not None:
            note = format_unclassified_input(summary, grouped=True)
            lines.append(f"  Uncached Input Tokens: {summary.input_uncached:,}{note}")
        lines.append(f"  Total Output Tokens: {summary.output_tokens:,}")
        if summary.cache_read_tokens > 0:
            lines.append(f"  Cache Read Tokens: {summary.cache_read_tokens:,}")
        if summary.cache_write_tokens > 0:
            ttl = format_cache_write_ttl(
                summary.cache_write_by_ttl, total=summary.cache_write_tokens, grouped=True
            )
            lines.append(f"  Cache Write Tokens: {summary.cache_write_tokens:,}{ttl}")
        if summary.model_request_count:
            lines.append(f"  Cache Hit Rate: {format_cache_hit_rate(summary)}")
        lines.append(f"  Total Cost: {format_cost(summary, currency='$')}")
        reasons = cost_completeness_reasons(summary, self._per_model, model=self.model)
        if reasons:
            completeness = display_cost_completeness(summary)
            lines.append(f"  Cost Completeness: {completeness} ({'; '.join(reasons)})")
        if summary.legacy_unverified:
            lines.append(f"  Legacy History: {LEGACY_USAGE_NOTICE}")

        if self._per_model:
            lines.append("\nPer-Model Breakdown:")
            for model, usage in sorted(self._per_model.items()):
                lines.append(f"\n  {model}:")
                lines.append(f"    Requests: {usage.request_count}")
                lines.append(f"    Input: {usage.input_tokens:,} tokens")
                lines.append(f"    Output: {usage.output_tokens:,} tokens")
                if usage.cache_read_tokens > 0:
                    lines.append(f"    Cache Read: {usage.cache_read_tokens:,} tokens")
                if usage.cache_write_tokens > 0:
                    lines.append(f"    Cache Write: {usage.cache_write_tokens:,} tokens")
                rate = usage.request_totals.cache_hit_rate
                if rate is not None:
                    lines.append(f"    Cache Hit Rate: {format_percent(rate)}")
                completeness = usage.request_totals.cost_completeness
                if usage.cost_unavailable or (completeness == "unknown" and usage.cost <= 0):
                    lines.append("    Cost: unavailable")
                else:
                    partial = " (partial)" if completeness != "complete" else ""
                    lines.append(f"    Cost: ${usage.cost:.4f}{partial}")

        if summary.operations:
            lines.append("\nPer-Operation Breakdown:")
            for kind, totals in operation_items(summary.operations):
                row = format_usage_totals(totals, grouped=True, currency="$")
                lines.append(f"  {kind}: {row}")

        return "\n".join(lines)

    def reset(self) -> None:
        """Reset session usage (for new session)."""
        with self._lock:
            self.session_usage = SessionUsage()
            self._cached_costs = {}
            self._per_model = {}
            self._reset_request_state()


# Display helpers for /usage (/cost), the status line, the exit summary and
# structured usage output, so every surface reports usage the same way.

LEGACY_USAGE_NOTICE = (
    "usage recorded before request-level accounting is kept as recorded; "
    "it is not cache-aware and is never repriced"
)
_TTL_LABELS = {
    TTL_5M: "5m",
    TTL_1H: "1h",
    TTL_PROVIDER_DEFAULT: "default TTL",
    TTL_UNKNOWN: "unknown TTL",
}


def format_percent(fraction: float) -> str:
    """A share as a whole percent, rounded like the status line's context field.

    ``0.4149`` is ``"41%"``; a share above zero but below 1% is ``"<1%"``.
    """
    percent = fraction * 100
    return "<1%" if 0 < percent < 1 else f"{int(percent + 0.5)}%"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _number(value: int | None, grouped: bool) -> str:
    if value is None:
        return "unknown"
    return f"{value:,}" if grouped else str(value)


def display_cost_completeness(summary: UsageSummary) -> AggregateCostCompleteness:
    """The completeness a display reports: an unavailable cost is never complete.

    ``cost_completeness`` covers recorded costs; the summary also marks the
    cost unavailable when nothing could be priced, e.g. an unpriced active
    model before any usage.
    """
    if summary.cost_completeness == "complete" and summary.cost_unavailable:
        return "unknown"
    return summary.cost_completeness


def operation_items(operations: Mapping[str, UsageAggregate]) -> list[tuple[str, UsageAggregate]]:
    """Per-operation totals with the main conversation first, then by name."""
    return sorted(operations.items(), key=lambda item: (item[0] != _MAIN_OPERATION, item[0]))


def _operation_counts(summary: UsageSummary, name: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for totals in summary.operations.values():
        for key, count in getattr(totals, name).items():
            counts[key] = counts.get(key, 0) + count
    return counts


def format_count_breakdown(counts: Mapping[str, int]) -> str:
    """Non-zero counts, largest first, e.g. ``"2 reported · 1 missing"``."""
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return " · ".join(f"{count} {name}" for name, count in ordered if count)


def usage_quality_counts(summary: UsageSummary) -> dict[str, int]:
    """Model requests by usage quality: reported, partial, missing or invalid."""
    return _operation_counts(summary, "usage_quality")


def request_status_counts(summary: UsageSummary) -> dict[str, int]:
    """Model requests by status: completed, failed or cancelled."""
    return _operation_counts(summary, "statuses")


def cache_request_coverage(summary: UsageSummary) -> tuple[int, int]:
    """(requests whose cache details are known, all model requests)."""
    known = total = 0
    for totals in summary.operations.values():
        known += totals.cache.known_requests
        total += totals.cache.requests
    return known, total


def format_cache_hit_rate(summary: UsageSummary) -> str:
    """The hit rate with its request coverage: ``"41% (cache details known for 2 of 3 requests)"``.

    Requests without cache details, failed and cancelled ones included, count
    toward the coverage only; they are never treated as misses.
    """
    known, total = cache_request_coverage(summary)
    if not total:
        return "unknown (no model requests recorded)"
    rate = summary.cache_hit_rate
    value = "unknown" if rate is None else format_percent(rate)
    return f"{value} (cache details known for {known} of {_plural(total, 'request')})"


def format_cache_write_ttl(
    by_ttl: Mapping[str, int], *, total: int | None = None, grouped: bool = False
) -> str:
    """Cache writes by TTL bucket, e.g. ``" (5m 1000, 1h 500)"``; empty without TTL detail.

    ``total`` is the cache write count the note belongs to. Writes recorded
    without request-level accounting have no bucket; they show as legacy so
    the buckets add up to it.
    """
    if not set(by_ttl) - {TTL_PROVIDER_DEFAULT}:
        return ""
    order = [TTL_5M, TTL_1H, TTL_PROVIDER_DEFAULT, TTL_UNKNOWN]
    buckets = sorted(by_ttl, key=lambda bucket: order.index(bucket) if bucket in order else 4)
    parts = [
        f"{_TTL_LABELS.get(bucket, bucket)} {_number(by_ttl[bucket], grouped)}"
        for bucket in buckets
    ]
    legacy = (total or 0) - sum(by_ttl.values())
    if legacy > 0:
        parts.append(f"legacy {_number(legacy, grouped)}")
    return f" ({', '.join(parts)})"


def unclassified_input(totals: UsageAggregate) -> int:
    """Input tokens in ``totals`` that no uncached, cache read or cache write count covers.

    Each token class sums only the requests that reported it, so the input of
    a request whose split is unknown is in ``input_total`` alone.
    """
    if totals.input_total is None:
        return 0
    classified = sum(
        tokens or 0 for tokens in (totals.input_uncached, totals.cache_read, totals.cache_write)
    )
    return max(totals.input_total - classified, 0)


def format_unclassified_input(summary: UsageSummary, *, grouped: bool = False) -> str:
    """A note for uncached input when some input has no reported split, else empty.

    ``" (partial: 11 input tokens unclassified)"``: that input may be uncached
    or cached, so the uncached count is only what requests reported.
    """
    tokens = sum(unclassified_input(totals) for totals in summary.operations.values())
    if not tokens:
        return ""
    return f" (partial: {_number(tokens, grouped)} input tokens unclassified)"


def cost_completeness_reasons(
    summary: UsageSummary,
    per_model: Mapping[str, ModelUsage] | None = None,
    *,
    model: str | None = None,
) -> list[str]:
    """Why a displayed cost is partial or unknown; empty when it is complete.

    ``model`` names the active model for a session with nothing recorded yet.
    """
    if display_cost_completeness(summary) == "complete":
        return []
    reasons = []
    if summary.accounting_failures:
        reasons.append(f"{_plural(summary.accounting_failures, 'request')} could not be accounted")
    unpriced = sorted(name for name, usage in (per_model or {}).items() if usage.cost_unavailable)
    if unpriced:
        names = ", ".join(unpriced[:3])
        if len(unpriced) > 3:
            names += f" and {len(unpriced) - 3} more"
        reasons.append(f"no price for {names}")
    quality = usage_quality_counts(summary)
    if quality.get("missing"):
        reasons.append(f"{_plural(quality['missing'], 'request')} reported no usage")
    incomplete = quality.get("partial", 0) + quality.get("invalid", 0)
    if incomplete:
        reasons.append(f"{_plural(incomplete, 'request')} reported incomplete usage")
    if summary.cache_write_by_ttl.get(TTL_UNKNOWN):
        reasons.append("cache writes have an unknown TTL")
    if not reasons:
        if model and not summary.model_request_count and not summary.legacy_unverified:
            reasons.append(f"no price for {model}")
        else:
            reasons.append("some usage has no listed price")
    return reasons


def format_cost(summary: UsageSummary, *, currency: str = "") -> str:
    """The session cost for text output, never an unknown amount shown as free.

    A complete cost is its amount. Usage without any price leaves the cost
    unavailable, noting a known subtotal; missing or incomplete usage of
    priced requests shows the known subtotal and the least it can be.
    """
    if summary.cost_unavailable:
        if summary.total_cost > 0:
            return f"unavailable (known subtotal {currency}{summary.total_cost:.4f})"
        if summary.cost_floor > 0:
            return f"unavailable (at least {currency}{summary.cost_floor:.4f})"
        return "unavailable"
    amount = f"{currency}{summary.total_cost:.4f}"
    if display_cost_completeness(summary) == "complete":
        return amount
    floor = ""
    if summary.cost_floor > summary.known_cost:
        floor = f", at least {currency}{summary.cost_floor:.4f}"
    return f"{amount} (partial: known subtotal{floor})"


def format_usage_totals(
    totals: UsageAggregate, *, grouped: bool = False, currency: str = ""
) -> str:
    """One breakdown row: requests, the input split, output, hit rate and cost.

    Input whose split no request reported shows as unclassified rather than
    silently missing from the split.
    """
    parts = [
        ("uncached", totals.input_uncached),
        ("cache read", totals.cache_read),
        ("cache write", totals.cache_write),
    ]
    split = ""
    if any(value is not None for _, value in parts):
        unclassified = unclassified_input(totals)
        if unclassified:
            parts.append(("unclassified", unclassified))
        split = (
            " (" + ", ".join(f"{label} {_number(value, grouped)}" for label, value in parts) + ")"
        )
    rate = totals.cache_hit_rate
    completeness = totals.cost_completeness
    if completeness == "unknown":
        cost = "unavailable"
    else:
        cost = f"{currency}{totals.known_cost:.4f}" + (
            " partial" if completeness == "partial" else ""
        )
    return " · ".join(
        (
            _plural(totals.model_request_count, "request"),
            f"input {_number(totals.input_total, grouped)}{split}",
            f"output {_number(totals.output, grouped)}",
            f"cache {'unknown' if rate is None else format_percent(rate)}",
            f"cost {cost}",
        )
    )


def format_model_usage(usage: ModelUsage, *, grouped: bool = False, currency: str = "") -> str:
    """One per-model row: request-level totals, or the legacy totals of older history."""
    totals = usage.request_totals
    legacy_runs = usage.request_count - totals.model_request_count
    if totals.model_request_count:
        row = format_usage_totals(totals, grouped=grouped, currency=currency)
        if legacy_runs > 0:
            row += f" · plus {_plural(legacy_runs, 'legacy run')}"
        return row
    if usage.cost_unavailable:
        cost = "unavailable"
    else:
        cost = f"{currency}{usage.cost:.4f}"
    return " · ".join(
        (
            _plural(max(legacy_runs, 0), "legacy run"),
            f"input {_number(usage.input_tokens, grouped)}",
            f"output {_number(usage.output_tokens, grouped)}",
            f"cache read {_number(usage.cache_read_tokens, grouped)}",
            f"cache write {_number(usage.cache_write_tokens, grouped)}",
            f"cost {cost}",
        )
    )
