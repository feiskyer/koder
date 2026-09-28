"""Per-request usage normalization, cache-aware pricing, and cache hit rates.

Pure contract for docs/specs/2026-09-28-prompt-cache-design.md sections 5.2,
5.3, and 6.1-6.3. Token counts use ``None`` for unknown and ``0`` for a known
zero. Only :func:`resolve_model_pricing` and :func:`vendored_cost_map_digest`
read shared state: Koder's local LiteLLM cost map, never the network.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Any, Literal

SCHEMA_VERSION = 2

RequestStatus = Literal["completed", "failed", "cancelled"]
UsageQuality = Literal["reported", "partial", "missing", "invalid"]
CostCompleteness = Literal["complete", "partial", "unavailable"]
# Completeness of a sum of request costs: "unknown" when none of them is priced.
AggregateCostCompleteness = Literal["complete", "partial", "unknown"]

# Cache-write TTL buckets. Protocols without TTL price classes use the provider
# default bucket; writes whose bucket was not reported stay unknown and unpriced.
TTL_PROVIDER_DEFAULT = "provider_default"
TTL_5M = "5m"
TTL_1H = "1h"
TTL_UNKNOWN = "unknown"


@dataclass(frozen=True)
class RequestUsageRecord:
    """One model request in non-overlapping token classes.

    When complete, ``input_total == input_uncached + cache_read + cache_write``.
    Normalizers fill the token fields; callers add identity, status, and timing
    with :func:`dataclasses.replace`, and cost with :func:`price_request`.
    """

    schema_version: int = SCHEMA_VERSION
    local_request_id: str | None = None
    owner_session_id: str | None = None
    operation_kind: str | None = None
    public_model: str | None = None
    pricing_model: str | None = None
    transport_kind: str | None = None
    status: RequestStatus = "completed"
    input_total: int | None = None
    input_uncached: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    cache_write_by_ttl: dict[str, int] = field(default_factory=dict)
    output_total: int | None = None
    reasoning_output: int | None = None  # Subset of output_total, never added to it.
    # Reported meters outside input/output (e.g. Gemini tool-use prompt tokens).
    extra_usage: dict[str, int] = field(default_factory=dict)
    usage_quality: UsageQuality = "missing"
    cache_details_known: bool = False
    first_content_ms: float | None = None
    elapsed_ms: float | None = None
    cache_decision: str | None = None  # applied | passthrough | caller_managed
    cache_decision_reason: str | None = None
    pricing_snapshot: dict[str, Any] | None = None
    cost_estimate: Decimal | None = None  # Known subtotal; None when nothing is priced.
    cost_completeness: CostCompleteness = "unavailable"
    cost_floor: Decimal | None = None  # Least the request can cost; see price_request.


def _field(container: Any, name: str) -> Any:
    if container is None:
        return None
    if isinstance(container, Mapping):
        return container.get(name)
    return getattr(container, name, None)


_NOT_CONTAINERS = (str, bytes, int, float, list, tuple)


class _Reader:
    """Reads provider usage fields and remembers whether any value was invalid.

    ``zero_filled`` marks sources that replace absent counters with 0, such as
    Agents SDK usage objects: their zeros are unreported, not known zeros.
    """

    def __init__(self, *, zero_filled: bool = False) -> None:
        self.invalid = False
        self.zero_filled = zero_filled

    def container(self, value: Any) -> Any:
        """Return an object that can hold usage fields; a scalar there is invalid."""
        if isinstance(value, _NOT_CONTAINERS):
            self.invalid = True
            return None
        return value

    def count(self, container: Any, *names: str, absent: int | None = None) -> int | None:
        """Return the first reported counter as a non-negative int.

        ``absent`` applies only when no name is reported, which includes a zero
        from a ``zero_filled`` source. Bool, negative, fractional, non-finite,
        and non-numeric values are rejected as unknown.
        """
        value = None
        for name in names:
            value = _field(container, name)
            if value is not None:
                break
        if value is None:
            return absent
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            self.invalid = True
            return None
        if value == 0 and self.zero_filled:
            return absent
        return value


def _split_writes(
    cache_write: int | None, reported: Mapping[str, int | None], default_ttl: str | None
) -> tuple[dict[str, int], bool]:
    """Bucket known writes by TTL; also return whether the breakdown contradicted them."""
    if cache_write is None:
        return {}, False
    known = {bucket: tokens for bucket, tokens in reported.items() if tokens is not None}
    listed = sum(known.values())
    if not known:
        # Without a breakdown, use one bucket only when the protocol or request proves it.
        buckets, invalid = {default_ttl or TTL_UNKNOWN: cache_write}, False
    elif listed > cache_write or (listed < cache_write and len(known) == len(reported)):
        buckets, invalid = {TTL_UNKNOWN: cache_write}, True
    else:
        buckets, invalid = {**known, TTL_UNKNOWN: cache_write - listed}, False
    return {bucket: tokens for bucket, tokens in buckets.items() if tokens}, invalid


def _record(
    reader: _Reader,
    *,
    input_total: int | None = None,
    input_uncached: int | None = None,
    cache_read: int | None,
    cache_write: int | None,
    output_total: int | None,
    reasoning_output: int | None = None,
    ttl_reported: Mapping[str, int | None] | None = None,
    default_write_ttl: str | None = None,
    extra_usage: dict[str, int] | None = None,
) -> RequestUsageRecord:
    invalid = reader.invalid
    if input_total is None:
        # Protocols that report uncached input make the total the sum of its parts.
        if input_uncached is not None and cache_read is not None and cache_write is not None:
            input_total = input_uncached + cache_read + cache_write
    elif sum(tokens for tokens in (cache_read, cache_write) if tokens is not None) > input_total:
        # Keep the reported total, not details that contradict it; never clamp.
        invalid = True
        cache_read = cache_write = None
    elif cache_read is not None and cache_write is not None:
        input_uncached = input_total - cache_read - cache_write
    cache_write_by_ttl, ttl_invalid = _split_writes(
        cache_write, ttl_reported or {}, default_write_ttl
    )
    invalid |= ttl_invalid
    if reasoning_output is not None and output_total is not None:
        if reasoning_output > output_total:
            invalid = True
            reasoning_output = None
    core = (input_total, input_uncached, cache_read, cache_write, output_total)
    if invalid:
        quality: UsageQuality = "invalid"
    elif None not in core:
        quality = "reported"
    elif any(tokens is not None for tokens in core):
        quality = "partial"
    else:
        quality = "missing"
    return RequestUsageRecord(
        input_total=input_total,
        input_uncached=input_uncached,
        cache_read=cache_read,
        cache_write=cache_write,
        cache_write_by_ttl=cache_write_by_ttl,
        output_total=output_total,
        reasoning_output=reasoning_output,
        extra_usage=extra_usage or {},
        usage_quality=quality,
        cache_details_known=not invalid and None not in (input_total, cache_read, cache_write),
    )


def normalize_responses_usage(
    raw: Any,
    *,
    default_write_ttl: str | None = None,
    absent_write_is_zero: bool = False,
    zero_filled: bool | None = None,
) -> RequestUsageRecord:
    """Normalize one request's Responses / Agents SDK canonical usage.

    ``input_tokens`` includes cache reads and writes; ``reasoning_tokens`` is a
    subset of ``output_tokens``. The shape has no TTL breakdown and also carries
    usage the SDK converted from other providers, so writes use
    ``default_write_ttl`` only when the caller proves one price class
    (``TTL_PROVIDER_DEFAULT`` for OpenAI-native Responses). Set
    ``absent_write_is_zero`` only when the route's capability contract says
    writes are not reported or billed separately.

    Agents SDK ``Usage`` and ``RequestUsage`` replace absent counters with 0, so
    their zeros stay unknown; normalize the adapter's raw usage to keep known
    zeros. Pass ``zero_filled=True`` for other shapes the SDK filled the same
    way, such as the usage of a Chat stream it converted to Responses events.
    An SDK aggregate that is not exactly one request raises ``ValueError``:
    normalize each of its ``request_usage_entries`` instead.
    """
    from agents.usage import RequestUsage, Usage

    if isinstance(raw, Usage) and raw.requests != 1:
        raise ValueError(
            f"Agents SDK Usage covers {raw.requests} requests; "
            "normalize its request_usage_entries one by one"
        )
    if zero_filled is None:
        zero_filled = isinstance(raw, (Usage, RequestUsage))
    reader = _Reader(zero_filled=zero_filled)
    usage = reader.container(raw)
    details = reader.container(_field(usage, "input_tokens_details"))
    output_details = reader.container(_field(usage, "output_tokens_details"))
    input_total = reader.count(usage, "input_tokens")
    return _record(
        reader,
        input_total=input_total,
        cache_read=reader.count(details, "cached_tokens"),
        cache_write=reader.count(
            details,
            "cache_write_tokens",
            absent=0 if absent_write_is_zero and input_total is not None else None,
        ),
        output_total=reader.count(usage, "output_tokens"),
        reasoning_output=reader.count(output_details, "reasoning_tokens"),
        default_write_ttl=default_write_ttl,
    )


def normalize_chat_usage(
    raw: Any,
    *,
    default_write_ttl: str | None = None,
    absent_write_is_zero: bool = False,
    absent_read_is_zero: bool = False,
) -> RequestUsageRecord:
    """Normalize OpenAI-compatible Chat or LiteLLM canonical usage.

    ``prompt_tokens`` includes cache reads and writes. LiteLLM keeps Anthropic
    TTL writes in ``prompt_tokens_details.cache_creation_token_details``. Chat
    usage can carry either provider family, so writes without that breakdown use
    ``default_write_ttl`` only when the caller can prove a single price bucket.
    Set ``absent_read_is_zero`` only when the route's protocol omits zero
    cache-read counters, as Gemini does.
    """
    reader = _Reader()
    usage = reader.container(raw)
    details = reader.container(_field(usage, "prompt_tokens_details"))
    ttl_details = reader.container(_field(details, "cache_creation_token_details"))
    output_details = reader.container(_field(usage, "completion_tokens_details"))
    input_total = reader.count(usage, "prompt_tokens")
    return _record(
        reader,
        input_total=input_total,
        cache_read=reader.count(
            details,
            "cached_tokens",
            absent=0 if absent_read_is_zero and input_total is not None else None,
        ),
        cache_write=reader.count(
            details,
            "cache_write_tokens",
            "cache_creation_tokens",
            absent=0 if absent_write_is_zero and input_total is not None else None,
        ),
        output_total=reader.count(usage, "completion_tokens"),
        reasoning_output=reader.count(output_details, "reasoning_tokens"),
        ttl_reported={
            TTL_5M: reader.count(ttl_details, "ephemeral_5m_input_tokens"),
            TTL_1H: reader.count(ttl_details, "ephemeral_1h_input_tokens"),
        },
        default_write_ttl=default_write_ttl,
    )


def normalize_anthropic_usage(
    raw: Any, *, default_write_ttl: str | None = None
) -> RequestUsageRecord:
    """Normalize raw Anthropic Messages usage.

    ``input_tokens`` excludes cache reads and writes, so the total is their sum
    and stays unknown while any part is unknown. ``cache_creation`` holds the TTL
    breakdown; without it, writes use ``default_write_ttl`` only when the request
    proves a single bucket (for example, it sent only 5-minute markers).
    """
    reader = _Reader()
    usage = reader.container(raw)
    creation = reader.container(_field(usage, "cache_creation"))
    return _record(
        reader,
        input_uncached=reader.count(usage, "input_tokens"),
        cache_read=reader.count(usage, "cache_read_input_tokens"),
        cache_write=reader.count(usage, "cache_creation_input_tokens"),
        output_total=reader.count(usage, "output_tokens"),
        ttl_reported={
            TTL_5M: reader.count(creation, "ephemeral_5m_input_tokens"),
            TTL_1H: reader.count(creation, "ephemeral_1h_input_tokens"),
        },
        default_write_ttl=default_write_ttl,
    )


def normalize_gemini_usage(raw: Any) -> RequestUsageRecord:
    """Normalize a raw Gemini ``usageMetadata`` object.

    ``promptTokenCount`` includes cached content. Gemini's JSON omits zero
    counters, so once ``promptTokenCount`` is reported, absent breakdown counters
    are known zeros. Implicit caching bills no per-request writes. Thoughts are
    output: they are added to candidates unless ``totalTokenCount`` shows the
    candidates already include them. ``toolUsePromptTokenCount`` stays a separate
    meter instead of being added to the prompt.
    """
    reader = _Reader()
    usage = reader.container(raw)
    prompt = reader.count(usage, "promptTokenCount")
    zero = None if prompt is None else 0
    candidates = reader.count(usage, "candidatesTokenCount", absent=zero)
    thoughts = reader.count(usage, "thoughtsTokenCount", absent=zero)
    tool_use = reader.count(usage, "toolUsePromptTokenCount")
    total = reader.count(usage, "totalTokenCount")
    output_total = None
    if candidates is not None and thoughts is not None:
        includes_thoughts = (
            thoughts > 0 and prompt is not None and total == prompt + candidates + (tool_use or 0)
        )
        output_total = candidates if includes_thoughts else candidates + thoughts
    return _record(
        reader,
        input_total=prompt,
        cache_read=reader.count(usage, "cachedContentTokenCount", absent=zero),
        cache_write=zero,
        output_total=output_total,
        reasoning_output=thoughts,
        extra_usage={} if tool_use is None else {"tool_use_prompt_tokens": tool_use},
    )


@dataclass(frozen=True)
class TokenRates:
    """USD per token for one price tier: ``None`` is unknown, ``Decimal(0)`` is free.

    Each write rate is the full price of that token class, not a surcharge on
    ``input``. ``cache_write`` prices provider-default and 5-minute writes.
    """

    input: Decimal | None = None
    cache_read: Decimal | None = None
    cache_write: Decimal | None = None
    cache_write_1h: Decimal | None = None
    output: Decimal | None = None

    def write_rate(self, bucket: str) -> Decimal | None:
        """Return the rate of one TTL bucket; unknown buckets have none."""
        if bucket in (TTL_PROVIDER_DEFAULT, TTL_5M):
            return self.cache_write
        return self.cache_write_1h if bucket == TTL_1H else None


@dataclass(frozen=True)
class ModelPricing:
    """Rates for one pricing model.

    ``long_context`` holds ``(threshold, rates)`` tiers. A request uses the
    highest tier whose threshold its own ``input_total`` exceeds; totals are
    never accumulated across requests.
    """

    base: TokenRates
    long_context: tuple[tuple[int, TokenRates], ...] = ()
    pricing_model: str | None = None
    source: str = "config"

    def rates_for(self, input_total: int | None) -> tuple[TokenRates, int | None] | None:
        """Return one request's rates and tier threshold, or None if undecidable."""
        if not self.long_context:
            return self.base, None
        if input_total is None:
            return None
        selected: tuple[TokenRates, int | None] = (self.base, None)
        for threshold, rates in sorted(self.long_context, key=lambda tier: tier[0]):
            if input_total > threshold:
                selected = (rates, threshold)
        return selected


def price_request(record: RequestUsageRecord, pricing: ModelPricing | None) -> RequestUsageRecord:
    """Return ``record`` with its own cost estimate, cost floor, and price snapshot.

    Uncached input, cache reads, each write bucket, and output are priced at
    their own rates; reasoning is inside output. A known zero needs no rate, so
    an all-zero request costs a complete 0. An unknown count, an unknown write
    bucket, an unpriced extra meter, or a missing rate for a non-zero count
    makes the cost partial; if no non-zero count was priced either, the
    estimate is ``None`` ("unavailable"), never a free subtotal.

    ``cost_floor`` is the least the request can cost, for limits that must not
    read unknown as free: the estimate plus input tokens of an unreported class
    (the uncached/read/write split or a write's TTL bucket) at the lowest rate
    any of their possible classes carries. No provider bills a cache write
    below uncached input, so writes bound at the input rate unless a listed
    write rate is lower; an unlisted rate of another class bounds nothing.
    """
    selection = pricing.rates_for(record.input_total) if pricing is not None else None
    rates = selection[0] if selection is not None else TokenRates()
    writes = record.cache_write_by_ttl
    components = [
        (record.input_uncached, rates.input),
        (record.cache_read, rates.cache_read),
        (record.output_total, rates.output),
        *((tokens, rates.write_rate(bucket)) for bucket, tokens in writes.items()),
        *((tokens, None) for tokens in record.extra_usage.values()),
    ]
    if record.cache_write != sum(writes.values()):
        components.append((None, None))  # Writes without a consistent TTL split.
    subtotal = Decimal(0)
    priced, complete = False, True
    for tokens, rate in components:
        if tokens == 0:
            continue  # A known zero costs nothing at any rate.
        if tokens is None or rate is None:
            complete = False
        else:
            subtotal += tokens * rate
            priced = True
    # Known zeros alone say nothing about the unknown or unpriced remainder.
    completeness: CostCompleteness = (
        "complete" if complete else "partial" if priced else "unavailable"
    )
    estimate = None if completeness == "unavailable" else subtotal
    floor = estimate
    for tokens, rate in _unclassified_input(record, rates):
        if tokens and rate is not None:
            floor = (floor or Decimal(0)) + tokens * rate
    snapshot = None
    if pricing is not None:
        snapshot = {
            "source": pricing.source,
            "pricing_model": pricing.pricing_model,
            "tier_threshold": None,
            "rates": None,
        }
        if selection is not None:
            snapshot["tier_threshold"] = selection[1]
            snapshot["rates"] = {
                name: None if value is None else str(value) for name, value in asdict(rates).items()
            }
    return replace(
        record,
        pricing_model=(pricing.pricing_model if pricing else None) or record.pricing_model,
        pricing_snapshot=snapshot,
        cost_estimate=estimate,
        cost_completeness=completeness,
        cost_floor=floor,
    )


def _unclassified_input(
    record: RequestUsageRecord, rates: TokenRates
) -> list[tuple[int, Decimal | None]]:
    """Input tokens of an unreported class, each with the lowest rate it may carry."""
    # A write costs at least uncached input, or a listed write rate if lower.
    write = None
    if rates.input is not None:
        listed = (rates.input, rates.cache_write, rates.cache_write_1h)
        write = min(rate for rate in listed if rate is not None)
    unclassified = [(record.cache_write_by_ttl.get(TTL_UNKNOWN, 0), write)]
    if record.input_total is not None and record.input_uncached is None:
        # Uncached, or a read or write whose count was not reported.
        candidates = [rates.input]
        if record.cache_read is None:
            candidates.append(rates.cache_read)
        if record.cache_write is None:
            candidates.append(write)
        known = (record.cache_read or 0) + (record.cache_write or 0)
        rate = None if None in candidates else min(candidates)
        unclassified.append((record.input_total - known, rate))
    return unclassified


# LiteLLM keys a long-context tier by its input rate, e.g.
# ``input_cost_per_token_above_200k_tokens``; ``_above_128_tokens`` also occurs.
_TIER_INPUT_KEY = re.compile(r"input_cost_per_token_above_(\d+)(k?)_tokens")


def resolve_model_pricing(model: str) -> ModelPricing | None:
    """Resolve ``model`` rates from Koder's local LiteLLM cost map, without network I/O.

    Uses Koder's model-name resolution; returns None when the map has no entry.
    """
    from ..litellm_cost_map import get_litellm
    from ..utils.model_info import resolve_model_metadata_key

    registry = getattr(get_litellm(), "model_cost", None)
    key = resolve_model_metadata_key(model)
    entry = registry.get(key) if key and isinstance(registry, Mapping) else None
    if not isinstance(entry, Mapping):
        return None
    return pricing_from_cost_entry(entry, pricing_model=key, source="litellm_cost_map")


@lru_cache(maxsize=1)
def vendored_cost_map_digest() -> str | None:
    """Return the SHA-256 of Koder's packaged cost map: the price version of its rates."""
    from importlib.resources import files

    from ..litellm_cost_map import MODEL_COST_MAP_FILENAME, MODEL_COST_MAP_PACKAGE

    try:
        content = files(MODEL_COST_MAP_PACKAGE).joinpath(MODEL_COST_MAP_FILENAME).read_bytes()
    except OSError:
        return None
    return hashlib.sha256(content).hexdigest()


def pricing_from_cost_entry(
    entry: Mapping[str, Any], *, pricing_model: str | None = None, source: str = "config"
) -> ModelPricing:
    """Build rates from a LiteLLM-format price entry.

    Absent or malformed prices stay unknown and an explicit 0 is free. A
    long-context tier never borrows a base rate it does not declare. Range-style
    ``tiered_pricing`` tables are not interpreted, so such entries stay unpriced.
    """
    tiers = []
    for key in entry:
        match = _TIER_INPUT_KEY.fullmatch(key) if isinstance(key, str) else None
        if match:
            threshold = int(match[1]) * (1000 if match[2] else 1)
            tiers.append((threshold, _entry_rates(entry, f"_above_{match[1]}{match[2]}_tokens")))
    return ModelPricing(
        base=_entry_rates(entry, ""),
        long_context=tuple(sorted(tiers, key=lambda tier: tier[0])),
        pricing_model=pricing_model,
        source=source,
    )


def _entry_rates(entry: Mapping[str, Any], suffix: str) -> TokenRates:
    return TokenRates(
        input=_rate(entry.get(f"input_cost_per_token{suffix}")),
        cache_read=_rate(entry.get(f"cache_read_input_token_cost{suffix}")),
        cache_write=_rate(entry.get(f"cache_creation_input_token_cost{suffix}")),
        cache_write_1h=_rate(entry.get(f"cache_creation_input_token_cost_above_1hr{suffix}")),
        output=_rate(entry.get(f"output_cost_per_token{suffix}")),
    )


def _rate(value: Any) -> Decimal | None:
    """Return a finite, non-negative price; ``str(float)`` keeps the JSON literal exact."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        rate = Decimal(str(value))
    except InvalidOperation:
        return None
    return rate if rate.is_finite() and rate >= 0 else None


@dataclass(frozen=True)
class CacheHitRate:
    """Cache reads over input for requests whose cache details are known.

    ``requests`` counts every request, including failed, cancelled, and
    usage-less ones, so ``coverage`` shows how much traffic the rate describes.
    """

    cache_read: int = 0
    input_total: int = 0
    known_requests: int = 0
    requests: int = 0

    @property
    def rate(self) -> float | None:
        return self.cache_read / self.input_total if self.input_total else None

    @property
    def coverage(self) -> float | None:
        return self.known_requests / self.requests if self.requests else None

    def add(self, record: RequestUsageRecord) -> CacheHitRate:
        """Return these totals with one more request counted."""
        if not record.cache_details_known:
            return replace(self, requests=self.requests + 1)
        return CacheHitRate(
            cache_read=self.cache_read + (record.cache_read or 0),
            input_total=self.input_total + (record.input_total or 0),
            known_requests=self.known_requests + 1,
            requests=self.requests + 1,
        )


def cache_hit_rate(records: Iterable[RequestUsageRecord]) -> CacheHitRate:
    """Summarize ``sum(cache_read) / sum(input_total)`` with its request coverage."""
    stats = CacheHitRate()
    for record in records:
        stats = stats.add(record)
    return stats


def aggregate_cost_completeness(counts: Mapping[str, int]) -> AggregateCostCompleteness:
    """Combine per-request cost completeness counts into the completeness of their sum.

    Nothing recorded is a complete zero; any partial or unavailable cost makes
    the sum partial, unless no request was priced at all.
    """
    complete, partial, unavailable = (
        counts.get(name, 0) for name in ("complete", "partial", "unavailable")
    )
    if not partial and not unavailable:
        return "complete"
    if not complete and not partial:
        return "unknown"
    return "partial"


def request_record_to_dict(record: RequestUsageRecord) -> dict[str, Any]:
    """Return a JSON-safe diagnostic copy of ``record``: usage scalars and identity only."""
    data = asdict(record)
    for name in ("cost_estimate", "cost_floor"):
        amount = getattr(record, name)
        data[name] = None if amount is None else str(amount)
    return data
