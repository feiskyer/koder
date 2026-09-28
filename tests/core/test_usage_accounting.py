"""Pure per-request usage, pricing, and hit-rate contract (prompt-cache design 5.2-6.3)."""

import json
from dataclasses import asdict, replace
from decimal import Decimal

import pytest
from agents.usage import Usage
from openai.types.responses import ResponseUsage
from openai.types.responses.response_usage import InputTokensDetails

from koder_agent.core.usage_accounting import (
    TTL_1H,
    TTL_5M,
    TTL_PROVIDER_DEFAULT,
    TTL_UNKNOWN,
    CacheHitRate,
    ModelPricing,
    RequestUsageRecord,
    TokenRates,
    cache_hit_rate,
    normalize_anthropic_usage,
    normalize_chat_usage,
    normalize_gemini_usage,
    normalize_responses_usage,
    price_request,
    pricing_from_cost_entry,
    resolve_model_pricing,
)
from koder_agent.litellm_cost_map import get_litellm

M = Decimal(1_000_000)

# Design 6.2 fixture prices per million tokens; not supplier quotes.
FIXTURE_RATES = TokenRates(
    input=Decimal("2") / M,
    cache_read=Decimal("0.2") / M,
    cache_write=Decimal("2.5") / M,
    cache_write_1h=Decimal("4") / M,
    output=Decimal("8") / M,
)
FIXTURE_PRICING = ModelPricing(base=FIXTURE_RATES, pricing_model="fixture-model", source="fixture")

RESPONSES_EXAMPLE = {
    "input_tokens": 10_000,
    "input_tokens_details": {"cached_tokens": 8_000, "cache_write_tokens": 1_500},
    "output_tokens": 1_000,
    "output_tokens_details": {"reasoning_tokens": 300},
    "total_tokens": 11_000,
}
CHAT_EXAMPLE = {
    "prompt_tokens": 10_000,
    "prompt_tokens_details": {"cached_tokens": 8_000, "cache_write_tokens": 1_500},
    "completion_tokens": 1_000,
    "completion_tokens_details": {"reasoning_tokens": 300},
}
ANTHROPIC_EXAMPLE = {
    "input_tokens": 500,
    "cache_read_input_tokens": 8_000,
    "cache_creation_input_tokens": 1_500,
    "cache_creation": {"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 500},
    "output_tokens": 1_000,
}
ANTHROPIC_NO_TTL = {
    key: value for key, value in ANTHROPIC_EXAMPLE.items() if key != "cache_creation"
}


def _usage(record: RequestUsageRecord) -> tuple:
    return (
        record.input_total,
        record.input_uncached,
        record.cache_read,
        record.cache_write,
        record.cache_write_by_ttl,
        record.output_total,
    )


def _openai_native(raw) -> RequestUsageRecord:
    """Normalize OpenAI-native Responses usage, whose writes have one price class."""
    return normalize_responses_usage(raw, default_write_ttl=TTL_PROVIDER_DEFAULT)


def _sdk_usage(input_tokens: int, *, cached: int = 0, written: int = 0, output: int = 1_000):
    """One request's usage as the installed Agents SDK builds it from LiteLLM usage."""
    return Usage(
        requests=1,
        input_tokens=input_tokens,
        output_tokens=output,
        total_tokens=input_tokens + output,
        input_tokens_details=InputTokensDetails(cached_tokens=cached, cache_write_tokens=written),
    )


@pytest.mark.parametrize(
    "normalize",
    [
        lambda: _openai_native(RESPONSES_EXAMPLE),
        lambda: _openai_native(ResponseUsage.model_validate(RESPONSES_EXAMPLE)),
        lambda: normalize_chat_usage(CHAT_EXAMPLE, default_write_ttl=TTL_PROVIDER_DEFAULT),
    ],
    ids=["responses-dict", "responses-openai-object", "chat-canonical"],
)
def test_openai_canonical_example_costs_exactly_0_01435(normalize):
    record = normalize()

    assert _usage(record) == (10_000, 500, 8_000, 1_500, {TTL_PROVIDER_DEFAULT: 1_500}, 1_000)
    assert record.reasoning_output == 300  # Inside output_total, not added to it.
    assert record.usage_quality == "reported"
    assert record.cache_details_known is True
    priced = price_request(record, FIXTURE_PRICING)
    # Writes cost 2.5 per million in full, not input 2 plus a 2.5 surcharge.
    assert priced.cost_estimate == Decimal("0.01435")
    assert priced.cost_completeness == "complete"


def test_anthropic_mixed_ttl_example_costs_exactly_0_01510():
    record = normalize_anthropic_usage(ANTHROPIC_EXAMPLE)

    assert _usage(record) == (10_000, 500, 8_000, 1_500, {TTL_5M: 1_000, TTL_1H: 500}, 1_000)
    assert record.usage_quality == "reported"
    priced = price_request(record, FIXTURE_PRICING)
    assert priced.cost_estimate == Decimal("0.01510")
    assert priced.cost_completeness == "complete"


def test_litellm_canonical_anthropic_usage_keeps_total_input_and_ttl_buckets():
    get_litellm()
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    canonical = AnthropicConfig().calculate_usage(ANTHROPIC_EXAMPLE, None)
    record = normalize_chat_usage(canonical)

    # The total is not the 500 uncached tokens Anthropic reports as input_tokens.
    assert _usage(record) == _usage(normalize_anthropic_usage(ANTHROPIC_EXAMPLE))
    assert price_request(record, FIXTURE_PRICING).cost_estimate == Decimal("0.01510")


def test_responses_writes_stay_unknown_unless_the_caller_proves_one_price_class():
    record = normalize_responses_usage(RESPONSES_EXAMPLE)

    assert record.cache_write_by_ttl == {TTL_UNKNOWN: 1_500}
    assert record.usage_quality == "reported"
    priced = price_request(record, FIXTURE_PRICING)
    assert (priced.cost_estimate, priced.cost_completeness) == (Decimal("0.0106"), "partial")


def test_sdk_converted_anthropic_usage_does_not_price_every_write_at_one_ttl():
    get_litellm()
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    canonical = AnthropicConfig().calculate_usage(ANTHROPIC_EXAMPLE, None)
    details = canonical.prompt_tokens_details
    # LitellmModel keeps the read and write totals but drops the TTL split.
    sdk_usage = _sdk_usage(
        canonical.prompt_tokens,
        cached=details.cached_tokens,
        written=details.cache_write_tokens,
        output=canonical.completion_tokens,
    )

    record = normalize_responses_usage(sdk_usage)

    assert _usage(record) == (10_000, 500, 8_000, 1_500, {TTL_UNKNOWN: 1_500}, 1_000)
    priced = price_request(record, FIXTURE_PRICING)
    # All writes at the 5m rate would claim a complete 0.01435; the raw usage costs 0.01510.
    assert (priced.cost_estimate, priced.cost_completeness) == (Decimal("0.0106"), "partial")


def test_chat_usage_reads_litellm_cache_creation_alias():
    record = normalize_chat_usage(
        {
            "prompt_tokens": 2_000,
            "prompt_tokens_details": {"cached_tokens": 0, "cache_creation_tokens": 1_500},
        }
    )

    assert record.cache_write == 1_500
    assert record.input_uncached == 500


@pytest.mark.parametrize(
    ("candidates", "thoughts_in_candidates"),
    [(700, False), (1_000, True)],
    ids=["thoughts-separate", "thoughts-in-candidates"],
)
def test_gemini_prompt_includes_cache_and_thoughts_count_once_as_output(
    candidates, thoughts_in_candidates
):
    record = normalize_gemini_usage(
        {
            "promptTokenCount": 10_000,
            "cachedContentTokenCount": 8_000,
            "candidatesTokenCount": candidates,
            "thoughtsTokenCount": 300,
            "totalTokenCount": 11_000,
        }
    )

    assert _usage(record) == (10_000, 2_000, 8_000, 0, {}, 1_000)
    assert record.reasoning_output == 300
    assert record.usage_quality == "reported"
    assert price_request(record, FIXTURE_PRICING).cost_estimate == Decimal("0.0136")


def test_gemini_omitted_counters_are_zero_only_when_prompt_is_reported():
    reported = normalize_gemini_usage(
        {"promptTokenCount": 1_200, "candidatesTokenCount": 80, "totalTokenCount": 1_280}
    )
    unanchored = normalize_gemini_usage({"candidatesTokenCount": 80})

    assert _usage(reported) == (1_200, 1_200, 0, 0, {}, 80)
    assert reported.cache_details_known is True
    assert unanchored.cache_read is None
    assert unanchored.output_total is None  # Thoughts may exist but were not reported.
    assert unanchored.cache_details_known is False


def test_gemini_tool_use_prompt_tokens_stay_a_separate_unpriced_meter():
    record = normalize_gemini_usage(
        {
            "promptTokenCount": 1_000,
            "toolUsePromptTokenCount": 400,
            "candidatesTokenCount": 100,
            "totalTokenCount": 1_500,
        }
    )

    assert record.input_total == 1_000
    assert record.output_total == 100
    assert record.extra_usage == {"tool_use_prompt_tokens": 400}
    priced = price_request(record, FIXTURE_PRICING)
    assert priced.cost_estimate == Decimal("0.0028")
    assert priced.cost_completeness == "partial"


@pytest.mark.parametrize(
    "record",
    [
        normalize_responses_usage(
            {
                "input_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": 0,
            }
        ),
        normalize_anthropic_usage(
            {
                "input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "output_tokens": 0,
            }
        ),
    ],
    ids=["responses", "anthropic"],
)
def test_explicit_zero_usage_is_known_and_costs_zero_without_prices(record):
    assert _usage(record) == (0, 0, 0, 0, {}, 0)
    assert record.usage_quality == "reported"
    assert record.cache_details_known is True
    for pricing in (None, FIXTURE_PRICING):
        priced = price_request(record, pricing)
        assert priced.cost_estimate == Decimal(0)
        assert priced.cost_completeness == "complete"


@pytest.mark.parametrize(
    "record",
    [
        normalize_responses_usage(None),
        normalize_responses_usage({}, absent_write_is_zero=True),
        normalize_chat_usage({}),
        normalize_anthropic_usage(None),
        normalize_gemini_usage({}),
    ],
    ids=["responses-none", "responses-empty", "chat", "anthropic", "gemini"],
)
def test_missing_usage_stays_unknown_and_is_never_free(record):
    assert _usage(record) == (None, None, None, None, {}, None)
    assert record.usage_quality == "missing"
    assert record.cache_details_known is False
    priced = price_request(record, FIXTURE_PRICING)
    assert priced.cost_estimate is None
    assert priced.cost_completeness == "unavailable"


def test_sdk_stand_in_for_omitted_usage_is_missing_not_a_known_free_request():
    # LitellmModel returns Usage(requests=1) when the provider reports no usage.
    record = normalize_responses_usage(Usage(requests=1))

    assert _usage(record) == (None, None, None, None, {}, None)
    assert record.usage_quality == "missing"
    assert record.cache_details_known is False
    priced = price_request(record, FIXTURE_PRICING)
    assert (priced.cost_estimate, priced.cost_completeness) == (None, "unavailable")
    assert cache_hit_rate([record]).coverage == 0.0


def test_sdk_usage_keeps_reported_reads_and_writes_but_not_filled_zeros():
    full = _openai_native(_sdk_usage(10_000, cached=8_000, written=1_500))
    no_reads = _openai_native(_sdk_usage(10_000, written=1_500))

    assert _usage(full) == (10_000, 500, 8_000, 1_500, {TTL_PROVIDER_DEFAULT: 1_500}, 1_000)
    assert (full.usage_quality, full.cache_details_known) == ("reported", True)
    assert price_request(full, FIXTURE_PRICING).cost_estimate == Decimal("0.01435")
    # The SDK stores 0 for an absent cached_tokens, so that zero proves nothing.
    assert (no_reads.cache_read, no_reads.input_uncached, no_reads.usage_quality) == (
        None,
        None,
        "partial",
    )
    assert no_reads.cache_details_known is False


@pytest.mark.parametrize("value", [True, -1, 1.5, float("nan"), float("inf"), "8000"])
def test_invalid_counters_are_rejected_instead_of_coerced(value):
    raw = {
        **RESPONSES_EXAMPLE,
        "input_tokens_details": {"cached_tokens": value, "cache_write_tokens": 1_500},
    }

    record = _openai_native(raw)

    assert record.usage_quality == "invalid"
    assert (record.input_total, record.cache_read, record.input_uncached) == (10_000, None, None)
    assert record.cache_details_known is False
    priced = price_request(record, FIXTURE_PRICING)
    assert priced.cost_estimate == Decimal("0.01175")  # Writes and output only.
    assert priced.cost_completeness == "partial"


def test_integral_float_counters_are_accepted_as_ints():
    raw = {**RESPONSES_EXAMPLE, "input_tokens": 10_000.0}

    record = normalize_responses_usage(raw)

    assert record.usage_quality == "reported"
    assert record.input_total == 10_000 and type(record.input_total) is int


def test_malformed_detail_object_is_invalid():
    record = normalize_responses_usage({**RESPONSES_EXAMPLE, "input_tokens_details": "8000"})

    assert record.usage_quality == "invalid"
    assert (record.cache_read, record.cache_write) == (None, None)


def test_contradictory_cache_details_keep_safe_totals_without_clamping():
    raw = {
        **RESPONSES_EXAMPLE,
        "input_tokens_details": {"cached_tokens": 9_000, "cache_write_tokens": 2_000},
    }

    record = normalize_responses_usage(raw)

    assert record.usage_quality == "invalid"
    assert _usage(record) == (10_000, None, None, None, {}, 1_000)
    assert record.cache_details_known is False
    priced = price_request(record, FIXTURE_PRICING)
    assert priced.cost_estimate == Decimal("0.008")
    assert priced.cost_completeness == "partial"


def test_reasoning_above_output_is_an_invalid_detail():
    raw = {**RESPONSES_EXAMPLE, "output_tokens": 100}

    record = normalize_responses_usage(raw)

    assert record.usage_quality == "invalid"
    assert (record.output_total, record.reasoning_output) == (100, None)


def test_absent_cache_write_is_unknown_unless_the_capability_says_zero():
    raw = {
        "input_tokens": 10_000,
        "input_tokens_details": {"cached_tokens": 8_000},
        "output_tokens": 1_000,
    }

    unknown = normalize_responses_usage(raw)
    declared_zero = normalize_responses_usage(raw, absent_write_is_zero=True)

    assert (unknown.cache_write, unknown.input_uncached, unknown.usage_quality) == (
        None,
        None,
        "partial",
    )
    assert unknown.cache_details_known is False
    assert price_request(unknown, FIXTURE_PRICING).cost_completeness == "partial"
    assert (declared_zero.cache_write, declared_zero.input_uncached) == (0, 2_000)
    priced = price_request(declared_zero, FIXTURE_PRICING)
    assert (priced.cost_estimate, priced.cost_completeness) == (Decimal("0.0136"), "complete")


def test_missing_rate_only_matters_for_nonzero_tokens():
    pricing = ModelPricing(base=replace(FIXTURE_RATES, cache_write=None, cache_write_1h=None))
    no_writes = _openai_native(
        {
            **RESPONSES_EXAMPLE,
            "input_tokens_details": {"cached_tokens": 8_000, "cache_write_tokens": 0},
        }
    )

    free_of_writes = price_request(no_writes, pricing)
    with_writes = price_request(_openai_native(RESPONSES_EXAMPLE), pricing)

    assert (free_of_writes.cost_estimate, free_of_writes.cost_completeness) == (
        Decimal("0.0136"),
        "complete",
    )
    assert (with_writes.cost_estimate, with_writes.cost_completeness) == (
        Decimal("0.0106"),
        "partial",
    )


def test_explicit_zero_rate_is_free_but_missing_rate_is_partial():
    record = _openai_native(RESPONSES_EXAMPLE)

    free = price_request(record, ModelPricing(base=replace(FIXTURE_RATES, output=Decimal(0))))
    unknown = price_request(record, ModelPricing(base=replace(FIXTURE_RATES, output=None)))

    assert (free.cost_estimate, free.cost_completeness) == (Decimal("0.00635"), "complete")
    assert (unknown.cost_estimate, unknown.cost_completeness) == (Decimal("0.00635"), "partial")


def test_unpriced_request_is_unavailable_not_free():
    priced = price_request(normalize_responses_usage(RESPONSES_EXAMPLE), None)

    assert priced.cost_estimate is None
    assert priced.cost_completeness == "unavailable"
    assert priced.pricing_snapshot is None


def test_writes_without_ttl_breakdown_stay_in_an_unknown_bucket():
    record = normalize_anthropic_usage(ANTHROPIC_NO_TTL)

    assert record.cache_write_by_ttl == {TTL_UNKNOWN: 1_500}
    assert record.usage_quality == "reported"
    assert record.cache_details_known is True
    priced = price_request(record, FIXTURE_PRICING)
    assert (priced.cost_estimate, priced.cost_completeness) == (Decimal("0.0106"), "partial")


def test_single_bucket_proven_by_the_request_prices_unbroken_writes():
    record = normalize_anthropic_usage(ANTHROPIC_NO_TTL, default_write_ttl=TTL_5M)

    assert record.cache_write_by_ttl == {TTL_5M: 1_500}
    priced = price_request(record, FIXTURE_PRICING)
    assert (priced.cost_estimate, priced.cost_completeness) == (Decimal("0.01435"), "complete")


def test_partial_ttl_breakdown_keeps_the_unreported_remainder_unknown():
    record = normalize_anthropic_usage(
        {**ANTHROPIC_EXAMPLE, "cache_creation": {"ephemeral_5m_input_tokens": 1_000}}
    )

    assert record.cache_write_by_ttl == {TTL_5M: 1_000, TTL_UNKNOWN: 500}
    assert record.usage_quality == "reported"
    priced = price_request(record, FIXTURE_PRICING)
    assert (priced.cost_estimate, priced.cost_completeness) == (Decimal("0.0131"), "partial")


@pytest.mark.parametrize(
    "breakdown",
    [
        {"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 1_000},
        {"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 0},
    ],
    ids=["exceeds-total", "short-of-total"],
)
def test_contradictory_ttl_breakdown_is_invalid_and_keeps_the_write_total(breakdown):
    record = normalize_anthropic_usage({**ANTHROPIC_EXAMPLE, "cache_creation": breakdown})

    assert record.usage_quality == "invalid"
    assert (record.input_total, record.cache_write) == (10_000, 1_500)
    assert record.cache_write_by_ttl == {TTL_UNKNOWN: 1_500}
    assert record.cache_details_known is False
    assert price_request(record, FIXTURE_PRICING).cost_completeness == "partial"


def test_one_hour_writes_need_their_own_rate():
    pricing = ModelPricing(base=replace(FIXTURE_RATES, cache_write_1h=None))

    priced = price_request(normalize_anthropic_usage(ANTHROPIC_EXAMPLE), pricing)

    # The 1h bucket is not priced at a multiple of the 5m rate.
    assert (priced.cost_estimate, priced.cost_completeness) == (Decimal("0.0131"), "partial")


TIERED_PRICING = ModelPricing(
    base=TokenRates(input=Decimal(3) / M, cache_read=Decimal("0.3") / M, output=Decimal(15) / M),
    long_context=(
        (
            200_000,
            TokenRates(
                input=Decimal(6) / M, cache_read=Decimal("0.6") / M, output=Decimal("22.5") / M
            ),
        ),
    ),
)


def _uncached_request(input_tokens: int) -> RequestUsageRecord:
    return normalize_responses_usage(
        {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 1_000,
        }
    )


def test_long_context_tier_is_selected_by_each_request_not_the_session_total():
    two_requests = [price_request(_uncached_request(120_000), TIERED_PRICING) for _ in range(2)]
    one_large = price_request(_uncached_request(240_000), TIERED_PRICING)
    at_threshold = price_request(_uncached_request(200_000), TIERED_PRICING)

    assert sum(record.cost_estimate for record in two_requests) == Decimal("0.75")
    assert [record.pricing_snapshot["tier_threshold"] for record in two_requests] == [None, None]
    assert one_large.cost_estimate == Decimal("1.4625")
    assert one_large.pricing_snapshot["tier_threshold"] == 200_000
    assert at_threshold.cost_estimate == Decimal("0.615")


def test_unknown_input_total_cannot_select_a_long_context_tier():
    record = normalize_anthropic_usage({"input_tokens": 500, "output_tokens": 1_000})

    tiered = price_request(record, TIERED_PRICING)
    flat = price_request(record, FIXTURE_PRICING)

    assert record.input_total is None
    assert (tiered.cost_estimate, tiered.cost_completeness) == (None, "unavailable")
    assert tiered.pricing_snapshot["rates"] is None
    assert (flat.cost_estimate, flat.cost_completeness) == (Decimal("0.009"), "partial")


def test_sdk_aggregate_is_rejected_so_each_request_selects_its_own_tier():
    run_usage = Usage()
    for _ in range(2):
        run_usage.add(_sdk_usage(120_000))

    for aggregate in (run_usage, Usage()):
        with pytest.raises(ValueError, match="request_usage_entries"):
            normalize_responses_usage(aggregate)
    per_request = [
        price_request(normalize_responses_usage(entry), TIERED_PRICING)
        for entry in run_usage.request_usage_entries
    ]
    one_large = price_request(normalize_responses_usage(_sdk_usage(240_000)), TIERED_PRICING)

    assert (run_usage.requests, run_usage.input_tokens) == (2, 240_000)
    assert [record.pricing_snapshot["tier_threshold"] for record in per_request] == [None, None]
    assert one_large.pricing_snapshot["tier_threshold"] == 200_000


@pytest.mark.parametrize(
    ("record", "pricing"),
    [
        (_uncached_request(5_000), None),
        (normalize_gemini_usage({"promptTokenCount": 1_200, "candidatesTokenCount": 80}), None),
        (
            normalize_anthropic_usage(
                {**ANTHROPIC_NO_TTL, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
            ),
            ModelPricing(base=TokenRates()),
        ),
        (
            normalize_chat_usage(
                {
                    "prompt_tokens": 3_000,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens": 100,
                }
            ),
            pricing_from_cost_entry(
                {"tiered_pricing": [{"range": [0, 256_000.0], "input_cost_per_token": 5e-08}]}
            ),
        ),
        (
            normalize_anthropic_usage(
                {"input_tokens": 500, "cache_read_input_tokens": 0, "output_tokens": 1_000}
            ),
            TIERED_PRICING,
        ),
    ],
    ids=["no-pricing", "unpriced-gemini", "all-rates-unknown", "range-table-only", "no-tier"],
)
def test_known_zero_counts_do_not_make_an_unpriced_request_free(record, pricing):
    priced = price_request(record, pricing)

    # A zero-count class needs no rate, but it cannot turn an unknown cost into $0.
    assert (priced.cost_estimate, priced.cost_completeness) == (None, "unavailable")


def test_price_request_keeps_request_state_and_records_a_price_snapshot():
    record = replace(_openai_native(RESPONSES_EXAMPLE), status="failed", local_request_id="req-1")

    priced = price_request(record, FIXTURE_PRICING)

    assert (priced.status, priced.local_request_id) == ("failed", "req-1")
    assert priced.cost_estimate == Decimal("0.01435")
    assert priced.pricing_model == "fixture-model"
    snapshot = json.loads(json.dumps(priced.pricing_snapshot))
    assert (snapshot["source"], snapshot["pricing_model"], snapshot["tier_threshold"]) == (
        "fixture",
        "fixture-model",
        None,
    )
    assert {name: Decimal(text) for name, text in snapshot["rates"].items()} == asdict(
        FIXTURE_RATES
    )


def test_record_defaults_to_schema_v2_with_unknown_usage_and_cost():
    record = RequestUsageRecord()

    assert record.schema_version == 2
    assert record.status == "completed"
    assert record.usage_quality == "missing"
    assert (record.cost_estimate, record.cost_completeness) == (None, "unavailable")


def test_cost_entry_rates_are_exact_and_tiers_do_not_borrow_base_rates():
    pricing = pricing_from_cost_entry(
        {
            "input_cost_per_token": 3e-06,
            "output_cost_per_token": 1.5e-05,
            "cache_read_input_token_cost": 3e-07,
            "cache_creation_input_token_cost": 3.75e-06,
            "cache_creation_input_token_cost_above_1hr": 6e-06,
            "input_cost_per_token_above_200k_tokens": 6e-06,
            "output_cost_per_token_above_200k_tokens": 2.25e-05,
            "cache_read_input_token_cost_above_200k_tokens": 6e-07,
            "cache_creation_input_token_cost_above_200k_tokens": 7.5e-06,
        },
        pricing_model="synthetic",
    )

    assert pricing.base == TokenRates(
        input=Decimal("0.000003"),
        cache_read=Decimal("0.0000003"),
        cache_write=Decimal("0.00000375"),
        cache_write_1h=Decimal("0.000006"),
        output=Decimal("0.000015"),
    )
    assert pricing.long_context == (
        (
            200_000,
            TokenRates(
                input=Decimal("0.000006"),
                cache_read=Decimal("0.0000006"),
                cache_write=Decimal("0.0000075"),
                cache_write_1h=None,  # Not declared for the tier.
                output=Decimal("0.0000225"),
            ),
        ),
    )


def test_cost_entry_keeps_explicit_zero_and_rejects_malformed_prices():
    pricing = pricing_from_cost_entry(
        {
            "input_cost_per_token": 0,
            "output_cost_per_token": None,
            "cache_read_input_token_cost": -1e-07,
            "cache_creation_input_token_cost": "nan",
            "cache_creation_input_token_cost_above_1hr": True,
            "input_cost_per_token_above_128_tokens": "2e-06",
        }
    )

    assert pricing.base == TokenRates(input=Decimal(0))
    assert pricing.long_context == ((128, TokenRates(input=Decimal("0.000002"))),)


def test_resolve_model_pricing_reads_the_local_litellm_cost_map(monkeypatch):
    model_cost = get_litellm().model_cost
    monkeypatch.setitem(
        model_cost,
        "koder-test/priced-model",
        {"input_cost_per_token": 2e-06, "output_cost_per_token": 0},
    )

    synthetic = resolve_model_pricing("koder-test/priced-model")
    vendored = resolve_model_pricing("gpt-4o")

    assert (synthetic.pricing_model, synthetic.source) == (
        "koder-test/priced-model",
        "litellm_cost_map",
    )
    assert (synthetic.base.input, synthetic.base.output) == (Decimal("0.000002"), Decimal(0))
    assert vendored.pricing_model == "gpt-4o"
    assert vendored.base.input == Decimal(str(model_cost["gpt-4o"]["input_cost_per_token"]))


def test_resolve_model_pricing_returns_none_without_a_cost_entry(monkeypatch):
    monkeypatch.setattr(
        "koder_agent.utils.model_info.resolve_model_metadata_key", lambda model: None
    )

    assert resolve_model_pricing("unpriced-gateway-model") is None


def test_cache_hit_rate_uses_known_details_and_reports_coverage():
    known_hit = normalize_responses_usage(RESPONSES_EXAMPLE)
    known_miss = _uncached_request(5_000)
    cancelled = replace(
        normalize_anthropic_usage(
            {
                "input_tokens": 1_000,
                "cache_read_input_tokens": 1_000,
                "cache_creation_input_tokens": 0,
                "output_tokens": 0,
            }
        ),
        status="cancelled",
    )
    no_details = normalize_chat_usage({"prompt_tokens": 7_000, "completion_tokens": 10})
    failed = replace(RequestUsageRecord(), status="failed")

    stats = cache_hit_rate([known_hit, known_miss, cancelled, no_details, failed])

    assert (stats.cache_read, stats.input_total, stats.known_requests, stats.requests) == (
        9_000,
        17_000,
        3,
        5,
    )
    assert stats.rate == 9_000 / 17_000
    assert stats.coverage == 3 / 5


def test_cache_hit_rate_accumulates_incrementally_and_handles_empty_input():
    known_hit = normalize_responses_usage(RESPONSES_EXAMPLE)
    missing = RequestUsageRecord()

    assert CacheHitRate().add(known_hit).add(missing) == cache_hit_rate([known_hit, missing])
    empty = cache_hit_rate([])
    assert (empty.rate, empty.coverage) == (None, None)
    zero_input = cache_hit_rate([_uncached_request(0)])
    assert (zero_input.rate, zero_input.coverage) == (None, 1.0)
