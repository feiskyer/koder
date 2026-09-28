"""Display helpers and format_summary for request-level usage (design 6.3, 6.4, 8)."""

from dataclasses import replace

import pytest

from koder_agent.core.usage_accounting import (
    RequestUsageRecord,
    normalize_anthropic_usage,
    normalize_chat_usage,
)
from koder_agent.core.usage_tracker import (
    LEGACY_USAGE_NOTICE,
    ModelUsage,
    UsageAggregate,
    UsageSummary,
    UsageTracker,
    cost_completeness_reasons,
    display_cost_completeness,
    format_cache_hit_rate,
    format_cost,
    format_percent,
    unclassified_input,
)

FIXTURE = "openai/koder-fixture"


class _Tracker(UsageTracker):
    """A real tracker whose active model does not depend on configuration."""

    def __init__(self, model=FIXTURE):
        super().__init__()
        self._active_model = model

    @property
    def model(self):
        return self._active_model


def _chat(tracker, total, read, *, write=0, output=321, model=FIXTURE, kind="main"):
    details = {"cached_tokens": read}
    if write is not None:
        details["cache_write_tokens"] = write
    usage = normalize_chat_usage(
        {"prompt_tokens": total, "completion_tokens": output, "prompt_tokens_details": details}
    )
    tracker.record_request(
        replace(usage, public_model=model, transport_kind="litellm_chat", operation_kind=kind)
    )


def _anthropic_mixed_ttl(tracker, *, kind="main"):
    """Record Anthropic usage writing 1,500 tokens: 1,000 with a 5m TTL and 500 with 1h."""
    usage = normalize_anthropic_usage(
        {
            "input_tokens": 500,
            "cache_read_input_tokens": 8_000,
            "cache_creation_input_tokens": 1_500,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 1_000,
                "ephemeral_1h_input_tokens": 500,
            },
            "output_tokens": 1_000,
        }
    )
    tracker.record_request(
        replace(usage, public_model="anthropic/claude-sonnet-4-5", operation_kind=kind)
    )


@pytest.mark.parametrize(
    ("fraction", "label"),
    [(0.0, "0%"), (0.004, "<1%"), (0.01, "1%"), (0.125, "13%"), (0.995, "100%"), (1.0, "100%")],
)
def test_format_percent_rounds_like_the_context_field(fraction, label):
    assert format_percent(fraction) == label


def test_hit_rate_coverage_counts_requests_without_cache_details():
    tracker = _Tracker()
    assert format_cache_hit_rate(tracker.summary()) == "unknown (no model requests recorded)"
    _chat(tracker, 1234, 1000, write=None)
    assert format_cache_hit_rate(tracker.summary()) == (
        "unknown (cache details known for 0 of 1 request)"
    )
    _chat(tracker, 1234, 1024)
    tracker.record_request(RequestUsageRecord(public_model=FIXTURE, status="failed"))
    assert format_cache_hit_rate(tracker.summary()) == (
        "83% (cache details known for 1 of 3 requests)"
    )


def test_format_summary_reports_the_cache_split_rate_and_operations():
    tracker = _Tracker()
    _chat(tracker, 1234, 0)
    _chat(tracker, 1234, 1024)
    text = tracker.format_summary()
    for expected in (
        "  Model Requests: 2",
        "  Total Input Tokens: 2,468",
        "  Uncached Input Tokens: 1,444",
        "  Cache Read Tokens: 1,024",
        "  Cache Hit Rate: 41% (cache details known for 2 of 2 requests)",
        "  Total Cost: unavailable",
        "  Cost Completeness: unknown (no price for openai/koder-fixture)",
        "    Cache Hit Rate: 41%",
        "Per-Operation Breakdown:",
        "  main: 2 requests · input 2,468 (uncached 1,444, cache read 1,024, cache write 0) "
        "· output 642 · cache 41% · cost unavailable",
    ):
        assert expected in text.splitlines()
    assert "$0.0000" not in text


def test_format_summary_labels_a_partial_cost_and_ttl_buckets():
    tracker = _Tracker("gpt-4.1")
    _chat(tracker, 100_000, 41_000, output=1_000, model="gpt-4.1")
    _chat(tracker, 100_000, 41_000, write=None, output=1_000, model="gpt-4.1")
    _anthropic_mixed_ttl(tracker, kind="subagent")
    summary = tracker.summary()
    text = tracker.format_summary()
    lines = text.splitlines()

    # The request without a write counter has no split: its input is unclassified.
    assert "  Uncached Input Tokens: 59,500 (partial: 59,000 input tokens unclassified)" in lines
    assert any(
        line.startswith(
            "  main: 2 requests · input 200,000 (uncached 59,000, cache read 82,000, "
            "cache write 0, unclassified 59,000) · "
        )
        for line in lines
    )
    assert any(
        line.startswith(
            "  subagent: 1 request · input 10,000 (uncached 500, cache read 8,000, "
            "cache write 1,500) · "
        )
        for line in lines
    )
    assert "  Cache Write Tokens: 1,500 (5m 1,000, 1h 500)" in lines
    assert (
        f"  Total Cost: ${summary.total_cost:.4f} "
        f"(partial: known subtotal, at least ${summary.cost_floor:.4f})"
    ) in lines
    assert "  Cost Completeness: partial (1 request reported incomplete usage)" in lines
    gpt = tracker.get_per_model_usage()["gpt-4.1"]
    assert f"    Cost: ${gpt.cost:.4f} (partial)" in lines
    assert any(line.startswith("  subagent: 1 request · ") for line in lines)


def test_format_summary_flags_legacy_history_without_calling_it_unavailable():
    tracker = _Tracker("gpt-4.1")
    tracker.record_usage(1_000, 2_000, model="gpt-4.1")
    text = tracker.format_summary()
    assert f"  Legacy History: {LEGACY_USAGE_NOTICE}" in text.splitlines()
    assert "  Total Cost: $0.0180" in text.splitlines()
    assert "unavailable" not in text


def test_format_summary_labels_legacy_cache_writes_outside_the_ttl_buckets():
    tracker = _Tracker("gpt-4.1")
    tracker.record_usage(3_000, 200, model="gpt-4.1", cache_write_tokens=2_000)
    _anthropic_mixed_ttl(tracker)
    lines = tracker.format_summary().splitlines()
    assert "  Cache Write Tokens: 3,500 (5m 1,000, 1h 500, legacy 2,000)" in lines
    assert f"  Legacy History: {LEGACY_USAGE_NOTICE}" in lines


def _aggregate(*records):
    totals = UsageAggregate()
    for record in records:
        totals.add(record)
    return totals


def test_unclassified_input_is_the_input_no_reported_class_covers():
    complete = normalize_chat_usage(
        {
            "prompt_tokens": 1_234,
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 1_024, "cache_write_tokens": 0},
        }
    )
    no_split = normalize_chat_usage({"prompt_tokens": 11, "completion_tokens": 1})
    reads_only = normalize_chat_usage(
        {
            "prompt_tokens": 1_000,
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 400},
        }
    )
    assert unclassified_input(_aggregate()) == 0
    assert unclassified_input(_aggregate(complete)) == 0
    assert unclassified_input(_aggregate(complete, no_split)) == 11
    # Reads are known but the rest may be uncached or written: 600 stay unclassified.
    assert unclassified_input(_aggregate(complete, reads_only)) == 600
    # A class reported without its request's total never makes the remainder negative.
    orphan_read = RequestUsageRecord(cache_read=50, usage_quality="partial")
    assert unclassified_input(_aggregate(no_split, orphan_read)) == 0
    assert unclassified_input(_aggregate(orphan_read)) == 0


def test_mixed_unpriced_cost_stays_unavailable_with_its_known_subtotal():
    tracker = _Tracker("gpt-4.1")
    _chat(tracker, 1_000, 0, output=100, model="gpt-4.1")
    _chat(tracker, 1_000, 0, output=100, model="totally-unknown-model-xyz-99999")
    summary = tracker.summary()
    assert summary.cost_unavailable and summary.total_cost > 0
    assert display_cost_completeness(summary) == "partial"
    assert format_cost(summary) == f"unavailable (known subtotal {summary.total_cost:.4f})"
    assert cost_completeness_reasons(summary, tracker.get_per_model_usage()) == [
        "no price for totally-unknown-model-xyz-99999"
    ]


def test_unknown_cost_reasons_name_the_active_model_or_the_unpriced_models():
    fresh = _Tracker().summary()
    assert display_cost_completeness(fresh) == "unknown"
    assert cost_completeness_reasons(fresh, {}, model=FIXTURE) == [f"no price for {FIXTURE}"]

    unpriced = {
        f"model-{index}": ModelUsage(model=f"model-{index}", cost_unavailable=True)
        for index in range(5)
    }
    summary = UsageSummary(
        cost_unavailable=True, cost_completeness="unknown", model_request_count=5
    )
    assert cost_completeness_reasons(summary, unpriced) == [
        "no price for model-0, model-1, model-2 and 2 more"
    ]
    assert cost_completeness_reasons(UsageSummary(), {}) == []
