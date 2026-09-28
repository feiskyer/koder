"""/usage (and its /cost alias) report request-level cache accounting (design 6.3, 8, L03)."""

import asyncio
import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from koder_agent.config import reset_config_manager
from koder_agent.core.usage_accounting import (
    RequestUsageRecord,
    normalize_anthropic_usage,
    normalize_chat_usage,
)
from koder_agent.core.usage_tracker import LEGACY_USAGE_NOTICE, UsageTracker
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

FIXTURE = "openai/koder-fixture"


@pytest.fixture
def handler(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    reset_config_manager()
    try:
        yield HarnessInteractiveCommandHandler(emit_console=False)
    finally:
        reset_config_manager()


class _Tracker(UsageTracker):
    """A real tracker whose active model does not depend on configuration."""

    def __init__(self, model=FIXTURE):
        super().__init__()
        self._active_model = model

    @property
    def model(self):
        return self._active_model


def _record(tracker, usage, *, kind="main", model=FIXTURE, transport="litellm_chat"):
    tracker.record_request(
        replace(usage, public_model=model, transport_kind=transport, operation_kind=kind)
    )


def _chat(total, read=None, *, write=0, output=321):
    """Chat usage; ``read=None`` omits cache details, ``write=None`` omits the write counter."""
    raw = {"prompt_tokens": total, "completion_tokens": output}
    if read is not None:
        raw["prompt_tokens_details"] = {"cached_tokens": read}
        if write is not None:
            raw["prompt_tokens_details"]["cache_write_tokens"] = write
    return normalize_chat_usage(raw)


def _run(handler, command, scheduler):
    return asyncio.run(handler.handle_slash_input(command, scheduler=scheduler))


def test_cost_reports_the_cache_split_hit_rate_and_breakdowns(handler):
    tracker = _Tracker()
    _record(tracker, _chat(1234, 0))
    _record(tracker, _chat(1234, 1024))
    _record(tracker, _chat(11, output=7), kind="title")
    scheduler = SimpleNamespace(usage_tracker=tracker)

    output = _run(handler, "/cost", scheduler)
    lines = output.splitlines()
    for expected in (
        "cache_read_tokens: 1024",
        "cache_write_tokens: 0",
        "cost: unavailable",
        "plan_usage: unavailable",
        "rate_limit_status: unknown",
        "model_requests: 3",
        # The title request reported 11 input tokens without a split.
        "input_uncached_tokens: 1444 (partial: 11 input tokens unclassified)",
        "cache_hit_rate: 41% (cache details known for 2 of 3 requests)",
        "usage_quality: 2 reported · 1 partial",
        "cost_completeness: unknown "
        "(no price for openai/koder-fixture; 1 request reported incomplete usage)",
        "per_model:",
        "  openai/koder-fixture: 3 requests · input 2479 (uncached 1444, cache read 1024, "
        "cache write 0, unclassified 11) · output 649 · cache 41% · cost unavailable",
        "per_operation:",
        "  main: 2 requests · input 2468 (uncached 1444, cache read 1024, cache write 0) "
        "· output 642 · cache 41% · cost unavailable",
        "  title: 1 request · input 11 · output 7 · cache unknown · cost unavailable",
    ):
        assert expected in lines
    # Every request completed, so no status breakdown is needed.
    assert not any(line.startswith("request_status:") for line in lines)
    assert _run(handler, "/usage", scheduler) == output


def test_cost_labels_a_partial_cost_with_its_known_minimum_and_reasons(handler):
    tracker = _Tracker("gpt-4.1")
    _record(tracker, _chat(100_000, 41_000, output=1_000), model="gpt-4.1")
    # A gateway without write counters and a request cancelled before any usage.
    _record(tracker, _chat(100_000, 41_000, write=None, output=1_000), model="gpt-4.1")
    tracker.record_request(
        RequestUsageRecord(public_model="gpt-4.1", operation_kind="main", status="cancelled")
    )
    summary = tracker.summary()
    assert summary.cost_completeness == "partial" and not summary.cost_unavailable
    assert summary.cost_floor > summary.known_cost

    lines = _run(handler, "/cost", SimpleNamespace(usage_tracker=tracker)).splitlines()
    assert (
        f"cost: {summary.total_cost:.4f} "
        f"(partial: known subtotal, at least {summary.cost_floor:.4f})"
    ) in lines
    assert (
        "cost_completeness: partial "
        "(1 request reported no usage; 1 request reported incomplete usage)"
    ) in lines
    assert "usage_quality: 1 missing · 1 partial · 1 reported" in lines
    assert "request_status: 2 completed · 1 cancelled" in lines
    # The cancelled request stays in the coverage instead of disappearing.
    assert "cache_hit_rate: 41% (cache details known for 1 of 3 requests)" in lines
    # Without a write counter the second request's uncached input is unknown, not zero.
    assert "input_uncached_tokens: 59000 (partial: 59000 input tokens unclassified)" in lines
    assert any(
        line.startswith(
            "  main: 3 requests · input 200000 (uncached 59000, cache read 82000, "
            "cache write 0, unclassified 59000) · "
        )
        for line in lines
    )


def _anthropic_mixed_ttl():
    """Anthropic usage writing 1,500 tokens: 1,000 with a 5m TTL and 500 with 1h."""
    return normalize_anthropic_usage(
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


def test_cost_shows_cache_write_ttl_buckets_and_flags_legacy_history(handler):
    tracker = _Tracker("gpt-4.1")
    _record(tracker, _anthropic_mixed_ttl(), model="anthropic/claude-sonnet-4-5")
    tracker.record_usage(1_000, 2_000, context_tokens=4_096, model="gpt-4.1")

    lines = _run(handler, "/cost", SimpleNamespace(usage_tracker=tracker)).splitlines()
    assert "cache_write_tokens: 1500 (5m 1000, 1h 500)" in lines
    assert "cache_hit_rate: 80% (cache details known for 1 of 1 request)" in lines
    assert f"legacy_unverified: {LEGACY_USAGE_NOTICE}" in lines
    assert (
        "  gpt-4.1: 1 legacy run · input 1000 · output 2000 · cache read 0 · cache write 0 "
        "· cost 0.0180"
    ) in lines


def test_cost_labels_legacy_cache_writes_that_have_no_ttl_bucket(handler, tmp_path):
    snapshot = tmp_path / "v1-usage.json"
    legacy = {"input_tokens": 3_000, "output_tokens": 200, "cache_write_tokens": 2_000}
    snapshot.write_text(
        json.dumps(
            {
                "session_usage": {**legacy, "total_cost": 0.01, "request_count": 1},
                "per_model": {"gpt-4.1": {**legacy, "cost": 0.01, "request_count": 1}},
            }
        ),
        encoding="utf-8",
    )
    tracker = _Tracker("gpt-4.1")
    tracker.load(snapshot)
    assert tracker.snapshot_status == "legacy_v1"
    _record(tracker, _anthropic_mixed_ttl(), model="anthropic/claude-sonnet-4-5")

    lines = _run(handler, "/cost", SimpleNamespace(usage_tracker=tracker)).splitlines()
    # The v1 writes predate TTL buckets; they are labeled instead of silently missing.
    assert "cache_write_tokens: 3500 (5m 1000, 1h 500, legacy 2000)" in lines
    assert f"legacy_unverified: {LEGACY_USAGE_NOTICE}" in lines


def test_unknown_cost_names_missing_usage_rather_than_pricing(handler):
    tracker = _Tracker("claude/claude-sonnet-4-5")
    tracker.record_request(
        RequestUsageRecord(
            public_model="claude/claude-sonnet-4-5", transport_kind="oauth", operation_kind="main"
        )
    )

    output = _run(handler, "/cost", SimpleNamespace(usage_tracker=tracker))
    lines = output.splitlines()
    assert "cost: unavailable" in lines
    assert "cost_completeness: unknown (1 request reported no usage)" in lines
    assert "cache_hit_rate: unknown (cache details known for 0 of 1 request)" in lines
    assert "input_uncached_tokens: unknown" in lines
    assert "pricing unknown" not in output
    assert "cost: 0.0000" not in output


def test_unpriced_legacy_snapshot_cost_is_unavailable_never_free(handler, tmp_path):
    # Mirrors seed_tmux_usage_fixture.py unknown, reloaded by a session on a priced model.
    unknown = "totally-unknown-model-xyz-99999"
    snapshot = tmp_path / "usage.json"
    seed = _Tracker(unknown)
    seed.record_usage(100, 50, context_tokens=150, model=unknown)
    seed.save(snapshot)
    scheduler = SimpleNamespace(usage_tracker=_Tracker("gpt-4.1"), usage_path=snapshot)

    output = _run(handler, "/cost", scheduler)
    lines = output.splitlines()
    for expected in (
        "requests: 1",
        "input_tokens: 100",
        "context_tokens: 150",
        "cost: unavailable",
        f"cost_completeness: unknown (no price for {unknown})",
        f"legacy_unverified: {LEGACY_USAGE_NOTICE}",
        f"  {unknown}: 1 legacy run · input 100 · output 50 · cache read 0 · cache write 0 "
        "· cost unavailable",
    ):
        assert expected in lines
    assert "0.0000" not in output


def test_fresh_cost_reports_zero_request_level_usage(handler):
    lines = _run(handler, "/cost", SimpleNamespace(usage_tracker=_Tracker("gpt-4.1"))).splitlines()
    assert lines[:3] == ["requests: 0", "input_tokens: 0", "output_tokens: 0"]
    for expected in (
        "cost: 0.0000",
        "model_requests: 0",
        "input_uncached_tokens: 0",
        "cache_hit_rate: unknown (no model requests recorded)",
        "cost_completeness: complete",
    ):
        assert expected in lines
    assert not any(line.startswith(("per_model:", "per_operation:")) for line in lines)


def test_cost_reports_an_unreadable_snapshot_and_keeps_it(handler, tmp_path):
    snapshot = tmp_path / "usage.json"
    snapshot.write_text("{not json", encoding="utf-8")
    scheduler = SimpleNamespace(usage_tracker=_Tracker("gpt-4.1"), usage_path=snapshot)

    lines = _run(handler, "/cost", scheduler).splitlines()
    assert "usage_snapshot: unreadable; the file is kept and not overwritten" in lines
    assert snapshot.read_text(encoding="utf-8") == "{not json"


def test_usage_details_lists_the_per_model_breakdown_once(handler):
    tracker = _Tracker()
    _record(tracker, _chat(1234, 1024))
    output = _run(handler, "/insights", SimpleNamespace(usage_tracker=tracker))
    assert "Session activity:" in output
    assert len(re.findall(r"^  openai/koder-fixture: ", output, re.MULTILINE)) == 1
    assert "Per-model breakdown" not in output
