"""Print/stream-json usage gains additive cache fields and a basis marker (design 6.4, L03)."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from koder_agent.core.usage_accounting import normalize_chat_usage
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.harness import session_flow

_EXISTING_KEYS = (
    "model",
    "requests",
    "input_tokens",
    "output_tokens",
    "context_tokens",
    "cost_usd",
)


class _Tracker(UsageTracker):
    """A real tracker whose active model does not depend on configuration."""

    def __init__(self, model):
        super().__init__()
        self._active_model = model

    @property
    def model(self):
        return self._active_model


def _record(tracker, total, read, *, write=0, model="openai/koder-fixture"):
    """Record one chat request; ``write=None`` leaves cache writes unreported."""
    details = {"cached_tokens": read}
    if write is not None:
        details["cache_write_tokens"] = write
    usage = normalize_chat_usage(
        {"prompt_tokens": total, "completion_tokens": 321, "prompt_tokens_details": details}
    )
    tracker.record_request(
        replace(usage, public_model=model, transport_kind="litellm_chat", operation_kind="main")
    )


def _payload(tracker):
    return session_flow._build_usage_payload(SimpleNamespace(usage_tracker=tracker))


def test_json_usage_adds_cache_fields_without_changing_existing_ones():
    tracker = _Tracker("openai/koder-fixture")
    tracker.record_run()
    _record(tracker, 1234, 0)
    _record(tracker, 1234, 1024)
    tracker.session_usage.current_context_tokens = 1555

    payload = _payload(tracker)
    assert {key: payload[key] for key in _EXISTING_KEYS} == {
        "model": "openai/koder-fixture",
        "requests": 1,
        "input_tokens": 2468,
        "output_tokens": 642,
        "context_tokens": 1555,
        "cost_usd": 0.0,
    }
    assert (payload["cache_read_tokens"], payload["cache_write_tokens"]) == (1024, 0)
    assert payload["cache_hit_rate"] == round(1024 / 2468, 4)
    # The unpriced fixture's 0.0 is an unknown cost, never a free one.
    assert payload["cost_completeness"] == "unknown"
    # input_tokens and cost_usd are request-level totals, so the object says so.
    assert payload["usage_schema_version"] == 2


def test_json_usage_keeps_an_unknown_hit_rate_null():
    tracker = _Tracker("gpt-4.1")
    payload = _payload(tracker)
    assert (payload["cache_hit_rate"], payload["cache_read_tokens"]) == (None, 0)
    assert payload["cost_completeness"] == "complete"

    # Reads without a write counter leave the split, and so the rate, unknown.
    _record(tracker, 1234, 1000, write=None, model="gpt-4.1")
    payload = _payload(tracker)
    assert (payload["cache_hit_rate"], payload["cache_read_tokens"]) == (None, 1000)
    assert payload["cost_completeness"] == "partial"


def test_json_usage_tolerates_a_minimal_tracker():
    usage = SimpleNamespace(
        request_count=1, input_tokens=5, output_tokens=2, current_context_tokens=7, total_cost=0.0
    )
    payload = _payload(SimpleNamespace(session_usage=usage))
    assert payload == {
        "requests": 1,
        "input_tokens": 5,
        "output_tokens": 2,
        "context_tokens": 7,
        "cost_usd": 0.0,
        "usage_schema_version": 2,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cache_hit_rate": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("output_format", ["json", "stream-json"])
async def test_final_json_line_carries_the_cache_usage(capsys, output_format):
    tracker = _Tracker("openai/koder-fixture")
    _record(tracker, 1234, 0)
    _record(tracker, 1234, 1024)

    class Session:
        session_id = "sid"

        async def get_display_name(self):
            return "cache fixture"

    scheduler = SimpleNamespace(session=Session(), usage_tracker=tracker)
    code = await session_flow._print_json_output(
        scheduler=scheduler, result="done", output_format=output_format
    )

    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["usage"]["cache_hit_rate"] == round(1024 / 2468, 4)
    assert payload["usage"]["cache_read_tokens"] == 1024
    assert payload["usage"]["cost_completeness"] == "unknown"
    assert payload["usage"]["usage_schema_version"] == 2
    assert (payload.get("type") == "result") is (output_format == "stream-json")


def test_json_usage_reports_the_sessions_unexpected_prefix_changes():
    from koder_agent.agentic.prefix_diagnostics import PrefixCounts

    tracker = _Tracker("gpt-4.1")
    scheduler = SimpleNamespace(
        usage_tracker=tracker,
        prefix_counts=lambda: PrefixCounts(requests=3, compared=2, declared_event=1, unexpected=1),
    )

    payload = session_flow._build_usage_payload(scheduler)

    # Additive (design 8): only a prefix change without a declared event counts.
    assert payload["prefix_unexpected"] == 1
    assert "prefix_unexpected" not in _payload(tracker)
