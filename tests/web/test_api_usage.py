"""``/api/usage``: the runtime's usage snapshots, summed without inventing a number."""

import json
import os
from dataclasses import replace
from datetime import date, datetime, time, timedelta

import pytest

from koder_agent.core.usage_accounting import TTL_PROVIDER_DEFAULT, normalize_responses_usage
from koder_agent.core.usage_tracker import UsageTracker, usage_snapshot_path
from koder_agent.litellm_cost_map import get_litellm

PRICED = "koder-test/priced"
OTHER = "koder-test/other"
UNPRICED = "koder-test/unpriced"
EMPTY = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "requests": 0,
    "cost": 0.0,
    "cost_known": True,
}


@pytest.fixture(autouse=True)
def prices(monkeypatch):
    """Two models with a price in the cost map; ``UNPRICED`` has none."""
    costs = get_litellm().model_cost
    monkeypatch.setitem(
        costs,
        PRICED,
        {
            "input_cost_per_token": 2e-06,
            "cache_read_input_token_cost": 2e-07,
            "output_cost_per_token": 8e-06,
        },
    )
    monkeypatch.setitem(
        costs, OTHER, {"input_cost_per_token": 1e-06, "output_cost_per_token": 3e-06}
    )


def _request(total, cached, output, model=PRICED, *, cache_details=True, **identity):
    """One model request as the provider reported it; without cache details it is partial."""
    details = {"cached_tokens": cached, "cache_write_tokens": 0} if cache_details else {}
    usage = normalize_responses_usage(
        {"input_tokens": total, "input_tokens_details": details, "output_tokens": output},
        default_write_ttl=TTL_PROVIDER_DEFAULT,
    )
    return replace(usage, public_model=model, **identity)


def _noon(days_ago):
    return datetime.combine(date.today() - timedelta(days=days_ago), time(12)).timestamp()


def _touch(path, days_ago):
    os.utime(path, (_noon(days_ago), _noon(days_ago)))


def _record(session_id, requests, *, days_ago=0):
    """Save a session's snapshot as the runtime does and date its last use."""
    tracker = UsageTracker()
    for request in requests:
        tracker.record_request(request)
    path = usage_snapshot_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tracker.save(path)
    _touch(path, days_ago)
    return tracker


async def _usage(api, **query):
    response = await api.get("/api/usage", params=query)
    payload = await response.json()
    assert response.status == 200, payload
    return payload


@pytest.mark.asyncio
async def test_nothing_recorded_is_zero_totals_and_empty_lists(api):
    payload = await _usage(api)

    assert payload["days"] == 30 and payload["to"] == date.today().isoformat()
    assert payload["from"] == (date.today() - timedelta(days=29)).isoformat()
    assert payload["totals"] == {**EMPTY, "sessions": 0}
    assert payload["daily"] == [] and payload["models"] == [] and payload["sessions"] == []
    assert payload["unreadable"] == 0 and payload["truncated"] is False
    assert not (api.home / ".koder" / "usage").exists()


@pytest.mark.asyncio
async def test_usage_is_summed_by_day_by_model_and_by_session(api):
    from koder_agent.web import store

    alpha = _record("alpha", [_request(1000, 200, 100), _request(500, 0, 50)])
    beta = _record("beta/1", [_request(2000, 1000, 300), _request(400, 0, 40, OTHER)], days_ago=2)
    _record("long-ago", [_request(7000, 0, 700)], days_ago=40)
    await store.rename_session("alpha", "Refactor the parser")
    recorded_cost = alpha.session_usage.total_cost + beta.session_usage.total_cost

    payload = await _usage(api)

    assert recorded_cost > 0
    assert payload["totals"] == {
        "input_tokens": 3900,
        "output_tokens": 490,
        "cache_read_tokens": 1200,
        "cache_write_tokens": 0,
        "requests": 4,
        "cost": pytest.approx(recorded_cost),
        "cost_known": True,
        "sessions": 2,
    }
    # One entry per day of the period; a session counts on the day it was last used.
    daily = {entry["date"]: entry for entry in payload["daily"]}
    today, earlier = date.today().isoformat(), (date.today() - timedelta(days=2)).isoformat()
    assert [entry["date"] for entry in payload["daily"]] == [
        (date.today() - timedelta(days=offset)).isoformat() for offset in range(29, -1, -1)
    ]
    assert (daily[today]["input_tokens"], daily[today]["output_tokens"]) == (1500, 150)
    assert daily[today]["cache_read_tokens"] == 200 and daily[today]["sessions"] == 1
    assert daily[today]["cost"] == pytest.approx(alpha.session_usage.total_cost)
    assert (daily[earlier]["input_tokens"], daily[earlier]["output_tokens"]) == (2400, 340)
    assert sum(entry["sessions"] for entry in payload["daily"]) == 2
    quiet = [entry for entry in payload["daily"] if entry["date"] not in (today, earlier)]
    assert all(entry == {"date": entry["date"], **EMPTY, "sessions": 0} for entry in quiet)
    # Models, most tokens first.
    assert [(row["model"], row["input_tokens"], row["requests"]) for row in payload["models"]] == [
        (PRICED, 3500, 3),
        (OTHER, 400, 1),
    ]
    assert payload["models"][1]["cost"] == pytest.approx(400 * 1e-06 + 40 * 3e-06)
    assert all(row["cost_known"] for row in payload["models"])
    # Sessions, most tokens first, with the stored title and the time of last use.
    assert [(row["id"], row["title"]) for row in payload["sessions"]] == [
        ("beta/1", None),
        ("alpha", "Refactor the parser"),
    ]
    assert payload["sessions"][0]["cache_read_tokens"] == 1000
    assert payload["sessions"][1]["cost"] == pytest.approx(alpha.session_usage.total_cost)
    last_used = datetime.fromisoformat(payload["sessions"][1]["last_used"])
    assert last_used.timestamp() == pytest.approx(_noon(0), abs=1)


@pytest.mark.asyncio
async def test_the_period_decides_which_sessions_count(api):
    _record("today", [_request(100, 0, 10)])
    _record("last-week", [_request(200, 0, 20)], days_ago=6)
    _record("last-month", [_request(400, 0, 40)], days_ago=29)
    _record("last-quarter", [_request(800, 0, 80)], days_ago=89)

    by_days = {days: await _usage(api, days=days) for days in (1, 7, 30, 90)}

    assert {days: report["totals"]["input_tokens"] for days, report in by_days.items()} == {
        1: 100,
        7: 300,
        30: 700,
        90: 1500,
    }
    assert {days: len(report["daily"]) for days, report in by_days.items()} == {
        1: 1,
        7: 7,
        30: 30,
        90: 90,
    }
    assert by_days[90]["daily"][0]["input_tokens"] == 800


@pytest.mark.asyncio
async def test_a_cost_without_a_price_is_unknown_and_never_zero(api):
    priced = _record("priced", [_request(1000, 0, 100)])
    _record("subscription", [_request(5000, 0, 500, transport_kind="oauth")], days_ago=1)
    _record("unlisted", [_request(300, 0, 30, UNPRICED)], days_ago=1)

    payload = await _usage(api)
    sessions = {row["id"]: row for row in payload["sessions"]}
    models = {row["model"]: row for row in payload["models"]}

    assert (sessions["subscription"]["cost"], sessions["subscription"]["cost_known"]) == (
        None,
        False,
    )
    assert (sessions["unlisted"]["cost"], sessions["unlisted"]["cost_known"]) == (None, False)
    assert sessions["priced"]["cost_known"] is True and sessions["priced"]["cost"] > 0
    assert (models[UNPRICED]["cost"], models[UNPRICED]["cost_known"]) == (None, False)
    # The priced model also served a subscription request, so its cost is a known part only.
    assert models[PRICED]["cost_known"] is False
    assert models[PRICED]["cost"] == pytest.approx(priced.session_usage.total_cost)
    # The period's cost is the known part, marked as incomplete.
    assert payload["totals"]["cost_known"] is False
    assert payload["totals"]["cost"] == pytest.approx(priced.session_usage.total_cost)
    yesterday = payload["daily"][-2]
    assert (yesterday["cost"], yesterday["cost_known"]) == (None, False)
    assert yesterday["input_tokens"] == 5300


@pytest.mark.asyncio
async def test_a_partly_priced_session_reports_its_known_part(api):
    """Input whose cache split was not reported cannot be priced; the output still is."""
    partial = _record("partial", [_request(1000, 0, 100, cache_details=False)])

    payload = await _usage(api)

    assert partial.summary().cost_completeness == "partial"
    assert payload["totals"]["cost_known"] is False
    assert payload["totals"]["cost"] == pytest.approx(100 * 8e-06)
    assert payload["sessions"][0]["cost"] == pytest.approx(100 * 8e-06)
    assert payload["models"][0]["cost_known"] is False


@pytest.mark.asyncio
async def test_history_before_request_accounting_still_counts(api):
    directory = api.home / ".koder" / "usage"
    directory.mkdir(parents=True)
    (directory / "legacy.json").write_text(
        json.dumps(
            {
                "session_usage": {
                    "input_tokens": 1200,
                    "output_tokens": 300,
                    "total_cost": 0.0125,
                    "request_count": 3,
                },
                "per_model": {
                    "gpt-4.1": {
                        "input_tokens": 1200,
                        "output_tokens": 300,
                        "cost": 0.0125,
                        "request_count": 3,
                    }
                },
            }
        )
    )

    payload = await _usage(api)

    assert payload["totals"]["input_tokens"] == 1200 and payload["totals"]["requests"] == 3
    assert payload["totals"]["cost"] == 0.0125 and payload["totals"]["cost_known"] is True
    assert payload["models"][0]["model"] == "gpt-4.1" and payload["models"][0]["cost"] == 0.0125
    assert payload["sessions"][0]["id"] == "legacy"


@pytest.mark.asyncio
async def test_snapshots_that_cannot_be_read_are_counted_and_skipped(api):
    _record("good", [_request(100, 0, 10)])
    directory = api.home / ".koder" / "usage"
    (directory / "damaged.json").write_text("{not json")
    (directory / "newer.json").write_text(json.dumps({"schema_version": 99}))
    (directory / "notes.txt").write_text("not a snapshot")
    (directory / "folder.json").mkdir()

    payload = await _usage(api)

    assert payload["unreadable"] == 2
    assert payload["totals"]["sessions"] == 1 and payload["totals"]["input_tokens"] == 100
    assert [row["id"] for row in payload["sessions"]] == ["good"]


@pytest.mark.asyncio
async def test_the_report_does_not_depend_on_the_configured_model(api):
    """A session that recorded nothing cost nothing, whatever model is configured now."""
    _record("priced", [_request(1000, 0, 100)])
    _record("empty", [])
    config = api.home / ".koder" / "config.yaml"
    config.write_text(f"model:\n  provider: openai\n  name: {UNPRICED}\n")

    unpriced_now = await _usage(api)
    config.write_text("model:\n  reasoning_effort: extreme\n")
    invalid_now = await _usage(api)

    for payload in (unpriced_now, invalid_now):
        assert payload["unreadable"] == 0 and payload["totals"]["sessions"] == 2
        assert payload["totals"]["cost_known"] is True and payload["totals"]["cost"] > 0
        empty = next(row for row in payload["sessions"] if row["id"] == "empty")
        assert {key: empty[key] for key in EMPTY} == EMPTY


@pytest.mark.asyncio
async def test_only_the_sessions_that_used_most_are_listed(api):
    for index in range(25):
        _record(f"session-{index:02d}", [_request(100 * (index + 1), 0, 10)])

    payload = await _usage(api)

    assert payload["totals"]["sessions"] == 25
    assert [row["id"] for row in payload["sessions"]] == [
        f"session-{index:02d}" for index in range(24, 4, -1)
    ]


@pytest.mark.asyncio
async def test_days_must_be_a_whole_number_in_range(api):
    statuses = {}
    for days in ("0", "-1", "abc", "1.5", "367", "99999999999", "٣"):
        statuses[days] = (await api.get("/api/usage", params={"days": days})).status
    accepted = [
        (await api.get("/api/usage", params={"days": days})).status for days in ("1", "366")
    ]

    assert set(statuses.values()) == {400}, statuses
    assert accepted == [200, 200]
    assert "1 to 366" in (await (await api.get("/api/usage?days=0")).json())["error"]
