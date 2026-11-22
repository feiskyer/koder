"""Token use and cost as the runtime recorded them, summed over a period.

Koder keeps one usage snapshot per session (``~/.koder/usage/<session>.json``):
a running total, without the time of each request. A session is therefore
counted in full on the day it was last used, and a period holds the sessions
last used in it. Every figure comes from those snapshots, read with the
runtime's own tracker; a cost the runtime could not price is reported as
unknown, never as zero.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from aiohttp import web

from .. import store
from ..http import ApiError, blocking, json_response

logger = logging.getLogger(__name__)

DEFAULT_DAYS = 30
MAX_DAYS = 366
TOP_SESSIONS = 20
# Newest snapshots read for one report, and the largest one worth parsing.
MAX_SNAPSHOTS = 5000
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
_READABLE = ("v2", "legacy_v1")


@dataclass
class Figures:
    """Tokens and cost of a session, a model or a day; ``add`` sums them."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    requests: int = 0
    cost: float = 0.0
    # False once any part of the cost has no price: ``cost`` is then a known subtotal.
    cost_known: bool = True

    def add(self, other: Figures) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.requests += other.requests
        self.cost += other.cost
        self.cost_known = self.cost_known and other.cost_known

    def payload(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "requests": self.requests,
            "cost": round(self.cost, 6) if self.cost_known or self.cost > 0 else None,
            "cost_known": self.cost_known,
        }


@dataclass
class SessionUsage:
    """One session's snapshot: its totals, its models and when it was last written."""

    id: str
    last_used: float
    totals: Figures
    models: dict[str, Figures]


def _recorded_usage_tracker() -> Any:
    """A tracker for reading history: today's model has no say in what a session cost."""
    from koder_agent.core.usage_tracker import UsageTracker

    class RecordedUsage(UsageTracker):
        @property
        def model(self) -> str:
            # The runtime asks the active model's price for a session with no
            # cost. A stored session is judged by what it recorded alone.
            return ""

    return RecordedUsage()


def _model_figures(usage: Any) -> Figures:
    """A model's totals; its cost is known as ``/usage`` decides for a model row."""
    priced = not usage.cost_unavailable and usage.request_totals.cost_completeness == "complete"
    return Figures(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        requests=usage.request_count,
        cost=float(usage.cost),
        cost_known=priced,
    )


def _session_figures(summary: Any, requests: int) -> Figures:
    """A session's totals; its cost is known as ``/usage`` decides for the session."""
    from koder_agent.core.usage_tracker import display_cost_completeness

    recorded = any(
        (
            summary.input_tokens,
            summary.output_tokens,
            summary.cache_read_tokens,
            summary.cache_write_tokens,
            summary.model_request_count,
            summary.accounting_failures,
            summary.legacy_unverified,
        )
    )
    priced = not summary.cost_unavailable and display_cost_completeness(summary) == "complete"
    return Figures(
        input_tokens=summary.input_tokens,
        output_tokens=summary.output_tokens,
        cache_read_tokens=summary.cache_read_tokens,
        cache_write_tokens=summary.cache_write_tokens,
        requests=requests,
        cost=float(summary.total_cost),
        # A session that recorded nothing cost nothing.
        cost_known=priced or not recorded,
    )


def _read_snapshot(path: Path, session_id: str, last_used: float) -> SessionUsage | None:
    """A session's recorded usage, or ``None`` when its snapshot cannot be read."""
    tracker = _recorded_usage_tracker()
    try:
        tracker.load(path)
        if tracker.snapshot_status not in _READABLE:
            return None
        models = {
            name: _model_figures(usage) for name, usage in tracker.get_per_model_usage().items()
        }
        requests = sum(figures.requests for figures in models.values())
        totals = _session_figures(tracker.summary(), requests)
    except Exception:  # noqa: BLE001 - one damaged snapshot must not hide the others
        logger.debug("Could not read the usage snapshot %s", path, exc_info=True)
        return None
    return SessionUsage(session_id, last_used, totals, models)


def _snapshot_files(since: float) -> tuple[list[tuple[Path, float]], int]:
    """Snapshots written at or after ``since``, newest first, and how many were too large."""
    from koder_agent.core.usage_tracker import usage_snapshot_path

    directory = usage_snapshot_path("session").parent
    found: list[tuple[Path, float]] = []
    skipped = 0
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return [], 0
    for entry in entries:
        if not entry.name.endswith(".json"):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
            info = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        if info.st_mtime < since:
            continue
        if info.st_size > MAX_SNAPSHOT_BYTES:
            skipped += 1
            continue
        found.append((Path(entry.path), info.st_mtime))
    found.sort(key=lambda item: item[1], reverse=True)
    return found, skipped


def _read_period(first: date) -> tuple[list[SessionUsage], int, bool]:
    """Sessions last used since ``first``, the unreadable count, and whether some were left out."""
    files, unreadable = _snapshot_files(datetime.combine(first, time.min).timestamp())
    sessions: list[SessionUsage] = []
    for path, modified in files[:MAX_SNAPSHOTS]:
        usage = _read_snapshot(path, unquote(path.name[: -len(".json")]), modified)
        if usage is None:
            unreadable += 1
        else:
            sessions.append(usage)
    return sessions, unreadable, len(files) > MAX_SNAPSHOTS


def _by_day(sessions: list[SessionUsage], first: date, today: date) -> list[dict[str, Any]]:
    """One entry per day of the period, each session counted on the day it was last used."""
    days = {
        first + timedelta(days=offset): (Figures(), 0) for offset in range((today - first).days + 1)
    }
    for usage in sessions:
        # A clock that ran ahead must not drop a session out of the period.
        day = min(date.fromtimestamp(usage.last_used), today)
        figures, count = days[day]
        figures.add(usage.totals)
        days[day] = (figures, count + 1)
    return [
        {"date": day.isoformat(), **figures.payload(), "sessions": count}
        for day, (figures, count) in days.items()
    ]


def _by_model(sessions: list[SessionUsage]) -> list[dict[str, Any]]:
    """Models by tokens used, most first."""
    models: dict[str, Figures] = {}
    for usage in sessions:
        for name, figures in usage.models.items():
            models.setdefault(name, Figures()).add(figures)
    ranked = sorted(
        models.items(),
        key=lambda item: (-(item[1].input_tokens + item[1].output_tokens), item[0]),
    )
    return [{"model": name, **figures.payload()} for name, figures in ranked]


def _top_sessions(sessions: list[SessionUsage]) -> list[dict[str, Any]]:
    """The sessions that used the most tokens; titles are filled in by the caller."""
    ranked = sorted(
        sessions,
        key=lambda usage: (
            usage.totals.input_tokens + usage.totals.output_tokens,
            usage.last_used,
        ),
        reverse=True,
    )
    return [
        {
            "id": usage.id,
            "title": None,
            **usage.totals.payload(),
            "last_used": datetime.fromtimestamp(usage.last_used, timezone.utc).isoformat(
                timespec="seconds"
            ),
        }
        for usage in ranked[:TOP_SESSIONS]
    ]


def _report(days: int, today: date) -> dict[str, Any]:
    """What was recorded in the ``days`` ending ``today``; empty lists when nothing was."""
    first = today - timedelta(days=days - 1)
    sessions, unreadable, truncated = _read_period(first)
    totals = Figures()
    for usage in sessions:
        totals.add(usage.totals)
    return {
        "days": days,
        "from": first.isoformat(),
        "to": today.isoformat(),
        "attribution": "last_used",
        "totals": {**totals.payload(), "sessions": len(sessions)},
        "daily": _by_day(sessions, first, today) if sessions else [],
        "models": _by_model(sessions),
        "sessions": _top_sessions(sessions),
        "unreadable": unreadable,
        "truncated": truncated,
    }


def _days(request: web.Request) -> int:
    raw = request.query.get("days")
    if raw is None or raw == "":
        return DEFAULT_DAYS
    if not (raw.isascii() and raw.isdecimal() and len(raw) <= 4 and 1 <= int(raw) <= MAX_DAYS):
        raise ApiError(400, f"`days` must be a whole number from 1 to {MAX_DAYS}.")
    return int(raw)


async def get_usage(request: web.Request) -> web.Response:
    report = await blocking(_report, _days(request), date.today())
    if report["sessions"]:
        titles = {
            item["id"]: item["title"] for item in await store.list_sessions(include_internal=True)
        }
        for session in report["sessions"]:
            session["title"] = titles.get(session["id"])
    return json_response(report)


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/usage", get_usage)
