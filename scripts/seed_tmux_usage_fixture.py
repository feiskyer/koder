#!/usr/bin/env python3
"""Seed deterministic usage snapshots for tmux feature scenarios."""

from __future__ import annotations

import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

from koder_agent.core.usage_accounting import TTL_PROVIDER_DEFAULT, normalize_responses_usage
from koder_agent.core.usage_tracker import UsageTracker, usage_snapshot_path


def _current_session_id() -> str:
    db = Path.home() / ".koder" / "koder.db"
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "select session_id from session_metadata order by updated_at desc limit 1"
        ).fetchone()
    if row is None:
        raise RuntimeError("no active session metadata found")
    return str(row[0])


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "known"
    session_id = _current_session_id()
    tracker = UsageTracker()
    if mode == "known":
        tracker._model = "gpt-4.1"
        tracker.record_usage(1000, 2000, context_tokens=4096, model="gpt-4.1")
        tracker.record_usage(500, 100, context_tokens=4900, model="gpt-4.1")
    elif mode == "unknown":
        model = "totally-unknown-model-xyz-99999"
        tracker._model = model
        tracker.record_usage(100, 50, context_tokens=150, model=model)
    elif mode == "cache":
        # Request-level records with known cache details: 9,000 of 16,000
        # input tokens were cache reads (56% hit rate, full coverage).
        for total, read, output in ((10_000, 8_000, 100), (6_000, 1_000, 60)):
            usage = normalize_responses_usage(
                {
                    "input_tokens": total,
                    "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": 0},
                    "output_tokens": output,
                },
                default_write_ttl=TTL_PROVIDER_DEFAULT,
            )
            tracker.record_request(
                replace(
                    usage,
                    public_model="gpt-4.1",
                    transport_kind="native_responses",
                    operation_kind="main",
                )
            )
        tracker.record_run()
        tracker.session_usage.current_context_tokens = 6_060
    else:
        raise SystemExit(f"unknown usage fixture mode: {mode}")

    path = usage_snapshot_path(session_id)
    tracker.save(path)
    marker = f"{mode}-usage-fixture"
    Path(f"{mode}-usage-seed.txt").write_text(
        f"seeded {mode} usage snapshot\nsession_id={session_id}\npath={path}\n",
        encoding="utf-8",
    )
    print(marker, session_id, path)


if __name__ == "__main__":
    main()
