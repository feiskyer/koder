"""Tests for subagent transcripts, background tasks, and team shared task boards."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.web.server import SUPERVISOR


async def _seed_session(session_id: str, messages: list[dict], *, title: str = "Demo") -> None:
    session = EnhancedSQLiteSession(session_id=session_id)
    try:
        await session.add_items(messages)
        await session.set_title(title)
    finally:
        session.close()


@pytest.mark.asyncio
async def test_subagents_list_detail_and_followup(api):
    await _seed_session("parent-s1", [{"role": "user", "content": "delegate work"}], title="Parent")
    await _seed_session(
        "subagent-agent-abc123",
        [
            {"role": "user", "content": "Inspect auth module"},
            {"role": "assistant", "content": "Auth uses OAuth PKCE."},
        ],
        title="Auth child",
    )

    agents_dir = api.home / ".koder" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "id": "agent-abc123",
        "profile": "Explore",
        "session_id": "subagent-agent-abc123",
        "description": "Audit authentication",
        "prompt": "Inspect auth module",
        "output_path": str(agents_dir / "agent-abc123.output"),
        "state": "completed",
        "summary": "Checked OAuth flow",
        "created_at": "2026-11-23T01:00:00Z",
        "updated_at": "2026-11-23T01:01:00Z",
    }
    (agents_dir / "agent-abc123.json").write_text(json.dumps(record), encoding="utf-8")
    (agents_dir / "agent-abc123.output").write_text(
        "Tail log line 1\nTail log line 2\n", encoding="utf-8"
    )

    # List subagents
    resp = await api.get("/api/sessions/parent-s1/subagents")
    assert resp.status == 200
    subs = (await resp.json())["subagents"]
    assert any(item["id"] == "agent-abc123" and item["profile"] == "Explore" for item in subs)

    # Fetch subagent child transcript + output tail
    detail = await api.get("/api/sessions/parent-s1/subagents/agent-abc123")
    assert detail.status == 200
    body = await detail.json()
    assert body["agent_id"] == "agent-abc123"
    assert body["session_id"] == "subagent-agent-abc123"
    assert any(b["kind"] == "assistant" and "PKCE" in b["text"] for b in body["blocks"])
    assert "Tail log line 2" in body["output_tail"]

    # Follow-up routed to live agent via worker RPC
    fake_live = SimpleNamespace(
        session_id="parent-s1",
        closed=False,
        snapshot=SimpleNamespace(ready={"ok": True}),
        rpc=AsyncMock(return_value={"ok": True, "routed": "agent", "agent_id": "agent-abc123"}),
        send=lambda payload: None,
    )
    api.app[SUPERVISOR].sessions["parent-s1"] = fake_live
    try:
        followup = await api.post(
            "/api/sessions/parent-s1/subagents/agent-abc123/followup",
            json={"prompt": "Check token refresh too", "label": "Explore"},
        )
        assert followup.status == 200
        assert (await followup.json())["routed"] == "agent"
        fake_live.rpc.assert_awaited_once_with(
            "subagent_followup", {"agent_id": "agent-abc123", "prompt": "Check token refresh too"}
        )

        # Follow-up falls back to parent session submit when child is not live
        sent: list[dict] = []
        fake_live.rpc = AsyncMock(return_value={"ok": False, "fallback": True})
        fake_live.send = sent.append
        fallback = await api.post(
            "/api/sessions/parent-s1/subagents/agent-abc123/followup",
            json={"prompt": "Summarize findings", "label": "Explore"},
        )
        assert fallback.status == 200
        assert (await fallback.json())["routed"] == "parent"
        assert sent and "Summarize findings" in sent[0]["text"]
    finally:
        api.app[SUPERVISOR].sessions.pop("parent-s1", None)


@pytest.mark.asyncio
async def test_background_tasks_list_and_interactive_stop(api):
    await _seed_session("bg-s1", [{"role": "user", "content": "start server"}])

    # Stored session (not live) -> stop returns 409
    stop_offline = await api.post("/api/sessions/bg-s1/tasks/sh-1/stop", json={"kind": "shell"})
    assert stop_offline.status == 409

    # Attach fake live session exposing background_tasks & stop_background_task RPCs
    async def fake_rpc(method: str, params: dict):
        if method == "background_tasks":
            return [
                {
                    "id": "sh-1",
                    "kind": "shell",
                    "title": "pytest -q",
                    "status": "running",
                    "exit_code": None,
                    "output": "running tests...\n1 passed",
                    "can_stop": True,
                }
            ]
        if method == "stop_background_task":
            return {"ok": True, "id": params["id"], "kind": "shell", "status": "terminated"}
        raise AssertionError(f"Unexpected rpc {method}")

    fake_live = SimpleNamespace(
        session_id="bg-s1",
        closed=False,
        snapshot=SimpleNamespace(ready={"ok": True}),
        rpc=AsyncMock(side_effect=fake_rpc),
    )
    api.app[SUPERVISOR].sessions["bg-s1"] = fake_live
    try:
        resp = await api.get("/api/sessions/bg-s1/tasks")
        assert resp.status == 200
        data = await resp.json()
        assert data["live"] is True
        assert data["tasks"][0]["id"] == "sh-1"
        assert data["tasks"][0]["can_stop"] is True
        assert "1 passed" in data["tasks"][0]["output"]

        stop_resp = await api.post("/api/sessions/bg-s1/tasks/sh-1/stop", json={"kind": "shell"})
        assert stop_resp.status == 200
        assert (await stop_resp.json())["status"] == "terminated"
    finally:
        api.app[SUPERVISOR].sessions.pop("bg-s1", None)


@pytest.mark.asyncio
async def test_team_shared_task_board(api):
    await _seed_session("team-s1", [{"role": "user", "content": "coordinate team"}])

    team_dir = api.home / ".koder" / "teams" / "release-squad"
    team_dir.mkdir(parents=True, exist_ok=True)
    (team_dir / "config.json").write_text(
        json.dumps(
            {
                "id": "release-squad",
                "name": "Release Squad",
                "description": "Ship v2 cleanly",
                "lead_agent_id": "team-lead",
                "lead_session_id": "team-s1",
                "created_at": "2026-11-23T01:00:00Z",
                "members": [
                    {
                        "agent_id": "agent-fe",
                        "name": "frontend",
                        "agent_type": "Coder",
                        "session_id": "subagent-agent-fe",
                        "is_active": True,
                        "joined_at": "2026-11-23T01:00:05Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    tasks_dir = api.home / ".koder" / "tasks" / "release-squad"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "1.json").write_text(
        json.dumps(
            {
                "id": "1",
                "subject": "Build team task board",
                "description": "Render lanes and owners",
                "status": "in_progress",
                "owner": "frontend",
                "blocks": ["2"],
                "blocked_by": [],
                "active_form": "Building task board UI",
                "updated_at": "2026-11-23T01:02:00Z",
            }
        ),
        encoding="utf-8",
    )
    (tasks_dir / "2.json").write_text(
        json.dumps(
            {
                "id": "2",
                "subject": "Run verification suite",
                "description": "Verify end-to-end",
                "status": "pending",
                "owner": None,
                "blocks": [],
                "blocked_by": ["1"],
                "updated_at": "2026-11-23T01:02:10Z",
            }
        ),
        encoding="utf-8",
    )

    resp = await api.get("/api/sessions/team-s1/team")
    assert resp.status == 200
    teams = (await resp.json())["teams"]
    assert len(teams) == 1
    team = teams[0]
    assert team["id"] == "release-squad"
    assert team["is_current_session"] is True
    assert team["members"][0]["name"] == "frontend"
    assert len(team["tasks"]) == 2
    assert team["tasks"][0]["status"] == "in_progress"
    assert team["tasks"][1]["blocked_by"] == ["1"]
