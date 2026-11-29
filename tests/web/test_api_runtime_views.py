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
    await _seed_session("parent-s2", [{"role": "user", "content": "other session"}], title="Other")
    await _seed_session(
        "subagent-agent-abc123",
        [
            {"role": "user", "content": "Inspect auth module"},
            {"role": "assistant", "content": "Auth uses OAuth PKCE."},
        ],
        title="Auth child",
    )
    await _seed_session(
        "subagent-sync-orphan99",
        [{"role": "user", "content": "unrelated sync child"}],
        title="Unrelated sync child",
    )

    agents_dir = api.home / ".koder" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "id": "agent-abc123",
        "profile": "Explore",
        "session_id": "subagent-agent-abc123",
        "parent_session_id": "parent-s1",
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
    # Historical agent without parent_session_id must not leak into unrelated sessions.
    legacy_record = {
        "id": "agent-legacy999",
        "profile": "Explore",
        "session_id": "subagent-agent-legacy999",
        "description": "Old unrelated run",
        "state": "completed",
        "created_at": "2026-11-20T01:00:00Z",
        "updated_at": "2026-11-20T01:01:00Z",
    }
    (agents_dir / "agent-legacy999.json").write_text(json.dumps(legacy_record), encoding="utf-8")

    # List subagents for parent-s1: includes its own child, excludes unrelated records/sessions.
    resp = await api.get("/api/sessions/parent-s1/subagents")
    assert resp.status == 200
    subs = (await resp.json())["subagents"]
    assert [item["id"] for item in subs] == ["agent-abc123"]
    assert subs[0]["profile"] == "Explore"

    # Unrelated session parent-s2 sees no subagents and cannot read parent-s1's child record.
    other_resp = await api.get("/api/sessions/parent-s2/subagents")
    assert other_resp.status == 200
    assert (await other_resp.json())["subagents"] == []

    foreign_detail = await api.get("/api/sessions/parent-s2/subagents/agent-abc123")
    assert foreign_detail.status == 404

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

    # An unrelated session must not see release-squad or an orphan sample team like "peers".
    peers_dir = api.home / ".koder" / "teams" / "peers"
    peers_dir.mkdir(parents=True, exist_ok=True)
    (peers_dir / "config.json").write_text(
        json.dumps(
            {
                "id": "peers",
                "name": "peers",
                "lead_agent_id": "team-lead",
                "lead_session_id": None,
                "members": [],
            }
        ),
        encoding="utf-8",
    )
    await _seed_session("team-other", [{"role": "user", "content": "plain chat"}])
    other_team_resp = await api.get("/api/sessions/team-other/team")
    assert other_team_resp.status == 200
    assert (await other_team_resp.json())["teams"] == []


@pytest.mark.asyncio
async def test_tasks_and_legacy_subagents_are_scoped_to_session(api):
    # Legacy session referencing an old agent record (no parent_session_id field) via tool output.
    await _seed_session(
        "legacy-parent",
        [
            {"role": "user", "content": "run agent"},
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "agent_tool",
                "arguments": json.dumps({"description": "audit", "prompt": "check"}),
            },
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": json.dumps({"status": "async_launched", "agent_id": "agent-legacy1"}),
            },
        ],
    )
    await _seed_session("fresh-session", [{"role": "user", "content": "hello"}])

    agents_dir = api.home / ".koder" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    for agent_id, parent_id in [
        ("agent-legacy1", None),
        ("agent-other-owned", "someone-else"),
    ]:
        (agents_dir / f"{agent_id}.json").write_text(
            json.dumps(
                {
                    "id": agent_id,
                    "profile": "Explore",
                    "session_id": f"subagent-{agent_id}",
                    "parent_session_id": parent_id,
                    "description": agent_id,
                    "state": "completed",
                }
            ),
            encoding="utf-8",
        )

    legacy_subs = await api.get("/api/sessions/legacy-parent/subagents")
    assert legacy_subs.status == 200
    assert [s["id"] for s in (await legacy_subs.json())["subagents"]] == ["agent-legacy1"]

    legacy_tasks = await api.get("/api/sessions/legacy-parent/tasks")
    assert legacy_tasks.status == 200
    assert [t["id"] for t in (await legacy_tasks.json())["tasks"]] == ["agent-legacy1"]

    fresh_tasks = await api.get("/api/sessions/fresh-session/tasks")
    assert fresh_tasks.status == 200
    assert (await fresh_tasks.json())["tasks"] == []


def test_worker_background_tasks_filters_to_current_session(tmp_path):
    from koder_agent.harness.agents.models import AgentRecord
    from koder_agent.web.worker.prompt import WebPrompt

    rec_mine = AgentRecord.create(
        agent_id="agent-mine",
        profile="Explore",
        state="in_progress",
        parent_session_id="sess-a",
    )
    rec_other = AgentRecord.create(
        agent_id="agent-other",
        profile="Explore",
        state="completed",
        parent_session_id="sess-b",
    )
    rec_disk_unowned = AgentRecord.create(
        agent_id="agent-disk",
        profile="Explore",
        state="completed",
        parent_session_id=None,
    )
    rec_owned_legacy = AgentRecord.create(
        agent_id="agent-owned",
        profile="Explore",
        state="in_progress",
        parent_session_id=None,
    )

    fake_agent_service = SimpleNamespace(
        list_records=lambda: [rec_mine, rec_other, rec_disk_unowned, rec_owned_legacy],
        _owned_agents={"agent-mine", "agent-owned"},
        _read_output=lambda _rec: "",
    )
    fake_prompt = SimpleNamespace(
        session_id="sess-a",
        _command_handler=SimpleNamespace(agent_service=fake_agent_service),
        _scheduler=lambda: SimpleNamespace(session=SimpleNamespace(session_id="sess-a")),
    )

    tasks = WebPrompt._background_tasks(fake_prompt)
    ids = [t["id"] for t in tasks if t["kind"] == "agent"]
    assert ids == ["agent-mine", "agent-owned"]


@pytest.mark.asyncio
async def test_agent_service_stamps_parent_session_id(tmp_path):
    from koder_agent.harness.agents.definitions import AgentDefinition
    from koder_agent.harness.agents.runtime_context import agent_session_scope
    from koder_agent.harness.agents.service import AgentService

    service = AgentService(output_root=tmp_path / "agents")
    try:
        agent_def = AgentDefinition(
            agent_type="Explore",
            when_to_use="test",
            system_prompt="test",
            source="built-in",
        )

        async def _fake_exec(**_kwargs):
            return "done"

        with agent_session_scope(SimpleNamespace(session_id="sess-parent-42")):
            record = await service.launch_background(
                agent_definition=agent_def,
                prompt="check",
                description="check",
                cwd=tmp_path,
                executor=_fake_exec,
            )
            await service.wait(record.id)

        persisted = json.loads((tmp_path / "agents" / f"{record.id}.json").read_text("utf-8"))
        assert persisted["parent_session_id"] == "sess-parent-42"
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_sync_subagent_session_restored_after_reload(api):
    await _seed_session(
        "sync-parent",
        [
            {"role": "user", "content": "audit code"},
            {
                "type": "function_call",
                "call_id": "call-sync-1",
                "name": "agent_tool",
                "arguments": json.dumps(
                    {
                        "description": "Audit routes",
                        "prompt": "Check routes",
                        "subagent_type": "Explore",
                    }
                ),
            },
            {
                "type": "function_call_output",
                "call_id": "call-sync-1",
                "output": json.dumps(
                    {
                        "status": "completed",
                        "agent_type": "Explore",
                        "session_id": "subagent-sync-a1b2c3d4",
                        "result": "Routes verified cleanly.",
                    }
                ),
            },
        ],
        title="Sync Parent",
    )
    await _seed_session(
        "subagent-sync-a1b2c3d4",
        [
            {"role": "user", "content": "Check routes"},
            {"role": "assistant", "content": "All API routes check auth tokens."},
        ],
        title="Audit routes",
    )

    resp = await api.get("/api/sessions/sync-parent/subagents")
    assert resp.status == 200
    subs = (await resp.json())["subagents"]
    assert [s["session_id"] for s in subs] == ["subagent-sync-a1b2c3d4"]

    detail = await api.get("/api/sessions/sync-parent/subagents/subagent-sync-a1b2c3d4")
    assert detail.status == 200
    body = await detail.json()
    assert any(
        b["kind"] == "assistant" and "check auth tokens" in b["text"] for b in body["blocks"]
    )
