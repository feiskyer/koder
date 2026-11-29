"""Tests for ``/api/complete`` CLI-parity completions and session model/effort options."""

from __future__ import annotations

import pytest

from koder_agent.web.api import complete as complete_api
from koder_agent.web.server import SUPERVISOR


@pytest.fixture(autouse=True)
def _clear_completion_cache():
    with complete_api._CACHE_LOCK:
        complete_api._CACHE.clear()
    yield
    with complete_api._CACHE_LOCK:
        complete_api._CACHE.clear()


@pytest.mark.asyncio
async def test_slash_command_and_skill_completions(api):
    skill_dir = api.project / ".koder" / "skills"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "deploy-check.md").write_text(
        "---\nname: deploy-check\ndescription: Verify deployment readiness\n---\n\nRun checks.\n",
        encoding="utf-8",
    )

    resp = await api.post("/api/complete", json={"text": "/"})
    assert resp.status == 200
    items = (await resp.json())["items"]
    names = {item["text"] for item in items}
    assert "status" in names or "help" in names

    resp_mod = await api.post("/api/complete", json={"text": "/mod"})
    assert resp_mod.status == 200
    mod_items = (await resp_mod.json())["items"]
    assert any(item["text"] == "model" for item in mod_items)

    resp_skill = await api.post("/api/complete", json={"text": "/deploy"})
    assert resp_skill.status == 200
    skill_body = await resp_skill.json()
    skill_items = skill_body["items"]
    assert any(item["text"] == "deploy-check" and item["kind"] == "skill" for item in skill_items)
    assert skill_body["exact"] is False

    # Case-insensitive & substring fallback surfaces skills containing the query
    resp_sub = await api.post("/api/complete", json={"text": "/CHECK"})
    assert resp_sub.status == 200
    sub_items = (await resp_sub.json())["items"]
    assert any(item["text"] == "deploy-check" and item["kind"] == "skill" for item in sub_items)

    # Exact slash command sets `exact: true` while still offering longer completions
    resp_exact = await api.post("/api/complete", json={"text": "/status"})
    assert resp_exact.status == 200
    exact_body = await resp_exact.json()
    assert exact_body["exact"] is True
    assert any(
        item["text"] == "statusline" and item["kind"] == "command" for item in exact_body["items"]
    )

    # Catalog endpoint exposes both commands and skills with kinds
    resp_cat = await api.get("/api/complete/commands")
    assert resp_cat.status == 200
    catalog = (await resp_cat.json())["commands"]
    by_name = {entry["name"]: entry for entry in catalog}
    assert by_name["status"]["kind"] == "command"
    assert by_name["deploy-check"]["kind"] == "skill"


@pytest.mark.asyncio
async def test_slash_completion_exposes_large_skill_libraries_without_truncation(api):
    skill_dir = api.project / ".koder" / "skills"
    skill_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(45):
        (skill_dir / f"zskill-{idx:02d}.md").write_text(
            f"---\nname: zskill-{idx:02d}\ndescription: Skill {idx}\n---\n\nBody.\n",
            encoding="utf-8",
        )

    resp = await api.post("/api/complete", json={"text": "/"})
    assert resp.status == 200
    items = (await resp.json())["items"]
    names = {item["text"] for item in items}
    assert "zskill-00" in names
    assert "zskill-44" in names
    assert len(items) > 45


@pytest.mark.asyncio
async def test_at_mention_quoted_paths_and_denied_agents(api):
    (api.project / "my notes file.md").write_text("# Notes\n", encoding="utf-8")
    settings_dir = api.project / ".koder"
    settings_dir.mkdir(parents=True, exist_ok=True)
    (settings_dir / "settings.json").write_text(
        '{"permissions": {"deny": ["Agent(Explore)"]}}\n',
        encoding="utf-8",
    )

    resp_agents = await api.post("/api/complete", json={"text": "@"})
    assert resp_agents.status == 200
    items = (await resp_agents.json())["items"]
    assert not any(item["text"] == "@Explore " for item in items)
    assert any(item["kind"] == "agent" for item in items)

    resp_quoted = await api.post("/api/complete", json={"text": 'read @"my notes'})
    assert resp_quoted.status == 200
    quoted_items = (await resp_quoted.json())["items"]
    assert any(
        item["text"] == '@"my notes file.md" ' and item["kind"] == "file" for item in quoted_items
    )


@pytest.mark.asyncio
async def test_shell_history_completions_from_payload_and_stored_session(api):
    from koder_agent.core.session import EnhancedSQLiteSession

    sid = "shell-hist-session"
    session = EnhancedSQLiteSession(session_id=sid)
    try:
        await session.add_items(
            [
                {"role": "user", "content": "!pytest -q"},
                {"role": "user", "content": "plain message"},
                {"role": "user", "content": "!git status"},
            ]
        )
    finally:
        session.close()

    resp_stored = await api.post("/api/complete", json={"text": "!", "session": sid})
    assert resp_stored.status == 200
    stored_items = (await resp_stored.json())["items"]
    assert [item["text"] for item in stored_items[:2]] == ["git status", "pytest -q"]
    assert all(item["kind"] == "shell_history" for item in stored_items[:2])

    resp_client = await api.post(
        "/api/complete",
        json={"text": "!git", "history": ["!git diff", "!git log --oneline"]},
    )
    assert resp_client.status == 200
    client_items = (await resp_client.json())["items"]
    assert [item["text"] for item in client_items[:2]] == ["git log --oneline", "git diff"]


@pytest.mark.asyncio
async def test_at_mention_file_agent_and_directory_drilldown(api):
    src = api.project / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / "widget.py").write_text("x = 1\n", encoding="utf-8")
    (api.project / "README.md").write_text("# Demo\n", encoding="utf-8")

    # Fuzzy file and builtin agent completions at bare '@'
    resp = await api.post("/api/complete", json={"text": "inspect @"})
    assert resp.status == 200
    items = (await resp.json())["items"]
    texts = {item["text"] for item in items}
    assert any("Explore" in text for text in texts)

    # Fuzzy file query
    resp_file = await api.post("/api/complete", json={"text": "look at @widg"})
    assert resp_file.status == 200
    file_items = (await resp_file.json())["items"]
    assert any("widget.py" in item["text"] for item in file_items)

    # Path-style directory drill-down
    resp_dir = await api.post("/api/complete", json={"text": "@./sr"})
    assert resp_dir.status == 200
    dir_items = (await resp_dir.json())["items"]
    assert any(item["text"] == "@./src/" and item["meta"] == "dir" for item in dir_items)

    resp_child = await api.post("/api/complete", json={"text": "@./src/"})
    assert resp_child.status == 200
    child_items = (await resp_child.json())["items"]
    assert any(item["text"] == "@./src/widget.py " for item in child_items)


@pytest.mark.asyncio
async def test_shell_path_completions(api):
    (api.project / "run_me.sh").write_text("echo ok\n", encoding="utf-8")
    resp = await api.post("/api/complete", json={"text": "!cat run_"})
    assert resp.status == 200
    items = (await resp.json())["items"]
    assert any(item["text"] == "run_me.sh" for item in items)


@pytest.mark.asyncio
async def test_complete_validates_text_and_cwd(api):
    bad_text = await api.post("/api/complete", json={"text": 123})
    assert bad_text.status == 400

    bad_cwd = await api.post("/api/complete", json={"text": "/", "cwd": "/nonexistent-koder-dir"})
    assert bad_cwd.status == 400


@pytest.mark.asyncio
async def test_create_session_accepts_model_and_reasoning_effort(api):
    resp = await api.post(
        "/api/sessions",
        json={
            "cwd": str(api.project),
            "model": "openai/gpt-5.4",
            "reasoning_effort": "high",
            "permission_mode": "acceptEdits",
        },
    )
    assert resp.status == 201
    sid = (await resp.json())["id"]
    draft = api.app[SUPERVISOR].drafts[sid]
    assert draft.env["KODER_MODEL"] == "openai/gpt-5.4"
    assert draft.env["KODER_REASONING_EFFORT"] == "high"
    assert draft.env["KODER_PERMISSION_MODE"] == "acceptEdits"

    bad = await api.post(
        "/api/sessions",
        json={"cwd": str(api.project), "reasoning_effort": "turbo"},
    )
    assert bad.status == 400


@pytest.mark.asyncio
async def test_config_env_overrides_expose_non_secret_values_only(api, monkeypatch):
    monkeypatch.setenv("KODER_MODEL", "openai/gpt-5.4")
    monkeypatch.setenv("KODER_REASONING_EFFORT", "high")
    monkeypatch.setenv("KODER_API_KEY", "sk-super-secret-value")

    resp = await api.get("/api/config")
    assert resp.status == 200
    data = await resp.json()
    assert data["env"]["model.name"] == {"name": "KODER_MODEL", "active": True}
    assert data["env"]["model.reasoning_effort"] == {
        "name": "KODER_REASONING_EFFORT",
        "active": True,
    }
    assert data["effective"]["model.name"] == "openai/gpt-5.4"
    assert data["effective"]["model.reasoning_effort"] == "high"
    assert data["env"]["model.api_key"] == {"name": "KODER_API_KEY", "active": True}
    assert "model.api_key" not in data["effective"]
    assert "sk-super-secret-value" not in str(data)


@pytest.mark.asyncio
async def test_session_history_pagination(api):
    from koder_agent.core.session import EnhancedSQLiteSession

    sid = "hist-page-session"
    session = EnhancedSQLiteSession(session_id=sid)
    try:
        items = []
        for idx in range(10):
            items.append({"role": "user", "content": f"Question {idx}"})
            items.append({"role": "assistant", "content": f"Answer {idx}"})
        await session.add_items(items)
        await session.set_title("Long session")
    finally:
        session.close()

    # Latest 6 blocks (indices 14..19)
    page1 = await api.get(f"/api/sessions/{sid}/history?limit=6")
    assert page1.status == 200
    body1 = await page1.json()
    assert body1["total"] == 20
    assert len(body1["blocks"]) == 6
    assert body1["omitted"] == 14
    assert body1["blocks"][0]["id"] == "h14"
    assert body1["blocks"][-1]["id"] == "h19"

    # Next older page before index 14 (indices 8..13)
    page2 = await api.get(f"/api/sessions/{sid}/history?before=14&limit=6")
    assert page2.status == 200
    body2 = await page2.json()
    assert len(body2["blocks"]) == 6
    assert body2["omitted"] == 8
    assert body2["blocks"][0]["id"] == "h8"
    assert body2["blocks"][-1]["id"] == "h13"

    # Final page before index 8 (indices 0..7)
    page3 = await api.get(f"/api/sessions/{sid}/history?before=8&limit=10")
    assert page3.status == 200
    body3 = await page3.json()
    assert len(body3["blocks"]) == 8
    assert body3["omitted"] == 0
    assert body3["blocks"][0]["id"] == "h0"

    missing = await api.get("/api/sessions/does-not-exist/history")
    assert missing.status == 404

    bad_before = await api.get(f"/api/sessions/{sid}/history?before=abc")
    assert bad_before.status == 400


@pytest.mark.asyncio
async def test_at_session_completion_and_expansion(api):
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.web.history import display_user_text
    from koder_agent.web.server import _expand_session_mentions

    s1 = EnhancedSQLiteSession(session_id="alpha-sess")
    s2 = EnhancedSQLiteSession(session_id="beta-sess")
    try:
        await s1.add_items(
            [
                {"role": "user", "content": "How does auth work?"},
                {"role": "assistant", "content": "Auth uses PKCE tokens."},
            ]
        )
        await s1.set_title("Auth investigation")
        await s2.add_items([{"role": "user", "content": "Fix CSS"}])
        await s2.set_title("Style polish")
    finally:
        s1.close()
        s2.close()

    # Discoverable @session: prefix
    resp_hint = await api.post("/api/complete", json={"text": "compare @ses"})
    assert resp_hint.status == 200
    hint_items = (await resp_hint.json())["items"]
    assert any(item["text"] == "@session:" for item in hint_items)

    # Filtered session list excluding current session
    resp_list = await api.post(
        "/api/complete",
        json={"text": "compare @session:auth", "session": "beta-sess"},
    )
    assert resp_list.status == 200
    list_items = (await resp_list.json())["items"]
    assert any(item["text"] == "@session:alpha-sess " for item in list_items)
    assert not any("beta-sess" in item["text"] for item in list_items)

    # Expansion inlines excerpt and display_user_text cleanly strips it back
    expanded = await _expand_session_mentions(
        "beta-sess", "Follow up on @session:alpha-sess please"
    )
    assert '<session id="alpha-sess" title="Auth investigation">' in expanded
    assert "Auth uses PKCE tokens." in expanded
    assert display_user_text(expanded) == "Follow up on @session:alpha-sess please"
