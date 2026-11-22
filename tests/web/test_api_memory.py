"""``/api/memory``: the instruction and memory files the runtime reads, and AutoDream's queue."""

import json
import os
import stat
import time

import pytest

from koder_agent.web.api import memory

MEMORY_TEXT = """---
type: feedback
description: Run tests with scripts/test.sh, not plain pytest
---
The runner isolates HOME.
"""


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


async def _files(client, **query):
    response = await client.get("/api/memory", params=query)
    payload = await response.json()
    assert response.status == 200, payload
    return {item["id"]: item for item in payload["files"]}


async def _read(client, file_id):
    response = await client.get("/api/memory/file", params={"id": file_id})
    return response.status, await response.json()


async def _save(client, file_id, text, **extra):
    response = await client.put("/api/memory/file", json={"id": file_id, "text": text, **extra})
    return response.status, await response.json()


# -- the list ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_empty_project_lists_the_instruction_files_it_could_have(api):
    payload = await (await api.get("/api/memory")).json()

    project, home = api.project.resolve(), api.home
    assert payload["cwd"] == str(project) and payload["home"] == str(home)
    assert payload["max_bytes"] == memory.MAX_FILE_BYTES
    assert [(item["id"], item["scope"], item["path"]) for item in payload["files"]] == [
        ("instructions:AGENTS.md", "project", str(project / "AGENTS.md")),
        ("instructions:~/.koder/AGENTS.md", "user", str(home / ".koder" / "AGENTS.md")),
        ("instructions:~/.agents/AGENTS.md", "user", str(home / ".agents" / "AGENTS.md")),
        ("instructions:.koder/AGENTS.md", "project", str(project / ".koder" / "AGENTS.md")),
        ("instructions:.agents/AGENTS.md", "project", str(project / ".agents" / "AGENTS.md")),
    ]
    for item in payload["files"]:
        assert item["kind"] == "instructions" and item["exists"] is False
        assert item["editable"] is True and item["deletable"] is False
        assert item["size"] is None and item["reason"] is None and item["link"] is None
    assert payload["auto_dream"] == {"state": None, "runs": [], "candidates": []}
    # Looking never creates a directory or a queue.
    assert not (home / ".koder").exists() and not (project / ".koder").exists()


@pytest.mark.asyncio
async def test_the_list_holds_memories_notes_and_what_agents_keep(api):
    project, home = api.project, api.home
    _write(project / "AGENTS.md", "# Project guide\n")
    _write(home / ".koder" / "memory" / "MEMORY.md", "- uv: prefers-uv.md\n")
    _write(home / ".koder" / "memory" / "prefers-uv.md", MEMORY_TEXT)
    _write(home / ".koder" / "memory" / "team" / "style.md", "No frontmatter here.\n")
    _write(home / ".koder" / "memory" / "team" / "MEMORY.md", "A nested index is not a memory.\n")
    _write(home / ".koder" / "memory" / "scratch.txt", "not markdown")
    _write(project / ".koder" / "memory" / "release.md", "---\ntype: project\n---\nShip Friday.\n")
    _write(project / ".koder" / "session-memory" / "notes.md", "# Session Title\n")
    _write(home / ".koder" / "agent-memory" / "reviewer" / "MEMORY.md", "Be strict.\n")
    _write(home / ".koder" / "agent-memory" / "reviewer" / "habits.md", "Reads tests first.\n")
    (project / ".koder" / "agent-memory" / "planner").mkdir(parents=True)
    _write(project / ".koder" / "agent-memory-local" / "scout" / "MEMORY.md", "Local only.\n")

    files = await _files(api)

    assert list(files)[5:] == [
        "memory:user:MEMORY.md",
        "memory:user:prefers-uv.md",
        "memory:user:team/style.md",
        "memory:project:release.md",
        "notes:project",
        "agent:user:reviewer/MEMORY.md",
        "agent:user:reviewer/habits.md",
        "agent:project:planner/MEMORY.md",
        "agent:local:scout/MEMORY.md",
    ]
    guide = files["instructions:AGENTS.md"]
    assert guide["exists"] and guide["size"] == len("# Project guide\n") and guide["modified"]
    index = files["memory:user:MEMORY.md"]
    assert (index["kind"], index["scope"], index["deletable"]) == ("index", "user", False)
    uv = files["memory:user:prefers-uv.md"]
    assert (uv["kind"], uv["label"], uv["type"]) == ("memory", "prefers-uv.md", "feedback")
    assert uv["description"] == "Run tests with scripts/test.sh, not plain pytest"
    assert uv["deletable"] is True and uv["path"] == str(home / ".koder/memory/prefers-uv.md")
    assert files["memory:user:team/style.md"]["type"] is None
    assert files["memory:project:release.md"]["scope"] == "project"
    assert files["memory:project:release.md"]["type"] == "project"
    notes = files["notes:project"]
    assert (notes["kind"], notes["label"]) == ("notes", ".koder/session-memory/notes.md")
    assert notes["deletable"] is True
    habits = files["agent:user:reviewer/habits.md"]
    assert (habits["scope"], habits["agent"], habits["store"]) == ("agent", "reviewer", "user")
    planner = files["agent:project:planner/MEMORY.md"]
    assert planner["exists"] is False and planner["editable"] and not planner["deletable"]
    assert files["agent:local:scout/MEMORY.md"]["store"] == "local"


@pytest.mark.asyncio
async def test_the_list_is_about_the_project_the_request_names(api, tmp_path):
    other = tmp_path / "other"
    _write(other / ".koder" / "memory" / "only-here.md", "x\n")

    files = await _files(api, cwd=str(other))
    refused = await api.get("/api/memory", params={"cwd": str(tmp_path / "missing")})

    assert "memory:project:only-here.md" in files
    assert files["instructions:AGENTS.md"]["path"] == str(other.resolve() / "AGENTS.md")
    assert refused.status == 400


@pytest.mark.asyncio
async def test_a_file_that_is_both_user_and_project_level_is_listed_once(api):
    _write(api.home / ".koder" / "memory" / "shared.md", "x\n")

    files = await _files(api, cwd=str(api.home))

    paths = [os.path.realpath(item["path"]) for item in files.values()]
    assert len(paths) == len(set(paths))
    assert "memory:user:shared.md" in files and "memory:project:shared.md" not in files
    assert [item_id for item_id in files if item_id.startswith("instructions:")] == [
        "instructions:AGENTS.md",
        "instructions:.koder/AGENTS.md",
        "instructions:.agents/AGENTS.md",
    ]


# -- reading ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_returns_the_text_and_the_revision_a_save_names(api):
    _write(api.project / "AGENTS.md", "# Guide\n")

    status, payload = await _read(api, "instructions:AGENTS.md")
    missing_status, missing = await _read(api, "instructions:~/.agents/AGENTS.md")

    assert status == 200 and payload["text"] == "# Guide\n"
    assert payload["revision"].startswith("sha256:") and payload["file"]["exists"] is True
    assert missing_status == 200
    assert (missing["text"], missing["revision"]) == ("", None)
    assert missing["file"]["exists"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_id",
    [
        "instructions:../AGENTS.md",
        "memory:user:../../../etc/passwd",
        "memory:user:not-listed.md",
        "/etc/passwd",
        "agent:user:nobody/MEMORY.md",
    ],
)
async def test_only_a_file_of_the_list_can_be_read_written_or_deleted(api, file_id):
    (api.home / ".koder" / "memory").mkdir(parents=True)

    read_status, _ = await _read(api, file_id)
    save_status, _ = await _save(api, file_id, "planted")
    deleted = await api.delete("/api/memory/file", params={"id": file_id})

    assert [read_status, save_status, deleted.status] == [404, 404, 404]
    assert list((api.home / ".koder" / "memory").iterdir()) == []
    assert not (api.home / ".koder" / "agent-memory").exists()


@pytest.mark.asyncio
async def test_a_request_without_an_id_is_refused(api):
    read = await api.get("/api/memory/file")
    save = await api.put("/api/memory/file", json={"text": "x"})
    delete = await api.delete("/api/memory/file")

    assert [read.status, save.status, delete.status] == [400, 400, 400]


@pytest.mark.asyncio
async def test_a_file_that_is_not_text_or_too_large_stays_closed(api, monkeypatch):
    _write(api.project / "AGENTS.md", "x" * 2000)
    (api.home / ".koder").mkdir()
    (api.home / ".koder" / "AGENTS.md").write_bytes(b"\xff\xfe binary")
    monkeypatch.setattr(memory, "MAX_FILE_BYTES", 1024)

    files = await _files(api)
    large_status, large = await _read(api, "instructions:AGENTS.md")
    binary_status, binary = await _read(api, "instructions:~/.koder/AGENTS.md")
    save_status, _ = await _save(api, "instructions:AGENTS.md", "small")
    big_status, big = await _save(api, "instructions:.koder/AGENTS.md", "y" * 1025)

    assert files["instructions:AGENTS.md"]["editable"] is False
    assert files["instructions:AGENTS.md"]["reason"] == "The file is larger than 1 KiB."
    assert large_status == 409 and large["error"] == "The file is larger than 1 KiB."
    assert binary_status == 409 and "not UTF-8" in binary["error"]
    assert save_status == 409 and big_status == 413 and "1 KiB" in big["error"]
    assert not (api.project / ".koder").exists()


# -- writing ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_save_creates_a_missing_file_with_the_usual_mode(api):
    umask = os.umask(0)
    os.umask(umask)

    status, payload = await _save(
        api, "instructions:~/.agents/AGENTS.md", "Be brief.\n", expected=None
    )

    created = api.home / ".agents" / "AGENTS.md"
    assert status == 200, payload
    assert created.read_text() == "Be brief.\n"
    assert stat.S_IMODE(created.stat().st_mode) == 0o666 & ~umask
    assert payload["file"]["exists"] is True and payload["file"]["size"] == 10
    assert (
        payload["revision"] == (await _read(api, "instructions:~/.agents/AGENTS.md"))[1]["revision"]
    )
    assert sorted(path.name for path in created.parent.iterdir()) == ["AGENTS.md"]


@pytest.mark.asyncio
async def test_save_replaces_the_text_and_keeps_the_mode_and_line_endings(api):
    guide = api.project / "AGENTS.md"
    guide.write_bytes(b"# Guide\r\nline\r\n")
    guide.chmod(0o640)
    _, opened = await _read(api, "instructions:AGENTS.md")

    status, saved = await _save(
        api, "instructions:AGENTS.md", "# Guide\nedited\n", expected=opened["revision"]
    )

    assert status == 200, saved
    assert guide.read_bytes() == b"# Guide\r\nedited\r\n"
    assert stat.S_IMODE(guide.stat().st_mode) == 0o640
    assert saved["revision"] != opened["revision"]
    assert sorted(path.name for path in api.project.iterdir()) == ["AGENTS.md"]


@pytest.mark.asyncio
async def test_a_save_made_from_an_old_version_is_a_conflict_until_it_overwrites(api):
    guide = _write(api.project / "AGENTS.md", "first\n")
    _, opened = await _read(api, "instructions:AGENTS.md")
    guide.write_text("changed in the terminal\n")

    stale_status, stale = await _save(
        api, "instructions:AGENTS.md", "mine\n", expected=opened["revision"]
    )
    assert stale_status == 409 and "changed on disk" in stale["error"]
    assert guide.read_text() == "changed in the terminal\n"

    # A file that appeared, or went away, since it was opened is a conflict too.
    appeared_status, _ = await _save(api, "instructions:AGENTS.md", "mine\n", expected=None)
    guide.unlink()
    vanished_status, _ = await _save(
        api, "instructions:AGENTS.md", "mine\n", expected=opened["revision"]
    )
    assert [appeared_status, vanished_status] == [409, 409] and not guide.exists()

    forced_status, _ = await _save(api, "instructions:AGENTS.md", "mine\n")
    assert forced_status == 200 and guide.read_text() == "mine\n"


@pytest.mark.asyncio
async def test_save_refuses_what_is_not_text(api):
    not_text = await api.put("/api/memory/file", json={"id": "instructions:AGENTS.md", "text": 5})
    lone = await api.put(
        "/api/memory/file", data=b'{"id": "instructions:AGENTS.md", "text": "\\ud800"}'
    )
    bad_expected = await api.put(
        "/api/memory/file", json={"id": "instructions:AGENTS.md", "text": "x", "expected": 7}
    )

    assert [not_text.status, lone.status, bad_expected.status] == [400, 400, 400]
    assert not (api.project / "AGENTS.md").exists()


@pytest.mark.asyncio
async def test_a_link_out_of_the_project_is_listed_but_stays_closed(api, tmp_path):
    outside = _write(tmp_path / "outside" / "secret.md", "not yours\n")
    (api.project / "AGENTS.md").symlink_to(outside)
    shared = tmp_path / "outside" / "shared-memory"
    _write(shared / "fact.md", "elsewhere\n")
    (api.project / ".koder").mkdir()
    (api.project / ".koder" / "memory").symlink_to(shared, target_is_directory=True)

    files = await _files(api)
    read_status, read = await _read(api, "instructions:AGENTS.md")
    save_status, _ = await _save(api, "instructions:AGENTS.md", "overwritten")
    fact_status, _ = await _save(api, "memory:project:fact.md", "overwritten")
    deleted = await api.delete("/api/memory/file", params={"id": "memory:project:fact.md"})

    guide = files["instructions:AGENTS.md"]
    assert guide["editable"] is False and guide["link"] == str(outside.resolve())
    assert "outside" in guide["reason"] and str(api.project.resolve()) in guide["reason"]
    assert files["memory:project:fact.md"]["editable"] is False
    assert files["memory:project:fact.md"]["deletable"] is False
    assert [read_status, save_status, fact_status, deleted.status] == [409, 409, 409, 409]
    assert read["error"] == guide["reason"]
    assert (
        outside.read_text() == "not yours\n" and (shared / "fact.md").read_text() == "elsewhere\n"
    )


@pytest.mark.asyncio
async def test_a_link_that_stays_inside_the_project_is_edited_through(api):
    target = _write(api.project / "docs" / "guide.md", "shared guide\n")
    link = api.project / "AGENTS.md"
    link.symlink_to(target)

    files = await _files(api)
    status, saved = await _save(api, "instructions:AGENTS.md", "edited through the link\n")

    assert files["instructions:AGENTS.md"]["editable"] is True
    assert files["instructions:AGENTS.md"]["link"] == str(target.resolve())
    assert status == 200, saved
    assert link.is_symlink() and target.read_text() == "edited through the link\n"


# -- deleting ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deleting_a_memory_also_drops_its_line_from_the_index(api):
    folder = api.home / ".koder" / "memory"
    _write(
        folder / "MEMORY.md",
        "# Index\n- Prefers uv: prefers-uv.md\n* Old style: ./old.md\n- Mentions old.md: other.md\n",
    )
    _write(folder / "prefers-uv.md", MEMORY_TEXT)
    _write(folder / "old.md", "old\n")
    _write(folder / "other.md", "other\n")

    first = await api.delete("/api/memory/file", params={"id": "memory:user:old.md"})
    second = await api.delete("/api/memory/file", params={"id": "memory:user:other.md"})
    again = await api.delete("/api/memory/file", params={"id": "memory:user:old.md"})

    assert first.status == 200 and await first.json() == {"ok": True, "index_updated": True}
    assert second.status == 200 and (await second.json())["index_updated"] is True
    assert again.status == 404
    assert (folder / "MEMORY.md").read_text() == "# Index\n- Prefers uv: prefers-uv.md\n"
    assert sorted(path.name for path in folder.iterdir()) == ["MEMORY.md", "prefers-uv.md"]


@pytest.mark.asyncio
async def test_notes_and_agent_files_can_be_deleted_but_instructions_and_the_index_cannot(api):
    _write(api.project / "AGENTS.md", "guide\n")
    _write(api.project / ".koder" / "memory" / "MEMORY.md", "index\n")
    notes = _write(api.project / ".koder" / "session-memory" / "notes.md", "notes\n")
    kept = _write(api.home / ".koder" / "agent-memory" / "reviewer" / "habits.md", "habits\n")

    async def delete(file_id):
        return (await api.delete("/api/memory/file", params={"id": file_id})).status

    assert await delete("instructions:AGENTS.md") == 409
    assert await delete("memory:project:MEMORY.md") == 409
    assert await delete("agent:user:reviewer/MEMORY.md") == 409  # Listed, but not there yet.
    assert await delete("notes:project") == 200
    assert await delete("agent:user:reviewer/habits.md") == 200
    assert (api.project / "AGENTS.md").exists() and not notes.exists() and not kept.exists()
    assert (await api.delete("/api/memory/file", params={"id": "notes:project"})).status == 404


# -- AutoDream --------------------------------------------------------------------


def _stage(client, **payload):
    from koder_agent.harness.memory.candidates import default_memory_candidate_store

    body = {"type": "project", "description": "Releases ship on Fridays", "content": "Ship Friday."}
    body.update(payload)
    return default_memory_candidate_store().stage(
        body,
        storage_scope="user" if body["type"] == "user" else "project",
        origin_project_root=str(client.project.resolve()),
        origin_session_id="2026-03-02T09:00:00.000",
    )


@pytest.mark.asyncio
async def test_autodream_reports_its_counters_and_latest_runs(api):
    from koder_agent.harness.tasks.storage import TaskStorage

    folder = api.home / ".koder"
    folder.mkdir()
    finished = time.time() - 3600
    (folder / "auto_dream_state.json").write_text(
        json.dumps({"last_dream_time": finished, "session_count": 2, "dream_count": 7})
    )
    storage = TaskStorage(folder / "tasks" / "auto-dream")
    for number in range(1, 8):
        task = storage.create("AutoDream memory consolidation", metadata={"kind": "auto-dream"})
        storage.update(
            task.id,
            status="failed" if number == 7 else "completed",
            metadata={
                "memories_written": number,
                "memory_candidates_staged": 1,
                "errors": ["extraction_error: boom"] if number == 7 else [],
            },
        )
    (folder / "tasks" / "auto-dream" / "9.json").write_text("{damaged")

    dream = (await (await api.get("/api/memory")).json())["auto_dream"]

    assert dream["state"]["sessions_since"] == 2 and dream["state"]["runs"] == 7
    assert dream["state"]["last_run"].endswith("+00:00")
    assert [run["id"] for run in dream["runs"]] == ["7", "6", "5", "4"]
    assert dream["runs"][0] == {
        "id": "7",
        "status": "failed",
        "started_at": dream["runs"][0]["started_at"],
        "finished_at": None,
        "memories_written": 7,
        "memory_candidates_staged": 1,
        "skill_candidates_staged": 0,
        "errors": ["extraction_error: boom"],
    }


@pytest.mark.asyncio
async def test_a_damaged_state_file_reads_as_no_state(api):
    (api.home / ".koder").mkdir()
    (api.home / ".koder" / "auto_dream_state.json").write_text("[1, 2")

    dream = (await (await api.get("/api/memory")).json())["auto_dream"]

    assert dream == {"state": None, "runs": [], "candidates": []}


@pytest.mark.asyncio
async def test_a_staged_memory_is_listed_shown_and_written_when_approved(api):
    record = _stage(api)

    listed = (await (await api.get("/api/memory")).json())["auto_dream"]["candidates"]
    shown = await (await api.get(f"/api/memory/candidates/{record.id}")).json()
    approved = await api.post(f"/api/memory/candidates/{record.id}/approve")
    result = await approved.json()

    assert listed == [
        {
            "id": record.id,
            "kind": "memory",
            "state": "pending",
            "created_at": record.created_at,
            "scope": "project",
            "project": str(api.project.resolve()),
            "session": "2026-03-02T09:00:00.000",
            "type": "project",
            "name": None,
            "description": "Releases ship on Fridays",
        }
    ]
    assert shown["candidate"]["text"] == "Ship Friday." and shown["candidate"]["id"] == record.id
    assert approved.status == 200, result
    written = api.project / ".koder" / "memory" / f"auto-dream-{record.id}.md"
    assert result == {
        "ok": True,
        "kind": "memory",
        "status": "approved",
        "path": str(written.resolve()),
    }
    assert "Ship Friday." in written.read_text()
    after = await (await api.get("/api/memory")).json()
    assert after["auto_dream"]["candidates"] == []
    entry = next(item for item in after["files"] if item["kind"] == "memory")
    assert entry["id"] == f"memory:project:auto-dream-{record.id}.md"
    assert entry["description"] == "Releases ship on Fridays"
    # It was decided; a second answer has nothing to act on.
    assert (await api.post(f"/api/memory/candidates/{record.id}/approve")).status == 404
    assert (await api.post(f"/api/memory/candidates/{record.id}/reject")).status == 404


@pytest.mark.asyncio
async def test_a_rejected_candidate_leaves_the_queue_and_writes_nothing(api):
    record = _stage(api, type="user", description="Prefers short answers", content="Keep it short.")

    rejected = await api.post(f"/api/memory/candidates/{record.id}/reject")

    assert rejected.status == 200 and await rejected.json() == {"ok": True}
    assert (await (await api.get("/api/memory")).json())["auto_dream"]["candidates"] == []
    assert not (api.home / ".koder" / "memory").exists()
    assert (await api.get(f"/api/memory/candidates/{record.id}")).status == 404


@pytest.mark.asyncio
async def test_an_approval_that_cannot_be_written_is_a_conflict(api, tmp_path):
    record = _stage(api)
    api.project.rename(tmp_path / "moved")

    response = await api.post(
        f"/api/memory/candidates/{record.id}/approve", params={"cwd": str(tmp_path)}
    )

    assert response.status == 409
    assert "origin project root is unavailable" in (await response.json())["error"]


@pytest.mark.asyncio
async def test_unknown_candidates_are_refused_without_creating_a_queue(api):
    unknown = "0" * 64

    statuses = [
        (await api.get(f"/api/memory/candidates/{unknown}")).status,
        (await api.post(f"/api/memory/candidates/{unknown}/approve")).status,
        (await api.post(f"/api/memory/candidates/{unknown}/reject")).status,
        (await api.post("/api/memory/candidates/not-an-id/approve")).status,
    ]

    assert statuses == [404, 404, 404, 404]
    assert not (api.home / ".koder").exists()
