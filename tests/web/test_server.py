"""Gateway requests: who may call, and what the session API returns without a runtime."""

import json

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from koder_agent.web.server import SUPERVISOR, create_app
from koder_agent.web.supervisor import Supervisor

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest_asyncio.fixture
async def client(tmp_path):
    project = tmp_path / "project"
    (project / "nested" / ".git").mkdir(parents=True)
    (project / ".hidden").mkdir()
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<!doctype html><title>Koder</title>")
    (static / "assets" / "app.js").write_text("console.log('koder')")
    app = create_app(
        Supervisor(log_dir=tmp_path / "logs"), token=TOKEN, cwd=str(project), static_dir=static
    )
    async with TestClient(TestServer(app)) as test_client:
        test_client.project = project
        yield test_client


@pytest.mark.asyncio
async def test_the_api_requires_the_launch_token(client):
    assert (await client.get("/api/bootstrap")).status == 401
    wrong = await client.get("/api/bootstrap", headers={"Authorization": "Bearer nope"})
    assert wrong.status == 401

    response = await client.get("/api/bootstrap", headers=AUTH)

    assert response.status == 200
    assert (await response.json())["cwd"] == str(client.project.resolve())


@pytest.mark.asyncio
async def test_the_launch_link_sets_a_cookie_that_signs_later_requests_in(client):
    bad = await client.get("/?token=wrong", allow_redirects=False)
    assert bad.status == 403

    response = await client.get(f"/?token={TOKEN}", allow_redirects=False)

    assert response.status == 302 and response.headers["Location"] == "/"
    cookie = response.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert (await client.get("/api/bootstrap")).status == 200  # The jar now carries it.


@pytest.mark.asyncio
async def test_a_launch_link_may_name_a_session_but_never_another_site(client):
    deep = await client.get(f"/s/2026-11-20T10:00:00.000?token={TOKEN}", allow_redirects=False)
    assert deep.status == 302 and deep.headers["Location"] == "/s/2026-11-20T10:00:00.000"

    origin = str(client.make_url("/")).rstrip("/")
    for path in ("//evil.example/", "/s/a/b", "/s/a%5Cb", "/other"):
        # Built by hand: a path starting with two slashes is not a relative URL.
        url = f"{origin}{path}?token={TOKEN}"
        async with client.session.get(url, allow_redirects=False) as response:
            assert response.status == 302 and response.headers["Location"] == "/", path


@pytest.mark.asyncio
async def test_requests_for_another_host_or_from_another_origin_are_refused(client):
    rebound = await client.get("/api/bootstrap", headers={**AUTH, "Host": "evil.example"})
    assert rebound.status == 403

    cross = await client.post(
        "/api/sessions", headers={**AUTH, "Origin": "http://evil.example"}, json={}
    )
    assert cross.status == 403

    fetch = await client.get("/api/bootstrap", headers={**AUTH, "Sec-Fetch-Site": "cross-site"})
    assert fetch.status == 403


@pytest.mark.asyncio
async def test_a_new_session_is_a_draft_until_it_is_used_and_can_be_deleted(client):
    created = await client.post("/api/sessions", headers=AUTH, json={"agent": "Explore"})
    assert created.status == 201
    session_id = (await created.json())["id"]

    listing = await (await client.get("/api/sessions", headers=AUTH)).json()
    draft = next(item for item in listing["sessions"] if item["id"] == session_id)
    assert (draft["state"], draft["live"], draft["agent"]) == ("draft", False, "Explore")
    assert draft["cwd"] == str(client.project.resolve())

    snapshot = await (await client.get(f"/api/sessions/{session_id}", headers=AUTH)).json()
    assert snapshot["state"] == "draft" and snapshot["snapshot"]["blocks"] == []

    assert (await client.delete(f"/api/sessions/{session_id}", headers=AUTH)).status == 200
    assert (await client.get(f"/api/sessions/{session_id}", headers=AUTH)).status == 404


@pytest.mark.asyncio
async def test_a_session_can_be_named_and_given_command_line_options(client):
    created = await client.post(
        "/api/sessions",
        headers=AUTH,
        json={"id": "release-prep", "args": ["--teammate-mode", "in-process", "--debug"]},
    )
    assert created.status == 201 and (await created.json())["id"] == "release-prep"
    draft = client.app[SUPERVISOR].drafts["release-prep"]
    assert draft.arguments("release-prep")[-3:] == ["--teammate-mode", "in-process", "--debug"]

    typed = await client.post(
        "/api/sessions",
        headers=AUTH,
        json={"args": "--append-system-prompt 'Be brief.'", "permission_mode": "plan"},
    )
    draft = client.app[SUPERVISOR].drafts[(await typed.json())["id"]]
    assert draft.args == ["--append-system-prompt", "Be brief."]
    assert draft.env == {"KODER_PERMISSION_MODE": "plan"}

    for bad in (
        {"id": "a/b"},
        {"args": ["--no-such-option"]},
        {"args": ["do", "this", "now"]},  # A prompt, not an option.
        {"args": ["--print", "summarize"]},
        {"args": ["--session", "other"]},
        {"args": "--name 'unterminated"},
        {"permission_mode": "root"},
    ):
        refused = await client.post("/api/sessions", headers=AUTH, json=bad)
        assert refused.status == 400, bad


@pytest.mark.asyncio
async def test_a_session_cannot_start_outside_an_existing_directory(client):
    relative = await client.post("/api/sessions", headers=AUTH, json={"cwd": "relative/path"})
    missing = await client.post(
        "/api/sessions", headers=AUTH, json={"cwd": str(client.project / "missing")}
    )

    assert relative.status == 400 and missing.status == 400
    assert "Not a directory" in (await missing.json())["error"]


@pytest.mark.asyncio
async def test_actions_on_a_session_that_is_not_running_say_so(client):
    interrupt = await client.post("/api/sessions/unknown/interrupt", headers=AUTH, json={})
    assert interrupt.status == 409
    assert (await interrupt.json())["error"] == "The session is not running."

    empty = await client.post("/api/sessions/unknown/submit", headers=AUTH, json={"text": "  "})
    assert empty.status == 400

    unknown = await client.post("/api/sessions/unknown/submit", headers=AUTH, json={"text": "hi"})
    assert unknown.status == 404


@pytest.mark.asyncio
async def test_the_directory_listing_shows_folders_and_marks_projects(client):
    response = await client.get("/api/fs/list", headers=AUTH, params={"path": str(client.project)})

    listing = await response.json()
    assert [(entry["name"], entry["project"]) for entry in listing["entries"]] == [("nested", True)]
    assert listing["parent"] == str(client.project.resolve().parent)


@pytest.mark.asyncio
async def test_the_client_is_served_with_client_routes_falling_back_to_the_app(client):
    index = await client.get("/")
    assert index.status == 200 and "<title>Koder</title>" in await index.text()

    asset = await client.get("/assets/app.js")
    assert asset.status == 200 and "immutable" in asset.headers["Cache-Control"]

    route = await client.get("/s/2026-11-20T10:00:00.000")
    assert route.status == 200 and "<title>Koder</title>" in await route.text()

    assert (await client.get("/assets/missing.js")).status == 404
    assert (await client.get("/../server.py")).status in {200, 404}  # Never a file outside.


@pytest.mark.asyncio
async def test_the_event_socket_answers_a_subscription_with_a_snapshot(client):
    created = await client.post("/api/sessions", headers=AUTH, json={})
    session_id = (await created.json())["id"]

    async with client.ws_connect("/api/events", headers=AUTH) as socket:
        await socket.send_json({"op": "subscribe", "session": session_id})
        snapshot = await socket.receive_json(timeout=5)
        await socket.send_json({"op": "subscribe", "session": "no-such-session"})
        gone = await socket.receive_json(timeout=5)
        await socket.send_json({"op": "ping"})
        pong = await socket.receive_json(timeout=5)

    assert (snapshot["type"], snapshot["session"], snapshot["state"]) == (
        "snapshot",
        session_id,
        "draft",
    )
    assert gone == {"type": "gone", "session": "no-such-session"}
    assert pong == {"type": "pong"}


async def _run_cli(client, payload):
    response = await client.post("/api/cli", headers=AUTH, json=payload)
    if response.status != 200:
        return response.status, (await response.json())["error"], None
    lines = [json.loads(line) for line in (await response.text()).splitlines() if line.strip()]
    output = "".join(line.get("out", "") for line in lines)
    return response.status, output, lines[-1].get("exit")


@pytest.mark.asyncio
async def test_a_koder_command_runs_here_and_its_output_is_streamed(client):
    status, output, code = await _run_cli(client, {"line": "koder config path"})
    assert (status, code) == (200, 0)
    assert output.strip().endswith(".koder/config.yaml")

    status, output, code = await _run_cli(client, {"args": ["completion", "klingon"]})
    assert status == 200 and code != 0  # The command's own failure is reported, not hidden.


@pytest.mark.asyncio
async def test_only_koder_commands_that_can_run_without_a_terminal_are_accepted(client):
    for payload, reason in (
        ({"line": ""}, "Type a koder command"),
        ({"line": "rm -rf /"}, "is not a koder command"),
        ({"line": "fix the tests"}, "is not a koder command"),
        ({"line": "web --port 1"}, "already"),
        ({"line": "config edit"}, "opens an editor"),
        ({"line": "mcp serve"}, "stdio"),
        ({"line": "doctor 'unterminated"}, "Could not read"),
    ):
        status, error, _ = await _run_cli(client, payload)
        assert status == 400 and reason in error, payload


@pytest.mark.asyncio
async def test_a_sessions_uncommitted_changes_and_one_files_diff_are_reported(client):
    import subprocess

    project = client.project
    git = ["git", "-C", str(project), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    (project / "kept.txt").write_text("one\ntwo\n")
    subprocess.run([*git, "add", "kept.txt"], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    (project / "kept.txt").write_text("one\nTWO\nthree\n")
    (project / "new file.txt").write_text("fresh\n")
    session_id = (await (await client.post("/api/sessions", headers=AUTH, json={})).json())["id"]

    changes = await (await client.get(f"/api/sessions/{session_id}/changes", headers=AUTH)).json()

    assert changes["repository"] is True and changes["branch"]
    files = {entry["path"]: entry for entry in changes["files"]}
    assert files["kept.txt"] == {"path": "kept.txt", "status": "M", "added": 2, "removed": 1}
    assert files["new file.txt"]["status"] == "untracked"

    tracked = await client.get(
        f"/api/sessions/{session_id}/changes", headers=AUTH, params={"path": "kept.txt"}
    )
    assert "-two" in (await tracked.json())["diff"] and "+TWO" in (await tracked.json())["diff"]
    fresh = await client.get(
        f"/api/sessions/{session_id}/changes", headers=AUTH, params={"path": "new file.txt"}
    )
    assert "+fresh" in (await fresh.json())["diff"]

    for outside in ("../secret", "/etc/passwd", "--output=/tmp/x"):
        refused = await client.get(
            f"/api/sessions/{session_id}/changes", headers=AUTH, params={"path": outside}
        )
        assert refused.status == 400, outside


@pytest.mark.asyncio
async def test_a_stored_session_can_be_renamed_and_is_listed_under_its_title(client):
    renamed = await client.patch(
        "/api/sessions/terminal-made", headers=AUTH, json={"title": "Quarterly cleanup"}
    )
    assert renamed.status == 200
    assert (await client.patch("/api/sessions/terminal-made", headers=AUTH, json={})).status == 400

    listing = await (await client.get("/api/sessions", headers=AUTH)).json()

    item = next(entry for entry in listing["sessions"] if entry["id"] == "terminal-made")
    assert (item["title"], item["state"], item["live"]) == ("Quarterly cleanup", "stored", False)


@pytest.mark.asyncio
async def test_a_session_a_terminal_is_driving_is_read_only_here(client):
    import subprocess
    import sys

    from koder_agent.harness import session_presence

    await client.patch("/api/sessions/terminal-made", headers=AUTH, json={"title": "In a terminal"})
    terminal = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        path = session_presence._path("terminal-made")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pid": terminal.pid, "kind": "terminal", "started_at": 1.0}))

        listing = await (await client.get("/api/sessions", headers=AUTH)).json()
        item = next(entry for entry in listing["sessions"] if entry["id"] == "terminal-made")
        snapshot = await (await client.get("/api/sessions/terminal-made", headers=AUTH)).json()
        refused = await client.post(
            "/api/sessions/terminal-made/submit", headers=AUTH, json={"text": "hello"}
        )

        assert item["held"] == {"kind": "terminal", "pid": terminal.pid}
        assert snapshot["held"] == {"kind": "terminal", "pid": terminal.pid}
        assert refused.status == 409
        assert f"pid {terminal.pid}" in (await refused.json())["error"]
        assert client.app[SUPERVISOR].live("terminal-made") is None
    finally:
        terminal.kill()
        terminal.wait()

    # Once the terminal is gone the claim is stale and the session reads as free.
    snapshot = await (await client.get("/api/sessions/terminal-made", headers=AUTH)).json()
    assert snapshot["held"] is None
