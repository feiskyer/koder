"""``/api/terminals``: PTY-backed shells, listing, renaming, WebSocket I/O and lifecycle."""

import asyncio
import base64
import json
import os
import time

import pytest
from aiohttp import WSCloseCode, WSMsgType, WSServerHandshakeError

from koder_agent.web.api import terminal as terminal_api

pytestmark = pytest.mark.skipif(
    not terminal_api.POSIX, reason="Terminal endpoints require a POSIX pseudo-terminal."
)


@pytest.fixture(autouse=True)
def _fast_shell(monkeypatch):
    """Use ``/bin/sh`` so test shells start quickly with predictable output."""
    monkeypatch.setenv("SHELL", "/bin/sh")


def _decode(frame: dict) -> str:
    return base64.b64decode(frame.get("data", "")).decode("utf-8", "replace")


async def _recv_frame(ws, *, timeout: float = 10.0) -> dict:
    message = await asyncio.wait_for(ws.receive(), timeout=timeout)
    assert message.type is WSMsgType.TEXT, f"Expected text frame, got {message}"
    return json.loads(message.data)


async def _read_until(ws, predicate, *, timeout: float = 10.0) -> tuple[str, list[dict]]:
    """Read WebSocket frames until ``predicate(accumulated_text, frames)`` becomes true."""
    deadline = time.monotonic() + timeout
    output = ""
    frames: list[dict] = []
    while True:
        remaining = deadline - time.monotonic()
        assert remaining > 0, f"Timed out waiting for terminal output. Received so far:\n{output!r}"
        frame = await _recv_frame(ws, timeout=remaining)
        frames.append(frame)
        if frame.get("type") in ("snapshot", "output"):
            output += _decode(frame)
        if predicate(output, frames):
            return output, frames


def _has_output_line(text: str, expected: str) -> bool:
    """True when ``expected`` appears on its own output line (not only echoed after a command)."""
    return any(line.strip() == expected for line in text.replace("\r", "\n").splitlines())


@pytest.mark.asyncio
async def test_create_list_rename_and_unknown_id_errors(api, tmp_path):
    other = tmp_path / "other-project"
    other.mkdir()

    first = await api.post("/api/terminals", json={"cols": 100, "rows": 30})
    second = await api.post("/api/terminals", json={"cwd": str(api.project)})
    third = await api.post(
        "/api/terminals", json={"cwd": str(other), "title": "  build\t\x07panel \n"}
    )

    assert [first.status, second.status, third.status] == [201, 201, 201]
    t1, t2, t3 = await first.json(), await second.json(), await third.json()
    assert t1["title"] == "sh" and t2["title"] == "sh 2" and t3["title"] == "build panel"
    assert t1["alive"] is True and t1["exit_code"] is None and isinstance(t1["pid"], int)
    assert t1["cwd"] == str(api.project.resolve()) and t3["cwd"] == str(other.resolve())

    # GET /api/terminals lists all or filters by ?cwd=.
    all_list = await (await api.get("/api/terminals")).json()
    proj_list = await (await api.get("/api/terminals", params={"cwd": str(api.project)})).json()
    other_list = await (await api.get("/api/terminals", params={"cwd": str(other)})).json()
    assert [t["id"] for t in all_list["terminals"]] == [t1["id"], t2["id"], t3["id"]]
    assert [t["id"] for t in proj_list["terminals"]] == [t1["id"], t2["id"]]
    assert [t["id"] for t in other_list["terminals"]] == [t3["id"]]

    # PATCH renames and sanitizes control characters / whitespace.
    renamed = await api.patch(f"/api/terminals/{t1['id']}", json={"title": "  deploy\x1b shell  "})
    assert renamed.status == 200
    assert (await renamed.json())["title"] == "deploy shell"

    # Validation refusals on POST and PATCH.
    bad = [
        await api.post("/api/terminals", json={"cols": "80"}),
        await api.post("/api/terminals", json={"rows": True}),
        await api.post("/api/terminals", json={"cwd": "relative/path"}),
        await api.post("/api/terminals", json={"title": "x" * 81}),
        await api.patch(f"/api/terminals/{t1['id']}", json={"title": "   \t\n  "}),
        await api.patch(f"/api/terminals/{t1['id']}", json={"title": "\x00\x07"}),
        await api.patch(f"/api/terminals/{t1['id']}", json={}),
        await api.patch(f"/api/terminals/{t1['id']}", json={"title": "a" * 81}),
    ]
    assert [r.status for r in bad] == [400] * len(bad)

    # Unknown terminal id -> 404 on PATCH and WebSocket attach.
    missing_patch = await api.patch("/api/terminals/does-not-exist", json={"title": "x"})
    missing_get_ws = await api.get("/api/terminals/does-not-exist/socket")
    assert (missing_patch.status, missing_get_ws.status) == (404, 404)
    with pytest.raises(WSServerHandshakeError) as exc_info:
        await api.ws_connect("/api/terminals/does-not-exist/socket")
    assert exc_info.value.status == 404


@pytest.mark.asyncio
async def test_websocket_io_resize_scrollback_snapshot_clear_and_exit_code(api, monkeypatch):
    monkeypatch.setenv("KODER_WEB_TOKEN", "should-never-reach-shell")
    created = await api.post("/api/terminals", json={"cols": 80, "rows": 24})
    assert created.status == 201
    term = await created.json()
    tid = term["id"]

    async with api.ws_connect(f"/api/terminals/{tid}/socket") as ws:
        # First frame is always a snapshot.
        first = await _recv_frame(ws)
        assert first["type"] == "snapshot"
        assert first["alive"] is True and first["exit_code"] is None

        # Malformed frames are ignored without breaking the session.
        await ws.send_str("not valid json")
        await ws.send_str(json.dumps([1, 2, 3]))
        await ws.send_str(json.dumps({"type": "resize", "cols": "bad", "rows": 24}))

        # Send command via JSON input frame and verify executed output marker appears.
        await ws.send_str(json.dumps({"type": "input", "data": "echo koder-terminal-ok\n"}))
        output, _ = await _read_until(
            ws, lambda text, _: _has_output_line(text, "koder-terminal-ok")
        )
        assert "koder-terminal-ok" in output

        # Verify KODER_WEB_TOKEN is stripped from the shell environment and binary input works.
        await ws.send_bytes(b'echo "TOK=${KODER_WEB_TOKEN:-empty}"\n')
        env_out, _ = await _read_until(ws, lambda text, _: _has_output_line(text, "TOK=empty"))
        assert "should-never-reach-shell" not in env_out

        # Resize the PTY and verify the shell sees the updated window dimensions.
        await ws.send_str(json.dumps({"type": "resize", "cols": 120, "rows": 40}))
        await ws.send_str(json.dumps({"type": "input", "data": "stty size\n"}))
        size_out, _ = await _read_until(ws, lambda text, _: _has_output_line(text, "40 120"))
        assert "40 120" in size_out

        # A second viewer attaching receives the scrollback snapshot containing earlier output.
        async with api.ws_connect(f"/api/terminals/{tid}/socket") as ws2:
            snap2 = await _recv_frame(ws2)
            assert snap2["type"] == "snapshot" and snap2["alive"] is True
            assert "koder-terminal-ok" in _decode(snap2)

        # Clear scrollback and confirm a fresh attach no longer gets the cleared marker.
        await ws.send_str(json.dumps({"type": "clear"}))
        await ws.send_str(json.dumps({"type": "input", "data": "echo after-clear\n"}))
        await _read_until(ws, lambda text, _: _has_output_line(text, "after-clear"))
        async with api.ws_connect(f"/api/terminals/{tid}/socket") as ws3:
            snap3 = await _recv_frame(ws3)
            snap3_text = _decode(snap3)
            assert snap3["type"] == "snapshot"
            assert "after-clear" in snap3_text
            assert "koder-terminal-ok" not in snap3_text

        # Exit the shell with status 3 and confirm the exit frame arrives.
        await ws.send_str(json.dumps({"type": "input", "data": "exit 3\n"}))
        _, exit_frames = await _read_until(
            ws, lambda _, frames: any(f.get("type") == "exit" for f in frames)
        )
        exit_frame = next(f for f in exit_frames if f.get("type") == "exit")
        assert exit_frame == {"type": "exit", "code": 3}

    # Ended terminal stays listed with alive=False and exit_code=3.
    listed = await (await api.get("/api/terminals")).json()
    ended = next(t for t in listed["terminals"] if t["id"] == tid)
    assert ended["alive"] is False and ended["exit_code"] == 3

    # Attaching to an ended terminal receives a snapshot with alive=False and exit_code=3.
    async with api.ws_connect(f"/api/terminals/{tid}/socket") as ws_after:
        snap = await _recv_frame(ws_after)
        assert snap["type"] == "snapshot"
        assert snap["alive"] is False and snap["exit_code"] == 3


@pytest.mark.asyncio
async def test_delete_kills_shell_closes_socket_and_removes_terminal(api):
    created = await api.post("/api/terminals", json={})
    assert created.status == 201
    term = await created.json()
    tid, pid = term["id"], term["pid"]

    async with api.ws_connect(f"/api/terminals/{tid}/socket") as ws:
        assert (await _recv_frame(ws))["type"] == "snapshot"

        deleted = await api.delete(f"/api/terminals/{tid}")
        assert deleted.status == 200
        assert await deleted.json() == {"ok": True, "removed": True}

        # The attached WebSocket is closed with GOING_AWAY.
        close_msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
        assert close_msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED)
        if close_msg.type is WSMsgType.CLOSE:
            assert close_msg.data == WSCloseCode.GOING_AWAY

    # Terminal is removed from the list and its process is gone.
    listed = await (await api.get("/api/terminals")).json()
    assert listed["terminals"] == []
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)

    # Deleting a missing/already-removed terminal is idempotent.
    again = await api.delete(f"/api/terminals/{tid}")
    assert again.status == 200 and await again.json() == {"ok": True, "removed": False}


@pytest.mark.asyncio
async def test_max_terminal_limit_returns_409_until_one_is_closed(api):
    ids = []
    for _ in range(terminal_api.MAX_TERMINALS):
        resp = await api.post("/api/terminals", json={})
        assert resp.status == 201, await resp.text()
        ids.append((await resp.json())["id"])

    overflow = await api.post("/api/terminals", json={})
    assert overflow.status == 409
    assert str(terminal_api.MAX_TERMINALS) in (await overflow.json())["error"]

    # Deleting one frees a slot for a new terminal.
    assert (await api.delete(f"/api/terminals/{ids[0]}")).status == 200
    reopened = await api.post("/api/terminals", json={})
    assert reopened.status == 201


@pytest.mark.asyncio
async def test_non_posix_platform_returns_501(api, monkeypatch):
    monkeypatch.setattr(terminal_api, "POSIX", False)

    assert (await api.get("/api/terminals")).status == 501
    assert (await api.post("/api/terminals", json={})).status == 501
    assert (await api.delete("/api/terminals/any")).status == 501
