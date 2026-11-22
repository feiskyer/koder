"""Live subagent transcripts, background task controls, and team shared task boards."""

from __future__ import annotations

import json
import re
from contextlib import suppress
from pathlib import Path
from typing import Any

from aiohttp import web

from koder_agent.harness.paths import harness_home_dir, tasks_root_dir, teams_root_dir

from .. import store
from ..http import SUPERVISOR, ApiError, blocking, json_response, read_json
from ..supervisor import SessionError

_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_OUTPUT_TAIL_BYTES = 24 * 1024


def _agents_root() -> Path:
    return harness_home_dir() / "agents"


def _read_tail(path: Path, max_bytes: int = _OUTPUT_TAIL_BYTES) -> str:
    if not path.is_file() or path.is_symlink():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            raw = handle.read(max_bytes)
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _read_agent_records() -> list[dict[str, Any]]:
    root = _agents_root()
    if not root.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("agent-*.json")):
        if path.is_symlink():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("id"):
            continue
        agent_id = str(data["id"])
        output_file = root / f"{agent_id}.output"
        records.append(
            {
                "id": agent_id,
                "profile": str(data.get("profile") or "agent"),
                "session_id": str(data.get("session_id") or f"subagent-{agent_id}"),
                "description": data.get("description"),
                "prompt": data.get("prompt"),
                "state": str(data.get("state") or "completed"),
                "error": data.get("error"),
                "summary": data.get("summary"),
                "origin_cwd": data.get("origin_cwd"),
                "created_at": data.get("created_at"),
                "updated_at": data.get("updated_at"),
                "output_tail": _read_tail(output_file),
            }
        )
    records.sort(
        key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""), reverse=True
    )
    return records


async def _ensure_session_exists(request: web.Request) -> str:
    session_id = request.match_info["id"]
    supervisor = request.app[SUPERVISOR]
    if (
        session_id in supervisor.sessions
        or session_id in supervisor.drafts
        or await store.session_summary(session_id) is not None
    ):
        return session_id
    raise ApiError(404, "No such session.")


async def list_subagents(request: web.Request) -> web.Response:
    """Persisted subagent records and internal ``subagent-*`` sessions."""
    await _ensure_session_exists(request)
    records = await blocking(_read_agent_records)
    by_session: dict[str, dict[str, Any]] = {r["session_id"]: r for r in records}

    stored = await store.list_sessions(include_internal=True)
    items: list[dict[str, Any]] = list(records)
    for sess in stored:
        sid = str(sess.get("id") or "")
        if not sid.startswith("subagent-"):
            continue
        if sid in by_session:
            by_session[sid]["messages"] = sess.get("messages", 0)
            continue
        raw_id = sid.removeprefix("subagent-")
        items.append(
            {
                "id": raw_id,
                "profile": sess.get("agent") or "subagent",
                "session_id": sid,
                "description": sess.get("title") or raw_id,
                "state": "completed",
                "summary": None,
                "origin_cwd": sess.get("cwd"),
                "created_at": sess.get("created_at"),
                "updated_at": sess.get("updated_at"),
                "messages": sess.get("messages", 0),
                "output_tail": "",
            }
        )
    items.sort(
        key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""), reverse=True
    )
    return json_response({"subagents": items[:50]})


def _resolve_subagent(
    agent_id: str, records: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str]:
    for record in records:
        if record["id"] == agent_id or record["session_id"] == agent_id:
            return record, record["session_id"]
    if agent_id.startswith("subagent-"):
        return None, agent_id
    return None, f"subagent-{agent_id}"


async def get_subagent(request: web.Request) -> web.Response:
    """Transcript blocks and live output tail for a single subagent."""
    await _ensure_session_exists(request)
    agent_id = request.match_info["agent_id"]
    if not _SAFE_ID.fullmatch(agent_id):
        raise ApiError(400, "Invalid subagent identifier.")

    records = await blocking(_read_agent_records)
    record, child_session_id = _resolve_subagent(agent_id, records)
    blocks, omitted = await store.stored_history(child_session_id)
    # Also try raw id as session id when caller passed a team/direct session id.
    if not blocks and child_session_id != agent_id:
        alt_blocks, alt_omitted = await store.stored_history(agent_id)
        if alt_blocks:
            blocks, omitted, child_session_id = alt_blocks, alt_omitted, agent_id

    output_tail = record.get("output_tail", "") if record else ""
    return json_response(
        {
            "agent_id": record["id"] if record else agent_id,
            "session_id": child_session_id,
            "record": record,
            "blocks": blocks,
            "omitted": omitted,
            "output_tail": output_tail,
        }
    )


async def post_subagent_followup(request: web.Request) -> web.Response:
    """Send a follow-up prompt directly to a live background subagent or route via parent."""
    session_id = await _ensure_session_exists(request)
    agent_id = request.match_info["agent_id"]
    if not _SAFE_ID.fullmatch(agent_id):
        raise ApiError(400, "Invalid subagent identifier.")
    body = await read_json(request)
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        raise ApiError(400, "A follow-up prompt is required.")
    label = str(body.get("label") or agent_id).strip()

    supervisor = request.app[SUPERVISOR]
    live = supervisor.live(session_id)
    if live is not None and live.snapshot.ready is not None:
        with suppress(SessionError):
            reply = await live.rpc("subagent_followup", {"agent_id": agent_id, "prompt": prompt})
            if isinstance(reply, dict) and reply.get("ok"):
                return json_response(reply)

    # Route cleanly through the parent session when the child is completed/synchronous.
    from ..server import _ensure

    session = await _ensure(request)
    routed_text = f"Follow up with subagent {label} ({agent_id}):\n{prompt}"
    session.send({"type": "submit", "text": routed_text, "images": []})
    return json_response({"ok": True, "routed": "parent", "agent_id": agent_id})


async def list_tasks(request: web.Request) -> web.Response:
    """Live background shells & background agent tasks with streaming output tails."""
    session_id = await _ensure_session_exists(request)
    supervisor = request.app[SUPERVISOR]
    live = supervisor.live(session_id)

    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    is_live = live is not None and live.snapshot.ready is not None
    if is_live:
        with suppress(SessionError):
            live_tasks = await live.rpc("background_tasks", {})
            if isinstance(live_tasks, list):
                for item in live_tasks:
                    if isinstance(item, dict) and item.get("id"):
                        seen_ids.add(str(item["id"]))
                        tasks.append(item)

    # Merge any persisted background agent records from disk not already reported live.
    for record in await blocking(_read_agent_records):
        if record["id"] in seen_ids:
            continue
        tasks.append(
            {
                "id": record["id"],
                "kind": "agent",
                "title": record.get("description") or record["profile"],
                "profile": record["profile"],
                "session_id": record["session_id"],
                "status": record["state"],
                "exit_code": None,
                "started_at": record.get("created_at"),
                "updated_at": record.get("updated_at"),
                "output": record.get("output_tail", ""),
                "summary": record.get("summary"),
                "can_stop": is_live and record["state"] in {"in_progress", "running", "pending"},
            }
        )
    return json_response({"live": is_live, "tasks": tasks})


async def stop_task(request: web.Request) -> web.Response:
    """Interactively stop a running background shell or background agent."""
    session_id = await _ensure_session_exists(request)
    task_id = request.match_info["task_id"]
    if not _SAFE_ID.fullmatch(task_id):
        raise ApiError(400, "Invalid task identifier.")
    body = await read_json(request) if request.can_read_body else {}
    kind = str((body or {}).get("kind") or "")

    live = request.app[SUPERVISOR].live(session_id)
    if live is None or live.snapshot.ready is None:
        raise ApiError(409, "The session is not currently running.")
    try:
        result = await live.rpc("stop_background_task", {"id": task_id, "kind": kind})
    except SessionError as error:
        message = str(error)
        status = 404 if "not found" in message.lower() else 400
        raise ApiError(status, message) from error
    return json_response(result if isinstance(result, dict) else {"ok": True})


def _read_teams(session_id: str) -> list[dict[str, Any]]:
    t_root = teams_root_dir()
    tk_root = tasks_root_dir()
    if not t_root.is_dir():
        return []
    teams: list[dict[str, Any]] = []
    for team_dir in sorted(t_root.iterdir()):
        if not team_dir.is_dir() or team_dir.name.startswith("."):
            continue
        config_path = team_dir / "config.json"
        if not config_path.is_file() or config_path.is_symlink():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(config, dict) or not config.get("id"):
            continue
        team_id = str(config["id"])
        # Read shared tasks under ~/.koder/tasks/<team_id>/*.json
        tasks: list[dict[str, Any]] = []
        task_dir = tk_root / team_id
        if task_dir.is_dir():
            task_files = sorted(
                task_dir.glob("*.json"),
                key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem),
            )
            for tf in task_files:
                if tf.is_symlink():
                    continue
                try:
                    tdata = json.loads(tf.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(tdata, dict) and tdata.get("id"):
                    tasks.append(
                        {
                            "id": str(tdata["id"]),
                            "subject": str(tdata.get("subject") or tdata.get("title") or ""),
                            "description": str(tdata.get("description") or ""),
                            "status": str(tdata.get("status") or "pending"),
                            "owner": tdata.get("owner"),
                            "blocks": list(tdata.get("blocks") or []),
                            "blocked_by": list(tdata.get("blocked_by") or []),
                            "active_form": tdata.get("active_form"),
                            "updated_at": tdata.get("updated_at"),
                        }
                    )

        # Read recent team history lines if available
        history: list[dict[str, Any]] = []
        history_path = team_dir / "history.jsonl"
        if history_path.is_file() and not history_path.is_symlink():
            try:
                lines = history_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                    -30:
                ]
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        if isinstance(entry, dict):
                            history.append(entry)
                    except ValueError:
                        continue
            except OSError:
                pass

        members = []
        for member in config.get("members") or []:
            if not isinstance(member, dict):
                continue
            members.append(
                {
                    "agent_id": str(member.get("agent_id") or ""),
                    "name": str(member.get("name") or ""),
                    "agent_type": member.get("agent_type"),
                    "model": member.get("model"),
                    "color": member.get("color"),
                    "session_id": member.get("session_id"),
                    "is_active": bool(member.get("is_active", False)),
                    "joined_at": member.get("joined_at"),
                }
            )

        lead_session = config.get("lead_session_id")
        teams.append(
            {
                "id": team_id,
                "name": str(config.get("name") or team_id),
                "description": config.get("description"),
                "lead_agent_id": config.get("lead_agent_id"),
                "lead_session_id": lead_session,
                "is_current_session": bool(lead_session and lead_session == session_id),
                "created_at": config.get("created_at"),
                "members": members,
                "tasks": tasks,
                "history": history,
            }
        )

    teams.sort(
        key=lambda item: (
            not item["is_current_session"],
            not any(m["is_active"] for m in item["members"]),
            -(len(item["tasks"])),
            str(item.get("created_at") or ""),
        )
    )
    return teams


async def get_team_board(request: web.Request) -> web.Response:
    """Teams, member rosters, and shared task boards from ``~/.koder/teams`` & ``tasks``."""
    session_id = await _ensure_session_exists(request)
    teams = await blocking(_read_teams, session_id)
    return json_response({"teams": teams})


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/sessions/{id}/subagents", list_subagents)
    routes.add_get("/api/sessions/{id}/subagents/{agent_id}", get_subagent)
    routes.add_post("/api/sessions/{id}/subagents/{agent_id}/followup", post_subagent_followup)
    routes.add_get("/api/sessions/{id}/tasks", list_tasks)
    routes.add_post("/api/sessions/{id}/tasks/{task_id}/stop", stop_task)
    routes.add_get("/api/sessions/{id}/team", get_team_board)
