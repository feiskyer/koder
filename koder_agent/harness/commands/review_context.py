"""Shared local session and git context helpers for local helper commands."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from koder_agent.utils.client import get_model_name


@dataclass(frozen=True)
class GitReviewContext:
    """Git evidence used by the session-aware advisor."""

    repo_root: Path
    base_range: str
    git_status: str
    files_modified: str
    commits: str
    diff_content: str


def collect_git_review_context(cwd: Path | None = None) -> GitReviewContext | None:
    repo_cwd = (cwd or Path.cwd()).resolve()

    def git(args: list[str], *, directory: Path = repo_cwd):
        return subprocess.run(
            ["git", *args], cwd=directory, capture_output=True, text=True, timeout=30
        )

    root = git(["rev-parse", "--show-toplevel"])
    if root.returncode or not root.stdout.strip():
        return None
    repo_root = Path(root.stdout.strip())
    origin = git(["rev-parse", "--verify", "origin/HEAD"], directory=repo_root)
    base_range = "origin/HEAD..." if origin.returncode == 0 else "HEAD"

    def output(args: list[str], empty: str = "") -> str:
        result = git(args, directory=repo_root)
        return (
            result.stdout.strip() or empty
            if result.returncode == 0
            else result.stderr.strip() or empty
        )

    return GitReviewContext(
        repo_root=repo_root,
        base_range=base_range,
        git_status=output(["status", "--short"], "Clean working tree."),
        files_modified=output(["diff", "--name-only", base_range], "No files changed."),
        commits=output(["log", "--no-decorate", "--oneline", base_range], "No branch commits."),
        diff_content=output(["diff", "--no-ext-diff", "--no-textconv", base_range]),
    )


@dataclass(frozen=True)
class LocalReviewContext:
    """Collected session transcript and pending git context for local helpers."""

    current_model: str
    session_transcript: str
    session_message_count: int
    git_context: GitReviewContext | None


def flatten_session_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            else:
                text = flatten_session_text(item)
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text.strip()
    return ""


def session_transcript_from_items(session_items: list[dict[str, Any]] | None) -> tuple[str, int]:
    if not session_items:
        return "", 0
    lines: list[str] = []
    count = 0
    for item in session_items:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        if role not in {"user", "assistant"}:
            continue
        text = flatten_session_text(item.get("content"))
        if text:
            lines.append(f"{role}: {text}")
            count += 1
    return "\n".join(lines).strip(), count


def collect_local_review_context(
    *,
    cwd: Path | None = None,
    session_items: list[dict[str, Any]] | None = None,
) -> LocalReviewContext:
    session_transcript, session_message_count = session_transcript_from_items(session_items)
    git_context = collect_git_review_context(cwd)
    return LocalReviewContext(
        current_model=get_model_name(),
        session_transcript=session_transcript,
        session_message_count=session_message_count,
        git_context=git_context,
    )
