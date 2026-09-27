import sys
import types
from pathlib import Path

import pytest

# Stub litellm before importing koder_agent to avoid optional dependency issues
if "litellm" not in sys.modules:
    litellm_stub = types.ModuleType("litellm")
    litellm_stub.model_cost = {}
    sys.modules["litellm"] = litellm_stub

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from koder_agent.harness.permissions.path_policy import evaluate_path_access


def test_path_policy_blocks_outside_workspace_delete():
    result = evaluate_path_access("/tmp", operation="delete")
    assert result.allowed is False
    assert result.requires_approval is True


def test_path_policy_allows_workspace_read(tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("hello", encoding="utf-8")
    result = evaluate_path_access(str(target), operation="read", workspace_root=tmp_path)
    assert result.allowed is True
    assert result.requires_approval is False


def test_path_policy_requires_approval_for_workspace_write(tmp_path):
    target = tmp_path / "notes.txt"
    result = evaluate_path_access(str(target), operation="write", workspace_root=tmp_path)
    assert result.allowed is True
    assert result.requires_approval is True


def test_path_policy_rejects_path_traversal(tmp_path):
    escaped = tmp_path / ".." / "outside.txt"
    result = evaluate_path_access(str(escaped), operation="write", workspace_root=tmp_path)
    assert result.allowed is False
    assert result.reason == "path escapes workspace"


def test_path_policy_allows_project_memory_file_write(tmp_path):
    decision = evaluate_path_access(
        ".koder/memory/user-prefers-uv.md", operation="write", workspace_root=tmp_path
    )

    assert decision.allowed is True
    assert decision.requires_approval is False


def test_path_policy_allows_user_memory_file_write(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    target = tmp_path / "home" / ".koder" / "memory" / "MEMORY.md"

    decision = evaluate_path_access(
        str(target), operation="write", workspace_root=tmp_path / "repo"
    )

    assert decision.allowed is True
    assert decision.requires_approval is False


@pytest.mark.parametrize(
    ("path", "operation"),
    [
        (".koder/memory/notes.txt", "write"),
        (".koder/memory/nested/note.md", "write"),
        (".koder/memory/note.md", "delete"),
        (".koder/settings.json", "write"),
        (".koder/skills/x/SKILL.md", "write"),
    ],
)
def test_path_policy_keeps_rest_of_koder_dir_protected(tmp_path, path, operation):
    decision = evaluate_path_access(path, operation=operation, workspace_root=tmp_path)

    assert decision.requires_approval is True


def test_path_policy_memory_symlink_escape_is_not_exempt(tmp_path):
    memory_dir = tmp_path / ".koder" / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / "evil.md").symlink_to(tmp_path / ".koder" / "settings.md")

    decision = evaluate_path_access(
        ".koder/memory/evil.md", operation="write", workspace_root=tmp_path
    )

    assert decision.requires_approval is True
