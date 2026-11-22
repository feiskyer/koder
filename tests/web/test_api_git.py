"""``/api/git``: repository status, diffs, index actions, commits, branches and worktrees."""

import subprocess
from pathlib import Path

import pytest


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
    )


def _write(root: Path, relative: str, content: str | bytes = "") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _init_repo(directory: Path, *, initial_commit: bool = True, branch: str = "main") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    _git(directory, "init", "-q", "-b", branch)
    _git(directory, "config", "user.name", "Koder Test")
    _git(directory, "config", "user.email", "test@koder.local")
    if initial_commit:
        _write(directory, "README.md", "# Demo\nline 2\n")
        _git(directory, "add", "README.md")
        _git(directory, "commit", "-q", "-m", "initial commit")
    return directory


def _first_hunk(unified_diff: str) -> str:
    """Return the file header and the first ``@@`` hunk from a single-file unified diff."""
    lines = unified_diff.splitlines(keepends=True)
    hunks = [idx for idx, line in enumerate(lines) if line.startswith("@@ ")]
    assert len(hunks) >= 2, f"Expected at least two hunks, got:\n{unified_diff}"
    return "".join(lines[: hunks[1]])


@pytest.mark.asyncio
async def test_non_repository_returns_false_for_status_and_409_for_git_operations(api):
    status = await api.get("/api/git/status")
    assert status.status == 200
    body = await status.json()
    assert body["repository"] is False and body["root"] is None and body["staged"] == []

    refused = [
        await api.get("/api/git/changes"),
        await api.get("/api/git/diff"),
        await api.get("/api/git/log"),
        await api.get("/api/git/branches"),
        await api.get("/api/git/worktrees"),
        await api.post("/api/git/stage", json={"paths": ["a.txt"]}),
        await api.post("/api/git/unstage", json={"paths": ["a.txt"]}),
        await api.post("/api/git/discard", json={"paths": ["a.txt"], "confirm": True}),
        await api.post("/api/git/apply", json={"action": "stage", "patch": "@@"}),
        await api.post("/api/git/commit", json={"message": "msg"}),
        await api.post("/api/git/branch", json={"name": "feat"}),
        await api.post("/api/git/worktrees", json={"branch": "wt"}),
        await api.delete("/api/git/worktrees", json={"path": ".koder/worktrees/wt"}),
    ]
    assert [r.status for r in refused] == [409] * len(refused)
    assert "not a Git repository" in (await refused[0].json())["error"]


@pytest.mark.asyncio
async def test_status_reports_unborn_repo_modified_staged_untracked_and_conflicts(api, tmp_path):
    # Unborn repository (no commits yet) has head=None and empty log.
    unborn = _init_repo(tmp_path / "unborn", initial_commit=False)
    _write(unborn, "draft.txt", "hello\nworld\n")
    st_unborn = await (await api.get("/api/git/status", params={"cwd": str(unborn)})).json()
    log_unborn = await (await api.get("/api/git/log", params={"cwd": str(unborn)})).json()
    assert st_unborn["repository"] is True and st_unborn["head"] is None
    assert st_unborn["branch"] == "main"
    assert st_unborn["untracked"] == [
        {"path": "draft.txt", "status": "?", "added": 2, "removed": 0}
    ]
    assert log_unborn == {"commits": []}

    # Repo with staged, unstaged, untracked text and binary files.
    _init_repo(api.project)
    _write(api.project, "README.md", "# Demo\nline 2\nline 3\n")
    _git(api.project, "add", "README.md")
    _write(api.project, "README.md", "# Demo\nline 2\nline 3\nline 4\n")
    _write(api.project, "notes.txt", "alpha\nbeta")
    _write(api.project, "blob.bin", b"\x00\x01\x02\x03")

    payload = await (await api.get("/api/git/status")).json()
    assert payload["repository"] is True and payload["branch"] == "main"
    assert payload["detached"] is False and payload["head"] and payload["truncated"] is False
    assert payload["staged"] == [{"path": "README.md", "status": "M", "added": 1, "removed": 0}]
    assert payload["unstaged"] == [{"path": "README.md", "status": "M", "added": 1, "removed": 0}]
    untracked = {e["path"]: e for e in payload["untracked"]}
    assert untracked["notes.txt"] == {"path": "notes.txt", "status": "?", "added": 2, "removed": 0}
    assert untracked["blob.bin"] == {"path": "blob.bin", "status": "?", "added": None, "removed": 0}

    # Produce a real merge conflict in a separate repo to verify conflicted reporting.
    conflict_repo = _init_repo(tmp_path / "conflict")
    _git(conflict_repo, "checkout", "-q", "-b", "side")
    _write(conflict_repo, "README.md", "from side\n")
    _git(conflict_repo, "commit", "-q", "-am", "side change")
    _git(conflict_repo, "checkout", "-q", "main")
    _write(conflict_repo, "README.md", "from main\n")
    _git(conflict_repo, "commit", "-q", "-am", "main change")
    merge = _git(conflict_repo, "merge", "side", check=False)
    assert merge.returncode != 0

    conflict_status = await (
        await api.get("/api/git/status", params={"cwd": str(conflict_repo)})
    ).json()
    assert len(conflict_status["conflicted"]) == 1
    assert conflict_status["conflicted"][0]["path"] == "README.md"
    assert conflict_status["conflicted"][0]["status"] == "U"
    assert conflict_status["conflicted"][0]["conflict"] == "UU"


@pytest.mark.asyncio
async def test_changes_and_diff_across_unstaged_staged_all_branch_and_commit_scopes(api):
    _init_repo(api.project)
    base_sha = _git(api.project, "rev-parse", "HEAD").stdout.strip()

    # Create a feature branch with one committed change, one staged, one unstaged, one untracked.
    _git(api.project, "checkout", "-q", "-b", "feature/api")
    _write(api.project, "committed.py", "x = 1\n")
    _git(api.project, "add", "committed.py")
    _git(api.project, "commit", "-q", "-m", "add committed.py")
    feature_sha = _git(api.project, "rev-parse", "HEAD").stdout.strip()

    _write(api.project, "staged.py", "s = 1\n")
    _git(api.project, "add", "staged.py")
    _write(api.project, "README.md", "# Demo\nupdated\n")
    _write(api.project, "untracked.txt", "brand new\n")

    unstaged = await (await api.get("/api/git/changes", params={"scope": "unstaged"})).json()
    staged = await (await api.get("/api/git/changes", params={"scope": "staged"})).json()
    all_uncommitted = await (await api.get("/api/git/changes", params={"scope": "all"})).json()
    branch = await (await api.get("/api/git/changes", params={"scope": "branch"})).json()
    branch_explicit = await (
        await api.get("/api/git/changes", params={"scope": "branch", "base": base_sha})
    ).json()
    commit = await (
        await api.get("/api/git/changes", params={"scope": "commit", "commit": feature_sha})
    ).json()

    assert {f["path"] for f in unstaged["files"]} == {"README.md", "untracked.txt"}
    assert {f["path"] for f in staged["files"]} == {"staged.py"}
    assert {f["path"] for f in all_uncommitted["files"]} == {
        "README.md",
        "staged.py",
        "untracked.txt",
    }
    assert branch["base"] == "main"
    assert {f["path"] for f in branch["files"]} == {
        "committed.py",
        "staged.py",
        "README.md",
        "untracked.txt",
    }
    assert branch_explicit["base"] == base_sha
    assert {f["path"] for f in branch_explicit["files"]} == {f["path"] for f in branch["files"]}
    assert [f["path"] for f in commit["files"]] == ["committed.py"]

    # Unified diffs: single file, untracked file, staged, branch, commit.
    readme_diff = await (
        await api.get("/api/git/diff", params={"scope": "unstaged", "path": "README.md"})
    ).json()
    assert "+updated" in readme_diff["diff"] and "-line 2" in readme_diff["diff"]
    assert readme_diff["truncated"] is False and readme_diff["lossy"] is False

    untracked_diff = await (
        await api.get("/api/git/diff", params={"scope": "unstaged", "path": "untracked.txt"})
    ).json()
    assert "+brand new" in untracked_diff["diff"] and "untracked.txt" in untracked_diff["diff"]

    staged_diff = await (await api.get("/api/git/diff", params={"scope": "staged"})).json()
    assert "+s = 1" in staged_diff["diff"] and "README.md" not in staged_diff["diff"]

    commit_diff = await (
        await api.get("/api/git/diff", params={"scope": "commit", "commit": feature_sha})
    ).json()
    assert "+x = 1" in commit_diff["diff"]

    # Invalid scope, missing/bad commit, and path traversal refusals.
    bad_scope = await api.get("/api/git/changes", params={"scope": "uncommitted"})
    missing_commit = await api.get("/api/git/changes", params={"scope": "commit"})
    bad_commit = await api.get("/api/git/changes", params={"scope": "commit", "commit": "deadbeef"})
    escape_diff = await api.get("/api/git/diff", params={"scope": "unstaged", "path": "../secret"})
    dotgit_diff = await api.get("/api/git/diff", params={"scope": "unstaged", "path": ".git/HEAD"})
    assert [
        r.status for r in (bad_scope, missing_commit, bad_commit, escape_diff, dotgit_diff)
    ] == [
        400,
        400,
        400,
        400,
        400,
    ]


@pytest.mark.asyncio
async def test_stage_unstage_and_discard_round_trip(api):
    _init_repo(api.project)
    _write(api.project, "README.md", "# Modified\n")
    _write(api.project, "new.txt", "fresh\n")

    # Stage both modified tracked file and untracked file.
    staged = await api.post("/api/git/stage", json={"paths": ["README.md", "new.txt"]})
    assert staged.status == 200 and await staged.json() == {"ok": True}
    st = await (await api.get("/api/git/status")).json()
    assert {e["path"] for e in st["staged"]} == {"README.md", "new.txt"}
    assert st["unstaged"] == [] and st["untracked"] == []

    # Unstage both -> working tree contents remain intact.
    unstaged = await api.post("/api/git/unstage", json={"paths": ["README.md", "new.txt"]})
    assert unstaged.status == 200 and await unstaged.json() == {"ok": True}
    st = await (await api.get("/api/git/status")).json()
    assert st["staged"] == []
    assert [e["path"] for e in st["unstaged"]] == ["README.md"]
    assert [e["path"] for e in st["untracked"]] == ["new.txt"]
    assert (api.project / "README.md").read_text() == "# Modified\n"

    # Discard refuses without confirm=True.
    no_confirm = await api.post("/api/git/discard", json={"paths": ["README.md"]})
    assert no_confirm.status == 400 and "confirm: true" in (await no_confirm.json())["error"]

    # Discard with confirm=True restores tracked file and deletes untracked file.
    discarded = await api.post(
        "/api/git/discard", json={"paths": ["README.md", "new.txt"], "confirm": True}
    )
    assert discarded.status == 200
    assert await discarded.json() == {"ok": True, "restored": ["README.md"], "deleted": ["new.txt"]}
    assert (api.project / "README.md").read_text() == "# Demo\nline 2\n"
    assert not (api.project / "new.txt").exists()

    # Refusals: missing file on discard, empty paths, traversal, .git.
    bad = [
        await api.post("/api/git/discard", json={"paths": ["ghost.txt"], "confirm": True}),
        await api.post("/api/git/stage", json={"paths": []}),
        await api.post("/api/git/stage", json={"paths": ["../escape"]}),
        await api.post("/api/git/unstage", json={"paths": [".git/config"]}),
    ]
    assert [r.status for r in bad] == [400, 400, 400, 400]


@pytest.mark.asyncio
async def test_apply_stages_unstages_and_discards_individual_hunks(api):
    _init_repo(api.project)
    original_lines = [f"line {i}\n" for i in range(1, 21)]
    _write(api.project, "multi.txt", "".join(original_lines))
    _git(api.project, "add", "multi.txt")
    _git(api.project, "commit", "-q", "-m", "add multi.txt")

    edited_lines = list(original_lines)
    edited_lines[1] = "line 2 edited\n"
    edited_lines[18] = "line 19 edited\n"
    _write(api.project, "multi.txt", "".join(edited_lines))

    diff_body = await (
        await api.get("/api/git/diff", params={"scope": "unstaged", "path": "multi.txt"})
    ).json()
    hunk_one = _first_hunk(diff_body["diff"])
    assert "line 2 edited" in hunk_one and "line 19 edited" not in hunk_one

    # Stage only hunk 1.
    staged = await api.post("/api/git/apply", json={"action": "stage", "patch": hunk_one})
    assert staged.status == 200 and await staged.json() == {"ok": True}
    staged_diff = (await (await api.get("/api/git/diff", params={"scope": "staged"})).json())[
        "diff"
    ]
    unstaged_diff = (await (await api.get("/api/git/diff", params={"scope": "unstaged"})).json())[
        "diff"
    ]
    assert "line 2 edited" in staged_diff and "line 19 edited" not in staged_diff
    assert "line 19 edited" in unstaged_diff and "line 2 edited" not in unstaged_diff

    # Unstage hunk 1 -> index returns to clean, both hunks unstaged again.
    unstaged = await api.post("/api/git/apply", json={"action": "unstage", "patch": hunk_one})
    assert unstaged.status == 200 and await unstaged.json() == {"ok": True}
    assert (await (await api.get("/api/git/diff", params={"scope": "staged"})).json())["diff"] == ""

    # Discard hunk 1 -> line 2 reverts, line 19 stays edited.
    discarded = await api.post("/api/git/apply", json={"action": "discard", "patch": hunk_one})
    assert discarded.status == 200 and await discarded.json() == {"ok": True}
    after = (api.project / "multi.txt").read_text().splitlines()
    assert after[1] == "line 2" and after[18] == "line 19 edited"

    # Invalid action, empty patch -> 400; stale/non-applicable patch -> 409.
    bad_action = await api.post("/api/git/apply", json={"action": "rebase", "patch": hunk_one})
    empty_patch = await api.post("/api/git/apply", json={"action": "stage", "patch": "   "})
    stale_patch = await api.post("/api/git/apply", json={"action": "discard", "patch": hunk_one})
    assert (bad_action.status, empty_patch.status, stale_patch.status) == (400, 400, 409)


@pytest.mark.asyncio
async def test_apply_and_status_scope_correctly_in_a_repository_subdirectory(api, tmp_path):
    mono = _init_repo(tmp_path / "mono-apply")
    sub = mono / "apps" / "web"
    _write(sub, "mod.py", "a = 1\n")
    _write(mono, "root-only.txt", "root\n")
    _git(mono, "add", "apps/web/mod.py", "root-only.txt")
    _git(mono, "commit", "-q", "-m", "seed monorepo")

    _write(sub, "mod.py", "a = 2\n")
    _write(mono, "root-only.txt", "root changed\n")

    sub_status = await (await api.get("/api/git/status", params={"cwd": str(sub)})).json()
    assert [e["path"] for e in sub_status["unstaged"]] == ["mod.py"]

    sub_diff = (
        await (await api.get("/api/git/diff", params={"cwd": str(sub), "scope": "unstaged"})).json()
    )["diff"]
    applied = await api.post(
        "/api/git/apply", json={"cwd": str(sub), "action": "stage", "patch": sub_diff}
    )
    assert applied.status == 200 and await applied.json() == {"ok": True}
    after = await (await api.get("/api/git/status", params={"cwd": str(sub)})).json()
    assert [e["path"] for e in after["staged"]] == ["mod.py"] and after["unstaged"] == []


@pytest.mark.asyncio
async def test_commit_and_log_support_staged_all_amend_and_subdirectory_guard(api, tmp_path):
    _init_repo(api.project)
    _write(api.project, "a.txt", "one\n")
    assert (await api.post("/api/git/stage", json={"paths": ["a.txt"]})).status == 200

    # Commit staged file.
    first = await api.post("/api/git/commit", json={"message": "feat: add a\n\nDetailed body."})
    assert first.status == 200, await first.text()
    first_body = await first.json()
    assert first_body["summary"] == "feat: add a" and len(first_body["commit"]) == 40

    # Commit with all=True stages unstaged/untracked changes automatically.
    _write(api.project, "b.txt", "two\n")
    second = await api.post("/api/git/commit", json={"message": "feat: add b", "all": True})
    assert second.status == 200 and (await second.json())["summary"] == "feat: add b"

    # Amend the last commit message.
    amended = await api.post(
        "/api/git/commit", json={"message": "feat: add b (amended)", "amend": True}
    )
    assert amended.status == 200 and (await amended.json())["summary"] == "feat: add b (amended)"

    # Log returns commits newest-first and honors ?limit=.
    log_all = await (await api.get("/api/git/log")).json()
    assert [c["subject"] for c in log_all["commits"]] == [
        "feat: add b (amended)",
        "feat: add a",
        "initial commit",
    ]
    assert log_all["commits"][1]["author"] == "Koder Test"
    assert log_all["commits"][1]["body"] == "Detailed body."
    assert isinstance(log_all["commits"][0]["time"], int)

    log_one = await (await api.get("/api/git/log", params={"limit": "1"})).json()
    assert (
        len(log_one["commits"]) == 1 and log_one["commits"][0]["subject"] == "feat: add b (amended)"
    )

    # Refusals: empty message, nothing staged, bad limit.
    empty_msg = await api.post("/api/git/commit", json={"message": "   "})
    nothing_staged = await api.post("/api/git/commit", json={"message": "empty"})
    nothing_all = await api.post("/api/git/commit", json={"message": "empty", "all": True})
    bad_limit = await api.get("/api/git/log", params={"limit": "0"})
    assert (empty_msg.status, nothing_staged.status, nothing_all.status, bad_limit.status) == (
        400,
        400,
        400,
        400,
    )

    # Subdirectory guard: refuses committing when staged files exist outside cwd.
    mono = _init_repo(tmp_path / "monorepo")
    sub = mono / "packages" / "app"
    _write(mono, "outside.txt", "outside\n")
    _write(sub, "inside.txt", "inside\n")
    _git(mono, "add", "outside.txt", "packages/app/inside.txt")

    blocked = await api.post("/api/git/commit", json={"cwd": str(sub), "message": "from subdir"})
    assert blocked.status == 409
    assert "outside this folder" in (await blocked.json())["error"]


@pytest.mark.asyncio
async def test_branches_create_checkout_and_refusals(api):
    _init_repo(api.project)
    first_sha = _git(api.project, "rev-parse", "HEAD").stdout.strip()
    _write(api.project, "second.txt", "2\n")
    _git(api.project, "add", "second.txt")
    _git(api.project, "commit", "-q", "-m", "second commit")

    listed = await (await api.get("/api/git/branches")).json()
    assert listed["current"] == "main"
    assert [b["name"] for b in listed["branches"]] == ["main"]
    assert listed["branches"][0]["current"] is True
    assert listed["branches"][0]["subject"] == "second commit"

    # Create a branch at an older commit without checking it out.
    created = await api.post(
        "/api/git/branch", json={"name": "release/v1", "from": first_sha, "checkout": False}
    )
    assert created.status == 200
    assert await created.json() == {"branch": "release/v1", "created": True, "checked_out": False}
    assert (await (await api.get("/api/git/branches")).json())["current"] == "main"

    # Create and checkout a new branch.
    switched = await api.post("/api/git/branch", json={"name": "feat/ui", "checkout": True})
    assert switched.status == 200
    assert await switched.json() == {"branch": "feat/ui", "created": True, "checked_out": True}
    assert (await (await api.get("/api/git/branches")).json())["current"] == "feat/ui"

    # Switch to an existing branch.
    back = await api.post("/api/git/branch", json={"name": "release/v1", "checkout": True})
    assert back.status == 200
    assert await back.json() == {"branch": "release/v1", "created": False, "checked_out": True}
    assert _git(api.project, "rev-parse", "HEAD").stdout.strip() == first_sha

    # Refusals: duplicate branch without checkout, duplicate with `from`, invalid name, bad `from`.
    dup = await api.post("/api/git/branch", json={"name": "main", "checkout": False})
    dup_from = await api.post(
        "/api/git/branch", json={"name": "main", "from": first_sha, "checkout": True}
    )
    bad_name = await api.post("/api/git/branch", json={"name": "-starts-with-dash"})
    bad_ref = await api.post("/api/git/branch", json={"name": "bad..branch"})
    bad_from = await api.post("/api/git/branch", json={"name": "good", "from": "nonexistent-sha"})
    assert [r.status for r in (dup, dup_from, bad_name, bad_ref, bad_from)] == [
        409,
        409,
        400,
        400,
        400,
    ]


@pytest.mark.asyncio
async def test_worktrees_list_create_and_remove_clean_and_dirty(api):
    _init_repo(api.project)

    initial = await (await api.get("/api/git/worktrees")).json()
    assert initial["directory"] == ".koder/worktrees"
    assert len(initial["worktrees"]) == 1
    assert initial["worktrees"][0]["main"] is True and initial["worktrees"][0]["current"] is True
    assert (
        initial["worktrees"][0]["branch"] == "main" and initial["worktrees"][0]["relative"] is None
    )

    # Create a linked worktree for a brand-new branch at the default folder.
    added = await api.post("/api/git/worktrees", json={"branch": "feat/wt"})
    assert added.status == 201, await added.text()
    wt = (await added.json())["worktree"]
    assert wt["branch"] == "feat/wt" and wt["main"] is False
    assert wt["relative"] == ".koder/worktrees/feat-wt"
    assert (api.project / ".koder" / "worktrees" / "feat-wt" / "README.md").is_file()

    # Duplicate path is refused with 409.
    dup_path = await api.post(
        "/api/git/worktrees", json={"branch": "other", "path": ".koder/worktrees/feat-wt"}
    )
    assert dup_path.status == 409

    # Create a second worktree for an existing branch at a custom relative path.
    _git(api.project, "branch", "existing-branch")
    custom = await api.post(
        "/api/git/worktrees", json={"branch": "existing-branch", "path": "wt-custom"}
    )
    assert custom.status == 201, await custom.text()
    assert (await custom.json())["worktree"]["relative"] == "wt-custom"

    # Dirty worktree refuses removal without force=True, then succeeds with force=True.
    _write(api.project / "wt-custom", "dirty.txt", "uncommitted\n")
    refused_dirty = await api.delete("/api/git/worktrees", json={"path": "wt-custom"})
    assert refused_dirty.status == 409
    forced = await api.delete("/api/git/worktrees", json={"path": "wt-custom", "force": True})
    assert forced.status == 200 and await forced.json() == {"ok": True}
    assert not (api.project / "wt-custom").exists()

    # Clean worktree removes without force.
    removed = await api.delete("/api/git/worktrees", json={"path": ".koder/worktrees/feat-wt"})
    assert removed.status == 200 and await removed.json() == {"ok": True}
    assert not (api.project / ".koder" / "worktrees" / "feat-wt").exists()

    # Only main worktree remains; missing/invalid paths refused.
    after = await (await api.get("/api/git/worktrees")).json()
    assert len(after["worktrees"]) == 1
    missing = await api.delete("/api/git/worktrees", json={"path": ".koder/worktrees/nope"})
    escape_add = await api.post("/api/git/worktrees", json={"branch": "x", "path": "../outside"})
    escape_del = await api.delete("/api/git/worktrees", json={"path": "../outside"})
    bad_branch = await api.post("/api/git/worktrees", json={"branch": "bad name"})
    assert (missing.status, escape_add.status, escape_del.status, bad_branch.status) == (
        404,
        400,
        400,
        400,
    )


@pytest.mark.asyncio
async def test_push_without_remote_and_branch_scope_without_base_refuse_locally(api, tmp_path):
    # Repo whose only branch is not main/master and has no remote.
    solo = _init_repo(tmp_path / "solo", branch="trunk")
    no_base = await api.get("/api/git/changes", params={"cwd": str(solo), "scope": "branch"})
    assert no_base.status == 409 and "No base branch" in (await no_base.json())["error"]

    # Push with set_upstream when no remote is configured refuses locally with 409 (no network).
    no_remote = await api.post("/api/git/push", json={"cwd": str(solo), "set_upstream": True})
    assert no_remote.status == 409 and "no remote" in (await no_remote.json())["error"]


@pytest.mark.asyncio
async def test_generate_commit_and_pr_messages(api):
    _init_repo(api.project)

    # Clean tree returns 409
    empty = await api.post("/api/git/generate-message", json={"kind": "commit"})
    assert empty.status == 409

    # Invalid kind returns 400
    bad = await api.post("/api/git/generate-message", json={"kind": "release"})
    assert bad.status == 400

    # Uncommitted file generates a conventional commit message & structured PR summary
    _write(api.project / "auth", "pkce.py", "def verify():\n    return True\n")
    commit_resp = await api.post("/api/git/generate-message", json={"kind": "commit"})
    assert commit_resp.status == 200
    commit_data = await commit_resp.json()
    assert commit_data["kind"] == "commit"
    assert commit_data["message"].startswith("feat(auth):")
    assert "pkce.py" in commit_data["message"]

    pr_resp = await api.post("/api/git/generate-message", json={"kind": "pr"})
    assert pr_resp.status == 200
    pr_data = await pr_resp.json()
    assert pr_data["kind"] == "pr"
    assert pr_data["title"]
    assert "auth/pkce.py" in pr_data["body"]
