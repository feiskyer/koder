import asyncio
from types import SimpleNamespace

import pytest

from koder_agent import cli
from koder_agent.harness import instructions, session_flow


@pytest.fixture
def guides(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    paths = instructions.instruction_paths(project)
    bodies = ["ROOT_GUIDE", "GLOBAL_KODER", "GLOBAL_SHARED", "PROJECT_KODER", "PROJECT_SHARED"]
    for path, body in zip(paths, bodies):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    monkeypatch.setattr(
        instructions,
        "dispatch_command_hooks",
        lambda **_: SimpleNamespace(blocked=False, watch_paths=[]),
    )
    return home, project, paths, bodies


@pytest.mark.parametrize("entrypoint", [session_flow.load_context, cli.load_context])
def test_context_appends_all_guides_in_declared_order(guides, entrypoint):
    _, _, paths, bodies = guides
    result = asyncio.run(entrypoint())
    positions = [result.index(body) for body in bodies]
    assert positions == sorted(positions)
    assert "AGENTS.md content:\nROOT_GUIDE" in result
    assert ".koder/AGENTS.md content:" in result
    assert ".agents/AGENTS.md content:" in result
    for path, body in zip(paths, bodies):
        assert path.read_text() == body


def test_missing_guides_are_skipped_without_error(guides):
    _, _, paths, _ = guides
    paths[0].unlink()
    paths[2].unlink()
    paths[3].unlink()
    result = asyncio.run(session_flow.load_context())
    assert "GLOBAL_KODER" in result and "PROJECT_SHARED" in result
    assert "GLOBAL_SHARED" not in result and "PROJECT_KODER" not in result
    assert "Error reading" not in result


def test_instruction_hooks_block_only_their_file_and_preserve_watch_paths(guides, monkeypatch):
    _, _, paths, bodies = guides
    calls, watches = [], []

    def hook(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            blocked=kwargs["payload"]["file_path"] == str(paths[2]),
            watch_paths=[f"/synthetic/{len(calls)}"],
        )

    monkeypatch.setattr(instructions, "dispatch_command_hooks", hook)
    monkeypatch.setattr(instructions, "update_watch_paths", watches.extend)
    result = asyncio.run(session_flow.load_context())
    assert bodies[2] not in result
    assert all(body in result for body in bodies[:2] + bodies[3:])
    assert [c["payload"]["file_path"] for c in calls] == [str(p) for p in paths]
    assert all(c["event_name"] == "InstructionsLoaded" for c in calls)
    assert watches == [f"/synthetic/{i}" for i in range(1, 6)]


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_guides_follow_file_and_directory_links(guides, tmp_path, index, kind):
    _, _, paths, bodies = guides
    path = paths[index]
    if kind == "directory" and index == 0:
        # Root-directory aliases are exercised by passing the linked cwd.
        linked = tmp_path / "repo-link"
        linked.symlink_to(path.parent, target_is_directory=True)
        result = instructions.load_instruction_context(linked)
    else:
        path.unlink()
        external = tmp_path / f"external-{index}"
        external.mkdir()
        (external / "AGENTS.md").write_text(bodies[index])
        if kind == "file":
            path.symlink_to(external / "AGENTS.md")
        else:
            path.parent.rmdir()
            path.parent.symlink_to(external, target_is_directory=True)
        result = asyncio.run(session_flow.load_context())
    assert all(body in result for body in bodies)
    assert [result.index(body) for body in bodies] == sorted(result.index(body) for body in bodies)


def test_duplicate_targets_are_read_once_and_cyclic_links_are_reported(guides):
    _, _, paths, bodies = guides
    paths[2].unlink()
    paths[2].symlink_to(paths[1])
    paths[3].unlink()
    paths[3].symlink_to(paths[3])
    result = asyncio.run(session_flow.load_context())
    assert result.count(bodies[1]) == 1
    assert bodies[4] in result
    assert "Error reading .koder/AGENTS.md" in result


def test_context_usage_lists_all_sources(guides):
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

    _, _, paths, _ = guides
    count, names = HarnessInteractiveCommandHandler(
        emit_console=False
    )._estimate_instruction_tokens()
    assert count > 0
    assert names == [
        "AGENTS.md",
        str(paths[1]),
        str(paths[2]),
        ".koder/AGENTS.md",
        ".agents/AGENTS.md",
    ]


def test_legacy_include_paths_follow_the_linked_guide_location(guides, tmp_path):
    _, _, paths, _ = guides
    target = tmp_path / "library"
    target.mkdir()
    (target / "rules.md").write_text("LINKED_INCLUDE_RULES")
    guide = target / "guide.md"
    guide.write_text("@./rules.md")
    paths[0].unlink()
    paths[0].symlink_to(guide)
    assert "LINKED_INCLUDE_RULES" in asyncio.run(cli.load_context())
