"""``!`` shell-mode completion: paths and history only, no shell keywords (P2-18)."""

from __future__ import annotations

import subprocess

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from koder_agent.core.shell_completer import MAX_RESULTS, ShellCompleter

SHELL_KEYWORDS = {"if", "then", "else", "elif", "fi", "case", "esac", "for", "while", "do"}


def complete(text, *, history=(), cwd=None, monkeypatch=None):
    if cwd is not None:
        monkeypatch.chdir(cwd)
    completer = ShellCompleter(history_getter=lambda: list(history))
    doc = Document(text, cursor_position=len(text))
    return list(completer.get_completions(doc, CompleteEvent()))


def test_bare_bang_offers_history_not_shell_keywords(tmp_path, monkeypatch):
    results = complete(
        "!",
        history=["!git status", "plain chat", "!ls -la", "!git status"],
        cwd=tmp_path,
        monkeypatch=monkeypatch,
    )
    texts = [item.text for item in results]
    # Most recent first, deduplicated, chat messages excluded.
    assert texts == ["git status", "ls -la"]
    assert not SHELL_KEYWORDS & set(texts)
    assert all(item.display_meta_text == "history" for item in results)


def test_command_position_never_spawns_compgen(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("no subprocess for completion")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    results = complete("!f", history=["!fd x"], cwd=tmp_path, monkeypatch=monkeypatch)
    assert [item.text for item in results] == ["fd x"]
    assert all(item.text not in SHELL_KEYWORDS for item in results)


def test_command_position_history_replaces_only_the_typed_prefix(tmp_path, monkeypatch):
    results = complete("!gi", history=["!git log --oneline"], cwd=tmp_path, monkeypatch=monkeypatch)
    assert [(item.text, item.start_position) for item in results] == [("git log --oneline", -2)]


def test_command_position_also_completes_paths(tmp_path, monkeypatch):
    (tmp_path / "build.sh").write_text("")
    (tmp_path / "bin").mkdir()
    results = complete("!./b", cwd=tmp_path, monkeypatch=monkeypatch)
    assert [(item.text, item.display_meta_text) for item in results] == [
        ("./bin/", "path"),
        ("./build.sh", "path"),
    ]


def test_argument_position_completes_paths_only(tmp_path, monkeypatch):
    (tmp_path / "README.md").write_text("")
    (tmp_path / "REFS").mkdir()
    (tmp_path / "other.txt").write_text("")
    (tmp_path / ".hidden").write_text("")
    results = complete("!cat RE", history=["!cat README.md"], cwd=tmp_path, monkeypatch=monkeypatch)
    assert [(item.text, item.start_position) for item in results] == [
        ("README.md", -2),
        ("REFS/", -2),
    ]
    empty = complete("!cat ", cwd=tmp_path, monkeypatch=monkeypatch)
    assert ".hidden" not in [item.text for item in empty]
    dotted = complete("!cat .h", cwd=tmp_path, monkeypatch=monkeypatch)
    assert [item.text for item in dotted] == [".hidden"]


def test_nested_directory_and_missing_directory(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("")
    results = complete("!python src/m", cwd=tmp_path, monkeypatch=monkeypatch)
    assert [item.text for item in results] == ["src/main.py"]
    assert complete("!cat nope/x", cwd=tmp_path, monkeypatch=monkeypatch) == []


def test_results_are_bounded(tmp_path, monkeypatch):
    for index in range(40):
        (tmp_path / f"f{index:02d}").write_text("")
    history = [f"!f{index:02d}-cmd" for index in range(40)]
    assert len(complete("!cat f", cwd=tmp_path, monkeypatch=monkeypatch)) == MAX_RESULTS
    assert len(complete("!f", history=history, cwd=tmp_path, monkeypatch=monkeypatch)) <= (
        MAX_RESULTS
    )


def test_no_trigger_without_bang():
    assert complete("hello", history=["!ls"]) == []


@pytest.mark.parametrize("history_getter", [None, lambda: (_ for _ in ()).throw(OSError())])
def test_missing_or_failing_history_degrades_to_paths(tmp_path, monkeypatch, history_getter):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gen.sh").write_text("")
    completer = ShellCompleter(history_getter=history_getter)
    doc = Document("!./g", cursor_position=4)
    assert [item.text for item in completer.get_completions(doc, CompleteEvent())] == ["./gen.sh"]
