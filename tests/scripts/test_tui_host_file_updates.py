import pytest

from scripts.tmux_feature_scenarios import _write_fixture_files


def test_editor_fixture_updates_only_owned_repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.txt").write_text("before")
    _write_fixture_files({"sample.txt": "after", "sub/new.txt": "new"}, repo=repo)
    assert (repo / "sample.txt").read_text() == "after"
    assert (repo / "sub/new.txt").read_text() == "new"


@pytest.mark.parametrize("name", ["../outside", "/outside", "sub\\outside"])
def test_editor_fixture_rejects_unowned_paths(tmp_path, name):
    with pytest.raises(ValueError):
        _write_fixture_files({name: "no"}, repo=tmp_path)


def test_editor_fixture_rejects_symlink_escape(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = tmp_path / "other.txt"
    target.write_text("original")
    (repo / "link").symlink_to(target)
    with pytest.raises(ValueError, match="escaped"):
        _write_fixture_files({"link": "changed"}, repo=repo)
    assert target.read_text() == "original"
