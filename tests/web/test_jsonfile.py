"""Edits to ``settings.json`` change what was asked and keep the rest."""

import json

import pytest

from koder_agent.web.jsonfile import (
    SettingsFileError,
    delete_path,
    get_path,
    read_object,
    set_path,
    settings_file,
    update_object,
)


def test_scopes_resolve_to_the_files_the_runtime_reads(tmp_path, _isolated_user_home):
    assert settings_file("user") == _isolated_user_home / ".koder" / "settings.json"
    assert settings_file("project", tmp_path) == tmp_path / ".koder" / "settings.json"
    assert settings_file("local", tmp_path) == tmp_path / ".koder" / "settings.local.json"
    with pytest.raises(SettingsFileError):
        settings_file("project")
    with pytest.raises(SettingsFileError):
        settings_file("policy", tmp_path)


def test_an_update_keeps_unknown_keys_and_their_order(tmp_path):
    path = tmp_path / ".koder" / "settings.json"
    path.parent.mkdir()
    path.write_text('{"zeta": 1, "permissions": {"allow": ["a(b)"]}, "alpha": {"x": true}}')

    update_object(
        path, lambda data: set_path(data, "permissions.deny", ["run_shell(rm *)"]), notify=False
    )

    stored = json.loads(path.read_text())
    assert list(stored) == ["zeta", "permissions", "alpha"]
    assert stored["permissions"] == {"allow": ["a(b)"], "deny": ["run_shell(rm *)"]}
    assert get_path(stored, "alpha.x") is True and get_path(stored, "alpha.y.z") is None


def test_a_missing_file_is_created_and_an_unchanged_one_is_not_rewritten(tmp_path):
    path = tmp_path / "nested" / "settings.json"

    update_object(path, lambda data: None, notify=False)
    assert not path.exists()

    update_object(path, lambda data: set_path(data, "outputStyle.theme", "dark"), notify=False)
    assert json.loads(path.read_text()) == {"outputStyle": {"theme": "dark"}}


def test_a_damaged_file_is_reported_and_never_overwritten(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{broken")

    data, error = read_object(path)
    assert data == {} and "JSON" in error
    with pytest.raises(SettingsFileError):
        update_object(path, lambda data: set_path(data, "a", 1), notify=False)
    assert path.read_text() == "{broken"


def test_a_symlinked_file_is_refused(tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    link = tmp_path / "settings.json"
    link.symlink_to(target)

    with pytest.raises(SettingsFileError):
        update_object(link, lambda data: set_path(data, "a", 1), notify=False)
    assert target.read_text() == "{}"


def test_deleting_a_key_removes_the_objects_it_empties():
    data = {"sandbox": {"network": {"allowedHosts": ["a"]}}, "keep": {"x": 1, "y": 2}}

    delete_path(data, "sandbox.network.allowedHosts")
    delete_path(data, "keep.x")
    delete_path(data, "missing.deep.key")

    assert data == {"keep": {"y": 2}}
