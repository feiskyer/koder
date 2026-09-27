"""Path-check optimizations must preserve the isolated runner's privacy rules."""

from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from scripts import run_isolated_tests as runner


@pytest.mark.parametrize(
    ("kind", "values"),
    [
        (
            PurePosixPath,
            [
                "/",
                "//",
                "//a",
                ".",
                "a",
                "a/b",
                "../a",
                "/a",
                "/a/b",
                "/ab",
                "/a/../x",
                ".env",
                "/A/ß",
                "/a/ß",
                "/a//b/./c",
                "/a/b/c",
                "",
                "../../..",
            ],
        ),
        (
            PureWindowsPath,
            [
                ".",
                "a",
                "a/b",
                "../a",
                "C:",
                "C:a",
                "C:/",
                "c:/a",
                "C:/A/B",
                "c:/ab",
                "D:/a",
                "//host/share/",
                "//HOST/SHARE/a",
                "//?/C:/a",
                "/a",
                "C:/É",
                "c:/é",
                "C:/ß",
                "C:/ss",
                "C:/I",
                "c:/i",
                "C:Σ",
                "C:σ",
                "C:ς",
                "C:ΟΣ",
                "c:ος",
                "C:/Σ",
                "C:/σ",
                "C:/ς",
                "C:/ΟΣ",
                "c:/ος",
                "//Σ/SHARE/ΟΣ",
                "//σ/share/ος",
                "//ς/share/ος",
                "C:/İ",
                "c:/i\u0307",
            ],
        ),
    ],
)
def test_component_keys_match_pathlib_containment(kind, values):
    for value in values:
        for root in values:
            path, parent = kind(value), kind(root)
            assert runner._key_is_relative_to(
                runner._path_key(path), runner._path_key(parent)
            ) == path.is_relative_to(parent), (path, parent)


def test_windows_case_semantics_are_delegated_to_native_pathlib():
    calls = []

    class ObservedWindowsPath(PureWindowsPath):
        def is_relative_to(self, other):
            calls.append((self, other))
            return super().is_relative_to(other)

    path, parent = ObservedWindowsPath("C:Σ"), PureWindowsPath("C:ς")
    assert runner._path_key(path) is path
    assert runner._key_is_relative_to(
        runner._path_key(path), runner._path_key(parent)
    ) == PureWindowsPath(str(path)).is_relative_to(parent)
    assert calls == [(path, parent)]


@pytest.fixture
def policy(tmp_path):
    workspace = tmp_path / "workspace"
    home = tmp_path / "user-home"
    repo = tmp_path / "repository"
    for path in (workspace, home, repo):
        path.mkdir()
    return {
        "workspace": str(workspace),
        "home": str(home),
        "repository": str(repo),
    }


@pytest.mark.parametrize(
    "relative",
    [
        ".koder/config.yaml",
        ".agents/AGENTS.md",
        ".agents/skills/example/SKILL.md",
        ".askllm/config",
        ".aws/credentials",
        ".ssh/id_example",
        ".config/gcloud/config.json",
        ".netrc",
        ".git-credentials",
        ".env",
        ".env.local",
    ],
)
def test_private_user_paths_remain_blocked(policy, relative):
    with pytest.raises(PermissionError):
        runner._check_private_path(Path(policy["home"]) / relative, [policy])


@pytest.mark.parametrize("directory", [".koder", ".agents"])
def test_project_private_settings_remain_blocked(policy, directory):
    with pytest.raises(PermissionError):
        runner._check_private_path(
            Path(policy["repository"]) / directory / "settings.json", [policy]
        )


@pytest.mark.parametrize("name", [".koder-other", ".aws-old", ".envrc", "public-file"])
def test_component_boundaries_do_not_block_unrelated_names(policy, name):
    runner._check_private_path(Path(policy["home"]) / name, [policy])


@pytest.mark.parametrize("name", [".env", ".env.local", ".koder/config.yaml", ".agents/AGENTS.md"])
def test_wholly_owned_synthetic_profile_is_allowed(policy, name):
    runner._check_private_path(Path(policy["workspace"]) / name, [policy])


def test_relative_paths_are_absolutized_before_checking(policy, monkeypatch):
    monkeypatch.chdir(policy["home"])
    with pytest.raises(PermissionError):
        runner._check_private_path(".koder/config.yaml", [policy])


def test_cached_policy_does_not_cache_symlink_targets(policy):
    workspace, home = Path(policy["workspace"]), Path(policy["home"])
    public = workspace / "public"
    public.write_text("synthetic")
    private = home / ".koder" / "secret"
    private.parent.mkdir()
    private.write_text("synthetic private")
    alias = workspace / "alias"
    alias.symlink_to(public)
    runner._check_private_path(alias, [policy])
    alias.unlink()
    alias.symlink_to(private)
    with pytest.raises(PermissionError):
        runner._check_private_path(alias, [policy])


def test_private_lexical_name_cannot_be_allowed_by_public_target(policy):
    workspace, home = Path(policy["workspace"]), Path(policy["home"])
    public = workspace / "public"
    public.write_text("synthetic")
    alias = home / ".koder" / "alias"
    alias.parent.mkdir()
    alias.symlink_to(public)
    with pytest.raises(PermissionError):
        runner._check_private_path(alias, [policy])


def test_nested_policy_preserves_outer_profile_restriction(policy):
    nested = {
        **policy,
        "workspace": str(Path(policy["workspace"]) / "nested"),
        "home": str(Path(policy["workspace"]) / "inner-home"),
    }
    with pytest.raises(PermissionError):
        runner._check_private_path(Path(policy["home"]) / ".ssh/id_example", [policy, nested])
    with pytest.raises(PermissionError):
        runner._check_private_path(Path(nested["home"]) / ".koder/config.yaml", [policy, nested])


def test_policy_cache_is_bounded_and_keyed_by_current_values(policy):
    runner._policy_paths.cache_clear()
    args = tuple(policy[key] for key in ("workspace", "home", "repository"))
    first = runner._policy_paths(*args)
    assert runner._policy_paths(*args) is first
    assert runner._policy_paths.cache_info().hits == 1
    for index in range(100):
        runner._policy_paths(args[0], f"{args[1]}/{index}", args[2])
    assert runner._policy_paths.cache_info().currsize <= 64
    changed = {**policy, "home": str(Path(policy["home"]) / "other")}
    with pytest.raises(PermissionError):
        runner._check_private_path(Path(changed["home"]) / ".ssh/id_example", [changed])


def test_posix_hot_path_avoids_parent_walks_windows_keeps_pathlib(policy, monkeypatch):
    calls = []

    class ObservedPath(type(Path())):
        def is_relative_to(self, *args):
            calls.append(args)
            return super().is_relative_to(*args)

    path = ObservedPath("/synthetic/site-packages/library/module.py")
    monkeypatch.setattr(runner, "_audit_path", lambda _value: (path, path))
    runner._check_private_path(path, [policy])
    assert bool(calls) == isinstance(path, PureWindowsPath)
