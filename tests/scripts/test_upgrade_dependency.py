from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from scripts import upgrade_dependency

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def project(tmp_path, monkeypatch):
    path = tmp_path / "pyproject.toml"
    monkeypatch.setattr(upgrade_dependency, "PYPROJECT", path)
    return path


@pytest.fixture
def pypi(monkeypatch):
    releases = {}

    def get(url, timeout):
        package = url.split("/")[-2]
        return Mock(
            status_code=200,
            json=lambda: {"releases": releases[package]},
        )

    get_mock = Mock(side_effect=get)
    monkeypatch.setattr(upgrade_dependency.requests, "get", get_mock)
    return releases, get_mock


def stable_releases(*versions):
    return {version: [{"yanked": False}] for version in versions}


def requirements(path):
    data = tomllib.loads(path.read_text())
    return {req.name: req for dep in data["project"]["dependencies"] for req in [Requirement(dep)]}


def test_upgrade_dependency_help_does_not_check_pypi():
    result = subprocess.run(
        [sys.executable, "scripts/upgrade_dependency.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Usage: uv run scripts/upgrade_dependency.py [--help]" in result.stdout
    assert "Checking " not in result.stdout


def test_upgrade_dependency_rejects_unknown_arguments():
    result = subprocess.run(
        [sys.executable, "scripts/upgrade_dependency.py", "--unknown"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "Usage: uv run scripts/upgrade_dependency.py [--help]" in result.stdout


@pytest.mark.parametrize(
    ("dependency", "current", "compatible", "incompatible"),
    [
        ("openai-agents[litellm]>=0.20.0,<0.21", "0.20.0", "0.20.1", "0.21.0"),
        ("openai>=2.54.0,<3", "2.54.0", "2.55.0", "3.0.0"),
        ("openai-agents[litellm]>=0.24.0,<0.25", "0.24.0", "0.24.1", "0.25.0"),
        ("openai>=3.41.0,<4", "3.41.0", "3.42.0", "4.0.0"),
        ("tenacity>=9.1.4,<9.2", "9.1.4", "9.1.5", "9.2.0"),
        ("filelock>=3.32.7,<4", "3.32.7", "3.33.0", "4.0.0"),
        ("websockets>=16.1.1,<17", "16.1.1", "16.2.0", "17.0.0"),
    ],
)
def test_upgrades_within_compatibility_bounds(
    project, pypi, dependency, current, compatible, incompatible
):
    original = Requirement(dependency)
    project.write_text(f'[project]\ndependencies = ["{dependency}"]\n')
    releases, _ = pypi
    releases[original.name] = stable_releases(current, compatible, incompatible)

    upgrade_dependency.update_pyproject()

    updated = requirements(project)[original.name]
    assert compatible in updated.specifier
    assert current not in updated.specifier
    assert incompatible not in updated.specifier
    assert updated.extras == original.extras


def test_unchanged_versions_preserve_exact_file(project, pypi):
    source = (ROOT / "pyproject.toml").read_text()
    project.write_text(source)
    releases, get = pypi
    for req in requirements(project).values():
        floor = next(spec.version for spec in req.specifier if spec.operator in {">=", "=="})
        releases[req.name] = stable_releases(floor)

    upgrade_dependency.update_pyproject()

    assert project.read_text() == source
    assert not any("/litellm/" in call.args[0] for call in get.call_args_list)


def test_scoped_override_holds_litellm_while_other_packages_upgrade(project, pypi, capsys):
    project.write_text(
        '[project]\ndependencies = ["litellm==1.106.6", "openai>=3.41.0,<4"]\n'
        '[tool.uv]\nprerelease = "disallow"\n'
        "override-dependencies = [\n"
        '  { package = { name = "litellm", version = "1.106.6" }, '
        'dependencies = ["openai>=2.20.0,<4"] },\n'
        "]\n"
    )
    uv_settings = tomllib.loads(project.read_text())["tool"]["uv"]
    releases, get = pypi
    releases["openai"] = stable_releases("3.41.0", "3.42.0")
    releases["litellm"] = stable_releases("1.106.6", "1.106.7")

    upgrade_dependency.update_pyproject()

    updated = requirements(project)
    assert updated["litellm"].specifier == SpecifierSet("==1.106.6")
    assert updated["openai"].specifier == SpecifierSet(">=3.42.0,<4")
    assert tomllib.loads(project.read_text())["tool"]["uv"] == uv_settings
    assert "Skipping litellm: version-scoped uv override" in capsys.readouterr().out
    get.assert_called_once_with("https://pypi.org/pypi/openai/json", timeout=10)


def test_optional_extras_constrain_and_share_the_selected_version(project, pypi):
    project.write_text(
        '[project]\ndependencies = ["openai-agents[litellm]>=0.24.0,<0.26"]\n'
        "[project.optional-dependencies]\n"
        'blaxel = ["openai-agents[blaxel]>=0.24.0,<0.25"]\n'
        'daytona = [\n  "openai-agents[daytona]>=0.24.0,<0.25",\n]\n'
    )
    releases, get = pypi
    releases["openai-agents"] = stable_releases("0.24.0", "0.24.1", "0.25.0")

    upgrade_dependency.update_pyproject()

    data = tomllib.loads(project.read_text())
    base = requirements(project)["openai-agents"]
    assert base.specifier == SpecifierSet(">=0.24.1,<0.26")
    for extra, deps in data["project"]["optional-dependencies"].items():
        req = Requirement(deps[0])
        assert req.extras == {extra}
        assert req.specifier == SpecifierSet(">=0.24.1,<0.25")
    get.assert_called_once()


def test_filters_prereleases_yanked_and_empty_releases(project, pypi):
    project.write_text('[project]\ndependencies = ["openai>=3.41.0,<4"]\n')
    releases, _ = pypi
    releases["openai"] = {
        **stable_releases("3.41.0", "3.42.0rc1", "3.43.0.dev1", "3.44.0a1", "3.45.0b1"),
        "3.46.0": [{"yanked": True}],
        "3.47.0": [],
        "not-a-version": [{"yanked": False}],
    }
    original = project.read_text()

    upgrade_dependency.update_pyproject()

    assert project.read_text() == original


def test_preserves_markers_exclusions_and_unrelated_text(project, pypi):
    source = """[project]
description = "requests>=2.0,<3"
keywords = ["requests>=2.0,<3"]
dependencies = [
    "requests>=2.0,<3", # keep "requests>=2.0,<3" in this comment
    'httpx[socks]>=0.28.0,<1,!=0.29.0; python_version >= "3.11"',
]
[project.optional-dependencies]
web = ["requests>=2.0,<3"]
[dependency-groups]
dev = ["requests>=2.0,<3"]
[tool.example]
dependencies = ["requests>=2.0,<3"]
"""
    project.write_text(source)
    releases, _ = pypi
    releases["requests"] = stable_releases("2.0", "2.1")
    releases["httpx"] = stable_releases("0.28.0", "0.28.1", "0.29.0")

    upgrade_dependency.update_pyproject()

    result = project.read_text()
    data = tomllib.loads(result)
    updated = requirements(project)
    assert updated["httpx"] == Requirement(
        'httpx[socks]>=0.28.1,<1,!=0.29.0; python_version >= "3.11"'
    )
    assert updated["requests"].specifier == SpecifierSet(">=2.1,<3")
    assert data["project"]["description"] == "requests>=2.0,<3"
    assert data["project"]["keywords"] == ["requests>=2.0,<3"]
    assert '# keep "requests>=2.0,<3" in this comment' in result
    assert result.split("[dependency-groups]")[1] == source.split("[dependency-groups]")[1]


@pytest.mark.parametrize(
    ("dependency", "versions", "expected"),
    [
        ("example==1.0", ["1.0", "1.1"], "==1.1"),
        ("example==2.0", ["1.0", "1.1"], "==2.0"),
        ("example>=2.0,<3", ["1.0", "1.1", "3.0"], ">=2.0,<3"),
        ("example~=1.4.0", ["1.4.0", "1.4.1", "1.5.0"], "~=1.4.0,>=1.4.1"),
    ],
)
def test_pin_upgrades_never_downgrade_or_drop_other_specifiers(
    project, pypi, dependency, versions, expected
):
    project.write_text(f'[project]\ndependencies = ["{dependency}"]\n')
    releases, _ = pypi
    releases["example"] = stable_releases(*versions)

    upgrade_dependency.update_pyproject()

    assert requirements(project)["example"].specifier == SpecifierSet(expected)


@pytest.mark.parametrize("failure", [Mock(status_code=503), requests.Timeout("test timeout")])
def test_fetch_failure_leaves_dependency_unchanged(project, monkeypatch, failure):
    source = '[project]\ndependencies = ["openai>=3.41.0,<4"]\n'
    project.write_text(source)
    get = (
        Mock(side_effect=failure) if isinstance(failure, Exception) else Mock(return_value=failure)
    )
    monkeypatch.setattr(upgrade_dependency.requests, "get", get)

    upgrade_dependency.update_pyproject()

    assert project.read_text() == source
