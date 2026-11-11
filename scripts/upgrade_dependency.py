#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["packaging", "requests", "tomli"]
# ///
"""Upgrade direct dependencies within their declared compatibility constraints."""

try:
    import tomllib  # Python 3.11+
except ImportError:
    import tomli as tomllib  # Python < 3.11

import json
import re
import sys
from pathlib import Path

import requests
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

PYPROJECT = Path("pyproject.toml")
USAGE = """Usage: uv run scripts/upgrade_dependency.py [--help]

Update direct dependencies to the latest non-yanked stable releases allowed by
their constraints, including declarations of the same package in optional extras.
Packages with version-scoped uv overrides are skipped for compatibility review.
Run from the repository root, then run 'uv lock' after a successful update.
""".strip()


def upgrade_constraint(requirement: Requirement) -> SpecifierSet:
    """Allow exact pins to advance without dropping other compatibility bounds."""
    return SpecifierSet(
        ",".join(
            f">={spec.version}" if spec.operator == "==" and "*" not in spec.version else str(spec)
            for spec in requirement.specifier
        )
    )


def latest_version(pkg: str, constraints: list[SpecifierSet]) -> Version | None:
    """Select a stable release satisfying every declaration of this package."""
    try:
        resp = requests.get(f"https://pypi.org/pypi/{pkg}/json", timeout=10)
        if resp.status_code != 200:
            print(f"  Warning: Could not fetch version for {pkg} (HTTP {resp.status_code})")
            return None
        versions = []
        for release, files in resp.json()["releases"].items():
            try:
                version = Version(release)
            except InvalidVersion:
                continue  # Historical PyPI releases may have non-PEP-440 names.
            if version.is_prerelease or version.is_devrelease:
                continue
            if not any(not file.get("yanked", False) for file in files):
                continue
            if all(version in constraint for constraint in constraints):
                versions.append(version)
        if not versions:
            print(f"  Warning: No stable release of {pkg} satisfies the existing constraints")
            return None
        return max(versions)
    except requests.RequestException as e:
        print(f"  Warning: Network error fetching {pkg}: {e}")
        return None


def upgraded_dependency(dep: str, version: Version) -> str:
    """Raise the minimum or exact pin while retaining bounds, extras and markers."""
    requirement = Requirement(dep)
    floors = [
        spec
        for spec in requirement.specifier
        if spec.operator in {">=", "=="} and "*" not in spec.version
    ]
    if floors and all(Version(spec.version) == version for spec in floors):
        return dep
    specs = [
        f"{spec.operator}{version}" if spec in floors else str(spec)
        for spec in requirement.specifier
    ]
    if not floors:
        specs.append(f">={version}")
    requirement.specifier = SpecifierSet(",".join(specs))
    return str(requirement)


def replace_dependencies(text: str, replacements: dict[str, str]) -> str:
    """Edit dependency array strings without rewriting comments or other tables."""
    literal = r"""(?:"(?:\\.|[^"\\])*"|'[^']*')"""
    token = rf"{literal}|\#[^\n]*"
    array = rf"(?m)^[ \t]*(?:[\w-]+|{literal})[ \t]*=[ \t]*\[(?:{token}|[^\]\"'#])*\]"
    section = r"(?ms)^(\[project(?:\.optional-dependencies)?\][^\n]*\n)(.*?)(?=^\[|\Z)"

    def replace_section(match: re.Match) -> str:
        def replace_array(array_match: re.Match) -> str:
            source = array_match.group()
            key = next(iter(tomllib.loads(source)))
            if match.group(1).startswith("[project]") and key != "dependencies":
                return source
            prefix, values = source.split("=", 1)

            def replace_literal(value_match: re.Match) -> str:
                value = value_match.group()
                if value.startswith("#"):
                    return value
                dep = tomllib.loads(f"value = {value}")["value"]
                return (
                    json.dumps(replacements[dep], ensure_ascii=False)
                    if dep in replacements
                    else value
                )

            return prefix + "=" + re.sub(token, replace_literal, values)

        return match.group(1) + re.sub(array, replace_array, match.group(2))

    return re.sub(section, replace_section, text)


def update_pyproject() -> None:
    """Update direct dependencies without removing the project's compatibility policy."""
    if not PYPROJECT.exists():
        print(f"Error: {PYPROJECT} not found")
        sys.exit(1)

    text = PYPROJECT.read_text()
    data = tomllib.loads(text)
    deps = data.get("project", {}).get("dependencies", [])
    if not deps:
        print("No dependencies found in [project.dependencies]")
        return

    packages: dict[str, list[str]] = {}
    for dep in deps:
        packages.setdefault(canonicalize_name(Requirement(dep).name), []).append(dep)
    for optional_deps in data["project"].get("optional-dependencies", {}).values():
        for dep in optional_deps:
            name = canonicalize_name(Requirement(dep).name)
            if name in packages:
                packages[name].append(dep)

    scoped_overrides = {
        canonicalize_name(override["package"]["name"])
        for override in data.get("tool", {}).get("uv", {}).get("override-dependencies", [])
        if isinstance(override, dict) and "version" in override["package"]
    }
    replacements: dict[str, str] = {}

    print(f"Checking {len(packages)} dependencies...")
    for pkg, declarations in packages.items():
        if pkg in scoped_overrides:
            print(f"  Skipping {pkg}: version-scoped uv override requires compatibility review")
            continue
        requirements = [Requirement(dep) for dep in declarations]
        if any(requirement.url for requirement in requirements):
            print(f"  Skipping {pkg}: direct URL dependency")
            continue
        version = latest_version(pkg, [upgrade_constraint(req) for req in requirements])
        if version is None:
            continue
        for dep in declarations:
            new_dep = upgraded_dependency(dep, version)
            if dep != new_dep:
                replacements[dep] = new_dep
                print(f"  {dep} -> {new_dep}")

    if not replacements:
        print("No dependency changes.")
        return

    PYPROJECT.write_text(replace_dependencies(text, replacements))
    print(f"\nUpdated {len(replacements)} dependency declarations in pyproject.toml")
    print("Run 'uv lock' to update the lockfile.")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if any(arg in {"-h", "--help"} for arg in args):
        print(USAGE)
        return 0
    if args:
        print("Usage: uv run scripts/upgrade_dependency.py [--help]")
        return 2
    update_pyproject()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
