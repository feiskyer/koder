"""Candidate view projection uses metadata only and retains source bindings."""

from copy import deepcopy
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest
from agents.sandbox.entries import GitRepo

from koder_agent.harness.sandbox.capabilities import (
    CapabilityPackages,
    _digest,
    _Package,
    _source_revision,
)
from koder_agent.harness.sandbox.config import CapabilityPackageConfig
from koder_agent.harness.sandbox.git_views import project_git_views


def file_metadata(body, mode=0o644):
    import hashlib

    return {
        "sha256": hashlib.sha256(body).hexdigest(),
        "size": len(body),
        "source_mode": mode,
        "materialized_mode": mode & 0o555,
    }


@pytest.fixture
def frozen_source():
    runtime = SimpleNamespace(recovery_record=None, skills={"catalog": "unchanged"})
    packages = CapabilityPackages(runtime)
    git = GitRepo(host="git.example.test", repo="owner/tools", ref="main", subpath="library")
    bodies = {
        "SKILL.md": b"candidate definition",
        "script.sh": b"#!/bin/sh\necho candidate\n",
        "unselected.bin": b"\x00\xffcandidate",
        "nested/info.txt": b"candidate nested file",
    }
    candidate = {
        "files": {
            path: file_metadata(body, 0o755 if path == "script.sh" else 0o644)
            for path, body in bodies.items()
        },
        "directories": {
            path: {"source_mode": 0o755, "materialized_mode": 0o755}
            for path in (".", "nested", "empty")
        },
        "git_commit": "2" * 40,
        "generation": "first",
        "source_bindings": {},
        "source_scope": "package-root",
        "read_only": "cooperative",
    }
    candidate["revision"] = _source_revision(
        candidate["files"], candidate["directories"], candidate["git_commit"]
    )
    declarations = (
        CapabilityPackageConfig(id="git:source", manifest_target="source"),
        CapabilityPackageConfig(id="full", manifest_target="source"),
        CapabilityPackageConfig(
            id="selected", manifest_target="source", resources=("script.sh", "nested", "empty")
        ),
        CapabilityPackageConfig(id="nested", manifest_target="source/nested"),
    )
    for declaration in declarations:
        package = _Package(
            declaration=declaration,
            root=".koder/capabilities/" + declaration.id.replace(":", "-"),
            source=git,
            binding_digest=_digest(declaration.id),
            published=True,
        )
        package.record = {
            **deepcopy(candidate),
            "binding_digest": package.binding_digest,
            "root": package.root,
            "git_commit": "1" * 40,
        }
        package.record["revision"] = _source_revision(
            package.record["files"], package.record["directories"], "1" * 40
        )
        packages.packages[declaration.id] = package
    canonical = packages.packages["git:source"]
    canonical.workspace_target, canonical.target_published = "source", True
    packages._git_sources["source"] = canonical
    packages._git_bindings.update(
        {
            "full": ("source", PurePosixPath()),
            "selected": ("source", PurePosixPath()),
            "nested": ("source", PurePosixPath("nested")),
        }
    )
    candidate.update(binding_digest=canonical.binding_digest, root=canonical.root)
    source = {
        "binding_digest": canonical.binding_digest,
        "source_revision": canonical.record["revision"],
        "git_commit": "1" * 40,
        "status": "frozen",
        "charged": True,
        "views": {
            package_id: {
                "binding_digest": package.binding_digest,
                "source_revision": package.record["revision"],
                "root": package.root,
                "workspace_target": package.workspace_target,
                "published": package.published,
            }
            for package_id, package in packages.packages.items()
        },
        # Deliberately nonexistent: this helper must never access candidate bytes.
        "candidate": {"record": candidate, "staging": "capability-inputs/package-unread"},
    }
    return packages, source, bodies


def test_projects_all_views_from_one_canonical_candidate_without_mutation(frozen_source):
    packages, source, bodies = frozen_source
    active = deepcopy({key: vars(value) for key, value in packages.packages.items()})
    original_source = deepcopy(source)
    projection = project_git_views(packages, source)
    views = projection["packages"]
    canonical, full, selected, nested = (
        views[key] for key in ("git:source", "full", "selected", "nested")
    )
    assert full["record"]["files"] == canonical["record"]["files"]
    assert full["sources"] == canonical["sources"] == {path: path for path in bodies}
    assert selected["sources"] == {"script.sh": "script.sh", "nested/info.txt": "nested/info.txt"}
    assert "unselected.bin" not in selected["record"]["files"]
    assert "empty" in selected["record"]["directories"]
    assert nested["sources"] == {"info.txt": "nested/info.txt"}
    assert set(nested["record"]["directories"]) == {"."}
    for package_id, view in views.items():
        package = packages.packages[package_id]
        assert view["package_id"] == package_id
        assert view["binding_digest"] == view["record"]["binding_digest"] == package.binding_digest
        assert view["package_root"] == view["root"] == view["record"]["root"] == package.root
        assert view["source_revision"] == package.record["revision"]
        assert view["root_kind"] == "directory" and not view["writable"]
        record = view["record"]
        assert record["git_commit"] == "2" * 40
        assert record["revision"] == _source_revision(
            record["files"], record["directories"], "2" * 40
        )
        for relative, canonical_path in view["sources"].items():
            assert (
                record["files"][relative] == source["candidate"]["record"]["files"][canonical_path]
            )
            assert (
                record["files"][relative]["sha256"]
                == file_metadata(bodies[canonical_path])["sha256"]
            )
    assert selected["record"]["files"]["script.sh"]["source_mode"] == 0o755
    assert selected["record"]["files"]["script.sh"]["materialized_mode"] == 0o555
    workspace = projection["workspace"]
    assert workspace["root"] == "source" and workspace["writable"]
    assert workspace["package_root"] == canonical["root"]
    assert (
        workspace["record"] == canonical["record"] and workspace["sources"] == canonical["sources"]
    )
    assert source == original_source
    assert {key: vars(value) for key, value in packages.packages.items()} == active
    assert packages.runtime.skills == {"catalog": "unchanged"}
    selected["record"]["files"]["script.sh"]["source_mode"] = 0
    assert source == original_source
    assert canonical["record"]["files"]["script.sh"]["source_mode"] == 0o755


@pytest.mark.parametrize("root_kind", ["missing", "file"])
def test_removed_resources_empty_directories_and_whole_roots_remain_missing_or_replaced(
    frozen_source, root_kind
):
    packages, source, _ = frozen_source
    record = source["candidate"]["record"]
    del record["files"]["script.sh"]
    del record["files"]["nested/info.txt"]
    del record["directories"]["nested"]
    del record["directories"]["empty"]
    if root_kind == "file":
        record["files"]["nested"] = file_metadata(b"directory became a file")
    record["revision"] = _source_revision(
        record["files"], record["directories"], record["git_commit"]
    )
    views = project_git_views(packages, source)["packages"]
    selected = views["selected"]
    assert "script.sh" not in selected["record"]["files"]
    assert "empty" not in selected["record"]["directories"]
    assert "nested/info.txt" not in selected["record"]["files"]
    assert selected["record"]["directories"] == {".": record["directories"]["."]}
    nested = views["nested"]
    assert nested["root_kind"] == root_kind
    assert nested["record"]["directories"] == {}
    assert nested["record"]["files"] == (
        {".": record["files"]["nested"]} if root_kind == "file" else {}
    )
    assert nested["sources"] == ({".": "nested"} if root_kind == "file" else {})


@pytest.mark.parametrize(
    "path", ["../outside", "/outside", "nested/../outside", "nested//info.txt"]
)
def test_rejects_candidate_paths_outside_normalized_canonical_scope(frozen_source, path):
    packages, source, _ = frozen_source
    source["candidate"]["record"]["files"][path] = file_metadata(b"outside")
    with pytest.raises(ValueError):
        project_git_views(packages, source)


def test_rejects_changed_package_binding(frozen_source):
    packages, source, _ = frozen_source
    packages.packages["nested"].root = ".koder/capabilities/rebound"
    with pytest.raises(ValueError, match="package binding"):
        project_git_views(packages, source)
