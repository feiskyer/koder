"""Pure projections of one frozen Git candidate into its existing package views."""

from __future__ import annotations

from copy import deepcopy
from pathlib import PurePosixPath

from .capabilities import CapabilityPackages, _source_revision
from .manifest import workspace_relative_path


def _relative(value, *, root=False):
    if root and value == ".":
        return PurePosixPath()
    path = workspace_relative_path(value)
    if path.as_posix() != value:
        raise ValueError("Git candidate paths must be normalized within their source")
    return path


def project_git_views(packages: CapabilityPackages, source: dict) -> dict:
    """Project one validated fetch source, without I/O or package/index mutation.

    ``sources`` maps view-relative files into the shared canonical staging tree.
    ``root_kind`` distinguishes a directory, deletion, and a file replacing the
    root (``.``). The separate writable view retains its canonical package ID and
    record; only its destination root changes. Both mode sets remain available.
    """
    if source["status"] != "frozen" or not source["charged"]:
        raise ValueError("Git view projection requires a frozen candidate")
    candidate = source["candidate"]["record"]
    canonical = next(
        (
            package
            for package in packages._git_sources.values()
            if package.binding_digest == source["binding_digest"]
            and package.declaration.id in source["views"]
            and package.root == candidate["root"]
        ),
        None,
    )
    if canonical is None or candidate["binding_digest"] != canonical.binding_digest:
        raise ValueError("Git candidate no longer matches its canonical package binding")
    target = canonical.workspace_target
    views = {canonical.declaration.id: (canonical, PurePosixPath())}
    views.update(
        {
            package_id: (packages.packages[package_id], _relative(str(subpath), root=True))
            for package_id, (origin, subpath) in packages._git_bindings.items()
            if origin == target
        }
    )
    if views.keys() != source["views"].keys():
        raise ValueError("Git candidate package views changed after freezing")
    files = {_relative(path): value for path, value in candidate["files"].items()}
    directories = {
        _relative(path, root=True): value for path, value in candidate["directories"].items()
    }
    result = {}
    for package_id, (package, subpath) in views.items():
        baseline = source["views"][package_id]
        if (
            package.declaration.id != package_id
            or package.binding_digest != baseline["binding_digest"]
            or package.root != baseline["root"]
            or package.workspace_target != baseline["workspace_target"]
        ):
            raise ValueError("Git candidate view no longer matches its package binding")
        _relative(package.root)
        selected = package.declaration.resources
        resources = None if selected is None else tuple(_relative(item) for item in selected)
        desired_files, desired_dirs, sources = {}, {}, {}
        root_kind = (
            "directory" if subpath in directories else "file" if subpath in files else "missing"
        )
        if root_kind == "file":
            desired_files["."] = deepcopy(files[subpath])
            sources["."] = subpath.as_posix()
        elif root_kind == "directory":
            for is_directory, entries, desired in (
                (False, files, desired_files),
                (True, directories, desired_dirs),
            ):
                for path, metadata in entries.items():
                    if not path.is_relative_to(subpath):
                        continue
                    relative = path.relative_to(subpath)
                    if (
                        resources is not None
                        and relative != PurePosixPath()
                        and not any(
                            relative.is_relative_to(item)
                            or is_directory
                            and item.is_relative_to(relative)
                            for item in resources
                        )
                    ):
                        continue
                    desired[relative.as_posix()] = deepcopy(metadata)
                    if not is_directory:
                        sources[relative.as_posix()] = path.as_posix()
        record = {
            **deepcopy(candidate),
            "binding_digest": package.binding_digest,
            "root": package.root,
            "files": desired_files,
            "directories": desired_dirs,
            "revision": _source_revision(desired_files, desired_dirs, candidate["git_commit"]),
            "source_scope": "declared-resources" if resources is not None else "package-root",
        }
        result[package_id] = {
            "package_id": package_id,
            "binding_digest": package.binding_digest,
            "source_revision": baseline["source_revision"],
            "package_root": package.root,
            "root": package.root,
            "published": baseline["published"],
            "writable": False,
            "root_kind": root_kind,
            "subpath": subpath.as_posix(),
            "record": record,
            "sources": sources,
        }
    workspace = None
    if target is not None:
        _relative(target)
        workspace = {
            **deepcopy(result[canonical.declaration.id]),
            "root": target,
            "published": canonical.target_published,
            "writable": True,
        }
    return {"packages": result, "workspace": workspace}
