"""Expand declared workspace path arguments without evaluating shell text."""

from __future__ import annotations

import posixpath
import re
from pathlib import PurePosixPath


def resolve_bound_argument(value: str, package_root: str, workspace_root: str) -> str:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("workspace arguments must be strings without NUL")
    workspace, package = PurePosixPath(workspace_root), PurePosixPath(package_root)
    if any(
        not root.is_absolute() or ".." in root.parts for root in (workspace, package)
    ) or not package.is_relative_to(workspace):
        raise ValueError("package root must be a normalized path inside the workspace")
    if "${" not in value:
        return value
    prefix = ""
    match = re.fullmatch(r"(--?[A-Za-z0-9][A-Za-z0-9_-]*=)(.*)", value, re.S)
    if match:
        prefix, value = match.groups()
    for variable, root in (("${PACKAGE}", package), ("${WORKSPACE}", workspace)):
        if value == variable or value.startswith(variable + "/"):
            suffix = value[len(variable) :].lstrip("/")
            if "\\" in suffix or "${" in suffix:
                raise ValueError("workspace path variables cannot be mixed or use backslashes")
            target = PurePosixPath(posixpath.normpath(str(root / suffix)))
            if not target.is_relative_to(root):
                raise ValueError("workspace path argument escapes its declared root")
            return prefix + str(target)
    raise ValueError(
        "path variables are allowed only as ${PACKAGE}/path or ${WORKSPACE}/path arguments"
    )
