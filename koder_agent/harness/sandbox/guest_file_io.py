"""Symlink-safe ``O_NOFOLLOW`` guest file I/O helpers for VM and container backends."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

# Distinct exit codes so host callers can map guest errors unambiguously.
EXIT_NOT_FOUND = 44
EXIT_SYMLINK_OR_ESCAPE = 45
EXIT_NOT_REGULAR = 46

# Arguments: root_path target_path [max_bytes]
GUEST_READ_SCRIPT = r"""
import errno, os, stat, sys
root = os.path.normpath(sys.argv[1])
target = os.path.normpath(sys.argv[2])
max_bytes = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
rel = os.path.relpath(target, root)
if rel == "." or rel == ".." or rel.startswith(".." + os.sep) or os.path.isabs(rel):
    sys.exit(45)
parts = [p for p in rel.split(os.sep) if p and p != "."]
if not parts:
    sys.exit(46)
dfd = None
try:
    dfd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    for part in parts[:-1]:
        nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
        os.close(dfd)
        dfd = nfd
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    ffd = os.open(parts[-1], flags, dir_fd=dfd)
    try:
        st = os.fstat(ffd)
        if not stat.S_ISREG(st.st_mode):
            sys.exit(46)
        remaining = max_bytes
        while True:
            want = 65536 if remaining is None else min(65536, remaining)
            if want <= 0:
                break
            chunk = os.read(ffd, want)
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            if remaining is not None:
                remaining -= len(chunk)
        sys.stdout.buffer.flush()
    finally:
        os.close(ffd)
except FileNotFoundError:
    sys.exit(44)
except OSError as exc:
    if exc.errno == errno.ENOENT:
        sys.exit(44)
    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
        sys.exit(45)
    if exc.errno == errno.EISDIR:
        sys.exit(46)
    sys.stderr.write(str(exc) + "\n")
    sys.exit(1)
finally:
    if dfd is not None:
        os.close(dfd)
""".strip()

# Arguments: root_path target_path (reads payload from stdin)
GUEST_WRITE_SCRIPT = r"""
import errno, os, stat, sys
root = os.path.normpath(sys.argv[1])
target = os.path.normpath(sys.argv[2])
rel = os.path.relpath(target, root)
if rel == "." or rel == ".." or rel.startswith(".." + os.sep) or os.path.isabs(rel):
    sys.exit(45)
parts = [p for p in rel.split(os.sep) if p and p != "."]
if not parts:
    sys.exit(46)
dfd = None
try:
    os.makedirs(root, mode=0o755, exist_ok=True)
    dfd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    for part in parts[:-1]:
        try:
            os.mkdir(part, 0o755, dir_fd=dfd)
        except FileExistsError:
            pass
        nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
        os.close(dfd)
        dfd = nfd
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    ffd = os.open(parts[-1], flags, 0o644, dir_fd=dfd)
    try:
        st = os.fstat(ffd)
        if not stat.S_ISREG(st.st_mode):
            sys.exit(46)
        while True:
            chunk = sys.stdin.buffer.read(65536)
            if not chunk:
                break
            view = memoryview(chunk)
            while view:
                written = os.write(ffd, view)
                view = view[written:]
    finally:
        os.close(ffd)
except OSError as exc:
    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
        sys.exit(45)
    if exc.errno in (errno.EISDIR, getattr(errno, "ENXIO", -1)):
        sys.exit(46)
    sys.stderr.write(str(exc) + "\n")
    sys.exit(1)
finally:
    if dfd is not None:
        os.close(dfd)
""".strip()


def anchor_root_for(
    target: Path | PurePosixPath | str, manifest_root: Path | PurePosixPath | str, extra_grants=()
) -> str:
    """Return the deepest granted root that lexically contains ``target``."""
    target_posix = PurePosixPath(os.path.normpath(str(target)))
    candidates = [PurePosixPath(os.path.normpath(str(manifest_root)))]
    for grant in extra_grants or ():
        candidates.append(PurePosixPath(os.path.normpath(str(grant))))
    best: PurePosixPath | None = None
    for candidate in candidates:
        if target_posix.is_relative_to(candidate):
            if best is None or len(candidate.parts) > len(best.parts):
                best = candidate
    return str(best) if best is not None else "/"


def read_command(
    root: str,
    target: Path | PurePosixPath | str,
    *,
    max_bytes: int | None = None,
) -> list[str]:
    args = ["python3", "-I", "-c", GUEST_READ_SCRIPT, str(root), str(target)]
    if max_bytes is not None:
        args.append(str(int(max_bytes)))
    return args


def write_command(root: str, target: Path | PurePosixPath | str) -> list[str]:
    return ["python3", "-I", "-c", GUEST_WRITE_SCRIPT, str(root), str(target)]
