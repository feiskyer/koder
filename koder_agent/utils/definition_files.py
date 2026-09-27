"""Read-only discovery of definition files through cycle-safe directory links."""

from __future__ import annotations

import errno
import fnmatch
import stat
from collections.abc import Iterator
from pathlib import Path

_UNAVAILABLE = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}


def definition_files(root: Path, pattern: str) -> Iterator[Path]:
    """Follow file/directory links, retaining logical paths and avoiding ancestor cycles."""

    def walk(directory: Path, ancestors: frozenset[tuple[int, int]]) -> Iterator[Path]:
        try:
            info = directory.stat()
            if not stat.S_ISDIR(info.st_mode):
                return
            identity = (info.st_dev, info.st_ino)
            if identity in ancestors:
                return
            entries = sorted(directory.iterdir())
        except OSError as exc:
            if exc.errno in _UNAVAILABLE:
                return
            raise
        ancestors = ancestors | {identity}
        for entry in entries:
            try:
                mode = entry.stat().st_mode
            except OSError as exc:
                if exc.errno in _UNAVAILABLE:
                    continue
                raise
            if stat.S_ISDIR(mode):
                if entry.name not in {".git", ".hg", ".svn", "__pycache__"}:
                    yield from walk(entry, ancestors)
            elif stat.S_ISREG(mode) and fnmatch.fnmatchcase(entry.name, pattern):
                yield entry

    yield from walk(Path(root), frozenset())
