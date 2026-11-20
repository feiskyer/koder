"""Lightweight renderer selection and opt-in, non-overwriting test receipts.

Interactive terminals always use the next renderer. Non-interactive runs and
``TERM=dumb`` resolve to plain output (the interactive session refuses them).
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class RendererMode(str, Enum):
    NEXT = "next"
    PLAIN = "plain"


@dataclass(frozen=True, slots=True)
class RendererSelection:
    requested: RendererMode
    effective: RendererMode
    reason: str = "requested"


def resolve_renderer(
    *,
    environ: Mapping[str, str] | None = None,
    interactive: bool = True,
) -> RendererSelection:
    env = os.environ if environ is None else environ
    requested = RendererMode.NEXT
    if not interactive:
        return RendererSelection(requested, RendererMode.PLAIN, "non-interactive")
    from .frontend import current_frontend

    if current_frontend() is not None:
        # A bound frontend owns presentation; the terminal type is irrelevant.
        return RendererSelection(requested, requested, "frontend")
    if env.get("TERM", "").strip().lower() == "dumb":
        return RendererSelection(requested, RendererMode.PLAIN, "dumb-terminal")
    return RendererSelection(requested, requested)


class RendererProbe:
    """Record identity after a real application frame, not a requested flag.

    Disabled by default. A driver must provide a fresh absolute path. Exclusive
    creation avoids overwriting an existing artifact or following a symlink;
    an unavailable diagnostic path never changes application execution.
    """

    def __init__(
        self,
        selection: RendererSelection,
        *,
        environ: Mapping[str, str] | None = None,
        epoch: str | None = None,
    ) -> None:
        env = os.environ if environ is None else environ
        raw_path = env.get("KODER_TUI_PROBE_PATH")
        path = Path(raw_path) if raw_path else None
        self.path = path if path is not None and path.is_absolute() else None
        self.run_id = env.get("KODER_TUI_RUN_ID", "")
        self.selection = selection
        self.epoch = epoch or uuid.uuid4().hex
        self._attempted = False

    def record_first_frame(self, effective: RendererMode, *, columns: int, rows: int) -> bool:
        if (
            self._attempted
            or self.path is None
            or self.selection.effective is RendererMode.PLAIN
            or effective is RendererMode.PLAIN
            or type(columns) is not int
            or type(rows) is not int
            or columns <= 0
            or rows <= 0
        ):
            return False
        self._attempted = True
        payload = {
            "protocol_version": 1,
            "stage": "first_frame",
            "run_id": self.run_id,
            "requested_renderer": self.selection.requested.value,
            "effective_renderer": effective.value,
            "ui_epoch": self.epoch,
            "pid": os.getpid(),
            "runtime_python": sys.executable,
            "columns": columns,
            "rows": rows,
        }
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self.path, flags, 0o600)
        except OSError:
            return False
        try:
            try:
                stream = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                with suppress(OSError):
                    os.close(fd)
                raise
            with stream:
                stream.write(json.dumps(payload, ensure_ascii=True) + "\n")
        except (OSError, ValueError):
            # Leave any incomplete owned receipt visible to the driver as a
            # failure. Never unlink a path that another actor could replace.
            return False
        return True
