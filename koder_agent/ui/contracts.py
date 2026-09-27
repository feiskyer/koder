"""Small, in-process presentation contracts; no execution or persistence policy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class SectionKind(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    REASONING = "reasoning"
    TOOL = "tool"
    COMMAND = "command"
    SHELL = "shell"
    NOTICE = "notice"
    OPAQUE = "opaque"


class SectionPhase(str, Enum):
    LIVE = "live"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self is not SectionPhase.LIVE


class Retention(str, Enum):
    """What the producer retained, not what a UI can reconstruct."""

    COMPLETE = "complete"
    TRUNCATED = "truncated"
    UNKNOWN = "unknown"


class InputMode(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    AWAITING_INPUT = "awaiting_input"
    CANCELLING = "cancelling"
    CLOSED = "closed"


class ApplyResult(str, Enum):
    APPLIED = "applied"
    DUPLICATE = "duplicate"
    STALE = "stale"
    FOREIGN_OWNER = "foreign_owner"
    RETIRED = "retired"


class StateConflictError(ValueError):
    """An inconsistent presentation update needs a fresh source snapshot."""


def _revision(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("section revision must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class UIOwner:
    session_id: str
    epoch: str

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.session_id, self.epoch)
        ):
            raise ValueError("UI owner requires session and epoch identities")


@dataclass(frozen=True, slots=True)
class SectionKey:
    turn_id: str
    section_id: str

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.turn_id, self.section_id)
        ):
            raise ValueError("section requires turn and section identities")


@dataclass(frozen=True, slots=True)
class SectionSnapshot:
    owner: UIOwner
    key: SectionKey
    revision: int
    kind: SectionKind
    text: str
    phase: SectionPhase = SectionPhase.LIVE
    source_id: str | None = None
    retention: Retention = Retention.UNKNOWN
    full_output_ref: str | None = None

    def __post_init__(self) -> None:
        _revision(self.revision)
        if not isinstance(self.text, str):
            raise TypeError("section source must be text")
        object.__setattr__(self, "kind", SectionKind(self.kind))
        object.__setattr__(self, "phase", SectionPhase(self.phase))
        object.__setattr__(self, "retention", Retention(self.retention))


@dataclass(frozen=True, slots=True)
class SectionAppend:
    owner: UIOwner
    key: SectionKey
    base_revision: int
    revision: int
    text: str

    def __post_init__(self) -> None:
        _revision(self.base_revision)
        _revision(self.revision)
        if self.revision <= self.base_revision:
            raise ValueError("append revision must advance its base revision")
        if not isinstance(self.text, str):
            raise TypeError("section delta must be text")


@dataclass(frozen=True, slots=True)
class SectionSeal:
    owner: UIOwner
    key: SectionKey
    revision: int
    phase: SectionPhase
    text: str | None = None

    def __post_init__(self) -> None:
        _revision(self.revision)
        object.__setattr__(self, "phase", SectionPhase(self.phase))
        if not self.phase.terminal:
            raise ValueError("seal requires a terminal phase")
        if self.text is not None and not isinstance(self.text, str):
            raise TypeError("final source must be text")


SectionEvent = SectionSnapshot | SectionAppend | SectionSeal


@dataclass(frozen=True, slots=True)
class ComposerDraft:
    text: str = ""
    cursor_position: int = 0
    selection_anchor: int | None = None
    generation: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.cursor_position <= len(self.text):
            raise ValueError("draft cursor is outside the logical text")
        if self.selection_anchor is not None and not 0 <= self.selection_anchor <= len(self.text):
            raise ValueError("draft selection is outside the logical text")


@dataclass(frozen=True, slots=True)
class InteractionDraft:
    request_id: str
    prompt: str
    text: str = ""
