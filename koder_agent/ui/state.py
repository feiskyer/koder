"""Presentation-only state and a ledger for terminal history commits."""

from __future__ import annotations

from dataclasses import replace

from .contracts import (
    ApplyResult,
    ComposerDraft,
    InputMode,
    InteractionDraft,
    SectionAppend,
    SectionEvent,
    SectionKey,
    SectionSeal,
    SectionSnapshot,
    StateConflictError,
    UIOwner,
)


class PresentationState:
    """Own UI state without claiming ownership of tools, queues or approvals.

    A final block being committed means it was displayed, not that its tool was
    executed or its prompt delivered. The host must acknowledge a successful
    terminal write explicitly; applying a seal alone does not commit history.
    """

    def __init__(self, owner: UIOwner) -> None:
        self.owner = owner
        self.draft = ComposerDraft()
        self.interaction: InteractionDraft | None = None
        self.details_open = False
        self.closed = False
        self._mode = InputMode.IDLE
        self._sections: dict[SectionKey, SectionSnapshot] = {}
        self._last_events: dict[SectionKey, SectionEvent] = {}
        self._committed: dict[SectionKey, int] = {}
        self.pruned_sections = 0

    @property
    def mode(self) -> InputMode:
        if self.closed:
            return InputMode.CLOSED
        if self.interaction is not None:
            return InputMode.AWAITING_INPUT
        return self._mode

    @property
    def sections(self) -> tuple[SectionSnapshot, ...]:
        return tuple(self._sections.values())

    def section(self, key: SectionKey) -> SectionSnapshot:
        return self._sections[key]

    def apply(self, event: SectionEvent) -> ApplyResult:
        if self.closed:
            return ApplyResult.RETIRED
        if event.owner != self.owner:
            return ApplyResult.FOREIGN_OWNER
        if event.key in self._committed and event.key not in self._sections:
            # Content evicted from the bounded details cache still has an
            # exactly-once write receipt. A late snapshot cannot resurrect it.
            return ApplyResult.DUPLICATE
        if self._last_events.get(event.key) == event:
            return ApplyResult.DUPLICATE
        current = self._sections.get(event.key)
        if current is not None and event.revision < current.revision:
            return ApplyResult.STALE

        if isinstance(event, SectionSnapshot):
            candidate = event
            if current is not None and event.kind != current.kind:
                raise StateConflictError("section kind cannot change identity")
        elif current is None:
            raise StateConflictError("section needs an initial source snapshot")
        elif isinstance(event, SectionAppend):
            if current.phase.terminal:
                raise StateConflictError("cannot append to a sealed section")
            if event.base_revision != current.revision:
                raise StateConflictError("append base revision does not match")
            candidate = replace(current, revision=event.revision, text=current.text + event.text)
        elif isinstance(event, SectionSeal):
            candidate = replace(
                current,
                revision=event.revision,
                phase=event.phase,
                text=current.text if event.text is None else event.text,
            )
        else:
            raise TypeError("unsupported presentation event")

        if current is not None:
            if current.source_id is not None and candidate.source_id is None:
                # Optional fields may be omitted by a newer full snapshot, but
                # omission must not erase an already established call identity.
                candidate = replace(candidate, source_id=current.source_id)
            if candidate == current:
                return ApplyResult.DUPLICATE
            if event.revision == current.revision:
                raise StateConflictError("conflicting update for the same revision")
            if current.phase.terminal:
                raise StateConflictError("cannot revise a sealed section")
            if (
                current.source_id is not None
                and candidate.source_id is not None
                and current.source_id != candidate.source_id
            ):
                raise StateConflictError("section source identity cannot change")

        self._sections[event.key] = candidate
        self._last_events[event.key] = event
        return ApplyResult.APPLIED

    def pending_commits(self) -> list[SectionSnapshot]:
        if self.closed or self.details_open or self.interaction is not None:
            return []
        pending = []
        for key, section in self._sections.items():
            if key in self._committed:
                continue
            # Native scrollback is append-only: a later terminal block may not
            # overtake an earlier live paragraph/tool and then be "reordered".
            if not section.phase.terminal:
                break
            pending.append(section)
        return pending

    def is_committed(self, key: SectionKey) -> bool:
        return key in self._committed

    def mark_committed(self, key: SectionKey, revision: int) -> bool:
        if self.closed:
            return False
        if key in self._committed:
            return False
        section = self._sections[key]
        if not section.phase.terminal or revision != section.revision:
            raise StateConflictError("history commit needs the exact sealed revision")
        self._committed[key] = revision
        return True

    def discard_live(self, key: SectionKey) -> bool:
        """Discard a superseded, never-committed source tail only."""
        current = self._sections.get(key)
        if current is None or current.phase.terminal or key in self._committed:
            return False
        self._sections.pop(key)
        self._last_events.pop(key, None)
        return True

    def order_pending_turn(self, turn_id: str, source_order: dict[str, int]) -> None:
        """Repair producer-known group order only in this turn's unwritten slots."""

        def position(key: SectionKey):
            source, _, part = key.section_id.partition(":")
            return source_order.get(source, len(source_order)), int(part) if part.isdigit() else -1

        keys = [
            key for key in self._sections if key.turn_id == turn_id and key not in self._committed
        ]
        ordered = iter(sorted(keys, key=position))
        movable = set(keys)
        self._sections = {
            target: self._sections[target]
            for key in self._sections
            for target in [next(ordered) if key in movable else key]
        }

    def prune_committed(
        self, *, max_sections: int = 512, max_chars: int = 2 * 1024 * 1024
    ) -> tuple[SectionKey, ...]:
        """Bound retained source, not Session data or native terminal history.

        Compact write identities remain for exactly-once suppression. Unsealed
        or deferred blocks are never dropped to make a memory metric look good.
        """
        removed = []
        characters = sum(len(section.text) for section in self._sections.values())
        for key, section in tuple(self._sections.items()):
            if len(self._sections) <= max_sections and characters <= max_chars:
                break
            if key not in self._committed:
                continue
            self._sections.pop(key)
            self._last_events.pop(key, None)
            removed.append(key)
            characters -= len(section.text)
        self.pruned_sections += len(removed)
        return tuple(removed)

    def set_mode(self, mode: InputMode) -> None:
        mode = InputMode(mode)
        if mode is InputMode.CLOSED:
            self.retire()
            return
        if self.closed:
            return
        if mode is InputMode.AWAITING_INPUT:
            raise ValueError("input mode is derived from an owned interaction request")
        if mode != self._mode:
            self._mode = mode
            self._invalidate_draft_callbacks()

    def replace_draft(
        self,
        text: str,
        *,
        cursor_position: int | None = None,
        selection_anchor: int | None = None,
        expected_generation: int | None = None,
    ) -> bool:
        if self.closed:
            return False
        if expected_generation is not None and expected_generation != self.draft.generation:
            return False
        candidate = ComposerDraft(
            text=text,
            cursor_position=len(text) if cursor_position is None else cursor_position,
            selection_anchor=selection_anchor,
            generation=self.draft.generation,
        )
        if candidate != self.draft:
            self.draft = replace(candidate, generation=candidate.generation + 1)
        return True

    def begin_interaction(self, request_id: str, prompt: str) -> None:
        if self.closed or self.interaction is not None:
            raise StateConflictError("cannot replace an owned interaction request")
        if not request_id:
            raise ValueError("interaction requires a request identity")
        self.interaction = InteractionDraft(request_id=request_id, prompt=prompt)
        self._invalidate_draft_callbacks()

    def replace_interaction(self, request_id: str, text: str) -> bool:
        if self.closed or self.interaction is None or self.interaction.request_id != request_id:
            return False
        self.interaction = replace(self.interaction, text=text)
        return True

    def finish_interaction(self, request_id: str) -> str | None:
        if self.interaction is None or self.interaction.request_id != request_id:
            return None
        answer = self.interaction.text
        self.interaction = None
        self._invalidate_draft_callbacks()
        return answer

    def open_details(self) -> None:
        if not self.closed and not self.details_open:
            self.details_open = True
            self._invalidate_draft_callbacks()

    def close_details(self) -> None:
        if self.details_open:
            self.details_open = False
            self._invalidate_draft_callbacks()

    def retire(self) -> None:
        self.closed = True
        self._mode = InputMode.CLOSED
        self.interaction = None
        self.details_open = False
        self._invalidate_draft_callbacks()

    def _invalidate_draft_callbacks(self) -> None:
        self.draft = replace(self.draft, generation=self.draft.generation + 1)
