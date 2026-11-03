"""A session-owned, persistent prompt-toolkit host.

The existing editor builds the widgets and key bindings. This object owns their
lifetime, presentation history, submissions and human-input requests; execution
and permissions remain with their existing services.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
import weakref
from collections import deque
from contextlib import asynccontextmanager, suppress
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from prompt_toolkit.application import create_app_session, run_in_terminal
from prompt_toolkit.data_structures import Point
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding.vi_state import InputMode as ViInputMode
from prompt_toolkit.renderer import print_formatted_text as write_formatted_text
from rich.cells import chop_cells
from rich.text import Text

from koder_agent.core.queued_input import (
    QueuedInputEntry,
    QueuedInputManager,
    QueuePhase,
    plan_followup_turns,
)
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from . import theme
from .contracts import (
    ApplyResult,
    InputMode,
    Retention,
    SectionKey,
    SectionKind,
    SectionPhase,
    SectionSeal,
    SectionSnapshot,
    UIOwner,
)
from .copy import INTERRUPTED, format_elapsed, plural, ui_debug_enabled
from .panels.approvals import ApprovalPrompt, OptionPrompt, decision_record, render_option_block
from .render_cache import RenderCache
from .segments import fragments_text, render_to_fragments, sanitize_text, user_message
from .selection import RendererMode, RendererProbe, RendererSelection
from .state import PresentationState
from .theme import ptk_style
from .transcript import TranscriptBlock, TranscriptPager

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from prompt_toolkit.application import Application
    from prompt_toolkit.buffer import Buffer

    from koder_agent.core.interactive import InteractivePrompt

    from .interactions import InputRequest


# Keys reaching a freshly shown option list within this many seconds are
# typeahead (a queued message, a stray Enter), never an answer. Each swallowed
# key extends the window, so a burst of typing keeps being ignored until the
# user pauses. Escape (a denial) is never delayed.
OPTION_ARM_SECONDS = 0.4

# Turn-level block kinds separated by exactly one blank line when the kind
# changes (§11.2 spacing). USER pads itself; rows inside one kind stay tight.
_SPACED_KINDS = frozenset(
    {
        SectionKind.ASSISTANT,
        SectionKind.REASONING,
        SectionKind.TOOL,
        SectionKind.NOTICE,
        SectionKind.COMMAND,
        SectionKind.SHELL,
    }
)


def _needs_block_gap(
    previous: tuple[SectionKind, str] | None, kind: SectionKind, text: str
) -> bool:
    """One blank line between adjacent blocks of different turn-level kinds."""
    if previous is None:
        return False
    previous_kind, previous_text = previous
    if previous_kind is kind or previous_kind not in _SPACED_KINDS or kind not in _SPACED_KINDS:
        return False
    return not (previous_text.endswith("\n\n") or text.startswith("\n"))


# Queue preview and turn lifecycle copy (§11.3, §11.5).
QUEUE_PREVIEW_ITEMS = 3
QUEUE_RUNNING_HINT = "delivered after the next tool call, or sent when this turn ends"
QUEUE_HELD_HINT = "enter send · alt+↑ edit"
# With a draft in the composer, Enter sends the draft, not the held queue.
QUEUE_HELD_DRAFT_HINT = "alt+↑ edit queued"
QUEUE_KEPT_HINT = "kept until you press enter · alt+↑ edit"
QUEUE_EDIT_HINT = "alt+↑ edit"
# Running with unheld items: Enter queued a steer message (§13.1). Esc then
# interrupts AND sends it (decision D1); Ctrl+C interrupts and keeps it.
QUEUE_STEER_LABEL = "Steer"
QUEUE_LABEL = "Queued"
QUEUE_STEER_HINT = "interrupt and send · alt+↑ edit"
INTERRUPT_HINT = "to interrupt"
INTERRUPT_AND_SEND_HINT = "to interrupt and send"
QUEUE_EDITING_RUNNING = "Editing queued message · enter save · esc cancel"
QUEUE_EDITING_IDLE = "Editing queued message · enter send · esc cancel"
INTERRUPTED_NOTICE = f"■ {INTERRUPTED}"
CANCELLING_TURN = "Cancelling turn…"
# Model turns shorter than this do not get a "Worked for" line.
WORKED_MIN_SECONDS = 3.0
# A transient notice stays visible this long once shown; older ones resurface.
NOTICE_EVENT_SECONDS = 4.0
NOTICE_EVENT_LIMIT = 3


def _worked_for(seconds: float) -> str:
    """``7s`` under a minute, then ``1m 05s`` (§11.5 number formats)."""
    return format_elapsed(seconds)


@dataclass
class _Notice:
    text: str
    seq: int = 0
    event: bool = False
    shown_at: float | None = None


class TerminalOperationCancelledError(Exception):
    """The user cancelled one foreground operation, not the whole UI session."""


@dataclass(frozen=True)
class _SessionDraftSnapshot:
    document: Document
    queued: tuple[str, ...]
    recovered: tuple[str, ...]
    queue_edit: tuple[str, Document] | None = None

    @property
    def queued_count(self) -> int:
        """Unsent queued messages banked with this session, including an edit."""
        return len(self.queued) + (self.queue_edit is not None)


def banked_queue_notice(count: int) -> str:
    """Count-only notice: the other session's text is never shown here."""
    return f"{plural(count, 'queued message')} kept with the previous session"


class _QueueView:
    """Stable widget reference while the actual queue service may change."""

    def __init__(self, host: TerminalHost) -> None:
        self.host = host

    @property
    def approval_broker(self):
        return self.host.queue_manager.approval_broker

    def has_pending(self) -> bool:
        return self.host.queue_manager.has_pending()

    def visible_lines(self) -> list[str]:
        entries = self.host.queue_manager.entries
        if not entries:
            return []
        held = self.host.queue_held
        width = max(4, self.host.app.output.get_size().columns) if self.host.app else 80
        label = QUEUE_LABEL
        if held:
            buffer = self.host.buffer
            has_draft = buffer is not None and bool(buffer.text.strip())
            hint = QUEUE_HELD_DRAFT_HINT if has_draft else QUEUE_HELD_HINT
        elif self.host.queue_manager.has_unheld():
            label = QUEUE_STEER_LABEL
            hint = QUEUE_RUNNING_HINT
        else:
            # Only items kept after an interrupt: the running turn will not
            # take them, so do not promise delivery (§3.3 rule c).
            hint = QUEUE_KEPT_HINT
            held = True
        lines = [self._fit(f"{label} ({len(entries)}) · {hint}", width)]
        for entry in entries[:QUEUE_PREVIEW_ITEMS]:
            lines.append("↳ " + self._item_row(entry.text, width - 2))
        if len(entries) > QUEUE_PREVIEW_ITEMS:
            lines.append(f"+{len(entries) - QUEUE_PREVIEW_ITEMS} more")
        if not held:
            if self.host.esc_sends_steer():
                lines.append(self._fit(f"{self.host.escape_keys()} {QUEUE_STEER_HINT}", width))
            else:
                lines.append(QUEUE_EDIT_HINT)
        return lines

    @staticmethod
    def _fit(text: str, width: int) -> str:
        """One physical row: cut at the edge with an ellipsis, never wrap."""
        if len(chop_cells(text, width)) <= 1:
            return text
        return (chop_cells(text, max(1, width - 1)) or [""])[0].rstrip() + "…"

    @staticmethod
    def _item_row(text: str, width: int) -> str:
        """One physical row per item; the queued source itself is unchanged."""
        # Bound the preview work, not the queued source.
        logical = sanitize_text(text[:8192]).expandtabs(8).strip("\n").split("\n")
        first = logical[0]
        if len(logical) == 1 and len(text) <= 8192 and len(chop_cells(first, width)) <= 1:
            return first
        return (chop_cells(first, max(1, width - 1)) or [""])[0].rstrip() + "…"


class _StreamView:
    """The one live output widget, independent of individual streaming turns."""

    def __init__(self, host: TerminalHost) -> None:
        self.host = host
        self._line_memo: tuple[list, int] | None = None

    def attach_app(self, app: Application) -> None:
        self.host.app = app

    def visible_fragments(self):
        return self.host.visible_fragments()

    def line_count(self) -> int:
        fragments = self.visible_fragments()
        # Paint asks several times per frame (height, scroll, cursor). Cached
        # views return the same list object, so count its rows only once.
        memo = self._line_memo
        if memo is not None and memo[0] is fragments:
            return memo[1]
        count = max(1, fragments_text(fragments).count("\n") + 1)
        self._line_memo = (fragments, count)
        return count

    def cursor_position(self) -> Point:
        if (
            getattr(self.host.state, "interaction", None) is not None
            and not self.host.interaction_details_open
        ):
            return Point(x=0, y=0)
        pager_visible = getattr(self.host, "pager_visible", None)
        if pager_visible is not None and pager_visible():
            # The pager frame is its own viewport; the window never scrolls.
            return Point(x=0, y=0)
        last_row = self.line_count() - 1
        if self.host.state.details_open or self.host.interaction_details_open:
            # PTK uses the cursor to look up a real logical line, even when
            # the viewport itself is clamped. Also retire obsolete overshoot
            # if retained content or the wrapping width changed since a key.
            self.host.detail_scroll = min(last_row, max(0, self.host.detail_scroll))
            return Point(x=0, y=self.host.detail_scroll)
        return Point(x=0, y=last_row)

    def request_cancel(self) -> bool:
        return self.host.request_cancel()


@dataclass
class HostStream:
    """An epoch- and turn-bound stream port for the scheduler."""

    host: TerminalHost
    owner: UIOwner
    key: SectionKey
    final_content: Any = None
    final_text: str | None = None
    cancel_callback: Callable[[], None] | None = None
    ended: bool = False
    semantic_adapter: Any = None
    semantic_manager: Any = None
    semantic_timer: asyncio.TimerHandle | None = None
    semantic_fault: bool = False
    # The outcome the producer reported, and whether the user asked to stop.
    outcome: SectionPhase | None = None
    cancel_requested: bool = False

    def current(self) -> bool:
        return (
            not self.ended
            and not self.host.closed
            and self.host.state.owner == self.owner
            and self.host.active_stream is self
        )

    def mark_failed(self) -> None:
        """Record a turn that reported its error as text instead of raising.

        Scheduler paths such as the session cost ceiling or context preflight
        return an error string; without this the turn would settle as
        COMPLETE and auto-send the queue (§3.3 rule c).
        """
        if self.outcome is not SectionPhase.CANCELLED:
            self.outcome = SectionPhase.FAILED

    def update_sections(self, manager: Any) -> None:
        """Coalesce source updates, never serialize/parse a formatted screen."""
        if not self.current():
            return
        if self.semantic_adapter is None or self.semantic_manager is not manager:
            from .adapters import StreamingPresentationAdapter

            self.flush_sections()
            if self.semantic_adapter is not None:
                self.finish_sections(
                    SectionPhase.FAILED, notice="Retrying after an interrupted attempt."
                )
            else:
                # Retire the empty compatibility placeholder before admitting
                # source blocks. It must not hold the ordered history frontier.
                section = self.host.state.section(self.key)
                self.host.state.apply(
                    SectionSeal(self.owner, self.key, section.revision + 1, SectionPhase.COMPLETE)
                )
            self.semantic_adapter = StreamingPresentationAdapter(self.host, uuid.uuid4().hex)
            self.semantic_manager = manager
            self.semantic_fault = False
        if self.semantic_timer is None:
            self.semantic_timer = asyncio.get_running_loop().call_later(1 / 30, self.flush_sections)

    def flush_sections(self) -> None:
        if self.semantic_timer is not None:
            self.semantic_timer.cancel()
            self.semantic_timer = None
        if self.current() and self.semantic_adapter is not None:
            try:
                if self.semantic_fault:
                    self.semantic_adapter.literal_sync(self.semantic_manager)
                else:
                    self.semantic_adapter.sync(self.semantic_manager)
            except Exception:
                self.recover_sections()

    def recover_sections(self, phase: SectionPhase | None = None) -> None:
        """A projection failure is observational, not an execution failure."""
        self.semantic_fault = True
        self.host.presentation_degraded = True
        logger.debug("Semantic presentation degraded to literal content", exc_info=True)
        if self.semantic_adapter is not None:
            try:
                self.semantic_adapter.literal_sync(self.semantic_manager, final_phase=phase)
                if phase is not None:
                    self.semantic_adapter.finished = True
            except Exception:
                logger.debug(
                    "Literal projection failed; retaining last known source", exc_info=True
                )
        self.host.invalidate()

    def finish_sections(
        self, phase: SectionPhase = SectionPhase.COMPLETE, *, notice: str | None = None
    ) -> None:
        if not self.current() or self.semantic_adapter is None:
            return
        if self.semantic_adapter.finished:
            # The producer already reported this turn's outcome; the host's
            # closing COMPLETE must not erase a FAILED/CANCELLED report.
            return
        self.outcome = phase
        if phase is SectionPhase.CANCELLED:
            # One interrupt line whatever wording the producer used; the
            # draft and any queued messages are left untouched (§11.1).
            notice = INTERRUPTED_NOTICE
        self.flush_sections()
        try:
            self.semantic_adapter.finish(phase, notice=notice, literal=self.semantic_fault)
        except Exception:
            self.recover_sections(phase)
            if notice and not any(
                section.key.turn_id == self.semantic_adapter.turn_id
                and section.key.section_id == "turn-outcome"
                for section in self.host.state.sections
            ):
                self.host.add_output(Text(notice), text=notice)
        # Signal that output has a semantic final owner; session_flow must not
        # print the plain response again through the compatibility fallback.
        self.final_content = Text("")
        self.host._commit_event.set()
        self.host.invalidate()

    def set_final_text(self, text: str) -> None:
        if self.current():
            self.final_text = text

    def set_cancel_callback(self, callback: Callable[[], None] | None) -> None:
        if self.current():
            self.cancel_callback = callback

    def request_cancel(self) -> bool:
        if not self.current() or self.cancel_callback is None:
            return False
        self.host.state.set_mode(InputMode.CANCELLING)
        self.cancel_requested = True
        self.host.set_notice("turn", CANCELLING_TURN)
        self.cancel_callback()
        self.host.invalidate()
        return True


class TerminalHost:
    """Keep one editor alive across idle, commands, streams and modal input."""

    def __init__(
        self,
        prompt: InteractivePrompt,
        *,
        session_id: str,
        selection: RendererSelection,
        queue_manager: QueuedInputManager | None = None,
    ) -> None:
        from koder_agent.harness.config.schema import RuntimeConfig
        from koder_agent.harness.config.service import RuntimeConfigService

        from .chrome import ChromeSnapshotter
        from .completion import AsyncSnapshotCompleter
        from .interactions import InputPort

        self.prompt = prompt
        self.state = PresentationState(UIOwner(session_id or "local", uuid.uuid4().hex))
        self.selection = selection
        self.probe = RendererProbe(selection, epoch=self.state.owner.epoch)
        self.queue_manager = queue_manager or QueuedInputManager()
        self.queue_view = _QueueView(self)
        self.stream_view = _StreamView(self)
        # Kind and text of the last block written to native scrollback.
        self._last_commit: tuple[SectionKind, str] | None = None
        self.input_port = InputPort(
            session_id=self.state.owner.session_id,
            ui_epoch=self.state.owner.epoch,
            dispatch=self.dispatch_input,
        )
        self._elicitation_handler = None
        self.app: Application | None = None
        self.buffer: Buffer | None = None
        self.response_buffer: Buffer | None = None
        self.response_control: Any = None
        self.interaction_secret = False
        self.option_control: Any = None
        self.option_index = 0
        self._option_paint: tuple[tuple, list[tuple[str, str]]] | None = None
        self._option_armed_at = 0.0
        self.stream_control: Any = None
        self.input_control: Any = None
        self.active_stream: HostStream | None = None
        self.detail_scroll = 0
        self._detail_viewport_height: int | None = None
        self.pager = TranscriptPager()
        self._stream_container_ids: frozenset[int] | None = None
        self.initializing = bool(getattr(prompt, "_startup_loading", False))
        self.initialization_failed = False
        self._clock: Callable[[], float] = time.monotonic
        self._notice_slots: dict[str, _Notice] = {}
        self._notice_events: list[_Notice] = []
        self._notice_seq = 0
        self._retired_notices: deque[str] = deque(maxlen=8)
        self.notice = (
            "Initializing runtime · compose a draft · Ctrl+C to exit" if self.initializing else ""
        )
        self.closed = False
        self.accepting = True
        self._ready = asyncio.Event()
        self._terminal_ended = asyncio.Event()
        self._stop = asyncio.Event()
        self._commit_event = asyncio.Event()
        self._flush_pulse = asyncio.Event()
        self._run_task: asyncio.Task | None = None
        self._close_task: asyncio.Task | None = None
        self._commit_task: asyncio.Task | None = None
        self._input_waiter: asyncio.Future[str] | None = None
        self._input_consuming = False
        self._pending_submission: str | None = None
        self._response_waiter: asyncio.Future[str] | None = None
        self._failure: BaseException | None = None
        self._writing = False
        self._renderables: dict[SectionKey, Any] = {}
        self._render_cache = RenderCache()
        self._callbacks: list[Callable[[], None]] = []
        self._broker_tasks: dict[str, asyncio.Task] = {}
        self._restored: list[str] = []
        self._voice_token: tuple[UIOwner, int, InputMode] | None = None
        self._voice_generation: int | None = None
        self._operation_task: asyncio.Task | None = None
        self._operation_user_cancelled = False
        self._exit_owner: weakref.ReferenceType | None = None
        self.exit_requested = False
        self._queue_edit: tuple[Any, Document] | None = None
        # Claimed queued messages waiting to be submitted as the next turn(s).
        self._followups: deque[str] = deque()
        self._activity_interrupted = False
        # Whether the current foreground activity failed (never auto-sends),
        # and the user's interrupt choice: "send" (Esc with steer pending,
        # decision D1) or "keep" (Ctrl+C, exit, or Esc with nothing pending).
        self._activity_failed = False
        self._cancel_intent: str | None = None
        self.completer = AsyncSnapshotCompleter(
            prompt.completer, generation=self.completion_generation
        )
        self.interaction_details_open = False
        self.interaction_details = ""
        self.interaction_context = ""
        self.history_loaded = False
        self._restored_history: Any = None
        self.chrome_config = RuntimeConfig()
        self.status_fragments: tuple[tuple[str, str], ...] = ()
        self._chrome_columns = 80
        self._chrome_service = RuntimeConfigService(prompt._config_service.config_path)
        self.chrome = ChromeSnapshotter(self._load_chrome, self._publish_chrome)
        self.initial_document: Document | None = None
        self.presentation_degraded = False
        self._queue_seen: set[str] = set()
        self._ui_loop: asyncio.AbstractEventLoop | None = None
        self._probe_task: asyncio.Task | None = None
        self.stdout_proxy: Any = None
        self.window_body_adapter_count = 0

    @property
    def elicitation_handler(self):
        if self._elicitation_handler is None:
            if self.closed:
                raise EOFError("Terminal input owner is closed")
            from koder_agent.mcp.elicitation import ElicitationHandler

            self._elicitation_handler = ElicitationHandler(input_port=self.input_port)
        return self._elicitation_handler

    # -- notices ---------------------------------------------------------------
    #
    # One tip row shows the newest notice. Notices live in independent slots:
    # ``notice = ...`` owns the general slot (replace/clear, as before), the
    # host keeps turn progress and the queue editor in their own slots, and
    # ``post_notice`` adds short receipts that expire after being shown.
    # Setting or clearing one slot never erases another; clearing the newest
    # reveals the previous notice instead of leaving a blank or stale row.

    @property
    def notice(self) -> str:
        now = self._clock()
        editing = self._notice_slots.get("queue")
        if editing is not None and self._queue_edit is not None:
            # Enter saves while a turn runs and sends once idle; follow the
            # live mode instead of the mode at the time the item was taken.
            editing.text = self._queue_editing_notice()
        while True:
            candidates = [*self._notice_slots.values(), *self._notice_events]
            if not candidates:
                return ""
            top = max(candidates, key=lambda notice: notice.seq)
            if not top.event:
                return top.text
            if top.shown_at is None:
                top.shown_at = now
                self._schedule_notice_refresh()
            if now - top.shown_at < NOTICE_EVENT_SECONDS:
                return top.text
            self._notice_events.remove(top)
            self._retired_notices.append(top.text)

    @notice.setter
    def notice(self, value: str) -> None:
        text = value or ""
        if text in self._retired_notices or any(n.text == text for n in self._notice_events):
            # Restoring a saved receipt (the Ctrl+C exit prompt does this)
            # reveals it while it lasts; it never becomes a sticky notice.
            text = ""
        self.set_notice("general", text)

    def set_notice(self, slot: str, text: str) -> None:
        """Replace one slot's notice; an empty text clears only that slot."""
        current = self._notice_slots.get(slot)
        if not text:
            self._notice_slots.pop(slot, None)
        elif current is None or current.text != text:
            self._notice_seq += 1
            self._notice_slots[slot] = _Notice(text, seq=self._notice_seq)

    def post_notice(self, text: str) -> None:
        """Show a short receipt without overwriting any current notice."""
        if not text:
            return
        self._retired_notices = deque(
            (retired for retired in self._retired_notices if retired != text), maxlen=8
        )
        self._notice_events = [n for n in self._notice_events if n.text != text]
        self._notice_seq += 1
        self._notice_events.append(_Notice(text, seq=self._notice_seq, event=True))
        del self._notice_events[:-NOTICE_EVENT_LIMIT]
        self.invalidate()

    def dismiss_notice(self, text: str) -> None:
        """Remove one specific notice wherever it is, leaving the others."""
        for slot, notice in tuple(self._notice_slots.items()):
            if notice.text == text:
                del self._notice_slots[slot]
        self._notice_events = [n for n in self._notice_events if n.text != text]

    def _schedule_notice_refresh(self) -> None:
        loop = self._ui_loop
        if loop is not None and not self.closed:
            loop.call_later(NOTICE_EVENT_SECONDS + 0.05, self.invalidate)

    def _retire_elicitation(self):
        if self._elicitation_handler is not None:
            self._elicitation_handler.retire()

    def attach_status_line(self, status) -> None:
        subscribe = getattr(status, "on_change", None)
        if subscribe is not None:
            self._callbacks.append(subscribe(self.chrome.request))
        self.chrome.request()

    def save_drafts_for_rotation(self):
        """Retire input before moving only unclaimed work to a session draft bank."""
        self.accepting = False
        document = self.buffer.document if self.buffer is not None else Document("")
        document = Document(
            document.text, document.cursor_position, selection=copy(document.selection)
        )
        pending = []
        if self._pending_submission is not None:
            pending.append(self._pending_submission)
            self._pending_submission = None
        elif (
            self._input_waiter is not None
            and self._input_waiter.done()
            and not self._input_waiter.cancelled()
            and self._input_waiter.exception() is None
        ):
            pending.append(self._input_waiter.result())
        # Claimed follow-ups not yet dispatched move with the other unsent work.
        pending.extend(self._followups)
        self._followups.clear()
        editor = None
        if self._queue_edit is not None:
            entry, saved_document = self._queue_edit
            self._queue_edit = None
            if self.queue_manager.finish_taken(entry, submitted=False):
                editor = (entry.text, saved_document)
        for entry in self.queue_manager.entries:
            taken = self.queue_manager.try_take(entry.id)
            if taken is not None:
                pending.append(taken.text)
                self.queue_manager.finish_taken(taken, submitted=False)
        return _SessionDraftSnapshot(document, tuple(pending), tuple(self._restored), editor)

    def restore_drafts(self, snapshot: _SessionDraftSnapshot) -> None:
        self.initial_document = snapshot.document
        self._restored = list(snapshot.recovered)
        for text in snapshot.queued:
            self.queue_manager.enqueue(text)
        # Restored work waits for an explicit send; it is never replayed.
        self.queue_manager.hold_pending()
        if snapshot.queue_edit is not None:
            original_text, saved = snapshot.queue_edit
            entry = self.queue_manager.enqueue(original_text)
            taken = self.queue_manager.try_take(entry.id)
            if taken is not None:
                self._queue_edit = (taken, saved)
                self.set_notice("queue", self._queue_editing_notice())

    def _restore_composer_document(self, document: Document) -> None:
        self.buffer.set_document(document, bypass_readonly=True)
        self.buffer.selection_state = copy(document.selection)
        self._sync_draft()

    def _load_chrome(self):
        """Executed off-loop; paint only reads the resulting snapshot."""
        config = self._chrome_service.load()
        status = self.prompt.status_line
        fragments = (
            status.get_formatted_text(columns=self._chrome_columns) if status is not None else []
        )
        safe = []
        remaining = 4096
        for style, text, *_ in fragments:
            if "[ZeroWidthEscape]" in style:
                continue
            text = sanitize_text(text).replace("\n", " ").replace("\t", " ")[:remaining]
            safe.append((style, text))
            remaining -= len(text)
            if remaining <= 0:
                break
        return config, tuple(safe)

    def _publish_chrome(self, snapshot) -> None:
        if self.closed:
            return
        config, fragments = snapshot
        if config != self.chrome_config or fragments != self.status_fragments:
            self.chrome_config, self.status_fragments = config, fragments
            self.invalidate()

    def completion_generation(self):
        selection = self.buffer.selection_state if self.buffer is not None else None
        return (
            self.state.owner,
            self.accepting,
            self.state.draft.generation,
            self.state.mode,
            self.state.details_open,
            self.interaction_details_open,
            self.state.interaction.request_id if self.state.interaction else None,
            id(self.app.layout.current_control) if self.app is not None else None,
            (selection.original_cursor_position, selection.type) if selection is not None else None,
        )

    async def start(self) -> None:
        if self._run_task is None:
            self._run_task = asyncio.create_task(self._run(), name="koder-terminal-host")
        try:
            await self._ready.wait()
        except asyncio.CancelledError:
            await self.aclose()
            raise
        if self.closed or self._failure is not None:
            if self._failure is not None and not isinstance(
                self._failure, (EOFError, asyncio.CancelledError)
            ):
                raise RuntimeError("Terminal rendering failed") from self._failure
            raise EOFError("Terminal host could not start") from self._failure

    async def _run(self) -> None:
        try:
            with create_app_session():
                await self.prompt._run_input_app(
                    queue_manager=self.queue_view,
                    stop_event=self._stop,
                    stream_output=self.stream_view,
                    host=self,
                )
        except BaseException as exc:
            self._failure = exc
        finally:
            if self._failure is not None:
                # A failed renderer cannot leave an invisible foreground turn
                # running with no usable cancellation path. Signal its actual
                # owner; scheduler/operation code still owns joining cleanup.
                if self.active_stream is not None:
                    self.active_stream.request_cancel()
                if self._operation_task is not None and not self._operation_task.done():
                    self._operation_task.cancel()
            self.accepting = False
            self.closed = True
            self._terminal_ended.set()
            self._retire_elicitation()
            self._ready.set()
            self._fail_waiters()
            self._pulse()
            for remove in self._callbacks:
                remove()
            self._callbacks.clear()
            self.queue_manager.approval_broker.deactivate()
            for task in self._broker_tasks.values():
                task.cancel()
            if self._broker_tasks:
                await asyncio.gather(*self._broker_tasks.values(), return_exceptions=True)
            self._broker_tasks.clear()
            await self.input_port.aclose()
            await self.completer.aclose()
            await self.chrome.aclose()
            if self._probe_task is not None:
                with suppress(Exception, asyncio.CancelledError):
                    await await_owned_task(self._probe_task)
            if self._commit_task is not None:
                self._commit_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._commit_task
            self.state.retire()

    async def wait_terminal_end(self) -> None:
        """Signal lost input/render ownership before secondary cleanup joins."""
        await self._terminal_ended.wait()

    def attach(
        self,
        app: Application,
        buffer: Buffer,
        response_buffer: Buffer,
        *,
        input_control: Any,
        response_control: Any,
        stream_control: Any,
        option_control: Any = None,
    ) -> None:
        self.app, self.buffer, self.response_buffer = app, buffer, response_buffer
        self._ui_loop = asyncio.get_running_loop()
        self.input_control = input_control
        self.response_control = response_control
        self.option_control = option_control
        self.stream_control = stream_control
        buffer.on_text_changed += self._sync_draft
        buffer.on_cursor_position_changed += self._sync_draft
        self._sync_draft()
        self._callbacks.extend(
            [
                self.queue_manager.on_transition(self._queue_changed),
                self.queue_manager.approval_broker.on_change(self._broker_changed),
            ]
        )
        self.queue_manager.approval_broker.activate()
        if self.prompt.status_line is not None:
            self.attach_status_line(self.prompt.status_line)
        self._commit_task = asyncio.create_task(self._commit_loop(), name="koder-history-writer")
        self.chrome.request()

    def first_frame(self, app: Application) -> None:
        self._sync_draft()
        size = app.output.get_size()
        if self._chrome_columns != size.columns:
            self._chrome_columns = size.columns
            self.chrome.request()
        if (
            self._probe_task is None
            and self.probe.path is not None
            and size.columns > 0
            and size.rows > 0
        ):
            self._probe_task = asyncio.create_task(
                run_sync_owned(
                    self.probe.record_first_frame,
                    RendererMode.NEXT,
                    columns=size.columns,
                    rows=size.rows,
                ),
                name="koder-first-frame-receipt",
            )
        self._ready.set()

    def _sync_draft(self, _sender: Any = None) -> None:
        if self.buffer is None or self.closed:
            return
        selection = self.buffer.selection_state
        self.state.replace_draft(
            self.buffer.text,
            cursor_position=self.buffer.cursor_position,
            selection_anchor=selection.original_cursor_position if selection else None,
        )

    def invalidate(self) -> None:
        if self.app is not None and not self.closed:
            self.app.invalidate()

    def _queue_changed(self, transitions: tuple[QueuedInputEntry, ...] = ()) -> None:
        if self._ui_loop is None or self.closed:
            return
        try:
            same_loop = asyncio.get_running_loop() is self._ui_loop
        except RuntimeError:
            same_loop = False
        if not same_loop:
            # Keep the original operation's immutable payload until the UI
            # owns it. The recent-event cache is deliberately not a transport.
            with suppress(RuntimeError):
                self._ui_loop.call_soon_threadsafe(self._queue_changed, transitions)
            return
        for entry in transitions:
            if entry.phase not in {QueuePhase.ATTACHED, QueuePhase.FAILED}:
                continue
            if entry.id in self._queue_seen:
                continue
            # Compact terminal receipts, never retained input payloads.
            self._queue_seen.add(entry.id)
            if entry.phase is QueuePhase.ATTACHED:
                self.add_output(
                    Text("› [tool-result input] " + sanitize_text(entry.text)),
                    kind=SectionKind.USER,
                    text=entry.text,
                )
                self.post_notice("Queued message added to the tool result")
            elif entry.phase is QueuePhase.FAILED:
                self.add_output(
                    Text(
                        "■ Queued message not sent · send it again if needed\n"
                        + sanitize_text(entry.text),
                        style=theme.rich_style("error"),
                    ),
                    kind=SectionKind.NOTICE,
                    text=entry.text,
                )
        self.invalidate()

    def _pulse(self) -> None:
        pulse, self._flush_pulse = self._flush_pulse, asyncio.Event()
        pulse.set()

    def add_output(
        self, renderable: Any, *, kind: SectionKind = SectionKind.NOTICE, text: str = ""
    ) -> SectionKey | None:
        if self.closed:
            return None
        if self.stdout_proxy is not None:
            # Admission, not native commit: even while details pause history,
            # an accepted raw batch must precede a later semantic result.
            self.stdout_proxy.drain(force=True)
        if kind in {SectionKind.SHELL, SectionKind.COMMAND}:
            from .adapters import SectionContent

            if (
                isinstance(renderable, SectionContent)
                and renderable.kind == kind
                and text == renderable.text
            ):
                # Bound both retained references before state admission. Merely
                # bounding paint leaves an oversized completed source eligible
                # for immediate eviction, making its advertised Details empty.
                renderable = renderable.retain_literal_prefix()
                text = renderable.text
        key = SectionKey(uuid.uuid4().hex, kind.value)
        self.state.apply(
            SectionSnapshot(
                self.state.owner,
                key,
                0,
                kind,
                text,
                SectionPhase.COMPLETE,
                retention=Retention.COMPLETE if kind is SectionKind.USER else Retention.UNKNOWN,
            )
        )
        self._renderables[key] = renderable
        self._commit_event.set()
        self.invalidate()
        return key

    def _fragments(self, key: SectionKey, *, detail: bool = False) -> list[tuple[str, str]]:
        section = self.state.section(key)
        width = max(1, self.app.output.get_size().columns) if self.app else 80
        color = "NO_COLOR" not in os.environ and os.environ.get("TERM", "") != "dumb"
        cache_key = (key, section.revision, width, color, detail)
        cached = self._render_cache.get(cache_key)
        if cached is None:
            content = self._renderables.get(key, section.text)
            try:
                render_section = getattr(content, "render_section", None)
                if callable(render_section):
                    content = render_section(width, detail=detail)
                cached = render_to_fragments(content, width=width, color=color)
            except Exception:
                from .panels.tools import render_result

                self.presentation_degraded = True
                cached = render_to_fragments(
                    render_result(
                        section.text or "(rendered content unavailable)", width=width, detail=detail
                    ),
                    width=width,
                    color=color,
                )
            self._render_cache.put(cache_key, cached)
        return cached

    def _block_kind(self, section) -> SectionKind:
        """Spacing kind: subagent rows belong to their parent Agent tool block.

        A subagent group is its own section, but its child rows continue the
        ``● Agent N tasks`` block and must not be split by a blank line (§11.2).
        """
        if getattr(self._renderables.get(section.key), "agents", None):
            return SectionKind.TOOL
        return section.kind

    def apply_section(self, snapshot: SectionSnapshot, content: Any) -> None:
        applied = self.state.apply(snapshot)
        if applied is not ApplyResult.APPLIED:
            return
        self._renderables[snapshot.key] = content
        self._commit_event.set()
        self.invalidate()

    def visible_fragments(self) -> list[tuple[str, str]]:
        if self.interaction_details_open:
            width = max(1, self.app.output.get_size().columns) if self.app else 80
            request_id = self.state.interaction.request_id if self.state.interaction else ""
            key = ("interaction", request_id, width, ui_debug_enabled())
            fragments = self._render_cache.get(key)
            if fragments is None:
                fragments = render_to_fragments(
                    Text(
                        "Request details · Esc/Ctrl+O to return (Enter does not approve)\n"
                        + sanitize_text(self.interaction_details)
                    ),
                    width=width,
                )
                self._render_cache.put(key, fragments)
            return fragments
        if self.state.interaction is not None and self.interaction_context:
            width = max(1, self.app.output.get_size().columns) if self.app else 80
            request_id = self.state.interaction.request_id
            key = ("interaction-context", request_id, width, ui_debug_enabled())
            fragments = self._render_cache.get(key)
            if fragments is None:
                fragments = render_to_fragments(
                    Text(sanitize_text(self.interaction_context)), width=width
                )
                self._render_cache.put(key, fragments)
            return fragments
        if self.state.details_open:
            self._sync_pager()
            return self.pager.frame()
        if self.active_stream is None:
            return []
        if self.active_stream.semantic_adapter is not None:
            fragments = []
            previous = self._last_commit
            for section in self.state.sections:
                if not self.state.is_committed(section.key):
                    section_fragments = self._fragments(section.key)
                    text = fragments_text(section_fragments)
                    if text.strip():
                        # Same rule as the scrollback commit, so a block does
                        # not jump by a line when it moves into history.
                        kind = self._block_kind(section)
                        if _needs_block_gap(previous, kind, text):
                            fragments.append(("", "\n"))
                        previous = (kind, text)
                    fragments.extend(section_fragments)
            return fragments
        return self._fragments(self.active_stream.key)

    def restore_history(self, items: list[dict]) -> None:
        if self.history_loaded or self.closed:
            return
        from .history_view import project_session_history

        self._restored_history = project_session_history(items)
        self.history_loaded = True
        if self._restored_history.entries and self._queue_edit is None:
            self.notice = (
                "Stored conversation available · Ctrl+O details · unfinished tools are not replayed"
            )
        self.invalidate()

    # -- details pager (§11.3 WP8) ---------------------------------------------

    def pager_visible(self) -> bool:
        """Whether the transcript pager is the live region (same order as paint)."""
        return (
            self.state.details_open
            and not self.interaction_details_open
            and not (self.state.interaction is not None and self.interaction_context)
        )

    def _transcript_blocks(self) -> list[TranscriptBlock]:
        blocks: list[TranscriptBlock] = []
        muted = ptk_style("muted")

        def note(block_id: str, text: str, revision: Any = 0) -> TranscriptBlock:
            return TranscriptBlock(block_id, revision, lambda _width: [(muted, text)])

        pruned = self.state.pruned_sections
        if pruned:
            verb = "is" if pruned == 1 else "are"
            blocks.append(
                note(
                    "pruned",
                    f"{plural(pruned, 'earlier block')} {verb} only in terminal scrollback",
                    pruned,
                )
            )
        restored = self._restored_history
        if restored is not None and restored.entries:
            blocks.append(note("restored-header", "Stored conversation"))
            for index, entry in enumerate(restored.entries):
                blocks.append(
                    TranscriptBlock(
                        ("restored", index),
                        0,
                        lambda width, entry=entry: render_to_fragments(
                            entry.render_section(width, detail=True), width=width
                        ),
                        prompt=entry.kind is SectionKind.USER,
                    )
                )
            if restored.omitted:
                omitted = plural(restored.omitted, "older stored entry", "older stored entries")
                blocks.append(note("restored-omitted", f"{omitted} not shown"))
        for section in self.state.sections:
            blocks.append(
                TranscriptBlock(
                    section.key,
                    section.revision,
                    lambda _width, key=section.key: self._fragments(key, detail=True),
                    prompt=section.kind is SectionKind.USER,
                )
            )
        if ui_debug_enabled():
            owner = self.state.owner
            debug = "\n".join(
                [
                    "Debug",
                    f"Session: {owner.session_id}",
                    f"UI epoch: {owner.epoch}",
                    f"Blocks: {len(self.state.sections)}",
                    f"Pruned blocks: {pruned}",
                    f"Stored entries omitted: {restored.omitted if restored is not None else 0}",
                ]
            )
            blocks.append(note("debug", debug, debug))
        return blocks

    def _pager_rows(self) -> int:
        """Rows the pager may use: the screen minus every other layout row."""
        if self.app is None:
            return 24
        size = self.app.output.get_size()
        children = getattr(self.app.layout.container, "children", None)
        if not children:
            return max(3, size.rows // 2)
        if self._stream_container_ids is None:
            from prompt_toolkit.layout import walk

            self._stream_container_ids = frozenset(
                id(child)
                for child in children
                if any(
                    getattr(node, "content", None) is self.stream_control for node in walk(child)
                )
            )
        other = sum(
            child.preferred_height(size.columns, size.rows).preferred
            for child in children
            if id(child) not in self._stream_container_ids
        )
        return max(3, size.rows - other)

    def _sync_pager(self) -> None:
        if not self.pager.is_open:
            self.pager.open()
        width = max(1, self.app.output.get_size().columns) if self.app else 80
        color = "NO_COLOR" not in os.environ and os.environ.get("TERM", "") != "dumb"
        self.pager.update(
            self._transcript_blocks(),
            width=width,
            rows=self._pager_rows(),
            key=(color, ui_debug_enabled()),
        )

    def _details_anchor(self) -> SectionKey | None:
        """The newest block of the latest turn that advertises Ctrl+O."""
        for section in reversed(self.state.sections):
            if section.kind is SectionKind.USER:
                break
            if "ctrl+o" in fragments_text(self._fragments(section.key)).lower():
                return section.key
        return None

    def details_text(self) -> str:
        """The whole transcript as plain text (not only the visible rows)."""
        self._sync_pager()
        return self.pager.document_text()

    def details_action(self, name: str, *args: Any) -> None:
        """Run one pager action (a key) against the current blocks."""
        if not self.pager_visible():
            return
        self._sync_pager()
        getattr(self.pager, name)(*args)
        self.invalidate()

    def details_escape(self) -> None:
        """Esc in details: clear a search first, then close."""
        if self.pager_visible() and self.pager.escape():
            self.invalidate()
            return
        self.request_cancel()

    def has_live_content(self) -> bool:
        return bool(self.visible_fragments())

    def live_height(self) -> int:
        if self.pager_visible():
            # The pager frame is sized to the free rows; show all of it.
            return self.stream_view.line_count()
        rows = self.app.output.get_size().rows if self.app else 24
        return min(max(1, rows // 2), max(1, self.stream_view.line_count()))

    def scroll_position(self, visible_height: int) -> int:
        self._detail_viewport_height = max(1, visible_height)
        if self.pager_visible():
            return 0
        maximum = max(0, self.stream_view.line_count() - self._detail_viewport_height)
        if self.state.interaction is not None and not self.interaction_details_open:
            # Consent context starts with the actual request, not a tail-only
            # live-stream viewport. The full request remains scrollable in details.
            return 0
        if self.state.details_open or self.interaction_details_open:
            self.detail_scroll = min(maximum, max(0, self.detail_scroll))
            return self.detail_scroll
        return maximum

    async def _commit_loop(self) -> None:
        await self._ready.wait()
        while not self.closed:
            await self._commit_event.wait()
            self._commit_event.clear()
            pending = self.state.pending_commits()
            if not pending:
                self._pulse()
                continue
            owner = self.state.owner
            self._writing = True
            try:

                def write() -> None:
                    if self.closed or owner != self.state.owner:
                        return
                    # run_in_terminal schedules this callback. A modal can
                    # open, or the ordered frontier can change, during that
                    # wait. Only the *current* writable frontier may commit.
                    # Closing the modal wakes us; an empty frontier must not
                    # busy-loop or acknowledge anything we did not write.
                    for section in self.state.pending_commits():
                        fragments = self._fragments(section.key)
                        text = fragments_text(fragments)
                        if text.strip():
                            if not text.endswith("\n"):
                                fragments = [*fragments, ("", "\n")]
                                text += "\n"
                            kind = self._block_kind(section)
                            if _needs_block_gap(self._last_commit, kind, text):
                                fragments = [("", "\n"), *fragments]
                            self._last_commit = (kind, text)
                            write_formatted_text(
                                self.app.output,
                                FormattedText(fragments),
                                style=self.app.style,
                                style_transformation=self.app.style_transformation,
                                color_depth=self.app.color_depth,
                            )
                        self.state.mark_committed(section.key, section.revision)
                    removed = self.state.prune_committed()
                    for key in removed:
                        self._renderables.pop(key, None)
                    if removed:
                        self._render_cache.clear()

                await run_in_terminal(write)
                if self.stdout_proxy is not None:
                    self.stdout_proxy.drain()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._failure = exc
                self.accepting = False
                self._fail_waiters()
                self._stop.set()
                return
            finally:
                self._writing = False
                self._pulse()
            if self.state.pending_commits():
                self._commit_event.set()

    async def flush(self) -> None:
        if self.stdout_proxy is not None:
            self.stdout_proxy.drain()
        self._commit_event.set()
        while not self.closed:
            if self.state.details_open or self.state.interaction is not None:
                return
            if not self._writing and not self.state.pending_commits():
                return
            pulse = self._flush_pulse
            await pulse.wait()

    async def get_input(self) -> str:
        if self._input_consuming:
            raise RuntimeError("Only one submission consumer may own the terminal")
        self._input_consuming = True
        try:
            return await self._read_input()
        finally:
            self._input_consuming = False

    async def _read_input(self) -> str:
        await self.start()
        if not self.accepting:
            raise EOFError("Terminal is closing")
        self.chrome.request()
        if self._input_waiter is not None and not self._input_waiter.done():
            raise RuntimeError("Only one submission consumer may own the terminal")
        if self._pending_submission is None and self._followups:
            self._admit_followup()
        if self._pending_submission is not None:
            await self.flush()
            if not self.accepting or self.closed:
                raise EOFError("Terminal closed before submission")
            text, self._pending_submission = self._pending_submission, None
            return text
        self.state.set_mode(
            InputMode.RUNNING
            if self.active_stream is not None or self._operation_task is not None
            else InputMode.IDLE
        )
        waiter = asyncio.get_running_loop().create_future()
        self._input_waiter = waiter
        try:
            # Register the consumer before history flushing yields control.
            # Enter during that yield must resolve this waiter, not strand a
            # pending submission behind a newly created waiter.
            await self.flush()
            self.invalidate()
            text = await waiter
            if not self.accepting:
                raise EOFError("Submission owner retired before dispatch")
            if self._pending_submission == text:
                self._pending_submission = None
            return text
        finally:
            if self._input_waiter is waiter:
                self._input_waiter = None

    def submit(self, buffer: Buffer) -> None:
        if not self.accepting:
            return
        if self.initialization_failed:
            self.notice = "Execution unavailable · draft retained · Ctrl+C to exit"
            self.invalidate()
            return
        interaction = self.state.interaction
        if interaction is not None:
            if self.interaction_details_open:
                self.toggle_details()
                return
            if self.option_prompt is not None:
                # An option list answers with a choice, never with buffer text.
                self.choose_option()
                return
            if self._response_waiter is not None and not self._response_waiter.done():
                self.state.replace_interaction(
                    interaction.request_id, "<hidden>" if self.interaction_secret else buffer.text
                )
                self._response_waiter.set_result(buffer.text)
            return
        if self.state.details_open:
            self.toggle_details()
            return
        text = buffer.text
        if not text.strip():
            if (
                self._queue_edit is None
                and self.state.mode is InputMode.IDLE
                and self.queue_manager.has_pending()
            ):
                # Enter on an empty composer sends messages kept after a
                # cancelled or failed turn (§3.3 rule c).
                self.send_queued()
            return
        queue_edit, self._queue_edit = self._queue_edit, None
        if queue_edit is not None:
            entry, saved_document = queue_edit
            self._dismiss_queue_editing_notice()
            if self.state.mode is not InputMode.IDLE:
                self.queue_manager.restore_taken(entry, text=text)
                self._restore_composer_document(saved_document)
                self.post_notice("Queued message updated")
                self.invalidate()
                return
            self.queue_manager.finish_taken(entry, submitted=True)
        self.prompt.auto_suggest.record_input(text)
        self.prompt.history.append_string(text)
        buffer.set_document(
            queue_edit[1] if queue_edit is not None else Document(""), bypass_readonly=True
        )
        if queue_edit is not None:
            buffer.selection_state = copy(queue_edit[1].selection)
            self._sync_draft()
        waiter = self._input_waiter
        if self.state.mode is not InputMode.IDLE:
            self.queue_manager.enqueue(text)
            self.invalidate()
            return
        self.state.set_mode(InputMode.RUNNING)
        self.add_output(user_message(text), kind=SectionKind.USER, text=text)
        # Retain accepted intent until the consumer actually takes it, including
        # the interval where delivery is waiting for the native history flush.
        self._pending_submission = text
        if waiter is None or waiter.done():
            # The first frame may be usable while runtime/MCP initialization is
            # still finishing. Preserve this explicit submission, not a ghost
            # draft requiring a second Enter or an injected tool-result queue.
            self.invalidate()
            return

        async def deliver() -> None:
            await self.flush()
            if not waiter.done():
                waiter.set_result(text)

        self.app.create_background_task(deliver())

    @asynccontextmanager
    async def capture_stream(self, queue_manager: QueuedInputManager):
        from .interactions import bind_input_port, reset_input_port

        await self.start()
        if not self.accepting:
            raise EOFError("Terminal input owner is retiring")
        if queue_manager is not self.queue_manager:
            raise RuntimeError("Streaming queue must belong to the mounted terminal session")
        if self.active_stream is not None:
            raise RuntimeError("A streaming presentation is already active")
        input_token = bind_input_port(self.input_port)
        self.state.set_mode(InputMode.RUNNING)
        # A new turn: its tool results may carry steer messages again.
        self.queue_manager.open_tool_boundary()
        key = SectionKey(uuid.uuid4().hex, "opaque-stream")
        self.state.apply(SectionSnapshot(self.state.owner, key, 0, SectionKind.OPAQUE, ""))
        self._renderables[key] = Text("")
        stream = HostStream(self, self.state.owner, key)
        self.active_stream = stream
        started_at = self._clock()
        ticker = asyncio.create_task(self._tick_active(), name="koder-active-frame-tick")
        outcome = SectionPhase.COMPLETE
        try:
            yield stream
        except BaseException as exc:
            outcome = (
                SectionPhase.CANCELLED
                if isinstance(exc, asyncio.CancelledError)
                else SectionPhase.FAILED
            )
            raise
        finally:
            reset_input_port(input_token)
            ticker.cancel()
            with suppress(asyncio.CancelledError):
                await ticker
            try:
                if stream.current():
                    if stream.semantic_adapter is not None:
                        stream.finish_sections(outcome)
                    else:
                        final = stream.final_content
                        if final is None and stream.final_text is not None:
                            final = Text(stream.final_text)
                        if final is not None:
                            self._renderables[key] = final
                        revision = self.state.section(key).revision + 1
                        self.state.apply(
                            SectionSeal(self.state.owner, key, revision, outcome, stream.final_text)
                        )
            except Exception:
                stream.recover_sections(outcome)
            finally:
                if stream.semantic_timer is not None:
                    stream.semantic_timer.cancel()
                    stream.semantic_timer = None
                stream.ended = True
                stream.cancel_callback = None
                if self.active_stream is stream:
                    self.active_stream = None
                self.state.set_mode(
                    InputMode.RUNNING if self._operation_task is not None else InputMode.IDLE
                )
                self.restore_vi_insert_for_empty_draft()
                self.dismiss_notice(CANCELLING_TURN)
                self._finish_turn(stream, outcome, self._clock() - started_at)
                self._commit_event.set()
                self.invalidate()
                await self.flush()
                stream.semantic_manager = None
                stream.semantic_adapter = None

    def _finish_turn(self, stream: HostStream, outcome: SectionPhase, elapsed: float) -> None:
        """Turn-end line and queue follow-up for one finished model turn."""
        reported = stream.outcome or outcome
        interrupted = stream.cancel_requested or reported is not SectionPhase.COMPLETE
        if not interrupted and elapsed >= WORKED_MIN_SECONDS and not self.closed:
            line = f"✻ Worked for {_worked_for(elapsed)}"
            self.add_output(Text(line, style=theme.rich_style("muted")), text=line)
        self._activity_interrupted |= interrupted
        self._activity_failed |= SectionPhase.FAILED in (stream.outcome, outcome)
        if self._operation_task is None:
            self._settle_queue()

    def _settle_queue(self) -> None:
        """After the outermost foreground activity: send or keep the queue.

        A normal finish claims every remaining queued message and submits it
        as the next turn (§3.3 rule b); a cancelled or failed one keeps it
        queued for an explicit Enter (rule c). The one exception is Esc with
        steer messages pending (§13.1, D1): once that interrupt has settled,
        the same atomic claim takes them for the next turn. A failure still
        keeps them.
        """
        interrupted, self._activity_interrupted = self._activity_interrupted, False
        failed, self._activity_failed = self._activity_failed, False
        intent, self._cancel_intent = self._cancel_intent, None
        self.queue_manager.open_tool_boundary()
        if self.closed or not self.accepting:
            return
        if interrupted and intent == "send" and not failed:
            # Claimed follow-ups not yet dispatched keep their place in front.
            texts = self.queue_manager.claim_next_turn()
            if texts:
                self._followups.extend(plan_followup_turns(texts))
                self._deliver_followup()
                self.invalidate()
                return
        if interrupted:
            # Claimed follow-ups not yet dispatched go back to the front of
            # the queue: stopping one follow-up stops the rest too.
            followups, self._followups = list(self._followups), deque()
            self.queue_manager.hold_pending(followups)
            self.invalidate()
            return
        self._send_unheld()

    def restore_vi_insert_for_empty_draft(self) -> None:
        """Start the next prompt in vim INSERT mode, like a fresh prompt would.

        The composer outlives turns, so an Esc pressed while a turn ran would
        otherwise leave vim in NORMAL mode and turn the next "/" into a search.
        A draft still being edited keeps whatever mode the user chose.
        """
        app, buffer = self.app, self.buffer
        if app is None or buffer is None or buffer.text:
            return
        if self.state.mode is not InputMode.IDLE or app.editing_mode is not EditingMode.VI:
            return
        app.vi_state.input_mode = ViInputMode.INSERT

    def escape_keys(self) -> str:
        """In vim insert mode the first Esc only leaves insert mode (§3.3)."""
        app = self.app
        if (
            app is not None
            and app.editing_mode is EditingMode.VI
            and app.vi_state.input_mode is ViInputMode.INSERT
        ):
            return "esc esc"
        return "esc"

    def esc_sends_steer(self) -> bool:
        """Whether Esc would now interrupt the running work AND send (D1)."""
        running = self.active_stream is not None or (
            self._operation_task is not None and not self._operation_task.done()
        )
        return (
            running
            and self.state.mode is InputMode.RUNNING
            and self.state.interaction is None
            and not self.state.details_open
            and self._queue_edit is None
            and self._cancel_intent is None
            and self.queue_manager.has_unheld()
        )

    def interrupt_hint(self) -> str:
        """Spinner affordance: ``esc to interrupt`` or ``… and send``."""
        action = INTERRUPT_AND_SEND_HINT if self.esc_sends_steer() else INTERRUPT_HINT
        return f"{self.escape_keys()} {action}"

    def _note_cancel_intent(self, send: bool) -> None:
        """Record the interrupt choice for this activity's queue settlement.

        Keeping always wins (Ctrl+C after Esc keeps); sending is only chosen
        by the first interrupt request, so a later Esc never upgrades a keep.
        """
        if not send:
            self._cancel_intent = "keep"
        elif self._cancel_intent is None:
            self._cancel_intent = "send"

    @property
    def queue_held(self) -> bool:
        """Queued messages kept after an interrupted turn, waiting for Enter."""
        return self.state.mode is InputMode.IDLE and self.queue_manager.has_held()

    def send_queued(self) -> int:
        """Explicit send: release held messages, then claim and submit all.

        Chat items merge into one turn; slash and shell items keep their own
        type. Each appears as an ordinary user message when dispatched.
        Returns how many queued messages were claimed.
        """
        if self.closed or not self.accepting:
            return 0
        self.queue_manager.release_held()
        return self._send_unheld()

    def _send_unheld(self) -> int:
        """Claim every queued message not held for an explicit send."""
        if self.closed or not self.accepting:
            return 0
        texts = self.queue_manager.claim_next_turn()
        if texts:
            self._followups.extend(plan_followup_turns(texts))
            self._deliver_followup()
        self.invalidate()
        return len(texts)

    def _admit_followup(self) -> str:
        text = self._followups.popleft()
        self.state.set_mode(InputMode.RUNNING)
        self.add_output(user_message(text), kind=SectionKind.USER, text=text)
        self._pending_submission = text
        return text

    def _deliver_followup(self) -> None:
        """Hand a follow-up to a consumer that is already waiting (e.g. idle)."""
        waiter = self._input_waiter
        if (
            waiter is None
            or waiter.done()
            or self._pending_submission is not None
            or self.state.mode is not InputMode.IDLE
            or self.app is None
        ):
            return  # The next get_input() admits it.
        text = self._admit_followup()

        async def deliver() -> None:
            await self.flush()
            if not waiter.done():
                waiter.set_result(text)

        self.app.create_background_task(deliver())

    async def _tick_active(self) -> None:
        tick = 0
        while self.active_stream is not None and not self.closed:
            if tick % 8 == 0:
                self.chrome.request()
            tick += 1
            self.invalidate()
            await asyncio.sleep(0.125)

    def prefill(self, text: str) -> None:
        if not text or self.closed:
            return
        if self.buffer is None:
            self._restored.append(text)
        elif self.buffer.text:
            self._restored.append(text)
            self.notice = "Restored input available · Alt+U to retrieve"
        else:
            self.buffer.set_document(Document(text, cursor_position=len(text)))
        self.invalidate()

    def retrieve_restored(self) -> None:
        if (
            self.buffer is None
            or not self._restored
            or self.state.interaction is not None
            or self._queue_edit is not None
        ):
            return
        text = self._restored.pop(0)
        if self.buffer.text:
            self._restored.append(self.buffer.text)
        self.buffer.set_document(Document(text, cursor_position=len(text)))
        self.notice = "Alt+U to retrieve another draft" if self._restored else ""
        self.invalidate()

    def retrieve_queued(self) -> None:
        if (
            self.buffer is None
            or self.state.interaction is not None
            or self.state.details_open
            or self._queue_edit is not None
            or self.prompt._voice_controller.is_busy
        ):
            return
        entries = self.queue_manager.entries
        if not entries:
            self.post_notice("Nothing queued to edit")
            return
        entry = self.queue_manager.try_take(entries[0].id)
        if entry is None:
            self.post_notice("Already sent · nothing to edit")
            return
        self._queue_edit = (entry, self.buffer.document)
        self.buffer.set_document(Document(entry.text, cursor_position=len(entry.text)))
        self.set_notice("queue", self._queue_editing_notice())
        self.invalidate()

    def _queue_editing_notice(self) -> str:
        return QUEUE_EDITING_IDLE if self.state.mode is InputMode.IDLE else QUEUE_EDITING_RUNNING

    def _dismiss_queue_editing_notice(self) -> None:
        self.set_notice("queue", "")

    def cancel_queue_edit(self) -> bool:
        if self._queue_edit is None:
            return False
        entry, saved = self._queue_edit
        self._queue_edit = None
        self.queue_manager.restore_taken(entry)
        self._restore_composer_document(saved)
        self._dismiss_queue_editing_notice()
        self.post_notice("Edit cancelled · message still queued")
        self.invalidate()
        return True

    def toggle_details(self, anchor: SectionKey | None = None) -> None:
        """Open/close details; the pager opens at ``anchor`` or the newest block."""
        if self.app is None:
            return
        if self.state.interaction is not None:
            self.interaction_details_open = not self.interaction_details_open
            self.detail_scroll = 0
            self.app.layout.focus(
                self.stream_control
                if self.interaction_details_open
                else self._interaction_control()
            )
            self.invalidate()
            return
        if self.state.details_open:
            self.state.close_details()
            self.pager.close()
            self.app.layout.focus(self.input_control)
            self._commit_event.set()
        else:
            self.pager.open(anchor if anchor is not None else self._details_anchor())
            self.state.open_details()
            self.detail_scroll = 0
            self.app.layout.focus(self.stream_control)
        self._pulse()
        self.invalidate()

    def scroll_details(self, delta: int) -> None:
        if self.pager_visible():
            self.details_action("scroll", delta)
            return
        height = self._detail_viewport_height or self.live_height()
        maximum = max(0, self.stream_view.line_count() - height)
        # Normalize *before* applying a reverse key: content shrink, resize,
        # or many PageDowns at the edge must not accumulate invisible debt.
        current = min(maximum, max(0, self.detail_scroll))
        self.detail_scroll = min(maximum, max(0, current + delta))
        self.invalidate()

    async def dispatch_input(self, request: InputRequest) -> str:
        await self.start()
        if (
            not self.accepting
            or request.session_id != self.state.owner.session_id
            or request.ui_epoch != self.state.owner.epoch
        ):
            raise EOFError("Input owner is no longer active")
        self.state.begin_interaction(request.request_id, request.label)
        self.interaction_secret = request.kind == "secret"
        # The spinner freezes while the user answers, matching tool durations
        # (which exclude interaction time) and showing why nothing moves.
        from koder_agent.core.working_indicator import WAITING_FOR_APPROVAL, working_indicator

        working_indicator.pause(
            WAITING_FOR_APPROVAL if request.kind == "approval" else "waiting for input"
        )
        waiter = None
        try:
            self.interaction_context = request.context
            # Request identities are diagnostics, not consent content (§11.5).
            request_line = f"Request: {request.request_id}\n" if ui_debug_enabled() else ""
            self.interaction_details = f"{request_line}{request.context}\n{request.label}"
            broker = self.queue_manager.approval_broker
            if (
                request.kind == "approval"
                and broker.request_id is not None
                and request.request_id.startswith(broker.request_id + ":")
                and broker.details
            ):
                self.interaction_details = f"{request_line}{broker.details}"
            if request.requester and "Requested by agent:" not in self.interaction_details:
                self.interaction_details = (
                    f"Requested by agent: {sanitize_text(request.requester)}\n"
                    + self.interaction_details
                )
            previous_focus = self.app.layout.current_control
            self.response_buffer.set_document(
                Document(request.default, cursor_position=len(request.default))
            )
            if isinstance(request.label, OptionPrompt):
                self.option_index = request.label.default_index
                self._option_armed_at = time.monotonic() + OPTION_ARM_SECONDS
            waiter = asyncio.get_running_loop().create_future()
            self._response_waiter = waiter
            self.app.layout.focus(self._interaction_control())
            self._pulse()
            self.invalidate()
            return await waiter
        finally:
            working_indicator.resume()
            if waiter is not None and self._response_waiter is waiter:
                self._response_waiter = None
            self.state.finish_interaction(request.request_id)
            self._option_paint = None
            self.interaction_details_open = False
            self.interaction_details = ""
            self.interaction_context = ""
            if self.interaction_secret:
                self.response_buffer.reset(document=Document(""), append_to_history=False)
            else:
                self.response_buffer.set_document(Document(""))
            self.interaction_secret = False
            if not self.closed and waiter is not None:
                self.app.layout.focus(previous_focus)
                self._commit_event.set()
                self.invalidate()

    def _broker_changed(self) -> None:
        broker = self.queue_manager.approval_broker
        request_id = broker.request_id
        for key, task in tuple(self._broker_tasks.items()):
            if key != request_id or not broker.has_pending_request:
                if task is not asyncio.current_task():
                    task.cancel()
        if request_id and broker.has_pending_request and request_id not in self._broker_tasks:
            task = asyncio.create_task(
                self._answer_broker(broker, request_id, broker.prompt or ""),
                name="koder-approval-input",
            )
            self._broker_tasks[request_id] = task
            task.add_done_callback(lambda _task: self._broker_tasks.pop(request_id, None))
        self.invalidate()

    async def _answer_broker(self, broker: Any, request_id: str, label: str) -> None:
        try:
            async with self.input_port.session("approval", request_id=request_id) as lease:
                if broker.request_id != request_id or not broker.has_pending_request:
                    return
                requester = broker.requester
                answer = await lease.read(
                    label, requester=requester.display if requester is not None else ""
                )
        except EOFError:
            answer = ""
        if broker.submit(answer, request_id=request_id) and isinstance(label, ApprovalPrompt):
            # One history line per decided request (§11.3). It restates the
            # verdict this answer maps to; the approver alone decides.
            record = decision_record(label, answer)
            self.add_output(record, kind=SectionKind.NOTICE, text=record.plain)

    # -- option list (approvals and questions) ---------------------------------

    @property
    def option_prompt(self) -> OptionPrompt | None:
        """The pending request's option list, when the layout can show one."""
        interaction = self.state.interaction
        prompt = interaction.prompt if interaction is not None else None
        if self.option_control is None or not isinstance(prompt, OptionPrompt):
            return None
        return prompt

    def _interaction_control(self) -> Any:
        return self.option_control if self.option_prompt is not None else self.response_control

    def option_keys_armed(self) -> bool:
        """Whether a key on the option list may act; typeahead is swallowed."""
        now = time.monotonic()
        if now < self._option_armed_at:
            self._option_armed_at = now + OPTION_ARM_SECONDS
            return False
        return True

    def move_option(self, delta: int) -> None:
        prompt = self.option_prompt
        if prompt is None or self.interaction_details_open:
            return
        self.option_index = (self.option_index + delta) % len(prompt.choices)
        self.invalidate()

    def choose_option(self, index: int | None = None) -> bool:
        """Submit one choice's answer string through the ordinary answer path."""
        prompt = self.option_prompt
        waiter = self._response_waiter
        if prompt is None or self.interaction_details_open or waiter is None or waiter.done():
            return False
        index = self.option_index if index is None else index
        if not 0 <= index < len(prompt.choices):
            return False
        self.option_index = index
        value = prompt.choices[index].value
        self.state.replace_interaction(self.state.interaction.request_id, value)
        waiter.set_result(value)
        return True

    def option_block_rows(self) -> int:
        """Rows the block may use so the options stay on screen."""
        rows = self.app.output.get_size().rows if self.app else 24
        live = self.live_height() if self.has_live_content() else 0
        # Spinner, notice and status rows stay visible under the block.
        return max(7, rows - live - 3)

    def option_block_height(self) -> int:
        """Rendered rows of the block; the layout reserves exactly this many.

        The block already fits ``option_block_rows()``, so pinning its height
        keeps the options and hint from being clipped by the live region on a
        short terminal.
        """
        fragments = self.option_fragments()
        if not fragments:
            return 0
        text = "".join(fragment[1] for fragment in fragments)
        return text.rstrip("\n").count("\n") + 1

    def option_fragments(self) -> list[tuple[str, str]]:
        prompt = self.option_prompt
        if prompt is None:
            return []
        width = max(1, self.app.output.get_size().columns) if self.app else 80
        rows = self.option_block_rows()
        # Paint reuses the block until the request, selection or size changes;
        # a diff preview is not recomputed on every invalidation.
        key = (id(prompt), self.state.interaction.request_id, self.option_index, width, rows)
        cached = self._option_paint
        if cached is not None and cached[0] == key:
            return cached[1]
        block = render_option_block(prompt, self.option_index, width=width, max_rows=rows)
        fragments = render_to_fragments(block, width=width)
        self._option_paint = (key, fragments)
        return fragments

    def request_cancel(self, *, send_steer: bool = False, interrupt_owner: bool = False) -> bool:
        """Esc/Ctrl+C ladder: close the innermost layer, else interrupt.

        ``send_steer`` (Esc, decision D1) asks to send pending steer messages
        once the interrupt settles; it only counts when it actually interrupts
        running work and unheld, unclaimed items exist at that moment.

        ``interrupt_owner`` (Ctrl+C) on a foreground subagent's approval
        denies it and interrupts the parent turn that owns the child (§13.3);
        on any other request it is a plain denial, like Esc.
        """
        if self.state.interaction is not None:
            if self.interaction_details_open:
                self.toggle_details()
                return True
            if interrupt_owner and self._interrupt_for_child_request():
                return True
            if self._response_waiter is not None and not self._response_waiter.done():
                self._response_waiter.set_exception(EOFError("Input cancelled"))
            return True
        if self.state.details_open:
            self.toggle_details()
            return True
        if self.cancel_queue_edit():
            return True
        return self._interrupt_running(send_steer and self.queue_manager.has_unheld())

    def _interrupt_running(self, send: bool) -> bool:
        """Interrupt the running turn or foreground command, if any."""
        if self.active_stream is not None and self.active_stream.request_cancel():
            self._interrupting(send)
            return True
        if self._operation_task is not None and not self._operation_task.done():
            self._interrupting(send)
            self._operation_user_cancelled = True
            self.state.set_mode(InputMode.CANCELLING)
            self.set_notice("turn", "Cancelling command…")
            if not self._operation_task.cancelling():
                self._operation_task.cancel()
            self.invalidate()
            return True
        return False

    def _interrupt_for_child_request(self) -> bool:
        """Deny a displayed foreground child request and interrupt its parent."""
        broker = self.queue_manager.approval_broker
        requester = broker.requester
        if requester is None or requester.background or not broker.has_pending_request:
            return False
        if self.active_stream is None and (
            self._operation_task is None or self._operation_task.done()
        ):
            return False
        label = broker.prompt
        # Deny first, synchronously: no key pressed while the cancellation
        # propagates can still reach (and allow) the request.
        broker.deny_foreground_subagents()
        if isinstance(label, ApprovalPrompt):
            record = decision_record(label, "")
            self.add_output(record, kind=SectionKind.NOTICE, text=record.plain)
        self._interrupt_running(False)
        return True

    def _interrupting(self, send: bool) -> None:
        # Foreground children belong to the interrupted turn: their pending
        # requests are denied and leave the queue now, not when the
        # cancellation reaches each child (§13.3).
        self.queue_manager.approval_broker.deny_foreground_subagents()
        self._note_cancel_intent(send)
        # Results of the interrupted work may never reach the model: pending
        # items wait for this interrupt's settlement instead of attaching.
        self.queue_manager.close_tool_boundary()

    async def run_operation(self, operation) -> Any:
        """Own a manual foreground command and its cooperative cancellation."""
        if self._operation_task is not None:
            if hasattr(operation, "close"):
                operation.close()
            raise RuntimeError("A foreground terminal operation is already running")
        task = asyncio.create_task(operation, name="koder-foreground-command")
        self._operation_task = task
        self._operation_user_cancelled = False
        self.state.set_mode(InputMode.RUNNING)
        self.set_notice("turn", "Running command · Esc to stop")
        self.invalidate()
        completed = False
        try:
            result = await asyncio.shield(task)
            completed = True
            return result
        except asyncio.CancelledError:
            if not task.done() and not task.cancelling():
                task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(task)
            caller = asyncio.current_task()
            if self._operation_user_cancelled and (caller is None or not caller.cancelling()):
                raise TerminalOperationCancelledError from None
            raise
        finally:
            user_cancelled = self._operation_user_cancelled
            if self._operation_task is task:
                self._operation_task = None
                self._operation_user_cancelled = False
            if not self.closed and self.active_stream is None:
                self.state.set_mode(InputMode.IDLE)
                self.restore_vi_insert_for_empty_draft()
            self.dismiss_notice("Cancelling command…")
            self.dismiss_notice("Running command · Esc to stop")
            self._activity_interrupted |= not completed
            self._activity_failed |= not completed and not user_cancelled
            if self.active_stream is None and self._operation_task is None:
                self._settle_queue()
            self.invalidate()

    def set_exit_owner(self, task: asyncio.Task | None) -> None:
        self._exit_owner = weakref.ref(task) if task is not None else None

    def request_exit(self) -> None:
        if self.request_cancel():
            return
        waiting = self._input_waiter is not None and not self._input_waiter.done()
        self.exit_requested = True
        self.accepting = False
        self._fail_waiters()
        # Let close drain completed history; stopping the Application here can
        # erase deferred output before the writer gets a chance to commit it.
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close(), name="koder-terminal-close")
        owner = self._exit_owner() if self._exit_owner is not None else None
        if not waiting and owner is not None and not owner.done():
            owner.cancel()

    def _fail_waiters(self) -> None:
        for waiter in (self._input_waiter, self._response_waiter):
            if waiter is not None and not waiter.done():
                if self._failure is not None and not isinstance(
                    self._failure, (EOFError, asyncio.CancelledError)
                ):
                    error = RuntimeError("Terminal rendering failed")
                    error.__cause__ = self._failure
                    waiter.set_exception(error)
                else:
                    waiter.set_exception(EOFError("Terminal closed"))

    @property
    def voice_token(self):
        return self._voice_token

    def begin_voice(self):
        self._voice_token = (self.state.owner, self.state.draft.generation, self.state.mode)
        self._voice_generation = self.state.draft.generation
        return self._voice_token

    def voice_text(self, token: Any, text: str, *, notice: bool = False) -> bool:
        if (
            token is None
            or token != self._voice_token
            or token[0] != self.state.owner
            or self.closed
            or self._voice_generation != self.state.draft.generation
        ):
            return False
        if notice:
            self.notice = text
        else:
            self.buffer.set_document(
                Document(text, cursor_position=len(text)), bypass_readonly=True
            )
            self._voice_generation = self.state.draft.generation
        self.invalidate()
        return True

    def finish_voice(self, token: Any, text: str) -> None:
        if (
            token is None
            or token != self._voice_token
            or token[0] != self.state.owner
            or self.closed
        ):
            return
        if self.voice_text(token, text):
            self.notice = ""
            if token[2] is self.state.mode and self.state.interaction is None:
                self.submit(self.buffer)
            else:
                self.notice = "Voice draft ready"
        elif text.strip():
            self._restored.append(text)
            self.notice = "Voice draft available · Alt+U to retrieve"
        self._voice_token = None

    def cancel_voice(self, message: str = "Voice cancelled", *, token: Any = None) -> None:
        if token is not None and token != self._voice_token:
            return
        self._voice_token = None
        self._voice_generation = None
        self.notice = message
        self.invalidate()

    async def aclose(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close(), name="koder-terminal-close")
        await await_owned_task(self._close_task)

    async def begin_shutdown(self) -> None:
        self.accepting = False
        self._retire_elicitation()
        self._fail_waiters()
        self.queue_manager.approval_broker.deactivate()
        await self.input_port.aclose()
        await self.completer.aclose()
        await self.chrome.aclose()

    async def _close(self) -> None:
        self.accepting = False
        self._retire_elicitation()
        self._fail_waiters()
        self.prompt._voice_controller.cancel()
        if self._operation_task is not None:
            task = self._operation_task
            if not task.done() and not task.cancelling():
                task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(task)
        await self.input_port.aclose()
        if self._run_task is None:
            self.closed = True
            self.state.retire()
            return
        if self.state.details_open:
            self.state.close_details()
            self.pager.close()
            if self.app is not None and not self.closed:
                self.app.layout.focus(self.input_control)
                self.invalidate()
        if self.stdout_proxy is not None:
            self.stdout_proxy.retire()
        await self.flush()
        self._stop.set()
        await await_owned_task(self._run_task)
        self._exit_owner = None
