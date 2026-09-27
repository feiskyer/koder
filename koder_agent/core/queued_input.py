"""Queued interactive input captured while an agent turn is running."""

from __future__ import annotations

import asyncio
import inspect
import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

QUEUE_VISIBLE_PREFIX = "queued: "
QUEUED_TOOL_OUTPUT_HEADER = "Queued user input"


class ApprovalBrokerUnavailableError(RuntimeError):
    """Raised when no prompt-toolkit input application can own an approval."""


@dataclass(frozen=True, slots=True)
class ApprovalRequester:
    """Who asked for an approval, bound by the routing approver (§13.3).

    The identity comes from the child run's own context (its label and agent
    id at spawn time), never from the arguments of the call being approved.
    ``owner`` is a private token for that child run: every pending request it
    owns is denied and dropped when the run ends. ``generation`` is the broker
    activation the child was bound to; a later host never shows its requests.
    """

    label: str
    agent_id: str
    background: bool = False
    owner: str = ""
    generation: int | None = None

    @property
    def display(self) -> str:
        label = " ".join(self.label.split()) or "agent"
        if len(label) > 80:
            label = label[:79] + "…"
        return f"{label} · background" if self.background else label


@dataclass(eq=False)
class _ApprovalTicket:
    prompt: str
    details: str | None
    requester: ApprovalRequester | None
    future: asyncio.Future[str]
    request_id: str


class ApprovalBroker:
    """Route serialized permission answers through the active queued-input app.

    Requests from the main session and from subagents share one FIFO queue:
    only its head is ever displayed, so two prompts never appear at once.
    Cancelled, owner-retired and deactivated requests leave the queue at
    once and resolve to ``""`` (a denial for every approver).
    """

    def __init__(self) -> None:
        self._active = False
        self._activation_generation = 0
        self._queue: deque[_ApprovalTicket] = deque()
        self._callbacks: list[Callable[[], None]] = []

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def activation_generation(self) -> int:
        return self._activation_generation

    def _head(self) -> _ApprovalTicket | None:
        return self._queue[0] if self._queue else None

    @property
    def prompt(self) -> str | None:
        head = self._head()
        return head.prompt if head is not None else None

    @property
    def request_id(self) -> str | None:
        head = self._head()
        return head.request_id if head is not None else None

    @property
    def details(self) -> str | None:
        head = self._head()
        return head.details if head is not None else None

    @property
    def requester(self) -> ApprovalRequester | None:
        """Requester of the displayed request; ``None`` for the main session."""
        head = self._head()
        return head.requester if head is not None else None

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    @property
    def is_managed(self) -> bool:
        """Whether a Host has ever owned this channel.

        Stays true after ``deactivate()``: a retired UI must not fall back to
        another stdin reader. Only a never-activated broker is unmanaged.
        """
        return self._activation_generation > 0

    @property
    def has_pending_request(self) -> bool:
        head = self._head()
        return head is not None and not head.future.done()

    def activate(self) -> None:
        """Mark the mounted Host as the current (managed) stdin owner."""
        self._activation_generation += 1
        self._active = True
        self._notify_changed()

    def deactivate(self) -> None:
        """Release stdin ownership and fail every queued request closed."""
        self._active = False
        self._drop(lambda _ticket: True)
        self._notify_changed()

    async def request(
        self,
        prompt: str,
        *,
        details: str | None = None,
        requester: ApprovalRequester | None = None,
    ) -> str:
        """Queue one modal approval prompt and await its submitted answer.

        A requester bound to an earlier activation (a retired host) gets
        ``""`` without ever being displayed.
        """
        if not self._active:
            raise ApprovalBrokerUnavailableError
        if (
            requester is not None
            and requester.generation is not None
            and requester.generation != self._activation_generation
        ):
            return ""
        ticket = _ApprovalTicket(
            prompt=prompt,
            details=details,
            requester=requester,
            future=asyncio.get_running_loop().create_future(),
            request_id=uuid.uuid4().hex,
        )
        self._queue.append(ticket)
        if self._head() is ticket:
            self._notify_changed()
        try:
            return await ticket.future
        finally:
            self._remove(ticket)

    def submit(self, answer: str, *, request_id: str | None = None) -> bool:
        """Resolve the visible request, returning whether input was consumed."""
        head = self._head()
        if not self._active or head is None or head.future.done():
            return False
        if request_id is not None and request_id != head.request_id:
            return False
        head.future.set_result(answer)
        self._remove(head)
        return True

    def deny_owned(self, owner: str) -> int:
        """Deny and drop every request owned by one child run (§13.3)."""
        if not owner:
            return 0
        return self._drop(
            lambda ticket: ticket.requester is not None and ticket.requester.owner == owner
        )

    def deny_foreground_subagents(self) -> int:
        """Deny and drop requests of foreground children (the interrupted turn's)."""
        return self._drop(
            lambda ticket: ticket.requester is not None and not ticket.requester.background
        )

    def _drop(self, predicate: Callable[[_ApprovalTicket], bool]) -> int:
        head = self._head()
        dropped = [ticket for ticket in self._queue if predicate(ticket)]
        for ticket in dropped:
            if not ticket.future.done():
                ticket.future.set_result("")
            self._queue.remove(ticket)
        if dropped and self._head() is not head:
            self._notify_changed()
        return len(dropped)

    def _remove(self, ticket: _ApprovalTicket) -> None:
        was_head = self._head() is ticket
        try:
            self._queue.remove(ticket)
        except ValueError:
            return
        if was_head:
            self._notify_changed()

    def on_change(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._callbacks.append(callback)

        def remove() -> None:
            try:
                self._callbacks.remove(callback)
            except ValueError:
                pass

        return remove

    def _notify_changed(self) -> None:
        for callback in list(self._callbacks):
            try:
                callback()
            except Exception:
                continue


class QueuePhase(str, Enum):
    QUEUED = "queued"
    CLAIMED = "claimed"
    ATTACHED = "attached_to_tool_result"
    RETURNED = "returned_to_draft"
    SUBMITTED = "next_turn_submitted"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class QueuedInputEntry:
    id: str
    text: str
    phase: QueuePhase = QueuePhase.QUEUED
    claim_id: str | None = None
    # Kept after a cancelled or failed turn: never claimed automatically,
    # only released by an explicit user send (§3.3 rule c).
    held: bool = False


@dataclass(frozen=True, slots=True)
class QueueClaim:
    id: str
    entries: tuple[QueuedInputEntry, ...]


class QueuedInputManager:
    """Store prompts submitted while a model response is still in flight."""

    def __init__(self) -> None:
        self._items: dict[str, QueuedInputEntry] = {}
        self._claims: dict[str, QueueClaim] = {}
        self._taken: dict[str, QueuedInputEntry] = {}
        self._events: deque[QueuedInputEntry] = deque(maxlen=128)
        self._lock = threading.RLock()
        self._callbacks: list[Callable[[], None]] = []
        self._transition_callbacks: list[Callable[[tuple[QueuedInputEntry, ...]], None]] = []
        # Closed while the running turn is being interrupted: its tool results
        # may never reach the model, so the interrupt settles the items instead.
        self._tool_boundary_open = True
        self.approval_broker = ApprovalBroker()

    def enqueue(self, text: str) -> QueuedInputEntry | None:
        clean = text.strip()
        if not clean:
            return None
        entry = QueuedInputEntry(uuid.uuid4().hex, clean)
        with self._lock:
            self._items[entry.id] = entry
            self._events.append(entry)
        self._notify_changed((entry,))
        return entry

    @property
    def entries(self) -> tuple[QueuedInputEntry, ...]:
        with self._lock:
            return tuple(self._items.values())

    @property
    def recent_events(self) -> tuple[QueuedInputEntry, ...]:
        with self._lock:
            return tuple(self._events)

    def claim_pending(self, *, chat_only: bool = False, tool_boundary: bool = False) -> QueueClaim:
        """Atomically reserve the current batch, competing with UI retrieval.

        Held items are skipped: they wait for an explicit send. ``chat_only``
        (tool boundaries) also skips slash and ``!`` items: those are commands
        for Koder, not text for the model, and run when the turn ends.
        ``tool_boundary`` claims nothing while the boundary is closed.
        """
        with self._lock:
            claim_id = uuid.uuid4().hex
            entries = tuple(
                replace(item, phase=QueuePhase.CLAIMED, claim_id=claim_id)
                for item in self._items.values()
                if not item.held and not (chat_only and _is_command_input(item.text))
            )
            if tool_boundary and not self._tool_boundary_open:
                entries = ()
            claim = QueueClaim(claim_id, entries)
            if entries:
                for entry in entries:
                    self._items.pop(entry.id, None)
                self._claims[claim_id] = claim
                self._events.extend(entries)
        if entries:
            self._notify_changed(entries)
        return claim

    def claim_for_tool_boundary(self) -> QueueClaim:
        """Claim chat items for a tool result, unless the turn is being interrupted."""
        return self.claim_pending(chat_only=True, tool_boundary=True)

    def close_tool_boundary(self) -> None:
        """Stop attaching items to tool results of the turn being interrupted."""
        with self._lock:
            self._tool_boundary_open = False

    def open_tool_boundary(self) -> None:
        with self._lock:
            self._tool_boundary_open = True

    def finish_claim(self, claim: QueueClaim, *, attached: bool) -> bool:
        """Acknowledge local attachment only, never network/provider delivery."""
        return self._finish_claim(claim, QueuePhase.ATTACHED if attached else QueuePhase.FAILED)

    def return_claim(self, claim: QueueClaim) -> bool:
        """Put back a claim that provably reached no consumer, held (rule c).

        Only for failures before any handoff (e.g. building the tool result
        raised). Unknown outcomes use ``finish_claim(attached=False)`` and are
        never replayed.
        """
        with self._lock:
            if self._claims.get(claim.id) is not claim:
                return False
            self._claims.pop(claim.id)
            returned = tuple(
                replace(entry, phase=QueuePhase.QUEUED, claim_id=None, held=True)
                for entry in claim.entries
            )
            self._items = {**{entry.id: entry for entry in returned}, **self._items}
            self._events.extend(returned)
        self._notify_changed(returned)
        return True

    def hold_pending(self, prepend: tuple[str, ...] | list[str] = ()) -> None:
        """Keep every pending item for an explicit send (§3.3 rule c).

        ``prepend`` returns already-claimed but undispatched texts to the front
        of the queue, in order, as held items.
        """
        with self._lock:
            returned = [
                QueuedInputEntry(uuid.uuid4().hex, clean, held=True)
                for clean in (text.strip() for text in prepend)
                if clean
            ]
            held = [replace(item, held=True) for item in self._items.values()]
            changed = tuple(returned) + tuple(
                entry for entry, item in zip(held, self._items.values()) if not item.held
            )
            self._items = {entry.id: entry for entry in (*returned, *held)}
            self._events.extend(returned)
        if changed:
            self._notify_changed(changed)

    def release_held(self) -> None:
        """Make held items eligible for the next claim again."""
        with self._lock:
            released = tuple(
                replace(item, held=False) for item in self._items.values() if item.held
            )
            for entry in released:
                self._items[entry.id] = entry
        if released:
            self._notify_changed(released)

    def has_held(self) -> bool:
        with self._lock:
            return any(item.held for item in self._items.values())

    def has_unheld(self) -> bool:
        with self._lock:
            return any(not item.held for item in self._items.values())

    def claim_next_turn(self) -> tuple[str, ...]:
        """Atomically take every unclaimed item for the next turn, in order.

        Items leased to the queue editor are not in the pending set, so they
        are excluded. Competing triggers (turn end vs. an explicit send) are
        serialized by the claim: only one of them receives each item.
        """
        claim = self.claim_pending()
        if not claim.entries:
            return ()
        self._finish_claim(claim, QueuePhase.SUBMITTED)
        return tuple(entry.text for entry in claim.entries)

    def _finish_claim(self, claim: QueueClaim, phase: QueuePhase) -> bool:
        with self._lock:
            if self._claims.get(claim.id) is not claim:
                return False
            self._claims.pop(claim.id)
            transitions = tuple(replace(entry, phase=phase) for entry in claim.entries)
            self._events.extend(transitions)
        self._notify_changed(transitions)
        return True

    def try_take(self, entry_id: str) -> QueuedInputEntry | None:
        with self._lock:
            entry = self._items.pop(entry_id, None)
            if entry is None:
                return None
            entry = replace(entry, phase=QueuePhase.RETURNED)
            self._taken[entry_id] = entry
            self._events.append(entry)
        self._notify_changed((entry,))
        return entry

    def restore_taken(self, entry: QueuedInputEntry, *, text: str | None = None) -> bool:
        """Return the exact editor lease; stale or duplicate leases cannot replay."""
        with self._lock:
            if self._taken.get(entry.id) is not entry:
                return False
            self._taken.pop(entry.id)
            restored = replace(
                entry, text=entry.text if text is None else text, phase=QueuePhase.QUEUED
            )
            self._items = {restored.id: restored, **self._items}
            self._events.append(restored)
        self._notify_changed((restored,))
        return True

    def finish_taken(self, entry: QueuedInputEntry, *, submitted: bool) -> bool:
        with self._lock:
            if self._taken.get(entry.id) is not entry:
                return False
            self._taken.pop(entry.id)
            transition = replace(
                entry, phase=QueuePhase.SUBMITTED if submitted else QueuePhase.CANCELLED
            )
            self._events.append(transition)
        self._notify_changed((transition,))
        return True

    def visible_lines(self) -> list[str]:
        return [f"{QUEUE_VISIBLE_PREFIX}{item.text}" for item in self.entries]

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._items)

    def on_change(self, callback: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            self._callbacks.append(callback)

        def remove() -> None:
            with self._lock:
                try:
                    self._callbacks.remove(callback)
                except ValueError:
                    pass

        return remove

    def on_transition(
        self, callback: Callable[[tuple[QueuedInputEntry, ...]], None]
    ) -> Callable[[], None]:
        """Observe immutable operation batches, not the bounded diagnostic cache.

        Callbacks run on the mutating thread after consumption is committed.
        An observer must marshal the supplied batch to its own loop if needed;
        rereading recent_events there can lose arbitrarily large transitions.
        No transport backlog or replay cache is retained by this manager.
        """
        with self._lock:
            self._transition_callbacks.append(callback)

        def remove() -> None:
            with self._lock:
                try:
                    self._transition_callbacks.remove(callback)
                except ValueError:
                    pass

        return remove

    def _notify_changed(self, transitions: tuple[QueuedInputEntry, ...]) -> None:
        with self._lock:
            transition_callbacks = tuple(self._transition_callbacks)
            callbacks = tuple(self._callbacks)
        for callback in transition_callbacks:
            try:
                callback(transitions)
            except Exception:
                # Observational UI errors cannot change actual consumption.
                continue
        for callback in callbacks:
            try:
                callback()
            except Exception:
                # Observational UI errors cannot change actual consumption.
                continue


def _is_command_input(text: str) -> bool:
    return text.lstrip().startswith(("/", "!"))


def plan_followup_turns(texts: tuple[str, ...] | list[str]) -> list[str]:
    """Group queued items into next-turn submissions, preserving order.

    Consecutive chat items merge into one turn; slash commands and ``!``
    shell items keep their own type and run one by one.
    """
    turns: list[str] = []
    chat: list[str] = []
    for text in texts:
        if _is_command_input(text):
            if chat:
                turns.append("\n\n".join(chat))
                chat = []
            turns.append(text)
        else:
            chat.append(text)
    if chat:
        turns.append("\n\n".join(chat))
    return turns


def append_queued_input_to_tool_output(output: Any, queued_inputs: list[str]) -> str:
    """Append queued user prompts to the model-visible tool output."""
    base = "" if output is None else str(output)
    if not queued_inputs:
        return base

    instructions = [
        f"[{QUEUED_TOOL_OUTPUT_HEADER}]",
        "The user submitted the following input while this tool was running. "
        "Treat it as additional user instruction now that the tool result is available.",
    ]
    instructions.extend(f"{index}. {item}" for index, item in enumerate(queued_inputs, start=1))
    block = "\n".join(instructions)
    if base.strip():
        return f"{base}\n\n{block}"
    return block


def strip_queued_input_from_tool_output(output: Any) -> str:
    """Remove queued prompt metadata from user-facing tool output rendering."""
    text = "" if output is None else str(output)
    marker = f"\n\n[{QUEUED_TOOL_OUTPUT_HEADER}]"
    if marker in text:
        return text.split(marker, 1)[0]
    if text.startswith(f"[{QUEUED_TOOL_OUTPUT_HEADER}]"):
        return ""
    return text


def wrap_function_tool_for_queued_input(tool: Any, manager: QueuedInputManager) -> Any:
    """Wrap a FunctionTool invocation so queued prompts ride on the next tool result."""
    holder = getattr(tool, "_koder_queued_input_holder", None)
    if isinstance(holder, dict) and holder.get("manager") is manager:
        return tool

    original = (
        holder.get("original")
        if isinstance(holder, dict)
        else getattr(tool, "on_invoke_tool", None)
    )
    if original is None:
        return tool

    # A shallow FunctionTool copy may carry an earlier binding. Unwrap to the
    # actual invocation and create a fresh holder instead of mutating that
    # other scheduler's closure or nesting two queue-consumption wrappers.
    holder = {"manager": manager, "original": original}

    async def _invoke_with_queued_input(context, input_json):
        queued_manager = manager
        result = original(context, input_json)
        if inspect.isawaitable(result):
            result = await result
        claim = queued_manager.claim_for_tool_boundary()
        if claim.entries:
            try:
                output = append_queued_input_to_tool_output(
                    result, [entry.text for entry in claim.entries]
                )
            except BaseException:
                # Nothing was handed over: keep the items instead of losing them.
                queued_manager.return_claim(claim)
                raise
            queued_manager.finish_claim(claim, attached=True)
            return output
        return result

    tool.on_invoke_tool = _invoke_with_queued_input
    setattr(tool, "_koder_queued_input_wrapped", True)
    setattr(tool, "_koder_queued_input_holder", holder)
    return tool
