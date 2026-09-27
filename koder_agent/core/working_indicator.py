"""Claude-style animated working indicator shared by both streaming UIs.

While a turn is running, interactive mode renders the indicator in a dedicated
prompt_toolkit window above the input box, and non-interactive mode appends it
as the last line of the Rich Live region. Both renderers poll on their own
refresh timers, so the animation is derived statelessly from elapsed time.

Format (§11.1): ``✳ Verb… (12s · ↓ 1.2k tokens · <substatus> · esc to interrupt)``.
The substatus slot shows, highest priority first: a provider retry
(``retrying 2/5 in 8s · rate limited``), a pause reason (``waiting for
approval``, timer frozen), an explicit :meth:`WorkingIndicator.set_substatus`,
the running tool (``running run_shell``) and finally ``thinking``.
"""

from __future__ import annotations

import math
import random
import re
import threading
import time
from dataclasses import dataclass

# Rich Live renders from a background thread while the scheduler mutates state
# on the event loop, so all access goes through a lock (same as BuddyRuntime).

_WORDS = (
    "Brewing",
    "Burrowing",
    "Chiseling",
    "Cogitating",
    "Composing",
    "Conjuring",
    "Distilling",
    "Doodling",
    "Foraging",
    "Forging",
    "Grokking",
    "Hatching",
    "Incubating",
    "Kneading",
    "Levitating",
    "Marinating",
    "Meandering",
    "Moseying",
    "Mulling",
    "Musing",
    "Noodling",
    "Orbiting",
    "Percolating",
    "Pondering",
    "Puttering",
    "Riffing",
    "Ruminating",
    "Scheming",
    "Simmering",
    "Sleuthing",
    "Slithering",
    "Snorkeling",
    "Spelunking",
    "Tinkering",
    "Untangling",
    "Whirring",
    "Whittling",
    "Wrangling",
)


@dataclass(frozen=True)
class RetryState:
    """A scheduled provider retry: which attempt comes next and why."""

    attempt: int
    max_attempts: int
    wait_seconds: float
    reason: str
    deadline: float


# A server reasoning summary part usually opens with a bold title line.
_SUMMARY_TITLE = re.compile(r"\A\s*\*\*([^*\n]+?)\*\*")
SUMMARY_TITLE_MAX = 48

# Output tokens are only advertised once a turn has run this long (§11.3).
TOKENS_AFTER_SECONDS = 10.0
WAITING_FOR_APPROVAL = "waiting for approval"


def estimate_tokens(text: str) -> float:
    """Cheap streaming estimate: ~4 ASCII chars per token, 1 per other char."""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return ascii_chars / 4 + (len(text) - ascii_chars)


def format_elapsed(seconds: float) -> str:
    from ..ui.copy import format_elapsed as _format_elapsed

    return _format_elapsed(seconds)


def _format_tokens(count: int) -> str:
    from ..ui.copy import format_tokens

    return format_tokens(count)


class WorkingIndicator:
    """Thread-safe turn-progress indicator with a stateless spinner animation."""

    FRAMES = ("·", "✢", "✳", "✶", "✻", "✽")
    FRAME_SECONDS = 0.25

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._word: str = ""
        self._reset_turn_state_locked()

    def _reset_turn_state_locked(self) -> None:
        self._activity: str | None = None
        self._substatus: str | None = None
        self._thinking = False
        self._output_tokens = 0.0
        self._paused_total = 0.0
        self._paused_at: float | None = None
        self._pause_depth = 0
        self._pause_reason: str | None = None
        self._retry: RetryState | None = None
        self._retry_key: object | None = None
        self._summary_key: object | None = None
        self._summary_text = ""

    @staticmethod
    def _now(now: float | None) -> float:
        return time.monotonic() if now is None else now

    def begin(self, *, now: float | None = None) -> None:
        """Start (or restart) the indicator with a fresh word for this turn."""
        with self._lock:
            self._started_at = self._now(now)
            self._word = random.choice(_WORDS)
            self._reset_turn_state_locked()

    def finish(self) -> None:
        with self._lock:
            self._started_at = None
            self._word = ""
            self._reset_turn_state_locked()

    def set_activity(self, activity: str | None) -> None:
        """Set (or clear) the currently-running tool hint."""
        with self._lock:
            self._activity = activity
            if activity:
                self._thinking = False

    # -- public substatus API -------------------------------------------------

    def set_substatus(self, text: str | None) -> None:
        """Show ``text`` in the substatus slot until cleared (None clears)."""
        with self._lock:
            self._substatus = text or None

    def clear_substatus(self) -> None:
        self.set_substatus(None)

    def pause(self, substatus: str = WAITING_FOR_APPROVAL, *, now: float | None = None) -> None:
        """Freeze the elapsed timer while Koder waits on the user.

        Reference counted so concurrent approvals nest; each ``pause`` needs one
        :meth:`resume`. Safe to call while no turn is running.
        """
        with self._lock:
            if self._started_at is None:
                return
            if self._pause_depth == 0:
                self._paused_at = self._now(now)
            self._pause_depth += 1
            self._pause_reason = substatus or None

    def resume(self, *, now: float | None = None) -> None:
        """Undo one :meth:`pause`; extra calls are ignored."""
        with self._lock:
            if self._pause_depth == 0:
                return
            self._pause_depth -= 1
            if self._pause_depth == 0:
                if self._paused_at is not None:
                    self._paused_total += max(0.0, self._now(now) - self._paused_at)
                self._paused_at = None
                self._pause_reason = None

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._pause_depth > 0

    def note_output(self, text: str, *, reasoning: bool = False) -> None:
        """Account streamed model output (text, tool arguments or reasoning)."""
        if not text:
            return
        with self._lock:
            if self._started_at is None:
                return
            self._output_tokens += estimate_tokens(text)
            self._thinking = reasoning

    def note_reasoning_summary(self, text: str, *, key: object, done: bool = False) -> None:
        """Use the latest reasoning-summary title as the spinner verb (§11.3).

        ``text`` is a streamed delta for summary part ``key`` (``done`` passes
        the full part). Parts without a bold title keep the current verb.
        """
        with self._lock:
            if self._started_at is None or not text:
                return
            if done or key != self._summary_key:
                self._summary_key = key
                self._summary_text = ""
            self._summary_text = text if done else self._summary_text + text
            match = _SUMMARY_TITLE.match(self._summary_text)
            if match is None:
                return
            title = " ".join(match.group(1).split()).rstrip(".…:")
            if len(title) > SUMMARY_TITLE_MAX:
                title = title[:SUMMARY_TITLE_MAX].rstrip()
            if title:
                self._word = title

    def set_retry(
        self,
        *,
        attempt: int,
        max_attempts: int,
        wait_seconds: float,
        reason: str,
        key: object | None = None,
        now: float | None = None,
    ) -> None:
        """Advertise a scheduled provider retry (``attempt`` is the next try)."""
        with self._lock:
            if self._started_at is None:
                return
            wait = max(0.0, float(wait_seconds))
            self._retry = RetryState(
                attempt=int(attempt),
                max_attempts=int(max_attempts),
                wait_seconds=wait,
                reason=reason,
                deadline=self._now(now) + wait,
            )
            self._retry_key = key

    def clear_retry(self, *, key: object | None = None) -> None:
        """Drop the retry notice; with ``key`` only if that owner set it."""
        with self._lock:
            if key is not None and self._retry_key is not key:
                return
            self._retry = None
            self._retry_key = None

    def retry_state(self) -> RetryState | None:
        with self._lock:
            return self._retry

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._started_at is not None

    # -- rendering ------------------------------------------------------------

    def _substatus_locked(self, now: float) -> str | None:
        retry = self._retry
        if retry is not None:
            remaining = retry.deadline - now
            head = f"retrying {retry.attempt}/{retry.max_attempts}"
            if remaining > 0:
                head += f" in {max(1, math.ceil(remaining))}s"
            return f"{head} · {retry.reason}" if retry.reason else head
        if self._pause_depth and self._pause_reason:
            return self._pause_reason
        if self._substatus:
            return self._substatus
        if self._activity:
            return f"running {self._activity}"
        if self._thinking:
            return "thinking"
        return None

    def status_parts(
        self,
        *,
        now: float | None = None,
        esc_hint: bool = True,
        esc_label: str = "esc to interrupt",
    ) -> tuple[str, str]:
        """Return ("✳ Cogitating…", "(12s · running run_shell · esc to interrupt)")."""
        with self._lock:
            if self._started_at is None:
                return "", ""
            current = self._now(now)
            clock = self._paused_at if self._paused_at is not None else current
            elapsed = max(0.0, clock - self._started_at - self._paused_total)
            word = self._word
            tokens = int(self._output_tokens)
            substatus = self._substatus_locked(current)

        head = f"{self._frame(elapsed)} {word}…"
        segments = [format_elapsed(elapsed)]
        if tokens > 0 and elapsed >= TOKENS_AFTER_SECONDS:
            segments.append(f"↓ {_format_tokens(tokens)} tokens")
        if substatus:
            segments.append(substatus)
        if esc_hint:
            segments.append(esc_label)
        return head, f"({' · '.join(segments)})"

    def status_text(self, *, now: float | None = None, esc_hint: bool = True) -> str:
        head, detail = self.status_parts(now=now, esc_hint=esc_hint)
        if not head:
            return ""
        return f"{head} {detail}"

    @classmethod
    def _frame(cls, elapsed: float) -> str:
        # Ping-pong through FRAMES: indices 0..5 then 4..1, a 10-step cycle.
        cycle = 2 * len(cls.FRAMES) - 2
        seq = int(elapsed / cls.FRAME_SECONDS) % cycle
        index = seq if seq < len(cls.FRAMES) else cycle - seq
        return cls.FRAMES[index]


working_indicator = WorkingIndicator()
