"""Status line UI component for displaying model, session, and usage info."""

import asyncio
import json
import os
import shutil
import subprocess
import threading
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from prompt_toolkit.formatted_text import ANSI, FormattedText, to_formatted_text

from ..harness.statusline_settings import resolve_statusline_config
from ..harness.version_info import resolve_runtime_version
from ..utils.client import get_configured_context_window

if TYPE_CHECKING:
    from ..harness.pr_status import PrStatusPoller
    from .usage_tracker import UsageTracker

# Review-state -> prompt_toolkit style class mapping.
_PR_STATE_STYLES: dict[str, str] = {
    "approved": "class:status-pr-approved",
    "pending": "class:status-pr-pending",
    "changes_requested": "class:status-pr-changes-requested",
    "draft": "class:status-pr-draft",
    "merged": "class:status-pr-merged",
}

_PR_STATE_LABELS: dict[str, str] = {
    "approved": "approved",
    "pending": "pending",
    "changes_requested": "changes requested",
    "draft": "draft",
    "merged": "merged",
}

# Absolute token warning threshold. This is independent of the context-window
# percentage: even on models with very large context windows, a session this
# large is worth flagging (cost/latency). Env-overridable for power users/tests.
_DEFAULT_ABSOLUTE_TOKEN_LIMIT = 200_000


@dataclass(frozen=True)
class _CommandSnapshot:
    generation: int
    signature: str
    command: str
    payload: dict[str, object]


def _absolute_token_limit() -> int:
    """Resolve the absolute token warning threshold (env-overridable)."""
    raw = os.environ.get("KODER_TOKEN_WARN_LIMIT")
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
    return _DEFAULT_ABSOLUTE_TOKEN_LIMIT


_SEPARATOR = " · "


def _percent_label(percentage: float) -> str:
    """Whole percent for a status field; above zero but below 1% reads ``<1%``."""
    return "<1%" if 0 < percentage < 1 else f"{int(percentage + 0.5)}%"


def _rounded_share(value: object) -> float | None:
    """A 0-1 share for the status command JSON, or ``None`` while it is unknown."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(value, 4)


# Permission mode -> (label, style). Risky modes borrow the warning palette.
_PERMISSION_MODE_LABELS: dict[str, tuple[str, str]] = {
    "default": ("default mode", "class:status-label"),
    "strict": ("strict mode", "class:status-label"),
    "plan": ("plan mode", "class:status-context-warn"),
    "acceptEdits": ("accept edits mode", "class:status-context-warn"),
    "dontAsk": ("don't ask mode", "class:status-context-critical"),
    "bypass": ("bypass mode", "class:status-context-critical"),
}


def display_model_name(model: str) -> str:
    """Short model name shared by the status line, startup header and /status.

    ``litellm/openai/koder-fixture`` -> ``koder-fixture``;
    ``github_copilot/gpt-5.1-codex`` -> ``gpt-5.1-codex``.
    """
    name = str(model or "").removeprefix("litellm/")
    return name.rsplit("/", 1)[-1]


def logical_cwd() -> str:
    """The directory the user ``cd``-ed into (``$PWD``) when it is still current.

    ``os.getcwd()`` resolves symlinks (``/tmp`` -> ``/private/tmp`` on macOS);
    the shell's ``$PWD`` keeps the user's spelling. A stale ``$PWD`` (after an
    in-process ``chdir``) is ignored.
    """
    real = os.getcwd()
    pwd = os.environ.get("PWD")
    if pwd and pwd != real and os.path.isabs(pwd):
        try:
            if os.path.samefile(pwd, real):
                return pwd
        except OSError:
            pass
    return real


def _find_vcs_head(start: str) -> str | None:
    """Locate the HEAD file for ``start`` (supports ``.git`` files of worktrees)."""
    current = os.path.abspath(start)
    while True:
        dotgit = os.path.join(current, ".git")
        if os.path.isdir(dotgit):
            return os.path.join(dotgit, "HEAD")
        if os.path.isfile(dotgit):
            try:
                with open(dotgit, encoding="utf-8") as handle:
                    content = handle.read(4096).strip()
            except OSError:
                return None
            if content.startswith("gitdir:"):
                target = content[len("gitdir:") :].strip()
                if not os.path.isabs(target):
                    target = os.path.join(current, target)
                return os.path.join(target, "HEAD")
            return None
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


class StatusLine:
    """
    Status line component showing model, directory, session, tokens, cost, and context usage.

    The status line is rendered below the input box and updates dynamically.
    """

    def __init__(
        self,
        usage_tracker: "UsageTracker",
        session_id: str,
    ):
        """
        Initialize the status line.

        Args:
            usage_tracker: UsageTracker instance for token/cost data
            session_id: Current session identifier
        """
        self.usage_tracker = usage_tracker
        self.session_id = session_id
        self._display_name: Optional[str] = None  # AI-generated display name
        self._notice: Optional[str] = None
        self._pr_poller: Optional["PrStatusPoller"] = None
        self._remove_pr_callback: Callable[[], None] | None = None
        self._project_dir = os.getcwd()
        self._cached_command_signature: str | None = None
        self._cached_command_output: str | None = None
        self._command_identity: tuple[str, str, str] | None = None
        self._command_generation = 0
        self._command_lock = threading.RLock()
        self._command_ready = threading.Condition(self._command_lock)
        self._pending_command: _CommandSnapshot | None = None
        self._command_thread: threading.Thread | None = None
        self._command_join_task: asyncio.Task[None] | None = None
        self._closed = False
        self._change_callbacks: dict[
            object, tuple[Callable[[], None], asyncio.AbstractEventLoop | None]
        ] = {}
        # Returns the live permission mode (str or PermissionMode). The owner
        # wires this to its PermissionService; without it the field is omitted
        # rather than guessed (env/config are only inputs to the live mode).
        self.permission_mode_getter: Callable[[], object] | None = None
        self._branch_cache: tuple[str, int, str | None] | None = None

    def on_change(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Subscribe a lightweight invalidator; return an idempotent unsubscribe.

        A subscription made on a running asyncio loop delivers on that loop.
        Otherwise the callback can run on the command worker and must be
        thread-safe. Queued deliveries recheck subscription and retirement.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        token = object()
        with self._command_lock:
            if not self._closed:
                self._change_callbacks[token] = (callback, loop)

        def unsubscribe() -> None:
            with self._command_lock:
                self._change_callbacks.pop(token, None)

        return unsubscribe

    @property
    def pr_poller(self):
        return self._pr_poller

    @pr_poller.setter
    def pr_poller(self, poller):
        if self._remove_pr_callback is not None:
            self._remove_pr_callback()
            self._remove_pr_callback = None
        self._pr_poller = poller
        if poller is not None and not self._closed:
            subscribe = getattr(poller, "on_change", None)
            if callable(subscribe):
                self._remove_pr_callback = subscribe(self._notify_change)
        self._notify_change()

    def _deliver_change(self, token: object, generation: int | None) -> None:
        # Serialize callback entry with unsubscribe/retirement. The reentrant
        # lock also permits an invalidator to read state or unsubscribe itself.
        with self._command_lock:
            if self._closed or (generation is not None and generation != self._command_generation):
                return
            subscription = self._change_callbacks.get(token)
            if subscription is not None:
                try:
                    subscription[0]()
                except Exception:
                    # A failed invalidator must not stop command refreshes.
                    pass

    def _notify_change(self, generation: int | None = None) -> None:
        with self._command_lock:
            if self._closed:
                return
            subscriptions = list(self._change_callbacks.items())
        for token, (_, loop) in subscriptions:
            if loop is None:
                self._deliver_change(token, generation)
            else:
                try:
                    loop.call_soon_threadsafe(self._deliver_change, token, generation)
                except RuntimeError:
                    # The subscriber's loop may already have shut down.
                    pass

    def _invalidate_command_locked(self) -> None:
        """Discard command ownership while holding ``_command_lock``."""
        self._command_generation += 1
        self._cached_command_signature = None
        self._cached_command_output = None
        self._command_identity = None
        self._pending_command = None

    async def aclose(self) -> None:
        """Retire notifications/work and join the owned worker off the event loop.

        The in-flight subprocess retains its timeout. Cancellation is propagated
        only after joining; repeated/concurrent closes share the same join.
        """
        if self._remove_pr_callback is not None:
            self._remove_pr_callback()
            self._remove_pr_callback = None
        with self._command_ready:
            if not self._closed:
                self._closed = True
                self._invalidate_command_locked()
                self._change_callbacks.clear()
                self._command_ready.notify_all()
            if self._command_thread is None:
                return
            if self._command_join_task is None:
                self._command_join_task = asyncio.create_task(
                    asyncio.to_thread(self._command_thread.join)
                )
            join_task = self._command_join_task

        cancelled = None
        while not join_task.done():
            try:
                await asyncio.shield(join_task)
            except asyncio.CancelledError as error:
                cancelled = error
        join_task.result()
        if cancelled is not None:
            raise cancelled

    def _format_tokens(self, n: int) -> str:
        """Format token count with k/M suffix for readability."""
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        elif n >= 1000:
            # Remove trailing .0 for cleaner display (e.g., "200k" not "200.0k")
            val = n / 1000
            if val == int(val):
                return f"{int(val)}k"
            return f"{val:.1f}k"
        return str(n)

    @staticmethod
    def _display_width(text: str) -> int:
        """Return the terminal display width of *text*.

        CJK ideographs, fullwidth forms, and most emoji occupy 2 columns in a
        terminal; all other printable characters occupy 1. Uses
        :func:`unicodedata.east_asian_width` for the classification.
        """
        width = 0
        for ch in text:
            eaw = unicodedata.east_asian_width(ch)
            width += 2 if eaw in ("W", "F") else 1
        return width

    def _truncate(self, s: str, max_len: int, from_start: bool = False) -> str:
        """Truncate string with ellipsis, respecting display width."""
        if max_len <= 0:
            return ""
        if max_len <= 3:
            return s[:max_len]
        if self._display_width(s) <= max_len:
            return s
        if from_start:
            # Truncate keeping the start, append "..."
            result: list[str] = []
            used = 3  # reserve for "..."
            for ch in s:
                cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
                if used + cw > max_len:
                    break
                result.append(ch)
                used += cw
            return "".join(result) + "..."
        else:
            # Truncate keeping the end, prepend "..."
            result_rev: list[str] = []
            used = 3  # reserve for "..."
            for ch in reversed(s):
                cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
                if used + cw > max_len:
                    break
                result_rev.append(ch)
                used += cw
            return "..." + "".join(reversed(result_rev))

    def _terminal_columns(self) -> int:
        """Return the current terminal width with a conservative fallback."""
        try:
            return shutil.get_terminal_size((100, 24)).columns
        except Exception:
            return 100

    def _compact_cwd(self, cwd: str, max_len: int) -> str:
        """Render the cwd like Claude's compact status line: stable and short."""
        home = os.path.expanduser("~")
        if cwd.startswith(home):
            cwd = "~" + cwd[len(home) :]
        if self._display_width(cwd) <= max_len:
            return cwd

        basename = os.path.basename(cwd.rstrip(os.sep)) or cwd
        parent = os.path.basename(os.path.dirname(cwd.rstrip(os.sep)))
        compact = f".../{parent}/{basename}" if parent else basename
        if self._display_width(compact) <= max_len:
            return compact
        return self._truncate(cwd, max_len)

    def _get_context_style(self, percentage: float) -> str:
        """Get style class based on context usage percentage."""
        if percentage >= 90:
            return "class:status-context-critical"
        elif percentage >= 70:
            return "class:status-context-warn"
        return "class:status-context-ok"

    def absolute_token_warning(
        self, current_tokens: int, limit: Optional[int] = None
    ) -> Optional[str]:
        """Return a warning string when ``current_tokens`` exceeds an ABSOLUTE limit.

        This complements the context-percentage warning: a session can cross a
        large absolute token count (e.g. 200k) even when the percentage of a
        huge context window still looks small. Returns ``None`` when at or
        below the threshold.

        Args:
            current_tokens: The current context/token count to check.
            limit: Optional explicit threshold; defaults to the configured
                absolute limit (``KODER_TOKEN_WARN_LIMIT`` env or 200k).
        """
        threshold = limit if (limit is not None and limit > 0) else _absolute_token_limit()
        if current_tokens > threshold:
            return f"{self._format_tokens(current_tokens)} tokens (over {self._format_tokens(threshold)})"
        return None

    def _usage_summary(self):
        """Return a UsageSummary from the tracker, tolerating minimal test doubles.

        Falls back to reading ``session_usage`` attributes directly when the
        tracker does not implement :meth:`UsageTracker.summary` (e.g. a stubbed
        tracker), so the status line never crashes on partial objects.
        """
        summary_fn = getattr(self.usage_tracker, "summary", None)
        if callable(summary_fn):
            try:
                return summary_fn()
            except Exception:
                pass

        # Fallback: synthesize a minimal summary from session_usage attributes.
        from .usage_tracker import UsageSummary

        usage = self.usage_tracker.session_usage
        total_cost = float(getattr(usage, "total_cost", 0.0) or 0.0)
        return UsageSummary(
            request_count=int(getattr(usage, "request_count", 0) or 0),
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            cache_read_tokens=int(getattr(usage, "cache_read_tokens", 0) or 0),
            cache_write_tokens=int(getattr(usage, "cache_write_tokens", 0) or 0),
            context_tokens=int(getattr(usage, "current_context_tokens", 0) or 0),
            total_cost=total_cost,
            # Without a real tracker we can't consult litellm pricing; treat a
            # positive cost as "known" and a zero cost as "unavailable".
            cost_unavailable=total_cost <= 0.0,
        )

    def _format_cost_segment(self, summary=None) -> str | None:
        """Running session cost (``~$0.14``), or ``None`` when pricing is unknown.

        Subscription/OAuth backends have no per-token price; hiding the field
        beats a misleading ``$0.00`` or a cryptic ``$?``. A partial cost is the
        known subtotal marked ``+`` (``~$0.14+``), never a complete bill.
        """
        summary = summary if summary is not None else self._usage_summary()
        if summary.cost_unavailable or summary.total_cost <= 0:
            return None
        partial = getattr(summary, "cost_completeness", "complete") != "complete"
        return f"~${summary.total_cost:.2f}{'+' if partial else ''}"

    @staticmethod
    def _cache_rate(summary) -> float | None:
        """The session cache hit rate, or ``None`` until known cache details cover input.

        It is ``sum(cache_read) / sum(input_total)`` over requests whose cache
        details are known; requests without them never count as misses.
        """
        rate = getattr(summary, "cache_hit_rate", None)
        return rate if isinstance(rate, (int, float)) and not isinstance(rate, bool) else None

    def _permission_mode(self) -> str | None:
        getter = self.permission_mode_getter
        value: object = None
        if getter is not None:
            try:
                value = getter()
            except Exception:
                value = None
        if value is None:
            return None
        mode = str(getattr(value, "value", value)).strip()
        return mode or None

    def _vcs_branch(self, cwd: str) -> str | None:
        """Current branch (or short detached SHA), cached on HEAD's mtime."""
        head = _find_vcs_head(cwd)
        if head is None:
            return None
        try:
            mtime = os.stat(head).st_mtime_ns
        except OSError:
            return None
        cached = self._branch_cache
        if cached is not None and cached[0] == head and cached[1] == mtime:
            return cached[2]
        try:
            with open(head, encoding="utf-8") as handle:
                content = handle.read(512).strip()
        except OSError:
            return None
        if content.startswith("ref:"):
            ref = content[len("ref:") :].strip()
            branch = ref.removeprefix("refs/heads/") or None
        elif len(content) >= 7 and all(ch in "0123456789abcdef" for ch in content.lower()):
            branch = content[:7]
        else:
            branch = None
        self._branch_cache = (head, mtime, branch)
        return branch

    def _current_usage(self, usage) -> dict[str, object]:
        """The last main request, split like the vendor schema's ``current_usage``.

        The three input fields sum to that request's total input: uncached
        input, cache writes and cache reads. When the split is unknown, the
        total stays in ``input_tokens`` and both cache fields are 0.
        """
        input_tokens = getattr(usage, "last_input_tokens", 0)
        current = {
            "input_tokens": input_tokens,
            "output_tokens": getattr(usage, "last_output_tokens", 0),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        recent = getattr(self.usage_tracker, "recent_requests", None)
        try:
            requests = recent() if callable(recent) else []
        except Exception:
            requests = []
        for request in reversed(requests):
            if not isinstance(request, dict) or request.get("input_total") is None:
                continue
            if (request.get("operation_kind") or "main") != "main":
                continue
            split = [request.get(name) for name in ("input_uncached", "cache_write", "cache_read")]
            # The latest main request with a total is the one last_input_tokens reports.
            if request["input_total"] == input_tokens and all(isinstance(n, int) for n in split):
                current["input_tokens"] = split[0]
                current["cache_creation_input_tokens"] = split[1]
                current["cache_read_input_tokens"] = split[2]
            break
        return current

    def _build_statusline_payload(self) -> dict[str, object]:
        from .usage_tracker import display_cost_completeness

        usage = self.usage_tracker.session_usage
        summary = self._usage_summary()
        model = self.usage_tracker.model
        current_dir = os.getcwd()
        max_context = get_configured_context_window(model)
        used_percentage = (
            (usage.current_context_tokens / max_context * 100) if max_context > 0 else 0.0
        )
        added_dirs = [
            item
            for item in str(os.environ.get("KODER_ADDITIONAL_DIRS", "")).split(os.pathsep)
            if item
        ]
        return {
            "session_id": self.session_id,
            "session_name": self._display_name,
            "cwd": current_dir,
            "transcript_path": None,
            "model": {
                "id": model,
                "display_name": display_model_name(model),
            },
            "workspace": {
                "current_dir": current_dir,
                "project_dir": self._project_dir,
                "added_dirs": added_dirs,
            },
            "version": resolve_runtime_version(),
            "permission_mode": self._permission_mode(),
            "output_style": {
                "name": "default",
            },
            "cost": {
                "total_cost_usd": usage.total_cost,
                "cost_unavailable": summary.cost_unavailable,
                # complete | partial | unknown: total_cost_usd is then a known subtotal.
                "cost_completeness": display_cost_completeness(summary),
                "total_duration_ms": 0,
                "total_api_duration_ms": 0,
                "total_lines_added": 0,
                "total_lines_removed": 0,
            },
            "context_window": {
                "total_input_tokens": usage.input_tokens,
                "total_output_tokens": usage.output_tokens,
                "total_cache_read_tokens": getattr(usage, "cache_read_tokens", 0),
                "total_cache_write_tokens": getattr(usage, "cache_write_tokens", 0),
                "context_window_size": max_context,
                "current_usage": self._current_usage(usage),
                "used_percentage": round(used_percentage, 2),
                "remaining_percentage": round(max(0.0, 100.0 - used_percentage), 2),
                # Fractions (0-1), or null while unknown; see UsageSummary.
                "cache_hit_rate": _rounded_share(self._cache_rate(summary)),
                "cache_coverage": _rounded_share(getattr(summary, "cache_coverage", None)),
                # 2: current_usage reports uncached input apart from cache reads and
                # writes whenever the request reported that split (design 6.4).
                "usage_schema_version": 2,
                # Requests whose prompt prefix changed without a declared event (design 8).
                "prefix_unexpected": self._prefix_unexpected(),
            },
        }

    def _prefix_unexpected(self) -> int:
        from ..agentic.request_context import owner_prefix_counts

        return owner_prefix_counts(self.session_id).unexpected if self.session_id else 0

    def _run_configured_command(self, command: str, payload: dict[str, object]) -> str:
        shell = os.environ.get("SHELL") or "/bin/sh"
        env = os.environ.copy()
        completed = subprocess.run(
            [shell, "-lc", command],
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=2,
            env=env,
        )
        if completed.returncode != 0:
            detail = (
                completed.stderr.strip()
                or completed.stdout.strip()
                or f"exit {completed.returncode}"
            )
            return f"statusline error: {detail}"
        return completed.stdout

    def _normalize_command_output(self, output: str) -> str:
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        return " | ".join(lines)

    def _refresh_command_in_background(self) -> None:
        """Consume a single replaceable pending snapshot on one owned thread."""
        while True:
            with self._command_ready:
                self._command_ready.wait_for(
                    lambda: self._closed or self._pending_command is not None
                )
                if self._closed:
                    return
                snapshot = self._pending_command
                assert snapshot is not None
                self._pending_command = None
            try:
                output = self._run_configured_command(snapshot.command, snapshot.payload)
            except Exception:
                # Keep a same-command cached result on timeout/execution failure.
                # A newer pending snapshot must still get its turn.
                continue
            with self._command_ready:
                if (
                    self._closed
                    or snapshot.generation != self._command_generation
                    or snapshot.signature != self._cached_command_signature
                    or snapshot.payload.get("session_id", self.session_id) != self.session_id
                    or snapshot.payload.get("session_name", self._display_name)
                    != self._display_name
                ):
                    continue
                changed = self._normalize_command_output(output) != self._normalize_command_output(
                    self._cached_command_output or ""
                )
                self._cached_command_output = output
            if changed:
                self._notify_change(snapshot.generation)

    def _render_custom_statusline(self) -> FormattedText | None:
        with self._command_ready:
            if self._closed:
                return None
            generation = self._command_generation
        # The Host calls this off-loop. Never retain the publication lock over
        # filesystem/configuration work: session changes must remain prompt.
        cwd = os.getcwd()
        config = resolve_statusline_config(cwd)
        payload = self._build_statusline_payload() if config is not None else None
        with self._command_ready:
            if self._closed or generation != self._command_generation:
                return None
            if config is None:
                if self._cached_command_signature is not None:
                    self._invalidate_command_locked()
                return None
            signature = json.dumps(
                {"command": config.command, "padding": config.padding, "payload": payload},
                ensure_ascii=False,
                sort_keys=True,
            )
            if signature != self._cached_command_signature:
                # Retain a warm result across usage refreshes, but never show a
                # different command/session/directory's output while refreshing.
                identity = (config.command, self.session_id, cwd)
                if identity != self._command_identity:
                    self._cached_command_output = None
                self._command_identity = identity
                self._command_generation += 1
                self._cached_command_signature = signature
                self._pending_command = _CommandSnapshot(
                    self._command_generation, signature, config.command, payload
                )
                self._command_ready.notify()
            if self._pending_command is not None and self._command_thread is None:
                thread = threading.Thread(
                    target=self._refresh_command_in_background,
                    name="koder-status-line",
                    daemon=True,
                )
                try:
                    thread.start()
                except RuntimeError:
                    # Leave the pending snapshot available for a later paint.
                    pass
                else:
                    self._command_thread = thread
            cached = self._cached_command_output
            notice = self._notice
        normalized = self._normalize_command_output(cached or "")
        if not normalized and not notice:
            return None
        fragments: list[tuple[str, str]] = []
        if config.padding:
            fragments.append(("", " " * config.padding))
        if normalized:
            fragments.extend(list(to_formatted_text(ANSI(normalized))))
        if notice:
            if normalized:
                fragments.append(("class:status-separator", " | "))
            fragments.extend(
                [
                    ("class:status-label", "Notice: "),
                    ("class:status-value", notice),
                ]
            )
        return FormattedText(fragments)

    def _compose(self, fields: list[tuple[str, str]]) -> list[tuple[str, str]]:
        fragments: list[tuple[str, str]] = [("", " ")]
        for index, fragment in enumerate(fields):
            if index:
                fragments.append(("class:status-separator", _SEPARATOR))
            fragments.append(fragment)
        return fragments

    def _fragments_width(self, fragments: list[tuple[str, str]]) -> int:
        return sum(self._display_width(text) for _, text in fragments)

    def get_formatted_text(self, *, columns: int | None = None) -> FormattedText:
        """``model · ~/rel/cwd (branch) · 12% context · cache 41% · permission mode``.

        Missing data is omitted rather than shown as a placeholder: the cache
        hit rate appears once a request reported cache details for some
        input. When the line is too wide the least useful detail goes first:
        cost, then the cache hit rate, then the branch and mode, while the
        directory is compacted and the model truncated.
        """
        custom = self._render_custom_statusline()
        if custom is not None:
            return custom

        # Resolve the active model so /model changes are visible before the next request.
        model = self.usage_tracker.model
        display_model = display_model_name(model)

        usage = self.usage_tracker.session_usage
        summary = self._usage_summary()
        # Context window usage: the context that will be sent on the next turn.
        current_tokens = usage.current_context_tokens
        max_context = get_configured_context_window(model)
        context_pct = (current_tokens / max_context * 100) if max_context > 0 else 0
        context_field: tuple[str, str] | None = None
        if usage.request_count > 0 or current_tokens > 0:
            percent = _percent_label(context_pct)
            context_field = (self._get_context_style(context_pct), f"{percent} context")

        # A hit rate is neither good nor bad on its own, so it keeps the neutral style.
        cache_rate = self._cache_rate(summary)
        cache_field: tuple[str, str] | None = None
        if cache_rate is not None:
            cache_field = ("class:status-label", f"cache {_percent_label(cache_rate * 100)}")

        mode = self._permission_mode()
        mode_field: tuple[str, str] | None = None
        if mode is not None:
            label, style = _PERMISSION_MODE_LABELS.get(mode, (f"{mode} mode", "class:status-label"))
            mode_field = (style, label)

        cost = self._format_cost_segment(summary)
        cost_field = ("class:status-label", cost) if cost else None

        columns = self._terminal_columns() if columns is None else columns
        branch = self._vcs_branch(os.getcwd())
        cwd = logical_cwd()

        def build(model_len, cwd_len, with_branch, with_mode, with_cost, with_cache):
            fields: list[tuple[str, str]] = [
                ("class:status-value", self._truncate(display_model, model_len)),
            ]
            if cwd_len:
                location = self._compact_cwd(cwd, cwd_len)
                if with_branch and branch:
                    location = f"{location} ({branch})"
                fields.append(("class:status-value", location))
            if context_field is not None:
                fields.append(context_field)
            if with_cache and cache_field is not None:
                fields.append(cache_field)
            if with_mode and mode_field is not None:
                fields.append(mode_field)
            if with_cost and cost_field is not None:
                fields.append(cost_field)
            return self._compose(fields)

        # (model width, cwd width, branch, mode, cost, cache), widest first:
        # cost goes first, then the cache hit rate, then the rest in order.
        layouts = (
            (32, 48, True, True, True, True),
            (28, 32, True, True, False, True),
            (28, 32, True, True, False, False),
            (24, 24, True, True, False, False),
            (20, 20, False, True, False, False),
            (18, 16, False, False, False, False),
            (14, 12, False, False, False, False),
            (14, 0, False, False, False, False),
        )
        fragments: list[tuple[str, str]] = []
        for layout in layouts:
            fragments = build(*layout)
            if self._fragments_width(fragments) <= columns:
                break
        rendered_len = self._fragments_width(fragments)

        def append_if_fits(extra: tuple[str, str]) -> None:
            nonlocal rendered_len
            addition = [("class:status-separator", _SEPARATOR), extra]
            width = self._fragments_width(addition)
            if rendered_len + width <= columns:
                fragments.extend(addition)
                rendered_len += width

        # PR review status (populated by the background poller).
        if self.pr_poller is not None:
            pr_status = self.pr_poller.get_status()
            if pr_status is not None:
                style = _PR_STATE_STYLES.get(pr_status.review_state, "class:status-value")
                label = _PR_STATE_LABELS.get(pr_status.review_state, pr_status.review_state)
                append_if_fits((style, f"PR #{pr_status.number} {label}"))

        # Absolute-threshold token warning (independent of context %). Only shown
        # on wider terminals and when no transient notice is already occupying
        # the line, and only if it fits within the remaining width.
        token_warning = self.absolute_token_warning(current_tokens)
        if token_warning and not self._notice and columns >= 100:
            append_if_fits(("class:status-context-critical", f"⚠ {token_warning}"))

        if self._notice:
            if self._notice.startswith("Voice error:"):
                notice = self._notice
            else:
                notice = self._truncate(
                    self._notice,
                    max(10, columns - rendered_len - len(_SEPARATOR)),
                )
            if notice:
                fragments.extend(
                    [("class:status-separator", _SEPARATOR), ("class:status-value", notice)]
                )

        return FormattedText(fragments)

    def update_session(self, session_id: str) -> None:
        """Update the session ID displayed in the status line."""
        with self._command_lock:
            if self._closed or (session_id == self.session_id and self._display_name is None):
                return
            self.session_id = session_id
            self._display_name = None  # Reset display name on session change
            self._invalidate_command_locked()
        self._notify_change()

    def update_display_name(self, display_name: str) -> None:
        """Update the display name (AI-generated title) for the status line."""
        with self._command_lock:
            if self._closed or display_name == self._display_name:
                return
            self._display_name = display_name
            self._invalidate_command_locked()
        self._notify_change()

    def set_notice(self, notice: Optional[str]) -> None:
        """Set a transient notice shown on the status line."""
        with self._command_lock:
            if self._closed or notice == self._notice:
                return
            self._notice = notice
        self._notify_change()
