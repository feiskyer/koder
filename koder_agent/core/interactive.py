"""Interactive prompt with slash command completion using prompt_toolkit."""

import asyncio
import os
import string
import time
from contextlib import contextmanager, suppress
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from prompt_toolkit import search as prompt_search
from prompt_toolkit.application import Application, get_app, get_app_session
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent, Completer, Completion, merge_completers
from prompt_toolkit.document import Document
from prompt_toolkit.filters import (
    Condition,
    control_is_searchable,
    is_searching,
    vi_insert_mode,
)
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import ConditionalContainer, HSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl, UIContent
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.layout.processors import AppendAutoSuggestion, BeforeInput
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import SearchToolbar

from ..config import get_config
from ..harness.buddy import build_prompt_toolkit_text, get_companion
from ..harness.config.service import RuntimeConfigService
from ..harness.voice.service import VoiceDictationController, should_start_voice_shortcut
from ..ui.copy import PRESS_CTRL_C_AGAIN
from ..utils.terminal_theme import get_adaptive_console, get_adaptive_prompt_style
from .keybindings import (
    EXIT_CONFIRM_SECONDS,
    DoublePressGate,
    KeybindingManager,
    should_recall_history,
)
from .vim_mode import VimModeManager
from .working_indicator import working_indicator

if TYPE_CHECKING:
    from ..ui.host import TerminalHost
    from ..ui.selection import RendererSelection
    from .file_index import ProjectFileIndex
    from .queued_input import QueuedInputManager
    from .usage_tracker import UsageTracker

console = get_adaptive_console()


@contextmanager
def _render_failures_exit(app: Application):
    """Turn a failed repaint into the application's own failure.

    prompt_toolkit's default loop handler prints the traceback and opens a
    nested "Press ENTER to continue..." prompt. A repaint that raised once
    raises on every frame, so the owner then fails while that nested prompt
    still holds raw mode and bracketed paste: the process exits with a broken
    terminal. Exiting the application instead runs its normal teardown, so
    the renderer failure reaches the owner as a concise error. Every other
    loop exception keeps prompt_toolkit's usual handling.
    """
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    redraw = Application._redraw.__code__

    def handle(event_loop, context) -> None:
        error = context.get("exception")
        frame = getattr(error, "__traceback__", None)
        while frame is not None and frame.tb_frame.f_code is not redraw:
            frame = frame.tb_next
        if frame is None:
            app._handle_exception(event_loop, context)
            return
        future = getattr(app, "future", None)
        if future is not None and not future.done():
            app.exit(exception=error)

    loop.set_exception_handler(handle)
    try:
        yield
    finally:
        loop.set_exception_handler(previous)


def get_model_name():
    # Model/provider resolution belongs to the actual use boundary, not editor
    # import. The wrapper also preserves the existing patchable public helper.
    from ..utils.client import get_model_name as resolve_model

    return resolve_model()


MIN_COMPLETION_MENU_COLUMNS = 50
MIN_COMPLETION_MENU_ROWS_WITH_STATUS = 12
MIN_COMPLETION_MENU_ROWS_NO_STATUS = 10
MAX_COMPLETION_MENU_VISIBLE_ROWS = 8
MAX_INPUT_VISIBLE_LINES = 30
SHIFT_ENTER_SEQUENCES = (
    "\x1b[27;2;13~",  # xterm modifyOtherKeys.
    "\x1b[13;2u",  # CSI-u / Kitty-style encoding.
)
MIN_STATUS_LINE_ROWS = 7
INPUT_FRAME_ROWS = 3
STATUS_LINE_HEIGHT = 1
BOTTOM_PADDING_ROWS = 1
COMPACT_BUDDY_HEIGHT = 1
VOICE_RECORDING_MESSAGE = "[voice] Recording... Press Space or Enter to stop."
VOICE_TRANSCRIBING_MESSAGE = "[voice] Transcribing..."
NEXT_PROMPT = "› "
# Continuation rows line up under the text after the prompt (P2-17).
CONTINUATION_PREFIX = " " * get_cwidth(NEXT_PROMPT)


# Pseudo-keys that are events, not user key presses.
_NON_KEYPRESS_KEYS = frozenset(
    {
        Keys.CPRResponse,
        Keys.Vt100MouseEvent,
        Keys.WindowsMouseEvent,
        Keys.BracketedPaste,
        Keys.SIGINT,
        Keys.Ignore,
        Keys.ScrollUp,
        Keys.ScrollDown,
    }
)
# Every key press that closes the `?` overlay. Printable characters are listed
# explicitly because specific bindings (vim navigation, space) outrank Any.
_OVERLAY_CLOSE_KEYS = (
    *(key for key in Keys if key not in _NON_KEYPRESS_KEYS),
    *(char for char in string.printable if char.isprintable()),
)


def composer_prompt_fragments(text: str) -> list[tuple[str, str]]:
    """Next composer prompt; ``!`` shell drafts color it (P2-18)."""
    from ..ui.theme import ptk_style

    if text.startswith("!"):
        return [(f"class:prompt-shell {ptk_style('warning')} bold".strip(), NEXT_PROMPT)]
    return [("", NEXT_PROMPT)]


def _reload_history_lines(buffer: Buffer) -> None:
    """Make a long-lived buffer browse the history it was just given.

    prompt_toolkit copies history into a buffer's working lines once per
    ``reset()``. The next composer keeps one Buffer for the whole session, so
    without this ↑ and Ctrl+R never see entries submitted after the first
    paint (D3). Text, cursor, selection and the visible suggestion survive.
    """
    document, selection, suggestion = buffer.document, buffer.selection_state, buffer.suggestion
    buffer.reset(document=document)
    buffer.selection_state = selection
    buffer.suggestion = suggestion
    with suppress(Exception):
        # Outside a running Application the next paint loads it instead.
        buffer.load_history_if_not_yet_loaded()


class _InputWindow(Window):
    """Wrapping input window that keeps boundary cursors on screen."""

    # Width of the continuation prefix drawn before every row except the
    # first row of the first logical line (0 = no prefix).
    continuation_width = 0

    @staticmethod
    def _wrapped_line_metrics(
        ui_content: UIContent,
        width: int,
        lineno: int,
        cursor_column: int | None = None,
        *,
        continuation_width: int = 0,
    ) -> tuple[int | None, int]:
        """Return an optional cursor row and rendered rows for one logical line."""
        cursor_row: int | None = None
        row = 0
        column = 0
        x = continuation_width if lineno > 0 else 0

        for style, text, *_ in ui_content.get_line(lineno):
            if "[ZeroWidthEscape]" in style:
                continue
            for char in text:
                char_width = get_cwidth(char)
                if x + char_width > width:
                    row += 1
                    x = continuation_width
                if cursor_column is not None and column == cursor_column:
                    cursor_row = row
                column += 1
                x += char_width

        return cursor_row, row + 1

    def _scroll_when_linewrapping(
        self,
        ui_content: UIContent,
        width: int,
        height: int,
    ) -> None:
        super()._scroll_when_linewrapping(ui_content, width, height)
        if width <= 0 or height <= 0:
            return

        # The first-row prompt comes from BeforeInput, so the transformed
        # content holds it; the only Window-level prefix allowed is the fixed
        # continuation indent, which the metrics below account for.
        if self.get_line_prefix is not None and not self.continuation_width:
            return

        cursor = ui_content.cursor_position
        metrics_cache: dict[int, tuple[int | None, int]] = {}

        def line_metrics(lineno: int) -> tuple[int | None, int]:
            if lineno not in metrics_cache:
                metrics_cache[lineno] = self._wrapped_line_metrics(
                    ui_content,
                    width,
                    lineno,
                    cursor.x if lineno == cursor.y else None,
                    continuation_width=self.continuation_width,
                )
            return metrics_cache[lineno]

        cursor_row, cursor_line_height = line_metrics(cursor.y)
        if cursor_row is None:
            return

        # prompt_toolkit 3.0.52 can under-scroll at an exact row boundary and
        # under-count rows containing wide characters. Clamp its offset using
        # the same character-by-character wrapping rule as Window._copy_body.
        if cursor_line_height > height - self.scroll_offsets.top:
            self.vertical_scroll = cursor.y
            minimum_scroll = max(0, cursor_row - height + 1)
            maximum_scroll = min(cursor_row, max(0, cursor_line_height - height))
            self.vertical_scroll_2 = min(
                max(self.vertical_scroll_2, minimum_scroll),
                maximum_scroll,
            )
            return

        self.vertical_scroll_2 = 0

        def line_height(lineno: int) -> int:
            return line_metrics(lineno)[1]

        used_height = 0
        previous_lineno = cursor.y
        minimum_vertical_scroll = cursor.y
        for lineno in range(cursor.y, -1, -1):
            used_height += line_height(lineno)
            if used_height > height - self.scroll_offsets.bottom:
                minimum_vertical_scroll = previous_lineno
                break
            previous_lineno = lineno
        else:
            minimum_vertical_scroll = 0

        used_height = 0
        previous_lineno = cursor.y
        maximum_vertical_scroll = cursor.y
        for lineno in range(cursor.y - 1, -1, -1):
            used_height += line_height(lineno)
            if used_height > self.scroll_offsets.top:
                maximum_vertical_scroll = previous_lineno
                break
            previous_lineno = lineno
        else:
            maximum_vertical_scroll = previous_lineno

        used_height = 0
        previous_lineno = ui_content.line_count - 1
        topmost_visible = previous_lineno
        for lineno in range(ui_content.line_count - 1, -1, -1):
            used_height += line_height(lineno)
            if used_height > height:
                topmost_visible = previous_lineno
                break
            previous_lineno = lineno
        else:
            topmost_visible = previous_lineno

        self.vertical_scroll = max(
            self.vertical_scroll,
            min(topmost_visible, minimum_vertical_scroll),
        )
        self.vertical_scroll = min(self.vertical_scroll, maximum_vertical_scroll)
        if not self.allow_scroll_beyond_bottom():
            self.vertical_scroll = min(self.vertical_scroll, topmost_visible)
        self.vertical_scroll = max(0, self.vertical_scroll)


def _create_input_window(buffer_control: BufferControl, *, continuation_prefix: str = "") -> Window:
    """Create the wrapping prompt input window with a bounded visible height.

    ``continuation_prefix`` indents every row after the prompt row: later
    logical lines and soft-wrapped rows alike.
    """
    get_line_prefix = None
    if continuation_prefix:
        indent = [("class:prompt-continuation", continuation_prefix)]

        def get_line_prefix(lineno: int, wrap_count: int):
            return [] if lineno == 0 and wrap_count == 0 else indent

    window = _InputWindow(
        content=buffer_control,
        height=Dimension(min=1, max=MAX_INPUT_VISIBLE_LINES),
        wrap_lines=True,
        dont_extend_height=True,
        get_line_prefix=get_line_prefix,
    )
    window.continuation_width = get_cwidth(continuation_prefix)
    return window


def _register_shift_enter_sequences() -> bool:
    """Map distinguishable Shift+Enter encodings to the newline key action.

    ``prompt_toolkit`` currently normalizes xterm's modified Enter sequence to
    plain Enter and does not recognize the CSI-u form. Its sequence table and
    prefix cache are internal APIs, so this compatibility hook must fail open:
    Ctrl+J and Alt+Enter continue working even if those internals change.
    """
    try:
        from prompt_toolkit.input import ansi_escape_sequences, vt100_parser
        from prompt_toolkit.keys import Keys

        sequence_table = ansi_escape_sequences.ANSI_SEQUENCES
        prefix_cache = vt100_parser._IS_PREFIX_OF_LONGER_MATCH_CACHE
        if not hasattr(sequence_table, "update") or not hasattr(prefix_cache, "clear"):
            return False

        missing = object()
        originals = {
            sequence: sequence_table.get(sequence, missing) for sequence in SHIFT_ENTER_SEQUENCES
        }
        replacement = Keys.ControlJ
        try:
            sequence_table.update({sequence: replacement for sequence in SHIFT_ENTER_SEQUENCES})
            prefix_cache.clear()
        except Exception:
            try:
                for sequence, original in originals.items():
                    if original is missing:
                        sequence_table.pop(sequence, None)
                    else:
                        sequence_table[sequence] = original
            except Exception:
                pass
            return False
        return True
    except Exception:
        return False


def _should_show_status_line(*, rows: int) -> bool:
    """Return True when there is enough vertical space for the status line."""
    return rows >= MIN_STATUS_LINE_ROWS


def _should_show_bottom_padding(*, rows: int) -> bool:
    """Return True when there is enough room to keep the prompt off the terminal edge."""
    return rows >= INPUT_FRAME_ROWS + BOTTOM_PADDING_ROWS + 1


def _should_show_completion_menu(*, columns: int, rows: int, has_status_line: bool) -> bool:
    """Return True when there is enough space to render the completion popup.

    The menu is hidden in small terminals so prompt_toolkit can keep the input
    responsive instead of falling back to its built-in "Window too small..."
    placeholder window.
    """
    min_rows = (
        MIN_COMPLETION_MENU_ROWS_WITH_STATUS
        if has_status_line
        else MIN_COMPLETION_MENU_ROWS_NO_STATUS
    )
    return columns >= MIN_COMPLETION_MENU_COLUMNS and rows >= min_rows


def _get_completion_menu_max_rows(
    *,
    rows: int,
    has_status_line: bool,
    input_rows: int = INPUT_FRAME_ROWS,
    bottom_padding_rows: int = BOTTOM_PADDING_ROWS,
) -> int:
    """Return the rows left for completions after fixed UI chrome."""
    reserved_rows = (
        input_rows + (STATUS_LINE_HEIGHT if has_status_line else 0) + bottom_padding_rows
    )
    return min(MAX_COMPLETION_MENU_VISIBLE_ROWS, max(0, rows - reserved_rows))


def _get_completion_menu_height(
    *,
    completion_count: int,
    max_available_height: int,
    max_visible_rows: int,
) -> Dimension:
    """Clamp completion height to the actual rows that remain on screen."""
    if completion_count <= 0 or max_available_height <= 0 or max_visible_rows <= 0:
        return Dimension.exact(0)

    height = min(completion_count, max_available_height, max_visible_rows)
    return Dimension.exact(height)


def _voice_prompt_text(status: str, detail: Optional[str] = None) -> str:
    """Return the prompt-buffer text for a voice status."""
    if status == "recording":
        return VOICE_RECORDING_MESSAGE
    if status == "transcribing":
        return VOICE_TRANSCRIBING_MESSAGE
    if status == "cancelled":
        return "Voice cancelled."
    if status == "no_text":
        return "Voice transcription returned no text."
    if status == "error":
        return f"Voice error: {detail or 'Unknown error'}"
    if status == "result":
        return detail or ""
    return detail or ""


def _accept_current_auto_suggestion(buffer: Buffer) -> bool:
    """Accept the visible auto-suggest text, including dynamically rendered suggestions."""

    if not buffer.document.is_cursor_at_the_end:
        return False

    suggestion = buffer.suggestion
    if suggestion is None:
        auto_suggest = getattr(buffer, "auto_suggest", None)
        if auto_suggest is not None:
            suggestion = auto_suggest.get_suggestion(buffer, buffer.document)

    if suggestion is None or not suggestion.text:
        return False

    auto_suggest = getattr(buffer, "auto_suggest", None)
    buffer.auto_suggest = None
    try:
        buffer.insert_text(suggestion.text)
    finally:
        buffer.auto_suggest = auto_suggest
    buffer.suggestion = None
    return True


class DynamicCompletionsMenu(CompletionsMenu):
    """CompletionsMenu that adjusts height based on available completions."""

    def __init__(
        self,
        scroll_offset: int = 1,
        extra_filter: Condition | None = None,
        max_visible_rows_getter: Callable[[], int] | None = None,
    ):
        super().__init__(
            max_height=1,
            scroll_offset=scroll_offset,
            extra_filter=extra_filter if extra_filter is not None else True,
        )
        self.max_visible_rows_getter = max_visible_rows_getter or (lambda: 0)

    def _get_completions(self, app):
        """Get current completions from the buffer."""
        buffer = app.current_buffer
        if buffer.complete_state:
            return buffer.complete_state.completions
        return []

    def preferred_height(self, width, max_available_height):
        """Calculate preferred height based on number of completions."""
        from prompt_toolkit.application import get_app

        try:
            app = get_app()
            completions = self._get_completions(app)
            return _get_completion_menu_height(
                completion_count=len(completions),
                max_available_height=max_available_height,
                max_visible_rows=self.max_visible_rows_getter(),
            )
        except Exception:
            # Fallback to no height if there's any error
            return Dimension.exact(0)


class SlashCommandCompleter(Completer):
    """Custom completer for slash commands with descriptions."""

    # Slash commands never run mid-turn: they queue and run when it ends.
    RUNNING_HINT = "runs after this turn · "

    def __init__(
        self,
        commands: Dict[str, str],
        usage_tracker=None,
        turn_running: Callable[[], bool] | None = None,
    ):
        """Initialize with command name -> description mapping."""
        self.commands = commands
        self._usage_tracker = usage_tracker
        self._turn_running = turn_running

    def get_completions(self, document: Document, complete_event: CompleteEvent):
        """Generate completions for slash commands."""
        from koder_agent.harness.commands.next_view import menu_display

        text = document.text_before_cursor

        # Only show completions if we're at the start and typing a slash
        if text == "/" or (text.startswith("/") and " " not in text):
            # Remove the leading slash for matching
            search_text = text[1:] if text.startswith("/") else text

            items = list(self.commands.items())
            hint = ""
            if self._turn_running is not None and self._turn_running():
                hint = self.RUNNING_HINT

            # Sort by recent usage when query is empty (just "/")
            if not search_text and self._usage_tracker is not None:
                items = self._usage_tracker.sort_commands(items)

            for command, description in items:
                if command.startswith(search_text):
                    if command == search_text:
                        continue
                    yield Completion(
                        text=command,
                        start_position=-len(search_text),
                        # Typed prefix in bold (§11.1 `/` menu).
                        display=menu_display(command, search_text),
                        display_meta=f"{hint}{description}" if hint else description,
                    )


class InteractivePrompt:
    """Enhanced prompt with slash command support and status line."""

    def __init__(
        self,
        commands: Dict[str, str],
        usage_tracker: Optional["UsageTracker"] = None,
        session_id: str = "",
        file_index: Optional["ProjectFileIndex"] = None,
        agents: Optional[list[tuple[str, str]]] = None,
        config_service: RuntimeConfigService | None = None,
    ):
        """
        Initialize with available slash commands and optional status line.

        Args:
            commands: Dict of command name -> description
            usage_tracker: Optional UsageTracker for token/cost display
            session_id: Current session identifier
            file_index: Optional ProjectFileIndex for @file autocomplete
            agents: Optional list of (agent_name, description) for @agent autocomplete
        """
        self.commands = commands

        self.session_id = session_id
        self._terminal_host: "TerminalHost | None" = None
        self._renderer_selection: "RendererSelection | None" = None
        self._terminal_lock = asyncio.Lock()
        self._terminal_closing = False
        self._terminal_close_task: asyncio.Task | None = None
        self._session_drafts: dict[str, Any] = {}

        # Skill usage tracker for recently-used sorting
        from .skill_usage import SkillUsageTracker

        self.usage_tracker_skills = SkillUsageTracker()

        slash_completer = SlashCommandCompleter(
            commands,
            usage_tracker=self.usage_tracker_skills,
            turn_running=self._turn_running,
        )
        self.slash_completer = slash_completer

        self.at_completer = None
        completers: list[Completer] = [slash_completer]
        if file_index is not None:
            from .at_completer import AtMentionCompleter

            self.at_completer = AtMentionCompleter(
                file_index=file_index,
                agent_names=agents,
            )
            completers.append(self.at_completer)

        # Shell completer for ! prefix
        from .shell_completer import ShellCompleter

        completers.append(ShellCompleter(history_getter=lambda: self.history.get_strings()))

        self.completer = merge_completers(completers)

        # Ghost text (auto-suggest)
        from .auto_suggest import KoderAutoSuggest

        self.auto_suggest = KoderAutoSuggest(commands=commands)
        self._next_input_text = ""
        self._config_service = config_service or RuntimeConfigService()
        self._voice_controller = VoiceDictationController(
            config_getter=self._config_service.load,
            model_provider_getter=lambda: (
                (get_config().model.provider or "").strip().lower()
                or get_model_name().replace("litellm/", "").split("/", 1)[0]
            ),
        )
        self._last_space_pressed_at: Optional[float] = None
        self.history = InMemoryHistory()
        # Large pastes shown as placeholders in the next composer (P2-16).
        from ..ui.paste import PasteStore

        self._paste_store = PasteStore()
        self.shortcuts_open = False
        # Status line (optional)
        self.status_line = None
        if usage_tracker is not None:
            from .status_line import StatusLine

            self.status_line = StatusLine(
                usage_tracker=usage_tracker,
                session_id=session_id,
            )

        # Vim mode manager
        koder_dir = Path.home() / ".koder"
        self.vim_mode_manager = VimModeManager(state_path=koder_dir / "vim_state.json")
        self.vim_mode_manager.load()

        # Keybinding manager
        self.keybinding_manager = KeybindingManager(config_path=koder_dir / "keybindings.json")

        # Response completion tracking for notifications
        self._last_response_start_time: Optional[float] = None

    def _turn_running(self) -> bool:
        """True while the next renderer is running (or cancelling) a turn."""
        host = self._terminal_host
        if host is None:
            return False
        from ..ui.contracts import InputMode

        return host.state.mode is not InputMode.IDLE

    def _apply_keybinding_overrides(
        self,
        kb: KeyBindings,
        *,
        host: "TerminalHost",
        submit_to_host: "Callable[[Application], None]",
    ) -> None:
        """Apply user-configured keybinding overrides on top of defaults.

        ``submit_to_host`` is the next composer's own submit path; a custom
        submit key must use it so paste placeholders expand exactly as Enter.
        """
        from .keybindings import DEFAULT_KEYBINDINGS

        all_bindings = self.keybinding_manager.get_all_bindings()

        for action, key in all_bindings.items():
            if key is None:
                continue  # Null unbind - skip (can't easily remove existing bindings)
            default = DEFAULT_KEYBINDINGS.get(action)
            if key == default:
                continue  # No override needed

            # Add override binding for commonly customized actions
            if action == "submit":

                @kb.add(*key.split(), filter=~is_searching)
                def _submit_override(event):
                    buf = event.app.current_buffer
                    if buf.text.strip():
                        submit_to_host(event.app)

            elif action == "cancel":

                @kb.add(*key.split())
                def _cancel_override(event):
                    host.request_exit()

            elif action == "exit":

                @kb.add(*key.split())
                def _exit_override(event):
                    event.app.current_buffer.text = ""

    def mark_response_start(self) -> None:
        """Mark the start of an agent response for timing notifications."""
        self._last_response_start_time = time.monotonic()

    def mark_response_complete(self) -> None:
        """Mark response completion and notify if long-running."""
        # Send notification for long operations
        if self._last_response_start_time is not None:
            elapsed = time.monotonic() - self._last_response_start_time
            if elapsed > 30:  # Over 30 seconds
                from .notifications import notify

                notify("Koder", "Task completed")
            self._last_response_start_time = None

    async def refresh_prompt_suggestion(
        self,
        user_input: str,
        assistant_output: str,
        *,
        result_kind: str = "assistant",
    ) -> str | None:
        """Generate the next empty-prompt ghost suggestion after a completed turn."""

        from ..harness.prompt_suggestion import (
            PromptSuggestionEngine,
            prompt_suggestions_enabled,
        )

        if result_kind not in {"assistant", "shell"} or not prompt_suggestions_enabled():
            self.auto_suggest.clear_speculative_suggestion()
            self._refresh_live_suggestion()
            return None

        history = list(self.history.get_strings())
        engine = PromptSuggestionEngine(history)
        suggestion = await asyncio.to_thread(
            engine.suggest_next_prompt,
            user_input,
            assistant_output,
            result_kind=result_kind,
        )
        if suggestion:
            self.auto_suggest.set_speculative_suggestion(suggestion)
        else:
            self.auto_suggest.clear_speculative_suggestion()
        self._refresh_live_suggestion()
        return suggestion

    def _refresh_live_suggestion(self) -> None:
        host = self._terminal_host
        if host is not None and host.buffer is not None and not host.closed:
            host.buffer.suggestion = self.auto_suggest.get_suggestion(
                host.buffer, host.buffer.document
            )
            host.invalidate()

    async def get_input(self) -> str:
        """Read the next submission from the mounted terminal host."""
        host = await self.start_terminal()
        return await host.get_input()

    def configure_renderer(self, selection: "RendererSelection") -> None:
        self._renderer_selection = selection

    async def start_terminal(
        self, queue_manager: "QueuedInputManager | None" = None
    ) -> "TerminalHost":
        from ..ui.host import TerminalHost
        from ..ui.selection import resolve_renderer

        async with self._terminal_lock:
            if self._terminal_closing:
                raise EOFError("Terminal owner is closing")
            host = self._terminal_host
            banked_count = 0
            if host is not None and (
                host.state.owner.session_id != (self.session_id or "local")
                or (
                    queue_manager is not None
                    and getattr(host, "queue_manager", None) is not queue_manager
                )
            ):
                snapshot = getattr(host, "save_drafts_for_rotation", None)
                if callable(snapshot) and not host.closed:
                    banked = snapshot()
                    self._session_drafts[host.state.owner.session_id] = banked
                    # Queued work stays with the session it was typed in.
                    banked_count = getattr(banked, "queued_count", 0)
                await host.aclose()
                host = None
                self._terminal_host = None
            if host is None:
                host = TerminalHost(
                    self,
                    session_id=self.session_id,
                    selection=self._renderer_selection or resolve_renderer(),
                    queue_manager=queue_manager,
                )
                self._terminal_host = host
                saved = self._session_drafts.pop(self.session_id or "local", None)
                if saved is not None:
                    host.restore_drafts(saved)
                if banked_count:
                    from ..ui.host import banked_queue_notice

                    host.post_notice(banked_queue_notice(banked_count))
            await host.start()
            return host

    async def show_result(self, text: str, *, kind: str) -> None:
        from ..ui.adapters import SectionContent
        from ..ui.contracts import SectionKind

        if self._terminal_host is not None:
            self._terminal_host.add_output(
                SectionContent(SectionKind(kind), text), kind=SectionKind(kind), text=text
            )
            await self._terminal_host.flush()

    async def aclose(self) -> None:
        from ..utils.async_tasks import await_owned_task

        self._terminal_closing = True
        if self._terminal_close_task is None:
            self._terminal_close_task = asyncio.create_task(self._close_terminal())
        await await_owned_task(self._terminal_close_task)

    async def _close_terminal(self) -> None:
        async with self._terminal_lock:
            host = self._terminal_host
            if host is not None:
                await host.aclose()
            if self.status_line is not None:
                close = getattr(self.status_line, "aclose", None)
                if close is not None:
                    await close()

    async def _run_input_app(
        self,
        *,
        queue_manager: "QueuedInputManager",
        stop_event: asyncio.Event,
        stream_output: Any,
        host: "TerminalHost",
    ) -> str | None:
        """Run the host-owned composer application until the host stops it."""
        _register_shift_enter_sequences()
        voice_message_visible = False
        initial_text = self._next_input_text
        self._next_input_text = ""

        # Create buffer
        buffer = Buffer(
            completer=host.completer,
            complete_while_typing=True,
            read_only=Condition(lambda: self._voice_controller.is_busy or not host.accepting),
            auto_suggest=self.auto_suggest,
            history=self.history,
            document=(
                host.initial_document
                if host.initial_document is not None
                else Document(initial_text, cursor_position=len(initial_text))
            ),
        )
        if host.initial_document is not None:
            # Buffer(document=...) restores text/cursor, but PTK resets the
            # selection separately. Preserve its type as well as its anchor.
            buffer.selection_state = copy(host.initial_document.selection)
        initial_suggestion = self.auto_suggest.get_suggestion(buffer, buffer.document)
        if initial_suggestion is not None:
            buffer.suggestion = initial_suggestion

        paste_store = self._paste_store
        recall: dict[str, str | None] = {"text": None}
        exit_gate = DoublePressGate(EXIT_CONFIRM_SECONDS)

        def composer_idle() -> bool:
            """Main composer focused with no interaction, details or search."""
            return (
                host.state.interaction is None
                and not host.state.details_open
                and not host.interaction_details_open
                and get_app().current_buffer is buffer
            )

        def submit_to_host(app: Application) -> None:
            current = app.current_buffer
            folded = buffer.document
            expanded = paste_store.expand(folded.text) if current is buffer else folded.text
            if expanded != folded.text:
                # The placeholder is presentation only: submit the exact paste.
                buffer.set_document(Document(expanded, len(expanded)), bypass_readonly=True)
            history_size = len(self.history.get_strings())
            host.submit(current)
            if expanded != folded.text and buffer.text == expanded:
                buffer.set_document(folded, bypass_readonly=True)  # not accepted
            if len(self.history.get_strings()) != history_size:
                recall["text"] = None
                _reload_history_lines(buffer)

        def submit_buffer(app: Application) -> None:
            """Record and submit the current prompt buffer."""
            nonlocal voice_message_visible
            submit_to_host(app)
            voice_message_visible = False

        def accepted_search_match() -> None:
            """An accepted match reads like a recalled entry, cursor at end."""
            buffer.cursor_position = len(buffer.text)
            recall["text"] = buffer.text

        def submit_search_match(app: Application) -> None:
            """Accept the active history-search match.

            This only fills the composer, so the match can be reviewed or
            edited before sending (§11.4).
            """
            prompt_search.accept_search()
            accepted_search_match()

        def submit_search_buffer(_search_buffer: Buffer) -> bool:
            """Submit the active history-search match from the search buffer."""
            submit_search_match(get_app())
            return False

        search_key_bindings = KeyBindings()

        @search_key_bindings.add("enter", eager=True)
        @search_key_bindings.add("c-m", eager=True)
        @search_key_bindings.add("c-j", eager=True)
        def submit_search_key(event):
            submit_search_match(event.app)

        # Key bindings are attached both to the input control and the app so
        # prompt-editing keys can override BufferControl defaults.
        kb = KeyBindings()
        self._apply_keybinding_overrides(kb, host=host, submit_to_host=submit_to_host)

        # Inside an approval/question, Esc answers the interaction at once,
        # even in vim insert mode (no detour to normal mode).
        @kb.add(
            "escape",
            filter=~is_searching & Condition(lambda: host.state.interaction is not None),
        )
        def cancel_interaction(event):
            host.request_cancel()

        # Non-eager so escape-prefixed sequences (arrow keys, Alt+Enter) keep
        # working; excluded in vi insert mode so ESC still exits to normal mode
        # first (press ESC again to cancel).
        @kb.add("escape", filter=~is_searching & ~vi_insert_mode)
        def cancel_streaming_turn(event):
            if event.app.current_buffer.complete_state:
                event.app.current_buffer.cancel_completion()
                return
            # Esc interrupts AND sends pending steer messages (§13.1, D1);
            # Ctrl+C interrupts and keeps them.
            host.request_cancel(send_steer=True)

        # Create buffer control with the composer prompt and ghost text
        search_toolbar = SearchToolbar(search_buffer=Buffer(accept_handler=submit_search_buffer))
        search_toolbar.control.key_bindings = search_key_bindings
        buffer_control = BufferControl(
            buffer=buffer,
            search_buffer_control=search_toolbar.control,
            key_bindings=kb,
            input_processors=[
                BeforeInput(lambda: composer_prompt_fragments(buffer.text)),
                AppendAutoSuggestion(),
            ],
            preview_search=True,
        )

        # Create input window with dynamic height
        input_window = _create_input_window(buffer_control, continuation_prefix=CONTINUATION_PREFIX)

        response_buffer = Buffer()
        answer_escape_kb = KeyBindings()

        @answer_escape_kb.add("escape", eager=True)
        def cancel_answer(event):
            # A pending answer is cancelled at once, also in vi insert mode,
            # instead of first switching the field to normal mode.
            host.request_cancel()

        response_control = BufferControl(
            buffer=response_buffer,
            key_bindings=merge_key_bindings([kb, answer_escape_kb]),
            input_processors=[BeforeInput("answer › ")],
        )
        response_window = _create_input_window(response_control)

        def _buddy_visible() -> bool:
            config = host.chrome_config
            return get_companion(config) is not None and not config.harness.companion_muted

        def _input_reserved_rows() -> int:
            return min(MAX_INPUT_VISIBLE_LINES, max(1, buffer.document.line_count))

        def _bottom_padding_rows() -> int:
            return (
                BOTTOM_PADDING_ROWS
                if _should_show_bottom_padding(rows=_get_terminal_size()[1])
                else 0
            )

        buddy_compact_window = Window(
            content=FormattedTextControl(
                lambda: build_prompt_toolkit_text(
                    host.chrome_config,
                    columns=_get_terminal_size()[0],
                    show_reaction=True,
                )
            ),
            height=Dimension.exact(COMPACT_BUDDY_HEIGHT),
            dont_extend_height=True,
        )

        def _queued_lines_text():
            lines = queue_manager.visible_lines()
            fragments = []
            for index, line in enumerate(lines):
                suffix = "\n" if index < len(lines) - 1 else ""
                fragments.append(("class:queued-input", f"{line}{suffix}"))
            return fragments

        queued_lines_window = Window(
            content=FormattedTextControl(_queued_lines_text),
            dont_extend_height=True,
        )

        def _approval_prompt_text():
            interaction = host.state.interaction
            if interaction is None:
                return []
            if host.option_prompt is not None:
                return host.option_fragments()
            from ..ui.segments import sanitize_text

            return [("class:approval-prompt", sanitize_text(interaction.prompt.lstrip("\n")))]

        from ..ui.panels.approvals import option_key_bindings

        # One control shows either the plain request text or, for structured
        # requests, the focusable option list (§11.3).
        approval_prompt_control = FormattedTextControl(
            _approval_prompt_text,
            focusable=Condition(lambda: host.option_prompt is not None),
            key_bindings=option_key_bindings(host),
            show_cursor=False,
        )
        approval_prompt_window = Window(
            content=approval_prompt_control,
            height=lambda: (
                Dimension.exact(host.option_block_height())
                if host.option_prompt is not None
                else Dimension(max=8)
            ),
            dont_extend_height=True,
            wrap_lines=True,
        )

        def _notice_line_text():
            if host.notice:
                from ..ui.segments import sanitize_text

                return [("class:tip-line", sanitize_text(host.notice))]
            if host.presentation_degraded:
                return [
                    (
                        "class:tip-line",
                        "Display fallback: literal content · execution outcome unchanged",
                    )
                ]
            return []

        notice_line_window = Window(
            content=FormattedTextControl(_notice_line_text),
            height=Dimension.exact(1),
            wrap_lines=False,
            dont_extend_height=True,
        )

        def _working_line_text():
            if not working_indicator.is_active:
                return []
            # Names Esc's interrupt-and-send when steer is pending (D1).
            head, detail = working_indicator.status_parts(esc_label=host.interrupt_hint())
            return [
                ("class:working-indicator", f"{head} "),
                ("class:working-indicator-detail", detail),
            ]

        working_line_window = Window(
            content=FormattedTextControl(_working_line_text),
            height=Dimension.exact(1),
            wrap_lines=False,
            dont_extend_height=True,
        )

        def _stream_output_scroll(window: Window) -> int:
            visible_height = 1
            if window.render_info is not None:
                visible_height = max(1, window.render_info.window_height)
            return host.scroll_position(visible_height)

        stream_control = FormattedTextControl(
            stream_output.visible_fragments,
            show_cursor=False,
            get_cursor_position=stream_output.cursor_position,
            focusable=True,
        )
        stream_output_window = Window(
            content=stream_control,
            height=lambda: Dimension(min=1, max=host.live_height(), preferred=host.live_height()),
            wrap_lines=False,
            get_vertical_scroll=_stream_output_scroll,
            always_hide_cursor=True,
        )

        @kb.add("right", eager=True)
        @kb.add("escape", "[", "C", eager=True)
        @kb.add("escape", "O", "C", eager=True)
        def accept_suggestion(event):
            """Accept ghost text suggestion with Right arrow."""
            b = event.app.current_buffer
            if not _accept_current_auto_suggestion(b):
                # Default right-arrow behaviour: move cursor
                b.cursor_right()

        @kb.add("c-r", filter=control_is_searchable & ~is_searching, eager=True)
        def start_history_search(event):
            """Enter reverse incremental history search."""
            prompt_search.start_search(direction=prompt_search.SearchDirection.BACKWARD)

        @kb.add("c-r", filter=is_searching, eager=True)
        @kb.add("up", filter=is_searching, eager=True)
        def continue_history_search_backward(event):
            """Cycle backward through reverse-search matches."""
            prompt_search.do_incremental_search(
                prompt_search.SearchDirection.BACKWARD,
                count=event.arg,
            )

        @kb.add("down", filter=is_searching, eager=True)
        def continue_history_search_forward(event):
            """Cycle forward through reverse-search matches."""
            prompt_search.do_incremental_search(
                prompt_search.SearchDirection.FORWARD,
                count=event.arg,
            )

        @kb.add("enter", filter=is_searching, eager=True)
        @kb.add("c-m", filter=is_searching, eager=True)
        @kb.add("c-j", filter=is_searching, eager=True)
        def accept_history_search_and_submit(event):
            """Accept the current search match into the composer."""
            submit_search_match(event.app)

        @kb.add("tab", filter=is_searching, eager=True)
        @kb.add("escape", filter=is_searching, eager=True)
        def accept_history_search(event):
            """Tab accepts the current search match and continues editing.

            Esc cancels instead and restores the original draft.
            """
            if event.key_sequence[0].key == Keys.Escape:
                prompt_search.stop_search()
                return
            prompt_search.accept_search()
            accepted_search_match()

        @kb.add("c-c", filter=is_searching, eager=True)
        def cancel_history_search(event):
            """Abort reverse-search and restore the original input."""
            prompt_search.stop_search()

        @kb.add("enter", eager=True)
        def accept_input(event):
            if host.state.interaction is not None or host.state.details_open:
                host.submit(event.app.current_buffer)
                return
            if self._voice_controller.is_recording:
                event.app.create_background_task(stop_voice(event.app))
                return
            if self._voice_controller.is_busy:
                return
            if voice_message_visible:
                _set_buffer_text(event.app, "", from_voice=False)
                return
            b = event.app.current_buffer
            if b.complete_state and b.document.text_before_cursor.startswith("/"):
                slash_text = b.document.text_before_cursor[1:]
                if slash_text and slash_text not in self.commands:
                    completion = getattr(b.complete_state, "current_completion", None)
                    if completion is None and b.complete_state.completions:
                        completion = b.complete_state.completions[0]
                    if completion is not None:
                        b.apply_completion(completion)
            submit_buffer(event.app)

        @kb.add("c-j")  # For Ctrl+Enter in many terminals
        @kb.add("escape", "enter")  # For Alt+Enter as a more compatible option
        def insert_newline(event):
            # Insert a newline for multi-line input
            event.app.current_buffer.insert_text("\n")

        notice_before_exit_prompt = {"text": ""}

        def disarm_exit_notice() -> None:
            exit_gate.reset()
            if host.notice == PRESS_CTRL_C_AGAIN:
                host.notice = notice_before_exit_prompt["text"]
                host.invalidate()

        def clear_draft_to_history() -> None:
            """Ctrl+C on a draft: keep it recallable with ↑, then clear."""
            text = paste_store.expand(buffer.text)
            if text.strip():
                self.history.append_string(text)
            buffer.set_document(Document(""), bypass_readonly=True)
            recall["text"] = None
            _reload_history_lines(buffer)
            host.restore_vi_insert_for_empty_draft()

        @kb.add("c-c")
        def cancel_input(event):
            """Ctrl+C ladder (§11.4): popup → running turn → draft → exit."""
            nonlocal voice_message_visible
            current = event.app.current_buffer
            if (
                host.state.interaction is not None
                or host.state.details_open
                or host.interaction_details_open
            ):
                # A foreground child's approval: deny and interrupt its parent.
                host.request_cancel(interrupt_owner=True)
                return
            if self._voice_controller.is_busy:
                self._voice_controller.cancel()
                host.cancel_voice()
                return
            if current.complete_state is not None and current.complete_state.completions:
                current.cancel_completion()
                return
            if host.initialization_failed:
                # Nothing can run in this session; the notice offers exit.
                host.request_exit()
                return
            if host.request_cancel():
                exit_gate.reset()
                return
            if buffer.text:
                disarm_exit_notice()
                clear_draft_to_history()
                voice_message_visible = False
                return
            if exit_gate.press():
                host.request_exit()
                return
            if host.notice != PRESS_CTRL_C_AGAIN:
                notice_before_exit_prompt["text"] = host.notice
            host.notice = PRESS_CTRL_C_AGAIN
            host.invalidate()
            asyncio.get_running_loop().call_later(EXIT_CONFIRM_SECONDS, disarm_exit_notice)

        def delete_forward(b: Buffer) -> None:
            """Delete the character, or whole paste placeholder, after the cursor."""
            span = paste_store.token_starting_at(b.text, b.cursor_position) if b is buffer else None
            if span is not None:
                b.cursor_position = span[0]
                b.delete(span[1] - span[0])
            else:
                b.delete()

        @kb.add("c-d")
        def clear_input(event):
            nonlocal voice_message_visible
            current = event.app.current_buffer
            if host.state.interaction is not None and not current.text:
                host.request_cancel()
                return
            if current is buffer:
                # EOF on an empty draft; otherwise delete forward (§11.4).
                if not buffer.text:
                    host.request_exit()
                else:
                    delete_forward(buffer)
                voice_message_visible = False
                return
            if host.state.details_open or host.interaction_details_open:
                return
            # Clear the input content
            current.text = ""
            voice_message_visible = False

        @kb.add("up", filter=~is_searching & Condition(composer_idle))
        def history_up(event):
            """↑: completion, else history per the Codex rule, else cursor up."""
            b = event.current_buffer
            if b.complete_state:
                b.complete_previous(count=event.arg)
                return
            document = b.document
            if should_recall_history(
                b.text,
                cursor_row=document.cursor_position_row,
                line_count=document.line_count,
                recalled=recall["text"],
                direction="up",
            ):
                b.history_backward(count=event.arg)
                if b.text:
                    recall["text"] = b.text
            else:
                b.cursor_up(count=event.arg)

        @kb.add("down", filter=~is_searching & Condition(composer_idle))
        def history_down(event):
            """↓: completion, else newer history per the Codex rule, else cursor down."""
            b = event.current_buffer
            if b.complete_state:
                b.complete_next(count=event.arg)
                return
            document = b.document
            if recall["text"] is not None and should_recall_history(
                b.text,
                cursor_row=document.cursor_position_row,
                line_count=document.line_count,
                recalled=recall["text"],
                direction="down",
            ):
                b.history_forward(count=event.arg)
                recall["text"] = b.text or None
            else:
                b.cursor_down(count=event.arg)

        @kb.add(Keys.BracketedPaste, filter=Condition(composer_idle))
        def paste_into_composer(event):
            """Fold a large paste into one placeholder; small pastes insert as-is."""
            from ..ui.paste import normalize_paste, should_fold

            data = normalize_paste(event.data)
            event.current_buffer.insert_text(paste_store.fold(data) if should_fold(data) else data)

        @kb.add(
            "?",
            filter=Condition(
                lambda: composer_idle() and not buffer.text and not self._voice_controller.is_busy
            ),
        )
        def open_shortcuts(event):
            self.shortcuts_open = True
            host.invalidate()

        @kb.add(" ")
        def handle_space(event):
            nonlocal voice_message_visible
            if event.app.current_buffer is not buffer:
                if host.state.details_open or host.interaction_details_open:
                    host.scroll_details(8)
                else:
                    event.app.current_buffer.insert_text(" ")
                return
            if self._voice_controller.is_recording:
                event.app.create_background_task(stop_voice(event.app))
                return
            if self._voice_controller.is_busy:
                return

            now = time.monotonic()
            voice_enabled = bool(host.chrome_config.voice.enabled) and not host.initializing
            if should_start_voice_shortcut(
                buffer_text=buffer.text,
                cursor_position=buffer.cursor_position,
                last_space_at=self._last_space_pressed_at,
                now=now,
                enabled=voice_enabled,
                busy=self._voice_controller.is_busy,
            ):
                buffer.set_document(Document(""), bypass_readonly=True)
                self._last_space_pressed_at = None
                event.app.create_background_task(start_voice(event.app))
                return

            event.app.current_buffer.insert_text(" ")
            voice_message_visible = False
            if voice_enabled and buffer.text == " " and buffer.cursor_position == 1:
                self._last_space_pressed_at = now
            else:
                self._last_space_pressed_at = None

        @kb.add("tab", eager=True)
        @kb.add("c-i", eager=True)
        def complete(event):
            b = event.app.current_buffer

            # Accept ghost text suggestion if present and no completion menu
            if not b.complete_state and _accept_current_auto_suggestion(b):
                return

            if b.complete_state:
                # Common prefix Tab expansion for @ mentions
                from .at_completer import _find_at_trigger
                from .file_index import find_common_prefix

                text = b.document.text_before_cursor
                if _find_at_trigger(text) is not None:
                    completions = b.complete_state.completions
                    if len(completions) > 1:
                        # Get completion texts (strip @ prefix)
                        texts = [c.text.lstrip("@").rstrip(" ").strip('"') for c in completions]
                        prefix = find_common_prefix(texts)
                        # What the user has typed after @
                        at_pos = _find_at_trigger(text)
                        if at_pos is not None:
                            current_query = text[at_pos + 1 :].lstrip('"')
                            if len(prefix) > len(current_query):
                                # Expand to common prefix, keep menu open
                                new_text = text[: at_pos + 1] + prefix
                                b.text = new_text
                                b.cursor_position = len(new_text)
                                b.cancel_completion()
                                b.start_completion(select_first=False)
                                return
                b.complete_next()
            else:
                b.start_completion(select_first=True)

        @kb.add("s-tab")  # Shift+Tab
        def complete_previous(event):
            # Shift+Tab to navigate backwards through completions
            b = event.app.current_buffer
            if b.complete_state:
                b.complete_previous()

        def _should_retrigger_completion(b) -> bool:
            """Check if completion should retrigger after editing."""
            text = b.document.text_before_cursor
            if text.startswith("/") and " " not in text:
                return True
            # Check for @ trigger in current text
            from .at_completer import _find_at_trigger

            if _find_at_trigger(text) is not None:
                return True
            return False

        @kb.add("backspace")
        def handle_backspace(event):
            nonlocal voice_message_visible
            # Handle backspace and retrigger completion if needed
            b = event.app.current_buffer
            # First perform the backspace; a paste placeholder goes as a unit.
            span = paste_store.token_ending_at(b.text, b.cursor_position) if b is buffer else None
            if span is not None:
                b.cursor_position = span[1]
                b.delete_before_cursor(span[1] - span[0])
            else:
                b.delete_before_cursor()
            # Retrigger completion if still in a completable context
            b.cancel_completion()
            if _should_retrigger_completion(b):
                b.start_completion(select_first=False)
            voice_message_visible = False

        @kb.add("delete")
        def handle_delete(event):
            nonlocal voice_message_visible
            # Handle delete key and retrigger completion if needed
            b = event.app.current_buffer
            # First perform the delete
            delete_forward(b)
            # Retrigger completion if still in a completable context
            b.cancel_completion()
            if _should_retrigger_completion(b):
                b.start_completion(select_first=False)
            voice_message_visible = False

        def _get_terminal_size():
            from prompt_toolkit.application import get_app

            try:
                size = get_app().output.get_size()
                return size.columns, size.rows
            except Exception:
                return 80, 24

        show_status_line = Condition(
            lambda: (
                self.status_line is not None
                and _should_show_status_line(rows=_get_terminal_size()[1])
            )
        )

        def _completion_visible() -> bool:
            if host.state.interaction is not None or host.state.details_open:
                return False
            columns, rows = _get_terminal_size()
            return _should_show_completion_menu(
                columns=columns,
                rows=rows,
                has_status_line=self.status_line is not None
                and _should_show_status_line(rows=rows),
            )

        show_completion_menu = Condition(_completion_visible)

        from ..ui.shortcuts import overlay_fragments

        # The working indicator sits between the stream pane and queued lines.
        layout = Layout(
            HSplit(
                [
                    ConditionalContainer(
                        stream_output_window, filter=Condition(host.has_live_content)
                    ),
                    ConditionalContainer(
                        working_line_window,
                        filter=Condition(lambda: working_indicator.is_active),
                    ),
                    ConditionalContainer(
                        queued_lines_window,
                        filter=Condition(lambda: queue_manager.has_pending()),
                    ),
                    ConditionalContainer(
                        approval_prompt_window,
                        filter=Condition(lambda: host.state.interaction is not None),
                    ),
                    ConditionalContainer(
                        response_window,
                        filter=Condition(
                            lambda: (
                                host.state.interaction is not None and host.option_prompt is None
                            )
                        ),
                    ),
                    ConditionalContainer(
                        notice_line_window,
                        filter=Condition(lambda: bool(host.notice or host.presentation_degraded)),
                    ),
                    ConditionalContainer(
                        Window(
                            content=FormattedTextControl(
                                # The composer and status rows stay below it.
                                lambda: overlay_fragments(
                                    _get_terminal_size()[0], max(4, _get_terminal_size()[1] - 3)
                                )
                            ),
                            dont_extend_height=True,
                            wrap_lines=False,
                        ),
                        filter=Condition(lambda: self.shortcuts_open),
                    ),
                    ConditionalContainer(
                        input_window,
                        filter=Condition(lambda: host.state.interaction is None),
                    ),
                    ConditionalContainer(buddy_compact_window, filter=Condition(_buddy_visible)),
                    search_toolbar,
                    ConditionalContainer(
                        DynamicCompletionsMenu(
                            scroll_offset=1,
                            max_visible_rows_getter=lambda: _get_completion_menu_max_rows(
                                rows=_get_terminal_size()[1],
                                has_status_line=self.status_line is not None
                                and _should_show_status_line(rows=_get_terminal_size()[1]),
                                input_rows=_input_reserved_rows(),
                                bottom_padding_rows=_bottom_padding_rows(),
                            ),
                        ),
                        filter=show_completion_menu,
                    ),
                    ConditionalContainer(
                        Window(
                            content=FormattedTextControl(lambda: list(host.status_fragments)),
                            height=1,
                            dont_extend_height=True,
                        ),
                        filter=show_status_line,
                    ),
                    ConditionalContainer(
                        Window(
                            height=Dimension.exact(BOTTOM_PADDING_ROWS),
                            dont_extend_height=True,
                        ),
                        filter=Condition(
                            lambda: _should_show_bottom_padding(rows=_get_terminal_size()[1])
                        ),
                    ),
                ]
            ),
            focused_element=buffer_control,
        )

        from ..ui.window import adapt_layout_windows

        host.window_body_adapter_count = adapt_layout_windows(layout)

        @kb.add("c-o")
        def show_details(event):
            host.toggle_details()

        @kb.add("escape", "u")
        def retrieve_restored(event):
            host.retrieve_restored()

        @kb.add("escape", "up")
        def retrieve_queued(event):
            host.retrieve_queued()

        for key, delta in (("pageup", -8), ("pagedown", 8), ("up", -1), ("down", 1)):

            def scroll_details(event, amount=delta):
                host.scroll_details(amount)

            kb.add(
                key,
                filter=Condition(lambda: host.state.details_open or host.interaction_details_open),
            )(scroll_details)

        # Details pager keys (§11.3). While the "/" query is being typed,
        # printable keys are query text, so browse keys yield to it.
        pager_searching = Condition(lambda: host.pager_visible() and host.pager.typing)
        pager_browsing = Condition(lambda: host.pager_visible() and not host.pager.typing)

        @kb.add("q", filter=pager_browsing)
        def close_details(event):
            host.toggle_details()

        @kb.add("escape", filter=Condition(host.pager_visible), eager=True)
        def escape_details(event):
            host.details_escape()

        for keys, action, args in (
            (("g",), "home", ()),
            (("home",), "home", ()),
            (("G",), "end", ()),
            (("end",), "end", ()),
            (("pageup",), "page", (-1,)),
            (("pagedown",), "page", (1,)),
            ((" ",), "page", (1,)),
            (("j",), "scroll", (1,)),
            (("k",), "scroll", (-1,)),
            (("{",), "jump_prompt", (-1,)),
            (("}",), "jump_prompt", (1,)),
            (("/",), "search_begin", ()),
            (("n",), "search_next", (1,)),
            (("N",), "search_next", (-1,)),
        ):

            def pager_key(event, action=action, args=args):
                host.details_action(action, *args)

            kb.add(*keys, filter=pager_browsing, eager=True)(pager_key)

        def search_type(event):
            host.details_action("search_type", event.data)

        # ASCII keys are listed one by one so they outrank other single-key
        # bindings; `Keys.Any` catches the remaining text.
        for char in (char for char in string.printable if char.isprintable()):
            kb.add(char, filter=pager_searching, eager=True)(search_type)
        kb.add(Keys.Any, filter=pager_searching)(search_type)

        @kb.add("backspace", filter=pager_searching, eager=True)
        def search_backspace(event):
            host.details_action("search_backspace")

        @kb.add("enter", filter=pager_searching, eager=True)
        def search_accept(event):
            host.details_action("search_accept")

        # The `?` overlay closes on any key, which is consumed. Registered
        # last: among equally specific bindings the latest one wins, and keys
        # are listed one by one because `Keys.Any` ranks below them.
        def close_shortcuts(event):
            self.shortcuts_open = False
            host.invalidate()

        shortcuts_visible = Condition(lambda: self.shortcuts_open)
        for key in _OVERLAY_CLOSE_KEYS:
            kb.add(key, filter=shortcuts_visible, eager=True)(close_shortcuts)

        def _set_buffer_text(app: Application, text: str, *, from_voice: bool) -> None:
            nonlocal voice_message_visible
            buffer.set_document(Document(text, cursor_position=len(text)), bypass_readonly=True)
            voice_message_visible = from_voice
            app.invalidate()

        async def start_voice(app: Application) -> None:
            token = host.begin_voice()
            try:
                await self._voice_controller.start_recording(
                    on_status=lambda value: host.voice_text(
                        token, _voice_prompt_text(value), notice=True
                    )
                )
            except Exception as exc:
                host.cancel_voice(_voice_prompt_text("error", str(exc)), token=token)

        async def stop_voice(app: Application) -> None:
            token = host.voice_token
            try:
                transcript = await self._voice_controller.stop_recording(
                    on_status=lambda value: (
                        host.voice_text(token, _voice_prompt_text(value), notice=True)
                        if value
                        else None
                    ),
                    on_partial=lambda text: host.voice_text(token, text),
                )
            except Exception as exc:
                host.cancel_voice(_voice_prompt_text("error", str(exc)), token=token)
                return
            if not transcript.strip():
                host.cancel_voice(_voice_prompt_text("no_text"), token=token)
            else:
                host.finish_voice(token, transcript.strip())

        # Create application
        from ..ui.terminal import attach_reflow_aware_resize, inline_output

        app = Application(
            layout=layout,
            key_bindings=kb,
            # Adaptive style that works with both light and dark terminals
            style=get_adaptive_prompt_style(),
            full_screen=False,
            erase_when_done=True,
            mouse_support=False,  # Disable mouse support to allow terminal scrolling
            refresh_interval=None,
            min_redraw_interval=1 / 30,
            editing_mode=self.vim_mode_manager.get_editing_mode(),
            after_render=host.first_frame,
            output=inline_output(get_app_session().output),
            color_depth=(
                ColorDepth.DEPTH_1_BIT
                if "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb"
                else None
            ),
        )
        # A standalone Escape should not wait PTK's one-second multi-key
        # default. Native arrow/Alt/CSI-u byte sequences still parse first.
        app.ttimeoutlen = 0.04
        app.timeoutlen = 0.04
        attach_reflow_aware_resize(app)
        stream_output.attach_app(app)
        host.attach(
            app,
            buffer,
            response_buffer,
            input_control=buffer_control,
            response_control=response_control,
            stream_control=stream_control,
            option_control=approval_prompt_control,
        )

        async def _run_app_until_stopped() -> str | None:
            run_task = asyncio.create_task(app.run_async(set_exception_handler=False))
            stop_task = asyncio.create_task(stop_event.wait())
            try:
                done, _pending = await asyncio.wait(
                    {run_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_task in done and not run_task.done():
                    app.exit(result=None)
                return await run_task
            finally:
                stop_task.cancel()
                with suppress(asyncio.CancelledError):
                    await stop_task

        # The prompt application is the only terminal renderer while it is
        # mounted; even context-free third-party writes route through the
        # host's semantic frontier.
        from ..ui.output import capture_host_stdout

        with capture_host_stdout(host), _render_failures_exit(app):
            return await _run_app_until_stopped()

    def update_session(self, session_id: str) -> None:
        """Update the session ID displayed in the status line."""
        self.session_id = session_id
        if self.status_line:
            self.status_line.update_session(session_id)

    def reset_history(self) -> None:
        """Reset interactive input history for a fresh session."""
        self.history = InMemoryHistory()
        self.auto_suggest.reset_history()
        if self._terminal_host is not None and self._terminal_host.buffer is not None:
            self._terminal_host.buffer.history = self.history
            _reload_history_lines(self._terminal_host.buffer)

    def set_next_input_text(self, text: str) -> None:
        """Prefill the next prompt buffer with restored user input."""
        if (
            self._terminal_host is not None
            and self._terminal_host.state.owner.session_id == (self.session_id or "local")
            and not self._terminal_host.closed
        ):
            self._terminal_host.prefill(text)
        else:
            self._next_input_text = text

    def set_vim_mode(self, enabled: bool) -> None:
        """Set vim mode state and persist it."""
        if enabled:
            self.vim_mode_manager.enable()
        else:
            self.vim_mode_manager.disable()
        self.vim_mode_manager.save()
        if self._terminal_host is not None and self._terminal_host.app is not None:
            self._terminal_host.app.editing_mode = self.vim_mode_manager.get_editing_mode()
            self._terminal_host.invalidate()

    def toggle_vim_mode(self) -> bool:
        """Toggle vim mode and return new state."""
        self.vim_mode_manager.toggle()
        self.vim_mode_manager.save()
        if self._terminal_host is not None and self._terminal_host.app is not None:
            self._terminal_host.app.editing_mode = self.vim_mode_manager.get_editing_mode()
            self._terminal_host.invalidate()
        return self.vim_mode_manager.enabled
