"""Import-light, genuine next-terminal startup and one-time runtime adoption.

The early path is for a fresh interactive session with a known cwd/identity.
Existing-session, worktree, headless and plain routing stays with the regular
runtime. There is no second editor, alternate reader or provisional receipt.
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from .selection import RendererMode, resolve_renderer


@dataclass
class StartupTerminal:
    session_id: str
    prompt: Any
    queue: Any
    claimed: bool = False
    adopted: bool = False
    runtime_ready: bool = False
    retired: bool = False
    cwd: Path = field(default_factory=lambda: Path.cwd().resolve())
    output_token: Any = None

    def release_output(self) -> None:
        """Hand output routing to session_flow on the same owning CLI task."""
        if self.output_token is not None:
            from .output import reset_output

            reset_output(self.output_token)
            self.output_token = None

    def claim_queue(self, session_id: str):
        """Supply the initial scheduler's queue once, never to a replacement."""
        if self.retired or self.claimed or session_id != self.session_id:
            return None
        self.claimed = True
        return self.queue

    def adopt(self, scheduler, *, commands, file_index, agents, config_service):
        if (
            self.retired
            or self.adopted
            or scheduler.session.session_id != self.session_id
            or scheduler.queued_input is not self.queue
            or Path.cwd().resolve() != self.cwd
            or Path(getattr(scheduler, "project_root", self.cwd)).resolve() != self.cwd
        ):
            raise RuntimeError("Runtime cannot adopt a different startup terminal owner")
        from koder_agent.core.status_line import StatusLine

        self.prompt.commands.clear()
        self.prompt.commands.update(commands)
        self.prompt.auto_suggest.update_commands(self.prompt.commands)
        if self.prompt.at_completer is not None:
            self.prompt.at_completer._file_index = file_index
            self.prompt.at_completer.update_agents(agents)
        self.prompt._config_service = config_service
        self.prompt._voice_controller.config_getter = config_service.load
        self.prompt.status_line = StatusLine(
            usage_tracker=scheduler.usage_tracker, session_id=self.session_id
        )
        host = self.prompt._terminal_host
        host.attach_status_line(self.prompt.status_line)
        from .copy import LOADING_TOOLS

        host.notice = LOADING_TOOLS
        self.adopted = True
        return self.prompt

    def ready(self) -> None:
        host = self.prompt._terminal_host
        if self.retired or host.closed:
            return
        host.initializing = False
        self.runtime_ready = True
        self.prompt._startup_loading = False
        from .copy import LOADING_TOOLS

        if host.notice.startswith(("Initializing runtime", LOADING_TOOLS)):
            host.notice = ""
        host.chrome.request()
        host.invalidate()


_startup: ContextVar[StartupTerminal | None] = ContextVar("koder_startup_terminal", default=None)


def current_startup_terminal() -> StartupTerminal | None:
    value = _startup.get()
    return value if value is not None and not value.retired else None


def startup_arguments(request):
    """Use the real parser; do not invent another option/arity registry."""
    if getattr(request, "mode", None) not in {"interactive", "prompt"}:
        return None
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    from koder_agent.cli import _build_cli_parser

    args = _build_cli_parser(getattr(request, "first_arg", None)).parse_args(request.argv)
    if resolve_renderer().effective is not RendererMode.NEXT:
        return None
    if (
        "--" in request.argv
        or getattr(args, "prompt", None)
        or getattr(args, "print_prompt", None) is not None
        or getattr(args, "session", None) is not None
        or getattr(args, "resume", None)
        or getattr(args, "continue_session", False)
        or getattr(args, "fork_session", False)
        or getattr(args, "worktree", None)
        or getattr(args, "init", False)
        or getattr(args, "init_only", False)
        or getattr(args, "maintenance", False)
        or getattr(args, "input_format", "text") != "text"
        or getattr(args, "output_format", "text") != "text"
        or getattr(args, "version", False)
    ):
        return None
    from koder_agent.config import get_config

    # An existing configured session may restore a different cwd/agent. Keep
    # that selection with the authoritative normal Session resolution path.
    try:
        if get_config().cli.session:
            return None
    except Exception:
        return None  # The normal runtime reports configuration errors.
    return args


def _retain_failed_draft(host) -> None:
    host.initialization_failed = True
    if host._pending_submission is not None:
        pending, host._pending_submission = host._pending_submission, None
        host.prefill(pending)
    host.notice = "Initialization failed · draft not sent · Ctrl+C to exit"
    host.invalidate()


async def run_with_startup_terminal(request, load_runtime: Callable[[], Any]) -> int:
    args = startup_arguments(request)
    if args is None:
        return await load_runtime()(request=request).run()

    from koder_agent.core.file_index import ProjectFileIndex
    from koder_agent.core.interactive import InteractivePrompt
    from koder_agent.core.queued_input import QueuedInputManager
    from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned
    from koder_agent.utils.sessions import default_session_local_ms

    from .output import bind_output

    session_id = default_session_local_ms()
    request = replace(request, argv=[*request.argv, "--session", session_id])
    queue = QueuedInputManager()
    prompt = InteractivePrompt(
        {}, session_id=session_id, file_index=ProjectFileIndex(cwd=Path.cwd())
    )
    prompt.configure_renderer(resolve_renderer())
    prompt._startup_loading = True
    startup = StartupTerminal(session_id, prompt, queue)
    token = _startup.set(startup)
    exit_code = 1
    preparation = None
    watcher = None
    interrupted_by_terminal = False
    try:
        host = await prompt.start_terminal(queue)
        runtime_owner = asyncio.current_task()
        host.set_exit_owner(runtime_owner)
        startup.output_token = bind_output(host)

        async def watch_preparation():
            nonlocal interrupted_by_terminal
            await host.wait_terminal_end()
            if not startup.runtime_ready and not startup.retired and not host.exit_requested:
                interrupted_by_terminal = True
                runtime_owner.cancel()

        # Keep backend setup in this exact task/context (AnyIO scopes and output
        # tokens belong here). Losing the UI before readiness interrupts this
        # owner, so its normal finally blocks must finish before we can return.
        watcher = asyncio.create_task(watch_preparation(), name="koder-startup-terminal-watch")
        # Only imports run on this worker. Loop-bound Session/MCP/AnyIO setup
        # remains in HarnessRuntime.run on its owning loop.
        preparation = asyncio.create_task(
            run_sync_owned(load_runtime), name="koder-runtime-imports"
        )
        await asyncio.wait({preparation, host._run_task}, return_when=asyncio.FIRST_COMPLETED)
        if host.closed or host._run_task.done() or host.exit_requested:
            if host._failure is not None and not isinstance(
                host._failure, (EOFError, asyncio.CancelledError)
            ):
                raise RuntimeError(
                    "Terminal ended before runtime initialization"
                ) from host._failure
            return 0
        runtime_type = await preparation
        if host.closed or host.exit_requested or startup.retired:
            return 0
        exit_code = await runtime_type(request=request).run()
        if exit_code and not startup.runtime_ready and not host.closed:
            _retain_failed_draft(host)
            await asyncio.shield(host._run_task)
        return exit_code
    except asyncio.CancelledError:
        host = getattr(prompt, "_terminal_host", None)
        if interrupted_by_terminal and host is not None:
            if host._failure is not None and not isinstance(
                host._failure, (EOFError, asyncio.CancelledError)
            ):
                raise RuntimeError(
                    "Terminal ended before runtime initialization"
                ) from host._failure
            return exit_code if host.initialization_failed else 0
        if host is not None and host.exit_requested:
            return exit_code if host.initialization_failed else 0
        raise
    except Exception as exc:
        from rich.text import Text

        from koder_agent.utils.error_text import compact_error_details

        host = getattr(prompt, "_terminal_host", None)
        if host is None or host.closed:
            raise
        message = "Startup failed: " + compact_error_details(str(exc))
        host.add_output(Text(message, style="red"), text=message)
        _retain_failed_draft(host)
        await host.flush()
        try:
            await asyncio.shield(host._run_task)
        except asyncio.CancelledError:
            if not host.exit_requested and not interrupted_by_terminal:
                raise
        return 1
    finally:
        startup.retired = True
        if watcher is not None:
            watcher.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(watcher)
        if preparation is not None:
            if not preparation.done():
                preparation.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(preparation)
        _startup.reset(token)
        startup.release_output()
        await prompt.aclose()
