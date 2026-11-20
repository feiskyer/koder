"""An interactive session frontend that is not the terminal UI.

The session flow drives one interactive presentation. By default that is the
terminal host built by ``core.interactive.InteractivePrompt``. A process that
owns a different presentation (the ``koder web`` session worker) binds a
:class:`SessionFrontend` before the runtime starts; the flow then asks it for
the prompt object instead of reading stdin or probing the terminal.

The prompt a frontend returns must provide the same surface the flow uses on
``InteractivePrompt`` and its host: ``get_input``, ``start_terminal``,
``show_result``, ``run_operation`` and the stream/interaction ports. Binding a
frontend changes presentation only; scheduling, tools, permissions, hooks and
persistence stay with the same owners.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, Protocol


class SessionFrontend(Protocol):
    def create_prompt(self, commands: dict[str, str], **context: Any) -> Any:
        """Return the interactive prompt for one session.

        ``context`` carries what ``InteractivePrompt`` receives
        (``usage_tracker``, ``session_id``, ``file_index``, ``agents``,
        ``config_service``) plus the live ``scheduler_state``,
        ``command_handler`` and ``permission_service``.
        """


_frontend: ContextVar[SessionFrontend | None] = ContextVar("koder_session_frontend", default=None)


_process_claimed = False


def claim_process() -> None:
    """Declare that this whole process presents through a frontend.

    The web session worker calls this once. Code that cannot see the task's
    context, such as a child process inheriting stderr, asks
    :func:`process_has_frontend` instead of looking for a terminal.
    """
    global _process_claimed
    _process_claimed = True


def process_has_frontend() -> bool:
    return _process_claimed


def current_frontend() -> SessionFrontend | None:
    """The frontend bound by this task's owner, never a process-wide default."""
    return _frontend.get()


def bind_frontend(frontend: SessionFrontend) -> Token:
    return _frontend.set(frontend)


def reset_frontend(token: Token) -> None:
    _frontend.reset(token)
