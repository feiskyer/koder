"""Clean up running tool process trees when Koder is hung up or terminated.

Shell tools run in their own session (``start_new_session=True``) so a timeout
or cancel can kill the whole tree. The flip side is that the terminal's
SIGHUP never reaches them: if Koder dies on a hangup or SIGTERM, a foreground
tool keeps running as an orphan. This module tracks the process groups of
foreground tools and, on SIGHUP/SIGTERM, kills them before letting the signal's
default action terminate Koder (so the exit is still reported as a signal
death, never as a normal exit).
"""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import threading

_IS_POSIX = os.name == "posix"
# No lock: the signal handler runs on the main thread, which may be the one
# mutating this set, so a lock could deadlock. Single set operations are atomic.
_foreground_pgids: set[int] = set()
_saved_tty_attrs: list | None = None
_installed = False


def _handled_signals() -> tuple[int, ...]:
    return (signal.SIGHUP, signal.SIGTERM) if _IS_POSIX else ()


def register_foreground_group(pid: int | None) -> int | None:
    """Track the process group led by ``pid``; return the tracked pgid."""
    if not _IS_POSIX or pid is None:
        return None
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return None
    # Never track our own group: killing it would kill this process.
    if pgid == os.getpgid(0):
        return None
    _foreground_pgids.add(pgid)
    return pgid


def unregister_foreground_group(pgid: int | None) -> None:
    if pgid is None:
        return
    _foreground_pgids.discard(pgid)


def tracked_foreground_groups() -> set[int]:
    return set(_foreground_pgids)


def kill_foreground_groups() -> None:
    """SIGKILL every tracked foreground tool process group. Never raises."""
    pgids = list(_foreground_pgids)
    _foreground_pgids.clear()
    own = os.getpgid(0)
    for pgid in pgids:
        if pgid == own:
            continue
        with contextlib.suppress(OSError):
            os.killpg(pgid, signal.SIGKILL)


def _restore_terminal() -> None:
    """Best-effort terminal restore after a SIGTERM (the tty still exists)."""
    if _saved_tty_attrs is not None:
        with contextlib.suppress(Exception):
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, _saved_tty_attrs)
    with contextlib.suppress(Exception):
        if os.isatty(sys.stdout.fileno()):
            # Show cursor, leave bracketed paste and application cursor mode.
            os.write(sys.stdout.fileno(), b"\x1b[?25h\x1b[?2004l\x1b[?1l\r\n")


def _handle_termination(signum: int, _frame) -> None:
    kill_foreground_groups()
    if signum == signal.SIGTERM:
        _restore_terminal()
    # Re-raise with the default action so the exit is a signal death.
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def install_termination_handlers() -> None:
    """Install SIGHUP/SIGTERM handlers (POSIX, main thread only, idempotent).

    A signal that is already ignored (for example under ``nohup``) or handled
    by someone else is left untouched.
    """
    global _installed, _saved_tty_attrs
    if _installed or not _IS_POSIX:
        return
    if threading.current_thread() is not threading.main_thread():
        return
    with contextlib.suppress(Exception):
        import termios

        if os.isatty(sys.stdin.fileno()):
            _saved_tty_attrs = termios.tcgetattr(sys.stdin.fileno())
    for signum in _handled_signals():
        if signal.getsignal(signum) is signal.SIG_DFL:
            signal.signal(signum, _handle_termination)
    _installed = True
