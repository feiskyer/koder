"""Shell completions for ``!`` prefix commands.

``!`` mode completes only what the user can act on: earlier ``!`` commands
from input history and filesystem paths. It deliberately does not offer shell
keywords or every executable on ``PATH`` (``compgen -c`` lists ``if``/``then``/
``fi`` first, which is noise), and it never spawns a process per keystroke.
"""

from __future__ import annotations

import os
from typing import Callable, Iterable, Sequence

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document

MAX_RESULTS = 15


class ShellCompleter(Completer):
    """Provide completions for the ``!<command>`` shell shortcut."""

    def __init__(self, history_getter: Callable[[], Sequence[str]] | None = None) -> None:
        # Returns input history oldest-first, like ``History.get_strings()``.
        self._history_getter = history_getter

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        text = document.text_before_cursor

        if not text.startswith("!"):
            return

        shell_input = text[1:]
        parts = shell_input.split()
        if not parts or (len(parts) == 1 and not shell_input.endswith(" ")):
            # Command position: earlier commands, then paths (./script).
            prefix = parts[0] if parts else ""
            seen: set[str] = set()
            count = 0
            for completion in self._history_completions(prefix):
                seen.add(completion.text)
                count += 1
                yield completion
            if prefix:
                for completion in self._path_completions(prefix):
                    if count >= MAX_RESULTS:
                        return
                    if completion.text not in seen:
                        count += 1
                        yield completion
        else:
            prefix = parts[-1] if not shell_input.endswith(" ") else ""
            yield from self._path_completions(prefix)

    def _history_completions(self, prefix: str) -> Iterable[Completion]:
        """Earlier ``!`` commands starting with ``prefix``, most recent first."""
        if self._history_getter is None:
            return
        try:
            history = list(self._history_getter())
        except Exception:
            return
        commands: dict[str, None] = {}
        for entry in reversed(history):
            if not entry.startswith("!") or "\n" in entry:
                continue
            command = entry[1:].strip()
            if command and command != prefix and command.startswith(prefix):
                commands.setdefault(command)
            if len(commands) >= MAX_RESULTS:
                break
        for command in commands:
            yield Completion(
                text=command,
                start_position=-len(prefix),
                display=command,
                display_meta="history",
            )

    def _path_completions(self, prefix: str) -> Iterable[Completion]:
        """Filesystem entries completing ``prefix`` (directories end in ``/``)."""
        directory, sep, partial = prefix.rpartition("/")
        head = f"{directory}/" if sep else ""
        if not sep:
            search = "."
        elif not directory:
            search = "/"
        else:
            search = os.path.expanduser(directory)
        try:
            with os.scandir(search) as entries:
                names = []
                for entry in entries:
                    if not entry.name.startswith(partial):
                        continue
                    if entry.name.startswith(".") and not partial.startswith("."):
                        continue
                    try:
                        is_dir = entry.is_dir()
                    except OSError:
                        is_dir = False
                    names.append(entry.name + ("/" if is_dir else ""))
        except OSError:
            return
        for name in sorted(names)[:MAX_RESULTS]:
            path = head + name
            yield Completion(
                text=path,
                start_position=-len(prefix),
                display=path,
                display_meta="path",
            )
