"""Drive the real AgentScheduler against a CaptureServer, offline and isolated.

Each scenario gets its own HOME, XDG directories and workspace, and routes one
wire format to the loopback server through the environment variables the CLI
already honours (``KODER_MODEL``, ``KODER_API_KEY``, ``KODER_BASE_URL``). Turns
enter through the same scheduler-state dispatch as the CLI, so the first turn
carries the real project context.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from .server import CapturedRequest, CaptureServer


@dataclass(frozen=True)
class WireRoute:
    """How Koder reaches the capture server for one wire format.

    ``endpoint_protocol`` is the design 4.1 declaration for the loopback
    endpoint (``KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL``). It is inert until that
    setting exists; from then on it makes the endpoint cache-effective like the
    official APIs, so these scenarios exercise the cache-marker renderers.
    """

    name: str
    wire: str
    model: str
    url_suffix: str = "/v1"
    endpoint_protocol: str | None = None

    @property
    def copilot(self) -> bool:
        return self.model.startswith("github_copilot/")


ROUTES = {
    # Native Responses client: provider openai with a gpt-* name.
    "responses": WireRoute(
        "responses",
        wire="responses",
        model="openai/gpt-4.1",
        endpoint_protocol="openai_breakpoints",
    ),
    # LiteLLM OpenAI-compatible chat: provider openai with a non-gpt name.
    "chat": WireRoute(
        "chat",
        wire="chat",
        model="openai/koder-prefix-fixture",
        endpoint_protocol="openai_key_only",
    ),
    # LiteLLM Anthropic Messages; LiteLLM appends /v1/messages to the base URL.
    "anthropic": WireRoute(
        "anthropic",
        wire="anthropic",
        model="anthropic/claude-sonnet-4-5",
        url_suffix="",
        endpoint_protocol="anthropic_blocks",
    ),
}
# LiteLLM's GitHub Copilot provider (OpenAI chat wire) with a synthetic token cache.
COPILOT_ROUTE = WireRoute("copilot", wire="chat", model="github_copilot/gpt-4.1", url_suffix="")

_CLEARED_ENV = (
    "KODER_SMALL_MODEL",
    "KODER_SMALL_MODEL_CONTEXT_WINDOW",
    "KODER_SUBAGENT_MODEL",
    "KODER_REASONING_EFFORT",
    "KODER_REASONING_DISPLAY",
    "KODER_SIMPLE",
    "KODER_BRIEF",
    "KODER_ADDITIONAL_DIRS",
    "KODER_COMPACT_KEEP_RECENT",
    "KODER_MICRO_COMPACT",
    "KODER_MICRO_COMPACT_MAX_CHARS",
    "KODER_MAX_TOOL_OUTPUT_CHARS",
    "KODER_ENABLE_TOOL_SEARCH",
    "ENABLE_TOOL_SEARCH",
    "MAX_MCP_OUTPUT_TOKENS",
    "KODER_MAX_SESSION_COST",
    "KODER_PROMPT_CACHE_MODE",
    "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_BASE",
    "GITHUB_COPILOT_API_BASE",
    "GITHUB_COPILOT_BASE_URL",
    "GITHUB_COPILOT_TOKEN_DIR",
)

SMALL_FILES = ("alpha.txt", "beta.txt", "gamma.txt", "delta.txt")
LARGE_FILE = "large.txt"
# read_file renders each line as "{n:6d}|{line}": 250 lines of 100 characters,
# about 25k characters -- above the 20k save-time cap, below the 30k tool cap.
LARGE_FILE_LINES = 250
LARGE_LINE_TEXT_CHARS = 93


def prepare_environment(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    route: WireRoute,
    server: CaptureServer,
    *,
    declare_endpoint: bool = True,
) -> Path:
    """Isolate state under ``root`` and point the route at ``server``; return the workspace.

    ``declare_endpoint=False`` leaves the loopback endpoint undeclared, which the
    cache design treats as an unknown endpoint (passthrough).
    """
    import agents.models._openai_shared as openai_shared

    import koder_agent.config.manager as config_manager

    home = root / "home"
    workspace = root / "workspace"
    for directory in (home, workspace, root / "config", root / "data", root / "cache"):
        directory.mkdir(parents=True, exist_ok=True)
    for name in _CLEARED_ENV:
        monkeypatch.delenv(name, raising=False)
    environment = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_DATA_HOME": str(root / "data"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "KODER_MODEL": route.model,
        "KODER_API_KEY": "synthetic-prefix-capture-key",
        "KODER_CONTEXT_WINDOW": "128000",
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    }
    if route.copilot:
        # The Copilot provider takes its token/endpoint from the SDK token cache.
        tokens = root / "copilot-tokens"
        tokens.mkdir()
        (tokens / "access-token").write_text("synthetic-copilot-token", encoding="utf-8")
        (tokens / "api-key.json").write_text(
            json.dumps(
                {
                    "token": "synthetic-copilot-token",
                    "expires_at": 4_102_444_800,
                    "endpoints": {"api": server.root_url},
                }
            ),
            encoding="utf-8",
        )
        environment["GITHUB_COPILOT_TOKEN_DIR"] = str(tokens)
        environment["GITHUB_COPILOT_API_BASE"] = server.root_url
    else:
        environment["KODER_BASE_URL"] = server.root_url + route.url_suffix
    if declare_endpoint and route.endpoint_protocol:
        environment["KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL"] = route.endpoint_protocol
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    # Process-wide singletons must not carry another test's profile or client.
    monkeypatch.setattr(config_manager, "_config_manager", None)
    monkeypatch.setattr(openai_shared, "_default_openai_client", None)
    monkeypatch.chdir(workspace)
    write_workspace(workspace)
    return workspace


def write_workspace(workspace: Path) -> None:
    (workspace / "AGENTS.md").write_text(
        "Synthetic prefix-invariance workspace. Answer briefly.\n", encoding="utf-8"
    )
    for name in SMALL_FILES:
        stem = name.split(".")[0]
        (workspace / name).write_text(
            "".join(f"{stem} line {index}\n" for index in range(1, 4)), encoding="utf-8"
        )
    line = ("L" * LARGE_LINE_TEXT_CHARS) + "\n"
    (workspace / LARGE_FILE).write_text(line * LARGE_FILE_LINES, encoding="utf-8")


class SchedulerDriver:
    """Run turns for one session id; ``resume`` continues it in a fresh scheduler.

    ``permission_service`` is shared by the scheduler and slash commands, as in
    the CLI. Without one, tools run unguarded and mode commands such as
    ``/plan`` change only the command handler's own service.
    """

    def __init__(
        self,
        server: CaptureServer,
        workspace: Path,
        session_id: str,
        *,
        streaming: bool = True,
        permission_service: Any = None,
    ):
        self.server = server
        self.workspace = workspace
        self.session_id = session_id
        self.streaming = streaming
        self.permission_service = permission_service
        self.started_on = datetime.date.today()
        self._state: Any = None
        self._commands: Any = None
        self._turn_count = 0
        self._phases: list[tuple[str, int]] = []

    async def turn(self, prompt: str, *, label: str | None = None) -> str:
        """Dispatch one user turn and fail loudly if the scheduler reports an error."""
        if self._state is None:
            self._open()
        self._turn_count += 1
        self._phases.append((label or f"turn {self._turn_count}", len(self.server.requests)))
        response = await self._state.handle(prompt, render_output=False)
        scheduler = self._state.scheduler
        if scheduler._last_turn_errored or scheduler._last_turn_cancelled:
            raise AssertionError(
                f"{self._phases[-1][0]} did not complete: {response}\n"
                f"server errors: {self.server.errors}"
            )
        return str(response)

    async def command(self, line: str) -> str:
        """Dispatch a slash command the way the interactive loop does; return its reply."""
        from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

        if self._state is None:
            self._open()
        if self._commands is None:
            self._commands = HarnessInteractiveCommandHandler(
                emit_console=False,
                permission_service=self.permission_service,
                agent_service=self._state.scheduler.get_agent_service(),
            )
        self._phases.append((line, len(self.server.requests)))
        return str(await self._commands.handle_slash_input(line, self._state))

    async def resume(self) -> None:
        """Retire the current scheduler and reopen the same session, as ``--continue`` does."""
        await self.close()
        self._open()

    async def close(self) -> None:
        state, self._state = self._state, None
        self._commands = None
        if state is not None:
            await state.cleanup()

    def phase(self, request: CapturedRequest) -> str:
        """The label of the turn, or the command line, that sent ``request``."""
        return next(
            (name for name, start in reversed(self._phases) if request.seq > start), "setup"
        )

    def labels(self, requests: list[CapturedRequest]) -> list[str]:
        """Name each request after its :meth:`phase`: ``turn 2 #1``, ``/compact #1``."""
        names, counts = [], {}
        for request in requests:
            phase = self.phase(request)
            counts[phase] = counts.get(phase, 0) + 1
            names.append(f"{phase} #{counts[phase]}")
        return names

    def skip_if_date_changed(self) -> None:
        """The system prompt embeds today's date; a rebuild across midnight is not a defect."""
        if datetime.date.today() != self.started_on:
            pytest.skip("local date changed during the scenario; the system prompt embeds it")

    def _open(self) -> None:
        from koder_agent.core.scheduler import AgentScheduler
        from koder_agent.harness import session_flow

        scheduler = AgentScheduler(
            session_id=self.session_id,
            streaming=self.streaming,
            permission_service=self.permission_service,
            project_root=self.workspace,
        )
        builder = SimpleNamespace(load_project_context=True)
        self._state = session_flow._SchedulerState(builder, scheduler)
