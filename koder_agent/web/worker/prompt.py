"""The web session's prompt: what the session flow uses in place of the terminal prompt.

It mirrors the public surface of ``core.interactive.InteractivePrompt`` that
the session flow and the command handler touch, and adds the read-only
services a browser composer needs (completion, status). Terminal-only state
such as vim mode keeps its shared setting but has no effect here.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from contextlib import suppress
from pathlib import Path
from typing import Any

from koder_agent.core.queued_input import QueuedInputManager
from koder_agent.ui.contracts import SectionKind

from ..protocol import PROTOCOL_VERSION
from .channel import Channel
from .host import WebHost

logger = logging.getLogger(__name__)

MAX_COMPLETIONS = 40
# Commands that shorten the stored conversation instead of adding to it.
_REWRITES_HISTORY = re.compile(r"/rewind\s+\S")
_MODES = ("default", "acceptEdits", "plan", "dontAsk", "strict", "bypass")


def _plain(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    from prompt_toolkit.formatted_text import to_plain_text

    try:
        return to_plain_text(value)
    except Exception:
        return str(value)


class WebPrompt:
    def __init__(
        self,
        channel: Channel,
        commands: dict[str, str],
        *,
        usage_tracker: Any = None,
        session_id: str = "",
        file_index: Any = None,
        agents: list[tuple[str, str]] | None = None,
        config_service: Any = None,
        scheduler_state: Any = None,
        command_handler: Any = None,
        permission_service: Any = None,
    ) -> None:
        from koder_agent.core.interactive import SlashCommandCompleter
        from koder_agent.core.shell_completer import ShellCompleter
        from koder_agent.core.skill_usage import SkillUsageTracker
        from koder_agent.core.vim_mode import VimModeManager

        self.channel = channel
        self.commands = commands
        self.session_id = session_id
        self.history: list[str] = []
        self._agents = list(agents or [])
        self._config_service = config_service
        self._scheduler_state = scheduler_state
        self._command_handler = command_handler
        self._permission_service = permission_service
        self._terminal_host: WebHost | None = None
        self._terminal_lock = asyncio.Lock()
        self._closing = False
        self._retired = False
        self._last_input = ""
        self._last_result: tuple[str, str] | None = None
        self._status: dict[str, Any] = {}
        self._extra: dict[str, Any] = {}
        self._title_task: Any = None
        self._refresh_task: asyncio.Task | None = None
        self._refresh_again = False
        self.usage_tracker = usage_tracker
        self.usage_tracker_skills = SkillUsageTracker()
        self.slash_completer = SlashCommandCompleter(
            commands,
            usage_tracker=self.usage_tracker_skills,
            turn_running=lambda: self._terminal_host is not None and self._terminal_host.busy,
        )
        self.at_completer = None
        if file_index is not None:
            from koder_agent.core.at_completer import AtMentionCompleter

            self.at_completer = AtMentionCompleter(file_index=file_index, agent_names=self._agents)
        self.shell_completer = ShellCompleter(history_getter=lambda: self.history)
        self.status_line = None
        if usage_tracker is not None:
            from koder_agent.core.status_line import StatusLine

            self.status_line = StatusLine(usage_tracker=usage_tracker, session_id=session_id)
            self.status_line.on_change(self.publish_status)
        self.vim_mode_manager = VimModeManager(state_path=Path.home() / ".koder" / "vim_state.json")
        self.vim_mode_manager.load()

    # -- the InteractivePrompt surface -----------------------------------------

    def configure_renderer(self, selection: Any) -> None:
        self._renderer_selection = selection

    async def start_terminal(self, queue_manager: QueuedInputManager | None = None) -> WebHost:
        async with self._terminal_lock:
            if self._closing:
                raise EOFError("Session is closing")
            if self._terminal_host is None:
                self._terminal_host = WebHost(
                    self, self.channel, session_id=self.session_id, queue_manager=queue_manager
                )
            await self._terminal_host.start()
            return self._terminal_host

    async def get_input(self) -> str:
        host = await self.start_terminal()
        await self._resync_history(host)
        text = await host.get_input()
        self._last_input = text
        return text

    async def show_result(self, text: str, *, kind: str) -> None:
        self._last_result = (text, kind)
        if self._terminal_host is not None:
            self._terminal_host.add_output(text, kind=SectionKind(kind), text=text)

    async def _resync_history(self, host: WebHost) -> None:
        """Show the stored conversation again after a command rewrote it.

        A terminal cannot take printed turns back; a page can, and a transcript
        that still showed rewound turns would misstate what the model sees.
        """
        previous, self._last_input = self._last_input, ""
        result, self._last_result = self._last_result, None
        if not _REWRITES_HISTORY.match(previous.strip()):
            return
        scheduler = self._scheduler()
        if scheduler is None:
            return
        try:
            from koder_agent.harness.prompt_context import confirmed_layout, task_view

            session = scheduler.session
            items = task_view(await session.get_items(limit=200), await confirmed_layout(session))
        except Exception:
            logger.debug("Could not re-read the conversation after %s", previous, exc_info=True)
            return
        host.reload_history(items)
        if result is not None:
            host.add_output(result[0], kind=SectionKind(result[1]), text=result[0])

    def stop_refreshing(self) -> None:
        self._retired = True

    async def retire_background(self) -> None:
        """Finish reading the session stores before their owner closes them.

        A read started after the scheduler released its goal store would
        reopen that store's connection with nobody left to close it.
        """
        self._retired = True
        task = self._refresh_task
        if task is not None and not task.done():
            task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await task

    async def aclose(self) -> None:
        self._closing = True
        await self.retire_background()
        async with self._terminal_lock:
            if self._terminal_host is not None:
                await self._terminal_host.aclose()
        if self.status_line is not None:
            with suppress(Exception):
                await self.status_line.aclose()

    def mark_response_start(self) -> None:
        return None

    def mark_response_complete(self) -> None:
        return None

    async def refresh_prompt_suggestion(
        self, user_input: str, assistant_output: str, *, result_kind: str = "assistant"
    ) -> str | None:
        from koder_agent.harness.prompt_suggestion import (
            PromptSuggestionEngine,
            prompt_suggestions_enabled,
        )

        suggestion = None
        if result_kind in {"assistant", "shell"} and prompt_suggestions_enabled():
            engine = PromptSuggestionEngine(list(self.history))
            suggestion = await asyncio.to_thread(
                engine.suggest_next_prompt,
                user_input,
                str(assistant_output),
                result_kind=result_kind,
            )
        self.channel.send({"type": "suggestion", "text": suggestion or ""})
        return suggestion

    def set_next_input_text(self, text: str) -> None:
        if self._terminal_host is not None:
            self._terminal_host.prefill(text)

    def update_session(self, session_id: str) -> None:
        self.session_id = session_id
        if self.status_line is not None:
            self.status_line.update_session(session_id)

    def reset_history(self) -> None:
        self.history = []

    def set_vim_mode(self, enabled: bool) -> None:
        if enabled:
            self.vim_mode_manager.enable()
        else:
            self.vim_mode_manager.disable()
        self.vim_mode_manager.save()

    def toggle_vim_mode(self) -> bool:
        self.vim_mode_manager.toggle()
        self.vim_mode_manager.save()
        return self.vim_mode_manager.enabled

    # -- hooks the session flow offers a frontend ------------------------------

    async def redirect_session_switch(self, session_id: str, *, clear: bool = False) -> None:
        """Another session is opened by the gateway, in its own runtime."""
        self.channel.send({"type": "redirect", "session_id": session_id, "clear": bool(clear)})

    def take_multimodal_input(self, processed_input: str) -> list | None:
        """Model input for this turn when the submission carried images."""
        host = self._terminal_host
        images = host.take_images() if host is not None else []
        if not images:
            return None
        from koder_agent.utils.image_input import ImageInputError, build_multimodal_input

        try:
            built = build_multimodal_input(processed_input, images)
        except ImageInputError as error:
            host.notify_block(f"Image not attached: {error}", level="error")
            return None
        return built if isinstance(built, list) else None

    # -- services for the host -------------------------------------------------

    def remember_input(self, text: str) -> None:
        self.history.append(text)
        del self.history[:-200]

    def announce_ready(self) -> None:
        from koder_agent.harness.version_info import resolve_runtime_version

        scheduler = self._scheduler()
        selected = getattr(self._scheduler_state, "selected_agent", None)
        self.channel.send(
            {
                "type": "ready",
                "protocol": PROTOCOL_VERSION,
                "session_id": self.session_id,
                "cwd": os.getcwd(),
                "pid": os.getpid(),
                "version": resolve_runtime_version(),
                "agent": getattr(selected, "agent_type", None),
                "modes": list(_MODES),
                "mcp_issues": list(
                    getattr(getattr(scheduler, "_mcp_servers", None), "startup_issues", ()) or ()
                ),
            }
        )
        self.publish_commands()
        self.publish_status()

    def _command_kinds(self) -> dict[str, str]:
        registry = getattr(self._command_handler, "registry", None)
        registered = set(registry.list_names()) if registry is not None else None
        kinds: dict[str, str] = {}
        for name in self.commands:
            if name.startswith("mcp__"):
                kinds[name] = "mcp_prompt"
            elif registered is None or name in registered:
                kinds[name] = "command"
            else:
                kinds[name] = "skill"
        return kinds

    def publish_commands(self) -> None:
        kinds = self._command_kinds()
        self.channel.send(
            {
                "type": "commands",
                "commands": [
                    {
                        "name": name,
                        "description": description,
                        "kind": kinds.get(name, "command"),
                    }
                    for name, description in self.commands.items()
                ],
                "agents": [
                    {"name": name, "description": description} for name, description in self._agents
                ],
            }
        )

    def update_agents(self, agents: list[tuple[str, str]]) -> None:
        self._agents = list(agents)
        if self.at_completer is not None:
            self.at_completer.update_agents(self._agents)
        if self._terminal_host is not None and self._terminal_host._ready:
            self.publish_commands()

    def _scheduler(self) -> Any:
        return getattr(self._scheduler_state, "scheduler", None)

    def usage_totals(self) -> dict[str, Any]:
        tracker = self.usage_tracker
        if tracker is None:
            return {}
        try:
            summary = tracker.summary()
        except Exception:
            return {}
        return {
            "requests": getattr(summary, "model_request_count", 0) or summary.request_count,
            "input": summary.input_tokens,
            "output": summary.output_tokens,
            "cache_read": summary.cache_read_tokens,
            "cost": float(summary.total_cost or 0.0),
            "cost_known": not summary.cost_unavailable,
        }

    def usage_delta(self, before: dict[str, Any]) -> dict[str, Any]:
        after = self.usage_totals()
        if not after:
            return {}
        delta = {
            key: after[key] - before.get(key, 0)
            for key in ("requests", "input", "output", "cache_read")
        }
        delta["cost"] = round(after["cost"] - before.get("cost", 0.0), 6)
        delta["cost_known"] = after["cost_known"]
        return delta

    def _status_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"session_id": self.session_id, "cwd": os.getcwd()}
        line = self.status_line
        if line is not None:
            base = line._build_statusline_payload()
            window = base["context_window"]
            payload.update(
                model=base["model"]["id"],
                model_name=base["model"]["display_name"],
                permission_mode=base.get("permission_mode"),
                context={
                    "window": window["context_window_size"],
                    "used_percentage": window["used_percentage"],
                    "input": window["total_input_tokens"],
                    "output": window["total_output_tokens"],
                    "cache_read": window["total_cache_read_tokens"],
                    "cache_write": window["total_cache_write_tokens"],
                    "cache_hit_rate": window["cache_hit_rate"],
                    "current": window["current_usage"],
                },
                cost={
                    "total": base["cost"]["total_cost_usd"],
                    "unavailable": base["cost"]["cost_unavailable"],
                    "completeness": base["cost"]["cost_completeness"],
                },
                branch=line._vcs_branch(payload["cwd"]),
            )
            poller = line.pr_poller
            status = poller.get_status() if poller is not None else None
            payload["pr"] = (
                {
                    "number": status.number,
                    "url": status.url,
                    "state": getattr(status.review_state, "value", str(status.review_state)),
                }
                if status is not None
                else None
            )
        elif self._permission_service is not None:
            mode = getattr(self._permission_service, "mode", None)
            payload["permission_mode"] = getattr(mode, "value", mode)
        service = self._config_service
        if service is not None:
            config = service.load()
            payload["effort"] = service.get_effective_value(
                config.model.reasoning_effort, "KODER_REASONING_EFFORT"
            )
        plan_mode = getattr(self._command_handler, "plan_mode_service", None)
        if plan_mode is not None:
            # Whether `/plan` would leave plan mode or enter it.
            payload["plan_mode"] = bool(plan_mode.is_plan_mode())
        scheduler = self._scheduler()
        store = getattr(scheduler, "todo_store", None)
        payload["todos"] = [
            {
                "id": str(item.get("id", index)),
                "content": str(item.get("content", "")),
                "status": str(item.get("status", "pending")),
                "priority": str(item.get("priority", "medium")),
            }
            for index, item in enumerate(getattr(store, "todos", None) or [])
            if isinstance(item, dict)
        ]
        payload.update(self._extra)
        return payload

    def publish_status(self) -> None:
        """Send the status when it differs from what the peer last saw."""
        if self._closing:
            return
        try:
            payload = self._status_payload()
        except Exception:
            logger.debug("Status snapshot failed", exc_info=True)
            return
        if payload != self._status:
            self._status = payload
            self.channel.send({"type": "status", "status": payload})
        self._watch_title()

    def _watch_title(self) -> None:
        """Title and goal live in the session store; refresh them off the hot path."""
        scheduler = self._scheduler()
        task = getattr(scheduler, "_title_generation_task", None)
        if task is not None and task is not self._title_task:
            self._title_task = task
            with suppress(Exception):
                task.add_done_callback(lambda _done: self._schedule_refresh())
        if "title" not in self._extra or (
            self._terminal_host is not None and not self._terminal_host.busy
        ):
            self._schedule_refresh()

    def _schedule_refresh(self) -> None:
        if self._closing or self._retired:
            return
        if self._refresh_task is not None and not self._refresh_task.done():
            # What it is reading may already be stale (a rename just landed).
            self._refresh_again = True
            return
        try:
            self._refresh_task = asyncio.get_running_loop().create_task(self._refresh_stored())
        except RuntimeError:
            return

    async def _refresh_stored(self) -> None:
        while True:
            self._refresh_again = False
            await self._read_stored()
            if not self._refresh_again or self._retired:
                return

    async def _read_stored(self) -> None:
        scheduler = self._scheduler()
        if scheduler is None:
            return
        extra: dict[str, Any] = {}
        try:
            extra["title"] = await scheduler.session.get_title()
        except Exception:
            extra["title"] = self._extra.get("title")
        try:
            goal = await scheduler.goal_store.get_goal(scheduler.session.session_id)
        except Exception:
            goal = None
        extra["goal"] = (
            {
                "objective": goal.objective,
                "status": getattr(goal.status, "value", str(goal.status)),
                "token_budget": goal.token_budget,
                "tokens_used": goal.tokens_used,
            }
            if goal is not None
            else None
        )
        if extra != self._extra:
            self._extra = extra
            self.publish_status()

    # -- remote procedure calls ------------------------------------------------

    def _complete(
        self, text: str, *, extra_history: list[str] | None = None
    ) -> list[dict[str, Any]]:
        from prompt_toolkit.completion import CompleteEvent
        from prompt_toolkit.document import Document

        from ..api.complete import (
            MAX_SHELL_COMPLETIONS,
            MAX_SLASH_COMPLETIONS,
            classify_at_completion,
            collect_shell_completions,
            collect_slash_completions,
            session_completions,
        )

        if not text:
            return []

        if text == "/" or (text.startswith("/") and " " not in text):
            return collect_slash_completions(
                text,
                self.commands,
                command_kinds=self._command_kinds(),
                usage_tracker=self.usage_tracker_skills,
                turn_running=lambda: self._terminal_host is not None and self._terminal_host.busy,
                limit=MAX_SLASH_COMPLETIONS,
            )

        if text.startswith("!"):
            combined_history = [*(extra_history or ()), *self.history]
            return collect_shell_completions(
                text,
                Path.cwd(),
                history=combined_history,
                limit=MAX_SHELL_COMPLETIONS,
            )

        document = Document(text, cursor_position=len(text))
        event = CompleteEvent(completion_requested=True)
        found: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        for item in session_completions(text, exclude_session=self.session_id or None):
            key = (item["text"], item["start"])
            if key in seen:
                continue
            seen.add(key)
            found.append(item)
            if len(found) >= MAX_COMPLETIONS:
                return found
        if self.at_completer is not None:
            for completion in self.at_completer.get_completions(document, event):
                key = (completion.text, completion.start_position)
                if key in seen:
                    continue
                seen.add(key)
                display = _plain(completion.display) or completion.text
                meta = _plain(completion.display_meta)
                found.append(
                    {
                        "text": completion.text,
                        "start": completion.start_position,
                        "display": display,
                        "meta": meta,
                        "kind": classify_at_completion(display, meta),
                    }
                )
                if len(found) >= MAX_COMPLETIONS:
                    return found
        return found

    async def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        if method == "complete":
            text = str(params.get("text") or "")[:8192]
            raw_history = params.get("history")
            extra_history = (
                [str(item) for item in raw_history[-200:] if isinstance(item, str)]
                if isinstance(raw_history, list)
                else None
            )
            return await asyncio.to_thread(self._complete, text, extra_history=extra_history)
        if method == "status":
            return self._status_payload()
        if method == "refresh":
            # The gateway changed something this session caches (its title).
            await self._read_stored()
            return self._status_payload()
        if method == "ping":
            return "pong"
        if method == "set_permission_mode":
            return self._set_permission_mode(str(params.get("mode") or ""))
        if method == "rewind_targets":
            return await self._rewind_targets()
        if method == "background_tasks":
            return self._background_tasks()
        if method == "stop_background_task":
            return await self._stop_background_task(
                str(params.get("id") or ""), str(params.get("kind") or "")
            )
        if method == "subagent_followup":
            return self._subagent_followup(
                str(params.get("agent_id") or ""), str(params.get("prompt") or "")
            )
        raise ValueError(f"Unknown method: {method}")

    def _background_tasks(self) -> list[dict[str, Any]]:
        """Non-destructive snapshot of live background shells and agents."""
        from koder_agent.tools.shell import BackgroundShellManager

        tasks: list[dict[str, Any]] = []
        for shell_id, shell in list(BackgroundShellManager._shells.items()):
            lines = list(shell.output_lines)[-200:]
            tasks.append(
                {
                    "id": shell_id,
                    "kind": "shell",
                    "title": shell.command,
                    "status": shell.status,
                    "exit_code": shell.exit_code,
                    "started_at": shell.start_time,
                    "output": "\n".join(lines),
                    "lines_total": shell._total_appended,
                    "can_stop": shell.status == "running",
                }
            )
        agent_service = getattr(self._command_handler, "agent_service", None)
        if agent_service is not None:
            scheduler = self._scheduler()
            current_session_id = (
                getattr(getattr(scheduler, "session", None), "session_id", None) or self.session_id
            )
            owned_agents = getattr(agent_service, "_owned_agents", ())
            for record in agent_service.list_records():
                parent_id = getattr(record, "parent_session_id", None)
                if parent_id is not None:
                    if not current_session_id or parent_id != current_session_id:
                        continue
                elif record.id not in owned_agents:
                    continue
                output = agent_service._read_output(record) or ""
                tasks.append(
                    {
                        "id": record.id,
                        "kind": "agent",
                        "title": record.description or record.profile,
                        "profile": record.profile,
                        "session_id": record.session_id,
                        "status": record.state,
                        "exit_code": None,
                        "started_at": record.created_at,
                        "updated_at": record.updated_at,
                        "output": output[-16384:],
                        "summary": record.summary,
                        "can_stop": record.state in {"in_progress", "running", "pending"},
                    }
                )
        return tasks

    async def _stop_background_task(self, task_id: str, kind: str) -> dict[str, Any]:
        from koder_agent.tools.shell import BackgroundShellManager

        if not task_id:
            raise ValueError("Task id is required.")
        if kind != "agent" and BackgroundShellManager.get(task_id) is not None:
            shell = await BackgroundShellManager.terminate(task_id)
            return {"ok": True, "id": task_id, "kind": "shell", "status": shell.status}
        agent_service = getattr(self._command_handler, "agent_service", None)
        if agent_service is not None:
            try:
                record = await agent_service.cancel_background(task_id)
                return {"ok": True, "id": task_id, "kind": "agent", "status": record.state}
            except KeyError:
                pass
        raise KeyError(f"Task not found: {task_id}")

    def _subagent_followup(self, agent_id: str, prompt: str) -> dict[str, Any]:
        agent_service = getattr(self._command_handler, "agent_service", None)
        if agent_service is None or not agent_id or not prompt.strip():
            return {"ok": False, "fallback": True}
        try:
            resolved = agent_service.resolve_agent_id(agent_id)
            if not resolved:
                return {"ok": False, "fallback": True}
            record = agent_service.get(resolved)
            if record.state in {"in_progress", "running"}:
                agent_service.send(resolved, prompt.strip())
                return {"ok": True, "routed": "agent", "agent_id": resolved}
        except Exception:
            return {"ok": False, "fallback": True}
        return {"ok": False, "fallback": True}

    async def _rewind_targets(self) -> list[dict[str, Any]]:
        """The prompts ``/rewind <number>`` can return to, newest first.

        Numbered exactly as the command numbers them, so a page can turn "this
        message" into the number the command expects.
        """
        scheduler = self._scheduler()
        handler = self._command_handler
        describe = getattr(handler, "_user_message_text", None)
        if scheduler is None or describe is None:
            return []
        from koder_agent.harness.prompt_context import confirmed_layout, task_view

        session = scheduler.session
        items = task_view(await session.get_items(), await confirmed_layout(session))
        prompts = [text for item in items if (text := describe(item))]
        return [
            {"number": number, "text": text[:4000]}
            for number, text in enumerate(reversed(prompts), start=1)
        ]

    def _set_permission_mode(self, value: str) -> dict[str, Any]:
        """Change what this session may do without asking, from now on.

        Plan mode keeps its own entry and exit (``/plan``) because it also
        owns the plan file and the tools that are offered. While planning, the
        choice is remembered and takes effect when the plan is left.
        """
        from koder_agent.harness.permissions.modes import PermissionMode

        service = self._permission_service
        if service is None:
            raise ValueError("This session has no permission service.")
        try:
            mode = PermissionMode(value)
        except ValueError:
            raise ValueError(f"Unknown permission mode: {value}") from None
        if mode is PermissionMode.PLAN:
            raise ValueError("Plan mode is entered and left with /plan.")
        handler = self._command_handler
        planning = getattr(handler, "plan_mode_service", None)
        if planning is not None and planning.is_plan_mode():
            handler._pre_plan_permission_mode = mode
        else:
            service.mode = mode
        self.publish_status()
        return self._status_payload()

    async def handle_rpc(self, message: dict[str, Any]) -> None:
        identity = message.get("id")
        try:
            value = await self._rpc(str(message.get("method")), message.get("params") or {})
            reply = {"type": "result", "id": identity, "ok": True, "value": value}
        except Exception as error:
            reply = {"type": "result", "id": identity, "ok": False, "error": str(error)}
        self.channel.send(reply)


class WebFrontend:
    """Bound by the worker before the runtime starts (``ui.frontend``)."""

    def __init__(self, channel: Channel) -> None:
        self.channel = channel
        self.prompt: WebPrompt | None = None

    def create_prompt(self, commands: dict[str, str], **context: Any) -> WebPrompt:
        self.prompt = WebPrompt(self.channel, commands, **context)
        return self.prompt
