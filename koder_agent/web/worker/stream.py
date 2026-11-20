"""Project one model turn's display sections into transcript block events.

The scheduler hands a :class:`~koder_agent.core.streaming_display.StreamingDisplayManager`
to the frontend on every change. This module compares its sections with what
was last sent and emits only the difference: appended text for prose, a
replacement for anything else. It decides nothing about execution; a block
reports what the display manager observed.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from koder_agent.core.streaming_display import OutputType
from koder_agent.ui.contracts import SectionPhase

from ..history import tool_block

Emit = Callable[..., None]

_TERMINAL_AGENT = frozenset({"completed", "failed", "cancelled", "awaiting_approval"})
_UNFINISHED = {
    SectionPhase.COMPLETE: "interrupted",
    SectionPhase.FAILED: "interrupted",
    SectionPhase.CANCELLED: "cancelled",
}
INTERRUPTED_TEXT = "Interrupted · tell Koder what to do differently"


def _wall_clock(monotonic: float) -> float:
    return time.time() - (time.monotonic() - monotonic)


class StreamProjector:
    def __init__(self, emit: Emit, turn_id: str) -> None:
        self._emit = emit
        self.turn_id = turn_id
        self._sent: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self.finished = False
        self.tool_calls = 0

    def _identity(self, section: Any) -> str:
        return f"{self.turn_id}:{section.section_id}"

    def _tool(self, manager: Any, section: Any, final: SectionPhase | None) -> dict[str, Any]:
        tracker = section.tool_tracker
        output = tracker.output or ""
        if getattr(tracker, "rejected", False) is True:
            status = "rejected"
        elif tracker.completed:
            status = (
                "failed" if manager._is_error_output(output, tracker.tool_name) else "completed"
            )
        elif getattr(tracker, "awaiting_approval", False) is True:
            status = "awaiting_approval"
        else:
            status = "running" if final is None else _UNFINISHED[final]
        timing: dict[str, Any] = {}
        started = getattr(tracker, "started_at", None)
        if isinstance(started, (int, float)):
            if tracker.finished_at is not None:
                timing["duration"] = round(max(0.0, tracker.finished_at - started), 2)
            elif status == "running":
                timing["started"] = round(_wall_clock(started), 2)
        return tool_block(
            self._identity(section),
            name=tracker.tool_name,
            inputs=dict(tracker.inputs) if tracker.inputs else None,
            output=output,
            status=status,
            call_id=tracker.call_id,
            **timing,
        )

    def _agents(self, manager: Any, section: Any, final: SectionPhase | None) -> dict[str, Any]:
        from koder_agent.ui.adapters import _agent_answers

        group = section.subagent_group
        parent = manager.active_tool_calls.get(group.parent_call_id)
        result = parent.output if parent is not None and parent.completed else None
        answers = _agent_answers(result or "", len(group.agents))
        rows = []
        for agent in group.agents.values():
            status, current_tool = agent.status, agent.current_tool
            if final is not None and status not in _TERMINAL_AGENT:
                status, current_tool = _UNFINISHED[final], None
            rows.append(
                {
                    "agent_id": agent.agent_id,
                    "label": agent.label,
                    "status": status,
                    "current_tool": current_tool,
                    "tool_uses": agent.tool_uses,
                    "detail": agent.detail,
                    "order": agent.order,
                    "answer": answers.get(agent.order) if isinstance(agent.order, int) else None,
                }
            )
        return {
            "id": self._identity(section),
            "kind": "agents",
            "agents": rows,
            "result": result if not answers else None,
            "call_id": group.parent_call_id,
        }

    def _block(
        self, manager: Any, section: Any, final: SectionPhase | None
    ) -> dict[str, Any] | None:
        identity = self._identity(section)
        if section.type is OutputType.TEXT:
            if not section.content.strip():
                return None
            done = final is not None or section.complete
            return {
                "id": identity,
                "kind": "assistant",
                "text": section.content,
                "phase": "complete" if done else "live",
            }
        if section.type is OutputType.REASONING:
            if not section.content.strip():
                return None
            done = final is not None or section.complete
            return {
                "id": identity,
                "kind": "reasoning",
                "text": section.content,
                "phase": "complete" if done else "live",
            }
        if section.type is OutputType.TOOL_CALL and section.tool_tracker is not None:
            return self._tool(manager, section, final)
        if section.type is OutputType.TOOL_OUTPUT:
            if section.tool_tracker is not None:
                return None  # The result is part of its call's block.
            return tool_block(
                identity,
                name="",
                inputs=None,
                output=section.content,
                status="unknown",
                call_id=section.source_id,
            )
        if section.type is OutputType.SUBAGENT_GROUP and section.subagent_group is not None:
            return self._agents(manager, section, final)
        if section.type is OutputType.NOTICE:
            return {"id": identity, "kind": "notice", "text": section.content, "level": "info"}
        return None

    def sync(self, manager: Any, *, final: SectionPhase | None = None) -> None:
        if self.finished:
            return
        order: list[str] = []
        tools = 0
        for section in list(manager.sections):
            block = self._block(manager, section, final)
            if block is None:
                continue
            identity = block["id"]
            previous = self._sent.get(identity)
            after = order[-1] if order else None
            order.append(identity)
            tools += block["kind"] == "tool"
            if previous == block:
                continue
            if (
                previous is not None
                and block["kind"] in {"assistant", "reasoning"}
                and block["phase"] == previous["phase"]
                and block["text"].startswith(previous["text"])
            ):
                self._emit(
                    "block", op="append", id=identity, text=block["text"][len(previous["text"]) :]
                )
            elif previous is None:
                self._emit("block", op="put", block=block, turn=self.turn_id, after=after)
            else:
                self._emit("block", op="put", block=block, turn=self.turn_id)
            self._sent[identity] = block
        self.tool_calls = tools
        for identity in [key for key in self._sent if key not in order]:
            # A section the display manager retired (for example a superseded
            # empty text run) must not stay on screen.
            del self._sent[identity]
            self._emit("block", op="remove", id=identity)
        known = [identity for identity in self._order if identity in self._sent]
        if known != [identity for identity in order if identity in known]:
            self._emit("block", op="order", turn=self.turn_id, ids=order)
        self._order = order

    def finish(self, manager: Any, phase: SectionPhase, *, notice: str | None = None) -> None:
        if self.finished:
            return
        if manager is not None:
            self.sync(manager, final=phase)
        self.finished = True
        if phase is SectionPhase.CANCELLED:
            notice = INTERRUPTED_TEXT
        if notice:
            level = {"failed": "error", "cancelled": "warning"}.get(phase.value, "info")
            self._emit(
                "block",
                op="put",
                turn=self.turn_id,
                block={
                    "id": f"{self.turn_id}:outcome",
                    "kind": "notice",
                    "text": notice,
                    "level": level,
                },
            )


class WebStream:
    """The scheduler's streaming port for one turn (``StreamingOutputUI``)."""

    def __init__(self, host: Any, turn_id: str) -> None:
        self.host = host
        self.turn_id = turn_id
        self.projector = StreamProjector(host.emit, turn_id)
        self.final_content: Any = None
        self.final_text: str | None = None
        self.cancel_callback: Callable[[], None] | None = None
        self.outcome: SectionPhase | None = None
        self.cancel_requested = False
        self.ended = False
        self._manager: Any = None
        self._timer: asyncio.TimerHandle | None = None

    def current(self) -> bool:
        return not self.ended and not self.host.closed and self.host.active_stream is self

    def mark_failed(self) -> None:
        if self.outcome is not SectionPhase.CANCELLED:
            self.outcome = SectionPhase.FAILED

    def update_sections(self, manager: Any) -> None:
        if not self.current():
            return
        if self._manager is not None and self._manager is not manager:
            # A retried attempt starts a fresh display; keep the earlier one's
            # blocks as they ended and continue with new identities.
            self.flush_sections()
            self.projector.finish(self._manager, SectionPhase.FAILED)
            self.projector = StreamProjector(self.host.emit, self.turn_id)
        self._manager = manager
        if self._timer is None:
            # Coalesce token-level updates into about thirty frames a second.
            self._timer = asyncio.get_running_loop().call_later(1 / 30, self.flush_sections)

    def flush_sections(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self.current() and self._manager is not None:
            self.projector.sync(self._manager)

    def finish_sections(
        self, phase: SectionPhase = SectionPhase.COMPLETE, *, notice: str | None = None
    ) -> None:
        if not self.current() or self.projector.finished:
            return
        self.outcome = phase
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.projector.finish(self._manager, phase, notice=notice)
        # A truthy final content tells the session flow this turn is presented.
        self.final_content = True

    def set_final_text(self, text: str) -> None:
        if self.current():
            self.final_text = text

    def set_cancel_callback(self, callback: Callable[[], None] | None) -> None:
        if self.current():
            self.cancel_callback = callback

    def request_cancel(self) -> bool:
        if not self.current() or self.cancel_callback is None:
            return False
        self.cancel_requested = True
        self.cancel_callback()
        return True

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.ended = True
        self.cancel_callback = None
