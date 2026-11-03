"""Project existing display sections into immutable, source-owned UI blocks.

No SDK parsing, tool execution, permission decisions or persistence live here.
The display manager supplies identities and content; only the Host writes and
acknowledges terminal history.

Presentation grouping (§11.3) happens here, never in the display manager:
consecutive read-only tools of one turn become one ``Explored`` block, and a
plan update that is immediately superseded by another is replaced while it is
still live. Such blocks stay live while they are the turn's trailing output so
they can still grow; anything that follows (or the end of the turn) seals them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any

from rich.console import Group
from rich.text import Text

from koder_agent.core.streaming_display import OutputType

from . import theme
from .contracts import Retention, SectionKey, SectionKind, SectionPhase, SectionSnapshot
from .markdown import MarkdownStream, render_markdown
from .segments import sanitize_text

logger = logging.getLogger(__name__)

_TRUNCATED = re.compile(r"\.\.\.\[truncated \d+ (?:characters|chars)\]\.\.\.")
LITERAL_RETAINED_CHARS = 64 * 1024
READ_ONLY_TOOLS = frozenset({"read_file", "list_directory", "glob_search", "grep_search"})
PLAN_TOOLS = frozenset({"todo_write"})
_TERMINAL_AGENT = frozenset({"completed", "failed", "cancelled", "awaiting_approval"})
_TASK_HEADER = re.compile(r"^## Task (\d+): .*$", re.MULTILINE)
_SINGLE_TASK = re.compile(r"\ADelegated task .* completed successfully:\n\n", re.DOTALL)


@dataclass(frozen=True)
class SectionContent:
    """A width-independent content snapshot shared by live/final/details."""

    kind: SectionKind
    text: str
    name: str = ""
    inputs: dict | None = None
    source_id: str | None = None
    status: str = "completed"
    retention: Retention = Retention.UNKNOWN
    duration: float | None = None
    summary: str | None = None
    agents: tuple[dict, ...] = ()
    literal: bool = False
    local_truncated: bool = False
    # Explored group members (read-only tools), each a plain mapping.
    members: tuple[dict, ...] = field(default=())
    # Parent tool result shown with a subagent group when no per-agent answer.
    result: str | None = None

    def retain_literal_prefix(self) -> SectionContent:
        """Keep a bounded shell/command source without changing caller data.

        This is a character-count retention bound, not the separate 64 KiB
        rendered-detail budget or an assertion about upstream availability.
        """
        if (
            self.kind not in {SectionKind.SHELL, SectionKind.COMMAND}
            or len(self.text) <= LITERAL_RETAINED_CHARS
        ):
            return self
        return replace(self, text=self.text[:LITERAL_RETAINED_CHARS], local_truncated=True)

    def render_section(self, width: int, *, detail: bool = False):
        if self.literal or self.kind in {SectionKind.SHELL, SectionKind.COMMAND}:
            from .panels.tools import render_result

            return render_result(
                self.text, width=width, detail=detail, local_truncated=self.local_truncated
            )
        if self.agents:
            from .panels.agents import render_agents

            return render_agents(self.agents, width=width, detail=detail, result=self.result)
        if self.members:
            from .panels.tools import render_explored

            return render_explored(self.members, width=width, detail=detail)
        if self.kind is SectionKind.TOOL:
            from .panels.tools import render_tool

            return render_tool(
                self.name or "Tool output",
                inputs=self.inputs,
                output=self.text or None,
                status=self.status,
                call_id=self.source_id,
                duration=self.duration,
                width=width,
                detail=detail,
                retention=self.retention.value,
                summary=self.summary,
            )
        if self.kind is SectionKind.ASSISTANT:
            return render_markdown(self.text)
        if self.kind is SectionKind.REASONING:
            muted = theme.rich_style("muted")
            if detail:
                return Group(
                    Text("Reasoning supplied by provider", style=muted),
                    Text(sanitize_text(self.text), style=muted),
                )
            # Retain provider-supplied material in details, not a fake summary
            # of private reasoning or an unbounded wall of thinking by default.
            return Text("Reasoning · Ctrl+O for supplied details", style=muted)
        style = (
            theme.rich_style("error")
            if self.status in {"failed", "interrupted"}
            else theme.rich_style("warning")
            if self.status == "cancelled"
            else ""
        )
        return Text(sanitize_text(self.text), style=style)


def _agent_answers(output: str, count: int) -> dict[int, str]:
    """Per-child final answers from ``task_delegate``'s report, keyed by order."""
    if not output:
        return {}
    if count == 1:
        single = _SINGLE_TASK.match(output)
        return {0: output[single.end() :].strip("\n")} if single else {}
    parts = _TASK_HEADER.split(output)
    answers: dict[int, str] = {}
    for index in range(1, len(parts) - 1, 2):
        answers[int(parts[index]) - 1] = parts[index + 1].strip("\n")
    return answers


@dataclass
class _AgentClock:
    start: float
    end: float | None = None
    tools: list[str] = field(default_factory=list)
    last_tool: str | None = None


class StreamingPresentationAdapter:
    def __init__(self, host: Any, turn_id: str) -> None:
        self.host = host
        self.owner = host.state.owner
        self.turn_id = turn_id
        self._markdown: dict[str, MarkdownStream] = {}
        self._contents: dict[SectionKey, SectionContent] = {}
        self._phases: dict[SectionKey, SectionPhase] = {}
        self._revisions: dict[SectionKey, int] = {}
        self._manager: Any = None
        self.finished = False
        self._tails: dict[str, int] = {}
        self._literal_keys: dict[str, str] = {}
        self._literal = False
        # Presentation clock (injectable for tests) and the intervals during
        # which the user was answering an interaction (approval): tool and
        # agent elapsed times exclude that wait.
        self._clock = time.monotonic
        self._pauses: list[list[float | None]] = []
        self._group_members: dict[str, tuple[str, ...]] = {}
        self._agent_clocks: dict[tuple[str, str], _AgentClock] = {}
        self._tick_handle: asyncio.TimerHandle | None = None

    def _put(
        self,
        identity: str,
        content: SectionContent,
        phase: SectionPhase,
    ) -> None:
        key = SectionKey(self.turn_id, identity)
        previous = self._contents.get(key)
        if previous == content and self._phases.get(key) is phase:
            return
        # An already sealed block is immutable. Upstream terminal duplicates
        # are harmless; unexpected late mutation is not printed a second time.
        if self._phases.get(key, SectionPhase.LIVE).terminal:
            return
        revision = self._revisions.get(key, -1) + 1
        snapshot = SectionSnapshot(
            self.owner,
            key,
            revision,
            content.kind,
            content.text,
            phase,
            source_id=content.source_id,
            retention=content.retention,
        )
        self.host.apply_section(snapshot, content)
        self._contents[key], self._phases[key], self._revisions[key] = content, phase, revision

    def _discard(self, identity: str) -> None:
        key = SectionKey(self.turn_id, identity)
        if key in self._contents and self.host.state.discard_live(key):
            self.host._renderables.pop(key, None)
            self._contents.pop(key, None)
            self._phases.pop(key, None)

    # --- time ---------------------------------------------------------------

    def _observe_pause(self, now: float) -> None:
        waiting = getattr(self.host.state, "interaction", None) is not None
        open_pause = bool(self._pauses) and self._pauses[-1][1] is None
        if waiting and not open_pause:
            self._pauses.append([now, None])
        elif not waiting and open_pause:
            self._pauses[-1][1] = now

    def _active(self, start: float, end: float, now: float) -> float:
        paused = 0.0
        for pause_start, pause_end in self._pauses:
            stop = now if pause_end is None else pause_end
            paused += max(0.0, min(end, stop) - max(start, pause_start))
        return max(0.0, end - start - paused)

    def _tool_duration(self, tracker: Any, now: float) -> float | None:
        started = getattr(tracker, "started_at", None)
        if not isinstance(started, (int, float)):
            return None
        finished = tracker.finished_at
        if finished is not None:
            return self._active(started, finished, now)
        # Whole seconds while running: a new revision at most once per second.
        return float(math.floor(self._active(started, now, now)))

    def _schedule_tick(self) -> None:
        if self._tick_handle is not None or self.finished:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._tick_handle = loop.call_later(1.0, self._tick)

    def _cancel_tick(self) -> None:
        if self._tick_handle is not None:
            self._tick_handle.cancel()
            self._tick_handle = None

    def _tick(self) -> None:
        """Advance live elapsed timers when no source event arrives."""
        self._tick_handle = None
        if self.finished or self._literal or self._manager is None:
            return
        stream = getattr(self.host, "active_stream", self)
        if stream is not self and getattr(stream, "semantic_adapter", None) is not self:
            return  # This turn's stream is no longer the host's active stream.
        try:
            self.sync(self._manager)
        except Exception:
            # The next host flush meets the same fault and degrades normally.
            logger.debug("Live timer projection failed", exc_info=True)

    # --- grouping -----------------------------------------------------------

    def _plan(
        self, sections: list[Any]
    ) -> tuple[dict[str, list[Any]], dict[str, str], set[str], dict[str, bool]]:
        """Explored runs, their leaders, superseded plan blocks, trailing state."""
        runs: dict[str, list[Any]] = {}
        leader_of: dict[str, str] = {}
        superseded: set[str] = set()
        trailing: dict[str, bool] = {}
        run: list[Any] | None = None
        pending_plan: str | None = None
        holders: list[str] = []  # blocks that stay live while nothing follows
        for section in sections:
            tracker = section.tool_tracker
            if section.type is OutputType.TOOL_OUTPUT and tracker is not None:
                continue
            if section.type in {OutputType.TEXT, OutputType.REASONING} and not (
                section.type is OutputType.TEXT and section.content.strip()
            ):
                continue
            if section.type is OutputType.TOOL_CALL and tracker is not None:
                if tracker.tool_name in READ_ONLY_TOOLS:
                    leader = run[0].section_id if run else None
                    sealed = (
                        leader is not None
                        and self._phases.get(
                            SectionKey(self.turn_id, leader), SectionPhase.LIVE
                        ).terminal
                    )
                    if run and not (
                        sealed and section.section_id not in self._group_members.get(leader, ())
                    ):
                        run.append(section)
                    else:
                        run = [section]
                        runs[section.section_id] = run
                        holders.append(section.section_id)
                    leader_of[section.section_id] = run[0].section_id
                    pending_plan = None
                    continue
                if tracker.tool_name in PLAN_TOOLS:
                    if pending_plan is not None:
                        superseded.add(pending_plan)
                    pending_plan = section.section_id
                    holders.append(section.section_id)
                    run = None
                    continue
            # Anything else ends runs and seals trailing holders.
            for holder in holders:
                trailing[holder] = False
            holders, run, pending_plan = [], None, None
        for holder in holders:
            trailing[holder] = True
        # Only the last plan block of a consecutive chain can still trail.
        for identity in superseded:
            trailing[identity] = False
        return runs, leader_of, superseded, trailing

    def _tool_state(
        self, manager: Any, tracker: Any, final_phase: SectionPhase | None
    ) -> tuple[str, SectionPhase]:
        if getattr(tracker, "rejected", False) is True:
            return "rejected", SectionPhase.COMPLETE
        if tracker.completed:
            failed = manager._is_error_output(tracker.output or "", tracker.tool_name)
            return (
                ("failed", SectionPhase.FAILED) if failed else ("completed", SectionPhase.COMPLETE)
            )
        if getattr(tracker, "awaiting_approval", False) is True:
            return "awaiting_approval", SectionPhase.COMPLETE
        phase = final_phase or SectionPhase.LIVE
        status = {
            SectionPhase.LIVE: "running",
            SectionPhase.COMPLETE: "interrupted",
            SectionPhase.FAILED: "interrupted",
            SectionPhase.CANCELLED: "cancelled",
        }[phase]
        return status, phase

    def _tool_content(self, manager: Any, tracker: Any, status: str, now: float) -> SectionContent:
        output = tracker.output or ""
        return SectionContent(
            SectionKind.TOOL,
            output,
            name=tracker.tool_name,
            inputs=dict(tracker.inputs) if tracker.inputs else None,
            source_id=tracker.call_id,
            status=status,
            retention=(Retention.TRUNCATED if _TRUNCATED.search(output) else Retention.UNKNOWN),
            duration=self._tool_duration(tracker, now),
        )

    def _agents(
        self, manager: Any, group: Any, now: float, final_phase: SectionPhase | None = None
    ) -> tuple[tuple[dict, ...], str | None]:
        parent = manager.active_tool_calls.get(group.parent_call_id)
        result = parent.output if parent is not None and parent.completed else None
        answers = _agent_answers(result or "", len(group.agents))
        rows = []
        for agent in group.agents.values():
            clock = self._agent_clocks.setdefault(
                (group.group_id, agent.agent_id), _AgentClock(start=now)
            )
            if agent.current_tool and agent.current_tool != clock.last_tool:
                clock.tools.append(agent.current_tool)
            clock.last_tool = agent.current_tool
            status = agent.status
            current_tool = agent.current_tool
            if final_phase is not None and status not in _TERMINAL_AGENT:
                # The turn ended first; a child's own terminal event can only
                # arrive after this block is sealed, so seal it like a tool.
                status = "cancelled" if final_phase is SectionPhase.CANCELLED else "interrupted"
                current_tool = None
            if (status in _TERMINAL_AGENT or final_phase is not None) and clock.end is None:
                clock.end = now
            active = self._active(clock.start, clock.end if clock.end is not None else now, now)
            rows.append(
                {
                    "agent_id": agent.agent_id,
                    "label": agent.label,
                    "status": status,
                    "current_tool": current_tool,
                    "tool_uses": agent.tool_uses,
                    "detail": agent.detail,
                    "order": agent.order,
                    "elapsed": active if clock.end is not None else float(math.floor(active)),
                    "tools": tuple(clock.tools),
                    "answer": answers.get(agent.order) if isinstance(agent.order, int) else None,
                }
            )
        return tuple(rows), result

    def sync(self, manager: Any, *, final_phase: SectionPhase | None = None) -> None:
        if self.finished or self.host.closed or self.host.state.owner != self.owner:
            return
        self._manager = manager
        now = self._clock()
        self._observe_pause(now)
        runs, leader_of, superseded, trailing = self._plan(manager.sections)
        order = {section.section_id: index for index, section in enumerate(manager.sections)}
        live_timers = False
        for section in manager.sections:
            identity = section.section_id
            if section.type is OutputType.TEXT:
                self._sync_text(section, final_phase)
                continue
            key = SectionKey(self.turn_id, identity)
            if self._phases.get(key, SectionPhase.LIVE).terminal:
                continue
            if section.type is OutputType.TOOL_CALL and section.tool_tracker is not None:
                tracker = section.tool_tracker
                if identity in superseded:
                    self._discard(identity)
                    continue
                leader = leader_of.get(identity)
                if leader is not None and leader != identity:
                    continue  # Rendered inside its Explored group.
                members = runs.get(identity, [section])
                holds = trailing.get(identity, False) and final_phase is None
                if len(members) > 1:
                    live_timers |= self._sync_group(
                        manager, identity, members, holds, final_phase, now
                    )
                    continue
                status, phase = self._tool_state(manager, tracker, final_phase)
                if phase.terminal and holds:
                    phase = SectionPhase.LIVE  # May still grow or be replaced.
                live_timers |= status == "running"
                self._put(identity, self._tool_content(manager, tracker, status, now), phase)
                if phase.terminal and len(members) == 1 and identity in runs:
                    self._group_members[identity] = (identity,)
            elif section.type is OutputType.TOOL_OUTPUT:
                if section.tool_tracker is not None:
                    continue  # Same call's result is already in its tool block.
                self._put(
                    identity,
                    SectionContent(
                        SectionKind.TOOL,
                        section.content,
                        source_id=section.source_id,
                        status="unknown",
                    ),
                    SectionPhase.COMPLETE,
                )
            elif section.type is OutputType.SUBAGENT_GROUP and section.subagent_group is not None:
                group = section.subagent_group
                agents, result = self._agents(manager, group, now, final_phase)
                parent = manager.active_tool_calls.get(group.parent_call_id)
                complete = (
                    parent is not None
                    and parent.completed
                    and all(row["status"] in _TERMINAL_AGENT for row in agents)
                )
                live_timers |= not complete
                self._put(
                    identity,
                    SectionContent(
                        SectionKind.NOTICE,
                        json.dumps(agents, ensure_ascii=False),
                        source_id=group.group_id,
                        agents=agents,
                        result=result,
                    ),
                    final_phase or (SectionPhase.COMPLETE if complete else SectionPhase.LIVE),
                )
            elif section.type is OutputType.REASONING:
                self._put(
                    identity,
                    SectionContent(
                        SectionKind.REASONING, section.content, source_id=section.reasoning_key
                    ),
                    final_phase
                    or (SectionPhase.COMPLETE if section.complete else SectionPhase.LIVE),
                )
            elif section.type is OutputType.NOTICE:
                self._put(
                    identity,
                    SectionContent(
                        SectionKind.NOTICE, section.content, source_id=section.source_id
                    ),
                    SectionPhase.COMPLETE,
                )

        self.host.state.order_pending_turn(self.turn_id, order)
        if live_timers and final_phase is None:
            self._schedule_tick()

    def _sync_group(
        self,
        manager: Any,
        identity: str,
        members: list[Any],
        holds: bool,
        final_phase: SectionPhase | None,
        now: float,
    ) -> bool:
        rows = []
        running = False
        for member in members:
            tracker = member.tool_tracker
            status, _ = self._tool_state(manager, tracker, final_phase)
            running |= status == "running"
            rows.append(
                {
                    "name": tracker.tool_name,
                    "inputs": dict(tracker.inputs) if tracker.inputs else None,
                    "output": tracker.output or "",
                    "status": status,
                    "call_id": tracker.call_id,
                    "duration": self._tool_duration(tracker, now),
                }
            )
        # Final sync maps unfinished members to cancelled/interrupted, so a
        # finished turn never leaves the group live.
        phase = SectionPhase.LIVE if running or holds else SectionPhase.COMPLETE
        text = "\n".join(f"{row['name']}: {row['output']}" for row in rows)
        leader = members[0].tool_tracker
        self._put(
            identity,
            SectionContent(
                SectionKind.TOOL,
                text,
                name="Explored",
                source_id=leader.call_id,
                status="running" if running else "completed",
                members=tuple(rows),
            ),
            phase,
        )
        if phase.terminal:
            self._group_members[identity] = tuple(member.section_id for member in members)
        return running

    def _sync_text(self, section: Any, final_phase: SectionPhase | None) -> None:
        identity = section.section_id
        stream = self._markdown.setdefault(identity, MarkdownStream())
        update = stream.update(
            section.content, final=bool(final_phase is not None or section.complete)
        )
        current_indices = {block.index for block in update.committed}
        if update.tail is not None:
            current_indices.add(update.tail.index)
        old_tail = self._tails.pop(identity, None)
        if old_tail is not None and old_tail not in current_indices:
            key = SectionKey(self.turn_id, f"{identity}:{old_tail}")
            if self.host.state.discard_live(key):
                self.host._renderables.pop(key, None)
                self._contents.pop(key, None)
                self._phases.pop(key, None)
                # A literal tail may reuse this numeric identity.
                # Retain its revision so cached live fragments cannot
                # masquerade as the replacement/final source.
        for block in update.committed:
            self._put(
                f"{identity}:{block.index}",
                SectionContent(SectionKind.ASSISTANT, block.source, retention=Retention.COMPLETE),
                SectionPhase.COMPLETE,
            )
        if update.tail is not None:
            self._tails[identity] = update.tail.index
            self._put(
                f"{identity}:{update.tail.index}",
                SectionContent(
                    SectionKind.ASSISTANT, update.tail.source, retention=Retention.COMPLETE
                ),
                SectionPhase.LIVE,
            )

    def literal_sync(self, manager: Any, *, final_phase: SectionPhase | None = None) -> None:
        """Fail soft without reprinting any already sealed source prefix."""
        if self.host.closed or self.host.state.owner != self.owner:
            return
        self._manager = manager
        self._literal = True
        for section in manager.sections:
            identity = section.section_id
            if section.type is OutputType.TEXT:
                prefix_keys = sorted(
                    (
                        key
                        for key in self._contents
                        if key.section_id.startswith(identity + ":")
                        and self._phases[key].terminal
                        and key.section_id != self._literal_keys.get(identity)
                    ),
                    key=lambda key: int(key.section_id.rpartition(":")[2]),
                )
                prefix = "".join(self._contents[key].text for key in prefix_keys)
                for key in tuple(self._contents):
                    if (
                        key.section_id.startswith(identity + ":")
                        and key.section_id != self._literal_keys.get(identity)
                        and self.host.state.discard_live(key)
                    ):
                        self.host._renderables.pop(key, None)
                        self._contents.pop(key, None)
                        self._phases.pop(key, None)
                        # Reusing the slot must advance past its cached revision.
                suffix = self._literal_keys.setdefault(
                    identity,
                    f"{identity}:{1 + max((int(key.section_id.rpartition(':')[2]) for key in prefix_keys), default=-1)}",
                )
                text = (
                    section.content[len(prefix) :]
                    if section.content.startswith(prefix)
                    else ("[Source replacement after committed history]\n" + section.content)
                )
                self._put(
                    suffix,
                    SectionContent(
                        SectionKind.ASSISTANT, text, literal=True, retention=Retention.COMPLETE
                    ),
                    final_phase
                    or (SectionPhase.COMPLETE if section.complete else SectionPhase.LIVE),
                )
                continue
            if section.type is OutputType.TOOL_OUTPUT and section.tool_tracker is not None:
                continue
            text, source = section.content, section.source_id
            complete = section.complete
            kind = SectionKind.NOTICE
            if section.type is OutputType.TOOL_CALL and section.tool_tracker is not None:
                tracker = section.tool_tracker
                kind, source, complete = SectionKind.TOOL, tracker.call_id, tracker.completed
                text = f"{tracker.tool_name}\n{tracker.output or '(result not yet available)'}"
            elif section.type is OutputType.TOOL_OUTPUT:
                kind = SectionKind.TOOL
            elif section.type is OutputType.SUBAGENT_GROUP and section.subagent_group is not None:
                source = section.subagent_group.group_id
                text = "\n".join(
                    f"{agent.label} ({agent.agent_id}): {agent.status}"
                    for agent in section.subagent_group.agents.values()
                )
            elif section.type is OutputType.REASONING:
                kind, source = SectionKind.REASONING, section.reasoning_key
            self._put(
                identity,
                SectionContent(kind, text, source_id=source, literal=True),
                SectionPhase.COMPLETE if complete else (final_phase or SectionPhase.LIVE),
            )
        self.host.state.order_pending_turn(
            self.turn_id,
            {section.section_id: index for index, section in enumerate(manager.sections)},
        )

    def finish(
        self,
        phase: SectionPhase = SectionPhase.COMPLETE,
        *,
        notice: str | None = None,
        literal: bool = False,
    ) -> None:
        if self.finished:
            return
        self._cancel_tick()
        if self._manager is not None:
            if literal:
                self.literal_sync(self._manager, final_phase=phase)
            else:
                self.sync(self._manager, final_phase=phase)
        if notice:
            # A cancelled turn ends with the ■ interrupt line, which the symbol
            # table always draws in the error color (§11.2).
            status = "interrupted" if phase is SectionPhase.CANCELLED else phase.value
            self._put(
                "turn-outcome",
                SectionContent(SectionKind.NOTICE, notice, status=status, literal=literal),
                phase,
            )
        self.finished = True
        self._cancel_tick()
