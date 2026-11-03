"""Comprehensive streaming display manager for interleaved tool calls and text output."""

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from rich.console import Console, Group
from rich.syntax import Syntax
from rich.text import Text

from .display_context import SubagentDisplayEvent
from .queued_input import strip_queued_input_from_tool_output

TODO_TOOL_NAMES = {"todo_read", "todo_write"}
MAX_VISIBLE_SUBAGENTS = 4
MIN_DETAILED_SUBAGENT_HEIGHT = 16


class OutputType(Enum):
    """Types of output sections."""

    TEXT = "text"
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    TOOL_OUTPUT = "tool_output"
    SUBAGENT_GROUP = "subagent_group"
    NOTICE = "notice"


@dataclass
class ToolCallTracker:
    """Track a tool call and its associated data."""

    tool_name: str
    call_id: Optional[str] = None
    inputs: Optional[Dict[str, Any]] = None
    output: Optional[str] = None
    completed: bool = False
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    awaiting_approval: bool = False
    rejected: bool = False


@dataclass
class SubagentActivityTracker:
    """Compact state for one child run displayed by the parent TUI."""

    agent_id: str
    label: str
    order: Optional[int] = None
    status: str = "running"
    current_tool: Optional[str] = None
    tool_uses: int = 0
    detail: Optional[str] = None


@dataclass
class SubagentActivityGroup:
    """A batch of child runs launched by one parent orchestration tool."""

    group_id: str
    parent_call_id: Optional[str] = None
    agents: Dict[str, SubagentActivityTracker] = field(default_factory=dict)


@dataclass
class OutputSection:
    """Represents a section of output (text or tool)."""

    type: OutputType
    content: str = ""
    tool_tracker: Optional[ToolCallTracker] = None
    reasoning_key: Optional[str] = None
    reasoning_kind: str = "summary"
    subagent_group: Optional[SubagentActivityGroup] = None
    complete: bool = False
    section_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    source_id: str | None = None


class StreamingDisplayManager:
    """Manages the state and display of streaming output with interleaved tool calls and text."""

    def __init__(self, console: Console):
        self.console = console

        # State tracking
        self.pending_tool_calls = 0  # Counter for tool calls awaiting outputs
        self.sections: List[OutputSection] = []  # All output sections in order
        self.current_text_section: Optional[OutputSection] = None
        self.active_tool_calls: Dict[str, ToolCallTracker] = {}  # Track by call_id
        self.reasoning_sections: Dict[str, OutputSection] = {}
        self.subagent_groups: Dict[str, SubagentActivityGroup] = {}

        # Text streaming by output_index
        self.text_streams: Dict[int, str] = {}

        # Display state
        self.display_lines: List[str] = []
        # The semantic next renderer cannot attach an uncorrelated output to
        # an arbitrary parallel tool. Plain output keeps its compatibility
        # projection.
        self.strict_identity = False

    def handle_text_delta(self, output_index: int, delta_text: str) -> bool:
        """
        Handle streaming text delta. Returns True if display should be updated.
        """
        if delta_text:
            # Initialize stream if needed
            if output_index not in self.text_streams:
                self.text_streams[output_index] = ""

            # Append delta
            self.text_streams[output_index] += delta_text

            # If no pending tool calls, we can stream this text immediately
            if self.pending_tool_calls == 0 or self.strict_identity:
                self._ensure_current_text_section()
                # Use only the current accumulated text (fresh start after tools)
                if self.current_text_section is not None:
                    self.current_text_section.content = "".join(self.text_streams.values())
                return True
            else:
                # If tools are pending, don't display text yet - just accumulate
                return False

        return False

    def handle_reasoning_delta(
        self,
        item_id: Optional[str],
        output_index: int,
        delta_text: str,
        *,
        kind: str = "summary",
        part_index: int = 0,
    ) -> bool:
        """Handle streaming reasoning deltas. Returns True if display should update."""

        if not delta_text:
            return False

        section = self._ensure_reasoning_section(
            item_id,
            output_index,
            kind=kind,
            part_index=part_index,
        )
        section.content += delta_text
        return True

    def handle_reasoning_done(
        self,
        item_id: Optional[str],
        output_index: int,
        text: str,
        *,
        kind: str = "summary",
        part_index: int = 0,
    ) -> bool:
        """Finalize a reasoning section with the provider's completed text."""

        if not text:
            return False

        section = self._ensure_reasoning_section(
            item_id,
            output_index,
            kind=kind,
            part_index=part_index,
        )
        section.content = text
        section.complete = True
        return True

    def handle_reasoning_item(self, raw_item: Any, *, mode: str = "summary") -> bool:
        """Render final reasoning item content when no useful deltas were displayed."""

        if raw_item is None or mode == "off":
            return False

        item_id = (
            raw_item.get("id") if isinstance(raw_item, dict) else getattr(raw_item, "id", None)
        )
        changed = False

        summary_parts = (
            raw_item.get("summary")
            if isinstance(raw_item, dict)
            else getattr(raw_item, "summary", None)
        )
        for index, part in enumerate(summary_parts or []):
            text = part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
            text = text or ""
            if text:
                changed = (
                    self.handle_reasoning_done(
                        item_id,
                        0,
                        text,
                        kind="summary",
                        part_index=index,
                    )
                    or changed
                )

        if mode == "full":
            content_parts = (
                raw_item.get("content")
                if isinstance(raw_item, dict)
                else getattr(raw_item, "content", None)
            )
            for index, part in enumerate(content_parts or []):
                text = part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
                text = text or ""
                if text:
                    changed = (
                        self.handle_reasoning_done(
                            item_id,
                            0,
                            text,
                            kind="text",
                            part_index=index,
                        )
                        or changed
                    )

        return changed

    def handle_tool_called(self, tool_call_item, call_id: Optional[str] = None) -> bool:
        """
        Handle tool call event from ToolCallItem. Returns True if display should be updated.
        """
        # Extract tool information from the item
        if hasattr(tool_call_item, "raw_item") and hasattr(tool_call_item.raw_item, "name"):
            tool_name = tool_call_item.raw_item.name

            # Extract inputs from arguments if available
            inputs = None
            if hasattr(tool_call_item.raw_item, "arguments"):
                try:
                    import json

                    inputs = json.loads(tool_call_item.raw_item.arguments)
                except Exception:
                    inputs = {"arguments": tool_call_item.raw_item.arguments}

            # Use tool call ID if available - try multiple attributes
            actual_call_id = (
                getattr(tool_call_item.raw_item, "call_id", None)
                or getattr(tool_call_item.raw_item, "id", None)
                or call_id
                or (None if self.strict_identity else tool_name)
            )
        else:
            tool_name = str(tool_call_item)
            inputs = None
            actual_call_id = call_id or (None if self.strict_identity else tool_name)

        if (
            self.strict_identity
            and actual_call_id is not None
            and actual_call_id in self.active_tool_calls
        ):
            return False

        # Increment pending counter
        self.pending_tool_calls += 1

        # Create tool tracker
        tracker = ToolCallTracker(tool_name=tool_name, call_id=actual_call_id, inputs=inputs)

        # Store tracker
        self.active_tool_calls[actual_call_id or uuid.uuid4().hex] = tracker

        # Finalize current text section if any and clear text streams
        if self.current_text_section and self.current_text_section.content.strip():
            self.current_text_section.complete = True

        # Reset current text section so new text after tools will start fresh
        self.current_text_section = None

        # Clear text streams when starting tool calls - we'll start fresh after tools complete
        self.text_streams.clear()

        # Create a preliminary tool call section for immediate feedback
        tool_section = OutputSection(type=OutputType.TOOL_CALL, tool_tracker=tracker)
        self.sections.append(tool_section)
        if actual_call_id is not None:
            self._move_subagent_groups_after_parent(actual_call_id)

        return True  # Allow display update for immediate tool call feedback

    def handle_tool_approval(self, item) -> bool:
        call_id = item.call_id
        tracker = self.active_tool_calls.get(call_id)
        if tracker is not None and tracker.awaiting_approval:
            return False
        if tracker is None:
            try:
                inputs = json.loads(item.arguments or "{}")
            except (ValueError, TypeError):
                inputs = {"arguments": item.arguments}
            tracker = ToolCallTracker(tool_name=item.name or "tool", call_id=call_id, inputs=inputs)
            self.active_tool_calls[call_id] = tracker
            self.sections.append(OutputSection(type=OutputType.TOOL_CALL, tool_tracker=tracker))
        else:
            self.pending_tool_calls = max(0, self.pending_tool_calls - 1)
        tracker.awaiting_approval = True
        tracker.finished_at = time.monotonic()
        return True

    def handle_tool_output(self, tool_output_item, call_id: Optional[str] = None) -> bool:
        """
        Handle tool output event from ToolCallOutputItem. Returns True if display should be updated.
        """
        # Extract output information from the item
        output = ""
        actual_call_id = call_id

        # Try multiple ways to extract output
        if hasattr(tool_output_item, "output") and tool_output_item.output:
            output = str(tool_output_item.output)
        if not output and hasattr(tool_output_item, "raw_item"):
            if hasattr(tool_output_item.raw_item, "output") and tool_output_item.raw_item.output:
                output = str(tool_output_item.raw_item.output)
            elif isinstance(tool_output_item.raw_item, dict) and tool_output_item.raw_item.get(
                "output"
            ):
                output = str(tool_output_item.raw_item["output"])
        output = strip_queued_input_from_tool_output(output)

        # Try multiple ways to extract call_id
        if hasattr(tool_output_item, "tool_call_id"):
            actual_call_id = tool_output_item.tool_call_id
        elif hasattr(tool_output_item, "raw_item"):
            if isinstance(tool_output_item.raw_item, dict):
                actual_call_id = tool_output_item.raw_item.get(
                    "call_id"
                ) or tool_output_item.raw_item.get("tool_call_id")
            elif hasattr(tool_output_item.raw_item, "call_id"):
                actual_call_id = tool_output_item.raw_item.call_id
            elif hasattr(tool_output_item.raw_item, "tool_call_id"):
                actual_call_id = tool_output_item.raw_item.tool_call_id

        # Find the tracker - multiple strategies
        tracker = None

        # Strategy 1: Exact call_id match
        if actual_call_id and actual_call_id in self.active_tool_calls:
            tracker = self.active_tool_calls[actual_call_id]

        # Strategy 2: Find oldest uncompleted tracker (FIFO)
        if not tracker and not self.strict_identity:
            oldest_time = float("inf")
            for call_id, t in self.active_tool_calls.items():
                if not t.completed:
                    # Use list index as rough timestamp
                    for i, section in enumerate(self.sections):
                        if (
                            section.type == OutputType.TOOL_CALL
                            and section.tool_tracker
                            and section.tool_tracker.call_id == call_id
                        ):
                            if i < oldest_time:
                                oldest_time = i
                                tracker = t
                            break

        # Find the position of the corresponding tool call section
        tool_call_index = -1
        if tracker:
            if self.strict_identity and tracker.completed:
                return False
            tracker.output = output
            tracker.completed = True
            tracker.finished_at = time.monotonic()

            for i, section in enumerate(self.sections):
                if (
                    section.type == OutputType.TOOL_CALL
                    and section.tool_tracker
                    and section.tool_tracker.call_id == tracker.call_id
                ):
                    section.complete = True
                    tool_call_index = i
                    break

        # Create tool output section (even if tracker not found, still show output)
        if output or tracker or (self.strict_identity and actual_call_id is not None):
            output_section = OutputSection(
                type=OutputType.TOOL_OUTPUT,
                content=output,
                tool_tracker=tracker,
                complete=True,
                source_id=actual_call_id,
            )

            # Insert output section right after the corresponding tool call
            if tool_call_index != -1:
                # Keep parent-managed subagent progress between the orchestration
                # call and its final output.
                output_index = self._index_after_subagent_groups(
                    tool_call_index + 1,
                    tracker.call_id,
                )
                self.sections.insert(output_index, output_section)
            else:
                # Fallback: append to end if tool call section not found
                self.sections.append(output_section)

            # Decrement pending counter
            if tracker is not None or not self.strict_identity:
                self.pending_tool_calls = max(0, self.pending_tool_calls - 1)

            # If no more pending tools, prepare for NEW text output (start fresh)
            if self.pending_tool_calls == 0:
                if self.strict_identity:
                    self.finalize_text_sections()
                # Clear accumulated text streams and reset current text section
                self.text_streams.clear()
                self.current_text_section = None  # Force creation of new text section

            return True

        return False

    def handle_subagent_event(self, event: SubagentDisplayEvent) -> bool:
        """Merge child progress into the parent-owned render state."""

        identity = event.identity
        group = self.subagent_groups.get(identity.group_id)
        if group is None:
            group = SubagentActivityGroup(
                group_id=identity.group_id,
                parent_call_id=identity.parent_call_id,
            )
            self.subagent_groups[identity.group_id] = group
            section = OutputSection(
                type=OutputType.SUBAGENT_GROUP,
                subagent_group=group,
            )
            self._insert_subagent_group_section(section, group.parent_call_id)

        agent = group.agents.get(identity.agent_id)
        identity_order = getattr(identity, "order", None)
        if not isinstance(identity_order, int) or isinstance(identity_order, bool):
            identity_order = None
        if agent is None:
            agent = SubagentActivityTracker(
                agent_id=identity.agent_id,
                label=identity.label,
                order=identity_order,
            )
            group.agents[identity.agent_id] = agent
        elif identity_order is not None:
            agent.order = identity_order

        if agent.status in {"completed", "failed", "cancelled", "awaiting_approval"}:
            # Progress emitted late by cleanup cannot resurrect the same run.
            return False

        if event.kind == "tool_started":
            agent.status = "running"
            agent.current_tool = event.tool_name
        elif event.kind == "tool_finished":
            agent.status = "running"
            agent.current_tool = None
            agent.tool_uses += 1
        elif event.kind in {"completed", "failed", "cancelled", "awaiting_approval"}:
            agent.status = event.kind
            agent.current_tool = None
            agent.detail = event.detail
        else:
            agent.status = "running"
        return True

    def handle_notice(self, message: str, *, source_id: str | None = None) -> bool:
        """Append a renderer-owned diagnostic without polluting assistant text."""

        if not message:
            return False
        if (
            self.strict_identity
            and source_id
            and any(
                section.type is OutputType.NOTICE
                and section.source_id == source_id
                and section.content == message
                for section in self.sections
            )
        ):
            return False
        self.sections.append(
            OutputSection(
                type=OutputType.NOTICE, content=message, complete=True, source_id=source_id
            )
        )
        return True

    def _insert_subagent_group_section(
        self,
        section: OutputSection,
        parent_call_id: Optional[str],
    ) -> None:
        """Place progress directly after its parent tool call when possible."""

        if parent_call_id is None:
            self.sections.append(section)
            return

        for index in range(len(self.sections) - 1, -1, -1):
            candidate = self.sections[index]
            if (
                candidate.type == OutputType.TOOL_CALL
                and candidate.tool_tracker is not None
                and candidate.tool_tracker.call_id == parent_call_id
            ):
                insert_at = self._index_after_subagent_groups(index + 1, parent_call_id)
                self.sections.insert(insert_at, section)
                return
        self.sections.append(section)

    def _index_after_subagent_groups(self, index: int, parent_call_id: str) -> int:
        while index < len(self.sections) and self._is_subagent_group_for(
            self.sections[index], parent_call_id
        ):
            index += 1
        return index

    @staticmethod
    def _is_subagent_group_for(section: OutputSection, parent_call_id: str) -> bool:
        group = section.subagent_group
        return (
            section.type == OutputType.SUBAGENT_GROUP
            and group is not None
            and group.parent_call_id == parent_call_id
        )

    def _move_subagent_groups_after_parent(self, parent_call_id: str) -> None:
        """Repair ordering if child events raced ahead of the parent call event."""

        matching = [
            section
            for section in self.sections
            if self._is_subagent_group_for(section, parent_call_id)
        ]
        if not matching:
            return

        matching_ids = {id(section) for section in matching}
        self.sections = [section for section in self.sections if id(section) not in matching_ids]
        for index, section in enumerate(self.sections):
            if (
                section.type == OutputType.TOOL_CALL
                and section.tool_tracker is not None
                and section.tool_tracker.call_id == parent_call_id
            ):
                self.sections[index + 1 : index + 1] = matching
                return

    def _ensure_current_text_section(self):
        """Ensure there's a current text section for streaming."""
        if not self.current_text_section or self.current_text_section.complete:
            self.current_text_section = OutputSection(type=OutputType.TEXT)
            self.sections.append(self.current_text_section)

    def _ensure_reasoning_section(
        self,
        item_id: Optional[str],
        output_index: int,
        *,
        kind: str,
        part_index: int,
    ) -> OutputSection:
        key = f"{kind}:{item_id or output_index}:{part_index}"
        section = self.reasoning_sections.get(key)
        if section is None:
            section = OutputSection(
                type=OutputType.REASONING,
                reasoning_key=key,
                reasoning_kind=kind,
            )
            self.reasoning_sections[key] = section
            self.sections.append(section)
        return section

    def get_display_content(self) -> Union[Group, Text]:
        """Generate the current display content as a string for Rich Live compatibility."""
        renderables = []

        for i, section in enumerate(self.sections):
            if section.type == OutputType.TEXT:
                if section.content.strip():
                    # Add spacing between sections
                    if renderables:
                        renderables.append(Text())

                    # Convert markdown to formatted text for more compact display
                    try:
                        content = section.content.strip()
                        formatted_renderables = self._format_markdown_content(content)
                        renderables.extend(formatted_renderables)
                    except Exception:
                        # Fallback to plain text
                        renderables.append(Text(section.content.strip()))

            elif section.type == OutputType.REASONING:
                if section.content.strip():
                    if renderables:
                        renderables.append(Text())

                    label = "reasoning" if section.reasoning_kind == "text" else "reasoning summary"
                    header = Text()
                    header.append("o ", style="dim cyan")
                    header.append(label, style="dim cyan")
                    renderables.append(header)

                    for line in section.content.strip().split("\n"):
                        if line.strip():
                            body = Text()
                            body.append("  ", style="dim")
                            body.append(line, style="dim")
                            renderables.append(body)

            elif section.type == OutputType.TOOL_CALL:
                if section.tool_tracker:
                    tracker = section.tool_tracker
                    if tracker.tool_name in TODO_TOOL_NAMES:
                        continue

                    # Add spacing between sections
                    if renderables:
                        renderables.append(Text())

                    # Format tool call with simpler display
                    tool_text = Text()
                    tool_text.append("● ", style="green")
                    tool_text.append(tracker.tool_name, style="bold cyan")

                    # Add inputs if available (show all for most tools, limited for write tools)
                    if tracker.inputs:
                        inputs_str = self._format_tool_inputs_for_display(
                            tracker.tool_name, tracker.inputs
                        )
                        if inputs_str:
                            tool_text.append("(")
                            tool_text.append(inputs_str, style="dim")
                            tool_text.append(")")

                    renderables.append(tool_text)

            elif section.type == OutputType.TOOL_OUTPUT:
                # Get tool name for summary generation
                tool_name = section.tool_tracker.tool_name if section.tool_tracker else "unknown"

                if self._has_correlated_subagent_group(section.tool_tracker):
                    continue

                if tool_name in TODO_TOOL_NAMES:
                    todo_renderables = self._format_todo_plan_output(
                        tool_name, section.content, section.tool_tracker
                    )
                    if todo_renderables:
                        if renderables:
                            renderables.append(Text())
                        renderables.extend(todo_renderables)
                    continue

                if section.content:
                    summary = self._generate_smart_summary(tool_name, section.content)
                    is_error = self._is_error_output(section.content, tool_name)

                    # Determine style based on success/failure
                    if is_error:
                        style = "red"
                        arrow_style = "red"
                    else:
                        style = "dim green"
                        arrow_style = "dim green"

                    # Fallback to truncated content if no summary
                    if not summary:
                        summary = section.content.strip()[:80]
                        if len(section.content.strip()) > 80:
                            summary += "..."

                    if summary:
                        # Handle multi-line output with proper alignment
                        summary_lines = summary.split("\n")
                        for i, line in enumerate(summary_lines):
                            if line.strip():  # Skip empty lines
                                output_text = Text()
                                if i == 0:
                                    # First line with arrow
                                    output_text.append("  ╰─ ", style=arrow_style)
                                    output_text.append(line, style=style)
                                else:
                                    # Subsequent lines aligned with first line text
                                    output_text.append(
                                        "     ", style=""
                                    )  # 5 spaces to align with text after "╰─ "
                                    output_text.append(line, style=style)
                                renderables.append(output_text)

                    # Show file diff if this is a file update
                    diff_content = self._extract_diff_content(tool_name, section.content)
                    if diff_content:
                        renderables.extend(diff_content)
                else:
                    # Empty content - show a placeholder
                    output_text = Text()
                    output_text.append("  ╰─ ", style="dim green")
                    output_text.append("(no output)", style="dim")
                    renderables.append(output_text)

            elif section.type == OutputType.SUBAGENT_GROUP and section.subagent_group:
                if renderables:
                    renderables.append(Text())
                renderables.extend(self._format_subagent_group(section.subagent_group))

            elif section.type == OutputType.NOTICE and section.content:
                if renderables:
                    renderables.append(Text())
                renderables.append(Text(section.content, style="dim red"))

        # Return a Group for proper rendering
        if renderables:
            return Group(*renderables)
        else:
            return Text()

    def _format_markdown_content(self, content: str):
        """Format markdown content into Rich renderables for compact display."""
        import re

        renderables = []
        lines = content.split("\n")
        i = 0

        while i < len(lines):
            line = lines[i]

            # Handle code blocks
            if line.strip().startswith("```"):
                # Extract language if specified
                lang_match = re.match(r"^```(\w+)?", line.strip())
                language = lang_match.group(1) if lang_match and lang_match.group(1) else "text"

                # Collect code block content
                code_lines = []
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    code_lines.append(lines[i])
                    i += 1

                # Create syntax highlighted code block
                if code_lines:
                    code_content = "\n".join(code_lines)
                    # Use adaptive theme based on terminal background
                    from ..utils.terminal_theme import detect_terminal_theme

                    theme = detect_terminal_theme()
                    syntax_theme = "ansi_light" if theme == "light" else "ansi_dark"
                    syntax = Syntax(
                        code_content,
                        language,
                        theme=syntax_theme,
                        line_numbers=False,
                        background_color="default",
                    )
                    renderables.append(syntax)

                i += 1
                continue

            # Handle headings
            if line.startswith("#"):
                heading_match = re.match(r"^(#+)\s+(.+)", line)
                if heading_match:
                    level = len(heading_match.group(1))
                    text = heading_match.group(2)

                    if level == 1:
                        renderables.append(Text(text, style="bold yellow"))
                    elif level == 2:
                        renderables.append(Text(text, style="bold cyan"))
                    elif level == 3:
                        renderables.append(Text(text, style="bold magenta"))
                    else:
                        renderables.append(Text(text, style="bold"))

                    i += 1
                    continue

            # Handle regular text with inline formatting
            if line.strip():
                # Apply inline formatting
                formatted_line = line

                # Escape literal brackets in model output BEFORE applying
                # our own Rich markup tags. Rich interprets unescaped [...]
                # as markup tags, which would swallow user-visible content
                # like [important text] or [link labels].
                formatted_line = formatted_line.replace("[", "\\[")

                # Bold text
                formatted_line = re.sub(r"\*\*([^*]+)\*\*", r"[bold]\1[/bold]", formatted_line)

                # Italic text
                formatted_line = re.sub(r"\*([^*]+)\*", r"[italic]\1[/italic]", formatted_line)

                # Inline code
                formatted_line = re.sub(r"`([^`]+)`", r"[cyan]\1[/cyan]", formatted_line)

                renderables.append(Text.from_markup(formatted_line))
            elif renderables and i < len(lines) - 1:
                # Add empty Text for spacing between paragraphs
                renderables.append(Text())

            i += 1

        return renderables

    def _format_subagent_group(self, group: SubagentActivityGroup) -> List[Text]:
        """Render a bounded Claude/Codex-style summary of child activity."""

        agents = sorted(group.agents.values(), key=self._subagent_sort_key)
        if not agents:
            return []

        header = self._format_subagent_header(agents)
        if self.console.height < MIN_DETAILED_SUBAGENT_HEIGHT:
            return [header]

        visible = agents[:MAX_VISIBLE_SUBAGENTS]
        lines = [header]
        for index, agent in enumerate(visible):
            lines.append(self._format_subagent_row(agent, index == len(agents) - 1))

        hidden = len(agents) - len(visible)
        if hidden:
            hidden_line = Text()
            hidden_line.append("  ╰─ ", style="dim")
            hidden_line.append(f"+{self._count_label(hidden, 'more agent')}", style="dim")
            lines.append(hidden_line)
        return lines

    def _format_subagent_header(self, agents: List[SubagentActivityTracker]) -> Text:
        running = sum(agent.status == "running" for agent in agents)
        completed = sum(agent.status == "completed" for agent in agents)
        failed = sum(agent.status == "failed" for agent in agents)
        cancelled = sum(agent.status == "cancelled" for agent in agents)
        awaiting = sum(agent.status == "awaiting_approval" for agent in agents)
        tool_uses = sum(agent.tool_uses for agent in agents)
        tool_use_label = self._count_label(tool_uses, "tool use")

        header = Text()
        if running:
            header.append("◉ ", style="cyan")
            header.append("Delegated agents", style="bold cyan")
            parts = [f"{running} running"]
            if completed:
                parts.append(f"{completed} done")
            if failed:
                parts.append(f"{failed} failed")
            if cancelled:
                parts.append(f"{cancelled} cancelled")
            if awaiting:
                parts.append(f"{awaiting} awaiting approval")
            header.append(f" · {', '.join(parts)} · {tool_use_label}", style="dim")
        else:
            terminal_outcomes = sum(bool(count) for count in (completed, failed, cancelled))
            if awaiting:
                result_label = "Awaiting approval"
                result_color = "yellow"
            elif terminal_outcomes > 1:
                result_label = "Mixed results"
                result_color = "magenta"
            elif failed:
                result_label = "Failed"
                result_color = "red"
            elif cancelled:
                result_label = "Cancelled"
                result_color = "yellow"
            else:
                result_label = "Succeeded"
                result_color = "green"

            header.append("● ", style=result_color)
            header.append("Delegated agents", style=f"bold {result_color}")
            agent_label = self._count_label(len(agents), "agent")
            summary = f"{result_label} ({agent_label}, {tool_use_label})"
            if terminal_outcomes > 1:
                outcomes = []
                if completed:
                    outcomes.append(f"{completed} succeeded")
                if failed:
                    outcomes.append(f"{failed} failed")
                if cancelled:
                    outcomes.append(f"{cancelled} cancelled")
                summary += f" · {', '.join(outcomes)}"
            header.append(f" · {summary}", style=f"dim {result_color}")
        return header

    def _format_subagent_row(self, agent: SubagentActivityTracker, is_last: bool) -> Text:
        line = Text()
        line.append("  ╰─ " if is_last else "  ├─ ", style="dim")
        label = " ".join(agent.label.split())[:64] or "subagent"
        line.append(label, style="cyan")
        if agent.status == "running":
            line.append(f" · {agent.current_tool or 'working'}", style="dim cyan")
        elif agent.status == "completed":
            suffix = (
                f"succeeded ({self._count_label(agent.tool_uses, 'tool use')})"
                if agent.tool_uses
                else "succeeded"
            )
            line.append(f" · {suffix}", style="dim green")
        elif agent.status == "failed":
            line.append(" · failed", style="red")
            if agent.detail:
                detail = " ".join(agent.detail.split())[:80]
                if detail:
                    line.append(f" · {detail}", style="dim red")
        elif agent.status == "awaiting_approval":
            line.append(" · awaiting approval", style="yellow")
        else:
            line.append(" · cancelled", style="yellow")
        return line

    @staticmethod
    def _subagent_sort_key(agent: SubagentActivityTracker):
        """Sort declared positions first, then stable identity fields."""

        label = " ".join(agent.label.split()).casefold()
        if agent.order is None:
            return (1, 0, label, agent.agent_id)
        return (0, agent.order, label, agent.agent_id)

    @staticmethod
    def _count_label(count: int, singular: str) -> str:
        """Return a count with simple English singular/plural grammar."""

        suffix = singular if count == 1 else f"{singular}s"
        return f"{count} {suffix}"

    def _has_correlated_subagent_group(self, tracker: Optional[ToolCallTracker]) -> bool:
        """Return whether a delegate call already has richer child-run output."""

        if (
            tracker is None
            or tracker.tool_name not in {"task_delegate", "agent_tool"}
            or not tracker.call_id
        ):
            return False
        return any(
            group.parent_call_id == tracker.call_id for group in self.subagent_groups.values()
        )

    def finalize_text_sections(self):
        """Finalize any pending text sections."""
        if self.current_text_section and not self.current_text_section.complete:
            self.current_text_section.complete = True
            self.current_text_section = None

    def get_final_text(self) -> str:
        """Get the final assembled text response."""
        text_parts = []

        for section in self.sections:
            if section.type == OutputType.TEXT and section.content.strip():
                text_parts.append(section.content.strip())

        return "\n\n".join(text_parts) if text_parts else ""

    def _format_todo_plan_output(
        self,
        tool_name: str,
        output: str,
        tracker: Optional[ToolCallTracker],
    ) -> List[Text]:
        """Render todo tools like a compact plan update."""
        clean_output = output.strip()
        if not clean_output:
            return []

        title = "Updated Plan" if tool_name == "todo_write" else "Current Plan"
        items = self._todo_items_from_tracker(tracker)
        if not items and "Todo list cleared" not in clean_output:
            items = self._parse_todo_output(clean_output)

        header = Text()
        header.append("• ", style="dim")
        header.append(title, style="bold")

        renderables = [header]
        if not items:
            empty_line = Text()
            empty_line.append("  └ ", style="dim")
            empty_line.append("(empty)", style="dim")
            renderables.append(empty_line)
            return renderables

        for index, item in enumerate(items):
            renderables.append(self._format_todo_plan_item(index, item))

        return renderables

    def _todo_items_from_tracker(self, tracker: Optional[ToolCallTracker]) -> List[Dict[str, str]]:
        if not tracker or not isinstance(tracker.inputs, dict):
            return []

        todos = tracker.inputs.get("todos")
        if not isinstance(todos, list):
            return []

        items = []
        for todo in todos:
            if not isinstance(todo, dict):
                continue

            content = str(todo.get("content", "")).strip()
            if not content:
                continue

            items.append(
                {
                    "content": content,
                    "status": str(todo.get("status", "pending")),
                }
            )

        return items

    def _parse_todo_output(self, output: str) -> List[Dict[str, str]]:
        items = []
        for raw_line in output.splitlines():
            line = raw_line.strip()
            if not line or line in {"Updated Plan", "Current Plan"}:
                continue
            if line.startswith("└ "):
                line = line[2:].strip()

            parsed_item = self._parse_todo_line(line)
            if parsed_item:
                items.append(parsed_item)

        return items

    def _parse_todo_line(self, line: str) -> Optional[Dict[str, str]]:
        markers = {
            "✔": "completed",
            "✅": "completed",
            "□": "pending",
            "☐": "pending",
            "⏳": "pending",
            "🔄": "in_progress",
        }
        for marker, status in markers.items():
            if line.startswith(marker):
                return {"content": line[len(marker) :].strip(), "status": status}

        return None

    def _format_todo_plan_item(self, index: int, item: Dict[str, str]) -> Text:
        status = item.get("status", "pending")
        content = item.get("content", "")

        line = Text()
        line.append("  ")
        line.append("└ " if index == 0 else "  ", style="dim")

        if status == "completed":
            line.append("✔ ", style="green")
            line.append(content, style="dim strike")
        elif status == "in_progress":
            line.append("□ ", style="bold green")
            line.append(content, style="bold green")
        else:
            line.append("□ ", style="dim")
            line.append(content, style="dim")

        return line

    def get_final_display(self) -> str:
        """Get the final display content including tools as plain text."""
        from io import StringIO

        from rich.console import Console

        # Create a temporary console to render to string
        temp_output = StringIO()
        temp_console = Console(file=temp_output, width=120, color_system=None)

        # Get the display content and render it
        content = self.get_display_content()
        temp_console.print(content)

        # Get the rendered text
        result = temp_output.getvalue()
        temp_output.close()

        return result.rstrip()  # Remove trailing whitespace

    def _generate_smart_summary(self, tool_name: str, output: str) -> str:
        """Generate smart summary for tool output."""
        if not output:
            return ""

        clean_output = output.strip()

        if tool_name == "task_delegate":
            return "Delegation complete"

        # Handle read_file tool
        if tool_name == "read_file":
            read_error = self._detect_read_file_error(clean_output)
            if read_error:
                return read_error

            lines = clean_output.count("\n") + 1 if clean_output else 0
            return f"Read {lines} lines"

        # Handle glob_search tool
        elif tool_name == "glob_search":
            if "No files found" in clean_output:
                return "No files found"
            else:
                # Count files in output
                files = [
                    line
                    for line in clean_output.split("\n")
                    if line.strip() and not line.startswith("Found")
                ]
                # For small number of files (<=5), show them all
                if len(files) <= 5:
                    return "\n".join(files) if files else "No files found"
                else:
                    return f"Found {len(files)} files"

        # Handle grep_search tool
        elif tool_name == "grep_search":
            if "No files found" in clean_output:
                return "No matches found"
            elif "Found" in clean_output and "files" in clean_output:
                # Extract number from "Found X files"
                import re

                match = re.search(r"Found (\d+) files?", clean_output)
                if match:
                    return f"Found {match.group(1)} files"
                else:
                    return "Search completed"
            else:
                return "Search completed"

        # Handle list_directory tool
        elif tool_name == "list_directory":
            lines = [
                line
                for line in clean_output.split("\n")
                if line.strip() and not line.startswith("-")
            ]
            return f"Listed {len(lines)} items"

        # Handle git_command tool
        elif tool_name == "git_command":
            if not clean_output:
                return "Git command completed"
            # Check for actual git errors using specific patterns
            # rather than just scanning for "error" in output content
            elif self._is_git_error(clean_output):
                first_line = clean_output.split("\n")[0][:60]
                return f"Error: {first_line}"
            else:
                lines = clean_output.split("\n")
                # For short outputs (<=10 lines), show all lines
                if len(lines) <= 10 and len(clean_output) <= 500:
                    return clean_output
                # For longer outputs, show summary
                elif len(lines) == 1:
                    return clean_output[:60] + ("..." if len(clean_output) > 60 else "")
                else:
                    return f"Git output {len(lines)} lines"

        # Handle run_shell tool
        elif tool_name == "run_shell":
            if not clean_output:
                return "Command completed"
            # Check for actual shell errors using exit code/stderr markers
            # rather than just scanning for "error" in output content
            elif self._is_shell_error(clean_output):
                # Extract error message properly
                if "[stderr]:" in clean_output:
                    stderr_start = clean_output.index("[stderr]:")
                    stderr_content = clean_output[stderr_start + 9 :].split("\n")[0].strip()
                    return f"Error: {stderr_content[:60]}"
                elif "[exit code]:" in clean_output:
                    first_line = clean_output.split("\n")[0][:60]
                    return f"Error: {first_line}"
                else:
                    first_line = clean_output.split("\n")[0][:60]
                    return f"Error: {first_line}"
            else:
                lines = clean_output.split("\n")
                # For short outputs (<=5 lines), show all lines
                if len(lines) <= 5 and len(clean_output) <= 200:
                    return clean_output
                # For longer outputs, show summary
                elif len(lines) == 1:
                    return clean_output[:60] + ("..." if len(clean_output) > 60 else "")
                else:
                    return f"Output {len(lines)} lines"

        # Handle edit_file tool (string-replacement or diff-based editing)
        elif tool_name == "edit_file":
            if "Successfully edited" in clean_output:
                # String-replacement mode success
                return "Edit applied"
            elif "Successfully applied diff" in clean_output:
                # Diff mode success
                return "Diff applied"
            elif "Failed to apply diff" in clean_output:
                # Show error message
                error_start = clean_output.find("Failed to apply diff")
                error_msg = clean_output[error_start:].split("\n")[0]
                return error_msg[:80]
            elif "File not found" in clean_output:
                return clean_output.split("\n")[0]
            else:
                return clean_output[:60] + ("..." if len(clean_output) > 60 else "")

        # Handle write_file tool
        elif tool_name == "write_file":
            # Return first line (e.g., "Created /path/file.txt (123 bytes)")
            first_line = clean_output.split("\n")[0]
            return first_line if len(first_line) <= 60 else first_line[:60]

        # Handle append_file tool
        elif tool_name == "append_file":
            first_line = clean_output.split("\n")[0]
            return first_line if len(first_line) <= 60 else first_line[:60]

        # Handle todo_write - show full todo list with emoji
        elif tool_name == "todo_write":
            if "Todo list cleared" in clean_output:
                return "Todo list cleared."
            elif clean_output.strip():
                # Return the full todo list for display (with emoji indicators)
                return clean_output
            else:
                return "Todos updated"

        # Handle todo_read - show all todos for visibility
        elif tool_name == "todo_read":
            if "No todos found" in clean_output:
                return "No todos found. The list is empty."
            elif clean_output.strip():
                # Return the full todo list for display (with emoji indicators)
                return clean_output
            else:
                return "No todos found."

        # Default case
        else:
            if len(clean_output) <= 80:
                return clean_output
            else:
                # Show first line or first 60 chars
                first_line = clean_output.split("\n")[0]
                if len(first_line) <= 80:
                    return first_line
                else:
                    return f"{first_line[:77]}..."

    def _detect_read_file_error(self, output: str) -> Optional[str]:
        """Return the read_file error message if one exists."""

        stripped = output.strip()
        if not stripped:
            return None

        lowered = stripped.lower()

        error_prefixes = (
            "file not found",
            "file too large",
            "error reading",
            "error checking",
        )

        if lowered.startswith(error_prefixes):
            return stripped

        if lowered.startswith("[errno"):
            return stripped

        return None

    # Tool runtime failures reported as text by the Agents SDK for any tool.
    _SDK_TOOL_ERROR_PREFIXES = (
        "An error occurred while running the tool",
        "An error occurred while parsing tool arguments",
    )
    # First-line results of koder's file tools that mean nothing was changed.
    _FILE_TOOL_ERROR_PREFIXES = (
        "File has not been read yet",
        "File was only partially read",
        "File not found",
        "String not found in file",
        "No changes to make",
        "No changes were applied",
        "Cannot create new file",
        "Either (old_string + new_string) or diff must be provided",
        "Refusing to write through a symlink",
        "Refusing to append through a symlink",
        "Failed to apply diff",
        "Error accessing file-read state",
        "Error editing file",
        "Error writing file",
        "Error appending to file",
        "Error reading file",
    )
    _FILE_TOOL_SUCCESS_PREFIXES = (
        "Successfully edited ",
        "Successfully applied diff",
        "Created ",
        "Updated ",
        "Appended ",
    )
    _SEARCH_TOOL_ERROR_PREFIXES = (
        "Path does not exist",
        "Path is not a directory",
        "Glob search error",
        "Grep search error",
        "Error listing directory",
    )

    def _is_file_tool_error(self, output: str) -> bool | None:
        """Classify edit/write/append results; ``None`` when not recognised."""
        first_line = output.lstrip().split("\n", 1)[0]
        if first_line.startswith(self._FILE_TOOL_SUCCESS_PREFIXES):
            return False  # A diff body may legitimately contain "Error:".
        if first_line.startswith(self._FILE_TOOL_ERROR_PREFIXES):
            return True
        if first_line.startswith("Found ") and "replace_all is false" in first_line:
            return True
        return None

    def _is_search_tool_error(self, output: str) -> bool:
        """Search/list results are file names or matched lines, not status text."""
        first_line = output.lstrip().split("\n", 1)[0]
        return first_line.startswith(self._SEARCH_TOOL_ERROR_PREFIXES)

    def _is_error_output(self, output: str, tool_name: str = "") -> bool:
        """Check if the output indicates an error.

        Tools report many logic failures (e.g. an edit of an unread file) as
        ordinary text rather than exceptions; those must not look successful.
        """
        if not output:
            return False

        if tool_name in {"exec_command", "write_stdin"}:
            try:
                payload = json.loads(output)
            except (ValueError, TypeError):
                pass
            else:
                if isinstance(payload, dict) and "exit_code" in payload:
                    return payload["exit_code"] not in (None, 0)

        if output.lstrip().startswith(self._SDK_TOOL_ERROR_PREFIXES):
            return True

        if tool_name in {"edit_file", "write_file", "append_file"}:
            classified = self._is_file_tool_error(output)
            if classified is not None:
                return classified

        if tool_name in {"grep_search", "glob_search", "list_directory"}:
            return self._is_search_tool_error(output)

        if tool_name == "read_file":
            return self._detect_read_file_error(output) is not None

        # Use specific shell error detection to avoid false positives
        # from file content containing "error"
        if tool_name == "run_shell":
            return self._is_shell_error(output)

        # Use specific git error detection
        if tool_name == "git_command":
            return self._is_git_error(output)

        error_indicators = [
            "error:",
            "Error:",
            "ERROR:",
            "failed:",
            "Failed:",
            "FAILED:",
            "exception:",
            "Exception:",
            "EXCEPTION:",
            "traceback",
            "Traceback",
            "TRACEBACK",
            "not found",
            "Not found",
            "NOT FOUND",
            "permission denied",
            "Permission denied",
            "no such file",
            "No such file",
        ]

        return any(indicator in output for indicator in error_indicators)

    def _is_shell_error(self, output: str) -> bool:
        """Check if shell output indicates an actual command error.

        This checks for specific error markers from the shell tool (exit code, stderr)
        rather than just scanning for 'error' in the output, which could match
        legitimate file content.
        """
        if not output:
            return False

        # Check for exit code marker (added by shell.py when returncode != 0)
        if "[exit code]:" in output:
            return True

        # Check for stderr marker with actual error content
        if "[stderr]:" in output:
            stderr_start = output.index("[stderr]:")
            stderr_content = output[stderr_start + 9 :].strip()
            # Only treat as error if stderr contains error-like content
            # (not just warnings or info messages)
            error_patterns = [
                "error:",
                "Error:",
                "ERROR:",
                "command not found",
                "No such file or directory",
                "Permission denied",
                "cannot",
                "failed",
                "Failed",
            ]
            return any(pattern in stderr_content for pattern in error_patterns)

        # Check for direct error messages returned by the shell tool itself
        # (timeouts, execution failures, or security guard rejections)
        first_line = output.split("\n")[0].strip()
        first_line_lower = first_line.lower()
        direct_error_prefixes = (
            "command timed out after",
            "command failed:",
            "error executing command:",
            "forbidden command pattern detected",
            "dangerous command pattern detected",
        )
        if first_line_lower.startswith(direct_error_prefixes):
            return True

        # Check for common shell error patterns at the start of output
        shell_error_patterns = [
            "command not found",
            "no such file or directory",
            "permission denied",
            "cannot access",
            "cannot find",
            "bash:",
            "sh:",
            "zsh:",
        ]
        return any(pattern in first_line_lower for pattern in shell_error_patterns)

    def _is_git_error(self, output: str) -> bool:
        """Check if git output indicates an actual command error.

        Git commands can return file content (like git show, git diff) that might
        contain the word 'error'. This checks for specific git error patterns.
        """
        if not output:
            return False

        # Examine only the first line so that git commands that return file
        # contents (show, diff, etc.) aren't misclassified based on their body.
        first_line = output.split("\n")[0].strip()
        first_lower = first_line.lower()

        git_error_prefixes = (
            "fatal:",
            "error:",
            "git command failed",
            "git command failed with exit code",
            "git command timed out",
            "error executing git command",
            "not a git repository",
            "cannot",
            "could not",
            "unable to",
            "does not exist",
            "no such",
            "permission denied",
            "forbidden command pattern detected",
            "dangerous command pattern detected",
        )

        if first_lower.startswith(git_error_prefixes):
            return True

        # Handle common git CLI phrasing for invalid subcommands
        if "not a git command" in first_lower:
            return True

        return False

    def _extract_diff_content(self, tool_name: str, output: str) -> List:
        """Extract and format diff content for file updates with git-style highlighting."""
        renderables = []

        # Only show diffs for file editing/writing tools
        if tool_name not in [
            "Edit",
            "MultiEdit",
            "Write",
            "edit_file",
            "write_file",
            "append_file",
        ]:
            return renderables

        # Check for our diff marker
        diff_content = ""
        if "---DIFF---" in output:
            parts = output.split("---DIFF---", 1)
            if len(parts) > 1:
                diff_content = parts[1].strip()
        else:
            # Fallback: look for diff-like content directly
            diff_content = output

        if not diff_content:
            return renderables

        # Parse diff lines
        lines = diff_content.split("\n")
        diff_lines = []

        for line in lines:
            # Keep file headers for context
            if line.startswith("--- ") or line.startswith("+++ "):
                diff_lines.append(line)
            # Keep hunk headers, additions, deletions, and context lines
            elif line.startswith("@@") or line.startswith("+") or line.startswith("-"):
                diff_lines.append(line)
            elif line.startswith(" "):
                # Context line
                diff_lines.append(line)

        # Format diff if found
        if diff_lines:
            # Count additions and deletions for summary
            additions = sum(
                1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")
            )
            deletions = sum(
                1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---")
            )

            # Show summary line with change counts
            summary_text = Text()
            summary_text.append("     ", style="")
            if additions > 0:
                summary_text.append(f"+{additions}", style="bold green")
            if additions > 0 and deletions > 0:
                summary_text.append(" ", style="")
            if deletions > 0:
                summary_text.append(f"-{deletions}", style="bold red")
            renderables.append(summary_text)

            # Show ALL diff lines with git-style coloring (no limit)
            for line in diff_lines:
                diff_text = Text()
                diff_text.append("     ", style="")  # Indent

                if line.startswith("+++") or line.startswith("---"):
                    # File header: bold
                    diff_text.append(line, style="bold")
                elif line.startswith("+"):
                    # Addition: green (git style)
                    diff_text.append(line, style="green")
                elif line.startswith("-"):
                    # Deletion: red (git style)
                    diff_text.append(line, style="red")
                elif line.startswith("@@"):
                    # Hunk header: cyan/blue bold
                    diff_text.append(line, style="cyan bold")
                else:
                    # Context line: dim
                    diff_text.append(line, style="dim")

                renderables.append(diff_text)

        return renderables

    def _format_tool_inputs_for_display(self, tool_name: str, inputs: Dict[str, Any]) -> str:
        """Format tool inputs for display based on tool type."""
        if not inputs:
            return ""

        # Special handling for Write tools - only show essential params
        if tool_name in ["Write", "write_file"]:
            formatted_parts = []
            for key, value in inputs.items():
                if key == "file_path":
                    # Show just filename for paths
                    if isinstance(value, str) and "/" in value:
                        filename = value.split("/")[-1]
                        formatted_parts.append(f"file_path={filename}")
                    else:
                        formatted_parts.append(f"file_path={value}")
                elif key in ["mode", "encoding"] and len(formatted_parts) < 2:
                    # Show some additional params but limit content length
                    formatted_parts.append(f"{key}={value}")
            return ", ".join(formatted_parts[:2])  # Max 2 params for write

        # For all other tools - show all parameters
        formatted_parts = []
        for key, value in inputs.items():
            if isinstance(value, str):
                if key in ["file_path", "path"] and "/" in value:
                    # Show just filename for paths
                    filename = value.split("/")[-1]
                    formatted_parts.append(f"{key}={filename}")
                elif len(value) <= 100:
                    # Show strings up to 100 chars
                    formatted_parts.append(f"{key}={repr(value)}")
                else:
                    # Truncate long strings
                    formatted_parts.append(f"{key}={repr(value[:97])}...")
            elif isinstance(value, (int, float, bool)):
                formatted_parts.append(f"{key}={value}")
            elif isinstance(value, (list, dict)):
                # Show JSON representation for structured data
                try:
                    json_str = json.dumps(value, ensure_ascii=False)
                    if len(json_str) <= 100:
                        formatted_parts.append(f"{key}={json_str}")
                    else:
                        formatted_parts.append(f"{key}={json_str[:97]}...")
                except Exception:
                    formatted_parts.append(f"{key}={str(value)}")
            else:
                formatted_parts.append(f"{key}={str(value)}")

        return ", ".join(formatted_parts)
