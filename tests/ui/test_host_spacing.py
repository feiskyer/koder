"""§11.2 block spacing on the mounted next host."""

import pytest
import pytest_asyncio
from rich.console import Console

from koder_agent.core.display_context import SubagentDisplayEvent, SubagentDisplayIdentity
from koder_agent.core.streaming_display import StreamingDisplayManager
from koder_agent.ui.segments import fragments_text
from tests.ui.test_adapters import _call
from tests.ui.test_host import capture_stream, mounted_terminal


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        yield mounted


@pytest.mark.asyncio
async def test_subagent_rows_follow_the_agent_header_without_a_blank_line(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        manager = StreamingDisplayManager(Console())
        manager.strict_identity = True
        tasks = [{"description": "alpha", "prompt": "a"}, {"description": "beta", "prompt": "b"}]
        manager.handle_tool_called(_call("parent", "task_delegate", {"tasks": tasks}))
        for order, name in enumerate(("alpha", "beta")):
            identity = SubagentDisplayIdentity("g", f"child-{name}", name, "parent", order)
            manager.handle_subagent_event(SubagentDisplayEvent(identity, "started"))
        manager.handle_text_delta(0, "after the agents")
        stream.update_sections(manager)
        stream.flush_sections()
        lines = fragments_text(host.visible_fragments()).split("\n")
        header = next(index for index, line in enumerate(lines) if "Agent 2 tasks" in line)
        assert "alpha" in lines[header + 1]
        assert "beta" in lines[header + 2]
        # The next block of another kind is still separated by one blank line.
        text = "\n".join(lines[header:])
        assert "\n\nafter the agents" in text
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
