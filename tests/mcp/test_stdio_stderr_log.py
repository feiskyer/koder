"""Stdio MCP child stderr must not write over the mounted next terminal (D5)."""

from __future__ import annotations

import asyncio
import io
import sys
from contextlib import asynccontextmanager

import pytest

from koder_agent.mcp import server_factory
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory, mcp_stderr_log_path
from koder_agent.ui.contracts import UIOwner
from koder_agent.ui.output import HostStdout
from koder_agent.ui.state import PresentationState


class _Host:
    def __init__(self):
        self.state = PresentationState(UIOwner("session", "epoch"))
        self.closed = False
        self.stdout_proxy = None

    def add_output(self, renderable, *, text):
        return None


def _config(name="noisy server", args=None):
    return MCPServerConfig(
        name=name,
        transport_type=MCPServerType.STDIO,
        command=sys.executable,
        args=args or ["-c", "pass"],
    )


def _recording_stdio_client(calls):
    @asynccontextmanager
    async def fake(params, errlog=None):
        calls.append({"params": params, "errlog": errlog})
        yield ("read", "write")

    return fake


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_log_path_is_under_koder_home_and_safe(home):
    path = mcp_stderr_log_path("../evil name/x")
    assert path.parent == home / ".koder" / "logs" / "mcp"
    assert path.name.endswith(".log")
    assert "/" not in path.name and ".." not in path.stem.strip("_")


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", [False, True])
async def test_stderr_goes_to_log_file_while_next_host_owns_terminal(home, monkeypatch, channel):
    calls = []
    monkeypatch.setattr(server_factory, "stdio_client", _recording_stdio_client(calls))
    monkeypatch.setattr(sys, "stderr", HostStdout(_Host(), io.StringIO()))
    server = MCPServerFactory._create_stdio_server(
        _config(), channel_callback=(lambda *_: None) if channel else None
    )

    async with server.create_streams() as transport:
        assert transport == ("read", "write")
        errlog = calls[0]["errlog"]
        assert errlog is not None and not isinstance(errlog, HostStdout)
        assert errlog.name == str(mcp_stderr_log_path("noisy server"))
        assert errlog.fileno() >= 0
    assert errlog.closed


@pytest.mark.asyncio
async def test_stderr_is_unchanged_without_a_next_host(home, monkeypatch):
    calls = []
    monkeypatch.setattr(server_factory, "stdio_client", _recording_stdio_client(calls))
    server = MCPServerFactory._create_stdio_server(_config())

    async with server.create_streams():
        pass

    assert calls[0]["errlog"] is None  # the SDK default (process stderr)
    assert not mcp_stderr_log_path("noisy server").exists()


@pytest.mark.asyncio
async def test_stderr_goes_to_log_file_in_a_process_that_presents_through_a_frontend(
    home, monkeypatch
):
    from koder_agent.ui import frontend

    calls = []
    monkeypatch.setattr(server_factory, "stdio_client", _recording_stdio_client(calls))
    # The web session worker claims its process; stderr there is the worker log.
    monkeypatch.setattr(frontend, "_process_claimed", True)
    server = MCPServerFactory._create_stdio_server(_config())

    async with server.create_streams():
        errlog = calls[0]["errlog"]
        assert errlog is not None
        assert errlog.name == str(mcp_stderr_log_path("noisy server"))


@pytest.mark.asyncio
async def test_real_child_stderr_lands_in_log_not_terminal(home, monkeypatch):
    marker = "npm notice run npx from child"
    script = (
        "import sys; sys.stderr.write(%r + '\\n'); sys.stderr.flush(); sys.stdin.read()" % marker
    )
    terminal = io.StringIO()
    monkeypatch.setattr(sys, "stderr", HostStdout(_Host(), terminal))
    server = MCPServerFactory._create_stdio_server(_config("child", ["-c", script]))
    log = mcp_stderr_log_path("child")

    async with server.create_streams():
        async with asyncio.timeout(10):
            while not (log.exists() and marker in log.read_text(encoding="utf-8")):
                await asyncio.sleep(0.02)

    assert marker not in terminal.getvalue()
