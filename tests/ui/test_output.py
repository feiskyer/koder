import asyncio
import io
import sys
import threading

import pytest

from koder_agent.ui.contracts import SectionKey, SectionKind, SectionPhase, SectionSnapshot, UIOwner
from koder_agent.ui.output import HostStdout, capture_host_stdout
from koder_agent.ui.state import PresentationState


class Host:
    def __init__(self):
        self.state = PresentationState(UIOwner("session", "epoch"))
        self.closed = False
        self.calls = []
        self.stdout_proxy = None

    def add_output(self, renderable, *, text):
        key = SectionKey("external", str(len(self.calls)))
        self.calls.append((renderable, text, threading.get_ident()))
        self.state.apply(
            SectionSnapshot(
                self.state.owner, key, 0, SectionKind.NOTICE, text, SectionPhase.COMPLETE
            )
        )
        return key

    def commit(self):
        for section in self.state.pending_commits():
            self.state.mark_committed(section.key, section.revision)


@pytest.mark.asyncio
async def test_partial_external_line_waits_for_flush_and_runs_on_owning_loop():
    host = Host()
    stream = HostStdout(host, io.StringIO())
    await asyncio.to_thread(stream.write, "literal 中文 partial")
    await asyncio.sleep(0)
    assert host.calls == []
    await asyncio.to_thread(stream.flush)
    await asyncio.sleep(0)
    assert [call[1] for call in host.calls] == ["literal 中文 partial"]
    assert host.calls[0][2] == threading.get_ident()


@pytest.mark.asyncio
async def test_deferred_diagnostics_are_bounded_with_explicit_overflow():
    host = Host()
    stream = HostStdout(host, io.StringIO())
    stream.max_chars = 64
    stream.write("first\n")
    await asyncio.sleep(0)
    assert len(host.calls) == 1
    for _ in range(100):
        stream.write("界" * 100 + "\n")
        await asyncio.sleep(0)
    assert len(host.calls) == 1
    assert len(stream._pending) == 64
    assert stream._omitted == 10_100 - 64
    host.commit()
    stream.drain()
    assert len(host.calls) == 2
    assert host.calls[1][1].endswith("界" * 64)
    assert "10036 characters not retained" in host.calls[1][1]
    assert host.calls[1][1].startswith("… external output truncated:")
    assert not stream._pending
    assert not stream._omitted


@pytest.mark.asyncio
async def test_retirement_drains_accepted_tail_but_never_retargets_late_output():
    host = Host()
    stream = HostStdout(host, io.StringIO())
    stream.write("before\n")
    await asyncio.sleep(0)
    stream.write("accepted tail")
    stream.retire()
    assert len(host.calls) == 2
    assert stream.write("late\n") == 5
    host.commit()
    stream.drain()
    assert [call[1] for call in host.calls] == ["before\n", "accepted tail"]
    host.state = PresentationState(UIOwner("different-session", "different-epoch"))
    stream.drain()
    assert len(host.calls) == 2


@pytest.mark.asyncio
async def test_external_stream_never_interprets_control_sequences():
    host = Host()
    stream = HostStdout(host, io.StringIO())
    stream.write("[red]literal[/red]\x1b[3J\x1b]52;c;payload\x07\n")
    await asyncio.sleep(0)
    text = host.calls[0][1]
    assert "[red]literal[/red]" in text
    assert "\x1b" not in text and "\x07" not in text
    assert "[3J" in text and "]52;c;payload" in text
    content = host.calls[0][0].render_section(100)
    assert "[red]literal[/red]" in content.plain


@pytest.mark.asyncio
async def test_capture_restores_both_streams_on_failure_and_flushes_partial():
    host = Host()
    stdout, stderr = sys.stdout, sys.stderr
    with pytest.raises(RuntimeError, match="test exit"):
        with capture_host_stdout(host) as stream:
            assert sys.stdout is stream and sys.stderr is stream
            print("partial before exit", end="")
            raise RuntimeError("test exit")
    assert sys.stdout is stdout and sys.stderr is stderr
    assert stream.closed
    assert [call[1] for call in host.calls] == ["partial before exit"]


@pytest.mark.asyncio
async def test_failed_final_drain_still_restores_both_streams(monkeypatch):
    host = Host()
    stdout, stderr = sys.stdout, sys.stderr

    def fail(*_args, **_kwargs):
        raise RuntimeError("publication failed")

    monkeypatch.setattr(host, "add_output", fail)
    try:
        with pytest.raises(RuntimeError, match="publication failed"):
            with capture_host_stdout(host):
                print("partial before failed drain", end="")
        assert sys.stdout is stdout and sys.stderr is stderr
    finally:
        # Repair the original bug after a RED result so pytest's own output
        # cannot remain attached to the failed capture.
        sys.stdout, sys.stderr = stdout, stderr


@pytest.mark.asyncio
async def test_closed_host_does_not_fall_back_to_original_stream():
    host = Host()
    original = io.StringIO()
    stream = HostStdout(host, original)
    stream.write("queued before retirement\n")
    host.closed = True
    await asyncio.sleep(0)
    stream.retire()
    assert host.calls == []
    assert original.getvalue() == ""
