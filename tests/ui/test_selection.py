import json
import os
import sys
from contextlib import suppress

import pytest

from koder_agent.ui import selection as selection_module
from koder_agent.ui.selection import RendererMode, RendererProbe, resolve_renderer


def test_interactive_terminal_always_selects_next():
    selection = resolve_renderer(environ={})
    assert selection.requested is RendererMode.NEXT
    assert selection.effective is RendererMode.NEXT
    # The removed opt-in variable no longer affects selection.
    assert resolve_renderer(environ={"KODER_UI": "legacy"}).effective is RendererMode.NEXT


def test_noninteractive_selection_is_plain_without_faking_next():
    selection = resolve_renderer(environ={}, interactive=False)
    assert selection.requested is RendererMode.NEXT
    assert selection.effective is RendererMode.PLAIN
    assert selection.reason == "non-interactive"


def test_dumb_terminal_does_not_claim_an_interactive_renderer():
    selection = resolve_renderer(environ={"TERM": "dumb"})
    assert selection.requested is RendererMode.NEXT
    assert selection.effective is RendererMode.PLAIN
    assert selection.reason == "dumb-terminal"


def test_probe_records_actual_first_frame_only(tmp_path):
    path = tmp_path / "renderer.json"
    probe = RendererProbe(
        resolve_renderer(environ={}),
        environ={"KODER_TUI_PROBE_PATH": str(path), "KODER_TUI_RUN_ID": "nonce-a"},
        epoch="epoch-a",
    )
    assert not path.exists()
    assert probe.record_first_frame(RendererMode.NEXT, columns=100, rows=32)
    record = json.loads(path.read_text())
    assert record["protocol_version"] == 1
    assert record["stage"] == "first_frame"
    assert record["run_id"] == "nonce-a"
    assert record["requested_renderer"] == "next"
    assert record["effective_renderer"] == "next"
    assert record["ui_epoch"] == "epoch-a"
    assert record["runtime_python"] == sys.executable
    assert record["columns"] == 100 and record["rows"] == 32
    assert record["pid"] > 0
    original = path.read_bytes()
    assert not probe.record_first_frame(RendererMode.NEXT, columns=80, rows=24)
    assert path.read_bytes() == original


def test_probe_does_not_overwrite_existing_file_or_follow_symlink(tmp_path):
    target = tmp_path / "owned-by-someone-else"
    target.write_text("keep me")
    link = tmp_path / "receipt"
    link.symlink_to(target)
    probe = RendererProbe(
        resolve_renderer(environ={}),
        environ={"KODER_TUI_PROBE_PATH": str(link), "KODER_TUI_RUN_ID": "run"},
    )
    assert not probe.record_first_frame(RendererMode.NEXT, columns=80, rows=24)
    assert target.read_text() == "keep me"


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_writer_keeps_descriptor_ownership_until_fdopen_succeeds(tmp_path, monkeypatch, failure):
    probe = RendererProbe(
        resolve_renderer(environ={}),
        environ={"KODER_TUI_PROBE_PATH": str(tmp_path / "receipt.json")},
    )
    original_open = os.open
    opened = []

    def track_open(*args, **kwargs):
        descriptor = original_open(*args, **kwargs)
        opened.append(descriptor)
        return descriptor

    def fail_fdopen(*_args, **_kwargs):
        raise failure("synthetic wrapper failure")

    monkeypatch.setattr(selection_module.os, "open", track_open)
    monkeypatch.setattr(selection_module.os, "fdopen", fail_fdopen)
    try:
        if failure is OSError:
            assert not probe.record_first_frame(RendererMode.NEXT, columns=80, rows=24)
        else:
            with pytest.raises(KeyboardInterrupt):
                probe.record_first_frame(RendererMode.NEXT, columns=80, rows=24)
        assert len(opened) == 1
        with pytest.raises(OSError):
            os.fstat(opened[0])
    finally:
        for descriptor in opened:
            with suppress(OSError):
                os.close(descriptor)


def test_probe_disabled_or_noninteractive_has_no_file_effect(tmp_path):
    probe = RendererProbe(resolve_renderer(environ={}), environ={})
    assert not probe.record_first_frame(RendererMode.NEXT, columns=80, rows=24)
    path = tmp_path / "not-a-ui.json"
    probe = RendererProbe(
        resolve_renderer(interactive=False, environ={}),
        environ={"KODER_TUI_PROBE_PATH": str(path)},
    )
    assert not probe.record_first_frame(RendererMode.PLAIN, columns=80, rows=24)
    assert not path.exists()


def test_probe_waits_for_nonzero_frame_size(tmp_path):
    path = tmp_path / "receipt.json"
    probe = RendererProbe(resolve_renderer(environ={}), environ={"KODER_TUI_PROBE_PATH": str(path)})
    assert not probe.record_first_frame(RendererMode.NEXT, columns=0, rows=0)
    assert not path.exists()
    assert probe.record_first_frame(RendererMode.NEXT, columns=80, rows=24)
