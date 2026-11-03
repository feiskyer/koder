"""Physical rendering, data ownership and literal-text tests for tool panels."""

from __future__ import annotations

import builtins
import copy
import io
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from koder_agent.ui import theme
from koder_agent.ui.copy import DEBUG_ONLY_TERMS
from koder_agent.ui.panels.tools import (
    DETAIL_MAX_BYTES,
    DETAIL_MAX_LINES,
    PREVIEW_MAX_BYTES,
    PREVIEW_MAX_LINES,
    render_explored,
    render_result,
    render_tool,
)

WIDTHS = (160, 100, 72, 60)
STATUSES = ("running", "completed", "failed", "cancelled", "interrupted", "unknown")


def _render(view: Text, width: int) -> str:
    stream = io.StringIO()
    Console(file=stream, width=width, color_system=None, force_terminal=False).print(view)
    return stream.getvalue()


_STATUS_TOKEN = {
    "running": "muted",
    "completed": "success",
    "failed": "error",
    "cancelled": "warning",
    "interrupted": "warning",
    "unknown": "muted",
}


@pytest.fixture
def debug(monkeypatch):
    """Internal diagnostics are only shown with KODER_UI_DEBUG."""
    monkeypatch.setenv("KODER_UI_DEBUG", "1")


@pytest.fixture
def colors(monkeypatch):
    """A palette whose status tokens are distinct colors."""
    monkeypatch.setenv("KODER_UI_THEME", "dark")
    theme.reset_theme()


def _dot_style(view: Text):
    """Style of the leading status dot of the header."""
    assert view.plain.startswith("●")
    return view.get_style_at_offset(Console(width=80), 0)


def _assert_budget(rendered: str, width: int, *, detail: bool = False) -> None:
    assert len(rendered.encode("utf-8")) <= (DETAIL_MAX_BYTES if detail else PREVIEW_MAX_BYTES)
    assert len(rendered.splitlines()) <= (DETAIL_MAX_LINES if detail else PREVIEW_MAX_LINES)
    assert all(cell_len(line) <= width for line in rendered.splitlines())


@pytest.mark.parametrize("width", WIDTHS)
def test_locally_retained_prefix_default_copy_is_plain(width):
    view = render_result("available prefix", width=width, detail=True, local_truncated=True)
    rendered = _render(view, width)
    assert "only the beginning" in rendered
    assert not any(term in rendered.lower() for term in DEBUG_ONLY_TERMS)


@pytest.mark.parametrize("width", WIDTHS)
def test_locally_retained_prefix_does_not_claim_full_detail_availability(width, debug):
    view = render_result("available prefix", width=width, detail=True, local_truncated=True)
    rendered = _render(view, width)
    assert "Local retention: truncated" in rendered
    assert "available prefix" in rendered
    assert "not truncated" not in rendered
    _assert_budget(rendered, width, detail=True)


def test_full_short_literal_result_keeps_existing_rendering():
    assert render_result("plain result", width=80, detail=True).plain == "plain result"


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("status", STATUSES)
def test_preview_huge_inputs_and_results_are_bounded_and_caller_status_wins(width, status, colors):
    inputs = {"path": "目录/" + "界" * 100_000, "content": "UNSEEN_CONTENT" * 100_000}
    output = "UNSEEN_RESULT" * 100_000
    before = copy.deepcopy(inputs)
    view = render_tool("write_file", inputs=inputs, output=output, status=status, width=width)
    rendered = _render(view, width)

    _assert_budget(rendered, width)
    # Caller status is shown by the dot's semantic color, not guessed from output.
    assert _dot_style(view).color == theme.rich_style(_STATUS_TOKEN[status]).color
    assert rendered.startswith("● Wrote")
    assert "UNSEEN_CONTENT" not in rendered
    assert inputs == before
    assert output == "UNSEEN_RESULT" * 100_000
    if status == "failed":
        assert "└ UNSEEN_RESULT" in rendered
        assert "(ctrl+o)" in rendered
    elif status == "cancelled":
        assert "└ Cancelled" in rendered
    elif status == "interrupted":
        assert "└ Interrupted" in rendered
    else:
        assert len(rendered.splitlines()) == 1


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize(
    ("name", "inputs", "target"),
    [
        ("read_file", {"path": "src/a.py", "content": "NEVER_DUMP"}, "src/a.py"),
        ("write_file", {"file_path": "src/b.py", "content": "NEVER_DUMP"}, "src/b.py"),
        ("run_shell", {"command": "git status", "content": "NEVER_DUMP"}, "git status"),
        ("exec_command", {"cmd": "cat artifact.txt"}, "cat artifact.txt"),
        ("write_stdin", {"session_id": 1234, "chars": "NEVER_DUMP"}, "session 1234"),
        ("grep_search", {"pattern": "needle", "path": "src"}, '"needle" in src'),
        ("web_fetch", {"url": "https://example.test/page"}, "https://example.test/page"),
        ("custom_tool", {"secret_payload": "NEVER_DUMP"}, ""),
    ],
)
def test_one_line_preview_selects_relevant_target_not_full_arguments(width, name, inputs, target):
    view = render_tool(name, inputs=inputs, width=width)
    rendered = _render(view, width)
    assert target in rendered
    assert "NEVER_DUMP" not in rendered
    assert _dot_style(view) == theme.rich_style("muted")
    assert len(rendered.splitlines()) == 1
    _assert_budget(rendered, width)


@pytest.mark.parametrize("width", WIDTHS)
def test_success_does_not_dump_json_or_infer_failure(width):
    output = json.dumps({"error": "provider said error", "values": list(range(10_000))})
    view = render_tool("custom", output=output, status="completed", width=width)
    rendered = _render(view, width)
    assert _dot_style(view) == theme.rich_style("success")
    assert "failed" not in rendered.lower()
    assert "provider said error" not in rendered
    assert "values" not in rendered
    assert len(rendered.splitlines()) == 1


@pytest.mark.parametrize("width", WIDTHS)
def test_success_summary_and_duration_are_only_display_data(width):
    rendered = _render(
        render_tool(
            "read_file",
            inputs={"path": "a"},
            status="completed",
            summary="3 lines",
            duration=1.25,
            width=width,
        ),
        width,
    )
    assert "└ 3 lines" in rendered
    assert "· 1.2s" in rendered
    assert len(rendered.splitlines()) == 2
    without_duration = _render(render_tool("read_file", width=width, detail=True), width)
    assert "Duration:" not in without_duration
    with_zero = _render(render_tool("read_file", duration=0, width=width, detail=True), width)
    assert "Duration: under 1s" in with_zero


@pytest.mark.parametrize("width", WIDTHS)
def test_failed_result_keeps_reason_distinct_style(width, colors):
    view = render_tool("run_shell", output="permission denied", status="failed", width=width)
    rendered = _render(view, width)
    assert "└ permission denied" in rendered
    error = theme.rich_style("error")
    assert _dot_style(view) == error
    assert sum(span.style == error for span in view.spans) >= 2  # dot + reason
    success = render_tool("run_shell", output="permission denied", status="completed", width=width)
    assert not any(span.style == error for span in success.spans)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("name", ("write_file", "edit_file", "append_file"))
def test_tiny_diff_comes_only_from_caller_output(width, name):
    diff = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new"
    output = "Updated a.py\n---DIFF---\n" + diff
    rendered = _render(
        render_tool(name, inputs={"path": "a.py"}, output=output, status="completed", width=width),
        width,
    )
    assert rendered.splitlines()[0].endswith("a.py (+1 -1)")
    assert "    1 - old" in rendered
    assert "    1 + new" in rendered
    _assert_budget(rendered, width)
    without_output = _render(
        render_tool(
            name, inputs={"old_string": "old", "new_string": "new"}, status="completed", width=width
        ),
        width,
    )
    assert "-old" not in without_output
    assert "+new" not in without_output
    assert "@@" not in without_output


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("payload", ("界" * 20_000, "x" * 50_000, "a" + "\u0301" * 10_000))
def test_diff_budget_counts_header_wrapping_and_omission(width, payload):
    diff = "--- a/a\n+++ b/a\n@@ -1 +1,51 @@\n-" + payload + "\n+new\n" + "+extra\n" * 50
    rendered = _render(
        render_tool("edit_file", output=diff, status="completed", width=width),
        width,
    )
    _assert_budget(rendered, width)
    assert rendered.startswith("● Edited")
    assert "(ctrl+o)" in rendered


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("detail", (False, True))
def test_markup_and_terminal_controls_are_literal_and_cannot_add_hyperlinks(width, detail):
    hostile = "[red]literal[/red]\x1b[2J\x1b]8;;https://evil.test\x07click\x1b]8;;\x1b\\"
    hostile += "\r\t\b\x00\x9b31m\x9d8;;evil\x9c\u202e\u2066\u2028\ud800"
    view = render_tool(
        "[bold]tool[/bold]",
        inputs={"path": "[i]path[/i]", "data": hostile},
        output=hostile,
        status="failed",
        call_id=hostile,
        width=width,
        detail=detail,
    )
    rendered = _render(view, width)
    _assert_budget(rendered, width, detail=detail)
    assert "[red]literal[/red]" in rendered
    assert "\x1b" not in rendered
    assert "\x9b" not in rendered
    assert "\x9d" not in rendered
    assert "\r" not in rendered
    assert "\u202e" not in rendered
    assert "\u2066" not in rendered
    console = Console(file=io.StringIO(), width=width, height=25, force_terminal=True)
    segments = list(console.render(view))
    assert not any(segment.control for segment in segments)
    assert not any(segment.style and segment.style.link for segment in segments)
    assert r"\x1b" in rendered


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize(
    ("retention", "notice"),
    [
        ("unknown", "completeness unverified"),
        ("truncated", "Upstream retention: truncated"),
        ("complete", "Upstream retention: complete (caller-reported)"),
        ("unavailable", "completeness unverified"),
    ],
)
def test_details_keep_retention_separate_from_local_clipping(width, retention, notice, debug):
    inputs = {"path": "a[1].py", "limit": 7, "options": [True, None, "末尾"]}
    output = "line one\nline two\nTHE END"
    view = render_tool(
        "read_file",
        inputs=inputs,
        output=output,
        status="completed",
        call_id="call-7",
        duration=0.25,
        width=width,
        detail=True,
        retention=retention,
    )
    rendered = _render(view, width)
    _assert_budget(rendered, width, detail=True)
    assert json.dumps(inputs, indent=2, ensure_ascii=False) in rendered
    assert output in rendered
    assert "Call ID: call-7" in rendered
    assert "Status: completed" in rendered
    assert "Duration: under 1s" in rendered
    assert "Local display: not truncated" in rendered
    assert notice in rendered
    assert "64 KiB" in rendered
    assert "full output saved" not in rendered.lower()
    assert "/tmp/" not in rendered


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("retention", ("unknown", "truncated", "complete"))
def test_huge_details_bound_both_sections_without_mutating_source(width, retention, debug):
    inputs = {"path": "a", "content": "INPUT_" + "界" * 200_000}
    output = "OUTPUT_" + "x" * 1_000_000
    before = copy.deepcopy(inputs)
    rendered = _render(
        render_tool(
            "write_file",
            inputs=inputs,
            output=output,
            status="completed",
            detail=True,
            retention=retention,
            width=width,
        ),
        width,
    )
    _assert_budget(rendered, width, detail=True)
    assert "INPUT_" in rendered
    assert "OUTPUT_" in rendered
    assert "Local display: truncated" in rendered
    assert f"Upstream retention: {retention}" in rendered
    assert inputs == before
    assert output == "OUTPUT_" + "x" * 1_000_000


@pytest.mark.parametrize("width", WIDTHS)
def test_details_fit_large_result_when_arguments_are_small(width, debug):
    output = "x" * 40_000 + "END"
    rendered = _render(
        render_tool("custom", inputs={"a": 1}, output=output, width=width, detail=True),
        width,
    )
    _assert_budget(rendered, width, detail=True)
    assert "END" in rendered
    assert "Local display: not truncated" in rendered
    assert (
        "".join(rendered.split("Output:\n", 1)[1].split("Local display:", 1)[0].splitlines())
        == output
    )


@pytest.mark.parametrize("width", WIDTHS)
def test_detail_newline_flood_has_an_explicit_line_cap(width, debug):
    rendered = _render(
        render_tool("custom", output="\n" * 100_000, width=width, detail=True),
        width,
    )
    _assert_budget(rendered, width, detail=True)
    assert "Local display: truncated" in rendered
    assert "2048 physical lines" in rendered


@pytest.mark.parametrize("width", WIDTHS)
def test_missing_result_is_not_an_invented_success_or_persistence_reference(width, debug):
    rendered = _render(render_tool("custom", width=width, detail=True), width)
    assert "Status: running" in rendered
    assert "Output:\n(not supplied)" in rendered
    assert "Call ID: (not supplied)" in rendered
    assert "Upstream retention: unknown" in rendered
    assert "saved" not in rendered.lower()


def test_non_json_and_circular_inputs_are_explicitly_partial_not_mutated():
    class NoRepresentation:
        def __repr__(self):
            raise AssertionError("User value repr must not run")

        def __str__(self):
            raise AssertionError("User value str must not run")

    inputs = {"value": NoRepresentation()}
    rendered = _render(render_tool("custom", inputs=inputs, detail=True), 80)
    assert "input display stopped" in rendered
    assert "shortened in this view" in rendered
    cyclic = {"path": "a"}
    cyclic["self"] = cyclic
    rendered = _render(render_tool("custom", inputs=cyclic, detail=True), 80)
    assert "circular value" in rendered
    assert cyclic["self"] is cyclic


@pytest.mark.parametrize("duration", (float("inf"), float("nan"), -1))
def test_invalid_duration_is_not_fabricated_elapsed_time(duration):
    rendered = _render(render_tool("custom", duration=duration, detail=True), 80)
    assert "Duration: invalid" in rendered


def test_render_call_has_no_io_or_terminal_construction(monkeypatch, capsys):
    # Imports are complete before fencing render-time side effects.
    def forbidden(*args, **kwargs):
        raise AssertionError("Pure renderers must not perform I/O")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(Console, "__init__", forbidden)
    inputs = {"path": "/not/a/real/file", "data": ["keep", {"nested": True}]}
    before = copy.deepcopy(inputs)
    for detail in (False, True):
        view = render_tool("read_file", inputs=inputs, output="caller result", detail=detail)
        assert isinstance(view, Text)
    assert inputs == before
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("width", (1, 2, 5, 10, 4096))
@pytest.mark.parametrize("detail", (False, True))
def test_extreme_viewports_still_honor_total_budget(width, detail):
    rendered = _render(
        render_tool(
            "read_file",
            output="界" * 100_000,
            status="failed",
            width=width,
            detail=detail,
        ),
        width,
    )
    _assert_budget(rendered, width, detail=detail)


@pytest.mark.parametrize("width", WIDTHS)
def test_control_characters_inside_a_diff_are_escaped_not_split_away(width):
    output = "--- a/a\n+++ b/a\n@@ -1 +1 @@\n-old\n+new\x0bwith\x0ccontrols"
    rendered = _render(
        render_tool("edit_file", output=output, status="completed", width=width),
        width,
    )
    assert r"+ new\x0bwith\x0ccontrols" in rendered


@pytest.mark.parametrize("width", WIDTHS)
def test_upstream_label_clipping_is_not_claimed_unclipped_locally(width, debug):
    rendered = _render(
        render_tool("custom", detail=True, retention="caller-" + "界" * 100_000, width=width),
        width,
    )
    _assert_budget(rendered, width, detail=True)
    assert "Local display: truncated" in rendered
    assert "completeness unverified" in rendered.replace("\n", "")


def test_fresh_python_import_does_not_need_parent_contracts_or_backend(
    python_child_environment, tmp_path
):
    command = [
        "uv",
        "run",
        "--no-project",
        "--no-config",
        "--no-env-file",
        "--python",
        sys.executable,
        "python",
        "-c",
        (
            "import sys\n"
            "from koder_agent.ui.panels.tools import render_result, render_tool\n"
            "from koder_agent.ui.panels.agents import render_agents\n"
            "from koder_agent.ui.panels.diff import render_diff\n"
            "from koder_agent.ui.panels.todo import render_todo\n"
            "assert render_todo('todo_write').plain\n"
            "assert render_tool('probe').plain\n"
            "assert render_result('probe').plain == 'probe'\n"
            "assert render_agents([]).plain\n"
            "assert 'koder_agent.ui.contracts' not in sys.modules\n"
            "assert 'koder_agent.ui.state' not in sys.modules\n"
            "assert 'litellm' not in sys.modules\n"
            "assert 'koder_agent.core.streaming_display' not in sys.modules\n"
            "print('standalone imports passed')\n"
        ),
    ]
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        env=python_child_environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "standalone imports passed\n"


@pytest.mark.parametrize("width", WIDTHS)
def test_styled_preview_also_fits_encoded_budget(width):
    for marks in range(640, 680, 5):
        diff = "--- a/a\n+++ b/a\n@@ -0 +6 @@\n"
        diff += "\n".join("+a" + "\u0301" * marks for _ in range(6))
        view = render_tool("edit_file", output=diff, status="completed", width=width)
        stream = io.StringIO()
        console = Console(
            file=stream, width=width, height=25, color_system="standard", force_terminal=True
        )
        assert console.width == width
        console.print(view)
        assert len(stream.getvalue().encode("utf-8")) <= PREVIEW_MAX_BYTES
        assert len(stream.getvalue().splitlines()) <= PREVIEW_MAX_LINES


@pytest.mark.parametrize("width", WIDTHS)
def test_styled_details_also_fit_encoded_budget(width):
    view = render_tool("custom", output="x" * 100_000, detail=True, width=width)
    stream = io.StringIO()
    # Explicit height also pins the width when TERM=dumb in the test shell.
    console = Console(
        file=stream, width=width, height=25, color_system="standard", force_terminal=True
    )
    assert console.width == width
    assert console.options.max_width == width
    console.print(view)
    encoded = stream.getvalue()
    assert len(encoded.encode("utf-8")) <= DETAIL_MAX_BYTES
    assert len(encoded.splitlines()) <= DETAIL_MAX_LINES


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("detail", (False, True))
def test_byte_heavy_single_grapheme_keeps_reason_or_output_prefix(width, detail):
    output = "caller reason: a" + "\u0301" * 100_000
    rendered = _render(
        render_tool("custom", output=output, status="failed", width=width, detail=detail),
        width,
    )
    _assert_budget(rendered, width, detail=detail)
    assert "caller reason:" in rendered
    if not detail:
        assert "└ caller reason:" in rendered
    else:
        assert "shortened in this view" in rendered


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("detail", (False, True))
@pytest.mark.parametrize(
    "source",
    ("done", "first\n  second\n", "[red]literal[/red]", "目录 αβ shell/slash", ""),
)
def test_render_result_short_output_is_exact_literal_text_without_framing(width, detail, source):
    view = render_result(source, width=width, detail=detail)
    assert isinstance(view, Text)
    assert view.plain == source
    assert _render(view, width) == source + "\n"
    assert not view.spans


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("detail", (False, True))
@pytest.mark.parametrize("kind", ("ascii", "cjk", "newlines", "combining"))
@pytest.mark.parametrize("debug_mode", (False, True))
def test_render_result_huge_output_bounds_plain_and_colored_display(
    width, detail, kind, debug_mode, monkeypatch
):
    if debug_mode:
        monkeypatch.setenv("KODER_UI_DEBUG", "1")
    payloads = {
        "ascii": "x" * 100_000,
        "cjk": "界" * 100_000,
        "newlines": "line\n" * 10_000,
        "combining": "a" + "\u0301" * 100_000,
    }
    source = payloads[kind]
    view = render_result(source, width=width, detail=detail)
    rendered = _render(view, width)
    _assert_budget(rendered, width, detail=detail)
    if detail and debug_mode:
        assert "Local display: truncated" in rendered
        assert "64 KiB / 2048 physical lines" in rendered
    elif detail:
        assert "shortened in this view" in rendered
        assert not any(term in rendered.lower() for term in DEBUG_ONLY_TERMS)
    else:
        assert "(ctrl+o)" in rendered
        assert not any(term in rendered.lower() for term in DEBUG_ONLY_TERMS)
    assert "Upstream retention:" not in rendered
    assert "complete" not in rendered
    assert "saved" not in rendered
    assert source == payloads[kind]
    stream = io.StringIO()
    console = Console(
        file=stream, width=width, height=25, color_system="standard", force_terminal=True
    )
    assert console.width == width
    console.print(view)
    encoded = stream.getvalue()
    assert len(encoded.encode("utf-8")) <= (DETAIL_MAX_BYTES if detail else PREVIEW_MAX_BYTES)
    assert len(encoded.splitlines()) <= (DETAIL_MAX_LINES if detail else PREVIEW_MAX_LINES)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("detail", (False, True))
def test_render_result_controls_and_markup_remain_inert(width, detail):
    source = "[red]literal[/red]\x1b[2J\x1b]8;;evil\x07X\x1b]8;;\x1b\\"
    source += "\r\t\b\x00\x9b31m\x9d8;;evil\x9c\u202e\u2066\u2028\ud800"
    view = render_result(source, width=width, detail=detail)
    rendered = _render(view, width)
    _assert_budget(rendered, width, detail=detail)
    assert rendered.startswith("[red]literal[/red]")
    assert r"\x1b" in rendered
    for control in (
        "\x1b",
        "\r",
        "\t",
        "\b",
        "\x00",
        "\x9b",
        "\x9d",
        "\x9c",
        "\u202e",
        "\u2066",
        "\u2028",
    ):
        assert control not in rendered
    segments = list(Console(file=io.StringIO(), width=width, height=25).render(view))
    assert not any(segment.control for segment in segments)
    assert not any(segment.style and segment.style.link for segment in segments)


def test_render_result_has_no_io_or_cross_call_history(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Result content must not perform I/O")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(Console, "__init__", forbidden)
    first = render_result("first")
    for detail in (False, True):
        assert isinstance(render_result("界" * 100_000, detail=detail), Text)
    assert first.plain == "first"
    assert render_result("first").plain == "first"
    assert capsys.readouterr() == ("", "")


# --- §11.3 tool grammar -------------------------------------------------------


def _plain(view: Text, width: int = 100) -> list[str]:
    return _render(view, width).splitlines()


@pytest.mark.parametrize(
    ("name", "verb"),
    [
        ("read_file", "Read"),
        ("write_file", "Wrote"),
        ("edit_file", "Edited"),
        ("append_file", "Edited"),
        ("list_directory", "Listed"),
        ("glob_search", "Searched"),
        ("grep_search", "Searched"),
        ("run_shell", "Ran"),
        ("git_command", "Ran"),
        ("web_search", "Searched web"),
        ("web_fetch", "Fetched"),
        ("task_delegate", "Agent"),
        ("agent_tool", "Agent"),
        ("mcp__github__create_issue", "Called github.create_issue"),
        ("custom_tool", "custom_tool"),
    ],
)
def test_header_uses_human_verbs(name, verb):
    assert _plain(render_tool(name, width=100))[0] == f"● {verb}"


def test_paths_are_relative_to_cwd_and_grep_patterns_quoted():
    cwd = "/work/repo"
    read = render_tool("read_file", inputs={"path": "/work/repo/src/a.py"}, cwd=cwd)
    assert _plain(read)[0] == "● Read src/a.py"
    outside = render_tool("read_file", inputs={"path": "/etc/hosts"}, cwd=cwd)
    assert _plain(outside)[0] == "● Read /etc/hosts"
    grep = render_tool("grep_search", inputs={"pattern": "def ", "path": "."}, cwd=cwd)
    assert _plain(grep)[0] == '● Searched "def "'
    git = render_tool("git_command", inputs={"command": "status --short"})
    assert _plain(git)[0] == "● Ran git status --short"


def test_multiline_command_is_one_line_and_truncated_to_width():
    view = render_tool("run_shell", inputs={"command": "echo one\necho two"}, width=100)
    assert _plain(view)[0] == "● Ran echo one …"
    long = render_tool("run_shell", inputs={"command": "x" * 300}, width=40)
    assert len(_plain(long, 40)) == 1 and _plain(long, 40)[0].endswith("…")


@pytest.mark.parametrize(
    ("name", "inputs", "output", "summary"),
    [
        ("read_file", {"path": "a"}, "     1|only", "1 line"),
        ("read_file", {"path": "a"}, "\n".join(f"{i:6d}|x" for i in range(1, 13)), "12 lines"),
        (
            "glob_search",
            {"pattern": "*.py"},
            "[FILE] b.py (20 bytes)\n[FILE] a.py (24 bytes)",
            "2 files",
        ),
        ("glob_search", {"pattern": "*"}, "No matches found", "No files"),
        ("grep_search", {"pattern": "def "}, "a.py\nb.py", "2 files"),
        (
            "grep_search",
            {"pattern": "def ", "output_mode": "content"},
            "a.py:1:def a\na.py:4:def b\nb.py:2:def c",
            "3 matches in 2 files",
        ),
        (
            "grep_search",
            {"pattern": "x", "output_mode": "count"},
            "a.py: 1\n\nTotal matches: 1",
            "1 match in 1 file",
        ),
        ("grep_search", {"pattern": "zzz"}, "No matches found", "No matches"),
        ("list_directory", {"path": "."}, "[DIR] src/\n[FILE] a.py", "2 items"),
        ("write_file", {"path": "a"}, "Created a (1 bytes)", "1 byte"),
    ],
)
def test_count_summaries_have_correct_plurals_and_no_literal_newlines(
    name, inputs, output, summary
):
    lines = _plain(render_tool(name, inputs=inputs, output=output, status="completed"))
    assert lines[1] == f"  └ {summary}"
    assert "\\n" not in "".join(lines)


@pytest.mark.parametrize(
    ("duration", "expected"),
    [(0.004, None), (1.23, "1.2s"), (65, "1m 05s"), (1234.5, "20m 34s")],
)
def test_completed_duration_format(duration, expected):
    header = _plain(render_tool("read_file", status="completed", duration=duration))[0]
    assert "e+" not in header
    if expected is None:
        assert "·" not in header
    else:
        assert header.endswith(f"· {expected}")


def test_running_elapsed_is_live_whole_seconds_after_one_second():
    assert _plain(render_tool("run_shell", inputs={"command": "sleep 9"}, duration=0.4))[0] == (
        "● Ran sleep 9"
    )
    assert _plain(render_tool("run_shell", inputs={"command": "sleep 9"}, duration=3.7))[0] == (
        "● Ran sleep 9 · 3s"
    )


def test_shell_success_previews_head_three_lines_with_fold_hint():
    output = "\n".join(f"row {index}" for index in range(1, 9))
    lines = _plain(
        render_tool("run_shell", inputs={"command": "ls"}, output=output, status="completed")
    )
    assert lines == [
        "● Ran ls",
        "  └ row 1",
        "    row 2",
        "    row 3",
        "    … +5 lines (ctrl+o)",
    ]
    empty = _plain(
        render_tool("run_shell", inputs={"command": "true"}, output="", status="completed")
    )
    assert empty == ["● Ran true", "  └ (no output)"]


def test_shell_failure_shows_last_three_lines_and_exit_code():
    output = "\n".join(f"log {index}" for index in range(1, 7)) + "\n[exit code]: 2"
    lines = _plain(
        render_tool("run_shell", inputs={"command": "make"}, output=output, status="failed")
    )
    assert lines == [
        "● Ran make",
        "  └ … +3 lines (ctrl+o)",
        "    log 4",
        "    log 5",
        "    log 6",
        "    exit 2",
    ]


def test_logic_failure_reason_is_rendered_in_error_color(colors):
    view = render_tool(
        "edit_file",
        inputs={"path": "sample.txt"},
        output="File has not been read yet. Read it first before editing it.",
        status="failed",
    )
    lines = _plain(view, 120)
    assert lines == [
        "● Edited sample.txt",
        "  └ File has not been read yet. Read it first before editing it.",
    ]
    reason_at = view.plain.index("File has")
    assert view.get_style_at_offset(Console(width=120), reason_at) == theme.rich_style("error")


def test_default_preview_and_details_hide_internal_diagnostics():
    view = render_tool(
        "read_file",
        inputs={"path": "a"},
        output="x",
        status="completed",
        call_id="call-secret-7",
        detail=True,
    )
    rendered = _render(view, 100)
    assert "call-secret-7" not in rendered
    assert not any(term in rendered.lower() for term in DEBUG_ONLY_TERMS)
    assert "Status: completed" in rendered and "Output:" in rendered


def test_todo_tool_routes_to_plan_block():
    todos = [
        {"content": "Read code", "status": "completed"},
        {"content": "Write tests", "status": "in_progress"},
        {"content": "Ship", "status": "pending"},
    ]
    lines = _plain(render_tool("todo_write", inputs={"todos": todos}, status="completed"))
    assert lines == [
        "● Updated plan",
        "  └ ☑ Read code",
        "    ◐ Write tests",
        "    ☐ Ship",
    ]


# --- Explored groups ------------------------------------------------------------


def _member(name, inputs, output, status="completed"):
    return {"name": name, "inputs": inputs, "output": output, "status": status}


def test_explored_group_lists_each_read_only_tool_under_one_header(colors):
    members = [
        _member("read_file", {"path": "sample.txt"}, "\n".join(f"{i:6d}|x" for i in range(12))),
        _member("grep_search", {"pattern": "def ", "output_mode": "content"}, "a.py:1:def a"),
        _member(
            "glob_search", {"pattern": "**/*.py"}, "[FILE] a.py (1 bytes)\n[FILE] b.py (1 bytes)"
        ),
        _member("read_file", {"path": "missing.txt"}, "File not found", status="failed"),
    ]
    view = render_explored(members, width=100)
    lines = _plain(view)
    assert lines == [
        "● Explored",
        "  └ Read sample.txt (12 lines)",
        '    Searched "def " (1 match in 1 file)',
        "    Searched **/*.py (2 files)",
        "    Read missing.txt (File not found)",
    ]
    assert _dot_style(view) == theme.rich_style("success")
    failed_at = view.plain.index("Read missing.txt")
    assert view.get_style_at_offset(Console(width=100), failed_at) == theme.rich_style("error")


def test_explored_group_running_member_keeps_header_muted_and_is_bounded():
    members = [_member("read_file", {"path": f"f{i}.py"}, "", status="running") for i in range(200)]
    view = render_explored(members, width=60)
    rendered = _render(view, 60)
    _assert_budget(rendered, 60)
    assert _dot_style(view) == theme.rich_style("muted")
    detail = _render(render_explored(members[:3], width=60, detail=True), 60)
    _assert_budget(detail, 60, detail=True)
    assert detail.count("Tool: read_file") == 3
