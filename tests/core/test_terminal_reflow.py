from io import StringIO

import pytest
from rich.console import Console

# --- WP3: completed Rich output routed to the next renderer (D8) -------------


def _routed(monkeypatch):
    """Capture what print_reflowable hands to the mounted next host."""
    import koder_agent.ui.output as ui_output

    emitted = []

    def fake_route(renderable):
        emitted.append(renderable)
        return True

    monkeypatch.setattr(ui_output, "route_output", fake_route)
    return emitted


def _paint(renderable, width=60):
    from koder_agent.ui.segments import render_to_fragments

    render_section = getattr(renderable, "render_section", None)
    content = render_section(width, detail=False) if callable(render_section) else renderable
    return render_to_fragments(content, width=width)


def test_routed_markup_string_is_parsed_not_shown_literally(monkeypatch):
    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.segments import fragments_text

    emitted = _routed(monkeypatch)
    console = Console(file=StringIO(), force_terminal=True)

    print_reflowable(console, "[dim]Switched to session: abc[/dim]")

    assert console.file.getvalue() == ""
    fragments = _paint(emitted[0])
    assert fragments_text(fragments) == "Switched to session: abc"
    assert all("dim" in style for style, text in fragments if text.strip())


def test_routed_panel_with_markup_content_is_parsed(monkeypatch):
    from rich.panel import Panel

    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.segments import fragments_text

    emitted = _routed(monkeypatch)
    print_reflowable(
        Console(file=StringIO()), Panel("[bold]Shortcuts[/bold]", title="[red]E[/red]")
    )

    text = fragments_text(_paint(emitted[0]))
    assert "Shortcuts" in text and "E" in text
    assert "[bold]" not in text and "[/bold]" not in text and "[red]" not in text


def test_routed_invalid_markup_falls_back_to_literal_text(monkeypatch):
    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.segments import fragments_text

    emitted = _routed(monkeypatch)
    print_reflowable(Console(file=StringIO()), "closing tag [/oops] stays literal")

    assert fragments_text(_paint(emitted[0])) == "closing tag [/oops] stays literal"


def test_routed_markup_never_emits_terminal_controls(monkeypatch):
    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.segments import fragments_text

    emitted = _routed(monkeypatch)
    print_reflowable(Console(file=StringIO()), "[link=https://x.test]ok[/link] \x1b[2J\x07end")

    text = fragments_text(_paint(emitted[0]))
    assert "\x1b" not in text and "\x07" not in text
    assert text.startswith("ok ") and text.endswith("end")


def test_routed_renderable_rewraps_at_paint_width(monkeypatch):
    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.segments import fragments_text

    emitted = _routed(monkeypatch)
    print_reflowable(Console(file=StringIO(), width=200), "[bold]" + "word " * 20 + "[/bold]")

    narrow = fragments_text(_paint(emitted[0], width=20))
    assert max(len(line) for line in narrow.splitlines()) <= 20
    assert len(narrow.splitlines()) > 1


def test_host_native_sections_are_routed_unchanged(monkeypatch):
    from koder_agent.core.terminal_reflow import print_reflowable

    class Native:
        def render_section(self, width, *, detail=False):
            return "native"

    emitted = _routed(monkeypatch)
    native = Native()
    print_reflowable(Console(file=StringIO()), native)
    assert emitted == [native]


def test_unrouted_output_still_prints_to_console_with_markup(monkeypatch):
    import koder_agent.ui.output as ui_output
    from koder_agent.core.terminal_reflow import print_reflowable

    monkeypatch.setattr(ui_output, "route_output", lambda _renderable: False)
    output = StringIO()
    print_reflowable(Console(file=output, color_system=None), "[dim]legacy[/dim]")
    assert output.getvalue() == "legacy\n"


def test_next_output_active_reflects_bound_host():
    import koder_agent.ui.output as ui_output
    from koder_agent.core.terminal_reflow import next_output_active

    assert next_output_active() is False
    token = ui_output._output_port.set(object())
    try:
        assert next_output_active() is True
    finally:
        ui_output._output_port.reset(token)
    assert next_output_active() is False


@pytest.mark.asyncio
async def test_markup_through_a_real_next_host_paints_without_tags(monkeypatch, tmp_path):
    from rich.panel import Panel

    from koder_agent.core.terminal_reflow import print_reflowable
    from koder_agent.ui.output import bind_output, reset_output
    from koder_agent.ui.segments import fragments_text
    from tests.ui.test_host import mounted_terminal

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TERM", "xterm-256color")
    async with mounted_terminal() as (_prompt, host, _queue, _pipe, output):
        token = bind_output(host)
        try:
            print_reflowable(Console(), "[dim]Switched to session: s1[/dim]")
            print_reflowable(Console(), Panel("[bold]Shortcuts[/bold]"))
            await host.flush()
        finally:
            reset_output(token)
        painted = "".join(fragments_text(host._fragments(s.key)) for s in host.state.sections)
        assert "Switched to session: s1" in painted and "Shortcuts" in painted
        assert "[dim]" not in painted and "[bold]" not in painted
        assert "[dim]" not in "".join(output.writes)
