"""The mounted next host's details pager (§11.3 WP8): real keys, real paint."""

import pytest
import pytest_asyncio
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from rich.text import Text

from koder_agent.ui.contracts import SectionKind
from koder_agent.ui.copy import DEBUG_ONLY_TERMS
from koder_agent.ui.segments import fragments_text
from koder_agent.ui.transcript import FOOTER_KEYS
from tests.ui.test_host import mounted_terminal, until

CTRL_O = "\x0f"


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("KODER_UI_DEBUG", raising=False)
    async with mounted_terminal() as mounted:
        yield mounted


def lines(host):
    return fragments_text(host.visible_fragments()).split("\n")


def screen_text(host):
    screen = host.app.renderer.last_rendered_screen
    if screen is None:
        return ""
    return "\n".join(
        "".join(cells[column].char for column in sorted(cells))
        for _, cells in sorted(screen.data_buffer.items())
    )


async def seed(host, turns=3, rows=30):
    for turn in range(turns):
        host.add_output(Text(f"› question {turn}"), kind=SectionKind.USER, text=f"q{turn}")
        body = "\n".join(f"answer {turn} row {row:02}" for row in range(rows))
        host.add_output(Text(body), kind=SectionKind.ASSISTANT, text=body)
    await host.flush()


async def painted(host):
    initial = host.app.render_counter
    host.invalidate()
    await until(lambda: host.app.render_counter > initial)


@pytest.mark.asyncio
async def test_ctrl_o_opens_at_newest_block_with_fixed_title_and_footer(terminal):
    _prompt, host, _queue, pipe, output = terminal
    await seed(host)
    draft = Document("keep this draft", cursor_position=4)
    host.buffer.set_document(draft)
    pipe.send_text(CTRL_O)
    await until(lambda: host.state.details_open)
    await painted(host)
    frame = lines(host)
    assert frame[0].startswith("Transcript · ") and frame[0].endswith("%")
    assert frame[1] == "answer 2 row 00"
    assert frame[-1] == FOOTER_KEYS
    # The frame is the viewport: the window never scrolls it away.
    assert len(frame) == host.live_height()
    assert host.scroll_position(len(frame)) == 0
    text = screen_text(host)
    assert "Transcript · " in text and FOOTER_KEYS in text
    assert "keep this draft" in text
    for _ in range(40):
        pipe.send_text("\x1b[6~")
    await until(lambda: host.pager.top == host.pager.max_top)
    await painted(host)
    assert screen_text(host).count("Transcript · 100%") == 1
    assert FOOTER_KEYS in screen_text(host)
    # Inline, never the alternate screen.
    assert "\x1b[?1049h" not in "".join(output.writes)
    pipe.send_text("q")
    await until(lambda: not host.state.details_open)
    assert host.buffer.document == draft
    assert host.app.layout.current_control is host.input_control


@pytest.mark.asyncio
async def test_details_open_at_the_block_advertising_ctrl_o(terminal):
    _prompt, host, _queue, _pipe, _output = terminal
    await seed(host, turns=1)
    host.add_output(Text("› run it"), kind=SectionKind.USER, text="run it")
    tool = host.add_output(
        Text("● Ran make\n  └ line 1\n    … +40 lines (ctrl+o)"), kind=SectionKind.TOOL
    )
    host.add_output(Text("\n".join(f"tail {i}" for i in range(40))), kind=SectionKind.ASSISTANT)
    await host.flush()
    host.toggle_details()
    assert lines(host)[1] == "● Ran make"
    assert host.pager.top == host.pager._doc.starts[tool]
    host.toggle_details()
    # An explicit anchor wins over the default.
    host.toggle_details(anchor=host.state.sections[0].key)
    assert lines(host)[1] == "› question 0"
    assert host.pager.top == 0


@pytest.mark.asyncio
async def test_pager_keys_home_end_search_and_prompt_jumps(terminal):
    _prompt, host, _queue, pipe, _output = terminal
    await seed(host)
    host.toggle_details()
    assert lines(host)[1] == "answer 2 row 00"
    pipe.send_text("g")
    await until(lambda: host.pager.top == 0)
    assert lines(host)[1] == "› question 0"
    pipe.send_text("G")
    await until(lambda: host.pager.top == host.pager.max_top)
    pipe.send_text("\x1b[H")
    await until(lambda: host.pager.top == 0)
    pipe.send_text("\x1b[F")
    await until(lambda: host.pager.top == host.pager.max_top)
    pipe.send_text("g}")
    await until(lambda: lines(host)[1] == "› question 1")
    pipe.send_text("}")
    await until(lambda: lines(host)[1] == "› question 2")
    pipe.send_text("{")
    await until(lambda: lines(host)[1] == "› question 1")

    # "/" opens search input: q, g and space are query text, not commands.
    pipe.send_text("g/row 0q")
    await until(lambda: host.pager.query == "row 0q")
    assert host.state.details_open
    assert "no matches" in lines(host)[-1]
    pipe.send_text("\x7f5")
    await until(lambda: host.pager.query == "row 05")
    assert lines(host)[-1].startswith("/row 05")
    assert "1/3" in lines(host)[-1]
    pipe.send_text("\r")
    await until(lambda: not host.pager.typing)
    assert host.state.details_open, "Enter accepts the search, it does not close"
    assert "1/3 · n/N" in lines(host)[-1]
    assert "answer 0 row 05" in lines(host)
    pipe.send_text("n")
    await until(lambda: "2/3" in lines(host)[-1])
    assert "answer 1 row 05" in lines(host)
    pipe.send_text("N")
    await until(lambda: "1/3" in lines(host)[-1])
    # Esc clears the search first, then closes the pager.
    pipe.send_text("\x1b")
    await until(lambda: host.pager.query == "")
    assert host.state.details_open
    assert lines(host)[-1] == FOOTER_KEYS
    pipe.send_text("\x1b")
    await until(lambda: not host.state.details_open)


@pytest.mark.asyncio
async def test_default_view_hides_internal_diagnostics(terminal, monkeypatch):
    _prompt, host, _queue, _pipe, _output = terminal
    host.restore_history(
        [
            {"role": "user", "content": "stored question"},
            {"role": "assistant", "content": "stored answer"},
        ]
    )
    host.state.pruned_sections = 3
    await seed(host, turns=1, rows=2)
    host.toggle_details()
    host.pager.home()
    text = host.details_text()
    assert "Stored conversation" in text
    assert "stored question" in text and "stored answer" in text
    assert "3 earlier blocks are only in terminal scrollback" in text
    lowered = text.lower()
    for term in DEBUG_ONLY_TERMS:
        assert term not in lowered, term
    assert host.state.owner.session_id not in text
    host.toggle_details()

    monkeypatch.setenv("KODER_UI_DEBUG", "1")
    host.toggle_details()
    text = host.details_text()
    assert "Debug" in text
    assert f"Session: {host.state.owner.session_id}" in text
    assert "Pruned blocks: 3" in text
    host.toggle_details()


@pytest.mark.asyncio
async def test_paint_reuses_block_cache_and_restored_entries(terminal, monkeypatch):
    _prompt, host, _queue, _pipe, output = terminal
    host.restore_history([{"role": "user", "content": f"stored {i}"} for i in range(20)])
    await seed(host)
    host.toggle_details()
    await painted(host)
    calls = []
    original = host._fragments

    def counting(key, *, detail=False):
        calls.append(key)
        return original(key, detail=detail)

    monkeypatch.setattr(host, "_fragments", counting)
    import koder_agent.ui.host as host_module

    rendered = []
    original_render = host_module.render_to_fragments

    def counting_render(*args, **kwargs):
        rendered.append(args)
        return original_render(*args, **kwargs)

    monkeypatch.setattr(host_module, "render_to_fragments", counting_render)
    for _ in range(5):
        first = host.visible_fragments()
        assert host.visible_fragments() is first
        host.stream_view.line_count()
        host.stream_view.cursor_position()
        host.live_height()
        host.pager.scroll(-1)
        assert host.visible_fragments() is not first
    await painted(host)
    assert calls == []
    assert rendered == []
    # A new block renders once; the rest stay cached.
    host.add_output(Text("arrived during details"))
    host.visible_fragments()
    assert len(calls) == 1
    # A width change re-renders every block for the new width.
    output.size = Size(rows=32, columns=60)
    host.visible_fragments()
    assert len(calls) > 1
    host.toggle_details()


@pytest.mark.asyncio
async def test_details_frame_fits_between_title_and_composer_on_resize(terminal):
    _prompt, host, _queue, _pipe, output = terminal
    await seed(host)
    host.buffer.set_document(Document("draft"))
    host.toggle_details()
    for rows, columns in ((32, 80), (14, 50), (40, 120)):
        output.size = Size(rows=rows, columns=columns)
        await painted(host)
        text = screen_text(host)
        assert "Transcript · " in text
        assert FOOTER_KEYS[: columns - 1] in text
        assert "draft" in text
        assert len(lines(host)) <= rows
    host.toggle_details()
