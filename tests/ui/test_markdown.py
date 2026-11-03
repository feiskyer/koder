"""Pure Markdown streaming/rendering checks; no terminal or application profile."""

from __future__ import annotations

import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from io import StringIO

import pytest
from rich.console import Console

from koder_agent.ui.markdown import (
    MarkdownBlock,
    MarkdownStream,
    MarkdownUpdate,
    render_markdown,
)

TABLE_SETEXT_DOCUMENTS = (
    "| Name |\n---\n| value |\n",
    "| A | B |\n| --- | --- |\n===\n| x | y |\n",
)

DOCUMENTS = (
    "",
    "\n\n",
    "# Heading\n\nFirst paragraph.\n\nSecond paragraph without a newline",
    "Setext heading\n===\n\nAnother heading\n---\n\n正文，emoji 👩🏽‍💻🧪，e\u0301。",
    "Before.\n\n```python\nprint('``` is not a close')\n\nprint('你好')\n```\n\nAfter.",
    "~~~~diff\n-old\n+new\n~~~\n~~~~~\t\n\nDone",
    "````text\n```\n~~~\n```` not a close\n    ````\n````\n",
    "- first\n\n  continuation\n\n  - nested\n\n- second\n\nAfter the list.\n\nEnd",
    "1. first\n2. second\n\n   ```python\n   x = 1\n   ```\n\nOutside\n\nEnd",
    "> quoted\n>\n> - nested\n>\n>   paragraph\n\nOutside\n\nEnd",
    "    indented code\n\n    more code\n\nOutside\n\nEnd",
    "| Name | Value |\n| :--- | ---: |\n| 中文 | 🧪 |\n| other | 2 |\n\nEnd",
    "See [label][ref], ![alt][pic], [shortcut], [collapsed][].\n\n"
    '[ref]: <https://example.invalid> "title"\n[pic]: /image.png\n\nLast',
    "CRLF heading\r\n---\r\n\r\n~~~text\r\nhello\r\n~~~\r\n\r\nEnd",
    "Literal [bold]brackets[/bold] and \x1b[31mraw\x07 controls\n\nEnd",
    "Prose\n```text\nbody\n```\n# Heading\nMore\n\n",
    "\tcode\n\n\tmore\n\nEnd",
    "a | b\n--- | ---\none | two\n\nEnd",
    "unterminated\n\n```python\nprint('still live')",
    *TABLE_SETEXT_DOCUMENTS,
)


def _check_progress(stream, update, source, blocks, indices):
    for block in update.committed:
        assert block.source
        assert block.index not in indices
        if blocks:
            assert block.index > blocks[-1].index
        indices.add(block.index)
        blocks.append(block)
    committed = "".join(block.source for block in blocks)
    assert stream.source == source
    assert stream.committed_source == committed
    assert committed + (update.tail.source if update.tail else "") == source
    if update.tail:
        assert update.tail.source
        assert update.tail.index not in indices
        if blocks:
            assert update.tail.index > blocks[-1].index


@pytest.mark.parametrize("source", DOCUMENTS)
@pytest.mark.parametrize("seed", range(8))
def test_randomized_snapshots_are_lossless_and_finalization_is_idempotent(source, seed):
    rng = random.Random(seed)
    stream = MarkdownStream()
    blocks = []
    indices = set()
    offset = 0
    while offset < len(source):
        offset = min(len(source), offset + rng.randint(1, 19))
        snapshot = source[:offset]
        update = stream.update(snapshot)
        _check_progress(stream, update, snapshot, blocks, indices)
        duplicate = stream.update(snapshot)
        assert duplicate.committed == ()
        assert duplicate.tail == update.tail
    final = stream.update(source, final=True)
    _check_progress(stream, final, source, blocks, indices)
    assert final.tail is None
    assert "".join(block.source for block in blocks) == source
    assert stream.update(source, final=True) == MarkdownUpdate((), None)
    assert stream.update(source) == MarkdownUpdate((), None)
    with pytest.raises(ValueError, match="final"):
        stream.update(source + "x")


@pytest.mark.parametrize("source", DOCUMENTS)
def test_every_codepoint_boundary_preserves_sources(source):
    stream = MarkdownStream()
    blocks = []
    indices = set()
    for offset in range(len(source) + 1):
        _check_progress(stream, stream.update(source[:offset]), source[:offset], blocks, indices)
    _check_progress(stream, stream.update(source, final=True), source, blocks, indices)


def test_blocks_and_updates_are_immutable():
    block = MarkdownBlock(0, "source")
    update = MarkdownUpdate((block,), block)
    with pytest.raises(FrozenInstanceError):
        block.source = "different"
    with pytest.raises(FrozenInstanceError):
        update.tail = None
    assert isinstance(update.committed, tuple)


def test_paragraphs_and_headings_leave_the_live_area_before_final():
    stream = MarkdownStream()
    assert stream.update("First\n").committed == ()
    first = stream.update("First\n\n")
    assert first.committed == (MarkdownBlock(0, "First\n\n"),)
    assert first.tail is None
    heading = stream.update("First\n\n# Heading\n")
    assert heading.committed == (MarkdownBlock(1, "# Heading\n"),)
    next_tail = stream.update("First\n\n# Heading\nNext")
    assert next_tail.tail == MarkdownBlock(2, "Next")
    assert stream.update(stream.source, final=True).committed == (next_tail.tail,)


@pytest.mark.parametrize("underline", ["---", "===", "-", "  ===  "])
def test_incomplete_setext_headings_stay_live(underline):
    stream = MarkdownStream()
    source = "Title\n" + underline
    update = stream.update(source)
    assert update.committed == ()
    assert update.tail.source == source
    closed = stream.update(source + "\n")
    assert closed.committed == (MarkdownBlock(update.tail.index, source + "\n"),)
    assert closed.tail is None


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ("```python", "```"),
        ("````text", "`````"),
        ("~~~diff", "~~~~"),
        ("   ```python", "  ```\t "),
        ("~~~", "   ~~~"),
    ],
)
def test_fences_require_a_complete_valid_closing_line(opening, closing):
    stream = MarkdownStream()
    source = opening + "\nbody\n\n" + closing
    live = stream.update(source)
    assert live.committed == ()
    assert live.tail.source == source
    closed = stream.update(source + "\n")
    assert closed.committed == (MarkdownBlock(live.tail.index, source + "\n"),)
    assert closed.tail is None


@pytest.mark.parametrize(
    "not_a_close",
    ["```", "~~~~", "````text", "```` text", "    ````", "\t````", "> ````", "x ````"],
)
def test_wrong_fence_character_length_suffix_or_indentation_never_closes(not_a_close):
    stream = MarkdownStream()
    source = "````python\nbody\n" + not_a_close + "\n\n"
    update = stream.update(source)
    assert update.committed == ()
    assert update.tail.source == source
    closed = stream.update(source + "````\n")
    assert closed.committed == (MarkdownBlock(update.tail.index, source + "````\n"),)


def test_partial_closing_fence_can_become_non_closing_text():
    stream = MarkdownStream()
    source = "```text\nbody\n```"
    tail = stream.update(source).tail
    source += "not a close\n\nmore\n"
    assert stream.update(source) == MarkdownUpdate((), MarkdownBlock(tail.index, source))
    assert stream.update(source + "```\n").committed[0].source == source + "```\n"


def test_backtick_in_opening_info_is_not_a_fence():
    source = "```not`a`fence\nplain\n\n"
    update = MarkdownStream().update(source)
    assert update.committed == (MarkdownBlock(0, source),)
    assert update.tail is None


@pytest.mark.parametrize(
    "container",
    [
        "- one\n\n  continued\n\n- two\n\n",
        "1. one\n\n2. two\n\n",
        "> one\n>\n> two\n\n> three\n\n",
        "    one\n\n    two\n\n",
        "- ```text\n  one\n\n  ```\n\n- two\n\n",
        "- outer\n  - inner\n\n    paragraph\n\n- last\n\n",
    ],
)
def test_blank_lines_do_not_prematurely_split_containers(container):
    stream = MarkdownStream()
    prefix = "Intro\n\n"
    assert stream.update(prefix).committed
    for offset in range(1, len(container) + 1):
        live = stream.update(prefix + container[:offset])
        assert live.committed == ()
        assert live.tail.source == container[:offset]
    partial = stream.update(prefix + container + "Out")
    assert partial.committed == ()
    outside = stream.update(prefix + container + "Outside\n")
    assert outside.committed == (MarkdownBlock(partial.tail.index, container),)
    assert outside.tail.source == "Outside\n"


def test_tables_remain_whole_until_a_safe_boundary():
    stream = MarkdownStream()
    table = "| A | B |\n| --- | --- |\n| 1 | 2 |\n| 中文 | 🧪 |\n"
    for offset in range(len(table) + 1):
        assert stream.update(table[:offset]).committed == ()
    update = stream.update(table + "\n")
    assert update.committed == (MarkdownBlock(0, table + "\n"),)


@pytest.mark.parametrize("prefix", ["100. item\n", "> quote\n", "    indented code\n"])
@pytest.mark.parametrize("indent", ["", " ", "   "])
def test_fence_interrupting_a_container_is_not_split_at_internal_blanks(prefix, indent):
    stream = MarkdownStream()
    opening = indent + "```text\n"
    source = prefix + opening + "body\n\n"
    blocks = list(stream.update(source).committed)
    source += "still code\n"
    blocks.extend(stream.update(source).committed)
    assert opening not in stream.committed_source
    assert stream.committed_source in ("", prefix)
    source += "```\n"
    blocks.extend(stream.update(source, final=True).committed)
    assert "".join(block.source for block in blocks) == source


def test_nested_fence_and_heading_do_not_prematurely_end_the_parent_list():
    stream = MarkdownStream()
    source = "- first\n\n  ## Nested heading\n\n  ```text\n  code\n\n  more\n  ```\n\n- last\n\n"
    for offset in range(1, len(source) + 1):
        assert stream.update(source[:offset]).committed == ()
    complete = stream.update(source + "Outside\n")
    assert complete.committed == (MarkdownBlock(0, source),)
    assert complete.tail.source == "Outside\n"


def test_rewrite_before_any_commit_retires_live_identity_and_parser_state():
    stream = MarkdownStream()
    old = stream.update("```python\nunfinished").tail
    replacement = stream.update("Replacement")
    assert replacement.tail.index > old.index
    assert replacement.committed == ()
    final = stream.update("Replacement\n\n")
    assert final.committed == (MarkdownBlock(replacement.tail.index, "Replacement\n\n"),)


def test_removed_live_indices_are_not_recycled():
    stream = MarkdownStream()
    old = stream.update("old").tail
    assert stream.update("") == MarkdownUpdate((), None)
    new = stream.update("new").tail
    assert new.index > old.index
    assert stream.update("new", final=True).committed == (new,)


@pytest.mark.parametrize("stale", ["", "Committed\n", "different", "Committed\n\nreplacement"])
def test_stale_or_nonprefix_updates_after_commit_are_atomic_errors(stale):
    stream = MarkdownStream()
    source = "Committed\n\nlive"
    update = stream.update(source)
    with pytest.raises(ValueError, match="prefix|append"):
        stream.update(stale, final=True)
    assert stream.source == source
    assert stream.committed_source == "Committed\n\n"
    assert stream.update(source).tail == update.tail
    appended = stream.update(source + " text", final=True)
    assert appended.committed == (MarkdownBlock(update.tail.index, "live text"),)


@pytest.mark.parametrize("invalid", [None, 1, b"markdown", ["markdown"]])
def test_invalid_source_does_not_change_stream(invalid):
    stream = MarkdownStream()
    live = stream.update("live")
    with pytest.raises(TypeError):
        stream.update(invalid)
    assert stream.source == "live"
    assert stream.update("live") == live


def test_final_must_be_boolean():
    stream = MarkdownStream()
    with pytest.raises(TypeError):
        stream.update("text", final="yes")
    assert stream.source == ""


def test_source_keeps_original_whitespace_controls_and_unicode():
    source = "\n中文\r\n👩🏽‍💻 e\u0301\u2028\u2029\x00\x1b\ud800\t \n\nNo newline "
    stream = MarkdownStream()
    update = stream.update(source, final=True)
    assert "".join(block.source for block in update.committed) == source
    assert stream.source == stream.committed_source == source


def test_large_progression_scans_each_line_once_without_searching_committed_prefix():
    scanned_lines = []
    searched_characters = 0

    class ObservedStream(MarkdownStream):
        def _consume_line(self, line, start, end, committed):
            scanned_lines.append((start, end))
            return super()._consume_line(line, start, end, committed)

    class ObservedSource(str):
        def find(self, sub, start=0, end=None):
            nonlocal searched_characters
            limit = len(self) if end is None else end
            result = super().find(sub, start, limit)
            searched_characters += (result + len(sub) if result >= 0 else limit) - start
            return result

    paragraphs = [f"Paragraph {number}: {'Long 中文 🧪 text. ' * 8}\n\n" for number in range(2500)]
    source = "".join(paragraphs) + "last unfinished line " * 1000
    stream = ObservedStream()
    blocks = []
    for offset in range(113, len(source), 113):
        blocks.extend(stream.update(ObservedSource(source[:offset])).committed)
    blocks.extend(stream.update(ObservedSource(source), final=True).committed)
    assert "".join(block.source for block in blocks) == source
    assert len(blocks) >= len(paragraphs)
    assert len(scanned_lines) == source.count("\n")
    assert len(set(scanned_lines)) == len(scanned_lines)
    assert all(left[1] == right[0] for left, right in zip(scanned_lines, scanned_lines[1:]))
    assert searched_characters == len(source)


def _token_signature(tokens):
    return [
        (
            token.type,
            token.tag,
            token.nesting,
            token.content,
            token.info,
            token.markup,
            token.hidden,
            token.attrs,
            _token_signature(token.children or []),
        )
        for token in tokens
    ]


@pytest.mark.parametrize("source", DOCUMENTS)
def test_committed_pieces_keep_the_whole_document_block_and_inline_structure(source):
    stream = MarkdownStream()
    blocks = []
    for offset in range(1, len(source) + 1):
        blocks.extend(stream.update(source[:offset]).committed)
    blocks.extend(stream.update(source, final=True).committed)
    signatures = []
    for block in blocks:
        signatures.extend(_token_signature(render_markdown(block.source).parsed))
    assert signatures == _token_signature(render_markdown(source).parsed)


@pytest.mark.parametrize("source", TABLE_SETEXT_DOCUMENTS)
@pytest.mark.parametrize("seed", range(8))
def test_setext_like_table_lines_keep_randomized_block_token_and_render_structure(source, seed):
    stream = MarkdownStream()
    randomizer = random.Random(seed)
    blocks = []
    indices = set()
    offset = 0
    while offset < len(source):
        offset = min(len(source), offset + randomizer.randint(1, 11))
        update = stream.update(source[:offset])
        _check_progress(stream, update, source[:offset], blocks, indices)
        assert update.committed == ()
    final = stream.update(source, final=True)
    _check_progress(stream, final, source, blocks, indices)
    assert final.tail is None
    assert len(blocks) == 1
    assert _token_signature(render_markdown(blocks[0].source).parsed) == _token_signature(
        render_markdown(source).parsed
    )
    assert _plain(blocks[0].source) == _plain(source)


@pytest.mark.parametrize("source", ["Plain | text\n===\n", "| A | B |\n---\n"])
def test_pipe_in_genuine_setext_heading_does_not_force_table_context(source):
    update = MarkdownStream().update(source)
    assert update.committed == (MarkdownBlock(0, source),)
    assert update.tail is None
    assert render_markdown(source).parsed[0].type == "heading_open"


@pytest.mark.parametrize("seed", range(40))
def test_mixed_construct_progressions_keep_stable_rendering_structure(seed):
    rng = random.Random(seed)
    lines = [
        "paragraph",
        "a | b",
        "| --- | --- |",
        "| c | d |",
        "- one",
        "  - nested",
        "1. one",
        "2. two",
        "  continuation",
        "    indented code",
        "> quoted",
        "> ```",
        "```",
        "````",
        "~~~",
        "~~~diff",
        "  ```",
        " ```text",
        "   ```",
        "# heading",
        "  # inner",
        "---",
        "===",
        "- - -",
        "___",
        "[ref]: /url",
        "[link][ref]",
        "",
        "   ",
        " \t",
        "\tcode",
    ]
    source = "\n".join(rng.choice(lines) for _ in range(25))
    stream = MarkdownStream()
    blocks = []
    offset = 0
    while offset < len(source):
        offset = min(len(source), offset + rng.randint(1, 23))
        blocks.extend(stream.update(source[:offset]).committed)
    blocks.extend(stream.update(source, final=True).committed)
    signatures = []
    for block in blocks:
        signatures.extend(_token_signature(render_markdown(block.source).parsed))
    assert signatures == _token_signature(render_markdown(source).parsed), (
        source,
        [block.source for block in blocks],
    )


def _segments(source, width=100):
    console = Console(
        file=StringIO(),
        width=width,
        force_terminal=True,
        color_system="truecolor",
        markup=False,
        highlight=False,
        emoji=False,
        _environ={},
    )
    return list(console.render(render_markdown(source)))


def _plain(source, width=100):
    return "".join(segment.text for segment in _segments(source, width))


def test_rich_markdown_supports_headings_lists_code_and_tables():
    source = "# Heading\n\n- first\n- second\n\n```python\nprint('hi')\n```\n\n"
    source += "| Key | Value |\n| --- | --- |\n| 中文 | 🧪 |\n"
    rendered = _plain(source)
    for text in ("Heading", "first", "second", "print('hi')", "Key", "Value", "中文", "🧪"):
        assert text in rendered
    assert "# Heading" not in rendered
    assert "```" not in rendered
    assert "•" in rendered


def test_diff_fence_uses_rich_syntax_highlighting(color_terminal):
    segments = _segments("```diff\n-old line\n+new line\n```\n")
    removed = [segment.style for segment in segments if "-old line" in segment.text]
    added = [segment.style for segment in segments if "+new line" in segment.text]
    assert removed and added
    assert removed[0].color is not None
    assert added[0].color is not None
    assert removed[0].color != added[0].color


@pytest.mark.parametrize(
    ("language", "body"),
    [
        ("python", 'print("hello, koder")\nprint("中文 copy 验证")'),
        ("python", "def answer():\n    return 42\n\nprint(answer())"),
        ("diff", "-old line\n+new line\n unchanged context"),
        ("text", "literal [bold]code[/bold]\n第二行 e\u0301 👩\u200d💻"),
    ],
)
@pytest.mark.parametrize("closed", [False, True])
def test_top_level_code_has_no_decorative_copy_padding(language, body, closed):
    source = f"```{language}\n{body}\n" + ("```\n" if closed else "")
    # The terminal owns trailing cell padding. Leading indentation and blank
    # lines inside code are source text, not removable presentation decoration.
    rendered_lines = [line.rstrip() for line in _plain(source).splitlines()]
    assert rendered_lines == body.splitlines()
    assert render_markdown(source).markup == source


def test_indented_code_removes_only_markdown_indent_not_language_indent():
    source = "    def answer():\n        return 42\n\n"
    # The trailing source blank line renders as the block separator (§11.2).
    assert [line.rstrip() for line in _plain(source).splitlines()] == [
        "def answer():",
        "    return 42",
        "",
    ]


def test_compact_code_does_not_change_rich_markdown_element_registry():
    from rich.markdown import CodeBlock, Markdown

    original = dict(Markdown.elements)
    _plain("```python\nprint('one')\nprint('two')\n```\n")
    assert Markdown.elements == original
    assert Markdown.elements["fence"] is CodeBlock
    assert Markdown.elements["code_block"] is CodeBlock


@pytest.mark.parametrize(
    "literal",
    [
        "[label][ref]",
        "![alt][ref]",
        "[shortcut]",
        "[collapsed][]",
        "[*emphasized label*][ref]",
        "![**bold alt**][ref]",
        '[ref]: <https://example.invalid> "title"',
        "[ref]:\n  /path\n  'title'",
        "[bold]literal[/bold]",
        "[link=https://example.invalid]label[/link]",
    ],
)
def test_reference_syntax_definitions_and_rich_brackets_are_literal(literal):
    rendered = _plain(literal)
    assert literal in "\n".join(line.rstrip() for line in rendered.splitlines())
    assert "🌆" not in rendered


def test_future_reference_definitions_do_not_reinterpret_committed_blocks():
    stream = MarkdownStream()
    first = "See [*label*][ref] and ![alt][pic].\n\n"
    block = stream.update(first).committed[0]
    before = _plain(block.source)
    definitions = "[ref]: https://example.invalid\n[pic]: /image.png\n"
    stream.update(first + definitions, final=True)
    assert _plain(block.source) == before
    combined = _plain(first + definitions)
    assert before.rstrip() in combined
    assert "[*label*][ref]" in combined
    assert "![alt][pic]" in combined
    assert "[ref]: https://example.invalid" in combined


@pytest.mark.parametrize(
    "source",
    [
        "[label](https://example.invalid)",
        "<https://example.invalid>",
        "![alt](https://example.invalid/image.png)",
        "\x1b[2J\x1b]8;;https://example.invalid\x07click\x1b]8;;\x07",
        "before &#x1b;[2J &#27;]8;;example&#7; &#x85; &#x7f; after",
        "```text\n\x1b[31mred\x00\x08\x07\x9b\x7f\n```",
    ],
)
def test_rich_output_contains_no_terminal_controls_links_or_metadata(source):
    segments = _segments(source)
    for segment in segments:
        assert segment.control is None
        assert not segment.style or (segment.style.link is None and not segment.style.meta)
        assert all(
            char in "\n\t" or not (ord(char) < 32 or 127 <= ord(char) < 160)
            for char in segment.text
        )
    if "\x1b" in source or "&#x1b;" in source:
        assert "\ufffd" in "".join(segment.text for segment in segments)


@pytest.mark.parametrize("width", [1, 2, 7, 80])
@pytest.mark.parametrize(
    "source",
    [
        "",
        "# Head",
        "- outer\n  - inner",
        "| A | B |\n| --- | --- |\n| long value | 🧪 |",
        "```diff\n-old\n+new",
        "> quote\n>\n> paragraph",
        "Partial **bold and [link",
        "<script>literal HTML</script>",
    ],
)
def test_live_and_stable_markdown_render_at_narrow_widths(source, width):
    assert isinstance(_plain(source, width), str)


def test_html_and_controls_are_visible_not_executed_or_silently_hidden():
    source = "<script>literal</script> and \x1b[2J"
    rendered = _plain(source)
    assert "<script>literal</script>" in rendered
    assert "\ufffd[2J" in rendered


@pytest.mark.parametrize("invalid", [None, 1, b"markdown"])
def test_renderer_requires_text(invalid):
    with pytest.raises(TypeError):
        render_markdown(invalid)


def test_repeated_rendering_reuses_configuration_without_rebuilding_parser_cycles(monkeypatch):
    from koder_agent.ui import markdown as module

    monkeypatch.setattr(module, "_render_state", threading.local(), raising=False)
    real_parser, real_init = module.MarkdownIt, module.Markdown.__init__
    parsers, templates = [], []

    def parser(*args, **kwargs):
        value = real_parser(*args, **kwargs)
        parsers.append(value)
        return value

    def rich_init(self, *args, **kwargs):
        templates.append(self)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(module, "MarkdownIt", parser)
    monkeypatch.setattr(module.Markdown, "__init__", rich_init)
    rendered = [render_markdown(f"# Header {index}\n\n**independent**") for index in range(50)]
    assert len(parsers) == 1
    assert len(templates) == 1
    assert len({id(item) for item in rendered}) == 50
    assert len({id(item.parsed) for item in rendered}) == 50
    assert rendered[0].markup == "# Header 0\n\n**independent**"
    assert rendered[-1].markup == "# Header 49\n\n**independent**"


def test_reused_configuration_never_leaks_tokens_style_or_references_between_results():
    first = render_markdown("# First\n\n[label]: https://example.invalid/old")
    first.style = "bold red"
    first.parsed[0].type = "changed-by-consumer"
    first.parsed.clear()
    first.markup = "changed"
    second = render_markdown("# Second\n\n[label]")
    assert second.style == "none"
    assert second.parsed[0].type == "heading_open"
    assert second.markup == "# Second\n\n[label]"
    assert "https://example.invalid/old" not in _plain("# Second\n\n[label]")
    assert "[label]" in _plain("# Second\n\n[label]")


def test_render_configuration_is_private_to_each_thread(monkeypatch):
    from koder_agent.ui import markdown as module

    monkeypatch.setattr(module, "_render_state", threading.local(), raising=False)
    real_parser = module.MarkdownIt
    constructed = []
    barrier = threading.Barrier(2)

    def parser(*args, **kwargs):
        value = real_parser(*args, **kwargs)
        constructed.append((threading.get_ident(), value))
        return value

    def render(label):
        barrier.wait(timeout=2)
        return [render_markdown(f"# {label} {index}") for index in range(10)]

    monkeypatch.setattr(module, "MarkdownIt", parser)
    with ThreadPoolExecutor(max_workers=2) as pool:
        one, two = pool.submit(render, "one"), pool.submit(render, "two")
        first, second = one.result(timeout=3), two.result(timeout=3)
    assert len(constructed) == 2
    assert len({owner for owner, _ in constructed}) == 2
    assert first[0].parsed is not second[0].parsed
    assert first[-1].markup == "# one 9"
    assert second[-1].markup == "# two 9"
