"""Cell/cursor parity and frame ownership, not a second terminal renderer."""

import ast
import gc
import inspect
import random
import textwrap
import weakref
from types import MethodType

import pytest
from prompt_toolkit.data_structures import Point
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.containers import WindowAlign
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent
from prompt_toolkit.layout.screen import Screen, WritePosition

from koder_agent.ui.window import _copy_body, _supported_body, adapt_layout_windows


def test_vendored_routine_only_adds_recursive_closure_cleanup():
    """An upstream body change requires review, not a silently stale override."""
    if not _supported_body(Window._copy_body):
        pytest.skip("installed upstream copy body differs; adapter intentionally inactive")
    original = ast.parse(textwrap.dedent(inspect.getsource(Window._copy_body)))
    candidate = ast.parse(textwrap.dedent(inspect.getsource(_copy_body)))

    class AddCleanup(ast.NodeTransformer):
        count = 0

        def visit_Expr(self, node):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "copy"
            ):
                self.count += 1
                return ast.Try(
                    body=[node],
                    handlers=[],
                    orelse=[],
                    finalbody=[
                        ast.Assign(
                            targets=[ast.Name(id="copy_line", ctx=ast.Store())],
                            value=ast.Constant(value=None),
                        )
                    ],
                )
            return node

    transform = AddCleanup()
    original = transform.visit(original)
    assert transform.count == 1
    assert ast.dump(original) == ast.dump(candidate)


def test_completed_frame_does_not_wait_for_cyclic_collection():
    enabled = gc.isenabled()
    gc.disable()
    try:
        window = Window()
        screen = Screen()
        retained = weakref.ref(screen)
        content = UIContent(get_line=lambda _: [("", "owned frame")], line_count=1)
        _copy_body(window, content, screen, WritePosition(0, 0, 80, 24), 0, 80)
        del screen
        assert retained() is None
    finally:
        if enabled:
            gc.enable()


def test_failed_prefix_draw_also_releases_the_recursive_closure():
    enabled = gc.isenabled()
    gc.disable()
    try:
        window = Window()
        screen = Screen()
        retained = weakref.ref(screen)
        content = UIContent(get_line=lambda _: [("", "body")], line_count=1)

        def fail(_line, _wrap):
            raise ValueError("synthetic prefix failure")

        try:
            _copy_body(
                window,
                content,
                screen,
                WritePosition(0, 0, 80, 24),
                0,
                80,
                get_line_prefix=fail,
            )
        except ValueError:
            pass
        else:
            pytest.fail("prefix failure was swallowed")
        del screen
        assert retained() is None
    finally:
        if enabled:
            gc.enable()


def _screen_state(screen):
    return {
        "cells": {
            y: {x: (char.char, char.style, char.width) for x, char in row.items()}
            for y, row in screen.data_buffer.items()
        },
        "escapes": {y: dict(row) for y, row in screen.zero_width_escapes.items()},
        "cursor": screen.cursor_positions,
        "menu": screen.menu_positions,
        "height": screen.height,
        "show_cursor": screen.show_cursor,
    }


@pytest.mark.parametrize("seed", range(250))
def test_cells_cursor_menu_and_source_maps_match_installed_upstream(seed):
    rng = random.Random(seed)
    window = Window()
    rows = [
        [
            ("bold ansired", rng.choice(["a文b", "e\u0301", "🧪 text", "", "wide text " * 3])),
            ("underline", rng.choice(["尾巴", "[] <>", "   end", ""])),
        ]
        for _ in range(rng.randint(1, 4))
    ]
    cursor_row = rng.randrange(len(rows))
    cursor_column = rng.randrange(sum(len(text) for _, text in rows[cursor_row]) + 1)
    content = UIContent(
        get_line=lambda index: rows[index],
        line_count=len(rows),
        cursor_position=Point(cursor_column, cursor_row),
        menu_position=Point(0, cursor_row),
        show_cursor=bool(seed % 2),
    )
    width, height = rng.randint(1, 30), rng.randint(1, 8)
    position = WritePosition(rng.randint(0, 3), rng.randint(0, 3), width + 2, height)
    kwargs = {
        "vertical_scroll": rng.randint(0, len(rows) - 1),
        "horizontal_scroll": rng.randint(0, 4),
        "wrap_lines": bool(seed % 2),
        "highlight_lines": bool(seed % 3),
        "vertical_scroll_2": seed % 2,
        "always_hide_cursor": bool(seed % 3),
        "has_focus": bool(seed % 2),
        "align": rng.choice(list(WindowAlign)),
        "get_line_prefix": (lambda line, wrap: [("", f"{line}:")]) if seed % 5 == 0 else None,
    }
    original, candidate = Screen(), Screen()
    expected = Window._copy_body(window, content, original, position, 1, width, **kwargs)
    observed = _copy_body(window, content, candidate, position, 1, width, **kwargs)
    assert observed == expected
    assert _screen_state(candidate) == _screen_state(original)


def test_binding_is_local_idempotent_and_preserves_custom_overrides(monkeypatch):
    upstream = Window._copy_body
    monkeypatch.setattr("koder_agent.ui.window._supported_body", lambda body: body is upstream)

    class CustomWindow(Window):
        def _copy_body(self, *_args, **_kwargs):
            return "custom"

    owned, custom, unrelated, delegated = Window(), CustomWindow(), Window(), Window()
    delegated._copy_body = unrelated._copy_body
    preserved = delegated._copy_body
    layout = Layout(HSplit([owned, owned, custom, delegated]))
    assert adapt_layout_windows(layout) == 1
    assert isinstance(owned._copy_body, MethodType)
    assert owned._copy_body.__func__ is _copy_body
    assert custom._copy_body() == "custom"
    assert delegated._copy_body is preserved
    assert unrelated._copy_body.__func__ is upstream
    assert Window._copy_body is upstream
    assert adapt_layout_windows(layout) == 0


def test_unknown_upstream_uses_safe_unmodified_fallback(monkeypatch):
    from koder_agent.ui import window as module

    monkeypatch.setattr(module, "_supported_body", lambda _body: False)
    owned = Window(FormattedTextControl("unchanged"))
    assert adapt_layout_windows(Layout(owned)) == 0
    assert owned._copy_body.__func__ is Window._copy_body


def test_wrapped_global_override_is_never_replaced():
    from functools import wraps

    @wraps(Window._copy_body)
    def decorated(*args, **kwargs):
        return Window._copy_body(*args, **kwargs)

    assert not _supported_body(decorated)
