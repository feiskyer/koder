"""Synthetic, I/O-free coverage for bounded error display details."""

import builtins
import socket
import urllib.request

import pytest

from koder_agent.utils.error_text import compact_error_details


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Connection refused",
        "APIConnectionError: [Errno 61] Connection refused",
        " \tError: keep ordinary spacing  \n",
        "first line\r\nsecond line\n",
        "Expected <foo>, received <bar>",
        "if a < b and c > d: raise Error('<socket>')",
        "list[tuple[int, str]]: unexpected <value>",
        "<html-widget>connection refused</html-widget>",
        "<htmlish>connection refused</htmlish>",
        "<!DOCTYPE htmlish><error>connection refused</error>",
        "<!DOCTYPE svg><svg>connection refused</svg>",
        "<p>an HTML fragment, not a document</p>",
        "&lt;html&gt;literal escaped markup&lt;/html&gt;",
        r"literal escapes: \x1b[2J \u001b[31m \033[0m %1b[2J",
    ],
)
def test_short_non_documents_are_unchanged(text):
    assert compact_error_details(text) == text


@pytest.mark.parametrize("opening", ["<!DOCTYPE html>", "<html>", "<HTML lang='en'>"])
def test_document_keeps_exception_preamble_heading_and_connection_detail(opening):
    text = (
        "APIConnectionError(<socket>): proxy response:\n"
        f"{opening}<head><title>Proxy failure</title></head><body>"
        "<h1>502 Bad Gateway</h1>"
        "<p>Connection <strong>refused</strong>: [Errno 61] 127.0.0.1:8080</p>"
        "</body></html>"
    )
    result = compact_error_details(text)
    assert result.startswith("APIConnectionError(<socket>): proxy response:\n")
    assert "Proxy failure" in result
    assert "502 Bad Gateway" in result
    assert "Connection refused: [Errno 61] 127.0.0.1:8080" in result
    assert "<strong>" not in result
    assert "omitted" in result


def test_giant_style_script_and_base64_logo_do_not_hide_later_detail():
    css = ".proxy-logo { background: red; }" * 50_000
    logo = "AABBCCDD" * 300_000
    script = "const unused = 'large-script-payload';" * 20_000
    text = (
        "ConnectionError: upstream transport failed\n<!doctype html><html><head>"
        f"<style>{css}</style><script>{script}</script>"
        "</head><body>"
        f"<img alt='logo' src='data:image/png;base64,{logo}'>"
        "<h1>Unable to connect</h1>"
        "<p>Connection refused (os error 61), proxy.example:8888</p>"
        "</body></html>"
    )
    result = compact_error_details(text)
    assert result.startswith("ConnectionError: upstream transport failed")
    assert "Unable to connect" in result
    assert "Connection refused (os error 61), proxy.example:8888" in result
    for noise in ("proxy-logo", "background:", "large-script-payload", "AABBCCDD", "base64"):
        assert noise not in result
    assert "omitted" in result
    assert len(result) <= 1800
    assert len(result.splitlines()) <= 12


@pytest.mark.parametrize(
    "url",
    [
        "data:image/png;base64," + "ABCD" * 25_000,
        "data:image/svg+xml,%3Csvg%3E" + "AAAA" * 25_000,
        "data:application/octet-stream;base64," + "BBBB" * 25_000,
    ],
)
def test_visible_data_payloads_are_omitted(url):
    result = compact_error_details(
        f"<html><p>Connection refused</p><p>{url}</p><p>Try the proxy port.</p></html>"
    )
    assert "Connection refused" in result
    assert "Try the proxy port." in result
    assert "data:" not in result
    assert "ABCD" not in result
    assert "AAAA" not in result
    assert "BBBB" not in result
    assert "omitted" in result


@pytest.mark.parametrize(
    "tail",
    [
        "",
        "<p>Missing close tags",
        "<img src='data:image/png;base64," + "AAAA" * 50_000,
        "<style>" + ".never-show-this {}" * 10_000,
        "<script>" + "neverShowThis();" * 10_000,
        "<![broken declaration[",
        "<!-- unfinished comment with never-show-this",
    ],
)
def test_malformed_html_retains_already_readable_detail_without_raw_fallback(tail):
    text = (
        "ConnectionError: proxy failed\n<html><h1>Bad Gateway"
        "<p>Connection refused [Errno 61]</p>" + tail
    )
    result = compact_error_details(text)
    assert "ConnectionError: proxy failed" in result
    assert "Bad Gateway" in result
    assert "Connection refused [Errno 61]" in result
    for noise in ("AAAA", "never-show-this", "neverShowThis", "base64"):
        assert noise not in result
    assert "omitted" in result
    assert len(result) <= 1800


def test_normalizes_html_spacing_without_splitting_inline_words():
    result = compact_error_details(
        "<html><h1>  Proxy \n error </h1><p>Connect<b>ion</b> \n "
        "<em>refused</em>&nbsp;&amp; retry&#32;failed: &lt;socket&gt;.</p>"
        "<pre>first detail\n  second detail\n\nthird detail</pre></html>"
    )
    assert result.startswith("Proxy error\nConnection refused & retry failed: <socket>.\n")
    assert "first detail\nsecond detail\nthird detail" in result
    assert "\n\n" not in result


@pytest.mark.parametrize(
    "encoded",
    [
        "&#27;[2J",
        "&#x1b;]52;c;dGVzdA==&#7;",
        "&NewLine;injected line",
        "&#x202e;hidden direction",
        r"\x1b[2J \u001b[31m \033[0m %1b[2J",
    ],
)
def test_does_not_decode_control_or_escape_commands(encoded):
    result = compact_error_details(f"<html><p>Connection refused: {encoded}</p></html>")
    assert encoded in result
    assert "\x1b" not in result
    assert "\x07" not in result
    assert "\u202e" not in result


def test_raw_controls_in_extracted_html_are_kept_literal():
    result = compact_error_details("<html><p>Connection refused \x1b[2J\x07</p></html>")
    assert r"Connection refused \x1b[2J\x07" in result
    assert "\x1b" not in result
    assert "\x07" not in result


@pytest.mark.parametrize("html", [False, True])
@pytest.mark.parametrize("max_chars", [1, 3, 12, 40, 100, 1800])
@pytest.mark.parametrize("max_lines", [1, 2, 5])
def test_character_and_line_caps_include_the_marker(html, max_chars, max_lines):
    details = [f"connection detail {index}: " + "failed " * 15 for index in range(40)]
    text = "\n".join(details)
    if html:
        text = "<html>" + "".join(f"<p>{line}</p>" for line in details) + "</html>"
    result = compact_error_details(text, max_chars=max_chars, max_lines=max_lines)
    assert result
    assert len(result) <= max_chars
    assert len(result.splitlines()) <= max_lines
    assert any(indicator in result for indicator in ("truncated", "omitted", "…"))


def test_plain_text_at_exact_limits_is_unchanged():
    assert compact_error_details("a\nb", max_chars=3, max_lines=2) == "a\nb"
    assert compact_error_details("a\n", max_chars=2, max_lines=1) == "a\n"


@pytest.mark.parametrize("max_chars,max_lines", [(0, 12), (-1, 12), (1800, 0), (1800, -1)])
def test_non_positive_budgets_suppress_details(max_chars, max_lines):
    assert compact_error_details("failure", max_chars=max_chars, max_lines=max_lines) == ""


def test_very_large_plain_text_is_bounded_without_html_interpretation():
    result = compact_error_details("Connection refused <socket>\n" * 200_000)
    assert result.startswith("Connection refused <socket>")
    assert result.endswith("[truncated]")
    assert len(result) <= 1800
    assert len(result.splitlines()) <= 12


def test_markup_event_budget_handles_many_empty_elements():
    result = compact_error_details(
        "<html><h1>Connection refused</h1>" + "<i></i>" * 100_000 + "<p>late detail</p></html>"
    )
    assert "Connection refused" in result
    assert "late detail" not in result
    assert "omitted" in result
    assert len(result) <= 1800


def test_repeated_malformed_data_prefixes_do_not_require_rescanning_the_tail():
    result = compact_error_details("<html><p>Connection refused</p>" + "data:" * 20_000)
    assert "Connection refused" in result
    assert "omitted" in result
    assert len(result) <= 1800


def test_html_without_readable_text_has_an_honest_omission_marker():
    result = compact_error_details(
        "<!DOCTYPE html><html><style>body{color:red}</style>"
        "<script>secretJavascript()</script><img src='data:image/png;base64,AAAA'></html>"
    )
    assert result == "[HTML markup/payload omitted]"


def test_document_resources_are_never_opened_or_fetched(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("the error formatter must not perform I/O")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    result = compact_error_details(
        '<!DOCTYPE html SYSTEM "https://example.invalid/external.dtd">'
        '<html><link href="file:///private/error.css">'
        '<img src="https://example.invalid/logo.png">'
        "<p>Connection refused</p></html>"
    )
    assert "Connection refused" in result
    assert "example.invalid" not in result
    assert "/private/" not in result
