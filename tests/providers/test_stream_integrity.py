"""A provider stream cut off mid-response must fail, not complete (D9)."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from koder_agent.core.scheduler import _execution_error_copy
from koder_agent.providers.stream_integrity import (
    TruncatedStreamError,
    install_truncated_stream_guard,
    is_truncated_stream_error,
)
from koder_agent.utils.client import litellm


def _chunk(delta, finish_reason=None):
    return {
        "id": "chatcmpl-fixture",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "fixture",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _server(truncate: bool):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            events = [_chunk({"role": "assistant"}), _chunk({"content": "PARTIAL"})]
            if not truncate:
                events.append(_chunk({}, "stop"))
            body = [f"data: {json.dumps(event)}\n\n".encode() for event in events]
            done = b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(sum(map(len, body)) + len(done)))
            self.send_header("connection", "close")
            self.end_headers()
            for part in body:
                self.wfile.write(part)
                self.wfile.flush()
            self.close_connection = True
            if truncate:
                self.connection.shutdown(socket.SHUT_WR)
            else:
                self.wfile.write(done)
                self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


async def _collect(server) -> list[str]:
    stream = await litellm.acompletion(
        model="openai/fixture",
        api_base=f"http://127.0.0.1:{server.server_address[1]}/v1",
        api_key="fixture",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        num_retries=0,
    )
    parts = []
    async for chunk in stream:
        parts.append(chunk.choices[0].delta.content or "")
    return parts


def test_guard_is_installed_once():
    assert install_truncated_stream_guard() is True
    assert install_truncated_stream_guard() is True


@pytest.mark.asyncio
async def test_truncated_stream_raises_after_partial_text():
    server = _server(truncate=True)
    try:
        with pytest.raises(Exception) as caught:
            await _collect(server)
    finally:
        server.shutdown()
    assert is_truncated_stream_error(caught.value)
    copy = _execution_error_copy(caught.value)
    assert copy.notice.startswith("■ Connection lost mid-response\nSend again")


@pytest.mark.asyncio
async def test_complete_stream_still_ends_normally():
    server = _server(truncate=False)
    try:
        parts = await _collect(server)
    finally:
        server.shutdown()
    assert "PARTIAL" in "".join(parts)


def test_error_copy_for_wrapped_truncation():
    outer = RuntimeError("litellm.MidStreamFallbackError: wrapper")
    outer.__cause__ = TruncatedStreamError("cut")
    assert _execution_error_copy(outer).headline == "Connection lost mid-response"
    assert not is_truncated_stream_error(RuntimeError("other"))
