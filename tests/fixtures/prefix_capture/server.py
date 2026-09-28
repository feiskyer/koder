"""Loopback provider that records the model requests Koder actually sends.

Bodies are captured after every SDK and LiteLLM conversion, as they leave the
process. A scripted fake model answers in three wire formats, streaming or not:
OpenAI Responses (``.../responses``), OpenAI Chat Completions
(``.../chat/completions``) and Anthropic Messages (``.../messages``). Responses
replies also carry a reasoning item whenever the request asks for reasoning.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Directives in a user message ask for one tool call each, in order; several in
# one message become one parallel batch. ``[[read:<path>]]`` calls read_file,
# ``[[write:<path>]]`` write_file, and ``[[fork]]`` agent_tool with
# context="fork" and FORK_PROMPT (general-purpose child, no model override).
DIRECTIVE = re.compile(r"\[\[(read|write):([^\]\s]+)\]\]|\[\[(fork)\]\]")
FORK_PROMPT = "Forked check: confirm the alpha notes are unchanged."
WRITTEN_TEXT = "Synthetic file written by the scripted model.\n"
_REDACTED_HEADERS = {"authorization", "x-api-key", "api-key", "cookie"}


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Reply:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass
class CapturedRequest:
    """One POST as received. ``wire`` is ``responses``, ``chat``, ``anthropic`` or ``unknown``."""

    seq: int
    wire: str
    path: str
    body: dict[str, Any]
    headers: dict[str, str]
    reply: Reply | None = None
    call_ids: tuple[str, ...] = ()

    @property
    def has_tools(self) -> bool:
        return bool(self.body.get("tools"))

    @property
    def stream(self) -> bool:
        return self.body.get("stream") is True


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def last_turn(wire: str, body: dict[str, Any]) -> tuple[str, str]:
    """Classify the final conversation entry: (``user`` | ``tool_result`` | ``other``, text)."""
    if wire == "responses":
        items = body.get("input")
        if isinstance(items, str):
            return "user", items
        last = items[-1] if isinstance(items, list) and items else {}
        if last.get("type") == "function_call_output":
            return "tool_result", ""
        if last.get("role") == "user":
            return "user", _text_of(last.get("content"))
        return "other", ""
    messages = body.get("messages") or [{}]
    last = messages[-1]
    if wire == "chat":
        if last.get("role") == "tool":
            return "tool_result", ""
        if last.get("role") == "user":
            return "user", _text_of(last.get("content"))
        return "other", ""
    if wire == "anthropic" and last.get("role") == "user":
        content = last.get("content")
        if isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "tool_result" for block in content
        ):
            return "tool_result", ""
        return "user", _text_of(content)
    return "other", ""


def tool_results(wire: str, body: dict[str, Any]) -> list[tuple[str, Any]]:
    """``(call_id, output)`` of every tool result in the request, in conversation order."""
    if wire == "responses":
        items = body.get("input")
        return [
            (item["call_id"], item.get("output"))
            for item in (items if isinstance(items, list) else [])
            if item.get("type") == "function_call_output"
        ]
    messages = body.get("messages") or []
    if wire == "chat":
        return [(m["tool_call_id"], m.get("content")) for m in messages if m.get("role") == "tool"]
    return [
        (block["tool_use_id"], block.get("content"))
        for message in messages
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]


def tool_result_ids(wire: str, body: dict[str, Any]) -> list[str]:
    """Call ids of every tool result in the request, in conversation order."""
    return [call_id for call_id, _output in tool_results(wire, body)]


# Every agent_tool field in schema order, as a strict-schema model sends them.
_FORK_ARGUMENTS = {
    "description": "Forked check",
    "prompt": FORK_PROMPT,
    "subagent_type": None,
    "model": None,
    "run_in_background": None,
    "name": None,
    "team_name": None,
    "mode": None,
    "isolation": None,
    "context": "fork",
    "resume": None,
}


def _directive_call(tool: str, path: str, fork: str) -> ToolCall:
    if fork:
        return ToolCall("agent_tool", _FORK_ARGUMENTS)
    if tool == "write":
        return ToolCall("write_file", {"path": path, "content": WRITTEN_TEXT})
    return ToolCall("read_file", {"path": path, "offset": None, "limit": None})


class ScriptedModel:
    """Deterministic fake model driven by directives (see ``DIRECTIVE``).

    Requests without tools (titles, extraction and other auxiliary calls) get a
    short text answer. With tools, a latest user message carrying directives is
    answered with the matching tool calls; anything else, including tool
    results and a fork child's task, is answered with a numbered final text.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._finals = 0

    def __call__(self, request: CapturedRequest) -> Reply:
        if not request.has_tools:
            return Reply(text="Synthetic auxiliary answer")
        kind, text = last_turn(request.wire, request.body)
        # A fork child's task is its latest user content; on Anthropic it merges
        # into the parent's trailing user message, directive included.
        if kind == "user" and FORK_PROMPT not in text:
            calls = tuple(_directive_call(*match) for match in DIRECTIVE.findall(text))
            if calls:
                return Reply(tool_calls=calls)
        with self._lock:
            self._finals += 1
            return Reply(text=f"Final answer {self._finals}.")


def _wire_for(path: str) -> str:
    if path.endswith("/responses"):
        return "responses"
    if path.endswith("/chat/completions"):
        return "chat"
    if path.endswith("/messages"):
        return "anthropic"
    return "unknown"


def _usage_estimate(raw: bytes) -> tuple[int, int]:
    """Rough deterministic (input, output) token counts; nothing is reported cached."""
    return max(1, len(raw) // 4), 8


def _model(request: CapturedRequest) -> str:
    return str(request.body.get("model") or "fixture")


def _sse(events: list[dict[str, Any]], *, named: bool) -> bytes:
    chunks = []
    for event in events:
        prefix = f"event: {event['type']}\n" if named else ""
        chunks.append(f"{prefix}data: {json.dumps(event)}\n\n")
    return "".join(chunks).encode()


def _responses_payload(request: CapturedRequest, usage: tuple[int, int]) -> tuple[str, bytes]:
    seq, reply, call_ids = request.seq, request.reply, request.call_ids
    output: list[dict[str, Any]] = []
    if request.body.get("reasoning"):
        # A client that asks for reasoning gets a reasoning item, which the SDK
        # replays in later requests like any other output item.
        reasoning = {
            "id": f"rs_prefix_{seq}",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": f"Reasoning summary {seq}."}],
        }
        if "reasoning.encrypted_content" in (request.body.get("include") or ()):
            reasoning["encrypted_content"] = f"synthetic-encrypted-reasoning-{seq}"
        output.append(reasoning)
    if reply.text:
        output.append(
            {
                "id": f"msg_prefix_{seq}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": reply.text,
                        "annotations": [],
                        "logprobs": [],
                    }
                ],
            }
        )
    for call, call_id in zip(reply.tool_calls, call_ids, strict=True):
        output.append(
            {
                "id": f"fc_{call_id}",
                "type": "function_call",
                "call_id": call_id,
                "name": call.name,
                "arguments": json.dumps(call.arguments),
                "status": "completed",
            }
        )
    base = {
        "id": f"resp_prefix_{seq}",
        "object": "response",
        "created_at": 1,
        "model": _model(request),
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "output": [],
        "parallel_tool_calls": True,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "usage": None,
    }
    completed = {
        **base,
        "status": "completed",
        "output": output,
        "usage": {
            "input_tokens": usage[0],
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": usage[1],
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": sum(usage),
        },
    }
    if not request.stream:
        return "application/json", json.dumps(completed).encode()
    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": base},
        {"type": "response.in_progress", "response": base},
    ]
    for index, item in enumerate(output):
        location = {"output_index": index, "item_id": item["id"]}
        if item["type"] == "reasoning":
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "summary": []},
                }
            )
        elif item["type"] == "message":
            part = item["content"][0]
            events += [
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress", "content": []},
                },
                {
                    "type": "response.content_part.added",
                    **location,
                    "content_index": 0,
                    "part": {**part, "text": ""},
                },
                {
                    "type": "response.output_text.delta",
                    **location,
                    "content_index": 0,
                    "delta": part["text"],
                    "logprobs": [],
                },
                {
                    "type": "response.output_text.done",
                    **location,
                    "content_index": 0,
                    "text": part["text"],
                    "logprobs": [],
                },
                {
                    "type": "response.content_part.done",
                    **location,
                    "content_index": 0,
                    "part": part,
                },
            ]
        else:
            events += [
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress", "arguments": ""},
                },
                {
                    "type": "response.function_call_arguments.delta",
                    **location,
                    "delta": item["arguments"],
                },
                {
                    "type": "response.function_call_arguments.done",
                    **location,
                    "name": item["name"],
                    "arguments": item["arguments"],
                },
            ]
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    events.append({"type": "response.completed", "response": completed})
    events = [{**event, "sequence_number": number} for number, event in enumerate(events)]
    return "text/event-stream", _sse(events, named=True)


def _chat_payload(request: CapturedRequest, usage: tuple[int, int]) -> tuple[str, bytes]:
    reply, call_ids = request.reply, request.call_ids
    tool_calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
        }
        for call, call_id in zip(reply.tool_calls, call_ids, strict=True)
    ]
    finish = "tool_calls" if tool_calls else "stop"
    usage_payload = {
        "prompt_tokens": usage[0],
        "completion_tokens": usage[1],
        "total_tokens": sum(usage),
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    header = {"id": f"chatcmpl-prefix-{request.seq}", "created": 1, "model": _model(request)}
    if not request.stream:
        message: dict[str, Any] = {"role": "assistant", "content": reply.text or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        body = {
            **header,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage_payload,
        }
        return "application/json", json.dumps(body).encode()

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return {**header, "object": "chat.completion.chunk", "choices": [choice]}

    chunks = [chunk({"role": "assistant", "content": ""})]
    if reply.text:
        chunks.append(chunk({"content": reply.text}))
    for index, call in enumerate(tool_calls):
        chunks.append(chunk({"tool_calls": [{"index": index, **call}]}))
    chunks.append(chunk({}, finish))
    chunks.append(
        {**header, "object": "chat.completion.chunk", "choices": [], "usage": usage_payload}
    )
    return "text/event-stream", _sse(chunks, named=False) + b"data: [DONE]\n\n"


def _anthropic_payload(request: CapturedRequest, usage: tuple[int, int]) -> tuple[str, bytes]:
    reply, call_ids = request.reply, request.call_ids
    blocks: list[dict[str, Any]] = []
    if reply.text:
        blocks.append({"type": "text", "text": reply.text})
    for call, call_id in zip(reply.tool_calls, call_ids, strict=True):
        blocks.append(
            {"type": "tool_use", "id": call_id, "name": call.name, "input": call.arguments}
        )
    stop = "tool_use" if reply.tool_calls else "end_turn"
    input_usage = {
        "input_tokens": usage[0],
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    message = {
        "id": f"msg_prefix_{request.seq}",
        "type": "message",
        "role": "assistant",
        "model": _model(request),
        "stop_reason": None,
        "stop_sequence": None,
    }
    if not request.stream:
        body = {
            **message,
            "content": blocks,
            "stop_reason": stop,
            "usage": {**input_usage, "output_tokens": usage[1]},
        }
        return "application/json", json.dumps(body).encode()
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {**message, "content": [], "usage": {**input_usage, "output_tokens": 1}},
        }
    ]
    for index, block in enumerate(blocks):
        if block["type"] == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            start = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [
            {"type": "content_block_start", "index": index, "content_block": start},
            {"type": "content_block_delta", "index": index, "delta": delta},
            {"type": "content_block_stop", "index": index},
        ]
    events += [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": usage[1]},
        },
        {"type": "message_stop"},
    ]
    return "text/event-stream", _sse(events, named=True)


_PAYLOADS = {
    "responses": _responses_payload,
    "chat": _chat_payload,
    "anthropic": _anthropic_payload,
}


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # Handler threads never outlive a response (Connection: close), and a
    # client's idle pooled socket must not make shutdown wait.
    block_on_close = False


class CaptureServer:
    """Threaded loopback server; ``requests`` holds every received POST in order.

    ``script`` chooses each reply (default :class:`ScriptedModel`); failures are
    answered with HTTP 500 and listed in ``errors``. Binding raises ``OSError``
    when the platform refuses a loopback port; callers decide whether to skip.
    """

    def __init__(self, script: Callable[[CapturedRequest], Reply] | None = None) -> None:
        self.script = script or ScriptedModel()
        self.requests: list[CapturedRequest] = []
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._calls = 0
        capture = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802 - http.server API
                capture._record_error(f"unexpected GET {self.path}")
                self._send(404, "application/json", b'{"error": {"message": "not found"}}')

            def do_POST(self) -> None:  # noqa: N802 - http.server API
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                try:
                    status, content_type, payload = capture._handle(self, raw)
                except Exception as exc:  # the test reads ``errors``
                    capture._record_error(f"{type(exc).__name__}: {exc}")
                    status, content_type = 500, "application/json"
                    payload = json.dumps({"error": {"message": str(exc)}}).encode()
                self._send(status, content_type, payload)

            def _send(self, status: int, content_type: str, payload: bytes) -> None:
                self.send_response(status)
                self.send_header("content-type", content_type)
                self.send_header("content-length", str(len(payload)))
                self.send_header("connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                self.close_connection = True

        self._server = _Server(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def root_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(5)

    def __enter__(self) -> CaptureServer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _record_error(self, message: str) -> None:
        with self._lock:
            self.errors.append(message)

    def _handle(self, handler: BaseHTTPRequestHandler, raw: bytes) -> tuple[int, str, bytes]:
        path = handler.path.split("?", 1)[0]
        body = json.loads(raw or b"{}")
        headers = {
            key.lower(): ("<redacted>" if key.lower() in _REDACTED_HEADERS else value)
            for key, value in handler.headers.items()
        }
        with self._lock:
            request = CapturedRequest(len(self.requests) + 1, _wire_for(path), path, body, headers)
            self.requests.append(request)
        if request.wire == "unknown":
            raise ValueError(f"unexpected POST {path}")
        reply = self.script(request)
        with self._lock:
            first = self._calls + 1
            self._calls += len(reply.tool_calls)
        request.reply = reply
        request.call_ids = tuple(f"call_prefix_{first + i}" for i in range(len(reply.tool_calls)))
        content_type, payload = _PAYLOADS[request.wire](request, _usage_estimate(raw))
        return 200, content_type, payload
