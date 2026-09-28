"""A bounded, offline semantic trace, not a CLI runner or a general API emulator.

Run with ``uv run --no-project --no-env-file python <this-file>``. Configure each
client with SYNTHETIC_TOKEN, the printed loopback URL, and exactly MAIN_PROMPT.
The provider creates its own sample; --sample-parent can place it inside an
already-authorized test workspace. It never reads profiles, runs tools, forwards
requests, or changes permissions. Use a fresh provider for another comparison.

Each protocol gets one journey: FIRST_CHUNKS, one compatible read tool (if any),
then FINAL_CHUNKS only after matching call/result evidence. Retries fail closed;
auxiliary requests get a short answer with no main-trace pacing. Usage numbers
are synthetic counters, not tokenizer measurements. Logs contain only fixture
metadata, never request bodies, headers, model names, or credential values.
Required-tool requests never fall back to text, including auxiliary/final turns.
Unsupported user content (including images) is rejected, never normalized away.

Responses uses distinct function item IDs and call IDs. Full-history replay is
supported, as is a result-only input referencing our issued previous_response_id.
Result wrappers are deliberately a small allowlist; unknown CLI wrappers fail
closed and need captured, reviewed evidence before adding compatibility.
Chat also recognizes Koder's exact cwd-only Context envelope when the cwd is
the explicitly selected sample parent; arbitrary context/prefixes are not stripped.

Wire references: OpenAI api/docs/guides/function-calling.md; Anthropic
build-with-claude/streaming.md and code.claude.com/docs/en/llm-gateway-protocol.md.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import math
import re
import shlex
import signal
import tempfile
from collections import Counter, deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SYNTHETIC_TOKEN = "tui-reference-synthetic-only"
MODEL = "tui-reference"
MAIN_PROMPT = (
    "TUI_REFERENCE_TRACE_V1: Read the controlled sample once if a read-only tool "
    "is available, then show the reference Markdown, code, and table."
)
SAMPLE_TEXT = "REFERENCE_SAMPLE_V1\nalpha=2\nbeta=3\ntotal=5\n"
FIRST_CHUNKS = (
    "I will inspect ",
    "the controlled sample once ",
    "when a read-only tool is available.\n\n",
)
FINAL_CHUNKS = (
    "# Reference result\n\n",
    "Synthetic reference values:\n\n",
    "```python\n",
    "alpha = 2\n",
    "beta = 3\n",
    "print(alpha + beta)\n",
    "```\n\n",
    "| Value | Number |\n",
    "| --- | ---: |\n",
    "| alpha | 2 |\n",
    "| beta | 3 |\n",
    "| total | 5 |\n",
)
AUXILIARY_TEXT = "Reference fixture"
MAX_HEADER_BYTES = 16_384
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_CONNECTIONS = 128
MAX_CLIENTS = 8
MAX_LOG_BYTES = 128 * 1024
MAX_LOG_RECORDS = 256
_ROUTES = {
    "/chat/completions": "chat",
    "/v1/chat/completions": "chat",
    "/responses": "responses",
    "/v1/responses": "responses",
    "/messages": "messages",
    "/v1/messages": "messages",
}
_AUXILIARY = re.compile(
    r"(?im)^\s*(?:\[suggestion mode\b|you are (?:a |an )?(?:concise )?title generator\b"
    r"|(?:generate|write|create|return|suggest)\b[^\n.]{0,100}\b(?:title|suggestions?)\b)"
)


class ProtocolError(ValueError):
    """Static, credential-free errors safe to return to a client."""

    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status = status
        self.code = code


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError("non-finite JSON number")


def _loads(value):
    try:
        return json.loads(value, object_pairs_hook=_object, parse_constant=_invalid_constant)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ProtocolError(400, "invalid_json") from exc


def _text(content, *, strict: bool = False) -> str:
    if isinstance(content, str):
        return content
    if (
        isinstance(content, list)
        and (not strict or content)
        and all(
            isinstance(part, dict)
            and part.get("type") in ("text", "input_text", "output_text")
            and isinstance(part.get("text"), str)
            for part in content
        )
    ):
        return "".join(part["text"] for part in content)
    if strict:
        raise ProtocolError(400, "unsupported_user_content")
    return ""


def _call_event(call_id, name, arguments, item_id=None):
    return dict(kind="call", id=call_id, name=name, arguments=arguments, item_id=item_id)


def _result_event(call_id, content, source):
    failed = (
        source.get("is_error", False) is not False
        or source.get("error") is not None
        or source.get("status") not in (None, "completed")
    )
    return dict(kind="result", id=call_id, name=source.get("name"), content=content, error=failed)


def _history(protocol: str, body: dict) -> tuple[list[dict], str]:
    """Normalize only public text/call/result shapes; retain causal ordering."""
    raw = body.get("input" if protocol == "responses" else "messages", [])
    if protocol == "responses" and isinstance(raw, str):
        raw = [{"role": "user", "content": raw}]
    if not isinstance(raw, list) or len(raw) > 512:
        raise ProtocolError(400, "invalid_history")
    events = []
    instructions = [_text(body.get("system")), _text(body.get("instructions"))]
    for message in raw:
        if not isinstance(message, dict):
            raise ProtocolError(400, "invalid_history")
        role, kind = message.get("role"), message.get("type")
        if protocol == "responses" and kind == "function_call":
            if role is not None or message.get("status") not in (None, "completed"):
                raise ProtocolError(400, "invalid_call")
            events.append(
                _call_event(
                    message.get("call_id"),
                    message.get("name"),
                    message.get("arguments"),
                    message.get("id"),
                )
            )
        elif protocol == "responses" and kind == "function_call_output":
            if role is not None:
                raise ProtocolError(400, "invalid_tool_role")
            events.append(_result_event(message.get("call_id"), message.get("output"), message))
        elif role in ("system", "developer"):
            instructions.append(_text(message.get("content")))
        elif role == "tool" and protocol == "chat":
            events.append(
                _result_event(message.get("tool_call_id"), message.get("content"), message)
            )
        elif role in ("user", "assistant"):
            content = message.get("content")
            if role == "user":
                has_result = (
                    protocol == "messages"
                    and isinstance(content, list)
                    and any(
                        isinstance(part, dict) and part.get("type") == "tool_result"
                        for part in content
                    )
                )
                if has_result:
                    if not all(
                        isinstance(part, dict) and part.get("type") == "tool_result"
                        for part in content
                    ):
                        raise ProtocolError(400, "unsupported_mixed_user_content")
                else:
                    # Validate before classification can lose a user message;
                    # even valid empty text must remain an ordered user event.
                    events.append({"kind": "user", "text": _text(content, strict=True)})
            if protocol == "messages" and isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        raise ProtocolError(400, "invalid_history")
                    if part.get("type") == "tool_use":
                        if role != "assistant":
                            raise ProtocolError(400, "invalid_tool_role")
                        events.append(
                            _call_event(part.get("id"), part.get("name"), part.get("input"))
                        )
                    elif part.get("type") == "tool_result":
                        if role != "user":
                            raise ProtocolError(400, "invalid_tool_role")
                        events.append(
                            _result_event(part.get("tool_use_id"), part.get("content"), part)
                        )
            if protocol == "chat" and "tool_calls" in message:
                calls = message["tool_calls"]
                if role != "assistant" or not isinstance(calls, list):
                    raise ProtocolError(400, "invalid_tool_role")
                for call in calls:
                    if not isinstance(call, dict) or call.get("type") != "function":
                        raise ProtocolError(400, "invalid_call")
                    function = call.get("function")
                    if not isinstance(function, dict):
                        raise ProtocolError(400, "invalid_call")
                    events.append(
                        _call_event(call.get("id"), function.get("name"), function.get("arguments"))
                    )
        elif kind != "reasoning":
            raise ProtocolError(400, "unsupported_history_item")
    return events, "\n".join(instructions)


def _accepts(schema, value, depth=0) -> bool:
    """Restricted schema check: unknown constraints are not silently ignored."""
    annotations = {"description", "title", "default", "examples"}
    if (
        depth > 4
        or not isinstance(schema, dict)
        or set(schema)
        - annotations
        - {
            "type",
            "anyOf",
            "enum",
            "const",
            "minLength",
            "maxLength",
        }
    ):
        return False
    if "anyOf" in schema:
        choices = schema["anyOf"]
        if not isinstance(choices, list) or not 1 <= len(choices) <= 4:
            return False
        if not any(_accepts(choice, value, depth + 1) for choice in choices):
            return False
    expected_type = "null" if value is None else "string"
    if ("type" in schema and schema["type"] != expected_type) or (
        "anyOf" not in schema and schema.get("type") != expected_type
    ):
        return False
    if "enum" in schema and (not isinstance(schema["enum"], list) or value not in schema["enum"]):
        return False
    if "const" in schema and value != schema["const"]:
        return False
    for key, compare in (("minLength", int.__ge__), ("maxLength", int.__le__)):
        if key in schema and (
            not isinstance(value, str)
            or type(schema[key]) is not int
            or not compare(len(value), schema[key])
        ):
            return False
    return True


@dataclass(frozen=True)
class IssuedCall:
    name: str
    arguments: dict
    call_id: str
    item_id: str


def _tool_choice(body: dict) -> str:
    """Validate this fixture's supported forms before any phase can dispatch."""
    choice = body.get("tool_choice")
    if choice in ("auto", None) or choice == {"type": "auto"}:
        return "auto"
    if choice == "required" or choice == {"type": "any"}:
        return "required"
    if choice == "none" or choice == {"type": "none"}:
        return "none"
    raise ProtocolError(400, "unsupported_tool_choice")


def _select_tool(protocol: str, body: dict, sample: Path) -> IssuedCall | None:
    choice = _tool_choice(body)
    tools = body.get("tools", [])
    if not isinstance(tools, list) or len(tools) > 256:
        raise ProtocolError(400, "invalid_tools")
    if choice == "none":
        return None
    candidates = {
        "chat": (("read_file", "path"),),
        "messages": (("Read", "file_path"),),
        "responses": (("exec_command", "cmd"), ("shell_command", "command")),
    }[protocol]
    for name, parameter in candidates:
        matches = []
        for tool in tools:
            if not isinstance(tool, dict):
                raise ProtocolError(400, "invalid_tools")
            definition = tool.get("function") if protocol == "chat" else tool
            if isinstance(definition, dict) and definition.get("name") == name:
                if protocol != "messages" and tool.get("type") != "function":
                    continue
                if protocol == "messages" and tool.get("type") not in (None, "custom"):
                    continue
                matches.append(definition)
        if len(matches) > 1:
            raise ProtocolError(400, "ambiguous_tool")
        if not matches:
            continue
        schema = matches[0].get("input_schema" if protocol == "messages" else "parameters")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            continue
        if set(schema) - {
            "$schema",
            "type",
            "properties",
            "required",
            "additionalProperties",
            "description",
            "title",
        }:
            continue
        if (
            "$schema" in schema
            and schema["$schema"] != "https://json-schema.org/draft/2020-12/schema"
        ):
            # Only the observed annotation is recognized; nothing is fetched and
            # unsupported constraints still fail the explicit subset checks.
            continue
        properties, required = schema.get("properties"), schema.get("required", [])
        if (
            not isinstance(properties, dict)
            or not isinstance(required, list)
            or not all(isinstance(key, str) for key in required)
            or len(set(required)) != len(required)
            or set(required) - properties.keys()
            or type(schema.get("additionalProperties", False)) is not bool
        ):
            continue
        arguments = {
            parameter: (
                f"cat {shlex.quote(str(sample))}" if protocol == "responses" else str(sample)
            )
        }
        # The Agents SDK makes optional read_file offset/limit required-nullable.
        # Never invent values for execution/approval/security parameters.
        extra_required = set(required) - {parameter}
        if name == "read_file" and extra_required <= {"offset", "limit"}:
            arguments.update((key, None) for key in ("offset", "limit") if key in extra_required)
        elif extra_required:
            continue
        if all(_accepts(properties.get(key), value) for key, value in arguments.items()):
            return IssuedCall(
                name, arguments, f"call_reference_{protocol}", f"fc_reference_{protocol}"
            )
    if choice == "required":
        raise ProtocolError(400, "required_tool_unavailable")
    return None


def _sample_proof(protocol: str, content) -> bool:
    """Require the complete sample, with only explicit successful wrappers."""
    text = _text(content)
    if protocol == "responses":
        if text.startswith("{"):
            wrapped = _loads(text)
            if (
                not isinstance(wrapped, dict)
                or set(wrapped) != {"output", "metadata"}
                or not isinstance(wrapped["metadata"], dict)
                or set(wrapped["metadata"]) - {"exit_code", "duration_seconds"}
                or type(wrapped["metadata"].get("exit_code")) is not int
                or wrapped["metadata"]["exit_code"] != 0
            ):
                return False
            duration = wrapped["metadata"].get("duration_seconds", 0)
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
                return False
            text = wrapped["output"]
        else:
            # Captured codex-cli 0.155.1 exec_command output. Its token-count
            # header is metadata, not proof; require the entire exact body.
            codex = re.fullmatch(
                r"Chunk ID: [a-zA-Z0-9_-]+\n"
                r"Wall time: [0-9]+(?:\.[0-9]+)? seconds\n"
                r"Process exited with code 0\n"
                r"Original token count: [0-9]+\n"
                r"Output:\n([\s\S]*)",
                text,
            )
            if codex is not None:
                return codex[1] == SAMPLE_TEXT
            match = re.fullmatch(
                r"(?:Chunk ID: [a-zA-Z0-9_-]+\n)?"
                r"Wall time: [0-9]+(?:\.[0-9]+)? seconds\n"
                r"(?:Process exited with code 0\nFinal output:|Exit code: 0\nOutput:)\n"
                r"([\s\S]*)",
                text,
            )
            if match is None:
                return False
            text = match[1]
        return isinstance(text, str) and text.rstrip("\n") == SAMPLE_TEXT.rstrip("\n")
    if protocol == "messages":
        # The Messages reference CLI (2.1.270) uses TAB and an empty EOF line.
        # Match the complete observed view; never strip arbitrary line prefixes.
        tab_view = "\n".join(
            f"{index}\t{line}" for index, line in enumerate(SAMPLE_TEXT.split("\n"), 1)
        )
        if text == tab_view:
            return True
    if text.rstrip("\n") == SAMPLE_TEXT.rstrip("\n"):
        return True
    lines = text.splitlines()
    expected = SAMPLE_TEXT.splitlines()
    if len(lines) != len(expected):
        return False
    separator = r"\|" if protocol == "chat" else "→"
    return all(
        re.fullmatch(rf"[ \t]*{index}{separator}{re.escape(value)}", line) is not None
        for index, (line, value) in enumerate(zip(lines, expected, strict=True), 1)
    )


@dataclass
class Journey:
    phase: str = "fresh"
    call: IssuedCall | None = None
    response_id: str | None = None


@dataclass(frozen=True)
class Reply:
    protocol: str
    response_id: str
    classification: str
    chunks: tuple[str, ...]
    call: IssuedCall | None = None


def _verify_result(protocol: str, events: list[dict], journey: Journey, chained: bool):
    call = journey.call
    assert call is not None
    calls = [(index, item) for index, item in enumerate(events) if item["kind"] == "call"]
    results = [(index, item) for index, item in enumerate(events) if item["kind"] == "result"]
    if len(results) != 1 or len(calls) != (0 if chained else 1):
        raise ProtocolError(409, "missing_or_ambiguous_pair")
    result_index, result = results[0]
    if not chained:
        call_index, issued = calls[0]
        prompts = [
            index
            for index, event in enumerate(events)
            if event["kind"] == "user" and event["text"] == MAIN_PROMPT
        ]
        if len(prompts) != 1 or not prompts[0] < call_index < result_index:
            raise ProtocolError(409, "invalid_call_result_order")
        arguments = issued["arguments"]
        if protocol == "messages":
            if not isinstance(arguments, dict):
                raise ProtocolError(409, "invalid_argument_shape")
        elif isinstance(arguments, str):
            arguments = _loads(arguments)
        else:
            raise ProtocolError(409, "invalid_argument_shape")
        if (
            issued["id"] != call.call_id
            or issued["name"] != call.name
            or arguments != call.arguments
            or (protocol == "responses" and issued.get("item_id") != call.item_id)
        ):
            raise ProtocolError(409, "issued_call_mismatch")
    if (
        result["id"] != call.call_id
        or result.get("name") not in (None, call.name)
        or result["error"]
        or not _sample_proof(protocol, result["content"])
    ):
        raise ProtocolError(409, "unverified_tool_result")


def _completion(reply: Reply) -> dict:
    text = "".join(reply.chunks)
    call = reply.call
    usage = len(reply.chunks) + bool(call)
    if reply.protocol == "chat":
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if call:
            message["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
            ]
        return {
            "id": reply.response_id,
            "object": "chat.completion",
            "created": 1,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if call else "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": usage, "total_tokens": usage + 1},
        }
    if reply.protocol == "messages":
        content = [{"type": "text", "text": text}]
        if call:
            content.append(
                {
                    "type": "tool_use",
                    "id": call.call_id,
                    "name": call.name,
                    "input": call.arguments,
                }
            )
        return {
            "id": reply.response_id,
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": content,
            "stop_reason": "tool_use" if call else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": usage},
        }
    output = [
        {
            "type": "message",
            "id": f"msg_{reply.response_id}",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
    ]
    if call:
        output.append(
            {
                "type": "function_call",
                "id": call.item_id,
                "call_id": call.call_id,
                "name": call.name,
                "arguments": json.dumps(call.arguments),
                "status": "completed",
            }
        )
    return {
        "id": reply.response_id,
        "object": "response",
        "created_at": 1,
        "model": MODEL,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "output": output,
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 1,
            "output_tokens": usage,
            "total_tokens": usage + 1,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _event(kind, **fields):
    return {"type": kind, **fields}


def _frames(reply: Reply):
    """Wire envelopes surround the same canonical chunks on every protocol."""
    complete = _completion(reply)
    call = reply.call
    if reply.protocol == "chat":
        base = {key: complete[key] for key in ("id", "created", "model")}
        base["object"] = "chat.completion.chunk"

        def chunk(delta, finish=None):
            return {
                **base,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        yield chunk({"role": "assistant"})
        for text in reply.chunks:
            yield chunk({"content": text})
        if call:
            tool = complete["choices"][0]["message"]["tool_calls"][0]
            yield chunk({"tool_calls": [{"index": 0, **tool}]})
        yield {**chunk({}, "tool_calls" if call else "stop"), "usage": complete["usage"]}
        yield "[DONE]"
        return
    if reply.protocol == "messages":
        yield _event(
            "message_start",
            message={
                **complete,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        )
        for index, block in enumerate(complete["content"]):
            initial = {**block, **({"text": ""} if index == 0 else {"input": {}})}
            yield _event("content_block_start", index=index, content_block=initial)
            deltas = (
                [{"type": "text_delta", "text": text} for text in reply.chunks]
                if index == 0
                else [{"type": "input_json_delta", "partial_json": json.dumps(call.arguments)}]
            )
            for delta in deltas:
                yield _event("content_block_delta", index=index, delta=delta)
            yield _event("content_block_stop", index=index)
        yield _event(
            "message_delta",
            delta={"stop_reason": complete["stop_reason"], "stop_sequence": None},
            usage={"output_tokens": complete["usage"]["output_tokens"]},
        )
        yield _event("message_stop")
        return
    progressing = {**complete, "status": "in_progress", "output": [], "usage": None}
    yield _event("response.created", response=progressing)
    yield _event("response.in_progress", response=progressing)
    for index, item in enumerate(complete["output"]):
        output = {"response_id": reply.response_id, "output_index": index}
        location = {**output, "item_id": item["id"]}
        initial = {
            **item,
            "status": "in_progress",
            **({"content": []} if index == 0 else {"arguments": ""}),
        }
        yield _event("response.output_item.added", **output, item=initial)
        if index == 0:
            part = item["content"][0]
            location["content_index"] = 0
            yield _event("response.content_part.added", **location, part={**part, "text": ""})
            for text in reply.chunks:
                yield _event("response.output_text.delta", **location, delta=text, logprobs=[])
            yield _event("response.output_text.done", **location, text=part["text"], logprobs=[])
            yield _event("response.content_part.done", **location, part=part)
        else:
            yield _event(
                "response.function_call_arguments.delta", **location, delta=item["arguments"]
            )
            yield _event(
                "response.function_call_arguments.done",
                **location,
                name=item["name"],
                arguments=item["arguments"],
            )
        yield _event("response.output_item.done", **output, item=item)
    yield _event("response.completed", response=complete)


def _paced(protocol, event):
    if not isinstance(event, dict):
        return False
    if protocol == "chat":
        return bool({"content", "tool_calls"} & event["choices"][0]["delta"].keys())
    return event["type"] in (
        "content_block_delta",
        "response.output_text.delta",
        "response.function_call_arguments.delta",
    )


class ReferenceProvider:
    """One loopback listener, bounded client tasks, and one journey per protocol."""

    def __init__(
        self,
        *,
        sample_parent: Path | None = None,
        log_path: Path | None = None,
        delay: float = 0.02,
        request_timeout: float = 30,
        max_request_bytes: int = MAX_REQUEST_BYTES,
        max_connections: int = MAX_CONNECTIONS,
        max_clients: int = MAX_CLIENTS,
        max_log_bytes: int = MAX_LOG_BYTES,
    ):
        if not math.isfinite(delay) or not 0 <= delay <= 1:
            raise ValueError("delay must be finite and between zero and one")
        if not math.isfinite(request_timeout) or not 0 < request_timeout <= 60:
            raise ValueError("request_timeout must be finite and at most 60 seconds")
        for value, limit in (
            (max_request_bytes, MAX_REQUEST_BYTES),
            (max_connections, MAX_CONNECTIONS),
            (max_clients, MAX_CLIENTS),
            (max_log_bytes, MAX_LOG_BYTES),
        ):
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError("resource bound outside fixture limits")
        if sample_parent is not None and not sample_parent.is_absolute():
            raise ValueError("sample parent must be absolute")
        self.sample_parent = sample_parent
        self.log_path = log_path
        self.delay = delay
        self.request_timeout = request_timeout
        self.max_request_bytes = max_request_bytes
        self.max_connections = max_connections
        self.max_clients = max_clients
        self.max_log_bytes = max_log_bytes
        self.records = deque(maxlen=MAX_LOG_RECORDS)
        self.counts: Counter = Counter()
        self.journeys = {protocol: Journey() for protocol in ("chat", "responses", "messages")}
        self.tasks: set[asyncio.Task] = set()
        self.writers: set[asyncio.StreamWriter] = set()
        self.server = None
        self.sample_path: Path | None = None
        self._sample = None
        self._log = None
        self._log_bytes = 0
        self._closing = False
        self._acquire_task = None
        self._close_task = None

    async def __aenter__(self):
        if self._sample is not None or self._closing:
            raise RuntimeError("provider is single-use")
        try:
            self._sample = tempfile.TemporaryDirectory(
                prefix="tui-reference-", dir=self.sample_parent
            )
            self.sample_path = Path(self._sample.name).resolve() / "reference-sample.txt"
            self.sample_path.write_text(SAMPLE_TEXT, encoding="utf-8")
            if self.log_path is not None:
                self._log = self.log_path.open("x", encoding="utf-8")
            # Keep the acquisition task alive through caller cancellation so a
            # just-bound listener cannot be lost before its handle is assigned.
            self._acquire_task = asyncio.create_task(self._acquire_listener())
            await asyncio.shield(self._acquire_task)
            if self._closing:
                raise RuntimeError("provider closed during startup")
            await self.server.start_serving()
            if self._closing:
                raise RuntimeError("provider closed during startup")
            self._record("started")
            return self
        except BaseException:
            # close() still joins on repeated cancellation. Preserve the
            # original startup error/cancellation after that owned cleanup.
            with suppress(asyncio.CancelledError):
                await self.close()
            raise

    async def _acquire_listener(self):
        self.server = await asyncio.start_server(
            self._connected,
            "127.0.0.1",
            0,
            limit=MAX_HEADER_BYTES,
            backlog=self.max_clients,
            start_serving=False,
        )

    async def __aexit__(self, *_exc):
        await self.close()

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    def _record(self, event: str, **metadata):
        self.counts[event] += 1
        record = {"event": event, **metadata}
        if len(self.records) == self.records.maxlen:
            self.counts["log_records_dropped"] += 1
        self.records.append(record)
        if self._log is not None:
            encoded = json.dumps(record, sort_keys=True) + "\n"
            size = len(encoded.encode("utf-8"))
            if self._log_bytes + size <= self.max_log_bytes:
                try:
                    self._log.write(encoded)
                    self._log.flush()
                    self._log_bytes += size
                except (OSError, ValueError):
                    self.counts["log_write_failed"] += 1
                    with suppress(OSError, ValueError):
                        self._log.close()
                    self._log = None
            else:
                self.counts["log_bytes_dropped"] += size

    def _connected(self, reader, writer):
        if self._closing or self.counts["connections"] >= self.max_connections:
            writer.close()
            return
        self.counts["connections"] += 1
        if self.counts["connections"] == self.max_connections:
            self.server.close()
        self.writers.add(writer)
        if len(self.tasks) >= self.max_clients:
            self._record("overload_rejected")
            writer.close()
            # Retain closed transports until close() joins them. At most
            # max_connections exist; overload cannot spawn extra client tasks.
            return
        task = asyncio.create_task(self._handle(reader, writer))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _request(self, reader):
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.LimitOverrunError, asyncio.IncompleteReadError) as exc:
            raise ProtocolError(431, "invalid_or_large_headers") from exc
        if len(raw) > MAX_HEADER_BYTES:
            raise ProtocolError(431, "invalid_or_large_headers")
        try:
            lines = raw.decode("ascii").split("\r\n")
            method, target, version = lines[0].split(" ")
            if version not in ("HTTP/1.0", "HTTP/1.1") or not target.startswith("/"):
                raise ValueError
            headers = {}
            for line in lines[1:-2]:
                name, value = line.split(":", 1)
                if not re.fullmatch(r"[A-Za-z0-9-]+", name):
                    raise ValueError
                name = name.lower()
                if name in headers or any(
                    ord(char) < 32 or ord(char) == 127 for char in value.strip()
                ):
                    raise ValueError
                headers[name] = value.strip()
        except ValueError as exc:
            raise ProtocolError(400, "invalid_headers") from exc
        return method, target.partition("?")[0], headers

    @staticmethod
    def _authenticate(headers):
        expected = {
            "authorization": f"Bearer {SYNTHETIC_TOKEN}",
            "x-api-key": SYNTHETIC_TOKEN,
        }
        present = [name for name in expected if name in headers]
        if not present or any(
            not hmac.compare_digest(headers[name], expected[name]) for name in present
        ):
            raise ProtocolError(401, "synthetic_auth_required")
        if {"proxy-authorization", "api-key", "x-auth-token", "cookie"} & headers.keys():
            raise ProtocolError(401, "unexpected_auth_header")

    def _plan(self, protocol: str, body: dict) -> Reply:
        choice = _tool_choice(body)
        events, instructions = _history(protocol, body)
        if protocol == "chat" and self.sample_parent is not None and self.sample_path is not None:
            # Use the captured sample location, not a freshly resolved mutable
            # symlink. Keep duplicate wrapped/plain main intents detectable.
            context = f"Context:\nWorking directory: {self.sample_path.parent.parent}"
            framed = {
                f"{context}\n\nUser request: {MAIN_PROMPT}",
                # A structured first turn: the Context block, then the task.
                f"{context}\n\n{MAIN_PROMPT}",
            }
            events = [
                (
                    {**event, "text": MAIN_PROMPT}
                    if event["kind"] == "user" and event["text"] in framed
                    else event
                )
                for event in events
            ]
        users = [item["text"] for item in events if item["kind"] == "user"]
        journey = self.journeys[protocol]
        previous = body.get("previous_response_id")
        if _AUXILIARY.search(instructions) or (users and _AUXILIARY.search(users[-1])):
            classification = "auxiliary"
        elif previous:
            if (
                protocol != "responses"
                or journey.phase != "await_result"
                or previous != journey.response_id
                or users
            ):
                raise ProtocolError(409, "unknown_previous_response")
            classification = "final"
        elif not users or users[-1] != MAIN_PROMPT:
            classification = "auxiliary"
        elif users.count(MAIN_PROMPT) != 1:
            raise ProtocolError(409, "ambiguous_main_prompt")
        else:
            classification = "start" if journey.phase == "fresh" else "final"
        if classification != "start" and choice == "required":
            # Only the initial main reply can issue this fixture's one tool.
            # Prior execution does not satisfy a new required-tool request.
            raise ProtocolError(400, "required_tool_unavailable")
        if classification == "auxiliary":
            self._record("auxiliary", protocol=protocol)
            return Reply(
                protocol,
                self._response_id(protocol, f"aux_{self.counts['auxiliary']}"),
                classification,
                (AUXILIARY_TEXT,),
            )
        if body.get("stream") is not True:
            raise ProtocolError(400, "main_requires_stream")
        if classification == "start":
            if any(item["kind"] in ("call", "result") for item in events):
                raise ProtocolError(409, "unissued_tool_history")
            journey.call = _select_tool(protocol, body, self.sample_path)
            chunks = FIRST_CHUNKS if journey.call else FIRST_CHUNKS + FINAL_CHUNKS
        else:
            if journey.phase != "await_result" or journey.call is None:
                raise ProtocolError(409, "main_replay_or_in_flight")
            _verify_result(protocol, events, journey, chained=bool(previous))
            self._record(
                "result_verified",
                protocol=protocol,
                call_id=journey.call.call_id,
                sample_sha256=hashlib.sha256(SAMPLE_TEXT.encode()).hexdigest(),
            )
            chunks = FINAL_CHUNKS
        journey.phase = "sending"
        return Reply(
            protocol,
            self._response_id(protocol, classification),
            classification,
            chunks,
            journey.call if classification == "start" else None,
        )

    @staticmethod
    def _response_id(protocol, phase):
        prefix = {"chat": "chatcmpl", "responses": "resp", "messages": "msg"}[protocol]
        return f"{prefix}_reference_{protocol}_{phase}"

    async def _write(self, writer, data: bytes):
        writer.write(data)
        await writer.drain()

    async def _json(self, writer, status: int, payload: dict, *, head=False):
        encoded = json.dumps(payload).encode("utf-8")
        await self._write(
            writer,
            (
                f"HTTP/1.1 {status} Fixture\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(encoded)}\r\nConnection: close\r\n"
                "X-Should-Retry: false\r\n\r\n"
            ).encode()
            + (b"" if head else encoded),
        )

    async def _reply(self, writer, reply: Reply, stream: bool):
        if not stream:
            await self._json(writer, 200, _completion(reply))
            return
        await self._write(
            writer,
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n",
        )
        for sequence, event in enumerate(_frames(reply)):
            if isinstance(event, dict):
                if reply.protocol == "responses":
                    event = {**event, "sequence_number": sequence}
                prefix = f"event: {event['type']}\n" if reply.protocol != "chat" else ""
                data = prefix + "data: " + json.dumps(event) + "\n\n"
            else:
                data = f"data: {event}\n\n"
            await self._write(writer, data.encode("utf-8"))
            if _paced(reply.protocol, event) and reply.classification != "auxiliary":
                self.counts["semantic_deltas"] += 1
                await asyncio.sleep(self.delay)

    async def _handle(self, reader, writer):
        reply = None
        responded = False
        try:
            async with asyncio.timeout(self.request_timeout):
                method, path, headers = await self._request(reader)
                if {
                    "authorization",
                    "x-api-key",
                    "proxy-authorization",
                    "api-key",
                    "x-auth-token",
                    "cookie",
                } & headers.keys():
                    self._authenticate(headers)
                if method == "HEAD" and path == "/api/hello":
                    await self._json(writer, 200, {}, head=True)
                    self._record("hello")
                    return
                if method == "GET" and path in ("/models", "/v1/models"):
                    await self._json(
                        writer,
                        200,
                        {
                            "object": "list",
                            "data": [{"id": MODEL, "object": "model", "owned_by": "fixture"}],
                        },
                    )
                    self._record("models")
                    return
                protocol = _ROUTES.get(path)
                if method != "POST" or protocol is None:
                    raise ProtocolError(404, "unsupported_endpoint")
                self._authenticate(headers)
                if "transfer-encoding" in headers or "expect" in headers:
                    raise ProtocolError(400, "unsupported_framing")
                if headers.get("content-encoding", "identity") != "identity":
                    raise ProtocolError(415, "unsupported_encoding")
                if headers.get("content-type", "").split(";")[0].strip() != "application/json":
                    raise ProtocolError(415, "json_required")
                length = headers.get("content-length", "")
                if not re.fullmatch(r"[0-9]{1,10}", length):
                    raise ProtocolError(411, "content_length_required")
                if not 0 < int(length) <= self.max_request_bytes:
                    raise ProtocolError(413, "request_too_large")
                raw = await reader.readexactly(int(length))
                body = _loads(raw)
                if not isinstance(body, dict) or type(body.get("stream", False)) is not bool:
                    raise ProtocolError(400, "invalid_request")
                reply = self._plan(protocol, body)
                self._record("request", protocol=protocol, classification=reply.classification)
                if self.counts["log_write_failed"]:
                    raise ProtocolError(503, "evidence_log_failed")
                responded = True
                await self._reply(writer, reply, body.get("stream", False))
                if reply.classification != "auxiliary":
                    self._record(
                        "trace_sent",
                        protocol=protocol,
                        phase=reply.classification,
                        text_chunks=len(reply.chunks),
                        text_sha256=hashlib.sha256("".join(reply.chunks).encode()).hexdigest(),
                        tool_steps=int(reply.call is not None),
                        scheduled_delay_seconds=(len(reply.chunks) + bool(reply.call)) * self.delay,
                    )
                    journey = self.journeys[protocol]
                    journey.response_id = reply.response_id
                    journey.phase = "await_result" if reply.call else "complete"
                    if reply.call:
                        self._record(
                            "call_issued",
                            protocol=protocol,
                            call_id=reply.call.call_id,
                            item_id=reply.call.item_id,
                            name=reply.call.name,
                            arguments=reply.call.arguments,
                        )
                    else:
                        self._record(
                            "final_completed", protocol=protocol, tool_used=journey.call is not None
                        )
        except ProtocolError as exc:
            self._record("rejected", status=exc.status, reason=exc.code)
            if not responded:
                with suppress(OSError):
                    await self._json(
                        writer,
                        exc.status,
                        {
                            "type": "error",
                            "error": {"type": "invalid_request_error", "message": exc.code},
                        },
                    )
        except (OSError, TimeoutError, asyncio.IncompleteReadError):
            self._record("connection_aborted")
        except asyncio.CancelledError:
            self._record("connection_cancelled")
            raise
        except Exception:
            # No raw exception repr: it can contain request data or a credential.
            self._record("internal_error")
        finally:
            if reply and reply.classification != "auxiliary":
                journey = self.journeys[reply.protocol]
                if journey.phase == "sending":
                    journey.phase = "aborted"
            writer.close()
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), timeout=1)
            self.writers.discard(writer)

    async def close(self):
        """Join cleanup even if its caller receives repeated cancellation."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        cancelled = None
        while True:
            try:
                await asyncio.shield(self._close_task)
                break
            except asyncio.CancelledError as exc:
                if self._close_task.cancelled():
                    raise
                cancelled = cancelled or exc
        if cancelled is not None:
            raise cancelled

    async def _close(self):
        self._closing = True
        if self._acquire_task is not None:
            # Do not cancel acquisition: it may already own a bound listener.
            # It assigns the non-serving handle before this join can finish.
            await asyncio.gather(self._acquire_task, return_exceptions=True)
        if self.server is not None:
            self.server.close()
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        for writer in tuple(self.writers):
            writer.close()
        await asyncio.gather(*tasks, return_exceptions=True)
        for writer in tuple(self.writers):
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), timeout=1)
            self.writers.discard(writer)
        if self.server is not None:
            await self.server.wait_closed()
        self._record("closed")
        if self._log is not None:
            with suppress(OSError, ValueError):
                self._log.close()
            self._log = None
        if self._sample is not None:
            self._sample.cleanup()


async def serve(provider: ReferenceProvider):
    """CLI lifecycle; signal callbacks request shutdown, never abandon tasks."""
    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    previous = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.getsignal(signum)
            loop.add_signal_handler(signum, stopped.set)
        async with provider:
            print(
                json.dumps(
                    {
                        "base_url": provider.base_url,
                        "sample_path": str(provider.sample_path),
                        "main_prompt": MAIN_PROMPT,
                        "model": MODEL,
                    }
                ),
                flush=True,
            )
            await stopped.wait()
    finally:
        for signum, handler in previous.items():
            loop.remove_signal_handler(signum)
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--sample-parent", type=Path)
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--delay", type=float, default=0.02)
    parser.add_argument("--request-timeout", type=float, default=30)
    args = parser.parse_args()
    asyncio.run(
        serve(
            ReferenceProvider(
                sample_parent=args.sample_parent,
                log_path=args.log_file,
                delay=args.delay,
                request_timeout=args.request_timeout,
            )
        )
    )


if __name__ == "__main__":
    main()
