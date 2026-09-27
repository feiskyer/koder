#!/usr/bin/env python3
"""Private, bounded text-only provider for the PTY soak, not a model simulator.

Usage is owned by scripts/tui_acceptance/soak.py. No tools are executed. Token
usage is deliberately omitted: Koder must estimate its real context normally,
not compact against invented provider counters. Only stdlib imports are needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

MODEL = "koder-fixture"
MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_EVIDENCE_BYTES = 512 * 1024 * 1024
MAX_TURNS = 2000
MAX_OUTPUT_BYTES = 65536
COMPACT_PREFIX = (
    "You are summarizing a conversation between a user and an AI coding assistant "
    "to preserve critical context while reducing token usage."
)
TITLE_SYSTEM = "You are a concise title generator. Return only the title, no quotes or extra text."
TITLE_PREFIX = "Generate a very short, descriptive title (3-6 words max)"
USER_PATTERN = re.compile(r"KODER_SOAK_USER ([0-9a-f]{32}) ([0-9]{6})")
FINAL_PATTERN = re.compile(r"KODER_SOAK_FINAL_([0-9a-f]{32})_([0-9]{6})")
BEGIN_PATTERN = re.compile(r"KODER_SOAK_BEGIN_([0-9a-f]{32})_([0-9]{6})")
SUMMARY_PATTERN = re.compile(r"KODER_SOAK_SUMMARY_([0-9a-f]{32})_([0-9]{6})")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def turn_id(run_id: str, index: int) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("run ID must be a fresh 32-digit lowercase hexadecimal nonce")
    if type(index) is not int or not 1 <= index <= MAX_TURNS:
        raise ValueError("turn index outside bounded range")
    return f"{run_id}_{index:06d}"


def user_prompt(run_id: str, index: int) -> str:
    turn_id(run_id, index)
    return f"KODER_SOAK_USER {run_id} {index:06d}"


def final_marker(run_id: str, index: int) -> str:
    return f"KODER_SOAK_FINAL_{turn_id(run_id, index)}"


def begin_marker(run_id: str, index: int) -> str:
    return f"KODER_SOAK_BEGIN_{turn_id(run_id, index)}"


def visible_body(text: str) -> str:
    """The literal semantic body of this fixture's single Markdown text fence.

    Delimiters are payload bytes, NOT credited visible semantic bytes. This
    intentionally narrow fixture does not purport to test all Markdown layouts.
    """
    if not text.startswith("```text\n") or not text.endswith("\n```\n"):
        raise ValueError("expected the synthetic literal Markdown fence")
    return text[len("```text\n") : -len("```\n")]


def output_text(run_id: str, index: int, minimum_bytes: int) -> str:
    """A literal Markdown fence, with >= minimum_bytes of visible UTF-8 body."""
    identity = turn_id(run_id, index)
    if type(minimum_bytes) is not int or not 1024 <= minimum_bytes <= MAX_OUTPUT_BYTES:
        raise ValueError("semantic bytes per turn must be 1024..65536")
    chunks = [
        f"{begin_marker(run_id, index)}\n",
        f"## Synthetic workload {identity}\n\n",
        "This is deterministic acceptance data, not a real model's reasoning or a tool result.\n\n",
        "| record | observed value | explanation |\n| --- | --- | --- |\n",
    ]
    count = sum(len(text.encode("utf-8")) for text in chunks)
    final = f"\n{final_marker(run_id, index)}\n"
    line = 0
    while count + len(final.encode("utf-8")) < minimum_bytes:
        line += 1
        text = (
            f"| {index:06d}.{line:04d} | 中文校验 café Δ = {(index * 31 + line) % 997:03d} "
            "| Literal UTF-8; no file was edited. |\n"
            if line % 4
            else (
                f"\nRecord {line:04d}: **synthetic** output with `value = {index + line}`. "
                "The next record is independent; this paragraph reports no external fact.\n\n"
            )
        )
        chunks.append(text)
        count += len(text.encode("utf-8"))
    chunks.append(final)
    return "```text\n" + "".join(chunks) + "```\n"


def content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            item["text"]
            for item in value
            if isinstance(item, dict)
            and item.get("type") in ("text", "input_text", "output_text")
            and isinstance(item.get("text"), str)
        )
    return ""


def messages(body: dict) -> list[dict]:
    items = body.get("messages", body.get("input"))
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("expected Chat messages or Responses input")
    return items


def classify(body: dict, run_id: str, turns: int) -> tuple[str, int | None]:
    """Recognize actual call shapes, never a marker anywhere in a transcript."""
    if not isinstance(body, dict) or body.get("model") != MODEL:
        raise ValueError("unexpected request object or wire model")
    items = messages(body)
    users = [content_text(item.get("content")) for item in items if item.get("role") == "user"]
    systems = [
        content_text(item.get("content"))
        for item in items
        if item.get("role") in ("system", "developer")
    ]
    auxiliary = not body.get("tools") and not body.get("stream")
    if (
        auxiliary
        and len(users) == 1
        and users[0].startswith(TITLE_PREFIX)
        and systems == [TITLE_SYSTEM]
    ):
        return "title", None
    if auxiliary and not systems and len(users) == 1 and users[0].startswith(COMPACT_PREFIX):
        return "compaction", None
    if (
        items
        and items[-1].get("role") == "user"
        and body.get("stream") is True
        and isinstance(body.get("tools"), list)
        and body["tools"]
    ):
        match = USER_PATTERN.fullmatch(content_text(items[-1].get("content")))
        if match and match[1] == run_id and 1 <= int(match[2]) <= turns:
            return "user_turn", int(match[2])
    raise ValueError("unrecognized call; auxiliary/quoted IDs cannot complete a user turn")


def summary_references(body: dict) -> list[str]:
    return sorted(summary_contexts(body))


def summary_contexts(body: dict) -> dict[str, str]:
    """Exact compacted user items with an anchored summary identity, never quotes."""
    prefix = "[Conversation compacted]\n\n"
    contexts = {}
    for item in messages(body):
        text = content_text(item.get("content"))
        if item.get("role") != "user" or not text.startswith(prefix):
            continue
        first_line = text[len(prefix) :].split("\n", 1)[0]
        if SUMMARY_PATTERN.fullmatch(first_line):
            if first_line in contexts:
                raise ValueError("duplicate compacted summary item")
            contexts[first_line] = text
    return contexts


def stored_summary(response: str) -> str:
    if not response.startswith("<summary>\n") or not response.endswith("\n</summary>"):
        raise ValueError("expected explicit synthetic summary delimiters")
    return "[Conversation compacted]\n\n" + response[len("<summary>") : -len("</summary>")].strip()


def compact_response(body: dict, summary_id: str) -> str:
    source = content_text(messages(body)[0].get("content"))
    ids = sorted({match[0] for match in USER_PATTERN.finditer(source)})
    scope = (
        f"Observed {len(ids)} distinct workload prompts in this summary input; "
        f"first: {ids[0]}; last: {ids[-1]}."
        if ids
        else "This summary input contains previous synthetic context, not new user turns."
    )
    # All nine sections describe this deliberately repetitive text-only workload.
    # No final marker is echoed; the summary cannot be an assistant-turn receipt.
    return (
        "<summary>\n"
        f"{summary_id}\n"
        "1. Primary Request and Intent: Exercise the private terminal acceptance workload.\n"
        "2. Key Technical Concepts: Deterministic UTF-8 Markdown and unique user-turn IDs.\n"
        "3. Files and Code Sections: No product files or tools are modified by these responses.\n"
        "4. Errors and Fixes: This fixture makes no claim about application errors or fixes.\n"
        "5. Problem Solving: Repeated synthetic text responses, not actual problem solving.\n"
        f"6. All User Messages: Repetitive ID-only requests, summarized rather than verbatim. {scope}\n"
        "7. Pending Tasks: Continue only when the next explicit workload prompt arrives.\n"
        "8. Current Work: Older output is being summarized by the application's normal path.\n"
        "9. Optional Next Step: Answer the next explicit workload request without tools.\n"
        "</summary>"
    )


def response_events(body: dict, text: str, identity: str, api: str):
    """Yield protocol chunks lazily. Wire-level done copies are not semantic bytes."""
    model = body["model"]
    if api == "chat":
        base = {
            "id": f"chatcmpl-{identity}",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
        }
        for delta in [{"role": "assistant"}]:
            yield {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        for offset in range(0, len(text), 1024):
            yield {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": text[offset : offset + 1024]},
                        "finish_reason": None,
                    }
                ],
            }
        yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        return
    response = completion(body, text, identity, api)
    message = response["output"][0]
    part = message["content"][0]
    location = {"output_index": 0, "item_id": message["id"], "content_index": 0}
    yield {
        "type": "response.created",
        "response": {**response, "status": "in_progress", "output": []},
    }
    yield {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {**message, "status": "in_progress", "content": []},
    }
    yield {"type": "response.content_part.added", **location, "part": {**part, "text": ""}}
    for offset in range(0, len(text), 1024):
        yield {
            "type": "response.output_text.delta",
            **location,
            "delta": text[offset : offset + 1024],
        }
    yield {"type": "response.output_text.done", **location, "text": text}
    yield {"type": "response.content_part.done", **location, "part": part}
    yield {"type": "response.output_item.done", "output_index": 0, "item": message}
    yield {"type": "response.completed", "response": response}


def completion(body: dict, text: str, identity: str, api: str) -> dict:
    if api == "chat":
        return {
            "id": f"chatcmpl-{identity}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }
    return {
        "id": f"resp_{identity}",
        "object": "response",
        "created_at": 0,
        "model": body["model"],
        "status": "completed",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {
                "id": f"msg_{identity}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    }


class Evidence:
    """One HTTP request at a time; bounded counters, no in-memory transcript."""

    def __init__(self, directory: Path, run_id: str, turns: int, output_bytes: int):
        turn_id(run_id, turns)
        output_text(run_id, 1, output_bytes)  # Validate without touching any profile.
        directory.mkdir(mode=0o700)
        self.directory, self.run_id = directory, run_id
        self.turns, self.output_bytes = turns, output_bytes
        self.requests = 0
        self.seen: set[int] = set()
        self.bytes = 0

    def store(self, name: str, data: bytes) -> None:
        if self.bytes + len(data) > MAX_EVIDENCE_BYTES:
            raise ValueError("provider evidence byte cap exceeded")
        with (self.directory / name).open("xb") as handle:
            handle.write(data)
        self.bytes += len(data)

    def event(self, **fields) -> None:
        encoded = (json.dumps(fields, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        if self.bytes + len(encoded) > MAX_EVIDENCE_BYTES:
            raise ValueError("provider evidence byte cap exceeded")
        with (self.directory / "events.jsonl").open("ab") as handle:
            handle.write(encoded)
        self.bytes += len(encoded)

    def prepare(self, raw: bytes, path: str) -> tuple[dict, str, str, str]:
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("request exceeds byte cap")
        self.requests += 1
        if self.requests > self.turns * 4 + 16:
            raise ValueError("provider request cap exceeded")
        request_id = f"{self.requests:06d}"
        self.store(f"{request_id}.request.json", raw)
        body = json.loads(raw)
        kind, index = classify(body, self.run_id, self.turns)
        if path not in ("/v1/chat/completions", "/v1/responses"):
            raise ValueError("unsupported API path")
        api = "chat" if path.endswith("/completions") else "responses"
        summary_id = None
        if kind == "user_turn":
            if index in self.seen:
                raise ValueError(f"duplicate user-turn request: {index}")
            if index != len(self.seen) + 1:
                raise ValueError("user turns must be sequential, not skipped")
            self.seen.add(index)
            text = output_text(self.run_id, index, self.output_bytes)
        elif kind == "title":
            text = "Synthetic terminal acceptance workload"
        else:
            summary_id = f"KODER_SOAK_SUMMARY_{self.run_id}_{request_id}"
            text = compact_response(body, summary_id)
        encoded = text.encode("utf-8")
        limits = [
            body[key]
            for key in ("max_tokens", "max_completion_tokens", "max_output_tokens")
            if key in body and body[key] is not None
        ]
        if any(type(limit) is not int or limit <= 0 for limit in limits):
            raise ValueError("invalid requested output allowance")
        if limits and len(encoded) > min(limits):
            # Bytes are a conservative upper bound for ordinary UTF-8 BPE tokens.
            # Fail instead of inventing a usage value or exceeding the allowance.
            raise ValueError("UTF-8 byte upper bound exceeds requested output token allowance")
        self.store(f"{request_id}.response.txt", encoded)
        self.event(
            event="request",
            request_id=request_id,
            kind=kind,
            index=index,
            path=path,
            wire_model=body["model"],
            request_bytes=len(raw),
            request_sha256=digest(raw),
            response_bytes=len(encoded),
            response_sha256=digest(encoded),
            requested_output_allowances=limits,
            token_usage="omitted; UTF-8 byte upper bound checked against supplied allowance",
            summary_id=summary_id,
            summary_references=summary_references(body),
            stream=body.get("stream") is True,
            at_monotonic_s=time.monotonic(),
        )
        return body, text, request_id, api


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # No unbounded idle keepalive ownership.

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(5)

    def do_POST(self) -> None:  # noqa: N802
        evidence = self.server.evidence
        request_id = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES or self.headers.get("Transfer-Encoding"):
                raise ValueError("a bounded Content-Length is required")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete request body")
            body, text, request_id, api = evidence.prepare(raw, self.path)
            identity = f"{evidence.run_id}_{request_id}"
            self.send_response(200)
            self.send_header(
                "Content-Type", "text/event-stream" if body.get("stream") else "application/json"
            )
            self.send_header("Connection", "close")
            self.end_headers()
            if body.get("stream"):
                for sequence, item in enumerate(response_events(body, text, identity, api)):
                    if api == "responses":
                        item["sequence_number"] = sequence
                        self.wfile.write(f"event: {item['type']}\n".encode("ascii"))
                    self.wfile.write(
                        ("data: " + json.dumps(item, ensure_ascii=False) + "\n\n").encode("utf-8")
                    )
                    self.wfile.flush()
                    time.sleep(0.002)
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.wfile.write(json.dumps(completion(body, text, identity, api)).encode("utf-8"))
            self.wfile.flush()
            evidence.event(
                event="served",
                request_id=request_id,
                at_monotonic_s=time.monotonic(),
                meaning="response socket write completed; not application delivery acknowledgement",
            )
        except (ValueError, OSError, socket.timeout) as error:
            evidence.event(
                event="error",
                request_id=request_id,
                type=type(error).__name__,
                reason=str(error),
            )
            if request_id is None:
                self.send_error(400, "Synthetic soak request rejected")

    def log_message(self, _format: str, *_args) -> None:
        return


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--turns", type=int, required=True)
    parser.add_argument("--output-bytes", type=int, required=True)
    args = parser.parse_args(argv)
    evidence = Evidence(args.directory, args.run_id, args.turns, args.output_bytes)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.evidence = evidence
        with args.ready_file.open("x", encoding="utf-8") as handle:
            handle.write(f"ready http://127.0.0.1:{server.server_port}/v1\n")
        server.serve_forever(poll_interval=0.05)


if __name__ == "__main__":
    main()
