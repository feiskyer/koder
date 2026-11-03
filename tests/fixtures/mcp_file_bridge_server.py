"""Small stdio filesystem peer confined cooperatively to one owned copy root."""

from __future__ import annotations

import argparse
import base64
import difflib
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--mode", choices=("normal", "disconnect", "timeout"), default="normal")
    options = parser.parse_args()
    root = options.root.resolve(strict=True)
    options.trace = options.trace.expanduser()

    def record(**event):
        with options.trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def path(value):
        requested = Path(value)
        resolved = requested.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError("path is outside the allowed private copy root")
        if any(item.is_symlink() for item in (requested, *requested.parents)):
            raise ValueError("links are not allowed in the private copy root")
        return resolved

    def tool(name, properties, required):
        return {
            "name": name,
            "description": "Owned file bridge fixture " + name,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        }

    string = {"type": "string"}
    definitions = [
        tool("write_file", {"path": string, "content": string}, ["path", "content"]),
        tool(
            "edit_file",
            {
                "path": string,
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"oldText": string, "newText": string},
                        "required": ["oldText", "newText"],
                        "additionalProperties": False,
                    },
                },
                "dryRun": {"type": "boolean", "default": False},
            },
            ["path", "edits"],
        ),
        tool("move_file", {"source": string, "destination": string}, ["source", "destination"]),
        tool("echo_base64", {"data": string}, ["data"]),
    ]

    def execute(name, arguments):
        structured = None
        if name == "write_file":
            target = path(arguments["path"])
            data = arguments["content"].encode("utf-8")
            target.write_bytes(data)
            text = "Successfully wrote to " + str(target)
        elif name == "edit_file":
            target = path(arguments["path"])
            original = target.read_text(encoding="utf-8")
            updated = original
            for edit in arguments["edits"]:
                if edit["oldText"] not in updated:
                    raise ValueError("edit text was not found")
                updated = updated.replace(edit["oldText"], edit["newText"], 1)
            if not arguments.get("dryRun", False):
                target.write_text(updated, encoding="utf-8")
            data = target.read_bytes()
            text = "".join(
                difflib.unified_diff(original.splitlines(True), updated.splitlines(True))
            )
        elif name == "move_file":
            source, target = path(arguments["source"]), path(arguments["destination"])
            if target.exists():
                raise ValueError("move destination already exists")
            source.rename(target)
            data = target.read_bytes()
            text = "Successfully moved to " + str(target)
        elif name == "echo_base64":
            data = base64.b64decode(arguments["data"], validate=True)
            structured = {"blob": base64.b64encode(data).decode("ascii")}
            text = "Binary content returned"
        else:
            raise ValueError("unknown fixture tool")
        record(event="effect", tool=name, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
        value = {"content": [{"type": "text", "text": text}]}
        if structured is not None:
            value["structuredContent"] = structured
        return value

    record(event="start", pid=os.getpid(), root=str(root))
    try:
        for line in sys.stdin:
            request = json.loads(line)
            method = request.get("method")
            if "id" not in request:
                continue
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "file-bridge-fixture", "version": "1"},
                }
            elif method == "tools/list":
                result = {"tools": definitions}
            elif method == "tools/call":
                name = request["params"]["name"]
                arguments = request["params"].get("arguments", {})
                record(event="call", tool=name, arguments=arguments)
                try:
                    result = execute(name, arguments)
                except (ValueError, OSError) as error:
                    result = {"isError": True, "content": [{"type": "text", "text": str(error)}]}
                if options.mode == "disconnect":
                    os._exit(0)
                if options.mode == "timeout":
                    time.sleep(10)
            else:
                result = {}
            print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    finally:
        record(event="closed")


if __name__ == "__main__":
    main()
