"""Tiny stdlib MCP peer that freezes its package resource at process startup."""

import json
import sys
import uuid
from pathlib import Path

resource = (Path(__file__).parent / "resource.txt").read_text().strip()
version = resource.rsplit("-", 1)[-1]
nonce = uuid.uuid4().hex
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request.get("method")
    if method == "initialize":
        result = {
            "protocolVersion": "2025-11-25",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "package-refresh", "version": version},
        }
    elif method == "tools/list":
        result = {
            "tools": [
                {
                    "name": "peek",
                    "description": "Read the cached package resource " + version,
                    "inputSchema": {
                        "type": "object",
                        "properties": {version: {"type": "string"}},
                        "required": [version],
                        "additionalProperties": False,
                    },
                }
            ]
        }
    elif method == "tools/call":
        arguments = request["params"].get("arguments", {})
        valid = request["params"]["name"] == "peek" and arguments == {version: "probe"}
        result = {
            "isError": not valid,
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "version": version,
                            "resource": resource,
                            "nonce": nonce,
                            "arguments": arguments,
                        }
                    )
                    if valid
                    else "invalid package MCP arguments",
                }
            ],
        }
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
