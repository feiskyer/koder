"""Check real synthetic-provider receipts for the read-only review workflow."""

import argparse
import json
from pathlib import Path


def check_review_requests(records, target, mode):
    source = {
        "code": "This is a correctness review",
        "security": "Do a focused security review",
        "spec": "Two-axis review",
    }
    matching = []
    for record in records:
        body = record.get("body", {})
        messages = body.get("messages", body.get("input", []))
        users = [item for item in messages if item.get("role") == "user"]
        instructions = body.get("instructions") or [
            item for item in messages if item.get("role") in {"system", "developer"}
        ]
        if (
            users
            and f"Review target: {target}" in str(users[-1].get("content", ""))
            and source[mode] in json.dumps(instructions)
        ):
            matching.append(body)
    assert matching, f"missing pinned {mode} target: {target}"
    for body in matching:
        names = {
            tool.get("name") or tool.get("function", {}).get("name")
            for tool in body.get("tools", [])
        }
        assert {"read_file", "grep_search"} <= names, "review has no read/search tools"
        assert not names & {
            "write_file",
            "edit_file",
            "append_file",
            "notebook_edit",
            "run_shell",
            "git_command",
            "agent_tool",
            "task_delegate",
            "exit_plan_mode",
        }, "review exposes a mutation or delegation tool"
    for body in matching:
        messages = body.get("messages", body.get("input", []))
        calls = {
            call["id"]: call["function"]["name"]
            for item in messages
            for call in item.get("tool_calls", [])
        }
        calls.update(
            {
                item["call_id"]: item["name"]
                for item in messages
                if item.get("type") == "function_call"
            }
        )
        if any(
            (item.get("role") == "tool" or item.get("type") == "function_call_output")
            and calls.get(item.get("tool_call_id") or item.get("call_id")) == "read_file"
            and "initial" in str(item.get("content", item.get("output", "")))
            for item in messages
        ):
            return
    raise AssertionError("missing real read_file result")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--mode", choices=("code", "security", "spec"), default="code")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.log.read_text().splitlines() if line.strip()]
    check_review_requests(records, args.target, args.mode)
    print(f"review-tool-evidence-ok mode={args.mode} target={args.target}")


if __name__ == "__main__":
    main()
