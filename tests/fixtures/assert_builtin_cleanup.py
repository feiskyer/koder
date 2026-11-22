"""Check isolated terminal receipts without relying on model success prose."""

import argparse
import json
import time
from pathlib import Path


def tool_receipts(records):
    """Return correlated tool name, arguments and result for either wire format."""
    receipts = {}
    for record in records:
        body = record.get("body", {})
        items = body.get("messages", body.get("input", []))
        calls = {}
        for item in items:
            for call in item.get("tool_calls", []):
                calls[call["id"]] = call["function"]
            if item.get("type") == "function_call":
                calls[item["call_id"]] = item
        for item in items:
            call_id = item.get("tool_call_id", item.get("call_id"))
            if item.get("role") == "tool" or item.get("type") == "function_call_output":
                if call_id in calls:
                    call = calls[call_id]
                    receipts[call_id] = (
                        call["name"],
                        json.loads(call["arguments"]),
                        str(item.get("content", item.get("output", ""))),
                    )
    return receipts


def check_profile(records):
    from koder_agent.harness.permissions.modes import READ_ONLY_TOOLS

    requests = [r["body"] for r in records if r.get("body", {}).get("tools")]
    assert len(requests) >= 2, "missing actual tool roundtrip"
    for body in requests:
        names = {tool.get("name") or tool.get("function", {}).get("name") for tool in body["tools"]}
        assert {"read_file", "grep_search"} <= names
        assert names <= READ_ONLY_TOOLS, f"non-read tool exposed: {names - READ_ONLY_TOOLS}"
    assert any(
        name == "read_file" and arguments.get("path") == "sample.txt" and "initial" in result
        for name, arguments, result in tool_receipts(records).values()
    ), "missing correlated read result"
    assert Path("sample.txt").read_text() == "initial\nchanged\n"


def check_statusline(records):
    path = Path.home() / ".koder" / "settings.json"
    settings = json.loads(path.read_text())
    assert settings["human"] == "keep"
    assert settings["permissions"] == {"deny": ["run_shell(rm *)"]}
    assert settings["statusLine"] == {
        "type": "command",
        "command": "printf cleanup-statusline-ready",
    }
    receipts = tool_receipts(records)
    assert receipts["call_statusline_reference"][0] == "read_file"
    assert "single-line" in receipts["call_statusline_reference"][2]
    assert receipts["call_statusline_settings"][0] == "read_file"
    name, arguments, result = receipts["call_statusline_write"]
    assert name == "write_file" and Path(arguments["path"]).expanduser() == path
    assert json.loads(arguments["content"]) == settings
    assert not any(word in result.lower() for word in ("denied", "blocked", "error"))


def check_catalog():
    import yaml

    from koder_agent.harness.agents.definitions import get_agent_definitions
    from koder_agent.harness.commands.registry import CommandRegistry
    from koder_agent.harness.config.schema import HarnessRuntimeConfig
    from koder_agent.harness.skills.bundled import get_bundled_skills

    definitions = get_agent_definitions(cwd=Path.cwd()).active_agents
    assert {a.agent_type for a in definitions if a.source == "built-in"} == {
        "general-purpose",
        "Explore",
        "verification",
    }
    assert any(a.agent_type == "reviewer" and a.source == "projectSettings" for a in definitions)
    assert len(get_bundled_skills()) == 11
    command_names = CommandRegistry.with_all_commands().list_names()
    assert len(command_names) == 59 and "vault" in command_names
    assert "companion" not in HarnessRuntimeConfig.model_fields
    saved = yaml.safe_load((Path.home() / ".koder" / "config.yaml").read_text())["harness"]
    assert saved["companion"] == {"name": "Legacy", "personality": "curious", "hatched_at": 123}
    assert saved["companion_muted"] is False


def wait_for_profile_record():
    deadline = time.monotonic() + 20
    while True:
        records = [
            json.loads(path.read_text())
            for path in (Path.home() / ".koder" / "agents").glob("agent-*.json")
        ]
        if records and all(r["state"] in {"completed", "failed", "cancelled"} for r in records):
            assert len(records) == 1 and records[0]["state"] == "completed"
            assert records[0]["profile"] == "Explore"
            assert records[0]["definition_provenance"]["source"] == "built-in"
            assert "explore-readonly-complete" in Path(records[0]["output_path"]).read_text()
            return
        if time.monotonic() >= deadline:
            raise AssertionError("profile did not finish")
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["catalog", "profile", "statusline"])
    parser.add_argument("--log", type=Path)
    parser.add_argument("--wait-for-agent", action="store_true")
    args = parser.parse_args()
    if args.wait_for_agent:
        wait_for_profile_record()
    if args.mode == "catalog":
        check_catalog()
    else:
        assert args.log is not None
        records = [json.loads(line) for line in args.log.read_text().splitlines() if line.strip()]
        (check_profile if args.mode == "profile" else check_statusline)(records)
    print(f"builtin-cleanup-evidence-ok mode={args.mode}")


if __name__ == "__main__":
    main()
