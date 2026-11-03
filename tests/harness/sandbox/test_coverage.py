import json
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.coverage import (
    require_covered_hooks,
    require_covered_mcp,
    require_covered_tools,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType


def policy():
    return SandboxPolicy.from_config(
        {"enabled": True, "version": 1, "network": {"mode": "disabled", "toolCoverage": "complete"}}
    )


def test_complete_rejects_host_hook_before_any_dispatch(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".koder").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    (home / ".koder/settings.json").write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {"hooks": [{"type": "http", "url": "https://forbidden.example"}]}
                    ]
                }
            }
        )
    )
    with pytest.raises(PermissionError, match="host hooks"):
        require_covered_hooks(policy(), tmp_path)
    (home / ".koder/settings.json").write_text(json.dumps({"disableAllHooks": True}))
    require_covered_hooks(policy(), tmp_path)


def test_complete_rejects_unmanaged_search_and_host_stdio():
    with pytest.raises(PermissionError, match="web_search"):
        require_covered_tools(policy(), {"web_search"})
    server = MCPServerConfig(name="host", transport_type=MCPServerType.STDIO, command="python3")
    with pytest.raises(PermissionError, match="host MCP"):
        require_covered_mcp(policy(), [server])


def test_late_host_hook_is_blocked_at_common_dispatch_boundary(tmp_path, monkeypatch):
    from koder_agent.harness.hooks import runtime
    from koder_agent.harness.sandbox.control import workspace_authority_scope

    home = tmp_path / "home"
    (home / ".koder").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    owner = SimpleNamespace(policy=policy(), control=None)
    require_covered_hooks(owner.policy, tmp_path)
    (home / ".koder/settings.json").write_text(
        json.dumps(
            {"hooks": {"Stop": [{"hooks": [{"type": "http", "url": "https://forbidden.example"}]}]}}
        )
    )
    monkeypatch.setattr(
        runtime, "_run_http_hook", lambda *args, **kwargs: pytest.fail("host HTTP hook executed")
    )
    with workspace_authority_scope(owner):
        with pytest.raises(PermissionError, match="hook dispatch"):
            runtime.dispatch_command_hooks(cwd=tmp_path, event_name="Stop", payload={})
