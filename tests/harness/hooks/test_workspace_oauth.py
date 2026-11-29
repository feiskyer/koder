"""Model hooks keep the workspace's OAuth loop and refresh authority."""

from __future__ import annotations

import asyncio

import pytest
from agents import Agent

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth.base import OAuthTokens
from koder_agent.harness.hooks import runtime as hooks
from koder_agent.harness.sandbox import provider_auth
from koder_agent.harness.sandbox.control import workspace_authority_scope
from koder_agent.tools.permission_context import (
    enforce_tool_permission,
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import MODELS, tokens
from tests.auth.test_oauth_vault_refresh import sdk_logging as sdk_logging
from tests.auth.test_oauth_vault_refresh import sdk_state as sdk_state
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import unexpected_native_calls as unexpected_native_calls
from tests.harness.sandbox.test_provider_auth import binding as binding


@pytest.fixture(autouse=True)
def offline_model_budget(monkeypatch):
    """Exercise production budgeting with an empty tokenizer cache and no downloads."""
    from tiktoken import registry

    monkeypatch.setattr(registry, "ENCODINGS", {})

    def unexpected_download(*args, **kwargs):
        pytest.fail("Routing tests must not download a tokenizer")

    monkeypatch.setattr("tiktoken.load.read_file", unexpected_download)


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
@pytest.mark.parametrize(
    "hook_type,retire",
    [
        ("prompt", None),
        ("agent", None),
        ("permission", None),
        ("prompt", "owner"),
        ("prompt", "caller"),
    ],
)
async def test_model_hook_refreshes_on_its_workspace_loop(
    binding, server, monkeypatch, tmp_path, sdk_state, hook_type, retire
):
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    await binding.helper.bind("claude")
    old = binding.helper._consumer._bindings["claude"].tokens.access_token
    # Advance only this credential's expiry; the refresh response remains fresh.
    monkeypatch.setattr(OAuthTokens, "is_expired", lambda self, *args: self.access_token == old)
    model_loops = []

    async def create_agent(tools, *, name, model_override=None, **_kwargs):
        model_loops.append(asyncio.get_running_loop())
        if name == "HookAgent" and len(model_loops) == 1:
            nested = await hooks.dispatch_command_hooks_async(
                cwd=tmp_path, event_name="PreToolUse", match_value="fixture", payload={}
            )
            assert nested.matched_hooks == 0
        return Agent(
            name=name,
            model=RetryingLitellmModel(model=model_override, context_window=200_000),
            tools=tools,
        )

    monkeypatch.setattr("koder_agent.agentic.agent.create_dev_agent", create_agent)
    monkeypatch.setattr("koder_agent.tools.get_all_tools", lambda: [])
    event = "PermissionDenied" if hook_type == "permission" else "PreToolUse"
    declarations = {
        event: [
            {
                "matcher": "fixture",
                "hooks": [
                    {
                        "type": "agent" if hook_type == "agent" else "prompt",
                        "prompt": "Allow",
                        "model": MODELS["claude"],
                    }
                ],
            }
        ]
    }
    with (
        workspace_authority_scope(binding.sandbox),
        hooks.active_skill_hooks("fixture", declarations, tmp_path),
    ):
        if retire:
            server.token_release.clear()
        permission = None
        if hook_type == "permission":
            permission = set_tool_permission_context(
                binding.permissions, denied_tools={"fixture": "fixture denied"}, hook_cwd=tmp_path
            )
            call = enforce_tool_permission("fixture", "{}")
        else:
            call = hooks.dispatch_command_hooks_async(
                cwd=tmp_path, event_name=event, match_value="fixture", payload={}
            )
        task = asyncio.create_task(call)
        try:
            if retire:
                await asyncio.wait_for(server.token_started.wait(), 10)
                if retire == "owner":
                    binding.owner.revoke_access("fixture_revoked")
                else:
                    task.cancel()
                server.token_release.set()
                (error,) = await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
                assert isinstance(error, asyncio.CancelledError)
                assert [item["path"] for item in server.requests] == ["/token/claude"]
                return
            result = await asyncio.wait_for(task, 10)
        finally:
            server.token_release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if permission is not None:
                reset_tool_permission_context(permission)
    if hook_type == "permission":
        assert result == "Permission denied for fixture: fixture denied"
    else:
        assert result.matched_hooks == 1 and not result.blocked
    assert [item["path"] for item in server.requests] == ["/token/claude", "/model/claude/messages"]
    assert server.requests[-1]["auth"] == f"Bearer {tokens('claude', fresh=True).access_token}"
    assert model_loops == [asyncio.get_running_loop()]
    assert binding.helper._consumer._bindings["claude"].tokens.access_token != old
    assert not binding.source._get_token_path("claude").exists()


@pytest.mark.asyncio
async def test_workspace_model_gate_does_not_disable_command_hooks(binding, tmp_path):
    binding.owner.revoke_access("fixture_revoked")
    declarations = {
        "Stop": [{"hooks": [{"type": "command", "command": "printf hook-ok > hook.txt"}]}]
    }
    with (
        workspace_authority_scope(binding.sandbox),
        hooks.active_skill_hooks("fixture", declarations, tmp_path),
    ):
        result = await hooks.dispatch_command_hooks_async(
            cwd=tmp_path, event_name="Stop", payload={}
        )
    assert result.matched_hooks == 1 and not result.blocked
    assert (tmp_path / "hook.txt").read_text() == "hook-ok"
