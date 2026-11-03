"""Protocol/correlation checks for the opt-in native Provider TUI fixture."""

import asyncio
import copy
import json
import ssl
import threading

import pytest

from scripts.fake_openai_chat_server import _Handler, _ReusableHTTPServer
from tests.fixtures import provider_native_peer as peer


def child_body(stage="BOUND"):
    return {
        "model": "claude-sonnet-4-6",
        "tools": [
            {
                "name": "ExecCommand",
                "input_schema": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                },
            }
        ],
        "messages": [{"role": "user", "content": "KODER_PROVIDER_NATIVE_" + stage}],
    }


@pytest.mark.parametrize("fault", [None, "command", "correlation", "proof", "exit"])
def test_native_child_requires_correlated_workspace_observation(fault):
    body = child_body()
    stage, call = peer.child_plan(body)
    issued = copy.deepcopy(call)
    if fault == "command":
        issued["input"]["cmd"] = "echo manufactured"
    elif fault == "correlation":
        issued["id"] = "wrong"
    body["messages"] += [
        {"role": "assistant", "content": [issued]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call["id"],
                    "content": json.dumps(
                        {
                            "exit_code": 1 if fault == "exit" else 0,
                            "output": json.dumps(
                                {
                                    "proof": "wrong" if fault == "proof" else peer.PROOF,
                                    "uid": 1000,
                                    "env": {"HOME": "/workspace/home"},
                                }
                            ),
                        }
                    ),
                }
            ],
        },
    ]
    if fault:
        with pytest.raises(ValueError):
            peer.child_plan(body)
    else:
        assert peer.child_plan(body) == (stage, "Native provider child bound verified")


@pytest.mark.parametrize("fault", [None, "correlation", "result"])
def test_native_root_requires_actual_child_result(fault):
    call = peer.root_call("BOUND")
    body = {
        "tools": [{"type": "function", "function": {"name": "ask_worker"}}],
        "messages": [
            {"role": "user", "content": "KODER_PROVIDER_NATIVE_BOUND"},
            {"role": "assistant", "tool_calls": [copy.deepcopy(call)]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": "Native provider child bound verified",
            },
        ],
    }
    if fault == "correlation":
        body["messages"][1]["tool_calls"][0]["id"] = "wrong"
    if fault == "result":
        body["messages"][2]["content"] = "manufactured"
    if fault:
        with pytest.raises(ValueError):
            peer.root_plan(body)
    else:
        assert peer.root_plan(body) == ("BOUND", "Native provider graph bound verified")


@pytest.mark.parametrize(
    "kind,accepted",
    [
        ("OAuthVaultRequiredError", True),
        ("OAuthConsumerDeniedError", True),
        ("OAuthBindingRequiredError", True),
        ("RuntimeError", False),
    ],
)
def test_native_pending_requires_exact_known_authorization_failure(kind, accepted):
    call = peer.root_call("PENDING")
    body = {
        "tools": [{"type": "function", "function": {"name": "ask_worker"}}],
        "messages": [
            {"role": "user", "content": "KODER_PROVIDER_NATIVE_PENDING"},
            {"role": "assistant", "tool_calls": [call]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": f"Native agent failed ({kind}); unfinished calls have no observed result.",
            },
        ],
    }
    if accepted:
        assert peer.root_plan(body) == ("PENDING", "Native provider child pending verified")
    else:
        with pytest.raises(ValueError, match="missing authorization"):
            peer.root_plan(body)


@pytest.mark.parametrize("stream", [True, False])
def test_native_fixture_real_openai_and_vault_claude_tls(tmp_path, monkeypatch, stream):
    import aiohttp.connector
    from openai import AsyncOpenAI

    from koder_agent.auth import client_integration
    from koder_agent.auth.oauth_session import ProviderOAuthConsumer, provider_oauth_scope
    from koder_agent.auth.oauth_vault import ProviderOAuthVault
    from koder_agent.auth.providers import claude
    from koder_agent.auth.secure_storage import SecureStorage
    from koder_agent.auth.token_storage import TokenStorage
    from koder_agent.auth.vault import SecretStore, UnlockSource

    class Handler(_Handler):
        scenario = "sandbox_provider_native"
        log_file = tmp_path / "requests.jsonl"

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(SecureStorage, "is_available", lambda self: False)
    with _ReusableHTTPServer(("127.0.0.1", 0), Handler) as server:
        base = peer.prepare(server, home)
        source = TokenStorage(home / ".koder/tokens")
        monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
        monkeypatch.setattr(claude, "ANTHROPIC_API_BASE", base)
        monkeypatch.setenv("SSL_CERT_FILE", str(home / "provider-legacy-tls/ca.pem"))
        monkeypatch.setattr(
            aiohttp.connector, "_SSL_CONTEXT_VERIFIED", ssl.create_default_context()
        )
        worker = threading.Thread(target=server.serve_forever)
        worker.start()

        async def exercise():
            vault = SecretStore(home / ".koder/vault/v1/vault.enc")
            await vault.unlock(UnlockSource.passphrase(peer.PASSPHRASE))
            adapter = ProviderOAuthVault(source, vault)
            await adapter.migrate("claude")
            consumer = ProviderOAuthConsumer(adapter, lambda: None)
            await consumer.bind("claude", origins=(base.removesuffix("/v1"),))
            try:
                async with AsyncOpenAI(api_key=peer.OPENAI_KEY, base_url=base) as client:
                    messages = [{"role": "user", "content": "KODER_PROVIDER_NATIVE_BOUND"}]
                    response = await client.chat.completions.create(
                        model="koder-fixture",
                        messages=messages,
                        stream=True,
                        stream_options={"include_usage": True},
                        tools=[
                            {
                                "type": "function",
                                "function": {
                                    "name": "ask_worker",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {"input": {"type": "string"}},
                                    },
                                },
                            }
                        ],
                    )
                    chunks = [chunk async for chunk in response]
                    (call,) = [
                        call
                        for chunk in chunks
                        for choice in chunk.choices
                        for call in choice.delta.tool_calls or []
                    ]
                    assert call.id == peer.root_call("BOUND")["id"]
                    assert chunks[-1].usage.total_tokens == 18
                body = child_body()
                with provider_oauth_scope(consumer):
                    llm = claude.ClaudeOAuthLLM()
                    if stream:
                        chunks = [
                            chunk
                            async for chunk in llm.astreaming(
                                body["model"], body["messages"], tools=body["tools"]
                            )
                        ]
                        (call,) = [chunk["tool_use"] for chunk in chunks if chunk.get("tool_use")]
                        usage = chunks[-1]["usage"]
                    else:
                        response = await llm.acompletion(
                            body["model"], body["messages"], tools=body["tools"]
                        )
                        call = response.choices[0].message.tool_calls[0].model_dump()
                        usage = response.usage.model_dump()
                assert json.loads(call["function"]["arguments"]) == {"cmd": peer.command("BOUND")}
                assert usage["prompt_tokens"] == 18
                assert usage["completion_tokens"] == 3
            finally:
                await consumer.aclose()
                await vault.lock()

        try:
            asyncio.run(exercise())
        finally:
            server.shutdown()
            worker.join(timeout=5)
            assert not worker.is_alive()
    events = [json.loads(line) for line in Handler.log_file.read_text().splitlines()]
    models = [item for item in events if item["marker"] == "provider-native-model"]
    assert [item["node"] for item in models] == ["root", "child"]
    assert all(
        item["host_credential_matched"] and item["tls"] in {"TLSv1.2", "TLSv1.3"} for item in models
    )
    assert peer.ACCESS not in Handler.log_file.read_text()
    assert peer.REFRESH not in Handler.log_file.read_text()
