"""The TUI fixture exercises the real Claude OAuth Anthropic transport."""

import asyncio
import copy
import json
import threading

import pytest

from scripts.fake_openai_chat_server import _Handler, _ReusableHTTPServer
from tests.fixtures import provider_legacy_peer as peer


def request(name="ExecCommand", stage="LEGACY"):
    return {
        "model": "claude-sonnet-4-6",
        "tools": [
            {
                "name": name,
                "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }
        ],
        "messages": [{"role": "user", "content": "Use the workspace. KODER_PROVIDER_" + stage}],
    }


@pytest.mark.parametrize("name", ["ExecCommand", "exec_command"])
@pytest.mark.parametrize("fault", [None, "name", "command", "correlation", "exit", "output"])
def test_provider_fixture_requires_real_correlated_anthropic_tool_result(name, fault):
    body = request(name, "BOUND")
    stage, call = peer.plan(body)
    body["messages"] += [
        {"role": "assistant", "content": [copy.deepcopy(call)]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call["id"],
                    "content": json.dumps({"exit_code": 0, "output": peer.PROOF}),
                }
            ],
        },
    ]
    if fault == "name":
        body["messages"][1]["content"][0]["name"] = "forged_tool"
    elif fault == "command":
        body["messages"][1]["content"][0]["input"]["cmd"] = "echo " + peer.PROOF
    elif fault == "correlation":
        body["messages"][1]["content"][0]["id"] = "forged_call"
    elif fault in {"exit", "output"}:
        body["messages"][2]["content"][0]["content"] = json.dumps(
            {
                "exit_code": 1 if fault == "exit" else 0,
                "output": "forged" if fault == "output" else peer.PROOF,
            }
        )
    if fault:
        with pytest.raises(ValueError):
            peer.plan(body)
    else:
        assert peer.plan(body) == (stage, "Provider bound workspace verified")


def test_provider_legacy_peer_real_claude_tls_stream_tool_and_raw_usage(tmp_path, monkeypatch):
    import ssl

    import aiohttp.connector

    from koder_agent.auth import client_integration
    from koder_agent.auth.providers import claude
    from koder_agent.auth.secure_storage import SecureStorage
    from koder_agent.auth.token_storage import TokenStorage

    class Handler(_Handler):
        scenario = "sandbox_provider_legacy"
        log_file = tmp_path / "requests.jsonl"

    class Observer:
        records = []

        def report(self, provider, usage, *, final):
            self.records.append((provider, dict(usage), final))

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
        assert source.load("claude").access_token == peer.ACCESS
        assert not source.vault_route_path("claude").exists()
        worker = threading.Thread(target=server.serve_forever)
        worker.start()

        async def exercise():
            llm = claude.ClaudeOAuthLLM()
            body = request()
            messages = body["messages"]
            observer = Observer()
            chunks = [
                chunk
                async for chunk in llm.astreaming(
                    body["model"], messages, tools=body["tools"], koder_usage_observer=observer
                )
            ]
            (call,) = [chunk["tool_use"] for chunk in chunks if chunk.get("tool_use")]
            assert call["function"]["name"] == "ExecCommand"
            assert json.loads(call["function"]["arguments"]) == {
                "cmd": f"printf {peer.PROOF} > artifact.txt"
            }
            messages += [
                {"role": "assistant", "tool_calls": [call]},
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps({"exit_code": 0, "output": ""}),
                },
            ]
            chunks = [
                chunk
                async for chunk in llm.astreaming(
                    body["model"], messages, tools=body["tools"], koder_usage_observer=observer
                )
            ]
            assert (
                "".join(chunk["text"] for chunk in chunks) == "Provider legacy workspace verified"
            )
            assert chunks[-1]["usage"]["prompt_tokens"] == 18
            assert chunks[-1]["usage"]["completion_tokens"] == 3
            assert observer.records == [("anthropic", peer.USAGE, True)] * 2

        try:
            asyncio.run(exercise())
        finally:
            server.shutdown()
            worker.join(timeout=5)
            assert not worker.is_alive()
    events = [json.loads(line) for line in Handler.log_file.read_text().splitlines()]
    assert [item["marker"] for item in events] == [
        "provider-legacy-model",
        "provider-legacy-stream-complete",
    ] * 2
    models = [item for item in events if item["marker"] == "provider-legacy-model"]
    assert all(
        item["host_credential_matched"]
        and not item["migrated"]
        and item["tls"] in {"TLSv1.2", "TLSv1.3"}
        for item in models
    )
    assert peer.ACCESS not in Handler.log_file.read_text()
    assert peer.REFRESH not in Handler.log_file.read_text()
