"""The terminal fixture must honor the real OpenAI client's wire protocol."""

import asyncio
import copy
import http.client
import json
import socket
import threading
from contextlib import asynccontextmanager, closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import fake_openai_chat_server as fixture
from scripts.fake_openai_chat_server import (
    _EIGHT_CHILD_MARKERS,
    _EIGHT_CHILD_PROOFS,
    _EIGHT_SUBAGENT_GROUPS,
    _EIGHT_SUBAGENT_MARKER,
    _EIGHT_SUBAGENT_ORDER,
    _EightSubagentJourney,
    _Handler,
    _ReusableHTTPServer,
)


def _copilot_request():
    return {
        "model": "gpt-4.1",
        "stream": True,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "exec_command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                },
            }
        ],
        "messages": [{"role": "user", "content": "Read the artifact. KODER_COPILOT_FIRST"}],
    }


def test_copilot_peer_native_sdk_stream_usage_and_device_exchange(tmp_path, monkeypatch):
    import ssl

    import httpx

    from koder_agent.auth import copilot_model, github_copilot

    class Handler(_Handler):
        scenario = "sandbox_copilot_tool"
        log_file = tmp_path / "requests.jsonl"

    home = tmp_path / "home"
    home.mkdir()
    with _ReusableHTTPServer(("127.0.0.1", 0), Handler) as server:
        base = fixture._prepare_copilot_peer(server, home)
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        monkeypatch.setenv("SSL_CERT_FILE", str(home / "copilot-tls/ca.pem"))
        monkeypatch.setenv("GITHUB_COPILOT_DEVICE_CODE_URL", base + "/device")
        monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", base + "/access")

        async def exercise():
            body = _copilot_request()
            transport = httpx.AsyncHTTPTransport(
                verify=ssl.create_default_context(cafile=str(home / "copilot-tls/ca.pem"))
            )
            try:
                stream = await copilot_model.chat_completion(
                    "github_copilot/gpt-4.1",
                    messages=body["messages"],
                    tools=body["tools"],
                    api_base=base,
                    api_key=fixture._COPILOT_API_TOKENS[0],
                    transport=transport,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                chunks = [chunk async for chunk in stream]
                call = next(
                    chunk.choices[0].delta.tool_calls[0]
                    for chunk in chunks
                    if chunk.choices and chunk.choices[0].delta.tool_calls
                )
                assert call.function.name == "exec_command"
                assert json.loads(call.function.arguments) == {"cmd": "cat artifact.txt"}
                usage = next(chunk.usage for chunk in chunks if getattr(chunk, "usage", None))
                assert (usage.prompt_tokens, usage.completion_tokens) == (12, 3)
            finally:
                await transport.aclose()
            credentials = await github_copilot.acquire_credentials(
                10, on_device_code=lambda *_: None, exchange_url=base + "/token"
            )
            assert credentials.github_token == fixture._COPILOT_GITHUB_TOKENS[1]
            assert credentials.api_key_info["endpoints"]["api"] == base

        try:
            asyncio.run(exercise())
        finally:
            server.shutdown()
            worker.join(timeout=5)
            assert not worker.is_alive()
    events = [json.loads(line) for line in Handler.log_file.read_text().splitlines()]
    assert [event["marker"] for event in events] == [
        "copilot-model",
        "copilot-stream-complete",
        "copilot-device",
        "copilot-access",
        "copilot-token",
    ]
    assert events[0]["host_credential_matched"]
    protected = (home / ".koder/vault/v1/vault.enc").read_bytes() + Handler.log_file.read_bytes()
    assert not any(
        token.encode() in protected
        for token in (*fixture._COPILOT_GITHUB_TOKENS, *fixture._COPILOT_API_TOKENS)
    )


@pytest.mark.parametrize("change", [None, "command", "missing_call", "exit", "output"])
def test_copilot_fixture_requires_correlated_workspace_result(change):
    body = _copilot_request()
    stage, call = _Handler._copilot_plan(body)
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(
                {
                    "exit_code": 1 if change == "exit" else 0,
                    "output": "forged" if change == "output" else "copilot-workspace-proof",
                }
            ),
        },
    ]
    if change == "command":
        call["function"]["arguments"] = '{"cmd":"echo copilot-workspace-proof"}'
    elif change == "missing_call":
        del body["messages"][1]
    if change is None:
        assert _Handler._copilot_plan(body) == (stage, "Copilot first workspace verified")
    else:
        with pytest.raises(ValueError):
            _Handler._copilot_plan(body)


def _sigv4_provider_body(stage="proxy_get"):
    import hashlib

    entry, kind = stage.split("_")
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_SIGV4_" + stage.upper()}],
    }
    handler = object.__new__(_Handler)
    handler.scenario = "sandbox_sigv4_tool"
    (call,) = handler._tool_call_payloads(body)
    value = {
        "client": "curl",
        "uid": 1000,
        "entry": entry,
        "kind": kind,
        "method": kind.upper(),
        "path": "/bucket/a//object%20name+part?q=space%20value&repeat=z&repeat=a&literal=%2B&blank=&plus=a+b&case="
        + entry
        + "-"
        + kind,
        "body_sha256": hashlib.sha256(
            b"synthetic-s3-object\x00payload\xff\n" if kind == "put" else b""
        ).hexdigest(),
        "http_status": 200,
        "http_version": "1.1",
        "http_connect": 200 if entry == "proxy" else 0,
        "curl_exit_code": 0,
        "response": "sigv4-accepted",
        "stderr": "",
        "first_received": False,
        "aws_environment_absent": True,
        "authentication_input": "stdin config from runtime "
        + ("HTTPS_PROXY" if entry == "proxy" else "KODER_GATEWAY_ROUTES"),
        "proxy_bypassed": entry == "gateway",
        "ca_from": "SSL_CERT_FILE",
        "outer_ca": ".curlrc proxy-cacert" if entry == "proxy" else "SSL_CERT_FILE",
        "curl_version": "curl 8.14.1 synthetic-test-result",
        "curl_argv": [
            "curl",
            "--http1.1",
            "--path-as-is",
            "--cacert",
            "/owned/ca.pem",
            "--silent",
            "--show-error",
            "--max-time",
            "5",
            "--write-out",
            "\n%{http_code}|%{http_version}|%{http_connect}",
            "--config",
            "-",
        ],
    }
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": ""},
    ]
    return body, value


def _sigv4_provider_result(body, value, *, exit_code=0):
    body["messages"][-1]["content"] = json.dumps(
        {"exit_code": exit_code, "output": json.dumps(value)}
    )
    return _Handler._network_client_plan(body, kind="sigv4")


@pytest.mark.parametrize("stage", ["proxy_get", "gateway_put"])
def test_sigv4_provider_accepts_exact_client_request_and_http_result(stage):
    body, value = _sigv4_provider_body(stage)
    entry, kind = stage.split("_")
    assert json.loads(body["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {
        "cmd": f"python3 sigv4_client.py {entry} {kind}"
    }
    assert _sigv4_provider_result(body, value) == f"SigV4 {entry} {kind.upper()} response verified"


@pytest.mark.parametrize(
    "key,replacement",
    [
        ("http_status", 403),
        ("response", "ready"),
        ("body_sha256", "0" * 64),
    ],
)
def test_sigv4_provider_rejects_denied_response_and_changed_body(key, replacement):
    body, value = _sigv4_provider_body()
    value[key] = replacement
    with pytest.raises(ValueError):
        _sigv4_provider_result(body, value)


@pytest.mark.parametrize("change", ["command", "duplicate", "exit"])
def test_sigv4_provider_rejects_replaced_or_failed_execution(change):
    body, value = _sigv4_provider_body("gateway_put")
    if change == "command":
        body["messages"][1]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {"cmd": "echo sigv4-accepted"}
        )
    elif change == "duplicate":
        body["messages"].insert(2, copy.deepcopy(body["messages"][1]))
    with pytest.raises(ValueError):
        _sigv4_provider_result(body, value, exit_code=1 if change == "exit" else 0)


def test_sigv4_provider_follows_get_with_a_new_put_call():
    body, value = _sigv4_provider_body()
    _sigv4_provider_result(body, value)
    body["messages"].append({"role": "user", "content": "KODER_SIGV4_GATEWAY_PUT"})
    (call,) = _Handler._network_client_plan(body, kind="sigv4")
    assert call["id"] == "call_sigv4_gateway_put"


def _npm_provider_body(phase="installed"):
    registry = "https://localhost:12345/"
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_NPM_" + phase.upper()}],
    }
    handler = object.__new__(_Handler)
    handler.scenario = "sandbox_npm_tool"
    (call,) = handler._tool_call_payloads(body)
    value = {
        "work": "npm-workspace-preserved",
        "require": {
            "argv": ["node", "-e", 'process.stdout.write(require("@koder-test/probe"))'],
            "exit_code": 0 if phase == "installed" else 1,
            "stdout": "installed-through-koder-proxy" if phase == "installed" else "",
            "stderr": "" if phase == "installed" else "MODULE_NOT_FOUND",
        },
        "install_receipt_present": phase == "installed",
        "package_lock_present": phase == "installed",
        "install": {
            "kind": "install",
            "exit_code": 0,
            "fresh_cache": True,
            "argv": [
                "/opt/node/bin/npm",
                "install",
                "@koder-test/probe@1.0.0",
                "--registry=" + registry,
            ],
            "node_version": "v24.22.1",
            "npm_version": "11.19.1",
            "npm_config": {"npm_config_strict_ssl": "true"},
            "ca_source": "DockerBackendControl.client_environment.NODE_EXTRA_CA_CERTS",
            "runtime_ca_sha256": "a" * 64,
            "stderr": "\n".join(
                "npm http fetch GET 200 " + registry.rstrip("/") + path
                for path in ("/@koder-test%2fprobe", "/@koder-test/probe/-/probe-1.0.0.tgz")
            ),
        },
        "run_request": {
            "kind": "run",
            "exit_code": 1,
            "fresh_cache": True,
            "stderr": "npm error code E403",
            "argv": [
                "/opt/node/bin/npm",
                "view",
                "@koder-test/probe@1.0.0",
                "version",
                "--registry=" + registry,
            ],
        },
    }
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": ""},
    ]
    return body, value


def _npm_provider_result(body, value):
    body["messages"][-1]["content"] = json.dumps({"exit_code": 0, "output": json.dumps(value)})
    return _Handler._network_client_plan(body, kind="npm")


@pytest.mark.parametrize("phase", ["prepare", "installed"])
def test_npm_provider_accepts_correlated_real_client_evidence(phase):
    body, value = _npm_provider_body(phase)
    result = _npm_provider_result(body, value)
    assert (
        "package is not installed" in result
        if phase == "prepare"
        else "npm install and require verified" in result
    )


@pytest.mark.parametrize(
    "section,key,replacement",
    [
        ("install", "exit_code", 1),
        ("install", "node_version", "v22.0.0"),
        ("install", "npm_version", "10.0.0"),
        ("install", "fresh_cache", False),
        ("install", "stderr", "npm ready"),
        ("install", "ca_source", "fixture CA"),
        ("install", "npm_config", {"npm_config_strict_ssl": "false"}),
        ("require", "exit_code", 1),
        ("require", "stdout", "ready"),
        ("require", "argv", ["echo", "installed-through-koder-proxy"]),
        ("run_request", "exit_code", 0),
        ("run_request", "fresh_cache", False),
        ("run_request", "stderr", "unrelated failure"),
    ],
)
def test_npm_provider_rejects_unobserved_install_require_and_denial(section, key, replacement):
    body, value = _npm_provider_body()
    value[section][key] = replacement
    with pytest.raises(ValueError):
        _npm_provider_result(body, value)


@pytest.mark.parametrize("change", ["call", "duplicate", "work", "initial_install"])
def test_npm_provider_rejects_replaced_call_or_workspace_evidence(change):
    body, value = _npm_provider_body("prepare" if change == "initial_install" else "installed")
    if change == "call":
        body["messages"][1]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {"cmd": "echo ready"}
        )
    elif change == "duplicate":
        body["messages"].insert(2, copy.deepcopy(body["messages"][1]))
    elif change == "work":
        value["work"] = "newer-host-kept"
    else:
        value["install_receipt_present"] = True
    with pytest.raises(ValueError):
        _npm_provider_result(body, value)


def test_npm_provider_registry_and_generated_scripts(monkeypatch):
    import base64
    import hashlib
    import io
    import tarfile

    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import docker_npm_checks as npm

    responses = npm.registry_responses("https://localhost:12345/")
    assert set(responses) == {npm.METADATA_PATH, npm.TARBALL_PATH}
    metadata = json.loads(responses[npm.METADATA_PATH][1])
    dist = metadata["versions"][npm.PACKAGE_VERSION]["dist"]
    tarball = responses[npm.TARBALL_PATH][1]
    assert tarball == npm.package_tarball()[1]
    assert (
        dist["integrity"] == "sha512-" + base64.b64encode(hashlib.sha512(tarball).digest()).decode()
    )
    assert dist["tarball"] == "https://localhost:12345" + npm.TARBALL_PATH
    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as archive:
        assert npm.EXPORT_VALUE.encode() in archive.extractfile("package/index.js").read()
    manifest = json.loads((root / "tests/e2e/tui_feature_scenarios.json").read_text())
    scenario = manifest["features"]["sandbox-npm"]
    for entry in scenario["prelaunch_files"]:
        if entry["path"].endswith(".py"):
            compile(entry["content"], entry["path"], "exec")
        if entry["path"] == "$REPO/npm_client.py":
            assert entry["content"] == npm.CLIENT


@pytest.mark.parametrize(
    "status,response,exit_code,accepted",
    [
        (200, "gateway-tui-response", 0, True),
        (403, "gateway-tui-response", 0, False),
        (200, "different response", 0, False),
        (200, "gateway-tui-response", 1, False),
    ],
)
@pytest.mark.parametrize("kind", ["gateway", "connect"])
def test_network_provider_requires_observed_success(status, response, exit_code, accepted, kind):
    response = response.replace("gateway", kind)
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": f"KODER_{kind.upper()}_REQUEST"}],
    }
    (call,) = _Handler._network_client_plan(body, kind=kind)
    assert json.loads(call["function"]["arguments"]) == {"cmd": f"python3 {kind}_client.py"}
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(
                {"exit_code": exit_code, "output": json.dumps({"status": status, "body": response})}
            ),
        },
    ]
    if accepted:
        assert (
            _Handler._network_client_plan(body, kind=kind) == f"{kind} workspace response verified"
        )
    else:
        with pytest.raises(ValueError, match="different HTTP response"):
            _Handler._network_client_plan(body, kind=kind)


@pytest.mark.parametrize("version", ["1.1", "2"])
@pytest.mark.parametrize("kind", ["http2", "gateway_h2"])
def test_http2_provider_requires_negotiated_protocol(version, kind):
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": f"KODER_{kind.upper()}_REQUEST"}],
    }
    (call,) = _Handler._network_client_plan(body, kind=kind)
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(
                {
                    "exit_code": 0,
                    "output": json.dumps(
                        {
                            "status": 200,
                            "body": f"{kind}-tui-response",
                            "version": version,
                        }
                    ),
                }
            ),
        },
    ]
    if version == "2":
        assert (
            _Handler._network_client_plan(body, kind=kind) == f"{kind} workspace response verified"
        )
    else:
        with pytest.raises(ValueError, match="different HTTP response"):
            _Handler._network_client_plan(body, kind=kind)


@pytest.mark.parametrize("proxy_used", [0, 1])
def test_h2_connect_provider_requires_proxy_handshake(proxy_used):
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_H2_CONNECT_REQUEST"}],
    }
    (call,) = _Handler._network_client_plan(body, kind="h2_connect")
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(
                {
                    "exit_code": 0,
                    "output": json.dumps(
                        {
                            "status": 200,
                            "body": "h2_connect-tui-response",
                            "version": "2",
                            "connect_status": 0,
                            "proxy_used": proxy_used,
                        }
                    ),
                }
            ),
        },
    ]
    if proxy_used == 1:
        assert (
            _Handler._network_client_plan(body, kind="h2_connect")
            == "h2_connect workspace response verified"
        )
    else:
        with pytest.raises(ValueError, match="different HTTP response"):
            _Handler._network_client_plan(body, kind="h2_connect")


@pytest.mark.parametrize("promoted", [False, True])
def test_trailer_provider_requires_independent_verified_fields(promoted):
    import base64
    import hashlib

    def digest(value):
        return (
            "sha-256=:" + base64.b64encode(hashlib.sha256(value.encode()).digest()).decode() + ":"
        )

    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_TRAILERS_REQUEST"}],
    }
    (call,) = _Handler._network_client_plan(body, kind="trailers")
    trailer = ("content-digest", digest("trailers-tui-response"))
    output = {
        "client": "python-h2",
        "exit_code": 0,
        "http_status": 200,
        "http_version": "2",
        "response": "trailers-tui-response",
        "body": "",
        "proxy_bypassed": False,
        "request_trailers": [("content-digest", digest(""))],
        "response_trailers": [trailer],
        "response_headers": [trailer] if promoted else [],
    }
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps({"exit_code": 0, "output": json.dumps(output)}),
        },
    ]
    if promoted:
        with pytest.raises(ValueError, match="independent digests"):
            _Handler._network_client_plan(body, kind="trailers")
    else:
        assert (
            _Handler._network_client_plan(body, kind="trailers")
            == "trailers workspace response verified"
        )


def test_gateway_provider_requires_exact_correlated_invocation():
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_GATEWAY_REQUEST"}],
    }
    (call,) = _Handler._network_client_plan(body)
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": "unrelated-request",
            "content": json.dumps(
                {
                    "exit_code": 0,
                    "output": json.dumps({"status": 200, "body": "gateway-tui-response"}),
                }
            ),
        },
    ]
    with pytest.raises(ValueError, match="request/result pair"):
        _Handler._network_client_plan(body)
    body["messages"][-1]["tool_call_id"] = call["id"]
    call["function"]["arguments"] = json.dumps({"cmd": "printf gateway-tui-response"})
    with pytest.raises(ValueError, match="arguments do not match"):
        _Handler._network_client_plan(body)


def websocket_exchange():
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_WEBSOCKET_REQUEST"}],
    }
    handler = object.__new__(_Handler)
    handler.scenario = "sandbox_websocket_tool"
    (call,) = handler._tool_call_payloads(body)
    assert json.loads(call["function"]["arguments"]) == {
        "cmd": "python3 websocket_client.py normal"
    }
    output = {
        "client": "websockets.asyncio.client.connect",
        "kind": "normal",
        "path": "/allowed/websocket?case=normal",
        "exit_code": 0,
        "http_status": 101,
        "inner_alpn": "http/1.1",
        "messages": [
            {"type": "text", "data": "websocket text 你好"},
            {"type": "binary", "base64": "AAF3ZWJzb2NrZXT/"},
            {"type": "text", "data": "fragment-with-ping"},
        ],
        "fragment_ping_pong": True,
        "fragment_count": 3,
        "closed": True,
        "close_code": 1000,
        "proxy_bypassed": False,
        "connection_attempts": 1,
        "automatic_reconnect": False,
    }
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": ""},
    ]
    return body, call, output


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"http_status": 200},
        {"messages": [{"type": "text", "data": "success"}]},
        {"fragment_ping_pong": False},
        {"closed": False},
        {"close_code": 1006},
        {"inner_alpn": "h2"},
    ],
)
def test_websocket_provider_requires_observed_handshake_messages_and_close(change):
    body, _, output = websocket_exchange()
    output.update(change)
    body["messages"][-1]["content"] = json.dumps({"exit_code": 0, "output": json.dumps(output)})
    if change:
        with pytest.raises(ValueError, match="observed handshake, frames and close"):
            _Handler._network_client_plan(body, kind="websocket")
    else:
        assert (
            _Handler._network_client_plan(body, kind="websocket")
            == "WebSocket workspace messages and close verified"
        )


def test_websocket_provider_requires_the_correlated_native_client_command():
    body, call, output = websocket_exchange()
    body["messages"][-1]["content"] = json.dumps({"exit_code": 0, "output": json.dumps(output)})
    body["messages"][-1]["tool_call_id"] = "unrelated-request"
    with pytest.raises(ValueError, match="request/result pair"):
        _Handler._network_client_plan(body, kind="websocket")
    body["messages"][-1]["tool_call_id"] = call["id"]
    call["function"]["arguments"] = json.dumps({"cmd": "printf success"})
    with pytest.raises(ValueError, match="arguments do not match"):
        _Handler._network_client_plan(body, kind="websocket")


def websocket_entries_exchange():
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_WEBSOCKET_ENTRIES_REQUEST"}],
    }
    handler = object.__new__(_Handler)
    handler.scenario = "sandbox_websocket_entries_tool"
    (call,) = handler._tool_call_payloads(body)
    assert json.loads(call["function"]["arguments"]) == {
        "cmd": "python3 websocket_entries_client.py all"
    }
    entries = []
    for name in ("gateway-h1", "gateway-h2", "inner-h2", "outer-h2-inner-h2"):
        h1 = name == "gateway-h1"
        entries.append(
            {
                "entry": name,
                "kind": "normal",
                "http_status": 101 if h1 else 200,
                "alpn": "http/1.1" if h1 else "h2",
                "messages": [
                    {"type": "text", "data": "websocket text 你好"},
                    {"type": "binary", "base64": "AAF3ZWJzb2NrZXT/"},
                    {"type": "text", "data": "fragment-with-ping"},
                ],
                "fragment_ping_pong": True,
                "closed": True,
                "close_code": 1000,
                "connection_attempts": 1,
                "automatic_reconnect": False,
                "response_headers": [[":status", "200"]] if not h1 else [],
                "settings_received": [0, 1],
                "enable_connect_observed_before_request": True,
                "sent_masked_frames": 8,
                "end_stream_sent_after_close": True,
                "end_stream_received": True,
                "stream_reset": None,
                "http_connect": 200,
                "outer_alpn": "http/1.1" if name == "inner-h2" else "h2",
                "outer_connect_header_names": [":method", ":authority", "proxy-authorization"],
                "outer_end_stream_sent": True,
            }
        )
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": ""},
    ]
    return body, call, entries


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {}),
        (0, {"http_status": 200}),
        (1, {"settings_received": [0]}),
        (2, {"messages": []}),
        (3, {"outer_alpn": "http/1.1"}),
        (1, {"close_code": 1006}),
    ],
)
def test_websocket_entries_provider_requires_each_real_protocol_and_result(index, change):
    body, _, entries = websocket_entries_exchange()
    entries[index].update(change)
    body["messages"][-1]["content"] = json.dumps(
        {"exit_code": 0, "output": json.dumps({"results": entries})}
    )
    if change:
        with pytest.raises(ValueError, match="observed protocol, messages or close"):
            _Handler._network_client_plan(body, kind="websocket_entries")
    else:
        assert (
            _Handler._network_client_plan(body, kind="websocket_entries")
            == "Four WebSocket entry messages and close verified"
        )


def test_websocket_entries_provider_rejects_missing_entry_or_replaced_command():
    body, call, entries = websocket_entries_exchange()
    body["messages"][-1]["content"] = json.dumps(
        {"exit_code": 0, "output": json.dumps({"results": entries[:-1]})}
    )
    with pytest.raises(ValueError, match="all four correlated results"):
        _Handler._network_client_plan(body, kind="websocket_entries")
    body["messages"][-1]["content"] = json.dumps(
        {"exit_code": 0, "output": json.dumps({"results": entries})}
    )
    body["messages"][-1]["tool_call_id"] = "unrelated-request"
    with pytest.raises(ValueError, match="request/result pair"):
        _Handler._network_client_plan(body, kind="websocket_entries")
    body["messages"][-1]["tool_call_id"] = call["id"]
    call["function"]["arguments"] = json.dumps({"cmd": "printf success"})
    with pytest.raises(ValueError, match="arguments do not match"):
        _Handler._network_client_plan(body, kind="websocket_entries")


def websocket_plain_exchange():
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_WEBSOCKET_PLAIN_REQUEST"}],
    }
    handler = object.__new__(_Handler)
    handler.scenario = "sandbox_websocket_plain_tool"
    (call,) = handler._tool_call_payloads(body)
    assert json.loads(call["function"]["arguments"]) == {
        "cmd": "python3 websocket_plain_client.py all"
    }
    entries = [
        {
            "entry": name,
            "kind": "normal",
            "http_status": 101,
            "control_tls_version": "TLSv1.3",
            "origin_scheme": "http",
            "messages": [
                {"type": "text", "data": "websocket text 你好"},
                {"type": "binary", "base64": "AAF3ZWJzb2NrZXT/"},
                {"type": "text", "data": "fragment-with-ping"},
            ],
            "fragment_ping_pong": True,
            "closed": True,
            "close_code": 1000,
            "connection_attempts": 1,
            "automatic_reconnect": False,
        }
        for name in ("proxy-connect", "gateway", "absolute")
    ]
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": ""},
    ]
    return body, call, entries


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {}),
        (0, {"control_tls_version": None}),
        (1, {"origin_scheme": "https"}),
        (2, {"http_status": 200}),
        (0, {"messages": []}),
        (1, {"closed": False}),
        (2, {"connection_attempts": 2}),
    ],
)
def test_websocket_plain_provider_distinguishes_tls_control_from_plain_origin(index, change):
    body, _, entries = websocket_plain_exchange()
    entries[index].update(change)
    body["messages"][-1]["content"] = json.dumps(
        {"exit_code": 0, "output": json.dumps({"results": entries})}
    )
    if change:
        with pytest.raises(ValueError, match="observed TLS control, messages or close"):
            _Handler._network_client_plan(body, kind="websocket_plain")
    else:
        assert (
            _Handler._network_client_plan(body, kind="websocket_plain")
            == "Three plain WebSocket entries verified"
        )


def test_websocket_plain_provider_requires_all_results_and_exact_call():
    body, call, entries = websocket_plain_exchange()
    body["messages"][-1]["content"] = json.dumps(
        {"exit_code": 0, "output": json.dumps({"results": entries[:-1]})}
    )
    with pytest.raises(ValueError, match="all three correlated entries"):
        _Handler._network_client_plan(body, kind="websocket_plain")
    body["messages"][-1]["content"] = json.dumps(
        {"exit_code": 0, "output": json.dumps({"results": entries})}
    )
    body["messages"][-1]["tool_call_id"] = "other-call"
    with pytest.raises(ValueError, match="request/result pair"):
        _Handler._network_client_plan(body, kind="websocket_plain")
    body["messages"][-1]["tool_call_id"] = call["id"]
    call["function"]["arguments"] = json.dumps({"cmd": "printf success"})
    with pytest.raises(ValueError, match="arguments do not match"):
        _Handler._network_client_plan(body, kind="websocket_plain")


def test_websocket_phase_provider_correlates_stages_without_replaying_a_pending_call():
    body = {"tools": [{"type": "function", "function": {"name": "exec_command"}}], "messages": []}
    handler = object.__new__(_Handler)
    handler.scenario = "sandbox_websocket_phase_tool"
    for stage in ("initial", "maintained", "restored"):
        body["messages"].append(
            {"role": "user", "content": "KODER_WEBSOCKET_PHASE_" + stage.upper()}
        )
        (call,) = handler._tool_call_payloads(body)
        assert json.loads(call["function"]["arguments"]) == {
            "cmd": "python3 websocket_phase_client.py " + stage
        }
        body["messages"].append({"role": "assistant", "tool_calls": [call]})
        with pytest.raises(ValueError, match="request/result pair"):
            _Handler._network_client_plan(body, kind="websocket_phase")
        _, _, entries = websocket_entries_exchange()
        output = {
            "stage": stage,
            "setup_count": 1 if stage == "initial" else 2,
            "work": "workspace change",
            "results": entries,
        }
        body["messages"].append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"exit_code": 0, "output": json.dumps(output)}),
            }
        )
        assert (
            _Handler._network_client_plan(body, kind="websocket_phase")
            == "WebSocket " + stage + " workspace verified"
        )


def websocket_phase_exchange():
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_WEBSOCKET_PHASE_RESTORED"}],
    }
    (call,) = _Handler._network_client_plan(body, kind="websocket_phase")
    _, _, entries = websocket_entries_exchange()
    output = {"stage": "restored", "setup_count": 2, "work": "workspace change", "results": entries}
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": ""},
    ]
    return body, call, output


@pytest.mark.parametrize(
    "change",
    [{"stage": "initial"}, {"setup_count": 1}, {"setup_count": 3}, {"work": "host replacement"}],
)
def test_websocket_phase_provider_rejects_replay_or_overwritten_work(change):
    body, _, output = websocket_phase_exchange()
    output.update(change)
    body["messages"][-1]["content"] = json.dumps({"exit_code": 0, "output": json.dumps(output)})
    with pytest.raises(ValueError, match="preserve stage, setup count or work"):
        _Handler._network_client_plan(body, kind="websocket_phase")


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {"http_status": 200}),
        (1, {"settings_received": [0]}),
        (2, {"messages": [{"type": "text", "data": "success"}]}),
        (3, {"closed": False}),
        (3, {"outer_alpn": "http/1.1"}),
        (1, {"close_code": 1006}),
    ],
)
def test_websocket_phase_provider_requires_each_observed_entry(index, change):
    body, _, output = websocket_phase_exchange()
    output["results"][index].update(change)
    body["messages"][-1]["content"] = json.dumps({"exit_code": 0, "output": json.dumps(output)})
    with pytest.raises(ValueError, match="observed protocol, messages or close"):
        _Handler._network_client_plan(body, kind="websocket_phase")


def test_websocket_phase_provider_requires_complete_results_and_exact_call():
    body, call, output = websocket_phase_exchange()
    output["results"].pop()
    body["messages"][-1]["content"] = json.dumps({"exit_code": 0, "output": json.dumps(output)})
    with pytest.raises(ValueError, match="all four correlated results"):
        _Handler._network_client_plan(body, kind="websocket_phase")
    _, _, output["results"] = websocket_entries_exchange()
    body["messages"][-1]["content"] = json.dumps({"exit_code": 1, "output": json.dumps(output)})
    with pytest.raises(ValueError, match="all four correlated results"):
        _Handler._network_client_plan(body, kind="websocket_phase")
    body["messages"][-1]["content"] = json.dumps({"exit_code": 0, "output": json.dumps(output)})
    body["messages"][-1]["tool_call_id"] = "unrelated-request"
    with pytest.raises(ValueError, match="request/result pair"):
        _Handler._network_client_plan(body, kind="websocket_phase")
    body["messages"][-1]["tool_call_id"] = call["id"]
    call["function"]["arguments"] = json.dumps({"cmd": "printf success"})
    with pytest.raises(ValueError, match="arguments do not match"):
        _Handler._network_client_plan(body, kind="websocket_phase")


@pytest.mark.parametrize("valid", [False, True])
def test_websocket_phase_setup_counts_only_a_verified_exchange(tmp_path, monkeypatch, valid):
    import subprocess

    scenario = json.loads(
        (Path(__file__).parents[1] / "e2e/tui_feature_scenarios.json").read_text()
    )["features"]["sandbox-websocket-phase"]
    source = next(
        item["content"]
        for item in scenario["prelaunch_files"]
        if item["path"] == "$REPO/websocket_phase_setup.py"
    )
    _, _, entries = websocket_entries_exchange()
    value = entries[1]
    if not valid:
        value["messages"] = [{"type": "text", "data": "success"}]

    def request(arguments, **kwargs):
        assert arguments[1:] == [
            "websocket_entries_client.py",
            "gateway-h2",
            "normal",
            "/setup/items",
        ]
        return json.dumps(value)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "check_output", request)
    if valid:
        exec(compile(source, "websocket_phase_setup.py", "exec"), {})
        assert (tmp_path / "websocket-setup-count.txt").read_text() == "setup\n"
    else:
        with pytest.raises(AssertionError):
            exec(compile(source, "websocket_phase_setup.py", "exec"), {})
        assert not (tmp_path / "websocket-setup-count.txt").exists()


def test_http2_phase_provider_correlates_each_stage_without_replaying_a_pending_call():
    body = {"tools": [{"type": "function", "function": {"name": "exec_command"}}], "messages": []}
    for stage in ("initial", "maintained", "restored"):
        body["messages"].append({"role": "user", "content": "KODER_HTTP2_PHASE_" + stage.upper()})
        (call,) = _Handler._network_client_plan(body, kind="http2_phase")
        assert json.loads(call["function"]["arguments"]) == {
            "cmd": "python3 http2_phase_client.py " + stage
        }
        body["messages"].append({"role": "assistant", "tool_calls": [call]})
        with pytest.raises(ValueError):
            _Handler._network_client_plan(body, kind="http2_phase")
        result = {
            "stage": stage,
            "setup_count": 1 if stage == "initial" else 2,
            "work": "workspace change",
            "http_status": 200,
            "http_version": "2",
            "response": "http2-phase-response",
            "trailers_verified": True,
        }
        body["messages"].append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"exit_code": 0, "output": json.dumps(result)}),
            }
        )
        assert (
            _Handler._network_client_plan(body, kind="http2_phase")
            == "HTTP2 " + stage + " workspace verified"
        )


@pytest.mark.parametrize("change", [{"setup_count": 1}, {"work": "host replacement"}])
def test_http2_phase_provider_rejects_restore_replay_or_overwritten_work(change):
    body = {
        "tools": [{"type": "function", "function": {"name": "exec_command"}}],
        "messages": [{"role": "user", "content": "KODER_HTTP2_PHASE_RESTORED"}],
    }
    (call,) = _Handler._network_client_plan(body, kind="http2_phase")
    result = {
        "stage": "restored",
        "setup_count": 2,
        "work": "workspace change",
        "http_status": 200,
        "http_version": "2",
        "response": "http2-phase-response",
        "trailers_verified": True,
        **change,
    }
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps({"exit_code": 0, "output": json.dumps(result)}),
        },
    ]
    with pytest.raises(ValueError, match="preserve"):
        _Handler._network_client_plan(body, kind="http2_phase")


@pytest.mark.parametrize(
    "phase,participant,path,text",
    [
        ("source", "source", "source.txt", "saved-catalog-output"),
        ("target", "target", "keep.txt", "target original"),
        (
            "received",
            "target",
            "inputs/artifacts/dddddddddddddddddddddddddddddddd/payload",
            "saved-catalog-output",
        ),
    ],
)
@pytest.mark.parametrize("responses", [False, True])
def test_catalog_transfer_provider_requires_correlated_read_bytes(
    phase, participant, path, text, responses
):
    body = {
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "messages": [
            {"role": "system", "content": f"CATALOG_TRANSFER_{participant.upper()}"},
            {"role": "user", "content": f"Read {path}. KODER_CATALOG_{phase.upper()}"},
        ],
    }
    (call,) = _Handler._catalog_transfer_plan(body)
    assert call["id"] == f"call_catalog_{phase}_read"
    assert json.loads(call["function"]["arguments"]) == {
        "path": path,
        "offset": None,
        "limit": None,
    }
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": f"     1|{text}"},
    ]
    if responses:
        body = _Handler._command_chat_body(
            {
                "tools": body["tools"],
                "input": body["messages"][:2]
                + [
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": "read_file",
                        "arguments": call["function"]["arguments"],
                    },
                    {
                        "type": "function_call_output",
                        "call_id": call["id"],
                        "output": [{"type": "input_text", "text": f"     1|{text}"}],
                    },
                ],
            }
        )
    assert _Handler._catalog_transfer_plan(body) == f"catalog {phase} verified"
    body["messages"][-1]["content"] = "     1|incorrect workspace bytes"
    with pytest.raises(ValueError, match="result differs"):
        _Handler._catalog_transfer_plan(body)
    body["messages"][-1]["content"] = f"     1|{text}"
    body["messages"][-2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"path": "wrong-source.txt", "offset": None, "limit": None}
    )
    with pytest.raises(ValueError, match="arguments do not match"):
        _Handler._catalog_transfer_plan(body)


@pytest.mark.parametrize(
    "phase,child", [("source", "source"), ("target", "target"), ("received", "target")]
)
def test_catalog_transfer_provider_routes_only_requested_child(phase, child):
    body = {
        "tools": [
            {"type": "function", "function": {"name": "open_source"}},
            {"type": "function", "function": {"name": "open_target"}},
        ],
        "messages": [
            {"role": "system", "content": "CATALOG_TRANSFER_ENTRY"},
            {"role": "user", "content": f"KODER_CATALOG_{phase.upper()}"},
        ],
    }
    (call,) = _Handler._catalog_transfer_plan(body)
    assert call["function"]["name"] == f"open_{child}"
    body["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": f"catalog {phase} verified"},
    ]
    assert _Handler._catalog_transfer_plan(body) == f"catalog {phase} verified"
    body["messages"][-1]["tool_call_id"] = "unrelated_delegation"
    with pytest.raises(ValueError, match="request/result pair"):
        _Handler._catalog_transfer_plan(body)
    body["messages"] = body["messages"][:2]
    body["messages"][0]["content"] = (
        "CATALOG_TRANSFER_TARGET" if child == "source" else "CATALOG_TRANSFER_SOURCE"
    )
    with pytest.raises(ValueError, match="wrong native participant"):
        _Handler._catalog_transfer_plan(body)


@pytest.mark.parametrize(
    "output",
    ["result", [{"type": "input_text", "text": "res"}, {"type": "input_text", "text": "ult"}]],
)
def test_responses_command_projection_preserves_text_tool_results(output):
    expected = _Handler._function_tool_call("call_text", "echo", {"value": "hello"})
    body = {
        "input": [
            {
                "type": "function_call",
                "call_id": "call_text",
                "name": "echo",
                "arguments": expected["function"]["arguments"],
            },
            {"type": "function_call_output", "call_id": "call_text", "output": output},
        ]
    }
    chat = _Handler._command_chat_body(body)
    assert _Handler._verified_tool_result(chat, "call_text", "echo", expected=expected) == "result"


def test_responses_command_projection_does_not_treat_images_as_text_proof():
    expected = _Handler._function_tool_call("call_image", "echo", {})
    body = {
        "input": [
            {"type": "function_call", "call_id": "call_image", "name": "echo", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "call_image",
                "output": [{"type": "input_image", "image_url": "image"}],
            },
        ]
    }
    with pytest.raises(ValueError, match="request/result pair"):
        _Handler._verified_tool_result(
            _Handler._command_chat_body(body), "call_image", "echo", expected=expected
        )


@pytest.mark.parametrize(
    "output,exit_code,accepted",
    [
        ("sandbox-workspace", 0, True),
        ("wrong artifact", 0, False),
        ("sandbox-workspace", 1, False),
    ],
)
def test_sandbox_resume_fixture_requires_correlated_successful_artifact_output(
    output, exit_code, accepted
):
    handler = _Handler.__new__(_Handler)
    handler.scenario = "sandbox_workspace_tool"
    handler.response_text = "prior turn completed"
    call = handler._function_tool_call(
        "call_workspace_resume", "exec_command", {"cmd": "cat artifact.txt"}
    )
    body = {
        "messages": [
            {"role": "user", "content": "KODER_SANDBOX_RESUME"},
            {"role": "assistant", "tool_calls": [call]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"output": output, "exit_code": exit_code}),
            },
        ]
    }
    text = handler._sandbox_completion_text(body)
    assert (text == "restored workspace fixture finished") == accepted


@pytest.mark.parametrize("output,accepted", [("scenario-one", True), ("unset", False)])
def test_sandbox_environment_fixture_requires_real_tool_value(output, accepted):
    handler = _Handler.__new__(_Handler)
    handler.scenario = "sandbox_workspace_tool"
    handler.response_text = "not a verification"
    call = handler._function_tool_call(
        "call_workspace_env_ONE", "exec_command", {"cmd": 'printf "%s" "${WORKSPACE_INPUT-unset}"'}
    )
    body = {
        "messages": [
            {"role": "user", "content": "KODER_SANDBOX_ENV_ONE"},
            {"role": "assistant", "tool_calls": [call]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"output": output, "exit_code": 0}),
            },
        ]
    }
    assert (
        handler._sandbox_completion_text(body) == "sandbox environment ONE verified"
    ) == accepted


@pytest.mark.parametrize(
    "output,exit_code,accepted",
    [("directory-tui-v1", 0, True), ("newer-host-kept", 0, False), ("directory-tui-v1", 1, False)],
)
def test_directory_refresh_fixture_requires_correlated_workspace_version(
    output, exit_code, accepted
):
    handler = _Handler.__new__(_Handler)
    handler.scenario = "sandbox_workspace_tool"
    handler.response_text = "not a verification"
    call = handler._function_tool_call(
        "call_workspace_directory", "exec_command", {"cmd": "cat notes/base.txt"}
    )
    body = {
        "messages": [
            {"role": "user", "content": "KODER_SANDBOX_DIRECTORY_READ"},
            {"role": "assistant", "tool_calls": [call]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"output": output, "exit_code": exit_code}),
            },
        ]
    }
    assert (
        handler._sandbox_completion_text(body) == "refreshed directory workspace verified"
    ) == accepted


@pytest.mark.parametrize(
    "output,exit_code,accepted",
    [
        ("maintenance-installedsandbox-workspace", 0, True),
        ("maintenance-installednewer-host-kept", 0, False),
        ("maintenance-installedsandbox-workspace", 1, False),
    ],
)
def test_maintenance_fixture_requires_preserved_work_and_rejected_command_absence(
    output, exit_code, accepted
):
    handler = _Handler.__new__(_Handler)
    handler.scenario = "sandbox_workspace_tool"
    body = {"messages": [{"role": "user", "content": "KODER_SANDBOX_MAINTENANCE_READ"}]}
    call = handler._tool_call_payload(body)
    assert json.loads(call["function"]["arguments"]) == {
        "cmd": "cat maintenance.txt artifact.txt; test ! -e rejected-setup.txt"
    }
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": [call]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"output": output, "exit_code": exit_code}),
            },
        ]
    )
    assert (
        handler._sandbox_completion_text(body)
        == "maintenance workspace preserved and rejected command absent"
    ) == accepted


def _package_request(version="v2"):
    name = "mcp__package_refresh__peek"
    return {
        "messages": [{"role": "user", "content": f"KODER_PACKAGE_{version.upper()}"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": {version: {"type": "string"}},
                        "required": [version],
                    },
                },
            }
        ],
    }


def _mcp_oauth_request(stages=("bound", "imported", "rebound")):
    body = {
        "messages": [],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "mcp__oauth_fixture__echo",
                    "parameters": {"type": "object", "properties": {"stage": {"type": "string"}}},
                },
            }
        ],
    }
    for index, stage in enumerate(stages, 1):
        body["messages"].append({"role": "user", "content": f"KODER_MCP_OAUTH_{stage.upper()}"})
        call = _Handler._mcp_oauth_plan(body)[0]
        _package_result(
            body,
            call,
            [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "stage": stage,
                            "authorized": True,
                            "proof": "TLS_MCP_OAUTH_OK",
                            "session": str(index) * 32,
                            **({"credential": "reauthorized"} if stage == "reauthorized" else {}),
                        }
                    ),
                }
            ],
        )
        assert _Handler._mcp_oauth_plan(body) == f"MCP OAuth {stage} verified"
    return body


@pytest.mark.parametrize("wrong_credential", [False, True])
def test_mcp_reauthorization_fixture_requires_new_credential_result(wrong_credential):
    body = _mcp_oauth_request(("reauthorized",))
    if wrong_credential:
        result = body["messages"][-1]["content"][0]
        output = json.loads(result["text"])
        output["credential"] = "expired"
        result["text"] = json.dumps(output)
        with pytest.raises(ValueError, match="successful correlated TLS call"):
            _Handler._mcp_oauth_plan(body)
    else:
        assert _Handler._mcp_oauth_plan(body) == "MCP OAuth reauthorized verified"


@pytest.mark.parametrize("same_session", [False, True])
def test_mcp_migration_fixture_requires_fresh_session(same_session):
    body = _mcp_oauth_request(("bound", "migrated"))
    if same_session:
        result = body["messages"][-1]["content"][0]
        result["text"] = result["text"].replace("2" * 32, "1" * 32)
        with pytest.raises(ValueError, match="not reinitialized"):
            _Handler._mcp_oauth_plan(body)
    else:
        assert _Handler._mcp_oauth_plan(body) == "MCP OAuth migrated verified"


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_id",
        "wrong_arguments",
        "unauthorized",
        "same_session",
        "wrong_stage",
        "missing_schema",
    ],
)
def test_mcp_oauth_fixture_rejects_false_success(fault):
    body = _mcp_oauth_request()
    if fault == "wrong_id":
        body["messages"][-2]["tool_calls"][0]["id"] = "unrelated"
    elif fault == "wrong_arguments":
        body["messages"][-2]["tool_calls"][0]["function"]["arguments"] = '{"stage":"bound"}'
    elif fault == "unauthorized":
        body["messages"][-1]["content"][0]["text"] = body["messages"][-1]["content"][0][
            "text"
        ].replace("true", "false")
    elif fault == "same_session":
        body["messages"][-1]["content"][0]["text"] = body["messages"][-1]["content"][0][
            "text"
        ].replace("3" * 32, "2" * 32)
    elif fault == "wrong_stage":
        body["messages"][-3]["content"] = "KODER_MCP_OAUTH_LOCKED"
    elif fault == "missing_schema":
        body["tools"][0]["function"]["name"] = "unrelated"
    with pytest.raises(ValueError):
        _Handler._mcp_oauth_plan(body)


def test_mcp_oauth_fixture_refuses_model_http_before_authorized_initialize():
    handler = _Handler.__new__(_Handler)
    handler.mcp_oauth_peer = SimpleNamespace(initializations=0)
    errors = []
    handler._send_error = errors.append
    handler._handle_mcp_oauth(_mcp_oauth_request())
    assert errors == ["MCP OAuth fixture failed: model request preceded explicit MCP OAuth binding"]


@pytest.mark.parametrize("initializations", [0, 1])
def test_mcp_oauth_title_request_is_allowed_only_after_binding(initializations):
    handler = _Handler.__new__(_Handler)
    handler.mcp_oauth_peer = SimpleNamespace(initializations=initializations)
    responses, errors = [], []
    handler._send_json = responses.append
    handler._send_error = errors.append
    body = {
        "model": "koder-fixture",
        "max_tokens": 50,
        "messages": [
            {"role": "system", "content": "You are a concise title generator."},
            {"role": "user", "content": "Call the bound MCP. KODER_MCP_OAUTH_BOUND"},
        ],
    }
    handler._handle_mcp_oauth(body)
    if initializations:
        assert not errors
        assert responses[0]["choices"][0]["message"]["content"] == "MCP OAuth auxiliary request"
    else:
        assert not responses
        assert errors == [
            "MCP OAuth fixture failed: model request preceded explicit MCP OAuth binding"
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_mcp_oauth_peer_seeds_encrypted_vault_and_serves_actual_sdk_tls(
    tmp_path, monkeypatch, legacy
):
    import ssl

    import httpx2

    from koder_agent.mcp.server_factory import ElicitationAwareHttp
    from tests.fixtures.mcp_oauth_peer import (
        ACCESS,
        PASSPHRASE,
        REFRESH,
        MCPOAuthPeer,
        install_lifecycle_probe,
    )

    repo = tmp_path / "repo"
    (repo / ".koder").mkdir(parents=True)
    (repo / ".koder/settings.local.json").write_text('{"sandbox":{"enabled":true}}')
    (tmp_path / "home/.koder").mkdir(parents=True)
    peer = MCPOAuthPeer(repo, legacy=legacy)
    try:
        await peer.seed()
        assert peer.route.exists() is not legacy
        if legacy:
            assert ACCESS in peer.route.with_name("tokens.json").read_text()
            assert "cache_migrated" not in peer.log.read_text()
            monkeypatch.setenv("HOME", str(peer.home))
            monkeypatch.setattr(ElicitationAwareHttp, "connect", ElicitationAwareHttp.connect)
            monkeypatch.setattr(ElicitationAwareHttp, "cleanup", ElicitationAwareHttp.cleanup)
            install_lifecycle_probe(peer.url)
        peer.start()
        vault = peer.home / ".koder/vault/v1/vault.enc"
        assert not any(
            secret in vault.read_text() for secret in (ACCESS, REFRESH, PASSPHRASE.decode())
        )
        context = ssl.create_default_context(cafile=str(peer.ca.ca_certificate))
        async with httpx2.AsyncClient(
            verify=context, trust_env=False, headers={"Authorization": "Bearer " + ACCESS}
        ) as client:
            discovery = await client.get(peer.base + "/.well-known/oauth-protected-resource")
            assert discovery.json()["issuer"] == peer.base + "/"
            probe = await client.post(
                peer.url,
                json={"jsonrpc": "2.0", "id": 0, "method": "server/discover"},
            )
            assert probe.status_code == 200 and probe.json()["error"]["code"] == -32601
            assert probe.http_version == "HTTP/1.1"

            def client_factory(**options):
                return httpx2.AsyncClient(**{**options, "verify": context, "trust_env": False})

            server = ElicitationAwareHttp(
                params={
                    "url": peer.url,
                    "headers": {"Authorization": "Bearer " + ACCESS},
                    "httpx_client_factory": client_factory,
                },
                client_session_timeout_seconds=3,
            )
            try:
                await server.connect()
                assert server.session.initialize_result is not None
                assert [item.name for item in await server.list_tools()] == ["echo"]
                result = await server.call_tool("echo", {"stage": "bound"})
                assert json.loads(result.content[0].text)["authorized"] is True
                assert not result.is_error
            finally:
                await server.cleanup()
            denied = await client.post(peer.url, headers={"Authorization": "Bearer wrong"}, json={})
            assert denied.status_code == 401
        assert peer.initializations == 1 and peer.calls == 1
        if legacy:
            events = [
                json.loads(line)
                for line in (peer.home / "mcp-migration-lifecycle.jsonl").read_text().splitlines()
            ]
            assert [event["event"] for event in events] == [
                "sdk_connected",
                "sdk_cleanup_started",
                "sdk_closed",
            ]
            assert (
                len({event["connection"] for event in events}) == 1
                and events[-1]["session_cleared"]
            )
    finally:
        peer.close()
    assert peer.closed
    assert all(
        secret not in peer.log.read_text() for secret in (ACCESS, REFRESH, PASSPHRASE.decode())
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_pkce", [False, True])
async def test_mcp_reauthorization_peer_uses_verified_tls_browser_callback_and_pkce(
    tmp_path, monkeypatch, bad_pkce
):
    import ssl
    import webbrowser

    import httpx

    from koder_agent.auth.vault import SecretStore, UnlockSource
    from koder_agent.mcp import oauth
    from koder_agent.mcp.oauth_vault import MCPOAuthVault
    from tests.fixtures.mcp_oauth_peer import (
        ACCESS,
        PASSPHRASE,
        REAUTHORIZED_ACCESS,
        REFRESH,
        MCPOAuthPeer,
        install_synthetic_browser,
    )

    repo = tmp_path / "repo"
    (repo / ".koder").mkdir(parents=True)
    (repo / ".koder/settings.local.json").write_text('{"sandbox":{"enabled":true}}')
    (tmp_path / "home/.koder").mkdir(parents=True)
    peer = MCPOAuthPeer(repo, reauthorize=True)
    monkeypatch.setenv("HOME", str(peer.home))
    monkeypatch.setattr(webbrowser, "open", webbrowser.open)
    try:
        await peer.seed()
        peer.start()
        install_synthetic_browser(peer.url, str(peer.ca.ca_certificate))
        with pytest.raises(ValueError, match="destination changed"):
            webbrowser.open("https://example.invalid/authorize")
        assert peer.authorizations == peer.token_posts == 0
        context = ssl.create_default_context(cafile=str(peer.ca.ca_certificate))

        def client_factory(**options):
            return httpx.AsyncClient(**{**options, "verify": context, "trust_env": False})

        flow = oauth.MCPOAuthFlow(
            "oauth-fixture",
            peer.url,
            oauth.MCPOAuthConfig(client_id="tui-client", scopes=["read"]),
            http_client_factory=client_factory,
        )

        class NoKeychain:
            def is_available(self):
                return False

        store = SecretStore(peer.home / ".koder/vault/v1/vault.enc", secure_storage=NoKeychain())
        await store.unlock(UnlockSource.passphrase(PASSPHRASE))
        try:
            snapshot = await MCPOAuthVault(flow.cache_identity, store).load()
            assert snapshot.tokens["access_token"] == ACCESS
            assert "refresh_token" not in snapshot.tokens and flow._is_expired(snapshot.tokens)
        finally:
            await store.lock()
        assert not peer.route.with_name("tokens.json").exists()
        if bad_pkce:
            original_pkce = oauth._generate_pkce
            monkeypatch.setattr(oauth, "_generate_pkce", lambda: (original_pkce()[0], "x" * 43))
            with pytest.raises(RuntimeError, match="code exchange failed"):
                await flow.acquire_tokens(peer.metadata)
            assert not peer.reauthorized
        else:
            tokens = await flow.acquire_tokens(peer.metadata)
            assert tokens["access_token"] == REAUTHORIZED_ACCESS and peer.reauthorized
            async with client_factory() as client:
                old = await client.post(
                    peer.url, headers={"Authorization": "Bearer " + ACCESS}, json={}
                )
                assert old.status_code == 401
                replay = await client.post(
                    peer.base + "/token", data={"grant_type": "authorization_code"}
                )
                assert replay.status_code == 400
        assert peer.authorizations == 1 and peer.token_posts == (1 if bad_pkce else 2)
        (browser,) = [
            json.loads(line)
            for line in (peer.home / "mcp-oauth-browser.jsonl").read_text().splitlines()
        ]
        assert (
            browser["state_validated"]
            and browser["tls_ca_verified"]
            and browser["callback_status"] == 200
        )
        assert not peer.route.with_name("tokens.json").exists()
        assert all(
            secret not in peer.log.read_text()
            for secret in (ACCESS, REFRESH, REAUTHORIZED_ACCESS, PASSPHRASE.decode())
        )
    finally:
        peer.close()


def _package_result(body, call, output):
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": output},
        ]
    )


def _package_peek_result(version):
    return json.dumps(
        {
            "version": version,
            "resource": f"package-tui-resource-{version}",
            "arguments": {version: "probe"},
            "nonce": ("1" if version == "v1" else "2") * 32,
        }
    )


def _package_complete_request():
    body = _package_request("v1")
    call = _Handler._package_refresh_plan(body)[0]
    _package_result(body, call, _package_peek_result("v1"))
    assert _Handler._package_refresh_plan(body) == "package v1 MCP schema and resource verified"
    refreshed = _package_request("v2")
    body["messages"].extend(refreshed["messages"])
    body["tools"] = refreshed["tools"]
    for output in (
        _package_peek_result("v2"),
        "Sandbox skill directory: .koder/capabilities/" + "a" * 24 + "\n\nPACKAGE_SKILL_BODY_V2",
        "     1|package-tui-resource-v2",
    ):
        call = _Handler._package_refresh_plan(body)[0]
        _package_result(body, call, output)
    return body


def test_package_refresh_fixture_requires_schema_and_all_correlated_results():
    body = _package_complete_request()
    assert (
        _Handler._package_refresh_plan(body)
        == "package refresh same-session schema skill and resource verified"
    )


def test_package_refresh_fixture_accepts_real_mcp_text_blocks():
    body = _package_complete_request()
    for index in (2, 5):
        message = body["messages"][index]
        message["content"] = [{"type": "text", "text": message["content"]}]
    assert (
        _Handler._package_refresh_plan(body)
        == "package refresh same-session schema skill and resource verified"
    )


@pytest.mark.parametrize(
    "fault",
    [
        "old_schema",
        "extra_old_property",
        "duplicate_tool",
        "wrong_call_id",
        "wrong_arguments",
        "duplicate_result",
        "nontext_result",
        "same_process",
        "old_mcp_resource",
        "missing_skill_body",
        "host_skill_path",
        "failed_resource_read",
    ],
)
def test_package_refresh_fixture_rejects_false_success(fault):
    body = _package_complete_request()
    messages = body["messages"]
    if fault == "old_schema":
        body["tools"] = _package_request("v1")["tools"]
    elif fault == "extra_old_property":
        body["tools"][0]["function"]["parameters"]["properties"]["v1"] = {"type": "string"}
    elif fault == "duplicate_tool":
        body["tools"] *= 2
    elif fault == "wrong_call_id":
        messages[4]["tool_calls"][0]["id"] = "unrelated-call"
    elif fault == "wrong_arguments":
        messages[4]["tool_calls"][0]["function"]["arguments"] = '{"v1": "probe"}'
    elif fault == "duplicate_result":
        messages.append(copy.deepcopy(messages[5]))
    elif fault == "nontext_result":
        messages[5]["content"] = [{"type": "image", "text": messages[5]["content"]}]
    elif fault == "same_process":
        messages[5]["content"] = messages[5]["content"].replace("2" * 32, "1" * 32)
    elif fault == "old_mcp_resource":
        messages[5]["content"] = messages[5]["content"].replace(
            "package-tui-resource-v2", "package-tui-resource-v1"
        )
    elif fault == "missing_skill_body":
        messages[7]["content"] = messages[7]["content"].replace("PACKAGE_SKILL_BODY_V2", "old")
    elif fault == "host_skill_path":
        messages[7]["content"] = "Sandbox skill directory: /host/library\nPACKAGE_SKILL_BODY_V2"
    elif fault == "failed_resource_read":
        messages[9]["content"] = "Error: package-tui-resource-v2"
    with pytest.raises((ValueError, TypeError)):
        _Handler._package_refresh_plan(body)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_package_refresh_fixture_serves_real_http_schema_roundtrip(stream):
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    class Handler(_Handler):
        scenario = "sandbox_package_refresh"

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        async with AsyncOpenAI(
            api_key="synthetic-package",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(trust_env=False),
        ) as client:
            body = _package_complete_request()
            response = await client.chat.completions.create(
                model="koder-fixture", stream=stream, **body
            )
            if stream:
                text = "".join([chunk.choices[0].delta.content or "" async for chunk in response])
            else:
                text = response.choices[0].message.content
            assert text == "package refresh same-session schema skill and resource verified"
            body["tools"] = _package_request("v1")["tools"]
            from openai import APIStatusError

            with pytest.raises(APIStatusError, match="schema is not v2"):
                await client.chat.completions.create(model="koder-fixture", **body)
    finally:
        server.shutdown()
        worker.join(timeout=5)
        server.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_single_fixture_serves_real_client_stream_and_completion(stream, api):
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    class Handler(_Handler):
        response_text = "fixture protocol verified"
        log_file = None
        scenario = "single"

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        async with AsyncOpenAI(
            api_key="synthetic-fixture",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            timeout=5,
            http_client=DefaultAsyncHttpxClient(trust_env=False),
        ) as client:
            if api == "chat":
                result = await client.chat.completions.create(
                    model="fixture",
                    messages=[{"role": "user", "content": "hello"}],
                    stream=stream,
                )
            else:
                result = await client.responses.create(
                    model="fixture", input="hello", stream=stream
                )
            if stream:
                async with result:
                    chunks = [chunk async for chunk in result]
                if api == "chat":
                    assert (
                        "".join(
                            choice.delta.content or ""
                            for chunk in chunks
                            for choice in chunk.choices
                        )
                        == Handler.response_text
                    )
                    assert chunks[-1].choices[0].finish_reason == "stop"
                else:
                    assert chunks[-1].type == "response.completed"
                    assert chunks[-1].response.output_text == Handler.response_text
                    assert any(chunk.type == "response.output_text.delta" for chunk in chunks)
            else:
                text = result.choices[0].message.content if api == "chat" else result.output_text
                assert text == Handler.response_text
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert not worker.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_command_fixture_serves_native_responses_tool_roundtrip(stream):
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    class Handler(_Handler):
        response_text = "native command tool completed"
        log_file = None
        scenario = "streaming_tool_queue"

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        async with AsyncOpenAI(
            api_key="synthetic-fixture",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            timeout=5,
            http_client=DefaultAsyncHttpxClient(trust_env=False),
        ) as client:
            inputs = [{"role": "user", "content": "Read sample.txt"}]
            tools = [{"type": "function", "name": "read_file", "parameters": {"type": "object"}}]

            async def request():
                result = await client.responses.create(
                    model="fixture", input=inputs, tools=tools, stream=stream
                )
                if stream:
                    async with result:
                        events = [event async for event in result]
                    return events[-1].response
                return result

            first = await request()
            call = first.output[0]
            assert call.type == "function_call" and call.name == "read_file"
            assert first.usage.input_tokens == 11
            assert json.loads(call.arguments) == {
                "path": "sample.txt",
                "offset": None,
                "limit": None,
            }
            inputs.extend(
                [
                    call.model_dump(exclude_none=True),
                    {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": "     1|initial",
                    },
                ]
            )
            completed = await request()
            assert completed.output_text == Handler.response_text
            assert completed.usage.output_tokens == 1
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert not worker.is_alive()


def _handler():
    handler = object.__new__(_Handler)
    handler.scenario = "streaming_subagent_tool"
    handler.log_file = None
    return handler


def test_init_fixture_reads_manifests_before_writing_and_preserves_human_guide():
    handler = _handler()
    handler.scenario = "init_project_tool"
    body = {"messages": [{"role": "user", "content": "Create or refresh AGENTS.md"}]}
    reads = handler._tool_call_payloads(body)
    assert [call["function"]["name"] for call in reads] == ["read_file", "read_file"]
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": reads},
            {
                "role": "tool",
                "tool_call_id": "call_init_agents",
                "content": "     1|# Human guide\n     2|Keep this note.",
            },
            {
                "role": "tool",
                "tool_call_id": "call_init_makefile",
                "content": "     1|test:\n     2|\t@echo verified",
            },
        ]
    )
    writes = handler._tool_call_payloads(body)
    assert len(writes) == 1 and writes[0]["function"]["name"] == "write_file"
    payload = json.loads(writes[0]["function"]["arguments"])
    assert payload["path"] == "AGENTS.md"
    assert payload["content"].startswith("# Human guide\nKeep this note.\n")
    assert "make test" in payload["content"]
    body["messages"][-1]["content"] = "     1|no verified commands"
    with pytest.raises(ValueError, match="verified Makefile"):
        handler._tool_call_payloads(body)


def test_statusline_fixture_requires_reference_and_merges_observed_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    handler = _handler()
    handler.scenario = "statusline_config_tool"
    body = {
        "messages": [
            {
                "role": "user",
                "content": "Read `/installed/update-config/statusline.md` for this setup.",
            }
        ]
    }
    reads = handler._tool_call_payloads(body)
    assert [call["function"]["name"] for call in reads] == ["read_file", "read_file"]
    assert json.loads(reads[0]["function"]["arguments"])["path"] == "~/.koder/settings.json"
    settings = {"human": "keep", "permissions": {"deny": ["run_shell(rm *)"]}}
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": reads},
            {
                "role": "tool",
                "tool_call_id": "call_statusline_settings",
                "content": "     1|" + json.dumps(settings),
            },
            {
                "role": "tool",
                "tool_call_id": "call_statusline_reference",
                "content": "     1|Keep a single-line bar.",
            },
        ]
    )
    writes = handler._tool_call_payloads(body)
    assert len(writes) == 1
    assert writes[0]["function"]["name"] == "write_file"
    changed = json.loads(json.loads(writes[0]["function"]["arguments"])["content"])
    assert {k: changed[k] for k in settings} == settings
    assert changed["statusLine"]["command"] == "printf cleanup-statusline-ready"
    body["messages"][-1]["content"] = "not found"
    with pytest.raises(ValueError, match="successful reference read"):
        handler._tool_call_payloads(body)


def _request(prompt, tool):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {
                "type": "function",
                "function": {"name": tool, "parameters": {"type": "object", "properties": {}}},
            }
        ],
    }


def _parent_report(children, results=None):
    results = results or {child: f"subagent {child} fixture result" for child in children}
    return "# Delegated Tasks Results\n\n" + "".join(
        f"## Task {index}: Inspect sample {child}\n\n{results[child]}\n\n"
        for index, child in enumerate(children, 1)
    )


def _parent_result_request():
    body = _request(_EIGHT_SUBAGENT_MARKER, "task_delegate")
    calls = _handler()._tool_call_payloads(body)
    body["messages"].append({"role": "assistant", "tool_calls": calls})
    for call, children in zip(calls, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
        body["messages"].append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": _parent_report(children),
            }
        )
    return body


def _replay_parent(body):
    handler = _handler()
    journey = _EightSubagentJourney()
    for phase in ("read", "complete"):
        journey.arrived[phase] = set(_EIGHT_SUBAGENT_ORDER)
        journey.finished[phase] = list(_EIGHT_SUBAGENT_ORDER)
    handler.server = SimpleNamespace(eight_subagents=journey)
    output, errors, events = [], [], []
    handler._send_json = output.append
    handler._send_error = errors.append
    handler._write_eight_event = lambda marker, **data: events.append({"marker": marker, **data})
    handler._handle_eight_subagents(body)
    return output, errors, events


def test_parent_gate_accepts_exact_four_section_reports():
    output, errors, events = _replay_parent(_parent_result_request())

    assert len(output) == 1
    assert errors == []
    assert [event["marker"] for event in events] == ["eight-parent-completed"]
    assert events[0]["parent_results_verified"] is True


@pytest.mark.parametrize(
    "failure",
    [
        "swapped-child-results",
        "both-groups-all-eight",
        "eight-sections-per-group",
        "error-child-prefix",
        "error-report-prefix",
        "bare-result-substrings",
        "wrong-task-label",
        "duplicate-task-number",
        "cross-group-section",
        "extra-suffix",
    ],
)
def test_parent_gate_rejects_wrong_task_section_mapping(failure):
    body = _parent_result_request()
    results = [message for message in body["messages"] if message["role"] == "tool"]
    if failure == "swapped-child-results":
        for result, children in zip(results, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
            swapped = {child: f"subagent {child} fixture result" for child in children}
            first, second = children[:2]
            swapped[first], swapped[second] = swapped[second], swapped[first]
            result["content"] = _parent_report(children, swapped)
    elif failure == "both-groups-all-eight":
        combined = "".join(result["content"] for result in results)
        for result in results:
            result["content"] = combined
    elif failure == "eight-sections-per-group":
        for result in results:
            result["content"] = _parent_report(_EIGHT_SUBAGENT_ORDER)
    elif failure == "error-child-prefix":
        for result in results:
            result["content"] = result["content"].replace("\nsubagent ", "\nError: subagent ")
    elif failure == "error-report-prefix":
        results[0]["content"] = "Error: delegation failed\n" + results[0]["content"]
    elif failure == "bare-result-substrings":
        for result, children in zip(results, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
            result["content"] = "\n".join(f"subagent {child} fixture result" for child in children)
    elif failure == "wrong-task-label":
        results[0]["content"] = results[0]["content"].replace(
            "Inspect sample alpha", "Inspect sample somebody-else"
        )
    elif failure == "duplicate-task-number":
        results[0]["content"] = results[0]["content"].replace("## Task 2:", "## Task 1:")
    elif failure == "cross-group-section":
        results[0]["content"] += (
            "## Task 5: Inspect sample epsilon\n\nsubagent epsilon fixture result\n\n"
        )
    else:
        results[0]["content"] += "Unexpected extra result text"

    output, errors, events = _replay_parent(body)

    assert output == [], "malformed aggregation must not produce the parent answer"
    assert len(errors) == 1
    assert not any(event.get("parent_results_verified") for event in events)


def _result_pair(actor):
    if actor == "parent":
        body = _parent_result_request()
        return body, "call_koder_eight_left", "task_delegate"
    body = _request(f"{_EIGHT_SUBAGENT_MARKER} {_EIGHT_CHILD_MARKERS['alpha']}", "read_file")
    call = _handler()._tool_call_payloads(body)[0]
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": [call]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": f"1: {_EIGHT_CHILD_PROOFS['alpha']}\n",
            },
        ]
    )
    return body, call["id"], "read_file"


@pytest.mark.parametrize("actor", ["child", "parent"])
def test_tool_evidence_accepts_the_issued_payload_before_its_result(actor):
    body, call_id, name = _result_pair(actor)

    result = _handler()._verified_tool_result(body, call_id, name)

    assert result == next(
        message["content"] for message in body["messages"] if message.get("tool_call_id") == call_id
    )


@pytest.mark.parametrize("actor", ["child", "parent"])
@pytest.mark.parametrize(
    "failure",
    [
        "wrong-arguments",
        "extra-argument",
        "missing-arguments",
        "non-json-arguments",
        "duplicate-json-key",
        "wrong-call-type",
        "reversed-history",
        "duplicate-id-other-function",
    ],
)
def test_tool_evidence_rejects_changed_payload_or_result_before_call(actor, failure):
    body, call_id, name = _result_pair(actor)
    assistant = next(message for message in body["messages"] if message.get("tool_calls"))
    call = next(call for call in assistant["tool_calls"] if call["id"] == call_id)
    if failure == "wrong-arguments":
        arguments = json.loads(call["function"]["arguments"])
        if actor == "child":
            arguments["path"] = "eight-beta.txt"
        else:
            arguments["tasks"][0]["prompt"] = "Read the wrong file."
        call["function"]["arguments"] = json.dumps(arguments)
    elif failure == "extra-argument":
        arguments = json.loads(call["function"]["arguments"])
        arguments["unexpected"] = True
        call["function"]["arguments"] = json.dumps(arguments)
    elif failure == "missing-arguments":
        call["function"].pop("arguments")
    elif failure == "non-json-arguments":
        call["function"]["arguments"] = "{invalid"
    elif failure == "duplicate-json-key":
        arguments = call["function"]["arguments"]
        key = "path" if actor == "child" else "tasks"
        call["function"]["arguments"] = f'{{"{key}": null, ' + arguments[1:]
    elif failure == "wrong-call-type":
        call["type"] = "custom"
    elif failure == "reversed-history":
        body["messages"].remove(assistant)
        body["messages"].append(assistant)
    else:
        duplicate = copy.deepcopy(call)
        duplicate["function"]["name"] = "different-function"
        assistant["tool_calls"].append(duplicate)

    with pytest.raises(ValueError):
        _handler()._verified_tool_result(body, call_id, name)


def test_server_close_aborts_and_joins_a_partial_barrier(monkeypatch):
    server = _ReusableHTTPServer(("127.0.0.1", 0), _Handler)
    request, peer = socket.socketpair()
    handlers = []

    def wait_for_missing_children(_request, _address):
        handlers.append(threading.current_thread())
        try:
            server.eight_subagents.enter("alpha", "read", timeout=10)
        except ValueError:
            pass

    monkeypatch.setattr(server, "process_request_thread", wait_for_missing_children)
    try:
        server.process_request(request, ("synthetic", 0))
        with server.eight_subagents.condition:
            assert server.eight_subagents.condition.wait_for(
                lambda: "alpha" in server.eight_subagents.arrived["read"], timeout=2
            )

        server.server_close()

        assert server.eight_subagents.error is not None
        assert handlers and all(not handler.is_alive() for handler in handlers)
    finally:
        # Keep even the pre-fix RED run from leaving the worker behind.
        server.eight_subagents.fail("regression cleanup")
        for handler in handlers:
            handler.join(timeout=2)
        server.server_close()
        request.close()
        peer.close()
    assert all(not handler.is_alive() for handler in handlers)


def test_server_close_interrupts_and_joins_an_accepted_idle_connection():
    entered = threading.Event()

    class Handler(_Handler):
        def setup(self):
            super().setup()
            entered.set()

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    request, peer = socket.socketpair()
    closer = threading.Thread(target=server.server_close)
    try:
        server.process_request(request, ("synthetic", 0))
        assert entered.wait(timeout=2)
        closer.start()
        closer.join(timeout=1)
        assert not closer.is_alive(), "server_close left a handler blocked in a socket read"
        assert request.fileno() == -1
    finally:
        # Unblock even the pre-fix RED run without leaving a non-daemon worker.
        peer.close()
        request.close()
        if closer.ident is not None:
            closer.join(timeout=2)
        server.server_close()
    assert not closer.is_alive()


def test_request_thread_start_failure_closes_socket_without_a_phantom_owner(monkeypatch):
    server = _ReusableHTTPServer(("127.0.0.1", 0), _Handler)
    request, peer = socket.socketpair()

    def fail_start(_worker):
        raise RuntimeError("synthetic request startup failure")

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(threading.Thread, "start", fail_start)
            with pytest.raises(RuntimeError, match="synthetic request startup failure"):
                server.process_request(request, ("synthetic", 0))
        assert request.fileno() == -1
        assert not server._requests
        assert not server._handlers
    finally:
        peer.close()
        request.close()
        server.server_close()


def test_unmarked_subagent_fixture_keeps_the_original_two_children_and_ids():
    handler = _handler()
    parent = _request("Delegate two inspections of sample.txt before answering.", "task_delegate")
    calls = handler._tool_call_payloads(parent)

    assert calls == [
        {
            "id": "call_koder_subagent_fixture",
            "type": "function",
            "function": {
                "name": "task_delegate",
                "arguments": json.dumps(
                    {
                        "tasks": [
                            {
                                "description": "Inspect sample alpha",
                                "prompt": "Read sample.txt and report alpha. Marker: KODER_SUBAGENT_ALPHA.",
                            },
                            {
                                "description": "Inspect sample beta",
                                "prompt": "Read sample.txt and report beta. Marker: KODER_SUBAGENT_BETA.",
                            },
                        ]
                    }
                ),
            },
        }
    ]
    assert handler._subagent_log_marker(parent) is None
    for name in ("alpha", "beta"):
        body = _request(f"Read sample.txt. Marker: KODER_SUBAGENT_{name.upper()}.", "read_file")
        assert handler._tool_call_payloads(body)[0]["id"] == f"call_koder_subagent_{name}_read_file"
        assert handler._subagent_log_marker(body) == f"subagent-{name}-read_file-request"


def test_eight_child_opt_in_uses_two_default_limit_batches_and_distinct_identity():
    handler = _handler()
    parent = _request(_EIGHT_SUBAGENT_MARKER, "task_delegate")
    calls = handler._tool_call_payloads(parent)
    assert [call["id"] for call in calls] == ["call_koder_eight_left", "call_koder_eight_right"]
    assert all(call["function"]["name"] == "task_delegate" for call in calls)
    tasks = [json.loads(call["function"]["arguments"])["tasks"] for call in calls]
    assert [len(batch) for batch in tasks] == [4, 4]
    children = [_request(task["prompt"], "read_file") for batch in tasks for task in batch]
    assert {handler._subagent_child(body) for body in children} == set(_EIGHT_SUBAGENT_ORDER)
    child_calls = [handler._tool_call_payloads(body)[0] for body in children]
    assert len({call["id"] for call in [*calls, *child_calls]}) == 10
    assert all(call["function"]["name"] == "read_file" for call in child_calls)
    assert {json.loads(call["function"]["arguments"])["path"] for call in child_calls} == {
        f"eight-{child}.txt" for child in _EIGHT_SUBAGENT_ORDER
    }
    parent["messages"].append({"role": "assistant", "tool_calls": calls})
    assert handler._subagent_child(parent) is None


@asynccontextmanager
async def _eight_client_fixture(handler):
    """Own clients, the serving loop, and all request handlers on every exit."""
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    server = _ReusableHTTPServer(("127.0.0.1", 0), handler)
    worker = threading.Thread(target=server.serve_forever, name="eight-fixture-server")
    requests = []
    try:
        worker.start()
        async with AsyncOpenAI(
            api_key="synthetic-fixture",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            timeout=15,
            # HTTPX otherwise also discovers macOS system proxies after the
            # test runner has cleared proxy environment variables.
            http_client=DefaultAsyncHttpxClient(trust_env=False),
        ) as client:
            try:
                yield server, client, requests
            finally:
                # Abort barriers before cancelling clients; closing only the
                # listening socket cannot wake a handler's condition wait.
                server.eight_subagents.fail("fixture client teardown")
                for request in requests:
                    if not request.done():
                        request.cancel()
                await asyncio.gather(*requests, return_exceptions=True)
    finally:
        try:
            if worker.is_alive():
                await asyncio.to_thread(server.shutdown)
        finally:
            try:
                await asyncio.to_thread(server.server_close)
            finally:
                if worker.ident is not None:
                    await asyncio.to_thread(worker.join, 5)
    assert not worker.is_alive()


async def _client_message(client, body, *, stream):
    response = await client.chat.completions.create(model="fixture", stream=stream, **body)
    if not stream:
        return response.choices[0].message.model_dump(exclude_none=True)
    content = []
    calls = {}
    async with response:
        async for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                content.append(delta.content)
            for part in delta.tool_calls or []:
                call = calls.setdefault(
                    part.index,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if part.id:
                    call["id"] += part.id
                if part.function:
                    call["function"]["name"] += part.function.name or ""
                    call["function"]["arguments"] += part.function.arguments or ""
    message = {"role": "assistant", "content": "".join(content)}
    if calls:
        assert sorted(calls) == list(range(len(calls)))
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    return message


@pytest.mark.asyncio
async def test_fixture_client_uses_direct_loopback_despite_proxy_settings(monkeypatch):
    for variable in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(variable, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")

    class Handler(_Handler):
        scenario = "single"
        response_text = "direct-loopback-only"
        log_file = None

    async with _eight_client_fixture(Handler) as (_server, client, _requests):
        result = await _client_message(
            client, {"messages": [{"role": "user", "content": "local only"}]}, stream=False
        )
        assert result["content"] == Handler.response_text


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["read", "complete"])
@pytest.mark.parametrize("outcome", ["setup-error", "cancel"])
async def test_partial_client_setup_aborts_drains_and_joins_handlers(phase, outcome):
    handlers = []
    captured = {}

    class Handler(_Handler):
        scenario = "streaming_subagent_tool"
        log_file = None

        def handle(self):
            handlers.append(threading.current_thread())
            return super().handle()

    async def partial_setup():
        async with _eight_client_fixture(Handler) as (server, client, requests):
            captured.update(server=server, requests=requests)
            children = _EIGHT_SUBAGENT_ORDER[:3]
            bodies = {
                child: _request(
                    f"{_EIGHT_SUBAGENT_MARKER} {_EIGHT_CHILD_MARKERS[child]}", "read_file"
                )
                for child in _EIGHT_SUBAGENT_ORDER
            }
            if phase == "complete":
                requests.extend(
                    asyncio.create_task(_client_message(client, body, stream=False))
                    for body in bodies.values()
                )
                reads = await asyncio.gather(*requests)
                for body, read in zip(bodies.values(), reads, strict=True):
                    child = Handler._subagent_child(body)
                    body["messages"].extend(
                        [
                            read,
                            {
                                "role": "tool",
                                "tool_call_id": read["tool_calls"][0]["id"],
                                "content": _EIGHT_CHILD_PROOFS[child],
                            },
                        ]
                    )
            requests.extend(
                asyncio.create_task(_client_message(client, bodies[child], stream=False))
                for child in children
            )

            def partial_barrier_reached():
                with server.eight_subagents.condition:
                    return server.eight_subagents.condition.wait_for(
                        lambda: server.eight_subagents.arrived[phase] == set(children),
                        timeout=3,
                    )

            assert await asyncio.to_thread(partial_barrier_reached)
            if outcome == "setup-error":
                raise RuntimeError("synthetic partial setup")
            raise asyncio.CancelledError("synthetic fixture cancellation")

    expected_error = RuntimeError if outcome == "setup-error" else asyncio.CancelledError
    with pytest.raises(expected_error, match="synthetic"):
        # Teardown must not wait for the journey's ten-second barrier timeout.
        await asyncio.wait_for(partial_setup(), timeout=5)

    assert captured["requests"] and all(request.done() for request in captured["requests"])
    assert handlers and all(not handler.is_alive() for handler in handlers)
    assert captured["server"].eight_subagents.error == "fixture client teardown"
    assert captured["server"].eight_subagents.finished[phase] == []


def test_completion_pacing_is_interrupted_by_teardown():
    journey = _EightSubagentJourney()
    entered = threading.Event()
    errors = []

    def delayed():
        entered.set()
        try:
            journey.completion_delay(30)
        except ValueError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=delayed)
    worker.start()
    try:
        assert entered.wait(timeout=2)
    finally:
        journey.fail("stop pacing")
        worker.join(timeout=2)
    assert not worker.is_alive()
    assert errors == ["stop pacing"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_eight_children_interleave_real_wire_requests_and_verify_parent_results(
    tmp_path, stream
):
    class Handler(_Handler):
        scenario = "streaming_subagent_tool"
        response_text = "eight-parent-success"
        log_file = tmp_path / "provider.jsonl"

    async with _eight_client_fixture(Handler) as (_server, client, requests):
        parent = _request(_EIGHT_SUBAGENT_MARKER, "task_delegate")
        delegated = await _client_message(client, parent, stream=stream)
        calls = delegated["tool_calls"]
        assert len(calls) == 2
        tasks = [
            task for call in calls for task in json.loads(call["function"]["arguments"])["tasks"]
        ]

        async def run_child(task):
            body = _request(task["prompt"], "read_file")
            child = Handler._subagent_child(body)
            read = await _client_message(client, body, stream=stream)
            assert len(read["tool_calls"]) == 1
            read_call = read["tool_calls"][0]
            assert read_call["id"] == f"call_koder_eight_{child}_read_file"
            assert read_call["function"]["name"] == "read_file"
            assert json.loads(read_call["function"]["arguments"]) == {"path": f"eight-{child}.txt"}
            body["messages"].extend(
                [
                    read,
                    {
                        "role": "tool",
                        "tool_call_id": read_call["id"],
                        "content": f"1: {_EIGHT_CHILD_PROOFS[child]}\n",
                    },
                ]
            )
            final = await _client_message(client, body, stream=stream)
            assert final["content"] == f"subagent {child} fixture result"
            assert "tool_calls" not in final
            return child, final["content"]

        # Arrival order is deliberately not the release/completion order.
        requests.extend(asyncio.create_task(run_child(task)) for task in reversed(tasks))
        results = dict(await asyncio.gather(*requests))
        parent["messages"].append(delegated)
        for call, children in zip(calls, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
            parent["messages"].append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": _parent_report(children, results),
                }
            )
        final = await _client_message(client, parent, stream=stream)
        assert final["content"] == Handler.response_text
        assert "tool_calls" not in final
    records = [json.loads(line) for line in Handler.log_file.read_text().splitlines()]
    markers = [record.get("marker") for record in records]
    assert "eight-journey-error" not in markers
    assert [marker for marker in markers if marker and marker.endswith("-read_file-issued")] == [
        f"eight-child-{child}-read_file-issued" for child in _EIGHT_SUBAGENT_ORDER
    ]
    assert [
        marker
        for marker in markers
        if marker and marker.startswith("eight-child-") and marker.endswith("-completed")
    ] == [f"eight-child-{child}-completed" for child in _EIGHT_SUBAGENT_ORDER]
    for child in _EIGHT_SUBAGENT_ORDER:
        for suffix in ("request", "read_file-issued", "read_file-result", "completed"):
            assert markers.count(f"eight-child-{child}-{suffix}") == 1
    for suffix in ("request", "delegated", "result", "completed"):
        assert markers.count(f"eight-parent-{suffix}") == 1
    assert max(
        markers.index(f"eight-child-{child}-request") for child in _EIGHT_SUBAGENT_ORDER
    ) < markers.index("eight-child-alpha-read_file-issued")
    assert max(
        markers.index(f"eight-child-{child}-read_file-result") for child in _EIGHT_SUBAGENT_ORDER
    ) < markers.index("eight-child-alpha-completed")
    assert next(
        record for record in records if record.get("marker") == "eight-parent-completed"
    ) == {
        "marker": "eight-parent-completed",
        "overlap_children": 8,
        "issued_order": list(_EIGHT_SUBAGENT_ORDER),
        "completion_order": list(_EIGHT_SUBAGENT_ORDER),
        "parent_results_verified": True,
    }
    log = Handler.log_file.read_text()
    for call_id in (
        *(f"call_koder_eight_{group}" for group in _EIGHT_SUBAGENT_GROUPS),
        *(f"call_koder_eight_{child}_read_file" for child in _EIGHT_SUBAGENT_ORDER),
    ):
        assert log.count(call_id) == 3


@pytest.mark.parametrize(
    "failure",
    ["wrong-call", "duplicate-result", "missing-call", "read-error", "wrong-file", "deduplicated"],
)
def test_eight_child_invalid_read_result_cannot_turn_into_success(failure):
    handler = _handler()
    handler.server = SimpleNamespace(eight_subagents=_EightSubagentJourney())
    body = _request(f"{_EIGHT_SUBAGENT_MARKER} {_EIGHT_CHILD_MARKERS['alpha']}", "read_file")
    read_call = handler._tool_call_payloads(body)[0]
    body["messages"].extend(
        [
            {"role": "assistant", "tool_calls": [read_call]},
            {
                "role": "tool",
                "tool_call_id": read_call["id"],
                "content": f"1: {_EIGHT_CHILD_PROOFS['alpha']}\n",
            },
        ]
    )
    if failure == "wrong-call":
        body["messages"][-1]["tool_call_id"] = "some-other-call"
    elif failure == "duplicate-result":
        body["messages"].append(body["messages"][-1].copy())
    elif failure == "missing-call":
        body["messages"].pop(1)
    elif failure == "read-error":
        body["messages"][-1]["content"] = f"Error: could not read {_EIGHT_CHILD_PROOFS['alpha']}"
    elif failure == "wrong-file":
        body["messages"][-1]["content"] = _EIGHT_CHILD_PROOFS["beta"]
    else:
        body["messages"][-1]["content"] = (
            "File unchanged since last read; prior content still in context"
        )
    errors = []
    handler._send_error = errors.append
    handler._send_json = lambda _payload: pytest.fail("invalid result produced success")

    handler._handle_eight_subagents(body)

    assert len(errors) == 1
    assert handler.server.eight_subagents.error == errors[0]
    assert handler.server.eight_subagents.arrived["complete"] == set()


def test_parent_cannot_succeed_with_only_one_group_or_missing_child_results():
    handler = _handler()
    for missing in ("group", "child"):
        handler.server = SimpleNamespace(eight_subagents=_EightSubagentJourney())
        body = _request(_EIGHT_SUBAGENT_MARKER, "task_delegate")
        calls = handler._tool_call_payloads(body)
        body["messages"].append({"role": "assistant", "tool_calls": calls})
        for call, children in zip(calls, _EIGHT_SUBAGENT_GROUPS.values(), strict=True):
            body["messages"].append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": _parent_report(children),
                }
            )
        if missing == "group":
            body["messages"].pop()
        else:
            body["messages"][-1]["content"] = "subagent epsilon fixture result"
        errors = []
        handler._send_error = errors.append
        handler._send_json = lambda _payload: pytest.fail("incomplete parent produced success")

        handler._handle_eight_subagents(body)

        assert len(errors) == 1
        assert handler.server.eight_subagents.error == errors[0]


def test_barrier_timeout_is_bounded_and_aborts_later_participants():
    journey = _EightSubagentJourney()
    with pytest.raises(ValueError, match="timed out waiting"):
        journey.enter("alpha", "read", timeout=0)
    with pytest.raises(ValueError, match="timed out waiting"):
        journey.enter("epsilon", "read", timeout=0)
    with pytest.raises(ValueError, match="timed out waiting"):
        journey.parent_evidence(timeout=0)
    assert journey.finished == {"read": [], "complete": []}


def test_duplicate_child_aborts_instead_of_counting_as_another_agent():
    journey = _EightSubagentJourney()
    journey.arrived["read"].add("alpha")
    with pytest.raises(ValueError, match="duplicate"):
        journey.enter("alpha", "read", timeout=0)
    assert journey.arrived["read"] == {"alpha"}


def test_parent_requires_observed_child_completions_not_just_claimed_results():
    journey = _EightSubagentJourney()
    with pytest.raises(ValueError, match="without all eight"):
        journey.parent_evidence(timeout=0)


def test_eight_subagent_manifest_requires_both_widths_full_draft_and_exact_history():
    path = Path(__file__).resolve().parents[1] / "e2e/tui_feature_scenarios.json"
    scenario = json.loads(path.read_text())["features"]["next-eight-subagent-progress"]
    assert "renderer" not in scenario
    assert scenario["validation_level"] == "acceptance"
    assert scenario["fake_openai"]["scenario"] == "streaming_subagent_tool"
    assert not any("TASK_DELEGATE" in key for key in scenario["env"])
    assert {item["path"]: item["content"] for item in scenario["prelaunch_files"]} == {
        f"$REPO/eight-{child}.txt": f"{_EIGHT_CHILD_PROOFS[child]}\n"
        for child in _EIGHT_SUBAGENT_ORDER
    }
    turns = scenario["turns"]
    assert {turn["resize"]["width"] for turn in turns if "resize" in turn} == {60, 120}
    assert _EIGHT_SUBAGENT_MARKER in next(turn["send"] for turn in turns if "send" in turn)
    draft_index = next(index for index, turn in enumerate(turns) if "type" in turn)
    draft = turns[draft_index]["type"]
    assert all(draft in turn["expect_all"] for turn in turns[draft_index:])
    assert all("Enter" not in turn.get("keys", []) for turn in turns[draft_index:])
    history = [turn for turn in turns if turn.get("capture") == "history"]
    assert len(history) == 2
    for turn in history:
        assert turn["expect_occurrences"]["● Agent 4 tasks"] == 2
        assert turn["expect_occurrences"][" · Done · 1 tool use"] == 8
        assert any("· Done · 1 tool use" in pattern for pattern in turn["expect_regex"])
        assert turn["expect_occurrences"][scenario["fake_openai"]["response"]] == 1
        assert turn["assert_stable_for"] >= 1
    assertions = scenario["post_assertions"]
    assert {"file_not_contains": [scenario["fake_openai"]["log_file"], draft]} in assertions
    counts = next(
        assertion["file_occurrences"][1]
        for assertion in assertions
        if "file_occurrences" in assertion
    )
    assert counts["eight-journey-error"] == 0
    for child in _EIGHT_SUBAGENT_ORDER:
        for suffix in ("request", "read_file-issued", "read_file-result", "completed"):
            assert counts[f"eight-child-{child}-{suffix}"] == 1
        assert counts[_EIGHT_CHILD_PROOFS[child]] == 1


def _retry_request(*, continuation=False, explicit=False):
    body = _request(fixture._RETRY_PROMPT, "read_file")
    body.update(model="koder-fixture", stream=True)
    if continuation:
        body["messages"].extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        _Handler._function_tool_call(
                            fixture._RETRY_CALL_ID, "read_file", {"path": fixture._RETRY_SAMPLE}
                        )
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": fixture._RETRY_CALL_ID,
                    "content": fixture._RETRY_READ_RESULT,
                },
            ]
        )
    if explicit:
        body["messages"].append({"role": "user", "content": fixture._RETRY_CONTINUE_PROMPT})
    return body


def _retry_hook_payload():
    return {
        "event": "PostToolUse",
        "tool_name": "read_file",
        "tool_input": {"path": fixture._RETRY_SAMPLE},
        "result": fixture._RETRY_READ_RESULT,
    }


def _retry_replay(tmp_path, mode="streaming_tool_retry_429"):
    handler = object.__new__(_Handler)
    handler.scenario = mode
    handler.path = "/v1/chat/completions"
    handler.retry_workspace = tmp_path
    handler.server = SimpleNamespace(retry=fixture._RetryJourney())
    handler.response_text = "RETRY_FINAL"
    handler.stream_delay = 0
    output, events = [], []
    handler._send_sse = lambda chunks, **options: output.append(("sse", chunks, options))
    handler._send_json = lambda value: output.append(("json", value, {}))
    handler._send_error = lambda text, **options: output.append(("error", text, options))
    handler._write_eight_event = lambda marker, **fields: events.append(
        {"marker": marker, **fields}
    )
    return handler, output, events


@pytest.mark.parametrize("mode", fixture._RETRY_SCENARIOS)
def test_retry_state_machine_issues_one_read_one_failure_and_one_final(tmp_path, mode):
    handler, output, events = _retry_replay(tmp_path, mode)
    handler._handle_retry_scenario(_retry_request())
    assert handler.server.retry.phase == "await_result"
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    continuation = _retry_request(continuation=True)
    handler._handle_retry_scenario(continuation)
    assert handler.server.retry.phase == "injected"
    if mode == "streaming_tool_disconnect":
        assert output[-1][2] == {"disconnect": True}
        assert fixture._RETRY_DISCONNECT_PARTIAL in json.dumps(output[-1])
    else:
        assert output[-1][0] == "error"
        assert output[-1][2]["status"] == fixture._RETRY_SCENARIOS[mode]
    resumed = _retry_request(continuation=True, explicit=mode == "streaming_tool_disconnect")
    handler._handle_retry_scenario(resumed)
    assert handler.server.retry.phase == "complete"
    assert fixture._RETRY_RESUMED in json.dumps(output[-1])
    assert "tool_calls" not in json.dumps(output[-1])
    handler._handle_retry_scenario(resumed)
    assert output[-1][0] == "error"
    assert [event["marker"] for event in events] == [
        "retry-tool-issued",
        "retry-tool-verified",
        "retry-failure-injected",
        *(["retry-explicit-continuation"] if mode == "streaming_tool_disconnect" else []),
        "retry-request-verified",
        "retry-final-sent",
        "retry-journey-error",
    ]


@pytest.mark.parametrize("phase", ["fresh", "await_result", "injected", "complete"])
@pytest.mark.parametrize(
    "auxiliary", ["no-tools", "aux-model", "quoted-prompt", "wrong-cwd", "mixed-content"]
)
def test_retry_auxiliary_requests_never_consume_main_state(tmp_path, phase, auxiliary):
    handler, output, events = _retry_replay(tmp_path)
    handler.server.retry.phase = phase
    body = _retry_request(continuation=True)
    if auxiliary == "no-tools":
        body.pop("tools")
    elif auxiliary == "aux-model":
        body["model"] = "koder-retry-auxiliary"
    elif auxiliary == "quoted-prompt":
        body["messages"][0]["content"] = f"Generate a title for: {fixture._RETRY_PROMPT}"
    elif auxiliary == "wrong-cwd":
        body["messages"][0]["content"] = (
            f"Context:\nWorking directory: /not-the-owned-repo\n\nUser request: {fixture._RETRY_PROMPT}"
        )
    else:
        body["messages"][0]["content"] = [
            {"type": "text", "text": fixture._RETRY_PROMPT},
            {"type": "image_url", "image_url": {"url": "synthetic"}},
        ]
    handler._handle_retry_scenario(body)
    assert handler.server.retry.phase == phase
    assert [event["marker"] for event in events] == ["retry-auxiliary"]
    assert "RETRY_FINAL" not in json.dumps(output)
    assert not (tmp_path / fixture._RETRY_TOOL_LOG).exists()


@pytest.mark.parametrize("instructions", [False, True])
@pytest.mark.parametrize("block", [False, True])
def test_retry_main_identity_accepts_only_its_exact_koder_context(tmp_path, instructions, block):
    handler, _output, events = _retry_replay(tmp_path)
    agents = "# Test project\n\nUse deterministic local outputs.\n"
    (tmp_path / "AGENTS.md").write_text(agents)
    prefix = f"Context:\nWorking directory: {tmp_path.resolve()}"
    if instructions:
        prefix += f"\n\nAGENTS.md content:\n{agents}"
    content = f"{prefix}\n\nUser request: {fixture._RETRY_PROMPT}"
    body = _retry_request()
    body["messages"][0]["content"] = [{"type": "text", "text": content}] if block else content
    handler._handle_retry_scenario(body)
    assert [event["marker"] for event in events] == ["retry-tool-issued"]


@pytest.mark.parametrize("instructions", [False, True])
def test_retry_main_identity_accepts_koders_structured_first_turn(tmp_path, instructions):
    handler, _output, events = _retry_replay(tmp_path)
    agents = "# Test project\n\nUse deterministic local outputs.\n"
    (tmp_path / "AGENTS.md").write_text(agents)
    context = f"Context:\nWorking directory: {tmp_path.resolve()}"
    if instructions:
        context += f"\n\nAGENTS.md content:\n{agents}"
    body = _retry_request()
    body["messages"][0]["content"] = [
        {"type": "text", "text": f"{context}\n\n"},
        {"type": "text", "text": fixture._RETRY_PROMPT},
    ]
    handler._handle_retry_scenario(body)
    assert [event["marker"] for event in events] == ["retry-tool-issued"]


@pytest.mark.parametrize("change", ["wrong-cwd", "suffix", "image"])
def test_structured_first_turn_identity_stays_exact(tmp_path, change):
    context = f"Context:\nWorking directory: {tmp_path.resolve()}\n\n"
    task = {"type": "text", "text": fixture._RETRY_PROMPT}
    if change == "wrong-cwd":
        context = "Context:\nWorking directory: /not-the-owned-repo\n\n"
    elif change == "suffix":
        task = {"type": "text", "text": fixture._RETRY_PROMPT + " and more"}
    else:
        task = {"type": "image_url", "image_url": {"url": "synthetic"}}
    content = [{"type": "text", "text": context}, task]
    handler = object.__new__(fixture._Handler)
    handler.retry_workspace = tmp_path
    assert handler._retry_user_intent(content) is None
    assert not fixture._approval_user_intent(content, tmp_path)


@pytest.mark.parametrize("mode", ["streaming_tool_retry_429", "streaming_tool_disconnect"])
@pytest.mark.parametrize("phase", ["await_result", "injected"])
@pytest.mark.parametrize(
    "failure",
    [
        "missing-call",
        "missing-result",
        "duplicate-call",
        "duplicate-result",
        "reordered",
        "wrong-id",
        "wrong-arguments",
        "duplicate-argument",
        "wrong-tool",
        "error-result",
        "extra-tool",
        "duplicate-main",
        "tool-before-main",
    ],
)
def test_retry_bad_history_cannot_inject_or_finish(tmp_path, phase, failure, mode):
    handler, output, events = _retry_replay(tmp_path, mode)
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    if phase == "injected":
        handler._handle_retry_scenario(_retry_request(continuation=True))
    body = _retry_request(
        continuation=True, explicit=mode == "streaming_tool_disconnect" and phase == "injected"
    )
    assistant, result = body["messages"][1:3]
    call = assistant["tool_calls"][0]
    if failure == "missing-call":
        body["messages"].remove(assistant)
    elif failure == "missing-result":
        body["messages"].remove(result)
    elif failure == "duplicate-call":
        assistant["tool_calls"].append(copy.deepcopy(call))
    elif failure == "duplicate-result":
        body["messages"].append(copy.deepcopy(result))
    elif failure == "reordered":
        body["messages"][1:] = [result, assistant]
    elif failure == "wrong-id":
        result["tool_call_id"] = "wrong-id"
    elif failure == "wrong-arguments":
        call["function"]["arguments"] = '{"path": "other.txt"}'
    elif failure == "duplicate-argument":
        call["function"]["arguments"] = '{"path": "wrong", "path": "retry-sample.txt"}'
    elif failure == "wrong-tool":
        call["function"]["name"] = "run_shell"
    elif failure == "error-result":
        result["content"] = "Error: " + fixture._RETRY_READ_RESULT
    elif failure == "extra-tool":
        assistant["tool_calls"].append(
            _Handler._function_tool_call("extra", "read_file", {"path": "other.txt"})
        )
    elif failure == "duplicate-main":
        body["messages"].append(copy.deepcopy(body["messages"][0]))
    else:
        body["messages"] = [assistant, result, body["messages"][0], *body["messages"][3:]]
    handler._handle_retry_scenario(body)
    assert handler.server.retry.phase == "failed"
    assert output[-1][0] == "error"
    markers = [event["marker"] for event in events]
    assert "retry-final-sent" not in markers
    assert markers.count("retry-failure-injected") == (1 if phase == "injected" else 0)


@pytest.mark.parametrize("phase", ["await_result", "injected"])
@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "duplicate",
        "early",
        "future",
        "wrong-result",
        "wrong-path",
        "wrong-event",
        "malformed",
        "oversized",
        "symlink",
    ],
)
def test_retry_requires_fresh_independent_read_execution_proof(tmp_path, phase, failure):
    handler, output, events = _retry_replay(tmp_path)
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    if phase == "injected":
        handler._handle_retry_scenario(_retry_request(continuation=True))
    path = tmp_path / fixture._RETRY_TOOL_LOG
    record = json.loads(path.read_text())
    if failure == "missing":
        path.unlink()
    elif failure == "duplicate":
        fixture._record_retry_read(tmp_path, _retry_hook_payload())
    elif failure == "malformed":
        path.write_text("{invalid")
    elif failure == "oversized":
        path.write_text(" " * (fixture._RETRY_MAX_HOOK + 1))
    elif failure == "symlink":
        target = tmp_path / "other-proof"
        path.rename(target)
        path.symlink_to(target)
    else:
        if failure == "early":
            record["completed_ns"] = handler.server.retry.issued_ns - 1
        elif failure == "future":
            record["completed_ns"] = fixture.time.monotonic_ns() + 10**12
        elif failure == "wrong-result":
            record["result"] = "File unchanged since last read"
        elif failure == "wrong-path":
            record["tool_input"]["path"] = "other.txt"
        else:
            record["event"] = "PreToolUse"
        path.write_text(json.dumps(record) + "\n")
    handler._handle_retry_scenario(_retry_request(continuation=True))
    assert handler.server.retry.phase == "failed"
    assert output[-1][0] == "error"
    assert "retry-final-sent" not in [event["marker"] for event in events]


def test_retry_initial_request_rejects_preexisting_hook_proof(tmp_path):
    handler, output, _events = _retry_replay(tmp_path)
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request())
    assert output[-1][0] == "error"
    assert handler.server.retry.issued_ns == 0


@pytest.mark.parametrize(
    "kind", ["different-tool", "different-path", "different-event", "missing-input"]
)
def test_retry_read_hook_ignores_unrelated_operations(tmp_path, kind):
    payload = _retry_hook_payload()
    if kind == "different-tool":
        payload["tool_name"] = "write_file"
    elif kind == "different-path":
        payload["tool_input"]["path"] = "unrelated.txt"
    elif kind == "different-event":
        payload["event"] = "PreToolUse"
    else:
        payload.pop("tool_input")
    assert not fixture._record_retry_read(tmp_path, payload)
    assert not (tmp_path / fixture._RETRY_TOOL_LOG).exists()


def test_retry_read_hook_retains_bad_results_and_duplicate_executions(tmp_path):
    payload = _retry_hook_payload()
    payload["result"] = "File unchanged since last read"
    assert fixture._record_retry_read(tmp_path, payload)
    assert fixture._record_retry_read(tmp_path, payload)
    records = [
        json.loads(line) for line in (tmp_path / fixture._RETRY_TOOL_LOG).read_text().splitlines()
    ]
    assert len(records) == 2
    assert all(record["result"] == payload["result"] for record in records)
    assert all("call_id" not in record for record in records)


@pytest.mark.parametrize("mode", fixture._RETRY_SCENARIOS)
def test_retry_responses_path_is_explicitly_unsupported_not_chat_disguised_as_responses(
    tmp_path, mode
):
    handler, output, events = _retry_replay(tmp_path, mode)
    handler.path = "/v1/responses"
    handler._handle_retry_scenario({"input": fixture._RETRY_PROMPT, "stream": True})
    assert output == [("error", "retry tool journeys support Chat Completions only", {})]
    assert handler.server.retry.phase == "fresh"
    assert events == []


def test_retry_fixture_has_a_bounded_request_budget_and_deadline():
    journey = fixture._RetryJourney()
    for _ in range(fixture._RETRY_MAX_REQUESTS):
        journey.admit()
    with pytest.raises(ValueError, match="budget"):
        journey.admit()
    journey = fixture._RetryJourney()
    journey.deadline = 0
    with pytest.raises(ValueError, match="budget"):
        journey.admit()


@pytest.mark.parametrize("mode", fixture._RETRY_SCENARIOS)
def test_retry_loopback_wire_injects_actual_status_or_incomplete_sse_and_closes(tmp_path, mode):
    """Stdlib wire test, not an SDK/TUI acceptance or real tool execution."""

    class Handler(_Handler):
        scenario = mode
        retry_workspace = tmp_path
        log_file = tmp_path / "provider.jsonl"
        response_text = "RETRY_FINAL"
        stream_delay = 0

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01))
    worker.start()

    def request(body, *, incomplete=False):
        with closing(
            http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        ) as client:
            client.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(body),
                {"Content-Type": "application/json"},
            )
            response = client.getresponse()
            if incomplete:
                assert response.status == 200
                assert response.getheader("content-type") == "text/event-stream"
                with pytest.raises(http.client.IncompleteRead) as error:
                    response.read()
                data = error.value.partial
                assert len(data) < int(response.getheader("content-length"))
                assert fixture._RETRY_DISCONNECT_PARTIAL.encode() in data
                assert b"[DONE]" not in data and b'"finish_reason": "stop"' not in data
            else:
                data = response.read()
            return response.status, data

    try:
        status, data = request(_retry_request())
        assert status == 200 and data.count(fixture._RETRY_CALL_ID.encode()) == 1
        fixture._record_retry_read(tmp_path, _retry_hook_payload())
        continuation = _retry_request(continuation=True)
        status, data = request(continuation, incomplete=mode == "streaming_tool_disconnect")
        if mode != "streaming_tool_disconnect":
            assert status == fixture._RETRY_SCENARIOS[mode]
            assert json.loads(data)["error"]["message"] == f"fixture transient HTTP {status}"
        resumed = _retry_request(continuation=True, explicit=mode == "streaming_tool_disconnect")
        status, data = request(resumed)
        assert status == 200 and data.count(b"RETRY_FINAL") == 1
        assert data.count(fixture._RETRY_RESUMED.encode()) == 1
        assert b"tool_calls" not in data
        assert request(resumed)[0] == 400
        markers = [
            json.loads(line).get("marker") for line in Handler.log_file.read_text().splitlines()
        ]
        assert markers.count("retry-tool-issued") == 1
        assert markers.count("retry-failure-injected") == 1
        assert markers.count("retry-request-verified") == 1
        assert markers.count("retry-final-sent") == 1
        injected = next(
            json.loads(line)
            for line in Handler.log_file.read_text().splitlines()
            if json.loads(line).get("marker") == "retry-failure-injected"
        )
        assert injected["status"] == (fixture._RETRY_SCENARIOS[mode] or 200)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
    assert not worker.is_alive()
    assert not server._requests and not server._handlers


def test_retry_proof_cannot_change_between_failure_and_resumption(tmp_path):
    handler, output, events = _retry_replay(tmp_path)
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request(continuation=True))
    path = tmp_path / fixture._RETRY_TOOL_LOG
    record = json.loads(path.read_text())
    record["completed_ns"] += 1
    path.write_text(json.dumps(record) + "\n")
    handler._handle_retry_scenario(_retry_request(continuation=True))
    assert output[-1] == ("error", "retry changed the completed read proof", {})
    assert "retry-final-sent" not in [event["marker"] for event in events]


def test_disconnect_requires_explicit_same_session_continuation(tmp_path):
    handler, output, events = _retry_replay(tmp_path, "streaming_tool_disconnect")
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request(continuation=True))
    assert handler.server.retry.phase == "injected"
    assert not any(event["marker"] == "retry-final-sent" for event in events)
    handler._handle_retry_scenario(_retry_request(continuation=True, explicit=True))
    assert handler.server.retry.phase == "complete"
    assert "RETRY_FINAL" in json.dumps(output[-1])
    assert [event["marker"] for event in events].count("retry-explicit-continuation") == 1


def test_disconnect_rejects_automatic_partial_replay(tmp_path):
    handler, output, events = _retry_replay(tmp_path, "streaming_tool_disconnect")
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request(continuation=True))
    handler._handle_retry_scenario(_retry_request(continuation=True))
    assert handler.server.retry.phase == "failed"
    assert output[-1] == (
        "error",
        "disconnect requires explicit user continuation, not automatic replay",
        {},
    )
    markers = [event["marker"] for event in events]
    assert markers.count("retry-unexpected-automatic-request") == 1
    assert "retry-final-sent" not in markers


def test_disconnect_rejects_reconstructed_pair_after_the_new_user_submission(tmp_path):
    handler, output, events = _retry_replay(tmp_path, "streaming_tool_disconnect")
    handler._handle_retry_scenario(_retry_request())
    fixture._record_retry_read(tmp_path, _retry_hook_payload())
    handler._handle_retry_scenario(_retry_request(continuation=True))
    body = _retry_request(continuation=True, explicit=True)
    body["messages"] = [body["messages"][0], body["messages"][3], *body["messages"][1:3]]
    handler._handle_retry_scenario(body)
    assert output[-1] == ("error", "completed read must precede explicit continuation", {})
    assert "retry-final-sent" not in [event["marker"] for event in events]


@pytest.mark.parametrize("mode", fixture._RETRY_SCENARIOS)
def test_retry_server_close_joins_an_idle_accepted_connection(mode):
    entered = threading.Event()

    class Handler(_Handler):
        scenario = mode

        def setup(self):
            super().setup()
            entered.set()

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    request, peer = socket.socketpair()
    try:
        server.process_request(request, ("synthetic", 0))
        assert entered.wait(timeout=2)
        assert request.gettimeout() == 10
        server.server_close()
        assert request.fileno() == -1
        assert not server._requests and not server._handlers
    finally:
        peer.close()
        server.server_close()


def _approval_replay(tmp_path, mode="approval_concurrent"):
    handler = object.__new__(_Handler)
    handler.scenario = mode
    handler.path = "/v1/chat/completions"
    handler.approval_workspace = tmp_path
    handler.response_text = "APPROVAL_FINAL"
    handler.server = SimpleNamespace(approval=fixture._ApprovalJourney())
    output, events = [], []
    handler._send_tool_call_stream = lambda body: output.append(
        ("calls", handler._tool_call_payloads(body))
    )
    handler._send_text_stream = lambda body, **kw: output.append(
        ("text", kw.get("content", handler.response_text))
    )
    handler._send_json = lambda body: output.append(("json", body))
    handler._send_error = lambda message, **kw: output.append(("error", message))
    handler._write_eight_event = lambda marker, **kw: events.append({"marker": marker, **kw})
    for name in fixture._APPROVAL_SCENARIOS[mode]:
        (tmp_path / f"approval-{name}.txt").write_bytes(fixture._approval_seed(name))
    body = _request(fixture._APPROVAL_PROMPT, "run_shell")
    body.update(model="koder-fixture", stream=True)
    return handler, body, output, events


def _approval_observe(tmp_path, mode, *, completed=True):
    calls = fixture._approval_calls(mode)
    for call in calls:
        fixture._record_approval_hook(
            tmp_path,
            {
                "event": "PermissionRequest",
                "tool_name": "run_shell",
                "tool_input": json.loads(call["function"]["arguments"]),
                "reason": "controlled reason",
            },
        )
    results = []
    if completed:
        for name, call in zip(fixture._APPROVAL_SCENARIOS[mode], calls, strict=True):
            arguments = json.loads(call["function"]["arguments"])
            if name == "allow":
                with (tmp_path / "approval-allow.txt").open("ab") as handle:
                    handle.write(b"APPROVAL_ALLOW\n")
                result = "ALLOW_OK"
            else:
                fixture._record_approval_hook(
                    tmp_path,
                    {
                        "event": "PermissionDenied",
                        "tool_name": "run_shell",
                        "tool_input": arguments,
                        "reason": "controlled reason",
                    },
                )
                result = "Permission denied for run_shell: controlled reason"
            fixture._record_approval_hook(
                tmp_path,
                {
                    "event": "PostToolUse",
                    "tool_name": "run_shell",
                    "tool_input": arguments,
                    "result": result,
                },
            )
            results.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return [
        {
            "role": "assistant",
            "content": "streaming fixture line 1\nstreaming fixture line 2\n",
            "tool_calls": calls,
        },
        *results,
    ]


@pytest.mark.parametrize("structured", [False, True], ids=["plain", "structured"])
@pytest.mark.parametrize("mode", fixture._APPROVAL_SCENARIOS)
def test_approval_fixture_issues_exact_calls_with_independent_pending_proof(
    tmp_path, mode, structured
):
    handler, body, output, _events = _approval_replay(tmp_path, mode)
    if structured:
        body["messages"][0]["content"] = [
            {"type": "text", "text": f"Context:\nWorking directory: {tmp_path.resolve()}\n\n"},
            {"type": "text", "text": fixture._APPROVAL_PROMPT},
        ]
    handler._handle_approval_scenario(body)
    assert output == [("calls", fixture._approval_calls(mode))]
    _approval_observe(tmp_path, mode, completed=False)
    proof = fixture._approval_evidence(
        tmp_path, mode, (), issued_ns=handler.server.approval.issued_ns
    )
    assert all(item["append_count"] == 0 for item in proof["files"].values())
    assert len(proof["hooks"]) == len(fixture._APPROVAL_SCENARIOS[mode])


@pytest.mark.parametrize("mode", list(fixture._APPROVAL_SCENARIOS)[:-1])
def test_approval_fixture_only_finishes_after_correlated_results_and_exact_effects(tmp_path, mode):
    handler, body, output, events = _approval_replay(tmp_path, mode)
    handler._handle_approval_scenario(body)
    body["messages"] += _approval_observe(tmp_path, mode)
    handler._handle_approval_scenario(body)
    assert output[-1] == ("text", "APPROVAL_FINAL")
    assert [event["marker"] for event in events] == [
        "approval-tool-issued",
        "approval-results-verified",
        "approval-final-sent",
    ]
    handler._handle_approval_scenario(body)
    assert output[-1][0] == "error"
    assert sum(event["marker"] == "approval-final-sent" for event in events) == 1


@pytest.mark.parametrize(
    "failure",
    [
        "duplicate-call",
        "duplicate-result",
        "wrong-result-id",
        "wrong-role",
        "early-result",
        "wrong-argument",
        "extra-argument",
        "duplicate-argument",
        "swapped-results",
        "queued-draft",
        "wrong-result",
        "duplicate-append",
        "denied-mutated",
        "missing-hook",
        "duplicate-hook",
        "old-hook",
        "future-hook",
        "wrong-hook-reason",
        "split-call-group",
        "missing-prelude",
    ],
)
def test_approval_fixture_rejects_false_or_replayed_success(tmp_path, failure):
    handler, body, output, events = _approval_replay(tmp_path)
    handler._handle_approval_scenario(body)
    body["messages"] += _approval_observe(tmp_path, handler.scenario)
    calls = body["messages"][1]["tool_calls"]
    if failure == "duplicate-call":
        calls.append(copy.deepcopy(calls[0]))
    elif failure == "duplicate-result":
        body["messages"].append(copy.deepcopy(body["messages"][2]))
    elif failure == "wrong-result-id":
        body["messages"][2]["tool_call_id"] = "not-issued"
    elif failure == "wrong-role":
        body["messages"][1]["role"] = "system"
    elif failure == "early-result":
        body["messages"][1], body["messages"][2] = body["messages"][2], body["messages"][1]
    elif failure in {"wrong-argument", "extra-argument", "duplicate-argument"}:
        original = calls[0]["function"]["arguments"]
        calls[0]["function"]["arguments"] = (
            '{"command":"not-issued"}'
            if failure == "wrong-argument"
            else (
                original[:-1] + ',"timeout":1}'
                if failure == "extra-argument"
                else original[:-1] + ',"command":"not-issued"}'
            )
        )
    elif failure == "swapped-results":
        body["messages"][2], body["messages"][3] = body["messages"][3], body["messages"][2]
    elif failure == "queued-draft":
        body["messages"][2]["content"] += "\nQueued user input: " + fixture._APPROVAL_DRAFT
    elif failure == "wrong-result":
        body["messages"][3]["content"] = "not ALLOW_OK"
    elif failure == "split-call-group":
        second = body["messages"][1]["tool_calls"].pop()
        body["messages"].insert(3, {"role": "assistant", "tool_calls": [second]})
    elif failure == "missing-prelude":
        body["messages"][1]["content"] = ""
    elif failure in {"duplicate-append", "denied-mutated"}:
        name = "allow" if failure == "duplicate-append" else "deny"
        with (tmp_path / f"approval-{name}.txt").open("ab") as handle:
            handle.write(f"APPROVAL_{name.upper()}\n".encode())
    else:
        path = tmp_path / fixture._APPROVAL_HOOK_LOG
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if failure == "missing-hook":
            records.pop()
        elif failure == "duplicate-hook":
            records.append(copy.deepcopy(records[-1]))
        elif failure == "old-hook":
            records[0]["observed_ns"] = 1
        elif failure == "future-hook":
            records[0]["observed_ns"] = fixture.time.monotonic_ns() + 10**12
        elif failure == "wrong-hook-reason":
            records[2]["reason"] = "different denial"
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
    handler._handle_approval_scenario(body)
    assert output[-1][0] == "error"
    assert handler.server.approval.phase == "failed"
    assert not any(event["marker"] == "approval-final-sent" for event in events)


@pytest.mark.parametrize(
    "auxiliary", ["model", "no-tools", "quoted-intent", "wrong-cwd", "mixed-blocks"]
)
def test_approval_auxiliary_requests_cannot_consume_main_state(tmp_path, auxiliary):
    handler, body, output, _events = _approval_replay(tmp_path)
    if auxiliary == "model":
        body["model"] = "koder-approval-auxiliary"
    elif auxiliary == "no-tools":
        body.pop("tools")
    elif auxiliary == "quoted-intent":
        body["messages"][0]["content"] = "Generate a title for: " + fixture._APPROVAL_PROMPT
    elif auxiliary == "wrong-cwd":
        body["messages"][0]["content"] = (
            "Context:\nWorking directory: /other\n\nUser request: " + fixture._APPROVAL_PROMPT
        )
    else:
        body["messages"][0]["content"] = [
            {"type": "text", "text": fixture._APPROVAL_PROMPT},
            {"type": "image_url", "image_url": {}},
        ]
    handler._handle_approval_scenario(body)
    assert handler.server.approval.phase == "fresh"
    assert output == [("text", "fixture auxiliary")]
    assert not (tmp_path / fixture._APPROVAL_HOOK_LOG).exists()


@pytest.mark.parametrize("mode", fixture._APPROVAL_SCENARIOS)
def test_approval_server_close_joins_an_idle_accepted_connection(mode):
    entered = threading.Event()

    class Handler(_Handler):
        scenario = mode

        def setup(self):
            super().setup()
            entered.set()

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    request, peer = socket.socketpair()
    try:
        server.process_request(request, ("synthetic", 0))
        assert entered.wait(timeout=2)
        assert request.gettimeout() == 10
        server.server_close()
        assert request.fileno() == -1
        assert not server._requests and not server._handlers
    finally:
        peer.close()
        server.server_close()


def test_approval_hangup_never_accepts_a_tool_result_as_success(tmp_path):
    handler, body, output, events = _approval_replay(tmp_path, "approval_hangup")
    handler._handle_approval_scenario(body)
    body["messages"] += _approval_observe(tmp_path, handler.scenario)
    handler._handle_approval_scenario(body)
    assert output[-1][0] == "error"
    assert not any(event["marker"] == "approval-final-sent" for event in events)


def test_approval_hook_retains_duplicate_and_unsuccessful_observations(tmp_path):
    call = fixture._approval_calls("approval_allow_once")[0]
    payload = {
        "event": "PostToolUse",
        "tool_name": "run_shell",
        "tool_input": json.loads(call["function"]["arguments"]),
        "result": "Error: did not complete",
    }
    assert fixture._record_approval_hook(tmp_path, payload)
    assert fixture._record_approval_hook(tmp_path, payload)
    rows = [
        json.loads(line)
        for line in (tmp_path / fixture._APPROVAL_HOOK_LOG).read_text().splitlines()
    ]
    assert len(rows) == 2 and all(row["result"] == payload["result"] for row in rows)


def test_approval_request_and_file_bounds_fail_closed(tmp_path):
    journey = fixture._ApprovalJourney()
    for _ in range(fixture._RETRY_MAX_REQUESTS):
        journey.admit()
    with pytest.raises(ValueError, match="budget"):
        journey.admit()
    path = tmp_path / "large"
    path.write_bytes(b"x" * (fixture._APPROVAL_MAX_PROOF + 1))
    with pytest.raises(ValueError, match="bound"):
        fixture._approval_read(path)
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises(OSError):
        fixture._approval_read(alias)


def _serve_ux_script(tmp_path):
    class Handler(_Handler):
        response_text = "unused"
        log_file = tmp_path / "ux-cache.jsonl"
        scenario = fixture._UX_SCENARIO
        stream_delay = 0.0

    server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    return server, worker, Handler.log_file


def _stop_ux_script(server, worker):
    server.shutdown()
    server.server_close()
    worker.join(timeout=5)
    assert not worker.is_alive()


def test_ux_cache_script_reports_a_cold_then_a_warm_prompt_cache_over_the_wire(tmp_path):
    from openai import DefaultHttpxClient, OpenAI

    server, worker, log = _serve_ux_script(tmp_path)

    def stream(client, text):
        chunks = list(
            client.chat.completions.create(
                model="fixture",
                messages=[{"role": "user", "content": f"User request: {text}"}],
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        reply = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        return reply, chunks[-1].usage

    try:
        with OpenAI(
            api_key="synthetic",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            max_retries=0,
            timeout=10,
            http_client=DefaultHttpxClient(trust_env=False),
        ) as client:
            cold_reply, cold = stream(client, "first UX_CACHE")
            # A non-stream auxiliary call (e.g. a title) never advances the cache state.
            title = client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "UX_CACHE"}]
            )
            warm_reply, warm = stream(client, "second UX_CACHE")
            _plain_reply, plain = stream(client, "no script")
    finally:
        _stop_ux_script(server, worker)

    assert cold_reply == warm_reply == "UX_CACHE_FINAL prompt cache usage reported."
    assert title.choices[0].message.content == "UX walkthrough session"
    assert title.usage.prompt_tokens_details is None
    for usage, cached in ((cold, 0), (warm, fixture._UX_CACHE_READ_TOKENS)):
        assert (usage.prompt_tokens, usage.completion_tokens) == (1234, 321)
        details = usage.prompt_tokens_details.model_dump()
        assert details["cached_tokens"] == cached
        # The explicit write counter is what keeps cache details known downstream.
        assert details["cache_write_tokens"] == 0
    # Other scripts keep their usage without cache details (unknown, not zero).
    assert plain.prompt_tokens == 1234 and plain.prompt_tokens_details is None
    events = [json.loads(line) for line in log.read_text().splitlines()]
    ux = [event for event in events if event.get("marker") == "ux-request"]
    assert [(event["script"], event.get("cached_tokens")) for event in ux] == [
        ("CACHE", 0),
        ("CACHE", fixture._UX_CACHE_READ_TOKENS),
        ("DEFAULT", None),
    ]


@pytest.mark.asyncio
# LiteLLM's stream chunk check reads Pydantic's deprecated instance attributes
# (litellm_core_utils/model_response_utils.py; third-party, can't fix).
@pytest.mark.filterwarnings(
    "ignore:Accessing the 'model_(computed_)?fields' attribute on the instance"
    ":DeprecationWarning:litellm"
)
async def test_ux_cache_usage_keeps_known_cache_details_through_litellm(tmp_path):
    from dataclasses import replace

    from koder_agent.core.usage_accounting import normalize_chat_usage
    from koder_agent.core.usage_tracker import UsageTracker, format_percent
    from koder_agent.litellm_cost_map import get_litellm

    litellm = get_litellm()
    server, worker, _log = _serve_ux_script(tmp_path)
    tracker = UsageTracker()
    try:
        for text in ("first UX_CACHE", "second UX_CACHE"):
            stream = await litellm.acompletion(
                model="openai/koder-fixture",
                api_base=f"http://127.0.0.1:{server.server_port}/v1",
                api_key="synthetic",
                messages=[{"role": "user", "content": text}],
                stream=True,
                stream_options={"include_usage": True},
            )
            usages = [chunk.usage async for chunk in stream if getattr(chunk, "usage", None)]
            record = normalize_chat_usage(usages[-1])
            assert record.cache_details_known and record.usage_quality == "reported"
            tracker.record_request(
                replace(record, public_model="openai/koder-fixture", operation_kind="main")
            )
    finally:
        _stop_ux_script(server, worker)

    summary = tracker.summary()
    assert (summary.input_total, summary.cache_read_tokens, summary.input_uncached) == (
        2468,
        1024,
        1444,
    )
    assert summary.cache_coverage == 1.0
    assert format_percent(summary.cache_hit_rate) == "41%"


def test_cache_scenario_expectations_follow_the_fixture_usage():
    import re

    from koder_agent.core.usage_tracker import format_percent

    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "e2e" / "tui_feature_scenarios.json").read_text(
            encoding="utf-8"
        )
    )
    scenario = manifest["features"]["usage-cache-hit-rate"]
    assert scenario["fake_openai"]["scenario"] == fixture._UX_SCENARIO
    prompt = fixture._UX_USAGE["prompt_tokens"]
    cold, warm = (
        fixture._ux_usage("CACHE", count)["prompt_tokens_details"]["cached_tokens"]
        for count in (1, 2)
    )
    after_one = format_percent(cold / prompt)
    after_two = format_percent((cold + warm) / (2 * prompt))
    assert (after_one, after_two) == ("0%", "41%")

    first, second, cost, exit_turn = scenario["turns"]
    assert "UX_CACHE" in first["send"] and "UX_CACHE" in second["send"]
    status = " koder-fixture · ~/repo (main) · 1% context · cache {} · default mode"
    for turn, label, other in ((first, after_one, after_two), (second, after_two, after_one)):
        # Each turn anchors the whole status line, with the rate right after context.
        (pattern,) = turn["expect_regex"]
        assert re.search(pattern, f"reply\n{status.format(label)}\n")
        assert not re.search(pattern, f"reply\n{status.format(other)}\n")
    assert second["expect_not"] == [f"cache {after_one}"]
    assert cost["send"] == "/cost"
    # The title request's non-streaming usage reports input without a cache split.
    title = fixture._Handler._chat_completion(SimpleNamespace(response_text=""), {}, "")
    unsplit = title["usage"]["prompt_tokens"]
    assert "prompt_tokens_details" not in title["usage"]
    reads, uncached = cold + warm, 2 * prompt - cold - warm
    for expected in (
        f"cache_hit_rate: {after_two} (cache details known for 2 of 3 requests)",
        f"cache_read_tokens: {reads}",
        "cost: unavailable",
        f"input_uncached_tokens: {uncached} (partial: {unsplit} input tokens unclassified)",
    ):
        assert expected in cost["expect_all"]
    # The per-model split adds up to its input total instead of dropping the title input.
    assert any(
        item.startswith(
            f"openai/koder-fixture: 3 requests · input {2 * prompt + unsplit} (uncached "
            f"{uncached}, cache read {reads}, cache write 0, unclassified {unsplit}) · "
        )
        for item in cost["expect_all"]
    )
    assert exit_turn["keys"] == ["C-d"]
    assert any(f"· {after_two} cached" in pattern for pattern in exit_turn["expect_regex"])
    assert scenario["post_assertions"][0]["file_occurrences"][1] == {
        '"script": "CACHE"': 2,
        f'"cached_tokens": {cold}': 1,
        f'"cached_tokens": {warm}': 1,
    }
