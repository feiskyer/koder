"""Owned Anthropic TLS peer for the legacy-to-Vault Provider TUI journey."""

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

ACCESS = "synthetic-tui-provider-legacy-access"
REFRESH = "synthetic-tui-provider-legacy-refresh"
PASSPHRASE = b"synthetic-owned-vault-passphrase"
PROOF = "provider-legacy-workspace-proof"
USAGE = {
    "input_tokens": 12,
    "cache_read_input_tokens": 4,
    "cache_creation_input_tokens": 2,
    "output_tokens": 3,
}


def prepare(server, home):
    from unittest.mock import patch

    from koder_agent.auth.base import OAuthTokens
    from koder_agent.auth.secure_storage import SecureStorage
    from koder_agent.auth.token_storage import TokenStorage
    from koder_agent.harness.sandbox.proxy import _RuntimeCA

    home = home.resolve()
    tls = home / "provider-legacy-tls"
    tls.mkdir(mode=0o700)
    ca = _RuntimeCA(tls, maximum_hosts=1)
    server.socket = ca.context("127.0.0.1").wrap_socket(server.socket, server_side=True)
    base = f"https://127.0.0.1:{server.server_port}/v1"
    with patch.object(SecureStorage, "is_available", return_value=False):
        source = TokenStorage(home / ".koder/tokens")
        source.save(
            OAuthTokens(
                provider="claude",
                access_token=ACCESS,
                refresh_token=REFRESH,
                expires_at=int(time.time() * 1000) + 3600000,
            )
        )
    vault = home / ".koder/vault/v1/vault.enc"
    vault.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("empty_oauth_vault.json"), vault)
    vault.chmod(0o600)
    legacy = source._get_token_path("claude")
    route = source.vault_route_path("claude")
    assert not route.exists()
    server.provider_legacy = {"home": home, "issued": set(), "completed": set()}
    (home / "provider-legacy-peer.json").write_text(
        json.dumps(
            {
                "base": base,
                "ca": str(ca.ca_certificate),
                "pid": os.getpid(),
                "legacy_source": str(legacy),
                "route": str(route),
                "vault": str(vault),
                "legacy_sha256": hashlib.sha256(legacy.read_bytes()).hexdigest(),
                "initialized_vault_sha256": hashlib.sha256(vault.read_bytes()).hexdigest(),
                "route_absent_at_seed": True,
                "keychain_used": False,
            }
        )
        + "\n"
    )
    return base


def plan(body):
    """Require the advertised tool and the exact correlated Anthropic result."""
    if not body.get("tools"):
        return "auxiliary", "Provider legacy fixture auxiliary request"
    messages = body["messages"]
    prompt = ""
    for message in reversed(messages):
        if message["role"] != "user":
            continue
        content = message["content"]
        text = (
            content
            if isinstance(content, str)
            else " ".join(item.get("text", "") for item in content if item.get("type") == "text")
        )
        if text:
            prompt = text
            break
    stage = next(
        (stage for stage in ("LEGACY", "BOUND") if "KODER_PROVIDER_" + stage in prompt), None
    )
    if stage is None:
        raise ValueError("Provider request lacks its authorized journey stage")
    (tool,) = [tool for tool in body["tools"] if tool["name"] in {"exec_command", "ExecCommand"}]
    command = f"printf {PROOF} > artifact.txt" if stage == "LEGACY" else "cat artifact.txt"
    call = {
        "type": "tool_use",
        "id": "toolu_provider_" + stage.lower(),
        "name": tool["name"],
        "input": {"cmd": command},
    }
    results = [
        block
        for message in messages
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_result" and block.get("tool_use_id") == call["id"]
    ]
    if not results:
        return stage, call
    (result,) = results
    calls = [
        block
        for message in messages
        if message["role"] == "assistant" and isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_use" and block.get("id") == call["id"]
    ]
    if calls != [call] or result.get("is_error"):
        raise ValueError("Provider tool result lacks its exact issued call")
    value = json.loads(result["content"])
    if value.get("exit_code") != 0 or value.get("output", "").strip() != (
        "" if stage == "LEGACY" else PROOF
    ):
        raise ValueError("Provider fixture requires a successful workspace tool result")
    return stage, "Provider " + stage.lower() + " workspace verified"


def handle(handler):
    try:
        length = int(handler.headers.get("content-length") or 0)
        if not 0 < length <= 1024 * 1024 or handler.path != "/v1/messages":
            raise ValueError("Unexpected Anthropic fixture request")
        body = json.loads(handler.rfile.read(length))
        if handler.headers.get("Authorization") != "Bearer " + ACCESS:
            raise ValueError("Provider request did not use its host-held credential")
        if handler.headers.get("anthropic-version") != "2023-06-01":
            raise ValueError("Provider native Anthropic headers missing")
        stage, response = plan(body)
        journey = handler.server.provider_legacy
        route = journey["home"] / ".koder/tokens/.claude.vault.json"
        migrated = route.exists()
        if stage != "auxiliary":
            if migrated != (stage == "BOUND"):
                raise ValueError("Provider request is outside its migration stage")
            if isinstance(response, dict):
                if stage in journey["issued"]:
                    raise ValueError("Provider workspace tool was replayed")
                journey["issued"].add(stage)
            else:
                if stage not in journey["issued"] or stage in journey["completed"]:
                    raise ValueError("Provider tool result was not issued or was replayed")
                journey["completed"].add(stage)
        handler._write_eight_event(
            "provider-legacy-model",
            stage=stage,
            migrated=migrated,
            host_credential_matched=True,
            tls=handler.connection.version(),
            body=body,
        )
        message = {
            "id": "msg_provider_fixture",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [],
            "usage": USAGE,
        }
        if not body.get("stream"):
            if stage != "auxiliary":
                raise ValueError("Provider acceptance requires a real SDK stream")
            handler._send_json(
                {
                    **message,
                    "content": [{"type": "text", "text": response}],
                    "stop_reason": "end_turn",
                }
            )
            return
        tool = isinstance(response, dict)
        block = {**response, "input": {}} if tool else {"type": "text", "text": ""}
        delta = (
            {"type": "input_json_delta", "partial_json": json.dumps(response["input"])}
            if tool
            else {"type": "text_delta", "text": response}
        )
        handler._send_sse(
            [
                {
                    "type": "message_start",
                    "message": {**message, "usage": {**USAGE, "output_tokens": 0}},
                },
                {"type": "content_block_start", "index": 0, "content_block": block},
                {"type": "content_block_delta", "index": 0, "delta": delta},
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use" if tool else "end_turn"},
                    "usage": {"output_tokens": USAGE["output_tokens"]},
                },
                {"type": "message_stop"},
            ]
        )
        handler._write_eight_event(
            "provider-legacy-stream-complete",
            stage=stage,
            migrated=migrated,
            result=not tool,
            usage=USAGE,
        )
    except (ValueError, TypeError, KeyError) as error:
        handler._write_eight_event("provider-legacy-rejected", reason=str(error))
        handler._send_error(str(error))
