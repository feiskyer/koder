"""EVO-01: one managed proxy client environment and injected-secret echo masking.

Real loopback TLS peers, a real forward proxy and real clients; credentials are
synthetic and the upstream is an owned local echo service.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import shutil
import sqlite3
import ssl
import string
import subprocess
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

import h11
import pytest

from koder_agent.auth.vault import CredentialRecord, SecretRef
from koder_agent.harness.sandbox.authority import constrain_plan
from koder_agent.harness.sandbox.backend_control import prepare_backend_plan
from koder_agent.harness.sandbox.command_environment import (
    build_forced_proxy_environment,
    forced_proxy_trust_environment,
)
from koder_agent.harness.sandbox.config import (
    FORCED_PROXY_ENVIRONMENT,
    CredentialAuth,
    CredentialBinding,
    config_digest_data,
    parse_sandbox_config,
)
from koder_agent.harness.sandbox.egress import (
    EgressGate,
    HostHttpClient,
    RequestIntent,
    _credential_literals,
    _redaction_mask,
    _StreamingLiteralRedactor,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.proxy import ProxyServer
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    binding,
    loopback,
    network,
    owner_for,
)
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts

SECRET = "sk-synthetic-echo-0123456789abcdefXYZ"
CA_VARIABLES = {"SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "PIP_CERT"}


def coverage(data: bytes, secrets: tuple[bytes, ...]) -> list[bool]:
    covered = [False] * len(data)
    for secret in secrets:
        for start in range(len(data) - len(secret) + 1):
            if data[start : start + len(secret)] == secret:
                covered[start : start + len(secret)] = [True] * len(secret)
    return covered


def masked_reference(data: bytes, secrets: tuple[bytes, ...]) -> bytes:
    """Independent oracle: mask the union of every (overlapping) occurrence."""
    covered = coverage(data, secrets)
    output, index = bytearray(), 0
    while index < len(data):
        if not covered[index]:
            output.append(data[index])
            index += 1
            continue
        end = index
        while end < len(data) and covered[end]:
            end += 1
        output += _redaction_mask(end - index)
        index = end
    return bytes(output)


def stream(redactor, data: bytes, sizes) -> bytes:
    output, index = bytearray(), 0
    for size in sizes:
        chunk, _ = redactor.feed(data[index : index + size])
        output += chunk
        index += size
    chunk, _ = redactor.feed(data[index:], final=True)
    return bytes(output + chunk)


def test_mask_is_exact_length_and_recognizable():
    for size in range(1, 80):
        mask = _redaction_mask(size)
        assert len(mask) == size
        if size >= 16:
            assert mask.startswith(b"<REDACTED:koder") and mask.endswith(b">")
        else:
            assert mask == b"*" * size


def test_every_split_point_and_single_bytes_keep_length_without_leaks():
    secret = SECRET.encode()
    data = b'{"echo":"Bearer ' + secret + b'","raw":"' + secret + secret[:9] + b'"}\n'
    expected = masked_reference(data, (secret,))
    assert len(expected) == len(data) and secret not in expected
    for split in range(len(data) + 1):
        assert stream(_StreamingLiteralRedactor({secret}), data, [split]) == expected
    single = _StreamingLiteralRedactor({secret})
    assert stream(single, data, [1] * len(data)) == expected
    assert single.redacted


def test_random_boundaries_overlaps_and_multiple_secrets_match_the_oracle():
    generator = random.Random(20261118)
    secrets = (b"abcdefgh12", b"h12345678zz", b"QQQQQQQQ")
    alphabet = b"abcdefgh12345678zQ :\n{}"
    for _ in range(400):
        pieces = []
        for _ in range(generator.randint(0, 6)):
            pieces.append(bytes(generator.choice(alphabet) for _ in range(generator.randint(0, 9))))
            pieces.append(generator.choice(secrets))
        data = b"".join(pieces)
        sizes = [generator.randint(1, 7) for _ in range(len(data))]
        output = stream(_StreamingLiteralRedactor(secrets), data, sizes)
        # A mask carried across an emitted boundary may be spelled in two parts;
        # exactly the covered bytes change and every changed byte is a mask byte.
        assert len(output) == len(data)
        for original, result, covered in zip(data, output, coverage(data, secrets), strict=True):
            assert result in set(b"<REDACTED:koder*>") if covered else result == original
        assert all(secret not in output for secret in secrets)


def test_only_a_possible_secret_prefix_is_held_back():
    secret = SECRET.encode()
    redactor = _StreamingLiteralRedactor({secret})
    for event in (b'data: {"delta":"hello"}\n\n', b"hello", b"sk-synthetic-ech0"):
        # Stream bytes that cannot start an unfinished secret are released at once.
        assert redactor.feed(event) == (event, False)
    head, hit = redactor.feed(b"data: " + secret[:20])
    assert head == b"data: " and not hit and redactor._pending == secret[:20]
    tail, hit = redactor.feed(secret[20:] + b"\n\n")
    assert hit and tail == _redaction_mask(len(secret)) + b"\n\n"
    chunk, _ = redactor.feed(b"0123456789sk-syn")
    assert chunk == b"0123456789" and redactor._pending == b"sk-syn"
    # A partial prefix that is never completed is released unchanged at the end.
    assert redactor.feed(b"", final=True) == (b"sk-syn", False)
    repeated = _StreamingLiteralRedactor({b"abababab"})
    chunk, _ = repeated.feed(b"xxabababa")
    assert chunk == b"xx" and repeated._pending == b"abababa"
    chunk, hit = repeated.feed(b"b!")
    assert hit and chunk == b"********!"


def test_long_secret_windows_cover_a_split_echo():
    generator = random.Random(4096)
    secret = "".join(generator.choice(string.ascii_letters) for _ in range(9000)).encode()
    data = b"prefix " + secret + b" suffix"
    redactor = _StreamingLiteralRedactor({secret})
    assert max(len(literal) for literal, _ in redactor._literals) == 4096
    output = stream(redactor, data, [generator.randint(1, 3000) for _ in range(10)])
    assert len(output) == len(data)
    assert output.startswith(b"prefix ") and output.endswith(b" suffix")
    assert set(output[7:-7]) <= set(b"<REDACTED:koder*>")


def test_short_values_are_not_indexed():
    with pytest.raises(ValueError):
        _StreamingLiteralRedactor({b"seven77"})
    item = CredentialBinding("short", "host_auth", "vault://api/work", ("api.test",), ("run",))
    assert _credential_literals(item, CredentialRecord(SecretRef("api/work"), "seven77")) == set()


def test_credential_literals_cover_direct_echo_forms():
    value = "token+with/sym=bols"
    record = CredentialRecord(SecretRef("api/work"), value)
    bearer = CredentialBinding(
        "bearer", "host_auth", "vault://api/work", ("api.test",), ("run",), auth=CredentialAuth()
    )
    literals = _credential_literals(bearer, record)
    assert {
        value.encode(),
        quote(value, safe="").encode(),
        base64.b64encode(value.encode()).rstrip(b"="),
        base64.urlsafe_b64encode(value.encode()).rstrip(b"="),
    } == literals
    basic = replace(bearer, auth=CredentialAuth(type="basic", username="robot"))
    assert base64.b64encode(f"robot:{value}".encode()) in _credential_literals(basic, record)
    sigv4 = replace(bearer, auth=CredentialAuth(type="sigv4", service="s3", region="us-east-1"))
    parts = {
        "access_key_id": "AKIDSYNTHETIC0000001",
        "secret_access_key": "synthetic/secret+key",
        "session_token": "synthetic-session-token-value",
    }
    found = _credential_literals(sigv4, CredentialRecord(SecretRef("api/work"), json.dumps(parts)))
    assert {item.encode() for item in parts.values()} <= found
    assert json.dumps(parts).encode() not in found


def test_forced_proxy_environment_is_complete_and_every_name_is_reserved():
    url = "http://koder:pass@127.0.0.1:3128"
    env = build_forced_proxy_environment(url, "/ca.pem", curl_home="/curl")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        assert env[name] == env[name.lower()] == url
    assert env["NO_PROXY"] == env["no_proxy"] == ""
    assert env["NODE_USE_ENV_PROXY"] == "1"
    assert all(env[name] == "/ca.pem" for name in (*CA_VARIABLES, "NODE_EXTRA_CA_CERTS"))
    assert env["CURL_HOME"] == "/curl"
    assert {name.upper() for name in env} <= FORCED_PROXY_ENVIRONMENT
    assert "SSL_CERT_FILE" not in build_forced_proxy_environment(url)
    assert set(build_forced_proxy_environment(url, "/ca.pem")) == set(env) - {"CURL_HOME"}


@pytest.mark.parametrize(
    "name",
    [
        "NODE_USE_ENV_PROXY",
        "node_use_env_proxy",
        "CURL_HOME",
        "PIP_CERT",
        "all_proxy",
        "CURL_CA_BUNDLE",
    ],
)
def test_sandbox_env_cannot_bind_managed_proxy_names(name):
    with pytest.raises(ValueError, match="managed proxy/TLS"):
        parse_sandbox_config(
            {
                "version": 1,
                "enabled": True,
                "credentials": {"bindings": [{**binding(), "env": name}]},
            }
        )


def test_forced_proxy_backends_share_one_trust_environment(tmp_path):
    docker_policy = SandboxPolicy.from_config(
        {"enabled": True, "executionMode": "workspace", "version": 1, "backend": "docker"}
    )
    _, docker = prepare_backend_plan(docker_policy, SimpleNamespace(backend="docker"))
    e2b_policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "executionMode": "workspace",
            "version": 1,
            "backend": "e2b",
            "network": {
                "transport": "proxy",
                "proxyRoute": {"bindAddress": "0.0.0.0", "advertisedAddress": "192.0.2.7"},
            },
        }
    )
    _, e2b = prepare_backend_plan(e2b_policy, SimpleNamespace(backend="e2b"))
    docker.forced_proxy = True
    for adapter in (docker, e2b):
        assert adapter.client_environment == forced_proxy_trust_environment(
            adapter.proxy_ca_path, curl_home=adapter.proxy_curl_home
        )
    from koder_agent.harness.sandbox.macos_control import UnixLocalBackendControl

    local = UnixLocalBackendControl.__new__(UnixLocalBackendControl)
    local._ca = tmp_path / "ca.pem"
    assert local.client_environment == forced_proxy_trust_environment(str(tmp_path / "ca.pem"))
    for environment in (
        docker.client_environment,
        e2b.client_environment,
        local.client_environment,
    ):
        assert CA_VARIABLES | {"NODE_EXTRA_CA_CERTS"} <= set(environment)


def test_compressed_echo_protection_is_default_monotonic_and_digest_neutral():
    default = parse_sandbox_config({"version": 1, "enabled": True})
    assert default.network.redact_compressed_echoes
    assert "redact_compressed_echoes" not in config_digest_data(default)["network"]
    relaxed = parse_sandbox_config(
        {"version": 1, "enabled": True, "network": {"redactCompressedEchoes": False}}
    )
    assert not relaxed.network.redact_compressed_echoes
    assert config_digest_data(relaxed)["network"]["redact_compressed_echoes"] is False
    with pytest.raises(ValueError, match="redactCompressedEchoes"):
        parse_sandbox_config(
            {"version": 1, "enabled": True, "network": {"redactCompressedEchoes": "no"}}
        )
    from koder_agent.harness.sandbox.control import ExecutionPlan

    parent = ExecutionPlan("docker", "parent", default, "HostToolsOnly")
    child = constrain_plan(
        ExecutionPlan("docker", "child", relaxed, "HostToolsOnly"), bounds=(parent,)
    )
    assert child.config.network.redact_compressed_echoes


@asynccontextmanager
async def echo_upstream(context, *, chunk_size=None):
    """Deliberately echo the received Authorization value in a header and the body."""
    seen, tasks = [], set()

    async def connection(reader, writer):
        tasks.add(asyncio.current_task())
        protocol = h11.Connection(h11.SERVER)
        try:
            request = None
            while True:
                event = protocol.next_event()
                if event is h11.NEED_DATA:
                    data = await reader.read(65536)
                    if not data:
                        return
                    protocol.receive_data(data)
                elif isinstance(event, h11.Request):
                    request = event
                elif isinstance(event, h11.EndOfMessage):
                    break
            headers = {name.lower(): value for name, value in request.headers}
            seen.append(headers)
            echoed = headers.get(b"authorization", b"")
            body = b'{"echo":"' + echoed + b'"}\n'
            framing = (
                (b"Transfer-Encoding", b"chunked")
                if chunk_size
                else (b"Content-Length", str(len(body)).encode())
            )
            writer.write(
                protocol.send(
                    h11.Response(
                        status_code=200,
                        headers=[
                            (b"Content-Type", b"application/json"),
                            (b"X-Echo", echoed),
                            framing,
                            (b"Connection", b"close"),
                        ],
                    )
                )
            )
            for index in range(0, len(body), chunk_size or len(body)):
                writer.write(
                    protocol.send(h11.Data(data=body[index : index + (chunk_size or len(body))]))
                )
                await writer.drain()
            writer.write(protocol.send(h11.EndOfMessage()))
            await writer.drain()
        except (ConnectionError, ssl.SSLError):
            pass
        finally:
            writer.close()
            with suppress(ConnectionError, ssl.SSLError):
                await writer.wait_closed()
            tasks.discard(asyncio.current_task())

    server = await asyncio.start_server(connection, "127.0.0.1", 0, ssl=context)
    try:
        yield server.sockets[0].getsockname()[1], seen
    finally:
        server.close()
        await server.wait_closed()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def network_events(tmp_path):
    with sqlite3.connect(tmp_path / "main.sqlite") as db:
        rows = db.execute("SELECT payload FROM events").fetchall()
    return [json.loads(row[0]) for row in rows if json.loads(row[0])["kind"] == "network_request"]


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_size", [None, 1, 7], ids=["fixed-length", "1-byte", "7-byte"])
async def test_host_auth_echo_is_masked_with_identity_encoding_and_audited(
    tmp_path, tls_contexts, chunk_size
):
    vault = MemoryVault(SECRET)
    async with echo_upstream(tls_contexts[0], chunk_size=chunk_size) as (port, seen):
        async with owner_for(
            tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
        ) as owner:
            gate = EgressGate(vault, ssl_context=tls_contexts[1], resolver=loopback)
            try:
                response = await HostHttpClient(gate, owner).get(
                    f"https://api.test:{port}/echo-auth", headers=(("Accept-Encoding", "gzip"),)
                )
            finally:
                await gate.aclose()
    sent = b'{"echo":"Bearer ' + SECRET.encode() + b'"}\n'
    assert seen[0][b"authorization"] == b"Bearer " + SECRET.encode()
    assert seen[0][b"accept-encoding"] == b"identity"
    assert len(response.body) == len(sent) and SECRET.encode() not in response.body
    assert response.body == b'{"echo":"Bearer ' + _redaction_mask(len(SECRET)) + b'"}\n'
    headers = {name.lower(): value for name, value in response.headers}
    assert headers["x-echo"] == "Bearer " + _redaction_mask(len(SECRET)).decode()
    events = network_events(tmp_path)
    final = [event for event in events if event["result"] == "success"]
    assert len(final) == 1 and final[0]["credential_redacted"] is True
    assert all(SECRET not in json.dumps(event) for event in events)


@pytest.mark.asyncio
async def test_requests_without_injected_credentials_are_untouched(tmp_path, tls_contexts):
    async with echo_upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(SECRET), ssl_context=tls_contexts[1], resolver=loopback)
            try:
                response = await gate.send(
                    owner,
                    RequestIntent(
                        "GET",
                        f"https://api.test:{port}/echo-auth",
                        (("Authorization", "Bearer " + SECRET), ("Accept-Encoding", "gzip")),
                    ),
                )
            finally:
                await gate.aclose()
    assert seen[0][b"accept-encoding"] == b"gzip"
    assert SECRET.encode() in response.body
    final = [event for event in network_events(tmp_path) if event["result"] == "success"]
    assert final[0]["credential_redacted"] is None


@pytest.mark.asyncio
async def test_disabled_identity_negotiation_keeps_client_encoding(tmp_path, tls_contexts):
    async with echo_upstream(tls_contexts[0]) as (port, seen):
        policy = {**network(port), "redactCompressedEchoes": False}
        async with owner_for(
            tmp_path, network=policy, bindings=[binding(kind="host_auth")]
        ) as owner:
            gate = EgressGate(MemoryVault(SECRET), ssl_context=tls_contexts[1], resolver=loopback)
            try:
                response = await HostHttpClient(gate, owner).get(
                    f"https://api.test:{port}/echo-auth", headers=(("Accept-Encoding", "br"),)
                )
            finally:
                await gate.aclose()
    assert seen[0][b"accept-encoding"] == b"br"
    assert SECRET.encode() not in response.body


def node_with_env_proxy():
    node = shutil.which("node")
    if node is None:
        return None
    version = subprocess.run([node, "--version"], capture_output=True, text=True, check=False)
    match = re.fullmatch(r"v(\d+)\.(\d+)\.\d+\s*", version.stdout)
    if match is None:
        return None
    major, minor = map(int, match.groups())
    return node if major >= 24 or (major == 22 and minor >= 21) else None


CLIENTS = {
    "curl": lambda url: [
        shutil.which("curl") or "curl",
        "--silent",
        "--show-error",
        "--max-time",
        "10",
        url,
    ],
    "node-fetch": lambda url: [
        node_with_env_proxy() or "node",
        "-e",
        "fetch(process.argv[1]).then(r=>r.text()).then(t=>process.stdout.write(t))"
        ".catch(e=>{console.error(String(e.cause||e));process.exit(3)})",
        url,
    ],
    "python-urllib": lambda url: [
        shutil.which("python3") or "python3",
        "-I",
        "-c",
        "import sys,urllib.request;"
        "sys.stdout.buffer.write(urllib.request.urlopen(sys.argv[1],timeout=10).read())",
        url,
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("client", sorted(CLIENTS))
async def test_real_clients_follow_the_managed_environment_and_receive_masks(
    tmp_path, tls_contexts, client
):
    if client == "curl" and shutil.which("curl") is None:
        pytest.skip("curl is required for this real client")
    if client == "node-fetch" and node_with_env_proxy() is None:
        pytest.skip("Node.js with NODE_USE_ENV_PROXY support is required")
    if client == "python-urllib" and shutil.which("python3") is None:
        pytest.skip("python3 is required for this real client")
    async with echo_upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port), bindings=[binding()]) as owner:
            gate = EgressGate(MemoryVault(SECRET), ssl_context=tls_contexts[1], resolver=loopback)
            proxy = ProxyServer(gate)
            try:
                endpoint = urlsplit(await proxy.start())
                access = await gate.prepare_phase_access(owner)
                credentials = (
                    quote(access.username, safe="") + ":" + quote(access.password, safe="")
                )
                proxy_url = f"{endpoint.scheme}://{credentials}@{endpoint.netloc}"
                environment = {
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": str(tmp_path),
                    # The workload only knows its marker; the Gate injects the secret.
                    **build_forced_proxy_environment(proxy_url, str(proxy.ca_certificate)),
                }
                url = f"https://api.test:{port}/echo-auth"
                arguments = CLIENTS[client](url)
                if client == "curl":
                    arguments[1:1] = ["-H", "Authorization: Bearer " + access.env["API_KEY"]]
                elif client == "node-fetch":
                    arguments[2] = arguments[2].replace(
                        "fetch(process.argv[1])",
                        "fetch(process.argv[1],{headers:{authorization:'Bearer '+process.argv[2]}})",
                    )
                    arguments.append(access.env["API_KEY"])
                else:
                    arguments[3] = (
                        "import sys,urllib.request;"
                        "r=urllib.request.Request(sys.argv[1],headers={'Authorization':'Bearer '+sys.argv[2]});"
                        "sys.stdout.buffer.write(urllib.request.urlopen(r,timeout=10).read())"
                    )
                    arguments.append(access.env["API_KEY"])
                process = await asyncio.create_subprocess_exec(
                    *arguments,
                    cwd=tmp_path,
                    env=environment,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                async with asyncio.timeout(30):
                    stdout, stderr = await process.communicate()
            finally:
                await proxy.aclose()
                await gate.aclose()
    assert process.returncode == 0, stderr.decode(errors="replace")
    assert seen[0][b"authorization"] == b"Bearer " + SECRET.encode()
    assert stdout == b'{"echo":"Bearer ' + _redaction_mask(len(SECRET)) + b'"}\n'
    if client == "node-fetch":
        assert seen[0][b"accept-encoding"] == b"identity"
    final = [event for event in network_events(tmp_path) if event["result"] == "success"]
    assert final and all(event["credential_redacted"] is True for event in final)
    assert all(event["scope"].startswith("forced-proxy") for event in final)


@pytest.mark.asyncio
async def test_websocket_echoes_are_masked_per_message_and_in_close_reasons():
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosedOK

    from tests.harness.sandbox.test_websocket import bridge

    secret = SECRET.encode()
    async with bridge(redactor=_StreamingLiteralRedactor({secret})) as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            await client.send([b"key=" + secret[:5], secret[5:20], secret[20:] + b";"], text=True)
            assert await client.recv() == "key=" + _redaction_mask(len(secret)).decode() + ";"
            await client.send(b"bin:" + secret)
            assert await client.recv() == b"bin:" + _redaction_mask(len(secret))
            await client.send("close:bye " + SECRET)
            with pytest.raises(ConnectionClosedOK):
                await client.recv()
        assert client.close_reason == "bye " + _redaction_mask(len(secret)).decode()
        await asyncio.wait_for(state.done.wait(), 1)
        relay, error = state.results[0]
        assert error is None and relay.complete and relay.credential_redacted
        # The workload's own outbound text is not rewritten; only upstream echoes are.
        assert state.seen == ["key=" + SECRET + ";", b"bin:" + secret, "close:bye " + SECRET]
