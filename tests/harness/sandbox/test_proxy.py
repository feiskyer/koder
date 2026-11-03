"""Real proxy sockets, TLS and curl; synthetic owner credentials and upstream only."""

from __future__ import annotations

import asyncio
import base64
import secrets
import shutil
import socket
import ssl
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

import h11
import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    SandboxControlRuntime,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.egress import ManagedStreamResponse
from koder_agent.harness.sandbox.proxy import ProxyServer, _RuntimeCA


async def done(*_):
    pass


async def next_event(reader, protocol):
    while True:
        event = protocol.next_event()
        if event is not h11.NEED_DATA:
            return event
        protocol.receive_data(await reader.read(16384))


class FakeGate:
    """Policy stand-in, with a real independent verified TLS upstream connection."""

    def __init__(self, port, ca):
        self.port = port
        self.tls = ssl.create_default_context(cafile=str(ca))
        self.credentials = {}
        self.requests = []
        self.pause = None

    def issue(self, owner):
        username, password = "koder", secrets.token_urlsafe(24)
        auth = "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()
        self.credentials[auth] = (owner, owner.capture())
        return _Access(auth, username, password)

    def authorize_proxy(self, header):
        if header not in self.credentials:
            raise PermissionError("unknown synthetic proxy credential")
        owner, admission = self.credentials[header]
        owner.recheck(admission)
        return owner, admission

    async def validate_connect(self, owner, target, *, admission):
        owner.recheck(admission)
        parsed = urlsplit("https://" + target)
        if parsed.hostname != "upstream.test" or parsed.port != self.port:
            raise PermissionError("destination denied")

    def connect_schemes(self, owner, target, admission):
        owner.recheck(admission)
        return ("https",)

    async def send(self, owner, intent):
        owner.recheck(intent.admission)
        parsed = urlsplit(intent.url)
        if parsed.hostname != "upstream.test" or parsed.path != "/allowed":
            raise PermissionError("destination or path denied")
        self.requests.append(intent)
        if self.pause is not None:
            self.pause[0].set()
            await self.pause[1].wait()
        owner.recheck(intent.admission)
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", self.port, ssl=self.tls, server_hostname="upstream.test"
        )
        try:
            protocol = h11.Connection(h11.CLIENT)
            headers = [
                (name, value)
                for name, value in intent.headers
                if name.lower() not in {"host", "authorization"}
            ]
            headers.extend(
                [
                    ("host", f"upstream.test:{self.port}"),
                    ("content-length", str(len(intent.body))),
                    ("authorization", "Bearer synthetic-business-secret"),
                ]
            )
            writer.write(
                protocol.send(
                    h11.Request(method=intent.method, target=parsed.path, headers=headers)
                )
            )
            writer.write(protocol.send(h11.Data(data=intent.body)))
            writer.write(protocol.send(h11.EndOfMessage()))
            await writer.drain()
            response = await next_event(reader, protocol)
            body = bytearray()
            while True:
                event = await next_event(reader, protocol)
                if isinstance(event, h11.EndOfMessage):
                    break
                body.extend(event.data)
            return SimpleNamespace(
                status=response.status_code,
                headers=tuple((name.decode(), value.decode()) for name, value in response.headers),
                body=bytes(body),
            )
        finally:
            writer.close()
            await writer.wait_closed()

    @asynccontextmanager
    async def stream(self, owner, intent):
        response = await self.send(owner, intent)

        async def chunks():
            yield response.body

        yield ManagedStreamResponse(response.status, response.headers, chunks())


@dataclass
class _Access:
    authorization: str = field(repr=False)
    username: str = field(repr=False)
    password: str = field(repr=False)


@pytest_asyncio.fixture
async def setup(tmp_path):
    directory = tmp_path / "upstream-certs"
    directory.mkdir(mode=0o700)
    ca = _RuntimeCA(directory, maximum_hosts=2)
    upstream_requests = []
    upstream_tasks = set()

    async def serve(reader, writer):
        try:
            protocol = h11.Connection(h11.SERVER)
            request = await next_event(reader, protocol)
            body = bytearray()
            while True:
                event = await next_event(reader, protocol)
                if isinstance(event, h11.EndOfMessage):
                    break
                body.extend(event.data)
            upstream_requests.append((request, bytes(body)))
            output = b"upstream-response" if request.method != b"HEAD" else b""
            writer.write(
                protocol.send(
                    h11.Response(
                        status_code=200,
                        headers=[
                            (b"content-type", b"text/plain"),
                            (b"content-length", str(len(output)).encode()),
                            (b"connection", b"close"),
                        ],
                    )
                )
            )
            writer.write(protocol.send(h11.Data(data=output)))
            writer.write(protocol.send(h11.EndOfMessage()))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    def accept(reader, writer):
        task = asyncio.create_task(serve(reader, writer))
        upstream_tasks.add(task)
        task.add_done_callback(upstream_tasks.discard)

    server = await asyncio.start_server(accept, "127.0.0.1", 0, ssl=ca.context("upstream.test"))
    port = server.sockets[0].getsockname()[1]
    audit = EventLog(tmp_path / "audit.sqlite")

    async def terminate():
        return StopResult("confirmed-deleted", "synthetic")

    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", "node", "generation"),
        ExecutionPlan("test", "policy", SandboxConfigV1(), "ForcedProxy"),
        audit=audit,
        persist=done,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    gate = FakeGate(port, ca.ca_certificate)
    access = gate.issue(owner)
    proxy = ProxyServer(gate)
    endpoint = await proxy.start()
    data = SimpleNamespace(
        proxy=proxy,
        endpoint=endpoint,
        gate=gate,
        owner=owner,
        access=access,
        port=port,
        upstream_requests=upstream_requests,
    )
    try:
        yield data
    finally:
        if data.proxy is not proxy:
            await data.proxy.aclose()
        await proxy.aclose()
        await owner.emergency_stop()
        await audit.aclose()
        if owner._timer is not None:
            await owner._timer
        server.close()
        if upstream_tasks:
            await asyncio.gather(*upstream_tasks, return_exceptions=True)
        await server.wait_closed()


async def connect(setup):
    endpoint = urlsplit(setup.endpoint)
    return await asyncio.open_connection(endpoint.hostname, endpoint.port)


async def raw_request(setup, payload):
    reader, writer = await connect(setup)
    try:
        writer.write(payload)
        await writer.drain()
        async with asyncio.timeout(3):
            return await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()


async def tunnel(
    setup, *, authorization=None, target=None, server_name="upstream.test", trust=True
):
    reader, writer = await connect(setup)
    target = target or f"upstream.test:{setup.port}"
    authorization = authorization or setup.access.authorization
    writer.write(
        f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\nProxy-Authorization: {authorization}\r\n\r\n".encode()
    )
    await writer.drain()
    response = await reader.readuntil(b"\r\n\r\n")
    if not response.startswith(b"HTTP/1.1 200"):
        writer.close()
        await writer.wait_closed()
        return response, None, None
    context = (
        ssl.create_default_context(cafile=str(setup.proxy.ca_certificate))
        if trust
        else ssl.create_default_context()
    )
    try:
        await writer.start_tls(context, server_hostname=server_name, ssl_handshake_timeout=2)
    except BaseException:
        writer.close()
        try:
            await writer.wait_closed()
        except (ssl.SSLError, ConnectionError):
            pass
        raise
    return response, reader, writer


@pytest.mark.asyncio
async def test_authentication_is_required_and_challenge_is_not_stripped(setup):
    response = await raw_request(
        setup, b"GET http://upstream.test/allowed HTTP/1.1\r\nHost: upstream.test\r\n\r\n"
    )
    assert response.startswith(b"HTTP/1.1 407")
    assert b'proxy-authenticate: Basic realm="Koder sandbox"' in response
    assert not setup.gate.requests and not setup.upstream_requests


@pytest.mark.asyncio
async def test_http_forwarding_strips_proxy_and_connection_named_headers(setup):
    target = f"http://upstream.test:{setup.port}/allowed"
    request = f"GET {target} HTTP/1.1\r\nHost: upstream.test:{setup.port}\r\nProxy-Authorization: {setup.access.authorization}\r\nConnection: X-Local\r\nX-Local: remove-me\r\n\r\n"
    response = await raw_request(setup, request.encode())
    assert response.startswith(b"HTTP/1.1 200") and response.endswith(b"upstream-response")
    headers = dict(setup.upstream_requests[0][0].headers)
    assert b"proxy-authorization" not in headers and b"x-local" not in headers
    assert headers[b"authorization"] == b"Bearer synthetic-business-secret"
    assert b"synthetic-business-secret" not in response


@pytest.mark.asyncio
async def test_connect_is_inspected_and_inner_method_path_body_reach_gate(setup):
    _, reader, writer = await tunnel(setup)
    writer.write(
        f"POST /allowed HTTP/1.1\r\nHost: upstream.test:{setup.port}\r\nContent-Length: 5\r\n\r\nhello".encode()
    )
    await writer.drain()
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    assert response.startswith(b"HTTP/1.1 200")
    intent = setup.gate.requests[0]
    assert intent.method == "POST" and intent.body == b"hello"
    assert intent.url == f"https://upstream.test:{setup.port}/allowed"
    assert intent.via_proxy


@pytest.mark.asyncio
async def test_connect_cannot_bypass_inner_policy_or_change_origin(setup):
    for path, host, expected in [
        ("/denied", f"upstream.test:{setup.port}", 403),
        ("/allowed", "other.test", 403),
    ]:
        _, reader, writer = await tunnel(setup)
        writer.write(f"GET {path} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode())
        await writer.drain()
        response = await reader.read()
        writer.close()
        await writer.wait_closed()
        assert response.startswith(f"HTTP/1.1 {expected}".encode())
    assert not setup.upstream_requests


@pytest.mark.asyncio
async def test_proxy_ca_is_private_ephemeral_and_client_must_trust_it(setup):
    certificate = setup.proxy.ca_certificate
    directory = certificate.parent
    assert directory.stat().st_mode & 0o777 == 0o700
    assert certificate.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ssl.SSLCertVerificationError):
        await tunnel(setup, trust=False)
    with pytest.raises((ssl.SSLError, ConnectionError)):
        await tunnel(setup, server_name="other.test")
    for path in directory.iterdir():
        assert path.stat().st_mode & 0o077 == 0
    await setup.proxy.aclose()
    assert not directory.exists()


@pytest.mark.asyncio
async def test_owner_revocation_closes_tls_connection_and_cancels_waiter(setup):
    entered, release = asyncio.Event(), asyncio.Event()
    setup.gate.pause = (entered, release)
    _, reader, writer = await tunnel(setup)
    writer.write(f"GET /allowed HTTP/1.1\r\nHost: upstream.test:{setup.port}\r\n\r\n".encode())
    await writer.drain()
    await entered.wait()
    setup.owner.revoke_access("credential_revoked")
    async with asyncio.timeout(2):
        assert await reader.read() == b""
    writer.close()
    await writer.wait_closed()
    assert not setup.upstream_requests
    await setup.owner.clear_lock("credential_revoked")
    response, _, _ = await tunnel(setup)
    assert response.startswith(b"HTTP/1.1 407")


@pytest.mark.asyncio
@pytest.mark.parametrize("outer_tls", [False, True])
async def test_real_curl_uses_proxy_environment_and_runtime_ca(
    setup, python_child_environment, tmp_path, outer_tls
):
    curl = shutil.which("curl")
    if curl is None:
        pytest.skip("curl is required for the real proxy client acceptance")
    if outer_tls:
        await setup.proxy.aclose()
        setup.proxy = ProxyServer(setup.gate, tls=True)
        setup.endpoint = await setup.proxy.start()
    endpoint = urlsplit(setup.endpoint)
    proxy_url = f"{endpoint.scheme}://{quote(setup.access.username)}:{quote(setup.access.password)}@{endpoint.netloc}"
    environment = dict(python_child_environment)
    environment.update(
        http_proxy=proxy_url,
        https_proxy=proxy_url,
        HTTP_PROXY=proxy_url,
        HTTPS_PROXY=proxy_url,
        ALL_PROXY="",
        all_proxy="",
        NO_PROXY="",
        no_proxy="",
        CURL_CA_BUNDLE=str(setup.proxy.ca_certificate),
    )
    arguments = [
        curl,
        "--silent",
        "--show-error",
        "--max-time",
        "5",
        "--proxy-cacert",
        str(setup.proxy.ca_certificate),
        f"https://upstream.test:{setup.port}/allowed",
    ]
    assert all(setup.access.password not in argument for argument in arguments)
    process = await asyncio.create_subprocess_exec(
        *arguments,
        cwd=tmp_path,
        env=environment,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    assert process.returncode == 0, stderr.decode()
    assert stdout == b"upstream-response"
    assert setup.gate.requests[0].via_proxy
    assert len(setup.upstream_requests) == 1


@pytest.mark.asyncio
async def test_tls_proxy_advertised_ip_uses_same_private_loopback_listener(setup):
    advertised = "0.250.250.254"
    proxy = ProxyServer(setup.gate, tls=True, advertised_host=advertised)
    endpoint = urlsplit(await proxy.start())
    assert endpoint.scheme == "https" and endpoint.hostname == advertised
    assert proxy._server.sockets[0].getsockname()[0] == "127.0.0.1"
    context = ssl.create_default_context(cafile=str(proxy.ca_certificate))
    try:
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", endpoint.port, ssl=context, server_hostname=advertised
        )
        writer.write(b"GET http://upstream.test/allowed HTTP/1.1\r\nHost: upstream.test\r\n\r\n")
        await writer.drain()
        assert (await reader.read()).startswith(b"HTTP/1.1 407")
        writer.close()
        await writer.wait_closed()
    finally:
        await proxy.aclose()


@pytest.mark.asyncio
async def test_real_gate_vault_proxy_curl_secret_injection_and_revocation(
    setup, tmp_path, python_child_environment
):
    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.harness.sandbox.config import (
        CredentialBinding,
        NetworkConfig,
        NetworkRule,
        StageNetworkPolicy,
    )
    from koder_agent.harness.sandbox.egress import EgressGate

    curl = shutil.which("curl")
    if curl is None:
        pytest.skip("curl is required for full gate proxy acceptance")
    vault = SecretStore(tmp_path / "real-gate-vault/vault.enc")
    await vault.unlock(UnlockSource.passphrase(b"synthetic test-only passphrase"))
    ref = SecretRef("upstream/test")
    secret = "synthetic-gate-business-secret"
    await vault.put(CredentialRecord(ref, secret))
    network = NetworkConfig(
        run=StageNetworkPolicy(
            mode="restricted",
            allowed_hosts=("upstream.test",),
            rules=(
                NetworkRule(
                    "api",
                    "upstream.test",
                    port=setup.port,
                    methods=("GET",),
                    path_prefixes=("/allowed",),
                    allowed_networks=("127.0.0.1/32",),
                ),
            ),
        ),
        transport="proxy",
    )
    config = SandboxConfigV1(
        network=network,
        credentials=(
            CredentialBinding(
                "token", "sandbox_env", ref.uri, ("upstream.test",), ("run",), env="TOKEN"
            ),
        ),
    )
    audit = EventLog(tmp_path / "full-gate-audit.sqlite")

    async def terminate():
        return StopResult("confirmed-deleted", "synthetic")

    owner = WorkspaceControl(
        WorkspaceIdentity("full-runtime", "session", "node", "generation"),
        ExecutionPlan("test", "full-policy", config, "ForcedProxy"),
        audit=audit,
        persist=done,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)

    async def resolver(_host, _port):
        return ("127.0.0.1",)

    gate = EgressGate(vault, ssl_context=setup.gate.tls, resolver=resolver)
    proxy = ProxyServer(gate, tls=True)
    try:
        endpoint = urlsplit(await proxy.start())
        access = await gate.prepare_phase_access(owner)
        environment = dict(python_child_environment)
        proxy_url = f"https://{access.username}:{access.password}@{endpoint.netloc}"
        environment.update(
            https_proxy=proxy_url,
            HTTPS_PROXY=proxy_url,
            ALL_PROXY="",
            all_proxy="",
            NO_PROXY="",
            no_proxy="",
            CURL_CA_BUNDLE=str(proxy.ca_certificate),
        )
        arguments = [
            curl,
            "--silent",
            "--show-error",
            "--max-time",
            "5",
            "--proxy-cacert",
            str(proxy.ca_certificate),
            "--config",
            "-",
            f"https://upstream.test:{setup.port}/allowed",
        ]

        async def call():
            process = await asyncio.create_subprocess_exec(
                *arguments,
                cwd=tmp_path,
                env=environment,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate(
                f'header = "Authorization: Bearer {access.env["TOKEN"]}"\n'.encode()
            )
            return process.returncode, stdout, stderr

        code, stdout, stderr = await call()
        assert code == 0, stderr.decode()
        assert stdout == b"upstream-response"
        received = dict(setup.upstream_requests[-1][0].headers)
        assert received[b"authorization"].decode() == f"Bearer {secret}"
        assert b"proxy-authorization" not in received
        assert secret not in repr(access) and all(
            secret not in value for value in environment.values()
        )
        assert secret not in " ".join(arguments)
        await vault.lock()
        code, stdout, stderr = await call()
        assert code != 0 and b"upstream-response" not in stdout
        assert len(setup.upstream_requests) == 1
        assert secret.encode() not in audit.path.read_bytes()
    finally:
        await proxy.aclose()
        await gate.aclose()
        await owner.emergency_stop()
        await audit.aclose()
        if owner._timer is not None:
            await owner._timer
        await vault.lock()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,status",
    [
        ("GET http://upstream.test/allowed HTTP/1.1\r\nHost: other.test\r\n", 400),
        (
            "GET http://upstream.test/allowed HTTP/1.1\r\nHost: upstream.test\r\nUpgrade: websocket\r\n",
            501,
        ),
        (
            "GET http://upstream.test/allowed HTTP/1.1\r\nHost: upstream.test\r\nX-Duplicate: a\r\nX-Duplicate: b\r\n",
            400,
        ),
        (
            "CONNECT upstream.test:443 HTTP/1.1\r\nHost: upstream.test:443\r\nContent-Length: 1\r\n",
            400,
        ),
    ],
)
async def test_unsupported_or_ambiguous_requests_are_never_forwarded(setup, payload, status):
    payload += f"Proxy-Authorization: {setup.access.authorization}\r\n\r\n"
    response = await raw_request(setup, payload.encode())
    assert response.startswith(f"HTTP/1.1 {status}".encode())
    assert not setup.gate.requests


@pytest.mark.asyncio
async def test_body_limit_and_slow_header_deadline_are_bounded(setup):
    setup.proxy.body_bytes = 4
    request = f"POST http://upstream.test:{setup.port}/allowed HTTP/1.1\r\nHost: upstream.test:{setup.port}\r\nProxy-Authorization: {setup.access.authorization}\r\nContent-Length: 5\r\n\r\nhello"
    assert (await raw_request(setup, request.encode())).startswith(b"HTTP/1.1 413")
    setup.proxy.request_timeout = 0.03
    response = await raw_request(setup, b"GET / HTTP/1.1\r\n")
    assert response.startswith(b"HTTP/1.1 408")
    assert not setup.gate.requests


@pytest.mark.asyncio
async def test_close_joins_idle_connection_and_repeated_close(setup):
    reader, writer = await connect(setup)
    writer.write(b"GET / HTTP/1.1\r\n")
    await writer.drain()
    await asyncio.sleep(0)
    async with asyncio.timeout(2):
        await setup.proxy.aclose()
    try:
        assert await reader.read() == b""
    except ConnectionResetError:
        pass  # Closing an unread TCP request may send RST rather than EOF.
    writer.close()
    try:
        await writer.wait_closed()
    except ConnectionResetError:
        pass
    assert not setup.proxy._connections
    await setup.proxy.aclose()


@pytest.mark.asyncio
async def test_paired_loopback_authenticates_both_endpoints_and_closes_idle_stream(setup):
    proxy = ProxyServer(setup.gate, tls=True, dual_loopback=True)
    endpoint = urlsplit(await proxy.start())
    context = ssl.create_default_context(cafile=str(proxy.ca_certificate))
    try:
        for host in ("127.0.0.1", "::1"):
            reader, writer = await asyncio.open_connection(
                host, endpoint.port, ssl=context, server_hostname="127.0.0.1"
            )
            writer.write(b"CONNECT upstream.test:443 HTTP/1.1\r\nHost: upstream.test:443\r\n\r\n")
            await writer.drain()
            assert (await reader.read()).startswith(b"HTTP/1.1 407")
            writer.close()
            await writer.wait_closed()
        reader, writer = await asyncio.open_connection(
            "::1", endpoint.port, ssl=context, server_hostname="127.0.0.1"
        )
        writer.write(b"GET / HTTP/1.1\r\n")
        await writer.drain()
        async with asyncio.timeout(2):
            await proxy.aclose()
        with suppress(ConnectionError):
            assert await reader.read() == b""
        writer.close()
        with suppress(ConnectionError):
            await writer.wait_closed()
        assert not setup.gate.requests
    finally:
        await proxy.aclose()


@pytest.mark.asyncio
async def test_paired_loopback_failure_releases_the_partial_listener(setup):
    with socket.socket(socket.AF_INET6) as occupied:
        occupied.bind(("::1", 0))
        occupied.listen(1)
        port = occupied.getsockname()[1]
        proxy = ProxyServer(setup.gate, tls=True, port=port, dual_loopback=True)
        with pytest.raises(OSError):
            await proxy.start()
        await proxy.aclose()
        with socket.socket() as available:
            available.bind(("127.0.0.1", port))
        assert proxy._directory is None


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_close_the_shared_proxy_start(setup, monkeypatch):
    runtime = SandboxControlRuntime(vault=object())
    runtime._egress = setup.gate
    entered, release = asyncio.Event(), asyncio.Event()
    created = []
    original = ProxyServer._start

    async def delayed(proxy):
        created.append(proxy)
        entered.set()
        await release.wait()
        return await original(proxy)

    monkeypatch.setattr(ProxyServer, "_start", delayed)
    first = asyncio.create_task(runtime.proxy_for("127.0.0.1", dual_loopback=True))
    await entered.wait()
    second = asyncio.create_task(runtime.proxy_for("127.0.0.1", dual_loopback=True))
    await asyncio.sleep(0)
    first.cancel()
    await asyncio.sleep(0)
    release.set()
    try:
        with pytest.raises(asyncio.CancelledError):
            await first
        proxy = await second
        assert (await proxy.start()).startswith("https://127.0.0.1:")
        assert await runtime.proxy_for("127.0.0.1", dual_loopback=True) is proxy
    finally:
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
        for proxy in created:
            await proxy.aclose()


@pytest.mark.asyncio
async def test_continue_and_chunked_body_are_bounded_and_decoded(setup):
    reader, writer = await connect(setup)
    header = f"POST http://upstream.test:{setup.port}/allowed HTTP/1.1\r\nHost: upstream.test:{setup.port}\r\nProxy-Authorization: {setup.access.authorization}\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n"
    writer.write(header.encode())
    await writer.drain()
    response = await reader.readuntil(b"\r\n\r\n")
    assert response.startswith(b"HTTP/1.1 100")
    writer.write(b"5\r\nhello\r\n0\r\n\r\n")
    await writer.drain()
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    assert response.startswith(b"HTTP/1.1 200")
    assert setup.gate.requests[0].body == b"hello"
    headers = dict(setup.upstream_requests[0][0].headers)
    assert b"transfer-encoding" not in headers and b"expect" not in headers
    assert headers[b"content-length"] == b"5"


@pytest.mark.asyncio
async def test_connect_never_allows_plaintext_or_second_proxy_identity(setup):
    _, reader, writer = await tunnel(setup)
    writer.write(
        f"GET /allowed HTTP/1.1\r\nHost: upstream.test:{setup.port}\r\nProxy-Authorization: Basic Zm9vOmJhcg==\r\n\r\n".encode()
    )
    await writer.drain()
    assert (await reader.read()).startswith(b"HTTP/1.1 407")
    writer.close()
    await writer.wait_closed()
    reader, writer = await connect(setup)
    writer.write(
        f"CONNECT upstream.test:{setup.port} HTTP/1.1\r\nHost: upstream.test:{setup.port}\r\nProxy-Authorization: {setup.access.authorization}\r\n\r\n".encode()
    )
    await writer.drain()
    assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200")
    writer.write(b"GET /allowed HTTP/1.1\r\nHost: upstream.test\r\n\r\n")
    await writer.drain()
    try:
        async with asyncio.timeout(2):
            assert await reader.read() == b""
    except ConnectionResetError:
        pass
    writer.close()
    try:
        await writer.wait_closed()
    except ConnectionResetError:
        pass
    assert not setup.upstream_requests


@pytest.mark.asyncio
async def test_connection_count_is_bounded_before_authentication(setup):
    setup.proxy.maximum_connections = 1
    first_reader, first_writer = await connect(setup)
    first_writer.write(b"GET / HTTP/1.1\r\n")
    await first_writer.drain()
    await asyncio.sleep(0)
    second_reader, second_writer = await connect(setup)
    async with asyncio.timeout(2):
        assert await second_reader.read() == b""
    assert len(setup.proxy._connections) == 1
    first_writer.close()
    second_writer.close()
    await asyncio.gather(
        first_writer.wait_closed(), second_writer.wait_closed(), return_exceptions=True
    )
    assert not setup.gate.requests


@pytest.mark.asyncio
async def test_proxy_close_remains_owned_through_repeated_cancellation(setup, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    original = setup.proxy._close

    async def waiting():
        entered.set()
        await release.wait()
        await original()

    monkeypatch.setattr(setup.proxy, "_close", waiting)
    task = asyncio.create_task(setup.proxy.aclose())
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert setup.proxy._close_task.done() and not setup.proxy._connections
    await setup.proxy.aclose()


def test_remote_plaintext_listener_is_rejected():
    for host in ("0.0.0.0", "::", "192.0.2.1", "localhost"):
        with pytest.raises(ValueError, match="loopback"):
            ProxyServer(None, host=host)

    with pytest.raises(ValueError, match="explicit TLS routing"):
        ProxyServer(None, host="0.0.0.0", tls=True)
    proxy = ProxyServer(None, host="0.0.0.0", tls=True, advertised_host="192.0.2.1")
    assert proxy.host == "0.0.0.0" and proxy.advertised_host == "192.0.2.1"
    assert proxy._server is None


def test_certificate_cache_is_bounded_without_a_total_host_visit_limit(tmp_path):
    from datetime import datetime, timedelta, timezone

    from koder_agent.harness.sandbox.proxy import _RuntimeCA

    ca = _RuntimeCA(tmp_path, maximum_hosts=1)
    first = ca.context("first.example")
    second = ca.context("second.example")
    assert first is not second and len(ca.contexts) == 1
    assert ca.context("first.example") is not second
    assert list(tmp_path.glob("*.pem")) == [ca.ca_certificate]
    assert ca.expires > datetime.now(timezone.utc) + timedelta(days=2)
