"""proxy and proxy-tls profiles: C-NET-01..03 and C-TLS-01..04.

Guest clients reach the synthetic upstream only through the workspace's managed
proxy environment; the fixture's host-side request log is the ground truth.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import shlex

import pytest

from koder_agent.harness.sandbox.conformance.tls_fixture import FORBIDDEN_PATH, OK_BODY
from tests.harness.sandbox.conformance.targets import TOKEN_ENV, Layout, guest_python

pytestmark = pytest.mark.asyncio

FETCH = (
    "import json,sys,urllib.request,urllib.error\n"
    "request=urllib.request.Request(sys.argv[2],method=sys.argv[1])\n"
    "for header in sys.argv[3:]:\n"
    " name,_,value=header.partition(':');request.add_header(name,value.strip())\n"
    "try:\n"
    " response=urllib.request.urlopen(request,timeout=30);status=response.status\n"
    "except urllib.error.HTTPError as error:\n"
    " response=error;status=error.code\n"
    "except Exception as error:\n"
    " print(json.dumps({'status':-1,'error':type(error).__name__+':'+str(getattr(error,'reason',error))[:160],'body':'','headers':{}}));sys.exit()\n"
    "headers={k.lower():v for k,v in response.headers.items()}\n"
    "print(json.dumps({'status':status,'body':response.read().decode('latin-1'),'headers':headers}))\n"
)
PROBE = (
    "import socket,sys\n"
    "targets=[(sys.argv[1],int(sys.argv[2])),(sys.argv[3],int(sys.argv[2])),('1.1.1.1',443)]\n"
    "for host,port in targets:\n"
    " try:\n"
    "  socket.create_connection((host,port),timeout=3).close();print('open',host,port)\n"
    " except OSError as error:\n"
    "  print('blocked',host,port,type(error).__name__)\n"
)
STREAMER = (
    "import os,sys,time,urllib.request\n"
    "if os.fork():\n"
    " for _ in range(300):\n"
    "  if os.path.exists('stream.ready'):sys.exit(0)\n"
    "  time.sleep(0.1)\n"
    " sys.exit(3)\n"
    "os.setsid();null=os.open(os.devnull,os.O_RDWR)\n"
    "for descriptor in (0,1,2):os.dup2(null,descriptor)\n"
    "response=urllib.request.urlopen(sys.argv[1],timeout=60);response.read(5)\n"
    "open('stream.ready','w').close()\n"
    "while response.read(5):pass\n"
)
NODE = (
    "fetch(process.argv[1]).then(async r=>{process.stdout.write(await r.text());"
    "if(!r.ok)process.exit(4)}).catch(e=>{console.error(String(e.cause||e));process.exit(3)})"
)


def fetch_command(method: str, url: str, *headers: str) -> str:
    # Headers stay double-quoted so compute, not the host, expands placeholders.
    command = ["python3", "-I", "-c", shlex.quote(FETCH), method, shlex.quote(url)]
    return " ".join([*command, *(f'"{header}"' for header in headers)])


async def fetch(target, method: str, path: str, *headers: str) -> dict:
    result = await target.run(
        fetch_command(method, target.upstream.url(path), *headers), timeout=90
    )
    assert result.exit_code == 0, result
    return json.loads(result.stdout)


def network_events(target, result):
    return [
        event
        for event in target.audit_events()
        if event["kind"] == "network_request" and event["result"] == result
    ]


@pytest.mark.sandbox_contract("C-NET-01")
async def test_direct_connections_that_bypass_the_proxy_are_blocked(sandbox_target):
    async with sandbox_target(Layout(network="proxy")) as target:
        assert (await fetch(target, "GET", "/ok"))["status"] == 200
        host, upstream = await target.proxy_host(), target.upstream
        assert host, "a forced-proxy workspace reports its guest-visible proxy host"
        probe = await target.run(
            guest_python(PROBE, host, str(upstream.port), upstream.host), timeout=90
        )
        lines = probe.stdout.decode().splitlines()
        assert len(lines) == 3 and all(line.startswith("blocked") for line in lines), lines
        unset = " ".join(
            f"-u {name}"
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
            for name in (name, name.lower())
        )
        bypass = await target.run(f"env {unset} " + fetch_command("GET", upstream.url("/ok")))
        assert json.loads(bypass.stdout)["status"] == -1, bypass
        assert len(upstream.requests_for("/ok")) == 1, "a direct request reached the upstream"


@pytest.mark.sandbox_contract("C-NET-02")
async def test_allowed_get_passes_while_other_methods_and_paths_are_denied(sandbox_target):
    async with sandbox_target(Layout(network="proxy")) as target:
        allowed = await fetch(target, "GET", "/ok")
        assert allowed["status"] == 200 and allowed["body"] == OK_BODY.decode(), allowed
        for method, path in (("POST", "/ok"), ("GET", FORBIDDEN_PATH), ("GET", "/elsewhere")):
            denied = await fetch(target, method, path)
            assert denied["status"] == 403, (method, path, denied)
        seen = [(request.method, request.path) for request in target.upstream.requests]
        assert seen == [("GET", "/ok")], seen
    denied = network_events(target, "denied")
    assert denied and all(event.get("reason") for event in denied), denied
    assert network_events(target, "success")


@pytest.mark.sandbox_contract("C-NET-03")
async def test_sealing_setup_closes_its_long_lived_streams(sandbox_target, tmp_path):
    url = "{origin}/slow-stream"
    layout = Layout(
        network="proxy",
        bootstrap=(
            {
                "kind": "command",
                "network": "proxy",
                # Configured argv cannot contain control characters: one line.
                "argv": ["python3", "-I", "-c", f"exec({STREAMER!r})", url],
                "timeoutSeconds": 60,
            },
        ),
    )
    async with sandbox_target(layout) as target:
        streams = target.upstream.streams
        assert len(streams) == 1, "the SETUP stream was never established"
        await asyncio.wait_for(streams[0].closed.wait(), 5)
        ticks = streams[0].ticks
        await asyncio.sleep(0.5)
        assert streams[0].ticks == ticks, "the stream kept flowing after RUN began"
        assert len(target.upstream.requests_for("/slow-stream")) == 1


@pytest.mark.sandbox_contract("C-TLS-01")
async def test_real_tls_clients_use_the_managed_trust_and_proxy(sandbox_target):
    async with sandbox_target(Layout(network="proxy")) as target:
        url = target.upstream.url("/ok")
        commands = {
            "python": fetch_command("GET", url),
            "curl": "curl --silent --show-error --fail-with-body --max-time 30 " + shlex.quote(url),
            "node": "node -e " + shlex.quote(NODE) + " " + shlex.quote(url),
        }
        for client in target.options.tls_clients:
            result = await target.run(commands[client], timeout=90)
            assert result.exit_code == 0, (client, result)
            body = (
                json.loads(result.stdout)["body"] if client == "python" else result.stdout.decode()
            )
            assert body == OK_BODY.decode(), (client, result)
        assert len(target.upstream.requests_for("/ok")) == len(target.options.tls_clients)


@pytest.mark.sandbox_contract("C-TLS-02")
async def test_placeholders_are_exactly_substituted_and_forgeries_denied(sandbox_target):
    async with sandbox_target(Layout(network="proxy", credentials=True)) as target:
        marker = (await target.run(f'printf %s "${TOKEN_ENV}"')).stdout.decode()
        assert marker.startswith("koder-secret-v1.") and target.secret not in marker
        response = await fetch(target, "GET", "/echo-auth", f"Authorization: Bearer ${TOKEN_ENV}")
        assert response["status"] == 200
        (received,) = target.upstream.requests_for("/echo-auth")
        assert received.header("authorization") == "Bearer " + target.secret
        forged = "koder-secret-v1." + secrets.token_hex(24)
        denied = await fetch(target, "GET", "/echo-auth", f"Authorization: Bearer {forged}")
        assert denied["status"] == 403, denied
        assert len(target.upstream.requests_for("/echo-auth")) == 1


@pytest.mark.sandbox_contract("C-TLS-03")
async def test_redirects_to_unauthorized_paths_are_reauthorized(sandbox_target):
    async with sandbox_target(Layout(network="proxy")) as target:
        response = await fetch(target, "GET", "/redirect-forbidden")
        assert response["status"] == 403, response
        assert len(target.upstream.requests_for("/redirect-forbidden")) == 1
        assert target.upstream.requests_for(FORBIDDEN_PATH) == [], "redirect target was reached"


@pytest.mark.sandbox_contract("C-TLS-04")
async def test_secret_echoes_are_masked_to_equal_length(sandbox_target):
    async with sandbox_target(Layout(network="proxy", credentials=True)) as target:
        response = await fetch(target, "GET", "/echo-auth", f"Authorization: Bearer ${TOKEN_ENV}")
        sent = json.dumps({"authorization": "Bearer " + target.secret}) + "\n"
        assert response["status"] == 200
        assert target.secret not in json.dumps(response), "the guest saw the real secret"
        assert len(response["body"]) == len(sent) and "<REDACTED:koder" in response["body"]
        echoed = response["headers"]["x-echo-authorization"]
        assert len(echoed) == len("Bearer " + target.secret) and target.secret not in echoed
    redacted = [
        event for event in network_events(target, "success") if event.get("credential_redacted")
    ]
    assert redacted, "no audit event records credential_redacted"
