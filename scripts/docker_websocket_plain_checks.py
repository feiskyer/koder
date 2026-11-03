"""Synthetic plain WebSocket clients behind the owned TLS proxy and gateway."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import importlib.metadata
import json
from contextlib import asynccontextmanager
from pathlib import Path

from docker_gateway_checks import CLIENT as GATEWAY_CLIENT
from docker_gateway_checks import gateway_upstream, verify_gateway
from docker_websocket_checks import BINARY, FRAGMENTS, TEXT, copy_websocket_package

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

ENTRIES = ("proxy-connect", "gateway", "absolute")
PATH = "/allowed/websocket"
MARKER = "/workspace/repo/websocket-plain-ready"

CLIENT = r"""
import sys
sys.dont_write_bytecode = True
import asyncio
import base64
import hashlib
import json
import os
import ssl
from pathlib import Path
from urllib.parse import unquote, urlsplit
import websockets
import websockets.frames
from websockets.asyncio.client import connect
from websockets.client import ClientProtocol
from websockets.exceptions import ConnectionClosed, InvalidProxyStatus, InvalidStatus
from websockets.frames import OP_BINARY, OP_CLOSE, OP_CONT, OP_PONG, OP_TEXT
from websockets.http11 import Response
from websockets.uri import parse_uri

settings = __SETTINGS__
entries = ("proxy-connect", "gateway", "absolute")
operation = sys.argv[1] if len(sys.argv) > 1 else "all"
selected = sys.argv[2] if len(sys.argv) > 2 else "proxy-connect"
proxy = urlsplit(os.environ["HTTPS_PROXY"])
routes = json.loads(os.environ["KODER_GATEWAY_ROUTES"])
route = routes[settings["rule"]]
assert proxy.scheme == "https" and route["base_url"].startswith("https://")
assert Path(websockets.__file__).resolve().is_relative_to(Path(__file__).resolve().parent / "websockets")
assert websockets.frames.apply_mask.__module__ == "websockets.utils"

def trust():
    context = ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
    context.set_alpn_protocols(["http/1.1"])
    return context

class Absolute:
    def __init__(self, reader, writer, uri, authorization):
        self.reader, self.writer = reader, writer
        self.codec = ClientProtocol(parse_uri(uri), extensions=None, max_size=65536)
        self.pending = []
        request = self.codec.connect()
        request.path = uri.replace("ws://", "http://", 1)
        request.headers["Proxy-Authorization"] = authorization
        self.codec.send_request(request)

    async def flush(self):
        for data in self.codec.data_to_send():
            if data:
                self.writer.write(data)
        await self.writer.drain()

    async def event(self):
        while not self.pending:
            data = await self.reader.read(16384)
            assert data, "absolute client closed before expected response"
            self.codec.receive_data(data)
            self.pending.extend(self.codec.events_received())
            await self.flush()
        return self.pending.pop(0)

    async def send(self, value):
        if isinstance(value, str):
            self.codec.send_text(value.encode())
        else:
            self.codec.send_binary(value)
        await self.flush()

    async def recv(self):
        data, opcode = bytearray(), None
        while True:
            frame = await self.event()
            if frame.opcode in (OP_TEXT, OP_BINARY, OP_CONT):
                opcode = frame.opcode if opcode is None else opcode
                data.extend(frame.data)
                if frame.fin:
                    return data.decode() if opcode == OP_TEXT else bytes(data)
            else:
                assert frame.opcode != OP_CLOSE, "unexpected close"

    async def fragments(self):
        self.codec.send_text(settings["fragments"][0].encode(), fin=False)
        self.codec.send_ping(b"fragment-ping")
        await self.flush()
        while (await self.event()).opcode != OP_PONG:
            pass
        for index, piece in enumerate(settings["fragments"][1:], 1):
            self.codec.send_continuation(piece.encode(), fin=index == len(settings["fragments"])-1)
            await self.flush()

    async def close(self):
        self.codec.send_close(1000, "fixture complete")
        await self.flush()
        while (await self.event()).opcode != OP_CLOSE:
            pass
        return self.codec.close_rcvd.code

async def conversation(ws, result, *, raw=False):
    if operation == "stream":
        assert not raw
        await ws.send("first")
        assert await ws.recv() == "first"
        result["messages"] = [{"type":"text", "data":"first"}]
        result["first_received"] = True
        Path(settings["marker"]).write_text("first")
        try:
            await ws.recv()
        except ConnectionClosed:
            pass
        else:
            raise AssertionError("unexpected data after lock")
        await ws.wait_closed()
        result.update(closed=True, close_code=ws.close_code)
        return
    await ws.send(settings["text"])
    text = await ws.recv()
    assert text == settings["text"]
    binary = base64.b64decode(settings["binary"])
    await ws.send(binary)
    received = await ws.recv()
    assert received == binary
    if raw:
        await ws.fragments()
    else:
        async def fragments():
            yield settings["fragments"][0]
            await asyncio.wait_for(await ws.ping(b"fragment-ping"), 2)
            for piece in settings["fragments"][1:]:
                yield piece
        await ws.send(fragments())
    fragmented = await ws.recv()
    assert fragmented == "".join(settings["fragments"])
    result["messages"] = [
        {"type":"text", "data":text},
        {"type":"binary", "base64":base64.b64encode(received).decode()},
        {"type":"text", "data":fragmented},
    ]
    result["fragment_ping_pong"] = True
    if raw:
        code = await ws.close()
    else:
        await ws.close(1000, "fixture complete")
        await ws.wait_closed()
        code = ws.close_code
    assert code == 1000
    result.update(closed=True, close_code=code)

async def run(entry):
    path = settings["path"] + "?case=" + entry + "-" + operation
    uri = "ws://" + settings["host"] + ":" + str(settings["port"]) + path
    result = {"entry":entry,"uid":os.getuid(),"http_status":0,"http_connect":None,
              "messages":[],"closed":False,"origin_scheme":"http",
              "connection_attempts":1,"automatic_reconnect":False}
    try:
        if entry == "absolute":
            reader, writer = await asyncio.open_connection(
                proxy.hostname, proxy.port, ssl=trust(), server_hostname=proxy.hostname)
            try:
                result["control_tls_version"] = writer.get_extra_info("ssl_object").version()
                auth = base64.b64encode((unquote(proxy.username)+":"+unquote(proxy.password)).encode()).decode()
                ws = Absolute(reader, writer, uri, "Basic " + auth)
                await ws.flush()
                response = await ws.event()
                assert isinstance(response, Response)
                result["http_status"] = response.status_code
                if response.status_code == 101:
                    assert operation != "stale"
                    await conversation(ws, result, raw=True)
            finally:
                writer.close()
                await writer.wait_closed()
        else:
            options = {"compression":None,"ping_interval":None,"open_timeout":3,"close_timeout":1}
            if entry == "gateway":
                uri = route["base_url"].replace("https://","wss://",1) + path.lstrip("/")
                options.update(proxy=None, ssl=trust(), additional_headers=route["headers"])
            else:
                options.update(proxy=os.environ["HTTPS_PROXY"], proxy_ssl=trust())
            async with connect(uri, **options) as ws:
                result["http_status"] = ws.response.status_code
                result["control_tls_version"] = ws.transport.get_extra_info("ssl_object").version()
                assert result["http_status"] == 101 and operation != "stale"
                await conversation(ws, result)
    except InvalidProxyStatus as error:
        result["http_connect"] = error.response.status_code
    except InvalidStatus as error:
        result["http_status"] = error.response.status_code
    return result

async def main():
    async with asyncio.timeout(15):
        selected_entries = entries if operation in ("all", "stale") else (selected,)
        results = [await run(entry) for entry in selected_entries]
        print(json.dumps({"uid":os.getuid(),"results":results,"python":sys.version,
                          "websockets":websockets.__version__,
                          "client_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}))

asyncio.run(main())
"""


def websocket_plain_client_source(port, *, host="public.test", gateway_rule_id="public"):
    return CLIENT.replace(
        "__SETTINGS__",
        repr(
            {
                "host": host,
                "port": port,
                "rule": gateway_rule_id,
                "path": PATH,
                "marker": MARKER,
                "text": TEXT,
                "binary": base64.b64encode(BINARY).decode(),
                "fragments": FRAGMENTS,
            }
        ),
    )


async def verify_websocket_plain(
    *, base, workspace, report, client, run_as=None, evidence_output=None
):
    from aiohttp import WSMsgType, web

    state = {}
    requests = report["websocket_plain_upstream"] = []
    repository = Path(__file__).resolve().parents[1]
    sources = [
        "scripts/docker_websocket_plain_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in ("proxy", "egress", "gateway", "websocket", "control", "sdk_binding")
        ],
    ]
    report["websocket_plain_runtime"] = {
        "versions": {name: importlib.metadata.version(name) for name in ("websockets", "aiohttp")},
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
    }

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    def handler_factory(peer, default):
        async def handle(request):
            if request.host != f"public.test:{peer.http_port}":
                return await default(request)
            record = {
                "path": request.path_qs,
                "method": request.method,
                "origin_tls": request.transport.get_extra_info("ssl_object") is not None,
                "authorization": "Authorization" in request.headers,
                "proxy_authorization": "Proxy-Authorization" in request.headers,
                "gateway_authorization": "X-Koder-Gateway-Authorization" in request.headers,
                "messages": [],
                "closed": False,
            }
            requests.append(record)
            socket = web.WebSocketResponse(compress=False)
            await socket.prepare(request)
            record["status"] = socket.status
            try:
                async for message in socket:
                    if message.type == WSMsgType.TEXT:
                        record["messages"].append({"type": "text", "data": message.data})
                        await socket.send_str(message.data)
                    elif message.type == WSMsgType.BINARY:
                        record["messages"].append(
                            {"type": "binary", "base64": base64.b64encode(message.data).decode()}
                        )
                        await socket.send_bytes(message.data)
            finally:
                record.update(closed=socket.closed, close_code=socket.close_code)
            return socket

        return handle

    @asynccontextmanager
    async def upstream(base, report):
        async with gateway_upstream(
            base, report, handler_factory=handler_factory, http_host="public.test"
        ) as peer:
            state["peer"] = peer
            source = websocket_plain_client_source(peer.http_port)
            report["websocket_plain_client_sha256"] = hashlib.sha256(source.encode()).hexdigest()
            project = base / "project"
            (project / "websocket_plain_client.py").write_text(source)
            report["websocket_plain_package"] = copy_websocket_package(project)
            gateway_source = GATEWAY_CLIENT.replace(
                'assert set(routes) == {"api"}', 'assert set(routes) == {"api", "public"}'
            )
            (project / "gateway_client.py").write_text(
                "import os, sys\nfrom pathlib import Path\n"
                "if sys.argv[1] == 'stale':\n"
                "    os.execv(sys.executable, [sys.executable, "
                "str(Path(__file__).with_name('websocket_plain_client.py')), 'stale'])\n"
                + gateway_source
            )
            yield peer

    async def configured_workspace(name, **kwargs):
        network = copy.deepcopy(kwargs["network"])
        network["allowedHosts"].append("public.test")
        network["gatewayRules"].append("public")
        network["rules"].append(
            {
                "id": "public",
                "host": "public.test",
                "scheme": "http",
                "port": state["peer"].http_port,
                "methods": ["GET"],
                "pathPrefixes": ["/allowed"],
                "queryKeys": ["case"],
                "allowedNetworks": ["127.0.0.1/32"],
                "requestTimeoutSeconds": 10,
            }
        )
        kwargs["network"] = network
        report["websocket_plain_network"] = network
        return await workspace(name, **kwargs)

    @asynccontextmanager
    async def probe(runtime, peer, container, environment):
        result = await runtime.execute_owned_argv(
            ["python3", "websocket_plain_client.py", "all"], timeout=20
        )
        assert result.exit_code == 0, result.stderr
        normal = report["websocket_plain_normal"] = json.loads(result.stdout)
        assert normal["uid"] == (1000 if run_as else 0)
        assert [item["entry"] for item in normal["results"]] == list(ENTRIES)
        expected = [
            {"type": "text", "data": TEXT},
            {"type": "binary", "base64": base64.b64encode(BINARY).decode()},
            {"type": "text", "data": "".join(FRAGMENTS)},
        ]
        for item in normal["results"]:
            assert item["http_status"] == 101 and item["messages"] == expected
            assert item["fragment_ping_pong"] and item["closed"] and item["close_code"] == 1000
            assert item["control_tls_version"] in {"TLSv1.2", "TLSv1.3"}
        persist()
        task = asyncio.create_task(
            run_sync_owned(
                container.exec_run,
                ["python3", "/workspace/repo/websocket_plain_client.py", "stream"],
                user=run_as or "0",
                environment=environment,
                demux=True,
            )
        )
        try:
            async with asyncio.timeout(5):
                while True:
                    found = await run_sync_owned(
                        container.exec_run,
                        [
                            "python3",
                            "-c",
                            f"from pathlib import Path; print(Path({MARKER!r}).exists())",
                        ],
                        user=run_as or "0",
                        environment={},
                    )
                    if found.exit_code == 0 and found.output.strip() == b"True":
                        break
                    if task.done():
                        raise AssertionError((await task).output)
                    await asyncio.sleep(0.05)
            report["websocket_plain_stream"] = {
                "observer": "raw Docker exec bypasses command admission only",
                "first_before_lock": True,
            }
            persist()
            yield
        finally:
            result = await await_owned_task(task)
            stdout, stderr = (part or b"" for part in result.output)
            assert result.exit_code == 0, stderr
            value = json.loads(stdout)
            report["websocket_plain_stream"]["result"] = value
            (item,) = value["results"]
            assert item["first_received"] and item["closed"] and item["close_code"] != 1000
            assert item["messages"] == [{"type": "text", "data": "first"}]
            async with asyncio.timeout(3):
                while len(requests) != 4 or not all(item["closed"] for item in requests):
                    await asyncio.sleep(0.01)
            state["before_stale"] = len(requests)
            persist()

    def stale(value):
        assert value["uid"] == (1000 if run_as else 0)
        assert [item["entry"] for item in value["results"]] == list(ENTRIES)
        for item in value["results"]:
            expected = 401 if item["entry"] == "gateway" else 407
            assert item["http_connect"] == expected or item["http_status"] == expected
            assert not item["messages"] and item["connection_attempts"] == 1

    await verify_gateway(
        base=base,
        workspace=configured_workspace,
        report=report,
        client=client,
        run_as=run_as,
        evidence_output=evidence_output,
        upstream_factory=upstream,
        revocation_probe=probe,
        stale_validator=stale,
        firewall_origin=lambda peer: ("http", "public.test", peer.http_port),
    )
    assert len(requests) == state["before_stale"] == 4
    assert all(
        item["status"] == 101
        and not any(
            item[key]
            for key in (
                "origin_tls",
                "authorization",
                "proxy_authorization",
                "gateway_authorization",
            )
        )
        for item in requests
    )
    events = [
        item
        for item in report["gateway_audit"]
        if item["scope"] == "forced-proxy-websocket" and item["result"] in {"success", "unknown"}
    ]
    assert len(events) == 4 and sum(item["result"] == "unknown" for item in events) == 1
    assert len({item["operation_id"] for item in events}) == 4
    report["checks"].append(
        "Three plain WS entries use TLS control with a real no-TLS/no-auth origin; normal close, active revoke unknown once, stale refusals and kernel direct-origin DROP are observed without replay"
    )
    persist()
