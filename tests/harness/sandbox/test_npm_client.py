"""Install a synthetic scoped package with real npm through the HTTPS proxy."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import shutil
import ssl
import tarfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import h11
import pytest

from koder_agent.harness.sandbox.docker_control import DockerBackendControl
from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GatewayServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, loopback, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts

PACKAGE_NAME = "@koder-test/probe"
PACKAGE_VERSION = "1.0.0"
EXPORT_VALUE = "installed-through-koder-proxy"
METADATA_PATHS = (b"/@koder-test%2fprobe", b"/@koder-test%2Fprobe")
TARBALL_PATH = b"/@koder-test/probe/-/probe-1.0.0.tgz"


def package_tarball():
    manifest = {"name": PACKAGE_NAME, "version": PACKAGE_VERSION, "main": "index.js"}
    files = {
        "package/package.json": json.dumps(manifest).encode(),
        "package/index.js": f"module.exports = {json.dumps(EXPORT_VALUE)};\n".encode(),
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o644
            archive.addfile(entry, io.BytesIO(data))
    return manifest, buffer.getvalue()


@asynccontextmanager
async def registry(context):
    manifest, tarball = package_tarball()
    seen, tasks = [], set()
    responses = {}

    async def connection(reader, writer):
        try:
            protocol = h11.Connection(h11.SERVER)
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
            headers = dict(request.headers)
            seen.append(
                {
                    "method": request.method.decode(),
                    "raw_path": request.target.decode(),
                    "tls": writer.get_extra_info("ssl_object").version(),
                    "host": headers.get(b"host", b"").decode(),
                    "authorization": headers.get(b"authorization", b"").decode(),
                    "proxy_authorization": headers.get(b"proxy-authorization", b"").decode(),
                }
            )
            # Only the encoded scoped-name endpoint is a metadata route. An
            # accidentally decoded slash must fail, as it would at a registry.
            status, content_type, body = responses.get(
                request.target, (404, b"application/json", b'{"error":"not_found"}')
            )
            if headers.get(b"authorization") != b"Bearer private-sentinel":
                status, content_type, body = 401, b"application/json", b'{"error":"no_auth"}'
            writer.write(
                protocol.send(
                    h11.Response(
                        status_code=status,
                        headers=[
                            (b"Content-Type", content_type),
                            (b"Content-Length", str(len(body)).encode()),
                            (b"Connection", b"close"),
                        ],
                    )
                )
            )
            writer.write(protocol.send(h11.Data(data=body)))
            writer.write(protocol.send(h11.EndOfMessage()))
            await writer.drain()
        except (ConnectionError, ssl.SSLError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, ssl.SSLError):
                pass

    def accept(reader, writer):
        task = asyncio.create_task(connection(reader, writer))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    server = await asyncio.start_server(accept, "127.0.0.1", 0, ssl=context)
    port = server.sockets[0].getsockname()[1]
    metadata = {
        "name": PACKAGE_NAME,
        "dist-tags": {"latest": PACKAGE_VERSION},
        "versions": {
            PACKAGE_VERSION: {
                **manifest,
                "dist": {
                    "tarball": f"https://api.test:{port}{TARBALL_PATH.decode()}",
                    "integrity": "sha512-"
                    + base64.b64encode(hashlib.sha512(tarball).digest()).decode(),
                },
            }
        },
    }
    for path in METADATA_PATHS:
        responses[path] = (200, b"application/json", json.dumps(metadata).encode())
    responses[TARBALL_PATH] = (200, b"application/octet-stream", tarball)
    try:
        yield port, seen
    finally:
        server.close()
        await server.wait_closed()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def run_client(*command, cwd, env):
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
        output, errors = stdout.decode(), stderr.decode()
        print(f"{Path(command[0]).name} {' '.join(command[1:])}\n{output}{errors}")
        assert process.returncode == 0, f"exit={process.returncode}\n{output}{errors}"
        return output.strip()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@pytest.mark.asyncio
async def test_real_npm_installs_scoped_package_with_host_only_auth(tmp_path, tls_contexts):
    node, npm = shutil.which("node"), shutil.which("npm")
    if node is None or npm is None:
        pytest.skip("real node and npm executables are required for the npm client test")
    home, project, cache = (tmp_path / name for name in ("home", "project", "npm-cache"))
    for directory in (home, project, cache):
        directory.mkdir()
    user_config, global_config = home / ".npmrc", home / "global.npmrc"
    user_config.write_text("")
    global_config.write_text("")
    (project / "package.json").write_text(
        json.dumps({"name": "koder-npm-client-test", "version": "1.0.0", "private": True})
    )
    # Do not inherit credentials, npm configuration or Node loader options.
    env = {
        "PATH": os.pathsep.join(
            dict.fromkeys((str(Path(node).parent), str(Path(npm).parent), "/usr/bin", "/bin"))
        ),
        "HOME": str(home),
        "npm_config_userconfig": str(user_config),
        "npm_config_globalconfig": str(global_config),
        "npm_config_cache": str(cache),
        "npm_config_audit": "false",
        "npm_config_fund": "false",
        "npm_config_update_notifier": "false",
        "npm_config_fetch_retries": "0",
        "npm_config_fetch_timeout": "10000",
        "npm_config_loglevel": "verbose",
        "npm_config_ignore_scripts": "true",
    }
    await run_client(node, "--version", cwd=project, env=env)
    await run_client(npm, "--version", cwd=project, env=env)
    async with registry(tls_contexts[0]) as (port, seen):
        policy = network(
            port, methods=["GET"], exactPaths=[METADATA_PATHS[0].decode()], queryKeys=[]
        )
        tarball_rule = network(
            port, methods=["GET"], pathPrefixes=["/@koder-test/probe/-"], queryKeys=[]
        )["rules"][0]
        tarball_rule["id"] = "api-tarball"
        policy["rules"].append(tarball_rule)
        async with owner_for(
            tmp_path,
            network=policy,
            bindings=[binding(kind="host_auth")],
        ) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate, forward_proxy=True)
            try:
                endpoint = urlsplit(await gateway.start())
                access = await gate.prepare_phase_access(owner)
                auth = quote(access.username, safe="") + ":" + quote(access.password, safe="")
                proxy_url = urlunsplit((endpoint.scheme, auth + "@" + endpoint.netloc, "", "", ""))
                env.update(
                    dict.fromkeys(
                        ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"), proxy_url
                    )
                )
                env.update(NO_PROXY="", no_proxy="")
                backend = DockerBackendControl(owner.plan)
                curl_home = home / "proxy-client"
                curl_home.mkdir()
                mapped_paths = {
                    backend.proxy_ca_path: str(gateway.ca_certificate),
                    backend.proxy_curl_home: str(curl_home),
                }
                env.update(
                    {
                        name: mapped_paths[value]
                        for name, value in backend.client_environment.items()
                    }
                )
                assert "private-sentinel" not in repr(env)
                assert "NODE_OPTIONS" not in env
                print("client trust variables:", sorted(backend.client_environment))
                await run_client(
                    npm,
                    "install",
                    f"{PACKAGE_NAME}@{PACKAGE_VERSION}",
                    f"--registry=https://api.test:{port}/",
                    cwd=project,
                    env=env,
                )
                exported = await run_client(
                    node,
                    "-e",
                    f"process.stdout.write(require({json.dumps(PACKAGE_NAME)}))",
                    cwd=project,
                    env=env,
                )
                assert exported == EXPORT_VALUE
                paths = {entry["raw_path"].encode() for entry in seen}
                assert TARBALL_PATH in paths
                assert paths & set(METADATA_PATHS)
                assert paths <= {*METADATA_PATHS, TARBALL_PATH}
                for entry in seen:
                    assert entry["method"] == "GET"
                    assert entry["tls"] in {"TLSv1.2", "TLSv1.3"}
                    assert entry["host"] == f"api.test:{port}"
                    assert entry["authorization"] == "Bearer private-sentinel"
                    assert entry["proxy_authorization"] == ""
                lockfile = (project / "package-lock.json").read_text()
                assert "private-sentinel" not in lockfile
                assert access.password not in lockfile
                events = await owner.audit.recent(
                    owner.identity.owner_id, owner.identity.generation
                )
                requests = [
                    event
                    for event in events
                    if event["kind"] == "network_request" and event["result"] == "success"
                ]
                assert {event["path_digest"] for event in requests} == {
                    hashlib.sha256(path).hexdigest() for path in paths
                }
                assert {event["rule_id"] for event in requests} == {"api", "api-tarball"}
            finally:
                print("registry observations:", json.dumps(seen))
                events = await owner.audit.recent(
                    owner.identity.owner_id, owner.identity.generation
                )
                print("egress audit:", json.dumps(events))
                await gateway.aclose()
                await gate.aclose()
