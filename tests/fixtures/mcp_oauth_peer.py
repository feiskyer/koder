"""Owned TLS OAuth issuer/MCP peer and migrated synthetic Vault for TUI acceptance."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

ACCESS = "synthetic-tui-mcp-access-private"
REFRESH = "synthetic-tui-mcp-refresh-private"
REAUTHORIZED_ACCESS = "synthetic-tui-mcp-reauthorized-access-private"
PASSPHRASE = b"synthetic-owned-vault-passphrase"


class MCPOAuthPeer:
    def __init__(self, repo: Path, *, legacy: bool = False, reauthorize: bool = False):
        from koder_agent.harness.sandbox.proxy import _RuntimeCA

        self.repo = repo.resolve()
        self.legacy = legacy
        self.reauthorize = reauthorize
        if legacy and reauthorize:
            raise ValueError("MCP reauthorization requires an already migrated fixture")
        self.home = self.repo.parent / "home"
        if not self.repo.is_dir() or not self.home.is_dir():
            raise ValueError("MCP OAuth fixture requires its owned repo and HOME")
        self.root = self.home / "mcp-oauth-fixture"
        self.root.mkdir(mode=0o700)
        tls = self.root / "tls"
        tls.mkdir(mode=0o700)
        self.log = self.home / "mcp-oauth-peer.jsonl"
        self.lock = threading.Lock()
        self.sessions: set[str] = set()
        self.initializations = 0
        self.calls = 0
        self.authorizations = 0
        self.token_posts = 0
        self.authorization = None
        self.reauthorized = False
        self.closed = False
        self.route = None
        peer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_GET(self):  # noqa: N802
                peer.handle(self)

            def do_POST(self):  # noqa: N802
                peer.handle(self)

            def do_DELETE(self):  # noqa: N802
                peer.handle(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.ca = _RuntimeCA(tls, maximum_hosts=1)
        self.server.socket = self.ca.context("127.0.0.1").wrap_socket(
            self.server.socket, server_side=True
        )
        self.base = f"https://127.0.0.1:{self.server.server_port}"
        self.url = self.base + "/mcp"
        self.metadata = {
            "issuer": self.base + "/",
            "authorization_endpoint": self.base + "/authorize",
            "token_endpoint": self.base + "/token",
            "registration_endpoint": self.base + "/register",
        }
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)

    def record(self, event, **fields):
        with self.lock, self.log.open("a") as stream:
            stream.write(
                json.dumps({"event": event, "at_ns": time.monotonic_ns(), **fields}) + "\n"
            )

    def start(self):
        self.worker.start()
        self.record("peer_started", url=self.url)

    def close(self):
        if self.worker.is_alive():
            self.server.shutdown()
            self.worker.join(timeout=5)
        self.server.server_close()
        self.closed = not self.worker.is_alive()
        self.record(
            "peer_closed", thread_stopped=self.closed, listener_closed=self.server.fileno() == -1
        )

    async def seed(self):
        from koder_agent.auth.vault import SecretStore, UnlockSource
        from koder_agent.mcp import oauth
        from koder_agent.mcp.oauth_vault import MCPOAuthVault
        from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType

        config = MCPServerConfig(
            name="oauth-fixture",
            transport_type=MCPServerType.HTTP,
            url=self.url,
            oauth={"clientId": "tui-client", "scopes": ["read"]},
            execution={"location": "host", "required": True},
        )
        (self.home / ".koder/config.yaml").write_text(
            json.dumps({"mcp_servers": [config.model_dump(mode="json")]}) + "\n"
        )
        path = self.repo / ".koder/settings.local.json"
        settings = json.loads(path.read_text())
        settings["sandbox"]["network"] = {
            "mode": "restricted",
            "transport": "host_tools",
            "allowedHosts": ["127.0.0.1"],
            "rules": [
                {
                    "id": "oauth-mcp",
                    "host": "127.0.0.1",
                    "port": self.server.server_port,
                    "methods": ["GET", "POST", "DELETE"],
                    "allowedNetworks": ["127.0.0.1/32"],
                    "requestTimeoutSeconds": 10,
                    "readTimeoutSeconds": 5,
                }
            ],
        }
        path.write_text(json.dumps(settings) + "\n")

        class NoKeychain:
            def is_available(self):
                return False

        store = SecretStore(self.home / ".koder/vault/v1/vault.enc", secure_storage=NoKeychain())
        previous_home = os.environ.get("HOME")
        os.environ["HOME"] = str(self.home)
        try:
            flow = oauth.MCPOAuthFlow(
                config.name, config.url, oauth.MCPOAuthConfig.from_dict(config.oauth)
            )
            oauth.save_tokens(
                flow.cache_identity,
                oauth._bound_tokens(
                    {
                        "access_token": ACCESS,
                        **({} if self.reauthorize else {"refresh_token": REFRESH}),
                        "client_id": "tui-client",
                        "resource": self.url,
                        "scope": "read",
                        "token_type": "Bearer",
                        "obtained_at": time.time() - (7200 if self.reauthorize else 0),
                        "expires_in": 3600,
                    },
                    flow._server_binding(self.metadata),
                ),
            )
            await store.unlock(UnlockSource.passphrase(PASSPHRASE))
            self.route = oauth._token_dir(flow.cache_identity) / oauth._VAULT_ROUTE_NAME
            if self.legacy:
                source = oauth._token_file(flow.cache_identity)
                if self.route.exists() or not source.is_file():
                    raise ValueError("legacy MCP fixture must begin with its native cache only")
                self.record(
                    "legacy_cache_seeded",
                    source=str(source),
                    route=str(self.route),
                    vault_initialized=True,
                )
                site = self.home / "oauth-fixture/sitecustomize.py"
                site.parent.mkdir(exist_ok=True)
                with site.open("a") as stream:
                    stream.write(
                        '\nimport os\nimport sys\nsys.path.insert(0, os.environ["KODER_SCENARIO_SOURCE_ROOT"])\nfrom tests.fixtures.mcp_oauth_peer import install_lifecycle_probe\n'
                        f"install_lifecycle_probe({self.url!r})\n"
                    )
            else:
                receipt = await MCPOAuthVault(flow.cache_identity, store).migrate()
                if not receipt.cleanup_complete:
                    raise ValueError("synthetic MCP legacy cache was not removed")
                self.record(
                    "cache_migrated",
                    cleanup_complete=True,
                    ref=receipt.ref.uri,
                    revision=receipt.revision,
                    identity=receipt.identity,
                    source=str(oauth._token_file(flow.cache_identity)),
                    route=str(self.route),
                    expired_without_refresh=self.reauthorize,
                )
                if self.reauthorize:
                    site = self.home / "oauth-fixture/sitecustomize.py"
                    site.parent.mkdir(exist_ok=True)
                    with site.open("a") as stream:
                        stream.write(
                            '\nimport os\nimport sys\nsys.path.insert(0, os.environ["KODER_SCENARIO_SOURCE_ROOT"])\n'
                            "from tests.fixtures.mcp_oauth_peer import install_synthetic_browser, install_lifecycle_probe\n"
                            f"install_synthetic_browser({self.url!r}, {str(self.ca.ca_certificate)!r})\n"
                            f"install_lifecycle_probe({self.url!r})\n"
                        )
        finally:
            await store.lock()
            if previous_home is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = previous_home

    def handle(self, handler):
        length = int(handler.headers.get("content-length", "0"))
        data = handler.rfile.read(length) if length else b""
        status, payload, session, location = 405, {}, None, None
        if handler.command == "GET" and handler.path.startswith("/.well-known/"):
            self.record("issuer_discovery", path=handler.path)
            status, payload = 200, self.metadata
        elif (
            self.reauthorize
            and handler.command == "GET"
            and urlsplit(handler.path).path == "/authorize"
        ):
            query = parse_qs(urlsplit(handler.path).query)
            redirect = urlsplit(query.get("redirect_uri", [""])[0])
            valid = (
                query.get("response_type") == ["code"]
                and query.get("client_id") == ["tui-client"]
                and query.get("scope") == ["read"]
                and query.get("code_challenge_method") == ["S256"]
                and len(query.get("code_challenge", [""])[0]) == 43
                and len(query.get("state", [""])[0]) >= 32
                and redirect.scheme == "http"
                and redirect.hostname == "127.0.0.1"
                and redirect.port
                and redirect.path == "/callback"
                and not redirect.query
                and not redirect.fragment
                and not redirect.username
                and self.authorizations == 0
            )
            self.authorizations += 1
            self.record(
                "browser_authorization",
                authorized=bool(valid),
                tls=handler.connection.version(),
                count=self.authorizations,
            )
            status = 302 if valid else 400
            if valid:
                self.authorization = {"query": query, "code": uuid.uuid4().hex}
                location = (
                    query["redirect_uri"][0]
                    + "?"
                    + urlencode({"code": self.authorization["code"], "state": query["state"][0]})
                )
        elif self.reauthorize and handler.command == "POST" and handler.path == "/token":
            self.token_posts += 1
            query = parse_qs(data.decode())
            authorization = self.authorization
            challenge = (
                base64.urlsafe_b64encode(
                    hashlib.sha256(query.get("code_verifier", [""])[0].encode()).digest()
                )
                .rstrip(b"=")
                .decode()
            )
            valid = bool(
                authorization
                and self.token_posts == 1
                and query.get("grant_type") == ["authorization_code"]
                and query.get("client_id") == ["tui-client"]
                and query.get("code") == [authorization["code"]]
                and query.get("redirect_uri") == authorization["query"]["redirect_uri"]
                and [challenge] == authorization["query"]["code_challenge"]
                and len(query.get("code_verifier", [""])[0]) >= 43
            )
            self.record(
                "authorization_code_exchange",
                authorized=valid,
                pkce_verified=valid,
                count=self.token_posts,
                tls=handler.connection.version(),
            )
            status = 200 if valid else 400
            if valid:
                self.reauthorized = True
                payload = {
                    "access_token": REAUTHORIZED_ACCESS,
                    "token_type": "Bearer",
                    "scope": "read",
                    "expires_in": 3600,
                }
        elif handler.command == "POST" and handler.path == "/token":
            valid = parse_qs(data.decode()).get("refresh_token") == [REFRESH]
            self.record("token_refresh", authorized=valid)
            status = 200 if valid else 400
            payload = {"access_token": ACCESS, "refresh_token": REFRESH, "expires_in": 3600}
        elif handler.path == "/mcp":
            expected_access = REAUTHORIZED_ACCESS if self.reauthorize else ACCESS
            authorized = handler.headers.get("Authorization") == "Bearer " + expected_access and (
                not self.reauthorize or self.reauthorized
            )
            session = handler.headers.get("Mcp-Session-Id")
            self.record(
                "mcp_http",
                method=handler.command,
                session=session,
                authorized=authorized,
                vault_route_present=self.route.exists(),
            )
            if not authorized:
                status = 401
                self.record("mcp_unauthorized", method=handler.command)
            elif handler.command == "POST":
                message = json.loads(data)
                method = message.get("method")
                stage = None
                result = {}
                error = None
                if method == "server/discover":
                    error = {"code": -32601, "message": "Method not found"}
                elif method == "initialize":
                    session = uuid.uuid4().hex
                    self.sessions.add(session)
                    self.initializations += 1
                    result = {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "tls-oauth-fixture", "version": "1"},
                    }
                elif session not in self.sessions:
                    status = 404
                elif method == "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": "echo",
                                "description": "Read a synthetic OAuth protected MCP result",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"stage": {"type": "string"}},
                                    "required": ["stage"],
                                    "additionalProperties": False,
                                },
                            }
                        ]
                    }
                elif method == "tools/call":
                    stage = message["params"]["arguments"]["stage"]
                    valid = message["params"]["name"] == "echo" and stage in {
                        "bound",
                        "imported",
                        "rebound",
                        "migrated",
                        "reauthorized",
                    }
                    self.calls += 1
                    result = {
                        "isError": not valid,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "stage": stage,
                                        "authorized": authorized and valid,
                                        "session": session,
                                        "proof": "TLS_MCP_OAUTH_OK",
                                        **(
                                            {"credential": "reauthorized"}
                                            if self.reauthorize
                                            else {}
                                        ),
                                    }
                                ),
                            }
                        ],
                    }
                self.record(
                    "mcp_request",
                    method=method,
                    session=session,
                    stage=stage,
                    authorized=authorized,
                    vault_route_present=self.route.exists(),
                    tls=handler.connection.version(),
                    **({"credential": "reauthorized"} if self.reauthorize and authorized else {}),
                )
                if status != 404:
                    status = 200 if "id" in message else 202
                    payload = {"jsonrpc": "2.0", "id": message.get("id")}
                    payload["error" if error else "result"] = error or result
            elif handler.command == "DELETE":
                self.sessions.discard(session)
                self.record(
                    "mcp_delete",
                    session=session,
                    authorized=True,
                    vault_route_present=self.route.exists(),
                )
                status = 200
        encoded = json.dumps(payload).encode() if status != 202 else b""
        handler.send_response(status)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-length", str(len(encoded)))
        handler.send_header("connection", "close")
        if session:
            handler.send_header("Mcp-Session-Id", session)
        if location:
            handler.send_header("Location", location)
        handler.end_headers()
        handler.wfile.write(encoded)


def install_lifecycle_probe(url):
    """Observe actual SDK connect/cleanup completion in the opt-in legacy journey."""
    from koder_agent.mcp.server_factory import ElicitationAwareHttp

    log = Path.home() / "mcp-migration-lifecycle.jsonl"
    connect, cleanup = ElicitationAwareHttp.connect, ElicitationAwareHttp.cleanup

    def record(server, event, connection, **details):
        with log.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "event": event,
                        "at_ns": time.monotonic_ns(),
                        "object": id(server),
                        "connection": connection,
                        **details,
                    }
                )
                + "\n"
            )

    async def observed_connect(server):
        result = await connect(server)
        if server.params["url"] == url:
            server._mcp_fixture_connection = uuid.uuid4().hex
            record(server, "sdk_connected", server._mcp_fixture_connection)
        return result

    async def observed_cleanup(server):
        if server.params["url"] != url:
            return await cleanup(server)
        connection = getattr(server, "_mcp_fixture_connection", None)
        record(server, "sdk_cleanup_started", connection)
        try:
            result = await cleanup(server)
        except BaseException as error:
            record(server, "sdk_cleanup_failed", connection, error=type(error).__name__)
            raise
        record(server, "sdk_closed", connection, session_cleared=server.session is None)
        return result

    ElicitationAwareHttp.connect = observed_connect
    ElicitationAwareHttp.cleanup = observed_cleanup


def install_synthetic_browser(url, ca_file):
    """Use only this fixture's verified TLS issuer and its exact loopback callback."""
    import http.client
    import ssl
    import webbrowser

    peer = urlsplit(url)
    if peer.scheme != "https" or peer.hostname != "127.0.0.1" or peer.path != "/mcp":
        raise ValueError("Synthetic OAuth browser requires its owned TLS peer")
    log = Path.home() / "mcp-oauth-browser.jsonl"

    def open_owned_browser(target, *_args, **_kwargs):
        parsed = urlsplit(target)
        if (parsed.scheme, parsed.netloc, parsed.path) != (
            peer.scheme,
            peer.netloc,
            "/authorize",
        ) or parsed.fragment:
            raise ValueError("Synthetic OAuth browser destination changed")
        query = parse_qs(parsed.query)
        context = ssl.create_default_context(cafile=ca_file)
        connection = http.client.HTTPSConnection(
            peer.hostname, peer.port, context=context, timeout=10
        )
        try:
            connection.request("GET", parsed.path + "?" + parsed.query)
            response = connection.getresponse()
            if response.status != 302:
                raise ValueError("Synthetic OAuth authorization was rejected")
            callback_url = response.getheader("Location")
            response.read()
        finally:
            connection.close()
        callback = urlsplit(callback_url)
        values = parse_qs(callback.query)
        if (
            callback_url.split("?", 1)[0] != query.get("redirect_uri", [None])[0]
            or callback.scheme != "http"
            or callback.hostname != "127.0.0.1"
            or not callback.port
            or callback.path != "/callback"
            or callback.fragment
            or callback.username
            or set(values) != {"code", "state"}
            or values.get("state") != query.get("state")
            or not values.get("code")
        ):
            raise ValueError("Synthetic OAuth callback or state changed")
        connection = http.client.HTTPConnection("127.0.0.1", callback.port, timeout=10)
        try:
            connection.request("GET", callback.path + "?" + callback.query)
            response = connection.getresponse()
            response.read()
            if response.status != 200:
                raise ValueError("Synthetic OAuth loopback callback was rejected")
        finally:
            connection.close()
        with log.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "event": "browser_callback",
                        "at_ns": time.monotonic_ns(),
                        "state_validated": True,
                        "tls_ca_verified": True,
                        "callback_status": 200,
                        "callback_port": callback.port,
                    }
                )
                + "\n"
            )
        return True

    webbrowser.open = open_owned_browser


def start_peer(repo, *, legacy=False, reauthorize=False):
    peer = MCPOAuthPeer(repo, legacy=legacy, reauthorize=reauthorize)
    try:
        asyncio.run(peer.seed())
        peer.start()
        return peer
    except BaseException:
        peer.server.server_close()
        raise
