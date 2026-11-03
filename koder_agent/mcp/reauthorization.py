"""One explicitly approved OAuth login, pinned to its workspace and Vault attempt."""

from __future__ import annotations

import asyncio
import hashlib
import json
from urllib.parse import parse_qs

from koder_agent.harness.sandbox.egress import _url
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .managed_http import managed_http_client_factory
from .oauth import MCPOAuthConfig, MCPOAuthFlow
from .oauth_session import REVISION_CHECK_INTERVAL, MCPOAuthConsumerDeniedError


class _AuthorizationRequest:
    def __init__(self, authorization, method, url, body, trailers):
        self.authorization = authorization
        self.method, self.url, self.body, self.trailers = method, url, body, trailers
        self.credential_id = authorization.attempt.ref.id
        self.cookie_jars = authorization.cookies
        self.key = (method, url, hashlib.sha256(body).hexdigest())

    async def check(self, owner, admission, *, method, url, headers, body, trailers=()):
        if (
            owner is not self.authorization.owner
            or admission != self.authorization.admission
            or (method, url, body, trailers) != (self.method, self.url, self.body, self.trailers)
        ):
            raise MCPOAuthConsumerDeniedError("MCP authorization request changed")
        await self.authorization.check()

    def bind_connection(self, close):
        self.authorization.check_owner()
        self.authorization.connections.add(close)
        return lambda: self.authorization.connections.discard(close)

    def mark_sent(self):
        self.authorization.check_owner()
        if self.method == "POST":
            self.authorization.sent.add(self.key)


class MCPReauthorization:
    def __init__(self, config, adapter, attempt, owner, admission, gate, authorize):
        self.adapter, self.attempt = adapter, attempt
        self.owner, self.admission, self.gate = owner, admission, gate
        self.authorize = authorize
        self.cookies, self.connections, self.sent = {}, set(), set()
        self.revoked = False
        self.discovery = True
        self.posts = {}
        self.task = self.watcher = None
        self.loop = asyncio.get_running_loop()
        self.flow = MCPOAuthFlow(
            config.name,
            config.url,
            MCPOAuthConfig.from_dict(config.oauth),
            http_client_factory=self.client,
            authorization_server_validator=self.validate_discovery,
        )
        if self.flow.cache_identity != adapter.identity:
            raise MCPOAuthConsumerDeniedError("MCP authorization identity differs from its route")
        self.remove_owner = owner.add_revoker(self.revoke)
        self.remove_vault = adapter.vault.add_revocation_listener(self.vault_changed)

    def check_owner(self):
        if self.revoked:
            raise MCPOAuthConsumerDeniedError("MCP reauthorization was revoked")
        self.owner.recheck(self.admission)

    async def check(self):
        self.check_owner()
        route = await run_sync_owned(self.adapter._route)
        if (
            route.login_nonce != self.attempt.nonce
            or self.adapter._login_identity(route) != self.attempt.route_identity
        ):
            raise MCPOAuthConsumerDeniedError("MCP reauthorization attempt changed")
        await self.adapter.vault.check_revisions(
            ((self.attempt.ref, self.attempt.expected_revision),)
        )
        self.check_owner()

    def validate_discovery(self, value):
        self.check_owner()
        target = _url(str(self.flow._validated_oauth_url(value, "authorization server")))
        self.gate._request_rules(self.owner, self.admission, target, "GET", None)

    def client(self, *, follow_redirects=False):
        client = managed_http_client_factory(
            self.gate, self.owner, self.admission, oauth_consumer=self, http_module="httpx"
        )()
        # Only public metadata discovery requests ask to follow redirects.
        client.follow_redirects = follow_redirects and self.discovery
        return client

    async def prepare_request(self, method, url, headers, body, *, trailers=()):
        await self.check()
        target = _url(str(self.flow._validated_oauth_url(url, "authorization request")))
        if method == "GET" and self.discovery:
            self.validate_discovery(target.url)
        elif method == "POST" and target.url in self.posts:
            kinds = self.posts[target.url]
            content_type = next(
                (
                    value.split(";", 1)[0].lower()
                    for name, value in headers
                    if name.lower() == "content-type"
                ),
                "",
            )
            if content_type == "application/x-www-form-urlencoded" and "token" in kinds:
                payload = parse_qs(body.decode(), strict_parsing=True)
                if payload.get("grant_type") != ["authorization_code"]:
                    raise MCPOAuthConsumerDeniedError("MCP reauthorization requires a new code")
            elif content_type == "application/json" and "registration" in kinds:
                payload = json.loads(body)
                if payload.get("grant_types") != ["authorization_code", "refresh_token"]:
                    raise MCPOAuthConsumerDeniedError("MCP client registration changed")
            else:
                raise MCPOAuthConsumerDeniedError("MCP authorization payload was not approved")
        else:
            raise MCPOAuthConsumerDeniedError("MCP reauthorization destination was not approved")
        request = _AuthorizationRequest(self, method, target.url, body, trailers)
        if method == "POST" and request.key in self.sent:
            raise MCPOAuthConsumerDeniedError("MCP authorization request must not be replayed")
        return headers, request

    def revoke(self):
        self.revoked = True
        for close in tuple(self.connections):
            close()
        self.connections.clear()
        self.cookies.clear()
        if self.task is not None and not self.task.done():
            self.task.cancel()

    def vault_changed(self, ref):
        if ref is None or ref == self.attempt.ref:
            self.loop.call_soon_threadsafe(self.revoke)

    async def watch(self):
        try:
            while not self.revoked:
                await asyncio.sleep(REVISION_CHECK_INTERVAL)
                await self.check()
        except asyncio.CancelledError:
            raise
        except Exception:
            self.revoke()

    async def acquire(self, *, cached=None):
        async def run():
            await self.check()
            metadata = await self.flow._discover_fresh_metadata()
            await self.check()
            self.discovery = False
            endpoints = {
                key: str(self.flow._validated_oauth_url(metadata[key], key))
                for key in ("authorization_endpoint", "token_endpoint")
            }
            posts = {_url(endpoints["token_endpoint"]).url: {"token"}}
            if not self.flow.config.client_id and metadata.get("registration_endpoint"):
                registration = str(
                    self.flow._validated_oauth_url(
                        metadata["registration_endpoint"], "registration_endpoint"
                    )
                )
                endpoints["registration_endpoint"] = registration
                posts.setdefault(_url(registration).url, set()).add("registration")
            for name, endpoint in endpoints.items():
                method = "GET" if name == "authorization_endpoint" else "POST"
                self.gate._request_rules(self.owner, self.admission, _url(endpoint), method, None)
            await self.authorize(
                {
                    "server": self.flow.server_name,
                    "source_url": self.flow.server_url,
                    "issuer": metadata.get("issuer") or self.flow._discovered_authorization_server,
                    "reauthorization": "new browser authorization; no legacy token cache",
                    **endpoints,
                    "client_credentials": "configured"
                    if self.flow.config.client_id
                    else "dynamic registration",
                    "owner": self.admission.identity.owner_id,
                    "generation": self.admission.identity.generation,
                    "epoch": self.admission.epoch,
                    "credential_ref": self.attempt.ref.uri,
                }
            )
            await self.check()
            self.posts = posts
            tokens = await self.flow.acquire_tokens(metadata, cached=cached)
            await self.check()
            return tokens

        self.task = asyncio.create_task(run(), name="mcp-reauthorization")
        self.watcher = asyncio.create_task(self.watch(), name="mcp-reauthorization-revisions")
        try:
            async with asyncio.timeout(self.owner.limits.command_timeout_seconds):
                return await asyncio.shield(self.task)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            raise MCPOAuthConsumerDeniedError("MCP reauthorization was revoked") from None
        except Exception as error:
            raise MCPOAuthConsumerDeniedError("MCP reauthorization did not complete") from error
        finally:
            self.revoke()
            for task in (self.task, self.watcher):
                if not task.done():
                    task.cancel()
                try:
                    await await_owned_task(task)
                except (Exception, asyncio.CancelledError):
                    pass
            self.remove_owner()
            self.remove_vault()
