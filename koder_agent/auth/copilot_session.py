"""Bind native Copilot conversion to one Vault revision and model owner."""

from __future__ import annotations

import asyncio
import uuid
from contextlib import AsyncExitStack

import aiohttp
import httpx

from koder_agent.utils.async_tasks import await_owned_task

from .oauth_session import (
    OAuthConsumerDeniedError,
    current_consumer,
    oauth_client_session,
    uses_vault,
)

PROVIDER = "github_copilot"
DEFAULT_API_BASE = "https://api.githubcopilot.com"


def uses_vault_copilot(model: str) -> bool:
    if not str(model).removeprefix("litellm/").startswith(PROVIDER + "/"):
        return False
    from .client_integration import get_token_storage

    return uses_vault(get_token_storage(), PROVIDER)


def api_base(tokens) -> str:
    value = tokens.extra["copilot_api_key_info"].get("endpoints", {}).get("api")
    url = httpx.URL(value or DEFAULT_API_BASE)
    if url.scheme != "https" or not url.host or url.userinfo or url.query or url.fragment:
        raise OAuthConsumerDeniedError("Copilot requires an approved HTTPS API endpoint")
    return str(url).rstrip("/")


class _Body(httpx.AsyncByteStream):
    def __init__(self, transport, response, resources):
        self.transport, self.response, self.resources = transport, response, resources
        self.close_task = None

    async def __aiter__(self):
        try:
            async for chunk in self.response.content.iter_any():
                await self.transport.check()
                yield chunk
            await self.transport.check()
        finally:
            await self.aclose()

    async def aclose(self):
        if self.close_task is None:

            async def finish():
                try:
                    self.response.close()
                    await self.resources.aclose()
                finally:
                    self.transport.responses.discard(self)

            self.close_task = asyncio.create_task(finish())
        await await_owned_task(self.close_task)


class _Transport(httpx.AsyncBaseTransport):
    def __init__(self, consumer, snapshot, marker, url):
        self.consumer, self.snapshot, self.marker = consumer, snapshot, marker
        self.url = httpx.URL(url)
        self.responses = set()
        self.pending = set()
        self.closed = False
        self.close_task = None
        consumer._sessions[self] = PROVIDER

    async def check(self):
        if self.closed:
            raise OAuthConsumerDeniedError("Copilot request transport is closed")
        self.consumer.require_request()
        await self.consumer.require_current(self.snapshot)
        self.consumer.require_request()

    async def handle_async_request(self, request):
        await self.check()
        if request.method != "POST" or request.url != self.url:
            raise OAuthConsumerDeniedError("Copilot request differs from its approved operation")
        if request.headers.get_list("authorization") != ["Bearer " + self.marker]:
            raise OAuthConsumerDeniedError("Copilot request credential marker changed")
        body = await request.aread()
        await self.check()
        timeouts = request.extensions.get("timeout", {})

        async def write_body():
            # HTTPX's write timeout is separate from its per-read idle timeout.
            async with asyncio.timeout(timeouts.get("write")):
                await self.check()
                yield body

        headers = [
            (name, value)
            for name, value in request.headers.multi_items()
            if name.lower() != "authorization"
        ]
        headers.append(("Authorization", "Bearer " + self.snapshot.tokens.access_token))
        resources = AsyncExitStack()
        try:
            # The SDK request retains its opaque marker. Only this separate
            # host request carries the actual token and existing pre-write trace.
            if self.consumer._binding(PROVIDER) is not self.snapshot:
                raise OAuthConsumerDeniedError("Copilot binding changed before sending")
            with self.consumer.scope():
                session = await resources.enter_async_context(
                    oauth_client_session(
                        PROVIDER,
                        self.snapshot.tokens.access_token,
                        auto_decompress=False,
                        timeout=aiohttp.ClientTimeout(
                            total=None,
                            connect=timeouts.get("connect"),
                            sock_connect=timeouts.get("connect"),
                            sock_read=timeouts.get("read"),
                        ),
                    )
                )
            sending = asyncio.create_task(
                session.post(
                    str(request.url), headers=headers, data=write_body(), allow_redirects=False
                )
            )
            self.pending.add(sending)
            try:
                response = await sending
            except asyncio.CancelledError:
                if self.closed:
                    raise OAuthConsumerDeniedError("Copilot request was revoked") from None
                raise
            finally:
                self.pending.discard(sending)
            await self.check()
            stream = _Body(self, response, resources)
            self.responses.add(stream)
            return httpx.Response(
                response.status,
                headers=[
                    (name, value)
                    for name, value in response.raw_headers
                    if name.lower() not in {b"authorization", b"proxy-authorization", b"set-cookie"}
                ],
                stream=stream,
                request=request,
                extensions={
                    "http_version": f"HTTP/{response.version.major}.{response.version.minor}".encode()
                },
            )
        except BaseException:
            await await_owned_task(asyncio.create_task(resources.aclose()))
            raise

    async def aclose(self):
        self.closed = True
        if self.close_task is None:

            async def finish():
                errors = []
                try:
                    pending = tuple(self.pending)
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    for response in tuple(self.responses):
                        try:
                            await response.aclose()
                        except Exception as error:
                            errors.append(error)
                finally:
                    self.consumer._sessions.pop(self, None)
                if errors:
                    raise errors[0]

            self.close_task = asyncio.create_task(finish())
        await await_owned_task(self.close_task)

    async def close(self):
        await self.aclose()


class _BoundStream:
    def __init__(self, stream, consumer, snapshot):
        self.stream, self.consumer, self.snapshot = stream, consumer, snapshot
        self.iterator = stream.__aiter__()

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            self.consumer.require_request()
            await self.consumer.require_current(self.snapshot)
            try:
                item = await anext(self.iterator)
            except StopAsyncIteration:
                await self.consumer.require_current(self.snapshot)
                self.consumer.require_request()
                raise
            await self.consumer.require_current(self.snapshot)
            self.consumer.require_request()
            return item
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self):
        await self.stream.aclose()


async def call_copilot(kind, *, model, **request_kwargs):
    from . import copilot_model
    from .client_integration import get_token_storage

    if kind not in {"chat", "responses"} or not uses_vault_copilot(model):
        raise OAuthConsumerDeniedError("Copilot request requires its migrated provider route")
    consumer = current_consumer(get_token_storage(), PROVIDER)
    await consumer.tokens(PROVIDER)
    snapshot = consumer._binding(PROVIDER)
    await consumer.require_current(snapshot)
    endpoint = api_base(snapshot.tokens)
    kwargs = {name: value for name, value in request_kwargs.items() if value is not None}
    for name in ("api_base", "base_url"):
        supplied = kwargs.pop(name, None)
        if supplied is not None and str(httpx.URL(supplied)).rstrip("/") != endpoint:
            raise OAuthConsumerDeniedError("Copilot endpoint override requires another bind")
    for name in ("api_key", "client", "transport", "custom_llm_provider", "koder_usage_observer"):
        if name in kwargs:
            raise OAuthConsumerDeniedError("Copilot credentials and transport are managed")
    for name in ("num_retries", "max_retries"):
        if name in kwargs and kwargs.pop(name) != 0:
            raise OAuthConsumerDeniedError("Copilot request retries are managed")
    if "_skip_mcp_handler" in kwargs and kwargs.pop("_skip_mcp_handler") is not True:
        raise OAuthConsumerDeniedError("Copilot MCP interception is not a native model request")
    extra_query = kwargs.pop("extra_query", None)
    marker = "koder-copilot-" + uuid.uuid4().hex
    path = "/chat/completions" if kind == "chat" else "/responses"
    url = httpx.URL(endpoint + path).copy_merge_params(extra_query)
    transport = _Transport(consumer, snapshot, marker, url)
    invoke = copilot_model.chat_completion if kind == "chat" else copilot_model.responses
    result = await invoke(
        model,
        api_base=endpoint,
        api_key=marker,
        transport=transport,
        extra_query=extra_query,
        **kwargs,
    )
    if hasattr(result, "__aiter__"):
        return _BoundStream(result, consumer, snapshot)
    await consumer.require_current(snapshot)
    consumer.require_request()
    return result
