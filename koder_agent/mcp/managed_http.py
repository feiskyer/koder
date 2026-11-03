"""MCP HTTP clients whose complete business transport belongs to an EgressGate."""

from __future__ import annotations

import asyncio
import importlib

import mcp

from koder_agent.harness.sandbox.control import Phase
from koder_agent.harness.sandbox.egress import RequestIntent
from koder_agent.utils.async_tasks import await_owned_task


def managed_http_client_factory(
    gate, owner, admission, *, oauth_consumer=None, http_module=None, request_guard=None
):
    """Match the installed MCP generation without touching a global HTTP client."""
    http = importlib.import_module(
        http_module or ("httpx2" if getattr(mcp, "Client", None) is not None else "httpx")
    )
    if oauth_consumer is not None and request_guard is not None:
        raise ValueError("MCP OAuth request cannot have two authentication owners")

    class Body(http.AsyncByteStream):
        def __init__(self, manager, response, transport):
            self.manager, self.source, self.transport = manager, response.body, transport
            self.response = response
            self.extensions = None
            self.complete = False
            self.close_task = None

        async def __aiter__(self):
            error = None
            try:
                async for chunk in self.source:
                    owner.recheck(admission)
                    yield chunk
                self.complete = True
            except BaseException as exc:
                error = exc
                raise
            finally:
                await self._close(error)

        async def _close(self, error=None):
            if self.close_task is None:
                self.close_task = asyncio.create_task(
                    self._finish(error), name="mcp-http-response-close"
                )
            await await_owned_task(self.close_task)

        async def _finish(self, error):
            try:
                await self.manager.__aexit__(
                    type(error) if error is not None else None,
                    error,
                    error.__traceback__ if error is not None else None,
                )
                if self.complete and error is None:
                    self.extensions["koder_trailers"] = self.response.trailers
            finally:
                self.transport.responses.discard(self)

        async def aclose(self):
            await self._close()

    class Transport(http.AsyncBaseTransport):
        def __init__(self):
            self.responses = set()
            self.closed = False
            self.close_task = None

        async def handle_async_request(self, request):
            owner.recheck(admission)
            if self.closed:
                raise RuntimeError("managed MCP HTTP transport is closed")
            body = bytearray()
            policy = (
                owner.plan.config.network.setup
                if admission.phase == Phase.SETUP
                else owner.plan.config.network.run
            )
            maximum = max(
                (rule.max_request_bytes for rule in policy.rules),
                default=1024 * 1024,
            )
            async for chunk in request.stream:
                if len(body) + len(chunk) > maximum:
                    raise ValueError("MCP HTTP request exceeds the configured byte limit")
                body.extend(chunk)
            owner.recheck(admission)
            headers = tuple(request.headers.multi_items())
            trailers = gate.validate_trailers(
                owner, tuple(request.extensions.get("koder_trailers", ())), headers, request=True
            )
            guard = request_guard
            if oauth_consumer is not None:
                headers, guard = await oauth_consumer.prepare_request(
                    request.method, str(request.url), headers, bytes(body), trailers=trailers
                )
            manager = gate.stream(
                owner,
                RequestIntent(
                    request.method,
                    str(request.url),
                    headers,
                    bytes(body),
                    admission=admission,
                    guard=guard,
                    trailers=trailers,
                ),
            )
            response = await manager.__aenter__()
            try:
                owner.recheck(admission)
                encodings = [
                    value.strip().lower()
                    for name, value in response.headers
                    if name.lower() == "content-encoding"
                ]
                if any(value not in {"", "identity"} for value in encodings):
                    raise ValueError(
                        "managed MCP requires identity response encoding to preserve byte limits"
                    )
                if self.closed:
                    raise RuntimeError("managed MCP HTTP transport was closed")
                stream = Body(manager, response, self)
                self.responses.add(stream)
                # Only the revision-bound Gate jar owns OAuth cookies. A client
                # jar would otherwise replay them after credential replacement.
                response_headers = response.headers
                if guard is not None:
                    response_headers = tuple(
                        (name, value)
                        for name, value in response_headers
                        if name.lower() != "set-cookie"
                    )
                result = http.Response(
                    response.status,
                    headers=response_headers,
                    stream=stream,
                    request=request,
                    extensions={"koder_trailers": ()},
                )
                stream.extensions = result.extensions
                return result
            except BaseException as exc:
                await manager.__aexit__(type(exc), exc, exc.__traceback__)
                raise

        async def aclose(self):
            self.closed = True
            if self.close_task is None:
                self.close_task = asyncio.create_task(self._finish(), name="mcp-http-client-close")
            await await_owned_task(self.close_task)

        async def _finish(self):
            results = await asyncio.gather(
                *(response.aclose() for response in tuple(self.responses)), return_exceptions=True
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    def factory(headers=None, timeout=None, auth=None, *, follow_redirects=False):
        owner.recheck(admission)
        headers = http.Headers(headers)
        if oauth_consumer is not None and (
            auth is not None
            or any(
                name.lower() in {"authorization", "proxy-authorization", "cookie"}
                for name in headers
            )
        ):
            raise ValueError("MCP Vault OAuth forbids static authentication overrides")
        headers.setdefault("Accept-Encoding", "identity")
        options = {
            "headers": headers,
            "auth": auth,
            "transport": Transport(),
            "follow_redirects": False,
            "trust_env": False,
        }
        if timeout is not None:
            options["timeout"] = timeout
        return http.AsyncClient(**options)

    return factory
