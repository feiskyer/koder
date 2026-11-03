"""Native Copilot SDK conversion over owned synthetic TLS, without native caches."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest
from aiohttp import web

from koder_agent.auth import copilot_model
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


class TLSNetwork(httpx.AsyncBaseTransport):
    def __init__(self, context):
        self.inner = httpx.AsyncHTTPTransport(verify=context, retries=0)
        self.closed = False

    async def handle_async_request(self, request):
        assert request.url.host == "api.test"
        outgoing = httpx.Request(
            request.method,
            request.url.copy_with(host="127.0.0.1"),
            headers=request.headers,
            content=await request.aread(),
            extensions={**request.extensions, "sni_hostname": "api.test"},
        )
        return await self.inner.handle_async_request(outgoing)

    async def aclose(self):
        await self.inner.aclose()
        self.closed = True


@pytest.fixture(autouse=True)
def native_cache_forbidden(monkeypatch):
    attempts = []

    def forbidden(*args, **kwargs):
        attempts.append("constructor")
        raise AssertionError("native Copilot credential cache must not be opened")

    monkeypatch.setattr(
        "litellm.llms.github_copilot.chat.transformation.Authenticator",
        forbidden,
    )
    monkeypatch.setattr(
        "litellm.llms.github_copilot.responses.transformation.Authenticator",
        forbidden,
    )
    monkeypatch.setenv("GITHUB_COPILOT_API_BASE", "https://not-approved.invalid")
    yield
    assert not attempts, "SDK swallowed a forbidden native cache constructor"


@asynccontextmanager
async def peer(context, response):
    requests = []

    async def handle(request):
        payload = await request.json()
        requests.append({"path": request.path, "body": payload, "headers": dict(request.headers)})
        return await response(request, payload)

    app = web.Application()
    app.router.add_post("/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=context).start()
    try:
        yield f"https://api.test:{runner.addresses[0][1]}", requests
    finally:
        await runner.cleanup()
        assert not runner.sites


def response_payload(*, output=None):
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "model": "gpt-5.1-codex",
        "status": "completed",
        "output": output or [],
        "usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
        "parallel_tool_calls": False,
        "tools": [],
        "tool_choice": "auto",
        "error": None,
    }


@pytest.mark.asyncio
async def test_chat_native_headers_and_anthropic_tool_thinking_survive(tls_contexts, monkeypatch):
    monkeypatch.setattr("litellm.disable_copilot_system_to_assistant", False)

    async def respond(request, payload):
        return web.json_response(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4.5",
                "content": [
                    {"type": "text", "text": "native answer"},
                    {
                        "type": "thinking",
                        "thinking": "kept reasoning",
                        "signature": "synthetic-signature",
                    },
                    {
                        "type": "tool_use",
                        "id": "tool_1",
                        "name": "read_file",
                        "input": {"path": "one"},
                    },
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 11, "output_tokens": 5, "cache_read_input_tokens": 3},
            }
        )

    network = TLSNetwork(tls_contexts[1])
    async with peer(tls_contexts[0], respond) as (base, received):
        result = await copilot_model.chat_completion(
            "github_copilot/claude-sonnet-4.5",
            [
                {"role": "system", "content": "system text"},
                {"role": "assistant", "content": "earlier answer"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "read the image"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
                    ],
                },
            ],
            api_base=base,
            api_key="synthetic-marker",
            transport=network,
            extra_body={"thinking": {"type": "enabled", "budget_tokens": 1024}},
        )
        assert len(received) == 1 and received[0]["path"] == "/chat/completions"
        sent = received[0]
        headers = {k.lower(): v for k, v in sent["headers"].items()}
        assert headers["authorization"] == "Bearer synthetic-marker"
        assert headers["x-initiator"] == "agent" and headers["copilot-vision-request"] == "true"
        assert sent["body"]["messages"][0]["role"] == "assistant"
        assert sent["body"]["thinking"] == {"type": "enabled", "budget_tokens": 1024}
        message = result.choices[0].message
        assert (
            message.content == "native answer" and result.choices[0].finish_reason == "tool_calls"
        )
        assert message.tool_calls[0].function.name == "read_file"
        assert json.loads(message.tool_calls[0].function.arguments) == {"path": "one"}
        assert message.thinking_blocks[0]["signature"] == "synthetic-signature"
        assert result.usage.prompt_tokens == 11 and result.usage.completion_tokens == 5
        assert result.usage.prompt_tokens_details.cached_tokens == 3
    assert network.closed


@pytest.mark.asyncio
async def test_responses_preserves_encrypted_input_and_native_headers(tls_contexts):
    from litellm.responses.utils import ResponsesAPIRequestUtils

    previous = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
        {"id": "resp_previous"}, custom_llm_provider="github_copilot"
    )["id"]

    async def respond(request, payload):
        return web.json_response(response_payload())

    network = TLSNetwork(tls_contexts[1])
    async with peer(tls_contexts[0], respond) as (base, received):
        result = await copilot_model.responses(
            "github_copilot/gpt-5.1-codex",
            [
                {
                    "type": "reasoning",
                    "id": "rs_previous",
                    "summary": [],
                    "encrypted_content": "synthetic-encrypted-state",
                    "status": None,
                },
                {"type": "message", "role": "assistant", "content": "old answer"},
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "image"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,eA==",
                            "detail": "auto",
                        },
                    ],
                },
            ],
            api_base=base,
            api_key="synthetic-marker",
            transport=network,
            previous_response_id=previous,
        )
        (sent,) = received
        assert sent["path"] == "/responses"
        assert sent["body"]["previous_response_id"] == "resp_previous"
        reasoning = sent["body"]["input"][0]
        assert reasoning["encrypted_content"] == "synthetic-encrypted-state"
        assert reasoning["id"] == "rs_previous" and "status" not in reasoning
        headers = {k.lower(): v for k, v in sent["headers"].items()}
        assert headers["authorization"] == "Bearer synthetic-marker"
        assert headers["x-initiator"] == "agent" and headers["copilot-vision-request"] == "true"
        assert result.usage.input_tokens == 12 and result.usage.output_tokens == 3
        decoded = ResponsesAPIRequestUtils.decode_responses_api_response_id(result.id)
        assert decoded["response_id"] == "resp_test"
        assert decoded["custom_llm_provider"] == "github_copilot"
        assert result.hidden_params["custom_llm_provider"] == "github_copilot"
    assert network.closed


@pytest.mark.asyncio
async def test_responses_stream_item_maps_are_request_local_and_close_owned_tls(tls_contexts):
    async def respond(request, payload):
        name = payload["input"]
        events = [
            {
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "anchor-" + name,
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
            {
                "type": "response.output_text.delta",
                "sequence_number": 2,
                "output_index": 0,
                "item_id": "different-" + name,
                "content_index": 0,
                "delta": name,
                "logprobs": [],
            },
        ]
        return web.Response(
            text="".join("data: " + json.dumps(event) + "\n\n" for event in events),
            content_type="text/event-stream",
        )

    first, second = TLSNetwork(tls_contexts[1]), TLSNetwork(tls_contexts[1])
    async with peer(tls_contexts[0], respond) as (base, received):
        streams = await asyncio.gather(
            *[
                copilot_model.responses(
                    "github_copilot/gpt-5.1-codex",
                    name,
                    api_base=base,
                    api_key="synthetic-marker",
                    transport=transport,
                    stream=True,
                )
                for name, transport in (("one", first), ("two", second))
            ]
        )
        try:
            added = [await anext(stream) for stream in streams]
            deltas = [await anext(stream) for stream in streams]
            assert [item.item.id for item in added] == ["anchor-one", "anchor-two"]
            assert [item.item_id for item in deltas] == ["anchor-one", "anchor-two"]
            assert len(received) == 2
        finally:
            await asyncio.gather(*(stream.aclose() for stream in streams))
    assert first.closed and second.closed


@pytest.mark.asyncio
async def test_chat_stream_keeps_native_chunks_usage_and_closes_transport(tls_contexts):
    async def respond(request, payload):
        chunks = [
            {
                "id": "chat_stream",
                "created": 1,
                "model": "gpt-5.1-codex",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "native stream"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chat_stream",
                "created": 1,
                "model": "gpt-5.1-codex",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            },
        ]
        return web.Response(
            text="".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
            + "data: [DONE]\n\n",
            content_type="text/event-stream",
        )

    network = TLSNetwork(tls_contexts[1])
    async with peer(tls_contexts[0], respond) as (base, received):
        stream = await copilot_model.chat_completion(
            "github_copilot/gpt-5.1-codex",
            [{"role": "user", "content": "hello"}],
            api_base=base,
            api_key="synthetic-marker",
            transport=network,
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks = [chunk async for chunk in stream]
        assert len(received) == 1 and received[0]["body"]["stream"]
        assert (
            "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
            == "native stream"
        )
        assert any(c.choices and c.choices[0].finish_reason == "stop" for c in chunks)
        assert any(getattr(c, "usage", None) and c.usage.completion_tokens == 4 for c in chunks)
    assert network.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "responses"])
@pytest.mark.parametrize("failure", ["disconnect", "422"])
async def test_sdk_does_not_replay_post_on_disconnect_or_translation_error(
    tls_contexts, surface, failure
):
    async def respond(request, payload):
        if failure == "disconnect":
            request.transport.close()
            return web.Response()
        return web.json_response(
            {"error": {"message": "messages must alternate roles"}}, status=422
        )

    network = TLSNetwork(tls_contexts[1])
    async with peer(tls_contexts[0], respond) as (base, received):
        call = copilot_model.chat_completion if surface == "chat" else copilot_model.responses
        input = [{"role": "user", "content": "hello"}] if surface == "chat" else "hello"
        with pytest.raises(Exception) as caught:
            await call(
                "github_copilot/gpt-5.1-codex",
                input,
                api_base=base,
                api_key="synthetic-marker",
                transport=network,
            )
        assert len(received) == 1
        assert caught.value.unsafe_to_replay
    assert network.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "responses"])
async def test_auth_header_override_closes_owned_transport_without_sending(tls_contexts, surface):
    async def respond(request, payload):
        raise AssertionError("preflight failure must not send")

    network = TLSNetwork(tls_contexts[1])
    async with peer(tls_contexts[0], respond) as (base, received):
        call = copilot_model.chat_completion if surface == "chat" else copilot_model.responses
        input = [{"role": "user", "content": "hello"}] if surface == "chat" else "hello"
        with pytest.raises(ValueError, match="authentication and destination"):
            await call(
                "github_copilot/gpt-5.1-codex",
                input,
                api_base=base,
                api_key="synthetic-marker",
                transport=network,
                extra_headers={"Authorization": "untrusted"},
            )
        assert not received
    assert network.closed


@pytest.mark.asyncio
async def test_cleanup_failure_after_success_cannot_allow_replay(tls_contexts):
    async def respond(request, payload):
        return web.json_response(response_payload())

    class FailedClose(TLSNetwork):
        async def aclose(self):
            await super().aclose()
            raise RuntimeError("synthetic close failure")

    network = FailedClose(tls_contexts[1])
    async with peer(tls_contexts[0], respond) as (base, received):
        with pytest.raises(RuntimeError, match="synthetic close failure") as caught:
            await copilot_model.responses(
                "github_copilot/gpt-5.1-codex",
                "hello",
                api_base=base,
                api_key="synthetic-marker",
                transport=network,
            )
        assert len(received) == 1 and caught.value.unsafe_to_replay
    assert network.closed
