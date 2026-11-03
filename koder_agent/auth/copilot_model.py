"""Request-local native Copilot conversion with an owned, single-send transport.

The caller supplies an approved endpoint, a credential marker and the transport
that authorizes it. This module never opens native credential caches.
"""

from __future__ import annotations

import asyncio
import inspect
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx

from koder_agent.litellm_cost_map import get_litellm
from koder_agent.utils.async_tasks import await_owned_task

get_litellm()

from litellm.constants import DEFAULT_CHAT_COMPLETION_PARAM_VALUES  # noqa: E402
from litellm.litellm_core_utils.litellm_logging import Logging  # noqa: E402
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler  # noqa: E402
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler  # noqa: E402
from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig  # noqa: E402
from litellm.llms.github_copilot.responses.transformation import (  # noqa: E402
    GithubCopilotResponsesAPIConfig,
)
from litellm.responses.utils import ResponsesAPIRequestUtils  # noqa: E402
from litellm.types.router import GenericLiteLLMParams  # noqa: E402
from litellm.types.utils import ModelResponse  # noqa: E402
from litellm.utils import add_provider_specific_params_to_optional_params  # noqa: E402


@dataclass(frozen=True)
class _CredentialView:
    api_key: str
    api_base: str

    def get_api_key(self):
        return self.api_key

    def get_api_base(self):
        return self.api_base


class _ChatConfig(GithubCopilotConfig):
    max_retry_on_unprocessable_entity_error = 1

    def __init__(self, credentials):
        self.authenticator = credentials

    def get_complete_url(self, **kwargs):
        # The native dispatcher normally delegates this suffix to OpenAI's
        # client; the HTTP-handler entrypoint needs the complete endpoint.
        return self.authenticator.api_base + "/chat/completions"


class _ResponsesConfig(GithubCopilotResponsesAPIConfig):
    def __init__(self, credentials):
        self.authenticator = credentials
        self._stream_item_ids_by_output_index = {}


class _SingleSendHandler(AsyncHTTPHandler):
    def __init__(self, *, transport, timeout, extra_query=None):
        super().__init__(transport=transport, timeout=timeout, follow_redirects=False)
        self._owned_client = self.client
        self._responses = []
        self._close_task = None
        self.started = False
        self.extra_query = extra_query

    async def post(
        self,
        url,
        data=None,
        json=None,
        params=None,
        headers=None,
        timeout=None,
        stream=False,
        logging_obj=None,
        files=None,
        content=None,
    ):
        # AsyncHTTPHandler.post otherwise resends connection/protocol failures
        # using a newly created client, outside the supplied transport.
        if isinstance(data, (str, bytes)):
            content, data = data, None
        headers = {name.lower(): value for name, value in (headers or {}).items()}
        if self.extra_query:
            params = httpx.QueryParams(params).merge(self.extra_query)
        request = self._owned_client.build_request(
            "POST",
            url,
            data=data,
            json=json,
            params=params,
            headers=headers,
            timeout=self.timeout if timeout is None else timeout,
            files=files,
            content=content,
        )
        self.started = True
        response = await self._owned_client.send(request, stream=stream, follow_redirects=False)
        self._responses.append(response)
        if not response.is_success:
            await response.aread()
        response.raise_for_status()
        return response

    async def close(self):
        if self._close_task is None:

            async def finish():
                try:
                    for response in self._responses:
                        await response.aclose()
                finally:
                    await self._owned_client.aclose()

            self._close_task = asyncio.create_task(finish())
        try:
            await await_owned_task(self._close_task)
        except BaseException as error:
            if self.started:
                error.unsafe_to_replay = True
            raise


class _OwnedStream:
    def __init__(self, stream, handler):
        self._stream, self._handler = stream, handler
        self._iterator = stream.__aiter__()
        self._closed = False

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._closed:
            raise StopAsyncIteration
        try:
            return await anext(self._iterator)
        except StopAsyncIteration:
            await self.aclose()
            raise
        except BaseException as error:
            error.unsafe_to_replay = True
            await self.aclose()
            raise

    async def aclose(self):
        if self._closed:
            await self._handler.close()
            return
        self._closed = True
        try:
            close = getattr(self._stream, "aclose", None)
            if close is not None:
                result = close()
                if inspect.isawaitable(result):
                    await result
        finally:
            await self._handler.close()


def _request_context(model, api_base, api_key, extra_headers, request_params):
    origin = urlsplit(api_base)
    if origin.scheme != "https" or not origin.hostname or origin.username or origin.password:
        raise ValueError("Managed Copilot requires an approved HTTPS endpoint")
    if origin.query or origin.fragment:
        raise ValueError("Managed Copilot endpoint cannot contain a query or fragment")
    headers = dict(extra_headers or {})
    if any(name.lower() in {"authorization", "host", "proxy-authorization"} for name in headers):
        raise ValueError("Copilot authentication and destination headers are managed")
    if {
        "client",
        "custom_llm_provider",
        "base_url",
        "num_retries",
        "max_retries",
    } & request_params.keys():
        raise ValueError("Copilot transport and retry settings are managed")
    raw_model = model.removeprefix("litellm/").removeprefix("github_copilot/")
    return raw_model, _CredentialView(api_key, api_base.rstrip("/")), headers


def _logging(model, input, stream, call_type, options, params):
    identifier = uuid.uuid4().hex
    log = Logging(
        model=model,
        messages=input,
        stream=stream,
        call_type=call_type,
        start_time=datetime.now(timezone.utc),
        litellm_call_id=identifier,
        function_id=identifier,
        supports_correlation_logging=False,
    )
    log.update_environment_variables(
        model=model,
        optional_params=options,
        litellm_params=params,
        stream_options=options.get("stream_options"),
    )
    return log


async def chat_completion(
    model,
    messages,
    *,
    api_base,
    api_key,
    transport,
    stream=False,
    timeout=600,
    extra_headers=None,
    extra_query=None,
    **request_params,
):
    """Use native Chat conversion; ``api_key`` is the transport's marker only."""
    handler = _SingleSendHandler(transport=transport, timeout=timeout, extra_query=extra_query)
    try:
        model, credentials, headers = _request_context(
            model,
            api_base,
            api_key,
            extra_headers,
            request_params,
        )
        config = _ChatConfig(credentials)
        options = config.map_openai_params(
            non_default_params=request_params,
            optional_params={},
            model=model,
            drop_params=False,
        )
        options = add_provider_specific_params_to_optional_params(
            optional_params=options,
            passed_params=dict(request_params),
            custom_llm_provider="github_copilot",
            openai_params=list(DEFAULT_CHAT_COMPLETION_PARAM_VALUES),
        )
        params = {"custom_llm_provider": "github_copilot", "api_base": credentials.api_base}
        log = _logging(model, messages, stream, "acompletion", options, params)
        result = await BaseLLMHTTPHandler().completion(
            model=model,
            messages=messages,
            api_base=credentials.api_base,
            api_key=credentials.api_key,
            custom_llm_provider="github_copilot",
            model_response=ModelResponse(),
            encoding=None,
            logging_obj=log,
            optional_params=options,
            timeout=timeout,
            litellm_params=params,
            acompletion=True,
            stream=stream,
            headers=headers,
            client=handler,
            provider_config=config,
        )
        if hasattr(result, "__aiter__"):
            return _OwnedStream(result, handler)
    except BaseException as error:
        if handler.started:
            error.unsafe_to_replay = True
        await handler.close()
        raise
    await handler.close()
    return result


async def responses(
    model,
    input,
    *,
    api_base,
    api_key,
    transport,
    stream=False,
    timeout=600,
    extra_headers=None,
    extra_query=None,
    **request_params,
):
    """Use native Responses conversion with a fresh item-ID map per request."""
    handler = _SingleSendHandler(transport=transport, timeout=timeout, extra_query=extra_query)
    try:
        model, credentials, headers = _request_context(
            model,
            api_base,
            api_key,
            extra_headers,
            request_params,
        )
        config = _ResponsesConfig(credentials)
        extra_body = request_params.pop("extra_body", None)
        metadata = request_params.pop("litellm_metadata", None)
        requested = ResponsesAPIRequestUtils.get_requested_response_api_optional_param(
            {**request_params, "stream": stream, "custom_llm_provider": "github_copilot"}
        )
        options = config.map_openai_params(
            response_api_optional_params=requested,
            model=model,
            drop_params=False,
        )
        params = GenericLiteLLMParams(
            api_base=credentials.api_base,
            api_key=credentials.api_key,
            custom_llm_provider="github_copilot",
            input=input,
            litellm_metadata=metadata or {},
        )
        log = _logging(model, input, stream, "aresponses", options, dict(params))
        result = await BaseLLMHTTPHandler().async_response_api_handler(
            model=model,
            input=input,
            responses_api_provider_config=config,
            response_api_optional_request_params=options,
            custom_llm_provider="github_copilot",
            litellm_params=params,
            logging_obj=log,
            extra_headers=headers,
            extra_body=extra_body,
            timeout=timeout,
            client=handler,
        )
        if hasattr(result, "__aiter__"):
            return _OwnedStream(result, handler)
        result = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            result, custom_llm_provider="github_copilot", litellm_metadata=metadata
        )
        result.hidden_params["custom_llm_provider"] = "github_copilot"
    except BaseException as error:
        if handler.started:
            error.unsafe_to_replay = True
        await handler.close()
        raise
    await handler.close()
    return result
