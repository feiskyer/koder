"""Google OAuth provider implementation.

Provides OAuth authentication for Gemini CLI (free with Google account)
using PKCE authorization code flow.

Note: This OAuth provider is named 'google' to avoid conflict with
the 'gemini' API key provider.
"""

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

import aiohttp
from litellm.llms.custom_llm import CustomLLM
from litellm.types.utils import GenericStreamingChunk, ModelResponse, Usage

from koder_agent.auth.base import OAuthProvider, OAuthResult, OAuthTokens
from koder_agent.auth.client_integration import async_get_oauth_token
from koder_agent.auth.constants import (
    CODE_ASSIST_HEADERS,
    GEMINI_CODE_ASSIST_ENDPOINT,
    GOOGLE_AUTH_URL,
    GOOGLE_CALLBACK_PATH,
    GOOGLE_CALLBACK_PORT,
    GOOGLE_CLIENT_ID,
    GOOGLE_CLIENT_SECRET,
    GOOGLE_MODELS_URL,
    GOOGLE_REDIRECT_URI,
    GOOGLE_SCOPES,
    GOOGLE_TOKEN_URL,
    GOOGLE_USERINFO_URL,
)
from koder_agent.auth.oauth_session import oauth_client_session, oauth_consumer_cache
from koder_agent.auth.tool_utils import merge_optional_params, system_text_blocks
from koder_agent.core.usage_accounting import normalize_gemini_usage

logger = logging.getLogger(__name__)


class GoogleOAuthProvider(OAuthProvider):
    """Google OAuth provider for Gemini API access.

    Uses Google's OAuth 2.0 with PKCE to authenticate users
    and obtain access tokens for Gemini API.
    """

    provider_id = "google"
    auth_url = GOOGLE_AUTH_URL
    token_url = GOOGLE_TOKEN_URL
    redirect_uri = GOOGLE_REDIRECT_URI
    client_id = GOOGLE_CLIENT_ID
    client_secret = GOOGLE_CLIENT_SECRET
    scopes = GOOGLE_SCOPES
    callback_port = GOOGLE_CALLBACK_PORT
    callback_path = GOOGLE_CALLBACK_PATH

    def _build_auth_params(self) -> Dict[str, str]:
        """Build Google-specific authorization parameters."""
        params = super()._build_auth_params()

        # Google-specific parameters
        params["access_type"] = "offline"  # Request refresh token
        params["prompt"] = "consent"  # Force consent to get refresh token

        return params

    async def _process_token_response(self, token_data: Dict[str, Any]) -> OAuthResult:
        """Process Google token response.

        Args:
            token_data: Token response from Google

        Returns:
            OAuthResult with tokens or error
        """
        access_token = token_data.get("access_token")
        refresh_token = token_data.get("refresh_token")
        expires_in = token_data.get("expires_in", 3600)

        if not access_token:
            return OAuthResult(success=False, error="Missing access_token in response")

        if not refresh_token:
            return OAuthResult(
                success=False,
                error="Missing refresh_token in response. Try revoking access and re-authenticating.",
            )

        # Calculate expiry timestamp
        expires_at = int(time.time() * 1000) + (expires_in * 1000)

        # Fetch user info
        email = None
        user_info = await self.get_user_info(access_token)
        if user_info:
            email = user_info.get("email")

        tokens = OAuthTokens(
            provider=self.provider_id,
            access_token=access_token,
            refresh_token=refresh_token,
            expires_at=expires_at,
            email=email,
        )

        return OAuthResult(success=True, tokens=tokens)

    async def get_user_info(self, access_token: str) -> Optional[Dict[str, Any]]:
        """Fetch user info from Google.

        Args:
            access_token: Valid access token

        Returns:
            User info dict with email and profile info
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{GOOGLE_USERINFO_URL}?alt=json",
                    headers=self.get_auth_headers(access_token),
                ) as response:
                    if response.ok:
                        return await response.json()
        except Exception:
            logger.debug("Failed to fetch Google user info", exc_info=True)
        return None

    async def revoke_token(self, token: str) -> bool:
        """Revoke a Google OAuth token.

        Args:
            token: Access or refresh token to revoke

        Returns:
            True if revocation succeeded
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://oauth2.googleapis.com/revoke",
                    data={"token": token},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                ) as response:
                    return response.ok
        except Exception:
            return False

    async def list_models(self, access_token: str, verbose: bool = False) -> tuple[list[str], dict]:
        """List available Gemini models.

        Note: The OAuth scope may not include model listing permission.
        Falls back to known models if API call fails.

        Args:
            access_token: Valid Google OAuth access token
            verbose: If True, return detailed status info

        Returns:
            Tuple of (model list, status dict with 'source' and optional 'error')
        """
        models = []
        status = {"source": "api", "error": None}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    GOOGLE_MODELS_URL,
                    headers=self.get_auth_headers(access_token),
                ) as response:
                    if response.ok:
                        data = await response.json()
                        for model in data.get("models", []):
                            model_name = model.get("name", "")
                            # Extract model ID from "models/gemini-xxx" format
                            if model_name.startswith("models/"):
                                model_id = model_name[7:]  # Remove "models/" prefix
                                # Filter for generation models (exclude embedding, etc.)
                                if "generateContent" in model.get("supportedGenerationMethods", []):
                                    models.append(f"{self.provider_id}/{model_id}")
                    else:
                        error_text = await response.text()
                        status["error"] = f"API returned {response.status}: {error_text[:200]}"
        except Exception as e:
            status["error"] = f"API request failed: {str(e)}"

        # Fallback to known models if API call fails or returns empty
        if not models:
            status["source"] = "fallback"
            models = [
                # Gemini 3 models (preview)
                f"{self.provider_id}/gemini-3-pro-preview",
                f"{self.provider_id}/gemini-3-flash-preview",
                # Gemini 2.5 models
                f"{self.provider_id}/gemini-2.5-pro",
                f"{self.provider_id}/gemini-2.5-flash",
                # Gemini 2.0 models
                f"{self.provider_id}/gemini-2.0-flash",
                # Legacy models
                f"{self.provider_id}/gemini-1.5-pro",
                f"{self.provider_id}/gemini-1.5-flash",
            ]

        return models, status


# Metered Gemini usageMetadata fields. totalTokenCount shows whether
# candidatesTokenCount already includes the thoughts.
_USAGE_FIELDS = (
    "promptTokenCount",
    "cachedContentTokenCount",
    "candidatesTokenCount",
    "thoughtsTokenCount",
    "toolUsePromptTokenCount",
    "totalTokenCount",
)


def update_gemini_usage(reduced: Dict[str, Any], response: Any) -> None:
    """Keep the last reported value of each metered ``usageMetadata`` field.

    ``response`` is one unwrapped response or stream chunk. Stream chunks repeat
    cumulative counts, and a usage-only tail chunk without candidates still
    counts, so a later value replaces an earlier one.
    """
    usage = response.get("usageMetadata") if isinstance(response, dict) else None
    if isinstance(usage, dict):
        reduced.update((name, usage[name]) for name in _USAGE_FIELDS if usage.get(name) is not None)


def report_gemini_usage(
    observer: Any, raw_usage: Dict[str, Any], *, final: bool = True
) -> Optional[Dict[str, Any]]:
    """Report one response's raw usage and return it as LiteLLM usage.

    ``final`` is False for the running counts of a failed or cut-off stream.

    ``promptTokenCount`` already includes cached content and thoughts are output;
    tool-use prompt tokens stay in the raw report instead of the prompt count.
    Without reported usage nothing is reported and None is returned.
    """
    if not raw_usage:
        return None
    if observer is not None:
        try:
            observer.report("gemini", raw_usage, final=final)
        except Exception:
            logger.debug("Usage observer failed for a Gemini response", exc_info=True)
    record = normalize_gemini_usage(raw_usage)
    if record.input_total is None and record.output_total is None:
        return None
    prompt, completion = record.input_total or 0, record.output_total or 0
    usage: Dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    details = {
        name: tokens
        for name, tokens in (
            ("cached_tokens", record.cache_read),
            ("cache_write_tokens", record.cache_write),
        )
        if tokens is not None
    }
    if details:
        usage["prompt_tokens_details"] = details
    if record.reasoning_output is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": record.reasoning_output}
    return usage


def gemini_stream_error(payload: Any, provider: str) -> Optional[Exception]:
    """Return the error a Gemini stream payload reports instead of a response, if any.

    The endpoint can answer HTTP 200 and later send ``{"error": {...}}``. Only
    the machine-readable status and code enter the message, never the
    provider's text. The error is unsafe to replay: the provider already
    processed this request.
    """
    error = payload.get("error") if isinstance(payload, dict) else None
    if error is None:
        return None
    from agents.exceptions import ModelBehaviorError

    status = error.get("status") if isinstance(error, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    details = []
    if isinstance(status, str) and status.isidentifier() and len(status) <= 64:
        details.append(status)
    if isinstance(code, int) and not isinstance(code, bool):
        details.append(f"code {code}")
    failure = ModelBehaviorError(
        f"{provider} OAuth stream returned an error"
        + (f": {', '.join(details)}." if details else ".")
    )
    failure.unsafe_to_replay = True
    return failure


class GoogleOAuthLLM(CustomLLM):
    """Custom LiteLLM handler for Google/Gemini OAuth access.

    Uses Gemini Code Assist endpoint with Bearer token authentication
    instead of API key authentication.
    """

    def __init__(self):
        """Initialize Google OAuth LLM handler."""
        super().__init__()
        self.provider_id = "google"
        self._managed_project_id: Optional[str] = None
        self._stored_project_id: Optional[str] = None
        self._session_id = f"agent-{uuid.uuid4()}"
        self._last_request_message_count: int = 0
        self._last_request_model: Optional[str] = None

    async def _get_access_token(self) -> Optional[str]:
        """Get OAuth access token for Google."""
        tokens = await async_get_oauth_token(self.provider_id)
        if tokens:
            return tokens.access_token
        return None

    async def _require_access_token(self) -> str:
        """Return a valid OAuth token or raise a helpful error."""
        access_token = await self._get_access_token()
        if not access_token:
            raise ValueError(
                "No OAuth token available for Google. "
                "Run 'koder auth login google' to authenticate."
            )
        return access_token

    async def _ensure_project_context(self, access_token: str, prefer_managed: bool = True) -> str:
        """Ensure we have a valid managed project ID.

        Calls loadCodeAssist API to get the user's managed project.
        If not onboarded, calls onboardUser to create one.

        Args:
            access_token: Valid OAuth access token
            prefer_managed: If True, prefer managed project; if False, prefer stored

        Returns:
            Managed project ID
        """
        cache = oauth_consumer_cache(self.provider_id)
        managed = cache.get("managed_project_id") if cache is not None else self._managed_project_id
        stored = cache.get("stored_project_id") if cache is not None else self._stored_project_id
        if prefer_managed and managed:
            return managed
        if not prefer_managed and stored:
            return stored

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            **CODE_ASSIST_HEADERS,
        }

        # Try to load existing project
        async with oauth_client_session(self.provider_id, access_token) as session:
            # First, try loadCodeAssist
            load_body = {
                "metadata": {
                    "ideType": "IDE_UNSPECIFIED",
                    "platform": "PLATFORM_UNSPECIFIED",
                    "pluginType": "GEMINI",
                }
            }

            async with session.post(
                f"{GEMINI_CODE_ASSIST_ENDPOINT}/v1internal:loadCodeAssist",
                json=load_body,
                headers=headers,
            ) as response:
                if response.ok:
                    data = await response.json()
                    if data.get("cloudaicompanionProject"):
                        project_id = data["cloudaicompanionProject"]
                        if cache is not None:
                            cache["managed_project_id"] = project_id
                        else:
                            self._managed_project_id = project_id
                        return project_id

            # If no project, try to onboard with FREE tier
            onboard_body = {
                "tierId": "FREE",
                "metadata": {
                    "ideType": "IDE_UNSPECIFIED",
                    "platform": "PLATFORM_UNSPECIFIED",
                    "pluginType": "GEMINI",
                },
            }

            for _ in range(5):  # Retry up to 5 times
                async with session.post(
                    f"{GEMINI_CODE_ASSIST_ENDPOINT}/v1internal:onboardUser",
                    json=onboard_body,
                    headers=headers,
                ) as response:
                    if response.ok:
                        data = await response.json()
                        if data.get("done"):
                            project_id = (
                                data.get("response", {})
                                .get("cloudaicompanionProject", {})
                                .get("id")
                            )
                            if project_id:
                                if cache is not None:
                                    cache["managed_project_id"] = project_id
                                else:
                                    self._managed_project_id = project_id
                                return project_id

                # Wait before retrying
                await asyncio.sleep(3)

        raise ValueError(
            "Failed to get managed project for Google OAuth. "
            "Please ensure your Google account has access to Gemini."
        )

    def _build_request_body(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        project_id: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build Gemini Code Assist request body.

        Wraps the request in the format expected by cloudcode-pa.googleapis.com.

        Args:
            model: Model name
            messages: OpenAI-style messages
            project_id: Managed project ID from loadCodeAssist
            **kwargs: Additional generation config
        """
        from koder_agent.auth.tool_utils import (
            convert_tool_calls_to_gemini_parts,
            convert_tool_message_to_gemini_part,
            convert_tools_to_gemini_format,
        )

        # Convert OpenAI-style messages to Gemini format
        contents = []
        system_parts: List[Dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls")

            if role in ("system", "developer"):
                # Merge all system messages in order: later ones (e.g. post-compact
                # file restorations) must not replace the leading system prompt.
                system_parts.extend({"text": text} for text in system_text_blocks(content))
                continue

            # Handle tool result messages
            if role == "tool":
                # Tool results go as user role with functionResponse part
                tool_part = convert_tool_message_to_gemini_part(msg)
                contents.append({"role": "user", "parts": [tool_part]})
                continue

            # Map roles: user->user, assistant->model
            gemini_role = "model" if role == "assistant" else "user"
            parts: List[Dict[str, Any]] = []

            # Convert content
            if isinstance(content, str) and content:
                parts.append({"text": content})
            elif isinstance(content, list):
                # Handle multimodal content
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            parts.append({"text": item.get("text", "")})
                        elif item.get("type") == "image_url":
                            # Handle image content
                            image_url = item.get("image_url", {})
                            if isinstance(image_url, dict):
                                url = image_url.get("url", "")
                                if url.startswith("data:"):
                                    # Base64 image
                                    parts.append({"inline_data": {"data": url}})

            # Handle tool calls from assistant messages
            if tool_calls and isinstance(tool_calls, list):
                tool_call_parts = convert_tool_calls_to_gemini_parts(tool_calls)
                parts.extend(tool_call_parts)

            if parts:
                contents.append({"role": gemini_role, "parts": parts})

        # Build request payload
        request_payload: Dict[str, Any] = {"contents": contents}

        if system_parts:
            request_payload["systemInstruction"] = {"parts": system_parts}

        # Add generation config
        generation_config: Dict[str, Any] = {}
        if "temperature" in kwargs:
            generation_config["temperature"] = kwargs["temperature"]
        if "max_tokens" in kwargs:
            generation_config["maxOutputTokens"] = kwargs["max_tokens"]
        if "top_p" in kwargs:
            generation_config["topP"] = kwargs["top_p"]

        if generation_config:
            request_payload["generationConfig"] = generation_config

        # Convert and add tools if provided
        tools = kwargs.get("tools")
        if tools:
            gemini_tools = convert_tools_to_gemini_format(tools)
            if gemini_tools:
                request_payload["tools"] = gemini_tools

        # Extract model name without provider prefix
        model_name = model
        if "/" in model:
            model_name = model.split("/")[-1]

        return {
            "project": project_id,
            "model": model_name,
            "request": request_payload,
        }

    def _parse_response(self, response_data: Dict[str, Any], observer: Any = None) -> ModelResponse:
        """Parse Gemini response into LiteLLM ModelResponse format."""
        from koder_agent.auth.tool_utils import extract_tool_calls_from_gemini_response

        # Handle wrapped response format
        if "response" in response_data:
            response_data = response_data["response"]

        # Extract content and tool calls from candidates
        content = ""
        tool_calls: Optional[List[Dict[str, Any]]] = None

        if "candidates" in response_data:
            candidates = response_data["candidates"]
            if candidates and len(candidates) > 0:
                candidate = candidates[0]
                if "content" in candidate:
                    parts = candidate["content"].get("parts", [])
                    for part in parts:
                        if "text" in part:
                            content += part["text"]

        # Extract tool calls
        tool_calls = extract_tool_calls_from_gemini_response(
            response_data,
            session_id=self._session_id,
            message_count=self._last_request_message_count,
            model=self._last_request_model,
        )

        # Extract usage
        raw_usage: Dict[str, Any] = {}
        update_gemini_usage(raw_usage, response_data)
        usage = Usage(**(report_gemini_usage(observer, raw_usage) or {}))

        # Build message based on whether we have tool calls
        if tool_calls:
            message: Dict[str, Any] = {
                "role": "assistant",
                "content": content if content else None,
                "tool_calls": tool_calls,
            }
            finish_reason = "tool_calls"
        else:
            message = {
                "role": "assistant",
                "content": content,
            }
            finish_reason = "stop"

        return ModelResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=response_data.get("model", "gemini"),
            choices=[
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            usage=usage,
        )

    def completion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> ModelResponse:
        """Sync entry point of the litellm CustomLLM contract.

        Koder's runtime invokes providers exclusively through the async
        litellm paths, so the sync interface is intentionally async-only.
        """
        raise NotImplementedError("Use acompletion for Google OAuth")

    async def acompletion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> ModelResponse:
        """Async completion using Gemini Code Assist endpoint."""
        access_token = await self._require_access_token()
        merged_kwargs = merge_optional_params(kwargs)
        observer = merged_kwargs.pop("koder_usage_observer", None)

        # Get managed project ID
        project_id = await self._ensure_project_context(access_token)

        # Determine if streaming
        stream = merged_kwargs.get("stream", False)

        # Build request with managed project ID
        body = self._build_request_body(model, messages, project_id, **merged_kwargs)

        # Determine action
        action = "streamGenerateContent" if stream else "generateContent"
        url = f"{GEMINI_CODE_ASSIST_ENDPOINT}/v1internal:{action}"
        if stream:
            url += "?alt=sse"

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            **CODE_ASSIST_HEADERS,
        }

        async with oauth_client_session(self.provider_id, access_token) as session:
            async with session.post(
                url,
                json=body,
                headers=headers,
            ) as response:
                if not response.ok:
                    error_text = await response.text()
                    raise ValueError(f"Google OAuth API error ({response.status}): {error_text}")

                if stream:
                    # Handle streaming response
                    return await self._handle_streaming_response(response, model, observer)
                else:
                    response_data = await response.json()
                    return self._parse_response(response_data, observer)

    async def _handle_streaming_response(
        self,
        response: aiohttp.ClientResponse,
        model: str,
        observer: Any = None,
    ) -> ModelResponse:
        """Handle SSE streaming response and return complete ModelResponse."""
        from koder_agent.auth.tool_utils import extract_tool_calls_from_gemini_response

        full_content = ""
        all_tool_calls: List[Dict[str, Any]] = []
        last_data: Optional[Dict[str, Any]] = None
        raw_usage: Dict[str, Any] = {}

        try:
            async for line in response.content:
                line_str = line.decode("utf-8").strip()
                if not line_str or not line_str.startswith("data:"):
                    continue

                try:
                    data = json.loads(line_str[5:].strip())
                    failure = gemini_stream_error(data, "Google")
                    if failure is not None:
                        raise failure
                    last_data = data
                    # Handle wrapped response
                    if "response" in data:
                        data = data["response"]
                    update_gemini_usage(raw_usage, data)

                    if "candidates" in data:
                        for candidate in data["candidates"]:
                            if "content" in candidate:
                                for part in candidate["content"].get("parts", []):
                                    if "text" in part:
                                        full_content += part["text"]
                except json.JSONDecodeError:
                    continue
        except BaseException:
            # Failed or cut off: report the usage reduced so far, then re-raise.
            report_gemini_usage(observer, raw_usage, final=False)
            raise

        # Extract tool calls from final response
        if last_data:
            tool_calls = extract_tool_calls_from_gemini_response(last_data)
            if tool_calls:
                all_tool_calls = tool_calls

        # Build message based on whether we have tool calls
        if all_tool_calls:
            message: Dict[str, Any] = {
                "role": "assistant",
                "content": full_content if full_content else None,
                "tool_calls": all_tool_calls,
            }
            finish_reason = "tool_calls"
        else:
            message = {
                "role": "assistant",
                "content": full_content,
            }
            finish_reason = "stop"

        return ModelResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=model,
            choices=[
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            usage=report_gemini_usage(observer, raw_usage),
        )

    def streaming(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> Iterator[GenericStreamingChunk]:
        """Sync entry point of the litellm CustomLLM contract.

        Koder's runtime invokes providers exclusively through the async
        litellm paths, so the sync interface is intentionally async-only.
        """
        raise NotImplementedError("Use astreaming for Google OAuth")

    async def astreaming(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> AsyncIterator[GenericStreamingChunk]:
        """Async streaming using Gemini Code Assist endpoint."""
        from koder_agent.auth.tool_utils import extract_tool_calls_from_gemini_response

        access_token = await self._require_access_token()
        merged_kwargs = merge_optional_params(kwargs)
        observer = merged_kwargs.pop("koder_usage_observer", None)

        # Get managed project ID (required for API access)
        project_id = await self._ensure_project_context(access_token)

        # Build request with streaming enabled and managed project ID
        merged_kwargs["stream"] = True
        body = self._build_request_body(model, messages, project_id, **merged_kwargs)

        url = f"{GEMINI_CODE_ASSIST_ENDPOINT}/v1internal:streamGenerateContent?alt=sse"

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **CODE_ASSIST_HEADERS,
        }

        async with oauth_client_session(self.provider_id, access_token) as session:
            async with session.post(
                url,
                json=body,
                headers=headers,
            ) as response:
                if not response.ok:
                    error_text = await response.text()
                    raise ValueError(f"Google OAuth API error ({response.status}): {error_text}")

                chunk_index = 0
                has_tool_calls = False
                last_data: Optional[Dict[str, Any]] = None
                raw_usage: Dict[str, Any] = {}

                try:
                    async for line in response.content:
                        line_str = line.decode("utf-8").strip()
                        if not line_str or not line_str.startswith("data:"):
                            continue

                        try:
                            data = json.loads(line_str[5:].strip())
                            failure = gemini_stream_error(data, "Google")
                            if failure is not None:
                                raise failure
                            last_data = data
                            # Handle wrapped response
                            if "response" in data:
                                data = data["response"]
                            update_gemini_usage(raw_usage, data)

                            if "candidates" in data:
                                for candidate in data["candidates"]:
                                    if "content" in candidate:
                                        for part in candidate["content"].get("parts", []):
                                            if "text" in part:
                                                yield GenericStreamingChunk(
                                                    text=part["text"],
                                                    is_finished=False,
                                                    finish_reason=None,
                                                    usage=None,
                                                    index=chunk_index,
                                                )
                                                chunk_index += 1
                                            elif "functionCall" in part:
                                                # Yield tool call
                                                has_tool_calls = True
                                                func_call = part["functionCall"]
                                                name = func_call.get("name", "")
                                                args = func_call.get("args", {})
                                                call_id = func_call.get(
                                                    "id", f"call_{uuid.uuid4().hex[:8]}"
                                                )
                                                yield GenericStreamingChunk(
                                                    text="",
                                                    is_finished=False,
                                                    finish_reason=None,
                                                    usage=None,
                                                    index=chunk_index,
                                                    tool_use={
                                                        "id": call_id,
                                                        "type": "function",
                                                        "function": {
                                                            "name": name,
                                                            "arguments": (
                                                                json.dumps(args)
                                                                if isinstance(args, dict)
                                                                else str(args)
                                                            ),
                                                        },
                                                    },
                                                )
                                                chunk_index += 1
                        except json.JSONDecodeError:
                            continue

                    # Check for tool calls in final data (in case not detected in stream)
                    if last_data and not has_tool_calls:
                        tool_calls = extract_tool_calls_from_gemini_response(last_data)
                        if tool_calls:
                            has_tool_calls = True
                            # Yield any tool calls from final data
                            for tc in tool_calls:
                                yield GenericStreamingChunk(
                                    text="",
                                    is_finished=False,
                                    finish_reason=None,
                                    usage=None,
                                    index=chunk_index,
                                    tool_use={
                                        "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                                        "type": "function",
                                        "function": tc.get("function", {}),
                                    },
                                )
                                chunk_index += 1
                except BaseException:
                    # Failed or cut off: report the usage reduced so far, then re-raise.
                    report_gemini_usage(observer, raw_usage, final=False)
                    raise

                # Final chunk with appropriate finish reason and provider-reported usage
                finish_reason = "tool_calls" if has_tool_calls else "stop"
                yield GenericStreamingChunk(
                    text="",
                    is_finished=True,
                    finish_reason=finish_reason,
                    usage=report_gemini_usage(observer, raw_usage),
                    index=chunk_index,
                )
