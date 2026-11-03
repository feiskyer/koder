"""Exchange one claimed Copilot grant without SDK cache access or replay."""

from __future__ import annotations

import json

import aiohttp

from .base import OAuthResult, OAuthTokens
from .copilot_cache import tokens_from_cache, validate_tokens


async def refresh_tokens(tokens: OAuthTokens) -> OAuthResult:
    from koder_agent.litellm_cost_map import get_litellm

    get_litellm()
    from litellm.llms.github_copilot.authenticator import Authenticator

    from .oauth_session import OAuthRefreshUncertainError, oauth_refresh_client_session

    validate_tokens(tokens)
    github_token = tokens.extra["copilot_github_token"]
    url = tokens.extra["copilot_exchange_url"]
    # This installed-SDK method is stateless; its cache-owning constructor is
    # deliberately not involved in the managed exchange.
    headers = Authenticator._get_github_headers(None, github_token)

    async def single_send(request, handler):
        try:
            return await handler(request)
        except aiohttp.ClientError:
            # aiohttp retries disconnected GETs. Token issuance must retain its
            # durable claim instead; use the public middleware boundary.
            raise OAuthRefreshUncertainError("Copilot token exchange did not complete") from None

    async with oauth_refresh_client_session(
        "github_copilot", middlewares=(single_send,)
    ) as session:
        async with session.get(url, headers=headers, allow_redirects=False) as response:
            if response.status != 200:
                return OAuthResult(False, error=f"Copilot exchange returned HTTP {response.status}")
            body = bytearray()
            async for chunk in response.content.iter_chunked(8192):
                body.extend(chunk)
                if len(body) > 65536:
                    raise OAuthRefreshUncertainError("Copilot token response exceeded its limit")
    try:
        info = json.loads(body)
        refreshed = tokens_from_cache(github_token, info, exchange_url=url)
    except (ValueError, TypeError, KeyError):
        raise OAuthRefreshUncertainError(
            "Copilot exchange returned an invalid credential"
        ) from None
    return OAuthResult(True, tokens=refreshed)
