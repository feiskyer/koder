"""Where a tool output takes its final form (prompt cache design 7.2.2, decision D1).

A turn sends each tool output as its tool created it. When the route serving
a session reads its history at the cached price, later turns must replay those
same bytes, so outputs are shaped once, at creation, and ``add_items`` stores
new outputs as sent. Otherwise storage keeps truncating oversized outputs
(micro-compaction), which breaks no cache and saves full-price tokens later.
"""

from __future__ import annotations

import logging
import os

from .micro_compact import configured_max_result_chars, micro_compact_enabled

logger = logging.getLogger(__name__)


def history_caching_effective(session_id: str | None = None, *, policy: bool | None = None) -> bool:
    """Whether the route serving ``session_id`` reads its history at the cached price.

    The owner's bound request context decides: the run that saves an item or a
    tool that creates an output runs inside it, on the owner's own route (an
    agent definition's or subagent model, a fork on its parent's). With a
    ``session_id`` only that session's own context counts, never a parent's.
    Outside a run, ``policy`` is the decision its owner set for the session,
    such as a child's before it copies its seed. Only without either does the
    configured main route decide. An unresolvable route or invalid cache
    setting counts as not effective, which keeps the storage-time truncation.
    """
    from ...agentic.request_context import current_request_context

    context = current_request_context()
    if context is not None and session_id in (None, context.owner_id):
        try:
            effective = context.history_caching_effective()
        except Exception:
            logger.debug("Owner's cache capabilities unresolved; truncating on save", exc_info=True)
            return False
        if effective is not None:
            return effective
    if policy is not None:
        return policy
    return _configured_history_caching()


def _configured_history_caching() -> bool:
    """Whether the configured main route reads session history at the cached price.

    Resolved from the active configuration through the prompt-cache capability
    table (design 4.1).
    """
    try:
        from ...agentic.prompt_cache import (
            resolve_cache_capabilities,
            resolve_prompt_cache_settings,
        )
        from ...config import get_config
        from ...utils.client import get_base_url, get_model_name

        config = get_config()
        settings = resolve_prompt_cache_settings(config.model)
        # The router's own result: a bare name on the native Responses client,
        # ``litellm/<namespace>/<model>`` on LiteLLM. Subscription namespaces
        # (OAuth, Copilot) match their table entries on any transport.
        model = get_model_name()
        capabilities = resolve_cache_capabilities(
            transport="litellm_chat" if model.startswith("litellm/") else "native_responses",
            model=model,
            base_url=get_base_url(),
            api_version=os.environ.get("AZURE_API_VERSION") or config.model.azure_api_version,
            mode=settings.mode,
            endpoint_protocol=settings.endpoint_protocol,
        )
    except Exception:
        logger.debug("Prompt cache capabilities unresolved; truncating on save", exc_info=True)
        return False
    return capabilities.history_caching_effective


def creation_char_cap(cap: int) -> int:
    """Lower a tool's creation cap to a smaller micro-compaction limit that storage skips.

    Only a ``KODER_MICRO_COMPACT_MAX_CHARS`` the user set counts, only while
    ``KODER_MICRO_COMPACT`` is on, and only where the running owner's history
    caching is effective; elsewhere ``add_items`` applies that limit on save,
    as before.
    """
    limit = configured_max_result_chars()
    if limit is None or limit >= cap or not micro_compact_enabled():
        return cap
    return limit if history_caching_effective() else cap
