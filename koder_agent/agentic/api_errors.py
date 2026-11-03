"""API error classification with user-friendly messages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ApiErrorCategory(Enum):
    RATE_LIMIT = "rate_limit"
    OVERLOADED = "overloaded"
    AUTH = "auth"
    GITHUB_COPILOT_AUTH = "github_copilot_auth"
    PROVIDER_BINDING = "provider_binding"
    CONTEXT_OVERFLOW = "context_overflow"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER = "server"
    MODEL_NOT_FOUND = "model_not_found"
    CONTENT_FILTER = "content_filter"
    UNKNOWN = "unknown"


# Retry eligibility only; the owning runtime decides whether replay is safe.
_RETRYABLE = {
    ApiErrorCategory.RATE_LIMIT,
    ApiErrorCategory.OVERLOADED,
    ApiErrorCategory.TIMEOUT,
    ApiErrorCategory.CONNECTION,
    ApiErrorCategory.SERVER,
}

_USER_MESSAGES = {
    ApiErrorCategory.RATE_LIMIT: "Rate limit exceeded.",
    ApiErrorCategory.OVERLOADED: "API is overloaded (529).",
    ApiErrorCategory.AUTH: "Authentication failed. Check your API key (KODER_API_KEY or provider-specific key).",
    ApiErrorCategory.GITHUB_COPILOT_AUTH: (
        "GitHub Copilot authentication expired or failed. Run "
        "`koder auth login github_copilot` to complete GitHub device login again, "
        "then retry the Copilot model."
    ),
    ApiErrorCategory.PROVIDER_BINDING: (
        "Provider OAuth binding required. Use /vault unlock, then "
        "/vault bind-provider <provider> for this workspace."
    ),
    ApiErrorCategory.CONTEXT_OVERFLOW: "Context window exceeded. Try /compact to reduce conversation size.",
    ApiErrorCategory.TIMEOUT: "Request timed out.",
    ApiErrorCategory.CONNECTION: "Connection failed. Check your network and API endpoint.",
    ApiErrorCategory.SERVER: "Server error.",
    ApiErrorCategory.MODEL_NOT_FOUND: "Model not found. Check your KODER_MODEL setting. Use 'sonnet', 'opus', or 'haiku' for Claude models.",
    ApiErrorCategory.CONTENT_FILTER: "Request rejected by content filter.",
    ApiErrorCategory.UNKNOWN: "An unexpected error occurred.",
}


@dataclass(frozen=True)
class ClassifiedError:
    category: ApiErrorCategory
    user_message: str
    original_error: Exception
    should_retry: bool
    status_code: int | None = None


# Phrases a provider uses when a request exceeds the model's context window.
_CONTEXT_OVERFLOW_PHRASES = (
    "context length",
    "context_length_exceeded",
    "context window",
    "maximum context",
    "too many tokens",
    "prompt is too long",
)


def is_explicit_context_overflow(error: BaseException) -> bool:
    """Whether ``error`` states outright that the request exceeded the context window."""
    if type(error).__name__ == "ContextWindowExceededError":
        return True
    msg = str(error).lower()
    return any(phrase in msg for phrase in _CONTEXT_OVERFLOW_PHRASES)


def _provider_binding_required(error: BaseException) -> bool:
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        if getattr(current, "provider_oauth_binding_required", False):
            return True
        pending.extend(
            (getattr(current, "original_exception", None), current.__cause__, current.__context__)
        )
    return False


def classify_api_error(
    error: Exception,
    status_code: int | None = None,
) -> ClassifiedError:
    """Describe the failure; retry eligibility is not a scheduled-attempt receipt.

    An endpoint's refusal of the prompt-cache fields a user declaration added
    is unknown whatever its text says: never an overflow to compact and resend
    (design X10), and shown with the hint that names the setting to reset.
    """
    from .request_context import prompt_cache_error_hint

    msg = str(error).lower()

    if _provider_binding_required(error):
        category = ApiErrorCategory.PROVIDER_BINDING
    elif prompt_cache_error_hint(error) is not None:
        category = ApiErrorCategory.UNKNOWN
    elif "github_copilot" in msg and (
        "failed to refresh api key" in msg
        or "copilot_internal/v2/token" in msg
        or "github copilot api key" in msg
    ):
        category = ApiErrorCategory.GITHUB_COPILOT_AUTH
    # Determine category from status code first
    elif status_code == 429:
        category = ApiErrorCategory.RATE_LIMIT
    elif status_code == 529:
        category = ApiErrorCategory.OVERLOADED
    elif status_code in (401, 403):
        category = ApiErrorCategory.AUTH
    elif status_code == 404 and ("model" in msg or "does not exist" in msg):
        category = ApiErrorCategory.MODEL_NOT_FOUND
    elif status_code == 404:
        category = ApiErrorCategory.MODEL_NOT_FOUND
    elif status_code and 500 <= status_code < 600:
        category = ApiErrorCategory.SERVER
    # Then check error message patterns
    elif isinstance(error, TimeoutError) or "timeout" in msg or "timed out" in msg:
        category = ApiErrorCategory.TIMEOUT
    elif isinstance(error, ConnectionError) or "connection" in msg:
        category = ApiErrorCategory.CONNECTION
    elif "rate limit" in msg or "rate_limit" in msg:
        category = ApiErrorCategory.RATE_LIMIT
    elif "context length" in msg or "maximum.*tokens" in msg or "too many tokens" in msg:
        category = ApiErrorCategory.CONTEXT_OVERFLOW
    elif "api key" in msg or "unauthorized" in msg or "invalid.*key" in msg:
        category = ApiErrorCategory.AUTH
    elif "content_policy" in msg or "content filter" in msg or "safety" in msg:
        category = ApiErrorCategory.CONTENT_FILTER
    elif "overloaded" in msg:
        category = ApiErrorCategory.OVERLOADED
    elif status_code == 400 and ("context" in msg or "token" in msg):
        category = ApiErrorCategory.CONTEXT_OVERFLOW
    else:
        category = ApiErrorCategory.UNKNOWN

    return ClassifiedError(
        category=category,
        user_message=_USER_MESSAGES[category],
        original_error=error,
        should_retry=category in _RETRYABLE,
        status_code=status_code,
    )
