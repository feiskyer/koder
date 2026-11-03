"""Tests for API error classification."""

import logging

import pytest

from koder_agent.agentic.api_errors import (
    ApiErrorCategory,
    classify_api_error,
)


def test_rate_limit_429():
    err = classify_api_error(Exception("Rate limit exceeded"), status_code=429)
    assert err.category == ApiErrorCategory.RATE_LIMIT
    assert "rate limit" in err.user_message.lower()
    assert err.should_retry


def test_rate_limit_529():
    err = classify_api_error(Exception("API overloaded"), status_code=529)
    assert err.category == ApiErrorCategory.OVERLOADED
    assert err.should_retry


def test_auth_error_401():
    err = classify_api_error(Exception("Unauthorized"), status_code=401)
    assert err.category == ApiErrorCategory.AUTH
    assert "api key" in err.user_message.lower() or "auth" in err.user_message.lower()
    assert not err.should_retry


def test_auth_error_403():
    err = classify_api_error(Exception("Forbidden"), status_code=403)
    assert err.category == ApiErrorCategory.AUTH
    assert not err.should_retry


def test_wrapped_workspace_oauth_denial_is_not_a_retryable_server_error():
    from koder_agent.auth.token_storage import OAuthVaultRequiredError

    error = RuntimeError("SDK wrapper")
    error.original_exception = OAuthVaultRequiredError("explicit binding required")
    classified = classify_api_error(error, status_code=500)
    assert classified.category == ApiErrorCategory.PROVIDER_BINDING
    assert not classified.should_retry
    assert "/vault bind-provider" in classified.user_message


def test_github_copilot_refresh_auth_error():
    err = classify_api_error(
        Exception(
            "litellm.BadRequestError: GetLLMProvider Exception - "
            "litellm.AuthenticationError: Failed to refresh API key: "
            "Failed to refresh API key after maximum retries\n\n"
            "original model: github_copilot/claude-sonnet-4.6"
        )
    )
    assert err.category == ApiErrorCategory.GITHUB_COPILOT_AUTH
    assert "GitHub Copilot" in err.user_message
    assert "koder auth login github_copilot" in err.user_message
    assert not err.should_retry


def test_prompt_too_long():
    err = classify_api_error(
        Exception(
            "This model's maximum context length is 200000 tokens. However, your messages resulted in 250000 tokens"
        ),
        status_code=400,
    )
    assert err.category == ApiErrorCategory.CONTEXT_OVERFLOW
    assert "context" in err.user_message.lower() or "compact" in err.user_message.lower()


def test_invalid_api_key():
    err = classify_api_error(Exception("Invalid API key provided"), status_code=401)
    assert err.category == ApiErrorCategory.AUTH


def test_timeout():
    err = classify_api_error(TimeoutError("Request timed out"), status_code=None)
    assert err.category == ApiErrorCategory.TIMEOUT
    assert err.should_retry


def test_connection_error():
    err = classify_api_error(ConnectionError("Connection refused"), status_code=None)
    assert err.category == ApiErrorCategory.CONNECTION
    assert err.should_retry


def test_server_error_500():
    err = classify_api_error(Exception("Internal server error"), status_code=500)
    assert err.category == ApiErrorCategory.SERVER
    assert err.should_retry


def test_unknown_error():
    err = classify_api_error(Exception("Something weird happened"), status_code=None)
    assert err.category == ApiErrorCategory.UNKNOWN
    assert err.user_message  # Should still have a message


def test_model_not_found():
    err = classify_api_error(
        Exception("The model `nonexistent-model` does not exist"),
        status_code=404,
    )
    assert err.category == ApiErrorCategory.MODEL_NOT_FOUND


def test_content_filter():
    err = classify_api_error(
        Exception("content_policy_violation: Your request was rejected"),
        status_code=400,
    )
    assert err.category == ApiErrorCategory.CONTENT_FILTER
    assert not err.should_retry


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (Exception("rate-limit fixture"), 429),
        (Exception("overloaded fixture"), 529),
        (TimeoutError("request timed out"), None),
        (Exception("server fixture"), 500),
        (Exception("server fixture"), 503),
        (ConnectionError("connection fixture"), None),
    ],
)
def test_retry_eligibility_does_not_promise_a_scheduled_retry(error, status):
    classified = classify_api_error(error, status_code=status)

    assert classified.should_retry
    assert "retry" not in classified.user_message.lower()
    assert "waiting" not in classified.user_message.lower()


def test_actual_retry_owner_reports_its_attempt_without_classifier_promise(caplog):
    from koder_agent.agentic.agent import _log_api_error_on_retry

    error = Exception("temporary provider failure")
    error.status_code = 503
    with caplog.at_level(logging.INFO, logger="koder_agent.agentic.agent"):
        _log_api_error_on_retry({"exception": error, "tries": 2, "max_tries": 5})

    assert "API error (will retry):" in caplog.text
    assert "[attempt 2/5]" in caplog.text


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "wrapped"])
def test_a_refused_cache_declaration_is_never_a_context_overflow(wrapped):
    # A 400 whose text would otherwise read as an overflow (design X10).
    refusal = Exception("Unknown parameter: 'prompt_cache_key' in this context (token cache).")
    refusal.koder_prompt_cache_hint = "set model.prompt_cache.endpoint_protocol back to unknown"
    error = refusal
    if wrapped:
        try:
            raise RuntimeError("model request failed") from refusal
        except RuntimeError as outer:
            error = outer

    assert classify_api_error(refusal, status_code=400).category == ApiErrorCategory.UNKNOWN
    assert classify_api_error(error, status_code=400).category == ApiErrorCategory.UNKNOWN
    unhinted = Exception(str(refusal))
    assert classify_api_error(unhinted, status_code=400).category == (
        ApiErrorCategory.CONTEXT_OVERFLOW
    )
