"""Tests for AI-powered shell command classifier."""

from unittest.mock import AsyncMock, patch

import pytest

from koder_agent.harness.permissions.ai_classifier import (
    AiShellClassifier,
    ClassificationResult,
    RiskLevel,
)


def test_risk_levels():
    assert RiskLevel.SAFE.value == "safe"
    assert RiskLevel.MODERATE.value == "moderate"
    assert RiskLevel.DANGEROUS.value == "dangerous"


def test_classification_result():
    r = ClassificationResult(
        command="ls -la",
        risk_level=RiskLevel.SAFE,
        allowed=True,
        reason="Read-only directory listing",
    )
    assert r.allowed
    assert r.risk_level == RiskLevel.SAFE


@pytest.mark.asyncio
async def test_safe_command():
    """LLM should classify read-only commands as safe."""
    mock_response = '{"risk_level": "safe", "allowed": true, "reason": "Read-only listing"}'

    with patch(
        "koder_agent.utils.client.llm_completion",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        classifier = AiShellClassifier()
        result = await classifier.classify("ls -la /tmp")
        assert result.allowed
        assert result.risk_level == RiskLevel.SAFE


@pytest.mark.asyncio
async def test_dangerous_command():
    """LLM should classify destructive commands as dangerous."""
    mock_response = (
        '{"risk_level": "dangerous", "allowed": false, "reason": "Recursive force delete"}'
    )

    with patch(
        "koder_agent.utils.client.llm_completion",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        classifier = AiShellClassifier()
        result = await classifier.classify("rm -rf /")
        assert not result.allowed
        assert result.risk_level == RiskLevel.DANGEROUS


@pytest.mark.asyncio
async def test_moderate_command():
    """LLM should flag uncertain commands as moderate."""
    mock_response = (
        '{"risk_level": "moderate", "allowed": true, "reason": "Git operation, generally safe"}'
    )

    with patch(
        "koder_agent.utils.client.llm_completion",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        classifier = AiShellClassifier()
        result = await classifier.classify("git push origin main")
        assert result.risk_level == RiskLevel.MODERATE


@pytest.mark.asyncio
async def test_fallback_on_llm_error():
    """Should fall back to 'ask user' on LLM failure."""
    with patch(
        "koder_agent.utils.client.llm_completion",
        new_callable=AsyncMock,
        side_effect=Exception("API error"),
    ):
        classifier = AiShellClassifier()
        result = await classifier.classify("some command")
        assert result.risk_level == RiskLevel.MODERATE
        assert not result.allowed  # Default to deny on error
        assert result.error  # Marked as classifier failure, not a verdict


@pytest.mark.asyncio
async def test_malformed_response():
    """Should handle malformed LLM response."""
    with patch(
        "koder_agent.utils.client.llm_completion",
        new_callable=AsyncMock,
        return_value="not json at all",
    ):
        classifier = AiShellClassifier()
        result = await classifier.classify("echo hello")
        assert result.risk_level == RiskLevel.MODERATE


def test_classification_prompt_exists():
    classifier = AiShellClassifier()
    assert "safe" in classifier.system_prompt.lower()
    assert "dangerous" in classifier.system_prompt.lower()


@pytest.mark.asyncio
async def test_custom_context():
    """Should include custom context in the prompt."""
    mock_response = '{"risk_level": "safe", "allowed": true, "reason": "ok"}'

    with patch(
        "koder_agent.utils.client.llm_completion",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_llm:
        classifier = AiShellClassifier()
        await classifier.classify("make build", context="This is a Go project")
        # Verify context was included in the prompt
        call_args = mock_llm.call_args
        messages = (
            call_args[1].get("messages") or call_args[0][0]
            if call_args[0]
            else call_args[1]["messages"]
        )
        user_msg = next(m for m in messages if m["role"] == "user")
        assert "Go project" in user_msg["content"]


@pytest.mark.asyncio
async def test_classifier_calls_record_as_classifier_inside_an_agent_run(monkeypatch):
    """Classifier requests keep their own operation kind, not ``auxiliary``."""
    from types import SimpleNamespace

    import litellm

    from koder_agent.auth import oauth_routing
    from koder_agent.core.usage_collector import CLASSIFIER, MAIN, UsageOwner, usage_scope
    from koder_agent.core.usage_tracker import UsageTracker
    from koder_agent.utils import client

    model = "openai/koder-classifier-fixture"
    monkeypatch.setattr(
        client, "_resolve_completion_settings", lambda _model: (None, None, "openai", model, False)
    )
    monkeypatch.setattr(client, "_setup_provider_env_vars", lambda *_args: None)
    monkeypatch.setattr(
        client, "_compute_effective_model", lambda *_a, **_k: (model, False, "sk-synthetic")
    )
    monkeypatch.setattr(client, "get_configured_context_window", lambda *_a, **_k: 128_000)
    monkeypatch.setattr(client, "_resolve_base_url", lambda *_args: None)
    monkeypatch.setattr(
        client, "estimate_model_request_preflight", lambda **_kwargs: SimpleNamespace(fits=True)
    )

    async def acompletion(**_kwargs):
        return litellm.ModelResponse(
            model=model,
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"risk_level": "safe", "allowed": true, "reason": "ok"}',
                    },
                }
            ],
            usage={"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90},
        )

    monkeypatch.setattr(oauth_routing, "acompletion", acompletion)
    owner = UsageOwner(tracker=UsageTracker(), session_id="classifier-session")

    # Permission checks run during a turn, inside its agent-run scope.
    with usage_scope(owner, MAIN, agent_run=True) as turn:
        result = await AiShellClassifier().classify("ls -la")

    assert result.allowed
    (record,) = owner.tracker.recent_requests()
    assert (record["operation_kind"], record["owner_session_id"]) == (
        CLASSIFIER,
        "classifier-session",
    )
    assert (record["input_total"], record["output_total"]) == (80, 10)
    assert turn.run.records == []  # An auxiliary call is never part of the run.
