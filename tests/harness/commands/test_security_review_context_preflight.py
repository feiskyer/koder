from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness import review_flow


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["code", "security", "spec"])
async def test_review_context_failure_is_not_a_successful_partial_review(monkeypatch, mode):
    monkeypatch.setattr(
        review_flow,
        "select_review_diff",
        lambda **kwargs: review_flow.DiffSelection(diff="+ change", context="HEAD"),
    )
    service = SimpleNamespace(run_sync=AsyncMock(side_effect=RuntimeError("input exceeds context")))
    result = await review_flow.run_review(mode=mode, agent_service=service)
    assert result.exit_code == 2
    assert "input exceeds context" in result.text
    assert result.status == "error"
