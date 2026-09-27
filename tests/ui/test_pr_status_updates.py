import asyncio
from types import SimpleNamespace

import pytest

from koder_agent.core.status_line import StatusLine
from koder_agent.harness.pr_status import PrStatus, PrStatusPoller


@pytest.mark.asyncio
async def test_pr_value_changes_notify_status_and_closed_owner_unsubscribes():
    poller = PrStatusPoller()
    status = StatusLine(SimpleNamespace(), "session")
    status.pr_poller = poller
    calls = []
    status.on_change(lambda: calls.append(True))
    poller._publish_status(PrStatus(1, "https://example.invalid/pr/1", "pending", 1))
    await asyncio.sleep(0)
    assert len(calls) == 1
    poller._publish_status(PrStatus(1, "https://example.invalid/pr/1", "pending", 2))
    await asyncio.sleep(0)
    assert len(calls) == 1
    poller._publish_status(None)
    await asyncio.sleep(0)
    assert len(calls) == 2
    await status.aclose()
    assert poller._callbacks == []
    poller._publish_status(PrStatus(2, "https://example.invalid/pr/2", "approved", 3))
    await asyncio.sleep(0)
    assert len(calls) == 2
