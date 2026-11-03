"""Legacy cutover acknowledges only known authorization exits, not cleanup faults."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.egress import EgressDeniedError
from koder_agent.mcp.connection import MCPConnection
from koder_agent.mcp.legacy_consumers import LegacyMCPUse
from koder_agent.mcp.oauth import MCPOAuthConfig, MCPOAuthFlow


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["revoked", "still-authorized", "mixed-cleanup-fault"])
async def test_completed_owner_keeps_unexpected_exit_errors(kind):
    identity = MCPOAuthFlow(
        "selected", "https://example.invalid/mcp", MCPOAuthConfig(client_id="synthetic")
    ).cache_identity
    use = LegacyMCPUse(identity, object(), AsyncMock())
    if kind != "still-authorized":
        await use.aclose()
    errors = [EgressDeniedError("request_guard_denied")]
    if kind == "mixed-cleanup-fault":
        errors.append(RuntimeError("cleanup remains unconfirmed"))

    @asynccontextmanager
    async def context():
        yield "connected"
        raise ExceptionGroup("SDK request task exited", errors)

    connection = MCPConnection(context)
    assert await connection.connect() == "connected"
    try:
        if kind == "revoked":
            await connection.close(expected_exit_error=use.expected_disconnect)
        else:
            with pytest.raises(ExceptionGroup) as failure:
                await connection.close(expected_exit_error=use.expected_disconnect)
            assert failure.value.exceptions == tuple(errors)
        assert connection._task.done()
        with pytest.raises(ConnectionError, match="closed"):
            await connection.connect()
    finally:
        await use.aclose()
