"""Enforce owned provider deletion, including sessions that never entered context."""


async def delete_sdk_session(client, session, *, context_entered: bool):
    if getattr(client, "backend_id", None) == "e2b" and (
        not context_entered or getattr(session.state, "pause_on_exit", False) is not True
    ):
        from e2b import AsyncSandbox

        # The SDK's E2B delete is a no-op: normal teardown belongs to __aexit__.
        # Failed/cancelled startup never reaches that teardown. Its normal kill
        # is best-effort, so confirm deletion here unless a completed context
        # explicitly requested pause. E2B kill is idempotent for absent IDs.
        await AsyncSandbox.kill(session.state.sandbox_id)
    return await client.delete(session)
