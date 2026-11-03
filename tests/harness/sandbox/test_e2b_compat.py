from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents.sandbox.types import ExecResult

from koder_agent.harness.sandbox.e2b_compat import account_aware_client


@pytest.mark.asyncio
async def test_e2b_privilege_is_limited_to_manifest_account_operations():
    class Client:
        def _wrap_session(self, inner, *, instrumentation=None):
            return inner

    result = ExecResult(stdout=b"", stderr=b"", exit_code=0)
    checked = AsyncMock(return_value=result)

    async def run(*command, **_kwargs):
        return ExecResult(stdout=b"", stderr=b"", exit_code=2) if command[0] == "getent" else result

    execute = AsyncMock(side_effect=run)
    inner = SimpleNamespace(_exec_checked_nonzero=checked, exec=execute)
    client = account_aware_client(Client)()
    assert client._wrap_session(inner) is inner
    for tool in ("groupadd", "useradd", "usermod", "chgrp"):
        assert await inner._exec_checked_nonzero(tool, "fixture") is result
        assert execute.await_args.kwargs == {"shell": False, "user": "root"}
        assert execute.await_args.args[-2:] == (tool, "fixture")
        assert "/usr/sbin" in execute.await_args.args[2]
    await inner._exec_checked_nonzero("chmod", "0600", "file")
    checked.assert_awaited_once_with("chmod", "0600", "file")
    assert inner.exec is execute


@pytest.mark.asyncio
async def test_e2b_existing_image_accounts_are_not_recreated():
    class Client:
        def _wrap_session(self, inner, **_kwargs):
            return inner

    found = ExecResult(stdout=b"existing account", stderr=b"", exit_code=0)
    inner = SimpleNamespace(_exec_checked_nonzero=AsyncMock(), exec=AsyncMock(return_value=found))
    account_aware_client(Client)()._wrap_session(inner)
    for command in (("useradd", "-U", "-M", "root"), ("groupadd", "root")):
        assert await inner._exec_checked_nonzero(*command) is found
    assert all(call.args[0] == "getent" for call in inner.exec.await_args_list)
