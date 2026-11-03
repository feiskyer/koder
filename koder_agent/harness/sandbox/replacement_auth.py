"""Retire credential grants when approved maintenance replaces compute."""

from __future__ import annotations

import asyncio

from koder_agent.utils.async_tasks import await_owned_task

from .auth_runtime import RetiringAuthConsumers
from .sessions import SandboxSessionError


class ReplacementAuthRetirement:
    """Keep the maintenance hooks without continuing grants across generations."""

    attributes = ("replacement",)

    def __init__(self, runtime):
        self.runtime = runtime
        self.runtimes = tuple(runtime._active_authority_tree())
        self._consumers = {
            item: RetiringAuthConsumers(item, operation="compute replacement")
            for item in self.runtimes
        }
        self.consumers = self._consumers[runtime]
        self._owners = {
            item: (item.control, item.control.plan, item.workspace, item.control.capture())
            for item in self.runtimes
        }
        self.captured = False

    @classmethod
    async def resolve(cls, runtime):
        retirement = cls(runtime)
        retirement.check()
        for item, consumers in retirement._consumers.items():
            for config in item._mcp_configurations:
                if not config.oauth or not config.url:
                    continue
                if item.mcp_oauth_consumer(config) is not None or await item.mcp_oauth_required(
                    config
                ):
                    consumers.vault_configs.append(config)
                elif config.name in consumers.legacy:
                    consumers.legacy_configs.append(config)
                retirement.check()
        return retirement

    def check(self):
        if tuple(self.runtime._active_authority_tree()) != self.runtimes:
            raise SandboxSessionError("Workspace descendants changed before compute replacement")
        for item, (control, plan, workspace, admission) in self._owners.items():
            if (
                item.control is not control
                or control.plan is not plan
                or item.workspace is not workspace
            ):
                raise SandboxSessionError("Workspace ownership changed before compute replacement")
            control.recheck(admission)
            self._consumers[item].check()

    def capture(self):
        self.captured = True
        for consumers in self._consumers.values():
            consumers.capture()

    async def wait(self):
        results = await await_owned_task(
            asyncio.gather(
                *(consumers.wait() for consumers in self._consumers.values()),
                return_exceptions=True,
            )
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def finish(self, runtime):
        await self._consumers[runtime].finish(runtime)

    async def abort_unfinished(self):
        if self.captured:
            await self.wait()
