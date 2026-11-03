"""Task-owned SDK sandbox sessions that outlive individual agent runs."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from koder_agent.utils.async_tasks import await_owned_task

from .cleanup import delete_sdk_session
from .control import StopResult

if TYPE_CHECKING:
    from agents import RunConfig
    from agents.sandbox import Manifest
    from agents.sandbox.session import SandboxSession, SandboxSessionState
    from agents.sandbox.session.sandbox_client import BaseSandboxClient
    from agents.sandbox.snapshot import SnapshotBase, SnapshotSpec


class SandboxSessionError(RuntimeError):
    """A sandbox lifetime failed without exposing provider credential details."""


@dataclass
class _Replacement:
    client: Any
    manifest: Any
    options: Any
    snapshot: Any
    emergency_terminate: Any
    before_create: Callable[[], Awaitable[None]]


class SandboxWorkspace:
    """Own compute lifetime, with SDK context entry/exit confined to one task.

    Runs borrow the live session; only this owner closes it. The caller settles
    its model/tool runs before closing the workspace. A failed context exit
    retains the provider resource because persistence may not have completed.
    Deletion has one owned task, shared by normal and emergency close observers.
    """

    def __init__(
        self,
        *,
        client: BaseSandboxClient,
        manifest: Manifest,
        options: Any = None,
        snapshot: SnapshotSpec | SnapshotBase | None = None,
        session_state: SandboxSessionState | None = None,
        delete_timeout: float = 5.0,
        emergency_terminate: Callable[[Any, Any], Awaitable[StopResult]] | None = None,
        close_remaining: Callable[[], float | None] | None = None,
        close_expired: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._client = client
        self._manifest = manifest
        self._options = options
        self._snapshot = snapshot
        self._resume_state = session_state
        self._delete_timeout = delete_timeout
        self._emergency_terminate = emergency_terminate
        self._close_remaining = close_remaining
        self._close_expired = close_expired
        self._close_timed_out = False
        self._session: SandboxSession | None = None
        self._ready: asyncio.Future[SandboxSession] | None = None
        self._lifetime: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()
        self._replacement: _Replacement | None = None
        self._closing = False
        self._cleanup_error: str | None = None
        self._delete_task: asyncio.Task[None] | None = None
        self._provider_stop_task: asyncio.Task[None] | None = None
        self._emergency_task: asyncio.Task[StopResult] | None = None
        self._emergency_requested = False
        self.emergency_result: StopResult | None = None

    async def replace_compute(
        self,
        *,
        client,
        manifest,
        options,
        snapshot,
        emergency_terminate,
        before_create: Callable[[], Awaitable[None]],
    ):
        """Replace a settled workspace on the task that owns its SDK contexts.

        The caller must close admission and capture a validated workspace-only
        snapshot first. The callback publishes the new generation only after
        the old context and resource have finished closing.
        """
        await self.start()
        if self._stop.is_set() or self._replacement is not None:
            raise SandboxSessionError("sandbox replacement is unavailable")
        self._ready = asyncio.get_running_loop().create_future()
        self._replacement = _Replacement(
            client, manifest, options, snapshot, emergency_terminate, before_create
        )
        self._wake.set()
        return await asyncio.shield(self._ready)

    async def start(self) -> SandboxSession:
        """Start once, or return the same live session on a subsequent turn."""
        if self._stop.is_set():
            raise SandboxSessionError("sandbox workspace is closed")
        if self._lifetime is None:
            self._ready = asyncio.get_running_loop().create_future()
            self._lifetime = asyncio.create_task(self._run_lifetime())
        ready = self._ready
        assert ready is not None
        try:
            return await asyncio.shield(ready)
        except BaseException:
            with suppress(Exception, asyncio.CancelledError):
                await self.aclose()
            raise

    async def run_config(
        self, base: RunConfig | None = None, *, cwd: str | None = None
    ) -> RunConfig:
        """Bind a Runner to this workspace without giving it cleanup ownership."""
        from agents import RunConfig
        from agents.sandbox import SandboxRunConfig

        session = await self.start()
        return replace(base or RunConfig(), sandbox=SandboxRunConfig(session=session, cwd=cwd))

    @property
    def state_available(self) -> bool:
        """Whether creation has produced a session state, including a retained old one."""
        return self._session is not None

    def serialize_state(self) -> dict[str, object]:
        """Serialize compute state separately from an injected-session RunState."""
        if self._session is None:
            raise SandboxSessionError("sandbox workspace has not started")
        return self._client.serialize_session_state(self._session.state)

    async def aclose(self) -> None:
        """Join one cleanup operation even when the closing caller is cancelled."""
        if self._close_task is None:
            self._stop.set()
            self._wake.set()
            self._close_task = asyncio.create_task(self._close())
        await await_owned_task(self._close_task)

    async def emergency_stop(self) -> StopResult:
        """Terminate a known resource without waiting for SDK context or normal close.

        A resource returned late by create remains this owner's responsibility.
        Only the lifetime task exits the SDK context, even after forced deletion.
        """
        if self._emergency_task is None:
            self._emergency_requested = True
            self._stop.set()
            self._wake.set()
            self._emergency_task = asyncio.create_task(self._emergency_stop())
        return await asyncio.shield(self._emergency_task)

    async def _emergency_stop(self) -> StopResult:
        if self._session is None:
            self.emergency_result = StopResult(
                "confirmed-deleted" if self._lifetime is None else "unconfirmed",
                "not-created" if self._lifetime is None else "awaiting-resource-identity",
            )
            return self.emergency_result
        task = self._start_delete(context_entered=False)
        done, _ = await asyncio.wait((task,), timeout=self._delete_timeout)
        if not done:
            self.emergency_result = StopResult("unconfirmed", "provider-delete-timeout")
        else:
            try:
                task.result()
            except BaseException:
                self.emergency_result = StopResult("unconfirmed", "provider-delete-failed")
            else:
                if self.emergency_result is None:
                    self.emergency_result = StopResult("unconfirmed", "termination-not-verified")
        assert self.emergency_result is not None
        return self.emergency_result

    def _start_delete(self, *, context_entered: bool) -> asyncio.Task[None]:
        if self._emergency_requested and self._emergency_terminate is not None:
            if self._provider_stop_task is None:
                self._provider_stop_task = asyncio.create_task(self._terminate_resource())
                self._provider_stop_task.add_done_callback(
                    lambda task: task.exception() if not task.cancelled() else None
                )
            return self._provider_stop_task
        if self._delete_task is None:
            self._delete_task = asyncio.create_task(self._delete_resource(context_entered))
            # A timed-out observer does not cancel or restart provider deletion.
            self._delete_task.add_done_callback(
                lambda task: task.exception() if not task.cancelled() else None
            )
        return self._delete_task

    async def _delete_resource(self, context_entered: bool) -> None:
        assert self._session is not None
        await delete_sdk_session(self._client, self._session, context_entered=context_entered)
        if self._emergency_requested and self.emergency_result is None:
            # Some SDK clients delete files or no-op; this is not proof that all
            # compute stopped. A verified backend adapter must supply that proof.
            self.emergency_result = StopResult("unconfirmed", "termination-not-verified")

    async def _terminate_resource(self) -> None:
        self.emergency_result = await self._emergency_terminate(self._client, self._session)
        if self.emergency_result.status == "confirmed-deleted":
            self._cleanup_error = None

    async def _close(self) -> None:
        if self._lifetime is None:
            return
        if self._ready is not None and not self._ready.done() and not self._closing:
            self._lifetime.cancel()
        try:
            await await_owned_task(self._lifetime)
        except asyncio.CancelledError:
            # A lifetime cancelled before its coroutine starts owns no handle.
            if self._session is not None:
                raise
            if self._ready is not None:
                self._ready.cancel()
        if self._ready is not None and self._ready.done() and not self._ready.cancelled():
            self._ready.exception()
        if self._close_timed_out:
            raise SandboxSessionError(
                "workspace result preservation timed out; inspect snapshot and stop status"
            )
        if self._cleanup_error:
            raise SandboxSessionError(self._cleanup_error)

    async def _run_lifetime(self) -> None:
        while True:
            await self._run_generation()
            replacement = self._replacement
            if replacement is None:
                return
            if self._stop.is_set() or self._cleanup_error:
                if self._ready is not None and not self._ready.done():
                    self._ready.set_exception(
                        SandboxSessionError(self._cleanup_error or "sandbox workspace is closed")
                    )
                return
            try:
                await replacement.before_create()
                if self._stop.is_set():
                    raise SandboxSessionError("sandbox workspace is closed")
            except BaseException as error:
                if self._ready is not None and not self._ready.done():
                    self._ready.set_exception(
                        SandboxSessionError(f"sandbox replacement failed ({type(error).__name__})")
                    )
                return
            self._client = replacement.client
            self._manifest = replacement.manifest
            self._options = replacement.options
            self._snapshot = replacement.snapshot
            self._resume_state = None
            self._emergency_terminate = replacement.emergency_terminate
            self._session = None
            self._delete_task = None
            self._provider_stop_task = None
            self._replacement = None
            self._closing = False
            self._wake.clear()

    async def _run_generation(self) -> None:
        ready = self._ready
        assert ready is not None
        context_failed = False
        entered = False
        try:
            if self._resume_state is not None:
                self._session = await self._client.resume(self._resume_state)
            else:
                self._session = await self._client.create(
                    manifest=self._manifest, options=self._options, snapshot=self._snapshot
                )
            if self._stop.is_set():
                return
            try:
                async with asyncio.timeout(None) as closing_timeout:
                    async with self._session:
                        entered = True
                        if not self._stop.is_set():
                            ready.set_result(self._session)
                            await self._wake.wait()
                        self._closing = True
                        if self._close_remaining is not None:
                            remaining = (
                                self._delete_timeout
                                if self._emergency_requested
                                else self._close_remaining()
                            )
                            if remaining is not None:
                                closing_timeout.reschedule(
                                    asyncio.get_running_loop().time() + max(0, remaining)
                                )
            except BaseException:
                context_failed = entered
                if closing_timeout.expired() and not self._emergency_requested:
                    self._close_timed_out = True
                    if self._close_expired is not None:
                        await self._close_expired()
                elif entered and not (closing_timeout.expired() and self._emergency_requested):
                    self._cleanup_error = (
                        "sandbox context close failed; provider resource retained for recovery"
                    )
                raise
        except BaseException as error:
            if not ready.done():
                if isinstance(error, asyncio.CancelledError):
                    ready.cancel()
                else:
                    ready.set_exception(
                        SandboxSessionError(f"sandbox startup failed ({type(error).__name__})")
                    )
        finally:
            self._closing = True
            if not ready.done():
                ready.cancel()
            if self._session is not None and (not context_failed or self._emergency_requested):
                try:
                    await asyncio.wait_for(
                        asyncio.shield(
                            self._start_delete(
                                context_entered=entered and not self._emergency_requested
                            )
                        ),
                        timeout=self._delete_timeout,
                    )
                except asyncio.TimeoutError:
                    self._cleanup_error = (
                        "sandbox deletion timed out; provider resources may remain"
                    )
                except (Exception, asyncio.CancelledError):
                    self._cleanup_error = "sandbox deletion failed; provider resources may remain"
                if self.emergency_result and self.emergency_result.status == "confirmed-deleted":
                    self._cleanup_error = None
