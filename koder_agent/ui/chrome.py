"""Event-driven, lifecycle-owned snapshots for cheap terminal paint callbacks."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from typing import Any

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned


class ChromeSnapshotter:
    """Load off-loop on request, publishing only the latest successful snapshot.

    Construct without starting work, then call ``request()`` on one owning event
    loop. Requests coalesce into one pending refresh while a load is running.
    There is no idle timer or automatic retry: another request drives recovery.

    ``load`` is synchronous and may block. ``publish`` is synchronous, runs on
    the owning loop, and must remain cheap; the caller owns the cached snapshot.
    Await ``aclose()`` before loop teardown. Cancellation cannot interrupt a
    synchronous load, so shutdown waits for that load and its cleanup to finish.
    """

    def __init__(self, load: Callable[[], Any], publish: Callable[[Any], None]) -> None:
        self._load = load
        self._publish = publish
        self._loop: asyncio.AbstractEventLoop | None = None
        self._refresh = asyncio.Event()
        self._revision = 0
        self._worker: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._closed = False

    def request(self) -> None:
        """Signal a refresh without calling either callback or waiting for I/O."""
        loop = self._bind_loop()
        if self._closed:
            return
        self._revision += 1
        if self._worker is None:
            # Start before setting the event: even an eager task factory must
            # suspend the worker rather than invoke callbacks inside request().
            self._worker = loop.create_task(self._run(), name="koder-chrome-snapshots")
        self._refresh.set()

    async def aclose(self) -> None:
        """Stop admission and join owned work before propagating cancellation."""
        loop = self._bind_loop()
        if not self._closed:
            self._closed = True
            self._refresh.clear()
            if self._worker is not None:
                self._worker.cancel()
        if self._worker is None:
            return
        if self._close_task is None:
            self._close_task = loop.create_task(self._join_worker(), name="koder-chrome-close")
        await await_owned_task(self._close_task)

    def _bind_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("ChromeSnapshotter belongs to another event loop")
        return loop

    async def _run(self) -> None:
        worker = asyncio.current_task()
        assert worker is not None
        while not self._closed:
            await self._refresh.wait()
            self._refresh.clear()
            revision = self._revision
            try:
                snapshot = await run_sync_owned(self._load)
                if not self._closed and revision == self._revision:
                    self._publish(snapshot)
            except asyncio.CancelledError:
                # A callback can itself raise CancelledError. That is an
                # observational failure, not permission to retire this owner.
                # Genuine shutdown cancellation still propagates, after the
                # run_sync_owned boundary has joined any in-flight load.
                if worker.cancelling():
                    raise
            except Exception:
                # Keep the last published snapshot; only an explicit request
                # should retry a failing loader or publication callback.
                pass

    async def _join_worker(self) -> None:
        assert self._worker is not None
        # The worker was deliberately cancelled. Its run_sync_owned boundary
        # finishes any load before that cancellation can complete.
        with suppress(asyncio.CancelledError):
            await await_owned_task(self._worker)
