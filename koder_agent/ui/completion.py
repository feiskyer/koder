"""Lifecycle-owned, bounded completion work outside the terminal event loop."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import AsyncGenerator, Callable, Iterable
from copy import copy
from dataclasses import dataclass, field

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document

from koder_agent.utils.async_tasks import await_owned_task


@dataclass(frozen=True)
class _Query:
    """Detached query values and a thread-safe retirement signal."""

    document: Document
    event: CompleteEvent
    generation: object
    context: contextvars.Context
    result: asyncio.Future[tuple[Completion, ...]]
    retired: threading.Event = field(default_factory=threading.Event)


class AsyncSnapshotCompleter(Completer):
    """Wrap a synchronous source with one worker and one latest-pending slot.

    The synchronous interface deliberately returns nothing. Use the async
    interface on one event loop and await ``aclose()`` before that loop exits.
    Source calls, iteration, and iterator cleanup all run on the private worker.

    ``generation`` must be a cheap, loop-local callable returning an immutable,
    equality-comparable owner/revision token. Advance it for document, cursor,
    focus, mode, or session changes even when they do not start another query.
    Without it, only replacement queries, cancellation, and close invalidate
    publication. Completion objects (including lazy metadata) pass through as-is.

    A blocked source cannot be forcibly interrupted: retirement stops collection
    between items, and close waits for any in-flight call and cleanup to finish.
    """

    def __init__(
        self,
        source: Completer,
        *,
        generation: Callable[[], object] | None = None,
        limit: int = 50,
    ) -> None:
        if not isinstance(limit, int):
            raise TypeError("limit must be an integer")
        if limit < 0:
            raise ValueError("limit must be non-negative")
        self._source = source
        self._generation = generation
        self._limit = limit
        self._loop: asyncio.AbstractEventLoop | None = None
        self._latest: _Query | None = None
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

        # Only the mailbox and stop flag are shared under this condition. Never
        # hold it while calling the source, closing its iterator, or joining.
        self._condition = threading.Condition()
        self._pending: _Query | None = None
        self._stopping = False
        self._worker: threading.Thread | None = None

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        """Never run a source or wait for work on the synchronous paint path."""
        return ()

    async def get_completions_async(
        self, document: Document, complete_event: CompleteEvent
    ) -> AsyncGenerator[Completion, None]:
        if self._closed:
            return
        loop = self._bind_loop()
        if self._latest is not None:
            self._retire(self._latest)
        if not self._limit:
            return

        try:
            generation = self._generation() if self._generation is not None else None
        except Exception:
            return
        query = _Query(
            document=Document(
                text=document.text,
                cursor_position=document.cursor_position,
                selection=copy(document.selection),
            ),
            event=CompleteEvent(
                text_inserted=complete_event.text_inserted,
                completion_requested=complete_event.completion_requested,
            ),
            generation=generation,
            context=contextvars.copy_context(),
            result=loop.create_future(),
        )
        self._latest = query
        try:
            with self._condition:
                self._pending = query
                self._condition.notify()
            if self._worker is None:
                worker = threading.Thread(
                    target=self._work,
                    args=(loop,),
                    name=f"koder-completion-{id(self):x}",
                    daemon=True,
                )
                try:
                    worker.start()
                except Exception:
                    return
                self._worker = worker

            # Cancelling a PTK query must not cancel shared worker ownership.
            completions = await asyncio.shield(query.result)
            for completion in completions:
                if not self._is_current(query):
                    break
                yield completion
        finally:
            self._retire(query)

    async def aclose(self) -> None:
        """Reject queries and join the worker, even through caller cancellation."""
        self._bind_loop()
        self._closed = True
        if self._latest is not None:
            self._retire(self._latest)
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify()
        if self._worker is None:
            return
        if self._close_task is None:
            self._close_task = asyncio.create_task(
                self._join_worker(), name="koder-completion-close"
            )
        await await_owned_task(self._close_task)

    def _bind_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("AsyncSnapshotCompleter belongs to another event loop")
        return loop

    def _retire(self, query: _Query) -> None:
        """Loop-only invalidation; the worker checks the thread-safe signal."""
        query.retired.set()
        if not query.result.done():
            query.result.set_result(())
        if self._latest is query:
            self._latest = None
        with self._condition:
            if self._pending is query:
                self._pending = None

    def _is_current(self, query: _Query) -> bool:
        if self._closed or self._latest is not query or query.retired.is_set():
            return False
        try:
            return self._generation is None or self._generation() == query.generation
        except Exception:
            return False

    def _deliver(self, query: _Query, completions: tuple[Completion, ...]) -> None:
        """Resolve on-loop; the requester checks validity before every yield."""
        if not query.result.done():
            # This callback has the worker's context, not the requester's.
            # In particular, never invoke a context-sensitive generation getter
            # here. Resolving this private future does not publish completions.
            query.result.set_result(completions)

    def _work(self, loop: asyncio.AbstractEventLoop) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stopping or self._pending is not None)
                if self._stopping:
                    return
                query = self._pending
                self._pending = None
            assert query is not None
            completions = query.context.run(self._collect, query)
            if not query.retired.is_set():
                loop.call_soon_threadsafe(self._deliver, query, completions)
            # Do not retain the previous UI owner/context while the worker idles.
            del query, completions

    def _collect(self, query: _Query) -> tuple[Completion, ...]:
        try:
            if query.retired.is_set():
                return ()
            iterator = iter(self._source.get_completions(query.document, query.event))
            try:
                completions = []
                for _ in range(self._limit):
                    if query.retired.is_set():
                        return ()
                    try:
                        completion = next(iterator)
                    except StopIteration:
                        break
                    completions.append(completion)
                return tuple(completions)
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
        except (Exception, asyncio.CancelledError):
            # Completion failure is an empty menu, never terminal output or
            # cancellation of PTK/SDK tasks. Discard partial results as well.
            return ()

    async def _join_worker(self) -> None:
        worker = self._worker
        assert worker is not None
        # Poll actual thread exit: a queued result is not proof that the worker
        # has stopped. No shared/default executor is needed just to join it.
        while worker.is_alive():
            await asyncio.sleep(0.001)
        worker.join(timeout=0)
