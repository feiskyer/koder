"""Owned completion work must stay bounded, off-loop, and publication-safe."""

from __future__ import annotations

import asyncio
import threading
from contextvars import ContextVar

import pytest
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.selection import SelectionState, SelectionType

from koder_agent.ui.completion import AsyncSnapshotCompleter


class CallbackCompleter(Completer):
    def __init__(self, callback):
        self.callback = callback

    def get_completions(self, document, complete_event):
        return self.callback(document, complete_event)


class GatedCompleter(Completer):
    """Block the first iteration, optionally also its generator cleanup."""

    def __init__(self, *, gate_cleanup=False):
        self.started = threading.Event()
        self.release = threading.Event()
        self.cleanup_started = threading.Event()
        self.release_cleanup = threading.Event()
        if not gate_cleanup:
            self.release_cleanup.set()
        self.cleaned = threading.Event()
        self.calls = []
        self.threads = []
        self.active = 0
        self.max_active = 0

    def get_completions(self, document, complete_event):
        first = not self.calls
        self.calls.append((document, complete_event))
        self.threads.append(threading.current_thread())
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if first:
                self.started.set()
                assert self.release.wait(5), "test did not release source iteration"
            yield Completion(document.text, start_position=-document.cursor_position)
        finally:
            if first:
                self.cleanup_started.set()
                assert self.release_cleanup.wait(5), "test did not release source cleanup"
                self.cleaned.set()
            self.active -= 1

    def unblock(self):
        self.release.set()
        self.release_cleanup.set()


async def wait_until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.001)


async def collect(completer, document="query", event=None):
    if isinstance(document, str):
        document = Document(document)
    return [
        item
        async for item in completer.get_completions_async(
            document, event if event is not None else CompleteEvent()
        )
    ]


async def finish(completer, *tasks, source=None):
    """Every failing assertion must still release and join synthetic work."""
    if source is not None:
        source.unblock()
    await completer.aclose()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def test_sync_interface_never_calls_source_or_starts_worker():
    def fail(*_args):
        pytest.fail("synchronous completion must not invoke the source")

    completer = AsyncSnapshotCompleter(CallbackCompleter(fail))
    assert list(completer.get_completions(Document("cold"), CompleteEvent())) == []
    assert completer._worker is None
    assert completer._loop is None


@pytest.mark.asyncio
async def test_cold_source_call_iteration_and_close_are_off_loop(event_loop_progress_probe):
    loop_thread = threading.get_ident()
    stages = []
    wrap, progress = event_loop_progress_probe
    expected = Completion("value", start_position=-2)

    def record(stage):
        stages.append((stage, threading.get_ident()))

    class SourceIterator:
        def __iter__(self):
            record("iter")
            return self

        def __next__(self):
            record("next")
            return expected

        def close(self):
            record("close")

    def source_call(_document, _event):
        record("call")
        return SourceIterator()

    completer = AsyncSnapshotCompleter(CallbackCompleter(wrap(source_call)), limit=1)
    try:
        assert await collect(completer) == [expected]
        assert progress == [True]
        assert [stage for stage, _thread in stages] == ["call", "iter", "next", "close"]
        threads = {thread for _stage, thread in stages}
        assert len(threads) == 1
        assert loop_thread not in threads
    finally:
        await completer.aclose()


@pytest.mark.asyncio
async def test_blocked_cold_query_keeps_loop_responsive_without_default_executor(monkeypatch):
    def unexpected_executor(*_args, **_kwargs):
        pytest.fail("completion must not submit work to a shared executor")

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "run_in_executor", unexpected_executor)
    source = GatedCompleter()
    completer = AsyncSnapshotCompleter(source)
    query = asyncio.create_task(collect(completer))
    try:
        await wait_until(source.started.is_set)
        heartbeat = loop.create_future()
        loop.call_soon(heartbeat.set_result, True)
        assert await asyncio.wait_for(heartbeat, timeout=1)
        assert not query.done()
        source.release.set()
        assert [item.text for item in await query] == ["query"]
    finally:
        await finish(completer, query, source=source)
    assert all(not thread.is_alive() for thread in source.threads)


@pytest.mark.asyncio
async def test_pending_query_has_detached_document_selection_and_event_snapshot():
    source = GatedCompleter()
    completer = AsyncSnapshotCompleter(source)
    first = asyncio.create_task(collect(completer, "blocking"))
    pending = None
    try:
        await wait_until(source.started.is_set)
        selection = SelectionState(1, SelectionType.LINES)
        selection.enter_shift_mode()
        document = Document("前缀\n@fi tail", cursor_position=6, selection=selection)
        event = CompleteEvent(completion_requested=True)
        pending = asyncio.create_task(collect(completer, document, event))
        await asyncio.sleep(0)

        selection.original_cursor_position = 0
        selection.type = SelectionType.BLOCK
        selection.shift_mode = False
        event.completion_requested = False
        event.text_inserted = True
        assert await first == []
        source.release.set()
        result = await pending

        received, received_event = source.calls[-1]
        assert received is not document
        assert received.text == "前缀\n@fi tail"
        assert received.cursor_position == 6
        assert received.text_before_cursor == "前缀\n@fi"
        assert received.selection is not selection
        assert received.selection.original_cursor_position == 1
        assert received.selection.type is SelectionType.LINES
        assert received.selection.shift_mode is True
        assert received_event is not event
        assert received_event.completion_requested is True
        assert received_event.text_inserted is False
        assert result[0].start_position == -6
        assert result[0].text == document.text
    finally:
        await finish(completer, *[task for task in (first, pending) if task], source=source)


@pytest.mark.asyncio
async def test_literal_completion_identity_offsets_styles_and_lazy_metadata_are_preserved():
    metadata_calls = []

    def metadata():
        metadata_calls.append(threading.get_ident())
        return [("class:meta", "[literal] <meta>")]

    expected = Completion(
        '@"a [b] \x1b[31m.py" ',
        start_position=-4,
        display=[("class:path", "[literal] <path>")],
        display_meta=metadata,
        style="fg:ansired",
        selected_style="reverse",
    )
    completer = AsyncSnapshotCompleter(CallbackCompleter(lambda *_args: [expected]))
    try:
        result = await collect(completer, Document("do @abc tail", cursor_position=7))
        assert len(result) == 1
        assert result[0] is expected
        assert result[0].text == '@"a [b] \x1b[31m.py" '
        assert result[0].start_position == -4
        assert result[0].display == [("class:path", "[literal] <path>")]
        assert result[0].style == "fg:ansired"
        assert result[0].selected_style == "reverse"
        assert metadata_calls == []
        assert result[0].display_meta == [("class:meta", "[literal] <meta>")]
        assert metadata_calls == [threading.get_ident()]
    finally:
        await completer.aclose()


@pytest.mark.asyncio
async def test_many_replaced_and_cancelled_queries_keep_one_worker_and_only_latest_pending():
    source = GatedCompleter()
    completer = AsyncSnapshotCompleter(source)
    tasks = [asyncio.create_task(collect(completer, "first"))]
    try:
        await wait_until(source.started.is_set)
        for number in range(100):
            query = asyncio.create_task(collect(completer, f"intermediate-{number}"))
            tasks.append(query)
            await asyncio.sleep(0)
            if number % 2 == 0:
                query.cancel()
                await asyncio.sleep(0)
        latest = asyncio.create_task(collect(completer, "latest"))
        tasks.append(latest)
        await asyncio.sleep(0)

        assert len(source.calls) == 1
        assert completer._pending.document.text == "latest"
        source.release.set()
        outcomes = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=3)
        assert all(
            outcome == [] or isinstance(outcome, asyncio.CancelledError)
            for outcome in outcomes[:-1]
        )
        assert [item.text for item in outcomes[-1]] == ["latest"]
        assert [document.text for document, _event in source.calls] == ["first", "latest"]
        assert source.max_active == 1
        assert len(set(source.threads)) == 1
        assert completer._pending is None
    finally:
        await finish(completer, *tasks, source=source)
    assert not source.threads[0].is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replacement",
    [
        Document("different", cursor_position=3),
        Document("same", cursor_position=1),
        Document("same", cursor_position=4),
    ],
    ids=["text-change", "cursor-change", "same-snapshot-new-request"],
)
async def test_request_identity_rejects_old_result_even_with_unchanged_generation(replacement):
    source = GatedCompleter()
    completer = AsyncSnapshotCompleter(source, generation=lambda: ("owner", 1))
    first = asyncio.create_task(collect(completer, Document("same", cursor_position=4)))
    second = None
    try:
        await wait_until(source.started.is_set)
        second = asyncio.create_task(collect(completer, replacement))
        await asyncio.sleep(0)
        assert await first == []
        source.release.set()
        results = await second
        assert len(results) == 1
        assert results[0].text == replacement.text
        assert results[0].start_position == -replacement.cursor_position
    finally:
        await finish(completer, *[task for task in (first, second) if task], source=source)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed_index", range(5), ids=["owner", "draft", "focus", "mode", "session"]
)
async def test_generation_change_without_new_query_suppresses_late_results(changed_index):
    revision = [0, 0, 0, 0, 0]
    generation_threads = []

    def generation():
        generation_threads.append(threading.get_ident())
        return tuple(revision)

    source = GatedCompleter()
    completer = AsyncSnapshotCompleter(source, generation=generation)
    query = asyncio.create_task(collect(completer))
    try:
        await wait_until(source.started.is_set)
        revision[changed_index] += 1
        source.release.set()
        assert await query == []
        assert [item.text for item in await collect(completer, "fresh")] == ["fresh"]
        assert set(generation_threads) == {threading.get_ident()}
    finally:
        await finish(completer, query, source=source)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidate", ["generation", "replacement", "close"])
async def test_validity_is_rechecked_between_each_yield(invalidate):
    revision = 0
    values = [Completion("first"), Completion("second")]
    completer = AsyncSnapshotCompleter(
        CallbackCompleter(lambda *_args: values), generation=lambda: revision
    )
    stream = completer.get_completions_async(Document("query"), CompleteEvent())
    try:
        assert await anext(stream) is values[0]
        if invalidate == "generation":
            revision += 1
        elif invalidate == "replacement":
            assert await collect(completer, "new") == values
        else:
            await completer.aclose()
        assert [item async for item in stream] == []
    finally:
        await stream.aclose()
        await completer.aclose()


@pytest.mark.asyncio
async def test_cancelling_pending_query_removes_it_without_cancelling_running_worker():
    source = GatedCompleter()
    completer = AsyncSnapshotCompleter(source)
    first = asyncio.create_task(collect(completer, "first"))
    pending = None
    try:
        await wait_until(source.started.is_set)
        pending = asyncio.create_task(collect(completer, "cancelled-pending"))
        await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert completer._pending is None
        assert source.threads[0].is_alive()
        assert await first == []
        source.release.set()
        await wait_until(source.cleaned.is_set)
        assert [document.text for document, _event in source.calls] == ["first"]
        assert [item.text for item in await collect(completer, "after-cancel")] == ["after-cancel"]
    finally:
        await finish(completer, *[task for task in (first, pending) if task], source=source)


@pytest.mark.asyncio
async def test_close_survives_repeated_cancellation_and_joins_source_cleanup_and_thread():
    source = GatedCompleter(gate_cleanup=True)
    completer = AsyncSnapshotCompleter(source)
    query = asyncio.create_task(collect(completer))
    unrelated_release = asyncio.Event()
    unrelated = asyncio.create_task(unrelated_release.wait(), name="unrelated-ptk-or-sdk")
    closers = []
    try:
        await wait_until(source.started.is_set)
        query.cancel()
        with pytest.raises(asyncio.CancelledError):
            await query
        assert source.threads[0].is_alive()

        closing = asyncio.create_task(completer.aclose())
        closers.append(closing)
        await wait_until(lambda: completer._close_task is not None)
        for _ in range(3):
            closing.cancel()
            await asyncio.sleep(0)
            assert not closing.done()
        another_close = asyncio.create_task(completer.aclose())
        closers.append(another_close)
        assert await collect(completer, "rejected-during-close") == []
        assert not unrelated.done()
        assert len(source.calls) == 1

        source.release.set()
        await wait_until(source.cleanup_started.is_set)
        assert not closing.done()
        assert not another_close.done()
        assert not source.cleaned.is_set()
        assert source.threads[0].is_alive()
        source.release_cleanup.set()

        with pytest.raises(asyncio.CancelledError):
            await closing
        await another_close
        assert source.cleaned.is_set()
        assert not source.threads[0].is_alive()
        assert not unrelated.done()
        assert unrelated.cancelling() == 0
        assert await collect(completer, "rejected-after-close") == []
        assert len(source.calls) == 1
        await completer.aclose()
    finally:
        unrelated_release.set()
        await finish(completer, query, unrelated, *closers, source=source)


@pytest.mark.asyncio
async def test_close_retires_running_and_pending_queries_before_waiting_for_worker():
    source = GatedCompleter()
    completer = AsyncSnapshotCompleter(source)
    tasks = [asyncio.create_task(collect(completer, "running"))]
    try:
        await wait_until(source.started.is_set)
        pending = asyncio.create_task(collect(completer, "pending"))
        tasks.append(pending)
        await asyncio.sleep(0)
        closing = asyncio.create_task(completer.aclose())
        tasks.append(closing)
        await wait_until(lambda: completer._closed)
        assert await tasks[0] == []
        assert await pending == []
        assert completer._pending is None
        assert not closing.done()
        assert await collect(completer, "closed") == []
        source.release.set()
        await closing
        assert [document.text for document, _event in source.calls] == ["running"]
    finally:
        await finish(completer, *tasks, source=source)


@pytest.mark.asyncio
async def test_close_before_use_is_idempotent_and_never_starts_work():
    calls = []
    completer = AsyncSnapshotCompleter(CallbackCompleter(lambda *_args: calls.append(True)))
    await completer.aclose()
    await completer.aclose()
    assert await collect(completer) == []
    assert list(completer.get_completions(Document("query"), CompleteEvent())) == []
    assert calls == []
    assert completer._worker is None


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, 1, 3, 50])
async def test_result_limit_never_overreads_and_closes_source_generator(limit):
    calls = []
    produced = []
    closed = []

    def generate():
        try:
            while True:
                produced.append(len(produced))
                yield Completion(str(produced[-1]))
        finally:
            closed.append(threading.get_ident())

    def source(_document, _event):
        calls.append(threading.get_ident())
        return generate()

    kwargs = {} if limit == 50 else {"limit": limit}
    completer = AsyncSnapshotCompleter(CallbackCompleter(source), **kwargs)
    try:
        results = await collect(completer)
        assert len(results) == limit
        assert produced == list(range(limit))
        if limit:
            assert len(calls) == 1
            assert closed == calls
            assert calls[0] != threading.get_ident()
        else:
            assert calls == closed == []
            assert completer._worker is None
    finally:
        await completer.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["call", "iteration", "cleanup", "cancelled", "empty", "invalid"]
)
async def test_source_failures_are_quiet_empty_results_and_worker_remains_usable(failure, capsys):
    closed = []
    calls = 0

    def generate():
        try:
            if failure == "empty":
                return
            yield Completion("partial")
            if failure == "iteration":
                raise OSError("synthetic iteration failure")
        finally:
            closed.append(True)
            if failure == "cleanup":
                raise OSError("synthetic cleanup failure")

    def source(_document, _event):
        nonlocal calls
        calls += 1
        if calls > 1:
            return [Completion("recovered")]
        if failure == "call":
            raise OSError("synthetic invocation failure")
        if failure == "cancelled":
            raise asyncio.CancelledError("source must not cancel its owner")
        if failure == "invalid":
            return None
        return generate()

    completer = AsyncSnapshotCompleter(CallbackCompleter(source))
    try:
        assert await collect(completer) == []
        assert [item.text for item in await collect(completer)] == ["recovered"]
        if failure in {"iteration", "cleanup", "empty"}:
            assert closed == [True]
        output = capsys.readouterr()
        assert output.out == output.err == ""
        assert asyncio.current_task().cancelling() == 0
    finally:
        await completer.aclose()


@pytest.mark.asyncio
async def test_generation_failure_fails_closed_without_killing_worker():
    state = "valid"
    source = GatedCompleter()

    def generation():
        if state == "failed":
            raise RuntimeError("UI owner is unavailable")
        return state

    completer = AsyncSnapshotCompleter(source, generation=generation)
    query = asyncio.create_task(collect(completer))
    try:
        await wait_until(source.started.is_set)
        state = "failed"
        assert await collect(completer, "unavailable") == []
        assert await query == []
        source.release.set()
        state = "recovered"
        assert [item.text for item in await collect(completer, "new-owner")] == ["new-owner"]
        assert [document.text for document, _event in source.calls] == ["query", "new-owner"]
    finally:
        await finish(completer, query, source=source)


@pytest.mark.asyncio
async def test_worker_uses_each_query_context_without_leaking_worker_changes():
    request_context = ContextVar("completion-test-context", default="outside")
    seen = []
    threads = []

    def source(document, _event):
        seen.append((document.text, request_context.get()))
        threads.append(threading.current_thread())
        request_context.set("worker-mutation")
        return [Completion(document.text)]

    completer = AsyncSnapshotCompleter(CallbackCompleter(source))
    token = request_context.set("first-context")
    try:
        assert await collect(completer, "first")
        assert request_context.get() == "first-context"
        request_context.set("second-context")
        assert await collect(completer, "second")
        assert request_context.get() == "second-context"
        assert seen == [("first", "first-context"), ("second", "second-context")]
        assert len(set(threads)) == 1
    finally:
        request_context.reset(token)
        await completer.aclose()


@pytest.mark.asyncio
async def test_generation_checks_use_requester_context_not_worker_callback_context():
    owner = ContextVar("completion-test-owner", default="outside")
    checks = []

    def generation():
        checks.append(owner.get())
        return owner.get(), 1

    def source(_document, _event):
        owner.set("worker-only")
        return [Completion("valid")]

    token = owner.set("requester")
    completer = AsyncSnapshotCompleter(CallbackCompleter(source), generation=generation)
    try:
        assert [item.text for item in await collect(completer)] == ["valid"]
        assert checks and set(checks) == {"requester"}
        assert owner.get() == "requester"
    finally:
        owner.reset(token)
        await completer.aclose()


@pytest.mark.asyncio
async def test_retired_running_generator_stops_after_blocking_item_and_closes():
    entered = threading.Event()
    release = threading.Event()
    cleaned = threading.Event()
    produced = []

    def generate():
        try:
            entered.set()
            assert release.wait(5), "test did not release source"
            while True:
                produced.append(len(produced))
                yield Completion(str(produced[-1]))
        finally:
            cleaned.set()

    completer = AsyncSnapshotCompleter(CallbackCompleter(lambda *_args: generate()))
    query = asyncio.create_task(collect(completer))
    try:
        await wait_until(entered.is_set)
        query.cancel()
        with pytest.raises(asyncio.CancelledError):
            await query
        assert not cleaned.is_set()
        release.set()
        await wait_until(cleaned.is_set)
        assert produced == [0]
    finally:
        release.set()
        await finish(completer, query)


@pytest.mark.asyncio
async def test_separate_lifecycles_do_not_share_workers_or_retirement():
    first_source, second_source = GatedCompleter(), GatedCompleter()
    first_completer = AsyncSnapshotCompleter(first_source)
    second_completer = AsyncSnapshotCompleter(second_source)
    first = asyncio.create_task(collect(first_completer, "first-owner"))
    second = asyncio.create_task(collect(second_completer, "second-owner"))
    closing = None
    try:
        await wait_until(first_source.started.is_set)
        await wait_until(second_source.started.is_set)
        assert first_source.threads[0] is not second_source.threads[0]
        closing = asyncio.create_task(first_completer.aclose())
        await wait_until(lambda: first_completer._closed)
        assert await first == []
        assert not second.done()
        assert second.cancelling() == 0
        first_source.release.set()
        await closing
        assert not first_source.threads[0].is_alive()
        assert second_source.threads[0].is_alive()
        second_source.release.set()
        assert [item.text for item in await second] == ["second-owner"]
    finally:
        await finish(
            first_completer, *[task for task in (first, closing) if task], source=first_source
        )
        await finish(second_completer, second, source=second_source)


@pytest.mark.parametrize("limit, error", [(-1, ValueError), (1.5, TypeError), ("3", TypeError)])
def test_invalid_limit_is_rejected_before_starting_work(limit, error):
    with pytest.raises(error, match="limit"):
        AsyncSnapshotCompleter(CallbackCompleter(lambda *_args: ()), limit=limit)
