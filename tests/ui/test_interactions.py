"""Input ports own dispatch children, not the tasks requesting human input."""

import asyncio
import gc
import weakref
from dataclasses import FrozenInstanceError, fields

import pytest

from koder_agent.ui.interactions import InputPort, InputRequest


class ObservedLock(asyncio.Lock):
    """Expose the queued-acquisition boundary without timing-based assertions."""

    def __init__(self):
        super().__init__()
        self.queued = asyncio.Queue()

    async def acquire(self):
        if self.locked():
            self.queued.put_nowait(asyncio.current_task())
        return await super().acquire()


async def wait(awaitable):
    return await asyncio.wait_for(awaitable, timeout=2)


async def finish(tasks, *releases):
    for release in releases:
        release.set()
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def read_once(port, label="field"):
    async with port.session("form") as lease:
        return await lease.read(label)


@pytest.mark.asyncio
async def test_frozen_request_identity_defaults_and_distinct_field_ids():
    requests = []

    async def dispatch(request):
        requests.append(request)
        return ""

    port = InputPort("session-a", "epoch-a", dispatch)
    assert [field.name for field in fields(InputRequest)] == [
        "request_id",
        "kind",
        "label",
        "default",
        "session_id",
        "ui_epoch",
        "context",
        "requester",
    ]
    for _ in range(2):
        async with port.session("elicitation", request_id="same-form") as lease:
            assert await lease.read("Name", default="Ada", context="Full request and choices") == ""
            assert await lease.read("Confirm") == ""
    assert len({request.request_id for request in requests}) == 4
    assert all(request.request_id.startswith("same-form:") for request in requests)
    assert all(request.kind == "elicitation" for request in requests)
    assert all(request.session_id == "session-a" for request in requests)
    assert all(request.ui_epoch == "epoch-a" for request in requests)
    assert [request.context for request in requests] == ["Full request and choices", ""] * 2
    # Main-session requests name no requester.
    assert all(request.requester == "" for request in requests)
    assert [(request.label, request.default) for request in requests] == [
        ("Name", "Ada"),
        ("Confirm", ""),
    ] * 2
    with pytest.raises(FrozenInstanceError):
        requests[0].label = "changed"
    with pytest.raises(FrozenInstanceError):
        requests[0].context = "changed"
    with pytest.raises(AttributeError):
        port.ui_epoch = "changed"
    await port.aclose()


@pytest.mark.asyncio
async def test_requester_is_carried_on_the_request_and_frozen():
    """§13.3: the producer binds who asks; the host only displays it."""
    requests = []

    async def dispatch(request):
        requests.append(request)
        return "y"

    port = InputPort("session-a", "epoch-a", dispatch)
    async with port.session("approval", request_id="req") as lease:
        assert await lease.read("Allow?", requester="explorer · background") == "y"
    (request,) = requests
    assert request.requester == "explorer · background"
    with pytest.raises(FrozenInstanceError):
        request.requester = "main"
    await port.aclose()


@pytest.mark.asyncio
async def test_port_lock_covers_the_whole_form_including_gaps():
    labels = []
    between_fields = asyncio.Event()
    continue_form = asyncio.Event()

    async def dispatch(request):
        labels.append(request.label)
        return request.default

    port = InputPort("s", "e", dispatch)
    port._lock = lock = ObservedLock()

    async def first_form():
        async with port.session("form") as lease:
            await lease.read("first")
            between_fields.set()
            await continue_form.wait()
            await lease.read("confirmation")

    tasks = [asyncio.create_task(first_form())]
    try:
        await wait(between_fields.wait())
        tasks.append(asyncio.create_task(read_once(port, "second")))
        await wait(lock.queued.get())
        assert labels == ["first"]
        assert lock.locked()
        assert not tasks[1].done()
        continue_form.set()
        await wait(asyncio.gather(*tasks))
        assert labels == ["first", "confirmation", "second"]
        assert not lock.locked()
    finally:
        await finish(tasks, continue_form)
        await port.aclose()


@pytest.mark.asyncio
async def test_independent_ports_and_expired_leases_do_not_borrow_ownership():
    requests = []

    async def dispatch(request):
        requests.append(request)
        return request.ui_epoch

    old = InputPort("same-session", "old-epoch", dispatch)
    new = InputPort("same-session", "new-epoch", dispatch)
    async with old.session("form") as expired:
        assert await wait(read_once(new)) == "new-epoch"
    async with old.session("form") as current:
        with pytest.raises(EOFError, match="session"):
            await expired.read("stale")
        assert await current.read("live") == "old-epoch"
    await old.aclose()
    with pytest.raises(EOFError):
        await read_once(old)
    assert await read_once(new) == "new-epoch"
    assert [request.label for request in requests] == ["field", "live", "field"]
    await new.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_caller_cancellation_joins_child_before_releasing_form(
    cleanup_fails, cancellation_observer
):
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleaned = asyncio.Event()
    children = []
    labels = []

    async def dispatch(request):
        labels.append(request.label)
        if request.label != "blocked":
            return "next"
        children.append(asyncio.current_task())
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()
            cleaned.set()
            if cleanup_fails:
                raise RuntimeError("synthetic cleanup failure")

    port = InputPort("s", "e", dispatch)
    port._lock = lock = ObservedLock()
    observe, cancellations = cancellation_observer
    owner = asyncio.create_task(observe(read_once(port, "blocked")))
    tasks = [owner]
    try:
        await wait(started.wait())
        assert children[0] is not owner
        owner.cancel("first cancellation")
        await wait(cleaning.wait())
        tasks.append(asyncio.create_task(read_once(port, "following")))
        await wait(lock.queued.get())
        owner.cancel("second cancellation")
        await asyncio.sleep(0)
        assert not owner.done()
        assert not tasks[1].done()
        assert children[0].cancelling() == 1
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await wait(owner)
        assert cleaned.is_set()
        assert await wait(tasks[1]) == "next"
        assert labels == ["blocked", "following"]
        assert [error.args for error in cancellations] == [("first cancellation",)]
    finally:
        await finish(tasks, release_cleanup)
        await port.aclose()


@pytest.mark.asyncio
async def test_cancelling_a_queued_session_does_not_release_the_holders_lock():
    labels = []

    async def dispatch(request):
        labels.append(request.label)
        return "answer"

    port = InputPort("s", "e", dispatch)
    port._lock = lock = ObservedLock()
    async with port.session("first") as lease:
        queued = asyncio.create_task(read_once(port, "cancelled"))
        try:
            await wait(lock.queued.get())
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait(queued)
            assert lock.locked()
            assert await lease.read("holder") == "answer"
        finally:
            await finish([queued])
    assert await read_once(port, "following") == "answer"
    assert labels == ["holder", "following"]
    await port.aclose()


@pytest.mark.asyncio
async def test_close_rejects_queue_without_waiting_for_a_caller_between_fields():
    between_fields = asyncio.Event()
    continue_form = asyncio.Event()
    requests = []

    async def dispatch(request):
        requests.append(request)
        return "answer"

    port = InputPort("s", "e", dispatch)
    port._lock = lock = ObservedLock()

    async def owner():
        async with port.session("form") as lease:
            await lease.read("first")
            between_fields.set()
            await continue_form.wait()
            return await lease.read("late")

    tasks = [asyncio.create_task(owner())]
    try:
        await wait(between_fields.wait())
        tasks.append(asyncio.create_task(read_once(port, "queued")))
        await wait(lock.queued.get())
        await wait(port.aclose())
        with pytest.raises(EOFError):
            await wait(tasks[1])
        with pytest.raises(EOFError):
            await read_once(port, "new")
        assert not tasks[0].done()
        assert tasks[0].cancelling() == 0
        assert lock.locked()
        continue_form.set()
        with pytest.raises(EOFError):
            await wait(tasks[0])
        assert [request.label for request in requests] == ["first"]
        await port.aclose()
    finally:
        await finish(tasks, continue_form)
        await port.aclose()


@pytest.mark.asyncio
async def test_close_joins_dispatch_without_cancelling_sdk_owner_or_queued_callers():
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release_cleanup = asyncio.Event()
    input_closed = asyncio.Event()
    sdk_release = asyncio.Event()
    children = []

    async def dispatch(_request):
        children.append(asyncio.current_task())
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()

    port = InputPort("s", "e", dispatch)
    port._lock = lock = ObservedLock()

    async def sdk_owner():
        with pytest.raises(EOFError):
            await read_once(port)
        input_closed.set()
        await sdk_release.wait()
        return "SDK still alive"

    owner = asyncio.create_task(sdk_owner())
    tasks = [owner]
    try:
        await wait(started.wait())
        queued = asyncio.create_task(read_once(port, "queued"))
        tasks.append(queued)
        await wait(lock.queued.get())
        closer = asyncio.create_task(port.aclose())
        tasks.append(closer)
        await wait(cleaning.wait())
        with pytest.raises(EOFError):
            await wait(queued)
        assert queued.cancelling() == owner.cancelling() == 0
        with pytest.raises(EOFError):
            await read_once(port, "new")
        assert not closer.done()
        release_cleanup.set()
        await wait(closer)
        await wait(input_closed.wait())
        assert children[0].done()
        assert not owner.done()
        assert owner.cancelling() == 0
        sdk_release.set()
        assert await wait(owner) == "SDK still alive"
    finally:
        await finish(tasks, release_cleanup, sdk_release)
        await port.aclose()


@pytest.mark.asyncio
async def test_concurrent_close_and_repeated_close_cancellation_keep_cleanup_owned(
    cancellation_observer,
):
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release_cleanup = asyncio.Event()
    children = []

    async def dispatch(_request):
        children.append(asyncio.current_task())
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()

    port = InputPort("s", "e", dispatch)
    reader = asyncio.create_task(read_once(port))
    tasks = [reader]
    observe, cancellations = cancellation_observer
    try:
        await wait(started.wait())
        first = asyncio.create_task(observe(port.aclose()))
        tasks.append(first)
        await wait(cleaning.wait())
        second = asyncio.create_task(port.aclose())
        tasks.append(second)
        first.cancel("first close cancellation")
        await asyncio.sleep(0)
        first.cancel("second close cancellation")
        await asyncio.sleep(0)
        assert not first.done() and not second.done()
        assert children[0].cancelling() == 1
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await wait(first)
        await wait(second)
        with pytest.raises(EOFError):
            await wait(reader)
        assert children[0].done()
        assert len(cancellations) == 1
        await port.aclose()
    finally:
        await finish(tasks, release_cleanup)
        await port.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_closer", [False, True])
async def test_close_releases_bound_callback_only_after_owned_cleanup(cancel_closer):
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleaned = asyncio.Event()

    class Host:
        async def dispatch(self, _request):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release_cleanup.wait()
                cleaned.set()

    host = Host()
    host_reference = weakref.ref(host)
    port = InputPort("s", "e", host.dispatch)
    del host

    async def read_until_closed():
        try:
            await read_once(port)
        except EOFError:
            return "closed"
        pytest.fail("closed input must not return a response")

    reader = asyncio.create_task(read_until_closed())
    tasks = [reader]
    try:
        await wait(started.wait())
        closer = asyncio.create_task(port.aclose())
        tasks.append(closer)
        await wait(cleaning.wait())
        assert getattr(port._dispatch, "__self__", None) is host_reference()
        assert host_reference() is not None
        if cancel_closer:
            closer.cancel()
            await asyncio.sleep(0)
            closer.cancel()
            await asyncio.sleep(0)
        assert not closer.done()
        assert not cleaned.is_set()
        release_cleanup.set()
        if cancel_closer:
            with pytest.raises(asyncio.CancelledError):
                await wait(closer)
        else:
            await wait(closer)
        assert await wait(reader) == "closed"
        assert reader.cancelling() == 0
        assert cleaned.is_set()
        gc.collect()
        assert host_reference() is None
        with pytest.raises(EOFError):
            await read_once(port)
        await port.aclose()
    finally:
        await finish(tasks, release_cleanup)
        await port.aclose()


@pytest.mark.asyncio
async def test_close_discards_late_result_even_if_dispatch_swallows_cancellation():
    started = asyncio.Event()

    async def dispatch(_request):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return "too late"

    port = InputPort("s", "e", dispatch)
    reader = asyncio.create_task(read_once(port))
    try:
        await wait(started.wait())
        await wait(port.aclose())
        with pytest.raises(EOFError):
            await wait(reader)
        assert reader.cancelling() == 0
    finally:
        await finish([reader])
        await port.aclose()


@pytest.mark.asyncio
async def test_retirement_before_dispatch_starts_never_reaches_host(monkeypatch):
    requests = []
    close_tasks = []
    create_task = asyncio.create_task

    async def dispatch(request):
        requests.append(request)
        return "too late"

    port = InputPort("s", "e", dispatch)

    def close_before_dispatch(coroutine, *, name=None, **kwargs):
        if name == "ui-input-dispatch":
            # Put close first in the ready queue, while the dispatch is still
            # registered before either child executes.
            close_tasks.append(create_task(port.aclose()))
        return create_task(coroutine, name=name, **kwargs)

    monkeypatch.setattr(asyncio, "create_task", close_before_dispatch)
    try:
        with pytest.raises(EOFError):
            await read_once(port)
        await wait(asyncio.gather(*close_tasks))
        assert requests == []
    finally:
        await finish(close_tasks)
        await port.aclose()


@pytest.mark.asyncio
async def test_session_exit_retires_lease_and_joins_detached_dispatch_only():
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release_cleanup = asyncio.Event()
    readers = []

    async def dispatch(_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()

    port = InputPort("s", "e", dispatch)

    async def form():
        async with port.session("form") as lease:
            readers.append(asyncio.create_task(lease.read("detached")))
            await started.wait()

    owner = asyncio.create_task(form())
    try:
        await wait(cleaning.wait())
        assert not owner.done()
        assert readers[0].cancelling() == 0
        release_cleanup.set()
        await wait(owner)
        with pytest.raises(EOFError):
            await wait(readers[0])
        assert not port._lock.locked()
    finally:
        await finish([owner, *readers], release_cleanup)
        await port.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected"),
    [(EOFError, EOFError), (KeyboardInterrupt, EOFError), (ValueError, ValueError)],
)
async def test_dispatch_failure_releases_session_without_poisoning_port(failure, expected):
    calls = []

    async def dispatch(request):
        calls.append(request)
        if len(calls) == 1:
            raise failure
        return "next"

    port = InputPort("s", "e", dispatch)
    with pytest.raises(expected):
        await read_once(port)
    assert await read_once(port) == "next"
    await port.aclose()
