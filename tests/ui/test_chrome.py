"""Chrome refreshes are event-driven, bounded, and owned through cancellation."""

from __future__ import annotations

import asyncio
import threading
from contextvars import ContextVar

import pytest

from koder_agent.ui.chrome import ChromeSnapshotter


class GatedLoad:
    """A synthetic read with independently gated body and finally cleanup."""

    def __init__(self, *, gate_cleanup=False, fail=False):
        self.started = threading.Event()
        self.release = threading.Event()
        self.cleanup_started = threading.Event()
        self.release_cleanup = threading.Event()
        if not gate_cleanup:
            self.release_cleanup.set()
        self.finished = threading.Event()
        self.fail = fail
        self.calls = []
        self.active = 0
        self.max_active = 0

    def __call__(self):
        number = len(self.calls) + 1
        self.calls.append(threading.get_ident())
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if number == 1:
                self.started.set()
                assert self.release.wait(5), "test did not release load"
                if self.fail:
                    raise OSError("synthetic read failure")
            return {"number": number}
        finally:
            if number == 1:
                self.cleanup_started.set()
                assert self.release_cleanup.wait(5), "test did not release cleanup"
                self.finished.set()
            self.active -= 1

    def unblock(self):
        self.release.set()
        self.release_cleanup.set()


async def wait_until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.001)


def test_construct_is_lazy_and_request_requires_running_loop():
    def unexpected(*_args):
        pytest.fail("constructing a snapshot owner must not invoke callbacks")

    owner = ChromeSnapshotter(unexpected, unexpected)
    assert owner._worker is None
    assert owner._loop is None
    with pytest.raises(RuntimeError, match="no running event loop"):
        owner.request()
    assert owner._worker is None
    assert owner._loop is None


@pytest.mark.asyncio
@pytest.mark.parametrize("eager", [False, True])
async def test_request_never_calls_callbacks_inline_and_load_is_off_loop(
    event_loop_progress_probe, eager
):
    loop = asyncio.get_running_loop()
    if eager and not hasattr(asyncio, "eager_task_factory"):
        pytest.skip("eager task factories require Python 3.12+")
    original_factory = loop.get_task_factory()
    if eager:
        loop.set_task_factory(asyncio.eager_task_factory)
    stages = []
    expected = object()
    published = asyncio.Event()
    loop_thread = threading.get_ident()
    wrap, progress = event_loop_progress_probe

    def load():
        stages.append(("load", threading.get_ident()))
        return expected

    def publish(value):
        assert value is expected
        assert asyncio.get_running_loop() is loop
        stages.append(("publish", threading.get_ident()))
        published.set()

    owner = ChromeSnapshotter(wrap(load), publish)
    try:
        assert owner.request() is None
        assert stages == []
        await asyncio.wait_for(published.wait(), timeout=3)
        assert progress == [True]
        assert stages[0][0] == "load"
        assert stages[0][1] != loop_thread
        assert stages[1] == ("publish", loop_thread)
    finally:
        loop.set_task_factory(original_factory)
        await owner.aclose()


@pytest.mark.asyncio
async def test_burst_before_worker_runs_coalesces_into_one_load():
    calls, snapshots = [], []

    def load():
        calls.append(True)
        return len(calls)

    owner = ChromeSnapshotter(load, snapshots.append)
    try:
        for _ in range(200):
            owner.request()
        worker = owner._worker
        assert calls == snapshots == []
        await wait_until(lambda: snapshots == [1])
        assert calls == [True]
        assert owner._worker is worker
        assert not owner._refresh.is_set()
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_requests_during_load_keep_one_pending_refresh_and_suppress_superseded_result():
    load = GatedLoad()
    snapshots = []
    owner = ChromeSnapshotter(load, snapshots.append)
    try:
        owner.request()
        worker = owner._worker
        await wait_until(load.started.is_set)
        heartbeat = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_soon(heartbeat.set_result, True)
        assert await asyncio.wait_for(heartbeat, timeout=1)
        for _ in range(200):
            owner.request()
            await asyncio.sleep(0)
        assert len(load.calls) == 1
        assert owner._worker is worker
        assert owner._refresh.is_set()
        assert snapshots == []

        load.release.set()
        await wait_until(lambda: snapshots == [{"number": 2}])
        assert len(load.calls) == 2
        assert load.max_active == 1
        assert load.active == 0
        assert owner._worker is worker
        assert not owner._refresh.is_set()
    finally:
        load.unblock()
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["none", "load", "publish"])
async def test_settled_worker_has_no_idle_refresh_or_automatic_error_retry(failure):
    calls, attempts, snapshots = [], [], []

    def load():
        calls.append(True)
        if failure == "load":
            raise OSError("synthetic read failure")
        return "snapshot"

    def publish(value):
        attempts.append(value)
        if failure == "publish":
            raise ValueError("synthetic observer failure")
        snapshots.append(value)

    owner = ChromeSnapshotter(load, publish)
    try:
        owner.request()
        await wait_until(lambda: bool(calls))
        # The production worker has no timer; this observation window is test-only.
        await asyncio.sleep(0.05)
        assert calls == [True]
        assert attempts == ([] if failure == "load" else ["snapshot"])
        assert snapshots == (["snapshot"] if failure == "none" else [])
        assert not owner._worker.done()
        assert not owner._refresh.is_set()
        await asyncio.sleep(0.05)
        assert calls == [True]
        assert not owner._worker.done()
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [OSError, ValueError, asyncio.CancelledError])
async def test_load_failure_retains_last_snapshot_and_recovers_on_request(error_type, capsys):
    calls, snapshots = [], []

    def load():
        number = len(calls) + 1
        calls.append(number)
        if number == 2:
            raise error_type("synthetic loader failure")
        return number

    owner = ChromeSnapshotter(load, snapshots.append)
    try:
        owner.request()
        await wait_until(lambda: snapshots == [1])
        owner.request()
        await wait_until(lambda: calls == [1, 2])
        assert snapshots == [1]
        owner.request()
        await wait_until(lambda: snapshots == [1, 3] or owner._worker.done())
        assert not owner._worker.done()
        assert calls == [1, 2, 3]
        assert snapshots == [1, 3]
        output = capsys.readouterr()
        assert output.out == output.err == ""
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [OSError, ValueError, asyncio.CancelledError])
async def test_publish_failure_is_observational_and_worker_recovers(error_type, capsys):
    calls, attempts, snapshots = [], [], []

    def load():
        number = len(calls) + 1
        calls.append(number)
        return number

    def publish(value):
        attempts.append(value)
        if value == 2:
            raise error_type("synthetic observer failure")
        snapshots.append(value)

    owner = ChromeSnapshotter(load, publish)
    try:
        owner.request()
        await wait_until(lambda: snapshots == [1])
        owner.request()
        await wait_until(lambda: attempts == [1, 2])
        assert snapshots == [1]
        owner.request()
        await wait_until(lambda: snapshots == [1, 3] or owner._worker.done())
        assert not owner._worker.done()
        assert attempts == [1, 2, 3]
        assert snapshots == [1, 3]
        output = capsys.readouterr()
        assert output.out == output.err == ""
        assert asyncio.current_task().cancelling() == 0
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, False, {}, object()])
async def test_snapshot_is_passed_through_without_mutation_or_truthiness_filter(value):
    snapshots = []
    owner = ChromeSnapshotter(lambda: value, snapshots.append)
    try:
        owner.request()
        await wait_until(lambda: bool(snapshots))
        assert len(snapshots) == 1
        assert snapshots[0] is value
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_publish_can_request_another_refresh_without_losing_event():
    calls, snapshots = [], []

    def load():
        calls.append(True)
        return len(calls)

    def publish(value):
        snapshots.append(value)
        if value == 1:
            owner.request()

    owner = ChromeSnapshotter(load, publish)
    try:
        owner.request()
        worker = owner._worker
        await wait_until(lambda: snapshots == [1, 2])
        assert calls == [True, True]
        assert owner._worker is worker
        assert not owner._refresh.is_set()
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_close_before_use_rejects_requests_without_starting_work():
    calls = []
    owner = ChromeSnapshotter(lambda: calls.append("load"), lambda _value: calls.append("publish"))
    await owner.aclose()
    await owner.aclose()
    assert owner.request() is None
    assert calls == []
    assert owner._worker is owner._close_task is None


@pytest.mark.asyncio
async def test_close_before_scheduled_worker_starts_discards_refresh():
    calls = []
    owner = ChromeSnapshotter(lambda: calls.append("load"), lambda _value: calls.append("publish"))
    owner.request()
    await owner.aclose()
    assert calls == []
    assert owner._worker.done()
    assert owner._close_task.done()
    assert not owner._refresh.is_set()
    owner.request()
    await owner.aclose()
    assert calls == []


@pytest.mark.asyncio
async def test_close_while_idle_joins_worker_and_never_restarts_it():
    snapshots = []
    owner = ChromeSnapshotter(lambda: "loaded", snapshots.append)
    owner.request()
    try:
        await wait_until(lambda: snapshots == ["loaded"])
        worker = owner._worker
        await owner.aclose()
        assert worker.done()
        assert owner._close_task.done()
        for _ in range(10):
            owner.request()
        await asyncio.sleep(0)
        assert owner._worker is worker
        assert snapshots == ["loaded"]
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_cancelled_close_callers_join_loading_cleanup_and_preserve_unrelated_tasks(fail):
    load = GatedLoad(gate_cleanup=True, fail=fail)
    snapshots = []
    owner = ChromeSnapshotter(load, snapshots.append)
    unrelated_release = asyncio.Event()
    unrelated = asyncio.create_task(unrelated_release.wait(), name="unrelated-ptk-or-sdk")
    closers = []
    try:
        owner.request()
        await wait_until(load.started.is_set)
        for _ in range(100):
            owner.request()
        closing = asyncio.create_task(owner.aclose())
        closers.append(closing)
        await wait_until(lambda: owner._close_task is not None)
        for _ in range(3):
            closing.cancel()
            await asyncio.sleep(0)
            assert not closing.done()
        another_close = asyncio.create_task(owner.aclose())
        closers.append(another_close)
        assert owner._closed
        assert not owner._refresh.is_set()
        assert not owner._worker.done()
        owner.request()
        assert len(load.calls) == 1
        assert not unrelated.done()

        load.release.set()
        await wait_until(load.cleanup_started.is_set)
        assert not closing.done()
        assert not another_close.done()
        assert not load.finished.is_set()
        assert snapshots == []
        heartbeat = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_soon(heartbeat.set_result, True)
        assert await asyncio.wait_for(heartbeat, timeout=1)
        load.release_cleanup.set()

        with pytest.raises(asyncio.CancelledError):
            await closing
        await another_close
        assert load.finished.is_set()
        assert load.active == 0
        assert len(load.calls) == 1
        assert owner._worker.done()
        assert owner._close_task.done()
        assert snapshots == []
        assert unrelated.cancelling() == 0
        assert not unrelated.done()
        owner.request()
        await owner.aclose()
        assert len(load.calls) == 1
    finally:
        load.unblock()
        unrelated_release.set()
        await owner.aclose()
        await asyncio.gather(unrelated, *closers, return_exceptions=True)


@pytest.mark.asyncio
async def test_loader_context_changes_do_not_leak_into_loop_publication():
    context = ContextVar("chrome-test-context", default="outside")
    observations = []

    def load():
        observations.append(("load", context.get()))
        context.set("worker-only")
        return object()

    def publish(_value):
        observations.append(("publish", context.get()))

    token = context.set("owner")
    owner = ChromeSnapshotter(load, publish)
    try:
        owner.request()
        await wait_until(lambda: len(observations) == 2)
        assert observations == [("load", "owner"), ("publish", "owner")]
        assert context.get() == "owner"
    finally:
        context.reset(token)
        await owner.aclose()


@pytest.mark.parametrize("close_first", [False, True])
def test_cross_loop_request_and_close_are_rejected_without_mutating_owner(close_first):
    snapshots = []
    owner = ChromeSnapshotter(lambda: "snapshot", snapshots.append)

    async def start():
        owner.request()
        await wait_until(lambda: snapshots == ["snapshot"])
        if close_first:
            await owner.aclose()

    async def foreign_use():
        with pytest.raises(RuntimeError, match="another event loop"):
            owner.request()
        with pytest.raises(RuntimeError, match="another event loop"):
            await owner.aclose()
        assert owner._closed is close_first

    with asyncio.Runner() as owning_runner:
        try:
            owning_runner.run(start())
            with asyncio.Runner() as foreign_runner:
                foreign_runner.run(foreign_use())
            assert snapshots == ["snapshot"]
            assert owner._worker.done() is close_first
        finally:
            owning_runner.run(owner.aclose())
