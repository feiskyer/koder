from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
from agents import Model, ModelResponse, Runner, Usage
from agents.sandbox import Manifest, SandboxAgent
from agents.sandbox.capabilities import Shell
from agents.sandbox.entries import File
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from koder_agent.harness.sandbox.cleanup import delete_sdk_session
from koder_agent.harness.sandbox.control import StopResult
from koder_agent.harness.sandbox.sessions import SandboxSessionError, SandboxWorkspace


class _Session:
    def __init__(self, events):
        self.events = events
        self.state = SimpleNamespace(session_id="synthetic")

    async def __aenter__(self):
        self.events.append(("enter", asyncio.current_task()))
        return self

    async def __aexit__(self, *_error):
        self.events.append(("exit", asyncio.current_task()))


class _Client:
    def __init__(self):
        self.events = []
        self.session = _Session(self.events)

    async def create(self, **_kwargs):
        self.events.append(("create", asyncio.current_task()))
        return self.session

    async def delete(self, _session):
        self.events.append(("delete", asyncio.current_task()))

    def serialize_session_state(self, _state):
        return {"provider_id": "synthetic"}


async def terminate_synthetic(client, session):
    await client.delete(session)
    return StopResult("confirmed-deleted", "synthetic-provider-confirmed")


@pytest.mark.asyncio
async def test_compute_replacement_keeps_both_contexts_on_original_owner_task():
    first, second = _Client(), _Client()
    workspace = SandboxWorkspace(client=first, manifest=Manifest())
    old = await workspace.start()
    published = []

    async def before_create():
        assert [event for event, _ in first.events] == ["create", "enter", "exit", "delete"]
        assert second.events == []
        published.append(asyncio.current_task())

    new = await workspace.replace_compute(
        client=second,
        manifest=Manifest(),
        options=None,
        snapshot=None,
        emergency_terminate=terminate_synthetic,
        before_create=before_create,
    )
    assert new is not old
    assert await workspace.start() is new
    await workspace.aclose()
    owners = {
        task for event, task in first.events + second.events if event in {"create", "enter", "exit"}
    }
    assert owners == set(published)
    assert [event for event, _ in second.events] == ["create", "enter", "exit", "delete"]


@pytest.mark.asyncio
async def test_replacement_publication_failure_never_creates_new_compute():
    first, second = _Client(), _Client()
    workspace = SandboxWorkspace(client=first, manifest=Manifest())
    await workspace.start()

    async def before_create():
        raise OSError("synthetic publication failure")

    with pytest.raises(SandboxSessionError, match="replacement failed"):
        await workspace.replace_compute(
            client=second,
            manifest=Manifest(),
            options=None,
            snapshot=None,
            emergency_terminate=terminate_synthetic,
            before_create=before_create,
        )
    assert second.events == []
    await workspace.aclose()


@pytest.mark.asyncio
async def test_emergency_stop_does_not_wait_for_stuck_context_exit():
    client = _Client()
    exiting, release = asyncio.Event(), asyncio.Event()

    class StuckExit(_Session):
        async def __aexit__(self, *_error):
            self.events.append(("exit", asyncio.current_task()))
            exiting.set()
            await release.wait()

    client.session = StuckExit(client.events)
    workspace = SandboxWorkspace(
        client=client, manifest=Manifest(), emergency_terminate=terminate_synthetic
    )
    await workspace.start()
    closing = asyncio.create_task(workspace.aclose())
    await exiting.wait()
    try:
        result = await asyncio.wait_for(workspace.emergency_stop(), timeout=1)
        assert result.status == "confirmed-deleted"
        assert not closing.done()
        assert [event for event, _ in client.events] == ["create", "enter", "exit", "delete"]
    finally:
        release.set()
        await closing
    assert [event for event, _ in client.events].count("delete") == 1
    assert client.events[1][1] is client.events[2][1]


@pytest.mark.asyncio
async def test_preservation_deadline_bounds_stuck_exit_on_its_original_owner_task():
    client = _Client()

    class StuckExit(_Session):
        async def __aexit__(self, *_error):
            self.events.append(("exit", asyncio.current_task()))
            await asyncio.Event().wait()

    client.session = StuckExit(client.events)
    expired = []

    async def stop():
        expired.append(await workspace.emergency_stop())

    workspace = SandboxWorkspace(
        client=client,
        manifest=Manifest(),
        emergency_terminate=terminate_synthetic,
        close_remaining=lambda: 0.02,
        close_expired=stop,
    )
    await workspace.start()
    with pytest.raises(SandboxSessionError, match="preservation timed out"):
        await asyncio.wait_for(workspace.aclose(), timeout=1)
    assert len(expired) == 1 and expired[0].status == "confirmed-deleted"
    assert [event for event, _ in client.events].count("delete") == 1
    assert client.events[1][1] is client.events[2][1]


@pytest.mark.asyncio
async def test_preservation_timeout_starts_at_exit_not_during_active_session():
    client = _Client()
    workspace = SandboxWorkspace(client=client, manifest=Manifest(), close_remaining=lambda: 0.05)
    session = await workspace.start()
    await asyncio.sleep(0.1)
    assert await workspace.start() is session
    await asyncio.wait_for(workspace.aclose(), timeout=1)
    assert [event for event, _ in client.events] == ["create", "enter", "exit", "delete"]


@pytest.mark.asyncio
async def test_emergency_stop_keeps_responsibility_for_late_created_resource():
    client = _Client()
    creating, release = asyncio.Event(), asyncio.Event()

    async def create(**_kwargs):
        creating.set()
        await release.wait()
        return client.session

    client.create = create
    workspace = SandboxWorkspace(
        client=client, manifest=Manifest(), emergency_terminate=terminate_synthetic
    )
    starting = asyncio.create_task(workspace.start())
    await creating.wait()
    assert (await workspace.emergency_stop()).status == "unconfirmed"
    assert not starting.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await starting
    await workspace.aclose()
    assert workspace.emergency_result.status == "confirmed-deleted"
    assert [event for event, _ in client.events] == ["delete"]


@pytest.mark.asyncio
async def test_emergency_delete_timeout_does_not_cancel_or_repeat_delete():
    client = _Client()
    release = asyncio.Event()

    async def delete(_session):
        client.events.append(("delete", asyncio.current_task()))
        await release.wait()

    client.delete = delete
    workspace = SandboxWorkspace(
        client=client,
        manifest=Manifest(),
        delete_timeout=0.02,
        emergency_terminate=terminate_synthetic,
    )
    await workspace.start()
    first = await workspace.emergency_stop()
    assert first.status == "unconfirmed"
    assert not workspace._provider_stop_task.done()
    assert (await workspace.emergency_stop()) == first
    release.set()
    await workspace._provider_stop_task
    assert workspace.emergency_result.status == "confirmed-deleted"
    try:
        await workspace.aclose()
    except SandboxSessionError:
        pass  # The normal close may have timed out before the late confirmation.
    assert [event for event, _ in client.events].count("delete") == 1


@pytest.mark.asyncio
async def test_generic_sdk_delete_is_not_reported_as_confirmed_compute_termination():
    client = _Client()
    workspace = SandboxWorkspace(client=client, manifest=Manifest())
    await workspace.start()
    result = await workspace.emergency_stop()
    assert result.status == "unconfirmed"
    assert result.reason == "termination-not-verified"
    await workspace.aclose()


@pytest.mark.asyncio
async def test_emergency_adapter_bypasses_already_stuck_normal_sdk_delete():
    client = _Client()
    deleting, release = asyncio.Event(), asyncio.Event()

    async def stuck_delete(_session):
        deleting.set()
        await release.wait()

    async def terminate(_client, _session):
        return StopResult("confirmed-deleted", "independent-provider-stop")

    client.delete = stuck_delete
    workspace = SandboxWorkspace(client=client, manifest=Manifest(), emergency_terminate=terminate)
    await workspace.start()
    closing = asyncio.create_task(workspace.aclose())
    await deleting.wait()
    try:
        result = await asyncio.wait_for(workspace.emergency_stop(), timeout=0.2)
        assert result.status == "confirmed-deleted"
        assert not closing.done()
    finally:
        release.set()
        await closing


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entered,pause", [(False, True), (False, False), (True, True), (True, False)]
)
async def test_e2b_unentered_resource_is_killed_without_overriding_normal_pause(
    monkeypatch, entered, pause
):
    from unittest.mock import AsyncMock

    kill = AsyncMock(return_value=True)
    monkeypatch.setitem(
        sys.modules, "e2b", SimpleNamespace(AsyncSandbox=SimpleNamespace(kill=kill))
    )
    client = _Client()
    client.backend_id = "e2b"
    client.session.state.sandbox_id = "owned-e2b"
    client.session.state.pause_on_exit = pause
    await delete_sdk_session(client, client.session, context_entered=entered)
    if entered and pause:
        kill.assert_not_awaited()
    else:
        kill.assert_awaited_once_with("owned-e2b")
    assert [event for event, _ in client.events] == ["delete"]


@pytest.mark.asyncio
async def test_two_runs_borrow_same_session_and_close_once():
    client = _Client()
    workspace = SandboxWorkspace(client=client, manifest=Manifest())
    try:
        first = await workspace.run_config()
        second = await workspace.run_config()
        assert first.sandbox.session is second.sandbox.session is client.session
        assert [event for event, _task in client.events] == ["create", "enter"]
        assert workspace.serialize_state() == {"provider_id": "synthetic"}
    finally:
        await workspace.aclose()
        await workspace.aclose()
    assert [event for event, _task in client.events] == ["create", "enter", "exit", "delete"]
    assert len({task for event, task in client.events if event != "delete"}) == 1
    assert client.events[-1][1] is workspace._delete_task
    with pytest.raises(SandboxSessionError, match="closed"):
        await workspace.start()


@pytest.mark.asyncio
async def test_cancel_during_create_deletes_late_handle_without_entering():
    client = _Client()
    started = asyncio.Event()
    cancelled = asyncio.Event()
    release = asyncio.Event()

    async def create(**_kwargs):
        client.events.append(("create", asyncio.current_task()))
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
        return client.session

    client.create = create
    workspace = SandboxWorkspace(client=client, manifest=Manifest())
    task = asyncio.create_task(workspace.start())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert [event for event, _task in client.events] == ["create", "delete"]
    finally:
        release.set()
        await workspace.aclose()


@pytest.mark.asyncio
async def test_cancelled_close_waits_for_cleanup_and_repeated_close_does_not_delete_twice():
    client = _Client()
    deleting = asyncio.Event()
    release = asyncio.Event()

    async def delete(_session):
        client.events.append(("delete", asyncio.current_task()))
        deleting.set()
        await release.wait()

    client.delete = delete
    workspace = SandboxWorkspace(client=client, manifest=Manifest())
    await workspace.start()
    task = asyncio.create_task(workspace.aclose())
    try:
        await asyncio.wait_for(deleting.wait(), timeout=2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await workspace.aclose()
        assert [event for event, _task in client.events].count("delete") == 1
    finally:
        release.set()
        await workspace.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError])
async def test_context_persistence_failure_retains_recoverable_resource(error_type):
    client = _Client()

    class FailedClose(_Session):
        async def __aexit__(self, *_error):
            raise error_type("synthetic-secret-in-provider-error")

    client.session = FailedClose(client.events)
    workspace = SandboxWorkspace(client=client, manifest=Manifest(), close_remaining=lambda: 1)
    await workspace.start()
    with pytest.raises(SandboxSessionError, match="retained") as caught:
        await workspace.aclose()
    assert "synthetic-secret" not in str(caught.value)
    assert "delete" not in [event for event, _task in client.events]
    assert workspace.serialize_state() == {"provider_id": "synthetic"}


class _ShellModel(Model):
    def __init__(self):
        self.calls = 0

    async def get_response(self, **_kwargs):
        self.calls += 1
        if self.calls in {1, 3}:
            command = "cat input.txt > output.txt" if self.calls == 1 else "cat output.txt"
            output = [
                ResponseFunctionToolCall(
                    type="function_call",
                    name="exec_command",
                    call_id=f"call-{self.calls}",
                    arguments=json.dumps({"cmd": command}),
                )
            ]
        else:
            output = [
                ResponseOutputMessage(
                    type="message",
                    id=f"message-{self.calls}",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text="done", annotations=[])],
                )
            ]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    async def stream_response(self, **_kwargs):
        raise NotImplementedError
        yield


@pytest.mark.asyncio
async def test_start_failure_waits_for_owned_deletion():
    client = _Client()
    deleting = asyncio.Event()
    release = asyncio.Event()

    class FailedStart(_Session):
        async def __aenter__(self):
            raise RuntimeError("synthetic-provider-secret")

    async def delete(_session):
        deleting.set()
        await release.wait()
        client.events.append(("delete", asyncio.current_task()))

    client.session = FailedStart(client.events)
    client.delete = delete
    workspace = SandboxWorkspace(client=client, manifest=Manifest())
    start = asyncio.create_task(workspace.start())
    try:
        await asyncio.wait_for(deleting.wait(), timeout=2)
        assert not start.done()
        release.set()
        with pytest.raises(SandboxSessionError, match="startup failed") as caught:
            await start
        assert "synthetic-provider-secret" not in str(caught.value)
        assert [event for event, _task in client.events] == ["create", "delete"]
    finally:
        release.set()
        await workspace.aclose()


@pytest.mark.asyncio
async def test_independent_workspaces_do_not_share_lifetime():
    first, second = _Client(), _Client()
    one = SandboxWorkspace(client=first, manifest=Manifest())
    two = SandboxWorkspace(client=second, manifest=Manifest())
    try:
        assert await one.start() is not await two.start()
        await one.aclose()
        assert await two.start() is second.session
        assert [event for event, _task in second.events] == ["create", "enter"]
    finally:
        await one.aclose()
        await two.aclose()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="Unix-local runtime requires POSIX")
async def test_real_sdk_two_agent_runs_share_materialized_workspace(tmp_path):
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    client = UnixLocalSandboxClient(inherit_host_environment=False)
    workspace = SandboxWorkspace(
        client=client,
        manifest=Manifest(root=str(tmp_path), entries={"input.txt": File(content=b"fixture")}),
    )
    agent = SandboxAgent(name="local fixture", model=_ShellModel(), capabilities=[Shell()])
    try:
        first = await Runner.run(agent, "write", run_config=await workspace.run_config())
        assert first.final_output == "done"
        assert (tmp_path / "output.txt").read_bytes() == b"fixture"
        state = workspace.serialize_state()
        second = await Runner.run(agent, "read", run_config=await workspace.run_config())
        assert second.final_output == "done"
        assert workspace.serialize_state()["session_id"] == state["session_id"]
        assert any("fixture" in str(item) for item in second.to_input_list())
    finally:
        await workspace.aclose()
