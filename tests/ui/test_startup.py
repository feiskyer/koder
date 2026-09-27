import asyncio
import threading
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput

from koder_agent.harness.cli.entrypoint import RuntimeRequest
from koder_agent.ui.copy import PRESS_CTRL_C_AGAIN
from koder_agent.ui.startup import (
    StartupTerminal,
    current_startup_terminal,
    run_with_startup_terminal,
    startup_arguments,
)


class SizedOutput(DummyOutput):
    def get_size(self):
        return Size(rows=32, columns=100)


async def until(predicate):
    async with asyncio.timeout(4):
        while not predicate():
            await asyncio.sleep(0.005)


@pytest.fixture
def next_terminal(monkeypatch):
    from koder_agent.config.models import KoderConfig
    from koder_agent.ui import startup

    monkeypatch.setattr(startup.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(startup.sys.stdout, "isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(
        "koder_agent.config.get_config",
        lambda: KoderConfig(),
    )
    return RuntimeRequest(argv=[], mode="interactive")


@pytest.mark.parametrize(
    "argv",
    [
        ["--print", "hello"],
        ["hello"],
        ["--session", "existing"],
        ["--resume", "existing"],
        ["--continue"],
        ["--resume"],
        ["--"],
        ["--output-format", "json"],
        ["--input-format", "stream-json"],
        ["--version"],
    ],
)
def test_early_host_does_not_steal_other_execution_modes(next_terminal, argv):
    request = RuntimeRequest(argv=argv, mode="prompt")
    assert startup_arguments(request) is None


def test_queue_can_only_be_claimed_once_by_the_planned_session():
    queue = object()
    owner = StartupTerminal("session", object(), queue)
    assert owner.claim_queue("other") is None
    assert owner.claim_queue("session") is queue
    assert owner.claim_queue("session") is None
    owner.retired = True
    assert owner.claim_queue("session") is None


@pytest.mark.asyncio
async def test_real_editor_and_queue_survive_owned_runtime_preparation(next_terminal):
    from koder_agent.core.usage_tracker import UsageTracker

    entered, release = threading.Event(), threading.Event()
    captured = {}

    class Runtime:
        def __init__(self, request):
            self.request = request

        async def run(self):
            owner = current_startup_terminal()
            prompt, host = owner.prompt, owner.prompt._terminal_host
            captured["adopted_app"] = host.app
            captured["adopted_buffer"] = host.buffer
            scheduler = SimpleNamespace(
                session=SimpleNamespace(session_id=owner.session_id),
                queued_input=owner.claim_queue(owner.session_id),
                usage_tracker=UsageTracker(),
            )
            owner.adopt(
                scheduler,
                commands={"version": "Version"},
                file_index=prompt.at_completer._file_index,
                agents=[],
                config_service=prompt._config_service,
            )
            # §11.5: short, action-oriented copy, no system monologue.
            from koder_agent.ui.copy import LOADING_TOOLS

            assert host.notice == LOADING_TOOLS == "Loading tools…"
            owner.ready()
            assert host.notice == ""
            assert prompt._startup_loading is False
            captured["input"] = await prompt.get_input()
            captured["draft"] = host.buffer.text
            assert scheduler.queued_input is owner.queue
            return 0

    def load():
        captured["owner"] = current_startup_terminal()
        entered.set()
        assert release.wait(4)
        return Runtime

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=SizedOutput()):
            task = asyncio.create_task(run_with_startup_terminal(next_terminal, load))
            try:
                await until(entered.is_set)
                host = captured["owner"].prompt._terminal_host
                app, buffer = host.app, host.buffer
                assert app.is_running
                assert host.initializing
                pipe.send_text("first prompt\rsecond draft")
                await until(lambda: buffer.text == "second draft")
                assert host._pending_submission == "first prompt"
                release.set()
                assert await asyncio.wait_for(task, 4) == 0
                assert captured["adopted_app"] is app
                assert captured["adopted_buffer"] is buffer
                assert captured["input"] == "first prompt"
                assert captured["draft"] == "second draft"
                assert captured["owner"].retired
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_ctrl_c_during_preparation_joins_loader_and_never_runs_backend(next_terminal):
    entered, release = threading.Event(), threading.Event()
    seen = {}
    runs = []

    class Runtime:
        def __init__(self, request):
            runs.append(request)

        async def run(self):
            return 0

    def load():
        seen["owner"] = current_startup_terminal()
        entered.set()
        assert release.wait(4)
        return Runtime

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=SizedOutput()):
            task = asyncio.create_task(run_with_startup_terminal(next_terminal, load))
            try:
                await until(entered.is_set)
                host = seen["owner"].prompt._terminal_host
                # Empty draft: the first Ctrl+C asks, the second exits (§11.4).
                pipe.send_text("\x03")
                await until(lambda: host.notice == PRESS_CTRL_C_AGAIN)
                assert not host.exit_requested
                pipe.send_text("\x03")
                await until(lambda: host.exit_requested)
                await asyncio.sleep(0.02)
                assert not task.done()
                release.set()
                assert await asyncio.wait_for(task, 4) == 0
                assert runs == []
                assert seen["owner"].retired
                assert seen["owner"].prompt._terminal_host.closed
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_failed_initialization_keeps_draft_and_does_not_dispatch_it(next_terminal):
    seen = {}

    class Runtime:
        def __init__(self, request):
            pass

        async def run(self):
            seen["owner"] = current_startup_terminal()
            return 1

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=SizedOutput()):
            task = asyncio.create_task(run_with_startup_terminal(next_terminal, lambda: Runtime))
            try:
                await until(lambda: "owner" in seen)
                host = seen["owner"].prompt._terminal_host
                await until(lambda: host.initialization_failed)
                pipe.send_text("retained failure draft\r")
                await until(lambda: host.buffer.text == "retained failure draft")
                assert host._pending_submission is None
                pipe.send_text("\x03")
                assert await asyncio.wait_for(task, 4) == 1
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [EOFError, RuntimeError])
async def test_ended_host_never_admits_backend_after_loader_finishes(next_terminal, failure):
    entered, release = threading.Event(), threading.Event()
    seen, constructed = {}, []

    class Runtime:
        def __init__(self, request):
            constructed.append(request)

        async def run(self):
            return 0

    def load():
        seen["owner"] = current_startup_terminal()
        entered.set()
        assert release.wait(4)
        return Runtime

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=SizedOutput()):
            task = asyncio.create_task(run_with_startup_terminal(next_terminal, load))
            try:
                await until(entered.is_set)
                host = seen["owner"].prompt._terminal_host
                host.app.exit(exception=failure("terminal ended during preparation"))
                await until(lambda: host.closed)
                await asyncio.sleep(0.02)
                assert not task.done()
                release.set()
                if failure is EOFError:
                    assert await asyncio.wait_for(task, 4) == 0
                else:
                    with pytest.raises(RuntimeError, match="Terminal ended"):
                        await asyncio.wait_for(task, 4)
                assert constructed == []
                assert seen["owner"].retired
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [EOFError, RuntimeError])
async def test_ended_host_interrupts_and_joins_runtime_preparation_on_its_own_task(
    next_terminal, failure
):
    seen = {}
    entered, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Runtime:
        def __init__(self, request):
            pass

        async def run(self):
            seen["owner"] = current_startup_terminal()
            seen["task"] = asyncio.current_task()
            entered.set()
            try:
                await asyncio.Event().wait()
                pytest.fail("retired terminal admitted backend work")
            finally:
                cleaning.set()
                await release.wait()
                seen["cleaned"] = True

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=SizedOutput()):
            task = asyncio.create_task(run_with_startup_terminal(next_terminal, lambda: Runtime))
            try:
                await asyncio.wait_for(entered.wait(), 1)
                assert seen["task"] is task
                host = seen["owner"].prompt._terminal_host
                host.app.exit(exception=failure("terminal ended during runtime preparation"))
                await asyncio.wait_for(cleaning.wait(), 1)
                assert not task.done()
                release.set()
                if failure is EOFError:
                    assert await asyncio.wait_for(task, 1) == 0
                else:
                    with pytest.raises(RuntimeError, match="Terminal ended"):
                        await asyncio.wait_for(task, 1)
                assert seen["cleaned"]
                assert seen["owner"].retired and host.closed
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_post_adoption_failure_cleans_backend_without_closing_startup_editor(next_terminal):
    from koder_agent.core.usage_tracker import UsageTracker
    from koder_agent.harness.session_flow import _SessionCleanupOwner

    seen = {}

    class Runtime:
        def __init__(self, request):
            pass

        async def run(self):
            owner = current_startup_terminal()
            prompt = owner.prompt
            scheduler = SimpleNamespace(
                session=SimpleNamespace(session_id=owner.session_id),
                queued_input=owner.claim_queue(owner.session_id),
                usage_tracker=UsageTracker(),
            )
            owner.adopt(
                scheduler,
                commands={},
                file_index=prompt.at_completer._file_index,
                agents=[],
                config_service=prompt._config_service,
            )
            cleanup = _SessionCleanupOwner(SimpleNamespace(), bare_mode=False, previous_simple=None)
            cleanup.interactive_prompt = prompt
            await cleanup._stop_terminal_input()
            await cleanup._close_terminal()
            seen["owner"] = owner
            assert not prompt._terminal_closing
            assert prompt._terminal_host.accepting
            return 1

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=SizedOutput()):
            task = asyncio.create_task(run_with_startup_terminal(next_terminal, lambda: Runtime))
            try:
                await until(lambda: "owner" in seen)
                host = seen["owner"].prompt._terminal_host
                await until(lambda: host.initialization_failed)
                assert seen["owner"].adopted and not seen["owner"].runtime_ready
                assert host.app.is_running and not host.closed
                pipe.send_text("post-adoption retained draft\r")
                await until(lambda: host.buffer.text == "post-adoption retained draft")
                assert host._pending_submission is None
                pipe.send_text("\x03")
                assert await asyncio.wait_for(task, 4) == 1
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
