"""MCP forms use owned host input without changing existing field semantics."""

import asyncio
import gc
import weakref
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.types import ElicitRequestFormParams, ElicitRequestURLParams
from rich.console import Console

from koder_agent.mcp import elicitation as module
from koder_agent.ui.interactions import InputPort


@pytest.fixture(autouse=True)
def hooks(monkeypatch):
    """No real terminal, browser, hook configuration, profile, or provider."""
    dispatch = AsyncMock(
        return_value=SimpleNamespace(elicitation_action=None, elicitation_content=None)
    )
    monkeypatch.setattr("koder_agent.harness.hooks.runtime.dispatch_command_hooks_async", dispatch)
    terminal = Mock(side_effect=AssertionError("must not create a terminal reader"))
    browser = Mock(side_effect=AssertionError("must not open a browser"))
    monkeypatch.setattr("prompt_toolkit.PromptSession", terminal)
    monkeypatch.setattr("webbrowser.open", browser)
    monkeypatch.setattr(module, "_handler", None)
    yield dispatch
    terminal.assert_not_called()
    browser.assert_not_called()


def handler(port=None, *, terminal=False):
    return module.ElicitationHandler(
        console=Console(file=StringIO(), force_terminal=terminal), input_port=port
    )


def form(schema=None, *, message="Synthetic form"):
    return ElicitRequestFormParams(message=message, requestedSchema=schema or {})


def named_form(name="name"):
    return form(
        {
            "type": "object",
            "properties": {name: {"type": "string"}},
            "required": [name],
        }
    )


def scripted_port(answers, *, session_id="session", ui_epoch="epoch"):
    answers = iter(answers)
    requests = []

    async def dispatch(request):
        requests.append(request)
        answer = next(answers)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    return InputPort(session_id, ui_epoch, dispatch), requests


async def wait(awaitable):
    return await asyncio.wait_for(awaitable, timeout=2)


async def finish(tasks, *releases):
    for release in releases:
        release.set()
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_bound_port_preserves_defaults_arrays_and_optional_fields(hooks):
    port, requests = scripted_port([""] * 8)
    instance = handler(port)
    assert not instance._console.is_terminal
    params = form(
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "default": "Ada"},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["one", "two"],
                },
                "enabled": {"type": "boolean", "default": True},
                "count": {"type": "integer", "default": 3},
                "rate": {"type": "number", "default": 2.5},
                "color": {"type": "string", "enum": ["red", "blue"], "default": "red"},
                "optional": {"type": "string"},
            },
            "required": ["name", "tags", "count"],
        }
    )
    result = await instance(None, params)
    assert result.action == "accept"
    assert result.content == {
        "name": "Ada",
        "tags": ["one", "two"],
        "enabled": True,
        "count": 3,
        "rate": 2.5,
        "color": "red",
    }
    assert [request.default for request in requests] == [
        "Ada",
        "one, two",
        "y",
        "3",
        "2.5",
        "red",
        "",
        "y",
    ]
    assert len({request.request_id for request in requests}) == 8
    assert all(request.kind == "elicitation" for request in requests)
    assert all(
        request.session_id == "session" and request.ui_epoch == "epoch" for request in requests
    )
    assert requests[1].label == "tags * (comma-separated): "
    assert hooks.await_args.kwargs["payload"] == {
        "event": "ElicitationResult",
        "message": "Synthetic form",
        "action": "accept",
        "source": "user",
        "field_names": ["color", "count", "enabled", "name", "rate", "tags"],
    }
    await port.aclose()


@pytest.mark.asyncio
async def test_port_path_keeps_field_conversion_and_retry_semantics():
    port, requests = scripted_port(
        [" one, two ,,, ", "bad integer", "7", "nan", "1.5", "purple", "2", "maybe", "yes"]
    )
    result = await handler(port)(
        None,
        form(
            {
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "count": {"type": "integer"},
                    "rate": {"type": "number"},
                    "color": {"type": "string", "enum": ["red", "blue"]},
                },
                "required": ["tags", "count", "rate", "color"],
            }
        ),
    )
    assert result.action == "accept"
    assert result.content == {"tags": ["one", "two"], "count": 7, "rate": 1.5, "color": "blue"}
    assert len(requests) == len({request.request_id for request in requests}) == 9
    await port.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answers", "with_field", "action"),
    [
        (["yes"], False, "accept"),
        (["no"], False, "decline"),
        (["value", "no"], True, "decline"),
        ([EOFError()], True, "cancel"),
        ([KeyboardInterrupt()], False, "cancel"),
    ],
)
async def test_confirmation_decline_and_input_dismissal_omit_content(answers, with_field, action):
    port, _requests = scripted_port(answers)
    result = await handler(port)(None, named_form() if with_field else form())
    assert result.action == action
    assert result.content is None
    await port.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "content", "expected"),
    [
        ("accept", {"count": 2}, "accept"),
        ("accept", {"count": "bad"}, "cancel"),
        ("accept", {"count": 100}, "cancel"),
        ("accept", {}, "cancel"),
        ("decline", {"count": 2}, "decline"),
        ("cancel", {"count": 2}, "cancel"),
    ],
)
async def test_hooks_keep_precedence_and_schema_validation_even_with_closed_port(
    hooks, action, content, expected
):
    port, requests = scripted_port([])
    await port.aclose()
    hooks.return_value = SimpleNamespace(elicitation_action=action, elicitation_content=content)
    result = await handler(port)(
        None,
        form(
            {
                "type": "object",
                "properties": {"count": {"type": "integer", "maximum": 5}},
                "required": ["count"],
            }
        ),
    )
    assert result.action == expected
    assert result.content == (content if expected == "accept" else None)
    assert requests == []
    assert [call.kwargs["event_name"] for call in hooks.await_args_list] == [
        "Elicitation",
        "ElicitationResult",
    ]
    assert hooks.await_args.kwargs["payload"]["source"] == "hook"


@pytest.mark.asyncio
async def test_url_mode_is_declined_without_dispatch_or_browser(hooks):
    port, requests = scripted_port([])
    result = await handler(port)(
        None,
        ElicitRequestURLParams(
            message="Synthetic URL", url="https://example.invalid/", elicitationId="request"
        ),
    )
    assert result.action == "decline" and result.content is None
    assert requests == []
    assert [call.kwargs["event_name"] for call in hooks.await_args_list] == ["ElicitationResult"]
    await port.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "object",
            "properties": {"count": {"type": "integer", "maximum": 1}},
            "required": ["count"],
        },
        {"$ref": "https://example.invalid/schema.json"},
    ],
)
async def test_final_validation_remains_offline_and_fails_closed(schema, monkeypatch):
    fetch = Mock(side_effect=AssertionError("must not fetch a schema"))
    monkeypatch.setattr("urllib.request.urlopen", fetch)
    port, _requests = scripted_port(["2", "yes"] if "properties" in schema else ["yes"])
    result = await handler(port)(None, form(schema))
    assert result.action == "cancel" and result.content is None
    fetch.assert_not_called()
    await port.aclose()


@pytest.mark.asyncio
async def test_closed_binding_never_reverts_to_terminal_or_can_be_cleared():
    port, requests = scripted_port([])
    instance = handler(terminal=True)
    instance.bind_input_port(port)
    await port.aclose()
    result = await instance(None, named_form())
    assert result.action == "cancel" and result.content is None
    with pytest.raises(EOFError):
        await instance._read_input("outside a form")
    with pytest.raises(TypeError):
        instance.bind_input_port(None)
    assert requests == []


@pytest.mark.asyncio
async def test_unbound_legacy_and_nonterminal_paths_are_preserved(monkeypatch):
    legacy = handler(terminal=True)
    read = AsyncMock(return_value="yes")
    monkeypatch.setattr(legacy, "_read_terminal_input", read)
    assert (await legacy(None, form())).action == "accept"
    read.assert_awaited_once_with("Accept? [y/n]: ", default="y")
    nonterminal = handler()
    read = AsyncMock(side_effect=AssertionError("headless stdin"))
    monkeypatch.setattr(nonterminal, "_read_terminal_input", read)
    result = await nonterminal(None, form())
    assert result.action == "cancel"
    read.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("close_old", [False, True])
async def test_call_captures_port_before_hook_wait_and_cannot_borrow_rebinding(hooks, close_old):
    old, old_requests = scripted_port(["old", "yes"], ui_epoch="old")
    new, new_requests = scripted_port(["new", "yes"], ui_epoch="new")
    instance = handler(old, terminal=True)
    hook_started = asyncio.Event()
    release_hook = asyncio.Event()

    async def paused_hook(**kwargs):
        if kwargs["event_name"] == "Elicitation":
            hook_started.set()
            await release_hook.wait()
        return SimpleNamespace(elicitation_action=None, elicitation_content=None)

    hooks.side_effect = paused_hook
    first = asyncio.create_task(instance(None, named_form()))
    try:
        await wait(hook_started.wait())
        instance.bind_input_port(new)
        if close_old:
            await old.aclose()
        release_hook.set()
        result = await wait(first)
        assert result.action == ("cancel" if close_old else "accept")
        assert result.content == (None if close_old else {"name": "old"})
        assert len(old_requests) == (0 if close_old else 2)
        assert new_requests == []
        following = await instance(None, named_form())
        assert following.action == "accept" and following.content == {"name": "new"}
        assert len(new_requests) == 2
    finally:
        await finish([first], release_hook)
        await old.aclose()
        await new.aclose()


@pytest.mark.asyncio
async def test_reader_override_is_task_local_during_concurrent_rebound_forms():
    old_started = asyncio.Event()
    release_old = asyncio.Event()
    old_requests = []

    async def old_dispatch(request):
        old_requests.append(request)
        if len(old_requests) == 1:
            old_started.set()
            await release_old.wait()
            return "old"
        return "yes"

    old = InputPort("s", "old", old_dispatch)
    new, new_requests = scripted_port(["new", "yes"], ui_epoch="new")
    instance = handler(old)
    first = asyncio.create_task(instance(None, named_form()))
    try:
        await wait(old_started.wait())
        instance.bind_input_port(new)
        second = await wait(instance(None, named_form()))
        assert second.content == {"name": "new"}
        assert not first.done()
        release_old.set()
        assert (await wait(first)).content == {"name": "old"}
        assert len(old_requests) == len(new_requests) == 2
        assert all(request.ui_epoch == "old" for request in old_requests)
        assert all(request.ui_epoch == "new" for request in new_requests)
        with pytest.raises(EOFError):
            await instance._read_input("override must have been reset")
    finally:
        await finish([first], release_old)
        await old.aclose()
        await new.aclose()


@pytest.mark.asyncio
async def test_inherited_reader_override_cannot_outlive_its_form_lease():
    release = asyncio.Event()
    requests = []
    late_readers = []

    async def late_read():
        await release.wait()
        return await instance._read_input("stale field")

    async def dispatch(request):
        requests.append(request)
        if not late_readers:
            late_readers.append(asyncio.create_task(late_read()))
        return "yes"

    port = InputPort("s", "e", dispatch)
    instance = handler(port)
    try:
        assert (await instance(None, form())).action == "accept"
        release.set()
        with pytest.raises(EOFError):
            await wait(late_readers[0])
        assert (await instance(None, form())).action == "accept"
        assert [request.label for request in requests] == ["Accept? [y/n]: "] * 2
    finally:
        await finish(late_readers, release)
        await port.aclose()


@pytest.mark.asyncio
async def test_whole_form_lease_keeps_submission_ahead_of_queued_forms(hooks):
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_entered = asyncio.Event()
    labels = []

    async def dispatch(request):
        labels.append(request.label)
        if request.label.startswith("first"):
            first_started.set()
            await release_first.wait()
        return "yes"

    async def no_hook(**kwargs):
        if kwargs["event_name"] == "Elicitation":
            schema = kwargs["payload"]["requestedSchema"]
            if "second" in schema.get("properties", {}):
                second_entered.set()
        return SimpleNamespace(elicitation_action=None, elicitation_content=None)

    hooks.side_effect = no_hook
    port = InputPort("s", "e", dispatch)
    instance = handler(port)
    tasks = [asyncio.create_task(instance(None, named_form("first")))]
    try:
        await wait(first_started.wait())
        tasks.append(asyncio.create_task(instance(None, named_form("second"))))
        await wait(second_entered.wait())
        await asyncio.sleep(0)
        assert labels == ["first *: "]
        release_first.set()
        results = await wait(asyncio.gather(*tasks))
        assert all(result.action == "accept" for result in results)
        assert labels == [
            "first *: ",
            "Submit this response? [y/n]: ",
            "second *: ",
            "Submit this response? [y/n]: ",
        ]
    finally:
        await finish(tasks, release_first)
        await port.aclose()


@pytest.mark.asyncio
async def test_handler_cancellation_joins_reader_and_skips_result_hook(hooks):
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def dispatch(_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()

    port = InputPort("s", "e", dispatch)
    instance = handler(port)
    owner = asyncio.create_task(instance(None, form()))
    try:
        await wait(started.wait())
        owner.cancel()
        await wait(cleaning.wait())
        owner.cancel()
        await asyncio.sleep(0)
        assert not owner.done()
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await wait(owner)
        assert [call.kwargs["event_name"] for call in hooks.await_args_list] == ["Elicitation"]
        with pytest.raises(EOFError):
            await instance._read_input("expired override")
    finally:
        await finish([owner], release_cleanup)
        await port.aclose()


@pytest.mark.asyncio
async def test_nested_scopes_restore_legacy_and_retire_only_their_own_handler():
    legacy = module.get_elicitation_handler()
    outer_port, outer_requests = scripted_port(["yes", "still owned by host"])
    inner_port, inner_requests = scripted_port([])
    with module.elicitation_handler_scope(input_port=outer_port) as outer:
        assert module.get_elicitation_handler() is outer
        with module.elicitation_handler_scope(input_port=inner_port) as inner:
            assert module.get_elicitation_handler() is inner
            assert inner is not outer and inner is not legacy
        assert module.get_elicitation_handler() is outer
        assert (await inner(None, form())).action == "cancel"
        assert (await outer(None, form())).action == "accept"
    assert module.get_elicitation_handler() is legacy
    assert (await outer(None, form())).action == "cancel"
    with pytest.raises(EOFError):
        outer.bind_input_port(inner_port)
    async with outer_port.session("host") as lease:
        assert await lease.read("scope does not own port") == "still owned by host"
    assert len(outer_requests) == 2 and inner_requests == []
    await outer_port.aclose()
    await inner_port.aclose()


@pytest.mark.asyncio
async def test_retired_handler_keeps_closed_port_without_retaining_host():
    class Host:
        async def dispatch(self, _request):
            return "yes"

    host = Host()
    host_reference = weakref.ref(host)
    port = InputPort("s", "e", host.dispatch)
    with module.elicitation_handler_scope(input_port=port) as retired:
        assert module.get_elicitation_handler() is retired
    del host
    gc.collect()
    assert host_reference() is not None
    await port.aclose()
    gc.collect()
    assert retired._input_port is port
    assert host_reference() is None
    result = await retired(None, form())
    assert result.action == "cancel" and result.content is None
    await port.aclose()


@pytest.mark.asyncio
async def test_parallel_scopes_isolate_handlers_and_input_ports():
    entered = asyncio.Queue()
    release = asyncio.Event()
    ports = []

    async def run_scope(name):
        port, requests = scripted_port([name, "yes"], session_id=name)
        ports.append(port)
        with module.elicitation_handler_scope(input_port=port) as scoped:
            entered.put_nowait(scoped)
            await release.wait()
            assert module.get_elicitation_handler() is scoped
            result = await scoped(None, named_form())
            return scoped, result, requests

    tasks = [asyncio.create_task(run_scope(name)) for name in ("one", "two")]
    try:
        first = await wait(entered.get())
        second = await wait(entered.get())
        assert first is not second
        assert module.get_elicitation_handler() not in (first, second)
        release.set()
        results = await wait(asyncio.gather(*tasks))
        for name, (_scoped, result, requests) in zip(("one", "two"), results):
            assert result.content == {"name": name}
            assert all(request.session_id == name for request in requests)
    finally:
        await finish(tasks, release)
        for port in ports:
            await port.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [False, True])
async def test_child_inherited_scope_cannot_fall_back_after_scope_exit(bound):
    release = asyncio.Event()
    port, requests = scripted_port([])
    legacy = module.get_elicitation_handler()
    seen = []

    async def late_request():
        await release.wait()
        seen.append(module.get_elicitation_handler())
        return await seen[-1](None, form())

    with module.elicitation_handler_scope(
        console=Console(file=StringIO(), force_terminal=True),
        input_port=port if bound else None,
    ) as scoped:
        child = asyncio.create_task(late_request())
    try:
        release.set()
        result = await wait(child)
        assert seen == [scoped]
        assert result.action == "cancel" and result.content is None
        assert requests == []
        assert module.get_elicitation_handler() is legacy
    finally:
        await finish([child], release)
        await port.aclose()


@pytest.mark.asyncio
async def test_scope_exit_rejects_inflight_human_answer_without_cancelling_sdk_task():
    started = asyncio.Event()
    release = asyncio.Event()

    async def dispatch(_request):
        started.set()
        await release.wait()
        return "yes"

    port = InputPort("s", "e", dispatch)
    tasks = []
    try:
        with module.elicitation_handler_scope(input_port=port) as scoped:
            owner = asyncio.create_task(scoped(None, form()))
            tasks.append(owner)
            await wait(started.wait())
        assert owner.cancelling() == 0 and not owner.done()
        release.set()
        result = await wait(owner)
        assert result.action == "cancel" and result.content is None
        assert owner.cancelling() == 0
    finally:
        await finish(tasks, release)
        await port.aclose()


@pytest.mark.asyncio
async def test_exceptional_scope_exit_still_retires_and_restores():
    legacy = module.get_elicitation_handler()
    with pytest.raises(RuntimeError, match="synthetic"):
        with module.elicitation_handler_scope() as scoped:
            raise RuntimeError("synthetic")
    assert module.get_elicitation_handler() is legacy
    assert (await scoped(None, form())).action == "cancel"


@pytest.mark.asyncio
async def test_bound_port_choices_are_structured_option_lists():
    from koder_agent.ui.panels.approvals import OptionPrompt

    port, requests = scripted_port(["blue", "2", "", "y"])
    instance = handler(port)
    result = await instance(
        None,
        form(
            {
                "type": "object",
                "properties": {
                    "color": {"type": "string", "enum": ["red", "blue"], "default": "blue"},
                    "size": {"type": "integer", "enum": [10, 20, 30]},
                    "enabled": {"type": "boolean", "default": False},
                },
                "required": ["color", "size"],
            }
        ),
    )
    assert result.action == "accept"
    assert result.content == {"color": "blue", "size": 20, "enabled": False}
    color, size, enabled, submit = (request.label for request in requests)
    assert all(isinstance(label, OptionPrompt) for label in (color, size, enabled, submit))
    # String consumers still see the unchanged labels.
    assert color == "color *: " and enabled == "enabled [y/n]: "
    assert [(c.label, c.value) for c in color.choices] == [("red", "red"), ("blue", "blue")]
    assert color.default_index == 1 and color.question == "color *"
    # Non-string enum values answer by position, the existing index path.
    assert [(c.label, c.value) for c in size.choices] == [("10", "1"), ("20", "2"), ("30", "3")]
    assert [c.value for c in enabled.choices] == ["y", "n"] and enabled.default_index == 1
    assert submit.question == "Submit this response?" and submit.default_index == 0
    # The request context shows the form; nothing is printed around the host.
    assert instance._console.file.getvalue() == ""
    await port.aclose()


@pytest.mark.asyncio
async def test_numeric_looking_string_enums_answer_with_their_own_value():
    requests = []
    schema = {
        "type": "object",
        "properties": {"pick": {"type": "string", "enum": ["2", "1"]}},
        "required": ["pick"],
    }

    async def dispatch(request):
        requests.append(request)
        if len(requests) == 1:
            return request.label.choices[1].value
        return "y"

    port = InputPort("session", "epoch", dispatch)
    result = await handler(port)(None, form(schema))
    assert result.content == {"pick": "1"}
    await port.aclose()
