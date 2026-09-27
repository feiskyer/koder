"""Registered questionnaire lifecycle, including non-TUI and legacy boundaries."""

import inspect
import json
from unittest.mock import Mock

import pytest

from koder_agent.tools import ask_user as module
from koder_agent.ui.interactions import InputPort, input_port_scope
from tests.ui.test_integration_fix_wave import QUESTION, registered_question


def arguments(questions=None):
    return json.dumps({"questions": json.dumps([QUESTION] if questions is None else questions)})


@pytest.mark.asyncio
async def test_registered_tool_is_async_and_has_no_headless_stdin_or_test_reader_fallback(
    monkeypatch,
):
    stdin = Mock(side_effect=AssertionError("headless stdin"))
    prompt = Mock(side_effect=AssertionError("headless prompt"))
    injected = Mock(return_value="1")
    monkeypatch.setattr("builtins.input", stdin)
    monkeypatch.setattr("prompt_toolkit.PromptSession", prompt)
    module._set_input_handler(injected)
    try:
        tool = registered_question()
        assert inspect.iscoroutinefunction(module._registered_questionnaire)
        assert set(tool.params_json_schema["properties"]) == {"questions"}
        result = json.loads(await tool.on_invoke_tool(None, arguments()))
        assert "error" in result and "answers" not in result
        stdin.assert_not_called()
        prompt.assert_not_called()
        injected.assert_not_called()
    finally:
        module._set_input_handler(None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "questions",
    [
        [],
        [None],
        [{}],
        [{"question": []}],
        [{**QUESTION, "options": None}],
        [{**QUESTION, "options": [None, {}]}],
    ],
)
async def test_malformed_questions_never_dispatch_input(questions):
    requests = []

    async def unexpected(request):
        requests.append(request)
        raise AssertionError("invalid questionnaire read")

    port = InputPort("s", "e", unexpected)
    try:
        with input_port_scope(port):
            result = json.loads(
                await registered_question().on_invoke_tool(None, arguments(questions))
            )
        assert "error" in result and "answers" not in result
        assert requests == []
    finally:
        await port.aclose()


@pytest.mark.asyncio
async def test_exhausted_invalid_answers_never_choose_the_first_option():
    requests = []

    async def invalid(request):
        requests.append(request)
        return "not a choice"

    port = InputPort("s", "e", invalid)
    try:
        with input_port_scope(port):
            result = json.loads(await registered_question().on_invoke_tool(None, arguments()))
        assert "error" in result and "answers" not in result
        assert len(requests) == 10
        assert len({request.request_id for request in requests}) == 10
        assert "Please enter" in requests[-1].context
        assert not port._dispatch_tasks and not port._lock.locked()
    finally:
        await port.aclose()


@pytest.mark.asyncio
async def test_questions_use_the_shared_option_list_with_digit_answers():
    from koder_agent.ui.panels.approvals import OptionPrompt

    requests = []

    async def second(request):
        requests.append(request)
        return request.label.choices[1].value

    port = InputPort("s", "e", second)
    try:
        with input_port_scope(port):
            result = json.loads(await registered_question().on_invoke_tool(None, arguments()))
        label = requests[0].label
        assert isinstance(label, OptionPrompt)
        assert label.question == QUESTION["question"]
        assert [choice.label for choice in label.choices] == [
            option["label"] for option in QUESTION["options"]
        ]
        assert [choice.value for choice in label.choices] == [
            str(i) for i in range(1, len(QUESTION["options"]) + 1)
        ]
        assert result["answers"] == {QUESTION["question"]: QUESTION["options"][1]["label"]}
    finally:
        await port.aclose()
