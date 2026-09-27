"""AskUserQuestion tool — asynchronous, owner-bound numbered-option prompts."""

from __future__ import annotations

import json
from contextvars import ContextVar
from typing import Callable

from koder_agent.ui.interactions import get_input_port
from koder_agent.ui.panels.approvals import choice_prompt

from .compat import function_tool

_input_handler: ContextVar[Callable[[str], str] | None] = ContextVar(
    "questionnaire_test_reader", default=None
)


def _set_input_handler(handler: Callable[[str], str] | None) -> None:
    """Compatibility for direct helper tests, never used by the registered tool."""
    _input_handler.set(handler)


_MAX_QUESTIONS = 4
_MIN_OPTIONS = 2
_MAX_OPTIONS = 4


def _validate_questions(questions: list[dict]) -> str | None:
    if len(questions) < 1:
        return "At least 1 question required"
    if len(questions) > _MAX_QUESTIONS:
        return f"At most {_MAX_QUESTIONS} questions allowed, got {len(questions)}"
    seen_q: set[str] = set()
    for i, q in enumerate(questions):
        if not isinstance(q, dict):
            return f"Question {i + 1} must be an object"
        text = q.get("question", "")
        if not isinstance(text, str) or not text.strip():
            return f"Question {i + 1} is missing 'question' text"
        if text in seen_q:
            return f"Duplicate question text: {text}"
        seen_q.add(text)
        options = q.get("options", [])
        if not isinstance(options, list):
            return f"Question '{text}': options must be an array"
        if len(options) < _MIN_OPTIONS:
            return (
                f"Question '{text}': at least {_MIN_OPTIONS} options required, got {len(options)}"
            )
        if len(options) > _MAX_OPTIONS:
            return f"Question '{text}': at most {_MAX_OPTIONS} options allowed, got {len(options)}"
        seen_labels: set[str] = set()
        for opt in options:
            if not isinstance(opt, dict):
                return f"Question '{text}': each option must be an object"
            label = opt.get("label", "")
            if not isinstance(label, str) or not label.strip():
                return f"Question '{text}': each option requires a label"
            if label in seen_labels:
                return f"Question '{text}': duplicate option label '{label}'"
            seen_labels.add(label)
    return None


async def _ask_one_question(q: dict, read: Callable, *, index: int, count: int) -> str:
    options = q["options"]
    header = q.get("header", "")
    lines = [f"Question {index} of {count} · Ctrl+O request details"]
    if header:
        lines.append(f"[{header}]")
    lines.extend((q["question"], ""))
    for i, opt in enumerate(options, 1):
        desc = opt.get("description", "")
        lines.append(f"  {i}. {opt['label']}")
        if desc:
            lines.append(f"     {desc}")

    context = "\n".join(lines)
    # The next renderer shows the same option list as approvals (§11.3); the
    # answers stay the digits parsed below, so plain readers are unchanged.
    label = choice_prompt(
        f"Select (1-{len(options)}): ",
        question=q["question"],
        choices=[(opt["label"], str(i)) for i, opt in enumerate(options, 1)],
    )
    feedback = ""
    for _ in range(10):
        raw = (
            await read(
                label,
                context=f"{feedback}\n{context}" if feedback else context,
            )
        ).strip()
        try:
            choice = int(raw)
            if 1 <= choice <= len(options):
                return options[choice - 1]["label"]
        except (ValueError, IndexError):
            pass
        feedback = f"Please enter a number between 1 and {len(options)}."
    raise EOFError("No valid answer supplied; questionnaire cancelled")


async def ask_user_question(questions: str) -> str:
    """Ask multiple-choice questions to gather requirements or clarify ambiguity.

    Args:
        questions: JSON array of question objects. Each has: question (str),
            header (str), options (array of {label, description}).
            Min 1, max 4 questions. Each question needs 2-4 options.
    """
    return await _questionnaire(questions, test_reader=_input_handler.get())


async def _questionnaire(questions: str, *, test_reader: Callable | None = None) -> str:
    # Capture the production owner before any suspension. A retired port is
    # not absence of a binding and must never fall back to another reader.
    port = get_input_port()
    try:
        parsed = json.loads(questions)
    except (json.JSONDecodeError, TypeError):
        return json.dumps({"error": "Invalid JSON in questions parameter"})

    if not isinstance(parsed, list):
        return json.dumps({"error": "questions must be a JSON array"})

    error = _validate_questions(parsed)
    if error:
        return json.dumps({"error": error})

    async def collect(read: Callable) -> dict[str, str]:
        answers: dict[str, str] = {}
        for index, q in enumerate(parsed, 1):
            answers[q["question"]] = await _ask_one_question(
                q, read, index=index, count=len(parsed)
            )
        return answers

    try:
        if port is not None:
            async with port.session("questionnaire") as lease:
                answers = await collect(lease.read)
        elif test_reader is not None:
            # This explicit injection exists only for direct helper tests. It
            # has no stdin fallback and cannot affect an SDK tool invocation.
            async def read(label: str, *, context: str) -> str:
                return test_reader(f"{context}\n{label}")

            answers = await collect(read)
        else:
            return json.dumps({"error": "Questionnaire input is unavailable in this context"})
    except (EOFError, KeyboardInterrupt):
        return json.dumps({"error": "Questionnaire cancelled; no answers submitted"})
    return json.dumps({"questions": parsed, "answers": answers})


async def _registered_questionnaire(questions: str) -> str:
    return await _questionnaire(questions)


_registered_questionnaire.__doc__ = ask_user_question.__doc__
ask_user_question_tool = function_tool(_registered_questionnaire, name_override="ask_user_question")
