import asyncio

import pytest

from koder_agent.auth.codex_prompts import CODEX_PROMPTS
from koder_agent.auth.constants import KODER_CODEX_INSTRUCTIONS
from koder_agent.auth.providers.chatgpt import ChatGPTOAuthLLM


def test_chatgpt_request_preserves_max_reasoning_effort():
    llm = ChatGPTOAuthLLM()

    body = asyncio.run(
        llm._build_request_body(
            "gpt-5.1-codex-mini",
            [],
            reasoning={"effort": "max"},
        )
    )

    assert body["reasoning"]["effort"] == "max"


class _FakeResponse:
    def __init__(self, status: int, text: str = ""):
        self.status = status
        self.ok = status < 400
        self._text = text

    async def text(self) -> str:
        return self._text

    def release(self) -> None:
        pass


class _FakeSession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.sent_instructions = []

    async def post(self, url, json, headers):
        self.sent_instructions.append(json["instructions"])
        return self._responses.pop(0)


def _codex_body(llm):
    return asyncio.run(llm._build_request_body("gpt-5.1-codex", []))


def test_chatgpt_request_uses_koder_base_instructions():
    body = _codex_body(ChatGPTOAuthLLM())

    assert body["instructions"] == KODER_CODEX_INSTRUCTIONS


def test_chatgpt_falls_back_to_codex_prompt_when_instructions_rejected():
    llm = ChatGPTOAuthLLM()
    body = _codex_body(llm)
    session = _FakeSession([_FakeResponse(400, "Instructions are not valid"), _FakeResponse(200)])

    response = asyncio.run(llm._post_codex(session, body, {}))

    assert response.ok
    assert session.sent_instructions == [KODER_CODEX_INSTRUCTIONS, CODEX_PROMPTS["codex"]]
    assert _codex_body(llm)["instructions"] == CODEX_PROMPTS["codex"]


def test_chatgpt_does_not_retry_unrelated_errors():
    llm = ChatGPTOAuthLLM()
    body = _codex_body(llm)
    session = _FakeSession([_FakeResponse(400, "Unsupported parameter: temperature")])

    with pytest.raises(ValueError, match="ChatGPT OAuth API error \\(400\\)"):
        asyncio.run(llm._post_codex(session, body, {}))
    assert session.sent_instructions == [KODER_CODEX_INSTRUCTIONS]
