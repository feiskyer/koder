"""Workspace token estimates never initialize a network-backed tokenizer."""

from types import SimpleNamespace

import pytest
import tiktoken
from tiktoken import registry

from koder_agent.harness.memory import budget
from koder_agent.harness.sandbox.control import workspace_authority_scope
from koder_agent.harness.sandbox.policy import SandboxPolicy


@pytest.fixture
def workspace():
    return SimpleNamespace(policy=SandboxPolicy.from_config({"enabled": True, "version": 1}))


def test_cold_workspace_uses_existing_byte_fallback_without_loading(workspace, monkeypatch):
    monkeypatch.setattr(registry, "ENCODINGS", {})
    calls = []

    def load(name):
        calls.append(name)
        raise OSError("synthetic unavailable vocabulary")

    monkeypatch.setattr(tiktoken, "get_encoding", load)
    with workspace_authority_scope(workspace):
        assert budget.estimate_text_tokens("ab你好") == len("ab你好".encode("utf-8"))
    assert calls == []


def test_workspace_reuses_initialized_encoding_without_entering_loader(workspace, monkeypatch):
    encoder = tiktoken.Encoding(
        name="synthetic-cache",
        pat_str="(?s).+",
        mergeable_ranks={**{bytes([number]): number for number in range(256)}, b"ab": 256},
        special_tokens={},
    )
    monkeypatch.setattr(registry, "ENCODINGS", {"cl100k_base": encoder})

    def unexpected_load(name):
        pytest.fail("Workspace budgeting entered the tokenizer loader")

    monkeypatch.setattr(tiktoken, "get_encoding", unexpected_load)
    with workspace_authority_scope(workspace):
        assert budget.estimate_text_tokens("ab") == 1


def test_unscoped_budget_keeps_original_tokenizer_loading(monkeypatch):
    calls = []

    def load(name):
        calls.append(name)
        return SimpleNamespace(encode=lambda text: [7])

    monkeypatch.setattr(tiktoken, "get_encoding", load)
    with workspace_authority_scope(None):
        assert budget.estimate_text_tokens("host text") == 1
    assert calls == ["cl100k_base"]
