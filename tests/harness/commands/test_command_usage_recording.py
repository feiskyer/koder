"""Slash-command model calls record into the session that ran the command.

Design section 5.5: auxiliary calls outside an agent run still have an owner.
The command dispatch binds the scheduler's usage owner with the command's
operation kind; the real ``llm_completion`` observation runs unchanged and
only provider I/O below the private routing is synthetic.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import litellm
import pytest

from koder_agent.auth import oauth_routing
from koder_agent.core.usage_collector import (
    ADVISOR,
    AUXILIARY,
    COMPACTION,
    SESSION_NAME,
    SIDE_QUESTION,
    UsageOwner,
    current_usage_scope,
    usage_scope,
)
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.utils import client

MODEL = "openai/koder-command-fixture"
USAGE = {
    "prompt_tokens": 60,
    "completion_tokens": 9,
    "total_tokens": 69,
    "prompt_tokens_details": {"cached_tokens": 0},
}


class _Session:
    session_id = "command-session"
    summarization_threshold = None

    def __init__(self):
        # Enough turns that /compact summarizes some instead of keeping them all.
        self.items = [
            {"role": "user", "content": "Investigate the auth flow"},
            {"role": "assistant", "content": "The auth flow refreshes OAuth tokens."},
            {"role": "user", "content": "Where is the refresh scheduled?"},
            {"role": "assistant", "content": "A timer refreshes a minute before expiry."},
        ]

    async def get_items(self):
        return list(self.items)

    async def replace_items(self, items):
        self.items = list(items)

    async def set_title(self, title):
        self.title = title


class _Scheduler(SimpleNamespace):
    """The scheduler surface slash commands use, owning a real usage tracker."""

    def usage_scope(self, operation_kind, *, agent_run=False):
        owner = UsageOwner(tracker=self.usage_tracker, session_id=self.session.session_id)
        return usage_scope(owner, operation_kind, agent_run=agent_run)

    async def refresh_context_usage_from_session(self, _items):
        return 100


def _scheduler():
    return _Scheduler(session=_Session(), usage_tracker=UsageTracker(), usage_path=None)


@pytest.fixture
def provider(monkeypatch):
    """Resolve every auxiliary call to a synthetic route answering with ``USAGE``."""
    monkeypatch.setattr(
        client, "_resolve_completion_settings", lambda _model: (None, None, "openai", MODEL, False)
    )
    monkeypatch.setattr(client, "_setup_provider_env_vars", lambda *_args: None)
    monkeypatch.setattr(
        client, "_compute_effective_model", lambda *_a, **_k: (MODEL, False, "sk-synthetic")
    )
    monkeypatch.setattr(client, "get_configured_context_window", lambda *_a, **_k: 128_000)
    monkeypatch.setattr(client, "_resolve_base_url", lambda *_args: None)
    monkeypatch.setattr(
        client, "estimate_model_request_preflight", lambda **_kwargs: SimpleNamespace(fits=True)
    )
    calls = []

    async def acompletion(**kwargs):
        calls.append(kwargs)
        return litellm.ModelResponse(
            model=MODEL,
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "<summary>auth-notes</summary>"},
                }
            ],
            usage=dict(USAGE),
        )

    monkeypatch.setattr(oauth_routing, "acompletion", acompletion)
    return calls


@pytest.mark.parametrize(
    ("command", "operation_kind", "expected_output"),
    [
        ("/btw what was the auth note?", SIDE_QUESTION, "<summary>auth-notes</summary>"),
        ("/rename", SESSION_NAME, "Session renamed to: "),
        ("/compact", COMPACTION, "compacted, context size"),
        ("/advisor focus on auth", ADVISOR, "<summary>auth-notes</summary>"),
    ],
)
def test_command_model_calls_record_their_operation_for_the_session(
    provider, monkeypatch, tmp_path, command, operation_kind, expected_output
):
    monkeypatch.chdir(tmp_path)  # No git work: /advisor reviews the session alone.
    scheduler = _scheduler()
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    output = asyncio.run(handler.handle_slash_input(command, scheduler=scheduler))

    assert output.startswith(expected_output), output
    assert provider  # The command reached the provider.
    records = scheduler.usage_tracker.recent_requests()
    assert [record["operation_kind"] for record in records] == [operation_kind] * len(provider)
    for record in records:
        assert (record["owner_session_id"], record["transport_kind"]) == (
            "command-session",
            "litellm_chat",
        )
        # Whether the input split is complete is the route's contract (design
        # 5.3, tested with the collector); the provider's report is recorded.
        assert (record["input_total"], record["cache_read"], record["output_total"]) == (60, 0, 9)
    summary = scheduler.usage_tracker.summary()
    assert summary.operations[operation_kind].model_request_count == len(provider)


def test_commands_without_a_named_operation_record_as_auxiliary(monkeypatch):
    scheduler = _scheduler()
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    seen = []

    async def version(_scheduler, _args):
        scope = current_usage_scope()
        seen.append((scope.operation_kind, scope.owner.tracker, scope.run))
        return "ok"

    handler.commands["version"] = version

    assert asyncio.run(handler.handle_slash_input("/version", scheduler=scheduler)) == "ok"
    # Its own scope, outside any agent run, for this session's tracker.
    assert seen == [(AUXILIARY, scheduler.usage_tracker, None)]
    assert current_usage_scope() is None


def test_skill_commands_run_inside_the_session_usage_scope(monkeypatch):
    scheduler = _scheduler()
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    seen = []
    skill = SimpleNamespace(name="fixture-skill")

    async def execute_dynamic_skill(_skill, _scheduler, _args):
        # Forked skills start managed children, which need the session owner.
        scope = current_usage_scope()
        seen.append((scope.operation_kind, scope.owner.tracker))
        return "skill ran"

    monkeypatch.setattr(handler, "_user_visible_skills", lambda: {"fixture-skill": skill})
    monkeypatch.setattr(handler, "_execute_dynamic_skill", execute_dynamic_skill)

    output = asyncio.run(handler.handle_slash_input("/fixture-skill", scheduler=scheduler))

    assert output == "skill ran"
    assert seen == [(AUXILIARY, scheduler.usage_tracker)]


def test_commands_without_a_usage_owner_record_nothing(provider):
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    scheduler = SimpleNamespace(session=_Session())  # Owns no usage.

    output = asyncio.run(handler.handle_slash_input("/btw anything?", scheduler=scheduler))

    assert output == "<summary>auth-notes</summary>"
    assert len(provider) == 1
    assert current_usage_scope() is None
