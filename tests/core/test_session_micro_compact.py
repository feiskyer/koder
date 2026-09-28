"""Integration tests: EnhancedSQLiteSession.add_items runs micro-compaction.

These verify the wiring point described in the scheduler NOTE: tool outputs are
persisted through ``add_items``, so that override is where oversized single tool
results get truncated before hitting disk (and being re-read into future turns).

Storage truncates only where the configured route does not cache its session
history (prompt cache design 7.2.2), so every test here pins such a route;
tests/harness/memory/test_hybrid_truncation.py covers the caching routes.
"""

import os
from contextlib import ExitStack, closing

import pytest

import koder_agent.config.manager as config_manager
from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness.memory.micro_compact import (
    DEFAULT_MAX_RESULT_CHARS,
    ENABLED_ENV,
    TRUNCATION_MARKER,
)


@pytest.fixture(autouse=True)
def non_caching_route(monkeypatch, tmp_path):
    """An undeclared loopback endpoint: history caching is not effective."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(config_manager, "_config_manager", None)
    monkeypatch.setenv("KODER_MODEL", "openai/koder-micro-fixture")
    monkeypatch.setenv("KODER_BASE_URL", "http://127.0.0.1:9/v1")
    for name in ("KODER_PROMPT_CACHE_MODE", "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "micro.db")


@pytest.fixture
def session_factory(db_path):
    """Own each test's sessions, including when an assertion fails."""
    with ExitStack() as resources:

        def create_session(session_id):
            return resources.enter_context(
                closing(EnhancedSQLiteSession(session_id, db_path=db_path))
            )

        yield create_session


@pytest.mark.asyncio
async def test_large_function_call_output_persisted_truncated(session_factory, monkeypatch):
    """A 100k-char function_call_output persists a truncated version + marker."""
    monkeypatch.delenv(ENABLED_ENV, raising=False)
    monkeypatch.delenv("KODER_MICRO_COMPACT_MAX_CHARS", raising=False)

    session = session_factory("s-large-fco")
    big = "Z" * 100_000
    items = [
        {"type": "function_call", "call_id": "call_1", "name": "grep", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": big},
    ]
    await session.add_items(items)

    stored = await session.get_items()
    assert len(stored) == 2  # item count preserved

    fco = next(i for i in stored if i.get("type") == "function_call_output")
    assert fco["call_id"] == "call_1"  # call_id preserved
    assert len(fco["output"]) < len(big)
    assert len(fco["output"]) <= DEFAULT_MAX_RESULT_CHARS + 200
    assert "output truncated" in fco["output"]
    # Head content is preserved.
    assert fco["output"].startswith("Z")

    # The paired function_call is untouched.
    fc = next(i for i in stored if i.get("type") == "function_call")
    assert fc["call_id"] == "call_1"


@pytest.mark.asyncio
async def test_large_tool_role_content_persisted_truncated(session_factory):
    """A large role=='tool' content is truncated on persist."""
    session = session_factory("s-large-tool")
    big = "Q" * 100_000
    items = [
        {"role": "user", "content": "run it"},
        {"role": "tool", "content": big, "tool_call_id": "tc9"},
    ]
    await session.add_items(items)

    stored = await session.get_items()
    assert len(stored) == 2
    tool_item = next(i for i in stored if i.get("role") == "tool")
    assert tool_item["tool_call_id"] == "tc9"
    assert len(tool_item["content"]) < len(big)
    assert "output truncated" in tool_item["content"]


@pytest.mark.asyncio
async def test_small_output_untouched(session_factory):
    """Small outputs are persisted verbatim (no marker, normal operation)."""
    session = session_factory("s-small")
    items = [
        {"type": "function_call", "call_id": "c", "name": "ls", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c", "output": "small result"},
        {"role": "tool", "content": "also small", "tool_call_id": "t"},
    ]
    await session.add_items(items)

    stored = await session.get_items()
    assert len(stored) == 3
    fco = next(i for i in stored if i.get("type") == "function_call_output")
    assert fco["output"] == "small result"
    assert "truncated" not in fco["output"]
    tool_item = next(i for i in stored if i.get("role") == "tool")
    assert tool_item["content"] == "also small"


@pytest.mark.asyncio
async def test_call_ids_and_count_preserved_multi(session_factory):
    """Item count and all call ids survive a mixed batch."""
    session = session_factory("s-multi")
    items = [
        {"role": "user", "content": "go"},
        {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": "A" * 60_000},
        {"type": "function_call", "call_id": "b", "name": "g", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "b", "output": "ok"},
    ]
    await session.add_items(items)

    stored = await session.get_items()
    assert len(stored) == 5

    call_ids = [i.get("call_id") for i in stored if i.get("call_id")]
    # 2 function_call + 2 function_call_output, ids a,a,b,b
    assert sorted(call_ids) == ["a", "a", "b", "b"]

    outputs = {i["call_id"]: i["output"] for i in stored if i.get("type") == "function_call_output"}
    assert "output truncated" in outputs["a"]
    assert outputs["b"] == "ok"


@pytest.mark.asyncio
async def test_disabled_via_env_persists_full_output(session_factory, monkeypatch):
    """When KODER_MICRO_COMPACT is off, large outputs persist untruncated."""
    monkeypatch.setenv(ENABLED_ENV, "0")

    session = session_factory("s-disabled")
    big = "W" * 60_000
    items = [
        {"type": "function_call_output", "call_id": "c", "output": big},
    ]
    await session.add_items(items)

    stored = await session.get_items()
    fco = next(i for i in stored if i.get("type") == "function_call_output")
    assert fco["output"] == big  # untouched
    assert "truncated" not in fco["output"]


@pytest.mark.asyncio
async def test_custom_threshold_via_env(session_factory, monkeypatch):
    """KODER_MICRO_COMPACT_MAX_CHARS controls the truncation threshold."""
    monkeypatch.setenv("KODER_MICRO_COMPACT_MAX_CHARS", "1000")

    session = session_factory("s-threshold")
    output = "M" * 5000  # under default (20k) but over custom 1000
    items = [
        {"type": "function_call_output", "call_id": "c", "output": output},
    ]
    await session.add_items(items)

    stored = await session.get_items()
    fco = next(i for i in stored if i.get("type") == "function_call_output")
    assert "output truncated" in fco["output"]
    # Head kept ~1000 chars + marker.
    assert len(fco["output"]) < 1300


@pytest.mark.asyncio
async def test_rewriting_stored_truncated_items_keeps_their_bytes(
    session_factory, monkeypatch, tmp_path
):
    """Fork/teammate seeds re-write stored items; truncation must not run twice."""
    monkeypatch.delenv(ENABLED_ENV, raising=False)
    monkeypatch.delenv("KODER_MICRO_COMPACT_MAX_CHARS", raising=False)
    parent = session_factory("s-parent")
    await parent.add_items(
        [
            {"type": "function_call", "call_id": "a", "name": "grep", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a", "output": "A" * 30_000},
            {"role": "tool", "content": "T" * 30_000, "tool_call_id": "t"},
        ]
    )
    stored = await parent.get_items()
    marker = TRUNCATION_MARKER.format(original=30_000, truncated=DEFAULT_MAX_RESULT_CHARS)
    assert stored[1]["output"].endswith(marker)
    assert stored[2]["content"].endswith(marker)

    child = session_factory("s-child")
    seen = tmp_path / "seen.txt"
    seen.write_text("read before the seed\n", encoding="utf-8")
    child.file_read_state.record_read(str(seen))
    await child.add_items(stored)

    assert await child.get_items() == stored
    # Nothing was re-truncated, so the child's read evidence stays valid.
    assert child.file_read_state.has_been_read(str(seen))


@pytest.mark.asyncio
async def test_empty_items_noop(session_factory):
    """Empty add_items call is a safe no-op."""
    session = session_factory("s-empty")
    await session.add_items([])
    stored = await session.get_items()
    assert stored == []


@pytest.mark.asyncio
async def test_original_items_not_mutated(session_factory):
    """add_items must not mutate the caller's list/dicts in place."""
    session = session_factory("s-nomutate")
    big = "X" * 60_000
    original = {"type": "function_call_output", "call_id": "c", "output": big}
    items = [original]
    await session.add_items(items)
    assert original["output"] == big  # caller's dict unchanged


@pytest.mark.asyncio
async def test_replace_items_atomically_replaces_instead_of_appending(session_factory):
    session = session_factory("s-replace")
    originals = [
        {"role": "user", "content": "ORIGINAL_A"},
        {"role": "assistant", "content": "ORIGINAL_B"},
    ]
    replacement = [{"role": "assistant", "content": "COMPACTED"}]
    await session.add_items(originals)

    await session.replace_items(replacement)

    assert await session.get_items() == replacement


@pytest.mark.asyncio
async def test_replace_items_rolls_back_partial_transaction(session_factory, monkeypatch):
    session = session_factory("s-replace-fail")
    originals = [
        {"role": "user", "content": "ORIGINAL_A"},
        {"role": "assistant", "content": "ORIGINAL_B"},
    ]
    await session.add_items(originals)
    original_insert = session._insert_items

    def partial_insert_then_fail(conn, _items):
        original_insert(conn, [{"role": "assistant", "content": "PARTIAL_COMPACTED"}])
        raise RuntimeError("simulated transaction failure")

    monkeypatch.setattr(session, "_insert_items", partial_insert_then_fail)

    with pytest.raises(RuntimeError, match="simulated transaction failure"):
        await session.replace_items([{"role": "assistant", "content": "COMPACTED"}])

    assert await session.get_items() == originals


def test_env_default_when_unset(monkeypatch):
    """Sanity: with no env override the threshold is the documented default."""
    monkeypatch.delenv("KODER_MICRO_COMPACT_MAX_CHARS", raising=False)
    assert os.environ.get("KODER_MICRO_COMPACT_MAX_CHARS") is None
    from koder_agent.harness.memory.micro_compact import MicroCompactConfig

    assert MicroCompactConfig.from_env().max_result_chars == DEFAULT_MAX_RESULT_CHARS
