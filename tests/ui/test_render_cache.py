"""Cache ownership and both-budget eviction, independent of any UI host."""

from __future__ import annotations

import pytest

from koder_agent.ui.render_cache import RenderCache


def test_empty_cache_and_missing_operations():
    cache = RenderCache()
    assert cache.entry_count == cache.byte_size == 0
    assert cache.get(("missing", 0, 80, True)) is None
    assert cache.discard("missing") is None
    assert cache.clear() is None
    assert cache.entry_count == cache.byte_size == 0


def test_put_and_get_are_independent_snapshots_even_for_mutable_input_pairs():
    cache = RenderCache()
    fragments = [["bold", "Hello"], ["fg:ansiblue", "中文 🧪"]]
    assert cache.put("key", fragments) is None
    size = cache.byte_size
    fragments[0][1] = "changed"
    fragments.append(["", "new"])
    first = cache.get("key")
    assert first == [("bold", "Hello"), ("fg:ansiblue", "中文 🧪")]
    first[0] = ("", "changed on retrieval")
    first.clear()
    assert cache.get("key") == [("bold", "Hello"), ("fg:ansiblue", "中文 🧪")]
    assert cache.byte_size == size
    assert cache.entry_count == 1


def test_cache_keys_preserve_caller_identity_revision_width_and_capabilities():
    cache = RenderCache()
    keys = [
        ("section-a", 0, 80, True),
        ("section-b", 0, 80, True),
        ("section-a", 1, 80, True),
        ("section-a", 0, 81, True),
        ("section-a", 0, 80, False),
    ]
    for index, key in enumerate(keys):
        cache.put(key, [("", str(index))])
    assert cache.entry_count == len(keys)
    for index, key in enumerate(keys):
        assert cache.get(key) == [("", str(index))]


def test_lru_entry_budget_includes_get_promotion():
    cache = RenderCache(max_entries=2)
    cache.put("a", [("", "A")])
    cache.put("b", [("", "B")])
    assert cache.get("a") == [("", "A")]
    cache.put("c", [("", "C")])
    assert cache.entry_count == 2
    assert cache.get("b") is None
    assert cache.get("a") == [("", "A")]
    assert cache.get("c") == [("", "C")]


def test_put_replaces_and_promotes_without_double_accounting():
    cache = RenderCache(max_entries=2)
    cache.put("a", [("", "old")])
    cache.put("b", [("", "other")])
    cache.put("a", [("", "new and longer")])
    reference = RenderCache()
    reference.put("b", [("", "other")])
    reference.put("a", [("", "new and longer")])
    assert cache.byte_size == reference.byte_size
    cache.put("c", [("", "third")])
    assert cache.get("b") is None
    assert cache.get("a") == [("", "new and longer")]


def test_byte_budget_evicts_lru_independently_of_entry_budget():
    probe = RenderCache()
    probe.put("a", [("bold", "payload")])
    one_size = probe.byte_size
    cache = RenderCache(max_entries=100, max_bytes=2 * one_size)
    for key in ("a", "b"):
        cache.put(key, [("bold", "payload")])
    assert cache.entry_count == 2
    cache.get("a")
    cache.put("c", [("bold", "payload")])
    assert cache.entry_count == 2
    assert cache.byte_size <= 2 * one_size
    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None


def test_oversized_entry_bypasses_without_evicting_other_entries():
    cache = RenderCache(max_bytes=2048)
    cache.put("keep", [("", "small")])
    size = cache.byte_size
    cache.put("large", [("", "x" * 4096)])
    assert cache.get("large") is None
    assert cache.get("keep") == [("", "small")]
    assert cache.entry_count == 1
    assert cache.byte_size == size


def test_oversized_replacement_discards_old_value_instead_of_serving_it():
    cache = RenderCache(max_bytes=2048)
    cache.put("key", [("", "old")])
    cache.put("key", [("", "x" * 4096)])
    assert cache.get("key") is None
    assert cache.entry_count == cache.byte_size == 0


def test_accounting_includes_styles_unicode_and_empty_fragment_overhead():
    cache = RenderCache(max_bytes=2048)
    cache.put("styles", [("x" * 4096, "")])
    cache.put("unicode", [("", "🧪" * 2048)])
    cache.put("empty-pairs", [("", "")] * 4096)
    assert cache.entry_count == cache.byte_size == 0
    cache.put("empty", [])
    assert cache.entry_count == 1
    assert cache.byte_size > 0
    assert cache.get("empty") == []


def test_large_builtin_keys_are_accounted_for():
    cache = RenderCache(max_bytes=2048)
    cache.put(("x" * 4096, 0, 80, True), [("", "small")])
    assert cache.entry_count == cache.byte_size == 0


def test_discard_and_clear_reset_accounting():
    cache = RenderCache()
    cache.put("a", [("", "A")])
    first_size = cache.byte_size
    cache.put("b", [("", "B")])
    assert cache.byte_size > first_size
    cache.discard("b")
    assert cache.entry_count == 1
    assert cache.byte_size == first_size
    cache.discard("b")
    cache.clear()
    assert cache.entry_count == cache.byte_size == 0
    cache.clear()
    cache.put("c", [("", "C")])
    assert cache.entry_count == 1


@pytest.mark.parametrize("budget", [{"max_entries": 0}, {"max_bytes": 0}])
def test_zero_budget_disables_caching(budget):
    cache = RenderCache(**budget)
    cache.put("key", [("", "value")])
    cache.put("empty", [])
    assert cache.get("key") is None
    assert cache.get("empty") is None
    assert cache.entry_count == cache.byte_size == 0


@pytest.mark.parametrize("name", ["max_entries", "max_bytes"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "1", None])
def test_invalid_budgets_are_rejected(name, value):
    with pytest.raises((TypeError, ValueError)):
        RenderCache(**{name: value})


@pytest.mark.parametrize("operation", ["get", "put", "discard"])
def test_unhashable_key_is_rejected(operation):
    cache = RenderCache()
    with pytest.raises(TypeError):
        if operation == "put":
            cache.put([], [("", "value")])
        else:
            getattr(cache, operation)([])
    assert cache.entry_count == cache.byte_size == 0


@pytest.mark.parametrize(
    "fragments",
    [
        None,
        ["not a pair"],
        [("", "text", object())],
        [(object(), "text")],
        [("", object())],
        [(1, 2)],
    ],
)
def test_invalid_fragment_values_do_not_destroy_existing_entry(fragments):
    cache = RenderCache()
    cache.put("key", [("", "old")])
    size = cache.byte_size
    with pytest.raises((TypeError, ValueError)):
        cache.put("key", fragments)
    assert cache.get("key") == [("", "old")]
    assert cache.byte_size == size


def test_both_budgets_hold_over_a_long_progression():
    cache = RenderCache(max_entries=7, max_bytes=4096)
    for number in range(500):
        fragments = [("bold", str(number)), ("", "中文 🧪" * (number % 50))]
        key = ("section", number, 80, True)
        cache.put(key, fragments)
        assert cache.entry_count <= 7
        assert cache.byte_size <= 4096
        assert cache.byte_size >= 0
        if number % 3 == 0:
            cache.discard(key)
    cache.clear()
    assert cache.entry_count == cache.byte_size == 0
