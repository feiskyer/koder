"""Keep tool call IDs unique across a session.

openai-agents deduplicates model input by ``call_id``. Some OpenAI-compatible
servers reuse IDs such as ``call_0`` in every response, so a later call would
silently merge with an earlier one and corrupt the conversation. Model output
passes through here before the SDK stores it: a call whose ID already appears
in the session (or earlier in the same response) gets a unique replacement,
applied consistently to every event and item that carries it.
"""

from __future__ import annotations

from typing import Any, Hashable

_CALL_ITEM_TYPES = {"function_call", "function_call_output"}


def seen_call_ids(model_input: Any) -> set[str]:
    """Return the call IDs already present in the model input."""
    if not isinstance(model_input, list):
        return set()
    seen: set[str] = set()
    for item in model_input:
        if isinstance(item, dict):
            item_type, call_id = item.get("type"), item.get("call_id")
        else:
            item_type, call_id = getattr(item, "type", None), getattr(item, "call_id", None)
        if item_type in _CALL_ITEM_TYPES and isinstance(call_id, str):
            seen.add(call_id)
    return seen


class CallIdDisambiguator:
    """Rename reused call IDs within one model response."""

    def __init__(self, seen: set[str]) -> None:
        self._taken = set(seen)
        self._by_key: dict[Hashable, str] = {}

    def rewrite_item(self, item: Any, *, key: Hashable) -> Any:
        """Return ``item`` with a unique ``call_id`` for this logical call."""
        if getattr(item, "type", None) != "function_call":
            return item
        call_id = getattr(item, "call_id", None)
        if not isinstance(call_id, str):
            return item
        replacement = self._by_key.get(key)
        if replacement is None:
            replacement = self._assign(call_id)
            self._by_key[key] = replacement
        if replacement == call_id:
            return item
        return item.model_copy(update={"call_id": replacement})

    def rewrite_output(self, output: list[Any]) -> list[Any]:
        return [self.rewrite_item(item, key=index) for index, item in enumerate(output)]

    def rewrite_event(self, event: Any) -> Any:
        event_type = getattr(event, "type", None)
        if event_type in {"response.output_item.added", "response.output_item.done"}:
            item = self.rewrite_item(event.item, key=event.output_index)
            return event if item is event.item else event.model_copy(update={"item": item})
        if event_type in {"response.completed", "response.incomplete"}:
            response = getattr(event, "response", None)
            output = getattr(response, "output", None)
            if not output:
                return event
            new_output = self.rewrite_output(list(output))
            if all(new is old for new, old in zip(new_output, output)):
                return event
            new_response = response.model_copy(update={"output": new_output})
            return event.model_copy(update={"response": new_response})
        return event

    def _assign(self, call_id: str) -> str:
        if call_id not in self._taken:
            self._taken.add(call_id)
            return call_id
        suffix = 2
        while f"{call_id}_{suffix}" in self._taken:
            suffix += 1
        replacement = f"{call_id}_{suffix}"
        self._taken.add(replacement)
        return replacement
