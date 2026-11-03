"""Deterministic transcript compaction helpers."""

from __future__ import annotations

import json
import logging
import re
from collections import OrderedDict
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

from koder_agent.harness.prompt_context import (
    PROJECT_CONTEXT,
    LayoutBlock,
    PromptLayout,
    content_digest,
    first_user_index,
    item_digest,
)
from koder_agent.utils.client import llm_completion

from .budget import ContextPreflightError, estimate_messages_tokens

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompactionResult:
    """Result of transcript compaction.

    ``pinned_context`` is the new first user item of a session with a confirmed
    first-turn layout: its project Context block, verbatim and still a user
    message (design 7.2). It is never summarized and precedes the summary.
    """

    summary: str | None
    kept_messages: list[dict]
    token_count: int
    original_count: int
    pinned_context: dict | None = None


class CompactionRefusedError(ValueError):
    """What compaction must keep verbatim does not fit its budget; history stays unchanged."""


class InvalidSummaryError(ValueError):
    """A summarizer answer that must not replace the summarized history."""


class SideJobUnavailableError(Exception):
    """The same-prefix summary does not apply; ``reason`` is a local diagnostic."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class SideJobReply:
    """A same-prefix side job's answer.

    ``complete`` is False when the output stopped early, at its output cap or
    as an incomplete response. ``tool_calls`` counts the tool calls the model
    asked for; a side job never runs them.
    """

    text: str
    complete: bool = True
    tool_calls: int = 0


class CompactionSideJob(Protocol):
    """The scheduler's same-prefix side-job executor for one session (design 7.2.1).

    ``serves_compaction_model`` says whether the configured compaction model is
    the session's main model. ``run`` sends ``instruction`` after the session's
    history with at most ``max_tokens`` of output, or raises
    :class:`SideJobUnavailableError` when the request cannot share the main prefix,
    including when it does not fit the main model's window. A cold main-session
    cache also raises it unless ``allow_cold``: without a cache read the request
    costs more than the flat summary, so it is sent only when that cannot fit.
    """

    @property
    def serves_compaction_model(self) -> bool: ...

    async def run(
        self, instruction: str, *, max_tokens: int, allow_cold: bool = False
    ) -> SideJobReply: ...


# Output cap of a same-prefix summary (design 7.2.1 point 6): the summary itself
# plus a reasoning allowance above the largest thinking budget Koder configures
# (auth.constants.CLAUDE_THINKING_BUDGETS), so reasoning cannot crowd it out.
SUMMARY_OUTPUT_TOKENS = 8_192
SUMMARY_REASONING_TOKENS = 32_768
SUMMARY_MAX_TOKENS = SUMMARY_OUTPUT_TOKENS + SUMMARY_REASONING_TOKENS


_EASY_MESSAGE_ROLES = {"user", "assistant", "system", "developer"}
_TYPED_MESSAGE_ROLES = {"user", "assistant", "system", "developer"}
_COMPACTED_PREFIX = "[Conversation compacted]"
_POST_COMPACT_ATTACHMENT_PREFIX = "[Post-compact file restoration]"


def is_replayable_session_item(item: Any) -> bool:
    """Return whether a session item can be replayed by the SDK."""
    if not isinstance(item, dict):
        return False

    role = item.get("role")
    item_type = item.get("type")

    if set(item.keys()) == {"role", "content"}:
        return role in _EASY_MESSAGE_ROLES

    if item_type == "message":
        return role in _TYPED_MESSAGE_ROLES and "content" in item
    if item_type == "function_call":
        return all(key in item for key in ("call_id", "name", "arguments"))
    if item_type == "function_call_output":
        return all(key in item for key in ("call_id", "output"))
    if item_type == "file_search_call":
        return "id" in item
    if item_type == "reasoning":
        return True
    if item_type == "compaction":
        return isinstance(item.get("encrypted_content"), str) and bool(item["encrypted_content"])

    return False


def replayable_session_items(items: list[Any]) -> list[dict]:
    """Filter session history down to valid SDK input items.

    Guarantees pair-consistency: a ``function_call`` is only kept if its
    matching ``function_call_output`` (same ``call_id``) also passes the
    replayability filter, and vice versa. Orphaned halves trigger HTTP 400
    from providers.
    """
    candidates = [item for item in items if is_replayable_session_item(item)]
    call_ids_with_call = {
        item.get("call_id")
        for item in candidates
        if item.get("type") == "function_call" and item.get("call_id")
    }
    call_ids_with_output = {
        item.get("call_id")
        for item in candidates
        if item.get("type") == "function_call_output" and item.get("call_id")
    }
    paired_ids = call_ids_with_call & call_ids_with_output
    return [
        item
        for item in candidates
        if item.get("type") not in ("function_call", "function_call_output")
        or item.get("call_id") in paired_ids
    ]


def is_compactable_session_item(item: Any) -> bool:
    """Return whether a session item can be summarized during compaction."""
    if not isinstance(item, dict) or _is_post_compact_attachment(item):
        return False
    if item.get("type") == "compaction":
        # Manual summaries read the retained source transcript. Opaque provider
        # state is replayable to Responses, but is not text evidence to summarize.
        return False
    if is_replayable_session_item(item):
        return True

    role = item.get("role")
    if role in _EASY_MESSAGE_ROLES and "content" in item:
        return True
    if role == "tool" and ("content" in item or "tool_call_id" in item):
        return True
    return False


def compactable_session_items(items: list[Any]) -> list[dict]:
    """Filter session history down to valid source items for compaction."""
    return [item for item in items if is_compactable_session_item(item)]


def _is_post_compact_attachment(item: dict) -> bool:
    if item.get("role") != "system":
        return False
    content = item.get("content")
    return isinstance(content, str) and content.startswith(_POST_COMPACT_ATTACHMENT_PREFIX)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict):
                block_type = block.get("type")
                if block_type in {"text", "input_text", "output_text"}:
                    text_parts.append(str(block.get("text", "")))
                elif block_type in {"image_url", "input_image"}:
                    text_parts.append("[image]")
                elif block_type == "refusal":
                    text_parts.append(str(block.get("refusal", "")))
        return " ".join(part for part in text_parts if part).strip()
    return str(content) if content is not None else ""


def _plain_context_message_from_item(item: dict) -> dict | None:
    role = item.get("role")
    item_type = item.get("type")

    if item_type == "message":
        if role not in _TYPED_MESSAGE_ROLES:
            return None
        content = _content_to_text(item.get("content", ""))
    elif role in _EASY_MESSAGE_ROLES:
        content = _content_to_text(item.get("content", ""))
    else:
        return None

    if role == "system" and content.startswith(_POST_COMPACT_ATTACHMENT_PREFIX):
        return None
    if not content.strip():
        return None
    return {"role": role, "content": content}


def _recent_plain_context_items(
    messages: list[dict],
    max_messages: int | None,
) -> list[tuple[int, dict]]:
    plain_items = [
        (index, plain)
        for index, message in enumerate(messages)
        if (plain := _plain_context_message_from_item(message)) is not None
    ]
    if max_messages is None:
        return plain_items
    return plain_items[-max_messages:]


def _is_already_compacted_context(messages: list[dict], keep_recent: int) -> bool:
    if not messages:
        return False
    # A previously-compacted context may carry a trailing run of preserved
    # tool pairs. Recognize its conversational head independently of preserved
    # system/developer instructions; those do not consume keep_recent slots.
    tail = _trailing_replayable_tool_items(messages)
    head = messages[: len(messages) - len(tail)] if tail else messages
    conversation = [item for item in head if item.get("role") not in {"system", "developer"}]
    plain_items = _recent_plain_context_items(conversation, None)
    if not plain_items or len(plain_items) != len(conversation):
        return False
    first = plain_items[0][1]
    return first["content"].startswith(_COMPACTED_PREFIX) and len(plain_items) <= keep_recent + 1


def _already_compacted_kept_messages(messages: list[dict]) -> list[dict]:
    """Preserve original item shapes when the history needs no compaction.

    The textual projection is only for recognizing the context, not for
    replacing it: normalization here would erase images and typed-message
    fields while reporting a no-op.
    """
    return list(messages)


def _summary_message(summary: str) -> dict:
    return {"role": "user", "content": f"{_COMPACTED_PREFIX}\n\n{summary}"}


def build_compacted_session_items(result: CompactionResult) -> list[dict]:
    """Compose persisted history: instructions, the pinned Context, the summary, the rest."""
    instructions = [
        item for item in result.kept_messages if item.get("role") in {"system", "developer"}
    ]
    remainder = [
        item for item in result.kept_messages if item.get("role") not in {"system", "developer"}
    ]
    pinned = [result.pinned_context] if result.pinned_context is not None else []
    summary_items = [_summary_message(result.summary)] if result.summary else []
    return [*instructions, *pinned, *summary_items, *remainder]


def compacted_head_count(result: CompactionResult) -> int:
    """Items that precede the kept conversation: instructions, the pinned Context, the summary."""
    instructions = sum(item.get("role") in {"system", "developer"} for item in result.kept_messages)
    return instructions + (result.pinned_context is not None) + bool(result.summary)


def compacted_prompt_layout(result: CompactionResult) -> PromptLayout | None:
    """The first-turn layout of the compacted history: its pinned Context item, if any.

    Write it in the same exact replacement as the history (design 3.4); without
    one, the replacement drops a layout that no longer describes the first item.
    """
    item = result.pinned_context
    if item is None:
        return None
    return PromptLayout(
        first_user_digest=item_digest(item),
        blocks=tuple(
            LayoutBlock(index, PROJECT_CONTEXT, content_digest(block))
            for index, block in enumerate(item["content"])
        ),
    )


def _split_pinned_context(
    messages: list[dict], layout: PromptLayout | None
) -> tuple[list[dict], dict | None]:
    """``messages`` without the first user item's project Context block, and that block's item.

    Only a first user item that ``layout`` describes exactly carries a Context
    block; anything else, including legacy history, is returned unchanged. The
    rest of that item stays in its place, and an item left empty is dropped.
    """
    index = None if layout is None else first_user_index(messages)
    if index is None or not layout.describes(messages[index]):
        return messages, None
    pinned_indexes = set(layout.indexes(PROJECT_CONTEXT))
    if not pinned_indexes:
        return messages, None
    item = messages[index]
    rest = [
        deepcopy(block)
        for position, block in enumerate(item["content"])
        if position not in pinned_indexes
    ]
    view = list(messages)
    if rest:
        view[index] = {**item, "content": rest}
    else:
        del view[index]
    return view, {**item, "content": layout.content(item, PROJECT_CONTEXT)}


def _is_replayable_tool_item(item: Any) -> bool:
    """Whether an item is a replayable function_call / function_call_output."""
    if not is_replayable_session_item(item):
        return False
    return isinstance(item, dict) and item.get("type") in {
        "function_call",
        "function_call_output",
    }


def _trailing_replayable_tool_items(messages: list[dict]) -> list[dict]:
    """Return complete, ordered pairs from the trailing contiguous tool run.

    The kept tail must stay replayable, so any trailing ``function_call_output``
    is paired back to its originating ``function_call`` via ``call_id``. We walk
    backwards while items are replayable function_call / function_call_output
    items and stop at the first non-tool item. Outputs without an earlier call
    and calls without a retained output are excluded from the replayed tail;
    llm_compact_messages still includes those items in its summary source.
    """
    if not messages:
        return []

    start = len(messages)
    for index in range(len(messages) - 1, -1, -1):
        if _is_replayable_tool_item(messages[index]):
            start = index
        else:
            break

    tail = messages[start:]
    if not tail:
        return []

    # Keep pairing intact: only emit a function_call_output when its matching
    # function_call is present earlier in the captured tail; an unpaired output
    # is not replayable on its own.
    seen_call_ids: set = set()
    trimmed: list[dict] = []
    for item in tail:
        item_type = item.get("type")
        call_id = item.get("call_id")
        if item_type == "function_call":
            if call_id is not None:
                seen_call_ids.add(call_id)
            trimmed.append(item)
        elif item_type == "function_call_output":
            if call_id is not None and call_id in seen_call_ids:
                trimmed.append(item)
            # else: leading orphan output whose call is outside the tail — skip.
    # The ordered pass above only guarantees output -> call consistency.
    # Apply the session's two-way contract as well: an unanswered call must be
    # summarized, not replayed and then silently dropped by next-turn repair.
    return replayable_session_items(trimmed)


def _item_role(message: dict) -> str:
    role = message.get("role")
    if isinstance(role, str) and role:
        return role

    item_type = message.get("type")
    if item_type in {"function_call", "file_search_call"}:
        return "assistant"
    if item_type == "function_call_output":
        return "tool"
    if item_type == "reasoning":
        return "assistant-reasoning"
    return str(item_type or "unknown")


def _build_summary(messages: list[dict]) -> str | None:
    if not messages:
        return None
    roles = list(OrderedDict.fromkeys(_item_role(message) for message in messages))
    roles_text = ", ".join(roles)
    return f"Compacted {len(messages)} earlier messages across roles: {roles_text}."


def _trim_to_token_budget(messages: list[dict], max_tokens: int) -> list[dict]:
    kept = list(messages)
    while kept and estimate_messages_tokens(kept) > max_tokens:
        kept.pop(0)
    return kept


def compact_messages(
    messages: list[dict],
    *,
    max_messages: int | None = None,
    max_tokens: int | None = None,
) -> CompactionResult:
    """Compact a transcript into a summary plus recent plain text messages."""
    original_count = len(messages)
    if max_messages is not None and _is_already_compacted_context(messages, max_messages):
        kept_messages = _already_compacted_kept_messages(messages)
        return CompactionResult(
            summary=None,
            kept_messages=kept_messages,
            token_count=estimate_messages_tokens(kept_messages),
            original_count=original_count,
        )

    kept_pairs = _recent_plain_context_items(messages, max_messages)
    kept_messages = [message for _, message in kept_pairs]
    kept_indices = {index for index, _ in kept_pairs}

    if max_tokens is not None:
        kept_messages = _trim_to_token_budget(kept_messages, max_tokens)
        kept_ids = {id(message) for message in kept_messages}
        kept_indices = {index for index, message in kept_pairs if id(message) in kept_ids}

    dropped_messages = [
        message for index, message in enumerate(messages) if index not in kept_indices
    ]
    summary = _build_summary(dropped_messages)
    token_count = estimate_messages_tokens(kept_messages)

    return CompactionResult(
        summary=summary,
        kept_messages=kept_messages,
        token_count=token_count,
        original_count=original_count,
    )


_SUMMARY_PURPOSE = "The summary replaces the transcript, and the work will continue from it in a new context window, so include everything needed to carry on without redoing work or asking the user to repeat constraints or context."

_SUMMARY_FORMAT = """Return only a <summary> section, ending with </summary>, with these 9 numbered sections. Do not nest or repeat summary tags inside a section; escape them when quoting examples.

1. **Primary Request and Intent**: What the user is trying to achieve, including every explicit requirement.

2. **Key Technical Concepts**: Frameworks, libraries, APIs, and patterns central to the work.

3. **Files and Code Sections**: Files, functions, and code examined or modified, with paths and why each matters. Include short snippets where the exact code is needed to continue.

4. **Errors and Fixes**: Problems that came up and how each was resolved, with exact error messages when they matter.

5. **Problem Solving**: Approaches raised, tried, or set aside, and why.

6. **All User Messages**: Every user message, verbatim or as close to it as possible.

7. **Pending Tasks**: Anything still open, unresolved, or promised.

8. **Current Work**: Exactly where things stand: what was just completed and what was in progress when the conversation was cut.

9. **Optional Next Step**: The next action that the most recent request already calls for, if any. Do not invent new work.

Preserve these exactly, even at the cost of length: anything the user asked for, decided, agreed, ruled out, or set as a preference, constraint, or boundary; and details that would be hard to reconstruct, such as names, numbers, paths, commands, exact wording, and links. Keep what the user said close to their own words. The assistant's own explanations and reasoning can be condensed to what they concluded or produced. Keep everything else concise. If a section doesn't apply, write "N/A"."""

COMPACTION_SUMMARY_PROMPT = f"""You are summarizing a conversation between a user and an AI coding assistant. {_SUMMARY_PURPOSE}

{_SUMMARY_FORMAT}

The conversation to summarize is below."""

# Opens the instruction a same-prefix summary appends to the session's history.
SIDE_JOB_SUMMARY_OPENING = "Summarize the conversation so far between the user and you, the AI coding assistant, for a context compaction."


def _strip_images_from_message(msg: dict) -> dict:
    """Strip image content blocks from a message, replacing with [image] placeholder."""
    if not isinstance(msg.get("content"), list):
        return msg

    stripped_content = []
    for block in msg["content"]:
        if isinstance(block, dict):
            if block.get("type") in {"image_url", "input_image"}:
                stripped_content.append({"type": "text", "text": "[image]"})
            else:
                stripped_content.append(block)
        else:
            stripped_content.append(block)

    new_msg = msg.copy()
    new_msg["content"] = stripped_content
    return new_msg


def _format_message_for_summary(msg: dict) -> str:
    """Format a message for inclusion in the summary prompt."""
    item_type = msg.get("type")
    if item_type == "function_call":
        name = msg.get("name", "unknown")
        arguments = msg.get("arguments", "")
        call_id = msg.get("call_id", "")
        return f"assistant tool call (id={call_id}): {name}({arguments})"
    if item_type == "function_call_output":
        return f"tool result (id={msg.get('call_id', '')}): {msg.get('output', '')}"
    if item_type == "file_search_call":
        queries = msg.get("queries", [])
        status = msg.get("status", "")
        return f"assistant tool call (id={msg.get('id', '')}): file_search_call(queries={queries}, status={status})"
    if item_type == "reasoning":
        content = msg.get("content", [])
        text_parts = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text") or block.get("summary_text")
                    if text:
                        text_parts.append(str(text))
        return "assistant reasoning: " + (
            " ".join(text_parts) if text_parts else "[reasoning omitted]"
        )

    role = _item_role(msg)
    content = _content_to_text(msg.get("content", ""))

    # Include tool calls if present
    if msg.get("tool_calls"):
        tool_info = []
        for tc in msg["tool_calls"]:
            func = tc.get("function", {})
            tool_info.append(f"{func.get('name', 'unknown')}({func.get('arguments', '')})")
        content = f"{content}\n[Tool calls: {', '.join(tool_info)}]"

    # Include tool call ID if this is a tool result
    if msg.get("tool_call_id"):
        return f"tool result (id={msg['tool_call_id']}): {content}"

    return f"{role}: {content}"


def _extract_compaction_summary(response: str, *, strict: bool = False) -> str:
    """Accept a final summary, never analysis or ambiguous section markup.

    ``strict`` requires a complete ``<summary>`` section, as the same-prefix
    path does (design 7.2.1); otherwise untagged summaries remain accepted.
    """
    # Remove analysis before looking for a summary: examples inside the
    # discarded analysis section are not the final answer.
    content = re.sub(r"<analysis>.*?</analysis>", "", response, flags=re.DOTALL | re.IGNORECASE)
    if re.search(r"</?analysis\b", content, re.IGNORECASE):
        raise InvalidSummaryError("Compaction summary contains incomplete analysis markup")

    match = re.search(r"<summary>(.*?)</summary>", content, re.DOTALL | re.IGNORECASE)
    if match:
        summary = match.group(1).strip()
        remainder = content[: match.start()] + content[match.end() :]
    elif strict:
        raise InvalidSummaryError("Compaction summary has no complete <summary> section")
    else:
        # Untagged final summaries remain supported for compatible models.
        summary = content.strip()
        remainder = ""
    if any(re.search(r"</?summary\b", part, re.IGNORECASE) for part in (summary, remainder)):
        raise InvalidSummaryError("Compaction summary markup is incomplete or ambiguous")
    if not summary:
        raise InvalidSummaryError("Compaction summary is empty; original history must be preserved")
    return summary


async def _flat_summary(messages: list[dict]) -> str:
    """Summarize ``messages`` flattened into one user text, through ``llm_completion``."""
    # Images are stripped: only their placeholder reaches the summarizer.
    conversation_text = "\n\n".join(
        _format_message_for_summary(_strip_images_from_message(msg)) for msg in messages
    )
    response = await llm_completion(
        [{"role": "user", "content": f"{COMPACTION_SUMMARY_PROMPT}\n\n{conversation_text}"}],
        use_small=True,
        response_reserve=4_096,
    )
    # An API response is not itself proof of a usable final summary.
    # Reject invalid output before authorizing a replacement of the source.
    return _extract_compaction_summary(response)


def _excerpt(message: dict, limit: int = 60) -> str:
    text = " ".join(_content_to_text(message.get("content", "")).split())
    return text if len(text) <= limit else f"{text[: limit - 3].rstrip()}..."


def _side_job_instruction(
    *,
    instructions: bool,
    pinned: bool,
    recent: Sequence[dict],
    tail: Sequence[dict],
) -> str:
    """The summary instruction a same-prefix request appends to the session's history.

    The 9-section format of the flat path, plus what compaction keeps word for
    word, so the summary does not restate it (design 7.2.1 point 3).
    """
    kept = []
    if instructions:
        kept.append("- the system and developer messages, except restored file contents")
    if pinned:
        kept.append("- the project Context block that opens the first user message")
    if recent:
        start = json.dumps(_excerpt(recent[0]), ensure_ascii=False)
        kept.append(
            f"- the last {len(recent)} user and assistant messages, from the one that begins {start}"
            if len(recent) > 1
            else f"- the last user or assistant message, which begins {start}"
        )
    call_ids = list(OrderedDict.fromkeys(str(item.get("call_id")) for item in tail))
    if call_ids:
        kept.append(f"- the latest tool calls and their results ({', '.join(call_ids)})")
    parts = [
        f"{SIDE_JOB_SUMMARY_OPENING} {_SUMMARY_PURPOSE} Answer with text only; do not call any tools.",
        _SUMMARY_FORMAT,
    ]
    if kept:
        parts.append(
            "These parts stay in the new context word for word after your summary, so do not "
            "restate them:\n" + "\n".join(kept)
        )
    return "\n\n".join(parts)


async def _same_prefix_summary(
    side_job: CompactionSideJob, instruction: str, *, allow_cold: bool = False
) -> str:
    reply = await side_job.run(instruction, max_tokens=SUMMARY_MAX_TOKENS, allow_cold=allow_cold)
    if reply.tool_calls:
        raise InvalidSummaryError("Compaction summary request answered with tool calls")
    if not reply.complete:
        raise InvalidSummaryError("Compaction summary was cut short")
    return _extract_compaction_summary(reply.text, strict=True)


async def _summarize(
    messages: list[dict], instruction: str, side_job: CompactionSideJob | None
) -> str:
    """Summarize ``messages``: as a same-prefix side job where it applies, else flattened.

    The flat path serves a configured small model other than the main one; when
    that model cannot hold the flattened history, the main model may still hold
    the session, even when its cache is cold. Otherwise a same-prefix request
    that cannot share the main prefix, finds its cache cold, or does not fit
    falls back to the flat path, and an invalid same-prefix summary allows
    exactly one flat retry (design 7.2.1). The source goes only to logs.
    """
    if side_job is None:
        return await _flat_summary(messages)
    if not side_job.serves_compaction_model:
        try:
            return await _flat_summary(messages)
        except ContextPreflightError as refused:
            try:
                # The only request left: sent even without a cache read.
                summary = await _same_prefix_summary(side_job, instruction, allow_cold=True)
            except SideJobUnavailableError as unavailable:
                logger.debug("Compaction summary not same-prefix: %s", unavailable.reason)
                raise refused from None
            logger.debug("Compaction summary source: same_prefix, small model window too small")
            return summary
    try:
        summary = await _same_prefix_summary(side_job, instruction)
    except SideJobUnavailableError as unavailable:
        logger.debug("Compaction summary source: flat, %s", unavailable.reason)
        return await _flat_summary(messages)
    except InvalidSummaryError as invalid:
        logger.debug("Compaction summary source: flat retry, %s", invalid)
        return await _flat_summary(messages)
    logger.debug("Compaction summary source: same_prefix")
    return summary


async def llm_compact_messages(
    messages: list[dict],
    *,
    keep_recent: int = 2,
    layout: PromptLayout | None = None,
    side_job: CompactionSideJob | None = None,
    pinned_budget: int | None = None,
) -> CompactionResult:
    """
    Compact messages using LLM-based summarization.

    Generates a structured 9-section summary while preserving recent plain text
    messages. Most tool calls and tool outputs are summarized rather than
    replayed, but the trailing contiguous run of replayable function_call /
    function_call_output items is ALSO preserved verbatim (appended after the
    summary and plain-text tail) so the kept context stays replayable and the
    most recent tool interaction is not reduced to prose. Tool_call/tool_result
    pairing is preserved via call_id.

    With the session's confirmed first-turn ``layout``, the first user item's
    project Context block is pinned verbatim (design 7.2): it is never given to
    the summarizer to rewrite, is not re-read from disk, and becomes the new
    first user item, still a user message. When the kept instructions and that
    block alone exceed ``pinned_budget`` tokens, compaction is refused with
    :class:`CompactionRefusedError` instead of dropping any of them. Legacy
    history, which no layout describes, compacts as before.

    ``side_job`` is the session's same-prefix executor (design 7.2.1): where it
    applies, the summary continues the main session's last request instead of
    a flattened copy of the history.

    Args:
        messages: List of conversation messages to compact
        keep_recent: Number of recent messages to keep (default 2)
        layout: The session's confirmed first-turn layout, if any
        side_job: The session's same-prefix side-job executor, if any
        pinned_budget: Token budget of what compaction keeps verbatim

    Returns:
        CompactionResult with LLM-generated summary and kept messages
    """
    original_count = len(messages)
    # Compaction logic runs on the history without the pinned Context block;
    # results that change nothing keep the original items.
    view, pinned = _split_pinned_context(messages, layout)

    if _is_already_compacted_context(view, keep_recent):
        return CompactionResult(
            summary=None,
            kept_messages=_already_compacted_kept_messages(messages),
            token_count=estimate_messages_tokens(messages),
            original_count=original_count,
        )

    # System/developer items are authoritative instructions and are never
    # rewritten into prose. ``keep_recent`` applies only to conversational
    # messages so pinned instructions cannot crowd out the latest user intent.
    instruction_indices = {
        index
        for index, message in enumerate(view)
        if message.get("role") in {"system", "developer"}
    }
    recent_conversation_pairs = [
        (index, message)
        for index, message in _recent_plain_context_items(view, None)
        if message.get("role") not in {"system", "developer"}
    ][-keep_recent:]
    recent_indices = {index for index, _message in recent_conversation_pairs}
    kept_indices = instruction_indices | recent_indices
    to_keep = [message for index, message in enumerate(view) if index in kept_indices]

    # Preserve the trailing tool_call/result pair verbatim so it stays
    # replayable. These items are appended after the plain-text tail and are
    # excluded from summarization (deduped by identity) to avoid representing
    # them both verbatim and in prose.
    tail_tool_items = _trailing_replayable_tool_items(view)
    tail_ids = {id(item) for item in tail_tool_items}

    def _keep_tail(base: list[dict]) -> list[dict]:
        # Append tail items not already present (deduped by identity), keeping
        # tool_call/tool_result pairing intact.
        existing = {id(item) for item in base}
        return base + [item for item in tail_tool_items if id(item) not in existing]

    to_summarize = [
        message
        for index, message in enumerate(view)
        if index not in kept_indices and id(message) not in tail_ids
    ]

    if not to_summarize:
        # Everything is kept: the original items, the first one unsplit.
        return CompactionResult(
            summary=None,
            kept_messages=list(messages),
            token_count=estimate_messages_tokens(messages),
            original_count=original_count,
        )

    instructions = [view[index] for index in sorted(instruction_indices)]
    if pinned is not None and pinned_budget is not None:
        pinned_tokens = estimate_messages_tokens([*instructions, pinned])
        if pinned_tokens > pinned_budget:
            raise CompactionRefusedError(
                f"Instructions and project context that compaction keeps verbatim need about "
                f"{pinned_tokens:,} tokens, over its budget of {pinned_budget:,}; they are never "
                "dropped. Shorten the project's AGENTS.md files or start a new session."
            )

    # Destructive compaction must never claim coverage when the complete source
    # was not accepted by the summarizer: failures propagate so scheduler and
    # manual callers leave the original session untouched.
    instruction = _side_job_instruction(
        instructions=bool(instructions),
        pinned=pinned is not None,
        recent=[view[index] for index in sorted(recent_indices)],
        tail=tail_tool_items,
    )
    summary = await _summarize(to_summarize, instruction, side_job)

    kept_messages = _keep_tail(to_keep)
    head = [pinned] if pinned is not None else []
    return CompactionResult(
        summary=summary,
        kept_messages=kept_messages,
        token_count=estimate_messages_tokens([*head, _summary_message(summary), *kept_messages]),
        original_count=original_count,
        pinned_context=pinned,
    )
