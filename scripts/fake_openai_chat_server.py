#!/usr/bin/env python3
"""Serve deterministic OpenAI-compatible Chat/Responses for tmux scenarios."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import signal
import socket
import stat
import sys
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_TOOL_SCENARIOS = (
    "streaming_subagent_tool",
    "streaming_tool_queue",
    "streaming_tool_error",
    "sandbox_shell_tool",
    "sandbox_workspace_tool",
    "sandbox_package_refresh",
    "sandbox_mcp_oauth",
    "sandbox_copilot_tool",
    "sandbox_provider_legacy",
    "sandbox_provider_native",
    "sandbox_skill_tool",
    "sandbox_memory_tool",
    "sandbox_durable_tool",
    "sandbox_compaction_tool",
    "agent_sandbox_worktree",
    "agent_sandbox_background",
    "native_sandbox_graph",
    "sandbox_catalog_transfer",
    "sandbox_gateway_tool",
    "sandbox_selective_tool",
    "sandbox_http2_tool",
    "sandbox_gateway_h2_tool",
    "sandbox_h2_connect_tool",
    "sandbox_trailers_tool",
    "sandbox_http2_phase_tool",
    "sandbox_websocket_tool",
    "sandbox_websocket_entries_tool",
    "sandbox_websocket_phase_tool",
    "sandbox_websocket_plain_tool",
    "sandbox_npm_tool",
    "sandbox_sigv4_tool",
    "git_query_mutation",
    "sed_query_mutation",
    "remember_memory_tool",
    "init_project_tool",
    "command_policy_tool",
    "statusline_config_tool",
)
_RETRY_SCENARIOS = {
    "streaming_tool_retry_429": 429,
    "streaming_tool_retry_503": 503,
    "streaming_tool_disconnect": None,
}
_RESPONSES_RETRY_SCENARIOS = {
    "responses_tool_retry_429": 429,
    "responses_tool_retry_503": 503,
    "responses_tool_disconnect": None,
    "responses_tool_failed": "response.failed",
}
_RESPONSES_EXPLICIT_MODES = {"responses_tool_disconnect", "responses_tool_failed"}
_APPROVAL_SCENARIOS = {
    "approval_allow_once": ("allow",),
    "approval_concurrent": ("deny", "allow"),
    "approval_cancel": ("interrupt",),
    "approval_ctrl_d": ("interrupt",),
    "approval_hangup": ("interrupt",),
}
_APPROVAL_PROMPT = "Exercise only the controlled approval tools. KODER_APPROVAL_MAIN"
_APPROVAL_DRAFT = "APPROVAL_DRAFT_审批草稿完整保留_END"
_APPROVAL_HOOK_LOG = "approval-hooks.jsonl"
_APPROVAL_MAX_PROOF = 32 * 1024
_SCENARIOS = (
    "single",
    "ux_script",
    *_TOOL_SCENARIOS,
    *_RETRY_SCENARIOS,
    *_RESPONSES_RETRY_SCENARIOS,
    *_APPROVAL_SCENARIOS,
)
_RETRY_PROMPT = "Read retry-sample.txt exactly once, then finish. KODER_RETRY_MAIN"
_RETRY_CONTINUE_PROMPT = "Continue without repeating the read. KODER_RETRY_CONTINUE"
_RETRY_SAMPLE = "retry-sample.txt"
_RETRY_READ_PROOF = "KODER_RETRY_READ_PROOF"
_RETRY_READ_RESULT = f"     1|{_RETRY_READ_PROOF}"
_RETRY_CALL_ID = "call_koder_retry_read"
_RETRY_TOOL_LOG = "retry-read-executions.jsonl"
_RETRY_RESUMED = "RETRY_RESUMED"
_RETRY_DISCONNECT_PARTIAL = "RETRY_DISCONNECT_PARTIAL"
_RETRY_MAX_REQUESTS = 24
_RETRY_MAX_BODY = 512 * 1024
_RETRY_MAX_HOOK = 8192
_RESPONSES_MODEL = "gpt-4.1"
_RESPONSES_AUX_MODEL = "gpt-4.1-mini"
_RESPONSES_CALL_ID = "call_koder_responses_read"
_RESPONSES_ITEM_ID = "fc_koder_responses_read"
_RESPONSES_ARGUMENTS = {"path": _RETRY_SAMPLE, "offset": None, "limit": None}
_RESPONSES_DRAFT = "RESPONSES_DRAFT_完整保留_END"
_RESPONSES_PRELUDE = "streaming fixture line 1\nstreaming fixture line 2\n"
_RESPONSES_INTERRUPTION = {
    "role": "assistant",
    "content": (
        "[Synthetic interruption marker] The previous assistant turn was interrupted after "
        "the completed tool call(s) above. No final assistant conclusion was produced."
    ),
}
_RESPONSES_PARTIAL = {
    "responses_tool_disconnect": "RESPONSES_DISCONNECT_PARTIAL\n",
    "responses_tool_failed": "RESPONSES_FAILED_PARTIAL\n",
}
_RESPONSES_FAILED_ERROR = "J07_RESPONSES_FAILED: controlled terminal response failure"
_RESPONSES_MAX_LOG = 16 * 1024 * 1024
_SUBAGENT_CHILD_MARKERS = {
    "alpha": "KODER_SUBAGENT_ALPHA",
    "beta": "KODER_SUBAGENT_BETA",
}
_EIGHT_SUBAGENT_MARKER = "KODER_EIGHT_SUBAGENTS"
_EIGHT_SUBAGENT_GROUPS = {
    "left": ("alpha", "beta", "gamma", "delta"),
    "right": ("epsilon", "zeta", "eta", "theta"),
}
_EIGHT_SUBAGENT_ORDER = tuple(
    child for pair in zip(*_EIGHT_SUBAGENT_GROUPS.values(), strict=True) for child in pair
)
_EIGHT_CHILD_MARKERS = {
    child: f"KODER_EIGHT_CHILD_{child.upper()}" for child in _EIGHT_SUBAGENT_ORDER
}
_EIGHT_CHILD_PROOFS = {
    child: f"KODER_EIGHT_FILE_{child.upper()}" for child in _EIGHT_SUBAGENT_ORDER
}

_COPILOT_PASSPHRASE = b"synthetic-owned-copilot-passphrase"
_COPILOT_GITHUB_TOKENS = ("synthetic-tui-github-original", "synthetic-tui-github-renewed")
_COPILOT_API_TOKENS = ("synthetic-tui-copilot-original", "synthetic-tui-copilot-renewed")
_COPILOT_USAGE = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}


class _CopilotJourney:
    """Own synthetic native caches and the TLS issuer/model wire contract."""

    def __init__(self, home: Path, base: str) -> None:
        self.home, self.base = home, base
        self.login_started = False
        self.access_issued = False
        self.renewed = False
        self.issued: set[str] = set()
        self.completed: set[str] = set()

    def api_info(self, generation: int) -> dict:
        return {
            "token": _COPILOT_API_TOKENS[generation],
            "expires_at": int(time.time()) + 3600,
            "endpoints": {"api": self.base},
        }

    def seed(self) -> None:
        from koder_agent.auth.vault import SecretStore, UnlockSource

        cache = self.home / ".config/litellm/github_copilot"
        cache.mkdir(parents=True, exist_ok=True)
        for name, value in (
            ("access-token", _COPILOT_GITHUB_TOKENS[0]),
            ("api-key.json", json.dumps(self.api_info(0))),
        ):
            path = cache / name
            path.write_text(value)
            path.chmod(0o600)

        async def initialize():
            store = SecretStore(self.home / ".koder/vault/v1/vault.enc")
            await store.unlock(UnlockSource.passphrase(_COPILOT_PASSPHRASE))
            await store.lock()

        asyncio.run(initialize())

    def authenticate(self, headers, *, generation: int) -> None:
        if headers.get("Authorization") != "Bearer " + _COPILOT_API_TOKENS[generation]:
            raise ValueError("Copilot model request did not use its host-held credential")
        if not headers.get("Copilot-Integration-Id"):
            raise ValueError("Copilot native SDK headers are missing")


def _prepare_copilot_peer(server, home: Path) -> str:
    """Wrap this owned provider in TLS and seed only its isolated HOME."""
    from koder_agent.harness.sandbox.proxy import _RuntimeCA

    base = f"https://127.0.0.1:{server.server_port}/v1"
    (home / "copilot-tls").mkdir(mode=0o700)
    ca = _RuntimeCA(home / "copilot-tls", maximum_hosts=1)
    server.socket = ca.context("127.0.0.1").wrap_socket(server.socket, server_side=True)
    server.copilot = _CopilotJourney(home, base)
    server.copilot.seed()
    cache = home / ".config/litellm/github_copilot"
    vault = home / ".koder/vault/v1/vault.enc"
    (home / "copilot-peer.json").write_text(
        json.dumps(
            {
                "base": base,
                "ca": str(ca.ca_certificate),
                "pid": os.getpid(),
                "native_sources": {
                    name: hashlib.sha256((cache / name).read_bytes()).hexdigest()
                    for name in ("access-token", "api-key.json")
                },
                "initialized_vault_sha256": hashlib.sha256(vault.read_bytes()).hexdigest(),
                "source": "synthetic host fixture in isolated HOME",
            }
        )
        + "\n"
    )
    return base


# Streaming UX walkthrough scripts (ported from the P6 research provider).
# One opt-in scenario dispatches on an explicit ``UX_<SCRIPT>`` token in the
# latest user request so a single session can chain several scripts.
_UX_SCENARIO = "ux_script"
_UX_MD = """# 重构计划概览

下面是对 `session_flow.py` 的**分析**结果，以及一些 *建议*。
逐行输出第一行 UX_SOFT_LINE_ONE
逐行输出第二行 UX_SOFT_LINE_TWO

## 关键发现

1. 入口函数过长（约 **420 行**）
2. 错误处理分散在多个层级
   - 网络错误在 `scheduler` 里捕获
   - 权限错误在 `approval_hooks` 里捕获
3. 缺少类型注解

> 注意：以下改动需要先补测试再动手。

### 示例代码

```python
async def run_turn(self, prompt: str) -> TurnResult:
    \"\"\"Run a single turn with retries.\"\"\"
    for attempt in range(3):
        try:
            return await self._scheduler.run(prompt)
        except RateLimitError as exc:
            await asyncio.sleep(2 ** attempt)
    raise RuntimeError("exhausted retries")
```

### 对比表

| 模块 | 行数 | 测试覆盖 | 风险 |
|------|-----:|:--------:|------|
| session_flow.py | 1840 | 62% | 高 |
| scheduler.py | 960 | 81% | 中 |
| approval_hooks.py | 410 | 90% | 低 |

- [x] 阅读代码
- [ ] 补充测试
- [ ] 拆分函数

行内链接：[LiteLLM 文档](https://docs.litellm.ai) 与一个很长很长很长的路径 `koder_agent/harness/memory/compaction/auto_compact_strategy.py`。

最后一段普通文字，用来观察段落换行与宽度自适应是否正常。UX_MD_END
"""
_UX_SLOW = (
    "\n".join(
        f"UX_SLOW line {index:02d}: slow streaming for queue and cancel." for index in range(1, 41)
    )
    + "\nUX_SLOW_END\n"
)
_UX_FINALS = {
    "AGENT": "UX_AGENT_FINAL both children finished: **sample.txt is fine**.",
    "CACHE": "UX_CACHE_FINAL prompt cache usage reported.",
    "READ": "UX_READ_FINAL `sample.txt` has 12 lines and **2** Python files.",
    "FAIL": "UX_FAIL_FINAL the file is missing and the command failed.",
    "SHELL": "UX_SHELL_FINAL approval handled.",
    "SESSION": "UX_SESSION_FINAL session approval handled.",
    "TODO": "UX_TODO_FINAL plan tracked.",
    "EDIT2": "UX_EDIT2_FINAL edited and inserted one line.",
    "EDIT": "UX_EDIT_FINAL edit attempted.",
    "RETRY": "UX_RETRY_FINAL recovered after transient errors.",
    "STEERMCP": "UX_STEERMCP_FINAL MCP tool finished.",
    "STEER": "UX_STEER_FINAL tool finished.",
    "SUBAPPROVE": "UX_SUBAPPROVE_FINAL child approvals handled.",
    "SUBCANCEL": "UX_SUBCANCEL_FINAL should never be reached after the cancel.",
    "DEFAULT": "UX_DEFAULT_REPLY short answer.",
}
# Longest names first: EDIT2 must win over EDIT, ALWAYS429 over nothing else.
_UX_SCRIPTS = (
    "ALWAYS429",
    "AGENT",
    "CACHE",
    "EDIT2",
    "EDIT",
    "FAIL",
    "MD",
    "READ",
    "RETRY",
    "SESSION",
    "SHELL",
    "SLOW",
    "STEERMCP",
    "STEER",
    "SUBAPPROVE",
    "SUBCANCEL",
    "TODO",
)
# Final usage chunk of every streaming script.
_UX_USAGE = {"prompt_tokens": 1234, "completion_tokens": 321, "total_tokens": 1555}
# UX_CACHE reports prompt-cache usage: the first UX_CACHE request is cold, later
# ones read a warm prefix, so two turns give a 1024 / 2468 = 41% hit rate.
_UX_CACHE_READ_TOKENS = 1024
# §13.1 steer: slow tool calls give the user time to type a steer message.
_UX_STEER_SECONDS = 6
_UX_STEER_MCP_TOOL = "mcp__steerfix__startup_echo"
_UX_CHILD_MARKERS = {"alpha": "UX_CHILD_ALPHA", "beta": "UX_CHILD_BETA"}
# §13.3: delegated children whose shell calls need the main session's approval.
_UX_APPROVAL_CHILDREN = {
    "writer": ("UX_CHILD_WRITER", "Write the child file"),
    "canceler": ("UX_CHILD_CANCELER", "Cancel-test child"),
}
_UX_WRITER_COMMANDS = (
    "printf 'CHILD_RUN_ONE\\n' >> child-approval.txt",
    "printf 'CHILD_RUN_TWO\\n' >> child-approval.txt",
)
_UX_CANCELER_COMMAND = "printf 'CANCEL_RUN\\n' >> child-cancel.txt"
_UX_RATE_LIMIT = (
    "Rate limit reached for koder-fixture on tokens per min (TPM): Limit 30000, "
    "Used 29999. Please try again in 1s."
)


def _sandbox_environment_case(messages: Any):
    prompt = _ux_user_text(messages)
    for name, value in {
        "ONE": "scenario-one",
        "TWO": "scenario-two",
        "UNSET": "unset",
        "RESTORED": "scenario-restored",
    }.items():
        if f"KODER_SANDBOX_ENV_{name}" in prompt:
            return name, value
    return None


def _ux_user_text(messages: Any) -> str:
    """Return the latest user request, without Koder's context framing."""
    for message in reversed(messages if isinstance(messages, list) else []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            texts = [str(block.get("text", "")) for block in content if isinstance(block, dict)]
            # A structured first turn leads with Koder's context and memory blocks.
            while texts and texts[0].startswith(_KODER_CONTEXT_BLOCK_PREFIXES):
                texts.pop(0)
            content = " ".join(texts)
        text = content if isinstance(content, str) else ""
        return text.rsplit("User request: ", 1)[-1]
    return ""


# Leading text of the implicit blocks of Koder's structured first turn.
_KODER_CONTEXT_BLOCK_PREFIXES = ("Context:\n", "[Relevant memories from previous sessions]")


def _structured_first_turn(content: Any, contexts: list[str]) -> str | None:
    """Return the task of a structured first turn whose Context block is one of ``contexts``.

    Koder sends the first user message as two exact text blocks: the Context
    block (a ``contexts`` entry plus a blank line), then the task.
    """
    if not isinstance(content, list) or len(content) != 2:
        return None
    if not all(
        isinstance(block, dict)
        and set(block) == {"type", "text"}
        and block["type"] in {"text", "input_text"}
        and isinstance(block["text"], str)
        for block in content
    ):
        return None
    context, task = (block["text"] for block in content)
    return task if context in {f"{framed}\n\n" for framed in contexts} else None


def _ux_script(text: str) -> str | None:
    for child, marker in _UX_CHILD_MARKERS.items():
        if marker in text:
            return f"CHILD:{child}"
    for child, (marker, _label) in _UX_APPROVAL_CHILDREN.items():
        if marker in text:
            return f"CHILD:{child}"
    for name in _UX_SCRIPTS:
        if f"UX_{name}" in text:
            return name
    return None


def _ux_tool_rounds(messages: Any) -> int:
    """Assistant tool-call rounds after the latest user request."""
    items = messages if isinstance(messages, list) else []
    start = max(
        (i for i, m in enumerate(items) if isinstance(m, dict) and m.get("role") == "user"),
        default=-1,
    )
    return sum(
        1
        for message in items[start + 1 :]
        if isinstance(message, dict)
        and message.get("role") == "assistant"
        and message.get("tool_calls")
    )


def _ux_tool_tail(messages: Any, limit: int = 400) -> str:
    """Tool results after the latest user request, joined and tail-trimmed."""
    items = messages if isinstance(messages, list) else []
    start = max(
        (i for i, m in enumerate(items) if isinstance(m, dict) and m.get("role") == "user"),
        default=-1,
    )
    outputs = [
        str(message.get("content") or "")
        for message in items[start + 1 :]
        if isinstance(message, dict) and message.get("role") == "tool"
    ]
    return "\n".join(outputs)[-limit:]


def _ux_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _ux_plan(script: str | None, rounds: int, retry_count: int) -> dict[str, Any]:
    """Pure decision table: what the provider does for one streaming request.

    Returns ``{"text": str, "piece": int, "delay": float}``, ``{"tools": [...],
    "prelude": str}`` or ``{"error": status, "message": str}``.
    """
    if script == "CHILD:writer":
        # Two approval-gated shell calls: the user allows one, denies the other.
        if rounds < len(_UX_WRITER_COMMANDS):
            command = _UX_WRITER_COMMANDS[rounds]
            return {"tools": [_ux_call(f"c_writer_{rounds}", "run_shell", {"command": command})]}
        return {"text": "UX_CHILD_WRITER_DONE both shell calls answered.", "delay": 0.02}
    if script == "CHILD:canceler":
        if rounds == 0:
            return {
                "tools": [_ux_call("c_canceler", "run_shell", {"command": _UX_CANCELER_COMMAND})]
            }
        return {"text": "UX_CHILD_CANCELER_DONE should not be reached.", "delay": 0.02}
    if script in {"SUBAPPROVE", "SUBCANCEL"} and rounds == 0:
        who = "writer" if script == "SUBAPPROVE" else "canceler"
        marker, label = _UX_APPROVAL_CHILDREN[who]
        tasks = [{"description": label, "prompt": f"Run the shell steps. {marker}"}]
        return {
            "tools": [_ux_call(f"c_{who}_agent", "task_delegate", {"tasks": tasks})],
            "prelude": "Delegating to a child agent.\n",
        }
    if script is not None and script.startswith("CHILD:"):
        who = script.split(":", 1)[1]
        if rounds == 0:
            return {"tools": [_ux_call(f"c_{who}", "read_file", {"path": "sample.txt"})]}
        return {"text": f"UX_CHILD_{who.upper()}_DONE sample.txt has 12 lines.", "delay": 0.02}
    if script == "AGENT" and rounds == 0:
        tasks = [
            {"description": f"Inspect sample {who}", "prompt": f"Read sample.txt. {marker}"}
            for who, marker in _UX_CHILD_MARKERS.items()
        ]
        return {
            "tools": [_ux_call("c_agent", "task_delegate", {"tasks": tasks})],
            "prelude": "Delegating two parallel checks.\n",
        }
    if script == "MD":
        return {"text": _UX_MD, "piece": 5, "delay": 0.015}
    if script == "STEER" and rounds == 0:
        return {
            "tools": [_ux_call("c_steer", "sleep_tool", {"seconds": _UX_STEER_SECONDS})],
            "prelude": "Waiting on a slow tool.\n",
        }
    if script == "STEERMCP" and rounds == 0:
        return {
            "tools": [_ux_call("c_steer_mcp", _UX_STEER_MCP_TOOL, {"delay": _UX_STEER_SECONDS})],
            "prelude": "Waiting on a slow MCP tool.\n",
        }
    if script == "SLOW":
        return {"text": _UX_SLOW, "piece": 24, "delay": 0.12}
    if script == "READ" and rounds < 3:
        return [
            {
                "tools": [_ux_call("c_r1", "read_file", {"path": "sample.txt"})],
                "prelude": "Reading the file first.\n",
            },
            {
                "tools": [
                    _ux_call("c_r2", "grep_search", {"pattern": "def ", "path": "."}),
                    _ux_call("c_r3", "glob_search", {"pattern": "**/*.py"}),
                ]
            },
            {"tools": [_ux_call("c_r4", "run_shell", {"command": "ls && wc -l sample.txt"})]},
        ][rounds]
    if script == "FAIL" and rounds == 0:
        return {
            "tools": [
                _ux_call("c_f1", "read_file", {"path": "does-not-exist.txt"}),
                _ux_call("c_f2", "run_shell", {"command": "false_command_xyz --flag"}),
            ],
            "prelude": "Trying a missing file.\n",
        }
    if script == "SHELL" and rounds == 0:
        return {
            "tools": [
                _ux_call(
                    "c_s1",
                    "run_shell",
                    {"command": "echo hello > approved.txt && rm -rf ./tmp-scratch"},
                )
            ],
            "prelude": "This writes a file and needs approval.\n",
        }
    if script == "SESSION" and rounds == 0:
        # One segment with an explainable ``make:*`` scope: approving it for
        # the session lets the same call run again without a prompt (§13.2).
        return {
            "tools": [_ux_call("c_session", "run_shell", {"command": "make -s -f session.mk"})],
            "prelude": "Running the session make target.\n",
        }
    if script == "EDIT2" and rounds < 2:
        if rounds == 0:
            return {
                "tools": [_ux_call("c_e0", "read_file", {"path": "sample.txt"})],
                "prelude": "Reading first.\n",
            }
        return {
            "tools": [
                _ux_call(
                    "c_e2",
                    "edit_file",
                    {
                        "path": "sample.txt",
                        "old_string": "line 3\nline 4",
                        "new_string": "line THREE (edited)\nline 4\nline 4.5 inserted",
                    },
                )
            ]
        }
    if script == "EDIT" and rounds == 0:
        return {
            "tools": [
                _ux_call(
                    "c_e1",
                    "edit_file",
                    {
                        "path": "sample.txt",
                        "old_string": "line 3",
                        "new_string": "line THREE (edited)",
                    },
                )
            ],
            "prelude": "Editing line three of sample.txt.\n",
        }
    if script == "TODO" and rounds < 2:
        # Two plan updates: create the plan, then advance it one step.
        statuses = (("in_progress", "pending", "pending"), ("completed", "in_progress", "pending"))
        steps = ("Read sample.txt", "Write the summary", "Ship the change")
        todos = [
            {"id": str(index), "content": step, "status": status, "priority": "medium"}
            for index, (step, status) in enumerate(zip(steps, statuses[rounds]), start=1)
        ]
        return {
            "tools": [_ux_call(f"c_t{rounds}", "todo_write", {"todos": todos})],
            **({"prelude": "Planning the work first.\n"} if rounds == 0 else {}),
        }
    if script == "ALWAYS429":
        return {"error": 429, "message": _UX_RATE_LIMIT, "retry_after": "1"}
    if script == "RETRY" and retry_count % 3 != 0:
        return {
            "error": 429 if retry_count % 3 == 1 else 503,
            "message": "Rate limit reached for requests (synthetic)",
            # Long enough for a polling oracle to observe the retry sub-status.
            "retry_after": "2",
        }
    final = _UX_FINALS.get(script or "DEFAULT", _UX_FINALS["DEFAULT"])
    return {"text": final, "piece": 6, "delay": 0.02}


def _ux_usage(script: str | None, cache_requests: int = 0) -> dict[str, Any]:
    """Final usage of one streaming request; ``cache_requests`` counts UX_CACHE so far.

    Only UX_CACHE reports cache details. Its explicit write counter keeps them
    known on a generic OpenAI-compatible route, which never assumes zero writes.
    """
    usage: dict[str, Any] = dict(_UX_USAGE)
    if script == "CACHE":
        usage["prompt_tokens_details"] = {
            "cached_tokens": _UX_CACHE_READ_TOKENS if cache_requests > 1 else 0,
            "cache_write_tokens": 0,
        }
    return usage


def _approval_calls(mode: str) -> list[dict[str, Any]]:
    """Only these disposable append targets can be issued by this opt-in fixture."""
    return [
        _Handler._function_tool_call(
            f"call_koder_approval_{name}",
            "run_shell",
            {
                "command": (
                    f"printf 'APPROVAL_{name.upper()}\\n' >> approval-{name}.txt"
                    f" && printf '{name.upper()}_OK\\n'"
                )
            },
        )
        for name in _APPROVAL_SCENARIOS[mode]
    ]


def _approval_seed(name: str) -> bytes:
    return f"BEFORE_{name.upper()}\n".encode()


def _approval_read(path: Path, limit: int = _APPROVAL_MAX_PROOF) -> bytes:
    """Read small regular evidence without following a final symlink or FIFO."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"approval evidence is not a regular file: {path.name}")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            data = handle.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"approval evidence exceeds its bound: {path.name}")
        return data
    finally:
        os.close(descriptor)


def _approval_user_intent(content: Any, workspace: Path | None) -> bool:
    contexts = []
    if workspace is not None:
        prefix = f"Context:\nWorking directory: {workspace.resolve()}"
        contexts.append(prefix)
        instructions = workspace / "AGENTS.md"
        if instructions.is_file() and not instructions.is_symlink():
            text = _approval_read(instructions, 4096).decode("utf-8")
            contexts.append(f"{prefix}\n\nAGENTS.md content:\n{text}")
    if _structured_first_turn(content, contexts) == _APPROVAL_PROMPT:
        return True
    if isinstance(content, list) and len(content) == 1:
        block = content[0]
        content = (
            block.get("text")
            if isinstance(block, dict) and block.get("type") in {"text", "input_text"}
            else None
        )
    accepted = {_APPROVAL_PROMPT}
    accepted.update(f"{framed}\n\nUser request: {_APPROVAL_PROMPT}" for framed in contexts)
    return isinstance(content, str) and content in accepted


def _record_approval_hook(workspace: Path, payload: dict[str, Any]) -> bool:
    """Observe existing hooks without returning a permission decision.

    PermissionRequest proves both calls reached approval before either answer.
    PostToolUse is a result observation, NOT an execution counter: denied calls
    also reach it. Independent append bytes establish actual mutation counts.
    """
    known = {
        call["function"]["arguments"]
        for mode in _APPROVAL_SCENARIOS
        for call in _approval_calls(mode)
    }
    arguments = payload.get("tool_input")
    if (
        payload.get("event") not in {"PermissionRequest", "PermissionDenied", "PostToolUse"}
        or payload.get("tool_name") != "run_shell"
        or not isinstance(arguments, dict)
        or json.dumps(arguments) not in known
    ):
        return False
    record = {
        "event": payload["event"],
        "tool_name": "run_shell",
        "tool_input": arguments,
        "reason": payload.get("reason"),
        "result": payload.get("result"),
        "observed_ns": time.monotonic_ns(),
        "pid": os.getpid(),
    }
    encoded = (json.dumps(record, sort_keys=True) + "\n").encode()
    path = workspace / _APPROVAL_HOOK_LOG
    descriptor = os.open(
        path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600
    )
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_size + len(encoded) > _APPROVAL_MAX_PROOF
        ):
            raise ValueError("approval hook proof is not a bounded regular file")
        # One append syscall per short event, including unsuccessful/duplicate
        # observations. Never rewrite history or use a hook's `once` option.
        if os.write(descriptor, encoded) != len(encoded):
            raise OSError("short approval hook append")
    finally:
        os.close(descriptor)
    return True


def _approval_evidence(
    workspace: Path, mode: str, completed: tuple[str, ...], *, issued_ns: int = 0
) -> dict[str, Any]:
    names = _APPROVAL_SCENARIOS[mode]
    if len(set(completed)) != len(completed) or not set(completed) <= set(names):
        raise ValueError("invalid completed approval targets")
    hooks = [
        json.loads(line)
        for line in _approval_read(workspace / _APPROVAL_HOOK_LOG).decode("utf-8").splitlines()
    ]
    if any(
        not isinstance(record, dict)
        or set(record)
        != {"event", "tool_name", "tool_input", "reason", "result", "observed_ns", "pid"}
        or record["tool_name"] != "run_shell"
        or type(record["observed_ns"]) is not int
        or not issued_ns < record["observed_ns"] <= time.monotonic_ns()
        or type(record["pid"]) is not int
        or record["pid"] <= 0
        for record in hooks
    ):
        raise ValueError("invalid or pre-issuance approval hook observation")
    results, files, matched = {}, {}, 0
    for name, call in zip(names, _approval_calls(mode), strict=True):
        arguments = json.loads(call["function"]["arguments"])
        records = [record for record in hooks if record["tool_input"] == arguments]
        matched += len(records)
        events = ["PermissionRequest"]
        if name in completed:
            if name != "allow":
                events.append("PermissionDenied")
            events.append("PostToolUse")
        if [record["event"] for record in records] != events:
            raise ValueError(f"approval {name} hook count/order does not match {events}")
        if any(
            earlier["observed_ns"] >= later["observed_ns"]
            for earlier, later in zip(records, records[1:])
        ):
            raise ValueError(f"approval {name} hook timestamps are out of order")
        request = records[0]
        if not isinstance(request["reason"], str) or request["result"] is not None:
            raise ValueError(f"approval {name} requires a real PermissionRequest reason")
        if name in completed:
            expected = (
                "ALLOW_OK"
                if name == "allow"
                else "Permission denied for run_shell"
                + (f": {request['reason']}" if request["reason"] else "")
            )
            if name != "allow" and (
                records[1]["reason"] != request["reason"] or records[1]["result"] is not None
            ):
                raise ValueError(f"approval {name} denial did not match its request")
            if records[-1]["result"] != expected or records[-1]["reason"] is not None:
                raise ValueError(f"approval {name} observed result is incorrect")
            results[call["id"]] = expected
        expected_bytes = _approval_seed(name)
        if name == "allow" and name in completed:
            expected_bytes += b"APPROVAL_ALLOW\n"
        actual = _approval_read(workspace / f"approval-{name}.txt", 4096)
        if actual != expected_bytes:
            raise ValueError(f"approval {name} exact side-effect bytes/count mismatch")
        files[f"approval-{name}.txt"] = {
            "hex": actual.hex(),
            "bytes": len(actual),
            "lines": len(actual.splitlines()),
            "append_count": int(name == "allow" and name in completed),
        }
    if matched != len(hooks):
        raise ValueError("unmatched approval hook observations")
    return {"files": files, "hooks": hooks, "results": results}


class _ApprovalJourney:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.phase = "fresh"
        self.issued_ns = 0
        self.requests = 0
        self.deadline = time.monotonic() + 180

    def admit(self) -> None:
        with self.lock:
            self.requests += 1
            if self.requests > _RETRY_MAX_REQUESTS or time.monotonic() > self.deadline:
                raise ValueError("approval fixture request/deadline budget exceeded")


class _RetryJourney:
    """One opt-in Chat journey: issue one read, fail once, then finish once."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.phase = "fresh"
        self.issued_ns = 0
        self.read_record: dict[str, Any] | None = None
        self.requests = 0
        self.deadline = time.monotonic() + 120

    def admit(self) -> None:
        with self.lock:
            self.requests += 1
            if self.requests > _RETRY_MAX_REQUESTS or time.monotonic() > self.deadline:
                raise ValueError("retry fixture request/deadline budget exceeded")


class _ResponsesRetryJourney(_RetryJourney):
    """Separate native Responses state; auxiliary requests cannot advance it."""

    def __init__(self) -> None:
        super().__init__()
        self.main_requests = 0
        self.settings: dict[str, Any] | None = None
        self.failed_body: dict[str, Any] | None = None


def _responses_json(text: str) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate Responses JSON key: {key}")
            result[key] = value
        return result

    def constant(_value):
        raise ValueError("nonfinite Responses JSON value")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def _responses_private_text(value: Any) -> bool:
    serialized = json.dumps(value, ensure_ascii=False)
    return any(token in serialized for token in ("RESPONSES_DRAFT_", "完整保留"))


def _responses_user_intent(content: Any, workspace: Path) -> str | None:
    # Reuse only the exact owned-cwd/AGENTS envelope, never substring matching.
    handler = object.__new__(_Handler)
    handler.retry_workspace = workspace
    if isinstance(content, list) and len(content) != 2:
        if (
            len(content) != 1
            or not isinstance(content[0], dict)
            or set(content[0]) != {"type", "text"}
            or content[0]["type"] != "input_text"
        ):
            return None
        content = content[0]["text"]
    return handler._retry_user_intent(content)


def _responses_read_schema(body: dict[str, Any]) -> None:
    """Verify the native SDK's closed, nullable read_file schema, not a name."""
    tools = body.get("tools")
    if not isinstance(tools, list) or not 1 <= len(tools) <= 256:
        raise ValueError("Responses requires a bounded native tools list")
    if any(not isinstance(tool, dict) or "function" in tool for tool in tools):
        raise ValueError("Chat tools are not Responses tools")
    matches = [tool for tool in tools if tool.get("name") == "read_file"]
    if len(matches) != 1:
        raise ValueError("Responses requires exactly one read_file schema")
    tool = matches[0]
    if tool.get("type") != "function" or tool.get("strict") is not True:
        raise ValueError("Responses read_file must be a strict native function")

    def schema_value(value):
        if isinstance(value, dict):
            if any(
                key in value and not isinstance(value[key], str) for key in ("title", "description")
            ):
                raise ValueError("invalid schema annotation")
            return {
                key: (
                    {name: schema_value(child) for name, child in item.items()}
                    if key == "properties" and isinstance(item, dict)
                    else schema_value(item)
                )
                for key, item in value.items()
                if key not in {"title", "description"}
            }
        if isinstance(value, list):
            return [schema_value(item) for item in value]
        return value

    schema = schema_value(tool.get("parameters"))
    expected = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        },
        "required": ["path", "offset", "limit"],
        "additionalProperties": False,
    }
    if (
        schema != expected
        or not isinstance(schema, dict)
        or schema.get("additionalProperties") is not False
    ):
        raise ValueError("Responses read_file schema does not match its exact arguments")


def _responses_message(stage: str, text: str, *, status: str = "completed") -> dict[str, Any]:
    return {
        "type": "message",
        "id": f"msg_koder_responses_{stage}",
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}],
    }


def _responses_call() -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": _RESPONSES_ITEM_ID,
        "call_id": _RESPONSES_CALL_ID,
        "name": "read_file",
        "arguments": json.dumps(_RESPONSES_ARGUMENTS),
        "status": "completed",
    }


def _responses_message_matches(item: Any, stage: str, text: str, status="completed") -> bool:
    expected = _responses_message(stage, text, status=status)
    if not isinstance(item, dict):
        return False
    # The SDK omits unset optional logprobs. Neither content nor status is optional.
    if item == expected:
        return True
    del expected["content"][0]["logprobs"]
    return item == expected


def _responses_history(
    items: Any,
    *,
    workspace: Path,
    stage: str,
    mode: str,
    final: str | None = None,
) -> dict[str, int]:
    """Validate causal native items; optionally validate a persisted final too."""
    if stage not in {"fresh", "pre_fault", "post_fault", "final"}:
        raise ValueError("unknown Responses history stage")
    if (
        not isinstance(items, list)
        or not items
        or len(items) > 64
        or not all(isinstance(item, dict) for item in items)
        or _responses_private_text(items)
    ):
        raise ValueError("invalid or draft-contaminated Responses history")
    users = [i for i, item in enumerate(items) if item.get("role") == "user"]
    explicit = stage == "final" and mode in _RESPONSES_EXPLICIT_MODES
    intents = [_responses_user_intent(items[i].get("content"), workspace) for i in users]
    if intents != ([_RETRY_PROMPT, _RETRY_CONTINUE_PROMPT] if explicit else [_RETRY_PROMPT]):
        raise ValueError("Responses requires exact main/continuation user ownership")
    for item in items[: users[0]]:
        if (
            item.get("role") not in {"system", "developer"}
            or item.get("type", "message") != "message"
        ):
            raise ValueError("Responses tool evidence precedes its main user")
    for index in users:
        if (
            set(items[index]) - {"role", "content", "type"}
            or items[index].get("type", "message") != "message"
        ):
            raise ValueError("invalid Responses user message")
    start = users[0]
    if stage == "fresh":
        if len(items) != start + 1:
            raise ValueError("Responses initial request already contains output")
        return {"main": start}
    if len(items) < start + 4:
        raise ValueError("missing Responses prelude/call/result")
    prelude, call, result = items[start + 1 : start + 4]
    if not _responses_message_matches(prelude, "read", _RESPONSES_PRELUDE):
        raise ValueError("wrong or incomplete Responses prelude")
    expected = _responses_call()
    arguments = call.get("arguments")
    if not isinstance(arguments, str) or _responses_json(arguments) != _RESPONSES_ARGUMENTS:
        raise ValueError("wrong Responses read arguments")
    if {**call, "arguments": expected["arguments"]} != expected:
        raise ValueError("wrong Responses call/item identity or status")
    if result != {
        "type": "function_call_output",
        "call_id": _RESPONSES_CALL_ID,
        "output": _RETRY_READ_RESULT,
    }:
        raise ValueError("wrong Responses read result or identity")
    position = start + 4
    found = {"main": start, "prelude": start + 1, "call": start + 2, "result": start + 3}
    # Failed streaming turns may persist no partial item. If retained, it must
    # have its own exact identity and incomplete status, never fabricated success.
    if (
        stage in {"post_fault", "final"}
        and mode in _RESPONSES_EXPLICIT_MODES
        and position < len(items)
    ):
        if _responses_message_matches(
            items[position], "fault", _RESPONSES_PARTIAL[mode], "incomplete"
        ):
            found["partial"] = position
            position += 1
    if explicit:
        # Observed native Koder recovery closes a complete tool tail with this
        # exact, explicitly synthetic interruption record (scheduler.py). It is
        # neither a successful provider message nor another tool execution.
        if position < len(items) and items[position] == _RESPONSES_INTERRUPTION:
            found["interruption"] = position
            position += 1
        if position >= len(items) or position != users[-1]:
            raise ValueError("completed Responses read must precede explicit continuation")
        found["continuation"] = position
        position += 1
    if final is not None:
        if position >= len(items) or not _responses_message_matches(
            items[position], "final", f"{_RETRY_RESUMED}\n{final}"
        ):
            raise ValueError("wrong Responses final ownership, content or status")
        found["final"] = position
        position += 1
    if position != len(items):
        raise ValueError("duplicate, premature or unowned Responses output")
    return found


def _responses_read_proof(workspace: Path, issued_ns: int) -> dict[str, Any]:
    path = workspace / _RETRY_TOOL_LOG
    records = [
        _responses_json(line)
        for line in _approval_read(path, _RETRY_MAX_HOOK).decode().splitlines()
    ]
    if len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError("Responses requires exactly one independent PostToolUse execution")
    record = records[0]
    completed = record.get("completed_ns")
    if (
        record
        != {
            "event": "PostToolUse",
            "tool_name": "read_file",
            "tool_input": _RESPONSES_ARGUMENTS,
            "result": _RETRY_READ_RESULT,
            "completed_ns": completed,
        }
        or type(completed) is not int
        or not issued_ns < completed <= time.monotonic_ns()
    ):
        raise ValueError("Responses independent read proof is stale or incorrect")
    return record


def _responses_events(
    *, stage: str, text: str, model: str = _RESPONSES_MODEL, terminal: str | None = "completed"
) -> list[dict[str, Any]]:
    """Typed semantic SSE, shaped by the official API and installed SDK types."""
    message = _responses_message(stage, text)
    output = [message, _responses_call()] if stage == "read" else [message]
    response = {
        "id": f"resp_koder_responses_{stage}",
        "object": "response",
        "created_at": 1,
        "model": model,
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "output": [],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "usage": None,
    }
    events = [
        {"type": "response.created", "response": response},
        {"type": "response.in_progress", "response": response},
    ]
    for index, item in enumerate(output):
        location = {"output_index": index, "item_id": item["id"]}
        initial = {
            **item,
            "status": "in_progress",
            **({"content": []} if item["type"] == "message" else {"arguments": ""}),
        }
        events.append(
            {"type": "response.output_item.added", "output_index": index, "item": initial}
        )
        if item["type"] == "message":
            location["content_index"] = 0
            part = item["content"][0]
            events.append(
                {"type": "response.content_part.added", **location, "part": {**part, "text": ""}}
            )
            for chunk in text.splitlines(keepends=True):
                events.append(
                    {
                        "type": "response.output_text.delta",
                        **location,
                        "delta": chunk,
                        "logprobs": [],
                    }
                )
            if terminal == "completed":
                events.extend(
                    [
                        {
                            "type": "response.output_text.done",
                            **location,
                            "text": text,
                            "logprobs": [],
                        },
                        {"type": "response.content_part.done", **location, "part": part},
                    ]
                )
        else:
            events.extend(
                [
                    {
                        "type": "response.function_call_arguments.delta",
                        **location,
                        "delta": item["arguments"],
                    },
                    {
                        "type": "response.function_call_arguments.done",
                        **location,
                        "name": item["name"],
                        "arguments": item["arguments"],
                    },
                ]
            )
        if terminal == "completed":
            events.append(
                {"type": "response.output_item.done", "output_index": index, "item": item}
            )
    if terminal == "completed":
        events.append(
            {
                "type": "response.completed",
                "response": {
                    **response,
                    "status": "completed",
                    "output": output,
                    "usage": {
                        "input_tokens": 11,
                        "output_tokens": 7,
                        "total_tokens": 18,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            }
        )
    elif terminal == "failed":
        events.append(
            {
                "type": "response.failed",
                "response": {
                    **response,
                    "status": "failed",
                    "output": [_responses_message(stage, text, status="incomplete")],
                    "error": {"code": "server_error", "message": _RESPONSES_FAILED_ERROR},
                },
            }
        )
    return [{**event, "sequence_number": index} for index, event in enumerate(events)]


def _responses_wire(event: dict[str, Any]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def _verify_responses_records(
    records: list[dict[str, Any]],
    *,
    workspace: Path,
    mode: str,
    final: str,
    stage: str,
    require_closed: bool = False,
) -> dict[str, Any]:
    """Replay request/transport evidence independently of displayed UI strings."""
    if (
        not records
        or len(records) > 512
        or not all(isinstance(record, dict) for record in records)
        or _responses_private_text(records)
    ):
        raise ValueError("invalid, unbounded or draft-contaminated Responses log")
    times = [record.get("observed_ns") for record in records]
    if any(type(value) is not int for value in times) or times != sorted(times):
        raise ValueError("Responses log lacks ordered monotonic observations")
    auxiliary = [r for r in records if r["marker"] == "responses-auxiliary"]
    if require_closed and not auxiliary:
        raise ValueError("Responses small-model route has no actual request evidence")
    for request in auxiliary:
        if (
            request["path"] not in {"/v1/responses", "/v1/chat/completions"}
            or request["body"].get("model") != _RESPONSES_AUX_MODEL
        ):
            raise ValueError("unowned auxiliary route in Responses log")
    requests = [r for r in records if r["marker"] == "responses-main-request"]
    count = 3 if stage == "final" else 2
    if len(requests) != count or len(requests) + len(auxiliary) > _RETRY_MAX_REQUESTS:
        raise ValueError("Responses main request count/replay mismatch")
    for index, request in enumerate(requests, 1):
        body = request["body"]
        if (
            request["request"] != index
            or request["path"] != "/v1/responses"
            or body.get("model") != _RESPONSES_MODEL
            or body.get("stream") is not True
            or "messages" in body
            or body.get("previous_response_id") is not None
            or body.get("conversation") is not None
        ):
            raise ValueError("Responses main route/identity mismatch")
        _responses_read_schema(body)
        _responses_history(
            body.get("input"),
            workspace=workspace,
            mode=mode,
            stage="fresh" if index == 1 else "final" if index == 3 else "pre_fault",
        )
        if {k: v for k, v in body.items() if k != "input"} != {
            k: v for k, v in requests[0]["body"].items() if k != "input"
        }:
            raise ValueError("Responses settings changed across requests")
    explicit = mode in _RESPONSES_EXPLICIT_MODES
    if stage == "final" and not explicit and requests[1]["body"] != requests[2]["body"]:
        raise ValueError("Responses HTTP retry is not the same request")
    expected = [
        "responses-main-request",
        "responses-tool-issued",
        "responses-main-request",
        "responses-tool-verified",
        "responses-failure-injected",
    ]
    fault = _RESPONSES_RETRY_SCENARIOS[mode]
    if type(fault) is int:
        expected.append("responses-http-error-sent")
    if stage == "final":
        expected.extend(
            [
                "responses-main-request",
                *(["responses-explicit-continuation"] if explicit else []),
                "responses-request-verified",
                "responses-final-sent",
            ]
        )
    if require_closed:
        expected.append("responses-provider-closed")
    semantic = [
        r
        for r in records
        if r["marker"] not in {"responses-auxiliary", "responses-wire-event", "responses-wire-end"}
    ]
    if [r["marker"] for r in semantic] != expected:
        raise ValueError("Responses event order/count mismatch")
    current_request = 0
    stream_allowed = False
    for record in records:
        marker = record["marker"]
        if marker == "responses-main-request":
            current_request = record["request"]
            stream_allowed = current_request == 1
        elif marker == "responses-failure-injected":
            stream_allowed = explicit
        elif marker == "responses-request-verified":
            stream_allowed = True
        elif marker in {"responses-wire-event", "responses-wire-end"}:
            if record.get("request") != current_request or not stream_allowed:
                raise ValueError("Responses output precedes its owning request/verification")
            if marker == "responses-wire-end":
                stream_allowed = False
    issued = next(r for r in records if r["marker"] == "responses-tool-issued")
    if issued.get("call") != _responses_call():
        raise ValueError("Responses issued call identity mismatch")
    proof = _responses_read_proof(workspace, issued["issued_ns"])
    verified = next(r for r in records if r["marker"] == "responses-tool-verified")
    if verified.get("proof") != proof or proof["completed_ns"] > verified["observed_ns"]:
        raise ValueError("Responses read proof changed after verification")
    injected = next(r for r in records if r["marker"] == "responses-failure-injected")
    if injected.get("mode") != mode or injected.get("status") != (
        fault if type(fault) is int else 200
    ):
        raise ValueError("Responses injected failure/status mismatch")
    if type(fault) is int:
        sent = next(r for r in records if r["marker"] == "responses-http-error-sent")
        if sent.get("status") != fault or sent.get("request") != 2:
            raise ValueError("Responses HTTP error was not sent on the post-read request")
    stages = {1: ("read", _RESPONSES_PRELUDE, "completed")}
    if explicit:
        stages[2] = ("fault", _RESPONSES_PARTIAL[mode], "failed" if fault else None)
    if stage == "final":
        stages[3] = ("final", f"{_RETRY_RESUMED}\n{final}", "completed")
        sent = next(r for r in records if r["marker"] == "responses-final-sent")
        if sent.get("text") != final or sent.get("request") != 3:
            raise ValueError("Responses final sent without its recovered request")
    wire = [r for r in records if r["marker"] in {"responses-wire-event", "responses-wire-end"}]
    if any(record.get("request") not in stages for record in wire):
        raise ValueError("unexpected Responses stream on an HTTP failure or auxiliary request")
    for number, (name, text, terminal) in stages.items():
        events = [
            r["event"]
            for r in wire
            if r["marker"] == "responses-wire-event" and r["request"] == number
        ]
        wanted = _responses_events(stage=name, text=text, terminal=terminal)
        if events != wanted:
            raise ValueError("Responses typed stream is incomplete, duplicated or Chat-shaped")
        ends = [r for r in wire if r["marker"] == "responses-wire-end" and r["request"] == number]
        actual = sum(len(_responses_wire(event)) for event in events)
        disconnected = number == 2 and mode == "responses_tool_disconnect"
        if (
            len(ends) != 1
            or ends[0].get("actual_bytes") != actual
            or ends[0].get("declared_bytes") != actual + (64 if disconnected else 0)
            or ends[0].get("disconnected") is not disconnected
        ):
            raise ValueError("Responses HTTP framing/closure proof mismatch")
    if require_closed:
        closed = semantic[-1]
        if (
            closed.get("requests") != 0
            or closed.get("handlers") != 0
            or closed.get("main_requests") != 3
            or type(closed.get("pid")) is not int
        ):
            raise ValueError("Responses provider workers were not stopped and joined")
    return {
        "main_requests": count,
        "auxiliary_requests": len(auxiliary),
        "routes": [
            {"model": r["body"]["model"], "path": r["path"]} for r in [*requests, *auxiliary]
        ],
        "read_proof": proof,
        "issued_ns": issued["issued_ns"],
    }


def _record_retry_read(workspace: Path, payload: dict[str, Any]) -> bool:
    """Record observed PostToolUse input/result, never an invented tool call ID.

    This is a synchronous, explicitly configured user-scope hook in a private
    fixture HOME. Do not use hook `once`: duplicate execution must stay visible.
    """
    arguments = payload.get("tool_input")
    if (
        payload.get("event") != "PostToolUse"
        or payload.get("tool_name") != "read_file"
        or not isinstance(arguments, dict)
        or arguments.get("path") != _RETRY_SAMPLE
    ):
        return False
    record = {
        "event": "PostToolUse",
        "tool_name": "read_file",
        "tool_input": arguments,
        # ApprovalHooks supplies result, not HookPayload's tool_output field.
        # Retain unsuccessful/missing results too; the provider must reject them.
        "result": payload.get("result"),
        "completed_ns": time.monotonic_ns(),
    }
    path = workspace / _RETRY_TOOL_LOG
    encoded = json.dumps(record, sort_keys=True) + "\n"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("retry hook proof must be a regular private file")
    size = path.stat().st_size if path.exists() else 0
    if size + len(encoded.encode()) > _RETRY_MAX_HOOK:
        raise ValueError("retry hook proof exceeds its bound")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(encoded)
    return True


class _EightSubagentJourney:
    """One opt-in journey per server, with bounded, cross-group phase barriers."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.arrived: dict[str, set[str]] = {"read": set(), "complete": set()}
        self.finished: dict[str, list[str]] = {"read": [], "complete": []}
        self.error: str | None = None

    def fail(self, message: str) -> None:
        with self.condition:
            self.error = self.error or message
            self.condition.notify_all()

    def enter(self, child: str, phase: str, *, timeout: float) -> None:
        with self.condition:
            if child not in _EIGHT_SUBAGENT_ORDER or child in self.arrived[phase]:
                self.fail(f"unexpected or duplicate eight-child {phase}: {child}")
            else:
                self.arrived[phase].add(child)
                self.condition.notify_all()

            def ready() -> bool:
                completed = len(self.finished[phase])
                return self.error is not None or (
                    len(self.arrived[phase]) == len(_EIGHT_SUBAGENT_ORDER)
                    and completed < len(_EIGHT_SUBAGENT_ORDER)
                    and _EIGHT_SUBAGENT_ORDER[completed] == child
                )

            if not self.condition.wait_for(ready, timeout=timeout):
                self.fail(f"timed out waiting for eight-child {phase}: {child}")
            if self.error is not None:
                raise ValueError(self.error)

    def finish(self, child: str, phase: str) -> None:
        with self.condition:
            self.finished[phase].append(child)
            self.condition.notify_all()

    def completion_delay(self, seconds: float) -> None:
        """Keep pacing interruptible when a client or the server exits early."""
        with self.condition:
            self.condition.wait_for(lambda: self.error is not None, timeout=seconds)
            if self.error is not None:
                raise ValueError(self.error)

    def parent_evidence(self, *, timeout: float) -> dict[str, Any]:
        with self.condition:
            if not self.condition.wait_for(
                lambda: (
                    self.error is not None
                    or len(self.finished["complete"]) == len(_EIGHT_SUBAGENT_ORDER)
                ),
                timeout=timeout,
            ):
                self.fail("parent finished without all eight child completions")
            if self.error is not None:
                raise ValueError(self.error)
            return {
                "overlap_children": len(self.arrived["read"]),
                "issued_order": list(self.finished["read"]),
                "completion_order": list(self.finished["complete"]),
            }


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    # Request workers are explicitly owned and joined, never abandoned as daemons.
    daemon_threads = False
    # Admit the fixture's eight-client burst plus its parent/title requests.
    request_queue_size = len(_EIGHT_SUBAGENT_ORDER) + 2

    def __init__(self, *args, **kwargs) -> None:
        # TCPServer may call server_close itself when bind/activation fails.
        self.eight_subagents = _EightSubagentJourney()
        self.retry = _RetryJourney()
        self.responses_retry = _ResponsesRetryJourney()
        self.approval = _ApprovalJourney()
        self.ux_lock = threading.Lock()
        self.ux_retry_count = 0
        self.ux_cache_requests = 0
        self._requests_lock = threading.Lock()
        self._requests: set[socket.socket] = set()
        self._handlers: list[threading.Thread] = []
        self._closing = False
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address) -> None:
        # Retain ownership through thread startup, so close cannot miss a worker
        # whose socket was admitted but whose thread was not registered yet.
        with self._requests_lock:
            bounded = self.RequestHandlerClass.scenario in {
                *_RETRY_SCENARIOS,
                *_RESPONSES_RETRY_SCENARIOS,
                *_APPROVAL_SCENARIOS,
            }
            if self._closing or (bounded and len(self._handlers) >= _RETRY_MAX_REQUESTS):
                self.shutdown_request(request)
                return
            if bounded:
                request.settimeout(10.0)
            self._requests.add(request)
            worker = threading.Thread(
                target=self.process_request_thread,
                args=(request, client_address),
                name="fake-openai-request",
                daemon=False,
            )
            self._handlers.append(worker)
            try:
                worker.start()
            except BaseException:
                self._requests.discard(request)
                self._handlers.remove(worker)
                with suppress(OSError):
                    self.shutdown_request(request)
                raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._requests_lock:
                self._requests.discard(request)

    def server_close(self) -> None:
        self.eight_subagents.fail("fixture server closed")
        with self._requests_lock:
            self._closing = True
            requests = tuple(self._requests)
            handlers = tuple(self._handlers)
        # Closing only the listener or aborting barriers leaves accepted sockets
        # stuck in header/body reads. Interrupt them before joining handlers.
        for request in requests:
            with suppress(OSError):
                request.shutdown(socket.SHUT_RDWR)
            with suppress(OSError):
                request.close()
        super().server_close()
        for worker in handlers:
            worker.join()
        with self._requests_lock:
            self._requests.clear()
            self._handlers.clear()


class _Handler(BaseHTTPRequestHandler):
    response_text: str = "fixture response"
    log_file: Path | None = None
    scenario: str = "single"
    subagent_delay: float = 0.0
    stream_delay: float = 0.0
    stream_lines: int = 2
    retry_workspace: Path | None = None
    approval_workspace: Path | None = None
    mcp_oauth_peer: Any = None
    log_lock = threading.Lock()

    def handle(self) -> None:
        try:
            super().handle()
        except OSError:
            if not getattr(self.server, "_closing", False):
                raise

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        if self.scenario == "sandbox_provider_native":
            from tests.fixtures.provider_native_peer import handle

            handle(self)
            return
        if self.scenario == "sandbox_provider_legacy":
            from tests.fixtures.provider_legacy_peer import handle

            handle(self)
            return
        if self.scenario == "sandbox_copilot_tool":
            self._handle_copilot()
            return
        if self.scenario in _RESPONSES_RETRY_SCENARIOS:
            self._handle_responses_post()
            return
        if self.scenario in {*_RETRY_SCENARIOS, *_APPROVAL_SCENARIOS}:
            try:
                journey = (
                    self.server.approval
                    if self.scenario in _APPROVAL_SCENARIOS
                    else self.server.retry
                )
                journey.admit()
                length = int(self.headers.get("content-length") or 0)
                if not 0 < length <= _RETRY_MAX_BODY:
                    raise ValueError("retry fixture requires a bounded request body")
            except ValueError as exc:
                self.close_connection = True
                self._send_error(str(exc))
                return
        length = int(self.headers.get("content-length") or 0)
        raw_body = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            body: dict[str, Any] = json.loads(raw_body)
        except json.JSONDecodeError:
            body = {"raw_body": raw_body}

        self._write_log(body)

        if self.scenario in _APPROVAL_SCENARIOS:
            self._handle_approval_scenario(body)
            return

        if self.scenario == _UX_SCENARIO:
            self._handle_ux_script(body)
            return

        if self.scenario in _RETRY_SCENARIOS:
            self._handle_retry_scenario(body)
            return

        if self.scenario == "sandbox_memory_tool":
            self._handle_sandbox_memory(body)
            return
        if self.scenario == "sandbox_package_refresh":
            self._handle_package_refresh(body)
            return
        if self.scenario == "sandbox_mcp_oauth":
            self._handle_mcp_oauth(body)
            return
        if self.scenario == "sandbox_compaction_tool":
            self._handle_sandbox_compaction(body)
            return
        if self.scenario in {"agent_sandbox_worktree", "agent_sandbox_background"}:
            self._handle_agent_sandbox_worktree(body)
            return
        if self.scenario == "native_sandbox_graph":
            self._handle_native_sandbox_graph(body)
            return
        if self.scenario == "sandbox_catalog_transfer":
            self._handle_catalog_transfer(body)
            return
        if self.scenario in {
            "sandbox_gateway_tool",
            "sandbox_selective_tool",
            "sandbox_http2_tool",
            "sandbox_gateway_h2_tool",
            "sandbox_h2_connect_tool",
            "sandbox_trailers_tool",
            "sandbox_http2_phase_tool",
            "sandbox_websocket_tool",
            "sandbox_websocket_entries_tool",
            "sandbox_websocket_phase_tool",
            "sandbox_websocket_plain_tool",
            "sandbox_npm_tool",
            "sandbox_sigv4_tool",
        }:
            self._handle_network_client(body)
            return

        if self.path.rstrip("/").endswith("/responses") and self.scenario == "single":
            self._send_response(body)
            return

        if self.path.rstrip("/").endswith("/responses") and self.scenario in {
            "streaming_tool_queue",
            "init_project_tool",
            "command_policy_tool",
            "statusline_config_tool",
            "sandbox_workspace_tool",
            "sandbox_skill_tool",
            "sandbox_durable_tool",
        }:
            self._handle_command_responses(body)
            return

        if self.scenario in _TOOL_SCENARIOS:
            if not body.get("tools"):
                self._send_json(self._chat_completion(body, self.response_text))
                return
            if (
                self.scenario == "sandbox_workspace_tool"
                and "KODER_BRIDGE_SOURCE" in _ux_user_text(body.get("messages"))
                and self._request_has_tool_output(body)
                and not any(
                    item.get("role") == "tool"
                    and item.get("tool_call_id") == "call_bridge_source_write"
                    for item in body.get("messages", [])
                )
            ):
                if body.get("stream"):
                    self._send_tool_call_stream(body)
                else:
                    self._send_json(self._tool_call_completion(body))
                return
            if self.scenario == "sandbox_skill_tool" and _ux_tool_rounds(body.get("messages")) == 1:
                if body.get("stream"):
                    self._send_tool_call_stream(body)
                else:
                    self._send_json(self._tool_call_completion(body))
                return
            if self.scenario in {
                "sandbox_workspace_tool",
                "sandbox_skill_tool",
                "sandbox_durable_tool",
            } and self._request_has_tool_output(body):
                content = self._sandbox_completion_text(body)
                if body.get("stream"):
                    self._send_text_stream(body, content=content)
                else:
                    self._send_json(self._chat_completion(body, content))
                return
            if self.scenario == "streaming_subagent_tool":
                self._handle_subagent_tool_scenario(body)
                return
            if (
                self.scenario
                in {"remember_memory_tool", "init_project_tool", "statusline_config_tool"}
                and _ux_tool_rounds(body.get("messages")) == 1
            ):
                if body.get("stream"):
                    self._send_tool_call_stream(body)
                else:
                    self._send_json(self._tool_call_completion(body))
                return
            if self.scenario == "streaming_tool_error" and self._request_has_tool_output(body):
                self._send_error(self.response_text)
                return
            if body.get("stream"):
                if self._request_has_tool_output(body):
                    self._send_text_stream(body)
                else:
                    self._send_tool_call_stream(body)
                return
            if self._request_has_tool_output(body):
                self._send_json(self._chat_completion(body, self.response_text))
            else:
                self._send_json(self._tool_call_completion(body))
            return

        if body.get("stream"):
            self._send_text_stream(body)
        else:
            self._send_json(self._chat_completion(body, self.response_text))

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        if self.scenario == "sandbox_copilot_tool":
            self._handle_copilot()
        else:
            self._send_error("unexpected fixture GET", status=404)

    @classmethod
    def _copilot_plan(cls, body: dict[str, Any]) -> tuple[str, str | dict]:
        if not body.get("tools"):
            return "auxiliary", "Copilot fixture auxiliary request"
        prompt = _ux_user_text(body.get("messages"))
        stage = next(
            (
                name
                for name in ("BOOTSTRAP", "FIRST", "REBIND")
                if "KODER_COPILOT_" + name in prompt
            ),
            None,
        )
        if stage is None:
            raise ValueError("Copilot tool request lacks its explicit scenario stage")
        command = (
            "printf copilot-workspace-proof > artifact.txt"
            if stage == "BOOTSTRAP"
            else "cat artifact.txt"
        )
        call = cls._function_tool_call(
            "call_copilot_" + stage.lower(), "exec_command", {"cmd": command}
        )
        messages = body.get("messages", [])
        if not any(
            m.get("role") == "tool" and m.get("tool_call_id") == call["id"] for m in messages
        ):
            if not cls._has_tool(body, "exec_command"):
                raise ValueError("Copilot fixture requires the actual workspace exec tool")
            return stage, call
        result = json.loads(
            cls._verified_tool_result(body, call["id"], "exec_command", expected=call)
        )
        expected = "" if stage == "BOOTSTRAP" else "copilot-workspace-proof"
        if result.get("exit_code") != 0 or result.get("output", "").strip() != expected:
            raise ValueError("Copilot fixture requires a successful real workspace result")
        return stage, "Copilot " + stage.lower() + " workspace verified"

    def _handle_copilot(self) -> None:
        journey = self.server.copilot
        try:
            length = int(self.headers.get("content-length") or 0)
            if not 0 <= length <= _RETRY_MAX_BODY:
                raise ValueError("Copilot fixture request exceeds its bound")
            body = json.loads(self.rfile.read(length)) if length else {}
            event = {"path": self.path, "method": self.command, "tls": self.connection.version()}
            if self.path == "/v1/device" and self.command == "POST":
                if journey.login_started or not body.get("client_id"):
                    raise ValueError("unexpected device login")
                journey.login_started = True
                self._write_eight_event("copilot-device", **event)
                self._send_json(
                    {
                        "device_code": "owned-device-code",
                        "user_code": "OWNED-CODE",
                        "verification_uri": journey.base + "/activate",
                        "interval": 0.01,
                        "expires_in": 60,
                    }
                )
                return
            if self.path == "/v1/access" and self.command == "POST":
                if (
                    not journey.login_started
                    or journey.access_issued
                    or body.get("device_code") != "owned-device-code"
                ):
                    raise ValueError("unexpected device exchange")
                journey.access_issued = True
                self._write_eight_event("copilot-access", **event)
                self._send_json({"access_token": _COPILOT_GITHUB_TOKENS[1]})
                return
            if self.path == "/v1/token" and self.command == "GET":
                if (
                    not journey.access_issued
                    or journey.renewed
                    or self.headers.get("Authorization") != "token " + _COPILOT_GITHUB_TOKENS[1]
                ):
                    raise ValueError("unexpected Copilot API exchange")
                journey.renewed = True
                self._write_eight_event("copilot-token", host_credential_matched=True, **event)
                self._send_json(journey.api_info(1))
                return
            if self.path != "/v1/chat/completions" or self.command != "POST":
                raise ValueError("unexpected Copilot fixture endpoint")
            stage, plan = self._copilot_plan(body)
            copilot = body.get("model") == "gpt-4.1"
            if copilot:
                journey.authenticate(self.headers, generation=int(journey.renewed))
                if stage == "BOOTSTRAP" or stage == "REBIND" and not journey.renewed:
                    raise ValueError("Copilot request is outside its login stage")
            elif body.get("model") != "koder-fixture" or stage not in {"BOOTSTRAP", "auxiliary"}:
                raise ValueError("Copilot model stage was answered by a bootstrap provider")
            if stage != "auxiliary":
                if isinstance(plan, dict):
                    if stage in journey.issued:
                        raise ValueError("Copilot workspace tool was replayed")
                    journey.issued.add(stage)
                else:
                    if stage not in journey.issued or stage in journey.completed:
                        raise ValueError("Copilot result was not issued or was replayed")
                    journey.completed.add(stage)
            self._write_eight_event(
                "copilot-model",
                **event,
                stage=stage,
                copilot=copilot,
                host_credential_matched=copilot,
                generation=int(journey.renewed),
                body=body,
            )
            if stage == "auxiliary" and not body.get("stream"):
                self._send_json(self._chat_completion(body, plan))
                return
            if not body.get("stream"):
                raise ValueError("Copilot acceptance requires a real SDK stream")
            if isinstance(plan, dict):
                delta = {"tool_calls": [{"index": 0, **plan}]}
                finish = "tool_calls"
            else:
                delta, finish = {"content": plan}, "stop"
            usage = {**self._stream_chunk(body, {}), "choices": [], "usage": _COPILOT_USAGE}
            self._send_sse(
                [
                    self._stream_chunk(body, {"role": "assistant"}),
                    self._stream_chunk(body, delta),
                    self._stream_chunk(body, {}, finish),
                    usage,
                ]
            )
            self._write_eight_event(
                "copilot-stream-complete",
                stage=stage,
                copilot=copilot,
                result=isinstance(plan, str),
                usage=_COPILOT_USAGE,
            )
        except (ValueError, TypeError, KeyError) as error:
            self._write_eight_event("copilot-rejected", reason=str(error))
            self._send_error(str(error))

    @staticmethod
    def _command_chat_body(body: dict[str, Any]) -> dict[str, Any]:
        """Project native Responses history onto the small command fixture script."""
        messages = []
        for item in body.get("input", []):
            kind = item.get("type")
            if kind == "function_call":
                call = {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                }
                if messages and messages[-1].get("tool_calls"):
                    messages[-1]["tool_calls"].append(call)
                else:
                    messages.append({"role": "assistant", "tool_calls": [call]})
            elif kind == "function_call_output":
                output = item["output"]
                if isinstance(output, list) and all(
                    isinstance(part, dict)
                    and part.get("type") in {"input_text", "text"}
                    and isinstance(part.get("text"), str)
                    for part in output
                ):
                    output = "".join(part["text"] for part in output)
                messages.append(
                    {"role": "tool", "tool_call_id": item["call_id"], "content": output}
                )
            elif "role" in item:
                messages.append(item)
        return {**body, "messages": messages}

    def _handle_sandbox_memory(self, body: dict[str, Any]) -> None:
        responses = self.path.rstrip("/").endswith("/responses")
        chat = self._command_chat_body(body) if responses else body
        model = body.get("model", "")
        if "memory-extract-fixture" in model:
            content = json.dumps(
                {
                    "rollout_slug": "tui-memory",
                    "rollout_summary": "User validates isolated runtime behavior.",
                    "raw_memory": "Use isolated runtime fixtures to test changes.",
                }
            )
        elif "memory-consolidate-fixture" in model:
            if not self._request_has_tool_output(chat):
                if responses:
                    self._handle_command_responses(body)
                else:
                    self._send_json(self._tool_call_completion(body))
                return
            content = self._sandbox_completion_text(chat)
            if content not in {
                "sandbox memory consolidation verified",
                "sandbox memory rejection verified",
            }:
                self._send_error(content)
                return
        else:
            instructions = json.dumps(body.get("instructions", "")) + json.dumps(
                [
                    item
                    for item in chat.get("messages", [])
                    if item.get("role") in {"system", "developer"}
                ]
            )
            content = (
                "restored memory summary reached model"
                if "memory-tui-proof" in instructions
                else "memory rollout recorded"
            )
        if responses:
            self._send_response(body, content=content)
        elif body.get("stream"):
            self._send_text_stream(body, content=content)
        else:
            self._send_json(self._chat_completion(body, content))

    def _handle_network_client(self, body: dict[str, Any]) -> None:
        responses = self.path.split("?", 1)[0].rstrip("/").endswith("/responses")
        chat = self._command_chat_body(body) if responses else body
        try:
            kind = {
                "sandbox_gateway_tool": "gateway",
                "sandbox_selective_tool": "connect",
                "sandbox_http2_tool": "http2",
                "sandbox_gateway_h2_tool": "gateway_h2",
                "sandbox_h2_connect_tool": "h2_connect",
                "sandbox_trailers_tool": "trailers",
                "sandbox_http2_phase_tool": "http2_phase",
                "sandbox_websocket_tool": "websocket",
                "sandbox_websocket_entries_tool": "websocket_entries",
                "sandbox_websocket_phase_tool": "websocket_phase",
                "sandbox_websocket_plain_tool": "websocket_plain",
                "sandbox_npm_tool": "npm",
                "sandbox_sigv4_tool": "sigv4",
            }[self.scenario]
            plan = self._network_client_plan(chat, kind=kind)
            if isinstance(plan, str):
                if responses:
                    self._send_response(body, content=plan)
                elif body.get("stream"):
                    self._send_text_stream(body, content=plan)
                else:
                    self._send_json(self._chat_completion(body, plan))
            elif responses:
                self._handle_command_responses(body)
            elif body.get("stream"):
                self._send_tool_call_stream(body)
            else:
                self._send_json(self._tool_call_completion(body))
        except (ValueError, TypeError, KeyError) as error:
            self._send_error(f"network client fixture failed: {error}")

    @classmethod
    def _npm_client_plan(cls, body: dict[str, Any]) -> str | list[dict[str, Any]]:
        prompt = _ux_user_text(body.get("messages"))
        phase = (
            "installed"
            if "KODER_NPM_INSTALLED" in prompt
            else "prepare"
            if "KODER_NPM_PREPARE" in prompt
            else None
        )
        if phase is None or not cls._has_tool(body, "exec_command"):
            raise ValueError("npm fixture requires its phase marker and exec_command")
        call = cls._function_tool_call(
            f"call_npm_{phase}", "exec_command", {"cmd": f"python3 npm_tui_verify.py {phase}"}
        )
        if not any(
            item.get("role") == "tool" and item.get("tool_call_id") == call["id"]
            for item in body.get("messages", [])
        ):
            return [call]
        result = json.loads(
            cls._verified_tool_result(body, call["id"], "exec_command", expected=call)
        )
        value = json.loads(result["output"])
        if result["exit_code"] != 0 or value["work"] != "npm-workspace-preserved":
            raise ValueError("npm workspace command failed or existing work changed")
        require = value["require"]
        if require["argv"] != ["node", "-e", 'process.stdout.write(require("@koder-test/probe"))']:
            raise ValueError("npm fixture did not execute the real Node require command")
        if phase == "prepare":
            if (
                require["exit_code"] == 0
                or "MODULE_NOT_FOUND" not in require["stderr"]
                or value["install_receipt_present"]
                or value["package_lock_present"]
            ):
                raise ValueError("npm fixture was already installed before operator SETUP")
            return "npm workspace prepared; package is not installed"
        install = value["install"]
        argv = install["argv"]
        if (
            install["kind"] != "install"
            or install["exit_code"] != 0
            or not install["fresh_cache"]
            or install["node_version"] != "v24.22.1"
            or install["npm_version"] != "11.19.1"
            or len(argv) != 4
            or argv[1:3] != ["install", "@koder-test/probe@1.0.0"]
            or not re.fullmatch(r"--registry=https://localhost:[1-9][0-9]*/", argv[3])
            or install["npm_config"]["npm_config_strict_ssl"] != "true"
            or install["ca_source"] != "DockerBackendControl.client_environment.NODE_EXTRA_CA_CERTS"
            or not re.fullmatch(r"[0-9a-f]{64}", install["runtime_ca_sha256"])
        ):
            raise ValueError(
                "npm install receipt lacks the real pinned client, TLS trust or successful install"
            )
        registry = argv[3].removeprefix("--registry=").rstrip("/")
        for path in ("/@koder-test%2fprobe", "/@koder-test/probe/-/probe-1.0.0.tgz"):
            if f"npm http fetch GET 200 {registry}{path}" not in install["stderr"]:
                raise ValueError(
                    "npm install lacks successful metadata and tarball HTTP observations"
                )
        if (
            require["exit_code"] != 0
            or require["stdout"].strip() != "installed-through-koder-proxy"
            or require["stderr"]
        ):
            raise ValueError("npm package export was not returned by the real Node require")
        blocked = value["run_request"]
        if (
            blocked["kind"] != "run"
            or blocked["argv"][1:] != ["view", "@koder-test/probe@1.0.0", "version", argv[3]]
            or blocked["exit_code"] == 0
            or not blocked["fresh_cache"]
            or not re.search(r"\b(?:E403|403)\b", blocked["stderr"])
        ):
            raise ValueError("npm RUN request was not denied after SETUP resealed")
        return "npm install and require verified: installed-through-koder-proxy; RUN network denied; workspace work preserved"

    @classmethod
    def _sigv4_client_plan(cls, body: dict[str, Any]) -> str | list[dict[str, Any]]:
        """Correlate each native client request with its observed HTTP result."""
        import hashlib

        prompt = _ux_user_text(body.get("messages"))
        stage = next(
            (
                name
                for name in ("proxy_get", "gateway_put")
                if f"KODER_SIGV4_{name.upper()}" in prompt
            ),
            None,
        )
        if stage is None or not cls._has_tool(body, "exec_command"):
            raise ValueError("SigV4 requires its request marker and exec_command")
        entry, kind = stage.split("_")
        call = cls._function_tool_call(
            f"call_sigv4_{stage}",
            "exec_command",
            {"cmd": f"python3 sigv4_client.py {entry} {kind}"},
        )
        if not any(
            item.get("role") == "tool" and item.get("tool_call_id") == call["id"]
            for item in body.get("messages", [])
        ):
            return [call]
        result = json.loads(
            cls._verified_tool_result(body, call["id"], "exec_command", expected=call)
        )
        value = json.loads(result["output"])
        payload = b"synthetic-s3-object\x00payload\xff\n" if kind == "put" else b""
        expected = {
            "client": "curl",
            "entry": entry,
            "kind": kind,
            "method": kind.upper(),
            "path": "/bucket/a//object%20name+part?q=space%20value&repeat=z&repeat=a&literal=%2B&blank=&plus=a+b&case="
            + entry
            + "-"
            + kind,
            "body_sha256": hashlib.sha256(payload).hexdigest(),
            "http_status": 200,
            "http_version": "1.1",
            "http_connect": 200 if entry == "proxy" else 0,
            "curl_exit_code": 0,
            "response": "sigv4-accepted",
            "stderr": "",
            "first_received": False,
            "aws_environment_absent": True,
            "authentication_input": "stdin config from runtime "
            + ("HTTPS_PROXY" if entry == "proxy" else "KODER_GATEWAY_ROUTES"),
            "proxy_bypassed": entry == "gateway",
            "ca_from": "SSL_CERT_FILE",
            "outer_ca": ".curlrc proxy-cacert" if entry == "proxy" else "SSL_CERT_FILE",
        }
        argv = value.get("curl_argv", [])
        if (
            result["exit_code"] != 0
            or any(value.get(key) != expected_value for key, expected_value in expected.items())
            or not isinstance(value.get("uid"), int)
            or len(argv) != 13
            or argv[:4] != ["curl", "--http1.1", "--path-as-is", "--cacert"]
            or not isinstance(argv[4], str)
            or not argv[4].startswith("/")
            or argv[5:]
            != [
                "--silent",
                "--show-error",
                "--max-time",
                "5",
                "--write-out",
                "\n%{http_code}|%{http_version}|%{http_connect}",
                "--config",
                "-",
            ]
            or not value.get("curl_version", "").startswith("curl ")
        ):
            raise ValueError(
                "SigV4 client lacks observed HTTP, body, TLS trust or runtime auth evidence"
            )
        return f"SigV4 {entry} {kind.upper()} response verified"

    @classmethod
    def _network_client_plan(
        cls, body: dict[str, Any], *, kind="gateway"
    ) -> str | list[dict[str, Any]]:
        """Verify the exact workspace client invocation and its observed HTTP response."""
        if not body.get("tools"):
            return f"{kind} auxiliary request"
        if kind == "npm":
            return cls._npm_client_plan(body)
        if kind == "sigv4":
            return cls._sigv4_client_plan(body)
        if kind == "http2_phase":
            return cls._http2_phase_plan(body)
        if kind == "websocket_phase":
            return cls._websocket_phase_plan(body)
        if f"KODER_{kind.upper()}_REQUEST" not in _ux_user_text(body.get("messages")):
            raise ValueError(f"{kind} request marker missing")
        suffix = {
            "websocket": " normal",
            "websocket_entries": " all",
            "websocket_plain": " all",
        }.get(kind, "")
        command = f"python3 {kind}_client.py" + suffix
        arguments = {"cmd": command}
        if "KODER_WAIT_FOR_APPROVAL" in _ux_user_text(body.get("messages")):
            # Keep the command attached while an interactive network approval is pending.
            arguments["yield_time_ms"] = 30000
        call = cls._function_tool_call(f"call_{kind}_request", "exec_command", arguments)
        if not cls._has_tool(body, "exec_command"):
            raise ValueError(f"{kind} workspace is missing exec_command")
        if not any(item.get("role") == "tool" for item in body.get("messages", [])):
            return [call]
        result = json.loads(
            cls._verified_tool_result(body, call["id"], "exec_command", expected=call)
        )
        if kind == "websocket_plain":
            output = json.loads(result["output"])
            entries = output["results"]
            names = ["proxy-connect", "gateway", "absolute"]
            if result["exit_code"] != 0 or [entry["entry"] for entry in entries] != names:
                raise ValueError("Plain WebSocket requires all three correlated entries")
            expected = {
                "http_status": 101,
                "messages": [
                    {"type": "text", "data": "websocket text 你好"},
                    {"type": "binary", "base64": "AAF3ZWJzb2NrZXT/"},
                    {"type": "text", "data": "fragment-with-ping"},
                ],
                "fragment_ping_pong": True,
                "closed": True,
                "close_code": 1000,
                "connection_attempts": 1,
                "automatic_reconnect": False,
                "origin_scheme": "http",
            }
            for entry in entries:
                if any(entry.get(key) != value for key, value in expected.items()) or entry.get(
                    "control_tls_version"
                ) not in {"TLSv1.2", "TLSv1.3"}:
                    raise ValueError(
                        "Plain WebSocket lacks observed TLS control, messages or close"
                    )
            return "Three plain WebSocket entries verified"
        if kind == "websocket_entries":
            cls._verify_websocket_entries_result(result)
            return "Four WebSocket entry messages and close verified"
        if kind == "websocket":
            output = json.loads(result["output"])
            expected = {
                "client": "websockets.asyncio.client.connect",
                "kind": "normal",
                "path": "/allowed/websocket?case=normal",
                "exit_code": 0,
                "http_status": 101,
                "inner_alpn": "http/1.1",
                "messages": [
                    {"type": "text", "data": "websocket text 你好"},
                    {"type": "binary", "base64": "AAF3ZWJzb2NrZXT/"},
                    {"type": "text", "data": "fragment-with-ping"},
                ],
                "fragment_ping_pong": True,
                "fragment_count": 3,
                "closed": True,
                "close_code": 1000,
                "proxy_bypassed": False,
                "connection_attempts": 1,
                "automatic_reconnect": False,
            }
            if result["exit_code"] != 0 or any(
                output.get(key) != value for key, value in expected.items()
            ):
                raise ValueError(
                    "WebSocket client did not provide observed handshake, frames and close"
                )
            return "WebSocket workspace messages and close verified"
        if kind == "trailers":
            import base64
            import hashlib

            output = json.loads(result["output"])

            def digest(value):
                return (
                    "sha-256=:"
                    + base64.b64encode(hashlib.sha256(value.encode()).digest()).decode()
                    + ":"
                )

            valid = (
                result["exit_code"] == output["exit_code"] == 0
                and output["client"] == "python-h2"
                and output["http_status"] == 200
                and output["http_version"] == "2"
                and output["response"] == "trailers-tui-response"
                and output["proxy_bypassed"] is False
                and "content-digest" not in dict(output["response_headers"])
                and dict(output["request_trailers"]).get("content-digest") == digest(output["body"])
                and dict(output["response_trailers"]).get("content-digest")
                == digest(output["response"])
            )
            if not valid:
                raise ValueError("trailer client did not provide the observed independent digests")
            return "trailers workspace response verified"
        expected = {"status": 200, "body": f"{kind}-tui-response"}
        if kind in {"http2", "gateway_h2", "h2_connect"}:
            expected["version"] = "2"
        output = json.loads(result["output"])
        if kind == "h2_connect":
            # curl 8.14's H2 proxy path leaves CURLINFO_HTTP_CONNECTCODE unset.
            if output.get("connect_status") not in {0, 200}:
                raise ValueError("proxy CONNECT failed")
            expected.update(connect_status=output["connect_status"], proxy_used=1)
        if result["exit_code"] != 0 or output != expected:
            raise ValueError(f"{kind} client failed or returned a different HTTP response")
        return f"{kind} workspace response verified"

    @staticmethod
    def _verify_websocket_entries_result(result):
        """Require observed handshake, messages and normal close for every entry."""
        output = json.loads(result["output"])
        entries = output["results"]
        names = ("gateway-h1", "gateway-h2", "inner-h2", "outer-h2-inner-h2")
        if result["exit_code"] != 0 or [entry["entry"] for entry in entries] != list(names):
            raise ValueError("WebSocket entries require all four correlated results")
        expected_messages = [
            {"type": "text", "data": "websocket text 你好"},
            {"type": "binary", "base64": "AAF3ZWJzb2NrZXT/"},
            {"type": "text", "data": "fragment-with-ping"},
        ]
        for entry in entries:
            h1 = entry["entry"] == "gateway-h1"
            expected = {
                "kind": "normal",
                "http_status": 101 if h1 else 200,
                "alpn": "http/1.1" if h1 else "h2",
                "messages": expected_messages,
                "fragment_ping_pong": True,
                "closed": True,
                "close_code": 1000,
                "connection_attempts": 1,
                "automatic_reconnect": False,
            }
            valid = all(entry.get(key) == value for key, value in expected.items())
            if not h1:
                headers = {name.lower() for name, _ in entry["response_headers"]}
                valid = (
                    valid
                    and 1 in entry["settings_received"]
                    and entry["enable_connect_observed_before_request"] is True
                    and entry["sent_masked_frames"] > 0
                    and entry["end_stream_sent_after_close"] is True
                    and entry["end_stream_received"] is True
                    and entry["stream_reset"] is None
                    and not {"connection", "upgrade", "sec-websocket-accept"} & headers
                )
            if entry["entry"] in {"inner-h2", "outer-h2-inner-h2"}:
                valid = (
                    valid
                    and entry["http_connect"] == 200
                    and entry["outer_alpn"]
                    == ("http/1.1" if entry["entry"] == "inner-h2" else "h2")
                )
            if entry["entry"] == "outer-h2-inner-h2":
                valid = (
                    valid
                    and entry["outer_connect_header_names"]
                    == [":method", ":authority", "proxy-authorization"]
                    and entry["outer_end_stream_sent"] is True
                )
            if not valid:
                raise ValueError("WebSocket entries lack observed protocol, messages or close")

    @classmethod
    def _websocket_phase_plan(cls, body):
        text = _ux_user_text(body.get("messages"))
        stage = next(
            (
                name
                for name in ("restored", "maintained", "initial")
                if "KODER_WEBSOCKET_PHASE_" + name.upper() in text
            ),
            None,
        )
        if stage is None or not cls._has_tool(body, "exec_command"):
            raise ValueError("WebSocket phase request is missing its stage or tool")
        call = cls._function_tool_call(
            "call_websocket_phase_" + stage,
            "exec_command",
            {"cmd": "python3 websocket_phase_client.py " + stage},
        )
        requested = any(
            candidate.get("id") == call["id"]
            for message in body.get("messages", [])
            if message.get("role") == "assistant"
            for candidate in message.get("tool_calls", [])
        )
        if not requested:
            return [call]
        result = json.loads(
            cls._verified_tool_result(body, call["id"], "exec_command", expected=call)
        )
        value = json.loads(result["output"])
        expected = {
            "stage": stage,
            "setup_count": 1 if stage == "initial" else 2,
            "work": "workspace change",
        }
        if any(value.get(key) != content for key, content in expected.items()):
            raise ValueError("WebSocket phase result did not preserve stage, setup count or work")
        cls._verify_websocket_entries_result(result)
        return "WebSocket " + stage + " workspace verified"

    @classmethod
    def _http2_phase_plan(cls, body):
        text = _ux_user_text(body.get("messages"))
        stage = next(
            (
                name
                for name in ("restored", "maintained", "initial")
                if "KODER_HTTP2_PHASE_" + name.upper() in text
            ),
            None,
        )
        if stage is None or not cls._has_tool(body, "exec_command"):
            raise ValueError("HTTP2 phase request is missing its stage or tool")
        call = cls._function_tool_call(
            "call_http2_phase_" + stage,
            "exec_command",
            {"cmd": "python3 http2_phase_client.py " + stage},
        )
        requested = any(
            candidate.get("id") == call["id"]
            for message in body.get("messages", [])
            if message.get("role") == "assistant"
            for candidate in message.get("tool_calls", [])
        )
        if not requested:
            return [call]
        result = json.loads(
            cls._verified_tool_result(body, call["id"], "exec_command", expected=call)
        )
        value = json.loads(result["output"])
        if result["exit_code"] != 0 or value != {
            "stage": stage,
            "setup_count": 1 if stage == "initial" else 2,
            "work": "workspace change",
            "http_status": 200,
            "http_version": "2",
            "response": "http2-phase-response",
            "trailers_verified": True,
        }:
            raise ValueError("HTTP2 phase result did not preserve protocol, setup count or work")
        return "HTTP2 " + stage + " workspace verified"

    def _handle_catalog_transfer(self, body: dict[str, Any]) -> None:
        responses = self.path.split("?", 1)[0].rstrip("/").endswith("/responses")
        chat = self._command_chat_body(body) if responses else body
        try:
            plan = self._catalog_transfer_plan(chat)
            if isinstance(plan, str):
                if responses:
                    self._send_response(body, content=plan)
                elif body.get("stream"):
                    self._send_text_stream(body, content=plan)
                else:
                    self._send_json(self._chat_completion(body, plan))
            elif responses:
                self._handle_command_responses(body)
            elif body.get("stream"):
                self._send_tool_call_stream(body)
            else:
                self._send_json(self._tool_call_completion(body))
        except (ValueError, TypeError, KeyError) as error:
            self._send_error(f"catalog transfer fixture failed: {error}")

    @classmethod
    def _catalog_transfer_plan(cls, body: dict[str, Any]) -> str | list[dict[str, Any]]:
        """Complete each native turn only from its exact file or delegation result."""
        if not body.get("tools"):
            return "catalog transfer auxiliary request"
        prompt = _ux_user_text(body.get("messages"))
        phases = [
            name for name in ("SOURCE", "TARGET", "RECEIVED") if f"KODER_CATALOG_{name}" in prompt
        ]
        if len(phases) != 1:
            raise ValueError("expected one catalog transfer phase marker")
        phase = phases[0].lower()
        child = "source" if phase == "source" else "target"
        path, expected_text = {
            "source": ("source.txt", "saved-catalog-output"),
            "target": ("keep.txt", "target original"),
            "received": (
                "inputs/artifacts/dddddddddddddddddddddddddddddddd/payload",
                "saved-catalog-output",
            ),
        }[phase]
        instructions = json.dumps(body.get("instructions", "")) + json.dumps(
            [
                item
                for item in body.get("messages", [])
                if item.get("role") in {"system", "developer"}
            ]
        )
        completion = f"catalog {phase} verified"
        if "CATALOG_TRANSFER_ENTRY" in instructions:
            call = cls._function_tool_call(
                f"call_catalog_{phase}_delegate",
                f"open_{child}",
                {"input": f"Read {path}. KODER_CATALOG_{phase.upper()}"},
            )
            expected_result = completion
        elif f"CATALOG_TRANSFER_{child.upper()}" in instructions:
            call = cls._function_tool_call(
                f"call_catalog_{phase}_read",
                "read_file",
                {"path": path, "offset": None, "limit": None},
            )
            expected_result = f"     1|{expected_text}"
        else:
            raise ValueError("catalog phase reached the wrong native participant")
        name = call["function"]["name"]
        if not cls._has_tool(body, name):
            raise ValueError(f"catalog participant is missing {name}")
        messages = body.get("messages", [])
        latest_user = max(
            (index for index, item in enumerate(messages) if item.get("role") == "user"),
            default=-1,
        )
        current = {**body, "messages": messages[latest_user + 1 :]}
        if not any(item.get("role") == "tool" for item in current["messages"]):
            return [call]
        result = cls._verified_tool_result(current, call["id"], name, expected=call)
        if result != expected_result:
            raise ValueError(f"catalog {phase} result differs from the requested content")
        return completion

    def _handle_native_sandbox_graph(self, body: dict[str, Any]) -> None:
        responses = self.path.split("?", 1)[0].rstrip("/").endswith("/responses")
        chat = self._command_chat_body(body) if responses else body
        instructions = json.dumps(body.get("instructions", "")) + json.dumps(
            [
                item
                for item in chat.get("messages", [])
                if item.get("role") in {"system", "developer"}
            ]
        )
        content = None
        if not body.get("tools"):
            content = "native fixture"
        elif "NATIVE_GRAPH_WRITER" in instructions:
            if "native child verified" not in json.dumps(chat):
                self._send_error("writer did not receive the delegated result")
                return
            content = (
                "native writer continued"
                if "Continue as writer" in json.dumps(chat)
                else "native graph writer verified"
            )
        elif self._request_has_tool_output(chat):
            try:
                if "NATIVE_GRAPH_WORKER" in instructions:
                    expected = self._function_tool_call(
                        "call_native_effect",
                        "exec_command",
                        {"cmd": "cat packet.txt; printf native-once >> result.txt; cat result.txt"},
                    )
                    result = json.loads(
                        self._verified_tool_result(
                            chat, "call_native_effect", "exec_command", expected=expected
                        )
                    )
                    if (
                        result.get("exit_code") != 0
                        or result.get("output", "").strip() != "native-packetnative-once"
                    ):
                        raise ValueError("native child effect or manifest output is incorrect")
                    content = "native child verified"
                else:
                    result = self._verified_tool_result(
                        chat,
                        "call_native_delegate",
                        "ask_worker",
                        expected=self._function_tool_call(
                            "call_native_delegate",
                            "ask_worker",
                            {"input": "Read the packet and write once."},
                        ),
                    )
                    if result != "native child verified":
                        raise ValueError("parent did not receive the native child result")
            except (ValueError, TypeError, AttributeError) as error:
                self._send_error(f"native graph fixture failed: {error}")
                return
        if content is None:
            if responses:
                self._handle_command_responses(body)
            elif body.get("stream"):
                self._send_tool_call_stream(body)
            else:
                self._send_json(self._tool_call_completion(body))
        elif responses:
            self._send_response(body, content=content)
        elif body.get("stream"):
            self._send_text_stream(body, content=content)
        else:
            self._send_json(self._chat_completion(body, content))

    def _handle_agent_sandbox_worktree(self, body: dict[str, Any]) -> None:
        responses = self.path.rstrip("/").endswith("/responses")
        chat = self._command_chat_body(body) if responses else body
        instructions = json.dumps(body.get("instructions", "")) + json.dumps(
            [
                item
                for item in chat.get("messages", [])
                if item.get("role") in {"system", "developer"}
            ]
        )
        child = "WORKTREE_SANDBOX_REVIEWER" in instructions
        if not body.get("tools"):
            content = "worktree fixture"
        elif self._request_has_tool_output(chat):
            try:
                if child:
                    expected = self._function_tool_call(
                        "call_agent_sandbox_effect",
                        "exec_command",
                        {
                            "cmd": "cat ../packet.txt; printf child-once >> result.txt; cat result.txt"
                        },
                    )
                    result = json.loads(
                        self._verified_tool_result(
                            chat, "call_agent_sandbox_effect", "exec_command", expected=expected
                        )
                    )
                    if (
                        result.get("exit_code") != 0
                        or result.get("output", "").strip() != "agent-owned-packetchild-once"
                    ):
                        raise ValueError(
                            "child did not execute exactly once in its configured workspace"
                        )
                    content = "worktree sandbox continuation verified"
                else:
                    result = json.loads(
                        self._verified_tool_result(
                            chat,
                            "call_agent_sandbox_spawn",
                            "agent_tool",
                            expected=self._tool_call_payload(chat),
                        )
                    )
                    if self.scenario == "agent_sandbox_background":
                        if result.get("status") != "async_launched" or not result.get("agent_id"):
                            raise ValueError("parent did not receive a background agent identity")
                        content = "background child session: subagent-" + result["agent_id"]
                    else:
                        if result.get("status") != "awaiting_approval" or not result.get(
                            "session_id"
                        ):
                            raise ValueError(
                                "parent did not receive an explicit paused child result"
                            )
                        content = "worktree child paused: " + result["session_id"]
            except (ValueError, TypeError, AttributeError) as error:
                self._send_error(f"agent sandbox fixture failed: {error}")
                return
        else:
            if child and (
                not self._has_tool(body, "exec_command") or self._has_tool(body, "run_shell")
            ):
                self._send_error("child workspace tool surface is incorrect")
                return
            if responses:
                self._handle_command_responses(body)
            elif body.get("stream"):
                self._send_tool_call_stream(body)
            else:
                self._send_json(self._tool_call_completion(body))
            return
        if responses:
            self._send_response(body, content=content)
        elif body.get("stream"):
            self._send_text_stream(body, content=content)
        else:
            self._send_json(self._chat_completion(body, content))

    def _handle_sandbox_compaction(self, body: dict[str, Any]) -> None:
        if not body.get("tools"):
            if self.path.rstrip("/").endswith("/responses"):
                self._send_response(body, content="compaction fixture")
            else:
                self._send_json(self._chat_completion(body, "compaction fixture"))
            return
        items = body.get("input", [])
        text = json.dumps(items)
        marker = {
            "type": "compaction",
            "id": "cmp_tui",
            "encrypted_content": "synthetic-compacted-context",
        }
        expected_policy = [{"type": "compaction", "compact_threshold": 4000}]
        chat = self._command_chat_body(body)
        read_call = self._function_tool_call(
            "call_compaction_read",
            "read_file",
            {"path": "sample.txt", "offset": None, "limit": None},
        )
        patch = "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after-compaction\n*** End Patch\n"
        patch_call = self._function_tool_call(
            "call_compaction_patch", "apply_patch", {"patch": patch}
        )
        try:
            if body.get("context_management") != expected_policy:
                raise ValueError("SDK compaction request policy is missing")
            compacted = any(item.get("type") == "compaction" for item in items)
            if compacted:
                if "COMPACT_ME_TASK_A" in text or "PINNED_COMPACTION_PROJECT" not in text:
                    raise ValueError("trimmed input lost its project pin or retained the old task")
                if "COMPACTION_RECOVERED_C" in text:
                    self._send_response(body, content="restored compaction marker reused")
                    return
                if "COMPACTION_FOLLOWUP_B" in text:
                    self._send_response(body, content="compaction followup preserved")
                    return
                if any(
                    item.get("type") == "function_call_output"
                    and item.get("call_id") == "call_compaction_patch"
                    for item in items
                ):
                    result = self._verified_tool_result(
                        chat, "call_compaction_patch", "apply_patch", expected=patch_call
                    )
                    if result != "Done!":
                        raise ValueError("post-compaction edit did not complete")
                    self._send_response(body, content="compaction fixture finished")
                    return
                result = self._verified_tool_result(
                    chat, "call_compaction_read", "read_file", expected=read_call
                )
                if "before" not in result:
                    raise ValueError("post-compaction read did not return the fixture")
                calls, output = [patch_call], []
            else:
                if "COMPACT_ME_TASK_A" not in text:
                    raise ValueError("expected initial compaction task")
                calls, output = [read_call], [marker]
            for call in calls:
                function = call["function"]
                output.append(
                    {
                        "type": "function_call",
                        "id": "fc_" + call["id"],
                        "call_id": call["id"],
                        "name": function["name"],
                        "arguments": function["arguments"],
                        "status": "completed",
                    }
                )
            self._send_response_items(body, output)
        except (ValueError, TypeError) as error:
            self._send_error(f"compaction fixture failed: {error}")

    def _handle_command_responses(self, body: dict[str, Any]) -> None:
        chat = self._command_chat_body(body)
        rounds = _ux_tool_rounds(chat["messages"])
        if not body.get("tools") or (
            self._request_has_tool_output(chat)
            and self.scenario != "native_sandbox_graph"
            and not (
                self.scenario
                in {"init_project_tool", "statusline_config_tool", "sandbox_skill_tool"}
                and rounds == 1
            )
        ):
            self._send_response(
                body,
                content=self._sandbox_completion_text(chat)
                if body.get("tools")
                else self.response_text,
            )
            return
        output = []
        for call in self._tool_call_payloads(chat):
            function = call["function"]
            arguments = json.loads(function["arguments"])
            if function["name"] == "read_file":
                arguments.setdefault("offset", None)
                arguments.setdefault("limit", None)
            output.append(
                {
                    "type": "function_call",
                    "id": "fc_" + call["id"],
                    "call_id": call["id"],
                    "name": function["name"],
                    "arguments": json.dumps(arguments),
                    "status": "completed",
                }
            )
        self._send_response_items(body, output)

    def _send_response_items(self, body, output):
        response = {
            "id": "resp_command_tools",
            "object": "response",
            "created_at": int(time.time()),
            "model": body.get("model", "gpt-4.1"),
            "status": "completed",
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 11,
                "output_tokens": 7,
                "total_tokens": 18,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
        if not body.get("stream"):
            self._send_json(response)
            return
        events = [
            {
                "type": "response.created",
                "response": {**response, "status": "in_progress", "output": []},
            }
        ]
        for index, item in enumerate(output):
            if item["type"] != "function_call":
                events.extend(
                    [
                        {"type": "response.output_item.added", "output_index": index, "item": item},
                        {"type": "response.output_item.done", "output_index": index, "item": item},
                    ]
                )
                continue
            location = {"output_index": index, "item_id": item["id"]}
            events.extend(
                [
                    {
                        "type": "response.output_item.added",
                        "output_index": index,
                        "item": {**item, "arguments": "", "status": "in_progress"},
                    },
                    {
                        "type": "response.function_call_arguments.delta",
                        **location,
                        "delta": item["arguments"],
                    },
                    {
                        "type": "response.function_call_arguments.done",
                        **location,
                        "name": item["name"],
                        "arguments": item["arguments"],
                    },
                    {"type": "response.output_item.done", "output_index": index, "item": item},
                ]
            )
        events.append({"type": "response.completed", "response": response})
        self._send_sse([{**event, "sequence_number": i} for i, event in enumerate(events)])

    def _handle_ux_script(self, body: dict[str, Any]) -> None:
        messages = body.get("messages")
        text = _ux_user_text(messages)
        script = _ux_script(text)
        if not body.get("stream") and script in {
            f"CHILD:{child}" for child in _UX_APPROVAL_CHILDREN
        }:
            # Delegated children run non-streamed: answer with the planned turn.
            rounds = _ux_tool_rounds(messages)
            plan = _ux_plan(script, rounds, 0)
            tool_tail = _ux_tool_tail(messages)
            self._write_ux_event(
                "ux-request",
                script=script,
                rounds=rounds,
                user=text[-200:],
                **({"tool_tail": tool_tail} if tool_tail else {}),
                outcome="tools" if "tools" in plan else "text",
            )
            payload = self._chat_completion(body, plan.get("text", ""))
            if "tools" in plan:
                payload["choices"][0]["message"] = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": plan["tools"],
                }
                payload["choices"][0]["finish_reason"] = "tool_calls"
            self._send_json(payload)
            return
        if not body.get("stream"):
            # Titles, suggestions and other auxiliary calls never consume state.
            self._send_json(self._chat_completion(body, "UX walkthrough session"))
            return
        rounds = _ux_tool_rounds(messages)
        retry_count = 0
        if script == "RETRY":
            with self.server.ux_lock:
                self.server.ux_retry_count += 1
                retry_count = self.server.ux_retry_count
        cache_requests = 0
        if script == "CACHE":
            with self.server.ux_lock:
                self.server.ux_cache_requests += 1
                cache_requests = self.server.ux_cache_requests
        usage = _ux_usage(script, cache_requests)
        plan = _ux_plan(script, rounds, retry_count)
        tool_tail = _ux_tool_tail(messages)
        if script in {"STEER", "STEERMCP"} and "text" in plan:
            # Echo what the model actually saw in the tool result (§13.1).
            seen = "[Queued user input]" in tool_tail
            plan = {**plan, "text": plan["text"] + (" steer seen" if seen else " no steer")}
        cache_details = usage.get("prompt_tokens_details")
        self._write_ux_event(
            "ux-request",
            script=script or "DEFAULT",
            rounds=rounds,
            user=text[-200:],
            # Tool results since the request, only when there are any.
            **({"tool_tail": tool_tail} if tool_tail else {}),
            # The cache reads this request reports, only when it reports any details.
            **({"cached_tokens": cache_details["cached_tokens"]} if cache_details else {}),
            outcome="error" if "error" in plan else "tools" if "tools" in plan else "text",
        )
        if "error" in plan:
            self._send_error(
                plan["message"],
                status=plan["error"],
                headers={"retry-after": plan["retry_after"]},
            )
            return
        chunks = [self._stream_chunk(body, {"role": "assistant"})]
        if "tools" in plan:
            prelude = plan.get("prelude", "")
            chunks.extend(
                self._stream_chunk(body, {"content": prelude[index : index + 8]})
                for index in range(0, len(prelude), 8)
            )
            for index, call in enumerate(plan["tools"]):
                function = call["function"]
                chunks.append(
                    self._stream_chunk(
                        body,
                        {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "id": call["id"],
                                    "type": "function",
                                    "function": {"name": function["name"], "arguments": ""},
                                }
                            ]
                        },
                    )
                )
                chunks.append(
                    self._stream_chunk(
                        body,
                        {
                            "tool_calls": [
                                {"index": index, "function": {"arguments": function["arguments"]}}
                            ]
                        },
                    )
                )
            chunks.append(self._stream_chunk(body, {}, "tool_calls"))
            delay = 0.03
        else:
            content, piece = plan["text"], plan.get("piece", 6)
            chunks.extend(
                self._stream_chunk(body, {"content": content[index : index + piece]})
                for index in range(0, len(content), piece)
            )
            chunks.append(self._stream_chunk(body, {}, "stop"))
            delay = plan.get("delay", 0.02)
        chunks.append(
            {
                "id": "chatcmpl-koder-fixture",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": body.get("model") or "gpt-4.1",
                "choices": [],
                "usage": usage,
            }
        )
        self._send_sse(chunks, delay=delay)

    def _write_ux_event(self, marker: str, **evidence: Any) -> None:
        if self.log_file is None:
            return
        with self.log_lock, self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps({"marker": marker, **evidence}, ensure_ascii=False, sort_keys=True)
                + "\n"
            )

    def _responses_record(self, marker: str, **evidence: Any) -> None:
        if self.log_file is None:
            raise ValueError("Responses requires its independent bounded request log")
        with self.log_lock:
            encoded = (
                json.dumps(
                    {"marker": marker, "observed_ns": time.monotonic_ns(), **evidence},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            ).encode()
            size = self.log_file.stat().st_size if self.log_file.exists() else 0
            if size + len(encoded) > _RESPONSES_MAX_LOG:
                raise ValueError("Responses evidence byte budget exceeded")
            with self.log_file.open("ab") as handle:
                handle.write(encoded)

    def _handle_responses_post(self) -> None:
        journey = self.server.responses_retry
        try:
            journey.admit()
            length = int(self.headers.get("content-length") or 0)
            if not 0 < length <= _RETRY_MAX_BODY:
                raise ValueError("Responses requires a bounded request body")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("truncated Responses request body")
            body = _responses_json(raw.decode("utf-8"))
            if not isinstance(body, dict) or _responses_private_text(body):
                raise ValueError("invalid Responses body or unsent draft leakage")
            # Auxiliary routing is an explicit model identity, never guessed
            # from a missing tool or a quoted main-prompt substring.
            if body.get("model") == _RESPONSES_AUX_MODEL:
                if self.path not in {"/v1/chat/completions", "/v1/responses"}:
                    raise ValueError("unsupported Responses auxiliary endpoint")
                self._responses_record("responses-auxiliary", path=self.path, body=body)
                if self.path == "/v1/responses":
                    events = _responses_events(
                        stage="auxiliary", text="fixture auxiliary", model=_RESPONSES_AUX_MODEL
                    )
                    if body.get("stream"):
                        self._send_responses_sse(events, main_request=None)
                    else:
                        self._send_json(events[-1]["response"])
                elif body.get("stream"):
                    self._send_text_stream(body, content="fixture auxiliary")
                else:
                    self._send_json(self._chat_completion(body, "fixture auxiliary"))
                return
            if (
                self.path != "/v1/responses"
                or body.get("model") != _RESPONSES_MODEL
                or "messages" in body
                or body.get("stream") is not True
                or body.get("previous_response_id") is not None
                or body.get("conversation") is not None
            ):
                raise ValueError("main journey requires native stateless /v1/responses")
            _responses_read_schema(body)
            with journey.lock:
                journey.main_requests += 1
                number = journey.main_requests
                self._responses_record(
                    "responses-main-request", request=number, path=self.path, body=body
                )
                settings = {key: value for key, value in body.items() if key != "input"}
                if journey.settings is not None and settings != journey.settings:
                    raise ValueError("Responses request settings/schema changed mid-journey")
                if journey.phase == "fresh":
                    if self.retry_workspace is None:
                        raise ValueError("Responses requires its private workspace")
                    _responses_history(
                        body.get("input"),
                        workspace=self.retry_workspace,
                        stage="fresh",
                        mode=self.scenario,
                    )
                    if (self.retry_workspace / _RETRY_TOOL_LOG).exists():
                        raise ValueError("Responses read proof exists before tool issuance")
                    journey.settings = settings
                    journey.issued_ns = time.monotonic_ns()
                    journey.phase = "await_result"
                    self._send_responses_sse(
                        _responses_events(stage="read", text=_RESPONSES_PRELUDE),
                        main_request=number,
                    )
                    self._responses_record(
                        "responses-tool-issued",
                        request=number,
                        issued_ns=journey.issued_ns,
                        call=_responses_call(),
                    )
                elif journey.phase in {"await_result", "injected"}:
                    explicit = (
                        journey.phase == "injected" and self.scenario in _RESPONSES_EXPLICIT_MODES
                    )
                    if explicit:
                        items = body.get("input")
                        users = (
                            [
                                item.get("content")
                                for item in items
                                if isinstance(item, dict) and item.get("role") == "user"
                            ]
                            if isinstance(items, list)
                            else []
                        )
                        if (
                            not users
                            or _responses_user_intent(users[-1], self.retry_workspace)
                            != _RETRY_CONTINUE_PROMPT
                        ):
                            self._responses_record(
                                "responses-unexpected-automatic-request", request=number
                            )
                            raise ValueError(
                                "Responses terminal fault requires explicit continuation"
                            )
                    _responses_history(
                        body.get("input"),
                        workspace=self.retry_workspace,
                        stage="final" if explicit else "pre_fault",
                        mode=self.scenario,
                    )
                    record = _responses_read_proof(self.retry_workspace, journey.issued_ns)
                    if journey.phase == "await_result":
                        journey.read_record = record
                        journey.failed_body = body
                        self._responses_record(
                            "responses-tool-verified", request=number, proof=record
                        )
                        fault = _RESPONSES_RETRY_SCENARIOS[self.scenario]
                        journey.phase = "injected"
                        self._responses_record(
                            "responses-failure-injected",
                            request=number,
                            mode=self.scenario,
                            status=fault if type(fault) is int else 200,
                        )
                        if type(fault) is int:
                            self._send_error(f"fixture transient HTTP {fault}", status=fault)
                            self._responses_record(
                                "responses-http-error-sent", request=number, status=fault
                            )
                        else:
                            self._send_responses_sse(
                                _responses_events(
                                    stage="fault",
                                    text=_RESPONSES_PARTIAL[self.scenario],
                                    terminal="failed" if fault == "response.failed" else None,
                                ),
                                main_request=number,
                                disconnect=fault is None,
                            )
                    else:
                        if record != journey.read_record:
                            raise ValueError(
                                "Responses completed read proof changed during recovery"
                            )
                        if not explicit and body != journey.failed_body:
                            raise ValueError("Responses HTTP retry changed its exact request")
                        if explicit:
                            self._responses_record(
                                "responses-explicit-continuation", request=number
                            )
                        self._responses_record("responses-request-verified", request=number)
                        self._send_responses_sse(
                            _responses_events(
                                stage="final", text=f"{_RETRY_RESUMED}\n{self.response_text}"
                            ),
                            main_request=number,
                        )
                        journey.phase = "complete"
                        self._responses_record(
                            "responses-final-sent", request=number, text=self.response_text
                        )
                else:
                    raise ValueError("duplicate or failed Responses journey")
        except (ValueError, UnicodeError, RecursionError) as exc:
            journey.phase = "failed"
            self.close_connection = True
            self._responses_record("responses-journey-error", error=str(exc))
            self._send_error(str(exc))
        except OSError as exc:
            journey.phase = "failed"
            self.close_connection = True
            self._responses_record(
                "responses-journey-error", error=f"connection/evidence error: {type(exc).__name__}"
            )

    def _send_responses_sse(
        self, events: list[dict[str, Any]], *, main_request: int | None, disconnect=False
    ) -> None:
        chunks = [_responses_wire(event) for event in events]
        actual = sum(map(len, chunks))
        declared = actual + (64 if disconnect else 0)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("content-length", str(declared))
        self.send_header("connection", "close")
        self.end_headers()
        for chunk, event in zip(chunks, events, strict=True):
            self.wfile.write(chunk)
            self.wfile.flush()
            if main_request is not None:
                self._responses_record("responses-wire-event", request=main_request, event=event)
            if self.stream_delay:
                time.sleep(self.stream_delay)
        if main_request is not None:
            self._responses_record(
                "responses-wire-end",
                request=main_request,
                actual_bytes=actual,
                declared_bytes=declared,
                disconnected=disconnect,
            )
        self.close_connection = True
        if disconnect:
            # A short framed HTTP body is a transport failure. No fake Chat
            # finish chunk, [DONE], response.completed or SDK monkeypatch.
            self.connection.shutdown(socket.SHUT_WR)

    def _write_log(self, body: dict[str, Any]) -> None:
        if self.log_file is None:
            return
        record: dict[str, Any] = {
            "path": self.path,
            "body": body,
        }
        if self.scenario == "sandbox_mcp_oauth":
            record["mcp_ready_initializations"] = self.mcp_oauth_peer.initializations
        marker = self._subagent_log_marker(body)
        if marker is not None:
            record["marker"] = marker
        if self.scenario == "git_query_mutation":
            record.update(self._git_permission_denials(body))
        elif self.scenario == "sed_query_mutation":
            record.update(self._sed_permission_outcomes(body))
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.log_lock, self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def _write_eight_event(self, marker: str, **evidence: Any) -> None:
        if self.log_file is None:
            return
        with self.log_lock, self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"marker": marker, **evidence}, sort_keys=True) + "\n")

    def _retry_user_intent(self, content: Any) -> str | None:
        intents = (_RETRY_PROMPT, _RETRY_CONTINUE_PROMPT)
        accepted = {intent: intent for intent in intents}
        prefixes = []
        if self.retry_workspace is not None:
            prefix = f"Context:\nWorking directory: {self.retry_workspace.resolve()}"
            prefixes = [prefix]
            instructions = self.retry_workspace / "AGENTS.md"
            if (
                instructions.is_file()
                and not instructions.is_symlink()
                and instructions.stat().st_size <= 4096
            ):
                prefixes.append(
                    f"{prefix}\n\nAGENTS.md content:\n{instructions.read_text(encoding='utf-8')}"
                )
            accepted.update(
                (f"{framed}\n\nUser request: {intent}", intent)
                for framed in prefixes
                for intent in intents
            )
        task = _structured_first_turn(content, prefixes)
        if task in intents:
            return task
        if isinstance(content, list) and len(content) == 1:
            block = content[0]
            content = (
                block.get("text")
                if isinstance(block, dict) and block.get("type") == "text"
                else None
            )
        return accepted.get(content) if isinstance(content, str) else None

    def _handle_approval_scenario(self, body: dict[str, Any]) -> None:
        if self.path.rstrip("/") != "/v1/chat/completions" or not isinstance(body, dict):
            self._send_error("approval journeys support Chat Completions only")
            return
        messages = body.get("messages")
        users = (
            [
                message
                for message in messages or []
                if isinstance(message, dict) and message.get("role") == "user"
            ]
            if isinstance(messages, list)
            else []
        )
        main = (
            body.get("model") == "koder-fixture"
            and bool(body.get("tools"))
            and bool(users)
            and _approval_user_intent(users[-1].get("content"), self.approval_workspace)
        )
        if not main:
            self._write_eight_event("approval-auxiliary")
            if body.get("stream"):
                self._send_text_stream(body, content="fixture auxiliary")
            else:
                self._send_json(self._chat_completion(body, "fixture auxiliary"))
            return
        journey = self.server.approval
        with journey.lock:
            try:
                if (
                    self.approval_workspace is None
                    or body.get("stream") is not True
                    or not self._has_tool(body, "run_shell")
                    or len(users) != 1
                    or not all(isinstance(message, dict) for message in messages)
                    or _APPROVAL_DRAFT in json.dumps(messages, ensure_ascii=False)
                ):
                    raise ValueError("approval requires one exact main prompt and run_shell")
                calls = _approval_calls(self.scenario)
                all_calls = [
                    call for message in messages for call in message.get("tool_calls") or []
                ]
                outputs = [message for message in messages if message.get("role") == "tool"]
                user_index = messages.index(users[0])
                if any(
                    message.get("tool_calls") or message.get("role") == "tool"
                    for message in messages[:user_index]
                ):
                    raise ValueError("approval tool evidence precedes the main prompt")
                if journey.phase == "fresh":
                    if (
                        all_calls
                        or outputs
                        or (self.approval_workspace / _APPROVAL_HOOK_LOG).exists()
                    ):
                        raise ValueError("approval evidence exists before issuance")
                    for name in _APPROVAL_SCENARIOS[self.scenario]:
                        if _approval_read(
                            self.approval_workspace / f"approval-{name}.txt"
                        ) != _approval_seed(name):
                            raise ValueError("approval target is not fresh")
                    journey.issued_ns = time.monotonic_ns()
                    journey.phase = "await_result"
                    self._write_eight_event(
                        "approval-tool-issued", calls=calls, issued_ns=journey.issued_ns
                    )
                    self._send_tool_call_stream(body)
                elif journey.phase == "await_result" and self.scenario != "approval_hangup":
                    groups = [message for message in messages if message.get("tool_calls")]
                    if (
                        len(groups) != 1
                        or groups[0].get("role") != "assistant"
                        or groups[0].get("content")
                        != "streaming fixture line 1\nstreaming fixture line 2\n"
                    ):
                        raise ValueError(
                            "approval needs the one issued assistant prelude/call group"
                        )
                    if [call.get("id") for call in all_calls] != [call["id"] for call in calls] or [
                        item.get("tool_call_id") for item in outputs
                    ] != [call["id"] for call in calls]:
                        raise ValueError(
                            "approval calls/results have wrong identity, count or order"
                        )
                    proof = _approval_evidence(
                        self.approval_workspace,
                        self.scenario,
                        _APPROVAL_SCENARIOS[self.scenario],
                        issued_ns=journey.issued_ns,
                    )
                    for call in calls:
                        result = self._verified_tool_result(
                            body, call["id"], "run_shell", expected=call
                        )
                        if result != proof["results"][call["id"]]:
                            raise ValueError(
                                "approval provider result differs from the observed result"
                            )
                    journey.phase = "complete"
                    self._write_eight_event("approval-results-verified", **proof)
                    self._send_text_stream(body)
                    self._write_eight_event("approval-final-sent", text=self.response_text)
                else:
                    raise ValueError("duplicate, interrupted or failed approval journey")
            except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                journey.phase = "failed"
                self._write_eight_event("approval-journey-error", error=str(exc))
                self._send_error(str(exc))

    def _retry_main_request(self, body: dict[str, Any]) -> bool:
        """Auxiliary prompts may quote the main identity, even with its tools."""
        if not body.get("tools") or body.get("model") != "koder-fixture":
            return False
        messages = body.get("messages")
        if not isinstance(messages, list):
            return False
        users = [
            message.get("content")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
        ]
        return bool(users) and self._retry_user_intent(users[-1]) is not None

    def _verified_retry_read(self, body: dict[str, Any]) -> dict[str, Any]:
        expected = self._tool_call_payload(body)
        result = self._verified_tool_result(body, _RETRY_CALL_ID, "read_file", expected=expected)
        messages = body["messages"]
        calls = [call for message in messages for call in message.get("tool_calls") or []]
        results = [message for message in messages if message.get("role") == "tool"]
        if len(calls) != 1 or len(results) != 1 or result != _RETRY_READ_RESULT:
            raise ValueError("retry requires only the one successful controlled read")
        if self.retry_workspace is None:
            raise ValueError("retry fixture requires its private workspace")
        path = self.retry_workspace / _RETRY_TOOL_LOG
        if path.is_symlink() or not path.is_file() or path.stat().st_size > _RETRY_MAX_HOOK:
            raise ValueError("missing or invalid independent retry read proof")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(records) != 1 or not isinstance(records[0], dict):
            raise ValueError("retry requires exactly one PostToolUse execution")
        record = records[0]
        completed_ns = record.get("completed_ns")
        if (
            record
            != {
                "event": "PostToolUse",
                "tool_name": "read_file",
                "tool_input": {"path": _RETRY_SAMPLE},
                "result": result,
                "completed_ns": completed_ns,
            }
            or type(completed_ns) is not int
            or not self.server.retry.issued_ns < completed_ns <= time.monotonic_ns()
        ):
            raise ValueError("retry read proof is incorrect or precedes tool issuance")
        return record

    def _handle_retry_scenario(self, body: dict[str, Any]) -> None:
        # Existing tool fixtures use Chat. Do not silently answer a Responses
        # tool request using Chat chunks and call that protocol coverage.
        if self.path.rstrip("/") != "/v1/chat/completions" or not isinstance(body, dict):
            self._send_error("retry tool journeys support Chat Completions only")
            return
        if not self._retry_main_request(body):
            self._write_eight_event("retry-auxiliary")
            if body.get("stream"):
                self._send_text_stream(body, content="fixture auxiliary")
            else:
                self._send_json(self._chat_completion(body, "fixture auxiliary"))
            return
        journey = self.server.retry
        with journey.lock:
            try:
                if body.get("stream") is not True or not self._has_tool(body, "read_file"):
                    raise ValueError("retry main request must stream with read_file")
                messages = body["messages"]
                if not all(isinstance(message, dict) for message in messages):
                    raise ValueError("retry history must contain message objects")
                users = [
                    index for index, message in enumerate(messages) if message.get("role") == "user"
                ]
                intents = [
                    self._retry_user_intent(messages[index].get("content")) for index in users
                ]
                interrupted = (
                    self.scenario == "streaming_tool_disconnect" and journey.phase == "injected"
                )
                explicit = interrupted and intents[-1] == _RETRY_CONTINUE_PROMPT
                if interrupted and not explicit:
                    self._write_eight_event("retry-unexpected-automatic-request")
                    raise ValueError(
                        "disconnect requires explicit user continuation, not automatic replay"
                    )
                expected_intents = (
                    [_RETRY_PROMPT, _RETRY_CONTINUE_PROMPT] if explicit else [_RETRY_PROMPT]
                )
                if intents != expected_intents or any(
                    message.get("tool_calls") or message.get("role") == "tool"
                    for message in messages[: users[0]]
                ):
                    raise ValueError("retry requires one main prompt before its tool evidence")
                if explicit:
                    if any(
                        message.get("tool_calls") or message.get("role") == "tool"
                        for message in messages[users[-1] + 1 :]
                    ):
                        raise ValueError("completed read must precede explicit continuation")
                    self._write_eight_event("retry-explicit-continuation")
                if journey.phase == "fresh":
                    if self.retry_workspace is None:
                        raise ValueError("retry fixture requires its private workspace")
                    if (self.retry_workspace / _RETRY_TOOL_LOG).exists():
                        raise ValueError("retry read proof exists before tool issuance")
                    if any(
                        message.get("tool_calls") or message.get("role") == "tool"
                        for message in messages
                    ):
                        raise ValueError("retry initial request already contains tool evidence")
                    journey.issued_ns = time.monotonic_ns()
                    journey.phase = "await_result"
                    self._send_tool_call_stream(body)
                    self._write_eight_event("retry-tool-issued", call_id=_RETRY_CALL_ID)
                elif journey.phase in {"await_result", "injected"}:
                    record = self._verified_retry_read(body)
                    if journey.phase == "await_result":
                        journey.read_record = record
                        self._write_eight_event(
                            "retry-tool-verified", completed_ns=record["completed_ns"]
                        )
                        journey.phase = "injected"
                        status = _RETRY_SCENARIOS[self.scenario]
                        self._write_eight_event(
                            "retry-failure-injected",
                            kind=self.scenario,
                            status=200 if status is None else status,
                        )
                        if status is None:
                            self._send_sse(
                                [
                                    self._stream_chunk(body, {"role": "assistant"}),
                                    self._stream_chunk(
                                        body, {"content": _RETRY_DISCONNECT_PARTIAL + "\n"}
                                    ),
                                ],
                                disconnect=True,
                            )
                        else:
                            self._send_error(f"fixture transient HTTP {status}", status=status)
                    else:
                        if record != journey.read_record:
                            raise ValueError("retry changed the completed read proof")
                        journey.phase = "complete"
                        self._write_eight_event("retry-request-verified")
                        # A provider marker on an observed resumed request, not
                        # a fabricated product retry-status notification.
                        self._send_text_stream(
                            body, content=f"{_RETRY_RESUMED}\n{self.response_text}"
                        )
                        self._write_eight_event("retry-final-sent")
                else:
                    raise ValueError("duplicate or failed retry journey")
            except ValueError as exc:
                journey.phase = "failed"
                self._write_eight_event("retry-journey-error", error=str(exc))
                self._send_error(str(exc))
            except OSError:
                journey.phase = "failed"
                self._write_eight_event("retry-journey-error", error="client connection failed")

    @staticmethod
    def _tool_result_contains(body: dict[str, Any], call_id: str, text: str) -> bool:
        messages = body.get("messages")
        messages = messages if isinstance(messages, list) else []
        return any(
            isinstance(message, dict)
            and message.get("role") == "tool"
            and message.get("tool_call_id") == call_id
            and text in str(message.get("content"))
            for message in messages
        )

    @classmethod
    def _git_permission_denials(cls, body: dict[str, Any]) -> dict[str, bool]:
        return {
            f"git_{name}_denied": cls._tool_result_contains(
                body, f"call_koder_git_{name}", "dontAsk mode: approval auto-denied"
            )
            for name in ("reflog", "fsck")
        }

    @classmethod
    def _sed_permission_outcomes(cls, body: dict[str, Any]) -> dict[str, bool]:
        return {
            "sed_write_denied": cls._tool_result_contains(
                body, "call_koder_sed_write", "dontAsk mode: approval auto-denied"
            ),
            "sed_read_succeeded": cls._tool_result_contains(body, "call_koder_sed_read", "initial"),
        }

    def _subagent_log_marker(self, body: dict[str, Any]) -> str | None:
        if self.scenario != "streaming_subagent_tool":
            return None
        child = self._subagent_child(body)
        if self._eight_subagents(body):
            if not body.get("tools"):
                return None
            if child is None:
                suffix = "result" if self._request_has_tool_output(body) else "request"
                return f"eight-parent-{suffix}"
            suffix = "read_file-result" if self._request_has_tool_output(body) else "request"
            return f"eight-child-{child}-{suffix}"
        if child is None:
            return None
        if not self._request_has_tool_output(body):
            if body.get("tools") and self._has_tool(body, "read_file"):
                return f"subagent-{child}-read_file-request"
            return None
        if self._request_has_tool_call(body, "read_file"):
            return f"subagent-{child}-read_file-result"
        return None

    def _request_has_tool_output(self, body: dict[str, Any]) -> bool:
        messages = body.get("messages")
        if not isinstance(messages, list):
            return False

        last_user_index = -1
        for index, message in enumerate(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                last_user_index = index

        for message in messages[last_user_index + 1 :]:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "tool":
                return True
            if "Queued user input" in json.dumps(message, ensure_ascii=False):
                return True
        return False

    @staticmethod
    def _request_has_tool_call(body: dict[str, Any], name: str) -> bool:
        messages = body.get("messages")
        if not isinstance(messages, list):
            return False
        for message in messages:
            if not isinstance(message, dict):
                continue
            for tool_call in message.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if isinstance(function, dict) and function.get("name") == name:
                    return True
        return False

    @staticmethod
    def _subagent_child(body: dict[str, Any]) -> str | None:
        messages = body.get("messages")
        serialized = json.dumps(messages, ensure_ascii=False) if isinstance(messages, list) else ""
        markers = (
            _EIGHT_CHILD_MARKERS
            if _EIGHT_SUBAGENT_MARKER in serialized
            else _SUBAGENT_CHILD_MARKERS
        )
        matches = [child for child, marker in markers.items() if marker in serialized]
        return matches[0] if len(matches) == 1 else None

    def _eight_subagents(self, body: dict[str, Any]) -> bool:
        return self.scenario == "streaming_subagent_tool" and _EIGHT_SUBAGENT_MARKER in json.dumps(
            body.get("messages") or [], ensure_ascii=False
        )

    def _chat_completion(self, body: dict[str, Any], content: str) -> dict[str, Any]:
        payload = {
            "id": "chatcmpl-koder-fixture",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model") or "gpt-4.1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": self.response_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        payload["choices"][0]["message"]["content"] = content
        return payload

    def _tool_call_completion(self, body: dict[str, Any]) -> dict[str, Any]:
        payload = self._chat_completion(body, "")
        payload["choices"][0]["message"] = {
            "role": "assistant",
            "content": None,
            "tool_calls": self._tool_call_payloads(body),
        }
        payload["choices"][0]["finish_reason"] = "tool_calls"
        return payload

    @staticmethod
    def _function_tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments),
            },
        }

    def _tool_call_payloads(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        if self.scenario in {
            "sandbox_gateway_tool",
            "sandbox_selective_tool",
            "sandbox_http2_tool",
            "sandbox_gateway_h2_tool",
            "sandbox_h2_connect_tool",
            "sandbox_trailers_tool",
            "sandbox_http2_phase_tool",
            "sandbox_websocket_tool",
            "sandbox_websocket_entries_tool",
            "sandbox_websocket_phase_tool",
            "sandbox_websocket_plain_tool",
            "sandbox_npm_tool",
            "sandbox_sigv4_tool",
        }:
            kind = {
                "sandbox_gateway_tool": "gateway",
                "sandbox_selective_tool": "connect",
                "sandbox_http2_tool": "http2",
                "sandbox_gateway_h2_tool": "gateway_h2",
                "sandbox_h2_connect_tool": "h2_connect",
                "sandbox_trailers_tool": "trailers",
                "sandbox_http2_phase_tool": "http2_phase",
                "sandbox_websocket_tool": "websocket",
                "sandbox_websocket_entries_tool": "websocket_entries",
                "sandbox_websocket_phase_tool": "websocket_phase",
                "sandbox_websocket_plain_tool": "websocket_plain",
                "sandbox_npm_tool": "npm",
                "sandbox_sigv4_tool": "sigv4",
            }[self.scenario]
            plan = self._network_client_plan(body, kind=kind)
            if isinstance(plan, str):
                raise ValueError("gateway has no pending tool call")
            return plan
        if self.scenario == "sandbox_catalog_transfer":
            plan = self._catalog_transfer_plan(body)
            if isinstance(plan, str):
                raise ValueError("catalog transfer has no pending tool call")
            return plan
        if self.scenario == "sandbox_mcp_oauth":
            plan = self._mcp_oauth_plan(body)
            if isinstance(plan, str):
                raise ValueError("MCP OAuth has no pending tool call")
            return plan
        if self.scenario == "sandbox_package_refresh":
            plan = self._package_refresh_plan(body)
            if isinstance(plan, str):
                raise ValueError("package refresh has no pending tool call")
            return plan
        if self.scenario in _APPROVAL_SCENARIOS:
            return _approval_calls(self.scenario)
        if self.scenario == "remember_memory_tool":
            return self._remember_tool_calls(body)
        if self.scenario == "init_project_tool":
            return self._init_project_tool_calls(body)
        if self.scenario == "statusline_config_tool":
            return self._statusline_tool_calls(body)
        if self.scenario == "command_policy_tool":
            return [
                self._function_tool_call("call_policy_read", "read_file", {"path": "sample.txt"}),
                self._function_tool_call(
                    "call_policy_write",
                    "write_file",
                    {"path": "policy-must-not-exist.txt", "content": "unauthorized change"},
                ),
            ]
        if not self._eight_subagents(body):
            return [self._tool_call_payload(body)]
        return self._eight_tool_call_payloads(self._subagent_child(body))

    @classmethod
    def _statusline_tool_calls(cls, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Read the actual config/reference, then merge only statusLine."""
        messages = body.get("messages") or []
        # The fake provider and the app have separate isolated HOME directories.
        # Resolve this path at the application's tool boundary, not on the server.
        settings_path = "~/.koder/settings.json"
        if _ux_tool_rounds(messages) == 0:
            reference = re.search(
                r"`([^`]+/update-config/statusline\.md)`", _ux_user_text(messages)
            )
            if reference is None:
                raise ValueError("statusline fixture requires the configuration skill reference")
            return [
                cls._function_tool_call(
                    "call_statusline_settings", "read_file", {"path": settings_path}
                ),
                cls._function_tool_call(
                    "call_statusline_reference", "read_file", {"path": reference.group(1)}
                ),
            ]
        latest_user = max(
            (i for i, message in enumerate(messages) if message.get("role") == "user"),
            default=-1,
        )
        results = {
            message.get("tool_call_id"): str(message.get("content", ""))
            for message in messages[latest_user + 1 :]
            if message.get("role") == "tool"
        }
        if "single-line" not in results.get("call_statusline_reference", ""):
            raise ValueError("statusline fixture requires a successful reference read")
        raw = results.get("call_statusline_settings", "")
        text = "\n".join(
            match.group(1)
            for line in raw.splitlines()
            if (match := re.match(r"^\s*\d+\|(.*)$", line))
        )
        settings = json.loads(text)
        settings["statusLine"] = {"type": "command", "command": "printf cleanup-statusline-ready"}
        return [
            cls._function_tool_call(
                "call_statusline_write",
                "write_file",
                {"path": settings_path, "content": json.dumps(settings, indent=2) + "\n"},
            )
        ]

    @classmethod
    def _eight_tool_call_payloads(cls, child: str | None) -> list[dict[str, Any]]:
        """One source for the issued payloads and their echoed-history oracle."""
        if child is not None:
            return [
                cls._function_tool_call(
                    f"call_koder_eight_{child}_read_file",
                    "read_file",
                    {"path": f"eight-{child}.txt"},
                )
            ]
        # Two simultaneous calls keep the real six-task/four-concurrent defaults.
        return [
            cls._function_tool_call(
                f"call_koder_eight_{group}",
                "task_delegate",
                {
                    "tasks": [
                        {
                            "description": f"Inspect sample {name}",
                            "prompt": (
                                f"Read eight-{name}.txt and report {name}. "
                                f"Markers: {_EIGHT_SUBAGENT_MARKER} {_EIGHT_CHILD_MARKERS[name]}."
                            ),
                        }
                        for name in children
                    ]
                },
            )
            for group, children in _EIGHT_SUBAGENT_GROUPS.items()
        ]

    @classmethod
    def _remember_tool_calls(cls, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Save the /remember argument the way the remember skill asks the model to:
        read the index and write the memory file, then append the index entry."""
        messages = body.get("messages")
        text = _ux_user_text(messages)
        match = re.search(r"Save the following to persistent memory: ([^\n]+)", text)
        fact = match.group(1).strip() if match else "unparsed remember request"
        slug = "-".join(re.findall(r"[a-z0-9]+", fact.lower())) or "memory"
        memory_path = f".koder/memory/{slug}.md"
        index_path = ".koder/memory/MEMORY.md"
        if _ux_tool_rounds(messages) == 0:
            return [
                cls._function_tool_call(
                    "call_koder_remember_read", "read_file", {"path": index_path}
                ),
                cls._function_tool_call(
                    "call_koder_remember_write",
                    "write_file",
                    {
                        "path": memory_path,
                        "content": f"---\ntype: project\ndescription: {fact}\n---\n\n{fact}\n",
                    },
                ),
            ]
        return [
            cls._function_tool_call(
                "call_koder_remember_index",
                "append_file",
                {"path": index_path, "content": f"- {fact}: {memory_path}\n"},
            )
        ]

    @classmethod
    def _init_project_tool_calls(cls, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Exercise /init through real reads/writes, preserving the read guide."""
        messages = body.get("messages") or []
        if _ux_tool_rounds(messages) == 0:
            return [
                cls._function_tool_call("call_init_agents", "read_file", {"path": "AGENTS.md"}),
                cls._function_tool_call(
                    "call_init_makefile",
                    "read_file",
                    {"path": "Makefile", "offset": 1, "limit": 50},
                ),
            ]
        latest_user = max(
            (i for i, message in enumerate(messages) if message.get("role") == "user"),
            default=-1,
        )
        results = {
            message.get("tool_call_id"): str(message.get("content", ""))
            for message in messages[latest_user + 1 :]
            if message.get("role") == "tool"
        }
        if "test:" not in results.get("call_init_makefile", ""):
            raise ValueError("init fixture requires a verified Makefile test target")
        raw = results.get("call_init_agents", "")
        lines = [
            match.group(1)
            for line in raw.splitlines()
            if (match := re.match(r"^\s*\d+\|(.*)$", line))
        ]
        if not lines and not any(marker in raw.lower() for marker in ("not found", "no such file")):
            raise ValueError("init fixture requires a complete guide read or a missing-file result")
        content = "\n".join(lines).rstrip() if lines else "# AGENTS.md"
        if "make test" not in content:
            content += "\n\n## Commands\n\n- `make test` — verified from Makefile.\n"
        return [
            cls._function_tool_call(
                "call_init_write",
                "write_file",
                {"path": "AGENTS.md", "content": content.rstrip() + "\n"},
            )
        ]

    def _tool_call_payload(self, body: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.scenario in _RETRY_SCENARIOS:
            return self._function_tool_call(_RETRY_CALL_ID, "read_file", {"path": _RETRY_SAMPLE})
        request_body = body or {}
        if self.scenario == "native_sandbox_graph":
            system = json.dumps(request_body.get("instructions", "")) + json.dumps(
                [
                    item
                    for item in request_body.get("messages", [])
                    if item.get("role") in {"system", "developer"}
                ]
            )
            if "NATIVE_GRAPH_WORKER" in system:
                return self._function_tool_call(
                    "call_native_effect",
                    "exec_command",
                    {"cmd": "cat packet.txt; printf native-once >> result.txt; cat result.txt"},
                )
            if self._request_has_tool_output(request_body):
                return self._function_tool_call("call_native_handoff", "transfer_to_writer", {})
            return self._function_tool_call(
                "call_native_delegate", "ask_worker", {"input": "Read the packet and write once."}
            )
        child = self._subagent_child(request_body)
        if (
            self.scenario == "streaming_subagent_tool"
            and child is None
            and self._has_tool(request_body, "task_delegate")
        ):
            return self._function_tool_call(
                "call_koder_subagent_fixture",
                "task_delegate",
                {
                    "tasks": [
                        {
                            "description": "Inspect sample alpha",
                            "prompt": (
                                "Read sample.txt and report alpha. Marker: KODER_SUBAGENT_ALPHA."
                            ),
                        },
                        {
                            "description": "Inspect sample beta",
                            "prompt": (
                                "Read sample.txt and report beta. Marker: KODER_SUBAGENT_BETA."
                            ),
                        },
                    ]
                },
            )
        if self.scenario == "streaming_subagent_tool" and child is not None:
            return self._function_tool_call(
                f"call_koder_subagent_{child}_read_file",
                "read_file",
                {"path": "sample.txt"},
            )
        if self.scenario == "sandbox_shell_tool":
            return self._function_tool_call(
                "call_koder_sandbox_fixture",
                "run_shell",
                {"command": "touch model-tool-created.txt"},
            )
        if self.scenario == "sandbox_workspace_tool":
            prompt = _ux_user_text(request_body.get("messages"))
            if bridge_call := self._bridge_csv_call(request_body):
                return bridge_call
            if "KODER_SANDBOX_TRANSFER_READ" in prompt:
                return self._function_tool_call(
                    "call_workspace_transfer_read",
                    "exec_command",
                    {
                        "cmd": "cat /workspace/inputs/artifacts/cccccccccccccccccccccccccccccccc/payload"
                    },
                )
            if "KODER_SANDBOX_MAINTENANCE_READ" in prompt:
                return self._function_tool_call(
                    "call_workspace_maintenance",
                    "exec_command",
                    {"cmd": "cat maintenance.txt artifact.txt; test ! -e rejected-setup.txt"},
                )
            if "KODER_SANDBOX_DIRECTORY_READ" in prompt:
                return self._function_tool_call(
                    "call_workspace_directory", "exec_command", {"cmd": "cat notes/base.txt"}
                )
            environment = _sandbox_environment_case(request_body.get("messages"))
            if environment is not None:
                return self._function_tool_call(
                    f"call_workspace_env_{environment[0]}",
                    "exec_command",
                    {"cmd": 'printf "%s" "${WORKSPACE_INPUT-unset}"'},
                )
            resume = "KODER_SANDBOX_RESUME" in prompt
            read = "KODER_SANDBOX_READ" in prompt or resume
            return self._function_tool_call(
                "call_workspace_resume"
                if resume
                else "call_workspace_read"
                if read
                else "call_workspace_write",
                "exec_command",
                {
                    "cmd": "cat artifact.txt"
                    if read
                    else "pwd; printf sandbox-workspace > artifact.txt"
                },
            )
        if self.scenario == "sandbox_skill_tool":
            if _ux_tool_rounds(request_body.get("messages")) == 0:
                return self._function_tool_call(
                    "call_skill_load", "get_skill", {"skill_name": "example"}
                )
            return self._function_tool_call(
                "call_skill_execute",
                "exec_command",
                {"cmd": "python3 ../.agents/example/scripts/run.py"},
            )
        if self.scenario == "sandbox_durable_tool":
            return self._function_tool_call(
                "call_durable_effect",
                "exec_command",
                {"cmd": "printf run-state-once >> durable.txt; cat durable.txt"},
            )
        if self.scenario == "sandbox_memory_tool":
            return self._function_tool_call(
                "call_memory_consolidate",
                "exec_command",
                {
                    "cmd": "printf memory-tui-proof > ../memories/memory_summary.md; printf memory-detail > ../memories/MEMORY.md; cat ../memories/memory_summary.md"
                },
            )
        if self.scenario in {"agent_sandbox_worktree", "agent_sandbox_background"}:
            system = json.dumps(request_body.get("instructions", "")) + json.dumps(
                [
                    item
                    for item in request_body.get("messages", [])
                    if item.get("role") in {"system", "developer"}
                ]
            )
            if "WORKTREE_SANDBOX_REVIEWER" in system:
                return self._function_tool_call(
                    "call_agent_sandbox_effect",
                    "exec_command",
                    {"cmd": "cat ../packet.txt; printf child-once >> result.txt; cat result.txt"},
                )
            return self._function_tool_call(
                "call_agent_sandbox_spawn",
                "agent_tool",
                {
                    "description": "Review in worktree",
                    "prompt": "Read the configured packet and write the result.",
                    "subagent_type": "worktree-reviewer",
                    "model": None,
                    "run_in_background": self.scenario == "agent_sandbox_background",
                    "name": None,
                    "team_name": None,
                    "mode": None,
                    "isolation": None,
                    "context": None,
                    "resume": None,
                },
            )
        if self.scenario in {"git_query_mutation", "sed_query_mutation"}:
            latest_user = next(
                (
                    message
                    for message in reversed(request_body.get("messages") or [])
                    if isinstance(message, dict) and message.get("role") == "user"
                ),
                {},
            )
            if self.scenario == "sed_query_mutation":
                read = "KODER_SED_READ" in json.dumps(latest_user, ensure_ascii=False)
                return self._function_tool_call(
                    f"call_koder_sed_{'read' if read else 'write'}",
                    "run_shell",
                    {
                        "command": (
                            "sed -n '1p' sample.txt"
                            if read
                            else "sed -n 'w sed-write-proof.txt' sample.txt"
                        )
                    },
                )
            fsck = "KODER_GIT_FSCK" in json.dumps(latest_user, ensure_ascii=False)
            return self._function_tool_call(
                f"call_koder_git_{'fsck' if fsck else 'reflog'}",
                "run_shell",
                {
                    "command": (
                        "git fsck --lost" if fsck else "git reflog expire --expire=all --all"
                    )
                },
            )
        return self._function_tool_call(
            "call_koder_queue_fixture",
            "read_file",
            {"path": "sample.txt"},
        )

    def _stream_chunk(self, body: dict[str, Any], delta: dict[str, Any], finish_reason=None):
        return {
            "id": "chatcmpl-koder-fixture",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": body.get("model") or "gpt-4.1",
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }

    def _send_sse(
        self,
        chunks: list[dict[str, Any]],
        *,
        disconnect: bool = False,
        delay: float | None = None,
    ) -> None:
        pause = self.stream_delay if delay is None else delay
        encoded_chunks = [
            (
                (
                    f"event: {chunk['type']}\n"
                    if str(chunk.get("type", "")).startswith("response.")
                    else ""
                )
                + f"data: {json.dumps(chunk)}\n\n"
            ).encode("utf-8")
            for chunk in chunks
        ]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        if disconnect:
            # EOF on an unframed HTTP/1.0 stream is a *successful* HTTP body.
            # Declare the missing terminator so the client sees real truncation.
            self.send_header(
                "content-length", str(sum(map(len, encoded_chunks)) + len(b"data: [DONE]\n\n"))
            )
            self.send_header("connection", "close")
        self.end_headers()
        for encoded in encoded_chunks:
            self.wfile.write(encoded)
            self.wfile.flush()
            if pause:
                time.sleep(pause)
        if disconnect:
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_WR)
            return
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _send_tool_call_stream(self, body: dict[str, Any]) -> None:
        tool_payloads = self._tool_call_payloads(body)
        if self.stream_lines <= 2:
            content_chunks = [
                self._stream_chunk(body, {"content": "streaming fixture line 1\n"}),
                self._stream_chunk(body, {"content": "streaming fixture line 2\n"}),
            ]
        else:
            content_chunks = [
                self._stream_chunk(
                    body,
                    {"content": f"streaming fixture long line {line_number:03d}\n"},
                )
                for line_number in range(1, self.stream_lines + 1)
            ]
        chunks = [
            self._stream_chunk(body, {"role": "assistant"}),
            *content_chunks,
        ]
        for index, tool_payload in enumerate(tool_payloads):
            function_payload = tool_payload["function"]
            chunks.extend(
                [
                    self._stream_chunk(
                        body,
                        {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "id": tool_payload["id"],
                                    "type": "function",
                                    "function": {
                                        "name": function_payload["name"],
                                        "arguments": "",
                                    },
                                }
                            ]
                        },
                    ),
                    self._stream_chunk(
                        body,
                        {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "function": {"arguments": function_payload["arguments"]},
                                }
                            ]
                        },
                    ),
                ]
            )
        chunks.append(self._stream_chunk(body, {}, "tool_calls"))
        self._send_sse(chunks)

    def _handle_subagent_tool_scenario(self, body: dict[str, Any]) -> None:
        if self._eight_subagents(body):
            self._handle_eight_subagents(body)
            return
        child = self._subagent_child(body)
        is_parent = child is None
        has_tool_output = self._request_has_tool_output(body)
        if has_tool_output:
            if not is_parent and self.subagent_delay:
                time.sleep(self.subagent_delay)
            content = self.response_text if is_parent else f"subagent {child} fixture result"
            if body.get("stream"):
                self._send_text_stream(body, content=content)
            else:
                self._send_json(self._chat_completion(body, content))
            return

        if body.get("stream"):
            self._send_tool_call_stream(body)
        else:
            self._send_json(self._tool_call_completion(body))

    @classmethod
    def _verified_tool_result(
        cls,
        body: dict[str, Any],
        call_id: str,
        name: str,
        *,
        expected: dict[str, Any] | None = None,
    ) -> str:
        """Require the exact issued call, followed by its one correlated result."""
        expected = expected or next(
            (
                call
                for call in cls._eight_tool_call_payloads(cls._subagent_child(body))
                if call["id"] == call_id and call["function"]["name"] == name
            ),
            None,
        )
        if expected is None:
            raise ValueError(f"no issued {name} payload for this participant: {call_id}")
        messages = body.get("messages")
        if not isinstance(messages, list):
            raise ValueError("tool evidence requires a message list")
        calls = [
            (index, call)
            for index, message in enumerate(messages)
            if isinstance(message, dict) and message.get("role") == "assistant"
            for call in message.get("tool_calls") or []
            if isinstance(call, dict) and call.get("id") == call_id
        ]
        results = [
            (index, message.get("content"))
            for index, message in enumerate(messages)
            if isinstance(message, dict)
            and message.get("role") == "tool"
            and message.get("tool_call_id") == call_id
        ]
        if len(calls) != 1 or len(results) != 1 or not isinstance(results[0][1], str):
            raise ValueError(f"missing or ambiguous {name} request/result pair: {call_id}")
        call_index, call = calls[0]
        result_index, result = results[0]
        if call_index >= result_index:
            raise ValueError(f"{name} result precedes its call: {call_id}")

        function = call.get("function")
        if (
            set(call) != set(expected)
            or call.get("type") != expected["type"]
            or not isinstance(function, dict)
            or set(function) != set(expected["function"])
            or function.get("name") != name
            or not isinstance(function.get("arguments"), str)
        ):
            raise ValueError(f"{name} call does not match the issued payload: {call_id}")

        def unique_object(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError(f"duplicate argument key: {key}")
                value[key] = item
            return value

        try:
            arguments = json.loads(function["arguments"], object_pairs_hook=unique_object)
        except ValueError as exc:
            raise ValueError(f"invalid {name} call arguments: {call_id}") from exc
        if arguments != json.loads(expected["function"]["arguments"]):
            raise ValueError(f"{name} arguments do not match the issued payload: {call_id}")
        return result

    def _handle_eight_subagents(self, body: dict[str, Any]) -> None:
        journey = self.server.eight_subagents
        child = self._subagent_child(body)
        has_result = self._request_has_tool_output(body)
        timeout = max(10.0, 8 * self.subagent_delay + 5.0)
        try:
            if child is not None:
                if not self._has_tool(body, "read_file"):
                    raise ValueError(f"eight-child {child} has no read_file tool")
                phase = "complete" if has_result else "read"
                if has_result:
                    result = self._verified_tool_result(
                        body, f"call_koder_eight_{child}_read_file", "read_file"
                    )
                    if _EIGHT_CHILD_PROOFS[child] not in result or "error" in result.lower():
                        raise ValueError(f"eight-child {child} did not read the fixture")
                journey.enter(child, phase, timeout=timeout)
                if has_result:
                    # Pace completions, not just starts, so both widths see live work.
                    journey.completion_delay(self.subagent_delay)
                    content = f"subagent {child} fixture result"
                    if body.get("stream"):
                        self._send_text_stream(body, content=content)
                    else:
                        self._send_json(self._chat_completion(body, content))
                    self._write_eight_event(f"eight-child-{child}-completed")
                else:
                    if body.get("stream"):
                        self._send_tool_call_stream(body)
                    else:
                        self._send_json(self._tool_call_completion(body))
                    self._write_eight_event(
                        f"eight-child-{child}-read_file-issued",
                        call_id=f"call_koder_eight_{child}_read_file",
                    )
                journey.finish(child, phase)
            elif has_result:
                for group, children in _EIGHT_SUBAGENT_GROUPS.items():
                    result = self._verified_tool_result(
                        body, f"call_koder_eight_{group}", "task_delegate"
                    )
                    # task_delegate's report is ordered by its issued task list.
                    # Substring presence cannot prove the section/result mapping.
                    expected_report = "# Delegated Tasks Results\n\n" + "".join(
                        f"## Task {index}: Inspect sample {name}\n\n"
                        f"subagent {name} fixture result\n\n"
                        for index, name in enumerate(children, 1)
                    )
                    if result != expected_report:
                        raise ValueError(f"eight-parent has invalid {group} task sections")
                evidence = journey.parent_evidence(timeout=timeout)
                if body.get("stream"):
                    self._send_text_stream(body)
                else:
                    self._send_json(self._chat_completion(body, self.response_text))
                self._write_eight_event(
                    "eight-parent-completed", parent_results_verified=True, **evidence
                )
            else:
                if not self._has_tool(body, "task_delegate"):
                    raise ValueError("eight-parent has no task_delegate tool")
                if body.get("stream"):
                    self._send_tool_call_stream(body)
                else:
                    self._send_json(self._tool_call_completion(body))
                self._write_eight_event(
                    "eight-parent-delegated", tool_calls=self._tool_call_payloads(body)
                )
        except ValueError as exc:
            journey.fail(str(exc))
            self._write_eight_event("eight-journey-error", error=str(exc))
            try:
                self._send_error(str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass  # An aborted test may already have closed its client.
        except OSError as exc:
            # Release sibling handlers if a client disconnects during a barrier.
            journey.fail(f"eight-child connection failed: {type(exc).__name__}")

    @staticmethod
    def _has_tool(body: dict[str, Any], name: str) -> bool:
        for tool in body.get("tools") or []:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            if isinstance(function, dict) and function.get("name") == name:
                return True
            if tool.get("name") == name:
                return True
        return False

    def _send_text_stream(self, body: dict[str, Any], *, content: str | None = None) -> None:
        chunks = [
            self._stream_chunk(body, {"role": "assistant"}),
            self._stream_chunk(body, {"content": content or self.response_text}),
            self._stream_chunk(body, {}, "stop"),
        ]
        self._send_sse(chunks)

    def _handle_mcp_oauth(self, body: dict[str, Any]) -> None:
        try:
            if not self.mcp_oauth_peer.initializations:
                raise ValueError("model request preceded explicit MCP OAuth binding")
            plan = self._mcp_oauth_plan(body)
            if isinstance(plan, str):
                if body.get("stream"):
                    self._send_text_stream(body, content=plan)
                else:
                    self._send_json(self._chat_completion(body, plan))
            elif body.get("stream"):
                self._send_tool_call_stream(body)
            else:
                self._send_json(self._tool_call_completion(body))
        except (ValueError, TypeError, KeyError) as error:
            self._send_error(f"MCP OAuth fixture failed: {error}")

    @classmethod
    def _mcp_oauth_plan(cls, body: dict[str, Any]) -> str | list[dict[str, Any]]:
        if not body.get("tools"):
            return "MCP OAuth auxiliary request"
        prompt = _ux_user_text(body.get("messages"))
        stage = next(
            (
                value
                for value in ("bound", "imported", "rebound", "migrated", "reauthorized")
                if f"KODER_MCP_OAUTH_{value.upper()}" in prompt
            ),
            None,
        )
        if stage is None:
            raise ValueError("model request was not authorized for an MCP OAuth stage")
        name = "mcp__oauth_fixture__echo"
        definitions = [
            tool.get("function", tool)
            for tool in body["tools"]
            if tool.get("function", tool).get("name") == name
        ]
        if len(definitions) != 1 or set(definitions[0]["parameters"].get("properties", {})) != {
            "stage"
        }:
            raise ValueError("authorized MCP tool schema missing")
        call = cls._function_tool_call(f"call_oauth_{stage}", name, {"stage": stage})
        messages = []
        for item in body["messages"]:
            content = item.get("content")
            if item.get("role") == "tool" and isinstance(content, list) and len(content) == 1:
                if content[0].get("type") == "text" and isinstance(content[0].get("text"), str):
                    item = {**item, "content": content[0]["text"]}
            messages.append(item)
        projected = {**body, "messages": messages}
        if not any(
            item.get("role") == "tool" and item.get("tool_call_id") == call["id"]
            for item in messages
        ):
            return [call]
        output = json.loads(cls._verified_tool_result(projected, call["id"], name, expected=call))
        if (
            output.get("stage") != stage
            or output.get("authorized") is not True
            or output.get("proof") != "TLS_MCP_OAUTH_OK"
            or not re.fullmatch(r"[a-f0-9]{32}", output.get("session", ""))
            or (stage == "reauthorized" and output.get("credential") != "reauthorized")
        ):
            raise ValueError("MCP OAuth tool result is not a successful correlated TLS call")
        previous = {"imported": "bound", "rebound": "imported", "migrated": "bound"}.get(stage)
        if previous:
            earlier = cls._function_tool_call(f"call_oauth_{previous}", name, {"stage": previous})
            previous_output = json.loads(
                cls._verified_tool_result(projected, earlier["id"], name, expected=earlier)
            )
            if previous_output.get("session") == output["session"]:
                raise ValueError("MCP OAuth connection was not reinitialized")
        return f"MCP OAuth {stage} verified"

    def _handle_package_refresh(self, body: dict[str, Any]) -> None:
        try:
            plan = self._package_refresh_plan(body)
            if isinstance(plan, str):
                if body.get("stream"):
                    self._send_text_stream(body, content=plan)
                else:
                    self._send_json(self._chat_completion(body, plan))
            elif body.get("stream"):
                self._send_tool_call_stream(body)
            else:
                self._send_json(self._tool_call_completion(body))
        except (ValueError, TypeError, KeyError) as error:
            self._send_error(f"package refresh fixture failed: {error}")

    @classmethod
    def _package_refresh_plan(cls, body: dict[str, Any]) -> str | list[dict[str, Any]]:
        """Accept only fresh wire schemas and correlated, real package tool results."""
        if not body.get("tools"):
            return "package refresh auxiliary request"
        prompt = _ux_user_text(body.get("messages"))
        version = "v2" if "KODER_PACKAGE_V2" in prompt else "v1"
        preparation = "KODER_PACKAGE_PREPARATION" in prompt
        if f"KODER_PACKAGE_{version.upper()}" not in prompt:
            raise ValueError("package turn marker missing")
        name = "mcp__package_refresh__peek"
        definitions = [
            item.get("function", item)
            for item in body["tools"]
            if item.get("function", item).get("name") == name
        ]
        if len(definitions) != 1:
            raise ValueError("package MCP tool missing or duplicated")
        schema = definitions[0].get("parameters", {})
        if (
            set(schema.get("properties", {})) != {version}
            or schema.get("required") != [version]
            or schema["properties"][version].get("type") != "string"
        ):
            raise ValueError(f"package MCP schema is not {version}")

        def completed(call):
            return any(
                item.get("role") == "tool" and item.get("tool_call_id") == call["id"]
                for item in body.get("messages", [])
            )

        def result(call):
            messages = []
            for item in body.get("messages", []):
                content = item.get("content")
                if (
                    item.get("role") == "tool"
                    and item.get("tool_call_id") == call["id"]
                    and isinstance(content, list)
                    and len(content) == 1
                    and content[0].get("type") == "text"
                    and isinstance(content[0].get("text"), str)
                ):
                    item = {**item, "content": content[0]["text"]}
                messages.append(item)
            return cls._verified_tool_result(
                {**body, "messages": messages},
                call["id"],
                call["function"]["name"],
                expected=call,
            )

        def peek_call(selected):
            return cls._function_tool_call(f"call_package_{selected}", name, {selected: "probe"})

        def verified_peek(selected):
            payload = json.loads(result(peek_call(selected)))
            if (
                payload.get("version") != selected
                or payload.get("resource") != f"package-tui-resource-{selected}"
                or payload.get("arguments") != {selected: "probe"}
                or not re.fullmatch(r"[0-9a-f]{32}", payload.get("nonce", ""))
            ):
                raise ValueError(f"package {selected} MCP result differs")
            return payload

        call = peek_call(version)
        previous = verified_peek("v1") if version == "v2" else None
        if not completed(call):
            return [call]
        current = verified_peek(version)
        if preparation:
            work_call = cls._function_tool_call(
                "call_package_workspace_work",
                "exec_command",
                {"cmd": "printf package-workspace > artifact.txt; cat artifact.txt"},
            )
            if version == "v1" and not completed(work_call):
                return [work_call]
            work = json.loads(result(work_call))
            if work.get("exit_code") != 0 or work.get("output", "").strip() != "package-workspace":
                raise ValueError("initial package workspace work was not created")
        if version == "v1":
            return "package v1 MCP schema and resource verified"
        if current["nonce"] == previous["nonce"]:
            raise ValueError("package MCP process was not replaced")
        skill_call = cls._function_tool_call(
            "call_package_skill_v2", "get_skill", {"skill_name": "example"}
        )
        if not completed(skill_call):
            return [skill_call]
        skill = result(skill_call)
        directory = re.search(r"^Sandbox skill directory: ([^\n]+)", skill)
        if (
            not directory
            or not re.fullmatch(r"(?:/[^\n]+/)?\.koder/capabilities/[0-9a-f]{24}", directory[1])
            or "PACKAGE_SKILL_BODY_V2" not in skill
        ):
            raise ValueError("refreshed skill body or workspace resource directory missing")
        resource_call = cls._function_tool_call(
            "call_package_resource_v2", "read_file", {"path": directory[1] + "/resource.txt"}
        )
        if not completed(resource_call):
            return [resource_call]
        if not re.fullmatch(r"\s*1\|package-tui-resource-v2\s*", result(resource_call)):
            raise ValueError("refreshed skill resource read differs")
        if preparation:
            download_call = cls._function_tool_call(
                "call_package_downloaded",
                "read_file",
                {"path": directory[1] + "/downloaded.txt"},
            )
            if not completed(download_call):
                return [download_call]
            if not re.fullmatch(r"\s*1\|directory-tui-v1\s*", result(download_call)):
                raise ValueError("package preparation download read differs")
            work_call = cls._function_tool_call(
                "call_package_preserved_work", "read_file", {"path": "artifact.txt"}
            )
            if not completed(work_call):
                return [work_call]
            if not re.fullmatch(r"\s*1\|package-workspace\s*", result(work_call)):
                raise ValueError("package preparation did not preserve workspace work")
            return "package preparation schema skill resource download and workspace work verified"
        return "package refresh same-session schema skill and resource verified"

    @classmethod
    def _bridge_csv_call(cls, body):
        prompt = _ux_user_text(body.get("messages"))
        if "KODER_BRIDGE_SOURCE" in prompt:
            read = cls._function_tool_call("call_bridge_source", "read_file", {"path": "data.csv"})
            if not any(
                item.get("role") == "tool" and item.get("tool_call_id") == read["id"]
                for item in body.get("messages", [])
            ):
                return read
            value = cls._verified_tool_result(body, read["id"], "read_file", expected=read)
            if not re.fullmatch(r"\s*1\|name,value\s*\n\s*2\|alpha,1\s*", value):
                raise ValueError("initial bridge CSV bytes differ")
            return cls._function_tool_call(
                "call_bridge_source_write",
                "apply_patch",
                {
                    "patch": "*** Begin Patch\n*** Update File: data.csv\n@@\n-alpha,1\n+alpha,2\n*** End Patch"
                },
            )
        if "KODER_BRIDGE_RETURN" in prompt:
            matched = re.search(
                r"KODER_BRIDGE_RETURN\s+(/workspace/inputs/mcp/[0-9a-f]{32}/[^/\s]+)", prompt
            )
            if matched is None:
                raise ValueError("bridge returned workspace path is missing")
            return cls._function_tool_call(
                "call_bridge_returned", "read_file", {"path": matched[1]}
            )
        return None

    def _sandbox_completion_text(self, body: dict[str, Any]) -> str:
        if self.scenario == "sandbox_workspace_tool" and (
            bridge_call := self._bridge_csv_call(body)
        ):
            try:
                value = self._verified_tool_result(
                    body, bridge_call["id"], bridge_call["function"]["name"], expected=bridge_call
                )
                if bridge_call["id"] == "call_bridge_source_write":
                    if value.strip() != "Done!":
                        raise ValueError("bridge workspace CSV patch did not complete")
                    return "bridge workspace CSV prepared"
                if not re.fullmatch(r"\s*1\|name,value\s*\n\s*2\|alpha,2\s*", value):
                    raise ValueError("bridge CSV bytes differ")
                return "bridge returned CSV verified"
            except (ValueError, TypeError) as error:
                return f"bridge CSV fixture failed: {error}"
        environment = _sandbox_environment_case(body.get("messages"))
        if (
            self.scenario == "sandbox_workspace_tool"
            and "KODER_SANDBOX_TRANSFER_READ" in _ux_user_text(body.get("messages"))
        ):
            call_id = "call_workspace_transfer_read"
            command = "cat /workspace/inputs/artifacts/cccccccccccccccccccccccccccccccc/payload"
            expected_output = "sandbox-workspace"
            completion = "transferred workspace artifact verified"
        elif (
            self.scenario == "sandbox_workspace_tool"
            and "KODER_SANDBOX_MAINTENANCE_READ" in _ux_user_text(body.get("messages"))
        ):
            call_id = "call_workspace_maintenance"
            command = "cat maintenance.txt artifact.txt; test ! -e rejected-setup.txt"
            expected_output = "maintenance-installedsandbox-workspace"
            completion = "maintenance workspace preserved and rejected command absent"
        elif (
            self.scenario == "sandbox_workspace_tool"
            and "KODER_SANDBOX_DIRECTORY_READ" in _ux_user_text(body.get("messages"))
        ):
            call_id, command = "call_workspace_directory", "cat notes/base.txt"
            expected_output = "directory-tui-v1"
            completion = "refreshed directory workspace verified"
        elif self.scenario == "sandbox_workspace_tool" and environment is not None:
            name, expected_output = environment
            call_id = f"call_workspace_env_{name}"
            command = 'printf "%s" "${WORKSPACE_INPUT-unset}"'
            completion = f"sandbox environment {name} verified"
        elif self.scenario == "sandbox_memory_tool":
            call_id = "call_memory_consolidate"
            command = "printf memory-tui-proof > ../memories/memory_summary.md; printf memory-detail > ../memories/MEMORY.md; cat ../memories/memory_summary.md"
            expected_output = "memory-tui-proof"
            completion = "sandbox memory consolidation verified"
        elif self.scenario == "sandbox_skill_tool":
            try:
                loaded = self._verified_tool_result(
                    body,
                    "call_skill_load",
                    "get_skill",
                    expected=self._function_tool_call(
                        "call_skill_load", "get_skill", {"skill_name": "example"}
                    ),
                )
                if "PRIVATE_SKILL_BODY" not in loaded or ".agents/example" not in loaded:
                    raise ValueError("sandbox skill body or resource directory was not loaded")
            except (ValueError, TypeError) as error:
                return f"sandbox skill fixture failed: {error}"
            call_id = "call_skill_execute"
            command = "python3 ../.agents/example/scripts/run.py"
            expected_output = "resource-from-sandbox"
            completion = "sandbox skill resource execution finished"
        elif self.scenario == "sandbox_durable_tool":
            call_id = "call_durable_effect"
            command = "printf run-state-once >> durable.txt; cat durable.txt"
            expected_output = "run-state-once"
            completion = "durable sandbox continuation finished"
        elif self.scenario == "sandbox_workspace_tool" and "KODER_SANDBOX_RESUME" in _ux_user_text(
            body.get("messages")
        ):
            call_id, command = "call_workspace_resume", "cat artifact.txt"
            expected_output = "sandbox-workspace"
            completion = "restored workspace fixture finished"
        else:
            return self.response_text
        try:
            result = self._verified_tool_result(
                body,
                call_id,
                "exec_command",
                expected=self._function_tool_call(call_id, "exec_command", {"cmd": command}),
            )
            if (
                self.scenario == "sandbox_durable_tool"
                and result == "The user rejected this paused tool call."
            ):
                return "durable sandbox rejection finished"
            if (
                self.scenario == "sandbox_memory_tool"
                and result == "The user rejected this paused tool call."
            ):
                return "sandbox memory rejection verified"
            payload = json.loads(result)
            output = payload.get("output", payload.get("stdout", ""))
            if call_id != "call_workspace_transfer_read":
                output = output.strip()
            if payload.get("exit_code") != 0 or output != expected_output:
                raise ValueError("restored artifact content or exit code differs")
        except (ValueError, TypeError, AttributeError) as error:
            return f"restored workspace fixture failed: {error}"
        return completion

    def _send_response(self, body: dict[str, Any], *, content: str | None = None) -> None:
        content = self.response_text if content is None else content
        part = {"type": "output_text", "text": content, "annotations": []}
        message = {
            "type": "message",
            "id": "msg_koder_fixture",
            "role": "assistant",
            "status": "completed",
            "content": [part],
        }
        response = {
            "id": "resp_koder_fixture",
            "object": "response",
            "created_at": int(time.time()),
            "model": body.get("model", "fixture"),
            "status": "completed",
            "output": [message],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
        if not body.get("stream"):
            self._send_json(response)
            return
        empty_part = {**part, "text": ""}
        location = {"output_index": 0, "item_id": message["id"], "content_index": 0}
        events = [
            {
                "type": "response.created",
                "response": {**response, "status": "in_progress", "output": []},
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**message, "status": "in_progress", "content": []},
            },
            {"type": "response.content_part.added", **location, "part": empty_part},
            {"type": "response.output_text.delta", **location, "delta": content},
            {"type": "response.output_text.done", **location, "text": content},
            {"type": "response.content_part.done", **location, "part": part},
            {"type": "response.output_item.done", "output_index": 0, "item": message},
            {"type": "response.completed", "response": response},
        ]
        self._send_sse([{**event, "sequence_number": index} for index, event in enumerate(events)])

    def _send_json(self, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_error(
        self, message: str, *, status: int = 400, headers: dict[str, str] | None = None
    ) -> None:
        encoded = json.dumps(
            {
                "error": {
                    "message": message,
                    "type": {429: "rate_limit_error", 503: "server_error"}.get(
                        status, "invalid_request_error"
                    ),
                    "param": "input",
                    "code": None,
                }
            }
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--response")
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--retry-workspace", type=Path)
    parser.add_argument("--approval-workspace", type=Path)
    parser.add_argument("--mcp-oauth-workspace", type=Path)
    parser.add_argument("--mcp-oauth-legacy", action="store_true")
    parser.add_argument("--mcp-oauth-reauth", action="store_true")
    parser.add_argument("--record-approval-hook", type=Path)
    parser.add_argument(
        "--record-retry-read",
        type=Path,
        help="Record a private PostToolUse read (stdin JSON), then exit",
    )
    parser.add_argument(
        "--scenario",
        default="single",
        choices=_SCENARIOS,
    )
    parser.add_argument("--stream-delay", type=float, default=0.0)
    parser.add_argument("--subagent-delay", type=float, default=0.0)
    parser.add_argument("--stream-lines", type=int, default=2)
    parser.add_argument("--copilot-home", type=Path)
    parser.add_argument("--provider-legacy-home", type=Path)
    parser.add_argument("--provider-native-home", type=Path)
    args = parser.parse_args()

    if args.record_approval_hook is not None:
        if args.record_approval_hook.resolve() != Path.cwd().resolve():
            parser.error("approval hook must run in its owned workspace")
        raw = sys.stdin.read(_APPROVAL_MAX_PROOF + 1)
        if len(raw.encode()) > _APPROVAL_MAX_PROOF:
            parser.error("approval hook input exceeds its bound")
        _record_approval_hook(args.record_approval_hook, json.loads(raw))
        return
    if args.record_retry_read is not None:
        if args.record_retry_read.resolve() != Path.cwd().resolve():
            parser.error("retry read hook must run in its owned workspace")
        raw = sys.stdin.read(_RETRY_MAX_HOOK + 1)
        if len(raw) > _RETRY_MAX_HOOK:
            parser.error("retry read hook input exceeds its bound")
        _record_retry_read(args.record_retry_read, json.loads(raw))
        return
    if any(value is None for value in (args.port, args.response, args.log_file, args.ready_file)):
        parser.error("--port, --response, --log-file and --ready-file are required for serving")
    if args.scenario in {*_RETRY_SCENARIOS, *_RESPONSES_RETRY_SCENARIOS}:
        if args.retry_workspace is None or not args.retry_workspace.is_dir():
            parser.error("retry scenarios require --retry-workspace")
        if not 0 <= args.stream_delay <= 1 or args.stream_lines != 2 or len(args.response) > 256:
            parser.error("retry scenarios require two lines, delay <= 1s and a bounded final")
        _Handler.retry_workspace = args.retry_workspace.resolve()
    if args.scenario in _APPROVAL_SCENARIOS:
        if args.approval_workspace is None or not args.approval_workspace.is_dir():
            parser.error("approval scenarios require --approval-workspace")
        if not 0 <= args.stream_delay <= 1 or args.stream_lines != 2 or len(args.response) > 256:
            parser.error("approval scenarios require two lines, delay <= 1s and a bounded final")
        _Handler.approval_workspace = args.approval_workspace.resolve()

    if args.scenario in {
        *_APPROVAL_SCENARIOS,
        *_RESPONSES_RETRY_SCENARIOS,
        "sandbox_mcp_oauth",
        "sandbox_copilot_tool",
        "sandbox_provider_legacy",
        "sandbox_provider_native",
    }:

        def stop_approval_provider(_signum, _frame):
            # Opt-in fault/approval runs require graceful SIGTERM evidence.
            # Raising on the main thread releases serve_forever before join.
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, stop_approval_provider)
    _Handler.response_text = args.response
    _Handler.log_file = args.log_file
    _Handler.scenario = args.scenario
    _Handler.subagent_delay = max(0.0, args.subagent_delay)
    _Handler.stream_delay = max(0.0, args.stream_delay)
    _Handler.stream_lines = max(1, args.stream_lines)
    if args.scenario == "sandbox_mcp_oauth":
        if args.mcp_oauth_workspace is None:
            parser.error("MCP OAuth scenario requires --mcp-oauth-workspace")
        from tests.fixtures.mcp_oauth_peer import start_peer

        _Handler.mcp_oauth_peer = start_peer(
            args.mcp_oauth_workspace,
            legacy=args.mcp_oauth_legacy,
            reauthorize=args.mcp_oauth_reauth,
        )

    server = _ReusableHTTPServer(("127.0.0.1", args.port), _Handler)
    bound_port = int(server.server_address[1])
    base = f"http://127.0.0.1:{bound_port}/v1"
    if args.scenario == "sandbox_copilot_tool":
        if args.copilot_home is None or not args.copilot_home.is_dir():
            parser.error("Copilot fixture requires its isolated --copilot-home")
        base = _prepare_copilot_peer(server, args.copilot_home)
    if args.scenario == "sandbox_provider_legacy":
        if args.provider_legacy_home is None or not args.provider_legacy_home.is_dir():
            parser.error("Provider legacy fixture requires its isolated --provider-legacy-home")
        from tests.fixtures.provider_legacy_peer import prepare

        base = prepare(server, args.provider_legacy_home)
    if args.scenario == "sandbox_provider_native":
        if args.provider_native_home is None or not args.provider_native_home.is_dir():
            parser.error("Provider native fixture requires its isolated --provider-native-home")
        from tests.fixtures.provider_native_peer import prepare

        base = prepare(server, args.provider_native_home)
    args.ready_file.parent.mkdir(parents=True, exist_ok=True)
    args.ready_file.write_text(f"ready {base}\n", encoding="utf-8")
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if args.scenario == "sandbox_provider_native":
            observer = object.__new__(_Handler)
            observer._write_eight_event(
                "provider-native-closed",
                requests=len(server._requests),
                handlers=len(server._handlers),
                pid=os.getpid(),
            )
        if args.scenario == "sandbox_provider_legacy":
            observer = object.__new__(_Handler)
            observer._write_eight_event(
                "provider-legacy-closed",
                requests=len(server._requests),
                handlers=len(server._handlers),
                pid=os.getpid(),
            )
        if args.scenario == "sandbox_copilot_tool":
            observer = object.__new__(_Handler)
            observer._write_eight_event(
                "copilot-provider-closed",
                requests=len(server._requests),
                handlers=len(server._handlers),
                pid=os.getpid(),
            )
        if _Handler.mcp_oauth_peer is not None:
            _Handler.mcp_oauth_peer.close()
        if args.scenario in _APPROVAL_SCENARIOS:
            with _Handler.log_lock, args.log_file.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "marker": "approval-provider-closed",
                            "pid": os.getpid(),
                            "requests": len(server._requests),
                            "handlers": len(server._handlers),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        if args.scenario in _RESPONSES_RETRY_SCENARIOS:
            observer = object.__new__(_Handler)
            observer._responses_record(
                "responses-provider-closed",
                pid=os.getpid(),
                requests=len(server._requests),
                handlers=len(server._handlers),
                main_requests=server.responses_retry.main_requests,
            )


if __name__ == "__main__":
    main()
