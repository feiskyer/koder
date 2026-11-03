#!/usr/bin/env python3
"""Validate and run scenario-based tmux coverage for Koder TUI features."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
import unicodedata
import uuid
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

if __package__:
    from . import fake_openai_chat_server as approval_fixture
    from .fake_openai_chat_server import (
        _RETRY_READ_PROOF,
        _RETRY_SAMPLE,
        _RETRY_SCENARIOS,
        _RETRY_TOOL_LOG,
    )
else:
    import fake_openai_chat_server as approval_fixture
    from fake_openai_chat_server import (
        _RETRY_READ_PROOF,
        _RETRY_SAMPLE,
        _RETRY_SCENARIOS,
        _RETRY_TOOL_LOG,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "tests" / "e2e" / "tui_feature_scenarios.json"
CLI_STARTUP_TIMEOUT_SECONDS = 60.0
RENDERER = "next"
MAX_RENDERER_RECEIPT_BYTES = 64 * 1024
MAX_RETRY_SESSION_ROWS = 64
MAX_RETRY_SESSION_BYTES = 64 * 1024
MAX_RESPONSES_CAPTURE_BYTES = 1024 * 1024
MAX_RESPONSES_VT_BYTES = 8 * 1024 * 1024
_RESPONSES_SOCKET: Path | None = None
_RESPONSES_TMUX_CONFIG: Path | None = None
COMPACT_PROMPT_PATTERN = re.compile(r"^([ \t]*›)(?:[ \t]|$)")
VALIDATION_LEVELS = {"smoke", "workflow", "acceptance"}
RAW_HEX_PATTERN = re.compile(r"^(?:[0-9a-fA-F]{2})(?:\s+[0-9a-fA-F]{2})*$")
TURN_ASSERTION_KEYS = (
    "expect_any",
    "expect_all",
    "expect_regex",
    "expect_not",
    "expect_occurrences",
    "expect_order",
    "expect_bottom_all",
    "expect_tail_all",
    "expect_session_dead",
    "expect_tmux_panes_min",
    "expect_tmux_any_pane_any",
    "expect_tmux_any_pane_all",
)
POST_ASSERTION_KEYS = {
    "file_contains",
    "file_glob_contains",
    "file_glob_not_contains",
    "file_not_contains",
    "file_occurrences",
    "path_exists",
    "path_glob_exists",
    "path_not_exists",
    "sqlite_contains",
}


@dataclass(frozen=True)
class ScenarioRef:
    suite: str
    name: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class RendererProbe:
    home: Path
    path: Path
    run_id: str
    requested_renderer: str
    runtime_python: str


@dataclass
class RawVTCapture:
    session: str
    path: Path
    process: subprocess.Popen
    renderer_receipt: dict[str, Any]
    complete: bool = False


class ResponsesEvidenceError(ValueError):
    """An incomplete export must remain RED and may require keeping its source."""

    def __init__(self, message: str, *, retain_workspace: bool, permission_denied=False) -> None:
        super().__init__(message)
        self.retain_workspace = retain_workspace
        self.permission_denied = permission_denied


class ResponsesCleanupError(RuntimeError):
    def __init__(self, message: str, *, denied_sources: set[str], permission_denied: bool) -> None:
        super().__init__(message)
        self.denied_sources = denied_sources
        self.permission_denied = permission_denied


class _ResponsesWorkspace:
    """Only Responses runs may retain unexported original evidence."""

    def __init__(self, *, prefix: str = "koder-scenario-") -> None:
        self.name = tempfile.mkdtemp(prefix=prefix)
        self.retained = False

    def cleanup(self) -> None:
        if not self.retained:
            # This exact path was allocated above, never supplied by a caller.
            shutil.rmtree(self.name)


def _prepare_renderer_probe(home: Path) -> RendererProbe:
    """Reserve a name, not a file: only the renderer may publish first-frame evidence."""
    home.mkdir(parents=True, exist_ok=True)
    home = home.resolve()
    run_id = uuid.uuid4().hex
    path = home / f".koder-tui-first-frame-{run_id}.json"
    # Never delete/reuse a pre-existing file, including a dangling symlink.
    if os.path.lexists(path):
        raise RuntimeError("renderer probe path must be fresh")
    return RendererProbe(home, path, run_id, RENDERER, sys.executable)


def _same_runtime_python(actual: str, expected: str) -> bool:
    actual_path, expected_path = Path(actual), Path(expected)
    # Resolving only the executable would also accept a different virtualenv
    # that happens to symlink to the same base Python. Aliases within the
    # selected environment (python / python3) are fine.
    try:
        return (
            actual_path.is_absolute()
            and actual_path.parent.resolve() == expected_path.parent.resolve()
            and actual_path.resolve() == expected_path.resolve()
        )
    except (OSError, RuntimeError, ValueError):
        return False


def _read_renderer_receipt(
    probe: RendererProbe, *, required: bool = False
) -> dict[str, Any] | None:
    """Read bounded, local evidence; missing/part-written JSON is not readiness."""
    if probe.path.parent.resolve() != probe.home:
        raise RuntimeError("renderer probe path escaped scenario HOME")
    try:
        metadata = probe.path.lstat()
    except FileNotFoundError:
        if required:
            raise RuntimeError("renderer first-frame receipt did not appear") from None
        return None
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError("renderer receipt must be a regular file, not a symlink")
    try:
        descriptor = os.open(
            probe.path,
            os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            handle = os.fdopen(descriptor, "rb")
        except BaseException:
            with suppress(OSError):
                os.close(descriptor)
            raise
        with handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or (
                opened.st_dev,
                opened.st_ino,
            ) != (metadata.st_dev, metadata.st_ino):
                raise RuntimeError("renderer receipt changed while opening")
            data = handle.read(MAX_RENDERER_RECEIPT_BYTES + 1)
    except OSError:
        raise RuntimeError("renderer receipt could not be read safely") from None
    if len(data) > MAX_RENDERER_RECEIPT_BYTES:
        raise RuntimeError("renderer receipt is too large")
    try:
        receipt = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError):
        if required:
            raise RuntimeError("renderer receipt is not complete JSON") from None
        return None
    if not isinstance(receipt, dict):
        raise RuntimeError("renderer receipt must be a JSON object")
    if type(receipt.get("protocol_version")) is not int or receipt["protocol_version"] != 1:
        raise RuntimeError("renderer receipt protocol_version must be 1")
    if receipt.get("stage") != "first_frame":
        raise RuntimeError("renderer receipt stage must be first_frame")
    for key in ("run_id", "requested_renderer", "effective_renderer", "ui_epoch", "runtime_python"):
        if not isinstance(receipt.get(key), str) or not receipt[key].strip():
            raise RuntimeError(f"renderer receipt {key} must be a non-empty string")
    for key in ("pid", "columns", "rows"):
        if type(receipt.get(key)) is not int or receipt[key] <= 0:
            raise RuntimeError(f"renderer receipt {key} must be a positive integer")
    if receipt["run_id"] != probe.run_id:
        raise RuntimeError("renderer receipt run_id does not match this run")
    for key in ("requested_renderer", "effective_renderer"):
        if receipt[key] != probe.requested_renderer:
            raise RuntimeError(
                f"renderer receipt {key} does not match requested {probe.requested_renderer}"
            )
    if not _same_runtime_python(receipt["runtime_python"], probe.runtime_python):
        raise RuntimeError("renderer receipt runtime_python does not match the selected runtime")
    # Retain only protocol fields, never arbitrary extra data in a receipt.
    return {
        key: receipt[key]
        for key in (
            "protocol_version",
            "stage",
            "run_id",
            "requested_renderer",
            "effective_renderer",
            "ui_epoch",
            "pid",
            "runtime_python",
            "columns",
            "rows",
        )
    }


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=True, timeout=30)


def _tmux(
    *args: str, check: bool = False, timeout: float = 30.0, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    tmux = shutil.which("tmux")
    if tmux is None:
        raise RuntimeError("tmux is not available")
    return subprocess.run(
        [
            tmux,
            *(
                ["-S", str(_RESPONSES_SOCKET), "-f", str(_RESPONSES_TMUX_CONFIG or os.devnull)]
                if _RESPONSES_SOCKET
                else []
            ),
            *args,
        ],
        text=True,
        capture_output=True,
        check=check,
        timeout=timeout,
        env=env,
    )


def _load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _harness_command_names() -> set[str]:
    sys.path.insert(0, str(PROJECT_ROOT))
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

    handler = HarnessInteractiveCommandHandler(emit_console=False)
    return set(handler.commands)


def _scenario_refs(manifest: dict[str, Any]) -> list[ScenarioRef]:
    refs: list[ScenarioRef] = []
    for suite_name in ("slash_commands", "agents", "teams", "skills", "features"):
        suite = manifest.get(suite_name, {})
        if not isinstance(suite, dict):
            continue
        for name, payload in suite.items():
            if isinstance(payload, dict):
                refs.append(ScenarioRef(suite=suite_name, name=name, payload=payload))
    return refs


def _validation_level(payload: dict[str, Any]) -> str:
    level = payload.get("validation_level", "smoke")
    return level if isinstance(level, str) else ""


def _non_empty_string_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and bool(item.strip()) for item in value)
    )


def _validate_acceptance_metadata(ref: ScenarioRef) -> list[str]:
    if _validation_level(ref.payload) != "acceptance":
        return []

    errors: list[str] = []
    criteria = ref.payload.get("acceptance_criteria")
    artifacts = ref.payload.get("acceptance_artifacts")
    turns = ref.payload.get("turns", [])
    if not _non_empty_string_list(criteria):
        errors.append(f"{ref.suite}/{ref.name}: acceptance_criteria is required")
    if not _non_empty_string_list(artifacts):
        errors.append(f"{ref.suite}/{ref.name}: acceptance_artifacts is required")
    has_exact_visible_assertion = any(
        isinstance(turn, dict)
        and (
            turn.get("expect_all")
            or turn.get("expect_regex")
            or turn.get("expect_order")
            or turn.get("expect_tail_all")
            or (
                isinstance(turn.get("expect_occurrences"), dict)
                and any(
                    type(count) is int and count > 0
                    for count in turn["expect_occurrences"].values()
                )
            )
        )
        for turn in turns
    )
    if not has_exact_visible_assertion:
        errors.append(f"{ref.suite}/{ref.name}: acceptance needs exact visible assertions")
    has_durable_or_external_assertion = bool(ref.payload.get("post_assertions")) or any(
        isinstance(turn, dict)
        and (
            turn.get("expect_session_dead")
            or turn.get("expect_tmux_panes_min")
            or turn.get("capture") in ("visible", "history")
        )
        for turn in turns
    )
    if not has_durable_or_external_assertion:
        errors.append(
            f"{ref.suite}/{ref.name}: acceptance needs durable, external, or pane evidence"
        )
    return errors


def _validate_post_assertions(ref: ScenarioRef) -> list[str]:
    post_assertions = ref.payload.get("post_assertions", [])
    if post_assertions is None:
        return []
    if not isinstance(post_assertions, list):
        return [f"{ref.suite}/{ref.name}: post_assertions must be a list"]

    errors: list[str] = []
    for index, assertion in enumerate(post_assertions, start=1):
        if not isinstance(assertion, dict):
            errors.append(f"{ref.suite}/{ref.name}: post_assertion {index} must be an object")
            continue
        keys = [key for key in assertion if key in POST_ASSERTION_KEYS]
        if len(keys) != 1:
            errors.append(
                f"{ref.suite}/{ref.name}: post_assertion {index} needs exactly one of "
                + ", ".join(sorted(POST_ASSERTION_KEYS))
            )
            continue
        value = assertion[keys[0]]
        if keys[0] in {"path_exists", "path_not_exists", "path_glob_exists"}:
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{ref.suite}/{ref.name}: post_assertion {index} {keys[0]} needs a path"
                )
        elif keys[0] == "file_occurrences":
            if (
                not isinstance(value, list)
                or len(value) != 2
                or not isinstance(value[0], str)
                or not value[0].strip()
                or not isinstance(value[1], dict)
                or not value[1]
                or not all(
                    isinstance(text, str)
                    and bool(text.strip())
                    and isinstance(count, int)
                    and not isinstance(count, bool)
                    and count >= 0
                    for text, count in value[1].items()
                )
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: post_assertion {index} file_occurrences "
                    "needs [path, {text: exact-nonnegative-count}]"
                )
        elif keys[0] == "sqlite_contains":
            if (
                not isinstance(value, list)
                or len(value) != 3
                or not isinstance(value[0], str)
                or not value[0].strip()
                or not isinstance(value[1], str)
                or not value[1].strip()
                or not (
                    isinstance(value[2], str)
                    or (
                        isinstance(value[2], list)
                        and value[2]
                        and all(isinstance(item, str) for item in value[2])
                    )
                )
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: post_assertion {index} sqlite_contains needs "
                    "[path, select-query, text-or-text-list]"
                )
            elif not value[1].lstrip().lower().startswith("select"):
                errors.append(
                    f"{ref.suite}/{ref.name}: post_assertion {index} sqlite_contains query "
                    "must be SELECT-only"
                )
        else:
            if (
                not isinstance(value, list)
                or len(value) != 2
                or not isinstance(value[0], str)
                or not value[0].strip()
                or not (
                    isinstance(value[1], str)
                    or (
                        isinstance(value[1], list)
                        and value[1]
                        and all(isinstance(item, str) for item in value[1])
                    )
                )
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: post_assertion {index} {keys[0]} needs "
                    "[path, text-or-text-list]"
                )
    return errors


def validate_manifest(manifest: dict[str, Any], *, strict_acceptance: bool = False) -> list[str]:
    errors: list[str] = []
    command_names = _harness_command_names()
    slash_suite = manifest.get("slash_commands", {})
    if not isinstance(slash_suite, dict):
        return ["slash_commands must be an object"]

    scenario_commands = set(slash_suite)
    missing = sorted(command_names - scenario_commands)
    extra = sorted(scenario_commands - command_names)
    if missing:
        errors.append("missing slash command scenarios: " + ", ".join(missing))
    if extra:
        errors.append("unknown slash command scenarios: " + ", ".join(extra))

    required_suites = {"agents", "teams", "skills", "features"}
    for suite in required_suites:
        if not manifest.get(suite):
            errors.append(f"missing scenario suite: {suite}")

    for ref in _scenario_refs(manifest):
        payload = ref.payload
        if "renderer" in payload:
            # next is the only interactive renderer; there is nothing to select.
            errors.append(f"{ref.suite}/{ref.name}: renderer is no longer a scenario field")
        level = payload.get("validation_level", "smoke")
        if not isinstance(level, str) or level not in VALIDATION_LEVELS:
            errors.append(
                f"{ref.suite}/{ref.name}: validation_level must be one of "
                + ", ".join(sorted(VALIDATION_LEVELS))
            )
        purpose = payload.get("purpose")
        if not isinstance(purpose, str) or not purpose.strip():
            errors.append(f"{ref.suite}/{ref.name}: purpose is required")
        env = payload.get("env", {})
        if env and (
            not isinstance(env, dict)
            or not all(
                isinstance(key, str)
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                and isinstance(value, str)
                for key, value in env.items()
            )
        ):
            errors.append(f"{ref.suite}/{ref.name}: env must map env var names to strings")
        cli_args = payload.get("cli_args", [])
        if cli_args and (
            not isinstance(cli_args, list)
            or not all(isinstance(item, str) and item.strip() for item in cli_args)
        ):
            errors.append(f"{ref.suite}/{ref.name}: cli_args must contain strings")
        prelaunch_files = payload.get("prelaunch_files", [])
        if prelaunch_files and not isinstance(prelaunch_files, list):
            errors.append(f"{ref.suite}/{ref.name}: prelaunch_files must be a list")
        for index, item in enumerate(prelaunch_files, start=1):
            if not isinstance(item, dict):
                errors.append(f"{ref.suite}/{ref.name}: prelaunch_file {index} must be an object")
                continue
            if not isinstance(item.get("path"), str) or not item["path"].strip():
                errors.append(f"{ref.suite}/{ref.name}: prelaunch_file {index} needs a path")
            if "private" in item and item["private"] is not True:
                errors.append(
                    f"{ref.suite}/{ref.name}: prelaunch_file {index} private must be true"
                )
            if "source" in item:
                try:
                    _prelaunch_source(item["source"])
                    if "content" in item:
                        raise ValueError("choose source or content, not both")
                except (TypeError, ValueError) as exc:
                    errors.append(f"{ref.suite}/{ref.name}: prelaunch_file {index}: {exc}")
            elif not isinstance(item.get("content"), str):
                errors.append(f"{ref.suite}/{ref.name}: prelaunch_file {index} needs content")
        if "remain_on_exit" in payload and payload["remain_on_exit"] is not True:
            errors.append(f"{ref.suite}/{ref.name}: remain_on_exit must be true when present")
        teammate_mode = payload.get("teammate_mode", "tmux")
        if teammate_mode not in {"auto", "in-process", "tmux"}:
            errors.append(
                f"{ref.suite}/{ref.name}: teammate_mode must be auto, in-process, or tmux"
            )
        fake_openai = payload.get("fake_openai")
        if fake_openai is not None:
            if not isinstance(fake_openai, dict):
                errors.append(f"{ref.suite}/{ref.name}: fake_openai must be an object")
            else:
                port = fake_openai.get("port")
                if not isinstance(port, int) or isinstance(port, bool):
                    errors.append(f"{ref.suite}/{ref.name}: fake_openai.port must be an integer")
                elif not 0 <= port <= 65535:
                    errors.append(
                        f"{ref.suite}/{ref.name}: fake_openai.port must be from 0 through 65535"
                    )
                if (
                    not isinstance(fake_openai.get("response"), str)
                    or not fake_openai["response"].strip()
                ):
                    errors.append(f"{ref.suite}/{ref.name}: fake_openai.response is required")
                for key in ("log_file", "ready_file"):
                    if not isinstance(fake_openai.get(key), str) or not fake_openai[key].strip():
                        errors.append(f"{ref.suite}/{ref.name}: fake_openai.{key} is required")
                scenario_name = fake_openai.get("scenario")
                if "mcp_oauth_legacy" in fake_openai and (
                    fake_openai["mcp_oauth_legacy"] is not True
                    or scenario_name != "sandbox_mcp_oauth"
                ):
                    errors.append(
                        f"{ref.suite}/{ref.name}: mcp_oauth_legacy requires its MCP OAuth fixture"
                    )
                if "mcp_oauth_reauth" in fake_openai and (
                    fake_openai["mcp_oauth_reauth"] is not True
                    or scenario_name != "sandbox_mcp_oauth"
                    or fake_openai.get("mcp_oauth_legacy")
                ):
                    errors.append(
                        f"{ref.suite}/{ref.name}: mcp_oauth_reauth requires a migrated MCP OAuth fixture"
                    )
                if scenario_name is not None and scenario_name not in {
                    "single",
                    approval_fixture._UX_SCENARIO,
                    "git_query_mutation",
                    "sed_query_mutation",
                    "remember_memory_tool",
                    "init_project_tool",
                    "command_policy_tool",
                    "statusline_config_tool",
                    "sandbox_shell_tool",
                    "sandbox_workspace_tool",
                    "sandbox_skill_tool",
                    "sandbox_package_refresh",
                    "sandbox_mcp_oauth",
                    "sandbox_copilot_tool",
                    "sandbox_provider_legacy",
                    "sandbox_provider_native",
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
                    "streaming_subagent_tool",
                    "streaming_tool_error",
                    "streaming_tool_queue",
                    *_RETRY_SCENARIOS,
                    *approval_fixture._RESPONSES_RETRY_SCENARIOS,
                    *approval_fixture._APPROVAL_SCENARIOS,
                }:
                    errors.append(
                        f"{ref.suite}/{ref.name}: fake_openai.scenario must be single "
                        "or a supported streaming tool scenario"
                    )
                for option in ("stream_delay", "subagent_delay"):
                    option_value = fake_openai.get(option)
                    if option_value is not None and not isinstance(option_value, (int, float)):
                        errors.append(
                            f"{ref.suite}/{ref.name}: fake_openai.{option} must be a number"
                        )
                stream_lines = fake_openai.get("stream_lines")
                if stream_lines is not None and (
                    not isinstance(stream_lines, int)
                    or isinstance(stream_lines, bool)
                    or stream_lines <= 0
                ):
                    errors.append(
                        f"{ref.suite}/{ref.name}: fake_openai.stream_lines must be a "
                        "positive integer"
                    )
                if scenario_name in {
                    *_RETRY_SCENARIOS,
                    *approval_fixture._RESPONSES_RETRY_SCENARIOS,
                } and (
                    port != 0
                    or stream_lines != 2
                    or type(fake_openai.get("stream_delay")) not in (int, float)
                    or not 0 <= fake_openai["stream_delay"] <= 1
                    or not isinstance(fake_openai.get("response"), str)
                    or len(fake_openai["response"]) > 256
                ):
                    errors.append(
                        f"{ref.suite}/{ref.name}: retry fixture requires an ephemeral port, "
                        "two lines, delay <= 1s and a bounded final"
                    )
        if (
            isinstance(env, dict)
            and any(
                isinstance(value, str) and "$FAKE_OPENAI_URL" in value for value in env.values()
            )
            and not isinstance(fake_openai, dict)
        ):
            errors.append(f"{ref.suite}/{ref.name}: $FAKE_OPENAI_URL requires fake_openai")
        turns = payload.get("turns")
        if not isinstance(turns, list) or len(turns) < 2:
            errors.append(f"{ref.suite}/{ref.name}: at least two interactive turns are required")
            continue
        if ref.suite == "slash_commands" and not any(
            isinstance(turn, dict)
            and isinstance(turn.get("send"), str)
            and turn["send"].split()[0] in {f"/{ref.name}", f"/{ref.name.replace('_', '-')}"}
            for turn in turns
        ):
            errors.append(f"{ref.suite}/{ref.name}: no turn sends /{ref.name}")
        for index, turn in enumerate(turns, start=1):
            if not isinstance(turn, dict):
                errors.append(f"{ref.suite}/{ref.name}: turn {index} must be an object")
                continue
            if "fixture_files" in turn:
                try:
                    _validate_fixture_files(turn["fixture_files"])
                except ValueError as error:
                    errors.append(f"{ref.suite}/{ref.name}: turn {index}: {error}")
            has_send = isinstance(turn.get("send"), str) and bool(turn["send"].strip())
            if "copilot_auth" in turn and (
                not isinstance(fake_openai, dict)
                or fake_openai.get("scenario") != "sandbox_copilot_tool"
                or turn["copilot_auth"] not in {"revoke", "login"}
                or turn.get("send") != "/vault status"
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: Copilot auth requires its owned fixture and Vault status turn"
                )
            if "sandbox_bridge_tool" in turn and (
                not isinstance(turn["sandbox_bridge_tool"], str)
                or not turn["sandbox_bridge_tool"].startswith("mcp__")
                or not has_send
                or not (
                    turn["send"] == "/sandbox bridge receive $SANDBOX_BRIDGE_CALL"
                    or turn["send"].endswith("KODER_BRIDGE_RETURN $SANDBOX_BRIDGE_FILE")
                )
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: sandbox_bridge_tool requires a bridge receive or returned-file read"
                )
            if "sandbox_output_path" in turn:
                node = turn.get("sandbox_output_node")
                if node is not None:
                    valid_output = (
                        isinstance(node, str)
                        and re.fullmatch(r"root(?:/[A-Za-z0-9_-]+){3}", node)
                        and isinstance(turn.get("sandbox_output_session"), str)
                        and re.fullmatch(r"[A-Za-z0-9_-]+", turn["sandbox_output_session"])
                        and isinstance(turn["sandbox_output_path"], str)
                        and re.fullmatch(r"[A-Za-z0-9_.-]+", turn["sandbox_output_path"])
                        and turn["sandbox_output_path"] not in {".", ".."}
                        and has_send
                        and re.fullmatch(
                            rf"/sandbox node {re.escape(node)} artifacts --generation \$SANDBOX_OUTPUT_GENERATION "
                            r"(?:show \$SANDBOX_OUTPUT_ID|transfer \$SANDBOX_OUTPUT_ID "
                            r"--to root(?:/[A-Za-z0-9_-]+){3} --transfer-id [0-9a-f]{32})",
                            turn["send"],
                        )
                    )
                else:
                    valid_output = (
                        isinstance(turn["sandbox_output_path"], str)
                        and turn["sandbox_output_path"].startswith("repo/")
                        and has_send
                        and re.fullmatch(
                            r"/sandbox artifacts (?:transfer \$SANDBOX_OUTPUT_ID --to main --transfer-id [0-9a-f]{32}"
                            r"|(?:save|show|reconcile) \$SANDBOX_OUTPUT_ID)",
                            turn["send"],
                        )
                    )
                if not valid_output:
                    errors.append(
                        f"{ref.suite}/{ref.name}: sandbox_output_path requires an exact output save, show, reconcile or transfer command"
                    )
            if "sandbox_package_batch" in turn and (
                not isinstance(turn["sandbox_package_batch"], str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", turn["sandbox_package_batch"])
                or turn.get("send")
                != f"/sandbox setup --package {turn['sandbox_package_batch']} --batch $SANDBOX_PACKAGE_BATCH"
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: sandbox_package_batch requires an exact package setup command"
                )
            if "sandbox_child_agent" in turn and (
                not isinstance(turn["sandbox_child_agent"], str)
                or not turn["sandbox_child_agent"].strip()
                or not has_send
                or (
                    turn["send"] != "/resume $SANDBOX_CHILD_SESSION"
                    and "sandbox_call_id" not in turn
                )
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: sandbox_child_agent requires an exact resume or approval command"
                )
            if "sandbox_call_id" in turn and (
                not isinstance(turn["sandbox_call_id"], str)
                or not has_send
                or turn["send"].split()
                not in (
                    ["/sandbox", "approve", "$SANDBOX_APPROVAL_ID"],
                    ["/sandbox", "reject", "$SANDBOX_APPROVAL_ID"],
                    ["/sandbox", "memory", "approve", "$SANDBOX_APPROVAL_ID"],
                    ["/sandbox", "memory", "reject", "$SANDBOX_APPROVAL_ID"],
                )
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: sandbox_call_id requires an exact approve/reject command"
                )
            has_type = isinstance(turn.get("type"), str) and bool(turn["type"].strip())
            has_keys = isinstance(turn.get("keys"), list) and bool(turn["keys"])
            raw_hex = turn.get("raw_hex")
            has_raw_hex = isinstance(raw_hex, str) and bool(
                RAW_HEX_PATTERN.fullmatch(raw_hex.strip())
            )
            has_wait = isinstance(turn.get("wait"), (int, float))
            has_resize = isinstance(turn.get("resize"), dict)
            has_kill_tmux_pane = isinstance(turn.get("kill_tmux_pane_matching"), str) and bool(
                turn["kill_tmux_pane_matching"].strip()
            )
            if not any(
                [
                    has_send,
                    has_type,
                    has_keys,
                    has_raw_hex,
                    has_wait,
                    has_resize,
                    has_kill_tmux_pane,
                    turn.get("expect_session_dead"),
                ]
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: turn {index} needs an action or session-dead check"
                )
            if "raw_hex" in turn and not has_raw_hex:
                errors.append(
                    f"{ref.suite}/{ref.name}: turn {index} raw_hex needs space-separated "
                    "two-digit hexadecimal octets"
                )
            if has_resize:
                resize = turn["resize"]
                if not isinstance(resize.get("width"), int) or not isinstance(
                    resize.get("height"), int
                ):
                    errors.append(
                        f"{ref.suite}/{ref.name}: turn {index} resize needs integer width/height"
                    )
            if "await_ready" in turn and turn["await_ready"] is not True:
                errors.append(f"{ref.suite}/{ref.name}: turn {index} await_ready may only be true")
            if "kill_tmux_pane_matching" in turn and not has_kill_tmux_pane:
                errors.append(
                    f"{ref.suite}/{ref.name}: turn {index} kill_tmux_pane_matching needs text"
                )
            if "capture" in turn and turn["capture"] not in ("visible", "history"):
                errors.append(
                    f"{ref.suite}/{ref.name}: turn {index} capture must be visible or history"
                )
            if "capture_ansi" in turn and (
                turn["capture_ansi"] is not True or "capture" not in turn
            ):
                errors.append(
                    f"{ref.suite}/{ref.name}: turn {index} capture_ansi must be true and "
                    "needs capture visible or history"
                )
            if "expect_occurrences" in turn:
                occurrences = turn["expect_occurrences"]
                if (
                    not isinstance(occurrences, dict)
                    or not occurrences
                    or not all(
                        isinstance(text, str)
                        and bool(text.strip())
                        and type(count) is int
                        and count >= 0
                        for text, count in occurrences.items()
                    )
                ):
                    errors.append(
                        f"{ref.suite}/{ref.name}: turn {index} expect_occurrences must map "
                        "non-empty literal strings to non-negative integer counts"
                    )
            if "expect_order" in turn and not _non_empty_string_list(turn["expect_order"]):
                errors.append(
                    f"{ref.suite}/{ref.name}: turn {index} expect_order needs a non-empty "
                    "list of non-empty literal strings"
                )
            if "expect_tail_all" in turn and not _non_empty_string_list(turn["expect_tail_all"]):
                errors.append(
                    f"{ref.suite}/{ref.name}: turn {index} expect_tail_all needs a non-empty "
                    "list of non-empty literal strings"
                )
            if "join_wrapped_rows" in turn and turn["join_wrapped_rows"] is not True:
                errors.append(
                    f"{ref.suite}/{ref.name}: turn {index} join_wrapped_rows may only be true"
                )
            if "expect_tail_window" in turn:
                window = turn["expect_tail_window"]
                if type(window) is not int or window <= 0:
                    errors.append(
                        f"{ref.suite}/{ref.name}: turn {index} expect_tail_window must be "
                        "a positive integer"
                    )
                if "expect_tail_all" not in turn:
                    errors.append(
                        f"{ref.suite}/{ref.name}: turn {index} expect_tail_window "
                        "requires expect_tail_all"
                    )
            if "assert_stable_for" in turn:
                seconds = turn["assert_stable_for"]
                if (
                    type(seconds) not in (int, float)
                    or not 0 <= seconds <= 10
                    or not math.isfinite(seconds)
                ):
                    errors.append(
                        f"{ref.suite}/{ref.name}: turn {index} assert_stable_for must be "
                        "finite seconds from 0 through 10"
                    )
            expect_any = turn.get("expect_any", [])
            expect_all = turn.get("expect_all", [])
            expect_regex = turn.get("expect_regex", [])
            expect_not = turn.get("expect_not", [])
            expect_bottom_all = turn.get("expect_bottom_all", [])
            for field_name, field_value in (
                ("expect_any", expect_any),
                ("expect_all", expect_all),
                ("expect_regex", expect_regex),
                ("expect_not", expect_not),
                ("expect_bottom_all", expect_bottom_all),
            ):
                if field_value and (
                    not isinstance(field_value, list)
                    or not all(isinstance(item, str) for item in field_value)
                ):
                    errors.append(
                        f"{ref.suite}/{ref.name}: turn {index} {field_name} must contain strings"
                    )
            for pattern in expect_regex:
                if isinstance(pattern, str):
                    try:
                        re.compile(pattern)
                    except re.error as exc:
                        errors.append(
                            f"{ref.suite}/{ref.name}: turn {index} invalid expect_regex "
                            f"{pattern!r}: {exc}"
                        )
            has_tmux_pane_assertion = any(
                key in turn
                for key in (
                    "expect_tmux_panes_min",
                    "expect_tmux_any_pane_any",
                    "expect_tmux_any_pane_all",
                )
            )
            if (
                not turn.get("expect_session_dead")
                and not expect_any
                and not expect_all
                and not expect_regex
                and not expect_not
                and not expect_bottom_all
                and not turn.get("expect_tail_all")
                and not turn.get("expect_occurrences")
                and not turn.get("expect_order")
                and not has_tmux_pane_assertion
            ):
                errors.append(f"{ref.suite}/{ref.name}: turn {index} needs an assertion")
        if strict_acceptance:
            errors.extend(_validate_acceptance_metadata(ref))
        errors.extend(_validate_post_assertions(ref))
        errors.extend(_validate_approval_scenario(ref))
        errors.extend(_validate_responses_scenario(ref))
    return errors


def _validate_responses_scenario(ref: ScenarioRef) -> list[str]:
    fake = ref.payload.get("fake_openai")
    mode = fake.get("scenario") if isinstance(fake, dict) else None
    responses = mode in approval_fixture._RESPONSES_RETRY_SCENARIOS
    errors = []
    stages = []
    for turn in ref.payload.get("turns", []):
        if not isinstance(turn, dict):
            continue
        if "responses_editor" in turn:
            editor = turn["responses_editor"]
            if (
                not responses
                or not isinstance(editor, dict)
                or set(editor) != {"text", "caret"}
                or editor.get("text") != approval_fixture._RESPONSES_DRAFT
                or type(editor.get("caret")) is not int
                or not 0 <= editor["caret"] <= len(approval_fixture._RESPONSES_DRAFT)
            ):
                errors.append(f"{ref.name}: Responses editor needs its exact bounded draft/caret")
        if "responses_checkpoint" in turn:
            stage = turn["responses_checkpoint"]
            stages.append(stage)
            if not responses or stage not in {"fault", "final"} or "responses_editor" not in turn:
                errors.append(f"{ref.name}: invalid Responses checkpoint/editor evidence")
    if responses:
        env = ref.payload.get("env", {})
        explicit = mode in approval_fixture._RESPONSES_EXPLICIT_MODES
        if (
            ref.payload.get("cli_args") != ["--session", ref.name]
            or env.get("KODER_MODEL") != "openai/gpt-4.1"
            or env.get("KODER_SMALL_MODEL") != "openai/gpt-4.1-mini"
            or env.get("KODER_BASE_URL") != "$FAKE_OPENAI_URL"
            or env.get("KODER_API_KEY") != "synthetic-responses-fixture-key"
            or any("RETR" in key or "TIMEOUT" in key or "PERMISSION" in key for key in env)
            or stages != (["fault", "final"] if explicit else ["final"])
        ):
            errors.append(
                f"{ref.name}: Responses requires its native isolated route and ordered checkpoints"
            )
    return errors


def _validate_approval_scenario(ref: ScenarioRef) -> list[str]:
    fake = ref.payload.get("fake_openai")
    mode = fake.get("scenario") if isinstance(fake, dict) else None
    approval = mode in approval_fixture._APPROVAL_SCENARIOS
    errors = []
    for turn in ref.payload.get("turns", []):
        if not isinstance(turn, dict):
            continue
        fields = turn.get("approval_fields")
        if any(
            key in turn
            for key in (
                "approval_fields",
                "approval_checkpoint",
                "approval_hangup",
                "approval_slot",
            )
        ):
            if not approval:
                errors.append(f"{ref.name}: approval actions require an opt-in approval fixture")
        if fields is not None and (
            not isinstance(fields, dict)
            or not fields
            or not set(fields) <= {"selected", "draft", "target"}
            or not all(isinstance(value, str) for value in fields.values())
            or not (("selected" in fields and "target" in fields) ^ ("draft" in fields))
            or turn.get("capture") != "visible"
        ):
            errors.append(
                f"{ref.name}: approval_fields requires one visible selected/target or draft"
            )
        if "approval_checkpoint" in turn and turn["approval_checkpoint"] not in {
            "pending",
            "first-decided",
            "settled",
        }:
            errors.append(f"{ref.name}: unknown approval checkpoint")
        if "approval_slot" in turn and (
            mode != "approval_concurrent"
            or type(turn["approval_slot"]) is not int
            or turn["approval_slot"] not in (0, 1)
        ):
            errors.append(f"{ref.name}: approval_slot requires concurrent slot 0 or 1")
        if "approval_hangup" in turn and (
            turn["approval_hangup"] is not True
            or mode != "approval_hangup"
            or not turn.get("expect_session_dead")
            or any(key in turn for key in ("send", "type", "keys", "raw_hex"))
        ):
            errors.append(f"{ref.name}: approval_hangup is only an explicit pane-closure action")
    if approval:
        fake = ref.payload["fake_openai"]
        if (
            ref.payload.get("cli_args") != ["--session", ref.name]
            or fake.get("port") != 0
            or fake.get("stream_lines") != 2
            or type(fake.get("stream_delay")) not in (float, int)
            or not 0 <= fake["stream_delay"] <= 1
            or len(fake.get("response", "")) > 256
            or ref.payload.get("prelaunch_files")
        ):
            errors.append(f"{ref.name}: approval fixture requires a bounded, private next session")
    return errors


def _expand_scenario_path(value: str, *, home: Path, repo: Path) -> Path:
    expanded = value.replace("$HOME", str(home)).replace("$REPO", str(repo))
    return Path(expanded).expanduser()


def _expand_scenario_text(value: str, *, home: Path, repo: Path) -> str:
    from koder_agent.harness.version_info import resolve_runtime_version

    return (
        value.replace("$HOME", str(home))
        .replace("$REPO", str(repo))
        .replace("$RUNTIME_VERSION", resolve_runtime_version())
        .replace(
            "$RUNTIME_PYTHON_PATTERN",
            re.escape(str(Path(sysconfig.get_path("scripts")) / "python"))
            + r"(?:3(?:\.\d+)?)?"
            + (r"\.exe" if os.name == "nt" else "")
            + r"(?=\s|$)",
        )
        .replace("$RUNTIME_PYTHON_RESOLVED", str(Path(sys.executable).resolve()))
        .replace("$RUNTIME_PYTHON", sys.executable)
        .replace(
            "$RUNTIME_CLI",
            str(
                Path(sysconfig.get_path("scripts")) / ("koder.exe" if os.name == "nt" else "koder")
            ),
        )
    )


def _expand_scenario_glob(value: str, *, home: Path, repo: Path) -> list[Path]:
    expanded = value.replace("$HOME", str(home)).replace("$REPO", str(repo))
    return [Path(path) for path in sorted(glob.glob(str(Path(expanded).expanduser())))]


def _expand_scenario_env_value(
    value: str,
    *,
    home: Path,
    repo: Path,
    fake_openai_url: str | None = None,
) -> str:
    expanded = (
        value.replace("$HOME", str(home))
        .replace("$REPO", str(repo))
        .replace("$PATH", os.environ.get("PATH", ""))
    )
    if "$FAKE_OPENAI_URL" not in expanded:
        return expanded
    if fake_openai_url is None:
        raise RuntimeError("$FAKE_OPENAI_URL used without a fake OpenAI provider")
    return expanded.replace("$FAKE_OPENAI_URL", fake_openai_url)


def _expected_strings(value: str | list[str], *, home: Path, repo: Path) -> list[str]:
    strings = [value] if isinstance(value, str) else value
    return [_expand_scenario_text(item, home=home, repo=repo) for item in strings]


def _run_post_assertions(scenario: ScenarioRef, *, home: Path, repo: Path) -> list[str]:
    failures: list[str] = []
    for index, assertion in enumerate(scenario.payload.get("post_assertions", []), start=1):
        if "path_exists" in assertion:
            path = _expand_scenario_path(assertion["path_exists"], home=home, repo=repo)
            if not path.exists():
                failures.append(f"post_assertion {index}: expected path to exist: {path}")
            continue
        if "path_not_exists" in assertion:
            path = _expand_scenario_path(assertion["path_not_exists"], home=home, repo=repo)
            if path.exists():
                failures.append(f"post_assertion {index}: expected path not to exist: {path}")
            continue
        if "file_contains" in assertion:
            raw_path, expected = assertion["file_contains"]
            path = _expand_scenario_path(raw_path, home=home, repo=repo)
            if not path.exists():
                failures.append(f"post_assertion {index}: expected file to exist: {path}")
                continue
            content = path.read_text(encoding="utf-8")
            missing = [
                item
                for item in _expected_strings(expected, home=home, repo=repo)
                if item not in content
            ]
            if missing:
                failures.append(
                    f"post_assertion {index}: {path} missing "
                    + ", ".join(repr(item) for item in missing)
                )
            continue
        if "file_occurrences" in assertion:
            raw_path, expected = assertion["file_occurrences"]
            path = _expand_scenario_path(raw_path, home=home, repo=repo)
            if not path.exists():
                failures.append(f"post_assertion {index}: expected file to exist: {path}")
                continue
            content = path.read_text(encoding="utf-8")
            mismatches = []
            for item, expected_count in expected.items():
                expanded_item = _expand_scenario_text(item, home=home, repo=repo)
                actual_count = content.count(expanded_item)
                if actual_count != expected_count:
                    mismatches.append(
                        f"{expanded_item!r}: expected {expected_count}, found {actual_count}"
                    )
            if mismatches:
                failures.append(
                    f"post_assertion {index}: {path} occurrence mismatch: " + "; ".join(mismatches)
                )
            continue
        if "path_glob_exists" in assertion:
            matches = _expand_scenario_glob(assertion["path_glob_exists"], home=home, repo=repo)
            if not matches:
                failures.append(
                    f"post_assertion {index}: expected glob to match: "
                    f"{assertion['path_glob_exists']}"
                )
            continue
        if "file_glob_contains" in assertion:
            raw_pattern, expected = assertion["file_glob_contains"]
            matches = _expand_scenario_glob(raw_pattern, home=home, repo=repo)
            if not matches:
                failures.append(f"post_assertion {index}: expected glob to match: {raw_pattern}")
                continue
            missing = []
            for item in _expected_strings(expected, home=home, repo=repo):
                if not any(item in path.read_text(encoding="utf-8") for path in matches):
                    missing.append(item)
            if missing:
                failures.append(
                    f"post_assertion {index}: {raw_pattern} missing "
                    + ", ".join(repr(item) for item in missing)
                )
            continue
        if "file_glob_not_contains" in assertion:
            raw_pattern, forbidden = assertion["file_glob_not_contains"]
            matches = _expand_scenario_glob(raw_pattern, home=home, repo=repo)
            present = []
            for item in _expected_strings(forbidden, home=home, repo=repo):
                if any(item in path.read_text(encoding="utf-8") for path in matches):
                    present.append(item)
            if present:
                failures.append(
                    f"post_assertion {index}: {raw_pattern} unexpectedly contains "
                    + ", ".join(repr(item) for item in present)
                )
            continue
        if "file_not_contains" in assertion:
            raw_path, forbidden = assertion["file_not_contains"]
            path = _expand_scenario_path(raw_path, home=home, repo=repo)
            if not path.exists():
                continue
            content = path.read_text(encoding="utf-8")
            present = [
                item
                for item in _expected_strings(forbidden, home=home, repo=repo)
                if item in content
            ]
            if present:
                failures.append(
                    f"post_assertion {index}: {path} unexpectedly contains "
                    + ", ".join(repr(item) for item in present)
                )
            continue
        if "sqlite_contains" in assertion:
            raw_path, query, expected = assertion["sqlite_contains"]
            path = _expand_scenario_path(raw_path, home=home, repo=repo)
            if not path.exists():
                failures.append(f"post_assertion {index}: expected database to exist: {path}")
                continue
            try:
                with closing(sqlite3.connect(path)) as conn, conn:
                    rows = conn.execute(query).fetchall()
            except sqlite3.Error as exc:
                failures.append(f"post_assertion {index}: sqlite query failed for {path}: {exc}")
                continue
            content = "\n".join(
                "\t".join("" if value is None else str(value) for value in row) for row in rows
            )
            missing = [
                item
                for item in _expected_strings(expected, home=home, repo=repo)
                if item not in content
            ]
            if missing:
                failures.append(
                    f"post_assertion {index}: sqlite result from {path} missing "
                    + ", ".join(repr(item) for item in missing)
                )
    return failures


def _prepare_workspace(root: Path) -> tuple[Path, Path]:
    home = root / "home"
    repo = root / "repo"
    home.mkdir(parents=True, exist_ok=True)
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "AGENTS.md").write_text(
        "# Test project\n\nUse deterministic local outputs.\n", encoding="utf-8"
    )
    (repo / "docs").mkdir(parents=True, exist_ok=True)
    (repo / "docs" / "runtime-notes.md").write_text(
        "# MAGIC DOC: Runtime Notes\n\nKeep this fixture current.\n", encoding="utf-8"
    )
    (repo / "sample.txt").write_text("initial\n", encoding="utf-8")
    (repo / ".koder" / "skills" / "demo-skill").mkdir(parents=True, exist_ok=True)
    (repo / ".koder" / "skills" / "demo-skill" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo skill for tmux validation\ndisable-model-invocation: true\n---\nUse deterministic local output.\n",
        encoding="utf-8",
    )
    (repo / ".koder" / "agents").mkdir(parents=True, exist_ok=True)
    (repo / ".koder" / "agents" / "reviewer.md").write_text(
        "---\nname: reviewer\ndescription: Reviews fixture changes\ntools:\n  - Read\n  - Bash\nmodel: sonnet\npermissionMode: plan\n---\nYou review fixture changes.\n",
        encoding="utf-8",
    )
    plugin = home / ".koder" / "plugins" / "demo-plugin"
    (plugin / "skills" / "plugin-skill").mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.json").write_text(
        json.dumps({"name": "demo-plugin", "version": "1.0.0"}), encoding="utf-8"
    )
    (plugin / "skills" / "plugin-skill" / "SKILL.md").write_text(
        "---\nname: plugin-skill\ndescription: Plugin skill fixture\ndisable-model-invocation: true\n---\nPlugin skill body.\n",
        encoding="utf-8",
    )
    _run(["git", "init"], cwd=repo)
    _run(["git", "config", "user.email", "koder@example.invalid"], cwd=repo)
    _run(["git", "config", "user.name", "Koder Test"], cwd=repo)
    _run(["git", "add", "sample.txt"], cwd=repo)
    _run(["git", "commit", "-m", "initial"], cwd=repo)
    (repo / "sample.txt").write_text("initial\nchanged\n", encoding="utf-8")
    return home, repo


def _prelaunch_source(source: str) -> Path:
    """Only repository fixture paths may seed the disposable workspace."""
    if not isinstance(source, str) or not source or Path(source).is_absolute():
        raise ValueError("source must be a repository-relative fixture path")
    path = (PROJECT_ROOT / source).resolve()
    if not path.is_relative_to(PROJECT_ROOT / "tests/fixtures") or not path.is_file():
        raise ValueError("source must be an existing file inside tests/fixtures")
    return path


def _write_prelaunch_files(scenario: ScenarioRef, *, home: Path, repo: Path) -> None:
    for item in scenario.payload.get("prelaunch_files", []):
        path = _expand_scenario_path(item["path"], home=home, repo=repo)
        path.parent.mkdir(parents=True, exist_ok=True)
        if "source" in item:
            shutil.copyfile(_prelaunch_source(item["source"]), path)
        else:
            path.write_text(item["content"], encoding="utf-8")
        if item.get("private"):
            path.chmod(0o600)


def _validate_fixture_files(files):
    if not isinstance(files, dict) or len(files) > 16:
        raise ValueError("fixture_files must be a bounded map of repository paths to text")
    for path, content in files.items():
        if (
            not isinstance(path, str)
            or not path
            or Path(path).is_absolute()
            or ".." in Path(path).parts
            or "\\" in path
            or "\0" in path
            or not isinstance(content, str)
            or len(content.encode()) > 65536
        ):
            raise ValueError("fixture_files requires relative repository paths and bounded text")


def _write_fixture_files(files, *, repo):
    """Simulate an editor changing only this scenario's owned host copy."""
    _validate_fixture_files(files)
    for relative, content in files.items():
        path = repo / relative
        if not path.resolve().is_relative_to(repo.resolve()):
            raise ValueError("fixture file escaped the owned repository")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _prepare_retry_fixture(*, home: Path, repo: Path) -> None:
    """Opt in only the private user's read hook; leave permission/trust rules alone."""
    if (repo / _RETRY_SAMPLE).read_text(encoding="utf-8") != f"{_RETRY_READ_PROOF}\n":
        raise ValueError("retry fixture sample does not match its controlled read")
    if (repo / _RETRY_TOOL_LOG).exists():
        raise ValueError("retry fixture needs fresh independent read evidence")
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is not available")
    command = shlex.join(
        [
            uv,
            "run",
            "--no-project",
            "--no-env-file",
            "--no-config",
            "--offline",
            "--python",
            sys.executable,
            "python",
            str(PROJECT_ROOT / "scripts/fake_openai_chat_server.py"),
            "--record-retry-read",
            str(repo.resolve()),
        ]
    )
    settings = home / ".koder/settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    # No `once`, async dispatch, project approval, or new product interface.
    with settings.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "hooks": {
                    "PostToolUse": [
                        {
                            "matcher": "^read_file$",
                            "hooks": [{"type": "command", "command": command, "timeout": 5}],
                        }
                    ]
                }
            },
            handle,
        )


def _approval_settings_snapshot(*, home: Path, repo: Path) -> dict[str, str | None]:
    paths = {
        "user_settings": home / ".koder/settings.json",
        "saved_rules": home / ".koder/permissions.json",
        "project_settings": repo / ".koder/settings.json",
        "local_settings": repo / ".koder/settings.local.json",
    }
    return {
        key: approval_fixture._approval_read(path).hex() if os.path.lexists(path) else None
        for key, path in paths.items()
    }


def _prepare_approval_fixture(*, home: Path, repo: Path, mode: str) -> None:
    """Seed disposable append targets and synchronous observation-only hooks."""
    if (repo / approval_fixture._APPROVAL_HOOK_LOG).exists():
        raise ValueError("approval hooks must start without prior observations")
    for name in approval_fixture._APPROVAL_SCENARIOS[mode]:
        with (repo / f"approval-{name}.txt").open("xb") as handle:
            handle.write(approval_fixture._approval_seed(name))
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is not available")
    command = shlex.join(
        [
            uv,
            "run",
            "--no-project",
            "--no-env-file",
            "--no-config",
            "--offline",
            "--python",
            sys.executable,
            "python",
            str(PROJECT_ROOT / "scripts/fake_openai_chat_server.py"),
            "--record-approval-hook",
            str(repo.resolve()),
        ]
    )
    settings = home / ".koder/settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    with settings.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "hooks": {
                    event: [
                        {
                            "matcher": "^run_shell$",
                            "hooks": [{"type": "command", "command": command, "timeout": 5}],
                        }
                    ]
                    for event in ("PermissionRequest", "PermissionDenied", "PostToolUse")
                }
            },
            handle,
        )
    with (repo / "approval-settings-before.json").open("x", encoding="utf-8") as handle:
        json.dump(_approval_settings_snapshot(home=home, repo=repo), handle, sort_keys=True)


_APPROVAL_HINT = "↑↓ select · enter confirm · ctrl+o full details"
_APPROVAL_OPTION = re.compile(r" ([› ]) (\d+)\. (.+?)[ \t]*")
_APPROVAL_COMMAND = re.compile(r" \$ (.+?)[ \t]*")


def _approval_block(capture: str) -> dict[str, Any] | None:
    """Parse the sole active bottom approval option block (§11.3), else None.

    The block is the rows between the last full-width rule and its key hint.
    Only the status row may follow the hint, so a composer, a stale block or
    later output can never be mistaken for the current request. The block must
    carry exactly one shell preview, consecutively numbered options and exactly
    one selected row.
    """
    lines = capture.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    hints = [index for index, line in enumerate(lines) if line.strip() == _APPROVAL_HINT]
    if not hints:
        return None
    end = hints[-1]
    if sum(1 for line in lines[end + 1 :] if line.strip()) > 1 or len(hints) != 1:
        return None
    rules = [
        index
        for index, line in enumerate(lines[:end])
        if line.strip() and set(line.strip()) == {"─"} and len(line.strip()) >= 20
    ]
    if not rules:
        return None
    body = lines[rules[-1] + 1 : end]
    if not body or not body[0].strip():
        return None
    commands = [match.group(1) for line in body if (match := _APPROVAL_COMMAND.fullmatch(line))]
    options = [match.groups() for line in body if (match := _APPROVAL_OPTION.fullmatch(line))]
    selected = [number for marker, number, _label in options if marker == "›"]
    if (
        len(commands) != 1
        or not options
        or [int(number) for _marker, number, _label in options] != list(range(1, len(options) + 1))
        or len(selected) != 1
        or any(
            line.lstrip().startswith("› ") and not _APPROVAL_OPTION.fullmatch(line) for line in body
        )
    ):
        return None
    return {
        "title": body[0].strip(),
        "command": commands[0],
        "options": {number: label for _marker, number, label in options},
        "selected": selected[0],
    }


def _approval_fields_match(capture: str, expected: dict[str, str]) -> bool:
    """Anchor to the sole active bottom input, never a history/echo substring.

    An approval is the bottom option block (``selected`` option number plus the
    ``target`` inside its one ``$`` preview); a draft is the bottom composer row.
    These bounded scenarios keep their single-line draft within 160 columns.
    They do not claim general wrapped-composer or native IME coverage.
    """
    if "selected" in expected:
        block = _approval_block(capture)
        return (
            block is not None
            and block["title"] == "Run shell command"
            and block["selected"] == expected["selected"]
            and expected["target"] in block["command"]
            and block["options"].get("1") == "Yes, once (y)"
            and block["options"].get(str(len(block["options"])))
            == "No, and tell Koder what to do instead (n / esc)"
        )
    lines = capture.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if _approval_block(capture) is not None:
        return False
    inputs = [
        match.group(1).rstrip()
        for index, line in enumerate(lines)
        if index >= len(lines) - 6 and (match := re.fullmatch(r"[ \t]*› ?(.*)", line))
    ]
    return bool(inputs) and inputs[-1] == expected["draft"]


def _approval_prompt_identity(capture: str, mode: str) -> dict[str, str]:
    identifiers = re.findall(r"(?m)^Request: ([0-9a-f]{32}):([0-9a-f]{32})[ \t]*$", capture)
    block = _approval_block(capture)
    if len(identifiers) != 1 or block is None or "Request details" not in capture:
        raise ValueError("approval details lack one current request identity/command")
    command = block["command"]
    matches = [
        call
        for call in approval_fixture._approval_calls(mode)
        if json.loads(call["function"]["arguments"])["command"] == command
    ]
    if len(matches) != 1:
        raise ValueError("approval details target is not an issued call")
    request_id, lease_id = identifiers[0]
    return {
        "request_id": request_id,
        "lease_id": lease_id,
        "call_id": matches[0]["id"],
        "command": command,
    }


def _approval_current_target(capture: str) -> str | None:
    """Select only a known full command in the current, untouched approval block."""
    block = _approval_block(capture)
    if block is None:
        return None
    for name, call in zip(
        approval_fixture._APPROVAL_SCENARIOS["approval_concurrent"],
        approval_fixture._approval_calls("approval_concurrent"),
        strict=True,
    ):
        if block["command"] == json.loads(call["function"]["arguments"])[
            "command"
        ] and _approval_fields_match(capture, {"selected": "1", "target": f"approval-{name}.txt"}):
            return name
    return None


def _resolve_concurrent_approval_turn(
    session: str,
    turn: dict[str, Any],
    first_target: str | None,
) -> tuple[dict[str, Any], str | None]:
    """Bind this fixture's authorized n/y to identity, not task scheduling order."""
    if "approval_slot" not in turn:
        return turn, first_target
    slot = turn["approval_slot"]
    if type(slot) is not int or slot not in (0, 1):
        raise ValueError("invalid concurrent approval slot")
    if first_target is None:
        if (
            slot != 0
            or turn.get("approval_checkpoint") != "pending"
            or any(key in turn for key in ("send", "type", "keys", "raw_hex"))
        ):
            raise ValueError("observe the empty first approval before sending any answer")
        deadline = time.monotonic() + _turn_assertion_timeout(turn)
        while time.monotonic() < deadline:
            first_target = _approval_current_target(_capture_visible(session))
            if first_target is not None:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("no exact empty controlled approval panel appeared")
    if first_target not in {"deny", "allow"}:
        raise ValueError("unrecognized first approval target")
    target = first_target if slot == 0 else "allow" if first_target == "deny" else "deny"

    def bind(value):
        if isinstance(value, str):
            return value.replace("$APPROVAL_TARGET", f"approval-{target}.txt").replace(
                "$APPROVAL_ANSWER", "y" if target == "allow" else "n"
            )
        if isinstance(value, dict):
            return {key: bind(item) for key, item in value.items()}
        if isinstance(value, list):
            return [bind(item) for item in value]
        return value

    return bind(turn), first_target


def _resolve_sandbox_bridge_turn(turn, *, home, repo, session, receipt):
    receive = turn["send"] == "/sandbox bridge receive $SANDBOX_BRIDGE_CALL"
    matches = []
    for path in (home / ".koder" / "sandboxes").glob("*/state.json"):
        if path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("sandbox bridge state exceeded fixture bound")
        state = json.loads(path.read_text())
        if state.get("origin") != str(repo.resolve()):
            continue
        for record in (state.get("content") or {}).get("bridge_calls", []):
            if (
                record["receiver"]["public_tool"] == turn["sandbox_bridge_tool"]
                and record["call_outcome"] == "success"
                and record["return_transfer_outcome"] == ("blocked" if receive else "complete")
            ):
                matches.append((state, record))
    if len(matches) != 1:
        raise ValueError("expected one matching completed source MCP bridge call")
    state, record = matches[0]
    identifier = record["id"]
    if not re.fullmatch(r"[0-9a-f]{32}", identifier):
        raise ValueError("invalid bridge call identity in fixture")
    if receive:
        value, token = identifier, "$SANDBOX_BRIDGE_CALL"
    else:
        artifacts = [
            item
            for item in state["content"]["artifacts"]
            if item["id"] in record["returned_artifacts"]
        ]
        if len(artifacts) != 1 or artifacts[0]["identity"] != record["identity"]:
            raise ValueError("expected one bridge return file from the same workspace")
        value = str(Path(state["sandbox_state"]["manifest"]["root"]) / artifacts[0]["path"])
        token = "$SANDBOX_BRIDGE_FILE"
    if value not in _capture_visible(session):
        raise ValueError("the exact bridge call or returned path must be visible before use")
    command = turn["send"].replace(token, value)
    receipt.write_text(json.dumps({"call_id": identifier, "value": value, "command": command}))
    return {**turn, "send": command}


def _resolve_sandbox_output_turn(turn, *, home, repo, session, receipt):
    saving = turn["send"] == "/sandbox artifacts save $SANDBOX_OUTPUT_ID"
    node = turn.get("sandbox_output_node")
    expected_session = None
    if node is not None:
        root_session = turn["sandbox_output_session"]
        reference = hashlib.sha256(f"{repo.resolve()}\0{root_session}".encode()).hexdigest()
        reference_root = home / ".koder" / "native-agents" / reference
        source_path = reference_root / "source.json"
        if source_path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("native graph reference exceeded fixture bound")
        source = json.loads(source_path.read_text())
        graph_id = source.get("graph_id", "")
        if (
            source.get("origin") != str(repo.resolve())
            or source.get("session_id") != root_session
            or not isinstance(graph_id, str)
            or not re.fullmatch(r"[0-9a-f]{32}", graph_id)
        ):
            raise ValueError("native graph reference belongs to a different fixture")
        node_digest = hashlib.sha256(json.dumps(node).encode()).hexdigest()[:24]
        expected_session = f"{root_session}.native.{node_digest}"
        paths = [reference_root / graph_id / "nodes" / node_digest / "workspace" / "state.json"]
    else:
        paths = (home / ".koder" / "sandboxes").glob("*/state.json")
    matches = []
    for path in paths:
        if path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("sandbox output state exceeded fixture bound")
        state = json.loads(path.read_text())
        if state.get("origin") != str(repo.resolve()):
            continue
        if node is not None and (
            state.get("session_id") != expected_session
            or state["control"]["identity"]["session_id"] != expected_session
            or state["control"]["identity"]["node_id"] != node
        ):
            raise ValueError("saved native output belongs to a different source node or session")
        for record in (state.get("content") or {}).get("outputs", []):
            if (
                record["path"] == turn["sandbox_output_path"]
                and record["identity"] == state["control"]["identity"]
                and record["status"] == "complete"
                and record["save_status"] == ("unsaved" if saving else "saved")
            ):
                matches.append((record, path))
    if len(matches) != 1:
        raise ValueError(
            "expected one matching complete current output artifact with "
            + ("unsaved" if saving else "saved")
            + " storage status"
        )
    record, path = matches[0]
    identifier = record["id"]
    visible = _capture_visible(session)
    if (
        not re.fullmatch(r"[0-9a-f]{32}", identifier)
        or f"{identifier}: {record['path']}" not in visible
    ):
        raise ValueError("the exact output artifact identity and path must be visible before use")
    command = turn["send"].replace("$SANDBOX_OUTPUT_ID", identifier)
    details = {"artifact_id": identifier, "identity": record["identity"]}
    if node is not None:
        generation = record["identity"]["generation"]
        if (
            not re.fullmatch(r"[0-9a-f]{32}", generation)
            or f"generation: {generation}" not in visible
        ):
            raise ValueError("the exact saved output generation must be visible before use")
        command = command.replace("$SANDBOX_OUTPUT_GENERATION", generation)
        details.update(
            source_node=node,
            source_session=expected_session,
            root_session=turn["sandbox_output_session"],
            generation=generation,
            state_path=str(path),
        )
    receipt.write_text(json.dumps({**details, "command": command}))
    return {**turn, "send": command}


def _resolve_sandbox_package_turn(turn, *, home, repo, session, receipt):
    package_id = turn["sandbox_package_batch"]
    matches = []
    for path in (home / ".koder" / "sandboxes").glob("*/state.json"):
        if path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("sandbox package state exceeded fixture bound")
        record = json.loads(path.read_text())
        if record.get("origin") != str(repo.resolve()):
            continue
        for batch in (record.get("content") or {}).get("package_refreshes", []):
            package = batch.get("packages", {}).get(package_id, {})
            if (
                package.get("status") == "requires_setup"
                and package.get("reason") == "preparation_requires_NEXT03"
            ):
                matches.append(batch["id"])
    if (
        len(matches) != 1
        or not re.fullmatch(r"[0-9a-f]{32}", matches[0])
        or matches[0] not in _capture_visible(session)
    ):
        raise ValueError("the exact frozen package batch must be visible before preparing it")
    command = turn["send"].replace("$SANDBOX_PACKAGE_BATCH", matches[0])
    receipt.write_text(
        json.dumps({"package_id": package_id, "batch_id": matches[0], "command": command})
    )
    return {**turn, "send": command}


def _resolve_sandbox_child_turn(turn, *, home, repo, session, receipt):
    visible = _capture_visible(session)
    background = "subagent-agent-" in visible
    deadline = time.monotonic() + (_turn_assertion_timeout(turn) if background else 0)
    while True:
        matches = []
        for path in (home / ".koder" / "sandboxes").glob("*/state.json"):
            if path.stat().st_size > 2 * 1024 * 1024:
                raise ValueError("sandbox child state exceeded fixture bound")
            record = json.loads(path.read_text())
            pending = record.get("run_state") or {}
            if record.get("settings_origin") != str(repo.resolve()) or record.get("origin") == str(
                repo.resolve()
            ):
                continue
            if pending.get("phase") == "paused" and any(
                row.get("agent") == turn["sandbox_child_agent"]
                for row in pending.get("approvals", [])
            ):
                matches.append(record)
        if len(matches) == 1:
            candidate = matches[0]
            identity = candidate.get("session_id", "")
            agent_id = identity.removeprefix("subagent-")
            agent_path = home / ".koder" / "agents" / f"{agent_id}.json"
            if not background or (
                re.fullmatch(r"agent-[a-f0-9]+", agent_id)
                and agent_path.exists()
                and json.loads(agent_path.read_text()).get("state") == "awaiting_approval"
            ):
                break
        if len(matches) > 1 or time.monotonic() >= deadline:
            raise ValueError("expected one paused sandbox child from this fixture")
        time.sleep(0.1)
    record = matches[0]
    child_session = record.get("session_id", "")
    if not re.fullmatch(
        r"subagent(?:-sync|-agent)?-[a-f0-9]+", child_session
    ) or child_session not in _capture_visible(session):
        raise ValueError("the exact child session must be visible before resuming it")
    command = turn["send"].replace("$SANDBOX_CHILD_SESSION", child_session)
    receipt.write_text(
        json.dumps(
            {
                "session_id": child_session,
                "origin": record["origin"],
                "settings_origin": record["settings_origin"],
                "command": command,
            }
        )
    )
    return {**turn, "send": command}


def _resolve_sandbox_approval_turn(turn, *, home, repo, session, receipt):
    matches = []
    records = [(path, {}) for path in (home / ".koder" / "sandboxes").glob("*/state.json")]
    for source_path in (home / ".koder" / "native-agents").glob("*/source.json"):
        source = json.loads(source_path.read_text())
        graph_id = source.get("graph_id", "")
        if not isinstance(graph_id, str) or not re.fullmatch(r"[0-9a-f]{32}", graph_id):
            raise ValueError("invalid native graph fixture reference")
        path = source_path.parent / graph_id / "state.json"
        if path.exists():
            records.append((path, source))
    for path, source in records:
        if path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("sandbox approval state exceeded the fixture bound")
        payload = {**source, **json.loads(path.read_text())}
        if turn["send"].startswith("/sandbox memory "):
            workflow = (payload.get("memory_state") or {}).get("workflow") or {}
            pending = (workflow.get("phase") or {}).get("run_state") or {}
        else:
            pending = payload.get("run_state") or {}
        origin_field = "settings_origin" if "sandbox_child_agent" in turn else "origin"
        if payload.get(origin_field) != str(repo.resolve()) or pending.get("phase") != "paused":
            continue
        matches.extend(
            row["id"]
            for row in pending.get("approvals", [])
            if row.get("call_id") == turn["sandbox_call_id"]
            and (
                "sandbox_child_agent" not in turn or row.get("agent") == turn["sandbox_child_agent"]
            )
        )
    if (
        len(matches) != 1
        or not re.fullmatch(r"[0-9a-f]{12}-[1-9][0-9]*", matches[0])
        or matches[0] not in _capture_visible(session)
    ):
        raise ValueError("the exact pending sandbox approval must be visible before answering it")
    command = turn["send"].replace("$SANDBOX_APPROVAL_ID", matches[0])
    receipt.write_text(
        json.dumps(
            {"call_id": turn["sandbox_call_id"], "approval_id": matches[0], "command": command}
        )
    )
    return {**turn, "send": command}


def _verify_approval_session(
    items: list[dict],
    *,
    mode: str,
    results: dict[str, str],
    final: str | None,
    workspace: Path | None,
) -> dict[str, Any]:
    """Validate typed payloads/counts/order from the existing bounded raw export."""
    if any(not isinstance(item, dict) for item in items):
        raise ValueError("approval Session contains a non-object row")
    if approval_fixture._APPROVAL_DRAFT in json.dumps(items, ensure_ascii=False):
        raise ValueError("the independent approval draft leaked into Session")
    expected_calls = approval_fixture._approval_calls(mode)
    users, calls, outputs, finals, preludes = [], [], [], [], []
    for index, item in enumerate(items):
        kind, role = item.get("type"), item.get("role")
        if (
            kind in {"function_call", "function_call_output", "reasoning"} and role is not None
        ) or (role in {"user", "system", "developer"} and kind not in {None, "message"}):
            raise ValueError("contradictory approval Session role/type")
        if role in {"system", "developer"} or kind == "reasoning":
            continue
        if role == "user":
            if not approval_fixture._approval_user_intent(item.get("content"), workspace):
                raise ValueError("unexpected approval Session user/answer/queue payload")
            users.append(index)
        elif kind == "function_call":
            calls.append((index, item))
        elif kind == "function_call_output":
            outputs.append((index, item))
        elif kind == "message" and role == "assistant" and item.get("status") == "completed":
            content = item.get("content")
            if (
                not isinstance(content, list)
                or len(content) != 1
                or not isinstance(content[0], dict)
                or content[0].get("type") != "output_text"
            ):
                raise ValueError("approval Session assistant payload has the wrong shape")
            text = content[0].get("text")
            if final is not None and text == final:
                finals.append(index)
            elif text == "streaming fixture line 1\nstreaming fixture line 2\n":
                preludes.append(index)
            else:
                raise ValueError("unexpected approval Session assistant payload")
        else:
            raise ValueError("unexpected approval Session role/type/status")
    if len(users) != 1 or len(preludes) > 1:
        raise ValueError("approval Session has missing or repeated user/prelude")
    if final is None:
        if outputs or finals or len(calls) > len(expected_calls):
            raise ValueError("terminal hangup persisted an unexpected result")
        expected_calls = expected_calls[: len(calls)]
    elif (
        len(calls) != len(expected_calls)
        or len(outputs) != len(expected_calls)
        or len(finals) != 1
        or len(preludes) != 1
    ):
        raise ValueError("approval Session call/result/final count mismatch")
    for (_index, item), expected in zip(calls, expected_calls, strict=True):
        if item.get("call_id") != expected["id"] or item.get("name") != "run_shell":
            raise ValueError("approval Session call identity/order mismatch")
        # Reuse the issued-call validator, including duplicate JSON-key rejection.
        chat_call = {
            "id": item["call_id"],
            "type": "function",
            "function": {"name": item["name"], "arguments": item.get("arguments")},
        }
        approval_fixture._Handler._verified_tool_result(
            {
                "messages": [
                    {"role": "assistant", "tool_calls": [chat_call]},
                    {"role": "tool", "tool_call_id": item["call_id"], "content": ""},
                ]
            },
            item["call_id"],
            "run_shell",
            expected=expected,
        )
    if final is not None:
        for (_index, item), expected in zip(outputs, expected_calls, strict=True):
            if (
                item.get("call_id") != expected["id"]
                or item.get("output") != results[expected["id"]]
            ):
                raise ValueError("approval Session result identity/payload/order mismatch")
    order = (
        users
        + preludes
        + [index for index, _item in calls]
        + [index for index, _item in outputs]
        + finals
    )
    if order != sorted(order) or len(order) != len(set(order)):
        raise ValueError("approval Session causal order mismatch")
    return {
        "users": len(users),
        "calls": len(calls),
        "results": len(outputs),
        "finals": len(finals),
        "preludes": len(preludes),
        "boundary": "typed stored rows; hangup may leave an incomplete prefix",
    }


def _approval_checkpoint(
    scenario: ScenarioRef,
    stage: str,
    *,
    home: Path,
    repo: Path,
    first_target: str | None = None,
) -> dict[str, Any]:
    mode = scenario.payload["fake_openai"]["scenario"]
    completed = (
        approval_fixture._APPROVAL_SCENARIOS[mode]
        if stage == "settled"
        else (first_target,)
        if stage == "first-decided"
        else ()
    )
    if stage == "first-decided" and (
        mode != "approval_concurrent" or first_target not in {"deny", "allow"}
    ):
        raise ValueError("first-decided checkpoint requires an observed concurrent target")
    log_path = _expand_scenario_path(
        scenario.payload["fake_openai"]["log_file"], home=home, repo=repo
    )
    events = [
        json.loads(line)
        for line in approval_fixture._approval_read(log_path, 16 * 1024 * 1024).splitlines()
    ]
    issued = [event for event in events if event.get("marker") == "approval-tool-issued"]
    if len(issued) != 1 or issued[0]["calls"] != approval_fixture._approval_calls(mode):
        raise ValueError("approval checkpoint lacks exact issuance evidence")
    proof = approval_fixture._approval_evidence(
        repo, mode, completed, issued_ns=issued[0]["issued_ns"]
    )
    if any(_approval_pid_alive(record["pid"]) for record in proof["hooks"]):
        raise ValueError("approval observation hook has not retired before the checkpoint")
    before = json.loads(approval_fixture._approval_read(repo / "approval-settings-before.json"))
    if _approval_settings_snapshot(home=home, repo=repo) != before:
        raise ValueError("allow-once/cancel changed persistent settings or permission rules")
    return {
        "stage": stage,
        "first_target": first_target,
        "observed_ns": time.monotonic_ns(),
        **proof,
    }


def _start_fake_openai(
    scenario: ScenarioRef, *, home: Path, repo: Path
) -> tuple[subprocess.Popen | None, str | None]:
    fake_openai = scenario.payload.get("fake_openai")
    if not isinstance(fake_openai, dict):
        return None, None

    log_file = _expand_scenario_path(fake_openai["log_file"], home=home, repo=repo)
    ready_file = _expand_scenario_path(fake_openai["ready_file"], home=home, repo=repo)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    ready_file.parent.mkdir(parents=True, exist_ok=True)
    if ready_file.exists():
        ready_file.unlink()

    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "fake_openai_chat_server.py"),
        "--port",
        str(fake_openai["port"]),
        "--response",
        fake_openai["response"],
        "--log-file",
        str(log_file),
        "--ready-file",
        str(ready_file),
    ]
    scenario_name = fake_openai.get("scenario")
    if scenario_name:
        command.extend(["--scenario", str(scenario_name)])
    if scenario_name == "sandbox_mcp_oauth":
        command.extend(["--mcp-oauth-workspace", str(repo.resolve())])
        if fake_openai.get("mcp_oauth_legacy"):
            command.append("--mcp-oauth-legacy")
        if fake_openai.get("mcp_oauth_reauth"):
            command.append("--mcp-oauth-reauth")
    if scenario_name == "sandbox_copilot_tool":
        command.extend(["--copilot-home", str(home.resolve())])
    if scenario_name == "sandbox_provider_legacy":
        command.extend(["--provider-legacy-home", str(home.resolve())])
    if scenario_name == "sandbox_provider_native":
        command.extend(["--provider-native-home", str(home.resolve())])
    if scenario_name in {*_RETRY_SCENARIOS, *approval_fixture._RESPONSES_RETRY_SCENARIOS}:
        _prepare_retry_fixture(home=home, repo=repo)
        command.extend(["--retry-workspace", str(repo.resolve())])
    if scenario_name in approval_fixture._APPROVAL_SCENARIOS:
        _prepare_approval_fixture(home=home, repo=repo, mode=scenario_name)
        command.extend(["--approval-workspace", str(repo.resolve())])
    optional_args = {
        "stream_delay": "--stream-delay",
        "subagent_delay": "--subagent-delay",
        "stream_lines": "--stream-lines",
    }
    for option, flag in optional_args.items():
        value = fake_openai.get(option)
        if value is not None:
            command.extend([flag, str(value)])

    if scenario_name in approval_fixture._RESPONSES_RETRY_SCENARIOS:
        uv = shutil.which("uv")
        if uv is None:
            raise RuntimeError("uv is not available")
        command = [
            uv,
            "run",
            "--no-project",
            "--no-env-file",
            "--no-config",
            "--offline",
            "--python",
            sys.executable,
            "python",
            *command[1:],
        ]
        provider_environment = dict(os.environ)
        # This stdlib sidecar has no project to sync. The CLI retains its
        # explicit --no-sync and installed-runtime environment pin.
        provider_environment.pop("UV_NO_SYNC", None)
        with (repo / "responses-provider.stderr").open("xb") as diagnostics:
            proc = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=diagnostics,
                start_new_session=True,
                env=provider_environment,
            )
    elif scenario_name in approval_fixture._APPROVAL_SCENARIOS:
        with (repo / "approval-provider.stderr").open("xb") as diagnostics:
            proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=diagnostics)
    else:
        proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if ready_file.exists():
                ready_text = ready_file.read_text(encoding="utf-8").strip()
                if ready_text.startswith("ready http"):
                    return proc, ready_text.removeprefix("ready ")
            if proc.poll() is not None:
                raise RuntimeError(
                    f"fake OpenAI provider exited for {scenario.suite}/{scenario.name}"
                )
            time.sleep(0.1)
        raise RuntimeError(
            f"fake OpenAI provider did not become ready for {scenario.suite}/{scenario.name}"
        )
    except BaseException:
        # The caller cannot own this child until startup returns successfully.
        _stop_fake_openai(proc)
        raise


def _run_copilot_auth(scenario, action, *, home, repo, fake_openai_url, receipt):
    """Run a real routed CLI action in the same isolated HOME, with a protected FD."""
    if scenario.payload["fake_openai"]["scenario"] != "sandbox_copilot_tool" or action not in {
        "revoke",
        "login",
    }:
        raise ValueError("Copilot CLI action is outside the owned fixture")
    environment = dict(os.environ)
    environment.update(
        {
            key: _expand_scenario_env_value(
                value, home=home, repo=repo, fake_openai_url=fake_openai_url
            )
            for key, value in scenario.payload["env"].items()
        }
    )
    environment.update(
        HOME=str(home),
        PYTHONPATH=os.pathsep.join(
            filter(None, (environment.get("PYTHONPATH"), str(PROJECT_ROOT)))
        ),
        UV_PYTHON=sys.executable,
        UV_PROJECT_ENVIRONMENT=sys.prefix,
    )
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, approval_fixture._COPILOT_PASSPHRASE)
    finally:
        os.close(write_fd)
    command = [
        sys.executable,
        "-m",
        "koder_agent.cli",
        "auth",
        action,
        "github_copilot",
        "--unlock-fd",
        str(read_fd),
    ]
    try:
        result = subprocess.run(
            command,
            cwd=repo,
            env=environment,
            pass_fds=(read_fd,),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=45,
        )
    finally:
        os.close(read_fd)
    output = result.stdout + result.stderr
    secrets = (
        *approval_fixture._COPILOT_API_TOKENS,
        *approval_fixture._COPILOT_GITHUB_TOKENS,
        approval_fixture._COPILOT_PASSPHRASE.decode(),
    )
    if any(value.encode() in output for value in secrets):
        raise ValueError("Copilot auth CLI exposed synthetic credentials")
    expected = (
        b"Local Vault credentials revoked" if action == "revoke" else b"Successfully authenticated!"
    )
    receipt.write_text(
        json.dumps(
            {
                "action": action,
                "returncode": result.returncode,
                "runtime": sys.executable,
                "home": str(home),
                "protected_fd": True,
                "output": output.decode(),
            },
            indent=2,
        )
        + "\n"
    )
    if result.returncode or expected not in output:
        raise ValueError("Copilot auth CLI did not complete its real routed action")


def _stop_owned_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _stop_fake_openai(proc: subprocess.Popen | None) -> None:
    _stop_owned_process(proc)


def _approval_processes(session: str, receipt_path: Path) -> set[int]:
    """Observe owned PIDs without reading unrelated process argv or profiles."""
    receipt = json.loads(approval_fixture._approval_read(receipt_path))
    pane = _tmux("display-message", "-p", "-t", session, "#{pane_pid}", check=True).stdout.strip()
    if not pane.isdecimal() or type(receipt.get("pid")) is not int:
        raise ValueError("approval process ownership lacks pane/renderer PIDs")
    owned = {int(pane), receipt["pid"]}
    rows = subprocess.run(
        ["/bin/ps", "-axo", "pid=,ppid="], capture_output=True, text=True, check=True, timeout=5
    ).stdout.splitlines()
    pairs = [tuple(map(int, row.split())) for row in rows if len(row.split()) == 2]
    for _ in range(len(pairs) + 1):
        children = {pid for pid, parent in pairs if parent in owned}
        if children <= owned:
            return owned
        owned |= children
    raise ValueError("approval process tree did not converge")


def _approval_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _retire_approval_application(
    session: str,
    *,
    repo: Path,
    owned: set[int],
    graceful: bool,
    hangup: bool,
    application_pid: int | None = None,
) -> None:
    error = None
    initial_session_live = False
    initial_application_live = False
    exit_submitted = False
    try:
        initial_session_live = _session_exists(session)
        if graceful:
            if not initial_session_live:
                raise RuntimeError("approval session was already absent before explicit /exit")
            if type(application_pid) is not int or application_pid not in owned:
                raise RuntimeError("normal exit requires the owned renderer application PID")
            initial_application_live = _approval_pid_alive(application_pid)
            if not initial_application_live:
                raise RuntimeError("approval application was already absent before explicit /exit")
            # Clear the retained draft as a checked key action (Ctrl+U), NOT an EOF.
            # Ctrl+D deletes forward on a non-empty draft and exits on an empty one.
            _send_raw_hex(session, "15", verify_submission=True)
            if not _session_exists(session) or not _approval_pid_alive(application_pid):
                raise RuntimeError("approval application closed before explicit /exit")
            _send(session, "/exit", verify_submission=True)
            exit_submitted = True
            deadline = time.monotonic() + 15
            while _session_exists(session) and time.monotonic() < deadline:
                time.sleep(0.1)
            if _session_exists(session):
                raise RuntimeError("approval application did not exit normally")
        elif initial_session_live:
            _tmux("kill-session", "-t", session, check=True, timeout=5)
    except Exception as exc:
        error = exc
    finally:
        if _session_exists(session):
            _tmux("kill-session", "-t", session, check=True, timeout=5)
        hook_path = repo / approval_fixture._APPROVAL_HOOK_LOG
        if hook_path.exists():
            for line in approval_fixture._approval_read(hook_path).splitlines():
                record = json.loads(line)
                if type(record.get("pid")) is int and record["pid"] > 0:
                    owned.add(record["pid"])
        deadline = time.monotonic() + 10
        survivors = sorted(pid for pid in owned if _approval_pid_alive(pid))
        while survivors and time.monotonic() < deadline:
            time.sleep(0.1)
            survivors = sorted(pid for pid in owned if _approval_pid_alive(pid))
        session_absent = not _session_exists(session)
        normal_exit_observed = (
            graceful
            and initial_session_live
            and initial_application_live
            and exit_submitted
            and error is None
            and session_absent
            and not survivors
        )
        evidence = {
            "observed_pids": sorted(owned),
            "surviving_pids": survivors,
            "session_absent": session_absent,
            "application_pid": application_pid,
            "initial_session_live": initial_session_live,
            "initial_application_live": initial_application_live,
            "exit_submitted": exit_submitted,
            "normal_exit_observed": normal_exit_observed,
            "closure": (
                "normal-exit"
                if normal_exit_observed
                else "tmux-pane-hangup"
                if hangup
                else "failure-cleanup"
            ),
            "genuine_stdin_eof": False,
            "tty_modes_restored": None,
        }
        (repo / "approval-application-cleanup.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )
        if survivors or not evidence["session_absent"]:
            raise RuntimeError(f"approval cleanup left owned resources: {evidence}") from error
    if error is not None:
        raise error


def _stop_approval_provider(proc: subprocess.Popen) -> None:
    _stop_owned_process(proc)
    if proc.returncode != 0:
        raise RuntimeError(f"approval provider was not gracefully joined: {proc.returncode}")


def _responses_capture_limit() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_RESPONSES_VT_BYTES, MAX_RESPONSES_VT_BYTES))


def _start_raw_vt(session: str, *, home: Path, receipt_output: Path) -> RawVTCapture:
    """Record after attested readiness; own and join the byte-copying process.

    tmux's pipe command uses non-login /bin/sh; both copies use absolute cat,
    never a personal shell/profile or the terminal's input. The FIFO separates
    tmux's writer from the reader process whose lifetime this driver owns.
    """
    receipt = json.loads(receipt_output.read_text(encoding="utf-8"))
    state = _tmux("display-message", "-p", "-t", session, "#{pane_pipe}", check=True, timeout=5)
    if state.stdout.strip() != "0":
        raise RuntimeError("raw VT capture requires an owned pane without an existing pipe")
    directory = Path(tempfile.mkdtemp(prefix="raw-vt-", dir=home))
    fifo = directory / "output.fifo"
    os.mkfifo(fifo, mode=0o600)
    path = directory / "output.vt"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        # This child is directly owned, not an unjoinable pipe-pane shell job.
        process = subprocess.Popen(
            ["/bin/cat", str(fifo)],
            stdin=subprocess.DEVNULL,
            stdout=descriptor,
            stderr=subprocess.DEVNULL,
            **({"preexec_fn": _responses_capture_limit} if _RESPONSES_SOCKET else {}),
        )
    finally:
        os.close(descriptor)
    recording = RawVTCapture(session, path, process, receipt)
    # pipe-pane expands tmux formats and strftime directives even inside quotes.
    target = shlex.quote(str(fifo)).replace("#", "##").replace("%", "%%")
    try:
        _tmux("pipe-pane", "-O", "-t", session, f"exec /bin/cat > {target}", check=True, timeout=5)
    except BaseException:
        # Startup has not transferred the reader to run_scenario yet.
        try:
            with suppress(Exception):
                _tmux("pipe-pane", "-t", session, timeout=5)
        finally:
            _stop_owned_process(process)
        raise
    return recording


def _stop_raw_vt(recording: RawVTCapture) -> None:
    error: BaseException | None = None
    try:
        result = _tmux("pipe-pane", "-t", recording.session, timeout=5)
        if result.returncode and _session_exists(recording.session):
            raise RuntimeError("could not close the owned raw VT pipe")
    except BaseException as exc:
        error = exc
    try:
        # Closing the tmux writer delivers EOF through the FIFO. A dead pane
        # also closes its writer. Never copy or delete files while this reader
        # could still be writing them.
        returncode = recording.process.wait(timeout=5)
        if returncode != 0:
            raise RuntimeError("raw VT reader exited unsuccessfully")
    except subprocess.TimeoutExpired:
        _stop_owned_process(recording.process)
        raise RuntimeError("raw VT reader did not finish; partial bytes retained") from None
    except BaseException:
        _stop_owned_process(recording.process)
        raise
    if error is not None:
        raise error
    recording.complete = True


def _copy_raw_vt(recording: RawVTCapture, *, output: Path) -> None:
    if recording.process.poll() is None:
        raise RuntimeError("cannot publish raw VT evidence from a live reader")
    with recording.path.open("rb") as source:
        descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            target = os.fdopen(descriptor, "wb")
        except BaseException:
            os.close(descriptor)
            raise
        with target:
            os.fchmod(target.fileno(), 0o600)
            shutil.copyfileobj(source, target)
    output.with_suffix(".vt.json").write_text(
        json.dumps(
            {
                "format": "raw-vt-output",
                "complete": recording.complete,
                "bytes": output.stat().st_size,
                "renderer_receipt": recording.renderer_receipt,
                "boundary": "Pane output piped after attested readiness until pipe shutdown; no startup coverage, input stream, timestamps, video, or pixel/performance claims.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _responses_editor_matches(capture: str, cursor: dict[str, int], expected: dict) -> bool:
    """Bind the exact single-line CJK draft to the real pane cursor, not history."""
    lines = capture.splitlines()
    y, x = cursor["y"], cursor["x"]
    if not 0 <= y < len(lines):
        return False
    match = re.fullmatch(r"([ ]*› )(.+)", lines[y])
    if match is None or match[2] != expected["text"]:
        return False
    prefix = match[1] + expected["text"][: expected["caret"]]
    columns = sum(
        (
            0
            if unicodedata.combining(char)
            else 2
            if unicodedata.east_asian_width(char) in {"W", "F"}
            else 1
        )
        for char in prefix
    )
    return x == columns


def _responses_editor_snapshot(session: str, expected: dict) -> dict:
    capture = _capture_visible(session)
    raw = _tmux(
        "display-message",
        "-p",
        "-t",
        session,
        "#{cursor_x}\t#{cursor_y}",
        check=True,
        timeout=5,
    ).stdout.strip()
    parts = raw.split("\t")
    if len(parts) != 2 or any(not part.isdecimal() for part in parts):
        raise ValueError("Responses editor lacks an actual pane cursor")
    cursor = dict(zip(("x", "y"), map(int, parts), strict=True))
    return {
        "expected": expected,
        "cursor": cursor,
        "visible": capture,
        "matches": _responses_editor_matches(capture, cursor, expected),
    }


def _responses_session_rows(home: Path, session_id: str) -> list[dict[str, Any]]:
    database = home / ".koder/koder.db"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("pragma query_only=on")
        rows = conn.execute(
            "select rowid, substr(cast(message_data as blob), 1, ?) "
            "from agent_messages where session_id = ? order by rowid limit ?",
            (MAX_RETRY_SESSION_BYTES + 1, session_id, MAX_RETRY_SESSION_ROWS + 1),
        ).fetchall()
    if (
        not rows
        or len(rows) > MAX_RETRY_SESSION_ROWS
        or sum(len(data) for _rowid, data in rows) > MAX_RETRY_SESSION_BYTES
    ):
        raise ValueError("Responses Session rows are missing or exceed the evidence bound")
    return [{"rowid": rowid, "message_data": data.decode("utf-8")} for rowid, data in rows]


def _verify_responses_session(rows: list[dict], *, workspace: Path, mode: str, final=None) -> dict:
    rowids = [row.get("rowid") for row in rows]
    if (
        not rowids
        or any(type(rowid) is not int or rowid <= 0 for rowid in rowids)
        or rowids != sorted(set(rowids))
    ):
        raise ValueError("Responses Session original rowids are invalid")
    items = [approval_fixture._responses_json(row["message_data"]) for row in rows]
    positions = approval_fixture._responses_history(
        items,
        workspace=workspace,
        mode=mode,
        stage="final" if final is not None else "post_fault",
        final=final,
    )
    return {key: rows[index] for key, index in positions.items()}


def _responses_checkpoint(
    scenario: ScenarioRef,
    stage: str,
    *,
    home: Path,
    repo: Path,
    editor: dict,
) -> dict:
    fake = scenario.payload["fake_openai"]
    log = _expand_scenario_path(fake["log_file"], home=home, repo=repo)
    records = [
        approval_fixture._responses_json(line)
        for line in approval_fixture._approval_read(log, approval_fixture._RESPONSES_MAX_LOG)
        .decode()
        .splitlines()
    ]
    proof = approval_fixture._verify_responses_records(
        records,
        workspace=repo,
        mode=fake["scenario"],
        final=fake["response"],
        stage=stage,
    )
    rows = _responses_session_rows(home, scenario.name)
    selected = _verify_responses_session(
        rows,
        workspace=repo,
        mode=fake["scenario"],
        final=fake["response"] if stage == "final" else None,
    )
    if editor.get("matches") is not True or not _responses_editor_matches(
        editor["visible"], editor["cursor"], editor["expected"]
    ):
        raise ValueError("Responses draft/caret was not preserved")
    path = repo / "responses-checkpoints.json"
    previous = (
        json.loads(approval_fixture._approval_read(path, MAX_RESPONSES_CAPTURE_BYTES))
        if path.exists()
        else []
    )
    if previous:
        if stage != "final" or [item["stage"] for item in previous] != ["fault"]:
            raise ValueError("duplicate or reordered Responses checkpoint")
        for key in ("main", "prelude", "call", "result"):
            if selected[key] != previous[0]["selected_rows"][key]:
                raise ValueError(f"Responses recovery replaced the original {key} row or payload")
    checkpoint = {
        "stage": stage,
        "session_id": scenario.name,
        "observed_ns": time.monotonic_ns(),
        "provider": proof,
        "rows": rows,
        "selected_rows": selected,
        "editor": editor,
    }
    path.write_text(
        json.dumps([*previous, checkpoint], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return checkpoint


def _responses_problem(phase: str, error: BaseException) -> dict[str, Any]:
    text = _scenario_error_text(error)
    encoded = text.encode("utf-8", errors="replace")
    return {
        "phase": phase,
        "error": encoded[:2048].decode("utf-8", errors="replace"),
        "error_truncated": len(encoded) > 2048,
        "permission_denied": isinstance(error, PermissionError),
    }


def _responses_pane_state(target: str) -> dict[str, Any]:
    """Read native status for a retained pane; an empty status is not success."""
    raw = _tmux(
        "display-message",
        "-p",
        "-t",
        target,
        "#{pane_id}\t#{pane_pid}\t#{pane_dead}\t#{pane_dead_status}\t#{pane_dead_signal}",
        check=True,
        timeout=5,
    ).stdout
    parts = raw.rstrip("\r\n").split("\t")
    if (
        len(raw.encode()) > 1024
        or len(parts) != 5
        or re.fullmatch(r"%\d+", parts[0]) is None
        or not (
            (parts[1].isdecimal() and int(parts[1]) > 1) or (parts[1] == "" and parts[2] == "1")
        )
        or parts[2] not in {"0", "1"}
    ):
        raise ValueError("Responses pane status lacks native identity/status fields")
    return {
        "source": "tmux-pane-status",
        "pane_id": parts[0],
        # tmux clears pane_pid after reaping the retained pane's process.
        "pane_pid": int(parts[1]) if parts[1] else None,
        "dead": parts[2] == "1",
        "exit_status": int(parts[3]) if parts[3].isdecimal() else None,
        "raw_exit_status": parts[3],
        "exit_signal": parts[4],
        "observed_ns": time.monotonic_ns(),
    }


def _responses_successful_exit(owner: Any, status: Any) -> bool:
    return (
        isinstance(owner, dict)
        and isinstance(status, dict)
        and status.get("source") == "tmux-pane-status"
        and status.get("pane_id") == owner.get("pane_id")
        and "pane_pid" in status
        and (
            status["pane_pid"] is None
            or (type(status["pane_pid"]) is int and status["pane_pid"] == owner.get("pane_pid"))
        )
        and status.get("dead") is True
        and type(status.get("exit_status")) is int
        and status["exit_status"] == 0
        and status.get("raw_exit_status") == "0"
        and status.get("exit_signal") == ""
    )


def _responses_pane_owner(session: str) -> tuple[int, int]:
    state = _responses_pane_state(session)
    if state["dead"]:
        raise ValueError("Responses pane exited before ownership was captured")
    pid = state["pane_pid"]
    group = os.getpgid(pid)
    if group != pid or group == os.getpgrp():
        raise ValueError("Responses pane lacks its own exclusive process group")
    return pid, group


def _responses_retire_group(
    group: int, *, graceful: bool
) -> tuple[bool | None, bool, BaseException | None]:
    """Only the already validated group is eligible; denials end this path."""
    forced = False

    def alive():
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return False
        return True

    try:
        live = alive()
        deadline = time.monotonic() + 2
        while live and graceful and time.monotonic() < deadline:
            time.sleep(0.1)
            live = alive()
        for signum in (signal.SIGTERM, signal.SIGKILL):
            if not live:
                break
            forced = True
            try:
                os.killpg(group, signum)
            except ProcessLookupError:
                live = False
                break
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                live = alive()
                if not live:
                    break
                time.sleep(0.1)
        if live:
            return False, forced, RuntimeError("owned Responses group survived retirement")
        return True, forced, None
    except BaseException as error:
        # No alternate API, per-PID kill, or repeated denied group query.
        return None, forced, error


def _retire_responses_application(
    session: str,
    *,
    repo: Path,
    owned: set[int],
    group: int,
    application_pid: int,
    graceful: bool,
) -> None:
    """Retire independent resources and retain every error, including tmux failure."""
    if (
        type(group) is not int
        or group not in owned
        or group == os.getpgrp()
        or group <= 1
        or any(type(pid) is not int or pid <= 1 for pid in owned)
        or type(application_pid) is not int
        or application_pid not in owned
    ):
        raise ValueError("Responses cleanup cannot establish an exclusive process group")
    errors = []
    denied_sources = set()
    control_error = None
    owner = None
    exit_state = None
    exit_submitted = False
    initial_application_live = False
    session_absent = None
    tmux_denied = False
    phase = "pane_owner"

    def record(phase, error):
        nonlocal control_error
        errors.append(_responses_problem(phase, error))
        if not isinstance(error, Exception) and control_error is None:
            control_error = error

    try:
        if graceful:
            owner = json.loads(approval_fixture._approval_read(repo / "responses-pane-owner.json"))
            if (
                not isinstance(owner, dict)
                or owner.get("session") != session
                or owner.get("pane_pid") != group
                or owner.get("group") != group
                or owner.get("application_pid") != application_pid
                or application_pid not in owned
                or re.fullmatch(r"%\d+", str(owner.get("pane_id", ""))) is None
                or re.fullmatch(r"[0-9a-f]{32}", str(owner.get("run_id", ""))) is None
            ):
                raise RuntimeError(
                    "Responses normal exit lacks its original pane/application owner"
                )
            phase = "tmux_exit_observation"
            initial = _responses_pane_state(owner["pane_id"])
            if (
                initial["pane_id"] != owner["pane_id"]
                or initial["pane_pid"] != group
                or initial["dead"]
                or not _session_exists(session)
            ):
                raise RuntimeError("Responses pane changed or disappeared before explicit /exit")
            initial_application_live = _approval_pid_alive(application_pid)
            if not initial_application_live:
                raise RuntimeError("Responses application disappeared before explicit /exit")
            _send_raw_hex(session, "01 0b", verify_submission=True)
            _send(session, "/exit", verify_submission=True)
            exit_submitted = True
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                exit_state = _responses_pane_state(owner["pane_id"])
                if exit_state["pane_id"] != owner["pane_id"] or (
                    exit_state["pane_pid"] != group
                    and not (exit_state["dead"] and exit_state["pane_pid"] is None)
                ):
                    raise RuntimeError("Responses exit status belongs to a different pane/process")
                if exit_state["dead"]:
                    break
                time.sleep(0.1)
            if not _responses_successful_exit(owner, exit_state):
                raise RuntimeError(
                    "Responses exit status is missing, nonzero, signalled or not terminal"
                )
    except BaseException as error:
        record(phase, error)
        if phase == "pane_owner" and isinstance(error, PermissionError):
            denied_sources.add(str(repo / "responses-pane-owner.json"))
        tmux_denied = phase.startswith("tmux_") and isinstance(error, PermissionError)

    # A probe/kill failure cannot skip retirement of the originally owned group.
    try:
        if not tmux_denied and _session_exists(session):
            _tmux("kill-session", "-t", session, check=True, timeout=5)
        if not tmux_denied:
            session_absent = not _session_exists(session)
            if not session_absent:
                raise RuntimeError("owned Responses tmux session survived cleanup")
    except BaseException as error:
        record("tmux_cleanup", error)

    group_absent, forced, group_error = _responses_retire_group(group, graceful=graceful)
    if group_error is not None:
        record("owned_group_retirement", group_error)
    survivors = None
    if group_error is None:
        survivors = []
        for pid in sorted(owned):
            try:
                if _approval_pid_alive(pid):
                    survivors.append(pid)
            except BaseException as error:
                record("owned_pid_observation", error)
                survivors = None
                break
        if survivors:
            record("owned_pid_observation", RuntimeError("owned Responses PIDs survived cleanup"))
    evidence = {
        "observed_pids": sorted(owned),
        "application_pid": application_pid,
        "group": group,
        "group_absent": group_absent,
        "surviving_pids": survivors,
        "session_absent": session_absent,
        "initial_application_live": initial_application_live,
        "exit_submitted": exit_submitted,
        "forced": forced,
        "pane_owner": owner,
        "exit_observation": exit_state,
        "raw_vt_boundary": "Raw VT stops before /exit; native pane status is separate exit evidence.",
        "disappearance_observed": group_absent is True and survivors == [],
        "normal_exit_observed": (
            graceful
            and initial_application_live
            and exit_submitted
            and _responses_successful_exit(owner, exit_state)
            and not forced
            and not errors
            and group_absent is True
            and survivors == []
            and session_absent is True
        ),
        "errors": errors,
    }
    try:
        (repo / "responses-application-cleanup.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )
    except BaseException as error:
        record("cleanup_receipt", error)
    if control_error is not None:
        control_error.add_note("; ".join(f"{item['phase']}: {item['error']}" for item in errors))
        raise control_error
    if errors:
        raise ResponsesCleanupError(
            "Responses cleanup failed: "
            + "; ".join(f"{item['phase']}: {item['error']}" for item in errors),
            denied_sources=denied_sources,
            permission_denied=any(item["permission_denied"] for item in errors),
        )


def _copy_responses_artifact(source: Path, target: Path, limit: int) -> dict[str, Any]:
    """One bounded attempt. Preserve a labelled prefix, never retry a denied read."""
    item = {
        "source": str(source),
        "target": str(target),
        "limit_bytes": limit,
        "status": "failed",
        "retain_original": True,
        "copied_bytes": None,
    }
    phase = "source_stat"
    try:
        metadata = source.lstat()
        item["source_bytes"] = metadata.st_size
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("Responses artifact is not a regular file")
        phase = "source_read"
        descriptor = os.open(source, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError("Responses artifact changed to a non-regular file")
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                data = handle.read(limit + 1)
        finally:
            os.close(descriptor)
        phase = "target_write"
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as handle:
                handle.write(data[:limit])
        finally:
            os.close(descriptor)
        item["copied_bytes"] = min(len(data), limit)
        if len(data) > limit:
            item["status"] = "truncated"
            phase = "source_bound"
            raise ValueError("Responses artifact exceeds its byte bound; saved prefix only")
        item.update(status="complete", retain_original=False)
    except FileNotFoundError as error:
        if phase == "source_stat":
            item.update(status="missing", retain_original=False)
        item["problem"] = _responses_problem(phase, error)
    except Exception as error:
        item["problem"] = _responses_problem(phase, error)
    return item


def _copy_responses_evidence(
    scenario: ScenarioRef,
    *,
    home: Path,
    repo: Path,
    output_dir: Path,
    denied_sources: set[str] | None = None,
) -> None:
    """Copy raw evidence before judging it, including failure-path diagnostics."""
    prefix = f"{scenario.suite}-{scenario.name}"
    fake = scenario.payload["fake_openai"]
    verdict = {
        "evidence_valid": False,
        "source_root": str(PROJECT_ROOT),
        "runtime_python": sys.executable,
        "runtime_prefix": sys.prefix,
        "boundary": "bounded native Responses fault journey; no full TUI, performance or default-promotion claim",
        "artifacts": [],
        "errors": [],
    }
    paths = {
        "fake-openai.log": (
            _expand_scenario_path(fake["log_file"], home=home, repo=repo),
            approval_fixture._RESPONSES_MAX_LOG,
        ),
        "read-hook.jsonl": (repo / _RETRY_TOOL_LOG, approval_fixture._RETRY_MAX_HOOK),
        "provider.stderr": (repo / "responses-provider.stderr", MAX_RESPONSES_CAPTURE_BYTES),
        "checkpoints.json": (repo / "responses-checkpoints.json", MAX_RESPONSES_CAPTURE_BYTES),
        "application-cleanup.json": (
            repo / "responses-application-cleanup.json",
            MAX_RESPONSES_CAPTURE_BYTES,
        ),
        "pane-owner.json": (repo / "responses-pane-owner.json", MAX_RENDERER_RECEIPT_BYTES),
        "AGENTS.md": (repo / "AGENTS.md", 4096),
        "sample.txt": (repo / _RETRY_SAMPLE, 4096),
    }
    retain_workspace = False
    for suffix, (source, limit) in paths.items():
        if str(source) in (denied_sources or set()):
            item = {
                "source": str(source),
                "target": str(output_dir / f"{prefix}-{suffix}"),
                "limit_bytes": limit,
                "status": "denied",
                "retain_original": True,
                "copied_bytes": None,
                "problem": _responses_problem(
                    "source_read_previously_denied",
                    PermissionError("previous denial retained; source not queried again"),
                ),
            }
        else:
            item = _copy_responses_artifact(source, output_dir / f"{prefix}-{suffix}", limit)
        item["artifact"] = suffix
        verdict["artifacts"].append(item)
        retain_workspace |= item["retain_original"]
        if item["status"] != "complete":
            verdict["errors"].append({"artifact": suffix, **item["problem"]})

    # Session export is independently attempted even when any earlier copy failed.
    session_target = output_dir / f"{prefix}-session.json"
    session_source = home / ".koder/koder.db"
    session_item = {
        "artifact": "session.json",
        "source": str(session_source),
        "target": str(session_target),
        "status": "failed",
        "retain_original": True,
    }
    try:
        if not stat.S_ISREG(session_source.lstat().st_mode):
            raise ValueError("Responses Session database is not a regular file")
        if os.path.lexists(session_target):
            raise FileExistsError("Responses Session export target already exists")
        _copy_retry_session_evidence(scenario, home=home, output_dir=output_dir)
        exported = json.loads(
            approval_fixture._approval_read(session_target, 4 * MAX_RETRY_SESSION_BYTES)
        )
        if exported.get("complete") is not True or not exported.get("rows"):
            raise ValueError("Responses Session export has no complete owned rows")
        session_item.update(status="complete", retain_original=False)
    except Exception as error:
        if isinstance(error, FileNotFoundError) and error.filename == str(session_source):
            session_item.update(status="missing", retain_original=False)
        session_item["problem"] = _responses_problem("session_export", error)
        verdict["errors"].append({"artifact": "session.json", **session_item["problem"]})
    verdict["artifacts"].append(session_item)
    retain_workspace |= session_item["retain_original"]

    try:
        if verdict["errors"]:
            verdict["verification"] = "not-run: incomplete exports"
            raise ResponsesEvidenceError(
                "Responses artifact export is incomplete", retain_workspace=retain_workspace
            )
        records = [
            approval_fixture._responses_json(line)
            for line in approval_fixture._approval_read(
                paths["fake-openai.log"][0], approval_fixture._RESPONSES_MAX_LOG
            )
            .decode()
            .splitlines()
        ]
        verdict["provider"] = approval_fixture._verify_responses_records(
            records,
            workspace=repo,
            mode=fake["scenario"],
            final=fake["response"],
            stage="final",
            require_closed=True,
        )
        if approval_fixture._approval_read(paths["provider.stderr"][0]).strip():
            raise ValueError("Responses provider reported diagnostics")
        checkpoints = json.loads(
            approval_fixture._approval_read(
                paths["checkpoints.json"][0], MAX_RESPONSES_CAPTURE_BYTES
            )
        )
        expected = (
            ["fault", "final"]
            if fake["scenario"] in approval_fixture._RESPONSES_EXPLICIT_MODES
            else ["final"]
        )
        if [checkpoint["stage"] for checkpoint in checkpoints] != expected:
            raise ValueError("Responses checkpoints are missing or out of order")
        for checkpoint in checkpoints:
            editor = checkpoint["editor"]
            if editor["expected"] != {
                "text": approval_fixture._RESPONSES_DRAFT,
                "caret": 20,
            } or not _responses_editor_matches(
                editor["visible"], editor["cursor"], editor["expected"]
            ):
                raise ValueError("Responses saved editor checkpoint has wrong text/caret")
        rows = _responses_session_rows(home, scenario.name)
        verdict["session"] = _verify_responses_session(
            rows, workspace=repo, mode=fake["scenario"], final=fake["response"]
        )
        if rows != checkpoints[-1]["rows"]:
            raise ValueError("Responses persisted rows changed after the final checkpoint")
        cleanup = json.loads(approval_fixture._approval_read(paths["application-cleanup.json"][0]))
        owner = json.loads(approval_fixture._approval_read(paths["pane-owner.json"][0]))
        renderer = json.loads(
            approval_fixture._approval_read(output_dir / f"{prefix}-renderer.json")
        )
        if (
            not cleanup.get("observed_pids")
            or cleanup.get("surviving_pids") != []
            or cleanup.get("group_absent") is not True
            or cleanup.get("session_absent") is not True
            or cleanup.get("normal_exit_observed") is not True
            or cleanup.get("initial_application_live") is not True
            or cleanup.get("exit_submitted") is not True
            or cleanup.get("forced") is not False
            or cleanup.get("errors") != []
            or cleanup.get("pane_owner") != owner
            or cleanup.get("application_pid") != owner.get("application_pid")
            or cleanup.get("group") != owner.get("pane_pid")
            or not _responses_successful_exit(owner, cleanup.get("exit_observation"))
            or owner.get("run_id") != renderer.get("run_id")
            or owner.get("application_pid") != renderer.get("pid")
        ):
            raise ValueError("Responses application normal exit/owned cleanup is unproven")
        verdict["cleanup"] = cleanup
        verdict["evidence_valid"] = True
    except ResponsesEvidenceError:
        pass
    except Exception as error:
        verdict["errors"].append(_responses_problem("verification", error))
        retain_workspace |= isinstance(error, PermissionError)
    if verdict["errors"]:
        verdict["error"] = "; ".join(
            f"{item.get('artifact', item['phase'])}: {item['error']}" for item in verdict["errors"]
        )
    verdict["retain_workspace"] = retain_workspace
    try:
        (output_dir / f"{prefix}-responses.json").write_text(
            json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except Exception as error:
        verdict["errors"].append(_responses_problem("export_receipt", error))
        retain_workspace = True
    if verdict["errors"]:
        raise ResponsesEvidenceError(
            "Responses evidence failed: "
            + "; ".join(f"{item['phase']}: {item['error']}" for item in verdict["errors"]),
            retain_workspace=retain_workspace,
            permission_denied=any(item.get("permission_denied") for item in verdict["errors"]),
        )


def _copy_fake_openai_log(
    scenario: ScenarioRef,
    *,
    home: Path,
    repo: Path,
    output_dir: Path,
    denied_sources: set[str] | None = None,
) -> None:
    fake_openai = scenario.payload.get("fake_openai")
    if not isinstance(fake_openai, dict):
        return
    if fake_openai.get("scenario") in approval_fixture._RESPONSES_RETRY_SCENARIOS:
        _copy_responses_evidence(
            scenario, home=home, repo=repo, output_dir=output_dir, denied_sources=denied_sources
        )
        return
    if fake_openai.get("scenario") in _RETRY_SCENARIOS:
        proof = repo / _RETRY_TOOL_LOG
        if proof.is_file():
            shutil.copyfile(proof, output_dir / f"{scenario.suite}-{scenario.name}-read-hook.jsonl")
    source = _expand_scenario_path(fake_openai["log_file"], home=home, repo=repo)
    if source.exists():
        target = output_dir / f"{scenario.suite}-{scenario.name}-fake-openai.log"
        shutil.copyfile(source, target)
    if fake_openai.get("scenario") == "sandbox_mcp_oauth":
        source = home / "mcp-oauth-peer.jsonl"
        if source.is_file():
            shutil.copyfile(source, output_dir / f"{scenario.suite}-{scenario.name}-peer.jsonl")
        if fake_openai.get("mcp_oauth_reauth"):
            for name in ("mcp-oauth-browser.jsonl", "mcp-migration-lifecycle.jsonl"):
                source = home / name
                if source.is_file():
                    shutil.copyfile(source, output_dir / f"{scenario.suite}-{scenario.name}-{name}")
    if scenario.name == "sandbox-file-bridge":
        source = home / "bridge-peer.jsonl"
        if source.is_file():
            shutil.copyfile(source, output_dir / f"{scenario.suite}-{scenario.name}-peer.jsonl")
    if fake_openai.get("scenario") in _RETRY_SCENARIOS:
        _copy_retry_session_evidence(scenario, home=home, output_dir=output_dir)
    if fake_openai.get("scenario") in approval_fixture._APPROVAL_SCENARIOS:
        _copy_approval_evidence(scenario, home=home, repo=repo, output_dir=output_dir)


def _copy_approval_evidence(
    scenario: ScenarioRef,
    *,
    home: Path,
    repo: Path,
    output_dir: Path,
) -> None:
    """Retain raw failures before evaluating the bounded terminal journey."""
    mode = scenario.payload["fake_openai"]["scenario"]
    prefix = f"{scenario.suite}-{scenario.name}"
    paths = [
        approval_fixture._APPROVAL_HOOK_LOG,
        "approval-settings-before.json",
        "approval-provider.stderr",
        "approval-application-cleanup.json",
        *(f"approval-{name}.txt" for name in approval_fixture._APPROVAL_SCENARIOS[mode]),
    ]
    for name in paths:
        source = repo / name
        if os.path.lexists(source):
            (output_dir / f"{prefix}-{name}").write_bytes(approval_fixture._approval_read(source))
    after = _approval_settings_snapshot(home=home, repo=repo)
    (output_dir / f"{prefix}-settings-after.json").write_text(
        json.dumps(after, indent=2) + "\n", encoding="utf-8"
    )
    _copy_retry_session_evidence(scenario, home=home, output_dir=output_dir)
    verdict: dict[str, Any] = {
        "evidence_valid": False,
        "mode": mode,
        "source_root": str(PROJECT_ROOT),
        "runtime_python": sys.executable,
        "runtime_prefix": sys.prefix,
        "genuine_stdin_eof": False,
        "tty_modes_restored": None,
    }
    try:
        stage = "pending" if mode == "approval_hangup" else "settled"
        proof = _approval_checkpoint(scenario, stage, home=home, repo=repo)
        cleanup = json.loads(
            approval_fixture._approval_read(repo / "approval-application-cleanup.json")
        )
        if (
            not cleanup.get("observed_pids")
            or cleanup.get("surviving_pids") != []
            or cleanup.get("session_absent") is not True
        ):
            raise ValueError("approval application/hook retirement is unproven")
        if mode != "approval_hangup" and (
            cleanup.get("closure") != "normal-exit"
            or cleanup.get("initial_session_live") is not True
            or cleanup.get("initial_application_live") is not True
            or cleanup.get("exit_submitted") is not True
            or cleanup.get("normal_exit_observed") is not True
        ):
            raise ValueError("approval normal exit lacks a live /exit retirement transition")
        if approval_fixture._approval_read(repo / "approval-provider.stderr").strip():
            raise ValueError("approval provider reported diagnostics; inspect retained stderr")
        log = output_dir / f"{prefix}-fake-openai.log"
        records = [
            json.loads(line)
            for line in approval_fixture._approval_read(log, 16 * 1024 * 1024).splitlines()
        ]
        if approval_fixture._APPROVAL_DRAFT in json.dumps(records, ensure_ascii=False):
            raise ValueError("approval draft leaked into provider/auxiliary traffic")
        events = [
            record
            for record in records
            if record.get("marker") != "approval-auxiliary" and "marker" in record
        ]
        markers = [event["marker"] for event in events]
        expected = ["approval-tool-issued"]
        if mode != "approval_hangup":
            expected += ["approval-results-verified", "approval-final-sent"]
        expected += ["approval-provider-closed"]
        if markers != expected:
            raise ValueError(f"approval provider event count/order mismatch: {markers}")
        closed = events[-1]
        if (
            closed.get("requests") != 0
            or closed.get("handlers") != 0
            or type(closed.get("pid")) is not int
        ):
            raise ValueError("approval provider did not close/join its request workers")
        if mode != "approval_hangup":
            if (
                events[1]["results"] != proof["results"]
                or events[2]["text"] != scenario.payload["fake_openai"]["response"]
            ):
                raise ValueError("approval provider result/final evidence mismatch")
        exported = json.loads(
            approval_fixture._approval_read(
                output_dir / f"{prefix}-session.json", 4 * MAX_RETRY_SESSION_BYTES
            )
        )
        items = [json.loads(row["message_data"]) for row in exported["rows"]]
        verdict["session"] = _verify_approval_session(
            items,
            mode=mode,
            results=proof["results"],
            final=(
                None if mode == "approval_hangup" else scenario.payload["fake_openai"]["response"]
            ),
            workspace=repo,
        )
        verdict["proof"] = proof
        verdict["evidence_valid"] = True
    except Exception as exc:
        verdict["error"] = str(exc)
        raise
    finally:
        (output_dir / f"{prefix}-approval.json").write_text(
            json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def _copy_retry_session_evidence(scenario: ScenarioRef, *, home: Path, output_dir: Path) -> None:
    """Retain only this synthetic Session's bounded raw rows, after CLI cleanup."""
    target = output_dir / f"{scenario.suite}-{scenario.name}-session.json"
    target.unlink(missing_ok=True)
    database = home / ".koder/koder.db"
    if not database.is_file():
        return
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            "select rowid, substr(cast(message_data as blob), 1, ?) "
            "from agent_messages where session_id = ? order by rowid limit ?",
            (MAX_RETRY_SESSION_BYTES + 1, scenario.name, MAX_RETRY_SESSION_ROWS + 1),
        ).fetchall()
    if (
        len(rows) > MAX_RETRY_SESSION_ROWS
        or sum(len(data) for _rowid, data in rows) > MAX_RETRY_SESSION_BYTES
    ):
        raise ValueError("retry Session evidence exceeds its row/byte bound")
    target.write_text(
        json.dumps(
            {
                "session_id": scenario.name,
                "complete": True,
                "rows": [
                    {"rowid": rowid, "message_data": data.decode("utf-8")} for rowid, data in rows
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _launch_session(
    home: Path,
    repo: Path,
    scenario: ScenarioRef,
    *,
    fake_openai_url: str | None,
    receipt_output: Path | None = None,
) -> str:
    probe = _prepare_renderer_probe(home)
    session = f"koder-scenario-{scenario.suite[:3]}-{scenario.name[:18]}-{uuid.uuid4().hex[:6]}"
    import_paths = [
        *os.environ.get("PYTHONPATH", "").split(os.pathsep),
        str(PROJECT_ROOT),
    ]
    env_assignments = {
        "HOME": str(home),
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(filter(None, import_paths))),
        "KODER_SCENARIO_SOURCE_ROOT": str(PROJECT_ROOT),
        "KODER_MODEL": "gpt-4.1",
    }
    env_assignments.update(
        {
            key: _expand_scenario_env_value(
                value,
                home=home,
                repo=repo,
                fake_openai_url=fake_openai_url,
            )
            for key, value in scenario.payload.get("env", {}).items()
        }
    )
    # These belong to the driver, not inherited tmux state or manifest fixtures.
    env_assignments.update(
        HOME=str(probe.home),
        KODER_TUI_PROBE_PATH=str(probe.path),
        KODER_TUI_RUN_ID=probe.run_id,
        UV_PYTHON=probe.runtime_python,
    )
    if sys.prefix != sys.base_prefix:
        # Keep the selected virtualenv, not just its base Python binary.
        env_assignments["UV_PROJECT_ENVIRONMENT"] = sys.prefix
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is not available")
    environment_args = [
        argument for key, value in env_assignments.items() for argument in ("-e", f"{key}={value}")
    ]
    teammate_mode = scenario.payload.get("teammate_mode", "tmux")
    # Multiple arguments make tmux exec uv directly. A shell command string can
    # source personal startup files before HOME is applied and reinterpret args.
    launch = [
        uv,
        "--project",
        str(PROJECT_ROOT),
        "run",
        "--no-sync",
        "--no-env-file",
        "koder",
        "--teammate-mode",
        teammate_mode,
        *scenario.payload.get("cli_args", []),
    ]
    result = _tmux(
        "new-session",
        "-d",
        "-s",
        session,
        "-x",
        "160",
        "-y",
        "48",
        "-c",
        str(repo),
        *environment_args,
        *launch,
        check=False,
        timeout=20,
        # tmux uses an unattached new-session client's PATH when spawning.
        # Match the requested pane environment rather than losing fixture bins.
        env={**os.environ, **env_assignments},
    )
    if result.returncode != 0:
        # tmux may echo environment assignments in stderr; keep only safe status.
        raise subprocess.CalledProcessError(result.returncode, ["tmux", "new-session"])
    if scenario.payload.get("remain_on_exit") is True:
        # Keep the dead pane so exit output (usage, resume hint) stays capturable.
        _tmux("set-option", "-t", session, "remain-on-exit", "on", check=True, timeout=5)
    responses_owner = None
    try:
        fake = scenario.payload.get("fake_openai")
        if (
            isinstance(fake, dict)
            and fake.get("scenario") in approval_fixture._RESPONSES_RETRY_SCENARIOS
        ):
            responses_owner = _responses_pane_owner(session)
        # Cold SDK imports can be delayed on a busy test host. Readiness remains
        # mandatory; a larger finite startup budget is not a passing assertion.
        startup = _wait_for_prompt(
            session,
            timeout=CLI_STARTUP_TIMEOUT_SECONDS,
            probe=probe,
        )
        if not _session_exists(session):
            raise RuntimeError(
                f"koder session exited before prompt for {scenario.suite}/{scenario.name}"
            )
        if not _prompt_is_visible(startup):
            raise RuntimeError(
                f"koder prompt did not appear for {scenario.suite}/{scenario.name} "
                f"within {CLI_STARTUP_TIMEOUT_SECONDS:g}s"
            )
        if receipt_output is not None or responses_owner:
            receipt = _read_renderer_receipt(probe, required=True)
            if receipt_output is not None:
                receipt_output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            if responses_owner:
                pid, group = responses_owner
                pane = _responses_pane_state(session)
                if pane["pane_pid"] != pid or pane["dead"]:
                    raise RuntimeError("Responses pane owner changed during startup")
                owner = {
                    "session": session,
                    "pane_id": pane["pane_id"],
                    "pane_pid": pid,
                    "group": group,
                    "application_pid": receipt["pid"],
                    "run_id": receipt["run_id"],
                }
                with (repo / "responses-pane-owner.json").open("x", encoding="utf-8") as handle:
                    json.dump(owner, handle, indent=2)
                    handle.write("\n")
    except BaseException:
        # run_scenario cannot own this session until this function returns.
        if responses_owner:
            pid, group = responses_owner
            _retire_responses_application(
                session,
                repo=repo,
                owned={pid},
                group=group,
                application_pid=pid,
                graceful=False,
            )
        else:
            _tmux("kill-session", "-t", session, timeout=5)
        raise
    return session


def _capture(session: str, *flags: str) -> str:
    return _tmux("capture-pane", "-p", *flags, "-S", "-500", "-t", session, timeout=10).stdout


def _capture_visible(session: str, *flags: str) -> str:
    return _tmux("capture-pane", "-p", *flags, "-t", session, timeout=10).stdout


def _capture_history(session: str, *flags: str) -> str:
    """All *retained* scrollback plus the pane, still bounded by history-limit."""
    return _tmux("capture-pane", "-p", *flags, "-S", "-", "-t", session, timeout=10).stdout


def _join_full_width_rows(capture: str, width: int) -> str:
    """Rejoin rows that fill the pane width with the row that follows them.

    Long output in a narrow pane (e.g. beside tmux teammates) is wrapped at
    the last column, by the terminal or by the renderer itself with a hard
    newline. Trailing spaces must be kept (capture-pane -N) for a row ending
    in a space to count. A row that merely ends at the last column is joined
    too, so this is opt-in per turn and never used for layout oracles.
    """
    joined: list[str] = []
    carry = ""
    for row in capture.split("\n"):
        carry += row
        if len(row) < width:
            joined.append(carry)
            carry = ""
    if carry:
        joined.append(carry)
    return "\n".join(joined)


def _capture_escaped(session: str, *, history: bool) -> str:
    """Keep SGR escapes so colour/background oracles can assert semantic styling."""
    scope = ["-S", "-"] if history else []
    return _tmux("capture-pane", "-p", "-e", *scope, "-t", session, timeout=10).stdout


def _capture_for_turn(session: str, turn: dict[str, Any]) -> str:
    if turn.get("capture_ansi") is True and turn.get("capture") in ("visible", "history"):
        # Text oracles belong in a separate plain turn: escapes split literals.
        return _capture_escaped(session, history=turn["capture"] == "history")
    capture = {"visible": _capture_visible, "history": _capture_history}.get(
        turn.get("capture"), _capture
    )
    if turn.get("join_wrapped_rows") is True:
        width = _tmux("display-message", "-p", "-t", session, "#{pane_width}", timeout=5)
        return _join_full_width_rows(capture(session, "-N"), int(width.stdout.strip()))
    return capture(session)


def _history_capture_metadata(session: str) -> dict[str, Any]:
    result = _tmux(
        "display-message",
        "-p",
        "-t",
        session,
        "#{history_limit} #{history_size}",
        check=True,
        timeout=10,
    )
    fields = result.stdout.split()
    if len(fields) != 2 or not all(field.isdecimal() for field in fields):
        raise RuntimeError("tmux did not report the retained history limit and size")
    return {
        "capture": "history",
        "history_limit_lines": int(fields[0]),
        "retained_scrollback_lines": int(fields[1]),
        "boundary": "Retained scrollback plus the visible pane; evicted or cleared history is not evidence.",
    }


def _bottom_assertions_pass(capture: str, expected: list[str], *, window: int) -> bool:
    if not expected:
        return True
    tail = "\n".join(capture.splitlines()[-max(1, window) :])
    return all(item in tail for item in expected)


def _tail_assertions_pass(capture: str, expected: list[str], *, window: int) -> bool:
    """Anchor to inline content, trimming only trailing whitespace-only rows.

    Interior blank rows still occupy the window. Content indentation and
    trailing spaces on nonblank rows remain literal assertion evidence.
    """
    if not expected:
        return True
    lines = capture.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    return _bottom_assertions_pass("\n".join(lines), expected, window=window)


def _list_panes(session: str) -> list[str]:
    result = _tmux("list-panes", "-t", session, "-F", "#{pane_id}", timeout=10)
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _capture_pane(pane_id: str) -> str:
    return _tmux("capture-pane", "-p", "-S", "-300", "-t", pane_id, timeout=10).stdout


def _capture_all_panes(session: str) -> dict[str, str]:
    return {pane_id: _capture_pane(pane_id) for pane_id in _list_panes(session)}


def _kill_tmux_pane_matching(session: str, marker: str) -> str | None:
    panes = _list_panes(session)
    pane_outputs = _capture_all_panes(session)
    for pane_id in panes[1:]:
        if marker in pane_outputs.get(pane_id, ""):
            result = _tmux("kill-pane", "-t", pane_id, timeout=10)
            if result.returncode != 0:
                return result.stderr.strip() or f"failed to kill {pane_id}"
            return None
    return f"no non-leader pane matched {marker!r}"


# Live startup notices (koder_agent/ui/host.py, ui/copy.py LOADING_TOOLS). The
# composer is editable while they show; turn input waits until they clear.
INITIALIZING_NOTICES = ("Initializing runtime", "Loading tools")


def _prompt_is_visible(capture: str) -> bool:
    return any(COMPACT_PROMPT_PATTERN.match(line) for line in capture.splitlines())


def _runtime_initializing(capture: str) -> bool:
    return any(line.strip().startswith(INITIALIZING_NOTICES) for line in capture.splitlines())


def _wait_for_initialized_runtime(
    session: str, timeout: float = CLI_STARTUP_TIMEOUT_SECONDS
) -> None:
    """Send turn input like a user would: after startup initialization ends.

    Input always waits. Resizes and plain waits may still happen during
    startup unless the turn sets ``await_ready`` (a resize after the
    initialized UI has painted). A notice that never clears is left to the
    turn's own assertions.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _session_exists(session):
        if not _runtime_initializing(_capture_visible(session)):
            return
        time.sleep(0.25)


def _wait_for_prompt(
    session: str,
    timeout: float,
    *,
    probe: RendererProbe | None = None,
) -> str:
    # Capture-only helper tests can omit the probe. Every application launch
    # supplies one; returning a visible frame then requires valid attestation.
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        if not _session_exists(session):
            if probe is not None:
                raise RuntimeError("koder session exited before renderer readiness")
            return last
        last = _capture(session)
        receipt_ready = probe is None or _read_renderer_receipt(probe) is not None
        if receipt_ready and _prompt_is_visible(last):
            return last
        time.sleep(0.5)
    if probe is not None:
        _read_renderer_receipt(probe, required=True)
    return last


def _send(session: str, text: str, *, verify_submission: bool = False) -> None:
    # Prompt-toolkit enables this mode when its input application is active.
    # A painted frame alone can still belong to the command that just finished.
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = _tmux("display-message", "-p", "-t", session, "#{bracket_paste_flag}", timeout=5)
        if state.returncode == 0 and state.stdout.strip() == "1":
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("terminal input reader did not become ready")

    # Deliver long/multiline commands as one input event, not hundreds of
    # independent keystrokes racing completion callbacks and redraws.
    buffer_name = f"scenario-input-{uuid.uuid4().hex}"
    _tmux("set-buffer", "-b", buffer_name, "--", text, check=True, timeout=10)
    try:
        _tmux(
            "paste-buffer",
            "-p",
            "-d",
            "-b",
            buffer_name,
            "-t",
            session,
            check=True,
            timeout=10,
        )
    except BaseException:
        _tmux("delete-buffer", "-b", buffer_name, timeout=5)
        raise
    _tmux(
        "send-keys",
        "-t",
        session,
        "Enter",
        timeout=10,
        **({"check": True} if verify_submission else {}),
    )


def _type_text(session: str, text: str) -> None:
    _tmux("send-keys", "-t", session, "-l", text, timeout=10)
    time.sleep(0.3)


def _send_key_sequence(session: str, keys: list[str]) -> None:
    for key in keys:
        _tmux("send-keys", "-t", session, key, timeout=10)
        time.sleep(0.2)


def _send_raw_hex(session: str, value: str, *, verify_submission: bool = False) -> None:
    """Send one uninterrupted sequence of hexadecimal terminal bytes."""
    _tmux(
        "send-keys",
        "-t",
        session,
        "-H",
        *value.split(),
        timeout=10,
        **({"check": True} if verify_submission else {}),
    )
    time.sleep(0.2)


def _dispatch_turn_input_actions(session: str, turn: dict[str, Any]) -> None:
    """Dispatch text and key actions in deterministic terminal-input order."""
    if turn.get("await_ready") or any(turn.get(key) for key in ("send", "type", "raw_hex", "keys")):
        _wait_for_initialized_runtime(session)
    if turn.get("send"):
        _send(session, turn["send"])
    if turn.get("type"):
        _type_text(session, turn["type"])
    if turn.get("raw_hex"):
        _send_raw_hex(session, turn["raw_hex"])
    if turn.get("keys"):
        _send_key_sequence(session, turn["keys"])


def _track_submitted_inputs(
    turn: dict[str, Any], draft: str | None
) -> tuple[str | None, tuple[str, ...]]:
    """Retain known literal submissions across split type/Shift+Enter turns.

    This is echo evidence, not an editor emulator: unknown navigation/editing
    invalidates the candidate instead of guessing what the user submitted.
    """
    submitted = []
    if turn.get("send"):
        submitted.append(turn["send"])
        draft = ""
    if turn.get("type") and draft is not None:
        draft += turn["type"]
    if turn.get("raw_hex") and draft is not None:
        raw = bytes.fromhex(turn["raw_hex"])
        if raw in (b"\x1b[13;2u", b"\x1b[27;2;13~"):
            draft += "\n"
        else:
            text = raw.decode("utf-8", errors="replace")
            draft = draft + text if text.isprintable() and "\ufffd" not in text else None
    for key in turn.get("keys", []):
        if key == "Enter":
            if draft:
                submitted.append(draft)
            draft = ""
        elif key not in ("Escape", "C-o"):
            draft = None
    return draft, tuple(submitted)


def _turn_assertion_timeout(turn: dict[str, Any]) -> float:
    if "timeout" in turn:
        return float(turn["timeout"])
    command = turn.get("send")
    # Shell fixtures may start a fresh interpreter and SDK. Keep explicit
    # streaming/input timing contracts unchanged.
    return 45.0 if isinstance(command, str) and command.startswith("!") else 12.0


def _resize_window(session: str, *, width: int, height: int) -> None:
    _tmux("resize-window", "-t", session, "-x", str(width), "-y", str(height), timeout=10)
    time.sleep(0.6)


def _session_exists(session: str) -> bool:
    return _tmux("has-session", "-t", session, timeout=5).returncode == 0


def _tmux_pane_assertions_pass(session: str, turn: dict[str, Any]) -> tuple[bool, dict[str, str]]:
    expected_min = turn.get("expect_tmux_panes_min")
    expect_any = turn.get("expect_tmux_any_pane_any", [])
    expect_all = turn.get("expect_tmux_any_pane_all", [])
    if expected_min is None and not expect_any and not expect_all:
        return True, {}

    pane_outputs = _capture_all_panes(session)
    if expected_min is not None and len(pane_outputs) < int(expected_min):
        return False, pane_outputs
    if expect_any and not any(
        any(item in output for item in expect_any) for output in pane_outputs.values()
    ):
        return False, pane_outputs
    if expect_all and not any(
        all(item in output for item in expect_all) for output in pane_outputs.values()
    ):
        return False, pane_outputs
    return True, pane_outputs


def _wait_for_assertions(
    session: str,
    turn: dict[str, Any],
    *,
    home: Path,
    repo: Path,
    timeout: float,
    submitted_inputs: tuple[str, ...] = (),
) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout
    stable_for = float(turn.get("assert_stable_for", 0))
    stable_since: float | None = None
    stability_started = False
    expect_all = _expected_strings(turn.get("expect_all", []), home=home, repo=repo)
    expect_any = _expected_strings(turn.get("expect_any", []), home=home, repo=repo)
    expect_regex = _expected_strings(turn.get("expect_regex", []), home=home, repo=repo)
    expect_not = _expected_strings(turn.get("expect_not", []), home=home, repo=repo)
    expect_bottom_all = _expected_strings(turn.get("expect_bottom_all", []), home=home, repo=repo)
    expect_tail_all = _expected_strings(turn.get("expect_tail_all", []), home=home, repo=repo)
    occurrences = [
        (_expand_scenario_text(text, home=home, repo=repo), count)
        for text, count in turn.get("expect_occurrences", {}).items()
    ]
    expect_order = _expected_strings(turn.get("expect_order", []), home=home, repo=repo)
    last = ""
    while time.monotonic() <= deadline:
        exists = _session_exists(session)
        matches = bool(turn.get("expect_session_dead") and not exists)
        if exists:
            last = _capture_for_turn(session, turn)
            semantic_text = _without_prompt_input(
                last, submitted_text=turn.get("send", ""), submitted_inputs=submitted_inputs
            )
            # Existing input/key/layout assertions retain their raw-input contract.
            # Exact counts and order always exclude echoes, including prior turns.
            assertion_text = semantic_text if turn.get("send") else last
            all_ok = all(item in assertion_text for item in expect_all)
            any_ok = True if not expect_any else any(item in assertion_text for item in expect_any)
            regex_ok = all(re.search(pattern, assertion_text) for pattern in expect_regex)
            not_ok = all(item not in last for item in expect_not) and all(
                item not in last for item, count in occurrences if count == 0
            )
            # Let asynchronous transitions reach the first fully matching frame.
            # Once stability has begun, forbidden output is fatal even if a
            # positive mismatch has since reset the continuous-match timer.
            if not not_ok and stability_started and "assert_stable_for" in turn:
                return False, last
            counts_ok = all(
                semantic_text.count(item) == count for item, count in occurrences if count > 0
            )
            order_ok = _ordered_literals_pass(semantic_text, expect_order)
            bottom_ok = _bottom_assertions_pass(
                last,
                expect_bottom_all,
                window=int(turn.get("expect_bottom_window", 6)),
            )
            tail_ok = _tail_assertions_pass(
                last,
                expect_tail_all,
                window=int(turn.get("expect_tail_window", 6)),
            )
            pane_ok, _pane_outputs = _tmux_pane_assertions_pass(session, turn)
            approval_ok = (
                _approval_fields_match(last, turn["approval_fields"])
                if "approval_fields" in turn
                else True
            )
            responses_editor_ok = (
                _responses_editor_snapshot(session, turn["responses_editor"])["matches"]
                if "responses_editor" in turn
                else True
            )
            matches = (
                not turn.get("expect_session_dead")
                and all_ok
                and any_ok
                and regex_ok
                and not_ok
                and counts_ok
                and order_ok
                and bottom_ok
                and tail_ok
                and pane_ok
                and approval_ok
                and responses_editor_ok
            )
        now = time.monotonic()
        if matches:
            stability_started = True
            if stable_since is None:
                stable_since = now
            if now <= deadline and now >= stable_since + stable_for:
                return True, last
        else:
            stable_since = None
        if now >= deadline:
            break
        delay = min(0.1 if stable_for else 0.5, deadline - now)
        if stable_since is not None and stable_for:
            delay = min(delay, max(0.0, stable_since + stable_for - now))
        time.sleep(delay)
    if _session_exists(session):
        last = _capture_for_turn(session, turn)
    return False, last


def _ordered_literals_pass(text: str, expected: list[str]) -> bool:
    """Match literal, non-overlapping occurrences in order, including repeats."""
    cursor = 0
    for item in expected:
        index = text.find(item, cursor)
        if index < 0:
            return False
        cursor = index + len(item)
    return True


def _without_prompt_input(
    capture: str, *, submitted_text: str = "", submitted_inputs: tuple[str, ...] = ()
) -> str:
    """Do not accept a command's echoed source as evidence that it executed.

    Keep prompt markers for layout assertions. Negative/privacy checks and
    explicit input/key assertions still inspect the original capture.
    """
    lines = []
    submitted = (*submitted_inputs, submitted_text)
    compact_remaining: tuple[str, ...] = ()
    for line in capture.splitlines():
        compact_prompt = COMPACT_PROMPT_PATTERN.match(line)
        if compact_prompt:
            lines.append(compact_prompt.group(0))
            echoed = line[compact_prompt.end() :].rstrip()
            compact_remaining = tuple(
                text[len(echoed) :] for text in submitted if echoed and text.startswith(echoed)
            )
            continue
        # Compact input has no closing box. Remove only continuations that
        # match the submitted command, not arbitrary indented model output.
        continuation = line.strip()
        remaining = tuple(
            text.lstrip()[len(continuation) :]
            for text in compact_remaining
            if continuation and text.lstrip().startswith(continuation)
        )
        if remaining:
            compact_remaining = remaining
            continue
        if continuation:
            compact_remaining = ()
        lines.append(line)
    return "\n".join(lines)


def _bind_fake_provider_url(scenario: ScenarioRef, url: str | None) -> ScenarioRef:
    if url is None:
        return scenario

    def bind(value):
        if isinstance(value, str):
            return value.replace("$FAKE_OPENAI_URL", url)
        if isinstance(value, list):
            return [bind(item) for item in value]
        if isinstance(value, dict):
            return {bind(key): bind(item) for key, item in value.items()}
        return value

    return ScenarioRef(scenario.suite, scenario.name, bind(scenario.payload))


def _scenario_error_text(error: Exception) -> str:
    """Keep subprocess command arguments and captured output out of receipts."""
    if isinstance(error, subprocess.TimeoutExpired):
        detail = f"subprocess timed out after {error.timeout} seconds"
    elif isinstance(error, subprocess.CalledProcessError):
        detail = f"subprocess exited with status {error.returncode}"
    else:
        detail = str(error)
    return f"{type(error).__name__}: {detail}"


@contextmanager
def _responses_environment(root: Path, *, retain_exited_panes: bool = False):
    """Scope only these opt-in journeys to a fresh socket and credential-free env."""
    global _RESPONSES_SOCKET, _RESPONSES_TMUX_CONFIG
    if _RESPONSES_SOCKET is not None:
        raise RuntimeError("Responses runner isolation cannot be nested")
    original = dict(os.environ)
    environment = {
        key: value
        for key, value in original.items()
        if key in {"PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "SYSTEMROOT"}
    }
    for directory in ("home", "config", "cache", "data"):
        (root / directory).mkdir()
    if retain_exited_panes:
        config = root / "tmux.conf"
        with config.open("x", encoding="utf-8") as handle:
            handle.write("set-option -g remain-on-exit on\n")
        _RESPONSES_TMUX_CONFIG = config
    environment.update(
        HOME=str(root / "home"),
        USERPROFILE=str(root / "home"),
        XDG_CONFIG_HOME=str(root / "config"),
        XDG_CACHE_HOME=str(root / "cache"),
        XDG_DATA_HOME=str(root / "data"),
        PYTHONPATH=str(PROJECT_ROOT),
        UV_PYTHON=sys.executable,
        UV_PROJECT_ENVIRONMENT=sys.prefix,
        UV_NO_SYNC="1",
        UV_NO_ENV_FILE="1",
        UV_NO_CONFIG="1",
        UV_OFFLINE="1",
        UV_PYTHON_DOWNLOADS="never",
        PYTHON_DOTENV_DISABLED="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENAI_AGENTS_DISABLE_TRACING="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        NO_PROXY="*",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )
    _RESPONSES_SOCKET = root / "tmux.sock"
    os.environ.clear()
    os.environ.update(environment)
    try:
        yield
    finally:
        try:
            _tmux("kill-server", timeout=5)
            if _tmux("list-sessions", timeout=5).returncode == 0:
                raise RuntimeError("Responses private tmux server survived cleanup")
        finally:
            _RESPONSES_SOCKET = None
            _RESPONSES_TMUX_CONFIG = None
            os.environ.clear()
            os.environ.update(original)


def run_scenario(scenario: ScenarioRef, *, output_dir: Path, record_vt: bool = False) -> bool:
    fake = scenario.payload.get("fake_openai")
    if (
        not isinstance(fake, dict)
        or fake.get("scenario") not in approval_fixture._RESPONSES_RETRY_SCENARIOS
    ):
        return _run_scenario(scenario, output_dir=output_dir, record_vt=record_vt)
    if sys.prefix == sys.base_prefix:
        raise ValueError("Responses acceptance needs the selected installed virtualenv")
    output_dir.mkdir(parents=True, exist_ok=True)
    isolation = {"private_socket_closed": False, "private_home_removed": False}
    passed = False
    retained = {}
    workspace = _ResponsesWorkspace(prefix="koder-responses-")
    try:
        with _responses_environment(Path(workspace.name).resolve(), retain_exited_panes=True):
            passed = _run_scenario(
                scenario,
                output_dir=output_dir,
                record_vt=record_vt,
                _responses_retention=retained,
            )
        isolation["private_socket_closed"] = True
    except Exception as exc:
        isolation["error"] = _scenario_error_text(exc)
        workspace.retained = True
        if isinstance(exc, PermissionError):
            retained["permission_denied"] = True
        passed = False
    finally:
        try:
            workspace.cleanup()
        except Exception as exc:
            workspace.retained = True
            isolation["workspace_cleanup_error"] = _scenario_error_text(exc)
            passed = False
    isolation["retained_workspace"] = retained.get("workspace")
    isolation["retained_controller_workspace"] = workspace.name if workspace.retained else None
    isolation["private_home_removed"] = not workspace.retained and not retained.get("workspace")
    if retained.get("workspace"):
        passed = False
    isolation["passed"] = passed
    (output_dir / f"{scenario.suite}-{scenario.name}-isolation.json").write_text(
        json.dumps(isolation, indent=2) + "\n", encoding="utf-8"
    )
    if retained.get("permission_denied"):
        raise PermissionError(
            "Responses permission denial remains unresolved; independent cleanup/evidence attempted"
        )
    return passed


def _run_scenario(
    scenario: ScenarioRef,
    *,
    output_dir: Path,
    record_vt: bool = False,
    _responses_retention: dict | None = None,
) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)
    error_path = output_dir / f"{scenario.suite}-{scenario.name}-error.txt"
    receipt_output = output_dir / f"{scenario.suite}-{scenario.name}-renderer.json"
    vt_output = output_dir / f"{scenario.suite}-{scenario.name}.vt"
    errors: list[str] = []
    ok = True
    fake = scenario.payload.get("fake_openai")
    approval_mode = fake.get("scenario") if isinstance(fake, dict) else None
    approval = approval_mode in approval_fixture._APPROVAL_SCENARIOS
    responses = approval_mode in approval_fixture._RESPONSES_RETRY_SCENARIOS
    denied_sources: set[str] = set()

    def record_error(phase: str, error: Exception) -> None:
        nonlocal ok
        ok = False
        message = f"{phase}: {_scenario_error_text(error)}"
        errors.append(message)
        denied_sources.update(getattr(error, "denied_sources", ()))
        if (
            responses
            and _responses_retention is not None
            and (isinstance(error, PermissionError) or getattr(error, "permission_denied", False))
        ):
            _responses_retention["permission_denied"] = True
        print(f"FAIL {scenario.suite}/{scenario.name}: {message}", file=sys.stderr)

    workspace = None
    phase = "workspace_setup"
    try:
        # A failed rerun must not leave a previous run's attestation as evidence.
        receipt_output.unlink(missing_ok=True)
        vt_output.unlink(missing_ok=True)
        vt_output.with_suffix(".vt.json").unlink(missing_ok=True)
        workspace = (
            _ResponsesWorkspace()
            if responses
            else tempfile.TemporaryDirectory(prefix="koder-scenario-")
        )
        home: Path | None = None
        repo: Path | None = None
        fake_openai_proc: subprocess.Popen | None = None
        fake_openai_url: str | None = None
        session: str | None = None
        recording: RawVTCapture | None = None
        approval_pids: set[int] = set()
        approval_application_pid: int | None = None
        approval_checkpoints: list[dict[str, Any]] = []
        approval_identities: dict[str, dict[str, str]] = {}
        first_approval_target: str | None = None
        responses_pids: set[int] = set()
        responses_application_pid: int | None = None
        responses_group: int | None = None
        try:
            # Approval details use the application's resolved execution cwd.
            # Keep only these new fixture paths canonical (macOS /tmp aliases).
            root = Path(workspace.name)
            home, repo = _prepare_workspace(root.resolve() if approval or responses else root)
            phase = "prelaunch"
            _write_prelaunch_files(scenario, home=home, repo=repo)
            phase = "provider_startup"
            fake_openai_proc, fake_openai_url = _start_fake_openai(scenario, home=home, repo=repo)
            scenario = _bind_fake_provider_url(scenario, fake_openai_url)
            phase = "cli_startup"
            session = _launch_session(
                home,
                repo,
                scenario,
                fake_openai_url=fake_openai_url,
                receipt_output=receipt_output,
            )
            if approval:
                approval_pids |= _approval_processes(session, receipt_output)
                approval_application_pid = json.loads(
                    approval_fixture._approval_read(receipt_output)
                )["pid"]
            if responses:
                pane_pid, responses_group = _responses_pane_owner(session)
                responses_pids = {pane_pid}
                responses_application_pid = json.loads(
                    approval_fixture._approval_read(receipt_output)
                )["pid"]
                responses_pids.add(responses_application_pid)
                responses_pids |= _approval_processes(session, receipt_output)
            if record_vt:
                phase = "raw_vt_startup"
                recording = _start_raw_vt(session, home=home, receipt_output=receipt_output)
            submitted_inputs: list[str] = []
            draft: str | None = ""
            for index, turn in enumerate(scenario.payload["turns"], start=1):
                phase = f"turn_{index}"
                if "copilot_auth" in turn:
                    _run_copilot_auth(
                        scenario,
                        turn["copilot_auth"],
                        home=home,
                        repo=repo,
                        fake_openai_url=fake_openai_url,
                        receipt=output_dir
                        / f"{scenario.suite}-{scenario.name}-auth-{turn['copilot_auth']}.json",
                    )
                if "fixture_files" in turn:
                    _write_fixture_files(turn["fixture_files"], repo=repo)
                if "sandbox_bridge_tool" in turn:
                    turn = _resolve_sandbox_bridge_turn(
                        turn,
                        home=home,
                        repo=repo,
                        session=session,
                        receipt=output_dir
                        / f"{scenario.suite}-{scenario.name}-bridge-{index}.json",
                    )
                if "sandbox_output_path" in turn:
                    turn = _resolve_sandbox_output_turn(
                        turn,
                        home=home,
                        repo=repo,
                        session=session,
                        receipt=output_dir
                        / f"{scenario.suite}-{scenario.name}-artifact-{index}.json",
                    )
                if "sandbox_package_batch" in turn:
                    turn = _resolve_sandbox_package_turn(
                        turn,
                        home=home,
                        repo=repo,
                        session=session,
                        receipt=output_dir / f"{scenario.suite}-{scenario.name}-batch-{index}.json",
                    )
                if turn.get("send") == "/resume $SANDBOX_CHILD_SESSION":
                    turn = _resolve_sandbox_child_turn(
                        turn,
                        home=home,
                        repo=repo,
                        session=session,
                        receipt=output_dir / f"{scenario.suite}-{scenario.name}-child-{index}.json",
                    )
                if "sandbox_call_id" in turn:
                    turn = _resolve_sandbox_approval_turn(
                        turn,
                        home=home,
                        repo=repo,
                        session=session,
                        receipt=output_dir
                        / f"{scenario.suite}-{scenario.name}-approval-{index}.json",
                    )
                if "approval_slot" in turn:
                    if approval_mode != "approval_concurrent":
                        raise ValueError("approval slots require the concurrent fixture")
                    turn, first_approval_target = _resolve_concurrent_approval_turn(
                        session, turn, first_approval_target
                    )
                if turn.get("approval_hangup"):
                    if not approval or approval_mode != "approval_hangup":
                        raise ValueError("pane hangup requires the owned approval-hangup fixture")
                    approval_pids |= _approval_processes(session, receipt_output)
                    _tmux("kill-pane", "-t", session, check=True, timeout=5)
                _dispatch_turn_input_actions(session, turn)
                draft, submitted = _track_submitted_inputs(turn, draft)
                submitted_inputs.extend(submitted)
                if turn.get("resize"):
                    resize = turn["resize"]
                    _resize_window(
                        session,
                        width=int(resize["width"]),
                        height=int(resize["height"]),
                    )
                if turn.get("kill_tmux_pane_matching"):
                    kill_error = _kill_tmux_pane_matching(session, turn["kill_tmux_pane_matching"])
                    if kill_error:
                        print(
                            f"FAIL {scenario.suite}/{scenario.name} turn {index}: {kill_error}",
                            file=sys.stderr,
                        )
                        ok = False
                        break
                if turn.get("wait"):
                    time.sleep(float(turn["wait"]))
                passed, output = _wait_for_assertions(
                    session,
                    turn,
                    home=home,
                    repo=repo,
                    timeout=_turn_assertion_timeout(turn),
                    submitted_inputs=tuple(submitted_inputs),
                )
                capture = output_dir / f"{scenario.suite}-{scenario.name}-turn-{index}.txt"
                if responses and len(output.encode()) > MAX_RESPONSES_CAPTURE_BYTES:
                    capture.write_bytes(output.encode()[:MAX_RESPONSES_CAPTURE_BYTES])
                    raise ValueError("Responses capture exceeded its byte bound; saved prefix only")
                capture.write_text(output, encoding="utf-8")
                if turn.get("capture") == "history" and _session_exists(session):
                    history_metadata = capture.with_suffix(".history.json")
                    history_metadata.write_text(
                        json.dumps(_history_capture_metadata(session), indent=2) + "\n",
                        encoding="utf-8",
                    )
                if any(
                    key in turn
                    for key in (
                        "expect_tmux_panes_min",
                        "expect_tmux_any_pane_any",
                        "expect_tmux_any_pane_all",
                    )
                ):
                    pane_capture = (
                        output_dir / f"{scenario.suite}-{scenario.name}-turn-{index}-panes.txt"
                    )
                    pane_capture.write_text(
                        "\n\n".join(
                            f"## {pane_id}\n{content}"
                            for pane_id, content in _capture_all_panes(session).items()
                        ),
                        encoding="utf-8",
                    )
                if not passed:
                    print(
                        f"FAIL {scenario.suite}/{scenario.name} turn {index}: {turn}",
                        file=sys.stderr,
                    )
                    ok = False
                    break
                if turn.get("responses_checkpoint"):
                    if not responses:
                        raise ValueError("Responses checkpoint requires its opt-in fixture")
                    _responses_checkpoint(
                        scenario,
                        turn["responses_checkpoint"],
                        home=home,
                        repo=repo,
                        editor=_responses_editor_snapshot(session, turn["responses_editor"]),
                    )
                    responses_pids |= _approval_processes(session, receipt_output)
                if turn.get("approval_checkpoint"):
                    if not approval:
                        raise ValueError("approval checkpoint requires an opt-in fixture")
                    proof = _approval_checkpoint(
                        scenario,
                        turn["approval_checkpoint"],
                        home=home,
                        repo=repo,
                        first_target=first_approval_target,
                    )
                    if turn.get("capture") == "visible" and "Request details" in output:
                        identity = _approval_prompt_identity(output, approval_mode)
                        call_id = identity["call_id"]
                        previous = approval_identities.get(call_id)
                        if previous is not None and previous != identity:
                            raise ValueError("approval request identity changed for the same call")
                        if any(
                            other_id != call_id
                            and (
                                other["request_id"] == identity["request_id"]
                                or other["lease_id"] == identity["lease_id"]
                            )
                            for other_id, other in approval_identities.items()
                        ):
                            raise ValueError("concurrent approvals reused an answer/request owner")
                        approval_identities[call_id] = identity
                        proof["visible_identity"] = identity
                    approval_checkpoints.append({"turn": index, **proof})
                    (output_dir / f"{scenario.suite}-{scenario.name}-checkpoints.json").write_text(
                        json.dumps(approval_checkpoints, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    approval_pids |= _approval_processes(session, receipt_output)
                time.sleep(0.8)
            if ok:
                phase = "post_assertions"
                post_failures = _run_post_assertions(scenario, home=home, repo=repo)
                if post_failures:
                    post_capture = output_dir / f"{scenario.suite}-{scenario.name}-post.txt"
                    post_capture.write_text("\n".join(post_failures), encoding="utf-8")
                    for failure in post_failures:
                        print(f"FAIL {scenario.suite}/{scenario.name}: {failure}", file=sys.stderr)
                    ok = False
        except Exception as error:
            record_error(phase, error)
        finally:
            # Each resource gets its cleanup attempt even if another one fails.
            cleanup_actions = []
            if recording is not None:
                cleanup_actions.append(("raw_vt_cleanup", partial(_stop_raw_vt, recording)))
            if session is not None:
                if responses and responses_group is not None:
                    cleanup_actions.append(
                        (
                            "responses_application_cleanup",
                            partial(
                                _retire_responses_application,
                                session,
                                repo=repo,
                                owned=responses_pids,
                                group=responses_group,
                                application_pid=responses_application_pid,
                                graceful=ok,
                            ),
                        )
                    )
                elif approval:
                    cleanup_actions.append(
                        (
                            "approval_application_cleanup",
                            partial(
                                _retire_approval_application,
                                session,
                                repo=repo,
                                owned=approval_pids,
                                graceful=ok and approval_mode != "approval_hangup",
                                hangup=approval_mode == "approval_hangup",
                                application_pid=approval_application_pid,
                            ),
                        )
                    )
                else:
                    cleanup_actions.append(
                        ("tmux_cleanup", partial(_tmux, "kill-session", "-t", session, timeout=5))
                    )
            if fake_openai_proc is not None:
                cleanup_actions.append(
                    (
                        "provider_cleanup",
                        partial(
                            _stop_approval_provider if approval or responses else _stop_fake_openai,
                            fake_openai_proc,
                        ),
                    )
                )
            if home is not None and repo is not None:
                cleanup_actions.append(
                    (
                        "provider_log",
                        partial(
                            _copy_fake_openai_log,
                            scenario,
                            home=home,
                            repo=repo,
                            output_dir=output_dir,
                            **({"denied_sources": denied_sources} if responses else {}),
                        ),
                    )
                )
            if recording is not None:
                cleanup_actions.append(
                    ("raw_vt_artifact", partial(_copy_raw_vt, recording, output=vt_output))
                )
            for cleanup_phase, cleanup in cleanup_actions:
                try:
                    cleanup()
                except Exception as error:
                    record_error(cleanup_phase, error)
                    if responses and (
                        cleanup_phase == "raw_vt_artifact"
                        or (
                            cleanup_phase == "provider_log"
                            and (
                                not isinstance(error, ResponsesEvidenceError)
                                or error.retain_workspace
                            )
                        )
                    ):
                        workspace.retained = True
    except Exception as error:
        record_error(phase, error)
    finally:
        if workspace is not None:
            try:
                workspace.cleanup()
            except Exception as error:
                record_error("workspace_cleanup", error)
                if responses:
                    workspace.retained = True
            if responses and workspace.retained:
                if _responses_retention is not None:
                    _responses_retention["workspace"] = workspace.name
                print(
                    f"RETAIN {scenario.suite}/{scenario.name}: unexported original evidence at {workspace.name}",
                    file=sys.stderr,
                )
    if errors:
        error_path.write_text("\n".join(errors) + "\n", encoding="utf-8")
    else:
        error_path.unlink(missing_ok=True)
    if approval or responses:
        (output_dir / f"{scenario.suite}-{scenario.name}-result.json").write_text(
            json.dumps(
                {
                    "passed": ok,
                    "last_phase": phase,
                    "errors": errors,
                    "boundary": (
                        "bounded Responses fault journey; no full regression, pixels, latency or default promotion"
                        if responses
                        else "bounded approval journey; no whole J06/J17/P4/P5, pixels, latency or IME claim"
                    ),
                    "genuine_stdin_eof": False,
                    "tty_modes_restored": None,
                    **(
                        {
                            "workspace_retained": (
                                workspace.name if workspace and workspace.retained else None
                            )
                        }
                        if responses
                        else {}
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return ok


def select_scenarios(
    manifest: dict[str, Any], selectors: list[str], run_all: bool
) -> list[ScenarioRef]:
    refs = _scenario_refs(manifest)
    if run_all:
        return refs
    if not selectors:
        return []
    selected: list[ScenarioRef] = []
    for selector in selectors:
        for ref in refs:
            if selector in {ref.name, f"{ref.suite}/{ref.name}"}:
                selected.append(ref)
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate or run tmux feature scenarios")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--check", action="store_true", help="Validate manifest coverage")
    parser.add_argument(
        "--strict-acceptance",
        action="store_true",
        help="Require acceptance scenarios to include acceptance metadata and stronger evidence",
    )
    parser.add_argument("--list", action="store_true", help="List scenario names")
    parser.add_argument(
        "--run", action="append", default=[], help="Run a scenario by name or suite/name"
    )
    parser.add_argument("--run-all", action="store_true", help="Run every scenario")
    parser.add_argument(
        "--record-vt",
        action="store_true",
        help="Retain raw output bytes after renderer readiness (no timing/video evidence)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "koder-feature-scenarios",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = _load_manifest(args.manifest)
    errors = validate_manifest(manifest, strict_acceptance=args.strict_acceptance)
    if args.check or not (args.list or args.run or args.run_all):
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 1
        print("scenario manifest covers all runtime slash commands and required feature suites")
        if args.check and not (args.list or args.run or args.run_all):
            return 0
    if args.list:
        for ref in _scenario_refs(manifest):
            print(
                f"{ref.suite}/{ref.name} [{_validation_level(ref.payload)}]: "
                f"{ref.payload.get('purpose', '')}"
            )
    selected = select_scenarios(manifest, args.run, args.run_all)
    if args.run or args.run_all:
        if errors:
            print("manifest validation failed; refusing to run scenarios", file=sys.stderr)
            return 1
        if not selected:
            print("no scenarios selected", file=sys.stderr)
            return 1
        if shutil.which("tmux") is None:
            print("tmux is not available", file=sys.stderr)
            return 2
        all_ok = True
        for scenario in selected:
            print(f"RUN {scenario.suite}/{scenario.name}")
            recording_options = {"record_vt": True} if getattr(args, "record_vt", False) else {}
            all_ok = (
                run_scenario(
                    scenario,
                    output_dir=args.output_dir,
                    **recording_options,
                )
                and all_ok
            )
        return 0 if all_ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
