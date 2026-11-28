#!/usr/bin/env python3
"""Run feature scenarios against the Koder web client in a real browser.

The terminal scenarios in ``tests/e2e/tui_feature_scenarios.json`` describe
features as input and visible output. A scenario that needs nothing specific to
a terminal (no resizing, cursor keys or tmux panes) runs here unchanged: the
same workspace fixtures, synthetic provider, turns, expectations and
post-assertions, driven through ``koder web`` and Chrome instead of tmux.
``tests/e2e/web_feature_scenarios.json`` records which terminal scenarios do
not apply to a browser (with the reason) and adds scenarios for what only the
web has.

Run it with Playwright available and the system Chrome installed::

    uv run --no-project --with playwright==1.65.1 \
        python scripts/web_feature_scenarios.py --output-dir /tmp/koder-web-e2e

Each scenario gets its own HOME, repository, provider and gateway. Nothing
reads the real profile or a remote service.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import shutil
import signal
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import tmux_feature_scenarios as tui  # noqa: E402

TUI_MANIFEST = PROJECT_ROOT / "tests/e2e/tui_feature_scenarios.json"
WEB_MANIFEST = PROJECT_ROOT / "tests/e2e/web_feature_scenarios.json"
STARTUP_TIMEOUT = 120.0

# What a turn may contain and still mean the same thing in a browser.
PORTABLE_TURN_KEYS = {
    "send",
    "type",
    "keys",
    "wait",
    "timeout",
    "capture",
    "await_ready",
    "fixture_files",
    "assert_stable_for",
    "expect_all",
    "expect_any",
    "expect_not",
    "expect_regex",
    "expect_order",
    "expect_occurrences",
    "expect_tail_all",
    "expect_tail_window",
    "expect_session_dead",
    "join_wrapped_rows",
    "resize",
    # Web-only steps (used by scenarios in the web manifest).
    "click",
    "reload",
    "open_session",
    "goto",
    "start",
    "expect_url",
    "expect_page_all",
    "expect_page_not",
    "expect_selector",
    "expect_no_selector",
    "press",
    "fill",
    "attach_image",
}
PORTABLE_SCENARIO_KEYS = {
    "validation_level",
    "purpose",
    "acceptance_criteria",
    "acceptance_artifacts",
    "turns",
    "post_assertions",
    "env",
    "fake_openai",
    "cli_args",
    "prelaunch_files",
    "remain_on_exit",
    "viewport",
    "locale",
}
# Keys a browser user also has: answers to a request, submit, dismiss, stop.
ANSWER_KEYS = set("ynsa123456789")
KEY_NAMES = {
    "Enter": "Enter",
    "Escape": "Escape",
    "Tab": "Tab",
    "Up": "ArrowUp",
    "Down": "ArrowDown",
    "C-u": "C-u",
}
# Fixtures that verify terminal process ownership or need a second terminal.
SPECIAL_FIXTURES = (
    "approval_",
    "sandbox_",
    "responses_",
    "retry_",
)

CAPTURE_JS = """
() => {
  const flat = (element) => {
    const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
    const parts = [];
    while (walker.nextNode()) {
      const value = walker.currentNode.nodeValue.trim();
      if (value) parts.push(value);
    }
    return parts.join(" ");
  };
  // A caption row reads as one line ("Read sample.txt · 12 lines"), the way
  // it looks, not one line per element.
  const ROWS = ":scope > header, .explored li > button, .agent-head";
  const text = (element) => {
    if (!element) return "";
    if (element.dataset.raw !== undefined) return element.dataset.raw;
    if (element.classList.contains("user")) {
      // A message the person sent, written the way the terminal echoes it.
      const attached = element.dataset.steer !== undefined ? "[tool-result input] " : "";
      return `› ${attached}${element.querySelector("p").innerText}`;
    }
    const rows = [...element.querySelectorAll(ROWS)];
    if (!rows.length) return element.innerText;
    const copy = element.cloneNode(true);
    const copies = [...copy.querySelectorAll(ROWS)];
    element.parentNode.insertBefore(copy, element);
    copies.forEach((row, index) => {
      row.textContent = flat(rows[index]);
      row.style.display = "block";
    });
    const result = copy.innerText;
    copy.remove();
    return result;
  };
  // Blocks are grouped into turns; the transcript is read block by block.
  const blocks = [...document.querySelectorAll(".transcript .column > *")]
    .flatMap((node) => (node.classList.contains("turn") ? [...node.children] : [node]))
    .filter(
      (block) =>
        !block.classList.contains("activity") &&
        !block.classList.contains("continue-bar") &&
        !block.classList.contains("history-omitted"),
    );
  const dock = [...document.querySelectorAll(".dock .request, .dock .queue, .dock .toast, .dock .inline-error, .composer .completions")]
    .map(text);
  // The title is the model's summary of the conversation, not product output.
  const chrome = [
    ".composer .chip", ".composer .ring", ".topbar .crumb", ".composer .hint", ".statusbar", ".inspector",
    ".transcript .activity",
  ]
    .flatMap((selector) => [...document.querySelectorAll(selector)].map(text));
  const modeChip = document.querySelector(".composer .chip[data-mode]");
  if (modeChip && modeChip.dataset.mode) chrome.push(`${modeChip.dataset.mode} mode`);
  const main = document.querySelector(".main.session");
  return {
    blocks: blocks.map(text),
    users: blocks.map((block) => block.classList.contains("user")),
    dock,
    chrome,
    draft: document.querySelector(".composer textarea")?.value ?? "",
    ready: Boolean(document.querySelector(".composer textarea:not(:disabled)")),
    mode: main ? main.dataset.mode : "",
    url: location.pathname,
    page: document.body.innerText,
  };
}
"""

# The terminal draws some facts with glyphs the browser has other means for.
PROMPT_GLYPH = "›"
QUEUE_GLYPH = "↳ "  # A row of the queue preview: a message not yet delivered.
_GLYPHS = ("● ", "■ ", "✔ ", "✗ ")
_CHOICE = re.compile(r"^(?:› )?\d+\. (.+?)(?: \((?:[a-z0-9])(?: / esc)?\))?$")


def web_wording(expected: str) -> str:
    """The same statement as the browser words it.

    Only presentation is translated: a numbered answer with its key hint is
    that answer's label, a ``$``-prefixed preview is the command, a status
    glyph before a caption is dropped, and inline-code quotes are not drawn.
    """
    choice = _CHOICE.match(expected)
    if choice:
        expected = choice.group(1)
    elif expected.startswith("$ "):
        expected = expected[2:]
    elif expected[:2] in _GLYPHS and expected[2:].strip():
        expected = expected[2:]  # A bare glyph stays: it is the statement itself.
    return expected.replace("`", "")


def web_pattern(pattern: str) -> str:
    """A terminal pattern without the status glyphs it expects before captions."""
    for glyph in _GLYPHS:
        pattern = pattern.replace(glyph, "")
    return pattern


@dataclass
class Result:
    ref: str
    status: str  # passed | failed | skipped | excluded
    detail: str = ""
    seconds: float = 0.0
    turns: int = 0
    evidence: str = ""
    errors: list[str] = field(default_factory=list)


def scenario_key(ref: tui.ScenarioRef) -> str:
    return f"{ref.suite}/{ref.name}"


def unportable_reason(ref: tui.ScenarioRef) -> str | None:
    """Why a terminal scenario cannot be driven through a browser, if it cannot."""
    payload = ref.payload
    extra = sorted(set(payload) - PORTABLE_SCENARIO_KEYS)
    if extra:
        return f"terminal fixture: {', '.join(extra)}"
    fake = payload.get("fake_openai")
    if isinstance(fake, dict) and str(fake.get("scenario", "")).startswith(SPECIAL_FIXTURES):
        return f"terminal process fixture: {fake['scenario']}"
    for turn in payload.get("turns", []):
        extra = sorted(set(turn) - PORTABLE_TURN_KEYS)
        if extra:
            return f"terminal step: {', '.join(extra)}"
        for key in turn.get("keys", []):
            if key in KEY_NAMES or key in ANSWER_KEYS or key == "C-c":
                continue
            if len(key) > 3 and not key.startswith(("C-", "M-")) and key[0].islower():
                continue  # Literal text typed into a field, such as a passphrase.
            return f"terminal key: {key}"
    return None


def load_scenarios(args: argparse.Namespace) -> tuple[list[tui.ScenarioRef], dict[str, Any]]:
    manifest = tui._load_manifest(Path(args.manifest))
    overlay: dict[str, Any] = {"tui": {"excluded": {}, "overrides": {}}, "web": {}}
    overlay_path = Path(args.web_manifest)
    if overlay_path.exists():
        overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    refs = tui._scenario_refs(manifest)
    for name, payload in overlay.get("web", {}).items():
        refs.append(tui.ScenarioRef("web", name, payload))
    return refs, overlay


def apply_overrides(ref: tui.ScenarioRef, overlay: dict[str, Any]) -> tui.ScenarioRef:
    override = overlay.get("tui", {}).get("overrides", {}).get(scenario_key(ref))
    if not override:
        return ref
    payload = json.loads(json.dumps(ref.payload))
    for index, change in override.get("turns", {}).items():
        turn = payload["turns"][int(index)]
        for key, value in change.items():
            if key.endswith("-"):  # Remove these items from a list.
                turn[key[:-1]] = [item for item in turn.get(key[:-1], []) if item not in value]
            elif key.endswith("+"):  # Add these items to a list.
                turn[key[:-1]] = [*turn.get(key[:-1], []), *value]
            elif value is None:
                turn.pop(key, None)
            else:
                turn[key] = value
    for key in ("env", "cli_args", "post_assertions"):
        if key in override:
            payload[key] = override[key]
    return tui.ScenarioRef(ref.suite, ref.name, payload)


def runtime_prefix(runtime_python: str) -> Path:
    # Not resolved: a virtualenv's interpreter is a link out of the environment.
    return Path(runtime_python).absolute().parent.parent


def bind_runtime(ref: tui.ScenarioRef, runtime_python: str) -> tui.ScenarioRef:
    """Point the manifest's runtime placeholders at the runtime under test.

    The terminal runner is itself run by that runtime; this script runs under
    an interpreter that only has Playwright.
    """
    scripts = runtime_prefix(runtime_python) / "bin"
    bindings = [
        (
            "$RUNTIME_PYTHON_PATTERN",
            re.escape(str(scripts / "python")) + r"(?:3(?:\.\d+)?)?(?=\s|$)",
        ),
        ("$RUNTIME_PYTHON_RESOLVED", str(Path(runtime_python).resolve())),
        ("$RUNTIME_PYTHON", runtime_python),
        ("$RUNTIME_CLI", str(scripts / "koder")),
    ]

    def bind(value: Any) -> Any:
        if isinstance(value, str):
            for name, replacement in bindings:
                value = value.replace(name, replacement)
            return value
        if isinstance(value, list):
            return [bind(item) for item in value]
        if isinstance(value, dict):
            return {key: bind(item) for key, item in value.items()}
        return value

    return tui.ScenarioRef(ref.suite, ref.name, bind(ref.payload))


def runtime_environment(home: Path, runtime_python: str, token: str) -> dict[str, str]:
    dropped = re.compile(r"(?i)(_API_KEY$|_TOKEN$|^KODER_|^OPENAI_|^ANTHROPIC_|^GEMINI_|proxy$)")
    env = {key: value for key, value in os.environ.items() if not dropped.search(key)}
    prefix = runtime_prefix(runtime_python)
    # Child commands (`!uv run ...`, `koder ...`) must find the runtime under
    # test, not the Playwright environment this script runs in.
    own = str(Path(sys.prefix) / "bin")
    path = [entry for entry in env.get("PATH", "").split(os.pathsep) if entry and entry != own]
    env["PATH"] = os.pathsep.join([str(prefix / "bin"), *path])
    env.pop("VIRTUAL_ENV", None)
    if (prefix / "pyvenv.cfg").exists():
        env["VIRTUAL_ENV"] = str(prefix)
        env["UV_PROJECT_ENVIRONMENT"] = str(prefix)
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_DATA_HOME=str(home / ".local/share"),
        XDG_STATE_HOME=str(home / ".local/state"),
        XDG_CACHE_HOME=str(home / ".cache"),
        PYTHONPATH=str(PROJECT_ROOT),
        KODER_SCENARIO_SOURCE_ROOT=str(PROJECT_ROOT),
        KODER_MODEL="gpt-4.1",
        KODER_WEB_TOKEN=token,
        KODER_WEB_NO_OPEN="1",
        UV_PYTHON=runtime_python,
        UV_NO_SYNC="1",
        UV_NO_ENV_FILE="1",
        OPENAI_AGENTS_DISABLE_TRACING="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        NO_PROXY="*",
        no_proxy="*",
    )
    return env


def session_request(cli_args: list[str]) -> dict[str, Any]:
    """Launch options of the terminal scenario as a web session request."""
    request: dict[str, Any] = {}
    rest: list[str] = []
    index = 0
    while index < len(cli_args):
        argument = cli_args[index]
        if argument in {"--session", "-s"} and index + 1 < len(cli_args):
            request["id"] = cli_args[index + 1]
            index += 2
            continue
        rest.append(argument)
        index += 1
    # A browser has no tmux pane for teammates; they run in the session process.
    if "--teammate-mode" not in rest:
        rest = ["--teammate-mode", "in-process", *rest]
    request["args"] = rest
    return request


class Assertions:
    """A turn's expectations evaluated against what the page shows."""

    def __init__(self, turn: dict[str, Any], *, home: Path, repo: Path) -> None:
        def literal(key: str) -> list[str]:
            return tui._expected_strings(turn.get(key, []), home=home, repo=repo)

        def expand(key: str) -> list[str]:
            return [web_wording(item) for item in literal(key) if not item.startswith(QUEUE_GLYPH)]

        def queued(key: str) -> list[str]:
            return [
                item[len(QUEUE_GLYPH) :] for item in literal(key) if item.startswith(QUEUE_GLYPH)
            ]

        self.turn = turn
        self.all = expand("expect_all")
        self.any = expand("expect_any")
        self.regex = [web_pattern(pattern) for pattern in literal("expect_regex")]
        self.forbidden = expand("expect_not")
        # Statements about the queue are checked against the queue alone: a
        # delivered message legitimately appears in the transcript.
        self.queued, self.not_queued = queued("expect_all"), queued("expect_not")
        self.tail = expand("expect_tail_all")
        self.tail_window = int(turn.get("expect_tail_window", 6))
        self.order = expand("expect_order")
        self.occurrences = [
            (web_wording(tui._expand_scenario_text(text, home=home, repo=repo)), count)
            for text, count in turn.get("expect_occurrences", {}).items()
        ]

    def passes(
        self, capture: dict[str, Any], *, since: int, before_blocks: list[str] | None = None
    ) -> bool:
        turn = self.turn
        if turn.get("expect_session_dead"):
            return capture["mode"] == "closed"
        if "expect_url" in turn and not re.search(turn["expect_url"], capture["url"]):
            return False
        # Statements about the whole page: navigation, dialogs, settings.
        if any(item not in capture["page"] for item in turn.get("expect_page_all", [])):
            return False
        if any(item in capture["page"] for item in turn.get("expect_page_not", [])):
            return False
        present = capture["present"]
        if not all(present[selector] for selector in turn.get("expect_selector", [])):
            return False
        if any(present[selector] for selector in turn.get("expect_no_selector", [])):
            return False
        blocks, users = capture["blocks"], capture["users"]
        # An enabled composer is the browser's prompt; its draft follows it.
        ready = [f"{PROMPT_GLYPH} {capture['draft']}".rstrip()] if capture["ready"] else []
        extra = [*capture["dock"], *ready, *capture["chrome"]]
        # A turn that sends something is judged on what came after it; what
        # was typed is not evidence of what the product answered.
        scoped = bool(turn.get("send"))
        first = since if scoped else 0
        answered = [
            text for text, is_user in zip(blocks[first:], users[first:]) if not (scoped and is_user)
        ]
        semantic = "\n".join([*answered, *extra])
        everything = "\n".join([*blocks[first:], *extra, capture["draft"]])
        # Counts and order are statements about the whole conversation.
        history = "\n".join(
            [*(text for text, is_user in zip(blocks, users) if not is_user), *extra]
        )
        queue = "\n".join(capture["dock"])
        if any(item not in queue for item in self.queued) or any(
            item in queue for item in self.not_queued
        ):
            return False

        def holds(positive: str) -> bool:
            return (
                all(item in positive for item in self.all)
                and (not self.any or any(item in positive for item in self.any))
                and all(re.search(pattern, positive) for pattern in self.regex)
            )

        if not scoped:
            if not holds(everything):
                return False
        elif not holds(semantic):
            # Earlier output may be part of what the turn states, as it was on
            # the terminal's screen, but only once this submission has run.
            changed = (
                any(users[since:])
                or len(blocks) < since
                or (before_blocks is not None and blocks != before_blocks)
            )
            settled = changed and capture["mode"] in {
                "idle",
                "awaiting_input",
                "closed",
            }
            if not (settled and holds(history)):
                return False
        body = "\n".join([*answered, *capture["dock"]])
        lines = [line for line in body.splitlines() if line.strip()]
        tail = "\n".join([*lines[-self.tail_window :], *ready, *capture["chrome"]])
        return (
            all(item not in everything for item in self.forbidden)
            and all(item not in everything for item, count in self.occurrences if count == 0)
            and all(history.count(item) == count for item, count in self.occurrences if count > 0)
            and tui._ordered_literals_pass(history, self.order)
            and all(item in tail for item in self.tail)
        )


class Scenario:
    def __init__(self, ref: tui.ScenarioRef, browser: Any, args: argparse.Namespace) -> None:
        self.ref = ref
        self.browser = browser
        self.args = args
        self.name = scenario_key(ref).replace("/", "-")
        self.output = Path(args.output_dir) / self.name
        # Resolved: a HOME reached through a link is refused by path checks.
        # The name is the one scenario fixtures accept as an owned workspace.
        self.root = Path(tempfile.mkdtemp(prefix=f"koder-scenario-web-{ref.name[:16]}-")).resolve()
        self.token = secrets.token_urlsafe(18)
        self.gateway: asyncio.subprocess.Process | None = None
        self.fake: Any = None
        self.origin = ""
        self.session_id = ""
        self.page: Any = None
        self.context: Any = None
        self.console: list[str] = []

    async def start(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        self.home, self.repo = await asyncio.to_thread(tui._prepare_workspace, self.root)
        tui._write_prelaunch_files(self.ref, home=self.home, repo=self.repo)
        self.fake, url = await asyncio.to_thread(
            tui._start_fake_openai, self.ref, home=self.home, repo=self.repo
        )
        self.ref = bind_runtime(
            tui._bind_fake_provider_url(self.ref, url), self.args.runtime_python
        )
        payload = self.ref.payload
        env = runtime_environment(self.home, self.args.runtime_python, self.token)
        for key, value in payload.get("env", {}).items():
            env[key] = tui._expand_scenario_env_value(
                value, home=self.home, repo=self.repo, fake_openai_url=url
            )
        self.log = (self.output / "gateway.log").open("wb")
        entrypoint = runtime_prefix(self.args.runtime_python) / "bin" / "koder"
        launch = (
            [str(entrypoint)]
            if entrypoint.exists()
            else [self.args.runtime_python, "-m", "koder_agent.cli"]
        )
        self.gateway = await asyncio.create_subprocess_exec(
            *launch,
            "web",
            "--no-open",
            "--port",
            "0",
            "--idle-minutes",
            "0",
            cwd=str(self.repo),
            env=env,
            stdout=self.log,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while not self.origin:
            if self.gateway.returncode is not None or time.monotonic() > deadline:
                raise RuntimeError("the gateway did not start")
            found = re.search(
                r"running at (http://\S+?)/\?token=", (self.output / "gateway.log").read_text()
            )
            if found:
                self.origin = found.group(1)
            else:
                await asyncio.sleep(0.1)
        viewport = payload.get("viewport") or {"width": 1440, "height": 900}
        self.context = await self.browser.new_context(
            viewport=viewport, locale=payload.get("locale", "en-US")
        )
        self.page = await self.context.new_page()
        # A confirmation (deleting a session) is answered yes.
        self.page.on("dialog", lambda dialog: asyncio.ensure_future(dialog.accept()))
        self.page.on(
            "console",
            lambda message: message.type == "error" and self.console.append(message.text),
        )
        self.page.on("pageerror", lambda error: self.console.append(f"pageerror: {error}"))
        await self.page.goto(f"{self.origin}/?token={self.token}")
        created = await self.context.request.post(
            f"{self.origin}/api/sessions", data=session_request(payload.get("cli_args", []))
        )
        if not created.ok:
            raise RuntimeError(f"session not created: {await created.text()}")
        self.session_id = (await created.json())["id"]
        await self.open_session(self.session_id)

    async def open_session(self, session_id: str) -> None:
        await self.page.goto(f"{self.origin}/s/{session_id}")
        await self.page.wait_for_selector(".composer textarea", timeout=30000)
        await self.context.request.post(f"{self.origin}/api/sessions/{session_id}/warm", data={})
        await self.page.wait_for_selector(
            '.main.session[data-mode="idle"]', timeout=STARTUP_TIMEOUT * 1000
        )

    async def capture(self, turn: dict[str, Any] | None = None) -> dict[str, Any]:
        turn = turn or {}
        capture = await self.page.evaluate(CAPTURE_JS)
        selectors = [*turn.get("expect_selector", []), *turn.get("expect_no_selector", [])]
        capture["present"] = {
            selector: await self.page.locator(selector).count() > 0 for selector in selectors
        }
        return capture

    async def act(self, turn: dict[str, Any]) -> None:
        page = self.page
        if "fixture_files" in turn:
            tui._write_fixture_files(turn["fixture_files"], repo=self.repo)
        if isinstance(turn.get("resize"), dict):
            cols = int(turn["resize"].get("width", 120))
            rows = int(turn["resize"].get("height", 36))
            width = max(480, min(1920, cols * 10))
            height = max(480, min(1200, rows * 22))
            if width <= 1100:
                close_panel = page.locator(".side-head button[aria-label='Close the panel']")
                if await close_panel.count():
                    await close_panel.first.click()
            await page.set_viewport_size({"width": width, "height": height})
        if "open_session" in turn:
            await self.open_session(turn["open_session"])
        if "goto" in turn:
            await page.goto(f"{self.origin}{turn['goto']}")
        if "start" in turn:
            # A new session from the start page, as a person begins one.
            await page.locator(".sidebar .new-session").click()
            box = page.locator(".welcome textarea")
            await box.fill(turn["start"])
            await box.press("Enter")
            await page.wait_for_selector(".main.session", timeout=30000)
        if turn.get("reload"):
            await page.reload()
            await page.wait_for_selector(".composer textarea", timeout=30000)
        if "attach_image" in turn:
            await page.locator('.composer input[type="file"]').set_input_files(
                str(PROJECT_ROOT / turn["attach_image"])
            )
            await page.wait_for_selector(".composer .attachments img")
        if "fill" in turn:
            selector, value = turn["fill"]
            await page.locator(selector).first.fill(value)
        if turn.get("send"):
            text = tui._expand_scenario_text(turn["send"], home=self.home, repo=self.repo)
            answer = page.locator(".dock .request input")
            if await answer.count():
                # A question is open: what is typed next is its answer.
                await answer.fill(text)
                await answer.press("Enter")
            else:
                await page.locator(".composer textarea").fill(text)
                # The button sends exactly what is typed, whatever the menu suggests.
                await page.locator(".composer .btn-send").click()
        if turn.get("type"):
            await page.locator(".composer textarea").press_sequentially(turn["type"])
        for key in turn.get("keys", []):
            request = page.locator(".dock .request")
            waiting = await request.count() > 0
            if key == "C-c":
                await page.locator(".composer .btn-stop").click()
            elif key == "C-u":
                field = request.locator("input") if waiting else page.locator(".composer textarea")
                await field.fill("")
            elif key in KEY_NAMES or key in ANSWER_KEYS:
                name = KEY_NAMES.get(key, key)
                if waiting and await request.locator("input").count() and key == "Enter":
                    await request.locator("input").press("Enter")
                elif waiting:
                    await request.press(name)
                elif key in ANSWER_KEYS:
                    # No request is open yet: wait for it rather than typing a letter.
                    await request.wait_for(timeout=tui._turn_assertion_timeout(turn) * 1000)
                    await request.press(name)
                else:
                    await page.locator(".composer textarea").press(name)
            else:
                field = request.locator("input") if waiting else page.locator(".composer textarea")
                await field.fill(key)
            await asyncio.sleep(0.15)
        if "press" in turn:
            await page.keyboard.press(turn["press"])
        if "click" in turn:
            await page.locator(turn["click"]).first.click()
        if turn.get("wait"):
            await asyncio.sleep(float(turn["wait"]))

    async def run_turn(self, index: int, turn: dict[str, Any]) -> bool:
        before = await self.capture()
        since = len(before["blocks"])
        if "start" in turn or "goto" in turn or "open_session" in turn:
            since = 0  # The step itself changes which transcript is shown.
        await self.act(turn)
        check = Assertions(turn, home=self.home, repo=self.repo)
        timeout = tui._turn_assertion_timeout(turn) * self.args.timeout_scale
        stable_for = float(turn.get("assert_stable_for", 0))
        deadline = time.monotonic() + timeout
        stable_since: float | None = None
        capture = before
        passed = False
        while True:
            capture = await self.capture(turn)
            now = time.monotonic()
            if capture["url"] != before["url"]:
                since = 0  # The turn moved to another session's transcript.
            if check.passes(capture, since=since, before_blocks=before["blocks"]):
                stable_since = stable_since or now
                if now - stable_since >= stable_for:
                    passed = True
                    break
            else:
                stable_since = None
            if now >= deadline:
                break
            await asyncio.sleep(0.1 if stable_for else 0.25)
        text = "\n".join([*capture["blocks"], "--- dock ---", *capture["dock"], "--- chrome ---"])
        text += "\n" + "\n".join(capture["chrome"]) + f"\n--- mode: {capture['mode']} ---\n"
        (self.output / f"turn-{index}.txt").write_text(text, encoding="utf-8")
        if not passed:
            await self.page.screenshot(path=str(self.output / f"turn-{index}-failed.png"))
        return passed

    async def stop(self) -> None:
        if self.context is not None:
            try:
                await self.context.close()
            except Exception:
                pass
        if self.gateway is not None and self.gateway.returncode is None:
            self.gateway.send_signal(signal.SIGTERM)
            try:
                await asyncio.wait_for(self.gateway.wait(), 60)
            except asyncio.TimeoutError:
                os.killpg(self.gateway.pid, signal.SIGKILL)
                await self.gateway.wait()
        if getattr(self, "log", None) is not None:
            self.log.close()
        if self.fake is not None:
            await asyncio.to_thread(tui._stop_fake_openai, self.fake)
        logs = self.root / "home/.koder/web/logs"
        if logs.is_dir():
            shutil.copytree(logs, self.output / "worker-logs", dirs_exist_ok=True)
        if not self.args.keep:
            shutil.rmtree(self.root, ignore_errors=True)


async def run_scenario(ref: tui.ScenarioRef, browser: Any, args: argparse.Namespace) -> Result:
    started = time.monotonic()
    scenario = Scenario(ref, browser, args)
    result = Result(scenario_key(ref), "failed", evidence=str(scenario.output))
    try:
        await scenario.start()
        turns = scenario.ref.payload.get("turns", [])
        for index, turn in enumerate(turns):
            result.turns = index + 1
            if not await scenario.run_turn(index, turn):
                wanted = {key: turn[key] for key in turn if key.startswith("expect")}
                result.detail = f"turn {index} ({turn.get('send') or turn.get('keys') or ''!s:.60}): {wanted!s:.300}"
                break
        else:
            errors = await asyncio.to_thread(
                tui._run_post_assertions, scenario.ref, home=scenario.home, repo=scenario.repo
            )
            if errors:
                result.errors = [str(error) for error in errors]
                result.detail = f"post-assertion: {errors[0]!s:.300}"
            else:
                result.status = "passed"
        if scenario.console:
            result.errors.extend(f"console: {line:.200}" for line in scenario.console[:5])
    except Exception as error:
        result.detail = (
            f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"
        )
    finally:
        try:
            await scenario.stop()
        except Exception as error:
            result.errors.append(f"cleanup: {error}")
    result.seconds = round(time.monotonic() - started, 1)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", default=str(TUI_MANIFEST))
    parser.add_argument("--web-manifest", default=str(WEB_MANIFEST))
    parser.add_argument("--scenario", action="append", default=[], help="suite/name (repeatable)")
    parser.add_argument("--suite", action="append", default=[], help="Run one suite (repeatable)")
    parser.add_argument("--output-dir", default=None, help="Where evidence and the report are kept")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout-scale", type=float, default=1.0)
    parser.add_argument("--list", action="store_true", help="Classify scenarios and exit")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--keep", action="store_true", help="Keep each scenario's workspace")
    default_python = PROJECT_ROOT / ".venv/bin/python"
    parser.add_argument(
        "--runtime-python",
        default=str(default_python if default_python.exists() else sys.executable),
        help="Interpreter that has Koder's runtime dependencies",
    )
    return parser.parse_args()


async def amain() -> int:
    args = parse_args()
    refs, overlay = load_scenarios(args)
    excluded: dict[str, str] = overlay.get("tui", {}).get("excluded", {})
    selected, results = [], []
    for ref in refs:
        key = scenario_key(ref)
        if args.scenario and key not in args.scenario:
            continue
        if args.suite and ref.suite not in args.suite:
            continue
        reason = unportable_reason(ref)
        if reason:
            results.append(Result(key, "skipped", reason))
        elif key in excluded and key not in args.scenario:
            results.append(Result(key, "excluded", excluded[key]))
        else:
            selected.append(apply_overrides(ref, overlay))
    if args.list:
        for result in results:
            print(f"{result.status:9} {result.ref}  ({result.detail})")
        for ref in selected:
            print(f"{'run':9} {scenario_key(ref)}")
        print(f"run {len(selected)}, not applicable {len(results)}")
        return 0
    args.output_dir = args.output_dir or tempfile.mkdtemp(prefix="koder-web-e2e-")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel="chrome", headless=not args.headed)
        gate = asyncio.Semaphore(max(1, args.jobs))

        async def guarded(ref: tui.ScenarioRef) -> Result:
            async with gate:
                result = await run_scenario(ref, browser, args)
                mark = "PASS" if result.status == "passed" else "FAIL"
                print(f"{mark} {result.ref} ({result.seconds}s) {result.detail}", flush=True)
                return result

        results.extend(await asyncio.gather(*(guarded(ref) for ref in selected)))
        await browser.close()

    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    report = {
        "summary": counts,
        "results": [result.__dict__ for result in sorted(results, key=lambda item: item.ref)],
    }
    report_path = Path(args.output_dir) / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{counts} · report: {report_path}")
    return 1 if counts.get("failed") else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(amain()))
