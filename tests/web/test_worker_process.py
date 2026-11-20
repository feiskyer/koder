"""One real session worker process, driven over its protocol against the fixture provider."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
import pytest_asyncio

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Worker:
    def __init__(self, process):
        self.process = process
        self.events: list[dict] = []

    def send(self, message):
        self.process.stdin.write((json.dumps(message) + "\n").encode())

    async def until(self, predicate, *, timeout=60):
        """Read events until one matches; everything read stays in ``events``."""

        async def read():
            while True:
                line = await self.process.stdout.readline()
                if not line:
                    raise AssertionError(f"worker ended early: {self.events[-3:]}")
                event = json.loads(line)
                self.events.append(event)
                if predicate(event):
                    return event

        return await asyncio.wait_for(read(), timeout)

    async def idle_after_work(self, *, timeout=60):
        seen_work = False

        def settled(event):
            nonlocal seen_work
            if event["type"] == "mode" and event["mode"] != "idle":
                seen_work = True
            return seen_work and event["type"] == "mode" and event["mode"] == "idle"

        return await self.until(settled, timeout=timeout)

    def blocks(self, kind):
        return [
            event["block"]
            for event in self.events
            if event["type"] == "block" and event.get("block", {}).get("kind") == kind
        ]


@pytest_asyncio.fixture
async def worker(tmp_path, fake_provider, python_child_environment):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "sample.txt").write_text("".join(f"line {n}\n" for n in range(1, 13)))
    environment = dict(python_child_environment)
    for name in ("OPENAI_API_KEY", "KODER_PERMISSION_MODE", "KODER_REASONING_EFFORT"):
        environment.pop(name, None)
    environment.update(
        KODER_BASE_URL=fake_provider,
        KODER_API_KEY="synthetic",
        KODER_MODEL="openai/koder-fixture",
        KODER_SMALL_MODEL="openai/koder-fixture",
        KODER_CONTEXT_WINDOW="128000",
        KODER_NO_UPDATE_CHECK="1",
        PYTHON_DOTENV_DISABLED="1",
        NO_PROXY="*",
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "koder_agent.web.worker",
        "--session",
        "web-worker-test",
        cwd=str(repo),
        env=environment,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=32 * 1024 * 1024,
    )
    driver = Worker(process)
    driver.process_cwd = str(repo)
    try:
        yield driver
    finally:
        if process.returncode is None:
            driver.send({"type": "shutdown"})
            try:
                await asyncio.wait_for(process.wait(), 30)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()


@pytest.mark.asyncio
async def test_a_worker_runs_turns_commands_and_approvals_then_exits_cleanly(worker):
    ready = await worker.until(lambda event: event["type"] == "ready")
    assert ready["session_id"] == "web-worker-test" and ready["protocol"] == 1
    commands = await worker.until(lambda event: event["type"] == "commands")
    assert {"status", "model", "help"} <= {command["name"] for command in commands["commands"]}

    # A model turn with tool calls streams as blocks and ends with an account.
    worker.send({"type": "submit", "text": "Please read the file UX_READ"})
    await worker.idle_after_work()
    assert worker.blocks("user")[-1]["text"] == "Please read the file UX_READ"
    tools = {block["name"]: block for block in worker.blocks("tool")}
    assert {"read_file", "grep_search", "glob_search", "run_shell"} <= set(tools)
    assert tools["run_shell"]["status"] == "completed"
    assert any("UX_READ_FINAL" in block["text"] for block in worker.blocks("assistant"))
    finish = [e for e in worker.events if e["type"] == "turn" and e["op"] == "finish"][-1]
    assert finish["outcome"] == "complete" and finish["tools"] == 4

    # A slash command goes through the same handler as the terminal.
    worker.send({"type": "submit", "text": "/status"})
    await worker.idle_after_work()
    status = worker.blocks("output")[-1]
    assert "koder-fixture" in status["ansi"] and "web-worker-test" in status["ansi"]

    # A guarded edit asks first; the answer travels back as its single key.
    worker.send({"type": "submit", "text": "Please edit the file UX_EDIT"})
    request = await worker.until(lambda e: e["type"] == "request" and e["op"] == "open")
    assert request["kind"] == "approval" and request["prompt"]["tool_name"] == "edit_file"
    assert not (Path(worker.process_cwd) / "sample.txt").read_text().count("THREE")
    worker.send({"type": "respond", "id": request["id"], "value": "y"})
    await worker.idle_after_work()
    assert "line THREE (edited)" in (Path(worker.process_cwd) / "sample.txt").read_text()
    assert any(block["text"].startswith("Allowed once") for block in worker.blocks("notice"))

    completion = None
    worker.send({"type": "rpc", "id": "r1", "method": "complete", "params": {"text": "/sta"}})
    completion = await worker.until(lambda e: e["type"] == "result" and e["id"] == "r1")
    assert completion["ok"] and "status" in {item["text"] for item in completion["value"]}

    worker.send({"type": "shutdown"})
    exit_event = await worker.until(lambda event: event["type"] == "exit", timeout=30)
    assert exit_event["code"] == 0
    assert await asyncio.wait_for(worker.process.wait(), 30) == 0
