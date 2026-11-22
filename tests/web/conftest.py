"""Shared fixtures for the web worker and gateway tests."""

from __future__ import annotations

import threading

import pytest
import pytest_asyncio

_XDG_DIRS = {
    "XDG_CONFIG_HOME": ".config",
    "XDG_DATA_HOME": ".local/share",
    "XDG_STATE_HOME": ".local/state",
    "XDG_CACHE_HOME": ".cache",
}


@pytest.fixture(autouse=True)
def _isolated_user_home(tmp_path_factory, monkeypatch):
    """Keep ``~/.koder`` reads and writes inside a per-test directory."""
    home = tmp_path_factory.mktemp("web-home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for name, relative in _XDG_DIRS.items():
        path = home / relative
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(name, str(path))
    return home


@pytest.fixture
def fake_provider(tmp_path):
    """The scripted OpenAI-compatible provider on a loopback port."""
    from scripts import fake_openai_chat_server as fixture

    class Handler(fixture._Handler):
        response_text = "hello from the fixture"
        log_file = tmp_path / "provider.jsonl"
        scenario = "ux_script"
        stream_delay = 0.0

    server = fixture._ReusableHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


class StubPrompt:
    """What ``WebHost`` asks of its prompt, recorded instead of performed."""

    def __init__(self) -> None:
        self.inputs: list[str] = []
        self.ready = 0
        self.statuses = 0
        self.rpcs: list[dict] = []

    async def handle_rpc(self, message):
        self.rpcs.append(message)

    def remember_input(self, text):
        self.inputs.append(text)

    def announce_ready(self):
        self.ready += 1

    def publish_status(self):
        self.statuses += 1

    def usage_totals(self):
        return {}

    def usage_delta(self, before):
        return {}

    def stop_refreshing(self):
        pass

    async def retire_background(self):
        pass


@pytest.fixture
def stub_prompt():
    return StubPrompt()


API_TOKEN = "test-token"


@pytest_asyncio.fixture
async def api(tmp_path, _isolated_user_home):
    """A signed-in gateway client with an empty project and an empty ``~/.koder``."""
    from aiohttp.test_utils import TestClient, TestServer

    from koder_agent.config import reset_config_manager
    from koder_agent.web.server import create_app
    from koder_agent.web.supervisor import Supervisor

    reset_config_manager()  # The singleton remembers the previous test's home.
    project = tmp_path / "project"
    project.mkdir()
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><title>Koder</title>")
    app = create_app(
        Supervisor(log_dir=tmp_path / "logs"),
        token=API_TOKEN,
        cwd=str(project),
        static_dir=static,
    )
    headers = {"Authorization": f"Bearer {API_TOKEN}"}
    async with TestClient(TestServer(app), headers=headers) as client:
        client.project = project
        client.home = _isolated_user_home
        yield client
    reset_config_manager()
