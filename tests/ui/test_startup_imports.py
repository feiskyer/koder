import subprocess
import sys
from pathlib import Path


def test_cli_and_idle_next_editor_do_not_initialize_provider_sdks(
    tmp_path, python_child_environment
):
    root = Path(__file__).resolve().parents[2]
    script = r"""
import importlib.abc, sys
sys.path.insert(0, sys.argv[1])
blocked = {"agents", "openai", "litellm", "mcp"}
class NoSDK(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in blocked:
            raise AssertionError("early SDK import: " + fullname)
sys.meta_path.insert(0, NoSDK())
from koder_agent.cli import _build_cli_parser
from koder_agent.harness.cli.entrypoint import build_runtime_request
assert build_runtime_request(["--agent", "reviewer"]).first_arg is None
_build_cli_parser(None)
from koder_agent.core.interactive import InteractivePrompt
from koder_agent.core.queued_input import QueuedInputManager
from koder_agent.ui.host import TerminalHost
from koder_agent.ui.selection import resolve_renderer
prompt = InteractivePrompt({}, session_id="import-probe")
host = TerminalHost(prompt, session_id="import-probe",
                    selection=resolve_renderer(environ={}),
                    queue_manager=QueuedInputManager())
assert host._elicitation_handler is None
assert not prompt._voice_controller.is_busy
assert not (blocked & {name.split(".", 1)[0] for name in sys.modules})
print("real-editor-import-light")
"""
    result = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--no-config",
            "--no-env-file",
            "--offline",
            "--python",
            sys.executable,
            "python",
            "-c",
            script,
            str(root),
        ],
        cwd=tmp_path,
        env=python_child_environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "real-editor-import-light"
