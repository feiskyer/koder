"""One Koder version 1 workspace exposed to External Sandbox clients.

The project is copied into the backend's workspace; nothing writes back to the
host tree unless the user later runs an explicit export. Guest commands and
filesystem operations reach the workspace only through its stdio channel.
"""

from __future__ import annotations

import shlex
import tempfile
import uuid
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

from .process import GuestCommand

_TOOLS = ("read_file", "write_file", "edit_file", "run_shell", "shell_output", "list_directory")


class ExternalWorkspace:
    def __init__(self):
        self.runtime = None
        self.backend = ""
        self.root = self.default_cwd = ""
        self.architecture = self.home = ""
        self._stack = AsyncExitStack()

    @property
    def backend_control(self):
        return self.runtime.backend_control

    @property
    def workspace(self):
        return self.runtime.workspace

    @classmethod
    async def open(
        cls, origin: Path, *, backend: str, image: str | None = None
    ) -> ExternalWorkspace:
        from koder_agent.core.session import EnhancedSQLiteSession
        from koder_agent.harness.permissions.modes import PermissionMode
        from koder_agent.harness.permissions.persistence import PermissionStore
        from koder_agent.harness.permissions.service import PermissionService
        from koder_agent.harness.sandbox.control import SandboxControlRuntime
        from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
        from koder_agent.tools.permission_context import (
            reset_tool_permission_context,
            set_tool_permission_context,
        )

        host = cls()
        state = Path(tempfile.mkdtemp(prefix="koder-external-"))
        overrides = {
            "enabled": True,
            "backend": backend,
            "version": 1,
            "network": {"mode": "disabled"},
        }
        if image:
            overrides["clientOptions"] = {"image": image}
        try:
            # Starting the server is the user's explicit approval to initialize it.
            permissions = PermissionService.default(
                workspace_root=origin,
                mode=PermissionMode.BYPASS,
                store=PermissionStore(state / "permissions.json"),
            )

            async def approve(*_args, **_kwargs):
                return True

            token = set_tool_permission_context(permissions, approver=approve)
            host._stack.callback(reset_tool_permission_context, token)
            controls = SandboxControlRuntime(audit_path=state / "audit.sqlite")
            host._stack.push_async_callback(controls.aclose)
            history = EnhancedSQLiteSession(
                "external-" + uuid.uuid4().hex[:12], db_path=state / "history.sqlite"
            )
            host.runtime = await ManagedSandbox.from_settings(
                origin=origin,
                history=history,
                control_runtime=controls,
                allowed_tools=[SimpleNamespace(name=name) for name in _TOOLS],
                data_root=state / "workspace",
                overrides=overrides,
            )
            host._stack.push_async_callback(host.runtime.aclose)
            await host.runtime.run_config()
            session = await host.runtime.workspace.start()
            host.backend = backend
            host.root = str(session.state.manifest.root)
            host.default_cwd = str(Path(host.root) / (host.runtime.cwd or ""))
            facts = await host.probe("uname -m; printf '%s\\n' \"$HOME\"; command -v bash")
            lines = facts.decode("utf-8", "replace").splitlines()
            if len(lines) < 3 or not lines[2].startswith("/"):
                raise RuntimeError("External Sandbox clients need /bin/bash and python3 in compute")
            host.architecture, host.home = lines[0], lines[1] or "/root"
        except BaseException:
            await host.aclose()
            raise
        return host

    async def launch(self, spec) -> GuestCommand:
        return await GuestCommand.launch(self.backend_control, self.workspace, self.root, spec)

    async def probe(self, script: str) -> bytes:
        command = await self.launch(
            {"argv": ["/bin/sh", "-c", script], "cwd": self.root, "inheritDefaults": True}
        )
        output = bytearray()
        try:
            while True:
                kind, value = await command.events.get()
                if kind == "stdout":
                    output += value
                elif kind == "exit":
                    if value.get("exitCode") != 0:
                        raise RuntimeError(f"workspace probe failed: {shlex.quote(script)}")
                    return bytes(output)
        finally:
            await command.aclose()

    async def aclose(self) -> None:
        await self._stack.aclose()
