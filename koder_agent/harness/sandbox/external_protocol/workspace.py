"""One Koder version 1 workspace exposed to External Sandbox clients.

The project is copied into the backend's workspace; nothing writes back to the
host tree unless the user later runs an explicit export. Guest commands and
filesystem operations reach the workspace only through its stdio channel.
"""

from __future__ import annotations

import base64
import io
import re
import shlex
import shutil
import tarfile
import tempfile
import uuid
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

from .process import GuestCommand

_TOOLS = ("read_file", "write_file", "edit_file", "run_shell", "shell_output", "list_directory")
_MOUNT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def parse_mount_specs(
    mount_ro: list[str] | tuple[str, ...] = (),
    mount_rw: list[str] | tuple[str, ...] = (),
) -> list[dict]:
    """Parse and validate ``--mount-ro`` / ``--mount-rw`` ``name=host_path`` arguments."""
    from koder_agent.harness.sandbox.apple_container_control import validate_read_only_mounts

    seen_names: set[str] = {"workspace"}
    raw_pairs: dict[str, str] = {}
    entries: list[dict] = []
    for mode, specs in (("ro", mount_ro or ()), ("rw", mount_rw or ())):
        for spec in specs:
            if not isinstance(spec, str) or "=" not in spec:
                raise ValueError(f"mount specification must be name=host_path: {spec!r}")
            name, _, raw_path = spec.partition("=")
            if not _MOUNT_NAME.fullmatch(name) or name in {".", ".."}:
                raise ValueError(f"invalid mount name: {name!r}")
            if name in seen_names:
                raise ValueError(f"duplicate or reserved mount name: {name!r}")
            seen_names.add(name)
            host_path = Path(raw_path).expanduser()
            if not host_path.is_dir():
                raise ValueError(f"mount source directory does not exist: {raw_path!r}")
            guest_path = f"/mnt/{name}"
            raw_pairs[str(host_path)] = guest_path
            entries.append(
                {
                    "name": name,
                    "hostPath": str(host_path.resolve()),
                    "guestPath": guest_path,
                    "mode": mode,
                }
            )
    if raw_pairs:
        # Enforce Koder's sensitive-path, symlink, and overlap guards on all mount sources.
        validate_read_only_mounts(raw_pairs)
    return entries


def _pack_directory_tar(source: Path, *, max_bytes: int = 64 * 1024 * 1024) -> bytes:
    buf = io.BytesIO()
    total = 0
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for item in sorted(source.rglob("*")):
            if item.is_symlink():
                continue
            rel = item.relative_to(source)
            if item.is_file():
                size = item.stat().st_size
                total += size
                if total > max_bytes:
                    raise ValueError(f"mount copy {source} exceeds {max_bytes} bytes limit")
            archive.add(item, arcname=str(rel), recursive=False)
    return buf.getvalue()


class ExternalWorkspace:
    def __init__(self):
        self.runtime = None
        self.backend = ""
        self.root = self.default_cwd = ""
        self.architecture = self.home = ""
        self.mounts: list[dict] = []
        self._stack = AsyncExitStack()
        self._permissions = None
        self._export_approver = None
        self._state_dir: Path | None = None

    @property
    def backend_control(self):
        return self.runtime.backend_control

    @property
    def workspace(self):
        return self.runtime.workspace

    @classmethod
    async def open(
        cls,
        origin: Path,
        *,
        backend: str,
        image: str | None = None,
        preserve_source_path: bool = False,
        vault_unlock_fd: int | None = None,
        credential_approver=None,
        export_approver=None,
        mount_ro: list[str] | tuple[str, ...] = (),
        mount_rw: list[str] | tuple[str, ...] = (),
        unsafe_live_mount_rw: bool = False,
        enable_proxy_api: bool = False,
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

        extra_mounts = parse_mount_specs(mount_ro, mount_rw)
        if unsafe_live_mount_rw and any(m["mode"] == "rw" for m in extra_mounts):
            raise ValueError(
                "--unsafe-live-mount-rw is unsupported on copy-isolated Koder backends; "
                "use managed --mount-rw copies and explicit export"
            )

        host = cls()
        state = Path(tempfile.mkdtemp(prefix="koder-external-"))
        host._state_dir = state
        # Register temp dir cleanup FIRST so LIFO closes SQLite handles before rmtree.
        host._stack.callback(shutil.rmtree, state, ignore_errors=True)
        # The project's sandbox policy (network rules, vault:// bindings) applies.
        overrides: dict = {"enabled": True, "backend": backend, "version": 1}
        client_opts: dict = {}
        if image:
            client_opts["image"] = image
        if backend == "apple-container":
            native_ro = {m["hostPath"]: m["guestPath"] for m in extra_mounts if m["mode"] == "ro"}
            if native_ro:
                client_opts["readOnlyMounts"] = native_ro
        if client_opts:
            overrides["clientOptions"] = client_opts
        if enable_proxy_api:
            overrides["network"] = {
                "transport": "proxy_relay",
                "mode": "restricted",
                "rules": [],
            }
        try:
            # Never install PermissionMode.BYPASS or a global approve->True:
            # vault scopes need explicit operator confirmation and exports stay gated.
            permissions = PermissionService.default(
                workspace_root=origin,
                mode=PermissionMode.DEFAULT,
                store=PermissionStore(state / "permissions.json"),
            )
            host._permissions = permissions
            host._export_approver = export_approver
            controls = SandboxControlRuntime(audit_path=state / "audit.sqlite")
            host._stack.push_async_callback(controls.aclose)
            history = EnhancedSQLiteSession(
                "external-" + uuid.uuid4().hex[:12], db_path=state / "history.sqlite"
            )
            if hasattr(history, "close"):
                host._stack.callback(history.close)
            host.runtime = await ManagedSandbox.from_settings(
                origin=origin,
                history=history,
                control_runtime=controls,
                allowed_tools=[SimpleNamespace(name=name) for name in _TOOLS],
                data_root=state / "workspace",
                overrides=overrides,
            )
            host._stack.push_async_callback(host.runtime.aclose)
            plan = host.runtime.execution_plan
            if plan is not None and plan.config.credentials:
                from koder_agent.harness.auth.vault_commands import unlock_vault

                await unlock_vault(controls.vault, descriptor=vault_unlock_fd)
            if (
                preserve_source_path
                and not host.runtime.cwd
                and hasattr(host.runtime.backend_control, "set_preserved_alias_path")
            ):
                host.runtime.backend_control.set_preserved_alias_path(str(origin))
            # Scope credential_approver strictly to startup run_config(); fail closed if None.
            startup_token = set_tool_permission_context(permissions, approver=credential_approver)
            try:
                await host.runtime.run_config()
            finally:
                reset_tool_permission_context(startup_token)
            session = await host.runtime.workspace.start()
            host.backend = backend
            host.root = str(session.state.manifest.root)
            host.default_cwd = str(Path(host.root) / (host.runtime.cwd or ""))
            facts = await host.probe("uname -m; printf '%s\\n' \"$HOME\"; command -v bash")
            lines = facts.decode("utf-8", "replace").splitlines()
            if len(lines) < 3 or not lines[2].startswith("/"):
                raise RuntimeError("External Sandbox clients need /bin/bash and python3 in compute")
            host.architecture, host.home = lines[0], lines[1] or "/root"
            mount = {
                "name": "workspace",
                "hostPath": str(origin),
                "guestPath": host.default_cwd,
                "mode": "rw",
                # A private copy: host files change only through an explicit export.
                "copy": True,
            }
            if preserve_source_path and str(origin) != host.default_cwd:
                if getattr(host.backend_control, "preserved_alias_path", None) == str(origin):
                    mount["preservedPaths"] = [str(origin)]
                else:
                    from agents.sandbox.types import User

                    # Koder-owned setup: a same-path alias to the copy, never a host mount.
                    alias = shlex.join(
                        [
                            "/bin/sh",
                            "-c",
                            'mkdir -p "$(dirname "$1")" && ln -sfn "$2" "$1" && test -d "$1"',
                            "koder-alias",
                            str(origin),
                            host.default_cwd,
                        ]
                    )
                    result = await session.exec(
                        alias, shell=["sh", "-c"], user=User(name="root"), timeout=30
                    )
                    if result.exit_code:
                        detail = bytes(result.stderr or b"").decode("utf-8", "replace").strip()
                        raise RuntimeError(
                            f"cannot create the guest alias {origin} for the copy"
                            + (f": {detail[-200:]}" if detail else "")
                            + "; backends with an immutable root filesystem cannot hold it"
                        )
                    mount["preservedPaths"] = [str(origin)]
            mounts_list = [mount]
            # Materialize extra --mount-ro / --mount-rw entries into /mnt/<name>.
            if extra_mounts:
                from agents.sandbox.types import User

                for item in extra_mounts:
                    is_native_ro = backend == "apple-container" and item["mode"] == "ro"
                    if not is_native_ro:
                        payload = _pack_directory_tar(Path(item["hostPath"]))
                        b64 = base64.b64encode(payload).decode("ascii")
                        script = (
                            "import base64, io, os, subprocess, tarfile, sys\n"
                            "dst = sys.argv[1]\n"
                            "os.makedirs(dst, mode=0o755, exist_ok=True)\n"
                            "raw = base64.b64decode(sys.argv[2])\n"
                            "with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as tf:\n"
                            "    tf.extractall(dst, filter='data')\n"
                            "if sys.argv[3] == 'ro':\n"
                            "    subprocess.run(['chmod', '-R', 'a-w', dst], check=True)\n"
                        )
                        res = await session.exec(
                            "python3",
                            "-I",
                            "-c",
                            script,
                            item["guestPath"],
                            b64,
                            item["mode"],
                            shell=False,
                            user=User(name="root"),
                            timeout=60,
                        )
                        if res.exit_code != 0:
                            detail = bytes(res.stderr or b"").decode("utf-8", "replace").strip()
                            raise RuntimeError(
                                f"failed to materialize mount {item['name']}: {detail[-200:]}"
                            )
                    mounts_list.append(
                        {
                            "name": item["name"],
                            "hostPath": item["hostPath"],
                            "guestPath": item["guestPath"],
                            "mode": item["mode"],
                            "copy": not is_native_ro,
                        }
                    )
            host.mounts = mounts_list
        except BaseException:
            await host.aclose()
            raise
        return host

    async def launch(self, spec) -> GuestCommand:
        # Managed proxy variables and CA trust become guest defaults for this phase.
        environment = await self.runtime.workload_environment() if self.runtime else {}
        preserved = [
            key
            for key, value in environment.items()
            if isinstance(value, str) and value.startswith("koder-secret-v1.")
        ]
        if preserved and isinstance(spec, dict) and "preservedEnv" not in spec:
            spec = {**spec, "preservedEnv": preserved}
        return await GuestCommand.launch(
            self.backend_control, self.workspace, self.root, spec, env=environment
        )

    async def probe(self, script: str, *arguments: str) -> bytes:
        command = await self.launch(
            {
                "argv": ["/bin/sh", "-c", script, "koder-probe", *arguments],
                "cwd": self.root,
                "inheritDefaults": True,
            }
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

    async def export_paths(self, paths: list[str]):
        """Run an admin-authorized export with a request-scoped approver (never global)."""
        from koder_agent.tools.permission_context import (
            reset_tool_permission_context,
            set_tool_permission_context,
        )

        if self.runtime is None:
            raise RuntimeError("this server has no Koder workspace")
        approver = self._export_approver
        if approver is None:

            async def _allow_this_export(*_args, **_kwargs):
                return True

            approver = _allow_this_export
        if self._permissions is not None:
            ctx_token = set_tool_permission_context(self._permissions, approver=approver)
            try:
                return await self.runtime.export(paths)
            finally:
                reset_tool_permission_context(ctx_token)
        return await self.runtime.export(paths)

    async def aclose(self) -> None:
        await self._stack.aclose()
