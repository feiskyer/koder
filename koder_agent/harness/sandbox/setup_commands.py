"""Execute one approved SETUP command in its existing owned workspace."""

from __future__ import annotations

import shlex
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from koder_agent.core.security import SecurityGuard

from .backend_control import BackendControlError, PackageSetupBackend
from .command_environment import cleanup_environment_file, prepare_command_environment
from .config import BootstrapStep
from .control import ControlDeniedError
from .path_arguments import resolve_bound_argument

if TYPE_CHECKING:
    from .sdk_binding import ManagedSandbox


async def run_setup_command(
    runtime: ManagedSandbox, step: BootstrapStep, *, package_id: str | None = None
) -> int:
    """Return the observed exit code; the caller owns resealing and failure policy.

    The current SETUP plan controls networking. A step's ``network`` declaration
    does not install a separate per-command firewall or grant additional hosts.
    """
    if step.kind != "command":
        raise ValueError("SETUP command runner does not fetch artifacts")
    owner, workspace = runtime.control, runtime.workspace
    admission = owner.capture(setup=True)
    if step.network == "proxy" and owner.plan.network_path != "ForcedProxy":
        raise BackendControlError("SETUP proxy command requires the existing ForcedProxy plan")

    def recheck():
        if runtime.control is not owner or runtime.workspace is not workspace:
            raise ControlDeniedError("SETUP command workspace changed during preparation")
        owner.recheck(admission)

    session = await workspace.start()
    recheck()
    cwd = str(await runtime.package_path(package_id)) if package_id else runtime.cwd or "."
    recheck()
    workspace_root = str(session.state.manifest.root)
    package_root = cwd if package_id else workspace_root
    argv = tuple(resolve_bound_argument(value, package_root, workspace_root) for value in step.argv)
    command = shlex.join(argv)
    relative_dir = runtime.files.relative(cwd) if package_id else cwd
    reason = SecurityGuard.validate_command(command) or runtime._command_policy_violation(
        command, relative_dir, package_id=package_id
    )
    if reason:
        raise PermissionError(reason)
    await runtime._authorize("run_shell", {"command": command})
    recheck()
    async with owner.activity(command=True, timeout=step.timeout_seconds):
        environment_file = None
        try:
            recheck()
            if package_id is not None:
                await runtime.capability_packages.enable_setup_writes(package_id, recheck)
                recheck()
            values = await runtime.workload_environment()
            recheck()
            wrapped = f"cd -- {shlex.quote(cwd)} || exit $?\nexec {command}"
            backend = runtime.backend_control
            scope = (
                backend.package_setup_scope(session, Path(cwd))
                if package_id is not None and isinstance(backend, PackageSetupBackend)
                else nullcontext()
            )
            async with scope:
                wrapped, environment_file = await prepare_command_environment(
                    session,
                    wrapped,
                    values,
                    user=runtime.run_as,
                    directory=runtime._command_environment_directory,
                    backend=backend,
                )
                recheck()
                result = await session.exec(
                    wrapped,
                    shell=["sh", "-c"],
                    user=runtime.run_as,
                    timeout=step.timeout_seconds,
                )
                return result.exit_code
        finally:
            await cleanup_environment_file(
                session, environment_file, user=runtime.run_as, backend=runtime.backend_control
            )
