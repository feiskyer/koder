"""Pass explicit session variables without including their values in command text."""

from __future__ import annotations

import asyncio
import io
import shlex
import uuid
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agents.sandbox.session import SandboxSession
    from agents.sandbox.types import User

from koder_agent.utils.async_tasks import await_owned_task

from .sessions import SandboxSessionError

_CA_BUNDLE_VARIABLES = (
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "PIP_CERT",
    "NODE_EXTRA_CA_CERTS",
)


def forced_proxy_trust_environment(
    ca_bundle_path: str, *, curl_home: str | None = None
) -> dict[str, str]:
    """Point every supported client stack at the backend-installed proxy CA."""
    env = dict.fromkeys(_CA_BUNDLE_VARIABLES, ca_bundle_path)
    if curl_home is not None:
        env["CURL_HOME"] = curl_home
    return env


def build_forced_proxy_environment(
    proxy_url: str,
    ca_bundle_path: str | None = None,
    *,
    curl_home: str | None = None,
) -> dict[str, str]:
    """Return the one managed client environment for an authenticated proxy URL.

    Node 24.0+/22.21+ ``fetch`` (undici) ignores ``HTTPS_PROXY`` unless
    ``NODE_USE_ENV_PROXY=1``; an empty ``NO_PROXY`` leaves no bypass list.
    """
    env = {
        name: proxy_url
        for upper in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
        for name in (upper, upper.lower())
    }
    env.update({"NO_PROXY": "", "no_proxy": "", "NODE_USE_ENV_PROXY": "1"})
    if ca_bundle_path is not None:
        env.update(forced_proxy_trust_environment(ca_bundle_path, curl_home=curl_home))
    return env


async def cleanup_environment_file(
    session: SandboxSession, path: Path | None, *, user: User | None, backend=None
) -> None:
    """Remove a consumed or failed launch's private file without replacing its outcome."""
    if path is not None:
        from .backend_control import CommandEnvironmentBackend

        if isinstance(backend, CommandEnvironmentBackend):
            with suppress(Exception):
                await await_owned_task(
                    asyncio.create_task(backend.cleanup_command_environment(session, path))
                )
            return
        # The launcher normally removes this file before running the command.
        # A failed transport/start may leave it behind; its directory is also
        # excluded from snapshots and removed with the owned workspace.
        with suppress(Exception):
            await await_owned_task(
                asyncio.create_task(
                    session.exec("rm", "-f", "--", path, shell=False, user=user, timeout=5)
                )
            )


async def prepare_command_environment(
    session: SandboxSession,
    command: str,
    values: Mapping[str, str],
    *,
    user: User | None,
    directory: str | Path,
    setup_user: str | None = None,
    backend=None,
) -> tuple[str, Path | None]:
    """Stage current overrides and return a launcher that consumes the private file."""
    if not values:
        return command, None
    from .backend_control import CommandEnvironmentBackend

    if isinstance(backend, CommandEnvironmentBackend):
        return await backend.prepare_command_environment(session, command, values)
    directory = Path(directory)
    session.register_persist_workspace_skip_path(directory)
    setup = 'mkdir -p -- "$1" && chmod 0700 "$1"'
    if user is not None:
        setup += ' && chown -- "$2" "$1"'
    arguments = ["sh", "-c", setup, "koder-env", directory]
    if user is not None:
        arguments.append(user.name)
    result = await session.exec(*arguments, shell=False, timeout=10, user=setup_user)
    if not result.ok():
        raise SandboxSessionError("could not prepare the session environment directory")
    path = directory / f"{uuid.uuid4().hex}.sh"
    payload = (
        "\n".join(f"export {name}={shlex.quote(value)}" for name, value in sorted(values.items()))
        + "\n"
    )
    try:
        with io.BytesIO(payload.encode()) as stream:
            await await_owned_task(asyncio.create_task(session.write(path, stream, user=user)))
        mode = await session.exec("chmod", "0600", path, shell=False, user=user, timeout=5)
        if not mode.ok():
            raise SandboxSessionError("could not protect the session environment file")
    except BaseException:
        await cleanup_environment_file(session, path, user=user)
        raise
    quoted = shlex.quote(str(session.normalize_path(path)))
    return f". {quoted} && command -p rm -f -- {quoted} && {command}", path
