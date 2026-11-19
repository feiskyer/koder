"""``koder sandbox serve``: an External Sandbox protocol server over one workspace."""

from __future__ import annotations

import asyncio
import os
import secrets
import signal
import sys
from contextlib import suppress
from pathlib import Path

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def add_sandbox_arguments(subparsers) -> None:
    sandbox = subparsers.add_parser("sandbox", help="Serve or inspect sandbox workspaces")
    actions = sandbox.add_subparsers(dest="sandbox_action")
    serve = actions.add_parser(
        "serve", help="Serve one workspace over External Sandbox protocol revision 1"
    )
    serve.add_argument("--backend", default="docker", help="Workspace backend (default: docker)")
    serve.add_argument("--listen", default="127.0.0.1:8688", help="Loopback host:port")
    serve.add_argument("--image", help="clientOptions.image for container and VM backends")
    serve.add_argument("--cwd", help="Project directory to copy into the workspace")
    serve.add_argument("--token-file", help="Write the bearer token to this new file (0600)")
    serve.add_argument(
        "--allow-unauthenticated-loopback",
        action="store_true",
        help="Accept loopback clients without a bearer token (original protocol clients)",
    )
    add_prepare_arguments(actions)


def add_prepare_arguments(actions) -> None:
    prepare = actions.add_parser(
        "prepare-quicksand", help="Prepare a digest-pinned Alpine image for the quicksand backend"
    )
    prepare.add_argument("--output", required=True, help="New directory for the prepared image")
    prepare.add_argument(
        "--packages", default="bash,python3,ca-certificates", help="Comma-separated Alpine packages"
    )


def _listen(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    host = host.strip("[]")
    if host not in _LOOPBACK or not port.isdigit() or not 0 <= int(port) <= 65535:
        raise ValueError("--listen must be a loopback host:port such as 127.0.0.1:8688")
    return host, int(port)


def _write_token(path: str, token: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(token + "\n")


async def handle_sandbox_command(args) -> int:
    from koder_agent.harness.sandbox.external_protocol.server import serve
    from koder_agent.harness.sandbox.external_protocol.workspace import ExternalWorkspace

    if getattr(args, "sandbox_action", None) == "prepare-quicksand":
        from koder_agent.harness.sandbox.quicksand_images import (
            ImagePreparationError,
            prepare_alpine_image,
        )

        packages = tuple(item.strip() for item in args.packages.split(",") if item.strip())
        try:
            manifest = await prepare_alpine_image(Path(args.output), packages=packages)
        except ImagePreparationError as error:
            print(f"Quicksand image preparation failed: {error}", file=sys.stderr)
            return 1
        print(
            f"Prepared Alpine {manifest['alpineRelease']} ({manifest['arch']}) at {args.output} "
            f"with {len(manifest['packages'])} packages; set clientOptions.preparedImage to it."
        )
        return 0
    if getattr(args, "sandbox_action", None) != "serve":
        print(
            "Usage: koder sandbox serve [--backend ID] [--listen 127.0.0.1:PORT]", file=sys.stderr
        )
        return 2
    try:
        listen_host, port = _listen(args.listen)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    token = None if args.allow_unauthenticated_loopback else secrets.token_urlsafe(32)
    if token is not None and args.token_file:
        try:
            _write_token(args.token_file, token)
        except OSError as error:
            print(f"cannot create the token file: {error.strerror}", file=sys.stderr)
            return 2
    origin = Path(args.cwd or os.getcwd()).resolve()
    host = await ExternalWorkspace.open(origin, backend=args.backend, image=args.image)
    runner = None
    try:
        _server, runner, site = await serve(host, listen_host=listen_host, port=port, token=token)
        bound = site._server.sockets[0].getsockname()[1]
        authority = f"[{listen_host}]" if ":" in listen_host else listen_host
        print(f"External Sandbox server: http://{authority}:{bound}", flush=True)
        print(f"backend: {args.backend}  workspace: {host.default_cwd} (copy of {origin})")
        if token is None:
            print("authentication: none (loopback clients without a token are accepted)")
        elif args.token_file:
            print(f"authentication: bearer token in {args.token_file}")
        else:
            print(f"authentication: Authorization: Bearer {token}")
        print(
            "Host files change only through an explicit export. Press Ctrl-C to stop.", flush=True
        )
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for number in (signal.SIGINT, signal.SIGTERM):
            with suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(number, stop.set)
        await stop.wait()
    finally:
        if runner is not None:
            await runner.cleanup()
        await host.aclose()
    return 0
