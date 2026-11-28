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
    import argparse

    sandbox = subparsers.add_parser("sandbox", help="Serve or inspect sandbox workspaces")
    actions = sandbox.add_subparsers(dest="sandbox_action")
    serve = actions.add_parser(
        "serve", help="Serve one workspace over External Sandbox protocol revision 1"
    )
    serve.add_argument("--backend", default="docker", help="Workspace backend (default: docker)")
    serve.add_argument(
        "--listen", "--port", dest="listen", default="127.0.0.1:8688", help="Loopback host:port"
    )
    serve.add_argument("--image", help="clientOptions.image for container and VM backends")
    serve.add_argument("--cwd", help="Project directory to copy into the workspace")
    serve.add_argument("--token-file", help="Write the bearer token to this new file (0600)")
    serve.add_argument("--token-fd", type=int, help="Write the bearer token to this descriptor")
    serve.add_argument(
        "--export-token-file",
        help="Write the separate admin export token to this new file (0600)",
    )
    serve.add_argument(
        "--export-token-fd",
        type=int,
        help="Write the separate admin export token to this descriptor",
    )
    serve.add_argument("--vault-unlock-fd", type=int, help="Vault passphrase descriptor")
    serve.add_argument(
        "--preserve-source-path",
        action="store_true",
        help="Also expose the copy at the host project's absolute path inside the guest",
    )
    serve.add_argument(
        "--allow-unauthenticated-loopback",
        action="store_true",
        help="Accept loopback clients without a bearer token (original protocol clients)",
    )
    serve.add_argument(
        "--enable-browser",
        action="store_true",
        help="Enable the optional browser terminal profile (GET /, /terminal.js, WS /exec/ws)",
    )
    serve.add_argument(
        "--enable-proxy-api",
        action="store_true",
        help="Enable the optional managed HTTP(S) proxy profile (GET /proxy, GET/PUT /proxy/api)",
    )
    serve.add_argument(
        "--mount-ro",
        action="append",
        default=[],
        help="Attach a validated read-only mount as name=host_path (repeatable)",
    )
    serve.add_argument(
        "--mount-rw",
        action="append",
        default=[],
        help="Attach a read-write mount as name=host_path (managed copy by default; repeatable)",
    )
    serve.add_argument(
        "--unsafe-live-mount-rw",
        action="store_true",
        help="Allow --mount-rw to bind host directories live instead of using managed copies",
    )
    actions.add_parser("status", help="Show which sandbox backends are available here")
    conformance = actions.add_parser(
        "conformance",
        help="Run the backend conformance suite (needs a Koder source checkout)",
        usage="koder sandbox conformance -- --backend ID [--profile NAME ...]",
    )
    conformance.add_argument("arguments", nargs=argparse.REMAINDER)
    for name, text in (
        ("changes", "List a served workspace's changes against its host export baseline"),
        ("export", "Write selected files of a served workspace back to the host project"),
    ):
        client = actions.add_parser(name, help=text)
        client.add_argument("--url", required=True, help="Server URL, e.g. http://127.0.0.1:8688")
        client.add_argument("--token-file", help="File holding the server's bearer token")
        if name == "export":
            client.add_argument(
                "--export-token-file",
                help="File holding the server's separate export token",
            )
            client.add_argument("paths", nargs="+", help="Workspace-relative paths")
    add_prepare_arguments(actions)


def add_prepare_arguments(actions) -> None:
    prepare = actions.add_parser(
        "prepare-quicksand", help="Prepare a digest-pinned image for the quicksand backend"
    )
    prepare.add_argument("--output", required=True, help="New directory for the prepared image")
    prepare.add_argument("--image", choices=("alpine", "ubuntu"), default="alpine")
    prepare.add_argument("--packages", help="Comma-separated packages (default: the design set)")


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
            describe_prepared,
            prepare_quicksand_image,
        )

        packages = [item.strip() for item in (args.packages or "").split(",") if item.strip()]
        try:
            manifest = await prepare_quicksand_image(
                Path(args.output), image=args.image, packages=packages or None
            )
        except ImagePreparationError as error:
            print(f"Quicksand image preparation failed: {error}", file=sys.stderr)
            return 1
        print(describe_prepared(manifest, args.output))
        return 0
    action = getattr(args, "sandbox_action", None)
    if action == "status":
        return _status()
    if action == "conformance":
        return _conformance(args.arguments)
    if action in {"changes", "export"}:
        return await _client(args)
    if action != "serve":
        print(
            "Usage: koder sandbox <serve|status|conformance|changes|export|prepare-quicksand>",
            file=sys.stderr,
        )
        return 2
    try:
        listen_host, port = _listen(args.listen)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    token = None if args.allow_unauthenticated_loopback else secrets.token_urlsafe(32)
    export_token = None if args.allow_unauthenticated_loopback else secrets.token_urlsafe(32)
    try:
        if token is not None and args.token_file:
            _write_token(args.token_file, token)
        if token is not None and args.token_fd is not None:
            with os.fdopen(args.token_fd, "w", encoding="utf-8") as stream:
                stream.write(token + "\n")
        if export_token is not None and getattr(args, "export_token_file", None):
            _write_token(args.export_token_file, export_token)
        if export_token is not None and getattr(args, "export_token_fd", None) is not None:
            with os.fdopen(args.export_token_fd, "w", encoding="utf-8") as stream:
                stream.write(export_token + "\n")
    except OSError as error:
        print(f"cannot deliver the bearer token: {error.strerror}", file=sys.stderr)
        return 2
    origin = Path(args.cwd or os.getcwd()).resolve()

    credential_approver = None
    if sys.stdin.isatty() and sys.stderr.isatty():

        async def _tty_credential_approver(tool_name, tool_args, reason=None, **_kw):
            summary = reason or f"{tool_name} {tool_args}"
            print(
                f"Approve sandbox startup permission ({summary})? [y/N]: ",
                end="",
                file=sys.stderr,
                flush=True,
            )
            answer = await asyncio.to_thread(sys.stdin.readline)
            return answer.strip().lower() in {"y", "yes"}

        credential_approver = _tty_credential_approver

    host = await ExternalWorkspace.open(
        origin,
        backend=args.backend,
        image=args.image,
        preserve_source_path=args.preserve_source_path,
        vault_unlock_fd=args.vault_unlock_fd,
        credential_approver=credential_approver,
        mount_ro=getattr(args, "mount_ro", ()) or (),
        mount_rw=getattr(args, "mount_rw", ()) or (),
        unsafe_live_mount_rw=bool(getattr(args, "unsafe_live_mount_rw", False)),
        enable_proxy_api=bool(getattr(args, "enable_proxy_api", False)),
    )
    runner = None
    try:
        server, runner, site = await serve(
            host,
            listen_host=listen_host,
            port=port,
            token=token,
            export_token=export_token,
            enable_browser=bool(getattr(args, "enable_browser", False)),
            enable_proxy_api=bool(getattr(args, "enable_proxy_api", False)),
        )
        bound = site._server.sockets[0].getsockname()[1]
        authority = f"[{listen_host}]" if ":" in listen_host else listen_host
        base_url = f"http://{authority}:{bound}"
        print(f"External Sandbox server: {base_url}", flush=True)
        print(f"backend: {args.backend}  workspace: {host.default_cwd} (copy of {origin})")
        if token is None:
            print("authentication: none (loopback clients without a token are accepted)")
        elif args.token_file or args.token_fd is not None:
            where = args.token_file or f"descriptor {args.token_fd}"
            print(f"authentication: bearer token in {where}")
        else:
            print(f"authentication: Authorization: Bearer {token}")
        if export_token is None:
            print("export: disabled (--allow-unauthenticated-loopback disables /koder/export)")
        elif (
            getattr(args, "export_token_file", None)
            or getattr(args, "export_token_fd", None) is not None
        ):
            where = args.export_token_file or f"descriptor {args.export_token_fd}"
            print(f"export: separate admin token in {where}")
        else:
            print(f"export: X-Koder-Export-Token: {export_token}")
        if server.enable_browser:
            print(f"browser profile: {base_url}/ (loopback page embeds terminal-token)")
        if server.enable_proxy_api:
            print(f"proxy profile: {base_url}/proxy (X-Proxy-Token: {server.proxy_token})")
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


def _status() -> int:
    from koder_agent.harness.sandbox.registry import BACKEND_IDS, get_backend_status

    for backend_id in BACKEND_IDS:
        status = get_backend_status(backend_id)
        state = "available" if status.available else "unavailable"
        detail = status.setup_hint or status.reason
        print(f"{backend_id:16} {state:12} {status.validation_tier:28} {detail}")
    return 0


def _conformance(arguments) -> int:
    import subprocess

    script = Path(__file__).resolve().parents[3] / "scripts" / "sandbox_conformance.py"
    if not script.is_file():
        print(
            "The conformance suite runs from a Koder source checkout: "
            "python3 scripts/sandbox_conformance.py --backend ID ...",
            file=sys.stderr,
        )
        return 2
    arguments = list(arguments)
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    return subprocess.run([sys.executable, str(script), *arguments], check=False).returncode


async def _client(args) -> int:
    import json
    from urllib.parse import urlsplit

    import httpx

    parts = urlsplit(args.url)
    if parts.scheme != "http" or parts.hostname not in _LOOPBACK or parts.path not in {"", "/"}:
        print("--url must be the server's loopback http:// origin", file=sys.stderr)
        return 2
    headers = {}
    if args.sandbox_action == "export":
        token_path = getattr(args, "export_token_file", None) or args.token_file
        if token_path:
            headers["X-Koder-Export-Token"] = Path(token_path).read_text().strip()
    elif args.token_file:
        headers["Authorization"] = "Bearer " + Path(args.token_file).read_text().strip()
    async with httpx.AsyncClient(trust_env=False, timeout=300) as client:
        if args.sandbox_action == "changes":
            response = await client.get(args.url.rstrip("/") + "/koder/changes", headers=headers)
        else:
            response = await client.post(
                args.url.rstrip("/") + "/koder/export",
                headers={**headers, "Content-Type": "application/json"},
                content=json.dumps({"paths": args.paths}),
            )
    data = response.json()
    if response.status_code != 200:
        print(data.get("error", f"HTTP {response.status_code}"), file=sys.stderr)
        return 1
    if args.sandbox_action == "changes":
        print(data["summary"])
    else:
        print("Exported to the host project:\n" + "\n".join(data["exported"]))
    return 0
