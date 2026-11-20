"""``koder web``: start the gateway, print the sign-in link, serve until interrupted."""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import os
import secrets
import signal
import socket
import sys
import webbrowser
from contextlib import suppress

DEFAULT_PORT = 7654


def add_web_arguments(subparsers) -> None:
    parser = subparsers.add_parser("web", help="Serve the browser client for this machine")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to listen on (default 127.0.0.1; anything else is reachable by others)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Port to listen on (default {DEFAULT_PORT}, or a free port when it is taken)",
    )
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser window")
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Extra host name this server answers to, such as a tunnel's (repeatable)",
    )
    parser.add_argument(
        "--idle-minutes",
        type=float,
        default=30.0,
        help="Stop a session's runtime after this long idle with no viewer (0 keeps it)",
    )


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    with suppress(ValueError):
        return ipaddress.ip_address(host).is_loopback
    return False


def _bind(host: str, port: int | None) -> socket.socket:
    """A listening socket on the requested port, or on a free one by default."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    candidates = [port] if port is not None else [DEFAULT_PORT, 0]
    error: OSError | None = None
    for candidate in candidates:
        listener = socket.socket(family, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((host, candidate))
            return listener
        except OSError as failure:
            listener.close()
            error = failure
    raise SystemExit(f"koder web: cannot listen on {host}:{port or DEFAULT_PORT}: {error}")


def _should_open(args: argparse.Namespace) -> bool:
    if args.no_open or os.environ.get("SSH_CONNECTION") or os.environ.get("KODER_WEB_NO_OPEN"):
        return False
    return sys.stdout.isatty()


async def handle_web_command(args: argparse.Namespace) -> int:
    from aiohttp import web

    from .server import create_app
    from .supervisor import Supervisor

    host = args.host
    listener = _bind(host, args.port)
    port = listener.getsockname()[1]
    token = os.environ.get("KODER_WEB_TOKEN") or secrets.token_urlsafe(24)
    supervisor = Supervisor(idle_seconds=max(0.0, args.idle_minutes) * 60)
    app = create_app(
        supervisor, token=token, cwd=os.getcwd(), host=host, allowed_hosts=args.allowed_host
    )
    runner = web.AppRunner(app, access_log=None, handle_signals=False)
    await runner.setup()
    await web.SockSite(runner, listener).start()

    shown = f"[{host}]" if ":" in host else host
    url = f"http://{shown}:{port}/?token={token}"
    print(f"Koder web is running at {url}")
    if not _is_loopback(host):
        print(
            "Warning: this address is reachable from other machines. Anyone with the link "
            "can run commands as you; share it only over a connection you trust."
        )
    print("Press Ctrl+C to stop.", flush=True)
    if _should_open(args):
        with suppress(Exception):
            webbrowser.open(url)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, stop.set)
            installed.append(signum)
        except (NotImplementedError, RuntimeError, ValueError):
            pass  # Windows: Ctrl+C arrives as KeyboardInterrupt instead.
    try:
        await stop.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        for signum in installed:
            loop.remove_signal_handler(signum)
        print("Stopping sessions…", flush=True)
        await runner.cleanup()
    return 0
