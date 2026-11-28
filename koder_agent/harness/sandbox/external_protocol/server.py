"""External Sandbox revision 1 core profile over one Koder workspace (aiohttp).

Every request needs exactly one loopback ``Host``; browser requests (any
``Origin`` or Fetch Metadata) are refused because the browser profile is not
served. Unless explicitly disabled, every request also needs the server's
bearer token. Losing a client connection cancels its command's process group.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import re
import time
import uuid
from contextlib import suppress

from aiohttp import WSMsgType, web

from .codex import CodexSession
from .process import GuestStartError
from .validation import InvalidRequestError, canonical_base64, exec_request, integral

MAX_BODY = 262144
MAX_COMMANDS = 32
_SAFE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
_HOST = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(:([1-9][0-9]{0,4}))?\Z")
_STREAM_FIELDS = {
    "stdin": {"type", "id", "data"},
    "stdin_eof": {"type"},
    "cancel": {"type"},
}


def reply(data, status: int = 200, headers=None) -> web.Response:
    return web.Response(
        text=json.dumps(data, ensure_ascii=False),
        status=status,
        content_type="application/json",
        headers={**_SAFE, **(headers or {})},
    )


def terminal(status, terminated: bool) -> tuple[int | None, int | None]:
    """A timeout or output cap terminates the group, even if it was already exiting."""
    if terminated:
        return None, status.get("signal") or 9
    return status.get("exitCode"), status.get("signal")


def _reject_constant(value):
    raise ValueError(f"{value} is not valid JSON")


_BROWSER_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}
_TERMINAL_JS = (
    "(() => {\n"
    "  const meta = document.querySelector('meta[name=\"terminal-token\"]');\n"
    "  const token = meta ? meta.content : '';\n"
    "  window.KODER_TERMINAL_TOKEN = token;\n"
    "  const out = document.getElementById('output');\n"
    "  const form = document.getElementById('cmd-form');\n"
    "  const input = document.getElementById('cmd-input');\n"
    "  if (!out || !form || !input || !token) return;\n"
    "  const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';\n"
    "  const append = (text) => { out.textContent += text; out.scrollTop = out.scrollHeight; };\n"
    "  form.addEventListener('submit', (ev) => {\n"
    "    ev.preventDefault();\n"
    "    const cmd = input.value.trim();\n"
    "    if (!cmd) return;\n"
    "    input.value = '';\n"
    "    append('$ ' + cmd + '\\n');\n"
    "    const ws = new WebSocket(wsProto + '//' + location.host + '/exec/ws',\n"
    "      ['sandbox-terminal', 'sandbox-token.' + token]);\n"
    "    ws.onopen = () => ws.send(JSON.stringify({type: 'start', command: ['/bin/sh', '-c', cmd]}));\n"
    "    ws.onmessage = (e) => {\n"
    "      try {\n"
    "        const msg = JSON.parse(e.data);\n"
    "        if (msg.type === 'stdout' || msg.type === 'stderr') append(atob(msg.data || ''));\n"
    "        else if (msg.type === 'exit') append('[exit ' + msg.exitCode + ']\\n');\n"
    "        else if (msg.type === 'error') append('[error ' + msg.error + ']\\n');\n"
    "      } catch (_) {}\n"
    "    };\n"
    "  });\n"
    "})();\n"
)


class ExternalSandboxServer:
    def __init__(
        self,
        host,
        *,
        token: str | None,
        export_token: str | None = None,
        max_commands: int = MAX_COMMANDS,
        enable_browser: bool = False,
        enable_proxy_api: bool = False,
        initial_proxy_policy: dict | None = None,
        host_env: dict[str, str] | None = None,
    ):
        import secrets

        if (
            token is not None
            and export_token is not None
            and hmac.compare_digest(token.encode(), export_token.encode())
        ):
            raise ValueError("export_token must be distinct from the execution bearer token")
        self.host, self.token, self.export_token, self.max_commands = (
            host,
            token,
            export_token,
            max_commands,
        )
        self.enable_browser = bool(enable_browser)
        self.terminal_token = secrets.token_urlsafe(32) if self.enable_browser else None
        self.enable_proxy_api = bool(enable_proxy_api)
        self.proxy_token = secrets.token_urlsafe(32) if self.enable_proxy_api else None
        self._host_env = host_env
        self._proxy_policy: dict = initial_proxy_policy or {"allow": []}
        self._proxy_credentials: list[dict] = []
        self._proxy_guest_env: dict[str, str] = dict(self._proxy_policy.get("guestEnv") or {})
        self.active = 0
        self._cleanups: set[asyncio.Task] = set()

    # --- shared ------------------------------------------------------------

    async def launch(self, spec):
        if self.active >= self.max_commands:
            raise OverflowError("concurrency exhausted")
        self.active += 1
        try:
            return await self.host.launch(spec)
        except BaseException:
            self.active -= 1
            raise

    def forget(self, command) -> None:
        """Account for a finished command at once, before any await can be cancelled."""
        if not getattr(command, "released", False):
            command.released = True
            self.active -= 1

    async def release(self, command) -> None:
        self.forget(command)
        await command.aclose()

    def dispose(self, command, *tasks) -> None:
        """Kill and close in an owned task that a cancelled handler cannot abort."""
        self.forget(command)

        async def cleanup():
            await command.signal(9)
            for task in tasks:
                if task is not None:
                    with suppress(TimeoutError, Exception):
                        await asyncio.wait_for(asyncio.shield(task), 5)
                    task.cancel()
            await command.aclose()

        task = asyncio.create_task(cleanup(), name="external-cleanup")
        self._cleanups.add(task)
        task.add_done_callback(self._cleanups.discard)

    def app(self) -> web.Application:
        app = web.Application(middlewares=[self._access], client_max_size=MAX_BODY + 1)
        if self.enable_browser:
            app.router.add_get("/", self.browser_page)
            app.router.add_get("/terminal.js", self.terminal_js)
        if self.enable_proxy_api:
            app.router.add_get("/proxy", self.proxy_page)
            app.router.add_get("/proxy/api", self.proxy_api_get)
            app.router.add_put("/proxy/api", self.proxy_api_put)
        app.router.add_get("/health", self.health)
        app.router.add_get("/mounts", self.mounts)
        app.router.add_post("/exec", self.exec_http)
        app.router.add_get("/exec/ws", self.exec_ws)
        app.router.add_get("/codex", self.codex)
        # Koder extensions: review the private copy and export to the host explicitly.
        app.router.add_get("/koder/changes", self.changes)
        app.router.add_post("/koder/export", self.export)
        return app

    @web.middleware
    async def _access(self, request, handler):
        hosts = request.headers.getall("Host", [])
        if (
            len(hosts) != 1
            or not _HOST.match(hosts[0])
            or ((port := _HOST.match(hosts[0]).group(3)) is not None and int(port) > 65535)
        ):
            return reply({"error": "a single loopback Host is required"}, 403)
        expected_origin = f"http://{hosts[0]}"
        origin = request.headers.get("Origin")
        fetch_site = request.headers.get("Sec-Fetch-Site")
        path = request.path

        # Browser page & JS routes (only when --enable-browser)
        if self.enable_browser and path in {"/", "/terminal.js"}:
            if origin is not None and origin != expected_origin:
                return reply({"error": "cross-origin access is forbidden"}, 403)
            if fetch_site is not None and fetch_site not in {"same-origin", "none"}:
                return reply({"error": "cross-site access is forbidden"}, 403)
        # Proxy UI & API routes (only when --enable-proxy-api)
        elif self.enable_proxy_api and path == "/proxy":
            if origin is not None and origin != expected_origin:
                return reply({"error": "cross-origin access is forbidden"}, 403)
            if fetch_site is not None and fetch_site not in {"same-origin", "none"}:
                return reply({"error": "cross-site access is forbidden"}, 403)
        elif self.enable_proxy_api and path == "/proxy/api":
            if origin is not None and origin != expected_origin:
                return reply({"error": "cross-origin proxy API access is forbidden"}, 403)
            supplied_proxy = request.headers.get("X-Proxy-Token", "").encode()
            if not self.proxy_token or not hmac.compare_digest(
                supplied_proxy, self.proxy_token.encode()
            ):
                return reply({"error": "a valid X-Proxy-Token is required"}, 403)
        # Browser mode on WS /exec/ws
        elif path == "/exec/ws" and (origin is not None or fetch_site is not None):
            if not self.enable_browser or not self.terminal_token:
                return reply({"error": "browser access is not enabled on this server"}, 403)
            if origin != expected_origin:
                return reply({"error": "same-origin Origin header is required"}, 403)
            if fetch_site is not None and fetch_site != "same-origin":
                return reply({"error": "same-origin Sec-Fetch-Site is required"}, 403)
            raw_protos = [
                p.strip()
                for header in request.headers.getall("Sec-WebSocket-Protocol", [])
                for p in header.split(",")
                if p.strip()
            ]
            expected_tok_proto = f"sandbox-token.{self.terminal_token}"
            if (
                len(raw_protos) != 2
                or "sandbox-terminal" not in raw_protos
                or not any(
                    hmac.compare_digest(p.encode(), expected_tok_proto.encode()) for p in raw_protos
                )
            ):
                return reply({"error": "valid browser WebSocket subprotocols are required"}, 403)
        else:
            if origin is not None or fetch_site is not None:
                return reply({"error": "browser access is not enabled on this server"}, 403)
            if path == "/koder/export":
                if self.export_token is None:
                    return reply(
                        {"error": "export requires a separate export token on this server"}, 403
                    )
                supplied_header = request.headers.get("X-Koder-Export-Token", "").encode()
                supplied_bearer = request.headers.get("Authorization", "").encode()
                expected_raw = self.export_token.encode()
                expected_bearer = f"Bearer {self.export_token}".encode()
                if not (
                    hmac.compare_digest(supplied_header, expected_raw)
                    or hmac.compare_digest(supplied_bearer, expected_bearer)
                ):
                    return reply({"error": "a valid export token is required"}, 403)
            elif self.token is not None:
                supplied = request.headers.get("Authorization", "").encode()
                if not hmac.compare_digest(supplied, f"Bearer {self.token}".encode()):
                    return reply({"error": "a valid bearer token is required"}, 403)
        try:
            return await handler(request)
        except web.HTTPException as error:
            headers = {"Allow": error.headers["Allow"]} if "Allow" in error.headers else {}
            return reply({"error": error.reason or "request failed"}, error.status, headers)

    # --- optional browser & proxy profiles -----------------------------------

    async def browser_page(self, request):
        html = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<meta name='terminal-token' content='{self.terminal_token}'>"
            "<title>Koder Sandbox Terminal</title></head>"
            "<body><pre id='output'></pre>"
            "<form id='cmd-form'><input id='cmd-input' type='text' autocomplete='off'>"
            "<button type='submit'>Run</button></form>"
            "<script src='/terminal.js'></script></body></html>"
        )
        return web.Response(
            text=html,
            content_type="text/html",
            headers=_BROWSER_SECURITY_HEADERS,
        )

    async def terminal_js(self, request):
        return web.Response(
            text=_TERMINAL_JS,
            content_type="application/javascript",
            headers=_BROWSER_SECURITY_HEADERS,
        )

    async def proxy_page(self, request):
        html = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<meta name='proxy-token' content='{self.proxy_token}'>"
            "<title>Koder Sandbox Proxy</title></head><body></body></html>"
        )
        return web.Response(
            text=html,
            content_type="text/html",
            headers=_BROWSER_SECURITY_HEADERS,
        )

    async def proxy_api_get(self, request):
        from .proxy_profile import serialize_egress_events

        runtime = getattr(self.host, "runtime", None)
        control = getattr(runtime, "control", None) if runtime is not None else None
        ring = getattr(control, "egress_events", None) if control is not None else None
        return reply(
            {
                "enabled": True,
                "policy": self._proxy_policy,
                "events": serialize_egress_events(ring, limit=500),
            }
        )

    async def proxy_api_put(self, request):
        from .proxy_profile import apply_proxy_policy_to_workspace, validate_proxy_policy

        media = request.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        encoding = request.headers.get("Content-Encoding", "identity").strip().lower()
        if media != "application/json" or encoding != "identity":
            return reply({"error": "the body must be uncompressed application/json"}, 415)
        body = bytearray()
        while len(body) <= MAX_BODY and (chunk := await request.content.read(65536)):
            body += chunk
        if len(body) > MAX_BODY:
            return reply({"error": "the body is too large"}, 413)
        try:
            raw = json.loads(bytes(body).decode("utf-8"), parse_constant=_reject_constant)
            normalized, resolved_creds = validate_proxy_policy(
                raw,
                host_env=self._host_env,
                previous_guest_env=self._proxy_guest_env,
            )
            await apply_proxy_policy_to_workspace(self.host, normalized, resolved_creds)
        except (ValueError, PermissionError) as error:
            return reply({"error": str(error)}, 400)
        self._proxy_policy = normalized
        self._proxy_credentials = resolved_creds
        return reply({"enabled": True, "policy": self._proxy_policy})

    # --- discovery -----------------------------------------------------------

    async def health(self, request):
        host = self.host
        return reply(
            {
                "status": "ready",
                "backend": f"koder-{host.backend}",
                "architecture": host.architecture,
                "shell": "/bin/bash",
                "defaultCwd": host.default_cwd,
                "activeCommands": self.active,
                "mounts": list(getattr(host, "mounts", [])),
            }
        )

    async def mounts(self, request):
        return reply({"mounts": list(getattr(self.host, "mounts", []))})

    async def changes(self, request):
        from koder_agent.harness.commands.sandbox_control import changes_summary

        runtime = getattr(self.host, "runtime", None)
        if runtime is None:
            return reply({"error": "this server has no Koder workspace"}, 404)
        return reply({"summary": await changes_summary(runtime)})

    async def export(self, request):
        """Write selected workspace files back to the host project, by explicit request."""
        if self.export_token is None:
            return reply({"error": "export requires a separate export token on this server"}, 403)
        runtime = getattr(self.host, "runtime", None)
        if runtime is None:
            return reply({"error": "this server has no Koder workspace"}, 404)
        try:
            data = json.loads(await request.text())
            paths = data.get("paths") if isinstance(data, dict) else None
            if (
                not isinstance(paths, list)
                or not paths
                or len(paths) > 1024
                or not all(isinstance(item, str) and item for item in paths)
            ):
                raise ValueError("paths must be a nonempty list of workspace-relative paths")
            if hasattr(self.host, "export_paths"):
                exported = await self.host.export_paths(paths)
            else:
                exported = await runtime.export(paths)
        except (ValueError, PermissionError) as error:
            return reply({"error": str(error)}, 400)
        return reply({"exported": list(exported)})

    # --- buffered execution --------------------------------------------------

    async def exec_http(self, request):
        media = request.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        encoding = request.headers.get("Content-Encoding", "identity").strip().lower()
        if media != "application/json" or encoding != "identity":
            return reply({"error": "the body must be uncompressed application/json"}, 415)
        body = bytearray()
        # read(n) returns what is buffered, so collect up to one byte past the limit.
        while len(body) <= MAX_BODY and (chunk := await request.content.read(65536)):
            body += chunk
        if len(body) > MAX_BODY:
            return reply({"error": "the body is too large"}, 413)
        body = bytes(body)
        try:
            data = json.loads(body.decode("utf-8"), parse_constant=_reject_constant)
            spec = exec_request(data)
        except (UnicodeDecodeError, ValueError) as error:
            return reply({"error": str(error) or "invalid request"}, 400)
        try:
            return reply(await self.buffered(spec))
        except OverflowError:
            return reply({"error": "too many active commands"}, 429)
        except GuestStartError:
            return reply({"error": "the command could not be started"}, 500)

    async def buffered(self, spec) -> dict:
        started = time.monotonic()
        command = await self.launch(
            {
                "argv": ["/bin/bash", "-c", spec.command],
                "cwd": spec.cwd or self.host.default_cwd,
                "env": spec.env,
                "inheritDefaults": True,
                "stdin": True,
            }
        )
        streams = {"stdout": bytearray(), "stderr": bytearray()}
        timed_out = limited = False
        status = None
        try:
            data = spec.stdin.encode("utf-8", "surrogatepass")
            for offset in range(0, len(data), 32768):
                await command.write(data[offset : offset + 32768])
            await command.close_stdin()
            deadline = asyncio.get_running_loop().time() + spec.timeout_ms / 1000
            while True:
                wait = deadline - asyncio.get_running_loop().time()
                try:
                    kind, value = await asyncio.wait_for(
                        command.events.get(), None if timed_out or limited else max(wait, 0)
                    )
                except TimeoutError:
                    timed_out = True
                    await command.signal(9)
                    continue
                if kind in streams:
                    room = spec.max_output - len(streams["stdout"]) - len(streams["stderr"])
                    streams[kind] += value[: max(room, 0)]
                    if len(value) > room and not limited:
                        limited = True
                        await command.signal(9)
                elif kind == "exit":
                    status = value
                    break
        finally:
            if status is None:
                # Cancelled (e.g. the client disconnected): kill the process group.
                self.dispose(command)
            else:
                await self.release(command)
        exit_code, signal = terminal(status, timed_out or limited)
        return {
            "stdout": streams["stdout"].decode("utf-8", "replace"),
            "stderr": streams["stderr"].decode("utf-8", "replace"),
            "exitCode": exit_code,
            "signal": signal,
            "timedOut": timed_out,
            "outputLimitExceeded": limited,
            "durationMs": round((time.monotonic() - started) * 1000, 3),
        }

    # --- streaming execution ---------------------------------------------------

    async def exec_ws(self, request):
        protocols = ("sandbox-terminal",) if "Origin" in request.headers else ()
        ws = web.WebSocketResponse(max_msg_size=1 << 20, protocols=protocols)
        await ws.prepare(request)
        command = forward = None

        async def fail(message):
            if command is not None:
                await command.signal(9)
            with suppress(Exception):
                await ws.send_str(json.dumps({"type": "error", "error": message}))
            await ws.close()

        try:
            try:
                message = await asyncio.wait_for(ws.receive(), 10)
                start = json.loads(message.data) if message.type == WSMsgType.TEXT else None
            except (TimeoutError, ValueError):
                start = None
            if not isinstance(start, dict) or start.get("type") != "start":
                await fail("the first message must be a start message")
                return ws
            try:
                spec = exec_request({k: v for k, v in start.items() if k != "type"}, stream=True)
                command = await self.launch(
                    {
                        "argv": ["/bin/bash", "-c", spec.command],
                        "cwd": spec.cwd or self.host.default_cwd,
                        "env": spec.env,
                        "inheritDefaults": True,
                        "stdin": spec.stdin,
                    }
                )
            except (InvalidRequestError, OverflowError, GuestStartError) as error:
                await fail(str(error) or "the command could not be started")
                return ws
            await ws.send_str(json.dumps({"type": "started", "processId": uuid.uuid4().hex}))
            forward = asyncio.create_task(self._forward(ws, command, spec, time.monotonic()))
            stdin_open, last_id = spec.stdin, -1
            async for message in ws:
                if forward.done():
                    break
                try:
                    value = json.loads(message.data) if message.type == WSMsgType.TEXT else None
                except ValueError:
                    value = None
                kind = value.get("type") if isinstance(value, dict) else None
                if kind not in _STREAM_FIELDS or set(value) != _STREAM_FIELDS[kind]:
                    await fail("invalid stream message")
                    break
                if kind == "cancel":
                    await command.signal(9)
                    continue
                if not stdin_open:
                    await fail("stdin is closed")
                    break
                if kind == "stdin_eof":
                    stdin_open = False
                    await command.close_stdin()
                    continue
                try:
                    identifier = integral(value["id"], 0, 2**53 - 1, "id")
                    data = canonical_base64(value["data"], limit=32768)
                    if type(value["id"]) is not int or identifier <= last_id:
                        raise InvalidRequestError("stdin ids must strictly increase")
                except InvalidRequestError as error:
                    await fail(str(error))
                    break
                last_id = identifier
                await command.write(data)
                await ws.send_str(json.dumps({"type": "stdin_ack", "id": identifier}))
        finally:
            if command is not None:
                self.dispose(command, forward)
            if not ws.closed:
                with suppress(Exception):
                    await ws.close()
        return ws

    async def _forward(self, ws, command, spec, started) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + spec.timeout_ms / 1000
        sent = timed_out = limited = closed = False
        total = 0
        while True:
            try:
                kind, value = await asyncio.wait_for(
                    command.events.get(),
                    None if timed_out or limited else max(deadline - loop.time(), 0),
                )
            except TimeoutError:
                timed_out = True
                await command.signal(9)
                continue
            if kind in {"stdout", "stderr"}:
                room = spec.max_output - total
                if room > 0:
                    chunk = value[:room]
                    total += len(chunk)
                    await ws.send_str(
                        json.dumps({"type": kind, "data": base64.b64encode(chunk).decode()})
                    )
                if len(value) > room and not limited:
                    limited = True
                    await command.signal(9)
            elif kind == "stdin_closed" and not closed:
                closed = True
                await ws.send_str(json.dumps({"type": "stdin_closed"}))
            elif kind == "exit" and not sent:
                sent = True
                exit_code, signal = terminal(value, timed_out or limited)
                await ws.send_str(
                    json.dumps(
                        {
                            "type": "exit",
                            "exitCode": exit_code,
                            "signal": signal,
                            "timedOut": timed_out,
                            "outputLimitExceeded": limited,
                            "durationMs": round((time.monotonic() - started) * 1000, 3),
                        }
                    )
                )
                await ws.close(code=1000)
                return

    # --- codex -----------------------------------------------------------------

    async def codex(self, request):
        ws = web.WebSocketResponse(max_msg_size=12 * 1024 * 1024)
        await ws.prepare(request)
        await CodexSession(self, ws).run()
        return ws


async def serve(
    host,
    *,
    listen_host: str,
    port: int,
    token: str | None,
    export_token: str | None = None,
    enable_browser: bool = False,
    enable_proxy_api: bool = False,
):
    """Run until cancelled; handler cancellation follows client disconnects."""
    server = ExternalSandboxServer(
        host,
        token=token,
        export_token=export_token,
        enable_browser=enable_browser,
        enable_proxy_api=enable_proxy_api,
    )
    runner = web.AppRunner(server.app(), handler_cancellation=True, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, listen_host, port)
    await site.start()
    return server, runner, site
