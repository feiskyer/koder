"""In-memory, sanitized egress decisions for one workspace (never persisted).

The audit log stores digests for untrusted hosts; this ring shows the local user
what a guest tried, so every value is normalized and bounded first. Records never
contain query values, fragments, headers, bodies, credentials or placeholders.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass

CAPACITY = 500
_PATH_LIMIT = 256
_HOST = re.compile(r"[a-z0-9.\-]{1,253}|\[[0-9a-f:.]{2,45}\]")
_PLACEHOLDER = re.compile(r"koder-secret-v1\.[0-9A-Za-z_\-]+")
_PATH_SAFE = re.compile(r"[A-Za-z0-9\-._~!$&'()*+,;=:@/%]")


@dataclass(frozen=True)
class EgressDecision:
    event_id: str
    timestamp: float
    phase: str
    transport: str
    method: str | None
    scheme: str | None
    host: str | None
    port: int | None
    sanitized_path: str | None
    rule_id: str | None
    decision: str
    reason: str | None
    http_status: int | None
    duration_ms: int | None
    credential_injected: bool
    credential_redacted: bool

    def to_dict(self) -> dict:
        return asdict(self)


def sanitize_host(value) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    host = value.strip().lower().rstrip(".")
    try:
        host = host.encode("idna").decode("ascii") if not host.startswith("[") else host
    except UnicodeError:
        return "<invalid-host>"
    return host if _HOST.fullmatch(host) else "<invalid-host>"


def sanitize_path(value) -> str | None:
    """The path only: query and fragment dropped, placeholders masked, bounded."""
    if not isinstance(value, str):
        return None
    path = value.split("?", 1)[0].split("#", 1)[0] or "/"
    path = _PLACEHOLDER.sub("koder-secret-v1.REDACTED", path)
    path = "".join(
        character if _PATH_SAFE.fullmatch(character) else "%%%02X" % (ord(character) & 0xFF)
        for character in path
    )
    return path if len(path) <= _PATH_LIMIT else path[: _PATH_LIMIT - 3] + "..."


def explain_mismatch(policy, url, method) -> str:
    """Refine the audit's generic ``rule_mismatch`` for the inspector only."""
    rules = [rule for rule in policy.rules if rule.host == url.host]
    if not any((url.scheme, url.port) == (rule.scheme, rule.port) for rule in rules):
        return "port_not_allowed"
    rules = [rule for rule in rules if (url.scheme, url.port) == (rule.scheme, rule.port)]
    if method is not None and not any(
        rule.methods is None or method in rule.methods for rule in rules
    ):
        return "method_not_allowed"
    return "path_not_allowed"


class EgressEventRing:
    """At most ``capacity`` recent decisions, with bounded fan-out to watchers."""

    def __init__(self, capacity: int = CAPACITY):
        self._events: deque[EgressDecision] = deque(maxlen=capacity)
        self._watchers: set[asyncio.Queue] = set()

    def __len__(self) -> int:
        return len(self._events)

    def record(
        self,
        *,
        phase,
        transport,
        decision,
        method=None,
        scheme=None,
        host=None,
        port=None,
        path=None,
        rule_id=None,
        reason=None,
        http_status=None,
        started=None,
        credential_injected=False,
        credential_redacted=False,
    ) -> EgressDecision:
        item = EgressDecision(
            event_id=uuid.uuid4().hex,
            timestamp=time.time(),
            phase=str(phase),
            transport=transport,
            method=method
            if isinstance(method, str) and re.fullmatch(r"[A-Z]{1,32}", method)
            else None,
            scheme=scheme if scheme in {"http", "https", "ws", "wss"} else None,
            host=sanitize_host(host),
            port=port if isinstance(port, int) and 0 < port < 65536 else None,
            sanitized_path=sanitize_path(path),
            rule_id=rule_id if isinstance(rule_id, str) and len(rule_id) <= 128 else None,
            decision=decision,
            reason=reason
            if isinstance(reason, str) and re.fullmatch(r"[a-z0-9_]{1,64}", reason)
            else None,
            http_status=http_status if isinstance(http_status, int) else None,
            duration_ms=None
            if started is None
            else max(0, int((time.monotonic() - started) * 1000)),
            credential_injected=bool(credential_injected),
            credential_redacted=bool(credential_redacted),
        )
        self._events.append(item)
        for queue in tuple(self._watchers):
            if queue.full():
                # A slow watcher loses its oldest pending item, never blocks egress.
                queue.get_nowait()
            queue.put_nowait(item)
        return item

    def snapshot(self, *, denied_only: bool = False, limit: int = 50) -> list[EgressDecision]:
        items = [item for item in self._events if not denied_only or item.decision == "denied"]
        return items[-max(0, limit) :] if limit else []

    def watch(self, size: int = 100) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(size)
        self._watchers.add(queue)
        return queue

    def unwatch(self, queue: asyncio.Queue) -> None:
        self._watchers.discard(queue)


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="koder-inspector-token" content="{token}">
<title>Koder sandbox egress</title><link rel="stylesheet" href="/app.css"></head>
<body><h1>Sandbox egress decisions</h1>
<form id="allow"><fieldset><legend>Allow a public HTTP(S) destination (this session only)</legend>
<input id="origin" placeholder="https://pypi.org" required> <input id="methods" value="GET,HEAD">
<input id="prefix" placeholder="/path-prefix (optional)"> <select id="phase"><option>run</option>
<option>setup</option></select> <button>Allow</button> <output id="result"></output>
</fieldset></form>
<label><input type="checkbox" id="denied"> denied only</label>
<table><thead><tr><th>Time</th><th>Phase</th><th>Decision</th><th>Method</th>
<th>Destination</th><th>Path</th><th>Detail</th><th>Rule</th></tr></thead>
<tbody id="events"></tbody></table><script src="/app.js"></script></body></html>
"""
_SCRIPT = """const token=document.querySelector('meta[name=koder-inspector-token]').content;
const body=document.getElementById('events'),denied=document.getElementById('denied');
function cell(row,text){const td=document.createElement('td');td.textContent=text??'';row.appendChild(td);}
async function refresh(){
 const response=await fetch('/api/events?limit=200'+(denied.checked?'&denied=1':''),
  {headers:{'X-Koder-Inspector-Token':token},cache:'no-store'});
 if(!response.ok)return;
 const items=await response.json();body.replaceChildren();
 for(const item of items.reverse()){const row=document.createElement('tr');
  cell(row,new Date(item.timestamp*1000).toLocaleTimeString());cell(row,item.phase);
  cell(row,item.decision);cell(row,item.method);
  cell(row,`${item.scheme??'?'}://${item.host??'?'}${item.port?':'+item.port:''}`);
  cell(row,item.sanitized_path);cell(row,item.reason??item.http_status);cell(row,item.rule_id);
  body.appendChild(row);}
}
denied.addEventListener('change',refresh);refresh();setInterval(refresh,2000);
document.getElementById('allow').addEventListener('submit',async event=>{
 event.preventDefault();const value=id=>document.getElementById(id).value.trim();
 const response=await fetch('/api/allow',{method:'POST',cache:'no-store',
  headers:{'X-Koder-Inspector-Token':token,'Content-Type':'application/json'},
  body:JSON.stringify({origin:value('origin'),methods:value('methods'),
   pathPrefix:value('prefix'),phase:value('phase')})});
 document.getElementById('result').textContent=(await response.json()).message;refresh();
});
"""
_STYLE = "body{font:13px system-ui;margin:16px}td,th{padding:2px 8px;text-align:left}"
_HEADERS = [
    (
        b"content-security-policy",
        b"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        b"frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    ),
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
    (b"cache-control", b"no-store"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
]


class EgressInspectorServer:
    """A loopback-only page over one workspace's decision ring.

    Monitoring is read-only; the optional ``allow`` callback adds only public,
    session-scoped network rules through the same authority-bounded path as
    ``/sandbox network allow`` (POST also needs a same-origin ``Origin``).

    Nothing listens until started. Every request needs a loopback Host with the
    exact port (DNS rebinding); API calls also need the per-instance 256-bit token,
    a same-origin Origin when sent and ``Sec-Fetch-Site: same-origin`` when sent.
    """

    def __init__(self, ring: EgressEventRing, allow=None):
        import secrets

        self.ring = ring
        # Adds a public, session-only network rule; never credentials or settings.
        self.allow = allow
        self.token = secrets.token_urlsafe(32)
        self.port: int | None = None
        self._server: asyncio.base_events.Server | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    async def start(self) -> str:
        if self._server is None:
            self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
            self.port = self._server.sockets[0].getsockname()[1]
        return self.url

    async def aclose(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
            await server.wait_closed()

    def _allowed(self, headers: dict, api: bool, *, write: bool = False) -> bool:
        import hmac

        port = str(self.port)
        if write and headers.get("origin") is None:
            return False
        if headers.get("host") not in {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}:
            return False
        origin = headers.get("origin")
        if origin is not None and origin != "http://" + headers["host"]:
            return False
        # A typed navigation sends "none"; API calls must come from the page itself.
        site = headers.get("sec-fetch-site")
        if site is not None and site not in ({"same-origin"} if api else {"same-origin", "none"}):
            return False
        if api:
            supplied = headers.get("x-koder-inspector-token", "")
            return hmac.compare_digest(supplied.encode(), self.token.encode())
        return True

    def _respond(self, path: str, query: str, headers: dict) -> tuple[int, bytes, bytes]:
        import json
        from urllib.parse import parse_qs

        api = path.startswith("/api/")
        if not self._allowed(headers, api):
            return 403, b"text/plain; charset=utf-8", b"forbidden\n"
        if path == "/":
            return 200, b"text/html; charset=utf-8", _PAGE.format(token=self.token).encode()
        if path == "/app.js":
            return 200, b"text/javascript; charset=utf-8", _SCRIPT.encode()
        if path == "/app.css":
            return 200, b"text/css; charset=utf-8", _STYLE.encode()
        if path == "/api/events":
            options = parse_qs(query)
            raw = (options.get("limit") or ["50"])[0]
            limit = min(int(raw), CAPACITY) if raw.isdigit() else 50
            items = self.ring.snapshot(denied_only=options.get("denied") == ["1"], limit=limit)
            payload = json.dumps([item.to_dict() for item in items]).encode()
            return 200, b"application/json", payload
        return 404, b"text/plain; charset=utf-8", b"not found\n"

    async def _allow(self, headers: dict, body: bytes) -> tuple[int, bytes, bytes]:
        import json

        def answer(status, message):
            return status, b"application/json", json.dumps({"message": message}).encode()

        if not self._allowed(headers, True, write=True):
            return 403, b"text/plain; charset=utf-8", b"forbidden\n"
        if self.allow is None:
            return answer(404, "policy editing is unavailable")
        if headers.get("content-type", "").split(";")[0].strip() != "application/json":
            return answer(415, "expected application/json")
        try:
            value = json.loads(body)
            fields = {
                name: value.get(name, "") for name in ("origin", "methods", "pathPrefix", "phase")
            }
            if not isinstance(value, dict) or set(value) - set(fields):
                raise ValueError("unexpected fields")
            if not all(isinstance(item, str) and len(item) <= 512 for item in fields.values()):
                raise ValueError("fields must be short strings")
            return answer(200, await self.allow(**fields))
        except (ValueError, PermissionError, AttributeError) as error:
            return answer(400, f"Network allowance refused: {error}")

    async def _serve(self, reader, writer) -> None:
        import h11

        protocol = h11.Connection(h11.SERVER, max_incomplete_event_size=16384)
        try:
            request, body = None, bytearray()
            async with asyncio.timeout(10):
                while True:
                    event = protocol.next_event()
                    if event is h11.NEED_DATA:
                        data = await reader.read(16384)
                        protocol.receive_data(data)
                        if not data:
                            return
                        continue
                    if isinstance(event, h11.Request):
                        request = event
                    elif isinstance(event, h11.Data):
                        body += event.data
                        if len(body) > 4096:
                            return
                    elif isinstance(event, h11.EndOfMessage) and request is not None:
                        break
                    else:
                        return
            method = request.method.decode("ascii", "replace")
            target = request.target.decode("ascii", "replace")
            path, _, query = target.partition("?")
            headers = {
                name.decode("latin-1").lower(): value.decode("latin-1")
                for name, value in request.headers
            }
            if method == "GET":
                status, content_type, body = self._respond(path, query, headers)
            elif method == "POST" and path == "/api/allow":
                status, content_type, body = await self._allow(headers, bytes(body))
            else:
                status, content_type, body = (
                    405,
                    b"text/plain; charset=utf-8",
                    b"method not allowed\n",
                )
            response = h11.Response(
                status_code=status,
                headers=[
                    *_HEADERS,
                    (b"content-type", content_type),
                    (b"content-length", str(len(body)).encode()),
                    (b"connection", b"close"),
                ],
            )
            writer.write(protocol.send(response) + protocol.send(h11.Data(data=body)))
            writer.write(protocol.send(h11.EndOfMessage()))
            await writer.drain()
        except (h11.RemoteProtocolError, TimeoutError, ConnectionError):
            return
        finally:
            writer.close()
