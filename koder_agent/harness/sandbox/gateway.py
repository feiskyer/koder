"""Fixed-origin reverse gateway over the existing owner-bound EgressGate."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field, replace
from urllib.parse import urljoin

from .config import NetworkRule
from .control import Admission, Phase, WorkspaceControl
from .egress import RequestIntent, _url
from .proxy import GATEWAY_AUTH_HEADER, ProxyError, ProxyServer, _authority, _url_authority

_ROUTE_ID = re.compile(r"[a-f0-9]{32}")


@dataclass(frozen=True)
class GatewayAccess:
    """A public routing URL and its separate, short-lived header credential."""

    base_url: str
    rule_id: str
    admission: Admission
    authorization: str = field(repr=False)

    @property
    def headers(self) -> dict[str, str]:
        return {GATEWAY_AUTH_HEADER: self.authorization}


@dataclass(frozen=True)
class _Route:
    owner: WorkspaceControl
    admission: Admission
    rule: NetworkRule

    @property
    def origin(self) -> str:
        return f"{self.rule.scheme}://{_url_authority(self.rule.host, self.rule.port, self.rule.scheme)}"


class GatewayServer(ProxyServer):
    """An in-process HTTPS frontend whose paths cannot select an upstream host.

    Bindings are host-created from declared rules. The inherited HTTP parser,
    resource limits and TLS lifecycle have the same contract as ProxyServer.
    With forward_proxy enabled, both frontends share this listener and lifecycle.
    EgressGate remains the only business authorization and credential boundary.
    """

    _outer_alpn_protocols = ("h2", "http/1.1")

    def __init__(self, gate, *, forward_proxy: bool = False, maximum_routes: int = 128, **kwargs):
        if type(maximum_routes) is not int or maximum_routes <= 0:
            raise ValueError("gateway route limit must be a positive integer")
        if kwargs.pop("tls", True) is not True:
            raise ValueError("gateway authentication requires TLS")
        super().__init__(gate, tls=True, **kwargs)
        self.forward_proxy = forward_proxy
        self.maximum_routes = maximum_routes
        self._routes: dict[str, _Route] = {}
        self._base_url: str | None = None

    async def bind_rule(self, owner: WorkspaceControl, rule_id: str) -> GatewayAccess:
        """Bind one rule in this owner's current authorized plan and phase."""
        admission = owner.capture(setup=owner.phase == Phase.SETUP)
        stage = (
            owner.plan.config.network.setup
            if admission.phase == Phase.SETUP
            else owner.plan.config.network.run
        )
        rules = [rule for rule in stage.rules if rule.id == rule_id]
        if len(rules) != 1:
            raise ValueError("gateway requires one declared rule in the current phase")
        if self._closed:
            raise RuntimeError("gateway is closed")
        access = await self.gate.prepare_phase_access(owner)
        owner.recheck(admission)
        if access.admission != admission:
            raise PermissionError("gateway phase access changed")
        self._base_url = await self.start()
        if self._closed:
            raise RuntimeError("gateway closed before route binding completed")
        owner.recheck(admission)
        existing = next(
            (
                key
                for key, route in self._routes.items()
                if route.owner is owner and route.admission == admission and route.rule == rules[0]
            ),
            None,
        )
        if existing is None and len(self._routes) >= self.maximum_routes:
            raise ValueError("gateway route capacity reached")
        identifier = existing or uuid.uuid4().hex
        self._routes[identifier] = _Route(owner, admission, rules[0])
        if owner not in self._owners:
            self._owners.add(owner)
            owner.add_revoker(lambda: self.revoke(owner))
        return GatewayAccess(
            f"{self._base_url}/{identifier}/", rule_id, admission, access.proxy_authorization
        )

    def revoke(self, owner: WorkspaceControl) -> None:
        self._routes = {
            key: route for key, route in self._routes.items() if route.owner is not owner
        }
        super().revoke(owner)

    def _gateway_intent(self, writer, method, target, headers, *, websocket=False):
        if "proxy-authorization" in headers:
            raise ProxyError(400, "gateway requires its dedicated authentication header")
        authorization = headers.get(GATEWAY_AUTH_HEADER)
        if authorization is None:
            raise ProxyError(401, "gateway authentication required")
        try:
            owner, admission = self.gate.authorize_proxy(authorization)
        except (PermissionError, ValueError):
            raise ProxyError(401, "gateway authentication rejected") from None
        parts = target.split("/", 2)
        if (
            (method == "CONNECT" and not websocket)
            or len(parts) != 3
            or parts[0]
            or not _ROUTE_ID.fullmatch(parts[1])
        ):
            raise ProxyError(400, "gateway requires a bound origin-form route")
        identifier = parts[1]
        route = self._routes.get(identifier)
        if route is None or route.owner is not owner or route.admission != admission:
            raise ProxyError(403, "gateway route does not belong to this admission")
        if _authority(headers.get("host", ""), default_port=443) != _authority(
            self._base_url.split("://", 1)[1], default_port=443
        ):
            raise ProxyError(400, "gateway Host does not match its endpoint")
        self._bind(writer, owner, admission)
        upstream = f"{route.origin}/{parts[2]}"
        forwarded = {key: value for key, value in headers.items() if key != GATEWAY_AUTH_HEADER}
        intent = RequestIntent(
            method=method,
            url=upstream,
            headers=tuple(forwarded.items()) if websocket else self._forward_headers(forwarded),
            rule_id=route.rule.id,
            admission=admission,
            via_proxy=True,
        )
        return route, identifier, intent

    def _gateway_response_headers(self, route, identifier, upstream, headers):
        result = []
        for name, value in headers:
            if name.lower() == "location":
                destination = _url(urljoin(upstream, value))
                if (destination.scheme, destination.host, destination.port) != (
                    route.rule.scheme,
                    route.rule.host,
                    route.rule.port,
                ):
                    raise ProxyError(502, "gateway redirect is outside its bound origin")
                value = f"{self._base_url}/{identifier}{destination.target}"
            result.append((name, value))
        return result

    async def _handle(self, reader, writer, protocol):
        tls = writer.get_extra_info("ssl_object")
        if tls is None or tls.selected_alpn_protocol() != "h2":
            request = await self._head(reader, protocol)
            headers = self._headers(
                request,
                allow_websocket=request.method != b"CONNECT",
            )
            return await self._handle_request(reader, writer, protocol, request, headers)
        from .http2_server import serve_http2

        self._connections[writer].protocol = None

        def check():
            bound = self._connections[writer]
            if bound.owner is not None:
                bound.owner.recheck(bound.admission)

        def prepare(_identifier, values):
            try:
                if any(name == ":protocol" for name, _ in values):
                    method, target, headers = self._http2_websocket_headers(values)
                    route, identifier, intent = self._gateway_intent(
                        writer, method, target, headers, websocket=True
                    )
                    return self._reserve_h2_stream(
                        self._h2_websocket_handler(
                            route.owner,
                            intent,
                            transform_headers=lambda headers: self._gateway_response_headers(
                                route, identifier, intent.url, headers
                            ),
                        )
                    )
                if (":method", "CONNECT") in values:
                    if not self.forward_proxy:
                        raise ProxyError(405, "gateway does not accept CONNECT")
                    return self._prepare_h2_connect(writer, values)
                if any(name == "proxy-authorization" for name, _ in values):
                    if not self.forward_proxy:
                        raise ProxyError(400, "gateway does not accept proxy authentication")
                    return self._prepare_h2_forward(writer, values)
                method, target, headers = self._http2_request_headers(values)
                route, identifier, intent = self._gateway_intent(writer, method, target, headers)
                return self._reserve_h2_stream(
                    self._h2_response_handler(
                        route.owner,
                        intent,
                        transform_headers=lambda headers: self._gateway_response_headers(
                            route, identifier, intent.url, headers
                        ),
                    )
                )
            except ProxyError as exc:
                raise self._http2_error(exc) from None

        await serve_http2(
            reader,
            writer,
            on_headers=prepare,
            check=check,
            max_streams=self.maximum_connections,
            header_bytes=self.header_bytes,
            header_count=self.header_count,
            body_bytes=self.body_bytes,
            body_timeout=self.request_timeout,
            enable_connect_protocol=True,
        )

    async def _handle_request(self, reader, writer, protocol, request, headers):
        if self.forward_proxy and (
            request.method == b"CONNECT" or not request.target.startswith(b"/")
        ):
            return await super()._handle_request(reader, writer, protocol, request, headers)
        websocket = headers.get("upgrade", "").lower() == "websocket"
        route, identifier, intent = self._gateway_intent(
            writer,
            request.method.decode("ascii"),
            request.target.decode("ascii"),
            headers,
            websocket=websocket,
        )
        body, trailers = await self._body(reader, writer, protocol, headers)
        if websocket:
            await self._respond_websocket(
                reader,
                writer,
                route.owner,
                replace(intent, body=body, trailers=trailers),
                initial_bytes=protocol.trailing_data[0],
                transform_headers=lambda headers: self._gateway_response_headers(
                    route, identifier, intent.url, headers
                ),
            )
            return protocol
        if protocol.trailing_data[0]:
            raise ProxyError(400, "gateway request pipelining is unsupported")
        owner, admission = route.owner, intent.admission
        owner.recheck(admission)
        await self._respond_http1(
            reader,
            writer,
            protocol,
            owner,
            replace(intent, body=body, trailers=trailers),
            transform_headers=lambda headers: self._gateway_response_headers(
                route, identifier, intent.url, headers
            ),
        )
        return protocol

    async def _close(self):
        try:
            await super()._close()
        finally:
            self._routes.clear()
