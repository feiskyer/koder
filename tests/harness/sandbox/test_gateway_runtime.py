"""Runtime services use real local HTTP; the backend fixture is not Docker acceptance."""

from __future__ import annotations

import asyncio
import json
import ssl
from contextlib import AsyncExitStack
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from koder_agent.harness.commands.sandbox_control import network_summary
from koder_agent.harness.sandbox.control import Phase, SandboxControlRuntime
from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GATEWAY_AUTH_HEADER
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    network,
    owner_for,
    upstream,
)
from tests.harness.sandbox.test_egress import (
    binding as credential,
)
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_connect import outer_client
from tests.harness.sandbox.test_http2_egress import h2_peer
from tests.harness.sandbox.test_http2_gateway import completed
from tests.harness.sandbox.test_http2_proxy import audited, await_audit
from tests.harness.sandbox.test_sdk_binding import binding as binding


async def loopback(*_):
    return ("127.0.0.1",)


@pytest.mark.asyncio
@pytest.mark.parametrize("http2", [False, True], ids=["http1", "http2"])
async def test_maintenance_rebinds_gateway_with_phase_specific_paths(
    binding, tls_contexts, tmp_path, monkeypatch, http2
):
    async with upstream(tls_contexts[0]) as (port, seen):
        policy = {
            **network(port, pathPrefixes=["/run"]),
            "setup": network(port, pathPrefixes=["/setup"]),
            "transport": "proxy",
            "gatewayRules": ["api"],
        }
        async with owner_for(tmp_path, network=policy) as owner:
            controls = SandboxControlRuntime()
            controls._egress = EgressGate(
                MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback
            )
            proxy = await controls.proxy_for("127.0.0.1")

            async def done():
                pass

            try:
                with monkeypatch.context() as patch:
                    runtime = binding.runtime
                    for key, value in {
                        "control": owner,
                        "execution_plan": owner.plan,
                        "control_runtime": controls,
                        "proxy": proxy,
                        "backend_control": SimpleNamespace(client_environment={}),
                    }.items():
                        patch.setattr(runtime, key, value)

                    async def route():
                        await runtime._prepare_phase_access()
                        return json.loads(
                            (await runtime.phase_environment())["KODER_GATEWAY_ROUTES"]
                        )["api"]

                    before = await route()
                    phases = [before]

                    def consumer():
                        return httpx.AsyncClient(
                            verify=ssl.create_default_context(cafile=str(proxy.ca_certificate)),
                            trust_env=False,
                            http2=http2,
                        )

                    async with AsyncExitStack() as consumers:
                        client = await consumers.enter_async_context(consumer())

                        async def replace_consumer():
                            nonlocal client
                            if http2:
                                await client.aclose()
                                client = await consumers.enter_async_context(consumer())

                        async def request(access, path):
                            response = await client.get(
                                access["base_url"] + path, headers=access["headers"]
                            )
                            assert response.http_version == ("HTTP/2" if http2 else "HTTP/1.1")
                            return response

                        assert (await request(before, "run/item")).status_code == 200

                        async def setup(recheck):
                            await replace_consumer()
                            access = await route()
                            phases.append(access)
                            assert (await request(before, "run/item")).status_code in (401, 403)
                            assert (await request(access, "run/item")).status_code == 403
                            assert (await request(access, "setup/item")).status_code == 200
                            recheck()
                            return 0

                        async def restart():
                            phases.append(await route())
                            await replace_consumer()

                        await owner.maintain(
                            operation_id="gateway-maintenance",
                            preflight=lambda: None,
                            quiesce=done,
                            setup=setup,
                            cleanup_processes=done,
                            apply_run_policy=done,
                            start_consumers=restart,
                        )
                        assert (await request(phases[1], "setup/item")).status_code in (401, 403)
                        assert (await request(phases[2], "setup/item")).status_code == 403
                        assert (await request(phases[2], "run/item")).status_code == 200
                        assert len({access["base_url"] for access in phases}) == 3
                        assert (
                            len({next(iter(access["headers"].values())) for access in phases}) == 3
                        )
                        assert [item[0].target for item in seen] == [
                            b"/run/item",
                            b"/setup/item",
                            b"/run/item",
                        ]
            finally:
                await controls.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("http2", [False, True], ids=["http1", "http2"])
async def test_runtime_gateway_environment_sends_sdk_request_and_revokes_without_leaking_state(
    binding, tls_contexts, tmp_path, monkeypatch, http2
):
    async with upstream(tls_contexts[0], response_body=b"gateway runtime") as (port, seen):
        policy = {
            **network(port, pathPrefixes=["/allowed"]),
            "transport": "proxy",
            "gatewayRules": ["api"],
        }
        async with owner_for(
            tmp_path, network=policy, bindings=[credential(kind="host_auth")]
        ) as owner:
            controls = SandboxControlRuntime()
            controls._egress = EgressGate(
                MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback
            )
            proxy = await controls.proxy_for("127.0.0.1")
            try:
                with monkeypatch.context() as patch:
                    runtime = binding.runtime
                    patch.setattr(runtime, "control", owner)
                    patch.setattr(
                        runtime, "policy", replace(runtime.policy, enhancement=owner.plan.config)
                    )
                    patch.setattr(runtime, "execution_plan", owner.plan)
                    patch.setattr(runtime, "control_runtime", controls)
                    patch.setattr(runtime, "proxy", proxy)
                    patch.setattr(
                        runtime,
                        "backend_control",
                        SimpleNamespace(
                            workload_environment={},
                            client_environment={"SSL_CERT_FILE": str(proxy.ca_certificate)},
                        ),
                    )
                    await runtime._prepare_phase_access()
                    environment = await runtime.workload_environment()
                    routes = json.loads(environment["KODER_GATEWAY_ROUTES"])
                    assert set(routes) == {"api"}
                    route = routes["api"]
                    (token,) = route["headers"].values()
                    assert token not in route["base_url"]
                    summary = network_summary(runtime)
                    assert "gateway_rules: api" in summary and token not in summary
                    assert "KODER_GATEWAY_ROUTES" not in json.dumps(owner.serialize())
                    with pytest.raises(ValueError, match="conflicts"):
                        await runtime.workload_environment({"KODER_GATEWAY_ROUTES": "override"})
                    client_options = {
                        "base_url": route["base_url"],
                        "headers": route["headers"],
                        "trust_env": False,
                        "verify": ssl.create_default_context(cafile=environment["SSL_CERT_FILE"]),
                        "http2": http2,
                    }
                    async with httpx.AsyncClient(**client_options) as client:
                        result = await client.get("allowed")
                        assert result.http_version == ("HTTP/2" if http2 else "HTTP/1.1")
                        assert result.content == b"gateway runtime"
                        assert (
                            dict(seen[0][0].headers)[b"authorization"] == b"Bearer private-sentinel"
                        )
                        assert b"x-koder-gateway-authorization" not in dict(seen[0][0].headers)
                        await owner.lock_network("runtime fixture")
                        if http2:
                            async with httpx.AsyncClient(**client_options) as fresh:
                                denied = await fresh.get("allowed")
                        else:
                            denied = await client.get("allowed")
                        assert denied.http_version == ("HTTP/2" if http2 else "HTTP/1.1")
                        assert denied.status_code in {401, 403} and len(seen) == 1
                    with pytest.raises(PermissionError):
                        await runtime.phase_environment()
                    events = await owner.audit.recent(
                        owner.identity.owner_id, owner.identity.generation
                    )
                    assert token not in json.dumps(events) and "private-sentinel" not in json.dumps(
                        events
                    )
                    assert not proxy._routes
            finally:
                await controls.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("http2", [False, True], ids=["http1", "http2"])
async def test_runtime_does_not_publish_run_only_gateway_during_setup(
    binding, tls_contexts, tmp_path, monkeypatch, http2
):
    from koder_agent.harness.sandbox.audit import EventLog
    from koder_agent.harness.sandbox.config import parse_sandbox_config
    from koder_agent.harness.sandbox.control import (
        ExecutionPlan,
        StopResult,
        WorkspaceControl,
        WorkspaceIdentity,
    )

    services = AsyncExitStack()
    port, seen = await services.enter_async_context(upstream(tls_contexts[0]))
    config = parse_sandbox_config(
        {
            "version": 1,
            "enabled": True,
            "network": {**network(port), "transport": "proxy", "gatewayRules": ["api"]},
        }
    )
    audit = EventLog(tmp_path / "setup-gateway.sqlite")

    async def done(*_):
        pass

    async def stop():
        return StopResult("confirmed-deleted", "test")

    owner = WorkspaceControl(
        WorkspaceIdentity("r", "s", "n", "g"),
        ExecutionPlan("test", "p", config, "ForcedProxy"),
        audit=audit,
        persist=done,
        terminate=stop,
    )
    controls = SandboxControlRuntime()
    controls._egress = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
    proxy = await controls.proxy_for("127.0.0.1")
    try:
        await owner.begin_start()
        await owner.enter_setup()
        with monkeypatch.context() as patch:
            runtime = binding.runtime
            for key, value in {
                "control": owner,
                "execution_plan": owner.plan,
                "control_runtime": controls,
                "proxy": proxy,
                "backend_control": SimpleNamespace(client_environment={}),
            }.items():
                patch.setattr(runtime, key, value)
            await runtime._prepare_phase_access()
            assert json.loads((await runtime.phase_environment())["KODER_GATEWAY_ROUTES"]) == {}
            assert not proxy._routes
            async with httpx.AsyncClient(
                http2=http2,
                trust_env=False,
                verify=ssl.create_default_context(cafile=str(proxy.ca_certificate)),
            ) as client:
                denied = await client.get(
                    (await proxy.start()) + "/" + "0" * 32 + "/allowed",
                    headers={GATEWAY_AUTH_HEADER: runtime.phase_access.proxy_authorization},
                )
                assert denied.status_code == 403
                assert denied.http_version == ("HTTP/2" if http2 else "HTTP/1.1")
                assert not seen
            await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
            await runtime._prepare_phase_access()
            assert set(json.loads((await runtime.phase_environment())["KODER_GATEWAY_ROUTES"])) == {
                "api"
            }
            route = json.loads((await runtime.phase_environment())["KODER_GATEWAY_ROUTES"])["api"]
            async with httpx.AsyncClient(
                http2=http2,
                trust_env=False,
                verify=ssl.create_default_context(cafile=str(proxy.ca_certificate)),
            ) as client:
                response = await client.get(route["base_url"] + "allowed", headers=route["headers"])
                assert response.status_code == 200
                assert response.http_version == ("HTTP/2" if http2 else "HTTP/1.1")
                assert len(seen) == 1
    finally:
        await owner.emergency_stop()
        await owner.aclose()
        await controls.aclose()
        await audit.aclose()
        await services.aclose()


@pytest.mark.asyncio
async def test_live_h2_forward_closes_on_maintenance_and_uses_new_phase_access(
    binding, tls_contexts, tmp_path, monkeypatch
):
    release = asyncio.Event()
    async with h2_peer(
        tls_contexts[0],
        parts=(b"data: first\n\n", b"data: last\n\n"),
        headers=(("content-type", "text/event-stream"),),
        release=release,
    ) as peer:
        policy = {
            **network(peer.port, pathPrefixes=["/run"]),
            "setup": network(peer.port, pathPrefixes=["/setup"]),
            "transport": "proxy",
            "gatewayRules": ["api"],
        }
        async with owner_for(tmp_path, network=policy) as owner:
            controls = SandboxControlRuntime()
            controls._egress = EgressGate(
                MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback
            )
            proxy = await controls.proxy_for("127.0.0.1")

            async def done():
                pass

            try:
                with monkeypatch.context() as patch:
                    runtime = binding.runtime
                    for key, value in {
                        "control": owner,
                        "execution_plan": owner.plan,
                        "control_runtime": controls,
                        "proxy": proxy,
                        "backend_control": SimpleNamespace(client_environment={}),
                    }.items():
                        patch.setattr(runtime, key, value)

                    async def phase_access():
                        await runtime._prepare_phase_access()
                        route = json.loads(
                            (await runtime.phase_environment())["KODER_GATEWAY_ROUTES"]
                        )["api"]
                        access = runtime.phase_access
                        assert next(iter(route["headers"].values())) == access.proxy_authorization
                        return SimpleNamespace(
                            gateway=proxy, endpoint=await proxy.start(), access=access
                        )

                    async def send(outer, identifier, access, path):
                        await outer.send(
                            identifier,
                            method="POST",
                            authority=f"api.test:{peer.port}",
                            path=path,
                            headers=(("proxy-authorization", access.proxy_authorization),),
                            body=path.encode(),
                        )
                        return await completed(outer, identifier)

                    original = await phase_access()
                    phases = [original]
                    async with outer_client(original) as live:
                        await live.send(
                            1,
                            method="POST",
                            authority=f"api.test:{peer.port}",
                            path="/run/live",
                            headers=(("proxy-authorization", original.access.proxy_authorization),),
                            body=b"original-effect",
                        )
                        await live.receive_until(lambda: bool(live.responses[1]["body"]))
                        assert live.responses[1]["status"] == 200 and not release.is_set()

                        async def setup(recheck):
                            assert owner.phase == Phase.SETUP
                            await live.receive_until(lambda: live.closed)
                            assert live.closed
                            await await_audit(owner, {audited("/run/live", "unknown")})
                            release.set()
                            current = await phase_access()
                            phases.append(current)
                            assert current.access.admission.phase == Phase.SETUP
                            async with outer_client(current) as outer:
                                assert (await send(outer, 1, original.access, "/run/live"))[
                                    "status"
                                ] == 407
                                assert (await send(outer, 3, current.access, "/run/denied"))[
                                    "status"
                                ] == 403
                                assert (await send(outer, 5, current.access, "/setup/install"))[
                                    "status"
                                ] == 200
                            recheck()
                            return 0

                        async def restart():
                            phases.append(await phase_access())

                        await owner.maintain(
                            operation_id="h2-runtime-maintenance",
                            preflight=lambda: None,
                            quiesce=done,
                            setup=setup,
                            cleanup_processes=done,
                            apply_run_policy=done,
                            start_consumers=restart,
                        )
                    current = phases[2]
                    assert owner.phase == current.access.admission.phase == Phase.RUN
                    async with outer_client(current) as outer:
                        assert (await send(outer, 1, phases[1].access, "/setup/install"))[
                            "status"
                        ] == 407
                        assert (await send(outer, 3, current.access, "/setup/denied"))[
                            "status"
                        ] == 403
                        assert (await send(outer, 5, current.access, "/run/final"))["status"] == 200
                    assert len({phase.access.admission.epoch for phase in phases}) == 3
                    assert len({phase.access.proxy_authorization for phase in phases}) == 3
                    assert [request["headers"][":path"] for request in peer.requests] == [
                        "/run/live",
                        "/setup/install",
                        "/run/final",
                    ]
                    assert all(request["alpn"] == "h2" for request in peer.requests)
            finally:
                await controls.aclose()
