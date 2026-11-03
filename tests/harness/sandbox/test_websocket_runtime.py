"""Real WebSocket runtime maintenance; the backend fixture is not Docker acceptance."""

from __future__ import annotations

import asyncio
import json
import ssl
from contextlib import AsyncExitStack
from types import SimpleNamespace

import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.frames import OP_TEXT

from koder_agent.harness.sandbox.control import Phase, SandboxControlRuntime
from koder_agent.harness.sandbox.egress import EgressGate
from tests.harness.sandbox.test_egress import MemoryVault, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_gateway_runtime import loopback
from tests.harness.sandbox.test_http2_proxy import audited, await_audit
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_websocket_gateway import (
    close_frames,
    extended_client,
    extended_connect,
    flush_frames,
    frame_stream,
    gateway_client,
    receive_frame,
)
from tests.harness.sandbox.test_websocket_proxy import request_events, websocket_peer


@pytest.mark.asyncio
async def test_maintenance_closes_old_websockets_and_rebinds_phase_specific_routes(
    binding, tls_contexts, tmp_path, monkeypatch
):
    async with websocket_peer(tls_contexts[0]) as peer:
        policy = {
            **network(peer.port, methods=["GET", "CONNECT"], pathPrefixes=["/run"]),
            "setup": network(peer.port, methods=["GET", "CONNECT"], pathPrefixes=["/setup"]),
            "transport": "proxy",
            "gatewayRules": ["api"],
        }
        async with owner_for(tmp_path, network=policy) as owner:
            controls = SandboxControlRuntime()
            controls._egress = EgressGate(
                MemoryVault(),
                ssl_context=tls_contexts[1],
                websocket_ssl_context=ssl.create_default_context(cafile=str(tmp_path / "cert.pem")),
                resolver=loopback,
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
                        values = json.loads(
                            (await runtime.phase_environment())["KODER_GATEWAY_ROUTES"]
                        )["api"]
                        return SimpleNamespace(**values)

                    before = await route()
                    phases = [before]
                    frontend = SimpleNamespace(
                        route=before, gateway=proxy, endpoint=await proxy.start()
                    )

                    async def check_phase(access, previous, allowed, denied):
                        # Reject the old identity both intact and when either its
                        # route or token is paired with the current identity.
                        rejected = (
                            (previous, allowed, {401, 403}),
                            (
                                SimpleNamespace(base_url=access.base_url, headers=previous.headers),
                                allowed,
                                {401, 403},
                            ),
                            (
                                SimpleNamespace(base_url=previous.base_url, headers=access.headers),
                                allowed,
                                {401, 403},
                            ),
                            (access, denied, {403}),
                        )
                        for candidate, path, statuses in rejected:
                            with pytest.raises(InvalidStatus) as error:
                                async with gateway_client(
                                    frontend, path + "/denied", route=candidate
                                ):
                                    pytest.fail("A stale or phase-denied WebSocket was accepted")
                            assert error.value.response.status_code in statuses
                        async with gateway_client(
                            frontend, allowed + "/h1-new", route=access
                        ) as client:
                            message = allowed + " h1"
                            await client.send(message)
                            assert await client.recv() == message
                            await client.close(code=1000)
                        async with extended_client(frontend) as client:
                            for identifier, (candidate, path, statuses) in zip(
                                (1, 3, 5, 7), rejected, strict=True
                            ):
                                assert (
                                    await extended_connect(
                                        client,
                                        identifier,
                                        frontend,
                                        path + "/denied",
                                        route=candidate,
                                    )
                                    in statuses
                                )
                            assert (
                                await extended_connect(
                                    client, 9, frontend, allowed + "/h2-new", route=access
                                )
                                == 200
                            )
                            stream = frame_stream(9)
                            message = (allowed + " h2").encode()
                            stream.protocol.send_text(message)
                            await flush_frames(client, stream)
                            assert (await receive_frame(client, stream, OP_TEXT)).data == message
                            await close_frames(client, stream)

                    async with AsyncExitStack() as consumers, asyncio.timeout(15):
                        old_h1 = await consumers.enter_async_context(
                            gateway_client(frontend, "run/h1-old")
                        )
                        old_h2 = await consumers.enter_async_context(extended_client(frontend))
                        assert await extended_connect(old_h2, 1, frontend, "run/h2-old") == 200
                        old_stream = frame_stream(1)
                        await old_h1.send("first h1 mutation")
                        assert await old_h1.recv() == "first h1 mutation"
                        old_stream.protocol.send_text(b"first h2 mutation")
                        await flush_frames(old_h2, old_stream)
                        assert (
                            await receive_frame(old_h2, old_stream, OP_TEXT)
                        ).data == b"first h2 mutation"

                        async def setup(recheck):
                            assert owner.phase == Phase.SETUP
                            with pytest.raises(ConnectionClosed):
                                await old_h1.recv()
                            await old_h1.wait_closed()
                            assert old_h1.close_code != 1000
                            await old_h2.receive_until(lambda: old_h2.closed)
                            assert old_h2.closed
                            for _ in range(2):
                                entry = await peer.closed.get()
                                assert entry.connection.close_code != 1000
                            events = await await_audit(
                                owner,
                                {
                                    audited("/run/h1-old", "unknown"),
                                    audited("/run/h2-old", "unknown"),
                                },
                            )
                            for path in ("/run/h1-old", "/run/h2-old"):
                                receipt = request_events(events, path)
                                assert [event["result"] for event in reversed(receipt)] == [
                                    "begin",
                                    "unknown",
                                ]
                                assert len({event["operation_id"] for event in receipt}) == 1
                            access = await route()
                            phases.append(access)
                            await check_phase(access, before, "setup", "run")
                            recheck()
                            return 0

                        async def restart():
                            assert owner.phase == Phase.RUN
                            access = await route()
                            phases.append(access)
                            await check_phase(access, phases[1], "run", "setup")

                        result = await owner.maintain(
                            operation_id="websocket-maintenance",
                            preflight=lambda: None,
                            quiesce=done,
                            setup=setup,
                            cleanup_processes=done,
                            apply_run_policy=done,
                            start_consumers=restart,
                        )
                        assert result.stage == "complete" and result.setup_outcome == "success"
                    assert len({access.base_url for access in phases}) == 3
                    assert len({next(iter(access.headers.values())) for access in phases}) == 3
                    assert [(entry.request.path, entry.messages) for entry in peer.requests] == [
                        ("/run/h1-old", ["first h1 mutation"]),
                        ("/run/h2-old", ["first h2 mutation"]),
                        ("/setup/h1-new", ["setup h1"]),
                        ("/setup/h2-new", ["setup h2"]),
                        ("/run/h1-new", ["run h1"]),
                        ("/run/h2-new", ["run h2"]),
                    ]
                    events = await await_audit(
                        owner,
                        {
                            audited("/setup/h1-new", "success"),
                            audited("/setup/h2-new", "success"),
                            audited("/run/h1-new", "success"),
                            audited("/run/h2-new", "success"),
                        },
                    )
                    for path in ("/run/h1-old", "/run/h2-old"):
                        receipt = request_events(events, path)
                        assert [event["result"] for event in reversed(receipt)] == [
                            "begin",
                            "unknown",
                        ]
                        assert len({event["operation_id"] for event in receipt}) == 1
            finally:
                await controls.aclose()
