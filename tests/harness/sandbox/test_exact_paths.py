"""Wire-exact path grants do not extend existing prefix or ancestor authority."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from koder_agent.harness.sandbox.authority import AuthorityBound
from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, RequestIntent
from tests.harness.sandbox.test_egress import MemoryVault, loopback, network, owner_for, upstream
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts

EXACT = "/@koder-test%2fprobe"


def exact_network(port):
    return network(port, methods=["GET"], exactPaths=[EXACT], queryKeys=[])


@pytest.mark.asyncio
async def test_wire_path_and_audit_digest_remain_exact(tls_contexts, tmp_path):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=exact_network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            try:
                reply = await gate.send(
                    owner, RequestIntent("GET", f"https://api.test:{port}{EXACT}")
                )
                assert reply.status == 200 and seen[0][0].target == EXACT.encode()
                events = await owner.audit.recent(
                    owner.identity.owner_id, owner.identity.generation
                )
                success = [
                    event
                    for event in events
                    if event["kind"] == "network_request" and event["result"] == "success"
                ]
                assert len(success) == 1
                assert success[0]["path_digest"] == hashlib.sha256(EXACT.encode()).hexdigest()
                for path in (
                    "/@koder-test%2fother",
                    "/@koder-test%2Fprobe",
                    EXACT + "/",
                    EXACT + "/child",
                    "/@koder-test/probe",
                    "/@koder-test%252fprobe",
                    "/@koder-test%2f../secret",
                    "/@koder-test%2fprobe?unexpected=1",
                ):
                    with pytest.raises(EgressDeniedError):
                        await gate.send(
                            owner, RequestIntent("GET", f"https://api.test:{port}{path}")
                        )
                assert len(seen) == 1
            finally:
                await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("parent", ["exact", "unrestricted", "prefix", "deny", "disabled"])
async def test_encoded_paths_require_matching_authority_at_every_layer(
    tls_contexts, tmp_path, parent
):
    async with upstream(tls_contexts[0]) as (port, seen):
        policy = exact_network(port)
        if parent == "unrestricted":
            policy = network(port)
        elif parent == "prefix":
            policy = network(port, pathPrefixes=["/"])
        elif parent == "deny":
            policy["deniedHosts"] = ["api.test"]
        elif parent == "disabled":
            policy = {"mode": "disabled"}
        bound = AuthorityBound(
            "parent",
            parse_sandbox_config(
                {
                    "version": 1,
                    "enabled": True,
                    "network": policy,
                }
            ),
        )
        async with owner_for(tmp_path, network=exact_network(port)) as owner:
            owner.plan = replace(owner.plan, authority_bounds=(bound,))
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            try:
                intent = RequestIntent("GET", f"https://api.test:{port}{EXACT}")
                if parent == "exact":
                    assert (await gate.send(owner, intent)).status == 200
                    assert seen[0][0].target == EXACT.encode()
                else:
                    with pytest.raises(EgressDeniedError):
                        await gate.send(owner, intent)
                    assert not seen
            finally:
                await gate.aclose()


@pytest.mark.asyncio
async def test_exact_path_alone_prevents_selective_tunnel_downgrade(tmp_path):
    policy = network(443, exactPaths=[EXACT])
    policy.update(transport="proxy", tlsInspection="selective")
    async with owner_for(tmp_path, network=policy) as owner:
        gate = EgressGate(MemoryVault())
        try:
            assert not gate.can_tunnel(owner, "api.test:443", owner.capture())
        finally:
            await gate.aclose()
