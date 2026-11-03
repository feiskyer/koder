"""Controlled Cloudflare protocol and SDK paths, without an external account."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import struct
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from agents.extensions.sandbox.cloudflare import (
    CloudflareSandboxClient,
    CloudflareSandboxClientOptions,
)
from agents.sandbox import Manifest
from agents.sandbox.types import User

from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.cloudflare_bridge.launcher import (
    filter_program,
    install_filter,
    read_configuration,
)
from koder_agent.harness.sandbox.cloudflare_control import (
    PROTOCOL,
    WORKLOAD_USER,
    CloudflareStdioProcess,
    prepare_cloudflare_plan,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy

ASSETS = Path(__file__).parents[3] / "koder_agent/harness/sandbox/cloudflare_bridge"


class LiveFrames(httpx.AsyncByteStream):
    def __init__(self, frames, release):
        self.frames, self.release = frames, release

    async def __aiter__(self):
        size = 5 + struct.unpack(">I", self.frames[1:5])[0]
        yield self.frames[:size]
        await self.release.wait()
        yield self.frames[size:]


class Provider:
    def __init__(self):
        self.calls = []
        self.record = None
        self.input = bytearray()
        self.namespace = "native-namespace"
        self.deployment = "deployment-one"
        self.delete_error = False
        self.stdout = b"\x00\xff\xce\xb1"
        self.exit_code = 17
        self.live_stream = False
        self.release_stream = asyncio.Event()
        self.exit_statuses = []
        self.first_status = asyncio.Event()
        self.eof_error = False

    def response(self, value=None, *, status=200, **kwargs):
        return httpx.Response(
            status, json=value, headers={"X-Koder-Namespace": self.namespace}, **kwargs
        )

    def handle(self, request):
        self.calls.append(request)
        if request.url.path.endswith("/capabilities"):
            return self.response(
                {
                    "protocol": PROTOCOL,
                    "namespace": self.namespace,
                    "deployment": self.deployment,
                    "network": "host_tools",
                    "scheduling": "default",
                    "expiry": "durable-object-alarm",
                    "stdio": True,
                    "resources": {"cpu": 2, "memory_mib": 1024},
                }
            )
        owner = request.headers["X-Koder-Owner"]
        if request.url.path.endswith("/create"):
            value = json.loads(request.content)
            self.record = {
                "protocol": PROTOCOL,
                "owner": owner,
                "boot": "boot-one",
                "deployment": self.deployment,
                "phase": "running",
                "running": True,
                "expires_at": value["expires_at"],
                "resources": {"cpu": 2, "memory_mib": 1024},
                "runtime": {
                    "network": "socketpair-only",
                    "process_domain": "cgroup-v2",
                    "seccomp": "2",
                    "no_new_privs": "1",
                    "capabilities": "0",
                    "architecture": "x86_64",
                    "python_sha256": "a" * 64,
                },
            }
            return self.response(self.record)
        if request.url.path.endswith("/processes"):
            frames = b"".join(
                struct.pack(">BI", channel, len(data)) + data
                for channel, data in [
                    (1, self.stdout),
                    (2, b"stderr\n"),
                    (3, struct.pack(">i", self.exit_code)),
                ]
            )
            return httpx.Response(
                200,
                **(
                    {"stream": LiveFrames(frames, self.release_stream)}
                    if self.live_stream
                    else {"content": frames}
                ),
                headers={
                    "X-Koder-Protocol": PROTOCOL,
                    "X-Koder-Process": "1a-2b",
                    "X-Koder-Namespace": self.namespace,
                },
            )
        if request.url.path.endswith("/stdin"):
            if request.method == "POST":
                self.input.extend(request.content)
            elif self.eof_error:
                return self.response({"error": "old process already exited"}, status=500)
            return self.response(status=204)
        if "/processes/" in request.url.path:
            if request.method == "GET":
                self.first_status.set()
                return self.response(
                    {"exit_code": self.exit_statuses.pop(0) if self.exit_statuses else 17}
                )
            return self.response(status=204)
        if request.url.path.endswith("/seal"):
            return self.response({"stopped": True})
        if request.url.path.endswith("/lease"):
            self.record["expires_at"] = json.loads(request.content)["expires_at"]
            return self.response(self.record)
        if request.method == "DELETE":
            if self.delete_error:
                return self.response({"error": "unconfirmed"}, status=500)
            self.record.update(phase="closed", running=False)
        return self.response(self.record)


async def configured(monkeypatch, **settings):
    policy = SandboxPolicy.from_config(
        {"version": 1, "enabled": True, "backend": "cloudflare", **settings}
    )
    plan, adapter = prepare_backend_plan(policy, SimpleNamespace(backend="cloudflare"))
    client, options = adapter.configure(
        CloudflareSandboxClient(),
        CloudflareSandboxClientOptions("https://bridge.test", "synthetic-key"),
        Manifest(root="/workspace"),
    )
    await adapter.http.aclose()
    provider = Provider()
    adapter.http = httpx.AsyncClient(
        base_url=options.worker_url,
        transport=httpx.MockTransport(provider.handle),
        headers={"Authorization": "Bearer synthetic-key"},
        trust_env=False,
    )
    return adapter, client, options, provider


@pytest.mark.asyncio
async def test_native_contract_precedes_sdk_inputs_and_owned_account_is_not_created_twice(
    monkeypatch,
):
    adapter, client, options, provider = await configured(monkeypatch)
    try:
        session = await client.create(
            manifest=Manifest(users=(User(name=WORKLOAD_USER),)), options=options
        )
        assert provider.calls[0].url.path.endswith("/capabilities")
        assert provider.calls[1].url.path.endswith("/create")
        assert not session._inner._workspace_state_preserved_on_start()

        async def existing(*argv):
            if argv[0] == "useradd":
                raise RuntimeError("workload user already exists")

        monkeypatch.setattr(session._inner, "_exec_checked_nonzero", existing)
        monkeypatch.setattr(session._inner, "mkdir", AsyncMock())
        await session._inner._start_workspace()
        assert session.state.koder_boot == "boot-one"
        monkeypatch.setattr(
            session._inner, "_validate_path_access", AsyncMock(return_value=Path("/workspace/file"))
        )
        provider.stdout, provider.exit_code = b"abc", 0
        assert await session.read_bounded(Path("/workspace/file"), max_bytes=3) == b"abc"
        assert all(request.url.path.startswith("/koder-control/v1/") for request in provider.calls)
        assert (await adapter.verify(None))[0].enforced
        with pytest.raises(BackendControlError, match="replayed"):
            await adapter.allocate()
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_stdio_has_exact_byte_channels_stdin_eof_and_observed_exit(monkeypatch):
    adapter, client, options, provider = await configured(monkeypatch)
    try:
        await adapter.allocate()
        provider.live_stream = True
        process = CloudflareStdioProcess(
            adapter,
            cwd="/workspace",
            user="workload",
            env={"HOME": "/home/koder-workload"},
            timeout=None,
        )
        await process.start(["server"])
        await process.write(b"input\x00\xff")
        provider.exit_statuses = [None, None, 17]
        provider.eof_error = True
        adapter.plan = replace(adapter.plan, policy_digest="next-phase-plan")
        process.close_stdin()
        waiting = asyncio.create_task(process.wait())
        await asyncio.wait_for(provider.first_status.wait(), timeout=1)
        assert not waiting.done()
        assert await asyncio.wait_for(waiting, timeout=1) == 17
        first = await asyncio.wait_for(process.read(2), timeout=0.5)
        assert first == ("stdout", b"\x00\xff")
        assert not provider.release_stream.is_set()
        provider.release_stream.set()
        output = [first]
        while (part := await process.read(2)) is not None:
            output.append(part)
        assert (
            b"".join(data for channel, data in output if channel == "stdout") == b"\x00\xff\xce\xb1"
        )
        assert b"".join(data for channel, data in output if channel == "stderr") == b"stderr\n"
        assert await process.wait() == 17 and provider.input == b"input\x00\xff"
        sent = json.loads(
            next(
                request.content
                for request in provider.calls
                if request.url.path.endswith("/processes")
            )
        )
        assert sent["timeout"] is None and sent["user"] == "workload"
        await process.aclose()
        assert not any(request.url.path.endswith("/seal") for request in provider.calls)
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["deadline", "revoke"])
async def test_header_opening_deadline_retains_unknown_launch_until_owner_cleanup(
    monkeypatch, stop
):
    adapter, _, _, provider = await configured(monkeypatch)
    entered, release, settled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = adapter.http.send
    process = CloudflareStdioProcess(
        adapter, cwd="/workspace", user="workload", env={}, timeout=None
    )
    starting = None

    async def delayed(request, **kwargs):
        if request.url.path.endswith("/processes"):
            entered.set()
            try:
                await release.wait()
            finally:
                settled.set()
        return await original(request, **kwargs)

    try:
        await adapter.allocate()
        monkeypatch.setattr(
            "koder_agent.harness.sandbox.cloudflare_control._PROCESS_OPEN_TIMEOUT",
            0.03 if stop == "deadline" else 20,
        )
        monkeypatch.setattr(adapter.http, "send", delayed)
        starting = asyncio.create_task(process.start(["server"]))
        await asyncio.wait_for(entered.wait(), timeout=1)
        opening = process._opening_task
        if stop == "revoke":
            process.revoke()
        done, _ = await asyncio.wait({starting}, timeout=0.3)
        assert starting in done, "owned opening task has no effective internal deadline"
        with pytest.raises(TimeoutError if stop == "deadline" else asyncio.CancelledError):
            await starting
        if stop == "revoke":
            assert opening.cancelled()
        assert settled.is_set() and process.response is None
        with pytest.raises(BackendControlError, match="replayed"):
            await process.start(["server"])
        with pytest.raises(BackendControlError, match="outcome is unknown"):
            await process.wait()
        with pytest.raises(BackendControlError, match="owner cleanup"):
            await process.aclose()
        provider.record.update(phase="closed", running=False)
        assert await process.wait() is None
        await process.aclose()
    finally:
        release.set()
        if starting is not None:
            await asyncio.gather(starting, return_exceptions=True)
        await adapter.aclose()


@pytest.mark.asyncio
async def test_cleanup_retains_failure_and_rejects_namespace_or_owner_change(monkeypatch):
    adapter, _, _, provider = await configured(monkeypatch)
    try:
        await adapter.allocate()
        context = {**await adapter.allocation_context(), **adapter.allocation_identity()}
        other = {**context, "owner": "0" * 32}
        assert (
            await adapter.terminate_by_owner(adapter.owner, expected_context=other)
        ).status == "unconfirmed"
        assert not any(request.method == "DELETE" for request in provider.calls)
        provider.delete_error = True
        assert (
            await adapter.terminate_by_owner(adapter.owner, expected_context=context)
        ).status == "unconfirmed"
        provider.delete_error = False
        assert (
            await adapter.terminate_by_owner(adapter.owner, expected_context=context)
        ).status == "confirmed-deleted"
        provider.namespace = "different-namespace"
        with pytest.raises(BackendControlError, match="namespace"):
            await adapter._inspect()
    finally:
        await adapter.aclose()


def evaluate(program, architecture, number, family):
    data = {0: number, 4: architecture, 16: family}
    accumulator, index = 0, 0
    while True:
        code, yes, no, value = program[index]
        index += 1
        if code == 0x20:
            accumulator = data[value]
        elif code == 0x15:
            index += yes if accumulator == value else no
        elif code == 0x45:
            index += yes if accumulator & value else no
        elif code == 0x05:
            index += value
        elif code == 0x06:
            return value


def test_workload_filter_covers_native_compat_abis_and_installation_failure():
    for machine, architecture, socket_call in (
        ("x86_64", 0xC000003E, 41),
        ("aarch64", 0xC00000B7, 198),
    ):
        program = filter_program(machine)
        assert evaluate(program, architecture, socket_call, 1) != 0x7FFF0000
        pair_call = 53 if machine == "x86_64" else 199
        assert evaluate(program, architecture, pair_call, 1) == 0x7FFF0000
        assert evaluate(program, architecture, socket_call, 2) & 0xFFFF0000 == 0x00050000
        assert evaluate(program, architecture, socket_call | 0x40000000, 1) != 0x7FFF0000
        assert evaluate(program, 0x40000003, socket_call, 1) == 0x80000000
        assert all(evaluate(program, architecture, nr, 1) != 0x7FFF0000 for nr in (425, 426, 427))
    with pytest.raises(RuntimeError, match="architecture"):
        filter_program("unknown")
    calls = []

    def prctl(*args):
        calls.append(args[0])
        return -1 if args[0] == 22 else 0

    with pytest.raises(RuntimeError, match="installation failed"):
        install_filter(prctl, "x86_64")
    assert calls == [38, 22]


def test_launcher_consumes_only_private_configuration_prefix():
    configuration = {
        "argv": ["program"],
        "cwd": "/workspace",
        "env": {"PRIVATE_VALUE": "secret\nvalue"},
    }
    application = b"application\n\x00\xff"
    reader, writer = os.pipe()
    try:
        os.write(writer, json.dumps(configuration).encode() + b"\n" + application)
        os.close(writer)
        writer = None
        assert read_configuration(reader) == configuration
        assert os.read(reader, len(application) + 1) == application
    finally:
        os.close(reader)
        if writer is not None:
            os.close(writer)


def test_protocol_has_no_hard_native_ttl_or_transparent_network_fallback():
    for values in ({"limits": {"requireNativeExpiry": True}}, {"network": {"transport": "proxy"}}):
        policy = SandboxPolicy.from_config(
            {"version": 1, "enabled": True, "backend": "cloudflare", **values}
        )
        with pytest.raises(BackendControlError):
            prepare_cloudflare_plan(policy, policy.enhancement)


def test_worker_protocol_lifecycle_and_raw_streams(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the Worker upgrade contract")
    code = (ASSETS / "control.ts").read_text()
    code = code.replace(
        'import { Sandbox } from "@cloudflare/sandbox";',
        """
class Sandbox<Env> {
  ctx; env;
  constructor(ctx, env) { this.ctx = ctx; this.env = env; }
  deleteSchedules() {} async schedule() {} renewActivityTimeout() {}
  async fetch() { return new Response('legacy'); }
}
""",
    )
    code = code.replace(
        'import launcher from "./launcher.py";', "const launcher = 'synthetic launcher';"
    )
    code = code.replace(
        'import processDomain from "../process_domain.py";',
        "const processDomain = 'synthetic domain';",
    )
    target = tmp_path / "bridge.ts"
    target.write_text(code)
    script = tmp_path / "check.mjs"
    script.write_text(r"""
import assert from 'node:assert/strict';
import { KoderSandbox, withKoderControl, PROTOCOL } from './bridge.ts';
let starts=0, destroys=0, running=false, labels={}, failDelete=false, input=[], nativeCalls=[], launchConfig,seals=0,hangOpen=false,openingAborted=false,resolveOpen,lateKilled=0;
const secret='synthetic-private-value\nsecond-line';
const storage=new Map();
const native={
  start(options) { assert.equal(options.enableInternet,false); starts++; running=true; labels=options.labels; },
  async inspect() { return running ? {image:'fixed-image',labels} : null; },
  async destroy() { destroys++; if(failDelete) throw Error('delete failed'); running=false; },
  async exec(argv,options) {
    assert.equal(options.user,'0:0'); assert.equal(options.env.HOME,'/root');
    nativeCalls.push({argv,env:options.env});
    if(argv[2]?.endsWith('/process_domain.py') && argv[3]==='seal') seals++;
    if(argv[2]?.endsWith('/launch.py')) assert.equal(argv.length,3);
    if(options.stdin==='pipe' && hangOpen) {
      options.signal.addEventListener('abort',()=>openingAborted=true,{once:true});
      return await new Promise(resolve=>resolveOpen=()=>resolve({kill(){lateKilled++;}}));
    }
    if(options.stdin==='pipe') {
      let out,err,exit,prefix=[],configured=false;
      const stdout=new ReadableStream({start(c){out=c; c.enqueue(new Uint8Array([0,255,206,177]));}});
      const stderr=new ReadableStream({start(c){err=c; c.enqueue(new TextEncoder().encode('stderr\n'));}});
      return {pid:42,stdout,stderr,exitCode:new Promise(r=>exit=r),kill(){out.close();err.close();exit(137);},
        stdin:new WritableStream({write(data){for(const byte of data){if(configured)input.push(byte);else if(byte===10){launchConfig=JSON.parse(new TextDecoder().decode(new Uint8Array(prefix)));configured=true;}else prefix.push(byte);}},close(){assert.ok(configured);out.close();err.close();exit(17);}})};
    }
    if(argv[2]?.endsWith('/launch.py')) {const header=await new Response(options.stdin).text();assert.ok(header.endsWith('\n'));assert.equal(JSON.parse(header).cwd,'/');}
    const value=argv[2]?.endsWith('/process_domain.py') ? {path:argv[4],populated:false} : argv.join(' ').includes('cpu.max') ? {cpu:2,memory_mib:1024} : {network:'socketpair-only',process_domain:'cgroup-v2',seccomp:'2',no_new_privs:'1',capabilities:'0',architecture:'x86_64'};
    return {async output(){return {stdout:new TextEncoder().encode(JSON.stringify(value)).buffer,stderr:new ArrayBuffer(0),exitCode:0}}};
  }
};
const ctx={container:native,storage:{async get(key){return structuredClone(storage.get(key));},async put(key,value){storage.set(key,structuredClone(value));}}};
const env={SANDBOX_API_KEY:'synthetic',KODER_RESOURCE_CPU:'2',KODER_RESOURCE_MEMORY_MIB:'1024',VERSION:{id:'deployment-one'}};
const instance=new KoderSandbox(ctx,env);
env.Sandbox={idFromName(name){return {toString(){return 'namespace-'+name;}};},get(){return {fetch:r=>instance.fetch(r)};}};
const worker=withKoderControl({fetch(){return new Response('legacy');}});
const owner='a'.repeat(32);
const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(owner)))).map(v=>v.toString(16).padStart(2,'0')).join('');
const url='https://worker.test/koder-control/v1/sandboxes/koder-'+digest.slice(0,32);
const call=(method,path='',data,authorized=true)=>worker.fetch(new Request(url+path,{method,headers:{Authorization:authorized?'Bearer synthetic':'bad','X-Koder-Owner':owner},body:data instanceof Uint8Array?data:data===undefined?undefined:JSON.stringify(data)}),env,{});
assert.equal((await call('GET','',undefined,false)).status,401);
assert.equal((await (await call('GET')).json()).phase,'absent');assert.equal(starts,0);
const control={sequence:1,epoch:0,phase:'STARTING'};
const request={expires_at:Date.now()+30000,absolute_expires_at:null,resources:{cpu:2,memory_mib:1024,pids:null},control};
assert.equal((await call('POST','/create',request)).status,200);assert.equal(starts,1);
assert.equal((await call('POST','/create',request)).status,200);assert.equal(starts,1);
async function communicate(timeout) {
input=[];
const response=await call('POST','/processes',{argv:['server'],cwd:'/workspace',user:'workload',env:{HOME:'/home/koder-workload',PRIVATE_VALUE:secret},timeout,control});
assert.equal(response.status,200);const id=response.headers.get('X-Koder-Process');
const received=response.arrayBuffer();
assert.equal((await call('POST','/processes/'+id+'/stdin',new Uint8Array([0,255]))).status,204);
assert.equal((await call('DELETE','/processes/'+id+'/stdin')).status,204);
const frames=new Uint8Array(await received);let offset=0,stdout=[],stderr=[],exit;
while(offset<frames.length){let channel=frames[offset],size=new DataView(frames.buffer).getUint32(offset+1);offset+=5;let data=frames.slice(offset,offset+size);offset+=size;if(channel===1)stdout.push(...data);if(channel===2)stderr.push(...data);if(channel===3)exit=new DataView(data.buffer).getInt32(0);}
assert.deepEqual(stdout,[0,255,206,177]);assert.deepEqual(input,[0,255]);assert.equal(exit,17);
assert.equal(launchConfig.env.PRIVATE_VALUE,secret);
assert.equal(launchConfig.cgroup,'/sys/fs/cgroup/koder-'+digest.slice(0,32));
assert.ok(!JSON.stringify(nativeCalls).includes('synthetic-private-value'));
return id;
}
await communicate(5);
const oldId=await communicate(null);
const pending=await call('POST','/processes',{argv:['server'],cwd:'/workspace',user:'workload',env:{},timeout:null,control});
const pendingId=pending.headers.get('X-Koder-Process');
assert.equal((await call('POST','/lease',{expires_at:Date.now()+30000,control:{sequence:2,epoch:1,phase:'RUN'}})).status,200);
assert.equal((await (await call('POST','/seal',{control})).json()).stale,true);
const sealedBefore=seals;
assert.equal((await call('DELETE','/processes/'+oldId)).status,204);
assert.equal((await call('DELETE','/processes/'+pendingId)).status,409);
assert.equal(seals,sealedBefore);
await pending.body.cancel();
const originalTimeout=globalThis.setTimeout;
globalThis.setTimeout=(callback,delay,...args)=>originalTimeout(callback,delay===20000?30:delay,...args);
hangOpen=true;
const failedOpen=await call('POST','/processes',{argv:['server'],cwd:'/workspace',user:'workload',env:{},timeout:null,control:{sequence:2,epoch:1,phase:'RUN'}});
assert.equal(failedOpen.status,500);assert.equal(openingAborted,true);
assert.equal((await (await call('GET')).json()).phase,'closing');
failDelete=true;assert.equal((await call('DELETE')).status,500);assert.equal((await (await call('GET')).json()).phase,'closing');
failDelete=false;assert.equal((await call('DELETE')).status,200);assert.equal(running,false);
assert.equal((await call('POST','/create',request)).status,409);assert.equal(starts,1);
assert.equal((await (await call('GET')).json()).phase,'closed');assert.equal(starts,1);
resolveOpen();await new Promise(resolve=>originalTimeout(resolve,0));assert.equal(lateKilled,1);
globalThis.setTimeout=originalTimeout;
console.log('Worker lifecycle/stdio contract passed');
""")
    result = subprocess.run(
        [node, "--experimental-strip-types", str(script)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "Worker lifecycle/stdio contract passed" in result.stdout
