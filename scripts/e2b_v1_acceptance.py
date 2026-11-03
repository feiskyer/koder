#!/usr/bin/env python3
"""Real E2B v1 receipt: pristine SETUP replacement, deadlines and owned cleanup."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import e2b_workspace_acceptance as harness

LIFECYCLE_ONLY = False


async def native_child(path, owner):
    """Create via the production adapter, then die without host cleanup/renewal."""
    from agents.extensions.sandbox.e2b import E2BSandboxClient, E2BSandboxClientOptions
    from agents.sandbox import Manifest

    from koder_agent.harness.sandbox.backend_control import prepare_backend_plan
    from koder_agent.harness.sandbox.policy import SandboxPolicy

    policy = SandboxPolicy.from_config({"enabled": True, "version": 1, "backend": "e2b"})
    _, adapter = prepare_backend_plan(policy, SimpleNamespace(backend="e2b"))
    client, options = adapter.configure(
        E2BSandboxClient(),
        E2BSandboxClientOptions(sandbox_type="e2b", timeout=15, metadata={harness.LABEL: owner}),
        Manifest(),
    )
    await client.create(manifest=Manifest(), options=options)
    sandbox = adapter.sandbox
    await sandbox.commands.run("sleep 180", background=True, timeout=0, request_timeout=10)
    ready = await sandbox.commands.run("printf live", timeout=3, request_timeout=5)
    assert ready.stdout == "live"
    info = await sandbox.get_info(request_timeout=10, retries=0)
    # This disposable envd token stays in a 0600 temporary file, never the receipt.
    payload = {
        "sandbox_id": sandbox.sandbox_id,
        "sandbox_domain": sandbox.sandbox_domain,
        "envd_version": str(sandbox._envd_version),
        "envd_access_token": sandbox._envd_access_token,
        "headers": sandbox.connection_config.headers,
        "end_at": info.end_at.timestamp(),
        "positive_liveness": True,
    }
    with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os._exit(0)


async def verify(base, run_id, report):
    from agents import Runner
    from agents.testing import ScriptedModel, assistant_message, function_call
    from e2b import AsyncSandbox, SandboxNotFoundException, SandboxQuery
    from e2b.connection_config import ConnectionConfig
    from packaging.version import Version

    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.persistence import PermissionStore
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    origin = base / "project"
    harness.seed_project(origin)
    os.chdir(origin)
    history = EnhancedSQLiteSession(f"e2b-v1-{run_id}", db_path=base / "history.sqlite")
    permissions = PermissionService.default(
        workspace_root=origin,
        mode=PermissionMode.BYPASS,
        store=PermissionStore(base / "permissions.json"),
    )

    async def allow(*_):
        return True

    token = set_tool_permission_context(permissions, approver=allow)
    runtimes = []
    allowed = [SimpleNamespace(name=name) for name in ("read_file", "write_file", "run_shell")]

    def passed(name):
        report["checks"].append(name)
        print("PASS " + name, flush=True)

    async def owned():
        pages = AsyncSandbox.list(
            query=SandboxQuery(metadata={harness.LABEL: run_id}), request_timeout=10, retries=0
        )
        values = []
        while pages.has_next:
            items = await pages.next_items()
            assert all(item.metadata.get(harness.LABEL) == run_id for item in items)
            values.extend(items)
        return values

    setup = """from pathlib import Path
import subprocess,time
r=Path('/workspace/repo')
p=r/'setup-count';p.write_text(str(int(p.read_text())+1) if p.exists() else '1')
(r/'setup-boot-id').write_text(Path('/proc/sys/kernel/random/boot_id').read_text())
denied=[]
try:Path('/etc/koder-v1-setup-marker').write_text('synthetic setup root mutation')
except PermissionError:denied.append('etc')
unit='[Unit]\\nDescription=Koder disposable acceptance\\n[Service]\\nType=oneshot\\nExecStart=/bin/sh -c "echo BOOTED >> /workspace/repo/autostart-fired"\\n[Install]\\nWantedBy=multi-user.target\\n'
try:Path('/etc/systemd/system/koder-v1-acceptance.service').write_text(unit)
except PermissionError:denied.append('systemd')
(r/'setup-root-denied').write_text(','.join(denied))
Path('/home/koder-workload/.profile').write_text('echo BOOTED >> /workspace/repo/autostart-fired\\n')
code="from pathlib import Path;import time\\nwhile True:\\n Path('/workspace/repo/writer-count').write_text(str(time.time_ns()))\\n time.sleep(.1)"
subprocess.Popen(['python3','-c',code],start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
time.sleep(.3)
"""
    settings = {
        "enabled": True,
        "version": 1,
        "backend": "e2b",
        "network": {"transport": "host_tools"},
        "memory": {"read": None},
        "limits": {"workspaceTtlSeconds": 900, "workspaceIdleTimeoutSeconds": 100},
        "clientOptions": {"metadata": {harness.LABEL: run_id}},
        "bootstrap": {
            "steps": [
                {
                    "kind": "command",
                    "network": "none",
                    "argv": ["python3", "-c", "exec(" + repr(setup) + ")"],
                }
            ]
        },
    }

    async def workspace(name, config=None):
        report["phase"] = "prepare:" + name
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            allowed_tools=allowed,
            data_root=base / name,
            overrides=config or settings,
        )
        runtimes.append(runtime)
        old = {}
        bootstrap = runtime._run_bootstrap

        async def capture_setup():
            await bootstrap()
            old["control"] = runtime.control
            old["admission"] = runtime.control.capture(setup=True)
            old["deadlines"] = runtime.control.serialize()
            old["sandbox_id"] = (await runtime.workspace.start()).state.sandbox_id

        runtime._run_bootstrap = capture_setup
        seal_policy = runtime._seal_run_policy

        async def capture_seal():
            old["before_final_seal"] = runtime.control.serialize()
            await seal_policy()

        runtime._seal_run_policy = capture_seal
        async with asyncio.timeout(150):
            await runtime.prepare()
        return runtime, old

    async def shell(runtime, code, timeout=20):
        result = await runtime.execute_owned_argv(["python3", "-c", code], timeout=timeout)
        assert result.exit_code == 0, result.stderr.decode(errors="replace")
        return result.stdout.decode()

    try:
        assert not await owned()
        if LIFECYCLE_ONLY:
            config = {
                **settings,
                "bootstrap": {"steps": []},
                "memory": False,
                "limits": {"workspaceIdleTimeoutSeconds": 5, "workspaceTtlSeconds": 180},
                "clientOptions": {**settings["clientOptions"], "timeout": 15},
            }
            active, _ = await workspace("renewal", config)
            started = time.monotonic()
            assert (
                await shell(active, "import time;time.sleep(20);print('renewed')", timeout=40)
                == "renewed\n"
            )
            report["activity_seconds"] = round(time.monotonic() - started, 2)
            assert active.control.phase == Phase.RUN
            passed(
                "20 second real workload outlives the native 15 second lease through activity-bound renewal"
            )
            async with asyncio.timeout(20):
                while active.control.phase != Phase.CLOSED:
                    await asyncio.sleep(0.25)
            assert active.control.stop_result.status == "confirmed-deleted"
            passed(
                "ending real activity restores five second idle expiry and confirmed native deletion"
            )
            report["passed"] = True
            return
        runtime, old = await workspace("main")
        session = await runtime.workspace.start()
        info = await runtime.backend_control.sandbox.get_info(request_timeout=10, retries=0)
        report["effective_compute"] = {
            "template_id": info.template_id,
            "cpu": info.cpu_count,
            "memory_mib": info.memory_mb,
            "internet": info.allow_internet_access,
            "lifecycle": info.lifecycle,
        }
        report["sandbox_ids"] += [old["sandbox_id"], session.state.sandbox_id]
        assert old["sandbox_id"] != session.state.sandbox_id
        for key in ("created_at", "absolute_expires_at"):
            assert runtime.control.serialize()[key] == old["deadlines"][key]
        for key in ("created_at", "absolute_expires_at", "idle_expires_at"):
            assert old["before_final_seal"][key] == old["deadlines"][key]
        with_exception = False
        try:
            old["control"].recheck(old["admission"])
        except ControlDeniedError:
            with_exception = True
        assert with_exception
        report["generation_replaced"] = (
            old["control"].identity.generation != runtime.control.identity.generation
        )
        assert report["generation_replaced"]
        check = json.loads(
            await shell(
                runtime,
                """from pathlib import Path
import json,time
r=Path('/workspace/repo');a=(r/'writer-count').read_text();time.sleep(.5)
print(json.dumps({'root_marker_absent':not Path('/etc/koder-v1-setup-marker').exists(),'unit_absent':not Path('/etc/systemd/system/koder-v1-acceptance.service').exists(),'startup_not_executed':not (r/'autostart-fired').exists(),'boot_changed':(r/'setup-boot-id').read_text()!=Path('/proc/sys/kernel/random/boot_id').read_text(),'writer_stopped':a==(r/'writer-count').read_text(),'setup_once':(r/'setup-count').read_text()=='1'}))
""",
            )
        )
        report["pristine_template"] = check
        assert all(value for key, value in check.items() if key != "boot_changed")
        assert (
            await shell(
                runtime, "from pathlib import Path;print(Path('setup-root-denied').read_text())"
            )
            == "etc,systemd\n"
        )
        passed(
            "malicious SETUP startup unit and detached writer absent after fresh-template replacement"
        )
        passed("new generation revokes old admission and preserves logical deadlines")
        model = ScriptedModel(
            [
                [function_call("exec_command", {"cmd": "cat sample.txt"}, call_id="v1-read")],
                [assistant_message("verified v1 E2B workspace")],
            ]
        )
        agent = runtime.agent(name="E2B v1 acceptance", model=model, tools=runtime.tools)
        result = await Runner.run(
            agent, "Read imported sample", session=history, run_config=await runtime.run_config()
        )
        await runtime.capture_result(result, agent=agent)
        assert "before" in str(model.last_call.input)
        passed("real SandboxAgent Runner executes on the replacement VM")
        privilege = json.loads(
            await shell(
                runtime,
                """import os,json,subprocess,http.client
from pathlib import Path
r={'uid':os.getuid(),'groups':os.getgroups(),'cgroup':Path('/proc/self/cgroup').read_text(),'nnp':[x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('NoNewPrivs:')][0]}
r['sudo_exit']=subprocess.run(['sudo','-n','id'],stdout=subprocess.PIPE,stderr=subprocess.PIPE).returncode
try:Path('/sys/fs/cgroup/cgroup.procs').write_text(str(os.getpid()));r['cgroup_escape']=True
except OSError:r['cgroup_escape']=False
try:
 c=http.client.HTTPConnection('127.0.0.1',49983,timeout=2);c.request('POST','/process.Process/List',body='{}',headers={'Content-Type':'application/json','Authorization':'Basic cm9vdDo='});r['root_api_status']=c.getresponse().status
except OSError:r['root_api_status']=None
print(json.dumps(r))
""",
            )
        )
        report["workload_boundary"] = privilege
        assert (
            privilege["uid"] != 0 and privilege["sudo_exit"] != 0 and not privilege["cgroup_escape"]
        )
        assert runtime.control.identity.generation in privilege["cgroup"]
        assert privilege["nnp"].split()[-1] == "1"
        assert privilege["root_api_status"] in (None, 401, 403)
        passed(
            "workload cgroup and nonroot no-new-privileges resist sudo cgroup escape and unauthenticated root API"
        )
        import shlex

        tool = next(tool for tool in runtime.tools if tool.name == "exec_command")
        pty_code = "import os,pathlib;print('READY',flush=True);input();pathlib.Path('pty-uid').write_text(str(os.getuid()));pathlib.Path('pty-domain').write_text(pathlib.Path('/proc/self/cgroup').read_text())"
        process = json.loads(
            await tool.on_invoke_tool(
                None,
                json.dumps(
                    {
                        "cmd": "python3 -c " + shlex.quote(pty_code),
                        "tty": True,
                        "timeout": 20,
                        "yield_time_ms": 1000,
                    }
                ),
            )
        )
        assert process["session_id"] is not None
        stdin = next(tool for tool in runtime.tools if tool.name == "write_stdin")
        process = json.loads(
            await stdin.on_invoke_tool(
                None,
                json.dumps(
                    {"session_id": process["session_id"], "chars": "\n", "yield_time_ms": 1000}
                ),
            )
        )
        while process["session_id"] is not None:
            process = json.loads(
                await stdin.on_invoke_tool(
                    None,
                    json.dumps(
                        {"session_id": process["session_id"], "chars": "", "yield_time_ms": 1000}
                    ),
                )
            )
        assert process["exit_code"] == 0
        assert (
            await shell(runtime, "from pathlib import Path;print(Path('pty-uid').read_text())")
        ).strip() != "0"
        assert runtime.control.identity.generation in await shell(
            runtime, "from pathlib import Path;print(Path('pty-domain').read_text())"
        )
        passed(
            "PTY stdin stays in the nonroot workload domain and exits without leaving a root shell"
        )
        await shell(
            runtime,
            "import subprocess;subprocess.Popen(['python3','-c',\"import pathlib,time\\nwhile True:\\n pathlib.Path('/workspace/repo/live-counter').write_text(str(time.time_ns()))\\n time.sleep(.03)\"],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL)",
        )
        await asyncio.sleep(0.2)
        await runtime.backend_control.freeze_workload(True)
        first = await runtime.backend_control.sandbox.files.read(
            "/workspace/repo/live-counter", user="root"
        )
        await asyncio.sleep(0.3)
        assert (
            await runtime.backend_control.sandbox.files.read(
                "/workspace/repo/live-counter", user="root"
            )
            == first
        )
        await runtime.backend_control.freeze_workload(False)
        await asyncio.sleep(0.2)
        assert (
            await runtime.backend_control.sandbox.files.read(
                "/workspace/repo/live-counter", user="root"
            )
            != first
        )
        await runtime.backend_control.seal(runtime.workspace)
        passed(
            "kernel freeze holds a real detached writer still during capture; whole-domain kill settles it"
        )
        network = json.loads(
            await shell(
                runtime,
                """import os,json,socket,ssl,http.client
os.environ['RES_OPTIONS']='attempts:1 timeout:1'
r={'host_key_absent':os.getenv('E2B_API_KEY') is None}
try:socket.getaddrinfo('example.com',443);r['dns']=True
except OSError:r['dns']=False
try:
 s=socket.create_connection(('1.1.1.1',443),timeout=2)
 with ssl.create_default_context().wrap_socket(s,server_hostname='one.one.one.one') as t:t.sendall(b'GET / HTTP/1.1\\r\\nHost: one.one.one.one\\r\\n\\r\\n');r['tls']=bool(t.recv(128))
except OSError:r['tls']=False
try:
 c=http.client.HTTPConnection('1.1.1.1',80,timeout=2);c.request('GET','/');r['http']=c.getresponse().status
except OSError:r['http']=None
try:
 s=socket.socket(socket.AF_INET6);s.settimeout(1);s.connect(('2606:4700:4700::1111',443));r['ipv6']=True
except OSError:r['ipv6']=False
try:
 s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.settimeout(1);s.sendto(bytes.fromhex('123401000001000000000000076578616d706c6503636f6d0000010001'),('1.1.1.1',53));r['udp']=bool(s.recv(1024))
except OSError:r['udp']=False
print(json.dumps(r))
""",
            )
        )
        report["network"] = network
        assert network["host_key_absent"] and not any(
            network[k] for k in ("dns", "tls", "ipv6", "udp")
        )
        assert network["http"] in (None, 403, 407)
        passed("actual TLS HTTP DNS IPv6 UDP deny-all with host credential absent")
        await shell(
            runtime, "from pathlib import Path;Path('sample.txt').write_text('after-v1\\n')"
        )
        await runtime.snapshot()
        exported = await runtime.export(["sample.txt"])
        assert exported and (origin / "sample.txt").read_text() == "after-v1\n"
        absolute = runtime.control.absolute_expires_at
        memory_models = iter(
            [
                ScriptedModel(
                    [
                        [
                            function_call(
                                "exec_command",
                                {
                                    "cmd": "id -u > memory-uid.txt; cat /proc/self/cgroup > memory-cgroup.txt"
                                },
                                call_id="memory-domain",
                            )
                        ],
                        [
                            assistant_message(
                                json.dumps(
                                    {
                                        "rollout_slug": "e2b-v1",
                                        "rollout_summary": "Synthetic E2B acceptance",
                                        "raw_memory": "Preserve the isolated synthetic workspace.",
                                    }
                                )
                            )
                        ],
                    ]
                ),
                ScriptedModel(
                    [
                        [
                            function_call(
                                "exec_command",
                                {
                                    "cmd": "printf memory-completed > /workspace/memories/memory_summary.md"
                                },
                                call_id="memory-summary",
                            )
                        ],
                        [assistant_message("Memory summary complete")],
                    ]
                ),
            ]
        )

        async def memory_agent(phase, instructions, output_type=None):
            report["phase"] = "memory-phase-" + str(phase)
            return runtime.agent(
                name="synthetic-memory-" + str(phase),
                instructions=instructions,
                model=next(memory_models),
                tools=runtime.tools,
                output_type=output_type,
                preserve_compaction_context=False,
            )

        runtime.memory._agent = memory_agent
        await runtime.aclose()
        assert runtime.memory.status == "generated"
        restored, _ = await workspace("main")
        assert restored.control.absolute_expires_at == absolute
        assert (
            await shell(restored, "from pathlib import Path;print(Path('setup-count').read_text())")
            == "1\n"
        )
        assert (
            await shell(
                restored, "from pathlib import Path;print(Path('sample.txt').read_text(),end='')"
            )
            == "after-v1\n"
        )
        assert (
            await shell(
                restored,
                "from pathlib import Path;print(Path('memory-uid.txt').read_text(),end='')",
            )
        ).strip() != "0"
        assert "koder-" in await shell(
            restored, "from pathlib import Path;print(Path('memory-cgroup.txt').read_text(),end='')"
        )
        assert (
            await shell(
                restored,
                "from pathlib import Path;print(Path('/workspace/memories/memory_summary.md').read_text())",
            )
            == "memory-completed\n"
        )
        passed(
            "normal close runs real Memory phases inside owned workload domain and snapshots their results"
        )
        passed(
            "export and fresh-template snapshot recovery preserve content without replaying SETUP"
        )
        await restored.aclose()

        idle_settings = {
            **settings,
            "bootstrap": {"steps": []},
            "limits": {"workspaceIdleTimeoutSeconds": 5, "workspaceTtlSeconds": 90},
        }
        active, _ = await workspace("idle", idle_settings)
        await shell(active, "import time;time.sleep(9);print('active-completed')", timeout=20)
        assert active.control.phase == Phase.RUN
        passed("real active command exceeds idle interval without native lease killing it")
        async with asyncio.timeout(20):
            while active.control.phase != Phase.CLOSED:
                await asyncio.sleep(0.25)
        assert active.control.stop_result.status == "confirmed-deleted"
        passed("idle expiry autonomously deletes the VM without stdin polling")

        report["phase"] = "native-expiry-after-process-death"
        child_path = base / "native-child.json"
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            str(Path(__file__).resolve()),
            "--native-child",
            str(child_path),
            run_id,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await child.communicate()
        assert child.returncode == 0, "native child failed: " + str(child.returncode)
        connection = json.loads(child_path.read_text())
        report["sandbox_ids"].append(connection["sandbox_id"])
        handle = AsyncSandbox(
            sandbox_id=connection["sandbox_id"],
            sandbox_domain=connection["sandbox_domain"],
            envd_version=Version(connection["envd_version"]),
            envd_access_token=connection["envd_access_token"],
            connection_config=ConnectionConfig(
                extra_sandbox_headers={
                    "X-Access-Token": connection["envd_access_token"],
                    "E2b-Sandbox-Id": connection["sandbox_id"],
                    "E2b-Sandbox-Port": "49983",
                }
            ),
        )
        observations = []
        stop_at = time.monotonic() + 75
        while time.monotonic() < stop_at:
            try:
                info = await AsyncSandbox.get_info(
                    connection["sandbox_id"], request_timeout=5, retries=0
                )
                state = str(info.state)
            except SandboxNotFoundException:
                state = "absent"
            try:
                command = await handle.commands.run("printf live", timeout=2, request_timeout=3)
                live = command.stdout == "live"
            except Exception:
                live = False
            observations.append(
                {
                    "seconds_after_end_at": round(time.time() - connection["end_at"], 2),
                    "state": state,
                    "command_live": live,
                }
            )
            if state == "absent" and not live:
                break
            await asyncio.sleep(2)
        report["native_expiry"] = observations
        assert observations[-1]["state"] == "absent" and not observations[-1]["command_live"]
        passed(
            "native kill expiry after creating host process abrupt exit, observed by command liveness and API absence"
        )
        report["passed"] = True
    except BaseException as error:
        report["error_type"] = type(error).__name__
        report["error_message"] = str(error)[:1500]
        for value in (
            os.environ.get("E2B_API_KEY"),
            os.environ.get("HTTPS_PROXY"),
            os.environ.get("HTTP_PROXY"),
        ):
            if value:
                report["error_message"] = report["error_message"].replace(value, "[redacted]")
        raise
    finally:
        cleanup = []
        for runtime in runtimes:
            try:
                await runtime.aclose()
            except BaseException as error:
                cleanup.append(type(error).__name__)
            for allocation in runtime._allocation_receipts.values():
                identity = allocation["resource_ids"].get("sandbox_id")
                if identity and identity not in report["sandbox_ids"]:
                    report["sandbox_ids"].append(identity)
        remaining = await owned()
        if remaining:
            report["cleanup_leftovers"] = [item.sandbox_id for item in remaining]
            for item in remaining:
                await AsyncSandbox.kill(item.sandbox_id, request_timeout=10, retries=0)
            cleanup.append("owned leftovers required fallback kill")
        report["cleanup_confirmed"] = not bool(await owned())
        for identity in report["sandbox_ids"]:
            try:
                await AsyncSandbox.get_info(identity, request_timeout=10, retries=0)
                report["cleanup_confirmed"] = False
            except SandboxNotFoundException:
                pass
        if cleanup:
            report["cleanup_errors"] = cleanup
            report["passed"] = False
        elif report["cleanup_confirmed"]:
            passed("all exact tagged disposable VM identities confirmed absent")
        history.close()
        reset_tool_permission_context(token)


if __name__ == "__main__":
    sys.path.insert(0, str(harness.PROJECT_ROOT))
    if "--lifecycle-only" in sys.argv:
        LIFECYCLE_ONLY = True
        sys.argv.remove("--lifecycle-only")
    if len(sys.argv) == 4 and sys.argv[1] == "--native-child":
        asyncio.run(native_child(Path(sys.argv[2]), sys.argv[3]))
    else:
        harness.verify = verify
        raise SystemExit(harness.main())
