#!/usr/bin/env python3
"""Verify persistent Docker workspaces with synthetic data and local model fixtures."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import uuid
import zipfile
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL = "koder.workspace-acceptance"


async def verify(
    base: Path,
    image: str,
    run_id: str,
    case: str,
    storage_image: str,
    storage_credential_file: bool,
    evidence_output: Path | None = None,
) -> dict:
    import docker

    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.persistence import PermissionStore
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    report = {"passed": False, "run_id": run_id, "case": case, "checks": [], "containers": []}
    client = docker.from_env()
    report["image_id"] = client.images.get(image).id
    origin = base / "project"
    origin.mkdir()
    os.chdir(origin)
    (origin / "sample.txt").write_text("before\n")

    def png_chunk(kind, data):
        payload = kind + data
        return struct.pack("!I", len(data)) + payload + struct.pack("!I", zlib.crc32(payload))

    (origin / "sample.png").write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack("!2I5B", 8, 8, 8, 2, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 8) * 8))
        + png_chunk(b"IEND", b"")
    )
    history = EnhancedSQLiteSession(f"docker-{run_id}", db_path=base / "history.sqlite")
    permissions = PermissionService.default(
        workspace_root=origin,
        mode=PermissionMode.BYPASS,
        store=PermissionStore(base / "permissions.json"),
    )

    async def allow(*_):
        if case in (
            "outputs",
            "outputs-user",
            "package-refresh",
            "package-refresh-user",
            "package-prepare",
            "package-prepare-user",
            "package-prepare-fetch",
            "package-prepare-fetch-user",
            "file-bridge",
            "file-bridge-user",
            "provider-oauth",
            "copilot",
            "copilot-user",
            "maintenance",
            "maintenance-proxy",
            "setup-fetch",
            "setup-fetch-user",
            "npm",
            "npm-user",
            "gateway",
            "gateway-user",
            "http1-forward",
            "sse",
            "sigv4",
            "sigv4-user",
            "gateway-http2",
            "gateway-http2-user",
            "gateway-h2",
            "gateway-h2-user",
            "http2-proxy",
            "http2-proxy-user",
            "h2-connect",
            "h2-connect-user",
            "trailers",
            "trailers-user",
            "websocket",
            "websocket-user",
            "websocket-entries",
            "websocket-entries-user",
            "websocket-rotation",
            "websocket-rotation-user",
            "websocket-plain",
            "websocket-plain-user",
            "http2-rotation",
            "http2-rotation-user",
            "gateway-rotation",
            "gateway-rotation-user",
            "selective",
            "selective-user",
        ):
            report.setdefault("approval_calls", []).append(
                {
                    "tool": str(_[0]) if _ else None,
                    "arguments": _[1] if len(_) > 1 and isinstance(_[1], dict) else {},
                }
            )
        return True

    token = set_tool_permission_context(permissions, approver=allow)
    allowed = [
        SimpleNamespace(name=name)
        for name in (
            "read_file",
            "write_file",
            "edit_file",
            "append_file",
            "run_shell",
            "shell_output",
            "list_directory",
            "web_fetch",
        )
    ]
    runtimes = []

    async def workspace(
        name, *, network=False, ports=(), control_runtime=None, on_created=None, **settings
    ):
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            control_runtime=control_runtime,
            allowed_tools=allowed,
            data_root=base / name,
            overrides={
                "enabled": True,
                "backend": "docker",
                **(
                    {"network": network}
                    if isinstance(network, dict)
                    else {"networkAccess": network}
                ),
                "exposedPorts": list(ports),
                "clientOptions": {"image": image, "labels": {LABEL: run_id}},
                **settings,
            },
        )
        runtimes.append(runtime)
        if on_created is not None:
            on_created(runtime)
        if case in (
            "maintenance",
            "maintenance-proxy",
            "setup-fetch",
            "setup-fetch-user",
            "npm",
            "npm-user",
        ):
            await runtime.prepare()
        else:
            await runtime.run_config()
        identity = (await runtime.workspace.start()).state.container_id
        assert identity, "live Docker workspace has no container identity"
        report["containers"].append(identity)
        if evidence_output is not None and case in (
            "outputs",
            "outputs-user",
            "npm",
            "npm-user",
            "gateway",
            "gateway-user",
            "http1-forward",
            "sse",
            "sigv4",
            "sigv4-user",
            "gateway-http2",
            "gateway-http2-user",
            "gateway-h2",
            "gateway-h2-user",
            "http2-proxy",
            "http2-proxy-user",
            "h2-connect",
            "h2-connect-user",
            "trailers",
            "trailers-user",
            "websocket",
            "websocket-user",
            "websocket-entries",
            "websocket-entries-user",
            "websocket-rotation",
            "websocket-rotation-user",
            "websocket-plain",
            "websocket-plain-user",
            "http2-rotation",
            "http2-rotation-user",
            "gateway-rotation",
            "gateway-rotation-user",
            "selective",
            "selective-user",
        ):
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")
        return runtime

    async def invoke(runtime, name, **args):
        tool = next(tool for tool in runtime.tools if tool.name == name)
        return await tool.on_invoke_tool(None, json.dumps(args))

    async def command(runtime, cmd, **kwargs):
        result = await invoke(runtime, "exec_command", cmd=cmd, **kwargs)
        try:
            return json.loads(result)
        except (TypeError, ValueError):
            raise AssertionError(result) from None

    async def finish(runtime, result, *, chars=""):
        output = result["output"]
        deadline = time.monotonic() + 10
        while result["session_id"] is not None and result["exit_code"] is None:
            if time.monotonic() >= deadline:
                raise AssertionError("process did not settle")
            result = json.loads(
                await invoke(
                    runtime,
                    "write_stdin",
                    session_id=result["session_id"],
                    chars=chars,
                    yield_time_ms=1000,
                )
            )
            chars = ""
            output += result["output"]
        return {**result, "output": output}

    secret = "network-proof-" + run_id
    received_paths = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802
            received_paths.append(self.path)
            data = secret.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    probe = (
        "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:"
        + str(server.server_port)
        + "',timeout=2).read().decode())"
    )

    async def workspace_checks():
        runtime = await workspace("isolated")
        assert "before" in await invoke(runtime, "read_file", path="sample.txt")
        assert (
            await invoke(
                runtime,
                "apply_patch",
                patch="*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after\n*** End Patch\n",
            )
            == "Done!"
        )
        assert (origin / "sample.txt").read_text() == "before\n"
        report["checks"].append("import/remote patch/host unchanged")
        viewed = await invoke(runtime, "view_image", path="sample.png")
        assert getattr(viewed, "image_url", "").startswith("data:image/png"), str(viewed)
        report["checks"].append("image read")
        env_code = "import os,json; print(json.dumps({k:os.getenv(k) for k in ['OPENAI_API_KEY','OPAQUE_HOST_VALUE']}))"
        env_result = await finish(
            runtime, await command(runtime, "python3 -c " + shlex.quote(env_code))
        )
        assert env_result["exit_code"] == 0, env_result
        assert json.loads(env_result["output"]) == {
            "OPENAI_API_KEY": None,
            "OPAQUE_HOST_VALUE": None,
        }
        report["checks"].append("host credential isolation")
        tty_code = "print('READY',flush=True); print('ECHO:'+input(),flush=True)"
        interactive = await command(
            runtime, "python3 -c " + shlex.quote(tty_code), tty=True, timeout=10
        )
        assert interactive["session_id"] is not None and "READY" in interactive["output"], (
            interactive
        )
        original_id = runtime.workspace.serialize_state()["container_id"]
        await runtime.run_config()
        interactive = await finish(runtime, interactive, chars="hello\n")
        assert interactive["exit_code"] == 0 and "ECHO:hello" in interactive["output"], interactive
        assert runtime.workspace.serialize_state()["container_id"] == original_id
        report["checks"].append("PTY/stdin across turns with one live session")
        nonzero = await finish(runtime, await command(runtime, "exit 7"))
        assert nonzero["exit_code"] == 7, nonzero
        report["checks"].append("exit code")
        for tty in (False, True):
            started = time.monotonic()
            timeout = await command(
                runtime,
                f"(sleep 3; printf late > timeout-late-{tty}) & wait",
                timeout=1,
                tty=tty,
                yield_time_ms=0 if tty else 5000,
            )
            if tty:
                assert timeout["session_id"] is not None, timeout
                await runtime.run_config()
            timeout = await finish(runtime, timeout)
            assert time.monotonic() - started < 5, timeout
            assert timeout["exit_code"] in (-9, 137) and "timed out" in timeout["output"], timeout
        await asyncio.sleep(3)
        for tty in (False, True):
            assert await runtime.files._read_bytes(f"repo/timeout-late-{tty}") is None
        report["checks"].append("PTY/non-PTY deadlines stop child effects across turns")
        denied = await finish(runtime, await command(runtime, "python3 -c " + shlex.quote(probe)))
        assert denied["exit_code"] != 0 and secret not in denied["output"], denied
        assert client.containers.get(original_id).attrs["HostConfig"]["NetworkMode"] == "none"
        await runtime.snapshot()
        await runtime.export(["sample.txt"])
        assert (origin / "sample.txt").read_text() == "after\n"
        await runtime.aclose()
        restored = await workspace("isolated")
        assert "after" in await invoke(restored, "read_file", path="sample.txt")
        report["checks"].append("snapshot/close/reopen/export")
        await restored.aclose()

        online = await workspace("preview", network=True, ports=(8000,))
        reachable = await finish(online, await command(online, "python3 -c " + shlex.quote(probe)))
        assert reachable["exit_code"] == 0 and secret in reachable["output"], reachable
        report["checks"].append("network denial with reachable positive control")
        web = await command(online, "python3 -m http.server 8000 --bind 0.0.0.0", tty=True)
        assert web["session_id"] is not None, web
        url = await online.preview(8000)

        def fetch():
            with urllib.request.urlopen(url.rstrip("/") + "/sample.txt", timeout=5) as response:
                return response.read()

        assert await asyncio.to_thread(fetch) == b"after\n"
        stopped = await finish(online, web, chars="\x03")
        assert stopped["exit_code"] is not None, stopped
        report["checks"].append("declared port/preview/background service/Ctrl-C")

    async def enhancement_checks():
        from agents import Runner
        from agents.testing import ScriptedModel, assistant_message, function_call

        from koder_agent.agentic.agent import create_dev_agent
        from koder_agent.harness.sandbox.control import Phase

        settings = {
            "version": 1,
            "network": {"mode": "disabled", "transport": "host_tools"},
            "limits": {
                "workspaceIdleTimeoutSeconds": 30,
                "resources": {"cpu": 0.5, "memoryMiB": 128, "pids": 64},
            },
            "bootstrap": {
                "steps": [
                    {
                        "kind": "command",
                        "network": "none",
                        "argv": [
                            "python3",
                            "-c",
                            "from pathlib import Path; p=Path('setup-count'); "
                            "p.write_text(str(int(p.read_text())+1) if p.exists() else '1')",
                        ],
                    }
                ]
            },
        }
        runtime = await workspace("enhanced", **settings)
        assert runtime.control.phase == Phase.RUN and runtime.control.model_allowed
        report["checks"].append("version 1 model admission after setup/seal receipts")
        info = client.containers.get(report["containers"][-1]).attrs["HostConfig"]
        assert (info["NetworkMode"], info["NanoCpus"], info["Memory"], info["PidsLimit"]) == (
            "none",
            500_000_000,
            128 * 1024 * 1024,
            64,
        )
        assert "1" in await invoke(runtime, "read_file", path="setup-count")
        report["checks"].append("bootstrap filesystem and create-time network/resource constraints")

        model = ScriptedModel(
            [
                [function_call("read_file", {"path": "sample.txt"}, call_id="read-1")],
                [
                    function_call(
                        "exec_command",
                        {"cmd": "printf agent-result > agent-output.txt"},
                        call_id="write-1",
                    )
                ],
                [assistant_message("workspace task complete")],
            ]
        )
        agent = await create_dev_agent(runtime.tools, name="acceptance", sandbox=runtime)
        agent.model = model
        result = await Runner.run(
            agent, "Update the isolated project", run_config=await runtime.run_config()
        )
        await runtime.capture_result(result, agent=agent)
        assert result.final_output == "workspace task complete"
        assert not (origin / "agent-output.txt").exists()
        await runtime.export(["agent-output.txt"])
        assert (origin / "agent-output.txt").read_text() == "agent-result"
        events = await runtime.control.audit.recent(
            runtime.control.identity.owner_id, runtime.control.identity.generation
        )
        for kind in ("file_import", "file_export"):
            transfers = [event for event in events if event["kind"] == kind]
            assert {event["result"] for event in transfers} == {"begin", "success"}
            assert len({event["operation_id"] for event in transfers}) == 1
        assert "agent-output.txt" not in json.dumps(events)
        assert "agent-result" not in json.dumps(events)
        report["checks"].append(
            "synthetic agent -> workspace tools -> authorized durable host export and import/export audit"
        )

        completed = await command(runtime, "sleep 0.2; printf done", yield_time_ms=0, timeout=5)
        if completed["session_id"] is not None:
            async with asyncio.timeout(5):
                while runtime._command_activities:
                    await asyncio.sleep(0.1)
        assert runtime.control.phase == Phase.RUN
        report["checks"].append("completed background command settles without UI polling")
        before = runtime.control.serialize()
        await runtime.snapshot()
        await runtime.aclose()
        restored = await workspace("enhanced", **settings)
        assert "1" in await invoke(restored, "read_file", path="setup-count")
        assert restored.control.identity.generation != before["identity"]["generation"]
        assert restored.control.absolute_expires_at == before["absolute_expires_at"]
        # run_config begins a real new task; the recovery itself did not rerun setup.
        report["checks"].append(
            "new recovery generation preserves files without replaying bootstrap"
        )
        await restored._end_turn_activity()
        await restored.aclose()

        web_runtime = await workspace(
            "managed-http",
            version=1,
            network={
                "mode": "restricted",
                "transport": "host_tools",
                "allowedHosts": ["127.0.0.1"],
                "rules": [
                    {
                        "id": "fixture",
                        "host": "127.0.0.1",
                        "scheme": "http",
                        "port": server.server_port,
                        "methods": ["GET"],
                        "pathPrefixes": ["/approved"],
                        "allowedNetworks": ["127.0.0.1/32"],
                    }
                ],
            },
        )
        endpoint = f"http://127.0.0.1:{server.server_port}"
        fetched = await invoke(
            web_runtime, "web_fetch", url=endpoint + "/approved", prompt="fixture"
        )
        assert secret in fetched, fetched
        seen = len(received_paths)
        denied = await invoke(web_runtime, "web_fetch", url=endpoint + "/blocked", prompt="fixture")
        assert "Error:" in denied and len(received_paths) == seen, denied
        await web_runtime.control.lock_network("manual")
        denied = await invoke(
            web_runtime, "web_fetch", url=endpoint + "/approved", prompt="fixture"
        )
        assert "Error:" in denied and len(received_paths) == seen, denied
        report["checks"].append(
            "actual web_fetch uses owner method/path/address rules and obeys network lock"
        )
        await web_runtime.aclose()

        timed = await workspace("timed", version=1, network={"mode": "disabled"})
        await timed._end_turn_activity()
        await command(timed, "sleep 100", yield_time_ms=0, timeout=1)
        async with asyncio.timeout(8):
            while timed.control.stop_result is None:
                await asyncio.sleep(0.1)
        assert timed.control.stop_result.status == "confirmed-deleted"
        assert timed.control.phase == Phase.CLOSED
        report["checks"].append("host command deadline stops actual compute without stdin polling")

        owned_filter = {"label": f"{LABEL}={run_id}"}
        existing = {item.id for item in client.containers.list(all=True, filters=owned_filter)}
        for label_name, inputs in (("bytes", {"maxBytes": 1}), ("entries", {"maxEntries": 1})):
            rejected = await ManagedSandbox.from_settings(
                origin=origin,
                history=history,
                allowed_tools=allowed,
                data_root=base / f"input-limit-{label_name}",
                overrides={
                    "enabled": True,
                    "version": 1,
                    "backend": "docker",
                    "network": {"mode": "disabled"},
                    "limits": {"inputs": inputs},
                    "clientOptions": {"image": image, "labels": {LABEL: run_id}},
                },
            )
            runtimes.append(rejected)
            try:
                await rejected.run_config()
            except ValueError as error:
                assert "exceeds" in str(error)
            else:
                raise AssertionError("input budget did not prevent compute creation")
            assert rejected.workspace is None, "input rejection already created compute"
            assert not list((rejected.data_root / "inputs").iterdir())
            await rejected.aclose()
            assert rejected.control.stop_result.status == "confirmed-deleted", (
                rejected.control.stop_result
            )
        assert {
            item.id for item in client.containers.list(all=True, filters=owned_filter)
        } == existing
        report["checks"].append(
            "input byte and entry budgets reject before any compute allocation and clean staging"
        )

    async def manifest_checks():
        from koder_agent.harness.session_env import clear_session_env, set_session_env_var

        inputs = base / "inputs"
        inputs.mkdir()
        (inputs / "local.txt").write_text("local seed\n")
        (origin / "run-fixture.py").write_text(
            "#!/usr/bin/env python3\nimport sys\nsys.path.insert(0, 'packages')\n"
            "import acceptance_fixture\nprint(acceptance_fixture.VALUE)\n"
        )
        (origin / "run-fixture.py").chmod(0o755)
        wheel = origin / "acceptance_fixture-0.0.0-py3-none-any.whl"
        dist = "acceptance_fixture-0.0.0.dist-info"
        content = {
            "acceptance_fixture.py": "VALUE = 'package survives turns'\n",
            f"{dist}/METADATA": "Metadata-Version: 2.1\nName: acceptance-fixture\nVersion: 0.0.0\n",
            f"{dist}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        content[f"{dist}/RECORD"] = "".join(f"{name},,\n" for name in [*content, f"{dist}/RECORD"])
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, data in content.items():
                archive.writestr(name, data)
        user = {"name": "acceptance"}
        group = {"name": "fixture_team", "users": [user]}
        writable = {"group": user, "permissions": {"owner": 7, "group": 7, "other": 0}}
        settings = {
            "runAs": user["name"],
            "cwd": "",
            "manifest": {
                "users": [user],
                "groups": [group],
                "environment": {
                    "value": {
                        "FIXTURE_ENV": "explicit environment",
                        "EXPLICIT_TOKEN": {"$env": "MANIFEST_FIXTURE_TOKEN"},
                    }
                },
                "entries": {
                    "local.txt": {"type": "local_file", "src": str(inputs / "local.txt")},
                    "localdir": {"type": "local_dir", "src": str(inputs)},
                    "root-only.txt": {
                        "type": "file",
                        "content": "root-only seed",
                        "permissions": {"owner": 6, "group": 0, "other": 0},
                    },
                    "shared": {
                        "type": "dir",
                        "group": group,
                        "permissions": {"owner": 7, "group": 7, "other": 0},
                    },
                    "scratch": {
                        "type": "dir",
                        "ephemeral": True,
                        **writable,
                        "children": {
                            "seed.txt": {"type": "file", "content": "ephemeral seed\n", **writable},
                        },
                    },
                },
            },
        }
        os.environ["MANIFEST_FIXTURE_TOKEN"] = "synthetic-first-token"
        session_value = "session-runtime-" + run_id
        set_session_env_var(history.session_id, "SESSION_RUNTIME_TOKEN", session_value)
        runtime = await workspace("manifest", **settings)
        identity = await finish(runtime, await command(runtime, "id -un; id -Gn", timeout=5))
        assert identity["exit_code"] == 0 and identity["output"].splitlines()[0] == user["name"], (
            identity
        )
        assert group["name"] in identity["output"].split(), identity
        scoped = await finish(
            runtime, await command(runtime, 'printf "%s" "$SESSION_RUNTIME_TOKEN"', timeout=5)
        )
        assert scoped["output"] == session_value, scoped
        assert "local seed" in await invoke(runtime, "read_file", path="local.txt")
        assert "local seed" in await invoke(runtime, "read_file", path="localdir/local.txt")
        original_text = (origin / "sample.txt").read_text().strip()
        assert original_text in await invoke(runtime, "read_file", path="repo/sample.txt")
        assert (
            await invoke(
                runtime,
                "apply_patch",
                patch=f"*** Begin Patch\n*** Update File: repo/sample.txt\n@@\n-{original_text}\n+non-root edit\n*** End Patch\n",
            )
            == "Done!"
        )
        assert (origin / "sample.txt").read_text().strip() == original_text
        viewed = await invoke(runtime, "view_image", path="repo/sample.png")
        assert getattr(viewed, "image_url", "").startswith("data:image/png"), str(viewed)
        denied = await finish(runtime, await command(runtime, "cat root-only.txt", timeout=5))
        assert denied["exit_code"] != 0 and "root-only seed" not in denied["output"], denied
        denied_read = await invoke(runtime, "read_file", path="root-only.txt")
        assert "root-only seed" not in denied_read and denied_read.startswith("Error:"), denied_read
        permitted = await finish(
            runtime,
            await command(
                runtime,
                "printf team > shared/result; printf durable > repo/durable; printf changed > scratch/seed.txt; printf transient > scratch/transient",
                timeout=5,
            ),
        )
        assert permitted["exit_code"] == 0, permitted
        assert "team" in await invoke(runtime, "read_file", path="shared/result")
        report["checks"].append(
            "manifest local sources/users/groups/runAs and denied root-only read"
        )
        environment = await finish(
            runtime,
            await command(runtime, 'printf \'%s|%s\' "$FIXTURE_ENV" "$EXPLICIT_TOKEN"', timeout=5),
        )
        assert environment["output"] == "explicit environment|synthetic-first-token", environment
        report["checks"].append("explicit and referenced environment in non-root compute")
        installed = await finish(
            runtime,
            await command(
                runtime,
                "python3 -m pip install --no-index --no-deps --target packages acceptance_fixture-0.0.0-py3-none-any.whl",
                workdir="repo",
                timeout=10,
            ),
        )
        assert installed["exit_code"] == 0, installed
        await runtime.run_config()
        executed = await finish(
            runtime, await command(runtime, "./run-fixture.py", workdir="repo", timeout=5)
        )
        assert executed["exit_code"] == 0 and "package survives turns" in executed["output"], (
            executed
        )
        report["checks"].append("package install and executable local script survive turns")
        snapshot = await runtime.snapshot()
        with tarfile.open(Path(snapshot["base_path"]) / (snapshot["id"] + ".tar")) as archive:
            names = [name.removeprefix("./") for name in archive.getnames()]
            assert not any(name == "scratch" or name.startswith("scratch/") for name in names), (
                names
            )
            assert "repo/durable" in names, names
            for member in archive.getmembers():
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        data = stream.read()
                        assert (
                            b"synthetic-first-token" not in data
                            and session_value.encode() not in data
                        ), member.name
        await runtime.aclose()
        saved = (base / "manifest" / "state.json").read_text()
        assert "synthetic-first-token" not in saved
        assert session_value not in saved
        os.environ["MANIFEST_FIXTURE_TOKEN"] = "synthetic-refreshed-token"
        session_value = "session-refreshed-" + run_id
        set_session_env_var(history.session_id, "SESSION_RUNTIME_TOKEN", session_value)
        restored = await workspace("manifest", **settings)
        restored_user = await finish(restored, await command(restored, "id -un; id -Gn", timeout=5))
        assert restored_user["output"].splitlines()[0] == user["name"], restored_user
        assert group["name"] in restored_user["output"].split(), restored_user
        scoped = await finish(
            restored, await command(restored, 'printf "%s" "$SESSION_RUNTIME_TOKEN"', timeout=5)
        )
        assert scoped["output"] == session_value, scoped
        clear_session_env(history.session_id)
        cleared = await finish(
            restored,
            await command(restored, 'printf "%s" "${SESSION_RUNTIME_TOKEN-unset}"', timeout=5),
        )
        assert cleared["output"] == "unset", cleared
        assert "ephemeral seed" in await invoke(restored, "read_file", path="scratch/seed.txt")
        assert await restored.files._read_bytes("scratch/transient") is None
        assert "durable" in await invoke(restored, "read_file", path="repo/durable")
        restored_env = await finish(
            restored, await command(restored, "printf '%s' \"$EXPLICIT_TOKEN\"", timeout=5)
        )
        assert restored_env["output"] == "synthetic-refreshed-token", restored_env
        restored_script = await finish(
            restored, await command(restored, "./run-fixture.py", workdir="repo", timeout=5)
        )
        assert (
            restored_script["exit_code"] == 0
            and "package survives turns" in restored_script["output"]
        ), restored_script
        report["checks"].append(
            "snapshot excludes ephemeral entries and restores fresh inputs/environment"
        )
        report["checks"].append("non-root session environment refresh/clear and snapshot exclusion")

    async def git_checks():
        revision = "7fd1a60b01f91b314f59955a4e4d4e80d8edf11d"
        async with asyncio.timeout(90):
            runtime = await workspace(
                "git",
                network=True,
                importProject=False,
                cwd="checkout",
                manifest={
                    "entries": {
                        "checkout": {
                            "type": "git_repo",
                            "repo": "octocat/Hello-World",
                            "ref": revision,
                        }
                    }
                },
            )
        actual = await finish(runtime, await command(runtime, "git rev-parse HEAD", timeout=5))
        assert actual["exit_code"] == 0 and actual["output"].strip() == revision, actual
        assert "Hello World!" in await invoke(runtime, "read_file", path="README")
        assert (
            await invoke(
                runtime,
                "apply_patch",
                patch="*** Begin Patch\n*** Update File: README\n@@\n-Hello World!\n+Edited Git input\n*** End Patch\n",
            )
            == "Done!"
        )
        await runtime.export(["README"])
        assert (origin / "checkout" / "README").read_text() == "Edited Git input\n"
        session = await runtime.workspace.start()
        assert not any(
            Path(item.path).name.startswith(".koder-git-") for item in await session.ls(".")
        )
        report["checks"].append("GitRepo pinned revision, remote edit/export, and scratch cleanup")

    try:
        if case in ("authority", "all"):
            from sandbox_authority_acceptance import verify_authority

            await verify_authority(
                base=base,
                client=client,
                report=report,
                origin=origin,
                history=history,
                allowed=allowed,
                runtimes=runtimes,
                image=image,
                label=LABEL,
                run_id=run_id,
                invoke=invoke,
                command=command,
                finish=finish,
                host_port=server.server_port,
            )
        if case in ("enhancement", "all"):
            await enhancement_checks()
        if case == "provider-oauth":
            from docker_provider_oauth_checks import verify_provider_oauth

            await verify_provider_oauth(
                base=base, workspace=workspace, report=report, client=client
            )
        if case in ("copilot", "copilot-user"):
            from docker_copilot_checks import verify_copilot

            await verify_copilot(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
            )
        if case == "maintenance":
            from docker_maintenance_checks import verify_maintenance

            await verify_maintenance(
                base=base, workspace=workspace, command=command, report=report, client=client
            )
        if case == "maintenance-proxy":
            from docker_maintenance_checks import verify_maintenance_proxy

            await verify_maintenance_proxy(
                base=base, workspace=workspace, command=command, report=report, client=client
            )
        if case in ("setup-fetch", "setup-fetch-user"):
            from docker_setup_fetch_checks import verify_setup_fetch

            await verify_setup_fetch(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case == "setup-fetch-user" else None,
            )
        if case in ("npm", "npm-user"):
            from docker_npm_checks import verify_npm

            await verify_npm(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("gateway", "gateway-user", "gateway-rotation", "gateway-rotation-user"):
            from docker_gateway_checks import verify_gateway, verify_gateway_rotation

            selected_gateway = (
                verify_gateway_rotation if case.startswith("gateway-rotation") else verify_gateway
            )

            await selected_gateway(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("sigv4", "sigv4-user"):
            from docker_sigv4_checks import verify_sigv4

            await verify_sigv4(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case == "http1-forward":
            from docker_http1_forward_checks import verify_http1_forward

            await verify_http1_forward(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                evidence_output=evidence_output,
            )
        if case == "sse":
            from docker_sse_checks import verify_sse

            await verify_sse(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                evidence_output=evidence_output,
            )
        if case in ("gateway-http2", "gateway-http2-user"):
            from docker_http2_checks import verify_http2

            await verify_http2(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("gateway-h2", "gateway-h2-user"):
            from docker_http2_gateway_checks import verify_gateway_h2

            await verify_gateway_h2(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("http2-rotation", "http2-rotation-user"):
            from docker_http2_rotation_checks import verify_http2_rotation

            await verify_http2_rotation(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("trailers", "trailers-user"):
            from docker_trailers_checks import verify_trailers

            await verify_trailers(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("websocket", "websocket-user"):
            from docker_websocket_checks import verify_websocket

            await verify_websocket(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("websocket-plain", "websocket-plain-user"):
            from docker_websocket_plain_checks import verify_websocket_plain

            await verify_websocket_plain(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("websocket-rotation", "websocket-rotation-user"):
            from docker_websocket_rotation_checks import verify_websocket_rotation

            await verify_websocket_rotation(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("websocket-entries", "websocket-entries-user"):
            from docker_websocket_entries_checks import verify_websocket_entries

            await verify_websocket_entries(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("h2-connect", "h2-connect-user"):
            from docker_h2_connect_checks import verify_h2_connect

            await verify_h2_connect(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("http2-proxy", "http2-proxy-user"):
            from docker_http2_proxy_checks import verify_http2_proxy

            await verify_http2_proxy(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("selective", "selective-user"):
            from docker_selective_checks import verify_selective

            await verify_selective(
                base=base,
                workspace=workspace,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                evidence_output=evidence_output,
            )
        if case in ("outputs", "outputs-user", "all"):
            from docker_output_artifact_checks import verify_outputs

            await verify_outputs(
                workspace=workspace,
                command=command,
                report=report,
                client=client,
                run_as="mcp-acceptance" if case == "outputs-user" else None,
            )
        if case in (
            "native-artifacts",
            "native-artifacts-user",
            "catalog-transfer",
            "catalog-transfer-user",
        ):
            if case.startswith("catalog-transfer"):
                from docker_catalog_artifact_checks import (
                    verify_catalog_artifacts as verify_artifacts,
                )
            else:
                from docker_native_artifact_checks import (
                    verify_native_artifacts as verify_artifacts,
                )

            def persist_native():
                if evidence_output is not None:
                    evidence_output.write_text(json.dumps(report, indent=2) + "\n")

            await verify_artifacts(
                base=base,
                origin=origin,
                permissions=permissions,
                image=image,
                label=LABEL,
                run_id=run_id,
                report=report,
                client=client,
                persist=persist_native,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
            )
        if case in ("refresh", "refresh-user", "all"):
            from docker_input_refresh_checks import verify_refresh

            await verify_refresh(
                base=base,
                origin=origin,
                history=history,
                allowed=allowed,
                runtimes=runtimes,
                image=image,
                label=LABEL,
                run_id=run_id,
                report=report,
                command=command,
                run_as="mcp-acceptance" if case == "refresh-user" else None,
            )
        if case in ("package-refresh", "package-refresh-user"):
            from docker_capability_refresh_checks import verify_package_refresh

            await verify_package_refresh(
                base=base,
                origin=origin,
                history=history,
                allowed=allowed,
                runtimes=runtimes,
                image=image,
                label=LABEL,
                run_id=run_id,
                report=report,
                command=command,
                invoke=invoke,
                finish=finish,
                client=client,
                run_as="mcp-acceptance" if case == "package-refresh-user" else None,
            )
        if case in (
            "package-prepare",
            "package-prepare-user",
            "package-prepare-fetch",
            "package-prepare-fetch-user",
        ):
            from docker_package_preparation_checks import verify_package_preparation

            def persist_preparation():
                if evidence_output is not None:
                    evidence_output.write_text(json.dumps(report, indent=2) + "\n")

            await verify_package_preparation(
                base=base,
                origin=origin,
                history=history,
                allowed=allowed,
                runtimes=runtimes,
                image=image,
                label=LABEL,
                run_id=run_id,
                report=report,
                command=command,
                invoke=invoke,
                finish=finish,
                client=client,
                persist=persist_preparation,
                run_as="mcp-acceptance" if case.endswith("-user") else None,
                fetch=case in ("package-prepare-fetch", "package-prepare-fetch-user"),
            )
        if case in ("file-bridge", "file-bridge-user"):
            from docker_file_bridge_checks import verify_file_bridge

            def persist_bridge():
                if evidence_output is not None:
                    evidence_output.write_text(json.dumps(report, indent=2) + "\n")

            await verify_file_bridge(
                base=base,
                origin=origin,
                history=history,
                allowed=allowed,
                runtimes=runtimes,
                image=image,
                label=LABEL,
                run_id=run_id,
                report=report,
                client=client,
                persist=persist_bridge,
                run_as="mcp-acceptance" if case == "file-bridge-user" else None,
            )
        if case in ("workspace", "all"):
            await workspace_checks()
        if case in ("manifest", "all"):
            await manifest_checks()
        if case in ("git", "all"):
            await git_checks()
        if case in ("mcp", "all"):
            from docker_mcp_checks import verify_mcp

            await verify_mcp(
                base=base,
                client=client,
                report=report,
                origin=origin,
                history=history,
                allowed=allowed,
                runtimes=runtimes,
                image=image,
                label=LABEL,
                run_id=run_id,
                invoke=invoke,
                command=command,
                finish=finish,
            )
        if case in ("storage", "all"):
            from docker_storage_checks import verify_storage

            await verify_storage(
                base=base,
                client=client,
                report=report,
                workspace=workspace,
                invoke=invoke,
                command=command,
                finish=finish,
                run_id=run_id,
                label=LABEL,
                storage_image=storage_image,
                credential_file=storage_credential_file,
            )
        report["passed"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        if case in (
            "native-artifacts",
            "native-artifacts-user",
            "catalog-transfer",
            "catalog-transfer-user",
            "outputs",
            "outputs-user",
            "package-refresh",
            "package-refresh-user",
            "package-prepare",
            "package-prepare-user",
            "package-prepare-fetch",
            "package-prepare-fetch-user",
            "file-bridge",
            "file-bridge-user",
            "provider-oauth",
            "copilot",
            "copilot-user",
            "maintenance",
            "maintenance-proxy",
            "setup-fetch",
            "setup-fetch-user",
            "npm",
            "npm-user",
            "gateway",
            "gateway-user",
            "http1-forward",
            "sse",
            "sigv4",
            "sigv4-user",
            "gateway-http2",
            "gateway-http2-user",
            "gateway-h2",
            "gateway-h2-user",
            "http2-proxy",
            "http2-proxy-user",
            "h2-connect",
            "h2-connect-user",
            "trailers",
            "trailers-user",
            "websocket",
            "websocket-user",
            "websocket-entries",
            "websocket-entries-user",
            "websocket-rotation",
            "websocket-rotation-user",
            "websocket-plain",
            "websocket-plain-user",
            "http2-rotation",
            "http2-rotation-user",
            "gateway-rotation",
            "gateway-rotation-user",
            "selective",
            "selective-user",
        ):
            import traceback

            report["traceback"] = traceback.format_exc()
        cause = error.__cause__
        while cause is not None:
            report.setdefault("causes", []).append(f"{type(cause).__name__}: {cause}")
            cause = cause.__cause__
    finally:
        cleanup = (
            report.setdefault("cleanup_errors", [])
            if case
            in (
                "native-artifacts",
                "native-artifacts-user",
                "catalog-transfer",
                "catalog-transfer-user",
            )
            else []
        )
        for runtime in runtimes:
            package_cleanup = None
            if case in (
                "outputs",
                "outputs-user",
                "package-refresh",
                "package-refresh-user",
                "package-prepare",
                "package-prepare-user",
                "package-prepare-fetch",
                "package-prepare-fetch-user",
                "file-bridge",
                "file-bridge-user",
                "provider-oauth",
                "copilot",
                "copilot-user",
                "maintenance",
                "maintenance-proxy",
                "setup-fetch",
                "setup-fetch-user",
                "npm",
                "npm-user",
                "gateway",
                "gateway-user",
                "http1-forward",
                "sse",
                "sigv4",
                "sigv4-user",
                "gateway-http2",
                "gateway-http2-user",
                "gateway-h2",
                "gateway-h2-user",
                "http2-proxy",
                "http2-proxy-user",
                "h2-connect",
                "h2-connect-user",
                "trailers",
                "trailers-user",
                "websocket",
                "websocket-user",
                "websocket-entries",
                "websocket-entries-user",
                "websocket-rotation",
                "websocket-rotation-user",
                "websocket-plain",
                "websocket-plain-user",
                "http2-rotation",
                "http2-rotation-user",
                "gateway-rotation",
                "gateway-rotation-user",
                "selective",
                "selective-user",
            ):
                control = getattr(runtime, "control", None)
                generation = control.identity.generation if control is not None else None
                backend = getattr(runtime, "backend_control", None)
                volume_ids = list(getattr(backend, "volume_mounts", ()))
                package_cleanup = {"generation": generation, "volume_ids": volume_ids}
                report.setdefault("runtime_cleanup", []).append(package_cleanup)
            try:
                scheduler = getattr(runtime, "_acceptance_scheduler", None)
                if scheduler is not None:
                    await scheduler.cleanup()
                await runtime.aclose()
            except BaseException as error:
                cleanup.append(type(error).__name__)
                if package_cleanup is not None:
                    package_cleanup["close_error"] = f"{type(error).__name__}: {error}"
            if package_cleanup is not None:
                remaining_volumes = []
                for volume_id in volume_ids:
                    try:
                        volume = client.volumes.get(volume_id)
                    except docker.errors.NotFound:
                        continue
                    remaining_volumes.append(volume_id)
                    if (volume.attrs.get("Labels") or {}).get(
                        "io.koder.workspace-control"
                    ) != generation:
                        cleanup.append("volume ownership mismatch: " + volume_id)
                        continue
                    try:
                        volume.remove()
                    except docker.errors.APIError as error:
                        cleanup.append("owned volume cleanup failed: " + str(error))
                    else:
                        cleanup.append("SDK left owned volume; manually removed: " + volume_id)
                package_cleanup["leftover_volume_ids"] = remaining_volumes
        remaining = (
            []
            if case
            in (
                "native-artifacts",
                "native-artifacts-user",
                "catalog-transfer",
                "catalog-transfer-user",
            )
            else client.containers.list(all=True, filters={"label": f"{LABEL}={run_id}"})
        )
        if remaining:
            report["leftover_containers"] = [item.id for item in remaining]
            for item in remaining:
                item.remove(force=True)
            cleanup.append("SDK left owned containers; manually removed")
        if cleanup:
            report["passed"] = False
            report["cleanup_errors"] = cleanup
        else:
            report["checks"].append("owned container deletion")
        client.close()
        history.close()
        reset_tool_permission_context(token)
        server.shutdown()
        server.server_close()
        thread.join()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="python:3.13-slim")
    parser.add_argument(
        "--case",
        choices=(
            "workspace",
            "enhancement",
            "provider-oauth",
            "copilot",
            "copilot-user",
            "maintenance",
            "maintenance-proxy",
            "setup-fetch",
            "setup-fetch-user",
            "npm",
            "npm-user",
            "gateway",
            "gateway-user",
            "http1-forward",
            "sse",
            "sigv4",
            "sigv4-user",
            "gateway-http2",
            "gateway-http2-user",
            "gateway-h2",
            "gateway-h2-user",
            "http2-proxy",
            "http2-proxy-user",
            "h2-connect",
            "h2-connect-user",
            "trailers",
            "trailers-user",
            "websocket",
            "websocket-user",
            "websocket-entries",
            "websocket-entries-user",
            "websocket-rotation",
            "websocket-rotation-user",
            "websocket-plain",
            "websocket-plain-user",
            "http2-rotation",
            "http2-rotation-user",
            "gateway-rotation",
            "gateway-rotation-user",
            "selective",
            "selective-user",
            "outputs",
            "outputs-user",
            "native-artifacts",
            "native-artifacts-user",
            "catalog-transfer",
            "catalog-transfer-user",
            "refresh",
            "refresh-user",
            "package-refresh",
            "package-refresh-user",
            "package-prepare",
            "package-prepare-user",
            "package-prepare-fetch",
            "package-prepare-fetch-user",
            "file-bridge",
            "file-bridge-user",
            "authority",
            "mcp",
            "manifest",
            "git",
            "storage",
            "all",
        ),
        default="workspace",
    )
    parser.add_argument("--storage-image", default="dxflrs/garage:v2.5.0")
    parser.add_argument("--storage-credential-file", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    output = options.output.resolve()
    host = (
        os.environ.get("DOCKER_HOST")
        or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
        ).strip()
    )
    if not host.startswith("unix://"):
        parser.error("this local Docker acceptance script requires a Unix socket")
    with tempfile.TemporaryDirectory(prefix="koder-docker-acceptance-") as directory:
        base = Path(directory)
        for name in ("home", "config", "cache", "data", "tmp"):
            (base / name).mkdir()
        os.environ.clear()
        os.environ.update(
            HOME=str(base / "home"),
            XDG_CONFIG_HOME=str(base / "config"),
            XDG_CACHE_HOME=str(base / "cache"),
            XDG_DATA_HOME=str(base / "data"),
            TMPDIR=str(base / "tmp"),
            PATH="/usr/local/bin:/usr/bin:/bin",
            DOCKER_HOST=host,
            OPENAI_API_KEY="synthetic-host-secret",
            OPAQUE_HOST_VALUE="synthetic-opaque-secret",
            OPENAI_AGENTS_DISABLE_TRACING="1",
            OTEL_SDK_DISABLED="true",
            DO_NOT_TRACK="1",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
        )
        os.chdir(base)
        sys.path.insert(0, str(PROJECT_ROOT))
        run_id = uuid.uuid4().hex
        if options.case in (
            "native-artifacts",
            "native-artifacts-user",
            "catalog-transfer",
            "catalog-transfer-user",
            "outputs",
            "outputs-user",
            "package-refresh",
            "package-refresh-user",
            "package-prepare",
            "package-prepare-user",
            "package-prepare-fetch",
            "package-prepare-fetch-user",
            "file-bridge",
            "file-bridge-user",
            "provider-oauth",
            "copilot",
            "copilot-user",
            "maintenance",
            "maintenance-proxy",
            "setup-fetch",
            "setup-fetch-user",
            "npm",
            "npm-user",
            "gateway",
            "gateway-user",
            "http1-forward",
            "sse",
            "sigv4",
            "sigv4-user",
            "gateway-http2",
            "gateway-http2-user",
            "gateway-h2",
            "gateway-h2-user",
            "http2-proxy",
            "http2-proxy-user",
            "h2-connect",
            "h2-connect-user",
            "trailers",
            "trailers-user",
            "websocket",
            "websocket-user",
            "websocket-entries",
            "websocket-entries-user",
            "websocket-rotation",
            "websocket-rotation-user",
            "websocket-plain",
            "websocket-plain-user",
            "http2-rotation",
            "http2-rotation-user",
            "gateway-rotation",
            "gateway-rotation-user",
            "selective",
            "selective-user",
        ):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(
                    {"passed": False, "status": "started", "run_id": run_id, "case": options.case}
                )
                + "\n"
            )
        try:
            report = asyncio.run(
                verify(
                    base,
                    options.image,
                    run_id,
                    options.case,
                    options.storage_image,
                    options.storage_credential_file,
                    output,
                )
            )
        except Exception as error:
            report = (
                json.loads(output.read_text())
                if options.case
                in (
                    "native-artifacts",
                    "native-artifacts-user",
                    "catalog-transfer",
                    "catalog-transfer-user",
                    "npm",
                    "npm-user",
                    "gateway",
                    "gateway-user",
                    "http1-forward",
                    "sse",
                    "sigv4",
                    "sigv4-user",
                    "gateway-http2",
                    "gateway-http2-user",
                    "gateway-h2",
                    "gateway-h2-user",
                    "http2-proxy",
                    "http2-proxy-user",
                    "h2-connect",
                    "h2-connect-user",
                    "trailers",
                    "trailers-user",
                    "websocket",
                    "websocket-user",
                    "websocket-entries",
                    "websocket-entries-user",
                    "websocket-rotation",
                    "websocket-rotation-user",
                    "websocket-plain",
                    "websocket-plain-user",
                    "http2-rotation",
                    "http2-rotation-user",
                    "gateway-rotation",
                    "gateway-rotation-user",
                    "selective",
                    "selective-user",
                )
                and output.exists()
                else {"checks": []}
            )
            report.update(passed=False, error=f"{type(error).__name__}: {error}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if options.case in (
        "native-artifacts",
        "native-artifacts-user",
        "catalog-transfer",
        "catalog-transfer-user",
        "outputs",
        "outputs-user",
        "maintenance",
        "maintenance-proxy",
        "setup-fetch",
        "setup-fetch-user",
        "npm",
        "npm-user",
        "gateway",
        "gateway-user",
        "http1-forward",
        "sse",
        "sigv4",
        "sigv4-user",
        "gateway-http2",
        "gateway-http2-user",
        "gateway-h2",
        "gateway-h2-user",
        "http2-proxy",
        "http2-proxy-user",
        "h2-connect",
        "h2-connect-user",
        "trailers",
        "trailers-user",
        "websocket",
        "websocket-user",
        "websocket-entries",
        "websocket-entries-user",
        "websocket-rotation",
        "websocket-rotation-user",
        "websocket-plain",
        "websocket-plain-user",
        "http2-rotation",
        "http2-rotation-user",
        "gateway-rotation",
        "gateway-rotation-user",
        "selective",
        "selective-user",
        "package-prepare",
        "package-prepare-user",
        "package-prepare-fetch",
        "package-prepare-fetch-user",
        "file-bridge",
        "file-bridge-user",
    ):
        report.setdefault("run_id", run_id)
        report["temporary_root"] = str(base)
        report["temporary_root_removed"] = not base.exists()
        report["invocation"] = sys.argv
    if options.case in (
        "native-artifacts",
        "native-artifacts-user",
        "catalog-transfer",
        "catalog-transfer-user",
        "outputs",
        "outputs-user",
        "package-refresh",
        "package-refresh-user",
        "package-prepare",
        "package-prepare-user",
        "package-prepare-fetch",
        "package-prepare-fetch-user",
        "file-bridge",
        "file-bridge-user",
        "provider-oauth",
        "copilot",
        "copilot-user",
        "maintenance",
        "maintenance-proxy",
        "setup-fetch",
        "setup-fetch-user",
        "npm",
        "npm-user",
        "gateway",
        "gateway-user",
        "http1-forward",
        "sse",
        "sigv4",
        "sigv4-user",
        "gateway-http2",
        "gateway-http2-user",
        "gateway-h2",
        "gateway-h2-user",
        "http2-proxy",
        "http2-proxy-user",
        "h2-connect",
        "h2-connect-user",
        "trailers",
        "trailers-user",
        "websocket",
        "websocket-user",
        "websocket-entries",
        "websocket-entries-user",
        "websocket-rotation",
        "websocket-rotation-user",
        "websocket-plain",
        "websocket-plain-user",
        "http2-rotation",
        "http2-rotation-user",
        "gateway-rotation",
        "gateway-rotation-user",
        "selective",
        "selective-user",
    ):
        output.with_suffix(".resources.json").write_text(
            json.dumps(
                {
                    "run_id": report.get("run_id", run_id),
                    "case": options.case,
                    "containers": report.get("containers", []),
                    "bootstrap_container": report.get("bootstrap_container"),
                    "runtime_cleanup": report.get("runtime_cleanup", []),
                    "leftover_containers": report.get("leftover_containers", []),
                    "cleanup_errors": report.get("cleanup_errors", []),
                    **(
                        {
                            "npm_allocation": report.get("npm_allocation"),
                            "npm_volume_ids": report.get("npm_volume_ids", []),
                            "npm_retained_state": report.get("npm_retained_state"),
                            "npm_listener_cleanup": report.get("gateway_listener_cleanup"),
                        }
                        if options.case in ("npm", "npm-user")
                        else {}
                    ),
                    **(
                        {
                            "selective_allocations": report.get("selective_allocations", {}),
                            "selective_retained_state": report.get("selective_retained_state", []),
                            "selective_listener_cleanup": report.get("selective_listener_cleanup"),
                        }
                        if options.case in ("selective", "selective-user")
                        else {}
                    ),
                    **(
                        {
                            "sigv4_allocation": report.get("sigv4_allocation"),
                            "sigv4_volume_ids": report.get("sigv4_volume_ids", []),
                            "sigv4_cleanup": report.get("sigv4_cleanup"),
                            "sigv4_retained_state": report.get("sigv4_retained_state"),
                            "sigv4_listener_cleanup": report.get("gateway_listener_cleanup"),
                        }
                        if options.case in ("sigv4", "sigv4-user")
                        else {}
                    ),
                    **(
                        {
                            "gateway_allocation": report.get("gateway_allocation"),
                            "gateway_volume_ids": report.get("gateway_volume_ids", []),
                            "gateway_listener_cleanup": report.get("gateway_listener_cleanup"),
                        }
                        if options.case
                        in (
                            "gateway",
                            "gateway-user",
                            "http1-forward",
                            "sse",
                            "gateway-http2",
                            "gateway-http2-user",
                            "gateway-h2",
                            "gateway-h2-user",
                            "http2-proxy",
                            "http2-proxy-user",
                            "h2-connect",
                            "h2-connect-user",
                            "trailers",
                            "trailers-user",
                            "websocket",
                            "websocket-user",
                            "websocket-entries",
                            "websocket-entries-user",
                            "websocket-rotation",
                            "websocket-rotation-user",
                            "websocket-plain",
                            "websocket-plain-user",
                            "http2-rotation",
                            "http2-rotation-user",
                        )
                        else {}
                    ),
                    **(
                        {"native_allocations": report.get("native_allocations", [])}
                        if options.case
                        in (
                            "native-artifacts",
                            "native-artifacts-user",
                            "catalog-transfer",
                            "catalog-transfer-user",
                        )
                        else {}
                    ),
                },
                indent=2,
            )
            + "\n"
        )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
