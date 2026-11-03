#!/usr/bin/env python3
"""Run real, no-model E2B workspace checks using only disposable synthetic data."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import shutil
import struct
import sys
import tempfile
import time
import urllib.request
import uuid
import zipfile
import zlib
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL = "koder_acceptance_run"


def seed_project(origin: Path) -> None:
    origin.mkdir()
    (origin / "sample.txt").write_text("before\n")
    (origin / ".env").write_text("PRIVATE=synthetic-source-secret\n")

    def chunk(kind, data):
        payload = kind + data
        return struct.pack("!I", len(data)) + payload + struct.pack("!I", zlib.crc32(payload))

    (origin / "sample.png").write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!2I5B", 8, 8, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 8) * 8))
        + chunk(b"IEND", b"")
    )
    dist = "acceptance_fixture-0.0.0.dist-info"
    files = {
        "acceptance_fixture.py": "VALUE = 'installed-in-e2b'\n",
        f"{dist}/METADATA": "Metadata-Version: 2.1\nName: acceptance-fixture\nVersion: 0.0.0\n",
        f"{dist}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files[f"{dist}/RECORD"] = "".join(f"{name},,\n" for name in [*files, f"{dist}/RECORD"])
    with zipfile.ZipFile(origin / "acceptance_fixture-0.0.0-py3-none-any.whl", "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)


async def verify(base: Path, run_id: str, report: dict) -> None:
    from agents import Runner
    from agents.testing import ScriptedModel, assistant_message, function_call
    from e2b import AsyncSandbox, SandboxQuery

    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.persistence import PermissionStore
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.harness.sandbox.sessions import SandboxSessionError
    from koder_agent.harness.session_env import clear_session_env, set_session_env_var
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    origin = base / "project"
    seed_project(origin)
    os.chdir(origin)
    history = EnhancedSQLiteSession(f"e2b-{run_id}", db_path=base / "history.sqlite")
    permissions = PermissionService.default(
        workspace_root=origin,
        mode=PermissionMode.BYPASS,
        store=PermissionStore(base / "permissions.json"),
    )

    async def allow(*_):
        return True

    context = set_tool_permission_context(permissions, approver=allow)
    runtimes = []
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
        )
    ]

    def passed(name):
        report["checks"].append(name)
        print(f"PASS {name}", flush=True)

    async def owned_sandboxes():
        paginator = AsyncSandbox.list(
            query=SandboxQuery(metadata={LABEL: run_id}), request_timeout=15
        )
        found = []
        while paginator.has_next:
            found.extend(
                item for item in await paginator.next_items() if item.metadata.get(LABEL) == run_id
            )
        return found

    async def wait_for_deletion():
        deadline = time.monotonic() + 15
        while remaining := await owned_sandboxes():
            if time.monotonic() >= deadline:
                return remaining
            await asyncio.sleep(0.3)
        return []

    async def workspace(name, *, network=False, ports=(), options=None, **settings):
        report["phase"] = f"prepare:{name}"
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            allowed_tools=allowed,
            data_root=base / name,
            overrides={
                "enabled": True,
                "backend": "e2b",
                "networkAccess": network,
                "exposedPorts": list(ports),
                "clientOptions": {
                    "timeout": 300,
                    "on_timeout": "kill",
                    "auto_resume": False,
                    "metadata": {LABEL: run_id},
                    **(options or {}),
                },
                **settings,
            },
        )
        runtimes.append(runtime)
        async with asyncio.timeout(90):
            await runtime.run_config()
        report["sandbox_ids"].append((await runtime.workspace.start()).state.sandbox_id)
        return runtime

    async def invoke(runtime, name, **arguments):
        report["phase"] = name
        tool = next(tool for tool in runtime.tools if tool.name == name)
        return await tool.on_invoke_tool(None, json.dumps(arguments))

    async def command(runtime, cmd, **options):
        result = await invoke(runtime, "exec_command", cmd=cmd, **options)
        if not isinstance(result, str) or not result.startswith("{"):
            raise AssertionError("workspace command returned a tool error")
        return json.loads(result)

    async def finish(runtime, result, *, chars=""):
        output = result.get("output", result.get("stdout", ""))
        deadline = time.monotonic() + 20
        while result.get("session_id") is not None and result["exit_code"] is None:
            if time.monotonic() > deadline:
                raise AssertionError("process did not finish within the acceptance limit")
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

    network_probe = "python3 -c " + shlex.quote(
        "import urllib.request; print(urllib.request.urlopen('https://example.com',timeout=4).status)"
    )
    package_probe = "python3 -c " + shlex.quote(
        "import sys; sys.path.insert(0,'packages'); import acceptance_fixture; print(acceptance_fixture.VALUE)"
    )
    try:
        report["phase"] = "account-access"
        assert not await owned_sandboxes()
        passed("account API access")
        runtime = await workspace("offline")
        model = ScriptedModel(
            [
                [function_call("exec_command", {"cmd": "cat sample.txt"}, call_id="read-import")],
                [assistant_message("verified SDK tool execution")],
            ]
        )
        agent = runtime.agent(name="E2B acceptance", model=model, tools=runtime.tools)
        result = await Runner.run(
            agent, "Read the imported file", session=history, run_config=await runtime.run_config()
        )
        await runtime.capture_result(result, agent=agent)
        assert "before" in str(model.last_call.input)
        passed("real SandboxAgent/Runner tool execution")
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
        assert await runtime.files._read_bytes("repo/.env") is None
        viewed = await invoke(runtime, "view_image", path="sample.png")
        assert getattr(viewed, "image_url", "").startswith("data:image/png")
        passed("remote import/patch/image and host source isolation")
        code = "import os,json; print(json.dumps({k:bool(os.getenv(k)) for k in ['E2B_API_KEY','OPENAI_API_KEY','OPAQUE_HOST_VALUE']}))"
        values = await finish(
            runtime, await command(runtime, "python3 -c " + shlex.quote(code), timeout=10)
        )
        report["credential_presence_probe"] = values
        assert json.loads(values["output"]) == {
            "E2B_API_KEY": False,
            "OPENAI_API_KEY": False,
            "OPAQUE_HOST_VALUE": False,
        }
        passed("host control credentials absent in compute")
        set_session_env_var(history.session_id, "SESSION_VALUE", "first")
        code = "import os; print('READY',flush=True); input(); print(os.getenv('SESSION_VALUE'),flush=True)"
        running = await command(runtime, "python3 -c " + shlex.quote(code), tty=True, timeout=15)
        assert running["session_id"] is not None
        set_session_env_var(history.session_id, "SESSION_VALUE", "second")
        await runtime.run_config()
        result = await finish(runtime, running, chars="\n")
        assert result["exit_code"] == 0 and "first" in result["output"]
        fresh = await finish(
            runtime, await command(runtime, 'printf "%s" "$SESSION_VALUE"', timeout=5)
        )
        assert fresh["output"] == "second"
        clear_session_env(history.session_id)
        passed("PTY/stdin and session environment across turns")
        result = await finish(runtime, await command(runtime, "exit 7", timeout=5))
        assert result["exit_code"] == 7
        result = await finish(
            runtime,
            await command(runtime, "(sleep 3; touch timed-out) & wait", timeout=1, yield_time_ms=0),
        )
        assert result["exit_code"] != 0 and "timed out" in result["output"]
        await asyncio.sleep(3)
        assert await runtime.files._read_bytes("repo/timed-out") is None
        passed("exit status and deadline termination of children")
        result = await finish(
            runtime,
            await command(
                runtime,
                "python3 -m pip install --no-index --no-deps --target packages acceptance_fixture-0.0.0-py3-none-any.whl",
                timeout=15,
            ),
        )
        assert result["exit_code"] == 0
        await runtime.run_config()
        assert (
            "installed-in-e2b"
            in (await finish(runtime, await command(runtime, package_probe, timeout=5)))["output"]
        )
        passed("package installation retained across turns")
        denied = await finish(runtime, await command(runtime, network_probe, timeout=10))
        assert denied["exit_code"] != 0
        report["phase"] = "snapshot-export-close"
        await runtime.snapshot()
        await runtime.export(["sample.txt"])
        assert (origin / "sample.txt").read_text() == "after\n"
        await runtime.aclose()
        restored = await workspace("offline")
        assert "after" in await invoke(restored, "read_file", path="sample.txt")
        assert (
            "installed-in-e2b"
            in (await finish(restored, await command(restored, package_probe, timeout=5)))["output"]
        )
        await restored.aclose()
        passed("snapshot/export/close/recreate preserves workspace")

        try:
            await workspace(
                "invalid-start", manifest={"groups": [{"name": "invalid:name", "users": []}]}
            )
        except SandboxSessionError as error:
            assert "ExecNonZeroError" in str(error)
            failed_id = runtimes[-1].workspace.serialize_state()["sandbox_id"]
            assert failed_id
            report["sandbox_ids"].append(failed_id)
            assert not await wait_for_deletion()
            passed("failed account initialization leaves no remote sandbox")
        else:
            raise AssertionError("invalid account initialization unexpectedly succeeded")

        user = {"name": "acceptance_worker"}
        identity_settings = {
            "runAs": user["name"],
            "manifest": {
                "users": [user],
                "groups": [{"name": "acceptance_team", "users": [user]}],
                "entries": {
                    "owner-only.txt": {
                        "type": "file",
                        "content": "private-owner-marker",
                        "permissions": {"owner": 6, "group": 0, "other": 0},
                    },
                    "scratch.txt": {
                        "type": "file",
                        "content": "fresh scratch",
                        "ephemeral": True,
                        "group": user,
                        "permissions": {"owner": 6, "group": 6, "other": 0},
                    },
                },
            },
        }
        worker = await workspace("identity", **identity_settings)
        identity = await finish(worker, await command(worker, "id -un; id -Gn", timeout=5))
        assert identity["output"].splitlines()[0] == user["name"]
        assert "acceptance_team" in identity["output"].split()
        assert "after" in await invoke(worker, "read_file", path="sample.txt")
        denied = await invoke(worker, "read_file", path="/workspace/owner-only.txt")
        assert (
            isinstance(denied, str)
            and denied.startswith("Error:")
            and "private-owner-marker" not in denied
        )
        code = "import os,pwd; print('TTY_USER='+pwd.getpwuid(os.geteuid()).pw_name,flush=True); input()"
        interactive = await command(worker, "python3 -c " + shlex.quote(code), tty=True, timeout=15)
        interactive = await finish(worker, interactive, chars="\n")
        assert (
            interactive["exit_code"] == 0 and "TTY_USER=acceptance_worker" in interactive["output"]
        )
        changed = await finish(
            worker, await command(worker, "printf changed > /workspace/scratch.txt", timeout=5)
        )
        assert changed["exit_code"] == 0
        await worker.snapshot()
        await worker.aclose()
        worker = await workspace("identity", **identity_settings)
        assert "fresh scratch" in await invoke(worker, "read_file", path="/workspace/scratch.txt")
        identity = await finish(worker, await command(worker, "id -un", timeout=5))
        assert identity["output"].strip() == user["name"]
        await worker.aclose()
        passed("users/groups/runAs/PTY permissions and ephemeral restore")

        privileged = await workspace("existing-user", runAs="root")
        identity = await finish(privileged, await command(privileged, "id -u", timeout=5))
        assert identity["output"].strip() == "0"
        await privileged.aclose()
        passed("pre-existing image user can be selected without recreation")

        paused = await workspace("paused", options={"pause_on_exit": True})
        pause_id = (await paused.workspace.start()).state.sandbox_id
        await paused.aclose()
        info = await AsyncSandbox.get_info(pause_id, request_timeout=15)
        assert info.state.value == "paused"
        reconnected = await workspace("paused", options={"pause_on_exit": True})
        assert (await reconnected.workspace.start()).state.sandbox_id == pause_id
        assert "after" in await invoke(reconnected, "read_file", path="sample.txt")
        await reconnected.aclose()
        await AsyncSandbox.kill(pause_id, request_timeout=15)
        passed("provider pause and reconnect retain the same sandbox ID")

        online = await workspace("online", network=True, ports=(8000,))
        reachable = await finish(online, await command(online, network_probe, timeout=10))
        assert reachable["exit_code"] == 0 and "200" in reachable["output"]
        passed("network deny with reachable positive control")
        web = await command(online, "python3 -m http.server 8000 --bind 0.0.0.0", tty=True)
        assert web["session_id"] is not None
        url = await online.preview(8000)

        def fetch():
            with urllib.request.urlopen(url.rstrip("/") + "/sample.txt", timeout=10) as response:
                return response.read()

        assert await asyncio.to_thread(fetch) == b"after\n"
        stopped = await finish(online, web, chars="\x03")
        assert stopped["exit_code"] is not None
        passed("declared preview and background service Ctrl-C")
        report["passed"] = True
    except BaseException as error:
        report["error_type"] = type(error).__name__
        report["passed"] = False
    finally:
        cleanup = []
        for runtime in runtimes:
            try:
                await runtime.aclose()
            except BaseException as error:
                cleanup.append(type(error).__name__)
        try:
            remaining = await wait_for_deletion()
            if remaining:
                report["sdk_cleanup_leftovers"] = [item.sandbox_id for item in remaining]
                for item in remaining:
                    await AsyncSandbox.kill(item.sandbox_id, request_timeout=15)
                cleanup.append("owned leftovers required explicit kill")
            assert not await wait_for_deletion()
        except BaseException as error:
            cleanup.append(type(error).__name__)
        if cleanup:
            report["passed"] = False
            report["cleanup_errors"] = cleanup
        else:
            passed("owned sandbox deletion confirmed through E2B API")
        history.close()
        reset_tool_permission_context(context)


def main() -> int:
    from dotenv import dotenv_values

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    credentials = {
        key: value
        for key, value in dotenv_values(args.env_file, interpolate=False).items()
        if key in {"E2B_API_KEY", "E2B_DOMAIN", "KODER_SANDBOX_E2B_TYPE"} and value
    }
    if not credentials.get("E2B_API_KEY"):
        parser.error("E2B_API_KEY is missing")
    if args.env_file.stat().st_mode & 0o077:
        parser.error("credential file must not be readable by group or other users")
    output = args.output.resolve()
    base = Path(tempfile.mkdtemp(prefix="koder-e2b-acceptance-"))
    transport = {
        key: os.environ[key]
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE")
        if key in os.environ
    }
    for name in ("home", "config", "cache", "data", "tmp"):
        (base / name).mkdir()
    os.environ.clear()
    os.environ.update(transport)
    os.environ.update(credentials)
    os.environ.update(
        HOME=str(base / "home"),
        XDG_CONFIG_HOME=str(base / "config"),
        XDG_CACHE_HOME=str(base / "cache"),
        XDG_DATA_HOME=str(base / "data"),
        TMPDIR=str(base / "tmp"),
        PATH="/usr/local/bin:/usr/bin:/bin",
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
    report = {
        "passed": False,
        "run_id": run_id,
        "checks": [],
        "sandbox_ids": [],
        "versions": {
            name: version(name) for name in ("openai-agents", "e2b", "e2b-code-interpreter")
        },
    }
    try:
        asyncio.run(verify(base, run_id, report))
    except BaseException as error:
        report["error_type"] = type(error).__name__
        report["passed"] = False
    finally:
        if report.get("cleanup_errors"):
            report["retained_state"] = str(base)
        else:
            shutil.rmtree(base)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
