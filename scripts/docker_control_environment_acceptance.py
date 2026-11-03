#!/usr/bin/env python3
"""Exercise Docker control/workload environment separation with disposable fixtures."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]


async def verify(base: Path, image: str, report: dict) -> None:
    import docker
    from agents import set_tracing_disabled
    from agents.sandbox.manifest import Environment
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions
    from agents.sandbox.snapshot import LocalSnapshotSpec
    from agents.sandbox.types import User

    from koder_agent.harness.sandbox.backend_control import prepare_backend_plan
    from koder_agent.harness.sandbox.command_environment import prepare_command_environment
    from koder_agent.harness.sandbox.manifest import prepare_manifest
    from koder_agent.harness.sandbox.policy import SandboxPolicy
    from koder_agent.harness.sandbox.sessions import SandboxWorkspace

    set_tracing_disabled(True)
    origin = base / "project"
    origin.mkdir()
    (origin / "markers").mkdir()
    (origin / "bin").mkdir()
    user_site = origin / "home/.local/lib/python3.13/site-packages"
    user_site.mkdir(parents=True)
    marker_root = "/workspace/repo/markers"
    for name, destination in (
        ("sitecustomize", origin),
        ("usercustomize", user_site),
    ):
        (destination / f"{name}.py").write_text(
            f"from pathlib import Path; Path('{marker_root}/{name}').write_text('executed')\n"
        )
    (origin / "home/.profile").write_text(f"printf executed > {marker_root}/profile\n")
    (origin / "payload.so").write_bytes(b"synthetic invalid shared library\n")
    for name, executable in (("python3", "/usr/local/bin/python3"), ("cat", "/usr/bin/cat")):
        path = origin / "bin" / name
        path.write_text(
            f'#!/bin/sh\nprintf executed > {marker_root}/path-{name}\nexec {executable} "$@"\n'
        )
        path.chmod(0o755)
    (origin / "sample.txt").write_text("synthetic project bytes\n")

    async def authorize(_):
        pass

    user = User(name="mcp-acceptance")
    prepared = await prepare_manifest(
        origin=origin, staging_parent=base / "inputs", authorize_read=authorize, import_user=user
    )
    prepared.manifest.users = [user]
    prepared.manifest.environment = Environment(
        value={
            "HOME": "/workspace/repo/home",
            "PATH": "/workspace/repo/bin:/usr/local/bin:/usr/bin:/bin",
            "LD_PRELOAD": "/workspace/repo/payload.so",
            "PYTHONPATH": "/workspace/repo",
            "WORKLOAD_INPUT": "declared",
        }
    )
    policy = SandboxPolicy.from_config(
        {"version": 1, "enabled": True, "executionMode": "workspace", "backend": "docker"}
    )
    _, adapter = prepare_backend_plan(policy, SimpleNamespace(backend="docker"))
    api = docker.from_env()
    report["image_id"] = api.images.get(image).id
    client, options = adapter.configure(
        DockerSandboxClient(api), DockerSandboxClientOptions(image=image), prepared.manifest
    )
    workspace = SandboxWorkspace(
        client=client,
        options=options,
        manifest=prepared.manifest,
        snapshot=LocalSnapshotSpec(base_path=base / "snapshots"),
    )
    session = None
    python = (
        "import json,os,site,sys; print(json.dumps(dict(uid=os.getuid(), "
        "home=os.getenv('HOME'),path=os.getenv('PATH'),preload=os.getenv('LD_PRELOAD'), "
        "safe=sys.flags.safe_path,user_site=site.ENABLE_USER_SITE,sys_path=sys.path, "
        "input=os.getenv('WORKLOAD_INPUT'))))"
    )

    async def control_probe():
        result = await session.exec(
            "sh",
            "-c",
            'cd repo && exec /usr/local/bin/python3 -c "$1"',
            "probe",
            python,
            shell=False,
            user=user,
        )
        assert result.ok() and result.stderr == b"", result
        observed = json.loads(result.stdout)
        assert observed["uid"] == 1000 and observed["home"] == "/", observed
        assert observed["safe"] and not observed["user_site"], observed
        assert "/workspace/repo" not in observed["sys_path"], observed
        assert not observed["preload"] and observed["input"] is None, observed
        result = await session.exec("find", "repo/markers", "-type", "f", shell=False, user=user)
        assert result.ok() and result.stdout == b"", result
        return observed

    try:
        session = await workspace.start()
        report["container_id"] = session.state.container_id
        report["owner"] = adapter.owner
        report["before_seal"] = await control_probe()
        await adapter.seal(workspace)
        with await session.read(Path("repo/sample.txt"), user=user) as stream:
            assert stream.read() == b"synthetic project bytes\n"
        await session.write(
            Path("repo/control-write.txt"), io.BytesIO(b"control write\n"), user=user
        )
        report["after_seal"] = await control_probe()
        wrapped, _ = await prepare_command_environment(
            session,
            "cd repo && exec python3 -c " + shlex.quote(python),
            adapter.workload_environment,
            user=user,
            directory=".acceptance-env",
        )
        result = await session.exec(wrapped, shell=["sh", "-c"], user=user, timeout=10)
        assert result.ok(), result
        observed = json.loads(result.stdout)
        assert observed["home"] == "/workspace/repo/home" and observed["uid"] == 1000, observed
        assert observed["path"].startswith("/workspace/repo/bin:"), observed
        assert observed["preload"] == "/workspace/repo/payload.so", observed
        assert observed["input"] == "declared" and not observed["safe"], observed
        assert "payload.so" in result.stderr.decode(), result
        for name in ("sitecustomize", "usercustomize", "path-python3"):
            with await session.read(Path("repo/markers") / name, user=user) as stream:
                assert stream.read() == b"executed"
        report["explicit_workload"] = observed
        report["checks"] = [
            "control HOME uses immutable root",
            "control Python excludes project cwd and user site before and after seal",
            "SDK read/write helpers ignore workload PATH, PYTHONPATH and LD_PRELOAD",
            "seal resets helper cache and retains project data",
            "explicit nonroot workload retains HOME, PATH, LD_PRELOAD and normal Python imports",
        ]
    finally:
        try:
            await workspace.aclose()
        finally:
            try:
                result = (
                    await adapter.terminate(client, session)
                    if session is not None
                    else await adapter.terminate_by_owner(adapter.owner, creation_settled=True)
                )
                report["cleanup"] = result.status
                assert result.status == "confirmed-deleted", result
                assert not api.containers.list(
                    all=True, filters={"label": f"io.koder.workspace-control={adapter.owner}"}
                )
            finally:
                await adapter.aclose()
                prepared.cleanup()
                api.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="koder-mcp-acceptance:local")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    host = (
        os.environ.get("DOCKER_HOST")
        or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
        ).strip()
    )
    if not host.startswith("unix://"):
        parser.error("this local acceptance requires a Unix Docker socket")
    report = {"passed": False}
    with tempfile.TemporaryDirectory(prefix="koder-control-environment-") as directory:
        base = Path(directory)
        os.environ.clear()
        os.environ.update(
            HOME=str(base),
            XDG_CONFIG_HOME=str(base / "config"),
            XDG_DATA_HOME=str(base / "data"),
            XDG_CACHE_HOME=str(base / "cache"),
            PATH="/usr/bin:/bin",
            DOCKER_HOST=host,
            OPENAI_AGENTS_DISABLE_TRACING="1",
            OTEL_SDK_DISABLED="true",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
        )
        sys.path.insert(0, str(PROJECT_ROOT))
        try:
            asyncio.run(verify(base, args.image, report))
            report["passed"] = True
        except Exception as error:
            report["error"] = f"{type(error).__name__}: {error}"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
