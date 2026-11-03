"""Real S3-compatible storage cases for docker_workspace_acceptance.py."""

from __future__ import annotations

import asyncio
import io
import os
import shlex
import sys
import tarfile
import time
import uuid

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError


async def verify_storage(
    *,
    base,
    client,
    report,
    workspace,
    invoke,
    command,
    finish,
    run_id,
    label,
    storage_image,
    credential_file=False,
):
    report["storage_credential_source"] = "external-file" if credential_file else "fields"
    access_key = "GK" + uuid.uuid4().hex
    secret_key = uuid.uuid4().hex + uuid.uuid4().hex
    if credential_file:
        # Match the synthetic, unprivileged test service credentials in the fixture image.
        access_key = "GK" + "0" * 32
        secret_key = "0" * 64
    bucket = "sandbox-fixture"
    configuration = (
        'metadata_dir = "/tmp/meta"\ndata_dir = "/tmp/data"\ndb_engine = "sqlite"\n'
        'replication_factor = 1\nrpc_bind_addr = "[::]:3901"\n'
        'rpc_public_addr = "127.0.0.1:3901"\n'
        f'rpc_secret = "{uuid.uuid4().hex + uuid.uuid4().hex}"\n'
        '[s3_api]\ns3_region = "garage"\napi_bind_addr = "[::]:3900"\n'
        'root_domain = ".s3.garage.localhost"\n'
    ).encode()
    report["storage_image_id"] = client.images.get(storage_image).id
    service = client.containers.create(
        storage_image,
        command=["/garage", "server", "--single-node", "--default-bucket"],
        environment={
            "GARAGE_DEFAULT_ACCESS_KEY": access_key,
            "GARAGE_DEFAULT_SECRET_KEY": secret_key,
            "GARAGE_DEFAULT_BUCKET": bucket,
        },
        ports={"3900/tcp": ("127.0.0.1", None)},
        network_mode="bridge",
        labels={label: run_id},
    )
    report["storage_containers"] = [service.id]
    runtimes = []
    s3 = None
    try:
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w") as archive:
            entry = tarfile.TarInfo("garage.toml")
            entry.size = len(configuration)
            entry.mode = 0o600
            archive.addfile(entry, io.BytesIO(configuration))
        service.put_archive("/etc", payload.getvalue())
        service.start()
        service.reload()
        port = service.attrs["NetworkSettings"]["Ports"]["3900/tcp"][0]["HostPort"]
        host_endpoint = f"http://127.0.0.1:{port}"
        address = service.attrs["NetworkSettings"]["Networks"]["bridge"]["IPAddress"]
        compute_endpoint = f"http://{address}:3900"
        s3 = boto3.client(
            "s3",
            endpoint_url=host_endpoint,
            region_name="garage",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(
                connect_timeout=2,
                read_timeout=3,
                retries={"max_attempts": 1},
                s3={"addressing_style": "path"},
            ),
        )
        deadline = time.monotonic() + 30
        while True:
            try:
                await asyncio.to_thread(s3.head_bucket, Bucket=bucket)
                break
            except (ClientError, EndpointConnectionError):
                if time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(0.2)
        await asyncio.to_thread(
            s3.put_object, Bucket=bucket, Key="input/seed.txt", Body=b"remote original\n"
        )
        os.environ["FIXTURE_S3_ACCESS_KEY"] = access_key
        os.environ["FIXTURE_S3_SECRET_KEY"] = secret_key
        os.environ["AWS_ACCESS_KEY_ID"] = access_key
        os.environ["AWS_SECRET_ACCESS_KEY"] = secret_key

        def mount(read_only):
            result = {
                "type": "s3_mount",
                "bucket": bucket,
                "prefix": "input",
                "region": "garage",
                "s3_provider": "Other",
                "endpoint_url": compute_endpoint,
                "access_key_id": {"$env": "FIXTURE_S3_ACCESS_KEY"},
                "secret_access_key": {"$env": "FIXTURE_S3_SECRET_KEY"},
                "read_only": read_only,
                "mount_strategy": {"type": "in_container", "pattern": {"type": "rclone"}},
            }
            if credential_file:
                result.pop("access_key_id")
                result.pop("secret_access_key")
                result["mount_strategy"]["pattern"].update(
                    config_file_path="/etc/koder-storage-fixture.conf", remote_name="fixture"
                )
            return result

        settings = {
            "cwd": "",
            "manifest": {"entries": {"data": mount(False), "readonly": mount(True)}},
            "mountCredentialExposure": {"mountScoped": ["data", "readonly"]},
            "snapshotStore": {
                "type": "s3",
                "bucket": bucket,
                "prefix": "snapshots",
                "region": "garage",
                "endpoint_url": host_endpoint,
            },
        }
        if credential_file:
            settings["mountCredentialExposure"] = {"broad": ["data", "readonly"]}
        async with asyncio.timeout(60):
            runtime = await workspace("storage", network=True, **settings)
        runtimes.append(runtime)
        if credential_file:
            identity = (await runtime.workspace.start()).state.container_id
            assert not any(
                item["Type"] == "bind" for item in client.containers.get(identity).attrs["Mounts"]
            )
        inspect_mounts = (
            "from pathlib import Path; "
            "print('\\n'.join(line for line in Path('/proc/self/mountinfo').read_text().splitlines() "
            "if line.split()[4] in ['/workspace/data','/workspace/readonly']))"
        )
        mounted = await finish(
            runtime, await command(runtime, "python3 -c " + shlex.quote(inspect_mounts), timeout=5)
        )
        mount_lines = mounted["output"].splitlines()
        assert len(mount_lines) == 2 and all(" - fuse.rclone " in line for line in mount_lines), (
            mounted
        )
        assert any(
            line.split()[4] == "/workspace/readonly" and "ro" in line.split()[5].split(",")
            for line in mount_lines
        ), mounted
        isolated = await finish(
            runtime,
            await command(
                runtime,
                'test -z "${AWS_ACCESS_KEY_ID+x}" && test -z "${AWS_SECRET_ACCESS_KEY+x}"',
                timeout=5,
            ),
        )
        assert isolated["exit_code"] == 0, isolated
        assert "remote original" in await invoke(runtime, "read_file", path="data/seed.txt")
        assert "remote original" in await invoke(runtime, "read_file", path="readonly/seed.txt")
        write = await finish(
            runtime,
            await command(runtime, "printf written-through-mount > data/result.txt", timeout=10),
        )
        assert write["exit_code"] == 0, write
        deadline = time.monotonic() + 10
        while True:
            try:
                response = await asyncio.to_thread(
                    s3.get_object, Bucket=bucket, Key="input/result.txt"
                )
                with response["Body"] as body:
                    assert body.read() == b"written-through-mount"
                break
            except ClientError:
                if time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(0.2)
        denied = await finish(
            runtime, await command(runtime, "printf forbidden > readonly/forbidden.txt", timeout=5)
        )
        assert denied["exit_code"] != 0, denied
        listed = await asyncio.to_thread(
            s3.list_objects_v2, Bucket=bucket, Prefix="input/forbidden.txt"
        )
        assert not listed.get("Contents"), listed
        report["checks"].append("real S3-compatible mount read/write and read-only denial")
        snapshot = await runtime.snapshot()
        response = await asyncio.to_thread(
            s3.get_object, Bucket=bucket, Key=f"snapshots/{snapshot['id']}.tar"
        )
        with response["Body"] as body:
            data = body.read()
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            names = [name.removeprefix("./") for name in archive.getnames()]
            assert not any(name.startswith(("data/", "readonly/")) for name in names), names
            for member in archive.getmembers():
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        content = stream.read()
                        assert all(
                            value.encode() not in content for value in (access_key, secret_key)
                        ), member.name
        await runtime.aclose()
        saved = (base / "storage" / "state.json").read_text()
        assert all(value not in saved for value in (access_key, secret_key))
        report["checks"].append(
            "S3 snapshot storage excludes mounted objects and helper credentials"
        )
        await asyncio.to_thread(
            s3.put_object, Bucket=bucket, Key="input/seed.txt", Body=b"remote after snapshot\n"
        )
        async with asyncio.timeout(60):
            restored = await workspace("storage", network=True, **settings)
        runtimes.append(restored)
        assert "remote after snapshot" in await invoke(restored, "read_file", path="data/seed.txt")
        assert "written-through-mount" in await invoke(
            restored, "read_file", path="data/result.txt"
        )
        report["checks"].append("restored S3 mounts reconnect current remote objects")
    finally:
        cleanup = []
        for runtime in runtimes:
            try:
                await runtime.aclose()
            except BaseException as error:
                cleanup.append(type(error).__name__)
        if s3 is not None:
            s3.close()
        try:
            service.remove(force=True, v=True)
        except Exception as error:
            cleanup.append(type(error).__name__)
        if cleanup:
            report["storage_cleanup_errors"] = cleanup
            if sys.exception() is None:
                raise RuntimeError("storage cleanup failed")
