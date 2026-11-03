"""Owned local or S3 snapshot storage and copy-on-seed workspace inputs."""

from __future__ import annotations

import asyncio
import tarfile
import tempfile
import uuid
from contextlib import suppress
from pathlib import Path

from agents.sandbox.session.dependencies import Dependencies
from agents.sandbox.snapshot import LocalSnapshotSpec, RemoteSnapshotSpec
from agents.sandbox.util.tar_utils import validate_tarfile

from koder_agent.utils.async_tasks import run_sync_owned

from .provider_options import resolve_environment_references

SNAPSHOT_DEPENDENCY = "koder.snapshot_store"


def validate_workspace_archive(stream):
    """Validate workspace tar bytes before allocating replacement compute."""
    from .backend_control import BackendControlError

    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r:*") as archive:
        validate_tarfile(archive, allow_external_symlink_targets=False)
        if any(member.mode & 0o6000 for member in archive.getmembers()):
            raise BackendControlError("workspace archive cannot contain setuid/setgid entries")
    stream.seek(0)


class S3SnapshotClient:
    def __init__(self, client, *, bucket: str, prefix: str):
        self.client = client
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.closed = False

    def key(self, snapshot_id):
        return f"{self.prefix}/{snapshot_id}.tar" if self.prefix else f"{snapshot_id}.tar"

    async def upload(self, snapshot_id, data):
        await run_sync_owned(self.client.upload_fileobj, data, self.bucket, self.key(snapshot_id))

    async def download(self, snapshot_id):
        stream = tempfile.TemporaryFile(mode="w+b")
        try:
            await run_sync_owned(
                self.client.download_fileobj, self.bucket, self.key(snapshot_id), stream
            )
            stream.seek(0)
            return stream
        except BaseException:
            stream.close()
            raise

    async def exists(self, snapshot_id):
        from botocore.exceptions import ClientError

        try:
            await run_sync_owned(
                self.client.head_object, Bucket=self.bucket, Key=self.key(snapshot_id)
            )
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
        return True

    async def aclose(self):
        if not self.closed:
            self.closed = True
            await run_sync_owned(self.client.close)


class SnapshotStore:
    def __init__(self, *, spec, client=None):
        self.spec = spec
        self.client = client
        self.dependencies = Dependencies()
        if client is not None:
            self.dependencies.bind_value(SNAPSHOT_DEPENDENCY, client)

    @classmethod
    async def from_config(cls, raw, data_root):
        if raw is None or raw == {"type": "local"}:
            return cls(spec=LocalSnapshotSpec(base_path=data_root / "snapshots"))
        if not isinstance(raw, dict) or raw.get("type") != "s3":
            raise ValueError("snapshotStore must be local or s3")
        unknown = set(raw) - {"type", "bucket", "prefix", "region", "endpoint_url", "profile"}
        if unknown:
            raise ValueError("unknown snapshotStore fields: " + ", ".join(sorted(unknown)))
        config = resolve_environment_references(raw)
        if not isinstance(config.get("bucket"), str) or not config["bucket"]:
            raise ValueError("an S3 snapshotStore requires a bucket")
        for key in ("prefix", "region", "endpoint_url", "profile"):
            if key in config and config[key] is not None and not isinstance(config[key], str):
                raise ValueError(f"snapshotStore.{key} must be a string")
        if config.get("prefix") is None:
            config["prefix"] = "koder/snapshots"

        client = None

        def create():
            nonlocal client
            import boto3

            session = boto3.Session(profile_name=config.get("profile"))
            client = session.client(
                "s3", region_name=config.get("region"), endpoint_url=config.get("endpoint_url")
            )

        try:
            await run_sync_owned(create)
        except BaseException:
            if client is not None:
                with suppress(Exception, asyncio.CancelledError):
                    await run_sync_owned(client.close)
            raise
        return cls(
            spec=RemoteSnapshotSpec(client_dependency_key=SNAPSHOT_DEPENDENCY),
            client=S3SnapshotClient(
                client, bucket=config["bucket"], prefix=config.get("prefix", "koder/snapshots")
            ),
        )

    async def seed(self, source, *, origin, authorize_read):
        if source is None:
            return self.spec
        if isinstance(source, str):
            source = {"path": source}
        if not isinstance(source, dict) or set(source) not in ({"path"}, {"id"}):
            raise ValueError("snapshot must contain either a local path or an id in snapshotStore")
        target = self.spec.build(uuid.uuid4().hex)
        stream = None
        try:
            if "path" in source:
                path = (origin / Path(source["path"]).expanduser()).resolve()
                await authorize_read(path)

                def open_source():
                    nonlocal stream
                    stream = path.open("rb")

                await run_sync_owned(open_source)
            else:
                snapshot_id = source["id"]
                if (
                    not isinstance(snapshot_id, str)
                    or not snapshot_id
                    or any(
                        char
                        not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                        for char in snapshot_id
                    )
                ):
                    raise ValueError("snapshot id must be a simple identifier")
                previous = self.spec.build(snapshot_id)
                stream = await previous.restore(dependencies=self.dependencies)
            await target.persist(stream, dependencies=self.dependencies)
        finally:
            if stream is not None:
                stream.close()
        return target

    async def checkpoint(self, session):
        snapshot = self.spec.build(uuid.uuid4().hex)
        stream = await session.persist_workspace()
        try:
            await snapshot.persist(stream, dependencies=session.dependencies)
        finally:
            stream.close()
        return snapshot

    async def copy(self, source):
        snapshot = self.spec.build(uuid.uuid4().hex)
        stream = await source.restore(dependencies=self.dependencies)
        try:
            await snapshot.persist(stream, dependencies=self.dependencies)
        finally:
            stream.close()
        return snapshot

    async def aclose(self):
        if self.client is not None:
            await self.client.aclose()
