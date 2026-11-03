"""Real UnixLocal SDK archives preserve Koder's recorded permission bits."""

from __future__ import annotations

import io
import os
import stat
import sys
import tarfile
from pathlib import Path

import pytest
from agents.sandbox.errors import WorkspaceArchiveWriteError
from agents.sandbox.manifest import Manifest
from agents.sandbox.snapshot import LocalSnapshotSpec

from koder_agent.harness.sandbox.registry import create_backend_client_and_options
from koder_agent.harness.sandbox.snapshots import SnapshotStore

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="UnixLocal requires POSIX")

FILE_MODES = (0o444, 0o445, 0o555, 0o640, 0o751, 0o666, 0o777)
DIRECTORY_MODES = {"private": 0o700, "private/shared": 0o750}


def populate(root):
    for relative, mode in DIRECTORY_MODES.items():
        path = root / relative
        path.mkdir()
        path.chmod(mode)
    for mode in FILE_MODES:
        path = root / "private/shared" / f"mode-{mode:o}"
        path.write_bytes(f"snapshot bytes {mode:o}\x00\n".encode())
        path.chmod(mode)
    (root / "link").symlink_to("private/shared/mode-444")


def assert_preserved(root):
    actual = {
        relative: stat.S_IMODE((root / relative).stat().st_mode) for relative in DIRECTORY_MODES
    }
    actual.update(
        {
            f"mode-{mode:o}": stat.S_IMODE(
                (root / "private/shared" / f"mode-{mode:o}").stat().st_mode
            )
            for mode in FILE_MODES
        }
    )
    assert actual == {
        **DIRECTORY_MODES,
        **{f"mode-{mode:o}": mode for mode in FILE_MODES},
    }
    for mode in FILE_MODES:
        assert (root / "private/shared" / f"mode-{mode:o}").read_bytes() == (
            f"snapshot bytes {mode:o}\x00\n".encode()
        )
    assert os.readlink(root / "link") == "private/shared/mode-444"


@pytest.mark.asyncio
@pytest.mark.parametrize("restore", ["resume", "seed"])
async def test_real_sdk_close_reopen_and_seed_preserve_modes(tmp_path, restore):
    client, options = create_backend_client_and_options("unix-local")
    spec = LocalSnapshotSpec(base_path=tmp_path / "snapshots")
    original = await client.create(snapshot=spec, options=options)
    root = Path(original.state.manifest.root)
    restored = None
    try:
        await original.start()
        populate(root)
        await original.aclose()
        payload = original.state.model_dump(mode="json")
        await client.delete(original)
        assert not root.exists()
        if restore == "resume":
            restored = await client.resume(client.deserialize_session_state(payload))
        else:
            store = SnapshotStore(spec=spec)

            async def authorize(path):
                assert path == spec.base_path / f"{original.state.snapshot.id}.tar"

            seed = await store.seed(
                {"path": str(spec.base_path / f"{original.state.snapshot.id}.tar")},
                origin=tmp_path,
                authorize_read=authorize,
            )
            restored = await client.create(snapshot=seed, options=options)
        await restored.start()
        assert_preserved(Path(restored.state.manifest.root))
    finally:
        if restored is not None:
            await restored.aclose()
            await client.delete(restored)
            assert not Path(restored.state.manifest.root).exists()
        await client.delete(original)
        assert not root.exists()


def archive(*members):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        for member, payload in members:
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    stream.seek(0)
    return stream


@pytest.mark.asyncio
async def test_hydration_strips_special_bits_and_never_chmods_symlinks(tmp_path):
    client, options = create_backend_client_and_options("unix-local")
    session = await client.create(
        manifest=Manifest(root=str(tmp_path / "workspace")), options=options
    )
    root = Path(session.state.manifest.root)
    archived_root = tarfile.TarInfo(".")
    archived_root.type = tarfile.DIRTYPE
    archived_root.mode = 0o7770
    directory = tarfile.TarInfo("private")
    directory.type = tarfile.DIRTYPE
    directory.mode = 0o7750
    regular = tarfile.TarInfo("private/file")
    regular.mode = 0o7444
    link = tarfile.TarInfo("link")
    link.type = tarfile.SYMTYPE
    link.linkname = "private/file"
    link.mode = 0o777
    try:
        with archive(
            (archived_root, b""), (directory, b""), (regular, b"private"), (link, b"")
        ) as stream:
            await session.hydrate_workspace(stream)
        assert stat.S_IMODE(root.stat().st_mode) == 0o770
        assert stat.S_IMODE((root / "private").stat().st_mode) == 0o750
        assert stat.S_IMODE((root / "private/file").stat().st_mode) == 0o444
        assert (root / "private/file").read_bytes() == b"private"
        assert os.readlink(root / "link") == "private/file"
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_mode_compatibility_does_not_change_unadapted_sdk_clients(tmp_path):
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    raw = UnixLocalSandboxClient(inherit_host_environment=False)
    adapted, options = create_backend_client_and_options("unix-local")
    regular = tarfile.TarInfo("file")
    regular.mode = 0o444
    for client, expected, name in ((adapted, 0o444, "adapted"), (raw, 0o644, "raw")):
        root = tmp_path / name
        session = await client.create(manifest=Manifest(root=str(root)), options=options)
        try:
            with archive((regular, b"same")) as stream:
                await session.hydrate_workspace(stream)
            assert stat.S_IMODE((root / "file").stat().st_mode) == expected
            assert (root / "file").read_bytes() == b"same"
        finally:
            await session.aclose()


@pytest.mark.asyncio
async def test_hydration_rejects_existing_symlink_parent_without_changing_target(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "file"
    target.write_bytes(b"outside")
    target.chmod(0o444)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "alias").symlink_to(outside, target_is_directory=True)
    member = tarfile.TarInfo("alias/file")
    member.mode = 0o777
    client, options = create_backend_client_and_options("unix-local")
    session = await client.create(manifest=Manifest(root=str(root)), options=options)
    try:
        with archive((member, b"changed")) as stream:
            with pytest.raises(WorkspaceArchiveWriteError):
                await session.hydrate_workspace(stream)
        assert target.read_bytes() == b"outside"
        assert stat.S_IMODE(target.stat().st_mode) == 0o444
    finally:
        await session.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", ["traversal", "absolute", "hardlink", "device", "symlink-parent", "external-link"]
)
async def test_malformed_archive_still_rejected_before_extract_or_chmod(tmp_path, bad):
    outside = tmp_path / "outside"
    outside.write_bytes(b"untouched")
    outside.chmod(0o640)
    root = tmp_path / "workspace"
    root.mkdir()
    existing = root / "existing"
    existing.write_bytes(b"existing")
    existing.chmod(0o444)
    safe = tarfile.TarInfo("existing")
    safe.mode = 0o777
    unsafe = tarfile.TarInfo("bad")
    members = [(safe, b"changed")]
    if bad == "traversal":
        unsafe.name = "../outside"
    elif bad == "absolute":
        unsafe.name = str(outside)
    elif bad == "hardlink":
        unsafe.type = tarfile.LNKTYPE
        unsafe.linkname = "existing"
    elif bad == "device":
        unsafe.type = tarfile.CHRTYPE
    elif bad == "symlink-parent":
        unsafe.type = tarfile.SYMTYPE
        unsafe.linkname = "existing"
        members.append((tarfile.TarInfo("bad/child"), b"changed"))
    else:
        unsafe.type = tarfile.SYMTYPE
        unsafe.linkname = "../outside"
    members.append((unsafe, b""))
    client, options = create_backend_client_and_options("unix-local")
    session = await client.create(manifest=Manifest(root=str(root)), options=options)
    try:
        with archive(*members) as stream:
            with pytest.raises(WorkspaceArchiveWriteError):
                await session.hydrate_workspace(stream)
        assert outside.read_bytes() == b"untouched"
        assert stat.S_IMODE(outside.stat().st_mode) == 0o640
        assert existing.read_bytes() == b"existing"
        assert stat.S_IMODE(existing.stat().st_mode) == 0o444
    finally:
        await session.aclose()
