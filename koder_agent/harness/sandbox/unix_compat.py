"""Keep recorded workspace permissions across UnixLocal SDK snapshot restores."""

import os
import tarfile
from pathlib import Path

from agents.sandbox.errors import WorkspaceArchiveWriteError
from agents.sandbox.util.blocking_io import run_blocking_workspace_io
from agents.sandbox.util.tar_utils import (
    UnsafeTarMemberError,
    safe_extract_tarfile,
    safe_tar_member_rel_path,
)


def _restore_modes(tar, *, root, files):
    directories = {}
    for member in tar.getmembers():
        relative = safe_tar_member_rel_path(member, allow_symlinks=True)
        if member.issym():
            continue
        path = root / relative if relative is not None else root
        mode = member.mode & 0o777
        if member.isdir():
            directories[path] = mode
        else:
            # SDK reads reject symlink parents/leaves and open only regular files.
            with files.read(path) as stream:
                os.fchmod(stream.fileno(), mode)

    # Keep parents traversable until all descendants have their final permissions.
    for path in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        with files.directory(path) as fd:
            os.fchmod(fd, directories[path])


def snapshot_mode_client(client_type):
    """Adapt only this client's sessions; retain SDK validation and lifecycle."""

    class SnapshotModeUnixClient(client_type):
        def _wrap_session(self, inner, *, instrumentation=None):
            async def hydrate_workspace(data):
                root = Path(inner.state.manifest.root)

                def extract():
                    with tarfile.open(fileobj=data, mode="r:*") as tar:
                        safe_extract_tarfile(tar, root=root, allow_external_symlink_targets=False)
                        _restore_modes(tar, root=root.resolve(), files=inner._files)

                try:
                    await run_blocking_workspace_io(extract)
                except UnsafeTarMemberError as error:
                    raise WorkspaceArchiveWriteError(
                        path=root,
                        context={"reason": error.reason, "member": error.member},
                        cause=error,
                    ) from error
                except (tarfile.TarError, OSError) as error:
                    raise WorkspaceArchiveWriteError(path=root, cause=error) from error

            # The SDK tar data policy forces owner-write and drops directory modes.
            # Koder verifies all 0777 bits against its saved content record on resume.
            inner.hydrate_workspace = hydrate_workspace
            return super()._wrap_session(inner, instrumentation=instrumentation)

    return SnapshotModeUnixClient
