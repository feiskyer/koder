"""Keep SDK Git materialization scratch space inside the compute workspace."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Literal

from agents.sandbox.entries import GitRepo
from agents.sandbox.errors import GitCloneError, GitCopyError, GitMissingInImageError

from koder_agent.utils.async_tasks import await_owned_task


class WorkspaceGitRepo(GitRepo):
    type: Literal["koder_git_repo"] = "koder_git_repo"

    async def apply(self, session, dest, base_dir):
        subpath = self._validate_subpath()
        if not (await session.exec("command -v git >/dev/null 2>&1")).ok():
            raise GitMissingInImageError(context={"repo": self.repo, "ref": self.ref})
        relative = Path(f".koder-git-{uuid.uuid4().hex}")
        session.register_persist_workspace_skip_path(relative)
        temporary = str(Path(session.state.manifest.root) / relative)
        url = f"https://{self.host}/{self.repo}.git"
        try:
            original_error = None
            if self._looks_like_commit_ref(self.ref):
                result = await self._fetch_commit_ref(session=session, url=url, tmp_dir=temporary)
                if not result.ok():
                    original_error = result
                    await session.rm(temporary, recursive=True)
                    result = await self._clone_named_ref(
                        session=session, url=url, tmp_dir=temporary
                    )
            else:
                result = await self._clone_named_ref(session=session, url=url, tmp_dir=temporary)
            if not result.ok():
                result = original_error or result
                raise GitCloneError(
                    url=url,
                    ref=self.ref,
                    stderr=result.stderr.decode("utf-8", errors="replace"),
                    context={"repo": self.repo, "subpath": self.subpath},
                )
            source = self._git_src_root(temporary, subpath)
            dest = session.normalize_path(dest, for_write=True)
            await session.mkdir(dest, parents=True)
            # Unix-local rebases argv paths and drops trailing '/.'. Add that
            # contents suffix inside the shell, after the SDK's path rewrite.
            copied = await session.exec(
                "sh",
                "-c",
                'cp -R -- "$1/." "$2/"',
                "koder-git-copy",
                source,
                str(dest),
                shell=False,
            )
            if not copied.ok():
                raise GitCopyError(
                    src_root=source,
                    dest=dest,
                    stderr=copied.stderr.decode("utf-8", errors="replace"),
                    context={"repo": self.repo, "ref": self.ref, "subpath": self.subpath},
                )
        finally:
            await await_owned_task(asyncio.create_task(session.rm(temporary, recursive=True)))
        await self._apply_metadata(session, dest)
        return []
