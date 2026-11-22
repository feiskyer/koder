"""Own native Copilot cache work until its actual executor work has settled."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import os
import re
import stat
import threading
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from koder_agent.utils.async_tasks import run_sync_owned

from .token_storage import OAuthVaultRequiredError

_native_use = contextvars.ContextVar("copilot_native_use", default=None)
_owned_loops = weakref.WeakSet()
_unconfirmed = set()
_cleanup_tasks: set[asyncio.Task] = set()


def _cleanup_done(task: asyncio.Task) -> None:
    _cleanup_tasks.discard(task)
    if not task.cancelled():
        task.exception()


def native_lease_directory(source) -> Path:
    return source.base_dir / ".github_copilot.native"


def require_legacy_copilot(source=None) -> None:
    if source is None:
        from .client_integration import get_token_storage

        source = get_token_storage()
    route = source.vault_route_path("github_copilot")
    if route.exists() or route.is_symlink():
        raise OAuthVaultRequiredError(
            "Copilot uses Vault; native cache access is forbidden after migration"
        )


def _new_lease(source):
    directory = native_lease_directory(source)
    if directory.is_symlink():
        raise ValueError("Refusing a symbolic-link Copilot native lease directory")
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / (uuid.uuid4().hex + ".lock")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    lock = FileLock(str(path), thread_local=False, mode=0o600)
    lock.acquire(timeout=0)
    return path, lock


def _release_lease(path, lock):
    lock.release()
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        # A concurrent migration may have acquired this now-idle lock on Windows.
        # Its scan can remove the empty record after releasing that probe.
        pass


class _NativeUse:
    def __init__(self, path, lease, *, tracked):
        self.path, self.lease, self.tracked = path, lease, tracked
        self.mutex = threading.Lock()
        self.futures = set()
        self.submitting = 0
        self.ended = False
        self.failed = False
        self.released = False
        self.unconfirmed = False

    def reserve(self):
        with self.mutex:
            if self.ended:
                return False
            self.submitting += 1
            return True

    def submitted(self, future):
        with self.mutex:
            self.futures.add(future)
            self.submitting -= 1
        future.add_done_callback(lambda _: self.settle())
        self.settle()

    def submission_failed(self):
        with self.mutex:
            self.submitting -= 1
            # submit() can fail while starting a worker after queuing its work.
            # Without its raw Future, an exception is not proof of no cache I/O.
            self.unconfirmed = True
        self.settle()

    def finish(self, *, failed=False):
        with self.mutex:
            self.ended, self.failed = True, failed
        self.settle()

    def settle(self):
        # Completion callbacks may run on a worker or the loop. Never count
        # bookkeeping as another native operation owned by this same lease.
        token = _native_use.set(None)
        try:
            with self.mutex:
                if self.released or not self.ended or self.submitting:
                    return
                if any(not future.done() for future in self.futures):
                    return
                futures = tuple(self.futures)
                self.futures.clear()
                uncertain = self.unconfirmed or (not self.tracked and self.failed)
                if uncertain:
                    _unconfirmed.add(self)
                else:
                    self.released = True
            for future in futures:
                if future.cancelled() or future.exception() is not None:
                    continue
                result = future.result()
                if (
                    inspect.iscoroutine(result)
                    and inspect.getcoroutinestate(result) == inspect.CORO_CREATED
                ):
                    result.close()
            if not uncertain:
                _release_lease(self.path, self.lease)
        finally:
            _native_use.reset(token)


class _NativeExecutor(ThreadPoolExecutor):
    def submit(self, function, /, *args, **kwargs):
        owner = _native_use.get()
        tracked = owner is not None and owner.reserve()
        try:
            future = super().submit(function, *args, **kwargs)
        except BaseException:
            if tracked:
                owner.submission_failed()
            raise
        if tracked:
            owner.submitted(future)
        return future


def install_native_executor(loop) -> None:
    """Install only on a newly created loop whose lifecycle Koder owns."""
    if loop.is_running():
        raise RuntimeError("Install native work tracking before starting the owned loop")
    if loop not in _owned_loops:
        loop.set_default_executor(_NativeExecutor(thread_name_prefix="asyncio"))
        _owned_loops.add(loop)


class _NativeStream:
    def __init__(self, stream, owner):
        self.stream, self.owner = stream, owner
        self.iterator = stream.__aiter__()
        self.closed = False
        self.close_task = None
        self.failed = False
        self.active_reads = 0
        self.close_complete = False

    def _finish_owner(self):
        if self.close_complete and not self.active_reads:
            self.owner.finish(failed=self.failed)

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.closed:
            raise StopAsyncIteration
        self.active_reads += 1
        token = _native_use.set(self.owner)
        try:
            item = await anext(self.iterator)
            if self.closed:
                raise StopAsyncIteration
            return item
        except StopAsyncIteration:
            await self.aclose()
            raise
        except asyncio.CancelledError:
            self._ensure_close_task(failed=True)
            raise
        except BaseException:
            try:
                await self._close(failed=True)
            except Exception:
                # A failing cleanup must not replace the read error being raised.
                pass
            raise
        finally:
            _native_use.reset(token)
            self.active_reads -= 1
            self._finish_owner()

    def _ensure_close_task(self, *, failed=False):
        self.failed |= failed
        self.closed = True
        if self.close_task is None:

            async def finish():
                token = _native_use.set(self.owner)
                try:
                    close = getattr(self.stream, "aclose", None) or getattr(
                        self.stream, "close", None
                    )
                    if close is not None:
                        result = close()
                        if inspect.isawaitable(result):
                            await result
                except BaseException as error:
                    self.failed = True
                    error.unsafe_to_replay = True
                    raise
                finally:
                    _native_use.reset(token)
                    self.close_complete = True
                    self._finish_owner()

            self.close_task = asyncio.create_task(finish())
            _cleanup_tasks.add(self.close_task)
            self.close_task.add_done_callback(_cleanup_done)
        return self.close_task

    async def _close(self, *, failed=False):
        task = self._ensure_close_task(failed=failed)
        await asyncio.shield(task)

    async def aclose(self):
        await self._close()


def _mentions_copilot(value, seen):
    if isinstance(value, str):
        return value.lower().removeprefix("litellm/").startswith("github_copilot/")
    if not isinstance(value, (dict, list, tuple)) or id(value) in seen:
        return False
    seen.add(id(value))
    if isinstance(value, dict):
        return (
            value.get("custom_llm_provider") == "github_copilot"
            or _mentions_copilot(value.get("model"), seen)
            or _mentions_copilot(value.get("fallbacks"), seen)
        )
    return any(_mentions_copilot(item, seen) for item in value)


async def native_call(model, operation, *, request_kwargs=None):
    """Keep the original SDK dispatch and cancellation while owning cache work."""
    from koder_agent.litellm_cost_map import get_litellm

    kwargs = request_kwargs or {}
    fallbacks = kwargs.get("fallbacks") or get_litellm().model_fallbacks
    if not _mentions_copilot({**kwargs, "model": model, "fallbacks": fallbacks}, set()):
        return await operation()
    from .client_integration import get_token_storage
    from .oauth_vault import _lease

    bookkeeping = _native_use.set(None)
    owner = None
    try:
        source = await run_sync_owned(get_token_storage)
        admission = await run_sync_owned(source.refresh_lock, "github_copilot")
        tracked = asyncio.get_running_loop() in _owned_loops

        def allocate():
            nonlocal owner
            path, lease = _new_lease(source)
            owner = _NativeUse(path, lease, tracked=tracked)

        async with _lease(admission, 30):
            await run_sync_owned(require_legacy_copilot, source)
            await run_sync_owned(allocate)
    except BaseException:
        if owner is not None:
            owner.finish()
        raise
    finally:
        _native_use.reset(bookkeeping)
    token = _native_use.set(owner)
    try:
        result = await operation()
    except BaseException:
        owner.finish(failed=True)
        raise
    finally:
        _native_use.reset(token)
    if hasattr(result, "__aiter__"):
        return _NativeStream(result, owner)
    if isinstance(result, tuple) and len(result) == 2 and hasattr(result[1], "__aiter__"):
        return result[0], _NativeStream(result[1], owner)
    owner.finish()
    return result


def _idle_probe(source) -> bool:
    directory = native_lease_directory(source)
    if not directory.exists() and not directory.is_symlink():
        return True
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Invalid Copilot native lease directory")
    idle = True
    for path in tuple(directory.iterdir()):
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            continue
        if (
            not re.fullmatch(r"[0-9a-f]{32}\.lock", path.name)
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_size
        ):
            raise ValueError("Invalid Copilot native lease record; preserved it")
        probe = FileLock(str(path), thread_local=False, mode=0o600)
        try:
            probe.acquire(timeout=0)
        except FileLockTimeout:
            idle = False
        else:
            _release_lease(path, probe)
    return idle


async def wait_native_idle(source, *, timeout=30) -> None:
    """Caller holds the existing refresh lock to exclude new native admission."""
    from .oauth_vault import OAuthMigrationError

    token = _native_use.set(None)
    try:
        deadline = asyncio.get_running_loop().time() + timeout
        while not await run_sync_owned(_idle_probe, source):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise OAuthMigrationError(
                    "Copilot native cache work is still active; retry after it settles"
                )
            await asyncio.sleep(min(0.05, remaining))
    finally:
        _native_use.reset(token)
