"""Selected provider leases use isolated files and kernel process ownership."""

from __future__ import annotations

import asyncio
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from koder_agent.auth import provider_leases
from koder_agent.auth.oauth_vault import OAuthMigrationError
from koder_agent.auth.provider_leases import ProviderLegacyLease, wait_provider_legacy_idle
from koder_agent.auth.token_storage import OAuthVaultRequiredError, TokenStorage

pytestmark = pytest.mark.asyncio


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "koder_agent.auth.token_storage.SecureStorage",
        lambda: SimpleNamespace(is_available=lambda: False),
    )
    return TokenStorage(tmp_path / "tokens")


@pytest.mark.parametrize("provider", ["google", "claude", "chatgpt", "antigravity"])
async def test_active_lease_blocks_wait_and_closes_independently_of_refresh(source, provider):
    lease = ProviderLegacyLease(source, provider)
    lease.acquire()
    path = source.base_dir / lease.name
    refresh = source.refresh_lock(provider)
    refresh.acquire(timeout=0)
    try:
        lease.check()
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert path.read_bytes() == b""
        with pytest.raises(OAuthMigrationError, match="still active"):
            await wait_provider_legacy_idle(source, provider, timeout=0.01)
        lease.close()
    finally:
        refresh.release()
        lease.close()
    assert not path.exists()
    await wait_provider_legacy_idle(source, provider, timeout=0.01)


async def test_pending_route_rejects_new_uses_and_checks_but_allows_close(source):
    lease = ProviderLegacyLease(source, "google")
    lease.acquire()
    try:
        with source._provider_lock("google"):
            source.vault_route_path("google").write_text('{"phase":"pending"}')
        with pytest.raises(OAuthVaultRequiredError):
            lease.check()
        replacement = ProviderLegacyLease(source, "google")
        with pytest.raises(OAuthVaultRequiredError):
            replacement.acquire()
        assert not (source.base_dir / replacement.name).exists()
        with pytest.raises(OAuthMigrationError, match="still active"):
            await wait_provider_legacy_idle(source, "google", timeout=0.01)
    finally:
        lease.close()
    await wait_provider_legacy_idle(source, "google", timeout=0.01)


@pytest.mark.parametrize("damage", ["content", "symlink", "mode", "hardlink", "name", "fifo"])
async def test_invalid_lease_is_preserved_without_mutating_it(source, tmp_path, damage):
    if damage in {"mode", "fifo"} and os.name != "posix":
        pytest.skip("POSIX file contract")
    lease = ProviderLegacyLease(source, "google")
    path = source.base_dir / (".google.use-invalid.lock" if damage == "name" else lease.name)
    target = tmp_path / "target"
    target.write_bytes(b"synthetic-content")
    target.chmod(0o600)
    if damage == "symlink":
        path.symlink_to(target)
    elif damage == "hardlink":
        os.link(target, path)
    elif damage == "fifo":
        os.mkfifo(path, 0o600)
    else:
        path.write_bytes(b"synthetic-content" if damage == "content" else b"")
        path.chmod(0o644 if damage == "mode" else 0o600)
    before = path.lstat()
    with pytest.raises(OAuthMigrationError, match="preserved"):
        await wait_provider_legacy_idle(source, "google", timeout=0.01)
    after = path.lstat()
    assert (after.st_dev, after.st_ino, after.st_mode, after.st_size) == (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
    )
    assert target.read_bytes() == b"synthetic-content"
    if damage == "content":
        assert path.read_bytes() == b"synthetic-content"


@pytest.mark.skipif(os.name == "nt", reason="Windows prevents replacing a locked file")
async def test_replaced_lease_inode_is_preserved_on_check_and_close(source):
    lease = ProviderLegacyLease(source, "google")
    lease.acquire()
    path = source.base_dir / lease.name
    path.unlink()
    path.write_bytes(b"")
    path.chmod(0o600)
    replacement = path.stat()
    with pytest.raises(OSError):
        lease.check()
    with pytest.raises(OSError, match="changed"):
        lease.close()
    assert (path.stat().st_dev, path.stat().st_ino) == (
        replacement.st_dev,
        replacement.st_ino,
    )


async def test_probe_does_not_recreate_disappeared_lease(source, monkeypatch):
    lease = ProviderLegacyLease(source, "google")
    path = source.base_dir / lease.name
    path.write_bytes(b"")
    path.chmod(0o600)
    original = provider_leases._open_lease

    def disappear(selected_path, *, create):
        assert selected_path == path and not create
        path.unlink()
        return original(selected_path, create=create)

    monkeypatch.setattr(provider_leases, "_open_lease", disappear)
    await wait_provider_legacy_idle(source, "google", timeout=0.01)
    assert not path.exists()


async def test_close_requires_confirmed_removal_and_can_retry(source, monkeypatch):
    lease = ProviderLegacyLease(source, "google")
    lease.acquire()
    path = source.base_dir / lease.name
    original = Path.unlink

    def ignore_lease_unlink(selected_path, *args, **kwargs):
        if selected_path != path:
            return original(selected_path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", ignore_lease_unlink)
        with pytest.raises(OSError, match="not confirmed"):
            lease.close()
    assert path.exists()
    lease.close()
    assert not path.exists()


async def test_different_provider_and_source_are_not_blocked_or_inspected(source, tmp_path):
    lease = ProviderLegacyLease(source, "google")
    lease.acquire()
    unrelated = source.base_dir / ".google.use-invalid.lock"
    unrelated.write_bytes(b"preserve other provider")
    other_source = TokenStorage(tmp_path / "other-tokens")
    try:
        with source._provider_lock("google"):
            other_lease = ProviderLegacyLease(source, "claude")
            other_lease.acquire()
            other_lease.check()
            other_lease.close()
            await wait_provider_legacy_idle(source, "claude", timeout=0.01)
            await wait_provider_legacy_idle(other_source, "google", timeout=0.01)
        assert unrelated.read_bytes() == b"preserve other provider"
    finally:
        lease.close()


async def test_copilot_uses_its_existing_native_lease(source):
    with pytest.raises(ValueError, match="Unsupported"):
        ProviderLegacyLease(source, "github_copilot")
    with pytest.raises(ValueError, match="Unsupported"):
        await wait_provider_legacy_idle(source, "github_copilot", timeout=0.01)


async def test_process_crash_releases_kernel_lock(source, tmp_path, python_child_environment):
    script = """
import os
import sys
from koder_agent.auth import token_storage
from koder_agent.auth.provider_leases import ProviderLegacyLease

token_storage.SecureStorage.is_available = lambda self: False
source = token_storage.TokenStorage(sys.argv[1])
lease = ProviderLegacyLease(source, "google")
lease.acquire()
print(lease.name, flush=True)
sys.stdin.buffer.read(1)
os._exit(74)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(source.base_dir)],
        cwd=tmp_path,
        env=python_child_environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        name = (await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), 20)).strip()
        assert name, process.stderr.read()
        path = source.base_dir / name
        assert path.is_file()
        with pytest.raises(OAuthMigrationError, match="still active"):
            await wait_provider_legacy_idle(source, "google", timeout=0.01)
        process.stdin.write("x")
        process.stdin.flush()
        assert await asyncio.to_thread(process.wait, timeout=10) == 74
        assert path.exists()
        await wait_provider_legacy_idle(source, "google", timeout=0.1)
        assert not path.exists()
    finally:
        if process.poll() is None:
            process.kill()
        await asyncio.to_thread(process.wait, timeout=10)
        process.stdin.close()
        process.stdout.close()
        process.stderr.close()
