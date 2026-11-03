"""Cross-process legacy MCP retirement with isolated, credential-free files."""

from __future__ import annotations

import asyncio
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from koder_agent.mcp import oauth, oauth_leases
from koder_agent.mcp.oauth_leases import LegacyMCPLease, wait_legacy_mcp_idle
from koder_agent.mcp.oauth_vault import MCPOAuthMigrationError

pytestmark = pytest.mark.asyncio


@pytest.fixture
def selected(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return oauth.OAuthCacheIdentity.create(
        "lease-test",
        "https://mcp.example.invalid/resource",
        oauth.MCPOAuthConfig(client_id="synthetic-client"),
        client_secret=None,
        callback_port=None,
    )


async def test_active_lease_blocks_wait_and_close_releases_it(selected):
    lease = LegacyMCPLease(selected)
    directory = oauth._token_dir(selected)
    assert not directory.exists()
    lease.acquire()
    path = directory / lease.name
    try:
        lease.check()
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert path.read_bytes() == b""
        with pytest.raises(MCPOAuthMigrationError, match="still active"):
            await wait_legacy_mcp_idle(selected, timeout=0.01)
    finally:
        lease.close()
    lease.close()
    await wait_legacy_mcp_idle(selected, timeout=0.01)
    assert not path.exists()


async def test_pending_route_blocks_admission_and_checks(selected):
    lease = LegacyMCPLease(selected)
    lease.acquire()
    try:
        directory = oauth._token_dir(selected)
        route = directory / oauth._VAULT_ROUTE_NAME
        route.write_text('{"phase":"pending"}')
        route.chmod(0o600)
        with pytest.raises(oauth.OAuthVaultRequiredError):
            lease.check()
        replacement = LegacyMCPLease(selected)
        with pytest.raises(oauth.OAuthVaultRequiredError):
            replacement.acquire()
        assert not (directory / replacement.name).exists()
    finally:
        lease.close()
    await wait_legacy_mcp_idle(selected, timeout=0.01)


@pytest.mark.parametrize("damage", ["content", "symlink", "mode", "hardlink"])
async def test_invalid_lease_is_preserved(selected, tmp_path, damage):
    if damage == "mode" and os.name != "posix":
        pytest.skip("POSIX file mode contract")
    lease = LegacyMCPLease(selected)
    lease.acquire()
    lease.close()
    path = oauth._token_dir(selected) / lease.name
    target = tmp_path / "target"
    target.write_bytes(b"synthetic-content")
    target.chmod(0o600)
    if damage == "symlink":
        path.symlink_to(target)
    elif damage == "hardlink":
        os.link(target, path)
    else:
        path.write_bytes(b"synthetic-content" if damage == "content" else b"")
        path.chmod(0o644 if damage == "mode" else 0o600)
    before = path.lstat()
    with pytest.raises(MCPOAuthMigrationError, match="preserved"):
        await wait_legacy_mcp_idle(selected, timeout=0.01)
    assert oauth._same_file(path.lstat(), before)
    assert path.lstat().st_mode == before.st_mode
    assert target.read_bytes() == b"synthetic-content"


async def test_replaced_lease_inode_is_preserved_on_close(selected):
    lease = LegacyMCPLease(selected)
    lease.acquire()
    path = oauth._token_dir(selected) / lease.name
    if os.name == "nt":
        lease.close()
        pytest.skip("Windows prevents replacement while the lifetime lock is open")
    path.unlink()
    path.write_bytes(b"")
    path.chmod(0o600)
    replacement = path.stat()
    with pytest.raises(OSError):
        lease.check()
    with pytest.raises(OSError, match="changed"):
        lease.close()
    assert oauth._same_file(path.stat(), replacement)


async def test_probe_does_not_recreate_disappeared_lease(selected, monkeypatch):
    lease = LegacyMCPLease(selected)
    lease.acquire()
    lease.close()
    path = oauth._token_dir(selected) / lease.name
    path.write_bytes(b"")
    path.chmod(0o600)
    original = oauth_leases._open_lease

    def disappear(store, name, *, create):
        if not create:
            path.unlink()
        return original(store, name, create=create)

    monkeypatch.setattr(oauth_leases, "_open_lease", disappear)
    await wait_legacy_mcp_idle(selected, timeout=0.01)
    assert not path.exists()


async def test_child_process_crash_releases_kernel_lock(
    selected, tmp_path, python_child_environment
):
    script = """
import os
import sys
from koder_agent.mcp.oauth import MCPOAuthConfig, OAuthCacheIdentity
from koder_agent.mcp.oauth_leases import LegacyMCPLease

identity = OAuthCacheIdentity.create(
    "lease-test", "https://mcp.example.invalid/resource",
    MCPOAuthConfig(client_id="synthetic-client"), client_secret=None, callback_port=None,
)
lease = LegacyMCPLease(identity)
lease.acquire()
print(lease.name, flush=True)
sys.stdin.buffer.read(1)
os._exit(74)
"""
    environment = {
        **python_child_environment,
        "HOME": str(Path.home()),
        "USERPROFILE": str(Path.home()),
    }
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        name = (await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), 20)).strip()
        assert name, process.stderr.read()
        path = oauth._token_dir(selected) / name
        assert path.is_file()
        with pytest.raises(MCPOAuthMigrationError, match="still active"):
            await wait_legacy_mcp_idle(selected, timeout=0.01)
        process.stdin.write("x")
        process.stdin.flush()
        assert await asyncio.to_thread(process.wait, timeout=10) == 74
        assert path.exists()
        await wait_legacy_mcp_idle(selected, timeout=0.1)
        assert not path.exists()
    finally:
        if process.poll() is None:
            process.kill()
        await asyncio.to_thread(process.wait, timeout=10)
        process.stdin.close()
        process.stdout.close()
        process.stderr.close()
