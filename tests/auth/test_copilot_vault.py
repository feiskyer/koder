"""Selected Copilot cache pairs migrate through real encrypted files and CAS."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from filelock import FileLock

from koder_agent.auth import oauth_vault
from koder_agent.auth.copilot_cache import (
    resolve_cache_paths,
    tokens_from_cache,
)
from koder_agent.auth.oauth_vault import OAuthMigrationError, ProviderOAuthVault
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.auth.vault import CredentialRecord, SecretStore, UnlockSource
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault import token

pytestmark = pytest.mark.asyncio
PROVIDER = "github_copilot"
EXCHANGE = "https://issuer.synthetic.test/copilot/token"


@pytest_asyncio.fixture
async def cache(setup, tmp_path, monkeypatch):
    source, vault, secure = setup
    directory = tmp_path / "native"
    directory.mkdir()
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(directory))
    monkeypatch.delenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_API_KEY_FILE", raising=False)
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", EXCHANGE)
    paths = resolve_cache_paths()
    info = {
        "token": "synthetic-copilot-api-token",
        "expires_at": 1_999_999_999,
        "endpoints": {"api": "https://api.synthetic.test", "telemetry": "not-used"},
        "refresh_in": 900,
        "native_extra": {"keep": [1, "value"]},
    }
    access_raw = b"synthetic-github-token\n"
    api_raw = json.dumps(info, indent=2).encode()
    paths.access_token_file.write_bytes(access_raw)
    paths.api_key_file.write_bytes(api_raw)
    yield SimpleNamespace(
        source=source,
        vault=vault,
        secure=secure,
        adapter=ProviderOAuthVault(source, vault),
        paths=paths,
        info=info,
        access_raw=access_raw,
        api_raw=api_raw,
    )


async def test_path_resolution_matches_sdk_without_initializing_it(tmp_path, monkeypatch):
    from litellm.llms.github_copilot.authenticator import Authenticator

    for name in (
        "GITHUB_COPILOT_TOKEN_DIR",
        "GITHUB_COPILOT_ACCESS_TOKEN_FILE",
        "GITHUB_COPILOT_API_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    defaults = resolve_cache_paths()
    native = Authenticator()  # HOME belongs to scripts/test.sh's disposable test profile.
    assert defaults.token_dir == Path(native.token_dir).resolve()
    assert defaults.access_token_file == Path(native.access_token_file).resolve()
    if hasattr(native, "api_key_file"):
        assert defaults.api_key_file == Path(native.api_key_file).resolve()
    else:
        assert defaults.api_key_file == defaults.token_dir / "api-key.json"
    directory = tmp_path / "not-created"
    absolute_api = tmp_path / "external-api.json"
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(directory))
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "selected-token")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_FILE", str(absolute_api))
    paths = resolve_cache_paths()
    assert not directory.exists()
    native = Authenticator()  # Its mkdir is confined to this test's owned directory.
    assert paths.token_dir == Path(native.token_dir)
    assert paths.access_token_file == Path(native.access_token_file)
    if hasattr(native, "api_key_file"):
        assert paths.api_key_file == Path(native.api_key_file) == absolute_api
    else:
        assert paths.api_key_file == absolute_api


async def test_pair_roundtrip_preserves_native_fields_v1_format_and_frozen_exchange(
    cache, monkeypatch
):
    c = cache
    backup = c.paths.api_key_file.with_suffix(".backup")
    backup.write_bytes(c.api_raw)
    receipt = await c.adapter.migrate(PROVIDER)
    assert receipt.cleanup_complete and receipt.retained_sources == ()
    assert not c.paths.access_token_file.exists() and not c.paths.api_key_file.exists()
    assert backup.read_bytes() == c.api_raw
    route_data = c.source.vault_route_path(PROVIDER).read_bytes()
    route = json.loads(route_data)
    assert route["version"] == 2
    assert (
        route["copilot_source"]["access_token_sha256"] == hashlib.sha256(c.access_raw).hexdigest()
    )
    assert route["copilot_source"]["api_key_sha256"] == hashlib.sha256(c.api_raw).hexdigest()
    for value in (b"synthetic-github-token", b"synthetic-copilot-api-token"):
        assert value not in route_data and value not in c.vault.path.read_bytes()
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", "https://different.synthetic.test/token")
    reopened = SecretStore(c.vault.path, secure_storage=c.secure)
    await reopened.unlock(UnlockSource.keychain())
    try:
        loaded = await ProviderOAuthVault(c.source, reopened).load(PROVIDER)
        assert loaded.tokens == tokens_from_cache(
            c.access_raw.decode().strip(), c.info, exchange_url=EXCHANGE
        )
        assert loaded.tokens.refresh_token == ""
        assert loaded.tokens.extra["copilot_exchange_url"] == EXCHANGE
        assert loaded.record.revision == receipt.revision
        assert "synthetic-github-token" not in repr(loaded)
    finally:
        await reopened.lock()
    with pytest.raises(OAuthVaultRequiredError):
        c.source.load(PROVIDER)
    c.source.save(token())
    await c.adapter.migrate("google")
    legacy = json.loads(c.source.vault_route_path("google").read_text())
    assert legacy["version"] == 1 and "copilot_source" not in legacy


@pytest.mark.parametrize("stage", ["pending", "vault", "active", "first-delete"])
async def test_pair_migration_resumes_after_committed_step(cache, monkeypatch, stage):
    c = cache
    write_route, put, unlink = oauth_vault._write_route, c.vault.put, Path.unlink
    interrupted = False

    def write(storage, route):
        nonlocal interrupted
        write_route(storage, route)
        if not interrupted and route.phase == stage:
            interrupted = True
            raise RuntimeError("synthetic interruption")

    async def store(*args, **kwargs):
        nonlocal interrupted
        result = await put(*args, **kwargs)
        if stage == "vault" and not interrupted:
            interrupted = True
            raise RuntimeError("synthetic interruption")
        return result

    def remove(path, *args, **kwargs):
        nonlocal interrupted
        result = unlink(path, *args, **kwargs)
        if stage == "first-delete" and path == c.paths.access_token_file and not interrupted:
            interrupted = True
            raise RuntimeError("synthetic interruption")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(oauth_vault, "_write_route", write)
        patch.setattr(c.vault, "put", store)
        patch.setattr(Path, "unlink", remove)
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            await c.adapter.migrate(PROVIDER)
    assert interrupted
    if stage == "first-delete":
        assert not c.paths.access_token_file.exists() and c.paths.api_key_file.exists()
    receipt = await c.adapter.migrate(PROVIDER)
    assert receipt.cleanup_complete and await c.adapter.migrate(PROVIDER) == receipt
    assert len(await c.vault.list()) == 1
    assert (await c.adapter.load(PROVIDER)).tokens.extra["copilot_api_key_info"] == c.info


@pytest.mark.parametrize("file", ["access_token_file", "api_key_file"])
async def test_changed_pending_raw_file_is_not_reinterpreted_as_same_source(
    cache, monkeypatch, file
):
    c = cache

    async def stop(*args, **kwargs):
        raise RuntimeError("stop before encryption")

    with monkeypatch.context() as patch:
        patch.setattr(c.vault, "put", stop)
        with pytest.raises(RuntimeError):
            await c.adapter.migrate(PROVIDER)
    path = getattr(c.paths, file)
    changed = path.read_bytes() + b"\n"  # Same logical credentials, different source bytes.
    path.write_bytes(changed)
    with pytest.raises(OAuthMigrationError, match="source changed"):
        await c.adapter.migrate(PROVIDER)
    assert path.read_bytes() == changed and await c.vault.list() == ()


async def test_active_cleanup_retains_changed_file_and_resumes_with_other_source_absent(
    cache, monkeypatch
):
    c = cache
    cleanup = c.adapter._cleanup_legacy

    def changed(route):
        c.paths.api_key_file.write_bytes(b"changed-native-cache")
        return cleanup(route)

    with monkeypatch.context() as patch:
        patch.setattr(c.adapter, "_cleanup_legacy", changed)
        receipt = await c.adapter.migrate(PROVIDER)
    assert not receipt.cleanup_complete and receipt.retained_sources == ("api-key.json",)
    assert not c.paths.access_token_file.exists()
    assert c.paths.api_key_file.read_bytes() == b"changed-native-cache"
    assert (await c.adapter.load(PROVIDER)).tokens.access_token == c.info["token"]
    assert await c.adapter.migrate(PROVIDER) == receipt
    c.paths.api_key_file.write_bytes(c.api_raw)
    assert (await c.adapter.migrate(PROVIDER)).cleanup_complete


async def test_changed_selection_cannot_retarget_an_existing_route(cache, tmp_path, monkeypatch):
    c = cache
    await c.adapter.migrate(PROVIDER)
    another = tmp_path / "another-native"
    another.mkdir()
    (another / "access-token").write_bytes(c.access_raw)
    (another / "api-key.json").write_bytes(c.api_raw)
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(another))
    with pytest.raises(OAuthMigrationError, match="source changed"):
        await c.adapter.migrate(PROVIDER)
    assert (await c.adapter.load(PROVIDER)).tokens.access_token == c.info["token"]
    assert (another / "access-token").read_bytes() == c.access_raw
    assert (another / "api-key.json").read_bytes() == c.api_raw


async def test_changed_route_path_cannot_delete_equal_bytes_elsewhere(cache, tmp_path, monkeypatch):
    c = cache
    with monkeypatch.context() as patch:
        patch.setattr(c.adapter, "_cleanup_legacy", lambda route: ("access-token", "api-key.json"))
        await c.adapter.migrate(PROVIDER)
    snapshot = await c.adapter.load(PROVIDER)
    claim = await c.adapter.claim_refresh(snapshot)
    another = tmp_path / "another-api.json"
    another.write_bytes(c.api_raw)
    path = c.source.vault_route_path(PROVIDER)
    route = json.loads(path.read_text())
    route["copilot_source"]["api_key_file"] = str(another)
    path.write_text(json.dumps(route))
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_FILE", str(another))
    with pytest.raises(OAuthMigrationError, match="identity"):
        await c.adapter.load(PROVIDER)
    with pytest.raises(OAuthMigrationError, match="identity"):
        await c.adapter.migrate(PROVIDER)
    with pytest.raises(OAuthMigrationError, match="identity"):
        await c.adapter.replace(claim, snapshot.tokens)
    with pytest.raises(OAuthMigrationError, match="identity"):
        await c.adapter.claim_refresh(snapshot)
    with pytest.raises(OAuthMigrationError, match="identity"):
        await c.adapter.complete_refresh(claim, snapshot.tokens)
    with pytest.raises(OAuthMigrationError, match="identity"):
        await c.adapter.cancel_refresh(claim)
    with pytest.raises(OAuthMigrationError, match="identity"):
        await c.adapter.remove(claim)
    assert (await c.vault.get(claim.record.ref)) == claim.record
    assert another.read_bytes() == c.api_raw
    assert c.paths.access_token_file.read_bytes() == c.access_raw
    assert c.paths.api_key_file.read_bytes() == c.api_raw


async def test_source_snapshot_waits_for_native_publication_lock(cache):
    c = cache
    lock = FileLock(str(c.paths.lock_path), timeout=0)
    lock.acquire()
    work = asyncio.create_task(c.adapter.migrate(PROVIDER))
    try:
        await asyncio.sleep(0.05)
        assert not work.done() and not c.source.vault_route_path(PROVIDER).exists()
        updated = {**c.info, "token": "synthetic-published-api"}
        c.paths.access_token_file.write_text("synthetic-published-github")
        c.paths.api_key_file.write_text(json.dumps(updated))
    finally:
        lock.release()
    await work
    snapshot = await c.adapter.load(PROVIDER)
    assert snapshot.tokens.access_token == "synthetic-published-api"
    assert snapshot.tokens.extra["copilot_github_token"] == "synthetic-published-github"


async def test_cas_cancel_remove_recreate_and_late_completion_reuse_same_vault_lineage(cache):
    c = cache
    await c.adapter.migrate(PROVIDER)
    old = await c.adapter.load(PROVIDER)
    claim = await c.adapter.claim_refresh(old)
    cancelled = await c.adapter.cancel_refresh(claim)
    assert cancelled.tokens == old.tokens and not cancelled.refresh_pending
    assert cancelled.record.revision != old.record.revision
    claim = await c.adapter.claim_refresh(cancelled)
    refreshed = tokens_from_cache(
        "synthetic-github-token", {**c.info, "token": "synthetic-refreshed"}, exchange_url=EXCHANGE
    )
    assert await c.adapter.remove(claim)
    assert await c.adapter.complete_refresh(claim, refreshed) is None
    await c.vault.put(
        CredentialRecord(
            cancelled.record.ref, cancelled.record.value, metadata=cancelled.record.metadata
        )
    )
    recreated = await c.adapter.load(PROVIDER)
    assert recreated.record.revision != claim.record.revision
    assert await c.adapter.complete_refresh(claim, refreshed) is None
    assert not await c.adapter.replace(old, refreshed)
    fresh_claim = await c.adapter.claim_refresh(recreated)
    successor = await c.adapter.complete_refresh(fresh_claim, refreshed)
    assert (await c.adapter.load_exact(successor)).tokens == refreshed


@pytest.mark.parametrize("expiry", [None, float("nan")])
async def test_invalid_expiry_cannot_publish_a_route(cache, expiry):
    c = cache
    c.paths.api_key_file.write_text(json.dumps({**c.info, "expires_at": expiry}))
    with pytest.raises(OAuthMigrationError, match="No valid Copilot"):
        await c.adapter.migrate(PROVIDER)
    assert not c.source.vault_route_path(PROVIDER).exists() and await c.vault.list() == ()


@pytest.mark.parametrize(
    "url",
    [
        "http://issuer.test/token",
        "https://user@issuer.test/token",
        "https://issuer.test/token#fragment",
    ],
)
async def test_untrusted_exchange_url_cannot_publish_a_route(cache, monkeypatch, url):
    c = cache
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", url)
    with pytest.raises(OAuthMigrationError, match="No valid Copilot"):
        await c.adapter.migrate(PROVIDER)
    assert not c.source.vault_route_path(PROVIDER).exists() and await c.vault.list() == ()


async def test_completed_migration_survives_removed_native_cache_directory(cache):
    receipt = await cache.adapter.migrate(PROVIDER)
    assert receipt.cleanup_complete
    cache.paths.lock_path.unlink()
    cache.paths.token_dir.rmdir()
    repeated = await cache.adapter.migrate(PROVIDER)
    assert repeated == receipt
    assert not cache.paths.token_dir.exists()
    assert (await cache.adapter.load(PROVIDER)).tokens.access_token == cache.info["token"]
