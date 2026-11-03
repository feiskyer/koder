"""Encrypted Vault behavior using temporary files and a synthetic Keychain."""

import asyncio
import base64
import json
import os
import stat
import threading
import time

import pytest

from koder_agent.auth import vault
from koder_agent.auth.secure_storage import KeychainMutationUncertainError
from koder_agent.auth.vault import (
    CredentialRecord,
    SecretRef,
    SecretStore,
    UnlockSource,
    VaultError,
    VaultFormatError,
    VaultLockedError,
    VaultRevisionError,
)

pytestmark = pytest.mark.asyncio


class FakeKeychain:
    def __init__(self):
        self.values = {}
        self.calls = []
        self.available = True
        self.error = None
        self.confirm = True

    def is_available(self):
        return self.available

    def store_checked(self, service, account, data):
        self.calls.append(("store", service, account))
        if self.error:
            raise self.error
        self.values[(service, account)] = data
        return self.confirm

    def retrieve_checked(self, service, account):
        self.calls.append(("retrieve", service, account))
        if self.error:
            raise self.error
        return self.values.get((service, account))


@pytest.fixture
def store(tmp_path):
    return SecretStore(tmp_path / "vault/v1/vault.enc", secure_storage=FakeKeychain())


def record(value="sentinel-business-secret-安全", *, name="github", **kwargs):
    return CredentialRecord(SecretRef(name), value, **kwargs)


async def test_encrypted_roundtrip_and_metadata_are_private(store):
    assert not store.path.exists()
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record(metadata={"label": "sentinel-private-metadata"}))
    current = await store.get(ref)
    assert current.value == record().value
    assert current.revision == 1
    assert "sentinel" not in repr(current)
    before_lock = store.path.read_bytes()
    assert b"sentinel" not in before_lock
    assert b"github" not in before_lock
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(store.path.parent.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE((store.path.parent / ".vault.lock").stat().st_mode) == 0o600
    (info,) = await store.list()
    assert info.ref == ref and info.revision == 1
    assert not hasattr(info, "value")
    assert "sentinel" not in repr(info)
    await store.lock()
    assert not store.is_unlocked
    with pytest.raises(VaultLockedError):
        await store.get(ref)
    await store.unlock(UnlockSource.keychain())
    assert (await store.get(ref, expected_revision=1)).value == current.value
    assert store.path.read_bytes() == before_lock


async def test_atomic_write_receipt_does_not_adopt_a_later_independent_replacement(
    store, monkeypatch
):
    await store.unlock(UnlockSource.keychain())
    other = SecretStore(store.path, secure_storage=store._storage)
    await other.unlock(UnlockSource.keychain())
    committed, release = threading.Event(), threading.Event()
    original = store._put

    def delayed_return(*args):
        receipt = original(*args)
        committed.set()
        assert release.wait(5)
        return receipt

    monkeypatch.setattr(store, "_put", delayed_return)
    work = asyncio.create_task(store.put_record(record("first")))
    try:
        assert await asyncio.to_thread(committed.wait, 5)
        first = await other.get(SecretRef("github"))
        second = await other.put_record(record("external"), expected_revision=first.revision)
        release.set()
        receipt = await work
        assert receipt.value == "first"
        assert receipt.revision == first.revision
        assert receipt.revision < second.revision
        assert (await store.get(receipt.ref)).value == "external"
    finally:
        release.set()
        await asyncio.gather(work, return_exceptions=True)
        await other.lock()


async def test_checked_keychain_protocol_uses_pipe_not_argv(tmp_path, keychain_pipe):
    store = SecretStore(tmp_path / "vault.enc", secure_storage=keychain_pipe.storage)
    await store.unlock(UnlockSource.keychain())
    await store.put(record())
    assert len(keychain_pipe.entries) == 1
    service, _account = next(iter(keychain_pipe.entries))
    assert service == "koder-vault-v1"
    key = next(iter(keychain_pipe.entries.values())).decode()
    assert len(base64.b64decode(key)) == 32
    assert key not in store.path.read_text()
    for arguments, options in keychain_pipe.calls:
        assert all(key not in argument for argument in arguments)
        assert key not in repr(options["env"])
    await store.lock()
    await store.unlock(UnlockSource.keychain())
    assert (await store.get(SecretRef("github"))).value == record().value


async def test_real_scrypt_roundtrip_wrong_material_preserves_ciphertext(store):
    await store.unlock(UnlockSource.passphrase(b"correct test phrase"))
    await store.put(record())
    old = store.path.read_bytes()
    start = time.monotonic()
    with pytest.raises(VaultError, match="Unable to decrypt"):
        await store.unlock(UnlockSource.passphrase(b"incorrect phrase"))
    assert not store.is_unlocked
    assert store.path.read_bytes() == old
    await store.unlock(UnlockSource.passphrase(b"correct test phrase"))
    assert (await store.get(SecretRef("github"))).value == record().value
    assert store.path.read_bytes() == old
    assert not store._storage.calls
    # Record real cost for local diagnostics without asserting a machine speed.
    assert time.monotonic() > start


async def test_new_nonce_and_revision_cas_across_two_store_instances(store):
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record())
    first = json.loads(store.path.read_text())
    other = SecretStore(store.path, secure_storage=store._storage)
    await other.unlock(UnlockSource.keychain())
    await other.put(record("new value"), expected_revision=1)
    second = json.loads(store.path.read_text())
    assert first["nonce"] != second["nonce"]
    with pytest.raises(VaultRevisionError):
        await store.put(record("stale value"), expected_revision=1)
    with pytest.raises(VaultRevisionError):
        await store.get(ref, expected_revision=1)
    assert (await store.get(ref)).value == "new value"
    assert (await store.get(ref)).revision == 2
    with pytest.raises(VaultRevisionError):
        await store.put(record("accidental overwrite"))
    assert json.loads(store.path.read_text()) == second


async def test_remove_recreate_never_reuses_revision(store):
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record())
    await store.remove(ref, expected_revision=1)
    assert await store.list() == ()
    with pytest.raises(VaultRevisionError):
        await store.get(ref)
    with pytest.raises(VaultRevisionError):
        await store.put(record("late update"), expected_revision=1)
    await store.put(record("explicit recreation"))
    current = await store.get(ref)
    assert current.revision == 2
    with pytest.raises(VaultRevisionError):
        await store.remove(ref, expected_revision=1)
    assert (await store.get(ref)).value == "explicit recreation"


@pytest.mark.parametrize(
    "mutation", ["bad-json", "version", "kdf", "boolean-kdf", "nonce", "ciphertext", "aad"]
)
async def test_invalid_vault_never_overwrites_or_initializes(store, mutation):
    await store.unlock(UnlockSource.keychain())
    await store.put(record())
    await store.lock()
    envelope = json.loads(store.path.read_text())
    if mutation == "version":
        envelope["header"]["version"] = 2
    elif mutation == "kdf":
        envelope["header"]["kdf"] = {"name": "scrypt", "n": 2**63, "r": 8, "p": 1}
    elif mutation == "boolean-kdf":
        envelope["header"]["kdf"] = {"name": "scrypt", "n": 2**17, "r": 8, "p": True}
    elif mutation == "nonce":
        envelope["nonce"] = base64.b64encode(b"short").decode()
    elif mutation == "ciphertext":
        encrypted = bytearray(base64.b64decode(envelope["ciphertext"]))
        encrypted[-1] ^= 1
        envelope["ciphertext"] = base64.b64encode(encrypted).decode()
    elif mutation == "aad":
        envelope["header"]["salt"] = base64.b64encode(b"x" * 16).decode()
    store.path.write_text("{invalid" if mutation == "bad-json" else json.dumps(envelope))
    old = store.path.read_bytes()
    calls = len(store._storage.calls)
    with pytest.raises(VaultError):
        await store.unlock(UnlockSource.keychain())
    assert not store.is_unlocked
    assert store.path.read_bytes() == old
    assert all(call[0] != "store" for call in store._storage.calls[calls:])


@pytest.mark.parametrize(
    "failure", ["unavailable", "uncertain", "unconfirmed", "read-error", "missing"]
)
async def test_keychain_failure_has_no_plaintext_or_key_fallback(store, failure):
    if failure in {"read-error", "missing"}:
        await store.unlock(UnlockSource.keychain())
        await store.put(record())
        old = store.path.read_bytes()
        await store.lock()
        if failure == "read-error":
            store._storage.error = OSError("synthetic unavailable")
        else:
            store._storage.values.clear()
    else:
        old = None
        if failure == "unavailable":
            store._storage.available = False
        elif failure == "uncertain":
            store._storage.error = KeychainMutationUncertainError("synthetic uncertain")
        else:
            store._storage.confirm = False
    with pytest.raises((VaultError, OSError)):
        await store.unlock(UnlockSource.keychain())
    assert not store.is_unlocked
    if old is None:
        assert not store.path.exists()
    else:
        assert store.path.read_bytes() == old
    assert {p.name for p in store.path.parent.iterdir()} <= {".vault.lock", "vault.enc"}


async def test_keychain_mismatched_write_verification_preserves_absence(store, monkeypatch):
    monkeypatch.setattr(
        store._storage, "retrieve_checked", lambda *_: base64.b64encode(b"z" * 32).decode()
    )
    with pytest.raises(VaultError, match="missing or invalid"):
        await store.unlock(UnlockSource.keychain())
    assert not store.path.exists()


async def test_atomic_publish_failure_keeps_previous_file_and_cleans_temp(store, monkeypatch):
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record())
    old = store.path.read_bytes()

    def fail(*_):
        raise OSError("synthetic replacement failure")

    monkeypatch.setattr(vault.os, "replace", fail)
    with pytest.raises(OSError, match="replacement"):
        await store.put(record("replacement"), expected_revision=1)
    assert store.path.read_bytes() == old
    assert (await store.get(ref)).value == record().value
    assert not list(store.path.parent.glob(".vault-*"))


async def test_remove_revokes_before_storage_and_even_if_write_fails(store, monkeypatch):
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record())
    revoked = []
    store.add_revocation_listener(revoked.append)

    def fail(*_):
        assert revoked == [ref]
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(store, "_write", fail)
    with pytest.raises(OSError):
        await store.remove(ref, expected_revision=1)
    assert revoked == [ref]
    assert (await store.get(ref)).value == record().value


async def test_lock_revokes_now_and_discards_inflight_read(store, monkeypatch):
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record())
    entered, finish = threading.Event(), threading.Event()
    original = store._get

    def waiting(*args):
        value = original(*args)
        entered.set()
        assert finish.wait(5)
        return value

    monkeypatch.setattr(store, "_get", waiting)
    revoked = []
    store.add_revocation_listener(revoked.append)
    task = asyncio.create_task(store.get(ref))
    assert await asyncio.to_thread(entered.wait, 5)
    try:
        await store.lock()
        assert revoked == [None] and not store.is_unlocked
    finally:
        finish.set()
    with pytest.raises(VaultLockedError):
        await task


async def test_cancelled_update_is_joined_and_not_replayed(store, monkeypatch):
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record())
    entered, finish = threading.Event(), threading.Event()
    original = store._write
    writes = []

    def waiting(*args):
        entered.set()
        assert finish.wait(5)
        writes.append(1)
        return original(*args)

    monkeypatch.setattr(store, "_write", waiting)
    update = asyncio.create_task(store.put(record("committed once"), expected_revision=1))
    assert await asyncio.to_thread(entered.wait, 5)
    update.cancel()
    await asyncio.sleep(0)
    assert not update.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await update
    assert writes == [1]
    assert (await store.get(ref)).value == "committed once"
    assert (await store.get(ref)).revision == 2


async def test_cancelled_unlock_can_finish_storage_but_cannot_unlock_consumers(store, monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    original = store._unlock

    def waiting(source):
        value = original(source)
        entered.set()
        assert finish.wait(5)
        return value

    monkeypatch.setattr(store, "_unlock", waiting)
    task = asyncio.create_task(store.unlock(UnlockSource.keychain()))
    assert await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done() and not store.is_unlocked
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not store.is_unlocked
    assert store.path.exists()
    monkeypatch.setattr(store, "_unlock", original)
    await store.unlock(UnlockSource.keychain())
    assert store.is_unlocked and await store.list() == ()
    assert sum(call[0] == "store" for call in store._storage.calls) == 1


async def test_listener_failure_locks_store_and_calls_other_consumers(store):
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record())
    notified = []

    def fail(_):
        raise RuntimeError("sentinel callback secret")

    store.add_revocation_listener(fail)
    remove_listener = store.add_revocation_listener(notified.append)
    with pytest.raises(VaultError) as caught:
        await store.remove(ref, expected_revision=1)
    assert not store.is_unlocked
    assert notified == [ref]
    assert "sentinel" not in str(caught.value)
    remove_listener()
    remove_listener()


async def test_fd_input_closed_private_and_not_inheritable(store, tmp_path):
    secret = tmp_path / "passphrase"
    secret.write_bytes(b"protected phrase")
    secret.chmod(0o600)
    descriptor = os.open(secret, os.O_RDONLY)
    os.set_inheritable(descriptor, True)
    source = UnlockSource.fd(descriptor)
    assert not os.get_inheritable(descriptor)
    assert "protected phrase" not in repr(source)
    await store.unlock(source)
    with pytest.raises(OSError):
        os.fstat(descriptor)
    await store.put(record())
    await store.unlock(UnlockSource.passphrase(b"protected phrase"))
    assert (await store.get(SecretRef("github"))).value == record().value


async def test_pipe_input_and_failed_source_closed(store):
    descriptor, writer = os.pipe()
    os.write(writer, b"pipe phrase")
    os.close(writer)
    await store.unlock(UnlockSource.fd(descriptor))
    with pytest.raises(OSError):
        os.fstat(descriptor)
    descriptor, writer = os.pipe()
    os.write(writer, b"x" * 4097)
    os.close(writer)
    with pytest.raises(VaultError, match="4096"):
        await store.unlock(UnlockSource.fd(descriptor))
    with pytest.raises(OSError):
        os.fstat(descriptor)


async def test_unfinished_pipe_has_a_deadline_and_closes_reader(store, monkeypatch):
    descriptor, writer = os.pipe()
    monkeypatch.setattr(vault.select, "select", lambda *_: ([], [], []))
    try:
        with pytest.raises(VaultError, match="deadline"):
            await store.unlock(UnlockSource.fd(descriptor))
    finally:
        os.close(writer)
    with pytest.raises(OSError):
        os.fstat(descriptor)
    assert not store.path.exists()


@pytest.mark.parametrize("kind", ["public", "writable", "directory"])
async def test_reject_unprotected_fd_without_creating_vault(store, tmp_path, kind):
    source_path = tmp_path / "input"
    if kind == "directory":
        source_path.mkdir()
    else:
        source_path.write_bytes(b"protected phrase")
        source_path.chmod(0o644 if kind == "public" else 0o600)
    descriptor = os.open(source_path, os.O_RDWR if kind == "writable" else os.O_RDONLY)
    with pytest.raises(VaultError):
        await store.unlock(UnlockSource.fd(descriptor))
    with pytest.raises(OSError):
        os.fstat(descriptor)
    assert not store.path.exists()


@pytest.mark.parametrize("target", ["vault", "lock", "directory"])
async def test_refuse_symlink_storage(store, tmp_path, target):
    external = tmp_path / "external"
    if target == "directory":
        external.mkdir()
        store.path.parent.parent.mkdir(parents=True)
        store.path.parent.symlink_to(external, target_is_directory=True)
    else:
        external.write_text("do not touch")
        store.path.parent.mkdir(parents=True)
        link = store.path if target == "vault" else store.path.parent / ".vault.lock"
        link.symlink_to(external)
    with pytest.raises(VaultError, match="symlink"):
        await store.unlock(UnlockSource.keychain())
    assert not store._storage.calls
    if target != "directory":
        assert external.read_text() == "do not touch"


async def test_missing_unlocked_vault_is_not_recreated(store):
    await store.unlock(UnlockSource.keychain())
    await store.put(record())
    store.path.unlink()
    with pytest.raises(VaultError, match="disappeared"):
        await store.put(record("replacement"), expected_revision=1)
    assert not store.path.exists()


async def test_record_bounds_and_immutable_metadata(store):
    metadata = {"label": "original"}
    item = record(metadata=metadata)
    metadata["label"] = "changed"
    assert item.metadata["label"] == "original"
    with pytest.raises(TypeError):
        item.metadata["label"] = "changed"
    with pytest.raises(ValueError):
        record("x" * (64 * 1024 + 1))
    with pytest.raises(ValueError):
        SecretRef("../../outside")
    await store.unlock(UnlockSource.keychain())
    with pytest.raises(ValueError):
        await store.put(item, expected_revision=True)
    assert await store.list() == ()


async def test_hierarchical_reference_is_an_exact_identifier_not_a_file_path(store):
    ref = SecretRef.from_uri("vault://github/work")
    assert ref.id == "github/work" and ref.uri == "vault://github/work"
    await store.unlock(UnlockSource.keychain())
    await store.put(CredentialRecord(ref, "work secret"))
    assert (await store.get(SecretRef("github/work"))).value == "work secret"
    assert not (store.path.parent / "github").exists()
    for invalid in (
        "vault:///absolute",
        "vault://github//work",
        "vault://github/../work",
        "vault://github/./work",
        "vault://github/work?token=x",
        "github/work",
    ):
        with pytest.raises(ValueError):
            SecretRef.from_uri(invalid)


async def test_oversized_envelope_rejected_before_keychain(store):
    store.path.parent.mkdir(parents=True)
    store.path.write_bytes(b"x" * (vault._MAX_FILE_BYTES + 1))
    store.path.chmod(0o600)
    with pytest.raises(VaultFormatError):
        await store.unlock(UnlockSource.keychain())
    assert not store._storage.calls


async def test_bound_revision_batch_preserves_duplicates_and_rejects_external_updates(store):
    await store.unlock(UnlockSource.keychain())
    ref = await store.put(record())
    current = await store.get(ref)
    other = SecretStore(store.path, secure_storage=store._storage)
    await other.unlock(UnlockSource.keychain())
    expected = ((ref, current.revision), (ref, current.revision))
    try:
        assert await store.check_revisions(expected) is None
        await other.put(record("unrelated", name="other"))
        assert await store.check_revisions(expected) is None
        # Even replacing a secret with the same bytes invalidates its old grant.
        await other.put(record(), expected_revision=current.revision)
        with pytest.raises(VaultRevisionError):
            await store.check_revisions(expected)
        updated = await store.get(ref)
        assert updated.value == current.value
        assert updated.revision != current.revision
        await other.remove(ref, updated.revision)
        with pytest.raises(VaultRevisionError):
            await store.check_revisions(((ref, updated.revision),))
    finally:
        await other.lock()
        await store.lock()
