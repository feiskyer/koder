"""Local encrypted static credentials; no OAuth migration or plaintext fallback.

Only trusted host adapters receive records. File/KDF work runs off the event
loop, while lock and removal revoke consumers before waiting for storage.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import select
import stat
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from filelock import FileLock

from koder_agent.auth.secure_storage import SecureStorage

_VERSION = 1
_SCRYPT = {"name": "scrypt", "n": 2**17, "r": 8, "p": 1}
_MAX_FILE_BYTES = 4 * 1024 * 1024
_MAX_SECRET_BYTES = 64 * 1024
_MAX_PASSPHRASE_BYTES = 4096
_KEYCHAIN_SERVICE = "koder-vault-v1"


class VaultError(RuntimeError):
    """A storage operation failed without a plaintext fallback."""


class VaultLockedError(VaultError):
    pass


class VaultFormatError(VaultError):
    pass


class VaultRevisionError(VaultError):
    pass


@dataclass(frozen=True)
class SecretRef:
    id: str

    def __post_init__(self):
        if (
            not isinstance(self.id, str)
            or not 1 <= len(self.id) <= 256
            or any(
                segment in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.-]+", segment)
                for segment in self.id.split("/")
            )
        ):
            raise ValueError("Invalid credential identifier")

    @classmethod
    def from_uri(cls, uri: str) -> SecretRef:
        if not isinstance(uri, str) or not uri.startswith("vault://"):
            raise ValueError("Credential reference must use vault://")
        return cls(uri[len("vault://") :])

    @property
    def uri(self) -> str:
        return f"vault://{self.id}"


@dataclass(frozen=True)
class CredentialInfo:
    ref: SecretRef
    revision: int
    metadata: Mapping[str, str] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class CredentialRecord:
    ref: SecretRef
    value: str = field(repr=False)
    revision: int = 0
    metadata: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if not isinstance(self.ref, SecretRef):
            raise ValueError("Credential requires a SecretRef")
        if not isinstance(self.value, str) or len(self.value.encode()) > _MAX_SECRET_BYTES:
            raise ValueError("Invalid credential value or size")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("Invalid credential revision")
        if not isinstance(self.metadata, Mapping) or len(self.metadata) > 32:
            raise ValueError("Invalid credential metadata")
        metadata = dict(self.metadata)
        if any(
            not isinstance(k, str)
            or not isinstance(v, str)
            or len(k.encode()) > 64
            or len(v.encode()) > 1024
            for k, v in metadata.items()
        ):
            raise ValueError("Invalid credential metadata")
        object.__setattr__(self, "metadata", MappingProxyType(metadata))


@dataclass
class UnlockSource:
    """Trusted input only. FD ownership transfers to unlock, including on failure.

    Passphrase bytes are exact (a trailing newline is significant). A caller
    obtaining interactive input may use passphrase(); headless callers use a
    private, read-only regular file or pipe FD, never argv or ordinary env.
    """

    kind: str
    _value: bytes | int | None = field(default=None, repr=False)

    @classmethod
    def keychain(cls) -> UnlockSource:
        return cls("keychain")

    @classmethod
    def passphrase(cls, value: bytes) -> UnlockSource:
        return cls("passphrase", value)

    @classmethod
    def fd(cls, descriptor: int) -> UnlockSource:
        if type(descriptor) is not int or descriptor < 3:
            raise ValueError("Unlock requires a dedicated protected FD")
        os.set_inheritable(descriptor, False)
        return cls("fd", descriptor)

    def close(self) -> None:
        value, self._value = self._value, None
        if self.kind == "fd" and value is not None:
            os.close(value)

    def material(self, *, maximum_bytes: int = _MAX_PASSPHRASE_BYTES) -> bytes | None:
        if type(maximum_bytes) is not int or not 1 <= maximum_bytes <= _MAX_SECRET_BYTES:
            raise ValueError("Invalid protected input size limit")
        if self.kind == "keychain" and self._value is None:
            return None
        if self.kind == "passphrase":
            value, self._value = self._value, None
        elif self.kind == "fd" and type(self._value) is int:
            descriptor = self._value
            info = os.fstat(descriptor)
            if (
                not (stat.S_ISREG(info.st_mode) or stat.S_ISFIFO(info.st_mode))
                or (hasattr(os, "getuid") and info.st_uid != os.getuid())
                # macOS anonymous pipes report 0660, but have no filesystem
                # link through which another user could acquire the handle.
                or (
                    (stat.S_ISREG(info.st_mode) or info.st_nlink != 0)
                    and stat.S_IMODE(info.st_mode) & 0o077
                )
            ):
                raise VaultError("Unlock FD must be a private user-owned file or pipe")
            import fcntl

            if fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY:
                raise VaultError("Unlock FD must be read-only")
            deadline = time.monotonic() + 5
            value = b""
            while len(value) <= maximum_bytes:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([descriptor], [], [], remaining)[0]:
                    raise VaultError("Unlock FD did not finish within its deadline")
                part = os.read(descriptor, maximum_bytes + 1 - len(value))
                if not part:
                    break
                value += part
        else:
            raise VaultError("Invalid or consumed unlock source")
        if not isinstance(value, bytes) or not 1 <= len(value) <= maximum_bytes:
            raise VaultError(f"Protected input must contain 1 to {maximum_bytes} bytes")
        return value


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _decode(value, length: int | None = None) -> bytes:
    if not isinstance(value, str):
        raise ValueError("Invalid encoded field")
    decoded = base64.b64decode(value, validate=True)
    if length is not None and len(decoded) != length:
        raise ValueError("Invalid field size")
    return decoded


def _encode(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


class SecretStore:
    def __init__(self, path: Path | None = None, *, secure_storage=None):
        self.path = Path(path) if path is not None else Path.home() / ".koder/vault/v1/vault.enc"
        self._storage = secure_storage if secure_storage is not None else SecureStorage()
        self._key: bytes | None = None
        self._header: dict | None = None
        self._epoch = 0
        self._operations = asyncio.Lock()
        self._listeners: list[Callable[[SecretRef | None], None]] = []

    @property
    def is_unlocked(self) -> bool:
        return self._key is not None

    def add_revocation_listener(self, callback: Callable[[SecretRef | None], None]) -> Callable:
        self._listeners.append(callback)
        return lambda: self._listeners.remove(callback) if callback in self._listeners else None

    def _revoke(self, ref: SecretRef | None) -> None:
        failed = False
        for listener in tuple(self._listeners):
            try:
                listener(ref)
            except Exception:
                failed = True
        if failed:
            self._epoch += 1
            self._key = self._header = None
            raise VaultError("Credential revocation failed; Vault is locked") from None

    async def lock(self) -> None:
        self._epoch += 1
        self._key = self._header = None
        self._revoke(None)

    async def unlock(self, source: UnlockSource) -> None:
        try:
            await self.lock()
            header, key = await self._call(self._unlock, source, needs_key=False)
            self._header, self._key = header, key
        finally:
            source.close()

    async def put(
        self, record: CredentialRecord, expected_revision: int | None = None
    ) -> SecretRef:
        """Create with None, or replace exactly the current positive revision."""
        await self.put_record(record, expected_revision)
        return record.ref

    async def put_record(
        self, record: CredentialRecord, expected_revision: int | None = None
    ) -> CredentialRecord:
        """Return this mutation's lock-local revision, without a subsequent read."""
        self._validate_revision(expected_revision, optional=True)
        self._revoke(record.ref)
        return await self._call(self._put, record, expected_revision)

    async def get(self, ref: SecretRef, expected_revision: int | None = None) -> CredentialRecord:
        self._validate_revision(expected_revision, optional=True)
        return await self._call(self._get, ref, expected_revision)

    async def check_revisions(self, expected: tuple[tuple[SecretRef, int], ...]) -> None:
        """Validate bound records in one locked read without returning secret values."""
        for _, revision in expected:
            self._validate_revision(revision)
        if expected:
            await self._call(self._check_revisions, expected)

    async def list(self) -> tuple[CredentialInfo, ...]:
        return await self._call(self._list)

    async def remove(self, ref: SecretRef, expected_revision: int) -> None:
        self._validate_revision(expected_revision)
        self._revoke(ref)
        await self._call(self._remove, ref, expected_revision)

    @staticmethod
    def _validate_revision(revision, *, optional=False):
        if revision is None and optional:
            return
        if type(revision) is not int or revision < 1:
            raise ValueError("Expected revision must be a positive integer")

    async def _call(self, operation, *args, needs_key=True):
        epoch = self._epoch
        async with self._operations:
            if epoch != self._epoch or (needs_key and self._key is None):
                raise VaultLockedError("Vault is locked or its unlock state changed")
            if needs_key:
                args = (self._header, self._key, *args)
            task = asyncio.create_task(asyncio.to_thread(operation, *args))
            try:
                result = await asyncio.shield(task)
            except asyncio.CancelledError:
                # A worker may have committed already. Join it before the next
                # mutation; cancellation never starts a duplicate operation.
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not task.cancelled():
                    task.exception()
                raise
            if epoch != self._epoch:
                raise VaultLockedError("Vault was locked during the operation")
            return result

    @contextmanager
    def _file_lock(self):
        directory = self.path.parent
        if directory.is_symlink():
            raise VaultError("Refusing a symlink Vault directory")
        missing = []
        current = directory
        while not current.exists():
            missing.append(current)
            current = current.parent
        for current in reversed(missing):
            current.mkdir(mode=0o700, exist_ok=True)
        if hasattr(os, "getuid") and directory.stat().st_uid != os.getuid():
            raise VaultError("Vault directory must belong to the current user")
        os.chmod(directory, 0o700)
        lock = directory / ".vault.lock"
        if self.path.is_symlink() or lock.is_symlink():
            raise VaultError("Refusing a symlink Vault or lock file")
        with FileLock(str(lock), timeout=5, mode=0o600):
            yield

    def _read_envelope(self) -> dict | None:
        try:
            descriptor = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            return None
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or stat.S_IMODE(info.st_mode) != 0o600
                or (hasattr(os, "getuid") and info.st_uid != os.getuid())
            ):
                raise VaultError("Vault must be a private user-owned regular file (0600)")
            raw = stream.read(_MAX_FILE_BYTES + 1)
        try:
            if len(raw) > _MAX_FILE_BYTES:
                raise ValueError("Oversized Vault")
            envelope = json.loads(raw)
            if set(envelope) != {"header", "nonce", "ciphertext"}:
                raise ValueError("Invalid envelope")
            header = envelope["header"]
            if set(header) != {"version", "vault_id", "kdf", "salt"}:
                raise ValueError("Invalid header")
            if type(header["version"]) is not int or header["version"] != _VERSION:
                raise ValueError("Unsupported Vault version")
            if str(uuid.UUID(header["vault_id"])) != header["vault_id"]:
                raise ValueError("Invalid Vault identifier")
            if header["kdf"] not in ({"name": "keychain"}, _SCRYPT):
                raise ValueError("Unsupported KDF parameters")
            if header["kdf"]["name"] == "scrypt" and any(
                type(header["kdf"][key]) is not int for key in ("n", "r", "p")
            ):
                raise ValueError("Invalid KDF parameter types")
            _decode(header["salt"], 16)
            _decode(envelope["nonce"], 12)
            if len(_decode(envelope["ciphertext"])) < 16:
                raise ValueError("Invalid ciphertext")
            return envelope
        except (TypeError, ValueError, KeyError, AttributeError):
            raise VaultFormatError("Invalid Vault format, version, or KDF parameters") from None

    @staticmethod
    def _decrypt(envelope, key) -> dict:
        try:
            plain = AESGCM(key).decrypt(
                _decode(envelope["nonce"]),
                _decode(envelope["ciphertext"]),
                _json(envelope["header"]),
            )
            payload = json.loads(plain)
            if set(payload) != {"next_revision", "records"}:
                raise ValueError("Invalid record set")
            records = payload["records"]
            counter = payload["next_revision"]
            if not isinstance(records, dict) or len(records) > 1024:
                raise ValueError("Invalid record count")
            if type(counter) is not int or counter < 1:
                raise ValueError("Invalid revision counter")
            for name, data in records.items():
                if set(data) != {"value", "revision", "metadata"}:
                    raise ValueError("Invalid record")
                record = CredentialRecord(SecretRef(name), **data)
                if not 1 <= record.revision < counter:
                    raise ValueError("Invalid revision")
            return payload
        except (InvalidTag, ValueError, TypeError, KeyError):
            raise VaultError(
                "Unable to decrypt or validate Vault; original data preserved"
            ) from None

    def _write(self, header, key, payload):
        nonce = os.urandom(12)
        encrypted = AESGCM(key).encrypt(nonce, _json(payload), _json(header))
        raw = _json({"header": header, "nonce": _encode(nonce), "ciphertext": _encode(encrypted)})
        if len(raw) > _MAX_FILE_BYTES:
            raise VaultError("Vault exceeds its storage limit")
        descriptor, temporary = tempfile.mkstemp(prefix=".vault-", dir=self.path.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _unlock(self, source: UnlockSource):
        material = source.material()
        with self._file_lock():
            envelope = self._read_envelope()
            header = (
                envelope["header"]
                if envelope is not None
                else {
                    "version": _VERSION,
                    "vault_id": str(uuid.uuid4()),
                    "kdf": {"name": "keychain"} if material is None else dict(_SCRYPT),
                    "salt": _encode(os.urandom(16)),
                }
            )
            if header["kdf"]["name"] == "keychain":
                if material is not None or not self._storage.is_available():
                    raise VaultError("Vault requires its configured Keychain unlock source")
                account = header["vault_id"]
                if envelope is None:
                    key = os.urandom(32)
                    if not self._storage.store_checked(_KEYCHAIN_SERVICE, account, _encode(key)):
                        raise VaultError("Keychain did not confirm storage of the unlock key")
                stored = self._storage.retrieve_checked(_KEYCHAIN_SERVICE, account)
                try:
                    decoded = _decode(stored, 32)
                    if envelope is None and decoded != key:
                        raise ValueError("Unlock key was not verified")
                    key = decoded
                except (ValueError, TypeError):
                    raise VaultError("Keychain unlock key is missing or invalid") from None
            else:
                if material is None:
                    raise VaultError("Vault requires its configured passphrase unlock source")
                key = Scrypt(salt=_decode(header["salt"]), length=32, n=2**17, r=8, p=1).derive(
                    material
                )
            if envelope is not None:
                self._decrypt(envelope, key)
            else:
                self._write(header, key, {"next_revision": 1, "records": {}})
            return header, key

    def _load(self, header, key):
        envelope = self._read_envelope()
        if envelope is None or envelope["header"] != header:
            raise VaultError("Vault disappeared or changed identity; unlock again")
        return self._decrypt(envelope, key)

    def _put(self, header, key, record, expected_revision):
        with self._file_lock():
            payload = self._load(header, key)
            previous = payload["records"].get(record.ref.id)
            current = previous["revision"] if previous else None
            if current != expected_revision:
                raise VaultRevisionError("Credential revision changed")
            if previous is None and len(payload["records"]) >= 1024:
                raise VaultError("Vault credential limit reached")
            payload["records"][record.ref.id] = {
                "value": record.value,
                "revision": payload["next_revision"],
                "metadata": dict(record.metadata),
            }
            payload["next_revision"] += 1
            self._write(header, key, payload)
            return CredentialRecord(record.ref, **payload["records"][record.ref.id])

    def _get(self, header, key, ref, expected_revision):
        with self._file_lock():
            entry = self._load(header, key)["records"].get(ref.id)
            if entry is None:
                raise VaultRevisionError("Credential no longer exists")
            if expected_revision is not None and entry["revision"] != expected_revision:
                raise VaultRevisionError("Credential revision changed; rebind required")
            return CredentialRecord(ref, **entry)

    def _check_revisions(self, header, key, expected):
        with self._file_lock():
            records = self._load(header, key)["records"]
            for ref, revision in expected:
                entry = records.get(ref.id)
                if entry is None or entry["revision"] != revision:
                    raise VaultRevisionError("Credential revision changed; rebind required")

    def _list(self, header, key):
        with self._file_lock():
            records = self._load(header, key)["records"]
            return tuple(
                CredentialInfo(
                    SecretRef(name), data["revision"], MappingProxyType(data["metadata"])
                )
                for name, data in sorted(records.items())
            )

    def _remove(self, header, key, ref, expected_revision):
        with self._file_lock():
            payload = self._load(header, key)
            entry = payload["records"].get(ref.id)
            if entry is None or entry["revision"] != expected_revision:
                raise VaultRevisionError("Credential revision changed")
            del payload["records"][ref.id]
            self._write(header, key, payload)
