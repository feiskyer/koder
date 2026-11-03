"""Exercise Vault with a unique synthetic macOS Keychain record and remove it."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from koder_agent.auth.secure_storage import SecureStorage
from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource


class RecordedStorage(SecureStorage):
    def __init__(self):
        self.created = []

    def store_checked(self, service, account, data):
        self.created.append((service, account))
        return super().store_checked(service, account, data)


async def verify():
    storage = RecordedStorage()
    report = {"passed": False, "checks": [], "cleanup_confirmed": False}
    stores = []
    try:
        with tempfile.TemporaryDirectory(prefix="koder-vault-acceptance-") as directory:
            path = Path(directory) / "vault" / "vault.enc"
            first = SecretStore(path, secure_storage=storage)
            stores.append(first)
            await first.unlock(UnlockSource.keychain())
            secret = "synthetic-vault-" + uuid.uuid4().hex
            ref = SecretRef("acceptance/temporary")
            await first.put(CredentialRecord(ref, secret, metadata={"label": "synthetic-only"}))
            assert secret.encode() not in path.read_bytes()
            assert b"synthetic-only" not in path.read_bytes()
            assert path.stat().st_mode & 0o777 == 0o600
            await first.lock()
            report["checks"].append("native Keychain unlock and encrypted private Vault write")

            reopened = SecretStore(path, secure_storage=storage)
            stores.append(reopened)
            await reopened.unlock(UnlockSource.keychain())
            record = await reopened.get(ref)
            assert record.value == secret and record.metadata["label"] == "synthetic-only"
            await reopened.remove(ref, expected_revision=record.revision)
            assert not (await reopened.list())
            await reopened.lock()
            report["checks"].append("fresh SecretStore decrypts and removes synthetic record")
            report["passed"] = True
    except Exception as error:
        report["error_type"] = type(error).__name__
    finally:
        for store in stores:
            await store.lock()
        clean = True
        for service, account in storage.created:
            try:
                await asyncio.to_thread(storage.delete_checked, service, account)
                clean &= await asyncio.to_thread(storage.retrieve_checked, service, account) is None
            except Exception as error:
                clean = False
                report["cleanup_error_type"] = type(error).__name__
                report["cleanup_target"] = {"service": service, "account": account}
        report["cleanup_confirmed"] = clean
        report["passed"] &= clean
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(verify())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
