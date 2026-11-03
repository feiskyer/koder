from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from koder_agent.auth.vault import SecretRef, SecretStore, UnlockSource
from koder_agent.cli import _build_cli_parser
from koder_agent.harness.auth.vault_commands import (
    handle_vault_subcommand,
    read_secret,
    vault_session_command,
)
from koder_agent.harness.cli.entrypoint import build_runtime_request


@contextmanager
def input_fd(path, value):
    path.write_bytes(value)
    path.chmod(0o600)
    descriptor = os.open(path, os.O_RDONLY)
    try:
        yield descriptor
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass


def args(action, **kwargs):
    return SimpleNamespace(
        vault_action=action,
        passphrase=False,
        unlock_fd=kwargs.pop("unlock_fd", None),
        secret_fd=kwargs.pop("secret_fd", None),
        expected_revision=kwargs.pop("expected_revision", None),
        credential="vault://fixture/token",
        **kwargs,
    )


@pytest.mark.asyncio
async def test_cli_roundtrip_uses_private_descriptors_and_never_prints_secrets(tmp_path, capsys):
    store = SecretStore(tmp_path / "vault.enc")
    passphrase = b"synthetic-vault-unlock"
    secret = "synthetic-api-" + "x" * 6000

    async def command(action, **options):
        with input_fd(tmp_path / "passphrase", passphrase) as descriptor:
            result = await handle_vault_subcommand(
                args(action, unlock_fd=descriptor, **options), store=store
            )
            with pytest.raises(OSError):
                os.fstat(descriptor)
            return result

    assert await command("init") == 0
    with input_fd(tmp_path / "value", secret.encode()) as descriptor:
        assert await command("import", secret_fd=descriptor) == 0
    assert await command("list") == 0
    output = capsys.readouterr()
    assert "vault://fixture/token revision=1" in output.out
    assert secret not in output.out + output.err
    assert passphrase.decode() not in output.out + output.err
    assert secret.encode() not in store.path.read_bytes()
    assert not store.is_unlocked
    assert await command("remove") == 0
    assert await command("list") == 0
    assert "contains no credentials" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_init_does_not_overwrite_existing_ciphertext(tmp_path, capsys):
    store = SecretStore(tmp_path / "vault.enc")
    await store.unlock(UnlockSource.passphrase(b"fixture"))
    original = store.path.read_bytes()
    assert await handle_vault_subcommand(args("init"), store=store) == 1
    assert store.path.read_bytes() == original
    assert "does not overwrite" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_revision_conflict_preserves_credential(tmp_path, capsys):
    from koder_agent.auth.vault import CredentialRecord

    store = SecretStore(tmp_path / "vault.enc")
    await store.unlock(UnlockSource.passphrase(b"fixture"))
    await store.put(CredentialRecord(SecretRef("fixture/token"), "old-value"))
    with input_fd(tmp_path / "unlock", b"fixture") as unlock_fd:
        with input_fd(tmp_path / "secret", b"new-value") as secret_fd:
            result = await handle_vault_subcommand(
                args("import", unlock_fd=unlock_fd, secret_fd=secret_fd, expected_revision=99),
                store=store,
            )
    assert result == 1
    assert "revision changed" in capsys.readouterr().err
    await store.unlock(UnlockSource.passphrase(b"fixture"))
    assert (await store.get(SecretRef("fixture/token"))).value == "old-value"
    await store.lock()


@pytest.mark.asyncio
async def test_session_unlock_and_lock_share_runtime_store_and_revoke(tmp_path):
    store = SecretStore(tmp_path / "vault.enc")
    await store.unlock(UnlockSource.passphrase(b"fixture"))
    await store.lock()
    runtime = SimpleNamespace(vault=store)
    revoked = []
    store.add_revocation_listener(revoked.append)
    with input_fd(tmp_path / "unlock", b"fixture") as descriptor:
        assert "unlocked" in await vault_session_command(
            runtime, ["unlock", "--fd", str(descriptor)]
        )
    assert store.is_unlocked
    assert "locked" in await vault_session_command(runtime, ["lock"])
    assert not store.is_unlocked and revoked[-1] is None


@pytest.mark.asyncio
async def test_prompt_masks_input_and_cancellation_joins_reader(monkeypatch):
    import prompt_toolkit

    entered, cleaned = asyncio.Event(), asyncio.Event()
    observed = []

    class Prompt:
        def __init__(self, **kwargs):
            observed.append(kwargs)

        async def prompt_async(self, message, **kwargs):
            observed.append(kwargs)
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

    monkeypatch.setattr(prompt_toolkit, "PromptSession", Prompt)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    task = asyncio.create_task(read_secret("Secret: "))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()
    assert observed[0]["enable_open_in_editor"] is False
    assert observed[1]["is_password"] is True


@pytest.mark.asyncio
async def test_secret_prompt_prefers_owned_input_port_without_opening_another_reader(monkeypatch):
    from koder_agent.ui.interactions import InputPort, input_port_scope

    requests = []

    async def dispatch(request):
        requests.append(request)
        return "owned-secret-value"

    port = InputPort("session", "epoch", dispatch)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    try:
        with input_port_scope(port):
            assert await read_secret("Unlock: ") == b"owned-secret-value"
        assert len(requests) == 1 and requests[0].kind == "secret"
    finally:
        await port.aclose()


def test_vault_cli_is_a_subcommand_and_literal_secret_option_is_not_exposed():
    request = build_runtime_request(["vault", "list"])
    assert request.mode == "subcommand" and request.first_arg == "vault"
    parser = _build_cli_parser("vault")
    parsed = parser.parse_args(
        ["vault", "import", "vault://fixture/token", "--secret-fd", "4", "--unlock-fd", "3"]
    )
    assert parsed.secret_fd == 4 and parsed.unlock_fd == 3
    assert not hasattr(parsed, "value")


def test_actual_cli_process_manages_vault_without_model_credentials(
    tmp_path, python_child_environment
):
    passphrase = b"process-test-unlock"
    secret = b"process-secret-sentinel"

    def call(action, *extra, secret_input=False):
        with input_fd(tmp_path / "passphrase", passphrase) as unlock_fd:
            command = [
                sys.executable,
                "-m",
                "koder_agent.cli",
                "vault",
                action,
                *extra,
                "--unlock-fd",
                str(unlock_fd),
            ]
            if secret_input:
                with input_fd(tmp_path / "value", secret) as descriptor:
                    result = subprocess.run(
                        [*command, "--secret-fd", str(descriptor)],
                        pass_fds=(unlock_fd, descriptor),
                        env=python_child_environment,
                        cwd=tmp_path,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
            else:
                result = subprocess.run(
                    command,
                    pass_fds=(unlock_fd,),
                    env=python_child_environment,
                    cwd=tmp_path,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
        assert result.returncode == 0, result.stdout + result.stderr
        assert secret.decode() not in result.stdout + result.stderr
        assert passphrase.decode() not in result.stdout + result.stderr
        return result.stdout

    assert "Initialized encrypted Vault" in call("init")
    assert "Imported" in call("import", "vault://fixture/token", secret_input=True)
    assert "vault://fixture/token" in call("list")
    assert "Removed" in call("remove", "vault://fixture/token")
