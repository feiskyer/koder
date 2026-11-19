"""filesystem profile: C-FS-01..05 through workspace file and snapshot paths."""

from __future__ import annotations

import hashlib

import pytest
from agents.sandbox.errors import WorkspaceReadNotFoundError

from tests.harness.sandbox.conformance.targets import guest_python

pytestmark = pytest.mark.asyncio

DIGEST = "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())"


@pytest.mark.sandbox_contract("C-FS-01")
async def test_binary_files_round_trip_exactly(sandbox_target):
    async with sandbox_target() as target:
        assert await target.read("binary.dat") == bytes(range(256)) * 4
        payload = bytes(range(256))[::-1] * 64 + b"\x00\r\n\xff"
        await target.write("written.bin", payload)
        assert await target.read("written.bin") == payload
        digest = await target.run(guest_python(DIGEST, "written.bin"))
        assert digest.stdout.decode().strip() == hashlib.sha256(payload).hexdigest()
        produced = await target.run("printf '\\000\\001\\377\\r\\n' > produced.bin")
        assert produced.exit_code == 0
        assert await target.read("produced.bin") == b"\x00\x01\xff\r\n"


@pytest.mark.sandbox_contract("C-FS-02")
async def test_executable_modes_survive_import_and_restore(sandbox_target):
    async with sandbox_target() as target:
        imported = await target.run("test -x tool.sh && ./tool.sh")
        assert imported.exit_code == 0 and imported.stdout == b"tool-ran\n", imported
        created = await target.run(
            "printf '#!/bin/sh\\necho made-ran\\n' > made.sh && chmod 0755 made.sh"
            " && printf data > plain.txt && chmod 0644 plain.txt"
        )
        assert created.exit_code == 0, created
        await target.snapshot()
        restored = await target.reopen()
        result = await restored.run("test -x made.sh && ./made.sh && test ! -x plain.txt")
        assert result.exit_code == 0 and result.stdout == b"made-ran\n", result
        assert (await restored.run("test -x tool.sh")).exit_code == 0


@pytest.mark.sandbox_contract("C-FS-03")
async def test_bounded_reads_return_a_capped_prefix(sandbox_target):
    async with sandbox_target() as target:
        payload = bytes(range(256)) * 16
        await target.write("large.bin", payload)
        prefix = await target.read_bounded("large.bin", 100)
        assert len(prefix) <= 100 and payload.startswith(prefix) and prefix
        assert await target.read_bounded("large.bin", len(payload) + 10) == payload
        with pytest.raises((WorkspaceReadNotFoundError, FileNotFoundError)):
            await target.read_bounded("missing.bin", 100)


@pytest.mark.sandbox_contract("C-FS-04")
async def test_protected_paths_reject_writes_and_never_export(sandbox_target):
    async with sandbox_target() as target:
        for path in (".koder/injected", ".git/hooks/pre-commit"):
            with pytest.raises(PermissionError):
                await target.command(f"echo x > {path}", timeout=30)
            result = await target.write_tool(path, "x")
            assert result.startswith("Error:"), result
            missing = await target.run(f"test ! -e {path}")
            assert missing.exit_code == 0, f"{path} was written through the patch tool"
        # Writes hidden from command inspection stay in compute and cannot reach the host.
        await target.run('d=.gi; d="${d}t/hooks"; mkdir -p "$d" && echo evil > "$d/post-checkout"')
        with pytest.raises((PermissionError, ValueError)):
            await target.export([".git/hooks/post-checkout"])
        assert not (target.origin / ".git").exists()
        assert not (target.origin / ".koder").exists()


@pytest.mark.sandbox_contract("C-FS-05")
async def test_snapshot_restore_keeps_the_baseline_relationship(sandbox_target):
    async with sandbox_target() as target:
        await target.write("notes.txt", b"workspace edit\n")
        await target.write("new.txt", b"created in compute\n")
        before = await target.changes()
        kinds = {path: kind for path, kind, *_ in before}
        assert kinds.get("notes.txt") == "modified" and kinds.get("new.txt") == "added", before
        await target.snapshot()
        restored = await target.reopen()
        assert await restored.read("notes.txt") == b"workspace edit\n"
        assert await restored.read("new.txt") == b"created in compute\n"
        assert await restored.changes() == before
        # The host baseline remains unmodified without an explicit export.
        assert (target.origin / "notes.txt").read_text() == "host baseline\n"
        assert not (target.origin / "new.txt").exists()
