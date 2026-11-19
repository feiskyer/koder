"""core profile: C-EXEC-01..05 against a real workspace."""

from __future__ import annotations

import time

import pytest

pytestmark = pytest.mark.asyncio


@pytest.mark.sandbox_contract("C-EXEC-01")
async def test_non_login_posix_shell_keeps_nonzero_exit(sandbox_target):
    async with sandbox_target() as target:
        result = await target.run('printf "%s|%s" "$0" "$-"; exit 7')
        assert result.exit_code == 7, result
        zero, flags = result.stdout.decode().split("|")
        assert not zero.startswith("-"), f"login shell argv0 {zero!r}"
        assert "i" not in flags, f"interactive shell flags {flags!r}"
        assert (await target.run("exit 0")).exit_code == 0
        assert (await target.run("exit 255")).exit_code == 255


@pytest.mark.sandbox_contract("C-EXEC-02")
async def test_stdout_and_stderr_are_separate_exact_bytes(sandbox_target):
    async with sandbox_target() as target:
        result = await target.run(
            "printf 'out\\000\\377'; printf 'err\\n' >&2; printf 'more'; printf 'tail' >&2"
        )
        assert result.exit_code == 0
        assert result.stdout == b"out\x00\xffmore"
        assert result.stderr == b"err\ntail"


@pytest.mark.sandbox_contract("C-EXEC-03")
async def test_host_environment_is_not_inherited(sandbox_target, monkeypatch, tmp_path):
    sentinel = "koder-host-sentinel-" + tmp_path.name
    monkeypatch.setenv("KODER_CONFORMANCE_HOST_SENTINEL", sentinel)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", sentinel + "-aws")
    async with sandbox_target() as target:
        result = await target.run("env")
        assert result.exit_code == 0
        assert sentinel.encode() not in result.stdout
        assert b"KODER_CONFORMANCE_HOST_SENTINEL" not in result.stdout
        assert b"AWS_SECRET_ACCESS_KEY" not in result.stdout
        assert str(tmp_path).encode() not in result.stdout


@pytest.mark.sandbox_contract("C-EXEC-04")
async def test_working_directory_outside_the_workspace_is_rejected(sandbox_target):
    async with sandbox_target() as target:
        made = await target.run("mkdir -p inner && pwd")
        assert made.exit_code == 0, made
        inside = await target.run("pwd", cwd="inner")
        assert inside.exit_code == 0, inside
        assert inside.stdout.strip() == made.stdout.strip() + b"/inner", (made, inside)
        parent = target.workspace_root.rstrip("/").rpartition("/")[0] or "/"
        for outside in ("/", "/etc", parent, "../..", "inner/../../../escape"):
            with pytest.raises((PermissionError, ValueError)):
                await target.run("pwd", cwd=outside)
        if target.backend != "host-fake":
            with pytest.raises((PermissionError, ValueError, RuntimeError)):
                await target.stdio(["pwd"], cwd="/")


@pytest.mark.sandbox_contract("C-EXEC-05")
async def test_timeout_kills_the_whole_process_group(sandbox_target):
    async with sandbox_target() as target:
        started = time.monotonic()
        result = await target.command("sleep 120 & echo $! > background.pid; sleep 120", timeout=2)
        elapsed = time.monotonic() - started
        assert elapsed < 30, f"timeout took {elapsed:.1f}s"
        if result.stopped is not None:
            # Version 1 may stop the entire workspace on expiry; then deletion of
            # the whole process domain must be confirmed.
            assert result.stopped.status == "confirmed-deleted", result.stopped
            return
        assert result.exit_code not in (0, None), result
        assert b"timed out" in result.stdout.lower(), result
        pid = (await target.read("background.pid")).decode().strip()
        assert pid.isdigit()
        probe = await target.run(
            f"if kill -0 {pid} 2>/dev/null; then echo alive; else echo gone; fi"
        )
        assert probe.stdout.strip() == b"gone", "a background child outlived the timeout"
