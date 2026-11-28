"""Unit tests for scripts/cloud_conformance_acceptance.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.cloud_conformance_acceptance import (
    audit_residual_instances,
    build_isolated_cloud_env,
    load_allowlisted_env_file,
)


def test_load_allowlisted_env_file_checks_permissions_and_allowlist(tmp_path: Path):
    env_file = tmp_path / "e2b.env"
    env_file.write_text(
        "# comment\nE2B_API_KEY=test-key-123\nOPENAI_API_KEY=should-not-leak\n",
        encoding="utf-8",
    )
    env_file.chmod(0o644)
    with pytest.raises(PermissionError, match="0600"):
        load_allowlisted_env_file("e2b", env_file)

    env_file.chmod(0o600)
    creds = load_allowlisted_env_file("e2b", env_file)
    assert creds == {"E2B_API_KEY": "test-key-123"}
    assert "OPENAI_API_KEY" not in creds


def test_isolated_cloud_env_and_residual_audit(tmp_path: Path):
    env = build_isolated_cloud_env(
        base_dir=tmp_path,
        credentials={"E2B_API_KEY": "k"},
        run_tag="koder-conformance-abc123",
        ttl_seconds=180,
    )
    assert env["HOME"] == str(tmp_path / "home")
    assert env["XDG_CONFIG_HOME"] == str(tmp_path / "config")
    assert env["KODER_CONFORMANCE_RUN_TAG"] == "koder-conformance-abc123"
    assert env["KODER_CONFORMANCE_TTL_SECONDS"] == "180"
    assert env["E2B_API_KEY"] == "k"
    assert (tmp_path / "home").is_dir()

    assert audit_residual_instances("e2b", "tag", lister=lambda _b, _t: []) == []
    assert audit_residual_instances("e2b", "tag", lister=lambda _b, _t: ["sbx-1"]) == ["sbx-1"]
