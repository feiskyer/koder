"""Acceptance evidence must detect leaked sentinels and protect private phase IPC."""

import json
import os

import pytest

from scripts.docker_egress_acceptance import absent, private_json


def test_phase_ipc_is_private_and_cannot_overwrite_a_previous_capability(tmp_path):
    path = tmp_path / "phase.json"
    previous = os.umask(0)
    try:
        private_json(path, {"proxy": "synthetic-phase-capability"})
    finally:
        os.umask(previous)
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        private_json(path, {"proxy": "replacement"})
    assert json.loads(path.read_text()) == {"proxy": "synthetic-phase-capability"}


@pytest.mark.parametrize(
    "surface",
    [
        b"argv\0Bearer synthetic-secret\0",
        {"model_input": "synthetic-secret"},
        "state: synthetic-secret",
    ],
)
def test_surface_scanner_rejects_a_real_sentinel_instead_of_only_credential_names(surface):
    assert not absent(surface, ("synthetic-secret",))
    assert absent(
        {"TOKEN": "marker-only", "secretRef": "vault://fixture/key"}, ("synthetic-secret",)
    )
